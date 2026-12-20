//! Cloud Storage, for the one bucket prefix a worker exchanges tasks
//! through. (docs/worker-protocol.md)
//!
//! Only the protocol's object names can be asked for: a name is checked
//! against the bucket layout before it reaches a URL. Error bodies are
//! never read: a failure is its status code and nothing else.
use std::{
    collections::BTreeMap,
    io::Write,
    path::PathBuf,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use crate::{http, provider::query_value, settings::Settings};

const API: &str = "https://storage.googleapis.com";
/// Metadata and small JSON objects.
const QUICK: Duration = Duration::from_secs(60);
/// A source snapshot or an artifact, which can be hundreds of megabytes.
const BULK: Duration = Duration::from_secs(1800);
/// One piece of a resumable upload. Cloud Storage takes pieces in
/// multiples of 256 KiB; this is the most held in memory for a file of
/// any size.
pub const CHUNK: usize = 8 * 1024 * 1024;
/// One chunk, on a slow line.
const CHUNK_TIME: Duration = Duration::from_secs(600);
/// The most a `get` returns: the protocol's JSON objects and a log tail.
pub const MOST_SMALL: u64 = 4 * 1024 * 1024;
/// Requests in flight at once when many objects are sent or asked about.
/// One at a time, a sync of 874 small files took about 245 s, nearly all
/// of it waiting on round trips; 16 keeps a ~10 MB/s line busy without
/// opening more connections than a laptop or Cloud Storage minds.
pub const PARALLEL: usize = 16;
/// The one folder that belongs to the bucket rather than to a prefix:
/// exec hosts' files by their SHA-256, one copy for every host the bucket
/// serves. (docs/exec-hosts.md)
pub const SHARED_FILES: &str = "sync/files";

/// The objects under one bucket prefix, named relative to it.
pub trait Store {
    /// Write an object. With `create_only`, an object already there is
    /// left alone and the answer is false.
    fn put(&self, name: &str, body: &[u8], create_only: bool) -> Result<bool>;
    /// A small object's bytes, or only its last `tail` bytes; None when
    /// there is no such object.
    fn get(&self, name: &str, tail: Option<u64>) -> Result<Option<Vec<u8>>>;
    fn exists(&self, name: &str) -> Result<bool>;
    /// The names under a folder of the layout.
    fn list(&self, folder: &str) -> Result<Vec<String>>;
    fn delete(&self, name: &str) -> Result<()>;
    /// Copy an object of at most `most` bytes into `to`; false when there
    /// is no such object.
    fn download(&self, name: &str, most: u64, to: &mut dyn Write) -> Result<bool>;
    /// Write an object from a file of any size, never holding more than
    /// one chunk of it in memory. Only for content-addressed names, so a
    /// rewrite of the same name writes the same bytes.
    fn put_file(&self, name: &str, path: &std::path::Path) -> Result<()> {
        let body = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        self.put(name, &body, false).map(|_| ())
    }
    /// Whether each of these objects exists, in order. A store that can
    /// ask several at once does.
    fn exist_each(&self, names: &[String]) -> Result<Vec<bool>> {
        names.iter().map(|name| self.exists(name)).collect()
    }
    /// `put_file` for each (name, file). A store that can send several at
    /// once does; the first failure is the answer, and what was already
    /// sent stays sent, as content-addressed objects may.
    fn put_files(&self, files: &[(String, PathBuf)]) -> Result<()> {
        files.iter().try_for_each(|(name, path)| self.put_file(name, path))
    }
}

/// Do `work` on every item with up to `PARALLEL` threads, answers in the
/// items' order. After the first failure no new item is started.
fn in_parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> Result<R> + Sync) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let answers: Mutex<Vec<Option<Result<R>>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..PARALLEL.min(items.len()) {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(at) else { break };
                    let answer = work(item);
                    failed.fetch_or(answer.is_err(), Ordering::Relaxed);
                    answers.lock().expect("no thread panics holding it")[at] = Some(answer);
                }
            });
        }
    });
    // An item never started (after a failure) has no answer; the failure
    // itself is among those that do.
    let mut done = Vec::with_capacity(items.len());
    for answer in answers.into_inner().expect("no thread panics holding it") {
        match answer {
            Some(Ok(value)) => done.push(value),
            Some(Err(error)) => return Err(error),
            None => {}
        }
    }
    ensure!(done.len() == items.len(), "not every request was made");
    Ok(done)
}

/// `sync/files/<sha256>`: a name in the bucket's shared folder.
fn shared_name(name: &str) -> bool {
    name.strip_prefix(SHARED_FILES)
        .and_then(|rest| rest.strip_prefix('/'))
        .is_some_and(|sha| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

/// A bucket name as Cloud Storage allows it, without the dotted domain form.
pub fn bucket_name(s: &str) -> bool {
    (3..=63).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.as_bytes()[s.len() - 1].is_ascii_alphanumeric()
}

fn part(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 200
        && !s.starts_with('.')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// The folder in the bucket everything lives under, `mp` by default.
pub fn prefix_name(s: &str) -> bool {
    s.len() <= 200 && s.split('/').all(part)
}

/// Whether a name is one the protocol's layout has: a known top folder,
/// then plain parts. No part can be empty, hidden or `..`. `inputs` is
/// not the worker protocol's: it is where a batch run reads the files
/// staged for it. (docs/cloud-art.md) `sync` holds an exec host's
/// content-addressed files and trees, and `runner` the runner a new exec
/// host fetches. (docs/exec-hosts.md)
fn object_name(name: &str) -> bool {
    let mut parts = name.split('/');
    let top = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();
    [
        "source", "queue", "claimed", "tasks", "workers", "inputs", "sync", "runner",
    ]
    .contains(&top)
        && !rest.is_empty()
        && rest.len() <= 3
        && rest.iter().all(|p| part(p))
        && name.len() <= 512
}

/// The names a batch run or a session's job writes for itself, in its
/// output folder: read and listed from here, never written, so a pull can
/// fetch them and nothing on this side can change them.
fn output_name(name: &str) -> bool {
    let mut parts = name.split('/');
    let top = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();
    ["out", crate::recipe::PRIVATE_MARK].contains(&top)
        && !rest.is_empty()
        && rest.len() <= 3
        && rest.iter().all(|p| part(p))
        && name.len() <= 512
}

/// What a request does, before it is a method and a URL.
#[derive(Clone, Copy, Debug)]
enum Ask<'a> {
    Put {
        name: &'a str,
        create_only: bool,
    },
    Read {
        name: &'a str,
    },
    Describe {
        name: &'a str,
    },
    /// Size and the custom metadata written at upload.
    Inspect {
        name: &'a str,
    },
    /// Open a resumable upload session.
    Begin {
        name: &'a str,
    },
    List {
        folder: &'a str,
        page: Option<&'a str>,
    },
    Delete {
        name: &'a str,
    },
    /// The status.json a batch run's launcher leaves in its output folder.
    RunStatus {
        folder: &'a str,
    },
    /// A pipeline's own record, `pipeline.json`, at the top of its folder.
    Record,
    /// Copy a batch run's product, inside the bucket, to be an input of
    /// the run under another prefix: a pipeline's next step.
    Feed {
        folder: &'a str,
        file: &'a str,
        to_prefix: &'a str,
        name: &'a str,
        /// Where a long copy goes on from.
        token: Option<&'a str>,
    },
}

/// The file a pipeline keeps at the top of its folder.
pub const PIPELINE_RECORD: &str = "pipeline.json";

/// The method and the path with its query for a request, refused unless
/// every name in it is one the layout has. An empty prefix is the
/// bucket's shared folder, where only `sync/files/<sha256>` can be named,
/// read, described, written and listed.
fn shape(bucket: &str, prefix: &str, ask: Ask) -> Result<(&'static str, String)> {
    let shared = prefix.is_empty();
    ensure!(
        bucket_name(bucket) && (shared || prefix_name(prefix)),
        "invalid Cloud Storage bucket or prefix"
    );
    if shared {
        ensure!(
            matches!(
                ask,
                Ask::Put { .. } | Ask::Read { .. } | Ask::Describe { .. } | Ask::Begin { .. }
            ) || matches!(ask, Ask::List { folder, .. } if folder == SHARED_FILES),
            "only content-addressed files are kept outside a prefix"
        );
    }
    let full = |name: &str| -> Result<String> {
        if shared {
            ensure!(shared_name(name), "invalid Cloud Storage object name");
            return Ok(query_value(name));
        }
        ensure!(object_name(name), "invalid Cloud Storage object name");
        Ok(query_value(&format!("{prefix}/{name}")))
    };
    // A run's outputs can be read as well as written names; the shared
    // folder still holds only content-addressed files.
    let readable = |name: &str| -> Result<String> {
        if shared {
            return full(name);
        }
        ensure!(
            object_name(name) || output_name(name),
            "invalid Cloud Storage object name"
        );
        Ok(query_value(&format!("{prefix}/{name}")))
    };
    let objects = format!("/storage/v1/b/{bucket}/o");
    Ok(match ask {
        Ask::Put { name, create_only } => {
            // Generation 0 means "only if there is no such object".
            let guard = if create_only { "&ifGenerationMatch=0" } else { "" };
            (
                "POST",
                format!("/upload{objects}?uploadType=media&name={}{guard}", full(name)?),
            )
        }
        Ask::Read { name } => ("GET", format!("{objects}/{}?alt=media", readable(name)?)),
        Ask::Describe { name } => ("GET", format!("{objects}/{}?fields=size", full(name)?)),
        Ask::Inspect { name } => (
            "GET",
            format!("{objects}/{}?fields={}", full(name)?, query_value("size,metadata")),
        ),
        Ask::Begin { name } => (
            "POST",
            format!("/upload{objects}?uploadType=resumable&name={}", full(name)?),
        ),
        Ask::Delete { name } => ("DELETE", format!("{objects}/{}", full(name)?)),
        Ask::RunStatus { folder } => {
            // Outside the worker protocol's layout, so named whole: one
            // file, in one of the two folders a batch run writes.
            ensure!(
                ["out", crate::recipe::PRIVATE_MARK].contains(&folder),
                "invalid batch output folder"
            );
            (
                "GET",
                format!(
                    "{objects}/{}?alt=media",
                    query_value(&format!("{prefix}/{folder}/status.json"))
                ),
            )
        }
        Ask::Record => (
            "POST",
            format!(
                "/upload{objects}?uploadType=media&name={}",
                query_value(&format!("{prefix}/{PIPELINE_RECORD}"))
            ),
        ),
        Ask::Feed {
            folder,
            file,
            to_prefix,
            name,
            token,
        } => {
            // Named whole, as a run's status is: one plain file of a run's
            // output folder, to one input of another prefix.
            ensure!(
                ["out", crate::recipe::PRIVATE_MARK].contains(&folder) && part(file) && prefix_name(to_prefix),
                "invalid batch product"
            );
            ensure!(
                object_name(&format!("inputs/{name}")),
                "invalid Cloud Storage object name"
            );
            let mut path = format!(
                "{objects}/{}/rewriteTo/b/{bucket}/o/{}",
                query_value(&format!("{prefix}/{folder}/{file}")),
                query_value(&format!("{to_prefix}/inputs/{name}"))
            );
            if let Some(token) = token {
                path += &format!("?rewriteToken={}", query_value(token));
            }
            ("POST", path)
        }
        Ask::List { folder, page } => {
            let probe = format!("{folder}/x");
            ensure!(
                object_name(&probe) || output_name(&probe),
                "invalid Cloud Storage folder"
            );
            let lead = if shared {
                format!("{folder}/")
            } else {
                format!("{prefix}/{folder}/")
            };
            let mut path = format!(
                "{objects}?prefix={}&maxResults=1000&fields={}",
                query_value(&lead),
                query_value("items(name),nextPageToken")
            );
            if let Some(token) = page {
                path += &format!("&pageToken={}", query_value(token));
            }
            ("GET", path)
        }
    })
}

/// The real bucket, over the JSON API.
pub struct Bucket {
    base: String,
    bucket: String,
    prefix: String,
    /// Where the token comes from; None only for the local stand-in.
    key_command: Option<String>,
    stand_in_token: Option<String>,
    token: OnceLock<String>,
    agent: ureq::Agent,
    /// For a resumable upload, whose 308 answers are progress, not redirects.
    direct: ureq::Agent,
}

/// What Cloud Storage holds for an object: its size and the custom
/// metadata written when it was uploaded.
#[derive(Debug, Default, PartialEq)]
pub struct Described {
    pub size: u64,
    pub metadata: BTreeMap<String, String>,
}

/// Where a resumable upload stands after a request.
#[derive(Debug, PartialEq)]
pub enum Sent {
    /// This many bytes are stored; send the rest from here.
    Upto(u64),
    /// Every byte arrived and the object exists, with this size.
    Done(u64),
    /// The session is gone (they last a week): start another.
    Gone,
}

/// The metadata keys an upload may set: plain words, so none can be taken
/// for anything else in the request.
fn metadata_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The requests that carry one piece of an upload, or ask how far it got.
/// `piece` is where the bytes start and the bytes; None only asks.
fn content_range(piece: Option<(u64, usize)>, total: u64) -> Result<String> {
    Ok(match piece {
        None => format!("bytes */{total}"),
        Some((start, len)) => {
            let end = start + len as u64;
            ensure!(len > 0 && end <= total, "invalid upload range");
            // Every piece but the last is a whole number of 256 KiB.
            ensure!(end == total || len % (256 * 1024) == 0, "invalid upload range");
            format!("bytes {start}-{}/{total}", end - 1)
        }
    })
}

/// How far an upload got, from a 308's `Range: bytes=0-N`.
fn stored(range: Option<&str>) -> Result<u64> {
    match range {
        None => Ok(0),
        Some(text) => text
            .strip_prefix("bytes=0-")
            .and_then(|end| end.parse::<u64>().ok())
            .map(|end| end + 1)
            .ok_or_else(|| anyhow!("invalid Cloud Storage response")),
    }
}

impl Bucket {
    pub fn new(settings: &Settings, bucket: &str, prefix: &str) -> Result<Bucket> {
        ensure!(
            bucket_name(bucket) && prefix_name(prefix),
            "invalid Cloud Storage bucket or prefix"
        );
        // The token is short-lived, so it comes only from the config's key
        // command, as for Compute Engine. A stand-in on this machine, for
        // tests, takes any token.
        let key_command = settings
            .key_command("GOOGLE_ACCESS_TOKEN")
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
        let (base, agent, direct, stand_in_token) = match settings.get("MODELPNT_GOOGLE_STORAGE_API") {
            None => (
                API.to_string(),
                http::remote(QUICK),
                http::direct(CHUNK_TIME, false),
                None,
            ),
            Some(url) => (
                crate::provider::loopback_base(url, "MODELPNT_GOOGLE_STORAGE_API")?,
                http::loopback(QUICK),
                http::direct(CHUNK_TIME, true),
                settings.get("GOOGLE_ACCESS_TOKEN").map(str::to_string),
            ),
        };
        if key_command.is_none() && stand_in_token.is_none() {
            return Err(crate::settings::KeyProblem(
                "the Google Cloud token comes only from `modelpnt config set google --key-command \"gcloud auth \
                 print-access-token\"`"
                    .into(),
            )
            .into());
        }
        Ok(Bucket {
            base,
            bucket: bucket.to_string(),
            prefix: prefix.to_string(),
            key_command,
            stand_in_token,
            token: OnceLock::new(),
            agent,
            direct,
        })
    }

    /// The same bucket's shared folder, `sync/files`, outside any prefix:
    /// each file there is named by its SHA-256, so every exec host in the
    /// bucket can use one copy. The token, once asked for, is shared too.
    pub fn shared_files(&self) -> Bucket {
        let token = OnceLock::new();
        if let Some(value) = self.token.get() {
            let _ = token.set(value.clone());
        }
        Bucket {
            base: self.base.clone(),
            bucket: self.bucket.clone(),
            prefix: String::new(),
            key_command: self.key_command.clone(),
            stand_in_token: self.stand_in_token.clone(),
            token,
            agent: self.agent.clone(),
            direct: self.direct.clone(),
        }
    }

    /// The token, asked for once: a `Bucket` lives for one operation.
    fn auth(&self) -> Result<String> {
        if self.token.get().is_none() {
            let token = match (&self.key_command, &self.stand_in_token) {
                (Some(command), _) => crate::machine::run_key_command(command)
                    .map_err(|_| anyhow!("the Google Cloud credential command failed"))?,
                (None, Some(token)) => token.clone(),
                (None, None) => bail!("no Google Cloud credential is configured"),
            };
            ensure!(
                !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
                "invalid Google Cloud credential"
            );
            let _ = self.token.set(token);
        }
        Ok(format!("Bearer {}", self.token.get().expect("set above")))
    }

    /// Send one request and give back its status and response. Neither
    /// the URL nor an error body is ever relayed.
    fn send(
        &self,
        ask: Ask,
        body: Option<&[u8]>,
        tail: Option<u64>,
        timeout: Duration,
    ) -> Result<(u16, ureq::http::Response<ureq::Body>)> {
        // A copy's body is the new object's metadata, as JSON. Cloud Storage
        // answers 400 to any other content type there, even with no body.
        let content_type = match ask {
            Ask::Feed { .. } => "application/json",
            _ => "application/octet-stream",
        };
        let (method, path) = shape(&self.bucket, &self.prefix, ask)?;
        let url = format!("{}{path}", self.base);
        let auth = self.auth()?;
        let result = match (method, body) {
            ("POST", Some(body)) => self
                .agent
                .post(&url)
                .config()
                .timeout_global(Some(timeout))
                .build()
                .header("Authorization", &auth)
                .content_type(content_type)
                .send(body),
            ("DELETE", _) => self.agent.delete(&url).header("Authorization", &auth).call(),
            _ => {
                let mut request = self
                    .agent
                    .get(&url)
                    .config()
                    .timeout_global(Some(timeout))
                    .build()
                    .header("Authorization", &auth);
                if let Some(n) = tail {
                    request = request.header("Range", format!("bytes=-{n}"));
                }
                request.call()
            }
        };
        let response = result.map_err(|_| anyhow!("Cloud Storage request failed; outcome unknown"))?;
        Ok((response.status().as_u16(), response))
    }

    fn json(&self, ask: Ask) -> Result<Option<Value>> {
        let (status, mut response) = self.send(ask, None, None, QUICK)?;
        if status == 404 {
            return Ok(None);
        }
        ensure!((200..300).contains(&status), "Cloud Storage HTTP {status}");
        let bytes = response
            .body_mut()
            .with_config()
            .limit(MOST_SMALL)
            .read_to_vec()
            .map_err(|_| anyhow!("cannot read the Cloud Storage response"))?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| anyhow!("invalid Cloud Storage response"))?;
        ensure!(value.is_object(), "invalid Cloud Storage response");
        Ok(Some(value))
    }
}

/// Large objects, sent in pieces. (Cloud Storage resumable uploads)
impl Bucket {
    /// How a batch run ended, as its launcher wrote it to the bucket with
    /// the last upload; None when the run left no such file. This is how a
    /// run's end is read once its machine is gone.
    pub fn run_status(&self, folder: &str) -> Result<Option<Value>> {
        self.json(Ask::RunStatus { folder })
    }

    /// Write the pipeline's record at the top of this prefix.
    pub fn put_record(&self, record: &Value) -> Result<()> {
        let (status, _) = self.send(Ask::Record, Some(record.to_string().as_bytes()), None, QUICK)?;
        ensure!((200..300).contains(&status), "Cloud Storage HTTP {status}");
        Ok(())
    }

    /// Copy a run's product to `inputs/NAME` under another prefix of this
    /// bucket, without the bytes leaving Cloud Storage. False when the run
    /// left no such file.
    pub fn feed(&self, folder: &str, file: &str, to_prefix: &str, name: &str) -> Result<bool> {
        let mut token: Option<String> = None;
        // A large copy answers in parts, each with where to go on from.
        for _ in 0..50 {
            let ask = Ask::Feed {
                folder,
                file,
                to_prefix,
                name,
                token: token.as_deref(),
            };
            let (status, mut response) = self.send(ask, Some(&[]), None, BULK)?;
            if status == 404 {
                return Ok(false);
            }
            ensure!((200..300).contains(&status), "Cloud Storage HTTP {status}");
            let bytes = response
                .body_mut()
                .with_config()
                .limit(MOST_SMALL)
                .read_to_vec()
                .map_err(|_| anyhow!("cannot read the Cloud Storage response"))?;
            let answer: Value =
                serde_json::from_slice(&bytes).map_err(|_| anyhow!("invalid Cloud Storage response"))?;
            if answer["done"] == true {
                return Ok(true);
            }
            token = Some(
                answer["rewriteToken"]
                    .as_str()
                    .ok_or_else(|| anyhow!("invalid Cloud Storage response"))?
                    .to_string(),
            );
        }
        bail!("a copy inside Cloud Storage did not finish")
    }

    /// An object's size and custom metadata; None when there is none.
    pub fn describe(&self, name: &str) -> Result<Option<Described>> {
        let Some(value) = self.json(Ask::Inspect { name })? else {
            return Ok(None);
        };
        // The JSON API gives a size as decimal text.
        let size = value["size"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .or(value["size"].as_u64())
            .ok_or_else(|| anyhow!("invalid Cloud Storage response"))?;
        let metadata = value["metadata"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(key, value)| Some((key.clone(), value.as_str()?.to_string())))
            .collect();
        Ok(Some(Described { size, metadata }))
    }

    /// Whether a session address is one this bucket's own API gave for an
    /// upload into it. An address read back from disk is checked again
    /// before a byte is sent to it.
    pub fn session_ok(&self, session: &str) -> bool {
        let lead = format!("{}/upload/storage/v1/b/{}/o?", self.base, self.bucket);
        session.len() <= 2000
            && session.starts_with(&lead)
            && session.contains("upload_id=")
            && session.bytes().all(|b| b.is_ascii_graphic())
    }

    /// Open a session to upload `name` in pieces, with custom metadata
    /// recorded on the object when it completes. The answer is the
    /// session's address: whoever holds it can finish the upload, so it is
    /// kept out of the ledger and every result.
    pub fn begin_upload(&self, name: &str, metadata: &[(&str, &str)]) -> Result<String> {
        ensure!(
            metadata.iter().all(|(key, value)| metadata_key(key)
                && value.len() <= 512
                && value.bytes().all(|b| b.is_ascii_graphic())),
            "invalid upload metadata"
        );
        let (_, path) = shape(&self.bucket, &self.prefix, Ask::Begin { name })?;
        let fields: serde_json::Map<String, Value> = metadata.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
        let response = self
            .direct
            .post(format!("{}{path}", self.base))
            .config()
            .timeout_global(Some(QUICK))
            .build()
            .header("Authorization", &self.auth()?)
            .header("X-Upload-Content-Type", "application/octet-stream")
            .content_type("application/json; charset=UTF-8")
            .send(json!({"metadata": fields}).to_string().as_bytes())
            .map_err(|_| anyhow!("Cloud Storage request failed; outcome unknown"))?;
        let status = response.status().as_u16();
        ensure!(status == 200, "Cloud Storage HTTP {status}");
        let session = response
            .headers()
            .get("location")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        ensure!(self.session_ok(session), "invalid Cloud Storage response");
        Ok(session.to_string())
    }

    /// Send one piece of an upload, or with no piece ask how far it got.
    /// The session's address is its own authority: no token goes with it.
    pub fn upload_piece(&self, session: &str, piece: Option<(u64, &[u8])>, total: u64) -> Result<Sent> {
        ensure!(self.session_ok(session), "invalid upload session");
        let range = content_range(piece.map(|(start, bytes)| (start, bytes.len())), total)?;
        let request = self.direct.put(session).header("Content-Range", &range);
        let response = match piece {
            Some((_, bytes)) => request.content_type("application/octet-stream").send(bytes),
            None => request.send_empty(),
        }
        .map_err(|_| anyhow!("Cloud Storage request failed; outcome unknown"))?;
        match response.status().as_u16() {
            200 | 201 => Ok(Sent::Done(total)),
            308 => Ok(Sent::Upto(stored(
                response.headers().get("range").and_then(|value| value.to_str().ok()),
            )?)),
            404 | 410 => Ok(Sent::Gone),
            status => bail!("Cloud Storage HTTP {status}"),
        }
    }
}

impl Store for Bucket {
    /// A file of more than one chunk goes up in resumable pieces, so a
    /// several-GB file is never read into memory whole.
    fn put_file(&self, name: &str, path: &std::path::Path) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let size = std::fs::metadata(path)
            .with_context(|| format!("cannot read {}", path.display()))?
            .len();
        if size <= CHUNK as u64 {
            let body = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
            return self.put(name, &body, false).map(|_| ());
        }
        let session = self.begin_upload(name, &[])?;
        let mut file = std::fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
        let mut buffer = vec![0u8; CHUNK];
        let mut offset = 0u64;
        while offset < size {
            let mut filled = 0;
            while filled < CHUNK && offset + (filled as u64) < size {
                let n = file.read(&mut buffer[filled..])?;
                ensure!(n > 0, "{} changed while it was being sent", path.display());
                filled += n;
            }
            match self.upload_piece(&session, Some((offset, &buffer[..filled])), size)? {
                Sent::Done(_) => return Ok(()),
                Sent::Upto(stored) => {
                    // A piece the store took only in part is sent again from where it stopped.
                    ensure!(stored > offset, "Cloud Storage took none of a piece");
                    offset = stored;
                    file.seek(SeekFrom::Start(offset))?;
                }
                Sent::Gone => bail!("the upload of {name} expired before it finished"),
            }
        }
        Ok(())
    }

    fn put(&self, name: &str, body: &[u8], create_only: bool) -> Result<bool> {
        let timeout = if body.len() > 1024 * 1024 { BULK } else { QUICK };
        let (status, _) = self.send(Ask::Put { name, create_only }, Some(body), None, timeout)?;
        // 412: the precondition failed, so the object is already there.
        if create_only && status == 412 {
            return Ok(false);
        }
        ensure!((200..300).contains(&status), "Cloud Storage HTTP {status}");
        Ok(true)
    }

    fn get(&self, name: &str, tail: Option<u64>) -> Result<Option<Vec<u8>>> {
        let (status, mut response) = self.send(Ask::Read { name }, None, tail, QUICK)?;
        match status {
            404 => return Ok(None),
            // A range asked of an empty object.
            416 => return Ok(Some(Vec::new())),
            200 | 206 => {}
            _ => bail!("Cloud Storage HTTP {status}"),
        }
        let mut bytes = response
            .body_mut()
            .with_config()
            .limit(MOST_SMALL)
            .read_to_vec()
            .map_err(|_| anyhow!("a Cloud Storage object is larger than expected or could not be read"))?;
        // A server that ignored the range sent everything: keep the tail.
        if let Some(n) = tail
            && bytes.len() as u64 > n
        {
            bytes.drain(..bytes.len() - n as usize);
        }
        Ok(Some(bytes))
    }

    fn exists(&self, name: &str) -> Result<bool> {
        Ok(self.json(Ask::Describe { name })?.is_some())
    }

    fn list(&self, folder: &str) -> Result<Vec<String>> {
        let shared = self.prefix.is_empty();
        let lead = if shared {
            String::new()
        } else {
            format!("{}/", self.prefix)
        };
        let mut names = Vec::new();
        let mut page: Option<String> = None;
        for _ in 0..20 {
            let listing = self
                .json(Ask::List {
                    folder,
                    page: page.as_deref(),
                })?
                .unwrap_or(Value::Null);
            for item in listing["items"].as_array().into_iter().flatten() {
                // Only names this prefix could hold are passed on.
                if let Some(name) = item["name"].as_str().and_then(|n| n.strip_prefix(&lead))
                    && (if shared {
                        shared_name(name)
                    } else {
                        object_name(name) || output_name(name)
                    })
                {
                    names.push(name.to_string());
                }
            }
            match listing["nextPageToken"].as_str().filter(|s| !s.is_empty()) {
                None => return Ok(names),
                Some(next) => page = Some(next.to_string()),
            }
        }
        bail!("too many objects for one listing")
    }

    /// Asked `PARALLEL` at a time, with the token fetched once first.
    fn exist_each(&self, names: &[String]) -> Result<Vec<bool>> {
        if names.len() > 1 {
            self.auth()?;
        }
        in_parallel(names, |name| self.exists(name))
    }

    /// Sent `PARALLEL` at a time: a sync of many small files is round
    /// trips, not bytes.
    fn put_files(&self, files: &[(String, PathBuf)]) -> Result<()> {
        if files.len() > 1 {
            self.auth()?;
        }
        in_parallel(files, |(name, path)| self.put_file(name, path)).map(|_| ())
    }

    fn delete(&self, name: &str) -> Result<()> {
        let (status, _) = self.send(Ask::Delete { name }, None, None, QUICK)?;
        // Already gone is what was asked for.
        ensure!(
            (200..300).contains(&status) || status == 404,
            "Cloud Storage HTTP {status}"
        );
        Ok(())
    }

    fn download(&self, name: &str, most: u64, to: &mut dyn Write) -> Result<bool> {
        let (status, mut response) = self.send(Ask::Read { name }, None, None, BULK)?;
        if status == 404 {
            return Ok(false);
        }
        ensure!(status == 200, "Cloud Storage HTTP {status}");
        let mut reader = response.body_mut().with_config().limit(most).reader();
        std::io::copy(&mut reader, to)
            .map_err(|_| anyhow!("a Cloud Storage object is larger than expected or could not be read"))?;
        Ok(true)
    }
}

/// A bucket prefix held in memory, for tests of what is built on `Store`.
#[cfg(test)]
pub(crate) mod memory {
    use super::*;
    use std::{cell::RefCell, collections::BTreeMap};

    #[derive(Default)]
    pub(crate) struct Memory {
        pub(crate) objects: RefCell<BTreeMap<String, Vec<u8>>>,
        /// Each `put`, as (name, create_only), in order.
        pub(crate) puts: RefCell<Vec<(String, bool)>>,
        /// A name whose `put` fails as a lost connection would.
        pub(crate) broken: RefCell<Option<String>>,
        /// Each request that only asks, as `exists NAME` or `list FOLDER`.
        pub(crate) asked: RefCell<Vec<String>>,
    }

    impl Memory {
        pub(crate) fn set(&self, name: &str, value: &Value) {
            self.objects
                .borrow_mut()
                .insert(name.to_string(), value.to_string().into_bytes());
        }

        pub(crate) fn json(&self, name: &str) -> Value {
            serde_json::from_slice(&self.objects.borrow()[name]).unwrap()
        }

        pub(crate) fn names(&self) -> Vec<String> {
            self.objects.borrow().keys().cloned().collect()
        }
    }

    impl Store for Memory {
        fn put(&self, name: &str, body: &[u8], create_only: bool) -> Result<bool> {
            assert!(object_name(name), "{name} is not in the layout");
            if self.broken.borrow().as_deref().is_some_and(|b| name.starts_with(b)) {
                bail!("Cloud Storage request failed; outcome unknown");
            }
            self.puts.borrow_mut().push((name.to_string(), create_only));
            if create_only && self.objects.borrow().contains_key(name) {
                return Ok(false);
            }
            self.objects.borrow_mut().insert(name.to_string(), body.to_vec());
            Ok(true)
        }

        fn get(&self, name: &str, tail: Option<u64>) -> Result<Option<Vec<u8>>> {
            assert!(object_name(name) || output_name(name), "{name} is not in the layout");
            Ok(self.objects.borrow().get(name).map(|bytes| match tail {
                Some(n) if (bytes.len() as u64) > n => bytes[bytes.len() - n as usize..].to_vec(),
                _ => bytes.clone(),
            }))
        }

        fn exists(&self, name: &str) -> Result<bool> {
            self.asked.borrow_mut().push(format!("exists {name}"));
            Ok(self.objects.borrow().contains_key(name))
        }

        fn list(&self, folder: &str) -> Result<Vec<String>> {
            self.asked.borrow_mut().push(format!("list {folder}"));
            let lead = format!("{folder}/");
            Ok(self
                .objects
                .borrow()
                .keys()
                .filter(|k| k.starts_with(&lead))
                .cloned()
                .collect())
        }

        fn delete(&self, name: &str) -> Result<()> {
            self.objects.borrow_mut().remove(name);
            Ok(())
        }

        fn download(&self, name: &str, most: u64, to: &mut dyn Write) -> Result<bool> {
            let Some(bytes) = self.objects.borrow().get(name).cloned() else {
                return Ok(false);
            };
            ensure!(
                bytes.len() as u64 <= most,
                "a Cloud Storage object is larger than expected or could not be read"
            );
            to.write_all(&bytes)?;
            Ok(true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(a: Ask) -> (&'static str, String) {
        shape("my-bucket", "mp", a).unwrap()
    }

    #[test]
    fn each_request_is_one_method_and_one_escaped_object() {
        assert_eq!(
            ask(Ask::Put {
                name: "source/abc.tar.gz",
                create_only: true
            }),
            (
                "POST",
                "/upload/storage/v1/b/my-bucket/o?uploadType=media&name=mp%2Fsource%2Fabc.tar.gz&ifGenerationMatch=0"
                    .into()
            )
        );
        assert_eq!(
            ask(Ask::Put {
                name: "tasks/t-1/cancel",
                create_only: false
            }),
            (
                "POST",
                "/upload/storage/v1/b/my-bucket/o?uploadType=media&name=mp%2Ftasks%2Ft-1%2Fcancel".into()
            )
        );
        assert_eq!(
            ask(Ask::Read {
                name: "tasks/t-1/status.json"
            }),
            (
                "GET",
                "/storage/v1/b/my-bucket/o/mp%2Ftasks%2Ft-1%2Fstatus.json?alt=media".into()
            )
        );
        assert_eq!(
            ask(Ask::Describe {
                name: "source/a.tar.gz"
            }),
            (
                "GET",
                "/storage/v1/b/my-bucket/o/mp%2Fsource%2Fa.tar.gz?fields=size".into()
            )
        );
        assert_eq!(
            ask(Ask::Delete {
                name: "tasks/t-1/status.json"
            }),
            (
                "DELETE",
                "/storage/v1/b/my-bucket/o/mp%2Ftasks%2Ft-1%2Fstatus.json".into()
            )
        );
        assert_eq!(
            ask(Ask::List {
                folder: "queue/w1",
                page: Some("a/b=")
            }),
            (
                "GET",
                "/storage/v1/b/my-bucket/o?prefix=mp%2Fqueue%2Fw1%2F&maxResults=1000\
                 &fields=items%28name%29%2CnextPageToken&pageToken=a%2Fb%3D"
                    .into()
            )
        );
        // A nested prefix is escaped into the one object name too.
        let (_, path) = shape(
            "my-bucket",
            "team/mp",
            Ask::Read {
                name: "workers/w1/heartbeat.json",
            },
        )
        .unwrap();
        assert!(path.contains("/o/team%2Fmp%2Fworkers%2Fw1%2Fheartbeat.json?"));
    }

    #[test]
    fn a_resumable_upload_is_shaped_in_whole_pieces_under_inputs() {
        assert_eq!(
            ask(Ask::Begin {
                name: "inputs/dino/model.safetensors"
            }),
            (
                "POST",
                "/upload/storage/v1/b/my-bucket/o?uploadType=resumable&name=mp%2Finputs%2Fdino%2Fmodel.safetensors"
                    .into()
            )
        );
        assert_eq!(
            ask(Ask::Inspect {
                name: "inputs/dino/config.json"
            }),
            (
                "GET",
                "/storage/v1/b/my-bucket/o/mp%2Finputs%2Fdino%2Fconfig.json?fields=size%2Cmetadata".into()
            )
        );
        for bad in [
            "inputs",
            "inputs/../x",
            "inputs/a/b/c/d",
            "inputs/.hidden",
            "inputs/a b",
        ] {
            assert!(shape("my-bucket", "mp", Ask::Begin { name: bad }).is_err(), "{bad:?}");
        }
        let total = 20 * 1024 * 1024 + 5;
        assert_eq!(
            content_range(Some((0, CHUNK)), total).unwrap(),
            "bytes 0-8388607/20971525"
        );
        assert_eq!(
            content_range(Some((2 * CHUNK as u64, 4 * 1024 * 1024 + 5)), total).unwrap(),
            "bytes 16777216-20971524/20971525"
        );
        assert_eq!(content_range(None, total).unwrap(), "bytes */20971525");
        // A short piece is only ever the last one, and none runs past the end.
        assert!(content_range(Some((0, 1000)), total).is_err());
        assert!(content_range(Some((total - 5, 6)), total).is_err());
        assert!(content_range(Some((0, 0)), total).is_err());
        assert_eq!(CHUNK % (256 * 1024), 0);
        assert_eq!(stored(None).unwrap(), 0);
        assert_eq!(stored(Some("bytes=0-8388607")).unwrap(), 8388608);
        assert!(stored(Some("bytes=5-9")).is_err());
        assert!(metadata_key("modelpnt-sha256") && !metadata_key("x: y") && !metadata_key(""));
        // A session is only ever this API's own address for this bucket.
        let local = Settings::from_pairs(&[
            ("GOOGLE_ACCESS_TOKEN", "fake"),
            ("MODELPNT_GOOGLE_STORAGE_API", "http://127.0.0.1:9"),
        ]);
        let bucket = Bucket::new(&local, "my-bucket", "mp").unwrap();
        assert!(
            bucket.session_ok("http://127.0.0.1:9/upload/storage/v1/b/my-bucket/o?uploadType=resumable&upload_id=abc")
        );
        for bad in [
            "http://127.0.0.1:9/upload/storage/v1/b/other-bucket/o?upload_id=abc",
            "http://127.0.0.1:10/upload/storage/v1/b/my-bucket/o?upload_id=abc",
            "https://example.com/upload/storage/v1/b/my-bucket/o?upload_id=abc",
            "http://127.0.0.1:9/upload/storage/v1/b/my-bucket/o?uploadType=resumable",
            "http://127.0.0.1:9@example.com/upload/storage/v1/b/my-bucket/o?upload_id=abc",
        ] {
            assert!(!bucket.session_ok(bad), "{bad}");
            assert!(bucket.upload_piece(bad, None, 5).is_err(), "{bad}");
        }
    }

    #[test]
    fn names_outside_the_layout_never_reach_a_url() {
        for bad in [
            "",
            "source",
            "other/x",
            "source/../queue/x",
            "tasks/t-1/../../x",
            "tasks//x",
            "tasks/t-1/artifacts/a/b",
            "tasks/.hidden",
            "source/a?alt=media",
            "source/a%2Fb",
            "source/a b",
            "/source/a",
            "source/a\n",
        ] {
            assert!(shape("my-bucket", "mp", Ask::Read { name: bad }).is_err(), "{bad:?}");
            assert!(
                shape(
                    "my-bucket",
                    "mp",
                    Ask::Put {
                        name: bad,
                        create_only: false
                    }
                )
                .is_err(),
                "{bad:?}"
            );
            assert!(shape("my-bucket", "mp", Ask::Delete { name: bad }).is_err(), "{bad:?}");
        }
        // A run's output folder is read and listed, never written.
        assert!(shape("my-bucket", "mp", Ask::Read { name: "out/video.mp4" }).is_ok());
        assert!(
            shape(
                "my-bucket",
                "mp",
                Ask::List {
                    folder: "out",
                    page: None
                }
            )
            .is_ok()
        );
        for name in ["out/video.mp4", "out/../inputs/x", "out"] {
            let put = Ask::Put {
                name,
                create_only: false,
            };
            assert!(shape("my-bucket", "mp", put).is_err(), "{name:?}");
            assert!(shape("my-bucket", "mp", Ask::Delete { name }).is_err(), "{name:?}");
        }
        assert!(
            shape(
                "my-bucket",
                "mp",
                Ask::Read {
                    name: "out/../inputs/x"
                }
            )
            .is_err()
        );
        let (method, path) = shape("my-bucket", "art/p", Ask::RunStatus { folder: "out" }).unwrap();
        assert_eq!(
            (method, path.as_str()),
            ("GET", "/storage/v1/b/my-bucket/o/art%2Fp%2Fout%2Fstatus.json?alt=media")
        );
        for folder in ["", "inputs", "out/..", "../out", "tasks"] {
            assert!(
                shape("my-bucket", "mp", Ask::RunStatus { folder }).is_err(),
                "{folder:?}"
            );
        }
        for folder in ["", "..", "queue/..", "other", "queue/w1/"] {
            assert!(
                shape("my-bucket", "mp", Ask::List { folder, page: None }).is_err(),
                "{folder:?}"
            );
        }
        for (bucket, prefix) in [
            ("b", "mp"),
            ("My-Bucket", "mp"),
            ("a/b", "mp"),
            ("bucket?x", "mp"),
            ("-bucket", "mp"),
            ("my-bucket", ""),
            ("my-bucket", "../mp"),
            ("my-bucket", "mp/"),
            ("my-bucket", "m p"),
        ] {
            assert!(
                shape(bucket, prefix, Ask::Read { name: "source/a" }).is_err(),
                "{bucket} {prefix}"
            );
        }
    }

    #[test]
    fn the_shared_folder_holds_content_addressed_files_and_nothing_else() {
        let sha = "ab".repeat(32);
        let name = format!("sync/files/{sha}");
        // Outside any prefix: the object is named as it is.
        assert_eq!(
            shape("my-bucket", "", Ask::Read { name: &name }).unwrap(),
            (
                "GET",
                format!("/storage/v1/b/my-bucket/o/sync%2Ffiles%2F{sha}?alt=media")
            )
        );
        assert_eq!(
            shape(
                "my-bucket",
                "",
                Ask::Put {
                    name: &name,
                    create_only: false
                }
            )
            .unwrap()
            .1,
            format!("/upload/storage/v1/b/my-bucket/o?uploadType=media&name=sync%2Ffiles%2F{sha}")
        );
        assert_eq!(
            shape(
                "my-bucket",
                "",
                Ask::List {
                    folder: SHARED_FILES,
                    page: None
                }
            )
            .unwrap()
            .1,
            "/storage/v1/b/my-bucket/o?prefix=sync%2Ffiles%2F&maxResults=1000&fields=items%28name%29%2CnextPageToken"
        );
        // Nothing but a SHA-256 under sync/files, and nothing is deleted or listed elsewhere.
        for bad in [
            "sync/files/abc".to_string(),
            format!("sync/trees/{sha}.json"),
            format!("tasks/{sha}"),
            format!("sync/files/{}", "AB".repeat(32)),
            format!("sync/files/{sha}/x"),
        ] {
            assert!(shape("my-bucket", "", Ask::Read { name: &bad }).is_err(), "{bad}");
        }
        assert!(shape("my-bucket", "", Ask::Delete { name: &name }).is_err());
        assert!(
            shape(
                "my-bucket",
                "",
                Ask::List {
                    folder: "queue/w1",
                    page: None
                }
            )
            .is_err()
        );
        assert!(shape("my-bucket", "", Ask::Record).is_err());
        assert!(shape("my-bucket", "", Ask::RunStatus { folder: "out" }).is_err());
        // Under a prefix the same name is the prefix's own, as before.
        assert!(
            shape("my-bucket", "mp", Ask::Read { name: &name })
                .unwrap()
                .1
                .contains("mp%2Fsync%2Ffiles")
        );
    }

    #[test]
    fn many_requests_are_made_at_once_and_the_first_failure_is_the_answer() {
        let items: Vec<usize> = (0..100).collect();
        let running = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        let doubled = in_parallel(&items, |n| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(5));
            running.fetch_sub(1, Ordering::SeqCst);
            Ok(n * 2)
        })
        .unwrap();
        assert_eq!(
            doubled,
            items.iter().map(|n| n * 2).collect::<Vec<_>>(),
            "in the items' order"
        );
        let most = most.load(Ordering::SeqCst);
        assert!(most > 1 && most <= PARALLEL, "{most}");
        let failed = in_parallel(&items, |n| if *n == 40 { bail!("item 40") } else { Ok(*n) });
        assert_eq!(failed.unwrap_err().to_string(), "item 40");
        assert!(in_parallel(&Vec::<usize>::new(), |n| Ok(*n)).unwrap().is_empty());
    }

    #[test]
    fn the_token_comes_from_a_key_command_or_a_stand_in_on_this_machine() {
        // A token in the environment alone is never used against Google.
        let env_only = Settings::from_pairs(&[("GOOGLE_ACCESS_TOKEN", "fake")]);
        assert!(Bucket::new(&env_only, "my-bucket", "mp").is_err());
        let elsewhere = Settings::from_pairs(&[
            ("GOOGLE_ACCESS_TOKEN", "fake"),
            ("MODELPNT_GOOGLE_STORAGE_API", "https://example.com"),
        ]);
        assert!(Bucket::new(&elsewhere, "my-bucket", "mp").is_err());
        let local = Settings::from_pairs(&[
            ("GOOGLE_ACCESS_TOKEN", "fake"),
            ("MODELPNT_GOOGLE_STORAGE_API", "http://127.0.0.1:9"),
        ]);
        let bucket = Bucket::new(&local, "my-bucket", "mp").unwrap();
        assert_eq!(bucket.auth().unwrap(), "Bearer fake");
        assert!(Bucket::new(&local, "Bad Bucket", "mp").is_err());
    }
}
