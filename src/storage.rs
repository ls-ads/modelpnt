//! Cloud Storage, for the one bucket prefix a worker exchanges tasks
//! through. (docs/worker-protocol.md)
//!
//! Only the protocol's object names can be asked for: a name is checked
//! against the bucket layout before it reaches a URL. Error bodies are
//! never read: a failure is its status code and nothing else.
use std::{cell::OnceCell, io::Write, time::Duration};

use anyhow::{Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::{http, provider::query_value, settings::Settings};

const API: &str = "https://storage.googleapis.com";
/// Metadata and small JSON objects.
const QUICK: Duration = Duration::from_secs(60);
/// A source snapshot or an artifact, which can be hundreds of megabytes.
const BULK: Duration = Duration::from_secs(1800);
/// The most a `get` returns: the protocol's JSON objects and a log tail.
pub const MOST_SMALL: u64 = 4 * 1024 * 1024;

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
/// then plain parts. No part can be empty, hidden or `..`.
fn object_name(name: &str) -> bool {
    let mut parts = name.split('/');
    let top = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();
    ["source", "queue", "claimed", "tasks", "workers"].contains(&top)
        && !rest.is_empty()
        && rest.len() <= 3
        && rest.iter().all(|p| part(p))
        && name.len() <= 512
}

/// What a request does, before it is a method and a URL.
#[derive(Clone, Copy, Debug)]
enum Ask<'a> {
    Put { name: &'a str, create_only: bool },
    Read { name: &'a str },
    Describe { name: &'a str },
    List { folder: &'a str, page: Option<&'a str> },
    Delete { name: &'a str },
}

/// The method and the path with its query for a request, refused unless
/// every name in it is one the layout has.
fn shape(bucket: &str, prefix: &str, ask: Ask) -> Result<(&'static str, String)> {
    ensure!(
        bucket_name(bucket) && prefix_name(prefix),
        "invalid Cloud Storage bucket or prefix"
    );
    let full = |name: &str| -> Result<String> {
        ensure!(object_name(name), "invalid Cloud Storage object name");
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
        Ask::Read { name } => ("GET", format!("{objects}/{}?alt=media", full(name)?)),
        Ask::Describe { name } => ("GET", format!("{objects}/{}?fields=size", full(name)?)),
        Ask::Delete { name } => ("DELETE", format!("{objects}/{}", full(name)?)),
        Ask::List { folder, page } => {
            ensure!(object_name(&format!("{folder}/x")), "invalid Cloud Storage folder");
            let mut path = format!(
                "{objects}?prefix={}&maxResults=1000&fields={}",
                query_value(&format!("{prefix}/{folder}/")),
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
    token: OnceCell<String>,
    agent: ureq::Agent,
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
        let (base, agent, stand_in_token) = match settings.get("MODELPNT_GOOGLE_STORAGE_API") {
            None => (API.to_string(), http::remote(QUICK), None),
            Some(url) => (
                crate::provider::loopback_base(url, "MODELPNT_GOOGLE_STORAGE_API")?,
                http::loopback(QUICK),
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
            token: OnceCell::new(),
            agent,
        })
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
                .content_type("application/octet-stream")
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

impl Store for Bucket {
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
        let lead = format!("{}/", self.prefix);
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
                    && object_name(name)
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
            assert!(object_name(name), "{name} is not in the layout");
            Ok(self.objects.borrow().get(name).map(|bytes| match tail {
                Some(n) if (bytes.len() as u64) > n => bytes[bytes.len() - n as usize..].to_vec(),
                _ => bytes.clone(),
            }))
        }

        fn exists(&self, name: &str) -> Result<bool> {
            Ok(self.objects.borrow().contains_key(name))
        }

        fn list(&self, folder: &str) -> Result<Vec<String>> {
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
