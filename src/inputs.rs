//! Staging a batch recipe's pinned inputs. (docs/cloud-art.md)
//!
//! A recipe's `[fetch]` section names files on Hugging Face, each at one
//! full commit and with the hash its bytes must have. modelpnt downloads
//! them on the person's own machine with the person's key, checks them, and
//! puts them under `gs://BUCKET/PREFIX/inputs/`, where the run reads them.
//! The key never reaches the runtime.
//!
//! A file goes through this machine's disk: it is downloaded into the
//! per-user data folder, hashed there, and only then uploaded, so nothing
//! that fails its pin is ever sent. The upload is a resumable session in
//! fixed pieces, and the verified SHA-256 is written as the object's
//! metadata, which is how a later run knows to skip it. The local copy is
//! removed once the object is confirmed.
//!
//! Both halves resume. A call works until its time is up and then says
//! `done: false`; the next call continues the download from the bytes on
//! disk and the upload from the bytes Cloud Storage holds. The address of
//! an upload session lets its holder finish that upload, so it is kept in
//! a file beside the partial download and never in the ledger or a result.
use std::{
    cell::Cell,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    huggingface::{self, Hub, Opened},
    install::For,
    ops::Ops,
    recipe::{self, BatchRecipe, Fetch},
    settings::Settings,
    storage::{self, Bucket, Sent, Store},
};

/// How long one call from an agent may work before it answers. MCP calls
/// stay short; the agent calls again and the work resumes.
pub const AGENT_TIME: Duration = Duration::from_secs(40);
/// A person at the command line waits for the whole thing.
pub const PERSON_TIME: Duration = Duration::from_secs(24 * 3600);

/// How long a call may work, by who is waiting for it.
pub fn time_for(reader: For) -> Duration {
    match reader {
        For::Agent => AGENT_TIME,
        For::Person { .. } => PERSON_TIME,
    }
}

/// Object metadata written at upload: what the bytes were verified to be.
const SHA256_KEY: &str = "modelpnt-sha256";
const BLOB_KEY: &str = "modelpnt-git-blob";
/// Bytes read from the download between looks at the clock.
const READ: usize = 64 * 1024;
/// Attempts at a download that may add nothing before it is called stalled.
const IDLE_TRIES: u32 = 3;

/// SHA-1, only to compute a Git blob id: the pin Hugging Face lists for a
/// small file. Written here because the one other hash this crate links is
/// SHA-256 and a pin already verified should not need a new dependency.
/// Checked against the standard's test vectors below.
struct Sha1 {
    state: [u32; 5],
    block: Vec<u8>,
    len: u64,
}

impl Sha1 {
    fn new() -> Sha1 {
        Sha1 {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0],
            block: Vec::with_capacity(64),
            len: 0,
        }
    }

    fn compress(&mut self, block: &[u8]) {
        let mut w = [0u32; 80];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let at = 4 * i;
            *slot = u32::from_be_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = self.state;
        for (i, word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(*word);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, next);
        }
        for (slot, value) in self.state.iter_mut().zip([a, b, c, d, e]) {
            *slot = slot.wrapping_add(value);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        while !data.is_empty() {
            let take = (64 - self.block.len()).min(data.len());
            self.block.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.block.len() == 64 {
                let block = std::mem::take(&mut self.block);
                self.compress(&block);
                self.block = block;
                self.block.clear();
            }
        }
    }

    fn hex(mut self) -> String {
        let bits = self.len * 8;
        self.update(&[0x80]);
        while self.block.len() != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        self.state.iter().map(|word| format!("{word:08x}")).collect()
    }
}

/// What a file on disk hashes to: its size, its SHA-256 and, when asked,
/// its Git blob id (SHA-1 of `blob <size>\0` and the bytes).
pub(crate) fn digests(path: &PathBuf, with_blob: bool) -> Result<(u64, String, Option<String>)> {
    let mut source = File::open(path).context("cannot read the downloaded file")?;
    let size = source.metadata().context("cannot read the downloaded file")?.len();
    let mut sha256 = Sha256::new();
    let mut blob = with_blob.then(|| {
        let mut hash = Sha1::new();
        hash.update(format!("blob {size}\0").as_bytes());
        hash
    });
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut seen = 0u64;
    loop {
        let n = source.read(&mut buffer).context("cannot read the downloaded file")?;
        if n == 0 {
            break;
        }
        seen += n as u64;
        sha256.update(&buffer[..n]);
        if let Some(hash) = blob.as_mut() {
            hash.update(&buffer[..n]);
        }
    }
    ensure!(seen == size, "the downloaded file changed while it was read");
    Ok((size, format!("{:x}", sha256.finalize()), blob.map(Sha1::hex)))
}

/// How long a call has left, or in tests how many steps: a step is one
/// read of the download or one piece of the upload.
pub struct Budget {
    until: Instant,
    steps: Cell<Option<u32>>,
}

impl Budget {
    pub fn time(time: Duration) -> Budget {
        Budget {
            until: Instant::now() + time,
            steps: Cell::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn steps(steps: u32) -> Budget {
        Budget {
            until: Instant::now() + PERSON_TIME,
            steps: Cell::new(Some(steps)),
        }
    }

    /// Count one step, and say whether the call should now answer.
    fn spent(&self) -> bool {
        if let Some(left) = self.steps.get() {
            self.steps.set(Some(left.saturating_sub(1)));
            return left <= 1;
        }
        Instant::now() >= self.until
    }
}

/// What the bucket holds for a declared file.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// There, with metadata that matches every pin the recipe states.
    Verified,
    /// There, but not recorded as verified: staged by hand, or stale.
    Unverified,
    Missing,
}

impl Held {
    fn word(self) -> &'static str {
        match self {
            Held::Verified => "verified",
            Held::Unverified => "unverified",
            Held::Missing => "missing",
        }
    }
}

/// The object a declared file is staged as, under the run's prefix.
fn object(file: &Fetch) -> String {
    format!("inputs/{}", file.input)
}

fn held(bucket: &Bucket, file: &Fetch) -> Result<(Held, Option<u64>)> {
    let Some(described) = bucket.describe(&object(file))? else {
        return Ok((Held::Missing, None));
    };
    let recorded =
        |key: &str, pin: &Option<String>| pin.as_ref().is_none_or(|pin| described.metadata.get(key) == Some(pin));
    let verified = recorded(SHA256_KEY, &file.sha256) && recorded(BLOB_KEY, &file.blob);
    Ok((
        if verified { Held::Verified } else { Held::Unverified },
        Some(described.size),
    ))
}

/// A recipe's declared files and what the bucket holds for each, read
/// before anything is spent.
pub struct Survey {
    recipe: String,
    bucket_name: String,
    prefix: String,
    bucket: Bucket,
    files: Vec<(Fetch, Held, Option<u64>)>,
}

impl Survey {
    /// Whether any declared file still has to be downloaded and staged.
    pub fn pending(&self) -> bool {
        self.files.iter().any(|(_, held, _)| *held != Held::Verified)
    }

    /// A remote receiver still checks the exact bytes against the recipe.
    pub(crate) fn verified_size(&self, name: &str) -> Option<u64> {
        self.files
            .iter()
            .find(|(file, held, _)| file.input == name && *held == Held::Verified)
            .and_then(|(_, _, size)| *size)
    }

    /// Each declared file, where it comes from and what the bucket holds.
    fn listing(&self) -> Vec<Value> {
        self.files
            .iter()
            .map(|(file, held, bytes)| {
                json!({
                    "input": file.input, "repo": file.repo, "revision": file.revision, "path": file.path,
                    "pinned_by": match (&file.sha256, &file.blob) {
                        (Some(_), Some(_)) => "sha256 and git blob",
                        (Some(_), None) => "sha256",
                        _ => "git blob",
                    },
                    "source": huggingface::repository_page(&file.repo),
                    "state": held.word(),
                    "bytes": if *held == Held::Verified { *bytes } else { None },
                })
            })
            .collect()
    }
}

/// Look at the bucket for a recipe's declared files. Refuses, before any
/// download or runtime, when a file still has to be staged and no Hugging
/// Face key is configured.
pub fn survey(settings: &Settings, recipe: &BatchRecipe, bucket: &str, prefix: &str) -> Result<Survey> {
    let survey = look(settings, recipe, bucket, prefix)?;
    if survey.pending() && !huggingface::key_configured(settings) {
        return Err(huggingface::key_missing());
    }
    Ok(survey)
}

fn look(settings: &Settings, recipe: &BatchRecipe, bucket_name: &str, prefix: &str) -> Result<Survey> {
    let bucket = Bucket::new(settings, bucket_name, prefix)?;
    let mut files = Vec::new();
    for file in &recipe.fetch {
        let (state, bytes) = held(&bucket, file)?;
        files.push((file.clone(), state, bytes));
    }
    Ok(Survey {
        recipe: recipe.name.clone(),
        bucket_name: bucket_name.to_string(),
        prefix: prefix.to_string(),
        bucket,
        files,
    })
}

/// Where a file waits on this machine between download and upload.
struct Local {
    /// Bytes downloaded so far.
    part: PathBuf,
    /// The whole file, once it has matched its pin.
    whole: PathBuf,
    /// The open upload session, with the place it uploads to.
    session: PathBuf,
}

fn local(file: &Fetch) -> Result<Local> {
    let folder = crate::folders::data_dir()
        .context("there is no per-user data folder to download into")?
        .join("staging");
    fs::create_dir_all(&folder).context("cannot make the staging folder")?;
    // Named by everything that decides the bytes, so a changed pin never
    // resumes another pin's download.
    let identity = format!(
        "{}\n{}\n{}\n{}\n{}",
        file.repo,
        file.revision,
        file.path,
        file.sha256.as_deref().unwrap_or_default(),
        file.blob.as_deref().unwrap_or_default()
    );
    let name = format!("{:x}", Sha256::digest(identity.as_bytes()));
    let at = |end: &str| folder.join(format!("{}.{end}", &name[..32]));
    Ok(Local {
        part: at("part"),
        whole: at("whole"),
        session: at("session"),
    })
}

impl Local {
    fn clear(&self) {
        for path in [&self.part, &self.whole, &self.session] {
            let _ = fs::remove_file(path);
        }
    }
}

/// One declared file's progress, for the result.
struct Progress {
    state: &'static str,
    bytes: Option<u64>,
    downloaded: Option<u64>,
    uploaded: Option<u64>,
}

impl Progress {
    fn json(&self, file: &Fetch) -> Value {
        json!({"input": file.input, "repo": file.repo, "revision": file.revision, "path": file.path,
               "state": self.state, "bytes": self.bytes, "downloaded_bytes": self.downloaded,
               "uploaded_bytes": self.uploaded})
    }
}

struct Stager<'a> {
    ops: &'a Ops,
    survey: &'a Survey,
    hub: Hub,
    budget: &'a Budget,
    /// The size of an upload's pieces: `storage::CHUNK` outside tests.
    chunk: usize,
}

impl Stager<'_> {
    /// Between steps: whether this call's time is up. Ctrl-C ends the work
    /// here too, with what is on disk kept for the next run.
    fn pause(&self) -> Result<bool> {
        ensure!(
            !crate::interrupt::requested(),
            "staging interrupted: run it again and it resumes"
        );
        Ok(self.budget.spent())
    }

    /// Download what is not on disk yet, resuming from what is. True once
    /// the whole file is there and matches its pin.
    fn download(&self, file: &Fetch, local: &Local, progress: &mut Progress) -> Result<bool> {
        if local.whole.is_file() {
            return Ok(true);
        }
        let mut idle = 0;
        loop {
            let have = fs::metadata(&local.part).map_or(0, |m| m.len());
            progress.downloaded = Some(have);
            let mut download = match self.hub.open(file, have)? {
                Opened::Bytes(download) => download,
                // Nothing lies past what is on disk: it is all there.
                Opened::PastEnd if have > 0 => break,
                Opened::PastEnd => bail!("{}: Hugging Face sent an empty file", file.input),
            };
            progress.bytes = download.total;
            let mut target = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&local.part)
                .context("cannot write the download")?;
            // A server that ignored the range sent the file from its start.
            if download.start == 0 && have > 0 {
                target.set_len(0).context("cannot write the download")?;
            }
            let mut got = if download.start == 0 { 0 } else { have };
            let before = got;
            let mut reader = download.reader();
            let mut buffer = vec![0u8; READ];
            let ended = loop {
                // Fill the buffer, so a step is the same size on any line.
                let (mut filled, mut end) = (0, None);
                while filled < buffer.len() && end.is_none() {
                    match reader.read(&mut buffer[filled..]) {
                        Ok(0) => end = Some(true),
                        Ok(n) => filled += n,
                        // A dropped or silent connection: keep what
                        // arrived and resume from there.
                        Err(_) => end = Some(false),
                    }
                }
                target
                    .write_all(&buffer[..filled])
                    .context("cannot write the download")?;
                got += filled as u64;
                progress.downloaded = Some(got);
                if let Some(ended) = end {
                    break ended;
                }
                if self.pause()? {
                    return Ok(false);
                }
            };
            drop(reader);
            if ended && download.total.is_none_or(|total| got == total) {
                break;
            }
            idle = if got > before { 0 } else { idle + 1 };
            ensure!(
                idle < IDLE_TRIES,
                "{}: the download from Hugging Face stalled; run this again to resume it",
                file.input
            );
            if self.pause()? {
                return Ok(false);
            }
        }
        // Hashed before a byte is uploaded: a file that fails its pin is
        // removed and never reaches the bucket.
        let (size, sha256, blob) = digests(&local.part, file.blob.is_some())?;
        let matches =
            file.sha256.as_ref().is_none_or(|pin| *pin == sha256) && (file.blob.is_none() || file.blob == blob);
        if !matches || size == 0 {
            local.clear();
            bail!(
                "{}: what {} serves as {} at the pinned revision does not match the recipe's pin: nothing was staged",
                file.input,
                file.repo,
                file.path
            );
        }
        fs::rename(&local.part, &local.whole).context("cannot keep the verified download")?;
        Ok(true)
    }

    /// The upload session saved for this file and place, if it is still one.
    fn saved_session(&self, file: &Fetch, local: &Local, sha256: &str) -> Option<String> {
        let saved: Value = serde_json::from_slice(&fs::read(&local.session).ok()?).ok()?;
        let same = saved["bucket"] == self.survey.bucket_name.as_str()
            && saved["prefix"] == self.survey.prefix.as_str()
            && saved["input"] == file.input.as_str()
            && saved["sha256"] == sha256;
        let session = saved["session"].as_str()?;
        (same && self.survey.bucket.session_ok(session)).then(|| session.to_string())
    }

    /// Send the verified file in pieces, resuming a session a previous call
    /// opened. True once Cloud Storage holds it and says so.
    fn upload(&self, file: &Fetch, local: &Local, progress: &mut Progress) -> Result<bool> {
        let bucket = &self.survey.bucket;
        let name = object(file);
        // Hashed again on every call: what is sent is what was verified,
        // even if the file on disk was touched between calls.
        let (size, sha256, blob) = digests(&local.whole, file.blob.is_some())?;
        let matches =
            file.sha256.as_ref().is_none_or(|pin| *pin == sha256) && (file.blob.is_none() || file.blob == blob);
        if !matches {
            local.clear();
            bail!(
                "{}: the downloaded file no longer matches the recipe's pin: nothing was staged",
                file.input
            );
        }
        progress.bytes = Some(size);
        let mut sent = None;
        let mut session = None;
        if let Some(saved) = self.saved_session(file, local, &sha256) {
            match bucket.upload_piece(&saved, None, size)? {
                Sent::Gone => {}
                state => (sent, session) = (Some(state), Some(saved)),
            }
        }
        let session = match session {
            Some(session) => session,
            None => {
                let mut metadata = vec![(SHA256_KEY, sha256.as_str())];
                if let Some(blob) = &blob {
                    metadata.push((BLOB_KEY, blob.as_str()));
                }
                let session = bucket.begin_upload(&name, &metadata)?;
                let saved = json!({"bucket": self.survey.bucket_name, "prefix": self.survey.prefix,
                    "input": file.input, "sha256": sha256, "session": session});
                fs::write(&local.session, saved.to_string()).context("cannot keep the upload session")?;
                sent = Some(Sent::Upto(0));
                session
            }
        };
        let mut source = File::open(&local.whole).context("cannot read the downloaded file")?;
        let mut buffer = vec![0u8; self.chunk.min(size as usize)];
        let mut state = sent.expect("set with the session");
        loop {
            let offset = match state {
                Sent::Done(_) => break,
                Sent::Gone => {
                    // Forgotten here too, so the next call opens another.
                    let _ = fs::remove_file(&local.session);
                    bail!("{}: the upload session ended early; run this again", file.input)
                }
                Sent::Upto(offset) => offset,
            };
            progress.uploaded = Some(offset);
            ensure!(offset < size, "{}: Cloud Storage holds more than was sent", file.input);
            let len = buffer.len().min((size - offset) as usize);
            source
                .seek(SeekFrom::Start(offset))
                .and_then(|_| source.read_exact(&mut buffer[..len]))
                .context("cannot read the downloaded file")?;
            state = bucket.upload_piece(&session, Some((offset, &buffer[..len])), size)?;
            if let Sent::Upto(now) = state {
                ensure!(
                    now > offset,
                    "{}: the upload is not advancing; run this again",
                    file.input
                );
                progress.uploaded = Some(now);
                if self.pause()? {
                    return Ok(false);
                }
            }
        }
        // Believe the bucket, not the request: the object must be the size
        // that was sent and carry the hash it was verified by.
        let described = bucket.describe(&name)?;
        let ok = described
            .as_ref()
            .is_some_and(|d| d.size == size && d.metadata.get(SHA256_KEY) == Some(&sha256));
        if !ok {
            bucket.delete(&name)?;
            let _ = fs::remove_file(&local.session);
            bail!(
                "{}: Cloud Storage does not hold what was sent: the object was deleted and nothing unverified is \
                 left in inputs/",
                file.input
            );
        }
        progress.uploaded = Some(size);
        // No key, no account: what was staged, from where, and how much.
        self.ops.ledger.record(
            &self.ops.actor,
            None,
            "add_input",
            "ok",
            json!({"recipe": self.survey.recipe, "bucket": self.survey.bucket_name, "prefix": self.survey.prefix,
                   "input": file.input, "repo": file.repo, "revision": file.revision, "path": file.path,
                   "bytes": size, "sha256": sha256}),
        )?;
        local.clear();
        Ok(true)
    }

    fn file(&self, file: &Fetch, progress: &mut Progress) -> Result<bool> {
        let local = local(file)?;
        progress.state = "downloading";
        if !self.download(file, &local, progress)? {
            return Ok(false);
        }
        progress.state = "uploading";
        if !self.upload(file, &local, progress)? {
            return Ok(false);
        }
        progress.state = "staged";
        Ok(true)
    }
}

/// Stage every declared file the survey found not verified, until done or
/// the budget is spent. The result says which, and `done`.
pub fn stage(ops: &Ops, survey: &Survey, budget: &Budget) -> Result<Value> {
    stage_in(ops, survey, budget, storage::CHUNK)
}

fn stage_in(ops: &Ops, survey: &Survey, budget: &Budget, chunk: usize) -> Result<Value> {
    let mut files = Vec::new();
    let mut done = true;
    let mut stager = None;
    for (file, held, bytes) in &survey.files {
        let mut progress = Progress {
            state: "already_verified",
            bytes: *bytes,
            downloaded: None,
            uploaded: None,
        };
        if *held != Held::Verified {
            progress.bytes = None;
            if !done {
                // An earlier file used the time this call had.
                progress.state = "waiting";
            } else {
                if stager.is_none() {
                    stager = Some(Stager {
                        ops,
                        survey,
                        hub: Hub::new(&ops.settings)?,
                        budget,
                        chunk,
                    });
                }
                done = stager.as_ref().expect("made above").file(file, &mut progress)?;
            }
        }
        files.push(progress.json(file));
    }
    let mut result = json!({"recipe": survey.recipe, "bucket": survey.bucket_name, "prefix": survey.prefix,
        "done": done, "files": files});
    if !done {
        result["next"] = json!("not finished: call again with the same arguments and it resumes where it stopped");
    }
    Ok(result)
}

/// What staging would do, for a plan: each declared file with what the
/// bucket holds, and whether a key is there to download the rest with.
/// Sizes are asked of Hugging Face only for files still to be staged.
pub fn plan_for(settings: &Settings, recipe: &BatchRecipe, bucket: &str, prefix: &str) -> Result<Value> {
    let survey = look(settings, recipe, bucket, prefix)?;
    let key = huggingface::key_configured(settings);
    let hub = (key && survey.pending()).then(|| Hub::new(settings)).transpose()?;
    let mut files = survey.listing();
    let mut total = Some(0u64);
    for ((file, held, _), listed) in survey.files.iter().zip(&mut files) {
        if *held == Held::Verified {
            continue;
        }
        match hub.as_ref().map(|hub| hub.size(file)) {
            Some(Ok(Some(bytes))) => {
                listed["bytes"] = json!(bytes);
                total = total.map(|sum| sum + bytes);
            }
            // A refusal is worth knowing before anything is spent: access
            // not granted, or a pin that names no file.
            Some(Err(error)) => {
                listed["problem"] = json!(if error.is::<crate::settings::KeyProblem>() {
                    "Hugging Face did not accept the configured key".to_string()
                } else {
                    format!("{error:#}")
                });
                total = None;
            }
            _ => total = None,
        }
    }
    let to_stage = survey
        .files
        .iter()
        .filter(|(_, held, _)| *held != Held::Verified)
        .count();
    let own: Vec<&String> = recipe
        .inputs
        .iter()
        .filter(|input| recipe.fetch.iter().all(|file| file.input != **input))
        .collect();
    Ok(json!({
        "recipe": recipe.name, "bucket": bucket, "prefix": prefix,
        "key_configured": key,
        "files": files,
        "to_stage": to_stage,
        "bytes_to_stage": if to_stage > 0 { total } else { None },
        "own_inputs": own,
        "note": if recipe.fetch.is_empty() {
            "this recipe declares no files to download: stage its inputs yourself"
        } else {
            "own_inputs are yours to upload; the files listed are downloaded on this machine and never by the runtime"
        },
    }))
}

/// `plan_input` and `add_input`.
pub fn call(ops: &Ops, tool: &str, args: &Value, reader: For) -> Result<Value> {
    let text = |name: &str| args[name].as_str().unwrap_or_default();
    let (recipe, _) = recipe::load_batch(text("recipe"))?;
    let (bucket, prefix) = (text("bucket"), text("prefix"));
    match tool {
        "plan_input" => plan_for(&ops.settings, &recipe, bucket, prefix),
        "add_input" => {
            ensure!(
                !recipe.fetch.is_empty(),
                "recipe {} declares no files to download: stage its inputs yourself",
                recipe.name
            );
            let survey = survey(&ops.settings, &recipe, bucket, prefix)?;
            stage(ops, &survey, &Budget::time(time_for(reader)))
        }
        other => Err(anyhow!("unknown input operation `{other}`")),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::standin::{self, BucketState, Reply, Request};
    use std::sync::{Arc, Mutex};

    pub(crate) const TOKEN: &str = "hf_sentinel_token_never_to_be_seen";
    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    /// Small pieces, so a test file a megabyte long takes several.
    const PIECE: usize = 256 * 1024;

    #[test]
    fn sha1_matches_the_standards_vectors_and_gits_blob_ids() {
        let hex = |data: &[u8]| {
            let mut hash = Sha1::new();
            hash.update(data);
            hash.hex()
        };
        assert_eq!(hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(hex(&vec![b'a'; 1_000_000]), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
        // Fed a byte at a time, across block edges.
        let mut hash = Sha1::new();
        for byte in [b'a'; 200] {
            hash.update(&[byte]);
        }
        assert_eq!(hash.hex(), hex(&[b'a'; 200]));
        // `git hash-object` of an empty file, and of "hello\n".
        let folder = crate::folders::data_dir().unwrap().join("sha1-test");
        fs::create_dir_all(&folder).unwrap();
        for (bytes, id) in [
            (&b""[..], "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
            (&b"hello\n"[..], "ce013625030ba8dba906f756967f9e9ca394464a"),
        ] {
            let path = folder.join(format!("blob-{}", bytes.len()));
            fs::write(&path, bytes).unwrap();
            let (size, _, blob) = digests(&path, true).unwrap();
            assert_eq!((size, blob.as_deref()), (bytes.len() as u64, Some(id)));
        }
    }

    fn git_blob(bytes: &[u8]) -> String {
        let mut hash = Sha1::new();
        hash.update(format!("blob {}\0", bytes.len()).as_bytes());
        hash.update(bytes);
        hash.hex()
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// Bytes no two tests share, so no two share a file on disk.
    fn weights(tag: &str, len: usize) -> Vec<u8> {
        tag.bytes().cycle().take(len).collect()
    }

    /// A recipe file declaring two files of `repo`: weights by SHA-256 and
    /// a config by Git blob id.
    pub(crate) fn recipe_file(tag: &str, weights_pin: &str, config_pin: &str) -> String {
        let folder = crate::folders::data_dir().unwrap().join(format!("recipe-{tag}"));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("run.py"), "print('run')\n").unwrap();
        let text = format!(
            "[recipe]\nkind = batch\nname = demo\nmodel_id = demo\ncheckpoint = owner/model\nrevision = {REVISION}\n\
             [batch]\nentry = run.py\ninputs = source.png, w/model.bin, w/config.json\n\
             outputs = result.json\nmin_vram_gb = 16\naccelerators = A100, L4\nlicence = MIT\n\
             licence_url = https://example.test/licence\noutput_use = releasable\ngated = owner/gated\n\
             [fetch]\nw/model.bin = owner/gated {REVISION} model.bin sha256:{weights_pin}\n\
             w/config.json = owner/gated {REVISION} config.json blob:{config_pin}\n"
        );
        let path = folder.join("recipe.ini");
        fs::write(&path, text).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// Hugging Face and its download host, on this machine: the weights are
    /// redirected to the second host, the config is served directly. Gives
    /// Hugging Face's origin and everything both were asked.
    pub(crate) fn hugging_face(model: Vec<u8>, config: Vec<u8>) -> (String, standin::Seen, standin::Seen) {
        let ranged =
            |bytes: &[u8], request: &Request| match request.header("range").and_then(|r| r.strip_prefix("bytes=")) {
                Some(range) => {
                    let from: usize = range.trim_end_matches('-').parse().unwrap();
                    if from >= bytes.len() {
                        return Reply::new(416);
                    }
                    Reply::new(206)
                        .header(
                            "Content-Range",
                            &format!("bytes {from}-{}/{}", bytes.len() - 1, bytes.len()),
                        )
                        .body(&bytes[from..])
                }
                None => Reply::new(200).body(bytes),
            };
        let (cdn, cdn_seen) = standin::serve(move |request: &Request| ranged(&model, request));
        let (hf, hf_seen) = standin::serve(move |request: &Request| {
            if request.header("authorization") != Some(&format!("Bearer {TOKEN}")) {
                return Reply::new(401);
            }
            if request.path.ends_with("/model.bin") {
                Reply::new(302)
                    .header("Location", &format!("{cdn}/signed/model.bin?sig=1"))
                    .header("X-Linked-Size", "1000000")
            } else if request.path.ends_with("/config.json") {
                ranged(&config, request)
            } else {
                Reply::new(404)
            }
        });
        (hf, hf_seen, cdn_seen)
    }

    pub(crate) fn ops(settings: &[(&str, &str)]) -> Ops {
        Ops {
            settings: Settings::from_pairs(settings),
            ledger: crate::ledger::Ledger::in_memory().unwrap(),
            actor: "mcp:test".into(),
            recipe: None,
            db_path: "unused.sqlite3".into(),
        }
    }

    pub(crate) struct World {
        pub ops: Ops,
        pub recipe: BatchRecipe,
        pub path: String,
        pub store: Arc<Mutex<BucketState>>,
        pub hf_seen: standin::Seen,
        pub cdn_seen: standin::Seen,
        pub model: Vec<u8>,
        pub config: Vec<u8>,
    }

    /// Record a declared file in a stand-in bucket as an earlier, verified
    /// staging would have left it.
    pub(crate) fn mark_verified(store: &Mutex<BucketState>, prefix: &str, file: &Fetch, bytes: &[u8]) {
        let mut metadata = Vec::new();
        if let Some(pin) = &file.sha256 {
            metadata.push((SHA256_KEY, pin.as_str()));
        }
        if let Some(pin) = &file.blob {
            metadata.push((BLOB_KEY, pin.as_str()));
        }
        store
            .lock()
            .unwrap()
            .stage(&format!("{prefix}/inputs/{}", file.input), bytes, &metadata);
    }

    /// Everything on this machine: a recipe, Hugging Face, its download
    /// host and a bucket. `served` is what the download host sends for the
    /// weights; the recipe pins `model`.
    fn world(tag: &str, served: Option<Vec<u8>>, key: bool) -> World {
        world_with(tag, served, key, &[])
    }

    pub(crate) fn world_with(tag: &str, served: Option<Vec<u8>>, key: bool, more: &[(&str, &str)]) -> World {
        let model = weights(tag, 1_000_000);
        let config = format!("{{\"model\": \"{tag}\"}}").into_bytes();
        let path = recipe_file(tag, &sha256(&model), &git_blob(&config));
        let (hf, hf_seen, cdn_seen) = hugging_face(served.unwrap_or_else(|| model.clone()), config.clone());
        let (gcs, store) = standin::bucket();
        let mut settings = vec![
            ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
            ("MODELPNT_GOOGLE_STORAGE_API", gcs.as_str()),
            ("MODELPNT_HUGGINGFACE_API", hf.as_str()),
        ];
        if key {
            settings.push(("HF_TOKEN", TOKEN));
        }
        settings.extend_from_slice(more);
        World {
            ops: ops(&settings),
            recipe: recipe::load_batch(&path).unwrap().0,
            path,
            store,
            hf_seen,
            cdn_seen,
            model,
            config,
        }
    }

    #[test]
    fn direct_download_sizes_require_matching_staged_metadata() {
        let w = world("direct-size", None, false);
        let prefix = "art/stump-01";
        let inspect = || look(&w.ops.settings, &w.recipe, "art-bucket", prefix).unwrap();
        let input = "w/model.bin";
        assert_eq!(inspect().verified_size(input), None);
        w.store
            .lock()
            .unwrap()
            .stage("art/stump-01/inputs/w/model.bin", &w.model, &[]);
        assert_eq!(inspect().verified_size(input), None);
        let file = w.recipe.fetch.iter().find(|f| f.input == input).unwrap();
        mark_verified(&w.store, prefix, file, &w.model);
        assert_eq!(inspect().verified_size(input), Some(w.model.len() as u64));
        assert_eq!(inspect().verified_size("missing"), None);
        assert!(w.hf_seen.lock().unwrap().is_empty());
        assert!(w.cdn_seen.lock().unwrap().is_empty());
    }

    impl World {
        fn add(&self, budget: &Budget) -> Result<Value> {
            let survey = survey(&self.ops.settings, &self.recipe, "art-bucket", "art/stump-01")?;
            stage_in(&self.ops, &survey, budget, PIECE)
        }

        fn args(&self) -> Value {
            json!({"recipe": self.path, "bucket": "art-bucket", "prefix": "art/stump-01"})
        }

        pub(crate) fn events(&self) -> Vec<Value> {
            self.ops.ledger.events(None, 100).unwrap()
        }

        fn leftovers(&self) -> Vec<PathBuf> {
            self.recipe
                .fetch
                .iter()
                .flat_map(|file| {
                    let local = local(file).unwrap();
                    [local.part, local.whole, local.session]
                })
                .filter(|path| path.exists())
                .collect()
        }
    }

    #[test]
    fn a_plan_lists_each_file_its_source_and_whether_it_is_staged() {
        let w = world("plan", None, true);
        let plan = call(&w.ops, "plan_input", &w.args(), For::Agent).unwrap();
        assert_eq!(plan["key_configured"], true);
        assert_eq!(plan["to_stage"], 2);
        assert_eq!(plan["own_inputs"], json!(["source.png"]));
        let files = plan["files"].as_array().unwrap();
        assert_eq!(files[0]["input"], "w/config.json");
        assert_eq!(files[0]["pinned_by"], "git blob");
        assert_eq!(files[0]["bytes"], w.config.len());
        assert_eq!(files[1]["input"], "w/model.bin");
        assert_eq!(files[1]["repo"], "owner/gated");
        assert_eq!(files[1]["revision"], REVISION);
        assert_eq!(files[1]["source"], "https://huggingface.co/owner/gated");
        assert_eq!(files[1]["state"], "missing");
        // The size of a large file comes from the redirect, not a download.
        assert_eq!(files[1]["bytes"], 1_000_000);
        assert_eq!(plan["bytes_to_stage"], 1_000_000 + w.config.len());
        assert!(w.cdn_seen.lock().unwrap().is_empty(), "a plan downloads nothing");
        assert!(w.hf_seen.lock().unwrap().iter().all(|r| r.method == "HEAD"));
        assert_eq!(w.store.lock().unwrap().count("POST"), 0);
        assert!(w.events().is_empty() && w.leftovers().is_empty());

        // Without a key the plan still answers, says so, and asks nothing
        // of Hugging Face. An object staged by hand is there but unverified.
        let w = world("plan-nokey", None, false);
        w.store
            .lock()
            .unwrap()
            .stage("art/stump-01/inputs/w/model.bin", b"by hand", &[]);
        let plan = call(&w.ops, "plan_input", &w.args(), For::Agent).unwrap();
        assert_eq!(plan["key_configured"], false);
        assert_eq!(plan["files"][1]["state"], "unverified");
        assert!(plan["bytes_to_stage"].is_null());
        assert!(w.hf_seen.lock().unwrap().is_empty());
        let text = plan.to_string();
        assert!(
            !text.contains("HF_TOKEN") && !text.contains("google-stand-in"),
            "{text}"
        );
    }

    #[test]
    fn files_are_downloaded_checked_and_uploaded_in_pieces_with_their_hash_recorded() {
        let w = world("whole", None, true);
        let result = w.add(&Budget::time(PERSON_TIME)).unwrap();
        assert_eq!(result["done"], true);
        assert_eq!(result["files"][0]["state"], "staged");
        assert_eq!(result["files"][1]["state"], "staged");
        assert_eq!(result["files"][1]["bytes"], 1_000_000);
        assert_eq!(result["files"][1]["uploaded_bytes"], 1_000_000);
        assert!(result.get("next").is_none());
        {
            let store = w.store.lock().unwrap();
            let (bytes, metadata) = &store.objects["art/stump-01/inputs/w/model.bin"];
            assert!(*bytes == w.model);
            assert_eq!(metadata[SHA256_KEY], sha256(&w.model));
            assert!(!metadata.contains_key(BLOB_KEY));
            let (bytes, metadata) = &store.objects["art/stump-01/inputs/w/config.json"];
            assert!(*bytes == w.config);
            assert_eq!(metadata[BLOB_KEY], git_blob(&w.config));
            assert_eq!(metadata[SHA256_KEY], sha256(&w.config));
            // One session per file; the megabyte goes in four fixed pieces.
            assert_eq!(
                store.count("POST /upload/storage/v1/b/art-bucket/o?uploadType=resumable"),
                2
            );
            let pieces: Vec<&String> = store.asked.iter().filter(|line| line.contains("bytes ")).collect();
            assert_eq!(
                pieces
                    .iter()
                    .map(|line| line.rsplit(' ').next().unwrap())
                    .collect::<Vec<_>>(),
                [
                    &format!("0-{}/{}", w.config.len() - 1, w.config.len())[..],
                    "0-262143/1000000",
                    "262144-524287/1000000",
                    "524288-786431/1000000",
                    "786432-999999/1000000"
                ]
            );
            assert!(store.header_values.iter().all(|value| !value.contains(TOKEN)));
        }
        // One ledger event per file: what, from where, how much. No key.
        let events = w.events();
        assert_eq!(events.len(), 2);
        let event = events.iter().find(|e| e["detail"]["input"] == "w/model.bin").unwrap();
        assert_eq!(event["kind"], "add_input");
        assert_eq!(event["detail"]["repo"], "owner/gated");
        assert_eq!(event["detail"]["revision"], REVISION);
        assert_eq!(event["detail"]["path"], "model.bin");
        assert_eq!(event["detail"]["bytes"], 1_000_000);
        assert!(w.leftovers().is_empty(), "the local copy is removed");

        // A second run finds both verified and asks Hugging Face nothing.
        let asked = w.hf_seen.lock().unwrap().len();
        let uploads = w.store.lock().unwrap().count("POST");
        let again = w.add(&Budget::time(PERSON_TIME)).unwrap();
        assert_eq!(again["done"], true);
        assert_eq!(again["files"][0]["state"], "already_verified");
        assert_eq!(again["files"][1]["state"], "already_verified");
        assert_eq!(again["files"][1]["bytes"], 1_000_000);
        assert_eq!(w.hf_seen.lock().unwrap().len(), asked);
        assert_eq!(w.store.lock().unwrap().count("POST"), uploads);
        assert_eq!(w.events().len(), 2);
    }

    #[test]
    fn a_file_that_fails_its_pin_is_never_uploaded() {
        let w = world("wrong", Some(weights("tampered", 1_000_000)), true);
        let error = format!("{:#}", w.add(&Budget::time(PERSON_TIME)).unwrap_err());
        assert!(
            error.contains("w/model.bin") && error.contains("does not match the recipe's pin"),
            "{error}"
        );
        assert!(error.contains("nothing was staged"), "{error}");
        let store = w.store.lock().unwrap();
        // The config, staged first, is there; the weights never were.
        assert!(store.objects.contains_key("art/stump-01/inputs/w/config.json"));
        assert!(!store.objects.contains_key("art/stump-01/inputs/w/model.bin"));
        assert_eq!(store.count("POST"), 1, "no upload was opened for the bad file");
        assert!(w.leftovers().is_empty(), "the bad download is removed");
        assert_eq!(w.events().len(), 1);
    }

    #[test]
    fn an_object_the_bucket_did_not_keep_whole_is_deleted() {
        let w = world("corrupt", None, true);
        w.store.lock().unwrap().corrupt = true;
        let error = format!("{:#}", w.add(&Budget::time(PERSON_TIME)).unwrap_err());
        assert!(
            error.contains("the object was deleted") && error.contains("nothing unverified"),
            "{error}"
        );
        let store = w.store.lock().unwrap();
        assert!(store.objects.is_empty(), "nothing unverified is left in inputs/");
        assert_eq!(
            store.count("DELETE /storage/v1/b/art-bucket/o/art%2Fstump-01%2Finputs%2Fw%2Fconfig.json"),
            1
        );
        assert!(w.events().is_empty());
    }

    #[test]
    fn an_object_recorded_under_another_pin_is_staged_again() {
        let w = world("stale", None, true);
        {
            let mut store = w.store.lock().unwrap();
            let other = "f".repeat(64);
            store.stage(
                "art/stump-01/inputs/w/model.bin",
                b"old",
                &[(SHA256_KEY, other.as_str())],
            );
            let config = sha256(&w.config);
            let blob = git_blob(&w.config);
            store.stage(
                "art/stump-01/inputs/w/config.json",
                &w.config,
                &[(SHA256_KEY, config.as_str()), (BLOB_KEY, blob.as_str())],
            );
        }
        let result = w.add(&Budget::time(PERSON_TIME)).unwrap();
        assert_eq!(result["files"][0]["state"], "already_verified");
        assert_eq!(result["files"][1]["state"], "staged");
        assert!(w.store.lock().unwrap().objects["art/stump-01/inputs/w/model.bin"].0 == w.model);
        // Only the weights were asked of Hugging Face.
        assert!(w.hf_seen.lock().unwrap().iter().all(|r| r.path.ends_with("/model.bin")));
    }

    #[test]
    fn a_call_out_of_time_says_so_and_the_next_one_resumes() {
        let w = world("resume", None, true);
        // The config takes one read and one piece; the weights stop early.
        let mut calls = 0;
        let mut states = Vec::new();
        let result = loop {
            calls += 1;
            assert!(calls < 60, "the staging never finished");
            let result = w.add(&Budget::steps(3)).unwrap();
            if result["done"] == true {
                break result;
            }
            assert!(result["next"].as_str().unwrap().contains("call again"));
            states.push(result["files"][1]["state"].as_str().unwrap().to_string());
        };
        assert!(calls > 3, "it took {calls} calls");
        assert!(
            states.contains(&"downloading".to_string()) && states.contains(&"uploading".to_string()),
            "{states:?}"
        );
        assert_eq!(result["files"][1]["state"], "staged");
        assert!(w.store.lock().unwrap().objects["art/stump-01/inputs/w/model.bin"].0 == w.model);
        // The download resumed by range, without the key, from where it stopped.
        let cdn = w.cdn_seen.lock().unwrap();
        assert!(cdn.len() > 1);
        assert!(cdn[0].header("range").is_none());
        assert!(
            cdn.iter()
                .skip(1)
                .all(|r| r.header("range").is_some_and(|v| v.starts_with("bytes=")))
        );
        assert!(cdn.iter().all(|r| r.header("authorization").is_none()));
        // The upload resumed in its one session: no piece was sent twice.
        let store = w.store.lock().unwrap();
        assert_eq!(store.count("POST"), 2);
        assert!(store.count("PUT") > 4);
        assert_eq!(w.events().len(), 2);
        assert!(w.leftovers().is_empty());
        // A pending call leaves no ledger event; the session's address is
        // in none, nor in any result.
        assert!(!format!("{:?}", w.events()).contains("upload_id"));
        assert!(!result.to_string().contains("upload_id"));
    }

    #[test]
    fn an_upload_session_that_expired_is_opened_again() {
        let w = world("expired", None, true);
        let mut pending = 0;
        loop {
            let result = w.add(&Budget::steps(6)).unwrap();
            if result["done"] == true {
                break;
            }
            pending += 1;
            if result["files"][1]["state"] == "uploading" {
                w.store.lock().unwrap().drop_sessions = true;
            }
            assert!(pending < 60);
        }
        let store = w.store.lock().unwrap();
        assert!(store.count("POST") >= 3, "a new session replaced the lost one");
        assert!(store.objects["art/stump-01/inputs/w/model.bin"].0 == w.model);
    }

    #[test]
    fn staging_refuses_without_a_key_before_it_asks_hugging_face_anything() {
        let w = world("nokey", None, false);
        let error = call(&w.ops, "add_input", &w.args(), For::Agent).unwrap_err();
        assert!(error.is::<crate::settings::KeyProblem>());
        let text = error.to_string();
        assert!(text.contains("modelpnt secret set HF_TOKEN"), "{text}");
        assert!(
            text.contains("modelpnt config set huggingface --key-store HF_TOKEN"),
            "{text}"
        );
        assert!(w.hf_seen.lock().unwrap().is_empty() && w.cdn_seen.lock().unwrap().is_empty());
        assert_eq!(w.store.lock().unwrap().count("POST"), 0);
        // With everything already verified, no key is needed at all.
        {
            let mut store = w.store.lock().unwrap();
            let (model, config, blob) = (sha256(&w.model), sha256(&w.config), git_blob(&w.config));
            store.stage(
                "art/stump-01/inputs/w/model.bin",
                &w.model,
                &[(SHA256_KEY, model.as_str())],
            );
            store.stage(
                "art/stump-01/inputs/w/config.json",
                &w.config,
                &[(SHA256_KEY, config.as_str()), (BLOB_KEY, blob.as_str())],
            );
        }
        let result = call(&w.ops, "add_input", &w.args(), For::Agent).unwrap();
        assert_eq!(result["done"], true);
        // A recipe that declares nothing has nothing to add.
        let plain = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes/hunyuan3d-21/recipe.ini");
        let mut args = w.args();
        args["recipe"] = json!(plain);
        let error = call(&w.ops, "add_input", &args, For::Agent).unwrap_err().to_string();
        assert!(error.contains("declares no files to download"), "{error}");
    }

    #[test]
    fn refusals_from_hugging_face_stage_nothing_and_name_no_key() {
        for (status, word) in [
            (403, "has not been granted"),
            (404, "does not exist"),
            (401, "did not accept"),
        ] {
            let tag = format!("refused-{status}");
            let model = weights(&tag, 1000);
            let path = recipe_file(&tag, &sha256(&model), &git_blob(b"{}"));
            let (hf, _) = standin::serve(move |_: &Request| Reply::new(status).body(TOKEN.as_bytes()));
            let (gcs, store) = standin::bucket();
            let ops = ops(&[
                ("GOOGLE_ACCESS_TOKEN", "google-stand-in"),
                ("MODELPNT_GOOGLE_STORAGE_API", &gcs),
                ("MODELPNT_HUGGINGFACE_API", &hf),
                ("HF_TOKEN", TOKEN),
            ]);
            let args = json!({"recipe": path, "bucket": "art-bucket", "prefix": "p"});
            let error = format!("{:#}", call(&ops, "add_input", &args, For::Agent).unwrap_err());
            assert!(error.contains(word), "{status}: {error}");
            assert!(!error.contains(TOKEN) && !error.contains('\n'), "{error}");
            assert_eq!(store.lock().unwrap().count("POST"), 0);
            // The plan reports the same refusal per file instead of failing.
            let plan = call(&ops, "plan_input", &args, For::Agent).unwrap();
            let problem = plan["files"][0]["problem"].as_str().unwrap();
            assert!(!problem.contains(TOKEN) && !problem.contains("HF_TOKEN"), "{problem}");
            assert!(ops.ledger.events(None, 10).unwrap().is_empty());
        }
    }

    /// The key is in no result, error, ledger row or request to the bucket
    /// or the download host, whatever the staging did.
    #[test]
    fn the_key_appears_nowhere_but_in_the_request_to_hugging_face() {
        let w = world("sentinel", None, true);
        let mut said = vec![call(&w.ops, "plan_input", &w.args(), For::Agent).unwrap().to_string()];
        said.push(w.add(&Budget::steps(4)).unwrap().to_string());
        said.push(call(&w.ops, "add_input", &w.args(), For::Agent).unwrap().to_string());
        let bad = world("sentinel-bad", Some(weights("other", 1_000_000)), true);
        said.push(format!("{:#}", bad.add(&Budget::time(PERSON_TIME)).unwrap_err()));
        said.push(format!("{:?}", w.events()));
        said.push(format!("{:?}", bad.events()));
        for text in &said {
            assert!(!text.contains(TOKEN), "{text}");
            assert!(!text.contains("google-stand-in"), "{text}");
        }
        for world in [&w, &bad] {
            let store = world.store.lock().unwrap();
            assert!(store.header_values.iter().all(|value| !value.contains(TOKEN)));
            assert!(store.asked.iter().all(|line| !line.contains(TOKEN)));
            for request in world.cdn_seen.lock().unwrap().iter() {
                assert!(request.headers.iter().all(|(_, value)| !value.contains(TOKEN)));
                assert!(!request.path.contains(TOKEN));
            }
            assert!(world.hf_seen.lock().unwrap().iter().all(|r| !r.path.contains(TOKEN)));
        }
        // Nothing left on disk holds it either.
        let folder = crate::folders::data_dir().unwrap().join("staging");
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "session") {
                assert!(!fs::read_to_string(path).unwrap().contains(TOKEN));
            }
        }
    }
}
