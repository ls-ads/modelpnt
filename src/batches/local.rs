//! Small, explicitly named inputs travel in the SSH bootstrap. A later
//! show pulls only declared products, never paths supplied by the Pod.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{fs, io::Write, path::PathBuf};

pub(super) const NEXT: &str =
    "Poll batch show to copy outputs over SSH and terminate the Pod. At the hard stop uncollected files are lost.";

pub(super) struct Transfer {
    pub root: PathBuf,
    pub manifest: Value,
}

pub(super) fn flat(name: &str) -> Result<()> {
    ensure!(
        colab_jobs::plain_path(name)
            && !name.contains('/')
            && !name.starts_with('.')
            && !name.to_ascii_lowercase().ends_with(".env"),
        "local transfer requires plain, non-hidden file names"
    );
    Ok(())
}

impl Transfer {
    pub fn read(dir: &str, recipe: &BatchRecipe) -> Result<Self> {
        ensure!(
            !dir.is_empty() && recipe.fetch.is_empty() && recipe.shared_from.is_none() && !recipe.private(),
            "local transfer needs a directory and a non-quarantined recipe without staged or shared files"
        );
        let root = fs::canonicalize(dir)?;
        ensure!(root.is_dir(), "local transfer needs a directory");
        for name in &recipe.outputs {
            flat(name)?;
        }
        let mut files = json!({});
        let mut remaining = 32 * 1024 * 1024u64;
        for name in &recipe.inputs {
            flat(name)?;
            let path = root.join(name);
            let meta = fs::symlink_metadata(&path).with_context(|| format!("missing local input {name}"))?;
            ensure!(
                meta.is_file() && meta.len() <= remaining,
                "local inputs must be regular files totalling at most 32 MiB"
            );
            let bytes = fs::read(path)?;
            remaining = remaining
                .checked_sub(bytes.len() as u64)
                .context("local inputs exceed 32 MiB")?;
            files[name] = json!({"size":bytes.len(),"sha":format!("{:x}",Sha256::digest(bytes))});
        }
        Ok(Self { root, manifest: files })
    }
}

// Each SSH reply is bounded to one block. Compare a whole-file digest
// before publishing, including after a retry of an interrupted collection.
const BLOCK: u64 = 8 * 1024 * 1024;
pub(super) fn pull(outside: &dyn Outside, pod: &Instance, path: &str, target: &std::path::Path) -> Result<()> {
    let mut file = fs::File::create_new(target)?;
    let mut hash = Sha256::new();
    let mut offset = 0u64;
    loop {
        let program = format!(
            r#"import base64, hashlib, json, os
with open('{path}', 'rb') as f:
    f.seek({offset})
    block = f.read({BLOCK})
    size = os.fstat(f.fileno()).st_size
    digest = None
    if f.tell() == size:
        f.seek(0)
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
        digest = h.hexdigest()
    print(json.dumps(dict(data=base64.b64encode(block).decode(), size=size, digest=digest)))"#
        );
        let reply = outside.python(pod, "", &program)?;
        let part: Value = serde_json::from_str(reply.trim()).context("invalid local transfer response")?;
        let data = STANDARD.decode(part["data"].as_str().context("missing block")?)?;
        let size = part["size"].as_u64().context("missing size")?;
        ensure!(
            offset <= size && size <= 4 * 1024 * 1024 * 1024 && data.len() as u64 == BLOCK.min(size - offset),
            "invalid output size or file over 4 GiB"
        );
        hash.update(&data);
        file.write_all(&data)?;
        offset += data.len() as u64;
        if offset == size {
            ensure!(
                part["digest"] == format!("{:x}", hash.finalize()),
                "output SHA-256 mismatch"
            );
            file.sync_all()?;
            return Ok(());
        }
    }
}

pub(super) fn collect(outside: &dyn Outside, pod: &Instance, run: &Run, success: bool) -> Result<PathBuf> {
    let id = run.text("batch_id");
    let root = PathBuf::from(run.text("local_dir"));
    let result = root.join(id);
    let stage = root.join(format!(".{id}-{}", colab_jobs::request_id()));
    fs::create_dir(&stage)?;
    let dir = run_dir(id);
    pull(outside, pod, &format!("{dir}/status.json"), &stage.join("status.json"))?;
    if success {
        let names: Vec<String> = serde_json::from_value(run.detail["local_outputs"].clone())?;
        for name in names {
            flat(&name)?;
            let remote = format!("{dir}/{}/{name}", run.text("output_folder"));
            pull(outside, pod, &remote, &stage.join(name))?;
        }
    }
    ensure!(!result.exists(), "batch destination already exists");
    fs::rename(stage, &result)?;
    Ok(result)
}

// Never embed the payload in Python source. Read exactly the declared
// length so the receiver can acknowledge without waiting for SSH EOF.
pub(super) fn receive(remote: &str, size: u64, sha: &str) -> Result<String> {
    ensure!(
        remote.starts_with(super::RUN_ROOT)
            && colab_jobs::plain_path(remote.trim_start_matches('/'))
            && sha.len() == 64
            && sha.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid remote transfer destination or digest"
    );
    let code = format!(
        r#"import hashlib, os, pathlib, sys
path = pathlib.Path('{remote}')
path.parent.mkdir(parents=True, exist_ok=True)
tmp = path.with_name(path.name + '.partial')
h = hashlib.sha256()
left = {size}
with tmp.open('wb') as f:
    while left:
        block = sys.stdin.buffer.read(min(left, 1048576))
        if not block:
            raise EOFError()
        f.write(block)
        h.update(block)
        left -= len(block)
if h.hexdigest() != '{sha}':
    raise ValueError('digest mismatch')
os.replace(tmp, path)
print(h.hexdigest())"#
    );
    Ok(format!(
        "python3 -c 'import base64;exec(base64.b64decode(\"{}\"))'",
        STANDARD.encode(code)
    ))
}
