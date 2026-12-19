//! A workspace's source snapshot: the allow-listed files under one root,
//! as a gzip tar whose bytes depend only on those files' paths and
//! contents, so the same tree always has the same SHA-256.
//!
//! Only regular files inside the root are read. Links are never followed,
//! so nothing outside the root can enter the archive, and a short list of
//! names that usually hold credentials is refused whatever the allow-list
//! says.
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use flate2::{Compression, GzBuilder};
use sha2::{Digest, Sha256};

/// Bounds on one snapshot, so a wrong allow-list fails instead of
/// uploading a build directory.
pub const MOST_FILES: usize = 100_000;
pub const MOST_BYTES: u64 = 1024 * 1024 * 1024;

/// A built snapshot. `archive` is the exact bytes to upload.
pub struct Snapshot {
    pub sha256: String,
    pub files: usize,
    /// The files' own sizes, before the archive compresses them.
    pub bytes: u64,
    pub archive: Vec<u8>,
}

/// Check an allow-list as it is registered. A pattern is a path relative
/// to the root with `/` between parts: `*` and `?` stay inside one part,
/// `**` crosses parts, and a leading `!` takes files back out.
pub fn check_patterns(patterns: &[String]) -> Result<()> {
    ensure!(
        (1..=200).contains(&patterns.len()),
        "`patterns` takes 1 to 200 patterns"
    );
    ensure!(
        patterns.iter().any(|p| !p.starts_with('!')),
        "`patterns` needs at least one pattern that allows files; `!` only takes files out"
    );
    for pattern in patterns {
        let body = pattern.strip_prefix('!').unwrap_or(pattern);
        let plain = !body.is_empty()
            && body.len() <= 200
            && body
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-/*?+@ ".contains(&b));
        let inside = !body.starts_with('/')
            && body
                .split('/')
                .all(|part| !part.is_empty() && part != ".." && part != ".");
        ensure!(
            plain && inside,
            "`{pattern}` is not a pattern: use a path relative to the workspace root, with /, *, ** and ?, and no `..`"
        );
    }
    Ok(())
}

/// Whether `pattern` matches the whole of `path`.
fn glob(pattern: &[u8], path: &[u8]) -> bool {
    match pattern {
        [] => path.is_empty(),
        // `**/` is any number of whole directories, none included.
        [b'*', b'*', b'/', rest @ ..] => {
            glob(rest, path)
                || path
                    .iter()
                    .enumerate()
                    .any(|(i, b)| *b == b'/' && glob(rest, &path[i + 1..]))
        }
        [b'*', b'*', rest @ ..] => (0..=path.len()).any(|i| glob(rest, &path[i..])),
        [b'*', rest @ ..] => {
            let part = path.iter().position(|b| *b == b'/').unwrap_or(path.len());
            (0..=part).any(|i| glob(rest, &path[i..]))
        }
        [b'?', rest @ ..] => path.first().is_some_and(|b| *b != b'/') && glob(rest, &path[1..]),
        [c, rest @ ..] => path.first() == Some(c) && glob(rest, &path[1..]),
    }
}

/// Whether the allow-list lets a file in: some pattern allows it and no
/// `!` pattern takes it out.
pub fn allowed(patterns: &[String], path: &str) -> bool {
    let hit = |p: &str| glob(p.as_bytes(), path.as_bytes());
    patterns.iter().any(|p| !p.starts_with('!') && hit(p))
        && !patterns.iter().filter_map(|p| p.strip_prefix('!')).any(hit)
}

/// Whether a `!` pattern takes out a whole directory, so the walk need
/// not enter it (a build directory can hold a great many files).
fn pruned(patterns: &[String], dir: &str) -> bool {
    patterns.iter().filter_map(|p| p.strip_prefix('!')).any(|p| {
        glob(p.as_bytes(), dir.as_bytes())
            || p.strip_suffix("/**")
                .is_some_and(|d| glob(d.as_bytes(), dir.as_bytes()))
    })
}

/// Names that usually hold credentials or the repository's own history:
/// never uploaded, whatever the allow-list says.
fn never(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == ".git"
        || lower == ".env"
        || lower.starts_with(".env.")
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
        || [".netrc", ".npmrc", "id_rsa", "id_ed25519", "credentials.json"].contains(&lower.as_str())
}

/// The allow-listed files under `root`, as (relative path, file), sorted
/// by path bytes so the order never depends on the file system.
pub(crate) fn collect(root: &Path, patterns: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut found = Vec::new();
    let mut pending = vec![(String::new(), root.to_path_buf())];
    while let Some((prefix, dir)) = pending.pop() {
        let entries = fs::read_dir(&dir).with_context(|| format!("cannot read {}", dir.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("cannot read {}", dir.display()))?;
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            // Parts that would not survive the trip as a path are left out.
            if never(&name) || name.contains(['/', '\\']) || name.chars().any(char::is_control) {
                continue;
            }
            let relative = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            // The entry's own type: a link is neither a file nor a
            // directory here, so it is never followed out of the root.
            let kind = entry.file_type()?;
            if kind.is_dir() {
                if !pruned(patterns, &relative) {
                    pending.push((relative, entry.path()));
                }
            } else if kind.is_file() && allowed(patterns, &relative) {
                found.push((relative, entry.path()));
                ensure!(
                    found.len() <= MOST_FILES,
                    "the allow-list matches more than {MOST_FILES} files; narrow `patterns`"
                );
            }
        }
    }
    found.sort();
    Ok(found)
}

/// One 512-byte ustar header. Every field that could differ between two
/// machines is fixed: owner 0, time 0, mode 0644, no names.
fn header(name: &[u8], size: u64, kind: u8) -> [u8; 512] {
    let mut block = [0u8; 512];
    block[..name.len()].copy_from_slice(name);
    block[100..108].copy_from_slice(b"0000644\0");
    block[108..116].copy_from_slice(b"0000000\0");
    block[116..124].copy_from_slice(b"0000000\0");
    block[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    block[136..148].copy_from_slice(b"00000000000\0");
    block[148..156].copy_from_slice(b"        ");
    block[156] = kind;
    block[257..263].copy_from_slice(b"ustar\0");
    block[263..265].copy_from_slice(b"00");
    let sum: u32 = block.iter().map(|b| u32::from(*b)).sum();
    block[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    block
}

fn padded(out: &mut impl Write, data: &[u8]) -> Result<()> {
    out.write_all(data)?;
    out.write_all(&[0u8; 512][..(512 - data.len() % 512) % 512])?;
    Ok(())
}

/// One file's entry. A path that does not fit the 100-byte name field, or
/// is not ASCII, is carried whole in a pax record before it.
fn entry(out: &mut impl Write, path: &str, data: &[u8]) -> Result<()> {
    let name = if path.len() <= 100 && path.is_ascii() {
        path.as_bytes().to_vec()
    } else {
        // A pax record is `LENGTH path=VALUE\n`, its length counting itself.
        let body = format!(" path={path}\n");
        let mut length = body.len() + 1;
        while length != body.len() + length.to_string().len() {
            length = body.len() + length.to_string().len();
        }
        let record = format!("{length}{body}");
        out.write_all(&header(b"PaxHeader", record.len() as u64, b'x'))?;
        padded(out, record.as_bytes())?;
        path.bytes().filter(u8::is_ascii).take(100).collect()
    };
    out.write_all(&header(&name, data.len() as u64, b'0'))?;
    padded(out, data)
}

/// Build the snapshot of `root` under an allow-list.
pub fn build(root: &Path, patterns: &[String]) -> Result<Snapshot> {
    check_patterns(patterns)?;
    ensure!(
        root.is_dir(),
        "the workspace root {} is not a directory",
        root.display()
    );
    let files = collect(root, patterns)?;
    if files.is_empty() {
        bail!("the allow-list matches no file under {}", root.display());
    }
    // No name, no time and no operating system in the gzip header either.
    let mut gz = GzBuilder::new().mtime(0).write(Vec::new(), Compression::new(6));
    let mut bytes = 0u64;
    for (relative, path) in &files {
        let data = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        bytes += data.len() as u64;
        ensure!(
            bytes <= MOST_BYTES,
            "the allow-list matches more than {} MiB; narrow `patterns`",
            MOST_BYTES / (1024 * 1024)
        );
        entry(&mut gz, relative, &data)?;
    }
    gz.write_all(&[0u8; 1024])?;
    let archive = gz.finish()?;
    Ok(Snapshot {
        sha256: format!("{:x}", Sha256::digest(&archive)),
        files: files.len(),
        bytes,
        archive,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Read;

    /// A throwaway directory, removed when dropped.
    pub(crate) struct Tree(pub PathBuf);

    impl Tree {
        pub(crate) fn new(label: &str) -> Tree {
            let dir = std::env::temp_dir().join(format!(
                "modelpnt-snapshot-{label}-{}-{}",
                std::process::id(),
                crate::ledger::now()
            ));
            fs::create_dir_all(&dir).unwrap();
            Tree(dir)
        }

        pub(crate) fn file(&self, path: &str, text: &str) -> &Tree {
            let full = self.0.join(path);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(full, text).unwrap();
            self
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn list(patterns: &[&str]) -> Vec<String> {
        patterns.iter().map(|p| p.to_string()).collect()
    }

    /// The entries of an archive this module wrote: path and contents.
    pub(crate) fn unpack(archive: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut tar = Vec::new();
        flate2::read::GzDecoder::new(archive).read_to_end(&mut tar).unwrap();
        let (mut at, mut long, mut out) = (0, None, Vec::new());
        while at + 512 <= tar.len() && tar[at] != 0 {
            let block = &tar[at..at + 512];
            let text = |range: std::ops::Range<usize>| {
                String::from_utf8(block[range].iter().take_while(|b| **b != 0).copied().collect()).unwrap()
            };
            let size = usize::from_str_radix(text(124..136).trim(), 8).unwrap();
            let data = tar[at + 512..at + 512 + size].to_vec();
            // Every header is the fixed one: no owner, no time, one mode.
            assert_eq!(
                (text(100..108), text(108..116), text(136..148)),
                ("0000644".into(), "0000000".into(), "00000000000".into())
            );
            if block[156] == b'x' {
                let record = String::from_utf8(data).unwrap();
                let (length, rest) = record.split_once(' ').unwrap();
                assert_eq!(length.parse::<usize>().unwrap(), record.len());
                long = Some(rest.strip_prefix("path=").unwrap().trim_end_matches('\n').to_string());
            } else {
                out.push((long.take().unwrap_or_else(|| text(0..100)), data));
            }
            at += 512 + size.div_ceil(512) * 512;
        }
        out
    }

    #[test]
    fn patterns_match_by_part_and_exclusions_win() {
        let p = list(&[
            "src/**",
            "Cargo.*",
            "crates/*/src/**/*.rs",
            "**/README.md",
            "!src/secret/**",
            "!**/*.bak",
        ]);
        for yes in [
            "src/main.rs",
            "src/a/b/c.rs",
            "Cargo.toml",
            "Cargo.lock",
            "crates/game/src/lib.rs",
            "crates/game/src/a/b.rs",
            "README.md",
            "docs/README.md",
        ] {
            assert!(allowed(&p, yes), "{yes}");
        }
        for no in [
            "target/debug/build.rs",
            "Cargo/toml",
            "crates/game/build.rs",
            "crates/a/b/src/lib.rs",
            "src/secret/key.rs",
            "src/old.bak",
            "xsrc/main.rs",
            "srcx",
        ] {
            assert!(!allowed(&p, no), "{no}");
        }
        assert!(glob(b"a?c", b"abc") && !glob(b"a?c", b"a/c") && !glob(b"*", b"a/b"));
        assert!(pruned(&list(&["**", "!target/**", "!**/node_modules"]), "target"));
        assert!(pruned(&list(&["**", "!**/node_modules"]), "web/node_modules"));
        assert!(!pruned(&list(&["**", "!target/**"]), "src"));
    }

    #[test]
    fn a_pattern_cannot_leave_the_root() {
        for bad in [
            "/etc/**",
            "../**",
            "src/../../x",
            "a//b",
            "C:\\x",
            "",
            "!",
            "src/./x",
            "a\nb",
        ] {
            assert!(check_patterns(&list(&[bad])).is_err(), "{bad:?}");
        }
        assert!(check_patterns(&list(&["!target/**"])).is_err(), "only exclusions");
        assert!(check_patterns(&[]).is_err());
        assert!(check_patterns(&list(&["src/**", "!target/**", "assets/my file.txt"])).is_ok());
    }

    #[test]
    fn the_same_tree_has_the_same_hash_wherever_and_whenever_it_is_built() {
        let long = format!("src/{}/deep.rs", "d".repeat(120));
        let (a, b) = (Tree::new("a"), Tree::new("b"));
        // Written in different orders, at different times, in two places.
        a.file("src/main.rs", "fn main() {}\n")
            .file("Cargo.toml", "[package]\n")
            .file(&long, "// deep\n")
            .file("src/naïve.rs", "// accent\n");
        std::thread::sleep(std::time::Duration::from_millis(20));
        b.file("src/naïve.rs", "// accent\n")
            .file(&long, "// deep\n")
            .file("Cargo.toml", "[package]\n")
            .file("src/main.rs", "fn main() {}\n")
            .file("target/debug/junk.rs", "not allowed");
        let patterns = list(&["src/**", "Cargo.toml"]);
        let (first, second) = (build(&a.0, &patterns).unwrap(), build(&b.0, &patterns).unwrap());
        assert_eq!(first.sha256, second.sha256);
        assert_eq!(first.archive, second.archive);
        assert_eq!((first.files, first.bytes), (4, 13 + 10 + 8 + 10));
        assert_eq!(first.sha256, format!("{:x}", Sha256::digest(&first.archive)));
        // The gzip header names no time and no file.
        assert_eq!(&first.archive[..10], &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255]);
        let entries = unpack(&first.archive);
        let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted, "entries are in path order");
        assert_eq!(names, vec!["Cargo.toml", long.as_str(), "src/main.rs", "src/naïve.rs"]);
        assert_eq!(entries[2].1, b"fn main() {}\n");
        // A changed byte is a different snapshot.
        a.file("src/main.rs", "fn main() { }\n");
        assert_ne!(build(&a.0, &patterns).unwrap().sha256, first.sha256);
    }

    #[test]
    fn only_allowed_files_inside_the_root_are_archived() {
        let outside = Tree::new("outside");
        outside.file("secret.rs", "outside the root");
        let tree = Tree::new("root");
        tree.file("src/lib.rs", "pub fn f() {}")
            .file("src/.env", "KEY=1")
            .file("src/.env.local", "KEY=1")
            .file("src/server.pem", "pem")
            .file(".git/config", "[core]")
            .file("target/x.rs", "built")
            .file("notes.txt", "not listed");
        // A link out of the root, where the platform lets a test make one.
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside.0, tree.0.join("src/link")).unwrap();
        #[cfg(windows)]
        let _ = std::os::windows::fs::symlink_dir(&outside.0, tree.0.join("src/link"));
        let names: Vec<String> = unpack(&build(&tree.0, &list(&["**", "!target/**", "!*.txt"])).unwrap().archive)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, vec!["src/lib.rs"]);
        assert!(
            build(&tree.0, &list(&["nothing/**"])).is_err(),
            "an empty snapshot is refused"
        );
        assert!(build(&tree.0.join("missing"), &list(&["**"])).is_err());
    }
}
