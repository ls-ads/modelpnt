//! Every program modelpnt starts, in one place, so what each inherits is
//! decided here and nowhere else. Each kind gives a program only what it
//! needs:
//!
//! - `ssh`: the tunnel. An empty environment and back, by name, only what
//!   ssh needs to find its config, keys and agent: no provider key, no
//!   endpoint key, nothing else of the person's.
//! - `task`: a program modelpnt drives that works in the person's world
//!   (OpenCode, which runs their tools). Their environment less every
//!   provider key, token and custom key variable, and less the endpoint
//!   key, which its launcher hands it by name.
//! - `system`: an operating-system utility (tasklist, kill, reg, getent).
//!   An empty environment and back only what such a tool needs to start.
//! - `persons`: the person's own program, chosen by them (their editor,
//!   their key command). Their environment, whole, as if they ran it.
//!
//! The types other files use come from here too (`child::Command`), and a
//! test reads every source file whole: it fails on a program started
//! anywhere else, on `std::process::Command` named anywhere else, and on a
//! caller that uses a kind other than the one it is listed with.
//! (SAFE-003, family rule)

use std::ffi::{OsStr, OsString};

pub use std::process::Command;

use crate::settings::{PROVIDER_SECRETS, Settings};

/// What any program needs to start at all, on Windows above all.
const SYSTEM_VARIABLES: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SystemRoot",
    "windir",
    "SystemDrive",
    "ComSpec",
    "LANG",
    "LC_ALL",
];

/// What ssh needs besides: where the person's home and `.ssh` are, who
/// they are, their agent, a terminal, and a temporary folder.
const SSH_VARIABLES: &[&str] = &[
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "USER",
    "USERNAME",
    "LOGNAME",
    "SSH_AUTH_SOCK",
    "TERM",
    "TEMP",
    "TMP",
    "TMPDIR",
    "ProgramData",
    "ALLUSERSPROFILE",
];

/// The endpoint key's variable: a driven program gets it only where its
/// launcher hands it over by name.
const ENDPOINT_KEY: &str = "QW_API_KEY";

/// A command with an empty environment and these variables back from
/// modelpnt's own.
fn only(program: impl AsRef<OsStr>, lists: &[&[&str]]) -> Command {
    let mut command = Command::new(program);
    command.env_clear();
    for name in lists.iter().flat_map(|list| list.iter()) {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
}

/// In unit tests a driven or person's program searches only the test's
/// sandbox, so none finds the person's real programs. System utilities
/// keep the system's PATH: they are the OS's own and only read.
#[cfg(test)]
fn confined(mut command: Command) -> Command {
    command.env("PATH", crate::folders::sandbox().join("bin"));
    command
}

#[cfg(not(test))]
fn confined(command: Command) -> Command {
    command
}

/// The tunnel's ssh: only what ssh needs, by name.
pub fn ssh(program: impl AsRef<OsStr>) -> Command {
    confined(only(program, &[SYSTEM_VARIABLES, SSH_VARIABLES]))
}

/// A program modelpnt drives in the person's world: their environment less
/// `secrets` (from `secret_variables`).
pub fn task(program: impl AsRef<OsStr>, secrets: &[OsString]) -> Command {
    let mut command = Command::new(program);
    for name in secrets {
        command.env_remove(name);
    }
    confined(command)
}

/// An operating-system utility: only what it needs to start.
pub fn system(program: impl AsRef<OsStr>) -> Command {
    only(program, &[SYSTEM_VARIABLES])
}

/// The person's own program, which they chose: their environment, whole.
pub fn persons(program: impl AsRef<OsStr>) -> Command {
    confined(Command::new(program))
}

/// The variables to keep from a driven program: every provider secret by
/// its own name, the endpoint key, and any other variable of the parent's
/// environment holding a provider secret's value. (SAFE-003)
pub fn secret_variables(
    settings: &Settings,
    environment: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<OsString> {
    let values: Vec<&str> = PROVIDER_SECRETS
        .iter()
        .filter_map(|name| settings.get(name))
        .filter(|v| !v.is_empty())
        .collect();
    let mut names: Vec<OsString> = PROVIDER_SECRETS
        .iter()
        .chain(&[ENDPOINT_KEY])
        .map(OsString::from)
        .collect();
    for (name, value) in environment {
        let holds_one = value.to_str().is_some_and(|v| values.contains(&v));
        if holds_one && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run as a child by the tests below: prints the names of the
    /// variables it was given.
    #[test]
    #[ignore = "run as a child by the tests in this module"]
    fn report_environment() {
        if std::env::var_os("MODELPNT_CHILD_REPORT").is_some() {
            for (name, _) in std::env::vars_os() {
                println!("ENV {}", name.to_string_lossy());
            }
        }
    }

    /// The variable names a real child started by `command` received.
    /// Upper case, as Windows does not tell case apart.
    fn received(mut command: Command) -> Vec<String> {
        let out = command
            .args([
                "child::tests::report_environment",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("MODELPNT_CHILD_REPORT", "1")
            .output()
            .expect("the test binary starts as a child");
        let names: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            // The harness's "test ... " has no newline before the first.
            .filter_map(|l| l.find("ENV ").map(|at| &l[at + 4..]))
            .map(str::to_uppercase)
            .collect();
        assert!(
            names.iter().any(|n| n == "MODELPNT_CHILD_REPORT"),
            "the child reported: {out:?}"
        );
        names
    }

    /// This process's variable names, upper case.
    fn parents() -> Vec<String> {
        std::env::vars_os()
            .map(|(k, _)| k.to_string_lossy().to_uppercase())
            .collect()
    }

    fn me() -> std::path::PathBuf {
        std::env::current_exe().unwrap()
    }

    /// A child given only `allowed` names: nothing else of this process's
    /// environment reaches it, and this process does hold something else.
    fn holds_only(given: &[String], allowed: &[&[&str]]) {
        let allowed: Vec<String> = allowed
            .iter()
            .flat_map(|l| l.iter())
            .map(|n| n.to_uppercase())
            .chain(["MODELPNT_CHILD_REPORT".to_string()])
            // macOS sets this in every process it starts, from an empty
            // environment too: the system's, not modelpnt's.
            .chain(["__CF_USER_TEXT_ENCODING".to_string()])
            .collect();
        let extra: Vec<&String> = given.iter().filter(|n| !allowed.contains(n)).collect();
        assert!(
            parents().iter().any(|n| !allowed.contains(n)),
            "this process holds nothing outside the list, so the test proves nothing"
        );
        assert!(extra.is_empty(), "the child was given {extra:?}");
    }

    /// Unit tests run the library in the test's own process: every folder,
    /// the per-user config, the credential store and the program search
    /// are this process's sandbox, never the person's. (family test rule)
    #[test]
    fn in_unit_tests_every_lookup_is_the_sandbox() {
        let sandbox = crate::folders::sandbox();
        assert!(sandbox.starts_with(std::env::temp_dir()));
        assert!(crate::folders::data_dir().unwrap().starts_with(&sandbox));
        assert!(crate::folders::config_dir().unwrap().starts_with(&sandbox));
        assert!(crate::machine::dir().unwrap().starts_with(&sandbox));
        assert!(!crate::secrets::enabled(), "the credential store is off");
        let bin = sandbox.join("bin");
        for command in [ssh("x"), task("x", &[]), persons("x")] {
            let path = command.get_envs().find(|(k, _)| *k == "PATH").and_then(|(_, v)| v);
            assert_eq!(path, Some(bin.as_os_str()), "{command:?}");
        }
    }

    #[test]
    fn a_system_utility_gets_only_what_it_needs_to_start() {
        holds_only(&received(system(me())), &[SYSTEM_VARIABLES]);
    }

    #[test]
    fn ssh_gets_only_what_ssh_needs() {
        let given = received(ssh(me()));
        holds_only(&given, &[SYSTEM_VARIABLES, SSH_VARIABLES]);
        for secret in PROVIDER_SECRETS.iter().chain(&[ENDPOINT_KEY]) {
            assert!(!SSH_VARIABLES.contains(secret) && !SYSTEM_VARIABLES.contains(secret));
        }
    }

    #[test]
    fn the_persons_program_gets_their_whole_environment() {
        let given = received(persons(me()));
        let missing: Vec<String> = parents().into_iter().filter(|n| !given.contains(n)).collect();
        assert!(missing.is_empty(), "kept from the person's program: {missing:?}");
    }

    #[test]
    fn a_driven_program_gets_the_persons_environment_less_the_secrets() {
        // A variable this process holds stands in for a secret: a child
        // cannot be shown a real key without setting one here.
        let parent = parents();
        let stand_in = parent
            .iter()
            .find(|n| !SYSTEM_VARIABLES.iter().any(|s| s.eq_ignore_ascii_case(n)))
            .expect("a variable besides the system's")
            .clone();
        let given = received(task(me(), &[OsString::from(&stand_in)]));
        assert!(!given.contains(&stand_in), "{stand_in} reached the child");
        let missing: Vec<&String> = parent
            .iter()
            .filter(|n| **n != stand_in && !given.contains(n))
            .collect();
        assert!(
            missing.is_empty(),
            "kept from the child besides the secret: {missing:?}"
        );
    }

    #[test]
    fn every_secret_is_named_for_removal_by_name_or_value() {
        let settings = Settings::from_pairs(&[
            ("RUNPOD_API_KEY", "rpa_child_value"),
            ("GOOGLE_ACCESS_TOKEN", "ya29.child-token"),
        ]);
        let parent = [
            ("MY_RUNPOD_KEY", "rpa_child_value"),
            ("WORK_TOKEN", "ya29.child-token"),
            ("EDITOR", "vi"),
        ]
        .map(|(k, v)| (OsString::from(k), OsString::from(v)));
        let names: Vec<String> = secret_variables(&settings, parent)
            .iter()
            .map(|n| n.to_string_lossy().into_owned())
            .collect();
        for name in PROVIDER_SECRETS
            .iter()
            .chain(&[ENDPOINT_KEY, "MY_RUNPOD_KEY", "WORK_TOKEN"])
        {
            assert!(names.iter().any(|n| n == name), "{name} kept from the child: {names:?}");
        }
        assert!(!names.iter().any(|n| n == "EDITOR"));
    }

    /// Which file starts programs of which kind, and how many times. A
    /// task program started as the person's, or a new start anywhere,
    /// changes a count here and fails the walk below.
    ///
    /// Real programs that tests run by design, all read-only: the system
    /// tests here start the test binary itself; interrupt's test starts the
    /// test binary and `kill`, as system utilities; machine's settings test
    /// runs a key command (`echo`, `exit 3`) through a real shell, as the
    /// person's; and tests/cli.rs's config-folder test lets the binary run
    /// the real `reg`, `getent` or `id` to ask the OS for the folder.
    const STARTS: &[(&str, &str, usize)] = &[
        ("config_cli.rs", "persons", 1),
        ("fanout.rs", "system", 2),
        ("install.rs", "task", 1),
        ("interrupt.rs", "system", 2),
        ("machine.rs", "persons", 2),
        ("machine.rs", "system", 1),
        ("tunnel.rs", "ssh", 2),
    ];

    fn rust_files(dir: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, found);
            } else if path.extension().is_some_and(|e| e == "rs") {
                found.push(path);
            }
        }
    }

    /// Whether `source` names std's Command or starts a program other
    /// than through this module: by path, by import (braced, glob or
    /// renamed), or by a renamed import of this module's Command.
    fn starts_elsewhere(source: &str) -> Option<String> {
        let compact: String = source.chars().filter(|c| !c.is_whitespace()).collect();
        for word in ["process::Command", "process::*", "Command::new(", "child::Commandas"] {
            if compact.contains(word) {
                return Some(word.to_string());
            }
        }
        // `use std::process::{Child, Command}` and the like.
        let mut rest = compact.as_str();
        while let Some(at) = rest.find("process::{") {
            let inner = &rest[at..];
            let group = &inner[..inner.find('}').unwrap_or(inner.len())];
            if group
                .split([',', '{'])
                .any(|w| w == "Command" || w.starts_with("Commandas"))
            {
                return Some(format!("an import of Command: {group}}}"));
            }
            rest = &inner[1..];
        }
        None
    }

    /// Every program modelpnt starts, its tests' included, is started
    /// here, and by the kind its caller is listed with.
    #[test]
    fn every_program_is_started_through_this_module() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        assert!(files.len() > 20, "the sources were found: {files:?}");
        let mut counted: Vec<(String, &str, usize)> = Vec::new();
        for file in files.iter().filter(|f| !f.ends_with("child.rs")) {
            let name = file.file_name().unwrap().to_string_lossy().into_owned();
            let source = std::fs::read_to_string(file).unwrap();
            if let Some(word) = starts_elsewhere(&source) {
                panic!("{} starts a program outside src/child.rs: {word}", file.display());
            }
            for kind in ["ssh", "task", "system", "persons"] {
                let n = source.matches(&format!("child::{kind}(")).count();
                if n > 0 {
                    counted.push((name.clone(), kind, n));
                }
            }
        }
        counted.sort();
        let mut expected: Vec<(String, &str, usize)> = STARTS.iter().map(|(f, k, n)| (f.to_string(), *k, *n)).collect();
        expected.sort();
        assert_eq!(
            counted, expected,
            "a program is started by another kind or from another place"
        );
    }

    /// The walk catches each way of starting a program elsewhere.
    #[test]
    fn the_walk_catches_every_spelling() {
        for source in [
            "let c = std::process::Command::new(\"x\");",
            "use std::process::Command;",
            "use std::process::{Child, Command};",
            "use std::process::{\n    Child,\n    Command as Run,\n};",
            "use std::process::*;",
            "use std::process;\nprocess :: Command::new(\"x\");",
            "use crate::child::Command as Run;\nRun::new(\"x\");",
            "Command::new (\"x\")",
        ] {
            assert!(starts_elsewhere(source).is_some(), "missed: {source}");
        }
        for source in ["use std::process::{Child, Stdio};", "crate::child::ssh(\"x\")"] {
            assert!(starts_elsewhere(source).is_none(), "wrongly caught: {source}");
        }
    }
}
