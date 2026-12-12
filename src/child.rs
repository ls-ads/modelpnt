//! Every program modelpnt starts, in one place, so what each inherits is
//! decided here and nowhere else.
//!
//! - `task`: a program modelpnt drives for a task (ssh, filepnt, OpenCode).
//!   It gets the person's environment with every provider key, token and
//!   custom key variable removed.
//! - `system`: an operating-system utility (tasklist, kill, reg, getent).
//!   It starts from an empty environment with only what such a tool needs.
//! - `persons`: the person's own program, chosen by them (their editor,
//!   their key command). It inherits the person's environment, as it would
//!   if they ran it themselves.
//!
//! A test reads the sources and fails on a `Command::new` anywhere else.
//! (SAFE-003, family rule)

use std::ffi::{OsStr, OsString};
use std::process::Command;

use crate::settings::{PROVIDER_SECRETS, Settings};

/// A program modelpnt drives for a task: the person's environment, less
/// every provider secret by name and every other variable holding one's
/// value (a key named with `config set runpod --key-env NAME`).
pub fn task(program: impl AsRef<OsStr>, settings: &Settings) -> Command {
    stripped(program, &secret_variables(settings, std::env::vars_os()))
}

/// A task's program with these variables removed: `task` with the list
/// already worked out.
pub fn stripped(program: impl AsRef<OsStr>, secrets: &[OsString]) -> Command {
    let mut command = Command::new(program);
    for name in secrets {
        command.env_remove(name);
    }
    command
}

/// An operating-system utility: an empty environment, and back only what
/// such a tool needs to run and find its own files.
pub fn system(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    command.env_clear();
    for name in ["PATH", "SystemRoot", "windir", "SystemDrive", "LANG", "LC_ALL"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
}

/// The person's own program, which they chose: their environment, whole.
pub fn persons(program: impl AsRef<OsStr>) -> Command {
    Command::new(program)
}

/// The variables to keep from a task's program: every provider secret by
/// its own name, and any other variable of the parent's environment that
/// holds one of their values. The endpoint key is OpenCode's to have, and
/// its launcher sets it. (SAFE-003)
pub fn secret_variables(
    settings: &Settings,
    environment: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<OsString> {
    let values: Vec<&str> = PROVIDER_SECRETS
        .iter()
        .filter_map(|name| settings.get(name))
        .filter(|v| !v.is_empty())
        .collect();
    let mut names: Vec<OsString> = PROVIDER_SECRETS.iter().map(OsString::from).collect();
    for (name, value) in environment {
        let holds_one = value.to_str().is_some_and(|v| values.contains(&v));
        if holds_one && name != "QW_API_KEY" && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a task's program would be given: the removals on `command`.
    fn removed(command: &Command) -> Vec<String> {
        command
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn a_tasks_program_gets_no_provider_secret_by_name_or_value() {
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
        for name in PROVIDER_SECRETS.iter().chain(&["MY_RUNPOD_KEY", "WORK_TOKEN"]) {
            assert!(names.iter().any(|n| n == name), "{name} kept from the child: {names:?}");
        }
        assert!(!names.iter().any(|n| n == "EDITOR"));
        // Every provider secret by name, whatever this process holds.
        let command = task("x", &Settings::default());
        let gone = removed(&command);
        for name in PROVIDER_SECRETS {
            assert!(gone.iter().any(|n| n == name), "{name}: {gone:?}");
        }
    }

    #[test]
    fn a_system_utility_starts_from_an_empty_environment() {
        let command = system("x");
        let given: Vec<String> = command
            .get_envs()
            .filter(|(_, v)| v.is_some())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        for name in &given {
            assert!(
                ["PATH", "SystemRoot", "windir", "SystemDrive", "LANG", "LC_ALL"].contains(&name.as_str()),
                "{name} given to a system utility"
            );
        }
    }

    /// Every program modelpnt starts is started here: a `Command::new`
    /// in any other source file, outside its tests, fails this test.
    #[test]
    fn every_program_is_started_through_this_module() {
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
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&src, &mut files);
        assert!(files.len() > 20, "the sources were found: {files:?}");
        let sources: Vec<(String, String)> = files
            .iter()
            .filter(|f| !f.ends_with("child.rs"))
            .map(|f| {
                (
                    f.display().to_string(),
                    std::fs::read_to_string(f).unwrap().replace("\r\n", "\n"),
                )
            })
            .collect();
        for (name, source) in &sources {
            // Tests may start programs of their own (a child of the test
            // binary, a stand-in).
            let code = source.split("#[cfg(test)]\nmod tests").next().unwrap();
            for word in ["Command::new(", "Command::new ("] {
                assert!(!code.contains(word), "{name} starts a program outside src/child.rs");
            }
        }
    }
}
