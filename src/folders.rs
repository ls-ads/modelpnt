//! Where modelpnt keeps its files: the per-user data and config folders.

use std::{env, path::PathBuf};

/// The binary crate's unit tests link the library built without
/// `cfg(test)`: each turns the sandbox on with `sandbox_this_process`.
#[cfg(debug_assertions)]
static SANDBOX: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// A folder of this process's own, with an empty `bin`.
#[cfg(debug_assertions)]
fn make_sandbox() -> PathBuf {
    let dir = env::temp_dir().join(format!("modelpnt-unit-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bin")).expect("the test sandbox can be made");
    dir
}

/// Put this process in its sandbox: for the binary crate's unit tests.
/// Debug builds only; a release binary has no way in. (family test rule)
#[cfg(debug_assertions)]
pub fn sandbox_this_process() {
    SANDBOX.get_or_init(make_sandbox);
}

/// The sandbox a test process runs in, if any. In unit tests, which call
/// the library in the test's own process, every folder, the per-user
/// config, the credential store and the program search are this process's
/// own sandbox, so no test reads or writes the person's settings, ledger,
/// keyring or programs: always in the library's own tests, and in the
/// binary's once it asks. A release build has none. (family test rule)
pub fn sandbox() -> Option<PathBuf> {
    #[cfg(test)]
    sandbox_this_process();
    #[cfg(debug_assertions)]
    return SANDBOX.get().cloned();
    #[cfg(not(debug_assertions))]
    None
}

/// The ledger, fanout state and benchmark reports.
pub fn data_dir() -> Option<PathBuf> {
    if let Some(sandbox) = sandbox() {
        return Some(sandbox.join("data"));
    }
    if let Some(dir) = env::var_os("MODELPNT_HOME") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(windows) {
        env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("modelpnt"))
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support/modelpnt"))
    } else {
        env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .map(|d| d.join("modelpnt"))
    }
}

/// `colors.ini`, as for the siblings.
pub fn config_dir() -> Option<PathBuf> {
    if let Some(sandbox) = sandbox() {
        return Some(sandbox.join("config"));
    }
    if let Some(dir) = env::var_os("MODELPNT_HOME") {
        return Some(PathBuf::from(dir));
    }
    if cfg!(windows) {
        env::var_os("APPDATA").map(|d| PathBuf::from(d).join("modelpnt"))
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support/modelpnt"))
    } else {
        env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .map(|d| d.join("modelpnt"))
    }
}
