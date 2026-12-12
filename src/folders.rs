//! Where modelpnt keeps its files: the per-user data and config folders.

use std::{env, path::PathBuf};

/// In unit tests, which call the library in the test's own process, every
/// folder, the per-user config and the program search are this process's
/// own sandbox, so no test reads or writes the person's settings, ledger,
/// keyring or programs. Compiled into test builds only. (family test rule)
#[cfg(test)]
pub fn sandbox() -> PathBuf {
    let dir = env::temp_dir().join(format!("modelpnt-unit-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bin")).expect("the test sandbox can be made");
    dir
}

/// The ledger, fanout state and benchmark reports.
pub fn data_dir() -> Option<PathBuf> {
    #[cfg(test)]
    return Some(sandbox().join("data"));
    #[allow(unreachable_code)]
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
    #[cfg(test)]
    return Some(sandbox().join("config"));
    #[allow(unreachable_code)]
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
