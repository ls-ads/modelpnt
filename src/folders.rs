//! Where modelpnt keeps its files: the per-user data and config folders.

use std::{env, path::PathBuf};

/// The ledger, fanout state and benchmark reports.
pub fn data_dir() -> Option<PathBuf> {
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
