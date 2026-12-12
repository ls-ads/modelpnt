//! Secrets in the operating system's credential store. (SAFE-004, D-017)
//!
//! Windows Credential Manager, the macOS Keychain, or the Secret Service on
//! Linux, under the service `modelpnt`, one entry per variable name. The
//! store encrypts with the person's login, unlike a dotenv file that every
//! tool and agent in a project folder can read.
//!
//! The environment and `--env-file` come first (see `settings`), so CI and
//! one-off overrides still work. Values are set only from the CLI: the MCP
//! server has no tool to read or write them. No error here ever carries a
//! value, and `MODELPNT_KEYRING=off` skips the store entirely.

use std::io::{self, BufRead, IsTerminal, Write};

use anyhow::{Result, anyhow, bail};
use keyring::{Entry, Error};
use ratatui::crossterm::{
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    terminal,
};

use crate::settings::Settings;

const SERVICE: &str = "modelpnt";

/// The secrets modelpnt keeps: the provider key, the endpoint key, and the
/// Hugging Face token.
pub const NAMES: &[&str] = &["RUNPOD_API_KEY", "QW_API_KEY", "HF_TOKEN"];

/// Whether to use the store at all: tests and machines without one turn
/// it off.
pub fn enabled() -> bool {
    // Unit tests never reach the person's credential store.
    if crate::folders::sandbox().is_some() {
        return false;
    }
    std::env::var("MODELPNT_KEYRING").map_or(true, |v| !v.eq_ignore_ascii_case("off"))
}

fn entry(name: &str) -> Result<Entry> {
    if !NAMES.contains(&name) {
        bail!("modelpnt keeps these secrets: {}", NAMES.join(", "));
    }
    Entry::new(SERVICE, name).map_err(safe)
}

/// The stored value, or `None` when there is none.
pub fn get(name: &str) -> Result<Option<String>> {
    match entry(name)?.get_password() {
        Ok(value) => Ok(Some(value)),
        Err(Error::NoEntry) => Ok(None),
        Err(error) => Err(safe(error)),
    }
}

/// Check a value the way its user will, then store it.
pub fn set(name: &str, value: &str) -> Result<()> {
    let value = value.trim();
    if value.is_empty() {
        bail!("{name} is empty; nothing stored");
    }
    if name == "QW_API_KEY" {
        Settings::from_pairs(&[(name, value)]).endpoint_key()?;
    }
    entry(name)?.set_password(value).map_err(safe)
}

/// Remove a stored value; `false` when there was none.
pub fn delete(name: &str) -> Result<bool> {
    match entry(name)?.delete_credential() {
        Ok(()) => Ok(true),
        Err(Error::NoEntry) => Ok(false),
        Err(error) => Err(safe(error)),
    }
}

/// A store error in words that cannot hold a secret: some variants carry
/// the stored bytes, so those are never displayed.
fn safe(error: Error) -> anyhow::Error {
    let what = match error {
        Error::NoStorageAccess(_) => "the credential store is locked or refused access".to_string(),
        Error::NoDefaultStore => "no credential store is available here (set MODELPNT_KEYRING=off \
                                  and use the environment or --env-file)"
            .to_string(),
        Error::BadEncoding(_) | Error::BadDataFormat(..) => "the stored value is not text".to_string(),
        Error::TooLong(..) => "the value is too long for the credential store".to_string(),
        Error::PlatformFailure(cause) => format!("the credential store failed: {cause}"),
        _ => "the credential store failed".to_string(),
    };
    anyhow!(what)
}

/// Read a value without echoing it: from the terminal, or from standard
/// input when it is piped (so a password manager's CLI can feed it).
pub fn read_value(name: &str) -> Result<String> {
    if !io::stdin().is_terminal() {
        let mut line = String::new();
        io::stdin().lock().read_line(&mut line)?;
        return Ok(line.trim_end_matches(['\r', '\n']).to_string());
    }
    eprint!("{name} (not shown): ");
    io::stderr().flush()?;
    terminal::enable_raw_mode()?;
    let result = read_hidden();
    terminal::disable_raw_mode()?;
    eprintln!();
    result
}

fn read_hidden() -> Result<String> {
    let mut value = String::new();
    loop {
        match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => match key.code {
                KeyCode::Enter => return Ok(value),
                KeyCode::Esc => bail!("cancelled; nothing stored"),
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    bail!("cancelled; nothing stored")
                }
                KeyCode::Backspace => {
                    value.pop();
                }
                KeyCode::Char(c) => value.push(c),
                _ => {}
            },
            Event::Paste(text) => value.push_str(&text),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_known_names_are_kept() {
        let error = entry("PATH").err().unwrap().to_string();
        assert!(error.contains("RUNPOD_API_KEY"));
    }

    #[test]
    fn errors_that_carry_bytes_never_show_them() {
        let shown = safe(Error::BadEncoding(b"rpa_SECRETVALUE".to_vec())).to_string();
        assert!(!shown.contains("SECRET"));
    }

    #[test]
    fn an_endpoint_key_is_checked_before_it_is_stored() {
        // Validation runs before the store is touched, so this needs none.
        let error = set("QW_API_KEY", "short").unwrap_err().to_string();
        assert!(error.contains("32 characters"));
        assert!(!error.contains("short"));
    }
}
