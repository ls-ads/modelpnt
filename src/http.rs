//! HTTP agents. Remote ones verify TLS with the platform's roots; the
//! loopback one ignores proxy settings, so a request meant for the tunnel
//! never leaves the machine.

use std::time::Duration;

use ureq::{
    Agent,
    tls::{RootCerts, TlsConfig},
};

/// HTTPS to provider APIs and Hugging Face. Status codes are returned, not
/// raised, so callers can read an error body.
pub fn remote(timeout: Duration) -> Agent {
    Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
        .user_agent("modelpnt")
        .build()
        .into()
}

/// Plain HTTP to `127.0.0.1`, never through a proxy.
pub fn loopback(timeout: Duration) -> Agent {
    Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .proxy(None)
        .user_agent("modelpnt")
        .build()
        .into()
}
