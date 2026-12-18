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

/// As `remote` or `loopback`, but a redirect is handed back as the
/// response it is and never followed: for a caller that decides, hop by
/// hop, what the next request may carry, and for Cloud Storage's 308,
/// which is not a redirect at all.
pub fn direct(timeout: Duration, on_this_machine: bool) -> Agent {
    let builder = Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .max_redirects(0)
        .user_agent("modelpnt");
    if on_this_machine {
        builder.proxy(None).build().into()
    } else {
        builder
            .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
            .build()
            .into()
    }
}

/// As `direct`, for a body of any size: no limit on the whole exchange,
/// only on how long the other end may stay silent.
pub fn streaming(stall: Duration, on_this_machine: bool) -> Agent {
    let builder = Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(stall))
        .timeout_recv_response(Some(stall))
        .timeout_per_read(Some(stall))
        .max_redirects(0)
        .user_agent("modelpnt");
    if on_this_machine {
        builder.proxy(None).build().into()
    } else {
        builder
            .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
            .build()
            .into()
    }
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
