//! Read-only Runpod REST v2 account snapshot. Never relay provider text.

use crate::settings::Settings;
use anyhow::{Result, anyhow, ensure};
use serde_json::{Value, json};
use std::time::Duration;
use ureq::tls::{RootCerts, TlsConfig};

const API: &str = "https://api.runpod.io/v2";

pub fn check(settings: &Settings) -> Result<Value> {
    // A test or custom provider configuration must never fall back to
    // sending a credential to the live billing service.
    ensure!(
        settings.get("MODELPNT_RUNPOD_API").is_none(),
        "Runpod balance checks require the official API"
    );
    let key = settings
        .get("RUNPOD_API_KEY")
        .ok_or_else(|| anyhow!("set RUNPOD_API_KEY with billing:read"))?;
    ensure!(key.bytes().all(|b| b.is_ascii_graphic()), "invalid Runpod credential");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(15)))
        .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
        .user_agent("modelpnt")
        .build()
        .into();
    let auth = format!("Bearer {key}");
    snapshot(|path| {
        let url = format!("{API}{path}");
        let mut response = agent
            .get(&url)
            .header("Authorization", &auth)
            .call()
            .map_err(|_| anyhow!("cannot reach Runpod for the balance check"))?;
        let status = response.status().as_u16();
        ensure!(status == 200, "Runpod {path} returned HTTP {status}");
        let bytes = response
            .body_mut()
            .with_config()
            .limit(64 * 1024)
            .read_to_vec()
            .map_err(|_| anyhow!("cannot read Runpod {path}"))?;
        serde_json::from_slice(&bytes).map_err(|_| anyhow!("invalid Runpod {path} response"))
    })
}

fn snapshot(mut get: impl FnMut(&str) -> Result<Value>) -> Result<Value> {
    let balance = get("/billing/balance")?["balanceAmount"]
        .as_f64()
        .ok_or_else(|| anyhow!("missing numeric Runpod balance"))?;
    // account:read is a separate permission. An unavailable rate must
    // never look like zero spend. The current rate includes storage.
    let burn = get("/account/limits")
        .ok()
        .and_then(|limits| limits["spendRate"]["current"].as_f64())
        .filter(|rate| *rate >= 0.0);
    // Neither endpoint discloses automatic payments. PREPAID and POSTPAID
    // describe how usage is billed, not whether a card can be charged.
    Ok(json!({
        "balance_usd": balance,
        "hourly_burn_usd": burn,
        "auto_pay_eligible": null,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_only_the_balance_and_current_rate() {
        let result = snapshot(|path| match path {
            "/billing/balance" => Ok(json!({"balanceAmount":42.18, "billingMode":"PREPAID", "email":"private"})),
            "/account/limits" => Ok(json!({"spendRate":{"limit":80, "current":12.4}, "id":"private"})),
            _ => panic!("unexpected endpoint"),
        })
        .unwrap();
        assert_eq!(
            result,
            json!({"balance_usd":42.18,"hourly_burn_usd":12.4,"auto_pay_eligible":null})
        );
    }

    #[test]
    fn missing_permission_and_invalid_rates_do_not_imply_zero_cost() {
        for rate in [None, Some(json!("private")), Some(json!(-1))] {
            let result = snapshot(|path| {
                if path == "/billing/balance" {
                    return Ok(json!({"balanceAmount":0.0,"billingMode":"POSTPAID"}));
                }
                let value = rate.as_ref().ok_or_else(|| anyhow!("private"))?;
                Ok(json!({"spendRate":{"current":value}}))
            })
            .unwrap();
            assert_eq!(
                result,
                json!({"balance_usd":0.0,"hourly_burn_usd":null,"auto_pay_eligible":null})
            );
        }
    }

    #[test]
    fn malformed_balance_stops_before_the_second_request() {
        let err = snapshot(|path| {
            assert_eq!(path, "/billing/balance");
            Ok(json!({"balanceAmount":"private"}))
        })
        .unwrap_err();
        assert!(!format!("{err:#}").contains("private"));
    }

    #[test]
    fn overrides_cannot_redirect_billing_or_contact_the_live_service() {
        let settings = Settings::from_pairs(&[
            ("RUNPOD_API_KEY", "private"),
            ("MODELPNT_RUNPOD_API", "http://127.0.0.1:1/private"),
        ]);
        let err = check(&settings).unwrap_err();
        assert_eq!(err.to_string(), "Runpod balance checks require the official API");
    }

    #[test]
    fn malformed_credentials_never_reach_http_or_errors() {
        let settings = Settings::from_pairs(&[("RUNPOD_API_KEY", "private\nvalue")]);
        let err = check(&settings).unwrap_err();
        assert!(!format!("{err:#}").contains("private"));
    }
}
