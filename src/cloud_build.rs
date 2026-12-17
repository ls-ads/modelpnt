//! Fixed-origin Cloud Build v1 transport. Only the build commands should consume
//! successful replies, which may contain private configuration.
use crate::settings::Settings;
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use std::borrow::Cow;
use std::time::Duration;
use ureq::tls::{RootCerts, TlsConfig};

pub struct Client {
    project: String,
    region: String,
    key_command: String,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(settings: &Settings, region: &str) -> Result<Self> {
        let project = settings.required("GOOGLE_PROJECT")?;
        ensure!(name(project) && name(region), "invalid Cloud Build project or region");
        let command = settings
            .key_command("GOOGLE_ACCESS_TOKEN")
            .filter(|s| !s.trim().is_empty())
            .context("configure a Google key command for Cloud Build")?;
        Ok(Self {
            project: project.to_owned(),
            region: region.to_owned(),
            key_command: command.to_owned(),
            agent: ureq::Agent::config_builder()
                .https_only(true)
                .http_status_as_error(false)
                .max_redirects(0)
                // No stale pooled connection recovery on a mutation.
                .max_idle_connections(0)
                .timeout_global(Some(Duration::from_secs(60)))
                .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
                .user_agent("modelpnt")
                .build()
                .into(),
        })
    }

    pub fn project(&self) -> &str {
        &self.project
    }

    /// Send once. A timeout can mean the mutation committed before the
    /// response was lost, so the caller must reconcile by resource name.
    pub fn request(&self, method: &str, suffix: &str, body: Option<&Value>) -> Result<Value> {
        let payload = validate(&self.project, method, suffix, body)?;
        let url = format!(
            "https://cloudbuild.googleapis.com/v1/projects/{}/locations/{}{}",
            self.project, self.region, suffix
        );
        let token = crate::machine::run_key_command(&self.key_command)
            .map_err(|_| anyhow!("Cloud Build credential command failed"))?;
        ensure!(
            !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
            "invalid Cloud Build credential"
        );
        let auth = format!("Bearer {token}");
        let result = match payload.as_deref() {
            None => self.agent.get(&url).header("Authorization", &auth).call(),
            Some(value) => self.agent.post(&url).header("Authorization", &auth).send_json(value),
        };
        let mut response = result.map_err(|_| anyhow!("Cloud Build request failed; outcome unknown"))?;
        let status = response.status().as_u16();
        // Never read or relay HTTP error bodies, redirect targets or request URLs.
        ensure!((200..300).contains(&status), "Cloud Build HTTP {status}");
        let bytes = response
            .body_mut()
            .with_config()
            .limit(16 * 1024 * 1024)
            .read_to_vec()
            .map_err(|_| anyhow!("cannot read Cloud Build response"))?;
        decode(&bytes)
    }
}

fn decode(bytes: &[u8]) -> Result<Value> {
    let value: Value = serde_json::from_slice(bytes).map_err(|_| anyhow!("invalid Cloud Build response"))?;
    ensure!(value.is_object(), "invalid Cloud Build response");
    ensure!(value.get("error").is_none(), "Cloud Build operation failed");
    Ok(value)
}

fn name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 63
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

// Opaque query values must already be escaped by provider::query_value.
// Escapes are never legal in a path, even for a third-party build id.
fn opaque(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._~%".contains(&b))
        && s.split('%')
            .skip(1)
            .all(|part| part.len() >= 2 && part.as_bytes()[..2].iter().all(u8::is_ascii_hexdigit))
}

fn listing(query: Option<&str>) -> bool {
    let Some(query) = query else { return true };
    let mut size = false;
    let mut token = false;
    for field in query.split('&') {
        match field.split_once('=') {
            Some(("pageSize", n))
                if !size && n.bytes().all(|b| b.is_ascii_digit()) && n.parse::<i32>().is_ok_and(|n| n > 0) =>
            {
                size = true
            }
            Some(("pageToken", t)) if !token && opaque(t) => token = true,
            _ => return false,
        }
    }
    true
}

fn build_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

// A validated request with no payload is a GET. Only create and cancel
// can produce a POST, and cancel cannot override the path's identity.
fn validate<'a>(project: &str, method: &str, suffix: &str, body: Option<&'a Value>) -> Result<Option<Cow<'a, Value>>> {
    ensure!(suffix.len() <= 8192, "Cloud Build request too long");
    let (path, query) = suffix.split_once('?').map_or((suffix, None), |(p, q)| (p, Some(q)));
    match (method, path, query, body) {
        ("GET", "/builds", q, None) if listing(q) => Ok(None),
        ("GET", p, None, None) if p.strip_prefix("/builds/").is_some_and(build_id) => Ok(None),
        ("POST", "/builds", None, Some(build)) if build.is_object() => Ok(Some(Cow::Borrowed(build))),
        ("POST", p, None, supplied) => {
            let id = p
                .strip_prefix("/builds/")
                .and_then(|s| s.strip_suffix(":cancel"))
                .filter(|id| build_id(id))
                .context("invalid Cloud Build mutation")?;
            let canonical = json!({"projectId": project, "id": id});
            if let Some(value) = supplied {
                let fields = value.as_object().context("invalid Cloud Build cancel body")?;
                ensure!(
                    fields.iter().all(|(k, v)| canonical.get(k) == Some(v)),
                    "invalid Cloud Build cancel fields"
                );
            }
            Ok(Some(Cow::Owned(canonical)))
        }
        _ => Err(anyhow!("invalid Cloud Build request")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "12345678-abcd-1234-ba98-fedcba987654";

    #[test]
    fn global_and_regional_build_requests() {
        assert!(name("global") && name("us-east1"));
        for path in [
            "/builds",
            "/builds?pageSize=100",
            "/builds?pageSize=100&pageToken=abc%2F%3D",
            &format!("/builds/{ID}"),
        ] {
            assert!(validate("test", "GET", path, None).unwrap().is_none());
        }
        let build = json!({"steps":[{"name":"test"}]});
        assert_eq!(
            validate("test", "POST", "/builds", Some(&build)).unwrap().as_deref(),
            Some(&build)
        );
    }

    #[test]
    fn cancel_is_bound_to_the_configured_build() {
        let path = format!("/builds/{ID}:cancel");
        let expected = json!({"projectId":"test", "id":ID});
        for body in [None, Some(&json!({})), Some(&expected)] {
            assert_eq!(
                validate("test", "POST", &path, body).unwrap().as_deref(),
                Some(&expected)
            );
        }
        for body in [
            json!({"projectId":"other"}),
            json!({"id":"other"}),
            json!({"name":"other"}),
            json!(null),
        ] {
            assert!(validate("test", "POST", &path, Some(&body)).is_err());
        }
    }

    #[test]
    fn reject_traversal_and_unexpected_query_or_mutation() {
        for bad in ["", "..", "a/b", "a%2fb", "x:443", "a?b", "x\n"] {
            assert!(!name(bad));
        }
        for path in [
            "//example.com/builds",
            "/builds/../jobs",
            "/builds/%2e%2e",
            "/builds?pageToken=x%2",
            "/builds?pageSize=100&pageSize=1",
            "/builds?pageSize=0",
            "/builds?pageToken=abc&projectId=other",
            "/builds/12345678-abcd-1234-ba98-fedcba98765z",
            "/builds/123:cancel",
            "/builds?filter=foo",
            &format!("/builds/{ID}:cancel?projectId=other"),
        ] {
            for method in ["GET", "POST"] {
                assert!(validate("test", method, path, None).is_err(), "{path}");
            }
        }
        assert!(validate("test", "DELETE", "/builds", None).is_err());
        assert!(validate("test", "POST", "/builds", None).is_err());
        assert!(validate("test", "GET", "/builds", Some(&json!({}))).is_err());
    }

    #[test]
    fn no_environment_auth_fallback_or_remote_error_details() {
        let settings = Settings::from_pairs(&[("GOOGLE_PROJECT", "test"), ("GOOGLE_ACCESS_TOKEN", "fake")]);
        assert!(Client::new(&settings, "global").is_err());
        for bytes in [
            br#"{"error":{"message":"private-value"}}"#.as_slice(),
            b"private-value",
            b"[]",
            b"",
        ] {
            let error = decode(bytes).unwrap_err();
            assert!(!format!("{error:#}").contains("private-value"));
        }
        assert_eq!(decode(br#"{"done":true}"#).unwrap(), json!({"done":true}));
    }
}
