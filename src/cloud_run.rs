//! Fixed-origin Cloud Run v2 transport. Only the jobs layer should consume
//! successful replies, which may contain private configuration.
use crate::settings::Settings;
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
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
        ensure!(name(project) && name(region), "invalid Cloud Run project or region");
        let command = settings
            .key_command("GOOGLE_ACCESS_TOKEN")
            .filter(|s| !s.trim().is_empty())
            .context("configure a Google key command for Cloud Run")?;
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
        ensure!(
            allowed(method, suffix) && (method == "POST" || body.is_none()),
            "invalid Cloud Run request"
        );
        let url = format!(
            "https://run.googleapis.com/v2/projects/{}/locations/{}{}",
            self.project, self.region, suffix
        );
        let token = crate::machine::run_key_command(&self.key_command)
            .map_err(|_| anyhow!("Cloud Run credential command failed"))?;
        ensure!(
            !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
            "invalid Cloud Run credential"
        );
        let auth = format!("Bearer {token}");
        let result = match (method, body) {
            ("GET", None) => self.agent.get(&url).header("Authorization", &auth).call(),
            ("DELETE", None) => self.agent.delete(&url).header("Authorization", &auth).call(),
            ("POST", Some(value)) => self.agent.post(&url).header("Authorization", &auth).send_json(value),
            ("POST", None) => self.agent.post(&url).header("Authorization", &auth).send_empty(),
            _ => unreachable!(),
        };
        let mut response = result.map_err(|_| anyhow!("Cloud Run request failed; outcome unknown"))?;
        let status = response.status().as_u16();
        // Never read or relay HTTP error bodies, redirect targets or request URLs.
        ensure!((200..300).contains(&status), "Cloud Run HTTP {status}");
        let bytes = response
            .body_mut()
            .with_config()
            .limit(16 * 1024 * 1024)
            .read_to_vec()
            .map_err(|_| anyhow!("cannot read Cloud Run response"))?;
        decode(status, &bytes)
    }
}

fn decode(status: u16, bytes: &[u8]) -> Result<Value> {
    if status == 204 && bytes.is_empty() {
        return Ok(json!({}));
    }
    let value: Value = serde_json::from_slice(bytes).map_err(|_| anyhow!("invalid Cloud Run response"))?;
    ensure!(value.is_object(), "invalid Cloud Run response");
    ensure!(value.get("error").is_none(), "Cloud Run operation failed");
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
// Escapes are never legal in a path, even for a third-party operation id.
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
            Some(("pageSize", n)) if !size && n.parse::<u32>().is_ok_and(|n| n > 0) => size = true,
            Some(("pageToken", t)) if !token && opaque(t) => token = true,
            _ => return false,
        }
    }
    true
}

fn allowed(method: &str, suffix: &str) -> bool {
    if suffix.len() > 8192 {
        return false;
    }
    let (path, query) = suffix.split_once('?').map_or((suffix, None), |(p, q)| (p, Some(q)));
    let parts: Vec<_> = path.split('/').collect();
    match (method, parts.as_slice()) {
        ("GET", ["", "jobs"]) => listing(query),
        ("POST", ["", "jobs"]) => query.and_then(|q| q.strip_prefix("jobId=")).is_some_and(name),
        ("GET", ["", "jobs", job]) => name(job) && query.is_none(),
        ("GET", ["", "operations", id]) => {
            query.is_none() && !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        }
        ("POST", ["", "jobs", job]) => job.strip_suffix(":run").is_some_and(name) && query.is_none(),
        ("GET", ["", "jobs", job, "executions"]) => name(job) && listing(query),
        ("GET", ["", "jobs", job, "executions", id]) => name(job) && name(id) && query.is_none(),
        ("POST", ["", "jobs", job, "executions", id]) => {
            name(job) && id.strip_suffix(":cancel").is_some_and(name) && query.is_none()
        }
        ("DELETE", ["", "jobs", job]) => name(job) && query.is_none_or(|q| q.strip_prefix("etag=").is_some_and(opaque)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_and_executions_are_scoped_to_one_location() {
        for (method, suffix) in [
            ("GET", "/jobs"),
            ("GET", "/jobs?pageSize=10&pageToken=abc%2F%3D"),
            ("POST", "/jobs?jobId=modelpnt-test"),
            ("POST", "/jobs/modelpnt-test:run"),
            ("GET", "/jobs/modelpnt-test/executions"),
            ("GET", "/jobs/modelpnt-test/executions/task-123"),
            ("POST", "/jobs/modelpnt-test/executions/task-123:cancel"),
            ("GET", "/operations/abc_123"),
            ("DELETE", "/jobs/modelpnt-test?etag=%22a%2Fb%3D%22"),
        ] {
            assert!(allowed(method, suffix), "{method} {suffix}");
        }
    }

    #[test]
    fn paths_cannot_change_origin_or_escape_or_add_query_fields() {
        for bad in ["", "a/b", "x%2Fy", "x?", "..", "a:80", "name@host", "x\\y", "x\n"] {
            assert!(!name(bad));
        }
        for suffix in [
            "https://example.com/jobs",
            "//example.com/jobs",
            "/jobs/../jobs",
            "/jobs/%2E%2E",
            "/jobs/abc%252Fdef",
            "/jobs/test#fragment",
            "/jobs/test:run?alt=json",
            "/jobs/test?etag=",
            "/jobs/test?etag=a%0",
            "/jobs/test?etag=a&force=true",
            "/jobs?jobId=a&jobId=b",
            "/jobs?pageSize=1&pageSize=2",
            "/jobs/test/executions/..:cancel",
        ] {
            for method in ["GET", "POST", "DELETE"] {
                assert!(!allowed(method, suffix), "{method} {suffix}");
            }
        }
        assert!(!allowed("DELETE", "/jobs"));
        assert!(!allowed("GET", "/jobs/test:run"));
    }

    #[test]
    fn environment_token_and_endpoint_override_cannot_replace_a_key_command() {
        let settings = Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "test-only"),
            ("MODELPNT_GOOGLE_API", "http://127.0.0.1:1"),
        ]);
        assert!(Client::new(&settings, "us-east1").is_err());
    }

    #[test]
    fn malformed_or_failed_operation_never_echoes_its_body() {
        for bytes in [
            br#"{"error":{"message":"private-value"}}"#.as_slice(),
            b"private-value",
            b"[]",
            b"",
        ] {
            let error = decode(200, bytes).unwrap_err();
            assert!(!format!("{error:#}").contains("private-value"));
        }
        assert_eq!(decode(204, b"").unwrap(), json!({}));
        assert_eq!(decode(200, br#"{"done":true}"#).unwrap(), json!({"done":true}));
    }
}
