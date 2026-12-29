//! Stateless Google Colab MCP client. Only the structured result is read.
//! Never forward provider messages, proxy credentials or Python exceptions.

use anyhow::{Context, Result, anyhow, ensure};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Duration;
use ureq::tls::{RootCerts, TlsConfig};

const ENDPOINT: &str = "https://colaboratory.googleapis.com/mcp";

enum Auth {
    Adc { gcloud: PathBuf, config: PathBuf },
    Command(String),
}

/// What a Colab job needs from the service. `Client` is the real one; the
/// job code is tested against a stand-in, so no test reaches the network.
pub trait Colab {
    fn subscription(&self) -> Result<Value>;
    fn runtimes(&self) -> Result<Vec<Value>>;
    fn eligible_specs(&self) -> Result<Vec<Value>>;
    fn create_runtime(&self, runtime_id: &str, key: &Value, request_id: &str) -> Result<Value>;
    fn create_session(&self, runtime: &str, session_id: &str) -> Result<String>;
    /// Only return stdout to the trusted caller writing the user's result file.
    fn execute(&self, session: &str, code: &str) -> Result<Value>;
    fn delete(&self, runtime: &str) -> Result<()>;
}

pub struct Client {
    auth: Auth,
    project: String,
    agent: ureq::Agent,
}

impl Client {
    pub fn new(gcloud: &Path, config_dir: &Path, quota_project: &str) -> Result<Self> {
        ensure!(
            config_dir.join("application_default_credentials.json").is_file(),
            "Colab sign-in required"
        );
        let auth = Auth::Adc {
            gcloud: gcloud.into(),
            config: config_dir.into(),
        };
        Self::build(auth, quota_project)
    }

    pub fn from_command(key_command: &str, quota_project: &str) -> Result<Self> {
        ensure!(!key_command.trim().is_empty(), "missing Google key command");
        Self::build(Auth::Command(key_command.to_owned()), quota_project)
    }

    fn build(auth: Auth, project: &str) -> Result<Self> {
        ensure!(segment(project), "invalid Google quota project");
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(300)))
            .tls_config(TlsConfig::builder().root_certs(RootCerts::PlatformVerifier).build())
            .user_agent("modelpnt")
            .build()
            .into();
        Ok(Self {
            auth,
            project: project.to_owned(),
            agent,
        })
    }

    fn token(&self) -> Result<String> {
        match &self.auth {
            Auth::Command(command) => crate::machine::run_key_command(command),
            Auth::Adc { gcloud, config } => {
                let mut cmd = crate::child::system(gcloud);
                for name in [
                    "HOME",
                    "USERPROFILE",
                    "LOCALAPPDATA",
                    "APPDATA",
                    "TEMP",
                    "TMP",
                    "TMPDIR",
                ] {
                    if let Some(value) = std::env::var_os(name) {
                        cmd.env(name, value);
                    }
                }
                let output = cmd
                    .args(["auth", "application-default", "print-access-token"])
                    .env("CLOUDSDK_CONFIG", config)
                    .env("CLOUDSDK_CORE_DISABLE_PROMPTS", "1")
                    .env(
                        "GOOGLE_APPLICATION_CREDENTIALS",
                        config.join("application_default_credentials.json"),
                    )
                    .output()
                    .map_err(|_| anyhow!("cannot start Google credential helper"))?;
                ensure!(output.status.success(), "Google credential helper failed");
                let token = std::str::from_utf8(&output.stdout).unwrap_or_default().trim();
                ensure!(
                    !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()),
                    "invalid Google credential"
                );
                Ok(token.to_owned())
            }
        }
    }

    fn call(&self, name: &str, arguments: Value) -> Result<Value> {
        let request = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        });
        let mut response = self
            .agent
            .post(ENDPOINT)
            .header("Authorization", format!("Bearer {}", self.token()?))
            .header("X-Goog-User-Project", &self.project)
            .header("Accept", "application/json, text/event-stream")
            .send_json(&request)
            .map_err(|_| anyhow!("Colab request failed ({name})"))?;
        let status = response.status();
        ensure!(status.is_success(), "Colab {name} HTTP {}", status.as_u16());
        let stream = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.starts_with("text/event-stream"));
        let text = response
            .body_mut()
            .with_config()
            .limit(16 * 1024 * 1024)
            .read_to_string()
            .map_err(|_| anyhow!("cannot read Colab response"))?;
        decode(&text, stream, name).with_context(|| format!("Colab {name} failed"))
    }
}

impl Colab for Client {
    fn subscription(&self) -> Result<Value> {
        let data = self.call("get_subscription", json!({}))?;
        let tier = field(&data, "tier")?;
        ensure!(tier.starts_with("SUBSCRIPTION_TIER_"), "invalid subscription tier");
        Ok(json!({"tier": tier}))
    }

    fn runtimes(&self) -> Result<Vec<Value>> {
        let data = self.call("list_runtimes", json!({}))?;
        if data == json!({}) {
            return Ok(vec![]);
        }
        data["runtimes"]
            .as_array()
            .context("invalid Colab runtime listing")?
            .iter()
            .map(runtime)
            .collect()
    }

    fn eligible_specs(&self) -> Result<Vec<Value>> {
        let data = self.call("list_runtime_specs", json!({}))?;
        data["runtimeSpecs"]
            .as_array()
            .context("missing Colab specs")?
            .iter()
            .filter(|s| s["eligible"] == true)
            .map(|s| spec(&s["key"]))
            .collect()
    }

    fn create_runtime(&self, runtime_id: &str, key: &Value, request_id: &str) -> Result<Value> {
        let mut args = json!({"runtime": {"runtimeSpec": spec(key)?}, "requestId": request_id});
        if !runtime_id.is_empty() {
            ensure!(segment(runtime_id), "invalid runtime ID");
            args["runtimeId"] = json!(runtime_id);
        }
        runtime(&self.call("create_runtime", args)?)
    }

    fn create_session(&self, runtime: &str, session_id: &str) -> Result<String> {
        ensure!(runtime_name(runtime), "invalid runtime name");
        let mut args = json!({"parent": runtime});
        if !session_id.is_empty() {
            ensure!(segment(session_id), "invalid session ID");
            args["sessionId"] = json!(session_id);
        }
        let data = self.call("create_session", args)?;
        let name = data["name"].as_str().context("missing Colab session")?;
        ensure!(
            name.strip_prefix(&format!("{runtime}/sessions/")).is_some_and(segment),
            "invalid Colab session"
        );
        Ok(name.to_owned())
    }

    fn execute(&self, session: &str, code: &str) -> Result<Value> {
        let data = self.call(
            "execute_code",
            json!({
                "session": session, "code": code, "executionId": crate::colab_jobs::request_id()
            }),
        )?;
        execution(&data)
    }

    fn delete(&self, runtime: &str) -> Result<()> {
        ensure!(runtime_name(runtime), "invalid runtime name");
        self.call("delete_runtime", json!({"name": runtime, "allowMissing": true}))?;
        Ok(())
    }
}

/// A create reply can be lost after allocation. Look for that exact handle
/// once. A failed listing is never evidence that no runtime exists.
pub(crate) fn reconcile_creation(listing: Result<Vec<Value>>, name: &str, error: anyhow::Error) -> Result<Value> {
    let reason = match listing {
        Ok(list) => {
            if let Some(runtime) = list.into_iter().find(|r| r["name"] == name) {
                return Ok(runtime);
            }
            "runtime absent from the follow-up listing"
        }
        Err(_) => "follow-up listing failed",
    };
    Err(error)
        .with_context(|| format!("creation unconfirmed, {reason}, inspect colab status for {name} before retrying"))
}

fn segment(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
}

fn runtime_name(s: &str) -> bool {
    s.strip_prefix("runtimes/").is_some_and(segment)
}

fn field<'a>(data: &'a Value, key: &str) -> Result<&'a str> {
    data[key].as_str().filter(|s| segment(s)).context("invalid Colab field")
}

fn spec(data: &Value) -> Result<Value> {
    Ok(
        json!({"variant": field(data, "variant")?, "shape": field(data, "shape")?,
              "accelerator": field(data, "accelerator")?}),
    )
}

fn runtime(data: &Value) -> Result<Value> {
    let name = data["name"].as_str().context("missing Colab runtime")?;
    ensure!(runtime_name(name), "invalid Colab runtime name");
    Ok(json!({"name": name, "runtimeSpec": spec(&data["runtimeSpec"])?}))
}

fn execution(data: &Value) -> Result<Value> {
    ensure!(data["executionError"].is_null(), "Colab Python execution failed");
    ensure!(
        data["outputTruncated"].is_null() || data["outputTruncated"] == false,
        "Colab output truncated"
    );
    let stdout = match data.get("stdout") {
        Some(v) => v.as_str().context("invalid Colab stdout")?,
        None => "",
    };
    Ok(json!({"stdout": stdout}))
}

// Only classify allocation failures. Kernel errors can include arbitrary
// program text. Never return provider strings, even if they look like codes.
fn allocation_reason(result: &Value) -> &'static str {
    let error = &result["structuredContent"]["error"];
    let mut text = String::new();
    for value in [
        &error["status"],
        &error["message"],
        &result["structuredContent"]["status"],
        &result["structuredContent"]["message"],
        &result["message"],
    ]
    .into_iter()
    .chain(
        result["content"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|part| &part["text"]),
    ) {
        if let Some(message) = value.as_str() {
            text.push(' ');
            text.push_str(message);
        }
    }
    text.make_ascii_lowercase();
    let has = |patterns: &[&str]| patterns.iter().any(|p| text.contains(p));
    if has(&[
        "captcha",
        "verify your identity",
        "human verification",
        "verify it's you",
    ]) {
        "INTERACTIVE_VERIFICATION"
    } else if has(&[
        "too many sessions",
        "too many active",
        "concurrent session",
        "concurrent runtime",
        "maximum number of",
        "simultaneous session",
        "session limit",
        "runtime limit",
    ]) {
        "SESSION_LIMIT"
    } else if has(&[
        "usage limit",
        "usage restrictions",
        "usage cap",
        "usage quota",
        "usage threshold",
        "usage policy",
        "usage is restricted",
        "due to usage",
        "gpu usage",
        "usage patterns",
    ]) {
        "USAGE_LIMIT"
    } else if has(&[
        "insufficient compute units",
        "not enough compute units",
        "no compute units",
        "out of compute units",
    ]) {
        "INSUFFICIENT_UNITS"
    } else if has(&[
        "capacity",
        "no available",
        "no gpu",
        "no resources",
        "no accelerator",
        "out of resources",
        "no backend",
        "none available",
        "insufficient resources",
        "high demand",
        "try again at a later time",
        "not available",
        "unavailable gpu",
    ]) {
        "AVAILABILITY"
    } else {
        if has(&["failed precondition", "failedprecondition", "precondition failed"]) {
            return "FAILED_PRECONDITION";
        }
        for status in [
            "UNAUTHENTICATED",
            "PERMISSION_DENIED",
            "INVALID_ARGUMENT",
            "FAILED_PRECONDITION",
            "RESOURCE_EXHAUSTED",
            "ALREADY_EXISTS",
            "DEADLINE_EXCEEDED",
            "NOT_FOUND",
            "UNAVAILABLE",
            "ABORTED",
            "INTERNAL",
            "UNIMPLEMENTED",
            "CANCELLED",
            "UNKNOWN",
        ] {
            let key = status.to_ascii_lowercase();
            if text
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|word| word == key)
            {
                return status;
            }
        }
        if has(&["quota", "rate limit", "exhausted", "too many requests"]) {
            "RESOURCE_LIMIT"
        } else if has(&["permission denied", "not authorized", "access denied", "not eligible"]) {
            "ACCESS_DENIED"
        } else if has(&["sign in", "authentication required", "reauthenticat"]) {
            "AUTHENTICATION"
        } else if has(&[
            "cannot allocate",
            "could not allocate",
            "unable to allocate",
            "failed to allocate",
            "cannot connect to gpu",
            "could not connect to gpu",
            "cannot assign",
            "could not assign",
            "unable to assign",
            "failed to assign",
            "assignment failed",
            "cannot connect to a gpu",
            "could not connect to a gpu",
            "unable to connect to a gpu",
            "failed to create runtime",
        ]) {
            "ALLOCATION_FAILED"
        } else if has(&["tool execution failed", "error executing tool", "error calling tool"]) {
            "TOOL_EXECUTION"
        } else {
            match error["code"]
                .as_i64()
                .or_else(|| result["structuredContent"]["code"].as_i64())
                .or_else(|| result["code"].as_i64())
            {
                Some(9) => "FAILED_PRECONDITION",
                Some(8) => "RESOURCE_EXHAUSTED",
                Some(400) => "HTTP_400",
                Some(401) => "HTTP_401",
                Some(403) => "HTTP_403",
                Some(409) => "HTTP_409",
                Some(429) => "HTTP_429",
                Some(500) => "HTTP_500",
                Some(503) => "HTTP_503",
                _ => "UNCLASSIFIED",
            }
        }
    }
}

fn decode(text: &str, stream: bool, operation: &str) -> Result<Value> {
    let parse = |s: &str| serde_json::from_str::<Value>(s).map_err(|_| anyhow!("invalid Colab JSON"));
    let message = if stream {
        let mut reply = None;
        for event in text.replace("\r\n", "\n").split("\n\n") {
            let body = event
                .lines()
                .filter_map(|s| s.strip_prefix("data:"))
                .collect::<Vec<_>>()
                .join("\n");
            if body.trim().is_empty() || body.trim() == "[DONE]" {
                continue;
            }
            let data = parse(&body)?;
            if data["id"] == 1 {
                reply = Some(data);
                break;
            }
        }
        reply.context("incomplete Colab stream")?
    } else {
        parse(text)?
    };
    ensure!(message["id"] == 1 && message["jsonrpc"] == "2.0", "Colab RPC failed");
    let result = &message["result"];
    if operation == "create_runtime" {
        if let Some(error) = message.get("error") {
            anyhow::bail!("Colab RPC failed ({})", allocation_reason(error));
        }
        if result["isError"] == true {
            anyhow::bail!("Colab tool failed ({})", allocation_reason(result));
        }
    }
    ensure!(message.get("error").is_none(), "Colab RPC failed");
    ensure!(
        result.get("isError").is_none() || result["isError"] == false,
        "Colab tool failed"
    );
    // Empty protobuf replies may have no structured data. A missing or
    // malformed RPC envelope still fails, even for idempotent deletion.
    if operation == "delete_runtime"
        && (result == &json!({})
            || result == &json!({"content":[]})
            || result == &json!({"content":[],"isError":false}))
    {
        return Ok(json!({}));
    }
    ensure!(
        result["structuredContent"].is_object(),
        "missing Colab structured result"
    );
    Ok(result["structuredContent"].clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "explicit credentials required, reads Colab metadata only"]
    fn live_read_only() -> Result<()> {
        let gcloud = std::env::var_os("MODELPNT_TEST_GCLOUD").context("missing test gcloud path")?;
        let config = std::env::var_os("MODELPNT_TEST_COLAB_CONFIG").context("missing test config folder")?;
        let project = std::env::var("MODELPNT_TEST_COLAB_PROJECT").map_err(|_| anyhow!("missing test project"))?;
        let client = Client::new(Path::new(&gcloud), Path::new(&config), &project)?;
        client.subscription()?;
        client.runtimes()?;
        client.eligible_specs()?;
        Ok(())
    }

    #[test]
    fn empty_success_is_only_valid_for_delete() {
        let empty = json!({"jsonrpc":"2.0","id":1,"result":{"content":[]}}).to_string();
        assert!(decode(&empty, false, "delete_runtime").is_ok());
        assert!(decode(&empty, false, "list_runtimes").is_err());
        assert!(decode("{}", false, "delete_runtime").is_err());
        assert!(decode("", false, "delete_runtime").is_err());
    }

    #[test]
    fn only_public_runtime_fields_survive_either_transport() {
        let key = json!({"shape":"SHAPE_STANDARD","variant":"VARIANT_GPU","accelerator":"L4"});
        let machine = json!({"name":"runtimes/a-1","runtimeSpec":key,"connectionInfo":{"token":"private"}});
        let reply = json!({"id":1,"jsonrpc":"2.0","result":{"structuredContent":machine,
            "content":[{"text":"private"}]}})
        .to_string();
        let events = format!(": ping\r\n\r\ndata: {{\"method\":\"progress\"}}\r\n\r\ndata: {reply}\r\n\r\n");
        for raw in [
            decode(&events, true, "list_runtimes").unwrap(),
            decode(&reply, false, "list_runtimes").unwrap(),
        ] {
            assert_eq!(runtime(&raw).unwrap(), json!({"name":"runtimes/a-1","runtimeSpec":key}));
        }
    }

    #[test]
    fn reconcile_only_the_requested_runtime() {
        let other = json!({"name":"runtimes/b"});
        let wanted = json!({"name":"runtimes/a"});
        let check = |list| reconcile_creation(list, "runtimes/a", anyhow!("allocation error"));
        assert_eq!(check(Ok(vec![other.clone(), wanted.clone()])).unwrap(), wanted);
        assert!(
            check(Ok(vec![other]))
                .unwrap_err()
                .to_string()
                .contains("runtime absent")
        );
        let msg = format!("{:#}", check(Err(anyhow!("private"))).unwrap_err());
        assert!(msg.contains("listing failed") && !msg.contains("private"));
    }

    #[test]
    fn allocation_errors_are_fixed_codes_only() {
        for (msg, category) in [
            ("RESOURCE_EXHAUSTED: too many active sessions", "SESSION_LIMIT"),
            ("GPU unavailable due to usage limits", "USAGE_LIMIT"),
            ("RESOURCE_EXHAUSTED: no available A100", "AVAILABILITY"),
            ("PERMISSION_DENIED", "PERMISSION_DENIED"),
            ("rpc error: code = FailedPrecondition", "FAILED_PRECONDITION"),
            ("Could not assign a backend", "ALLOCATION_FAILED"),
            ("Tool execution failed.", "TOOL_EXECUTION"),
            ("Error: insufficient compute units", "INSUFFICIENT_UNITS"),
            ("unrecognized reason", "UNCLASSIFIED"),
        ] {
            let raw = json!({"jsonrpc":"2.0","id":1,"result":{"isError":true,
                          "content":[{"type":"text","text":format!("{msg} private")} ]}})
            .to_string();
            let error = decode(&format!("data: {raw}\n\n"), true, "create_runtime").unwrap_err();
            assert_eq!(error.to_string(), format!("Colab tool failed ({category})"));
            assert_eq!(
                decode(&raw, false, "execute_code").unwrap_err().to_string(),
                "Colab tool failed"
            );
        }
        let raw = json!({"jsonrpc":"2.0","id":1,"error":{"code":429,"message":"private"}}).to_string();
        assert_eq!(
            decode(&raw, false, "create_runtime").unwrap_err().to_string(),
            "Colab RPC failed (HTTP_429)"
        );
    }

    #[test]
    fn no_provider_or_kernel_text_in_errors() {
        for raw in [
            json!({"jsonrpc":"2.0","id":1,"error":{"message":"private"}}),
            json!({"jsonrpc":"2.0","id":1,"result":{"isError":true,"structuredContent":{"token":"private"}}}),
        ] {
            assert!(
                !decode(&raw.to_string(), false, "list_runtimes")
                    .unwrap_err()
                    .to_string()
                    .contains("private")
            );
        }
        assert!(decode("data: [DONE]", true, "list_runtimes").is_err());
        assert!(execution(&json!({"outputTruncated":true})).is_err());
        let err = execution(&json!({"executionError":{"value":"private"}})).unwrap_err();
        assert!(!err.to_string().contains("private"));
        assert_eq!(
            execution(&json!({"stdout":"ok","stderr":"private"})).unwrap(),
            json!({"stdout":"ok"})
        );
        assert!(!runtime_name("runtimes/a/sessions/b"));
    }
}
