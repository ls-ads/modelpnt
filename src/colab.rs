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
        decode(&text, stream, name == "delete_runtime").with_context(|| format!("Colab {name} failed"))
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

fn decode(text: &str, stream: bool, deleting: bool) -> Result<Value> {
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
    ensure!(
        message["id"] == 1 && message["jsonrpc"] == "2.0" && message.get("error").is_none(),
        "Colab RPC failed"
    );
    let result = &message["result"];
    ensure!(
        result.get("isError").is_none() || result["isError"] == false,
        "Colab tool failed"
    );
    // Empty protobuf replies may have no structured data. A missing or
    // malformed RPC envelope still fails, even for idempotent deletion.
    if deleting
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
        assert!(decode(&empty, false, true).is_ok());
        assert!(decode(&empty, false, false).is_err());
        assert!(decode("{}", false, true).is_err());
        assert!(decode("", false, true).is_err());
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
            decode(&events, true, false).unwrap(),
            decode(&reply, false, false).unwrap(),
        ] {
            assert_eq!(runtime(&raw).unwrap(), json!({"name":"runtimes/a-1","runtimeSpec":key}));
        }
    }

    #[test]
    fn no_provider_or_kernel_text_in_errors() {
        for raw in [
            json!({"jsonrpc":"2.0","id":1,"error":{"message":"private"}}),
            json!({"jsonrpc":"2.0","id":1,"result":{"isError":true,"structuredContent":{"token":"private"}}}),
        ] {
            assert!(
                !decode(&raw.to_string(), false, false)
                    .unwrap_err()
                    .to_string()
                    .contains("private")
            );
        }
        assert!(decode("data: [DONE]", true, false).is_err());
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
