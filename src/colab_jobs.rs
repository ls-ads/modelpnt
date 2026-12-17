//! Short-lived Colab batch deployments. Never reuse someone else's kernel.
use crate::{colab::Client, interrupt, ops::Ops};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    hash::{BuildHasher, RandomState},
    time::Duration,
};

// Collision avoidance for RPC deduplication, never used for authentication.
pub(crate) fn request_id() -> String {
    let mut bytes = [0u8; 16];
    for part in bytes.chunks_mut(8) {
        part.copy_from_slice(&RandomState::new().hash_one(std::time::SystemTime::now()).to_be_bytes());
    }
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    let s = format!("{:032x}", u128::from_be_bytes(bytes));
    format!("{}-{}-{}-{}-{}", &s[..8], &s[8..12], &s[12..16], &s[16..20], &s[20..])
}

fn plan(args: &Value) -> Result<Value> {
    let gpu = args["accelerator"].as_str().unwrap_or("A100");
    ensure!(matches!(gpu, "A100" | "L4" | "T4"), "unsupported accelerator");
    let shape = if args["highmem"] == true {
        "SHAPE_HIGHMEM"
    } else {
        "SHAPE_STANDARD"
    };
    let code = args["code"].as_str().context("Python code required")?;
    ensure!(
        !code.trim().is_empty() && code.len() <= 4_194_304,
        "expected 1 to 4194304 bytes of Python"
    );
    Ok(json!({
        "runtimeSpec": {"variant":"VARIANT_GPU","accelerator":gpu,"shape":shape},
        "bytes": code.len(),
        "sha256": format!("{:x}",Sha256::digest(code)),
        "billing": "personal Colab compute units",
        "delete_after_run": true
    }))
}

fn owned(name: &str) -> bool {
    name.strip_prefix("runtimes/modelpnt-")
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn release(client: &Client, name: &str) -> Result<()> {
    for delay in [0, 2, 5] {
        std::thread::sleep(Duration::from_secs(delay));
        let _ = client.delete(name);
        if client
            .runtimes()
            .is_ok_and(|list| list.iter().all(|r| r["name"] != name))
        {
            return Ok(());
        }
    }
    bail!("cannot confirm deletion of {name}, check colab status and retry colab stop")
}

struct Lease<'a> {
    client: &'a Client,
    name: &'a str,
    active: bool,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.client.delete(self.name);
        }
    }
}

fn check_interrupt() -> Result<()> {
    ensure!(!interrupt::requested(), "Colab job interrupted");
    Ok(())
}

fn cells(source: &str) -> Vec<String> {
    let encoded = STANDARD.encode(source);
    let mut parts = Vec::new();
    for chunk in encoded.as_bytes().chunks(88000) {
        let op = if parts.is_empty() { "=" } else { "+=" };
        parts.push(format!("_mp_data{op}'{}'", std::str::from_utf8(chunk).unwrap()));
    }
    let digest = Sha256::digest(source);
    parts.last_mut().unwrap().push_str(&format!(
        "\nimport base64, hashlib\n\
         _mp_source = base64.b64decode(_mp_data)\n\
         if hashlib.sha256(_mp_source).hexdigest() != '{digest:x}': raise ValueError('upload mismatch')\n\
         exec(compile(_mp_source, '<modelpnt>', 'exec'))"
    ));
    parts
}

fn execute(client: &Client, name: &str, code: &str, gpu: &str) -> Result<Value> {
    check_interrupt()?;
    let session = client.create_session(name, "")?;
    let probe = client.execute(
        &session,
        "import subprocess\n\
         cmd = ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']\n\
         print(subprocess.check_output(cmd, text=True).splitlines()[0])",
    )?;
    let device = probe["stdout"].as_str().unwrap_or_default().trim();
    ensure!(
        device.split([' ', '-']).any(|s| s == gpu),
        "allocated GPU does not match request"
    );
    let mut output = Value::Null;
    for cell in cells(code) {
        check_interrupt()?;
        output = client.execute(&session, &cell)?;
    }
    Ok(json!({"device":device,"stdout":output["stdout"]}))
}

pub fn call(ops: &Ops, tool: &str, args: &Value) -> Result<Value> {
    let project = args["project"].as_str().context("missing quota project")?;
    ensure!(!project.is_empty(), "missing quota project");
    let mut spec = Value::Null;
    match tool {
        "run_colab" => {
            let preview = plan(args)?;
            if args["confirm"] != true {
                return Ok(json!({"dry_run":true,"plan":preview}));
            }
            spec = preview["runtimeSpec"].clone();
        }
        "stop_colab" => {
            ensure!(args["confirm"] == true, "confirm termination");
            ensure!(
                owned(args["runtime"].as_str().unwrap_or_default()),
                "only named Modelpnt runtimes can be stopped"
            );
        }
        "status_colab" => {}
        _ => bail!("unknown Colab operation"),
    }
    let command = ops
        .settings
        .key_command("COLAB_ACCESS_TOKEN")
        .context("configure a Colab key command first")?;
    let client = Client::from_command(command, project)?;
    let live = client.runtimes()?;
    if tool == "stop_colab" {
        let name = args["runtime"].as_str().unwrap();
        ensure!(live.iter().any(|r| r["name"] == name), "runtime is not active");
        ops.ledger
            .record(&ops.actor, None, tool, "requested", json!({"runtime":name}))?;
        release(&client, name)?;
        let result = json!({"runtime":name,"deleted":true});
        ops.ledger.record(&ops.actor, None, tool, "ok", result.clone())?;
        return Ok(result);
    }
    let subscription = client.subscription()?;
    let eligible = client.eligible_specs()?;
    if tool == "status_colab" {
        return Ok(json!({
            "subscription": subscription, "runtimes": live, "active_count": live.len(),
            "eligible": eligible, "unit_balance_available": false
        }));
    }
    ensure!(
        matches!(
            subscription["tier"].as_str(),
            Some("SUBSCRIPTION_TIER_PRO" | "SUBSCRIPTION_TIER_PRO_PLUS")
        ),
        "expected personal Colab Pro or Pro+"
    );
    ensure!(eligible.contains(&spec), "requested Colab spec is ineligible");
    let id = request_id();
    let short = format!("modelpnt-{}", id.replace('-', ""));
    let name = format!("runtimes/{short}");
    ensure!(live.iter().all(|r| r["name"] != name), "runtime name collision");
    let detail = json!({"runtime":name,"runtimeSpec":spec,"request_id":id,
        "claim":format!("{:x}",Sha256::digest(args["code"].as_str().context("missing code")?))});
    check_interrupt()?;
    ops.ledger.claim_colab(&ops.actor, &detail, &live)?;
    // The server may allocate even if the response is lost. Reconcile this
    // unique request name before doing anything else. Never submit another
    // create or borrow an unrelated runtime to recover.
    let runtime = match client.create_runtime(&short, &spec, &id) {
        Ok(runtime) => runtime,
        Err(error) => match client.runtimes().ok().and_then(|mut list| {
            let index = list.iter().position(|r| r["name"] == name)?;
            Some(list.swap_remove(index))
        }) {
            Some(runtime) => runtime,
            None => {
                ops.ledger.record(&ops.actor, None, tool, "unconfirmed", detail)?;
                return Err(error)
                    .with_context(|| format!("creation unconfirmed, inspect colab status for {name} before retrying"));
            }
        },
    };
    ensure!(runtime["name"] == name, "unexpected runtime name, inspect colab status");
    let mut lease = Lease {
        client: &client,
        name: &name,
        active: true,
    };
    let job = if runtime["runtimeSpec"] == spec {
        execute(
            &client,
            &name,
            args["code"].as_str().unwrap(),
            spec["accelerator"].as_str().unwrap(),
        )
    } else {
        Err(anyhow::anyhow!("allocated Colab spec did not match"))
    };
    let cleanup = release(&client, &name);
    lease.active = false;
    let outcome = if cleanup.is_err() {
        "cleanup_failed"
    } else if job.is_err() {
        "failed"
    } else {
        "ok"
    };
    ops.ledger.record(&ops.actor, None, tool, outcome, detail)?;
    cleanup?;
    Ok(json!({"runtime":name,"deleted":true,"result":job?}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_workers_share_reservations_but_distinct_sources_can_run() {
        let ledger = crate::ledger::Ledger::in_memory().unwrap();
        let a = json!({"claim":"a","runtime":"runtimes/first","request_id":"1"});
        let b = json!({"claim":"b","runtime":"runtimes/second","request_id":"2"});
        ledger.claim_colab("mcp:first", &a, &[]).unwrap();
        ledger.claim_colab("mcp:second", &b, &[]).unwrap();
        assert!(ledger.claim_colab("mcp:second", &a, &[]).is_err());
        ledger.record("mcp:first", None, "run_colab", "ok", a.clone()).unwrap();
        assert!(
            ledger
                .claim_colab("mcp:second", &a, &[json!({"name":"runtimes/first"})])
                .is_err()
        );
        ledger.claim_colab("mcp:second", &a, &[]).unwrap();
    }
    #[test]
    fn preview_never_copies_source() {
        let p = plan(&json!({"code":"secret_code"})).unwrap();
        assert!(!p.to_string().contains("secret_code"));
        assert_eq!(p["runtimeSpec"]["accelerator"], "A100");
        assert!(plan(&json!({"code":" ","accelerator":"L4"})).is_err());
        assert!(plan(&json!({"code":"print(1)","accelerator":"unknown"})).is_err());
    }
    #[test]
    fn unique_and_scoped() {
        let id = request_id();
        assert_ne!(id, request_id());
        assert_eq!(&id[14..15], "4");
        assert!(owned(&format!("runtimes/modelpnt-{}", id.replace('-', ""))));
        assert!(!owned("runtimes/user-session"));
        assert!(!owned("runtimes/modelpnt-../other"));
    }
    #[test]
    fn upload_stays_below_cell_limit() {
        let parts = cells(&"🐻".repeat(50000));
        assert!(parts.len() > 1 && parts.iter().all(|c| c.len() < 95000));
        assert_eq!(parts.iter().filter(|s| s.contains("exec(")).count(), 1);
        assert!(parts.last().unwrap().contains("sha256"));
    }
}
