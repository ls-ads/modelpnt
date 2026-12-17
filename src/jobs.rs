//! Private, one-shot Cloud Run GPU jobs. Never forward provider objects.
use crate::{cloud_run::Client, dispatch, ops::Ops};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn text<'a>(args: &'a Value, field: &str) -> Result<&'a str> {
    args[field]
        .as_str()
        .filter(|v| !v.is_empty())
        .context("missing job parameter")
}
fn label(s: &str) -> bool {
    (1..=63).contains(&s.len())
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}
fn valid_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
fn definition(args: &Value, project: &str) -> Result<Value> {
    let region = text(args, "region")?;
    let name = text(args, "name")?;
    let image = text(args, "image")?;
    let identity = text(args, "identity")?;
    let inputs = text(args, "inputs")?;
    let outputs = text(args, "outputs")?;
    let worker = text(args, "worker_sha256")?;
    let payload = text(args, "payload_sha256")?;
    ensure!(
        valid_digest(worker) && valid_digest(payload),
        "expected lowercase SHA-256 digests"
    );
    let prefix = format!("{region}-docker.pkg.dev/{project}/");
    let (path, digest) = image
        .strip_prefix(&prefix)
        .and_then(|s| s.split_once("@sha256:"))
        .context("use a pinned regional image in the configured project")?;
    ensure!(
        path.split('/').count() == 2 && path.split('/').all(label) && valid_digest(digest),
        "invalid image digest or path"
    );
    let account = identity
        .strip_suffix(&format!("@{project}.iam.gserviceaccount.com"))
        .context("use a dedicated job identity from the configured project")?;
    ensure!(
        label(account) && (6..=30).contains(&account.len()) && account.as_bytes()[0].is_ascii_lowercase(),
        "invalid job identity"
    );
    ensure!(
        inputs != outputs && [inputs, outputs].iter().all(|b| label(b) && b.len() >= 3),
        "use separate private input and output buckets"
    );
    let volume = |key: &str, bucket: &str, read_only: bool| {
        json!({"name":key,"gcs":{
            "bucket":bucket,"readOnly":read_only,
            "mountOptions":[format!("only-dir={name}"),"uid=10001","gid=10001"]
        }})
    };
    Ok(json!({
        "labels":{"managed-by":"modelpnt","recipe":"grip-l4"},
        "template":{"parallelism":1,"taskCount":1,"template":{
            "serviceAccount":identity,"timeout":"600s","maxRetries":0,
            "gpuZonalRedundancyDisabled":true,"nodeSelector":{"accelerator":"nvidia-l4"},
            "volumes":[volume("inputs",inputs,true),volume("outputs",outputs,false)],
            "containers":[{"image":image,
                "resources":{"limits":{"cpu":"4","memory":"16Gi","nvidia.com/gpu":"1"}},
                "env":[{"name":"WORKER_SHA256","value":worker},{"name":"PAYLOAD_SHA256","value":payload}],
                "volumeMounts":[{"name":"inputs","mountPath":"/inputs"},{"name":"outputs","mountPath":"/outputs"}]
            }]
        }}
    }))
}

fn owned(job: &Value) -> bool {
    job["labels"]["managed-by"] == "modelpnt" && job["labels"]["recipe"] == "grip-l4"
}
fn id(v: &Value) -> Option<&str> {
    v.as_str()?.rsplit('/').next().filter(|s| label(s))
}
fn summary(job: &Value) -> Value {
    let latest = &job["latestCreatedExecution"];
    json!({"name":id(&job["name"]),"state":job["terminalCondition"]["state"],
        "reconciling":job["reconciling"]==true,"execution":id(&latest["name"]),
        "execution_state":latest["completionStatus"],"created":job["createTime"]})
}
fn progress(ex: &Value) -> Value {
    let count = |k: &str| ex[k].as_u64().unwrap_or(0);
    json!({"execution":id(&ex["name"]),"running":count("runningCount"),
        "succeeded":count("succeededCount"),"failed":count("failedCount"),
        "cancelled":count("cancelledCount"),"started":ex["startTime"],"finished":ex["completionTime"]})
}
fn escaped(value: &str) -> String {
    value
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}
fn listing(client: &Client, args: &Value) -> Result<Value> {
    let mut items = Vec::new();
    let mut url = "/jobs?pageSize=100".to_string();
    for _ in 0..100 {
        let reply = client.request("GET", &url, None)?;
        if let Some(rows) = reply["jobs"].as_array() {
            items.extend(rows.iter().filter(|j| owned(j)).map(summary));
        }
        match reply["nextPageToken"].as_str().filter(|t| !t.is_empty()) {
            Some(token) => url = format!("/jobs?pageSize=100&pageToken={}", escaped(token)),
            None => {
                return dispatch::page(
                    items,
                    args["limit"].as_u64().unwrap_or(50) as usize,
                    args["cursor"].as_str(),
                    &dispatch::query_key("list_jobs", args),
                );
            }
        }
    }
    bail!("provider listing exceeded 100 pages")
}

// Recheck cost and concurrency even for a job that was originally ours.
fn runnable(job: &Value) -> bool {
    let t = &job["template"];
    let task = &t["template"];
    let limits = &task["containers"][0]["resources"]["limits"];
    owned(job)
        && job["generation"] == "1"
        && job["terminalCondition"]["state"] == "CONDITION_SUCCEEDED"
        && job["reconciling"] != true
        && job["latestCreatedExecution"].is_null()
        && job["executionCount"].as_u64().unwrap_or(0) == 0
        && t["taskCount"] == 1
        && t["parallelism"] == 1
        && task["maxRetries"] == 0
        && task["timeout"] == "600s"
        && task["gpuZonalRedundancyDisabled"] == true
        && task["nodeSelector"]["accelerator"] == "nvidia-l4"
        && task["containers"].as_array().is_some_and(|a| a.len() == 1)
        && matches!(limits["cpu"].as_str(), Some("4" | "4000m"))
        && matches!(limits["memory"].as_str(), Some("16Gi" | "16384Mi"))
        && limits["nvidia.com/gpu"] == "1"
}

pub fn call(ops: &Ops, tool: &str, args: &Value) -> Result<Value> {
    let region = text(args, "region")?;
    ensure!(
        matches!(region, "us-central1" | "us-east4"),
        "choose us-central1 or us-east4"
    );
    if tool == "list_jobs" {
        return listing(&Client::new(&ops.settings, region)?, args);
    }
    let name = text(args, "name")?;
    ensure!(
        label(name) && name.starts_with("mp-") && name.len() <= 49,
        "use an mp- job name with at most 49 characters"
    );
    let detail = json!({"region":region,"name":name});
    if tool == "plan_job" {
        definition(args, ops.settings.required("GOOGLE_PROJECT")?)?;
        return Ok(
            json!({"name":name,"region":region,"dry_run":true,"accelerator":"nvidia-l4",
            "tasks":1,"parallelism":1,"cpu":4,"memory_gib":16,"timeout_s":600,
            "max_retries":0,"credit_verified":false,"worker_sha256":args["worker_sha256"]}),
        );
    }
    let client = Client::new(&ops.settings, region)?;
    let project = client.project();
    let path = format!("/jobs/{name}");
    let job = if tool == "add_job" {
        Value::Null
    } else {
        let j = client.request("GET", &path, None)?;
        ensure!(
            owned(&j) && id(&j["name"]) == Some(name),
            "job is not managed by Modelpnt"
        );
        j
    };
    let execution = args["execution"].as_str();
    if let Some(ex) = execution {
        ensure!(
            label(ex) && ex.starts_with(&format!("{name}-")),
            "execution must belong to this job"
        );
    }
    if tool == "show_job" {
        let Some(ex) = execution else { return Ok(summary(&job)) };
        return Ok(progress(&client.request(
            "GET",
            &format!("{path}/executions/{ex}"),
            None,
        )?));
    }
    ensure!(args["confirm"] == true, "confirm the job change");
    let (method, url, body) = match tool {
        "add_job" => ("POST", format!("/jobs?jobId={name}"), Some(definition(args, project)?)),
        "run_job" => {
            ensure!(
                runnable(&job),
                "job is changed, pending or already submitted, check job show"
            );
            let etag = text(&job, "etag")?;
            let key = format!("{:x}", Sha256::digest(format!("{project}/{region}/{name}")));
            ops.ledger
                .claim_job(&ops.actor, &key, json!({"name":name,"region":region,"claim":key}))?;
            ("POST", format!("{path}:run"), Some(json!({"etag":etag})))
        }
        "cancel_job" => {
            let ex = execution.context("select an execution")?;
            ("POST", format!("{path}/executions/{ex}:cancel"), Some(json!({})))
        }
        "remove_job" => {
            let latest = &job["latestCreatedExecution"];
            ensure!(
                job["reconciling"] != true && (latest.is_null() || !latest["completionTime"].is_null()),
                "wait for the active execution to finish before removal"
            );
            ("DELETE", format!("{path}?etag={}", escaped(text(&job, "etag")?)), None)
        }
        _ => bail!("unknown job operation"),
    };
    if tool != "run_job" {
        ops.ledger.record(&ops.actor, None, tool, "requested", detail.clone())?;
    }
    let response = client.request(method, &url, body.as_ref());
    let accepted = response
        .as_ref()
        .is_ok_and(|r| r["error"].is_null() && r["name"].is_string());
    ops.ledger.record(
        &ops.actor,
        None,
        tool,
        if accepted { "submitted" } else { "unconfirmed" },
        detail,
    )?;
    let result = response.context("job request unconfirmed, inspect the job before retrying")?;
    ensure!(accepted, "job operation failed, inspect job show");
    Ok(
        json!({"name":name,"region":region,"submitted":true,"operation":id(&result["name"]),
        "execution":execution.or_else(||id(&result["metadata"]["name"]).filter(|s|s.starts_with(&format!("{name}-"))))}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"name":"mp-example","region":"us-central1","image":format!("us-central1-docker.pkg.dev/example/art/grip@sha256:{}","a".repeat(64)),
          "identity":"grip-runner@example.iam.gserviceaccount.com","inputs":"private-in","outputs":"private-out",
          "worker_sha256":"b".repeat(64),"payload_sha256":"c".repeat(64)})
    }
    #[test]
    fn bounded_job_is_single_use() {
        let mut j = definition(&fixture(), "example").unwrap();
        j["generation"] = json!("1");
        j["terminalCondition"] = json!({"state":"CONDITION_SUCCEEDED"});
        assert!(runnable(&j));
        assert!(!summary(&j).to_string().contains("private-in"));
        for ptr in [
            "/template/taskCount",
            "/template/parallelism",
            "/template/template/maxRetries",
        ] {
            let mut altered = j.clone();
            *altered.pointer_mut(ptr).unwrap() = json!(3);
            assert!(!runnable(&altered));
        }
        j["latestCreatedExecution"] = json!({"name":"x"});
        assert!(!runnable(&j));
    }
    #[test]
    fn job_reservation_excludes_another_agent() {
        let ledger = crate::ledger::Ledger::in_memory().unwrap();
        let detail = json!({"claim":"one"});
        ledger.claim_job("mcp:first", "one", detail.clone()).unwrap();
        assert!(ledger.claim_job("mcp:second", "one", detail).is_err());
    }
    #[test]
    fn require_pinned_inputs() {
        for key in ["identity", "image", "worker_sha256", "payload_sha256", "inputs"] {
            let mut a = fixture();
            a[key] = json!("../bad");
            assert!(definition(&a, "example").is_err());
        }
    }
}
