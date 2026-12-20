//! Regional Cloud Build workers. Submission never reads the caller's filesystem.
use crate::{cloud_build::Client, dispatch, ops::Ops, provider::query_value};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn field<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str()
        .filter(|s| !s.is_empty())
        .context("missing build parameter")
}
fn name(s: &str) -> bool {
    (1..=63).contains(&s.len())
        && !s.starts_with('-')
        && !s.ends_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}
fn file(s: &str) -> bool {
    (1..=200).contains(&s.len())
        && !s.starts_with(['.', '-'])
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
fn hash(s: &str) -> String {
    format!("{:x}", Sha256::digest(s))
}
fn list(v: &Value, k: &str) -> Result<Vec<String>> {
    let items: Vec<String> = serde_json::from_str(field(v, k)?)
        .ok()
        .context("expected a JSON array of strings")?;
    ensure!(
        items.len() <= 100 && items.iter().all(|s| s.len() <= 4000 && !s.contains('\0')),
        "invalid build arguments"
    );
    Ok(items)
}
fn request(args: &Value, project: &str, claim: &str) -> Result<Value> {
    let bucket = field(args, "source_bucket")?;
    let object = field(args, "source_object")?;
    let generation = field(args, "source_generation")?;
    let image = field(args, "image")?;
    let identity = field(args, "identity")?;
    let digest = field(args, "source_sha256")?;
    ensure!(sha(digest), "expected the lowercase archive SHA-256");
    ensure!(
        name(bucket)
            && bucket.len() >= 3
            && object.len() <= 1024
            && object.split('/').all(file)
            && (object.ends_with(".tar.gz") || object.ends_with(".zip")),
        "expected a private staged source archive"
    );
    ensure!(
        generation.bytes().all(|b| b.is_ascii_digit()) && generation.parse::<i64>().is_ok_and(|n| n > 0),
        "pin a positive storage generation"
    );
    let (repo, pin) = image.split_once("@sha256:").context("pin the builder by digest")?;
    ensure!(
        repo.contains('/') && repo.split('/').all(file) && sha(pin),
        "invalid builder image"
    );
    let account = identity
        .strip_suffix(&format!("@{project}.iam.gserviceaccount.com"))
        .context("use a dedicated build identity in this project")?;
    ensure!(
        (6..=30).contains(&account.len()) && name(account) && account.as_bytes()[0].is_ascii_lowercase(),
        "invalid build identity"
    );
    let machine = match args["machine"].as_str().unwrap_or("e2-standard-2") {
        "e2-standard-2" => "E2_STANDARD_2",
        "e2-highcpu-8" => "E2_HIGHCPU_8",
        "e2-highcpu-32" => "E2_HIGHCPU_32",
        _ => bail!("unsupported CPU worker"),
    };
    let timeout = args["timeout_s"].as_u64().unwrap_or(1200);
    ensure!((60..=1200).contains(&timeout), "timeout_s must be 60 through 1200");
    let argv = list(args, "args")?;
    let mut step = json!({"name":image,"args":argv});
    if let Some(entry) = args["entrypoint"].as_str() {
        ensure!(file(entry), "entrypoint must be an executable basename");
        step["entrypoint"] = json!(entry);
    }
    let mut build = json!({
        "source":{"storageSource":{"bucket":bucket,"object":object,"generation":generation}},
        "steps":[step],"serviceAccount":format!("projects/{project}/serviceAccounts/{identity}"),
        "timeout":format!("{timeout}s"),"queueTtl":"300s",
        "options":{"machineType":machine,"logging":"GCS_ONLY"},
        "logsBucket":format!("gs://{bucket}/logs"),
        "tags":["modelpnt",format!("mp-{}", &claim[..40]),format!("src-{}",&digest[..40])]
    });
    if args.get("artifacts").is_some() {
        let paths = list(args, "artifacts")?;
        ensure!(
            !paths.is_empty() && paths.iter().all(|p| file(p)),
            "use output filenames without paths or wildcards"
        );
        build["artifacts"] = json!({"objects":{"location":format!("gs://{bucket}/results/$BUILD_ID/"),"paths":paths}});
    }
    Ok(build)
}

fn managed(b: &Value) -> bool {
    b["tags"].as_array().is_some_and(|t| t.iter().any(|v| v == "modelpnt"))
}
fn tag(b: &Value) -> Option<&str> {
    b["tags"]
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .find_map(|s| s.strip_prefix("mp-"))
        .filter(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
}
fn summary(b: &Value) -> Value {
    json!({"build_id":b["id"],"status":b["status"],"machine":b["options"]["machineType"],
        "timeout":b["timeout"],"created":b["createTime"],"started":b["startTime"],
        "finished":b["finishTime"],"managed":managed(b),"submission_id":tag(b)})
}
fn active(b: &Value) -> bool {
    !matches!(
        b["status"].as_str(),
        Some("SUCCESS" | "FAILURE" | "INTERNAL_ERROR" | "TIMEOUT" | "CANCELLED" | "EXPIRED")
    )
}
fn slots(b: &Value) -> u32 {
    if b["options"]["machineType"] == "E2_STANDARD_2" {
        1
    } else {
        2
    }
}
fn fetch(client: &Client) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    let mut url = "/builds?pageSize=100".to_owned();
    for _ in 0..100 {
        let mut r = client.request("GET", &url, None)?;
        if let Some(items) = r["builds"].as_array_mut() {
            rows.append(items);
        }
        match r["nextPageToken"].as_str().filter(|s| !s.is_empty()) {
            None => return Ok(rows),
            Some(next) => url = format!("/builds?pageSize=100&pageToken={}", query_value(next)),
        }
    }
    bail!("too many builds for a complete queue snapshot")
}

pub fn call(ops: &Ops, tool: &str, args: &Value) -> Result<Value> {
    let region = field(args, "region")?;
    ensure!(name(region), "invalid region");
    if matches!(tool, "plan_build" | "run_build") {
        let project = ops.settings.required("GOOGLE_PROJECT")?;
        let logical = field(args, "name")?;
        ensure!(
            name(logical),
            "use a lowercase build name with letters, digits and hyphens"
        );
        let pool = hash(&format!("{project}/{region}"));
        let claim = hash(&format!("{pool}/{logical}"))[..40].to_owned();
        let body = request(args, project, &claim)?;
        let detail = json!({"region":region,"claim":claim,"pool":pool,"slots":slots(&body),
            "request_sha256":hash(&body.to_string())});
        if tool == "plan_build" {
            return Ok(
                json!({"dry_run":true,"name":logical,"region":region,"machine":body["options"]["machineType"],
                "submission_id":claim,"source_sha256":args["source_sha256"],"request_sha256":detail["request_sha256"],
                "timeout_s":args["timeout_s"].as_u64().unwrap_or(1200),"credit_verified":false}),
            );
        }
        ensure!(args["confirm"] == true, "confirm the build");
        let client = Client::new(&ops.settings, region)?;
        ensure!(client.project() == project, "project mismatch");
        let rows = fetch(&client)?;
        let seen: Vec<String> = rows
            .iter()
            .filter(|b| managed(b))
            .filter_map(tag)
            .map(str::to_owned)
            .collect();
        ensure!(!seen.contains(&claim), "build already submitted, inspect build list");
        let running = rows.iter().filter(|b| active(b)).map(slots).sum();
        ops.ledger.claim_build(&ops.actor, &detail, &seen, running)?;
        // Never retry a create, including after a transport timeout.
        let reply = client
            .request("POST", "/builds", Some(&body))
            .context("submission unconfirmed, inspect build list and event list")?;
        let row = &reply["metadata"]["build"];
        let id = field(row, "id").context("submission unconfirmed, reconcile by submission_id")?;
        let result =
            json!({"build_id":id,"region":region,"submission_id":claim,"status":row["status"],"submitted":true});
        ops.ledger.record(&ops.actor, None, tool, "submitted", result.clone())?;
        return Ok(result);
    }
    let client = Client::new(&ops.settings, region)?;
    if tool == "list_builds" {
        let items = fetch(&client)?.iter().map(summary).collect();
        return dispatch::page(
            items,
            args["limit"].as_u64().unwrap_or(50) as usize,
            args["cursor"].as_str(),
            &dispatch::query_key(tool, args),
        );
    }
    let id = field(args, "build_id")?;
    let url = format!("/builds/{id}");
    let row = client.request("GET", &url, None)?;
    ensure!(row["id"] == id, "build ID mismatch");
    if tool == "show_build" {
        return Ok(summary(&row));
    }
    ensure!(
        tool == "cancel_build" && args["confirm"] == true,
        "confirm cancellation"
    );
    ensure!(
        managed(&row) && tag(&row).is_some() && active(&row),
        "only active modelpnt builds can be cancelled"
    );
    let detail = json!({"build_id":id,"region":region});
    ops.ledger.record(&ops.actor, None, tool, "requested", detail.clone())?;
    let cancelled = client.request("POST", &format!("{url}:cancel"), None)?;
    ops.ledger.record(&ops.actor, None, tool, "submitted", detail)?;
    Ok(summary(&cancelled))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value {
        json!({"source_bucket":"private-source","source_object":"stage/source.tar.gz",
            "source_generation":"9007199254740993","source_sha256":"a".repeat(64),
            "identity":"builder@example.iam.gserviceaccount.com","args":"[\"ci.sh\"]","entrypoint":"bash",
            "image":format!("docker.io/library/rust@sha256:{}","b".repeat(64)),"artifacts":"[\"passed.txt\"]"})
    }
    #[test]
    fn standard_worker_is_bounded_and_results_are_private() {
        let b = request(&fixture(), "example", &"a".repeat(40)).unwrap();
        assert_eq!(b["source"]["storageSource"]["generation"], "9007199254740993");
        assert_eq!(b["options"]["machineType"], "E2_STANDARD_2");
        assert_eq!(b["timeout"], "1200s");
        assert_eq!(
            b["artifacts"]["objects"]["location"],
            "gs://private-source/results/$BUILD_ID/"
        );
        assert!(!summary(&b).to_string().contains("private-source"));
        assert!(managed(&b));
    }
    #[test]
    fn refuse_unpinned_jobs_and_local_paths() {
        for (k, v) in [
            ("image", json!("rust:latest")),
            ("source_generation", json!("0")),
            ("machine", json!("gpu")),
            ("timeout_s", json!(1201)),
            ("source_object", json!("../source.zip")),
            ("artifacts", json!("[\"*\"]")),
            ("identity", json!("outside@example.org")),
        ] {
            let mut a = fixture();
            a[k] = v;
            assert!(request(&a, "example", &"b".repeat(40)).is_err());
        }
    }
    #[test]
    fn prevent_double_submit_and_enforce_shared_pool() {
        let l = crate::ledger::Ledger::in_memory().unwrap();
        let claim = |key: &str, n: u32, seen: &[String], active: u32| {
            l.claim_build("mcp:worker", &json!({"pool":"z","claim":key,"slots":n}), seen, active)
        };
        claim("a", 1, &[], 0).unwrap();
        assert!(claim("a", 1, &[], 0).is_err());
        assert!(claim("big", 2, &[], 0).is_err());
        claim("b", 1, &["a".into()], 1).unwrap();
        assert!(claim("c", 1, &[], 0).is_err());
        claim("c", 1, &["a".into(), "b".into()], 1).unwrap();
    }
}
