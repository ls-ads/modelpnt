//! Short-lived capabilities for a single, previously verified weight.
//! Only safe route names and measurements may leave this module.
use super::{Instance, Job, Ops, Outside, colab_jobs, now};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    path::Path,
    time::{Duration, Instant},
};

pub(super) struct Weight<'a> {
    /// None is a private native pack. Its only remote source is a digest-named object.
    pub file: Option<&'a crate::recipe::Fetch>,
    pub path: &'a Path,
    pub remote: &'a str,
    pub sha: &'a str,
    pub size: u64,
    pub stop: f64,
}

const RECEIVER: &str = include_str!("direct_weight.py");

fn exchange_body(bucket: &str, object: &str, source: &str) -> Result<Value> {
    ensure!(
        crate::storage::bucket_name(bucket)
            && object.split('/').all(|s| {
                !s.is_empty()
                    && !s.starts_with('.')
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            }),
        "invalid storage object"
    );
    let resource = format!("projects/_/buckets/{bucket}");
    let options = json!({"accessBoundary":{"accessBoundaryRules":[{
        "availableResource":format!("//storage.googleapis.com/{resource}"),
        "availablePermissions":["inRole:roles/storage.objectViewer"],
        "availabilityCondition":{"expression":format!("resource.name == '{resource}/objects/{object}'")}
    }]}});
    let kind = "urn:ietf:params:oauth:token-type:access_token";
    Ok(json!({"grantType":"urn:ietf:params:oauth:grant-type:token-exchange",
        "requestedTokenType":kind,"subjectTokenType":kind,"subjectToken":source,
        "options":options.to_string()}))
}

fn gcs(ops: &Ops, job: &Job, input: &str) -> Result<Value> {
    ensure!(
        ops.settings.get("MODELPNT_GOOGLE_STORAGE_API").is_none(),
        "local storage stand-in"
    );
    let source = match colab_jobs::storage_token(ops)? {
        Some(token) => token,
        None => crate::machine::run_key_command(
            ops.settings
                .key_command("GOOGLE_ACCESS_TOKEN")
                .context("no Google credential")?,
        )?,
    };
    let object = format!("{}/inputs/{input}", job.prefix);
    let body = exchange_body(&job.bucket, &object, &source)?;
    let mut reply = crate::http::direct(Duration::from_secs(12), false)
        .post("https://sts.googleapis.com/v1/token")
        .content_type("application/json")
        .send(body.to_string().as_bytes())
        .map_err(|_| anyhow::anyhow!("token exchange unavailable"))?;
    ensure!(reply.status().as_u16() == 200, "token exchange refused");
    let text = reply.body_mut().with_config().limit(32768).read_to_string()?;
    let answer: Value = serde_json::from_str(&text)?;
    let bearer = answer["access_token"].as_str().context("no delegated token")?;
    ensure!(bearer != source && colab_jobs::token_ok(bearer), "bad delegated token");
    Ok(
        json!({"url":format!("https://storage.googleapis.com/storage/v1/b/{}/o/{}?alt=media",job.bucket,object.replace('/',"%2F")),"bearer":bearer}),
    )
}

pub(super) fn pack_name(sha: &str) -> String {
    format!("native/{sha}.zip")
}

fn routes(hub: bool, mut attempt: impl FnMut(&str) -> Result<bool>) -> Result<(&'static str, Vec<&'static str>)> {
    let mut missed = Vec::new();
    for route in ["huggingface", "gcs", "ssh"] {
        if route == "huggingface" && !hub {
            continue;
        }
        crate::interrupt::check()?;
        if attempt(route)? {
            return Ok((route, missed));
        }
        missed.push(route);
    }
    anyhow::bail!("no weight transfer completed")
}

impl Weight<'_> {
    fn grant(&self, ops: &Ops, job: &Job, route: &str) -> Result<Value> {
        if route == "gcs" {
            match self.file {
                Some(file) => gcs(ops, job, &file.input),
                None => gcs(ops, job, &pack_name(self.sha)),
            }
        } else {
            let link = crate::huggingface::Hub::new(&ops.settings)?
                .download_link(self.file.context("private packs never use the Hub")?)?;
            Ok(json!({"url":link}))
        }
    }

    pub(super) fn send(&self, ops: &Ops, outside: &dyn Outside, pod: &Instance, job: &Job) -> Result<Value> {
        let started = Instant::now();
        let (route, missed) = routes(self.file.is_some(), |route| {
            let remaining = (self.stop - now()).floor();
            ensure!(remaining >= 1., "weight transfer deadline reached");
            if route == "ssh" {
                // On fallback verify the local copy before sending any bytes.
                if let Some(file) = self.file {
                    let bucket = crate::storage::Bucket::new(&ops.settings, &job.bucket, &job.prefix)?;
                    super::sessions::cache_weight(&bucket, file)?;
                }
                let remaining = (self.stop - now()).floor();
                ensure!(remaining >= 1., "weight transfer deadline reached");
                outside.send(
                    pod,
                    self.path,
                    self.remote,
                    self.size,
                    self.sha,
                    Duration::from_secs(remaining as u64),
                )?;
                return Ok(true);
            }
            if remaining < 45. {
                return Ok(false);
            }
            let Ok(grant) = self.grant(ops, job, route) else {
                return Ok(false);
            };
            let seconds = ((self.stop - now()) / 2.).floor().min(200.);
            if seconds < 10. {
                return Ok(false);
            }
            let request =
                json!({"grant":grant, "path":self.remote, "size":self.size, "sha":self.sha, "seconds":seconds});
            // The first line of stdin is private. No request data goes in
            // the command, program, output, job file or record.
            let reply = outside.python(pod, &request.to_string(), RECEIVER)?;
            Ok(reply.trim() == self.sha)
        })?;
        Ok(
            json!({"source":route,"fallback_from":missed,"bytes":self.size,"sha256":self.sha,
            "elapsed_s":started.elapsed().as_secs_f64()}),
        )
    }
}

/// A probe exercises the same Hub redirect and receiver as a regular run.
/// It never feeds a failed attempt into the fallback selector.
pub(super) fn probe_file(job: &Job) -> Result<&crate::recipe::Fetch> {
    let mut pinned = job.recipe.fetch.iter().filter(|f| f.sha256.is_some());
    let file = pinned.next().context("no pinned checkpoint")?;
    ensure!(pinned.next().is_none(), "probe expects one SHA-256 checkpoint");
    Ok(file)
}

pub(super) fn probe_size(ops: &Ops, job: &Job) -> Result<u64> {
    let file = probe_file(job)?;
    let hub = crate::huggingface::Hub::new(&ops.settings)?;
    let size = hub.size(file)?.context("Hub did not confirm the size")?;
    ensure!((1..=64_u64 << 30).contains(&size), "invalid checkpoint size");
    // Check delegation before spending. Never store the signed URL.
    hub.download_link(file)?;
    Ok(size)
}

fn measurement(reply: &str, size: u64, sha: &str) -> Result<Value> {
    if let Some(code) = reply.trim().strip_prefix("http-").and_then(|s| s.parse::<u16>().ok()) {
        anyhow::bail!("Hub download host returned HTTP {code}");
    }
    let receipt: Value = serde_json::from_str(reply).map_err(|_| anyhow::anyhow!("no verified Hub receipt"))?;
    let elapsed = receipt["elapsed_s"].as_f64().unwrap_or_default();
    let body = receipt["body_s"].as_f64().unwrap_or_default();
    ensure!(
        receipt["sha256"] == sha && receipt["bytes"] == size && body > 0. && body <= elapsed && elapsed <= 270.,
        "invalid Hub receipt"
    );
    Ok(
        json!({"source":"huggingface","bytes":size,"sha256":sha,"elapsed_s":elapsed,
        "body_s":body,"mb_per_s":size as f64 / 1e6 / elapsed,"fallback_from":[]}),
    )
}

pub(super) fn probe(
    ops: &Ops,
    outside: &dyn Outside,
    pod: &Instance,
    job: &Job,
    dir: &str,
    size: u64,
) -> Result<Value> {
    let file = probe_file(job)?;
    let sha = file.sha256.as_deref().context("missing pin")?;
    let link = crate::huggingface::Hub::new(&ops.settings)?.download_link(file)?;
    let host = link
        .strip_prefix("https://")
        .and_then(|s| s.split_once('/'))
        .map(|(host, _)| host)
        .filter(|s| s.bytes().all(|b| b.is_ascii_alphanumeric() || b".-".contains(&b)))
        .context("invalid Hub delivery host")?;
    ensure!(
        host.ends_with(".hf.co") || host.ends_with(".huggingface.co"),
        "unexpected delivery host"
    );
    let request = json!({"probe":true, "grant":{"url":link}, "size":size, "sha":sha,
        "path":format!("{dir}/probe.bin"), "seconds":270});
    let reply = outside.python(pod, &request.to_string(), RECEIVER)?;
    let mut report = measurement(&reply, size, sha)?;
    report["host"] = json!(host);
    Ok(json!({(file.input.clone()): report}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_accepts_only_a_verified_timed_receipt() {
        let reply = json!({"bytes":12000000, "sha256":"pin","elapsed_s":2.0,"body_s":1.8});
        let result = measurement(&reply.to_string(), 12000000, "pin").unwrap();
        assert_eq!(result["mb_per_s"], 6.0);
        assert_eq!(result["source"], "huggingface");
        for (key, value) in [
            ("sha256", json!("wrong")),
            ("bytes", json!(1)),
            ("body_s", json!(0)),
            ("elapsed_s", json!(1.0)),
        ] {
            let mut bad = reply.clone();
            bad[key] = value;
            assert!(measurement(&bad.to_string(), 12000000, "pin").is_err());
        }
        assert!(
            !measurement("private", 1, "pin")
                .unwrap_err()
                .to_string()
                .contains("private")
        );
    }

    #[test]
    fn fallback_stops_at_first_success_and_never_retries() {
        for (index, expected) in ["huggingface", "gcs", "ssh"].iter().enumerate() {
            let mut seen = Vec::new();
            let (actual, missed) = routes(true, |route| {
                seen.push(route.to_owned());
                Ok(route == *expected)
            })
            .unwrap();
            assert_eq!(&actual, expected);
            assert_eq!(seen, ["huggingface", "gcs", "ssh"][..=index]);
            assert_eq!(missed, seen[..index]);
        }
        assert!(routes(true, |_| Ok(false)).is_err());
    }

    #[test]
    fn private_packs_skip_the_hub_and_never_retry() {
        assert_eq!(pack_name("abc"), "native/abc.zip");
        for choice in ["gcs", "ssh"] {
            let mut seen = Vec::new();
            let (used, missed) = routes(false, |route| {
                seen.push(route.to_owned());
                Ok(choice == route)
            })
            .unwrap();
            assert_eq!(used, choice);
            assert_eq!(seen[0], "gcs");
            assert_eq!(missed, seen[..seen.len() - 1]);
            assert_eq!(seen.len(), if choice == "gcs" { 1 } else { 2 });
        }
    }

    #[test]
    fn only_one_staged_object_is_in_the_access_boundary() {
        let body = exchange_body("private-test", "p/inputs/model.safetensors", "local-only").unwrap();
        let options: Value = serde_json::from_str(body["options"].as_str().unwrap()).unwrap();
        let rules = options["accessBoundary"]["accessBoundaryRules"].as_array().unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(
            rules[0]["availablePermissions"],
            json!(["inRole:roles/storage.objectViewer"])
        );
        assert_eq!(
            rules[0]["availabilityCondition"]["expression"],
            "resource.name == 'projects/_/buckets/private-test/objects/p/inputs/model.safetensors'"
        );
        assert!(!options.to_string().contains("local-only"));
        for bad in ["../x", "x' || true", "folder//foo", "x?generation=2"] {
            assert!(exchange_body("private-test", bad, "test").is_err());
        }
    }
}
