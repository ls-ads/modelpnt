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
    pub file: &'a crate::recipe::Fetch,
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

fn routes(mut attempt: impl FnMut(&str) -> Result<bool>) -> Result<(&'static str, Vec<&'static str>)> {
    let mut missed = Vec::new();
    for route in ["huggingface", "gcs", "ssh"] {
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
            gcs(ops, job, &self.file.input)
        } else {
            let link = crate::huggingface::Hub::new(&ops.settings)?.download_link(self.file)?;
            Ok(json!({"url":link}))
        }
    }

    pub(super) fn send(&self, ops: &Ops, outside: &dyn Outside, pod: &Instance, job: &Job) -> Result<Value> {
        let started = Instant::now();
        let (route, missed) = routes(|route| {
            let remaining = (self.stop - now()).floor();
            ensure!(remaining >= 1., "weight transfer deadline reached");
            if route == "ssh" {
                // On fallback verify the local copy before sending any bytes.
                let bucket = crate::storage::Bucket::new(&ops.settings, &job.bucket, &job.prefix)?;
                super::sessions::cache_weight(&bucket, self.file)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_stops_at_first_success_and_never_retries() {
        for (index, expected) in ["huggingface", "gcs", "ssh"].iter().enumerate() {
            let mut seen = Vec::new();
            let (actual, missed) = routes(|route| {
                seen.push(route.to_owned());
                Ok(route == *expected)
            })
            .unwrap();
            assert_eq!(&actual, expected);
            assert_eq!(seen, ["huggingface", "gcs", "ssh"][..=index]);
            assert_eq!(missed, seen[..index]);
        }
        assert!(routes(|_| Ok(false)).is_err());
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
