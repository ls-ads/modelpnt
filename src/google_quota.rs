//! Read only quotas: GPUs and vCPUs for `quota_google`, and vCPUs and disk for a CPU
//! host about to be created or started. Available quota says nothing about
//! live VM inventory.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use super::Google;
use crate::settings::Settings;

/// Use the selected region or the region of the configured deployment zone.
pub fn check(settings: &Settings, region: Option<&str>) -> Result<Value> {
    let region = resolve_region(region, settings.get("GOOGLE_ZONE"))?;
    let google = Google::new(settings)?;
    // Request only quotas. A full projects.get response includes VM metadata.
    let global = compute_metrics(&google.call("GET", "?fields=quotas", None)?)?;
    let path = format!("/regions/{region}?fields=quotas,quotaStatusWarning");
    let regional = compute_metrics(&google.call("GET", &path, None)?)?;
    Ok(json!({"region": region, "global": global, "regional": regional}))
}

/// The vCPU and disk quotas a CPU host counts against, in the same shape
/// as `check`: CPUS_ALL_REGIONS project-wide; CPUS, each family's own
/// `<FAMILY>_CPUS`, SSD_TOTAL_GB (pd-balanced and pd-ssd) and
/// DISKS_TOTAL_GB (pd-standard) in the region. Preemptible quotas are left
/// out: a host runs on demand.
pub fn host(google: &Google, region: &str) -> Result<Value> {
    let region = resolve_region(Some(region), None)?;
    let keep = |metric: &str| {
        !metric.starts_with("PREEMPTIBLE")
            && (cpu_metric(metric) || metric == "SSD_TOTAL_GB" || metric == "DISKS_TOTAL_GB")
    };
    let global = metrics(&google.call("GET", "?fields=quotas", None)?, &keep)?;
    let path = format!("/regions/{region}?fields=quotas,quotaStatusWarning");
    let regional = metrics(&google.call("GET", &path, None)?, &keep)?;
    Ok(json!({"region": region, "global": global, "regional": regional}))
}

fn resolve_region<'a>(region: Option<&'a str>, zone: Option<&'a str>) -> Result<&'a str> {
    let region = region
        .or_else(|| {
            let (region, suffix) = zone?.rsplit_once('-')?;
            (suffix.len() == 1 && suffix.as_bytes()[0].is_ascii_lowercase()).then_some(region)
        })
        .context("supply a region or configure GOOGLE_ZONE")?;
    if region.len() > 63
        || !region.starts_with(|c: char| c.is_ascii_lowercase())
        || !region.ends_with(|c: char| c.is_ascii_digit())
        || !region.contains('-')
        || super::checked(region).is_err()
    {
        bail!("expected a Google Cloud region such as us-central1");
    }
    Ok(region)
}

// A missing metric is unknown. Preserve an explicit zero limit and reject
// incomplete data rather than inferring a zero usage or exposing raw errors.
fn cpu_metric(metric: &str) -> bool {
    matches!(metric, "CPUS" | "CPUS_ALL_REGIONS") || metric.ends_with("_CPUS")
}

fn compute_metrics(response: &Value) -> Result<Value> {
    metrics(response, &|metric| metric.contains("GPU") || cpu_metric(metric))
}

fn metrics(response: &Value, keep: &dyn Fn(&str) -> bool) -> Result<Value> {
    if !response["quotaStatusWarning"].is_null() {
        bail!("Google Cloud could not retrieve regional quotas");
    }
    let quotas = response["quotas"]
        .as_array()
        .context("Google Cloud omitted quota data")?;
    let mut result = serde_json::Map::new();
    for quota in quotas {
        let metric = quota["metric"].as_str().context("missing quota metric")?;
        if !keep(metric) {
            continue;
        }
        if metric.len() > 128
            || !metric
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            bail!("invalid quota metric");
        }
        let limit = quota["limit"].as_f64().context("missing quota limit")?;
        let usage = quota["usage"].as_f64().context("missing quota usage")?;
        if limit < 0.0 || usage < 0.0 || result.contains_key(metric) {
            bail!("invalid or duplicate quota");
        }
        let remaining = (limit - usage).max(0.0);
        result.insert(
            metric.to_owned(),
            json!({"limit": limit, "usage": usage, "remaining": remaining}),
        );
    }
    Ok(Value::Object(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_reads_only_the_project_and_selected_region() {
        let (url, seen) = super::super::tests::stand_in(vec![
            (
                "GET",
                "/projects/my-project?fields=quotas",
                json!({"quotas": [
                    {"metric":"GPUS_ALL_REGIONS","limit":4,"usage":1,"owner":"private"},
                    {"metric":"CPUS_ALL_REGIONS","limit":32,"usage":8}
                ]}),
            ),
            (
                "GET",
                "/regions/us-central1?fields=quotas,quotaStatusWarning",
                json!({"quotas": [
                    {"metric":"CPUS","limit":16,"usage":4},
                    {"metric":"N2_CPUS","limit":12,"usage":10},
                    {"metric":"SSD_TOTAL_GB","limit":500,"usage":360},
                    {"metric":"NVIDIA_L4_GPUS","limit":2,"usage":1},
                    {"metric":"PREEMPTIBLE_NVIDIA_L4_GPUS","limit":0,"usage":0}
                ]}),
            ),
        ]);
        let settings = Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
            ("MODELPNT_GOOGLE_API", &url),
            ("GOOGLE_ZONE", "us-central1-a"),
            ("SSH_KEY_PATH", "/nonexistent/key"),
        ]);
        let report = check(&settings, None).unwrap();
        assert_eq!(
            report,
            json!({
                "region":"us-central1",
                "global":{"CPUS_ALL_REGIONS":{"limit":32.0,"usage":8.0,"remaining":24.0},"GPUS_ALL_REGIONS":{"limit":4.0,"usage":1.0,"remaining":3.0}},
                "regional":{
                    "CPUS":{"limit":16.0,"usage":4.0,"remaining":12.0},
                    "N2_CPUS":{"limit":12.0,"usage":10.0,"remaining":2.0},
                    "NVIDIA_L4_GPUS":{"limit":2.0,"usage":1.0,"remaining":1.0},
                    "PREEMPTIBLE_NVIDIA_L4_GPUS":{"limit":0.0,"usage":0.0,"remaining":0.0}
                }
            })
        );
        let calls = seen.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(
            calls
                .iter()
                .all(|(request, body)| request.starts_with("GET ") && body.is_empty())
        );
    }

    #[test]
    fn a_host_reads_only_cpu_and_disk_quotas() {
        let (url, seen) = super::super::tests::stand_in(vec![
            (
                "GET",
                "/projects/my-project?fields=quotas",
                json!({"quotas": [
                    {"metric":"CPUS_ALL_REGIONS","limit":32,"usage":32,"owner":"private"},
                    {"metric":"GPUS_ALL_REGIONS","limit":0,"usage":0}
                ]}),
            ),
            (
                "GET",
                "/regions/us-east1?fields=quotas,quotaStatusWarning",
                json!({"quotas": [
                    {"metric":"CPUS","limit":24,"usage":0},
                    {"metric":"C2D_CPUS","limit":32,"usage":32},
                    {"metric":"PREEMPTIBLE_CPUS","limit":0,"usage":0},
                    {"metric":"SSD_TOTAL_GB","limit":500,"usage":360},
                    {"metric":"DISKS_TOTAL_GB","limit":4096,"usage":0},
                    {"metric":"NVIDIA_L4_GPUS","limit":0,"usage":0}
                ]}),
            ),
        ]);
        let settings = Settings::from_pairs(&[
            ("GOOGLE_PROJECT", "my-project"),
            ("GOOGLE_ACCESS_TOKEN", "token"),
            ("MODELPNT_GOOGLE_API", &url),
            ("SSH_KEY_PATH", "/nonexistent/key"),
        ]);
        let report = host(&Google::new(&settings).unwrap(), "us-east1").unwrap();
        assert_eq!(
            report["global"],
            json!({"CPUS_ALL_REGIONS":{"limit":32.0,"usage":32.0,"remaining":0.0}})
        );
        let regional: Vec<&String> = report["regional"].as_object().unwrap().keys().collect();
        assert_eq!(regional, ["C2D_CPUS", "CPUS", "DISKS_TOTAL_GB", "SSD_TOTAL_GB"]);
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert!(host(&Google::new(&settings).unwrap(), "../x-1").is_err());
    }

    #[test]
    fn explicit_region_overrides_zone_and_rejects_path_injection() {
        assert_eq!(
            resolve_region(Some("europe-west12"), Some("us-east1-b")).unwrap(),
            "europe-west12"
        );
        assert!(resolve_region(None, None).is_err());
        assert!(resolve_region(None, Some("us-east1")).is_err());
        for invalid in ["us-east1-a", "../other-1", "us-east1?token=1", "us-east1/other-1"] {
            assert!(resolve_region(Some(invalid), None).is_err());
        }
    }

    #[test]
    fn unavailable_quota_does_not_imply_unused_capacity() {
        assert_eq!(compute_metrics(&json!({"quotas":[]})).unwrap(), json!({}));
        for bad in [
            json!({"quotaStatusWarning":{"message":"private"},"quotas":[]}),
            json!({"quotas":[{"metric":"NVIDIA_L4_GPUS","limit":1}]}),
            json!({"quotas":[{"metric":"CPUS","limit":8}]}),
            json!({"error":{"message":"private"}}),
        ] {
            assert!(!compute_metrics(&bad).unwrap_err().to_string().contains("private"));
        }
    }
}
