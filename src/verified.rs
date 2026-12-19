//! The capability record: which batch recipe has been seen to run on which
//! platform, and what was measured, from `recipes/verified.ini`.
//!
//! The file holds facts from live runs and is compiled in, so a plan, the
//! recipe list and `status` all say the same thing wherever modelpnt is
//! started. A recipe and platform with no entry has not run there, and
//! nothing here turns silence into a pass.

use std::{collections::BTreeMap, sync::OnceLock};

use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};

const TEXT: &str = include_str!("../recipes/verified.ini");
/// Where a batch recipe can run.
pub const PLATFORMS: &[&str] = &["colab", "runpod"];
const RESULTS: &[&str] = &["passed", "failed", "unknown"];
/// The figures a `measured` section may hold.
const FIGURES: &[&str] = &[
    "platform",
    "total_min",
    "install_min",
    "generate_s",
    "run_s",
    "peak_vram_gb",
    "faces",
    "frames",
    "fps",
    "format",
];

/// One run of a recipe on a platform.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub result: String,
    pub date: String,
    pub gpu: String,
    pub note: String,
}

#[derive(Debug, Default)]
pub struct Record {
    /// By recipe, then platform.
    pub runs: BTreeMap<String, BTreeMap<String, Run>>,
    /// By recipe: the figures read from its runs, as written.
    pub measured: BTreeMap<String, BTreeMap<String, String>>,
}

fn date(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(at, b)| {
            if at == 4 || at == 7 {
                *b == b'-'
            } else {
                b.is_ascii_digit()
            }
        })
}

/// A number, or a range of two written LOW-HIGH.
fn figure(text: &str) -> Option<(f64, f64)> {
    let (low, high) = text.split_once('-').unwrap_or((text, text));
    let (low, high) = (low.trim().parse::<f64>().ok()?, high.trim().parse::<f64>().ok()?);
    (low <= high && low >= 0.0).then_some((low, high))
}

pub fn parse(text: &str) -> Result<Record> {
    let mut record = Record::default();
    for (name, body) in crate::recipe::sections(text)? {
        let Some((recipe, kind)) = name.split_once(' ') else {
            bail!("[{name}] is not `[RECIPE colab]`, `[RECIPE runpod]` or `[RECIPE measured]`");
        };
        if kind == "measured" {
            for (key, value) in &body {
                ensure!(FIGURES.contains(&key.as_str()), "[{name}] has no figure `{key}`");
                let ok = match key.as_str() {
                    "platform" => PLATFORMS.contains(&value.as_str()),
                    "format" => !value.is_empty(),
                    _ => figure(value).is_some(),
                };
                ensure!(ok, "[{name}] `{key}` is a number or LOW-HIGH, not `{value}`");
            }
            record.measured.insert(recipe.to_string(), body);
            continue;
        }
        ensure!(PLATFORMS.contains(&kind), "[{name}] names no platform: colab or runpod");
        let field = |key: &str| body.get(key).cloned().unwrap_or_default();
        let run = Run {
            result: field("result"),
            date: field("date"),
            gpu: field("gpu"),
            note: field("note"),
        };
        ensure!(
            RESULTS.contains(&run.result.as_str()),
            "[{name}] `result` is passed, failed or unknown"
        );
        ensure!(date(&run.date), "[{name}] `date` is YYYY-MM-DD");
        ensure!(!run.gpu.is_empty(), "[{name}] names no `gpu`");
        if let Some(extra) = body
            .keys()
            .find(|key| !["result", "date", "gpu", "note"].contains(&key.as_str()))
        {
            bail!("[{name}] has no field `{extra}`: figures go in `[{recipe} measured]`");
        }
        record
            .runs
            .entry(recipe.to_string())
            .or_default()
            .insert(kind.to_string(), run);
    }
    // A figure with no passed run behind it is not a measurement.
    for recipe in record.measured.keys() {
        ensure!(
            record
                .runs
                .get(recipe)
                .is_some_and(|runs| runs.values().any(|run| run.result == "passed")),
            "[{recipe} measured] has no passed run to have been measured on"
        );
    }
    Ok(record)
}

/// The record shipped with this build.
pub fn record() -> &'static Record {
    static RECORD: OnceLock<Record> = OnceLock::new();
    RECORD.get_or_init(|| parse(TEXT).expect("recipes/verified.ini is checked by the tests"))
}

impl Record {
    /// Whether the recipe has finished a run on the platform.
    pub fn passed(&self, recipe: &str, platform: &str) -> bool {
        self.runs
            .get(recipe)
            .and_then(|runs| runs.get(platform))
            .is_some_and(|run| run.result == "passed")
    }

    /// What is known of a recipe, for a plan or a list: each platform's
    /// run, or `not run`, and the measured figures.
    pub fn of(&self, recipe: &str) -> Value {
        let mut shown = json!({});
        for platform in PLATFORMS {
            shown[*platform] = match self.runs.get(recipe).and_then(|runs| runs.get(*platform)) {
                Some(run) => json!({"result": run.result, "date": run.date, "gpu": run.gpu,
                    "note": if run.note.is_empty() { Value::Null } else { json!(run.note) }}),
                None => json!({"result": "not run"}),
            };
        }
        if let Some(measured) = self.measured.get(recipe) {
            shown["measured"] = json!(measured);
        }
        shown
    }

    /// A whole run's time in seconds, where one was measured: the longest
    /// seen, so an estimate built from it errs late.
    pub fn total_s(&self, recipe: &str) -> Option<i64> {
        let minutes = self.measured.get(recipe)?.get("total_min")?;
        figure(minutes).map(|(_, high)| (high * 60.0) as i64)
    }

    /// The words for a recipe in the README's `Verified` column.
    pub fn cell(&self, recipe: &str) -> String {
        let title = |platform: &str| if platform == "colab" { "Colab" } else { "RunPod" };
        let runs = self.runs.get(recipe);
        let with = |result: &str| -> Vec<String> {
            PLATFORMS
                .iter()
                .filter_map(|platform| {
                    let run = runs?.get(*platform)?;
                    (run.result == result).then(|| format!("{} {}", title(platform), run.gpu))
                })
                .collect()
        };
        let (passed, failed) = (with("passed"), with("failed"));
        match (passed.is_empty(), failed.is_empty()) {
            (false, _) => passed.join(", "),
            (true, false) => format!("no (failed on {})", failed.join(", ")),
            (true, true) => "no".to_string(),
        }
    }

    /// The recipes that have passed on each platform, for `status`.
    pub fn summary(&self) -> Value {
        let mut shown = json!({});
        for platform in PLATFORMS {
            let names: Vec<&str> = self
                .runs
                .keys()
                .filter(|recipe| self.passed(recipe, platform))
                .map(String::as_str)
                .collect();
            shown[*platform] = json!(names);
        }
        shown["note"] = json!("recipes with a finished live run, by platform; plan_pipeline shows the figures");
        shown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const RECIPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes");

    #[test]
    fn every_entry_names_a_batch_recipe_that_exists() {
        let record = parse(TEXT).unwrap();
        assert!(!record.runs.is_empty());
        for recipe in record.runs.keys().chain(record.measured.keys()) {
            let file = Path::new(RECIPES).join(recipe).join("recipe.ini");
            let loaded = crate::recipe::load_batch(&file.to_string_lossy());
            assert!(
                loaded.is_ok(),
                "verified.ini names `{recipe}`, which is no batch recipe"
            );
            assert_eq!(loaded.unwrap().0.name, *recipe);
        }
    }

    /// The first cell of a README table row that links a recipe, and its last.
    fn readme_rows() -> Vec<(String, String)> {
        let text = std::fs::read_to_string(Path::new(RECIPES).join("README.md")).unwrap();
        let mut rows = Vec::new();
        let mut verified_last = false;
        for line in text.lines().filter(|line| line.starts_with('|')) {
            let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
            if cells[0] == "Recipe" {
                verified_last = cells.last() == Some(&"Verified");
                continue;
            }
            let Some(name) = cells[0].strip_prefix('[').and_then(|rest| rest.split(']').next()) else {
                continue;
            };
            if verified_last {
                rows.push((name.to_string(), cells.last().unwrap().to_string()));
            }
        }
        rows
    }

    /// No recipe is claimed verified without an entry: the README's column
    /// is exactly what the record says, for every row.
    #[test]
    fn the_readme_claims_only_what_the_record_holds() {
        let record = record();
        let rows = readme_rows();
        assert!(rows.len() >= 30, "only {} recipe rows were found", rows.len());
        for (recipe, cell) in &rows {
            assert_eq!(
                *cell,
                record.cell(recipe),
                "recipes/README.md says `{cell}` for {recipe}; verified.ini says otherwise"
            );
        }
        // And every recipe with an entry has a row to be shown in.
        for recipe in record.runs.keys() {
            assert!(
                rows.iter().any(|(name, _)| name == recipe),
                "{recipe} has no README row"
            );
        }
    }

    #[test]
    fn the_record_says_what_ran_where_and_nothing_more() {
        let record = record();
        assert!(record.passed("trellis2-512", "colab"));
        assert!(record.passed("trellis2-512", "runpod"));
        assert_eq!(record.cell("trellis2-512"), "Colab A100, RunPod RTX A5000");
        // Started, end not seen: not a pass.
        let started = parse("[unirig runpod]\nresult = unknown\ndate = 2026-12-18\ngpu = RTX 4090\n").unwrap();
        assert!(!started.passed("unirig", "runpod"));
        assert_eq!(started.cell("unirig"), "no");
        assert!(!record.passed("bpt", "colab") && record.passed("bpt", "runpod"));
        assert_eq!(record.of("bpt")["colab"]["result"], "failed");
        // A failure elsewhere is not shown beside a pass.
        assert_eq!(record.cell("bpt"), "RunPod RTX A5000");
        let failed = parse("[bpt colab]\nresult = failed\ndate = 2026-12-18\ngpu = A100\n").unwrap();
        assert_eq!(failed.cell("bpt"), "no (failed on Colab A100)");
        assert_eq!(record.cell("skintokens"), "Colab A100, RunPod RTX A4000");
        assert_eq!(record.cell("hunyuan3d-21"), "RunPod RTX 2000 Ada");
        assert_eq!(record.of("hunyuan3d-21")["colab"]["result"], "not run");
        assert_eq!(record.total_s("trellis2-512"), Some(29 * 60));
        assert_eq!(record.total_s("unirig"), None);
        assert_eq!(record.of("meshanything-v2")["measured"]["faces"], "1687-1725");
        let summary = record.summary();
        assert!(summary["colab"].as_array().unwrap().contains(&json!("momask")));
        assert!(summary["runpod"].as_array().unwrap().contains(&json!("trellis2-512")));
        assert!(!summary["colab"].as_array().unwrap().contains(&json!("hy-motion-1")));
    }

    #[test]
    fn a_malformed_record_is_refused() {
        for (text, why) in [
            ("[unirig]\nresult = passed\n", "is not"),
            (
                "[unirig cloud]\nresult = passed\ndate = 2026-12-18\ngpu = A100\n",
                "platform",
            ),
            (
                "[unirig colab]\nresult = fine\ndate = 2026-12-18\ngpu = A100\n",
                "passed, failed",
            ),
            (
                "[unirig colab]\nresult = passed\ndate = today\ngpu = A100\n",
                "YYYY-MM-DD",
            ),
            ("[unirig colab]\nresult = passed\ndate = 2026-12-18\n", "gpu"),
            (
                "[unirig colab]\nresult = passed\ndate = 2026-12-18\ngpu = A100\ngenerate_s = 72\n",
                "measured",
            ),
            ("[unirig measured]\ngenerate_s = 72\n", "no passed run"),
            (
                "[unirig colab]\nresult = failed\ndate = 2026-12-18\ngpu = A100\n[unirig measured]\ngenerate_s = 72\n",
                "no passed run",
            ),
            (
                "[unirig colab]\nresult = passed\ndate = 2026-12-18\ngpu = A100\n[unirig measured]\nspeed = 3\n",
                "no figure",
            ),
            (
                "[unirig colab]\nresult = passed\ndate = 2026-12-18\ngpu = A100\n[unirig measured]\ngenerate_s = fast\n",
                "LOW-HIGH",
            ),
        ] {
            let error = parse(text).unwrap_err().to_string();
            assert!(error.contains(why), "{text:?}: {error}");
        }
    }
}
