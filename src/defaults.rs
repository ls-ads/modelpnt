//! Per-user defaults for the names an agent would otherwise have to be
//! told on every call: the Colab quota project, the bucket, the folder runs
//! go under, where the batch recipes are, and a session's limits.
//!
//! They are the person's own infrastructure, so they live in the per-user
//! config (`modelpnt config set colab ...`, `modelpnt config set batch ...`)
//! and in no repository. A call that leaves one of these arguments out gets
//! the default, and its result says so under `defaults_used`: nothing is
//! filled in silently. An argument that is given always wins.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

use crate::{colab_sessions, settings::Settings, table::Op};

/// The settings the defaults are read from. The environment and
/// `--env-file` override the config, as for every setting.
pub const PROJECT: &str = "COLAB_QUOTA_PROJECT";
pub const BUCKET: &str = "MODELPNT_BUCKET";
pub const PREFIX_ROOT: &str = "MODELPNT_PREFIX_ROOT";
pub const RECIPES_DIR: &str = "MODELPNT_RECIPES_DIR";
pub const MAX_LIFE_S: &str = "COLAB_SESSION_MAX_LIFE_S";
pub const IDLE_S: &str = "COLAB_SESSION_IDLE_S";
pub const SLOTS: &str = "COLAB_SESSION_SLOTS";

/// The least and most a session default may be: the table's own limits.
pub fn session_limits(key: &str) -> (i64, i64) {
    match key {
        "session-max-life-seconds" => (colab_sessions::MIN_LIFE_S, colab_sessions::MAX_LIFE_S),
        "session-idle-seconds" => (colab_sessions::MIN_IDLE_S, colab_sessions::MAX_IDLE_S),
        _ => (1, colab_sessions::MAX_SLOTS),
    }
}

/// One default: the argument it fills, the setting it is read from, and the
/// command that sets it, said whenever it is missing.
struct Source {
    param: &'static str,
    setting: &'static str,
    set_with: &'static str,
}

const SOURCES: &[Source] = &[
    Source {
        param: "project",
        setting: PROJECT,
        set_with: "modelpnt config set colab --project PROJECT",
    },
    Source {
        param: "bucket",
        setting: BUCKET,
        set_with: "modelpnt config set batch --bucket BUCKET",
    },
    Source {
        param: "prefix",
        setting: PREFIX_ROOT,
        set_with: "modelpnt config set batch --prefix-root FOLDER",
    },
    Source {
        param: "max_life_s",
        setting: MAX_LIFE_S,
        set_with: "modelpnt config set colab --session-max-life-seconds SECONDS",
    },
    Source {
        param: "idle_s",
        setting: IDLE_S,
        set_with: "modelpnt config set colab --session-idle-seconds SECONDS",
    },
    Source {
        param: "slots",
        setting: SLOTS,
        set_with: "modelpnt config set colab --session-slots N",
    },
];

/// The operations whose `project` is the Colab quota project. `add_worker`
/// has a `project` too, which is a VM's and is never defaulted.
const COLAB_OPS: &[&str] = &[
    "status_colab",
    "run_colab",
    "show_colab",
    "stop_colab",
    "start_session",
    "show_session",
    "stop_session",
    "run_pipeline",
    "show_pipeline",
    "stop_pipeline",
];
/// The operations whose `bucket` and `prefix` name a batch run's folder.
const PLACE_OPS: &[&str] = &[
    "run_colab",
    "plan_input",
    "add_input",
    "plan_batch",
    "run_batch",
    "plan_pipeline",
    "run_pipeline",
    "plan_podsession",
    "start_podsession",
];
const SESSION_OPS: &[&str] = &["plan_session", "start_session"];
/// The operations whose `recipe` is a batch recipe, which may be named
/// instead of given as a path.
const RECIPE_OPS: &[&str] = &[
    "run_colab",
    "plan_input",
    "add_input",
    "plan_batch",
    "run_batch",
    "plan_podsession",
    "start_podsession",
];

/// Where a value in the settings came from, in words for a result.
fn origin(settings: &Settings, setting: &str) -> &'static str {
    match settings.origin(setting) {
        Some("config") | None => "per-user config",
        Some(other) => other,
    }
}

fn configured<'a>(settings: &'a Settings, setting: &str) -> Option<&'a str> {
    settings.get(setting).filter(|value| !value.trim().is_empty())
}

/// The folder the batch recipes are in: the configured one, or `recipes`
/// under the working folder when that is where modelpnt was started.
pub fn recipes_dir(settings: &Settings) -> Option<PathBuf> {
    if let Some(dir) = configured(settings, RECIPES_DIR) {
        return Some(PathBuf::from(dir));
    }
    let here = std::env::current_dir().ok()?.join("recipes");
    here.join("batch_common").is_dir().then_some(here)
}

/// Whether a word names a recipe or pipeline, rather than being a path to
/// its file.
pub fn is_name(word: &str) -> bool {
    !word.is_empty()
        && !word.ends_with(".ini")
        && word.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// The recipe.ini of a batch recipe given by name or by path.
pub fn recipe_path(settings: &Settings, word: &str) -> Result<String> {
    if !is_name(word) {
        return Ok(word.to_string());
    }
    let dir = recipes_dir(settings).ok_or_else(|| {
        anyhow!(
            "`{word}` names a recipe, and no recipes folder is configured: give the path to its recipe.ini, or set \
             the folder once with `modelpnt config set batch --recipes-dir FOLDER`"
        )
    })?;
    let file = dir.join(word).join("recipe.ini");
    if !file.is_file() {
        bail!("there is no batch recipe `{word}` in the recipes folder: list_recipes names them");
    }
    Ok(path_text(&file))
}

pub(crate) fn path_text(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// The folder a run's files go under when the call gives no `prefix`: the
/// configured root and the name of what runs. One folder per recipe is a
/// scratch default; give each asset its own `prefix` to keep its files.
fn default_prefix(root: &str, op: &Op, args: &Value) -> Option<String> {
    let subject = match op.name {
        "plan_pipeline" | "run_pipeline" => args["asset"].as_str().map(str::to_string),
        _ => args["recipe"].as_str().map(|recipe| {
            // A path's folder is the recipe's name: recipes/NAME/recipe.ini.
            match is_name(recipe) {
                true => recipe.to_string(),
                false => Path::new(recipe)
                    .parent()
                    .and_then(Path::file_name)
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            }
        }),
    }?;
    is_name(&subject).then(|| format!("{root}/{subject}"))
}

/// Whether this operation takes this default at all, and whether it cannot
/// go on without the argument.
fn takes(op: &Op, args: &Value, param: &str) -> Option<bool> {
    op.param(param)?;
    let given = |name: &str| args.get(name).is_some_and(|v| !v.is_null());
    match param {
        // A pipeline may run on RunPod, which asks Colab nothing: it says
        // so itself when it needs the project and has none.
        "project" if COLAB_OPS.contains(&op.name) => Some(!op.name.ends_with("_pipeline")),
        "bucket" | "prefix" if op.name == "run_colab" => {
            // A held run has no bucket. A detached one has one when it
            // names a folder, or runs a recipe, which reads its inputs there.
            let wanted = args["detach"] == true && (given("prefix") || given("bucket") || given("recipe"));
            wanted.then_some(false)
        }
        "bucket" if op.name == "send_input" => Some(true),
        "bucket" | "prefix" if matches!(op.name, "plan_batch" | "run_batch") && given("local_dir") => None,
        "bucket" | "prefix" if PLACE_OPS.contains(&op.name) => Some(true),
        "max_life_s" if SESSION_OPS.contains(&op.name) => Some(true),
        "idle_s" | "slots" if SESSION_OPS.contains(&op.name) => Some(false),
        _ => None,
    }
}

/// The call's arguments with every default it left out filled in, and what
/// was filled, for the result. Refuses, naming the command that sets the
/// default, when an argument the operation cannot do without is neither
/// given nor configured.
pub fn fill(settings: &Settings, op: &Op, args: &Value) -> Result<(Value, Vec<Value>)> {
    let mut filled = args.clone();
    let mut used = Vec::new();
    if !filled.is_object() {
        return Ok((filled, used));
    }
    if RECIPE_OPS.contains(&op.name)
        && let Some(word) = args["recipe"].as_str().filter(|word| is_name(word))
    {
        filled["recipe"] = json!(recipe_path(settings, word)?);
        used.push(json!({"param": "recipe", "value": word, "from": "the recipes folder"}));
    }
    for source in SOURCES {
        let Some(needed) = takes(op, args, source.param) else {
            continue;
        };
        if args.get(source.param).is_some_and(|v| !v.is_null()) {
            continue;
        }
        let from = origin(settings, source.setting);
        let value = match (source.param, configured(settings, source.setting)) {
            ("prefix", Some(root)) => default_prefix(root, op, args).map(|prefix| json!(prefix)),
            ("max_life_s" | "idle_s" | "slots", Some(text)) => text.parse::<i64>().ok().map(|n| json!(n)),
            (_, Some(text)) => Some(json!(text)),
            (_, None) => None,
        };
        match value {
            Some(value) => {
                used.push(json!({"param": source.param, "value": value, "from": from}));
                filled[source.param] = value;
            }
            None if needed && source.param == "prefix" && configured(settings, source.setting).is_some() => bail!(
                "{} needs `prefix`, the folder in the bucket for this run's files: the configured root alone is \
                 not one. Give `prefix`{}",
                op.name,
                if op.param("asset").is_some() {
                    ", or `asset`, which is put under the root"
                } else {
                    ""
                }
            ),
            None if needed => bail!(
                "{} needs `{}`: give it, or set a default once at a terminal with `{}`",
                op.name,
                source.param,
                source.set_with
            ),
            None => {}
        }
    }
    Ok((filled, used))
}

/// What is configured, for `status` and the plans: the values an agent's
/// calls will get, and the command for each one that is not set.
pub fn summary(settings: &Settings) -> Value {
    let mut set = serde_json::Map::new();
    let mut unset = Vec::new();
    for (name, setting, set_with) in [
        ("project", PROJECT, SOURCES[0].set_with),
        ("bucket", BUCKET, SOURCES[1].set_with),
        ("prefix_root", PREFIX_ROOT, SOURCES[2].set_with),
        ("session_max_life_s", MAX_LIFE_S, SOURCES[3].set_with),
        ("session_idle_s", IDLE_S, SOURCES[4].set_with),
        ("session_slots", SLOTS, SOURCES[5].set_with),
    ] {
        match configured(settings, setting) {
            Some(value) => {
                let value = value.parse::<i64>().map_or(json!(value), |n| json!(n));
                set.insert(name.into(), value);
            }
            None => unset.push(json!({"default": name, "set_with": set_with})),
        }
    }
    set.insert("recipes_folder".into(), json!(recipes_dir(settings).is_some()));
    if recipes_dir(settings).is_none() {
        unset.push(json!({"default": "recipes_folder",
            "set_with": "modelpnt config set batch --recipes-dir FOLDER"}));
    }
    json!({"set": set, "unset": unset,
        "note": "a call that leaves one of these out gets the default and says so under defaults_used; only a \
                 person sets them, at a terminal: config is not an MCP operation"})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table;

    const RECIPES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/recipes");

    fn settings(pairs: &[(&str, &str)]) -> Settings {
        Settings::from_pairs(pairs)
    }

    fn all() -> Settings {
        settings(&[
            (PROJECT, "quota-placeholder"),
            (BUCKET, "bucket-placeholder"),
            (PREFIX_ROOT, "art"),
            (RECIPES_DIR, RECIPES),
            (MAX_LIFE_S, "14400"),
            (IDLE_S, "900"),
            (SLOTS, "3"),
        ])
    }

    fn filled(settings: &Settings, tool: &str, args: Value) -> Result<(Value, Vec<Value>)> {
        fill(settings, table::find(tool).unwrap(), &args)
    }

    fn params(used: &[Value]) -> Vec<&str> {
        used.iter().map(|u| u["param"].as_str().unwrap()).collect()
    }

    #[test]
    fn an_omitted_argument_gets_the_default_and_the_result_says_which() {
        let (args, used) = filled(&all(), "status_colab", json!({})).unwrap();
        assert_eq!(args["project"], "quota-placeholder");
        assert_eq!(
            used,
            [json!({"param": "project", "value": "quota-placeholder", "from": "per-user config"})]
        );
        // A session's limits: the lifetime has no built-in default at all.
        let (args, used) = filled(&all(), "start_session", json!({"confirm": true})).unwrap();
        assert_eq!(
            (&args["max_life_s"], &args["idle_s"], &args["slots"]),
            (&json!(14400), &json!(900), &json!(3))
        );
        assert_eq!(params(&used), ["project", "max_life_s", "idle_s", "slots"]);
        // A recipe by name, its bucket, and a folder under the root.
        let (args, used) = filled(&all(), "plan_batch", json!({"recipe": "unirig", "max_run_s": 600})).unwrap();
        assert!(args["recipe"].as_str().unwrap().ends_with("/recipes/unirig/recipe.ini"));
        assert_eq!(
            (&args["bucket"], &args["prefix"]),
            (&json!("bucket-placeholder"), &json!("art/unirig"))
        );
        assert_eq!(params(&used), ["recipe", "bucket", "prefix"]);
        // A path names its recipe by its folder.
        let path = format!("{RECIPES}/momask/recipe.ini");
        let (args, _) = filled(&all(), "plan_input", json!({"recipe": path})).unwrap();
        assert_eq!(args["prefix"], "art/momask");
    }

    #[test]
    fn a_given_argument_always_wins_and_nothing_is_reported_for_it() {
        let given = json!({"project": "mine", "max_life_s": 600, "idle_s": 60, "slots": 1, "confirm": true});
        let (args, used) = filled(&all(), "start_session", given.clone()).unwrap();
        assert_eq!(args, given);
        assert!(used.is_empty());
        let (args, used) = filled(
            &all(),
            "run_batch",
            json!({"recipe": "a/recipe.ini", "bucket": "b-1", "prefix": "p/q", "max_run_s": 600}),
        )
        .unwrap();
        assert_eq!((&args["bucket"], &args["prefix"]), (&json!("b-1"), &json!("p/q")));
        assert!(used.is_empty());
    }

    #[test]
    fn a_missing_default_is_refused_with_the_command_that_sets_it() {
        let none = settings(&[]);
        let said = |tool: &str, args: Value| filled(&none, tool, args).unwrap_err().to_string();
        assert!(said("status_colab", json!({})).contains("modelpnt config set colab --project PROJECT"));
        assert!(said("plan_session", json!({})).contains("--session-max-life-seconds"));
        let error = said("plan_batch", json!({"recipe": "a/recipe.ini", "max_run_s": 600}));
        assert!(error.contains("modelpnt config set batch --bucket BUCKET"), "{error}");
        // A name that is no recipe in the folder is refused, not guessed at.
        let elsewhere = settings(&[(RECIPES_DIR, RECIPES), (BUCKET, "bucket-placeholder")]);
        let error = filled(&elsewhere, "plan_input", json!({"recipe": "no-such-recipe"}))
            .unwrap_err()
            .to_string();
        assert!(error.contains("there is no batch recipe `no-such-recipe`"), "{error}");
        // idle_s and slots fall back to the table's own defaults.
        let (args, used) = filled(&none, "plan_session", json!({"max_life_s": 600})).unwrap();
        assert!(args.get("idle_s").is_none() && used.is_empty());
    }

    #[test]
    fn a_held_colab_run_gets_no_bucket_and_a_detached_one_only_when_it_names_a_folder() {
        let held = filled(&all(), "run_colab", json!({"code": "print(1)"})).unwrap();
        assert_eq!(params(&held.1), ["project"]);
        let detached = json!({"code": "print(1)", "detach": true, "max_run_s": 600});
        assert_eq!(params(&filled(&all(), "run_colab", detached).unwrap().1), ["project"]);
        let placed = json!({"code": "print(1)", "detach": true, "max_run_s": 600, "prefix": "scratch/one"});
        let (args, used) = filled(&all(), "run_colab", placed).unwrap();
        assert_eq!(args["bucket"], "bucket-placeholder");
        assert_eq!(params(&used), ["project", "bucket"]);
        let recipe = json!({"recipe": "momask", "detach": true, "max_run_s": 600});
        let (args, _) = filled(&all(), "run_colab", recipe).unwrap();
        assert_eq!(args["prefix"], "art/momask");
        // Another operation's `project` is not Colab's and is left alone.
        let worker = filled(&all(), "add_worker", json!({"name": "w"})).unwrap();
        assert!(worker.1.is_empty());
    }

    #[test]
    fn the_summary_names_what_is_set_and_how_to_set_the_rest() {
        let shown = summary(&settings(&[(BUCKET, "bucket-placeholder"), (SLOTS, "2")]));
        assert_eq!(shown["set"]["bucket"], "bucket-placeholder");
        assert_eq!(shown["set"]["session_slots"], 2);
        let unset: Vec<&str> = shown["unset"]
            .as_array()
            .unwrap()
            .iter()
            .map(|u| u["default"].as_str().unwrap())
            .collect();
        assert!(unset.contains(&"project") && unset.contains(&"prefix_root") && !unset.contains(&"bucket"));
        assert!(
            shown["unset"][0]["set_with"]
                .as_str()
                .unwrap()
                .starts_with("modelpnt config set ")
        );
    }

    #[test]
    fn the_config_takes_the_defaults_and_checks_them() {
        use crate::machine::{parse, settings_values};
        let entries = parse(
            "[colab]\nproject = quota-placeholder\nsession-max-life-seconds = 14400\nsession-slots = 2\n\n\
             [batch]\nbucket = bucket-placeholder\nprefix-root = art/props\n",
        )
        .unwrap();
        let (values, problems) = settings_values(&entries);
        assert!(problems.is_empty());
        assert_eq!(values[PROJECT], "quota-placeholder");
        assert_eq!(values[MAX_LIFE_S], "14400");
        assert_eq!(values[BUCKET], "bucket-placeholder");
        assert_eq!(values[PREFIX_ROOT], "art/props");
        for bad in [
            "[batch]\nbucket = gs://x\n",
            "[batch]\nprefix-root = ../x\n",
            "[colab]\nsession-max-life-seconds = 5\n",
            "[colab]\nsession-slots = 99\n",
            "[colab]\nsession-idle-seconds = soon\n",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
