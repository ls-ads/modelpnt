//! Model caches filled in advance, so a Pod in that data center starts
//! warm. (COLD-003)
//!
//! A cache is a network volume in one data center, filled by a CPU Pod
//! running the recipe's own download, which needs no GPU. The Pod is
//! terminated as soon as the fill ends, whatever happens. The volume
//! stays, and bills every month until `cache remove`: the plan, `cache
//! list` and `status` all say so. Fanout reuses a cache in a data center
//! it tries.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::{
    ledger::{self, Cache},
    ops::Ops,
    provider::{self, CpuFlavor, InstanceSpec, Provider},
    recipe::{CacheFill, Recipe},
};

/// How long the finished fill waits for its exit code to be read.
const READ_WINDOW_S: u64 = 600;

/// Where the fill writes its exit code, inside the CPU Pod.
const EXIT: &str = "/tmp/modelpnt-fill.exit";

/// The tail of the fill's output, on the container's own disk beside its
/// exit code, so a failed fill can say why before its Pod is terminated.
const LOG: &str = "/tmp/modelpnt-fill.log";

/// How many of the fill's last lines are kept, whole, for modelpnt to read.
const LOG_LINES: u32 = 100;

/// How often a fill is checked.
const POLL: Duration = Duration::from_secs(30);

/// The recipe's fill, or why it has none.
fn fill_of(recipe: &Recipe) -> Result<&CacheFill> {
    recipe
        .cache
        .as_ref()
        .ok_or_else(|| anyhow!("the recipe `{}` says no way to fill a cache without a GPU", recipe.name))
}

/// The cheapest CPU flavor available in this data center that takes the
/// recipe's vCPU count.
fn cheapest(flavors: &[CpuFlavor], data_center: &str, vcpus: u32) -> Option<CpuFlavor> {
    flavors
        .iter()
        .filter(|f| f.data_centers.iter().any(|d| d == data_center))
        .filter(|f| (f.min_vcpus..=f.max_vcpus).contains(&vcpus))
        .min_by(|a, b| {
            let price = |f: &CpuFlavor| f.price_per_vcpu.unwrap_or(f64::MAX);
            price(a).total_cmp(&price(b))
        })
        .cloned()
}

fn round(usd: f64) -> f64 {
    (usd * 100.0).round() / 100.0
}

fn volume_size(ops: &Ops, recipe: &Recipe) -> Result<(u32, String)> {
    let size: u32 = ops.settings.number("RUNPOD_VOLUME_GB", recipe.compute.volume_gb)?;
    let kind = ops
        .settings
        .get_or("RUNPOD_VOLUME_TYPE", &recipe.compute.volume_type)
        .to_string();
    Ok((size, kind))
}

/// What `cache add` would make and what it would cost, before anyone
/// confirms it. Storage is recurring; the fill is once.
pub fn plan(ops: &Ops, recipe_name: &str, data_centers: &[String]) -> Result<Value> {
    plan_with(ops, ops.provider("runpod")?.as_ref(), recipe_name, data_centers)
}

pub fn plan_with(ops: &Ops, provider: &dyn Provider, recipe_name: &str, data_centers: &[String]) -> Result<Value> {
    if data_centers.is_empty() {
        bail!("name at least one data center");
    }
    let recipe = ops.recipe_named(recipe_name)?;
    let fill = fill_of(&recipe)?;
    let (size, kind) = volume_size(ops, &recipe)?;
    let locations = provider.locations()?;
    let flavors = provider.cpu_flavors()?;
    let existing = ops.ledger.caches()?;
    let mut monthly_total = Some(0.0);
    let mut fill_total = Some(0.0);
    let mut sites = Vec::new();
    for dc in data_centers {
        let location = locations
            .iter()
            .find(|l| l.id.eq_ignore_ascii_case(dc))
            .ok_or_else(|| anyhow!("there is no data center `{dc}`"))?;
        if !location.volume_types.iter().any(|t| t == &kind) {
            bail!("{dc} has no {kind} network volumes");
        }
        let held = existing
            .iter()
            .find(|c| c.recipe == recipe.name && c.data_center == location.id);
        let monthly = location.volume_price(&kind).map(|p| round(p * f64::from(size)));
        let flavor = cheapest(&flavors, &location.id, fill.vcpus);
        let fill_usd = flavor
            .as_ref()
            .and_then(|f| f.price_per_vcpu)
            .map(|p| round(p * f64::from(fill.vcpus) * f64::from(fill.minutes) / 60.0));
        let filled = held.is_some_and(|c| c.state == "filled");
        if held.is_none() {
            monthly_total = monthly_total.zip(monthly).map(|(a, b)| a + b);
        }
        if !filled {
            fill_total = fill_total.zip(fill_usd).map(|(a, b)| a + b);
        }
        sites.push(json!({
            "data_center": location.id,
            "volume": match held {
                Some(c) => json!({"existing": c.volume_id, "state": c.state}),
                None => json!({"size_gb": size, "type": kind, "monthly_usd": monthly}),
            },
            "fill": if filled {
                json!("already filled: nothing to do")
            } else {
                json!({"cpu": flavor.as_ref().map(|f| &f.id), "vcpus": fill.vcpus,
                       "about_minutes": fill.minutes, "about_usd": fill_usd,
                       "available": flavor.is_some()})
            },
        }));
    }
    Ok(json!({
        "recipe": recipe.name,
        "data_centers": sites,
        "storage_monthly_usd": monthly_total.map(round),
        "storage_bills": "every month, for each new volume, until `cache remove`",
        "fill_once_usd": fill_total.map(round),
        "confirm": "add with --yes, or confirm: true over MCP, once the person agrees",
    }))
}

/// Make and fill the caches the plan shows. (COLD-003)
pub fn add(ops: &Ops, recipe_name: &str, data_centers: &[String], timeout: Duration) -> Result<Value> {
    add_with(
        ops,
        ops.provider("runpod")?.as_ref(),
        recipe_name,
        data_centers,
        timeout,
        POLL,
    )
}

pub fn add_with(
    ops: &Ops,
    provider: &dyn Provider,
    recipe_name: &str,
    data_centers: &[String],
    timeout: Duration,
    poll: Duration,
) -> Result<Value> {
    let plan = plan_with(ops, provider, recipe_name, data_centers)?;
    let recipe = ops.recipe_named(recipe_name)?;
    let fill = fill_of(&recipe)?;
    let (size, kind) = volume_size(ops, &recipe)?;
    let flavors = provider.cpu_flavors()?;
    let detail = json!({"recipe": recipe.name, "data_centers": data_centers});
    ops.logged(None, "cache-add", detail, || {
        let mut results = Vec::new();
        for site in plan["data_centers"].as_array().into_iter().flatten() {
            let dc = site["data_center"].as_str().unwrap_or_default();
            let held = ops
                .ledger
                .caches()?
                .into_iter()
                .find(|c| c.recipe == recipe.name && c.data_center == dc);
            if held.as_ref().is_some_and(|c| c.state == "filled") {
                results.push(json!({"data_center": dc, "state": "filled", "note": "already filled"}));
                continue;
            }
            let flavor = cheapest(&flavors, dc, fill.vcpus)
                .ok_or_else(|| anyhow!("{dc} has no CPU Pod with {} vCPUs available now", fill.vcpus))?;
            let mut cache = match held {
                Some(cache) => cache,
                None => {
                    // Recorded as made, even if the create's answer was
                    // lost, so the volume never bills unseen. (OPS-003)
                    let price_gb_month = site["volume"]["monthly_usd"].as_f64().map(|m| m / f64::from(size));
                    let cache_of = |volume_id: String| Cache {
                        volume_id,
                        recipe: recipe.name.clone(),
                        data_center: dc.to_string(),
                        size_gb: size,
                        volume_type: kind.clone(),
                        price_gb_month,
                        state: "filling".into(),
                    };
                    let volume = provider::create_volume_recorded(
                        provider,
                        &provider::unique_name(&format!("modelpnt-cache-{}", recipe.name)),
                        dc,
                        size,
                        &kind,
                        |volume| ops.ledger.save_cache(&cache_of(volume.id.clone())),
                    )?;
                    cache_of(volume.id)
                }
            };
            let filled = fill_volume(ops, provider, &recipe, fill, &cache, &flavor, timeout, poll);
            cache.state = if filled.is_ok() { "filled" } else { "partial" }.into();
            ops.ledger.save_cache(&cache)?;
            filled?;
            results.push(cache.summary());
        }
        Ok(json!({"caches": results,
                  "note": "each volume bills every month until `cache remove`; fanout reuses it"}))
    })
}

/// Run the recipe's fill on a CPU Pod and wait for it, then terminate
/// the Pod whatever happened. The fill marks its success with a file
/// named for the revision, so a later fill of another revision is not
/// mistaken for this one.
#[allow(clippy::too_many_arguments)]
fn fill_volume(
    ops: &Ops,
    provider: &dyn Provider,
    recipe: &Recipe,
    fill: &CacheFill,
    cache: &Cache,
    flavor: &CpuFlavor,
    timeout: Duration,
    poll: Duration,
) -> Result<()> {
    let marker = format!(
        "{}/.modelpnt-cache-{}-{}",
        recipe.compute.volume_path, recipe.name, recipe.revision
    );
    let mut env = std::collections::BTreeMap::new();
    if let Some(token) = ops.settings.get("HF_TOKEN") {
        env.insert("HF_TOKEN".to_string(), token.to_string());
    }
    // The provider stops the Pod at this time even if modelpnt is gone.
    let deadline = ledger::rfc3339(ledger::now() + timeout.as_secs_f64() + 600.0);
    let spec = InstanceSpec {
        name: crate::provider::unique_name(&format!("modelpnt-cache-{}", cache.data_center.to_ascii_lowercase())),
        image: recipe.runtime(&fill.runtime)?.image_for(&ops.settings)?,
        data_center: cache.data_center.clone(),
        volume_id: cache.volume_id.clone(),
        env,
        stop_at: Some(deadline),
        registry: ops.settings.get("RUNPOD_REGISTRY_ID").map(str::to_string),
        cpu: Some((flavor.id.clone(), fill.vcpus)),
        command: Some(vec![
            "/bin/bash".into(),
            "-c".into(),
            // The exit code goes to the container's own disk, so a code
            // from an earlier fill on the volume is never read as this one's.
            // Then wait long enough for modelpnt to read the code, and exit:
            // nothing keeps the Pod busy past that, and `stopAt` ends it
            // even if modelpnt is gone.
            // First check the volume is really mounted (exit 3 if not) and
            // show its free space, since the download refuses without room;
            // keep the output's last lines for modelpnt to read. The cut is
            // on whole lines, never mid-line, so no secret is kept as a
            // tail without its head: stripping, here on the machine, needs
            // each one whole. Carriage returns (download progress) become
            // line breaks, so the line count bounds the size. (SAFE-001)
            format!(
                "( mountpoint -q {path} || {{ echo 'modelpnt: no network volume is mounted at {path}'; exit 3; }}; \
                 df -h {path}; {fill} ) 2>&1 | tr '\\r' '\\n' | tail -n {LOG_LINES} > {LOG}; code=${{PIPESTATUS[0]}}; \
                 [ $code = 0 ] && touch {marker}; echo $code > {EXIT}; sleep {READ_WINDOW_S}; exit $code",
                path = recipe.compute.volume_path,
                fill = fill.fill
            ),
        ]),
    };
    // In the ledger at once: a crash or Ctrl-C from here on still leaves
    // the Pod in `status`, by ID, until it is confirmed gone.
    let lease = if ops.actor.starts_with("mcp") {
        Some(ops.ledger.reserve(&ops.actor, "cache-fill", spec.stop_at.as_deref())?)
    } else {
        None
    };
    let pod = crate::provider::create_recorded(provider, recipe, &spec, |pod| {
        ops.ledger.save_working_pod(&ledger::WorkingPod {
            pod_id: pod.id.clone(),
            provider: provider.name().into(),
            data_center: cache.data_center.clone(),
            purpose: "cache fill".into(),
            cost_per_hr: pod.cost_per_hr,
            teardown_error: None,
        })
    })?;
    let waited = (|| -> Result<()> {
        if let Some(lease) = lease {
            lease.check(&ops.ledger, &provider.instance(&pod.id)?)?;
        }
        let end = Instant::now() + timeout;
        while Instant::now() < end {
            crate::interrupt::sleep(poll)?;
            // Not there yet while the fill runs; then its exit code.
            if let Ok(code) = provider.exec(&pod.id, &["cat", EXIT]) {
                if code.trim() == "0" {
                    return Ok(());
                }
                let log = provider.exec(&pod.id, &["cat", LOG]).unwrap_or_default();
                let (category, for_person) = fill_log(ops, &cache.data_center, code.trim(), &log, &spec.env)?;
                // The outermost message, which events record and agents may
                // read, carries the category only; the output is beneath it,
                // shown to the person on the CLI. (SAFE-001)
                let below = anyhow::Error::msg(for_person.unwrap_or_default());
                return Err(below.context(format!(
                    "the fill in {} exited with code {}; why: {category}; the cache is kept as partial: `cache add` again retries it",
                    cache.data_center,
                    code.trim(),
                )));
            }
        }
        bail!(
            "the cache in {} did not fill within {} minutes; it is kept as partial: `cache add` again resumes it",
            cache.data_center,
            timeout.as_secs() / 60
        )
    })();
    let stopped = match provider::terminate(provider, &pod.id) {
        Err(error) => {
            ops.ledger.teardown_failed(&pod.id, "terminate failed")?;
            Err(error)
        }
        _ => {
            ops.ledger.forget_working_pod(&pod.id)?;
            Ok(())
        }
    };
    // Both failures are reported, the teardown's with the Pod's ID.
    match (waited, stopped) {
        (result, Ok(())) => result,
        (Ok(()), Err(error)) => Err(error.context(format!(
            "terminating cache Pod {} failed: it bills until stopped; it stays in `status`",
            pod.id
        ))),
        (Err(fill), Err(error)) => Err(fill.context(format!(
            "and terminating cache Pod {} failed ({error:#}): it bills until stopped; it stays in `status`",
            pod.id
        ))),
    }
}

/// Why a fill failed, as a short category an agent may be told.
fn fill_category(code: &str, log: &str) -> &'static str {
    if code == "3" || log.contains("no network volume is mounted") {
        "volume_not_mounted"
    } else if log.contains("of free space") {
        "not_enough_space"
    } else if log.contains("Download failed") {
        "download_failed"
    } else {
        "fill_failed"
    }
}

/// Remove secrets from text a Pod produced, before anyone sees it: every
/// key and token setting's value, every value the fill was given, each of
/// those as base64 too, and anything shaped like a token wherever it
/// stands (after `:`, `/`, `@`, in a URL's user part, after `Bearer`).
/// (SAFE-001)
pub fn strip_secrets(
    text: &str,
    settings: &crate::settings::Settings,
    given: &std::collections::BTreeMap<String, String>,
) -> String {
    use base64::Engine;
    use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
    let mut values: Vec<String> = settings.secret_values().into_iter().map(str::to_string).collect();
    values.extend(given.values().cloned());
    let mut text = text.to_string();
    // Under six characters a value is too short to find without removing
    // ordinary text that happens to match it: a stated limit.
    for value in values.iter().filter(|v| v.len() >= 6) {
        let mut forms = vec![value.clone()];
        for engine in [&STANDARD, &STANDARD_NO_PAD, &URL_SAFE, &URL_SAFE_NO_PAD] {
            forms.push(engine.encode(value));
        }
        let hex: String = value.bytes().map(|b| format!("{b:02x}")).collect();
        forms.push(hex.to_ascii_uppercase());
        forms.push(hex);
        let url = crate::provider::query_value(value);
        forms.push(url.to_ascii_lowercase());
        forms.push(url);
        let json = serde_json::to_string(value).unwrap_or_default();
        forms.push(json[1..json.len() - 1].to_string());
        forms.sort();
        forms.dedup();
        // The longest first, so a padded form goes whole.
        forms.sort_by_key(|f| std::cmp::Reverse(f.len()));
        for form in forms {
            text = remove_wrapped(&text, &form);
        }
    }
    strip_shapes(&text)
}

/// Remove every occurrence of `form`, also one a program or terminal
/// wrapped across lines: line breaks inside it are passed over.
fn remove_wrapped(text: &str, form: &str) -> String {
    let want: Vec<char> = form.chars().collect();
    let chars: Vec<char> = text.chars().collect();
    let Some(&first) = want.first() else {
        return text.to_string();
    };
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == first {
            let (mut j, mut k) = (i, 0);
            while k < want.len() && j < chars.len() {
                if chars[j] == want[k] {
                    (j, k) = (j + 1, k + 1);
                } else if matches!(chars[j], '\n' | '\r') {
                    j += 1;
                } else {
                    break;
                }
            }
            if k == want.len() {
                out.push_str("[removed]");
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The prefixes of tokens recognised by their shape alone: Hugging Face,
/// Runpod, GitHub's kinds, and the `sk-` keys many services use.
const TOKEN_PREFIXES: [&str; 8] = ["hf_", "rpa_", "ghp_", "gho_", "ghu_", "ghs_", "github_pat_", "sk-"];

/// At `i`, a `Bearer` or `Basic` scheme followed, after any run of spaces
/// or tabs, by a credential: where the scheme's word ends and where the
/// credential ends. `out` is the text before, already stripped.
fn authorization(chars: &[char], i: usize, out: &str) -> Option<(usize, usize)> {
    let token_char = |c: char| c.is_ascii_alphanumeric() || "-_.~+/=".contains(c);
    let word: String = chars[i..chars.len().min(i + 6)]
        .iter()
        .collect::<String>()
        .to_ascii_lowercase();
    let scheme = ["bearer", "basic"].into_iter().find(|s| word.starts_with(s))?;
    let after = i + scheme.len();
    let start = (after..chars.len()).find(|&j| !matches!(chars[j], ' ' | '\t'))?;
    let end = (start..chars.len())
        .find(|&j| !token_char(chars[j]))
        .unwrap_or(chars.len());
    if start == after || end == start {
        return None;
    }
    if scheme == "bearer" {
        return Some((after, end));
    }
    // "basic" is an ordinary word too: only what follows `Authorization`
    // on its line, or decodes to `user:password`, is a credential.
    let line = &out[out.rfind('\n').map_or(0, |n| n + 1)..];
    let token: String = chars[start..end].iter().collect();
    let decodes = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD
            .decode(&token)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .is_some_and(|text| text.contains(':'))
    };
    (line.to_ascii_lowercase().contains("authorization") || decodes).then_some((after, end))
}

/// Token-shaped text: a token with a known prefix anywhere a word can
/// start, a bearer token, a Basic authorization's encoded `user:password`,
/// and the password of a URL's `user:password@`.
fn strip_shapes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..chars.len().min(i + 12)].iter().collect();
        let starts_word = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
        // A known prefix after any separator, not only a space.
        if starts_word && TOKEN_PREFIXES.iter().any(|p| rest.starts_with(p)) {
            let end = (i..chars.len())
                .find(|&j| !(chars[j].is_ascii_alphanumeric() || "_-".contains(chars[j])))
                .unwrap_or(chars.len());
            if end - i > 12 {
                out.push_str("[removed]");
                i = end;
                continue;
            }
        }
        // `Bearer TOKEN` and `Basic USER:PASSWORD` (base64), as in an
        // Authorization header.
        if starts_word && let Some((after, end)) = authorization(&chars, i, &out) {
            out.extend(&chars[i..after]);
            out.push_str(" [removed]");
            i = end;
            continue;
        }
        // `scheme://user:password@host`: the password goes.
        if rest.starts_with("://") {
            let start = i + 3;
            let stop = (start..chars.len())
                .find(|&j| chars[j].is_whitespace() || chars[j] == '/')
                .unwrap_or(chars.len());
            let part: String = chars[start..stop].iter().collect();
            if let Some(at) = part.rfind(['@', '＠'])
                && let Some(colon) = part[..at].find(':')
            {
                out.push_str("://");
                out.push_str(&part[..=colon]);
                out.push_str("[removed]");
                out.push_str(&part[at..]);
                i = stop;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Write a new file only its owner can read: on Unix mode 0600. On Windows
/// it takes the folder's permissions, which admit only the user in the
/// per-user data folder but not in a shared folder given with `--db`.
fn write_private(path: &std::path::Path, text: &str) -> Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
        .open(path)
        .with_context(|| format!("cannot write {}", path.display()))?
        .write_all(text.as_bytes())?;
    Ok(())
}

/// The folder where failed fills' stripped output is kept.
fn fill_logs(ops: &Ops) -> std::path::PathBuf {
    ops.db_path
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_default()
        .join("cache-fills")
}

/// Delete the saved fill logs of one data center; how many went.
fn clear_fill_logs(ops: &Ops, data_center: &str) -> usize {
    let prefix = format!("{}-", data_center.to_ascii_lowercase());
    std::fs::read_dir(fill_logs(ops))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
        .filter(|entry| std::fs::remove_file(entry.path()).is_ok())
        .count()
}

/// Keep a failed fill's output for the person and say why it failed: the
/// stripped text is saved beside the ledger and shown on the command line;
/// an agent is told only the category. (SAFE-001, IFACE-017)
/// Save a failed fill's stripped output and record its category. Returns
/// the category, and for the person on the CLI where the output is saved
/// with its last lines; an agent gets no text.
fn fill_log(
    ops: &Ops,
    data_center: &str,
    code: &str,
    log: &str,
    given: &std::collections::BTreeMap<String, String>,
) -> Result<(&'static str, Option<String>)> {
    let category = fill_category(code, log);
    let text = strip_secrets(log, &ops.settings, given);
    let dir = fill_logs(ops);
    std::fs::create_dir_all(&dir)?;
    // Unique, so two fills ending in the same second keep both logs.
    let file = dir.join(format!(
        "{}.log",
        provider::unique_name(&format!(
            "{}-{}",
            data_center.to_ascii_lowercase(),
            ledger::timestamp(ledger::now()).replace([' ', ':', '-'], "")
        ))
    ));
    write_private(&file, &text)?;
    ops.ledger.record(
        &ops.actor,
        None,
        "cache-fill-log",
        category,
        json!({"data_center": data_center, "exit_code": code}),
    )?;
    Ok(if ops.actor.starts_with("mcp") {
        (
            category,
            Some("the fill's output is saved for the person, who can read it on this machine".into()),
        )
    } else {
        let tail: Vec<&str> = text.lines().rev().take(15).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        (
            category,
            Some(format!("saved in {}:\n{}", file.display(), tail.join("\n"))),
        )
    })
}

/// Every cache, with what each costs a month.
pub fn list(ops: &Ops) -> Result<Value> {
    let caches = ops.ledger.caches()?;
    let monthly: Option<f64> = caches.iter().map(Cache::monthly_usd).sum();
    Ok(json!({
        "items": caches.iter().map(Cache::summary).collect::<Vec<_>>(),
        "monthly_usd": monthly.map(round),
    }))
}

/// Delete a cache's volume, named by its data center or volume ID.
pub fn remove(ops: &Ops, key: &str) -> Result<Value> {
    remove_with(ops, ops.provider("runpod")?.as_ref(), key)
}

pub fn remove_with(ops: &Ops, provider: &dyn Provider, key: &str) -> Result<Value> {
    let matching: Vec<Cache> = ops
        .ledger
        .caches()?
        .into_iter()
        .filter(|c| c.volume_id == key || c.data_center.eq_ignore_ascii_case(key))
        .collect();
    let cache = match matching.as_slice() {
        [one] => one.clone(),
        [] => bail!("there is no cache `{key}`: `cache list` shows them"),
        _ => bail!("more than one cache is in {key}: name its volume ID"),
    };
    if let Some(d) = ops
        .ledger
        .deployments()?
        .into_iter()
        .find(|d| d.volume_id.as_deref() == Some(cache.volume_id.as_str()))
    {
        bail!("deployment `{}` uses this volume: terminate it first", d.name);
    }
    // A fill still running, or a Pod made outside the ledger, would be left
    // without its volume and billing: ask the provider, and refuse if it
    // cannot say. (OPS-003)
    let using: Vec<String> = provider
        .instances()
        .context("cannot list the provider's Pods to check none still uses this cache")?
        .into_iter()
        .filter(|i| i.mounts.iter().any(|(volume, _)| *volume == cache.volume_id))
        .map(|i| i.id)
        .chain(
            ops.ledger
                .working_pods()?
                .into_iter()
                .filter(|p| p.purpose == "cache fill" && p.data_center == cache.data_center)
                .map(|p| p.pod_id),
        )
        .collect();
    if !using.is_empty() {
        bail!(
            "Pod {} still uses this cache: wait for its fill to end, or `modelpnt instance terminate POD_ID --yes`, then remove it",
            using.join(", ")
        );
    }
    ops.logged(None, "cache-remove", json!({"volume_id": cache.volume_id}), || {
        match provider.delete_volume(&cache.volume_id) {
            Err(error) if provider::status_of(&error) != Some(404) => return Err(error),
            _ => {}
        }
        ops.ledger.remove_cache(&cache.volume_id)?;
        // Its saved fill logs go with it; the ledger's category events stay.
        let cleared = clear_fill_logs(ops, &cache.data_center);
        Ok(
            json!({"removed": cache.volume_id, "data_center": cache.data_center, "fill_logs_cleared": cleared,
                  "monthly_usd_saved": cache.monthly_usd()}),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ledger::Ledger,
        provider::{Instance, Location, Volume},
        settings::Settings,
    };
    use std::sync::Mutex;

    /// A provider whose fill finishes on the first check, or never.
    struct Fake {
        deadline: Mutex<Option<String>>,
        /// The fill's exit code once it ends, or None while it runs.
        fills: Option<&'static str>,
        /// Terminate answers with a server error.
        terminate_fails: bool,
        calls: Mutex<Vec<String>>,
        /// Pods the provider lists, with their mounted volumes.
        listed: Mutex<Vec<Instance>>,
    }

    impl Fake {
        fn new(fills: Option<&'static str>) -> Fake {
            Fake {
                fills,
                terminate_fails: false,
                deadline: Mutex::new(None),
                calls: Mutex::new(Vec::new()),
                listed: Mutex::new(Vec::new()),
            }
        }
        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
        fn log(&self, call: String) {
            self.calls.lock().unwrap().push(call);
        }
    }

    impl Provider for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn create_instance(&self, _: &Recipe, spec: &InstanceSpec) -> Result<Instance> {
            assert!(spec.cpu.is_some(), "a cache is filled by a CPU Pod");
            assert!(spec.stop_at.is_some(), "with a deadline the provider enforces");
            assert!(!spec.env.contains_key("QW_API_KEY"), "the fill needs no endpoint key");
            // Its output is cut on whole lines, never mid-line. (SAFE-001)
            let command = spec.command.as_ref().unwrap().join(" ");
            assert!(command.contains("| tail -n 100 >"), "{command}");
            assert!(!command.contains("tail -c"), "never a byte cut: {command}");
            *self.deadline.lock().unwrap() = spec.stop_at.clone();
            self.log(format!("create cpu pod {} on {}", spec.data_center, spec.volume_id));
            Ok(Instance {
                id: "cpupod".into(),
                ..Default::default()
            })
        }
        fn instance(&self, id: &str) -> Result<Instance> {
            Ok(Instance {
                id: id.into(),
                stop_at: Some(self.deadline.lock().unwrap().clone()),
                ..Default::default()
            })
        }
        fn instances(&self) -> Result<Vec<Instance>> {
            Ok(self.listed.lock().unwrap().clone())
        }
        fn act(&self, id: &str, action: crate::provider::Action, _: Option<&str>) -> Result<Option<Instance>> {
            self.log(format!("{action:?} {id}"));
            if self.terminate_fails {
                bail!("HTTP 500");
            }
            Ok(None)
        }
        fn set_image(&self, _: &str, _: &str) -> Result<Instance> {
            unreachable!()
        }
        fn reconfigure(&self, _: &str, _: &str, _: &std::collections::BTreeMap<String, String>) -> Result<Instance> {
            unreachable!()
        }
        fn exec(&self, _: &str, command: &[&str]) -> Result<String> {
            if command == ["cat", LOG] {
                return Ok(FAILED_LOG.into());
            }
            assert_eq!(command, ["cat", EXIT]);
            match self.fills {
                Some(code) => Ok(format!("{code}\n")),
                None => bail!("not yet"),
            }
        }
        fn volumes(&self) -> Result<Vec<Volume>> {
            // Checked for the new volume's name before it is made.
            Ok(Vec::new())
        }
        fn volume(&self, _: &str) -> Result<Volume> {
            unreachable!()
        }
        fn create_volume(&self, _: &str, dc: &str, size: u32, _: &str) -> Result<Volume> {
            self.log(format!("create volume {dc} {size}"));
            Ok(Volume {
                id: format!("vol-{dc}"),
                ..Default::default()
            })
        }
        fn delete_volume(&self, id: &str) -> Result<()> {
            self.log(format!("delete volume {id}"));
            Ok(())
        }
        fn locations(&self) -> Result<Vec<Location>> {
            Ok(vec![Location {
                id: "EU-RO-1".into(),
                region: "EUROPE".into(),
                volume_types: vec!["STANDARD".into()],
                gpu_stock: Vec::new(),
                volume_price: vec![("STANDARD".into(), 0.07)],
            }])
        }
        fn cpu_flavors(&self) -> Result<Vec<CpuFlavor>> {
            let flavor = |id: &str, price: f64| CpuFlavor {
                id: id.into(),
                min_vcpus: 2,
                max_vcpus: 32,
                price_per_vcpu: Some(price),
                data_centers: vec!["EU-RO-1".into()],
            };
            Ok(vec![flavor("dear", 0.10), flavor("cheap", 0.03)])
        }
    }

    /// What a fill without room printed, with a token it should never show.
    const FAILED_LOG: &str = "Filesystem Size Used Avail\noverlay 15G 1G 14G /runpod-volume\n\
        token=hf_abcdefghijklmnopqrstuv secret-value-123\n\
        Download failed: The remaining files need 42.9 GiB of free space in /runpod-volume/qwengine; 14 GiB is free.\n";

    fn ops() -> Ops {
        Ops {
            settings: Settings::default(),
            ledger: Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: own_folder().join("modelpnt.sqlite3"),
        }
    }

    /// A folder for one test's saved fill logs: tests run at once, and one
    /// test's `cache remove` clears its data center's logs, so a shared
    /// folder let it delete another test's log before that test read it.
    fn own_folder() -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "modelpnt-cache-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn the_plan_says_storage_recurs_and_spends_nothing() {
        let (ops, fake) = (ops(), Fake::new(Some("0")));
        let plan = plan_with(&ops, &fake, "qwen4-35b-a3b", &["EU-RO-1".into()]).unwrap();
        // 75 GB at $0.07 a month; four vCPUs at $0.03 an hour for 30 minutes.
        assert_eq!(plan["storage_monthly_usd"], 5.25);
        assert!(plan["storage_bills"].as_str().unwrap().contains("every month"));
        assert_eq!(plan["data_centers"][0]["fill"]["cpu"], "cheap");
        assert_eq!(plan["fill_once_usd"], 0.06);
        assert!(fake.calls().is_empty(), "a plan makes nothing");
        assert!(plan_with(&ops, &fake, "qwen4-35b-a3b", &["MARS-1".into()]).is_err());
    }

    #[test]
    fn a_cache_is_filled_by_a_cpu_pod_that_is_then_terminated() {
        let (ops, fake) = (ops(), Fake::new(Some("0")));
        let added = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(5),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(added["caches"][0]["state"], "filled");
        assert_eq!(
            fake.calls(),
            [
                "create volume EU-RO-1 75",
                "create cpu pod EU-RO-1 on vol-EU-RO-1",
                "Terminate cpupod"
            ]
        );
        let listed = list(&ops).unwrap();
        assert_eq!(listed["items"][0]["monthly_usd"], 5.25);
        assert_eq!(listed["monthly_usd"], 5.25);
        // A filled cache is not filled again, so a second add spends nothing.
        add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(5),
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(fake.calls().len(), 3);

        // A Pod the provider lists with this volume mounted, such as a fill
        // still running, stops the removal, named by its ID.
        fake.listed.lock().unwrap().push(Instance {
            id: "stray".into(),
            mounts: vec![("vol-EU-RO-1".into(), "/workspace".into())],
            ..Default::default()
        });
        let error = remove_with(&ops, &fake, "eu-ro-1").unwrap_err();
        assert!(
            error.to_string().contains("Pod stray still uses this cache"),
            "{error:#}"
        );
        assert!(!fake.calls().contains(&"delete volume vol-EU-RO-1".to_string()));
        fake.listed.lock().unwrap().clear();

        let removed = remove_with(&ops, &fake, "eu-ro-1").unwrap();
        assert_eq!(removed["removed"], "vol-EU-RO-1");
        assert!(fake.calls().contains(&"delete volume vol-EU-RO-1".to_string()));
        assert!(ops.ledger.caches().unwrap().is_empty());
        assert!(remove_with(&ops, &fake, "EU-RO-1").is_err(), "nothing left to remove");
    }

    #[test]
    fn a_fill_that_does_not_finish_still_terminates_its_pod() {
        let (ops, fake) = (ops(), Fake::new(None));
        let error = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_millis(20),
            Duration::from_millis(5),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("did not fill"), "{error:#}");
        assert!(fake.calls().contains(&"Terminate cpupod".to_string()));
        assert_eq!(ops.ledger.caches().unwrap()[0].state, "partial");
    }

    #[test]
    fn a_fill_that_fails_ends_at_once_with_its_code() {
        let (ops, fake) = (ops(), Fake::new(Some("1")));
        let error = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(3600),
            Duration::ZERO,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("exited with code 1"), "{error:#}");
        assert!(
            fake.calls().contains(&"Terminate cpupod".to_string()),
            "its Pod is terminated"
        );
        assert_eq!(ops.ledger.caches().unwrap()[0].state, "partial");
    }

    #[test]
    fn a_failed_fill_says_why_without_its_secrets() {
        // The person on the CLI sees the stripped output and where it is saved.
        let mut ops = ops();
        ops.settings = Settings::from_pairs(&[("HF_TOKEN", "secret-value-123")]);
        let fake = Fake::new(Some("1"));
        let error = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(60),
            Duration::ZERO,
        )
        .unwrap_err();
        let text = format!("{error:#}");
        assert!(
            text.contains("why: not_enough_space") && text.contains("42.9 GiB of free space"),
            "{text}"
        );
        assert!(
            !text.contains("secret-value-123") && !text.contains("hf_abcdefghijklmnop"),
            "{text}"
        );
        let saved = text.split("saved in ").nth(1).unwrap().split(":\n").next().unwrap();
        let file = std::fs::read_to_string(saved).unwrap();
        assert!(
            file.contains("[removed]") && !file.contains("secret-value-123"),
            "{file}"
        );
        let event = &ops
            .ledger
            .events(None, 5)
            .unwrap()
            .into_iter()
            .find(|e| e["kind"] == "cache-fill-log")
            .unwrap();
        assert_eq!(event["outcome"], "not_enough_space");
        // Every event, cache-add's included, carries the category only:
        // never the output or where it is saved, since agents read events.
        for event in ops.ledger.events(None, 50).unwrap() {
            let recorded = event.to_string();
            assert!(
                !recorded.contains("GiB") && !recorded.contains("cache-fills") && !recorded.contains("[removed]"),
                "{recorded}"
            );
        }
        // Removing the cache clears its saved logs; the category event stays.
        let removed = remove_with(&ops, &fake, "EU-RO-1").unwrap();
        assert!(removed["fill_logs_cleared"].as_u64().unwrap() >= 1, "{removed}");
        assert!(!std::path::Path::new(saved).exists());
        assert!(
            ops.ledger
                .events(None, 10)
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "cache-fill-log")
        );

        // An agent is told the category only: no text, no path.
        let mut agent = super::tests::ops();
        agent.actor = "mcp:claudecode".into();
        let error = add_with(
            &agent,
            &Fake::new(Some("1")),
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(60),
            Duration::ZERO,
        )
        .unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("why: not_enough_space"), "{text}");
        assert!(!text.contains("GiB") && !text.contains("cache-fills"), "{text}");
    }

    #[test]
    fn a_fill_is_told_to_check_its_volume_and_keep_its_output() {
        assert_eq!(fill_category("3", ""), "volume_not_mounted");
        assert_eq!(fill_category("1", "Download failed: 401"), "download_failed");
        assert_eq!(fill_category("1", "Traceback"), "fill_failed");
        let settings = Settings::from_pairs(&[("QW_API_KEY", "qwkey-0123456789"), ("LOCAL_PORT", "8004")]);
        let stripped = strip_secrets(
            "key qwkey-0123456789 port 8004 rpa_ABCDEFGHIJKLMNOP\n",
            &settings,
            &Default::default(),
        );
        assert_eq!(stripped, "key [removed] port 8004 [removed]\n");
    }

    #[test]
    fn a_failed_teardown_names_the_pod_and_stays_in_status() {
        let ops = ops();
        let mut fake = Fake::new(None);
        fake.terminate_fails = true;
        let error = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::ZERO,
            Duration::ZERO,
        )
        .unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("did not fill"), "{text}");
        assert!(
            text.contains("terminating cache Pod cpupod failed"),
            "both failures, with the ID: {text}"
        );
        let left = ops.ledger.working_pods().unwrap();
        assert_eq!(left[0].pod_id, "cpupod");
        assert_eq!(left[0].teardown_error.as_deref(), Some("terminate failed"));
        assert!(ops.status().unwrap()["working_pods"][0]["pod_id"] == "cpupod");
    }

    #[test]
    fn an_interrupt_terminates_the_fill_pod() {
        let (ops, fake) = (ops(), Fake::new(None));
        crate::interrupt::raise_for_test();
        let error = add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(3600),
            Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("interrupted"), "{error:#}");
        assert!(
            fake.calls().contains(&"Terminate cpupod".to_string()),
            "the Pod goes on Ctrl-C"
        );
        assert!(ops.ledger.working_pods().unwrap().is_empty());
    }

    #[test]
    fn a_fill_pod_is_in_the_ledger_until_it_is_gone() {
        let (ops, fake) = (ops(), Fake::new(Some("0")));
        add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(60),
            Duration::ZERO,
        )
        .unwrap();
        assert!(
            ops.ledger.working_pods().unwrap().is_empty(),
            "forgotten once terminated"
        );
    }

    #[test]
    fn a_cache_a_deployment_uses_is_not_removed() {
        let (ops, fake) = (ops(), Fake::new(Some("0")));
        add_with(
            &ops,
            &fake,
            "qwen4-35b-a3b",
            &["EU-RO-1".into()],
            Duration::from_secs(5),
            Duration::ZERO,
        )
        .unwrap();
        ops.ledger
            .save_deployment(&crate::ledger::Deployment {
                name: "qwen4".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod1".into(),
                data_center: Some("EU-RO-1".into()),
                volume_id: Some("vol-EU-RO-1".into()),
                status: None,
                image: None,
                cost_per_hr: None,
                requested_at: None,
                config_id: None,
            })
            .unwrap();
        assert!(
            remove_with(&ops, &fake, "EU-RO-1")
                .unwrap_err()
                .to_string()
                .contains("terminate it first")
        );
    }

    #[test]
    fn every_value_the_fill_was_given_and_every_token_shape_is_stripped() {
        use base64::Engine;
        let settings = Settings::from_pairs(&[("DB_PASS", "hunter2-long"), ("QW_API_KEY", "qwkey-0123456789")]);
        let given = std::collections::BTreeMap::from([("MIRROR_URL".to_string(), "s3cr3t-mirror-value".to_string())]);
        let b64 = base64::engine::general_purpose::STANDARD.encode("qwkey-0123456789");
        let log = format!(
            "pass hunter2-long\n\
             mirror s3cr3t-mirror-value\n\
             url https://user:hf_ABCDEFGHIJKLMNOP@huggingface.co/x\n\
             path /token/rpa_ABCDEFGHIJKLMNOP/x\n\
             wide user＠hf_ZYXWVUTSRQPONMLK\n\
             auth Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n\
             basic https://alice:pa55word@mirror.example/x\n\
             encoded {b64}\n\
             kept hf_short port 8004\n"
        );
        let stripped = strip_secrets(&log, &settings, &given);
        for secret in [
            "hunter2-long",
            "s3cr3t-mirror-value",
            "hf_ABCDEFGHIJKLMNOP",
            "rpa_ABCDEFGHIJKLMNOP",
            "hf_ZYXWVUTSRQPONMLK",
            "eyJhbGciOiJIUzI1NiJ9",
            "pa55word",
            b64.as_str(),
        ] {
            assert!(!stripped.contains(secret), "{secret} left in:\n{stripped}");
        }
        assert!(stripped.contains("kept hf_short port 8004"), "{stripped}");
        assert!(
            stripped.contains("huggingface.co/x"),
            "only the secret goes: {stripped}"
        );
    }

    /// The forms review item 6 named: a value as Basic authorization, in
    /// hex, URL-encoded, JSON-escaped and wrapped across lines; GitHub and
    /// `sk-` tokens; Bearer after a tab or two spaces. (SAFE-001)
    #[test]
    fn every_form_of_a_secret_is_stripped() {
        use base64::Engine;
        let settings = Settings::from_pairs(&[("QW_API_KEY", "qw\"key/0123+4567")]);
        let given = std::collections::BTreeMap::from([("MIRROR_TOKEN".to_string(), "mirror-s3cret-value".to_string())]);
        let basic = base64::engine::general_purpose::STANDARD.encode("alice:mirror-s3cret-value");
        let other = base64::engine::general_purpose::STANDARD.encode("bob:an-unknown-pass");
        let hex: String = "mirror-s3cret-value".bytes().map(|b| format!("{b:02x}")).collect();
        let log = format!(
            "header Authorization: Basic {basic}\n\
             curl -u bob: sent Basic {other}\n\
             hex {hex} HEX {}\n\
             url key=qw%22key%2F0123%2B4567 lower qw%22key%2f0123%2b4567\n\
             json {{\"key\": \"qw\\\"key/0123+4567\"}}\n\
             wrapped mirror-s3cr\n\
             et-value done\n\
             github ghp_ABCDEFGHIJKLMNOPQRSTUV and github_pat_11ABCDEFG_abcdefghijklmnop\n\
             openai sk-proj-ABCDEFGHIJKLMNOP\n\
             tab Bearer\teyJtabtokenvalue\n\
             two Bearer  eyJtwospacetoken\n\
             kept: basic setup, disk-usage, ask-me, sk-short\n",
            hex.to_ascii_uppercase()
        );
        let stripped = strip_secrets(&log, &settings, &given);
        for secret in [
            basic.as_str(),
            other.as_str(),
            hex.as_str(),
            hex.to_ascii_uppercase().as_str(),
            "qw%22key",
            "0123",
            "s3cr",
            "et-value",
            "ghp_ABCDEFGHIJ",
            "github_pat_11",
            "sk-proj",
            "eyJtabtoken",
            "eyJtwospace",
        ] {
            assert!(!stripped.contains(secret), "{secret} left in:\n{stripped}");
        }
        assert!(
            stripped.contains("kept: basic setup, disk-usage, ask-me, sk-short"),
            "ordinary words stay: {stripped}"
        );
        assert!(stripped.contains("Authorization: Basic [removed]"), "{stripped}");
    }

    /// The fill's output is cut on whole lines in the Pod, and stripped
    /// here before the last lines are cut for the person: a secret that
    /// spans the cut is removed whole, never shown as a tail without its
    /// head. (SAFE-001)
    #[test]
    fn the_fill_log_is_cut_on_lines_and_stripped_before_its_tail_is_cut() {
        // The Pod's command is checked by the fake's create_instance.
        let ops = ops();
        let given = std::collections::BTreeMap::from([("MIRROR_TOKEN".to_string(), "mirror-s3cret-value".to_string())]);
        let mut log = String::from("line\n").repeat(20);
        log.push_str("token mirror-s3c\nret-value\n");
        log.push_str(&"after\n".repeat(14));
        let (_, shown) = fill_log(&ops, "EU-RO-1", "1", &log, &given).unwrap();
        let shown = shown.unwrap();
        assert!(!shown.contains("ret-value"), "{shown}");
        assert!(!shown.contains("s3c"), "{shown}");
    }

    /// A fill's log is created new, never written into a file already
    /// there, and on Unix only its owner can read it. (SAFE-001)
    #[test]
    fn a_fill_log_is_created_new_and_private() {
        let dir = std::env::temp_dir().join(format!("modelpnt-private-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("fill.log");
        std::fs::remove_file(&file).ok();
        write_private(&file, "text").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "text");
        assert!(
            write_private(&file, "again").is_err(),
            "an existing file is never written into"
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "text");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
