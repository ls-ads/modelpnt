//! Text for people: the default CLI output. (IFACE-006, family convention 6)
//!
//! Every command's result is the JSON object its MCP tool returns; `--json`
//! prints that object, and this module turns the same object into plain,
//! uncoloured text. Lists become aligned tables, objects become `key: value`
//! lines, and RFC 3339 times are shown as `YYYY-MM-DD HH:MM:SS` UTC.
//! JSON objects keep their keys sorted, so names and IDs are put first to
//! say what each row is.

use serde_json::Value;

use crate::ledger::for_people;

/// Longest a nested value may run inside a table cell.
const CELL: usize = 60;

pub fn render(value: &Value) -> String {
    let mut out = String::new();
    match value {
        // A page of a list: the table, then how to get the next page.
        Value::Object(map)
            if map.contains_key("items")
                && map
                    .keys()
                    .all(|k| ["items", "next_cursor", "changed"].contains(&k.as_str())) =>
        {
            table(&map["items"], "", &mut out);
            if let Some(next) = map.get("next_cursor").and_then(Value::as_str) {
                out.push_str(&format!("more: --cursor {next}\n"));
            }
        }
        // Empty fields are left out of a result.
        Value::Object(map) if map.is_empty() => out.push_str("(none)\n"),
        Value::Object(_) => object(value, "", &mut out),
        Value::Array(_) => table(value, "", &mut out),
        other => {
            out.push_str(&scalar(other));
            out.push('\n');
        }
    }
    out
}

fn object(value: &Value, indent: &str, out: &mut String) {
    let Some(map) = value.as_object() else { return };
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort_by_key(|k| (rank(k), k.as_str()));
    for key in keys {
        let v = &map[key.as_str()];
        match v {
            Value::Null => {}
            Value::Array(items) if items.iter().any(Value::is_object) => {
                out.push_str(&format!("{indent}{key}:\n"));
                table(v, &format!("{indent}  "), out);
            }
            Value::Object(_) => {
                out.push_str(&format!("{indent}{key}:\n"));
                object(v, &format!("{indent}  "), out);
            }
            // Long text keeps its own lines.
            Value::String(s) if s.contains('\n') => {
                out.push_str(&format!("{indent}{key}:\n"));
                for line in s.lines() {
                    out.push_str(&format!("{indent}  {line}\n"));
                }
            }
            _ => out.push_str(&format!("{indent}{key}: {}\n", scalar(v))),
        }
    }
}

/// A list of objects as aligned columns, in the order keys first appear.
fn table(value: &Value, indent: &str, out: &mut String) {
    let Some(rows) = value.as_array() else { return };
    if rows.is_empty() {
        out.push_str(&format!("{indent}(none)\n"));
        return;
    }
    if !rows.iter().all(Value::is_object) {
        for row in rows {
            out.push_str(&format!("{indent}{}\n", scalar(row)));
        }
        return;
    }
    let mut columns: Vec<&str> = Vec::new();
    for row in rows {
        for (key, v) in row.as_object().into_iter().flatten() {
            if !v.is_null() && !columns.contains(&key.as_str()) {
                columns.push(key);
            }
        }
    }
    columns.sort_by_key(|c| (rank(c), *c));
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|row| columns.iter().map(|c| cell(&row[*c])).collect())
        .collect();
    let widths: Vec<usize> = columns
        .iter()
        .enumerate()
        .map(|(i, c)| {
            cells
                .iter()
                .map(|r| r[i].chars().count())
                .max()
                .unwrap_or(0)
                .max(c.len())
        })
        .collect();
    let line = |values: Vec<&str>| {
        let padded: Vec<String> = values
            .iter()
            .zip(&widths)
            .map(|(v, w)| format!("{v:<w$}", w = *w))
            .collect();
        format!("{indent}{}\n", padded.join("  ").trim_end())
    };
    out.push_str(&line(columns.clone()));
    for row in &cells {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
}

/// What says which row this is comes first: a name, then IDs.
fn rank(key: &str) -> u8 {
    match key {
        "name" => 0,
        k if k.ends_with("_id") => 1,
        _ => 2,
    }
}

fn cell(value: &Value) -> String {
    let text = match value {
        Value::Array(_) | Value::Object(_) => value.to_string(),
        Value::String(s) => for_people(s).replace('\n', " "),
        other => scalar(other),
    };
    if text.chars().count() > CELL {
        text.chars().take(CELL - 1).collect::<String>() + "…"
    } else {
        text
    }
}

fn scalar(value: &Value) -> String {
    match value {
        Value::Null => "-".into(),
        Value::String(s) => for_people(s),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => format!("{}", (f * 1000.0).round() / 1000.0),
            _ => n.to_string(),
        },
        Value::Array(items) => items.iter().map(scalar).collect::<Vec<_>>().join(", "),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn lists_are_tables_and_times_are_for_people() {
        let text = render(&json!({"items": [
            {"name": "qwen4", "status": "RUNNING", "requested": "2026-12-11T09:00:00Z"},
            {"name": "b", "status": null}
        ]}));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "name   requested            status");
        assert_eq!(lines[1], "qwen4  2026-12-11 09:00:00  RUNNING");
        assert_eq!(lines[2], "b      -                    -");
    }

    #[test]
    fn a_page_says_how_to_get_the_next_and_nothing_says_none() {
        let text = render(&json!({"items": [{"name": "a"}], "next_cursor": "bzE"}));
        assert_eq!(text, "name\na\nmore: --cursor bzE\n");
        assert_eq!(render(&json!({})), "(none)\n");
        assert_eq!(render(&json!({"items": [], "next_cursor": null})), "(none)\n");
    }

    #[test]
    fn objects_are_key_lines_with_nested_tables() {
        let text = render(&json!({"run_id": 3, "score": 1.23456, "ranking": [{"variant": "a"}], "text": "x\ny"}));
        assert!(text.contains("run_id: 3\n"), "{text}");
        assert!(text.contains("score: 1.235\n"), "{text}");
        assert!(text.contains("ranking:\n  variant\n  a\n"), "{text}");
        assert!(text.contains("text:\n  x\n  y\n"), "{text}");
    }
}
