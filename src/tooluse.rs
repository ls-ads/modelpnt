//! Tool-use quality: a small, fixed task set run against a deployment, its
//! score recorded beside throughput. (BENCH-002)
//!
//! The score is modelpnt's own measure: the share of tasks whose answer
//! passes a deterministic check, at temperature 0. It compares deployments
//! only on the same task-set version, which every row records. Changing a
//! task, its tools or its check makes a new version.

use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde_json::{Value, json};

/// The task set's version. Bump it whenever a task changes.
pub const TASK_SET: &str = "modelpnt-tools/1";

/// What a passing answer does.
pub enum Expect {
    /// Exactly these calls, in any order: a function name and arguments
    /// that must be present with these values (others are allowed).
    Calls(&'static [(&'static str, &'static str)]),
    /// No tool call, and text containing this.
    Answer(&'static str),
}

pub struct Task {
    pub id: &'static str,
    /// The conversation as JSON text: messages before the model's turn.
    pub messages: &'static str,
    pub expect: Expect,
}

/// Tools every task offers, so picking the right one is part of the test.
pub fn tools() -> Value {
    let function = |name: &str, description: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "description": description, "parameters": parameters}});
    json!([
        function(
            "get_weather",
            "Current weather for a city.",
            json!({"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]})
        ),
        function(
            "convert_currency",
            "Convert an amount between currencies, by ISO code.",
            json!({"type": "object",
            "properties": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}},
            "required": ["amount", "from", "to"]})
        ),
        function(
            "set_timer",
            "Start a timer.",
            json!({"type": "object",
            "properties": {"minutes": {"type": "integer"}}, "required": ["minutes"]})
        ),
        function(
            "set_mode",
            "Switch the device's power mode.",
            json!({"type": "object",
            "properties": {"mode": {"type": "string", "enum": ["fast", "balanced", "slow"]}}, "required": ["mode"]})
        ),
        function(
            "create_event",
            "Add a calendar event.",
            json!({"type": "object",
            "properties": {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}},
            "required": ["title", "date"]})
        ),
    ])
}

pub const TASKS: &[Task] = &[
    Task {
        id: "one-call",
        messages: r#"[{"role":"user","content":"What's the weather in Paris right now?"}]"#,
        expect: Expect::Calls(&[("get_weather", r#"{"city":"Paris"}"#)]),
    },
    Task {
        id: "right-tool",
        messages: r#"[{"role":"user","content":"How many euros is 100 US dollars?"}]"#,
        expect: Expect::Calls(&[("convert_currency", r#"{"amount":100,"from":"USD","to":"EUR"}"#)]),
    },
    Task {
        id: "integer-argument",
        messages: r#"[{"role":"user","content":"Set a timer for a quarter of an hour."}]"#,
        expect: Expect::Calls(&[("set_timer", r#"{"minutes":15}"#)]),
    },
    Task {
        id: "enum-argument",
        messages: r#"[{"role":"user","content":"Put the device in its slowest power mode."}]"#,
        expect: Expect::Calls(&[("set_mode", r#"{"mode":"slow"}"#)]),
    },
    Task {
        id: "two-calls",
        messages: r#"[{"role":"user","content":"Compare the weather in Oslo and in Rome."}]"#,
        expect: Expect::Calls(&[
            ("get_weather", r#"{"city":"Oslo"}"#),
            ("get_weather", r#"{"city":"Rome"}"#),
        ]),
    },
    Task {
        id: "date-argument",
        messages: r#"[{"role":"user","content":"Add 'Dentist' to my calendar on 5 January 2027."}]"#,
        expect: Expect::Calls(&[("create_event", r#"{"title":"Dentist","date":"2027-01-05"}"#)]),
    },
    Task {
        id: "no-tool-needed",
        messages: r#"[{"role":"user","content":"Without using any tool, what is 17 plus 25? Reply with the number."}]"#,
        expect: Expect::Answer("42"),
    },
    Task {
        id: "use-the-result",
        messages: r#"[{"role":"user","content":"What's the temperature in Reykjavik?"},
            {"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function",
             "function":{"name":"get_weather","arguments":"{\"city\":\"Reykjavik\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"{\"temperature_c\": -3, \"sky\": \"snow\"}"},
            {"role":"user","content":"So how cold is it, in degrees Celsius?"}]"#,
        expect: Expect::Answer("-3"),
    },
];

/// Whether a value from the model matches the expected one: strings
/// without regard to case or surrounding space, numbers by value.
fn same(got: &Value, want: &Value) -> bool {
    match (got, want) {
        (Value::String(g), Value::String(w)) => g.trim().eq_ignore_ascii_case(w),
        (Value::Number(g), Value::Number(w)) => g.as_f64() == w.as_f64(),
        // A number sent as a string still names the number.
        (Value::String(g), Value::Number(w)) => g.trim().parse::<f64>().ok() == w.as_f64(),
        _ => got == want,
    }
}

/// Whether the model's message passes the task's check.
pub fn passes(task: &Task, message: &Value) -> bool {
    let calls: Vec<(String, Value)> = message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| {
            let arguments = c["function"]["arguments"]
                .as_str()
                .and_then(|a| serde_json::from_str(a).ok())
                .unwrap_or(Value::Null);
            (
                c["function"]["name"].as_str().unwrap_or_default().to_string(),
                arguments,
            )
        })
        .collect();
    match task.expect {
        Expect::Answer(text) => calls.is_empty() && message["content"].as_str().is_some_and(|c| c.contains(text)),
        Expect::Calls(expected) => {
            if calls.len() != expected.len() {
                return false;
            }
            // Each expected call is matched by a different actual call.
            let mut unused: Vec<&(String, Value)> = calls.iter().collect();
            expected.iter().all(|(name, arguments)| {
                let want: Value = serde_json::from_str(arguments).unwrap_or(Value::Null);
                let found = unused.iter().position(|(n, got)| {
                    n == name && want.as_object().into_iter().flatten().all(|(k, w)| same(&got[k], w))
                });
                found.map(|i| unused.remove(i)).is_some()
            })
        }
    }
}

/// The outcome of one task against the endpoint.
pub struct Outcome {
    pub id: &'static str,
    pub passed: bool,
    pub latency_s: Option<f64>,
    pub output_tokens: Option<u64>,
    /// Why the request failed, as a short code, never a provider body.
    pub error: Option<String>,
}

/// Send each task once and check the answer. `ask` sends a request body
/// and returns the reply; it is the endpoint in use and a fake in tests.
pub fn run_tasks(sampling: &Value, model: &str, ask: &dyn Fn(&Value) -> Result<Value>) -> Vec<Outcome> {
    TASKS
        .iter()
        .map(|task| {
            let mut body = sampling.clone();
            body["model"] = json!(model);
            body["messages"] = serde_json::from_str(task.messages).unwrap_or_default();
            body["tools"] = tools();
            body["tool_choice"] = json!("auto");
            body["max_tokens"] = json!(512);
            body["seed"] = json!(42);
            let started = Instant::now();
            match ask(&body) {
                Ok(reply) => Outcome {
                    id: task.id,
                    passed: passes(task, &reply["choices"][0]["message"]),
                    latency_s: Some(started.elapsed().as_secs_f64()),
                    output_tokens: reply["usage"]["completion_tokens"].as_u64(),
                    error: None,
                },
                Err(_) => Outcome {
                    id: task.id,
                    passed: false,
                    latency_s: None,
                    output_tokens: None,
                    error: Some("request-failed".into()),
                },
            }
        })
        .collect()
}

/// The report section `bench::import` reads into the row.
pub fn quality(outcomes: &[Outcome]) -> Value {
    let passed = outcomes.iter().filter(|o| o.passed).count();
    json!({
        "task_set": TASK_SET,
        "score": passed as f64 / outcomes.len().max(1) as f64,
        "passed": passed,
        "total": outcomes.len(),
        "tasks": outcomes.iter().map(|o| json!({"id": o.id, "passed": o.passed, "latency_s": o.latency_s,
                                                  "output_tokens": o.output_tokens, "error": o.error}))
                          .collect::<Vec<_>>(),
        "note": "modelpnt's own measure; compare scores only on the same task_set",
    })
}

/// A strategy summary in the shape a load run writes, so the row carries
/// latency and throughput beside the score.
pub fn summary(outcomes: &[Outcome], seconds: f64) -> Value {
    let latencies: Vec<f64> = outcomes.iter().filter_map(|o| o.latency_s).collect();
    let tokens: u64 = outcomes.iter().filter_map(|o| o.output_tokens).sum();
    let errored = outcomes.iter().filter(|o| o.error.is_some()).count();
    json!({
        "latency_s": {"p50": crate::load::percentile(&latencies, 50.0),
                      "p95": crate::load::percentile(&latencies, 95.0)},
        "output_tps": if seconds > 0.0 { Some(tokens as f64 / seconds) } else { None },
        "successful": outcomes.len() - errored,
        "errored": errored,
        "incomplete": 0,
    })
}

/// Refuse a reply that is not one, so a broken endpoint is an error and
/// not a low score.
pub fn check_reachable(outcomes: &[Outcome]) -> Result<()> {
    if outcomes.iter().all(|o| o.error.is_some()) {
        bail!("every tool-use request failed: the endpoint is not answering");
    }
    Ok(())
}

/// How long the whole set may take.
pub const TIMEOUT: Duration = Duration::from_secs(120);

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, arguments: &str) -> Value {
        json!({"type": "function", "function": {"name": name, "arguments": arguments}})
    }

    fn task(id: &str) -> &'static Task {
        TASKS.iter().find(|t| t.id == id).unwrap()
    }

    #[test]
    fn every_task_is_well_formed() {
        let tools = tools();
        for t in TASKS {
            let messages: Value = serde_json::from_str(t.messages).unwrap_or_else(|e| panic!("{}: {e}", t.id));
            assert!(messages.as_array().is_some_and(|m| !m.is_empty()), "{}", t.id);
            if let Expect::Calls(calls) = t.expect {
                for (name, arguments) in calls {
                    assert!(
                        tools.as_array().unwrap().iter().any(|f| f["function"]["name"] == *name),
                        "{name}"
                    );
                    assert!(serde_json::from_str::<Value>(arguments).is_ok(), "{}", t.id);
                }
            }
        }
        let mut ids: Vec<&str> = TASKS.iter().map(|t| t.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), TASKS.len());
    }

    #[test]
    fn tool_calls_are_checked_by_name_and_arguments() {
        let t = task("right-tool");
        let good = json!({"tool_calls": [call("convert_currency", r#"{"amount":"100","from":"usd","to":"EUR"}"#)]});
        assert!(passes(t, &good), "a number as text and a code in lower case still pass");
        let wrong = json!({"tool_calls": [call("convert_currency", r#"{"amount":100,"from":"EUR","to":"USD"}"#)]});
        assert!(!passes(t, &wrong));
        assert!(
            !passes(t, &json!({"content": "About 92 euros."})),
            "answering without the tool fails"
        );

        let both = task("two-calls");
        let calls = json!({"tool_calls": [call("get_weather", r#"{"city":"Rome"}"#),
                                          call("get_weather", r#"{"city":"Oslo"}"#)]});
        assert!(passes(both, &calls), "in either order");
        let twice = json!({"tool_calls": [call("get_weather", r#"{"city":"Rome"}"#),
                                          call("get_weather", r#"{"city":"Rome"}"#)]});
        assert!(!passes(both, &twice), "one call cannot answer for two");
        assert!(!passes(
            task("one-call"),
            &json!({"tool_calls": [call("get_weather", "not json")]})
        ));
    }

    #[test]
    fn a_direct_answer_must_not_call_a_tool() {
        let t = task("no-tool-needed");
        assert!(passes(t, &json!({"content": "42"})));
        assert!(!passes(
            t,
            &json!({"content": "42", "tool_calls": [call("set_timer", "{}")]})
        ));
        assert!(passes(task("use-the-result"), &json!({"content": "It is -3 °C."})));
    }

    #[test]
    fn the_score_is_the_share_passed_on_a_named_task_set() {
        // A fake endpoint that answers every call task correctly and
        // fails the request for one task.
        let ask = |body: &Value| -> Result<Value> {
            let first = body["messages"][0]["content"].as_str().unwrap_or_default();
            if first.contains("Reykjavik") {
                bail!("HTTP 500");
            }
            assert_eq!(body["temperature"], 0);
            let t = TASKS.iter().find(|t| t.messages.contains(first)).unwrap();
            let message = match t.expect {
                Expect::Answer(text) => json!({"content": text}),
                Expect::Calls(calls) => {
                    json!({"tool_calls": calls.iter().map(|(n, a)| call(n, a)).collect::<Vec<_>>()})
                }
            };
            Ok(json!({"choices": [{"message": message}], "usage": {"completion_tokens": 10}}))
        };
        let outcomes = run_tasks(&json!({"temperature": 0}), "m", &ask);
        let q = quality(&outcomes);
        assert_eq!(q["task_set"], TASK_SET);
        assert_eq!(q["passed"], TASKS.len() - 1);
        assert_eq!(q["score"], (TASKS.len() - 1) as f64 / TASKS.len() as f64);
        let s = summary(&outcomes, 10.0);
        assert_eq!(s["errored"], 1);
        assert_eq!(s["output_tps"], (TASKS.len() - 1) as f64);
        assert!(check_reachable(&outcomes).is_ok());
        let down = run_tasks(&json!({}), "m", &|_| bail!("down"));
        assert!(check_reachable(&down).is_err());
    }
}
