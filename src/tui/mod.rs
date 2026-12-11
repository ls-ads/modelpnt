//! The viewer: deployments, what is being done to them, and how they
//! measure. (VIEW-001)
//!
//! A face only: it reads the ledger and never calls a provider, so it can
//! sit open beside an agent and show each action as it lands, and needs no
//! network or credentials.

pub mod theme;

use std::time::{Duration, Instant};

use anyhow::Result;
use ratatui::{
    Frame,
    crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Paragraph, Row, Table, TableState, Wrap},
};
use serde_json::Value;

use crate::ledger::Ledger;
use theme::Theme;

const VIEWS: [&str; 4] = ["Deployments", "Activity", "Benchmarks", "Experiments"];

struct App {
    view: usize,
    table: TableState,
    rows: Vec<Value>,
    last_event: i64,
    loaded: Option<Instant>,
    note: Option<String>,
}

pub fn run(ledger: &Ledger) -> Result<()> {
    let (theme, problem) = theme::load();
    let mut terminal = ratatui::init();
    let mut app = App {
        view: 0,
        table: TableState::default(),
        rows: Vec::new(),
        last_event: -1,
        loaded: None,
        note: problem,
    };
    let result = (|| -> Result<()> {
        loop {
            let last = ledger.last_event_id()?;
            if last != app.last_event || app.loaded.is_none_or(|t| t.elapsed() > Duration::from_secs(5)) {
                app.rows = load(ledger, app.view)?;
                app.last_event = last;
                app.loaded = Some(Instant::now());
                let len = app.rows.len();
                app.table.select(if len == 0 {
                    None
                } else {
                    Some(app.table.selected().unwrap_or(0).min(len - 1))
                });
            }
            terminal.draw(|frame| draw(frame, &mut app, &theme))?;
            if !event::poll(Duration::from_millis(500))? {
                continue;
            }
            let Event::Key(key) = event::read()? else { continue };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return Ok(()),
                KeyCode::Char(c @ '1'..='4') => switch(&mut app, usize::from(c as u8 - b'1')),
                KeyCode::Tab => {
                    let next = (app.view + 1) % VIEWS.len();
                    switch(&mut app, next)
                }
                KeyCode::BackTab => {
                    let next = (app.view + VIEWS.len() - 1) % VIEWS.len();
                    switch(&mut app, next)
                }
                KeyCode::Down | KeyCode::Char('j') => app.table.select_next(),
                KeyCode::Up | KeyCode::Char('k') => app.table.select_previous(),
                KeyCode::Char('g') | KeyCode::Home => app.table.select_first(),
                KeyCode::Char('G') | KeyCode::End => app.table.select_last(),
                KeyCode::Char('r') => app.loaded = None,
                _ => {}
            }
        }
    })();
    ratatui::restore();
    result
}

fn switch(app: &mut App, view: usize) {
    app.view = view;
    app.loaded = None;
    app.table.select(Some(0));
}

fn load(ledger: &Ledger, view: usize) -> Result<Vec<Value>> {
    Ok(match view {
        0 => ledger.deployments()?.iter().map(|d| d.summary()).collect(),
        1 => ledger.events(None, 500)?,
        2 => ledger.benchmarks(500)?,
        _ => ledger.experiments(100)?,
    })
}

fn text(value: &Value) -> String {
    match value {
        Value::Null => "–".into(),
        Value::String(s) => crate::ledger::for_people(s),
        Value::Number(n) => n.as_f64().map_or_else(
            || n.to_string(),
            |f| {
                if f.fract() == 0.0 {
                    format!("{f:.0}")
                } else {
                    format!("{f:.2}")
                }
            },
        ),
        other => other.to_string(),
    }
}

fn draw(frame: &mut Frame, app: &mut App, theme: &Theme) {
    let [head, body, detail, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(5),
        Constraint::Length(8),
        Constraint::Length(1),
    ])
    .areas(frame.area());

    let mut tabs = vec![Span::styled(" modelpnt ", theme.badge(theme.mauve)), Span::raw("  ")];
    for (i, name) in VIEWS.iter().enumerate() {
        let style = if i == app.view {
            Style::new().fg(theme.mauve).add_modifier(Modifier::BOLD)
        } else {
            Style::new().fg(theme.subtext)
        };
        tabs.push(Span::styled(format!("{} {name}", i + 1), style));
        tabs.push(Span::raw("   "));
    }
    frame.render_widget(Line::from(tabs), head);

    let (header, widths, rows): (Vec<&str>, Vec<Constraint>, Vec<Row>) = match app.view {
        0 => (
            vec!["Name", "Status", "Runtime", "Recipe", "Data center", "$/hr", "Config"],
            vec![
                Constraint::Length(14),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(16),
                Constraint::Length(12),
                Constraint::Length(7),
                Constraint::Min(12),
            ],
            app.rows
                .iter()
                .map(|d| {
                    let status = text(&d["status"]);
                    let color = match status.as_str() {
                        "RUNNING" => theme.green,
                        "EXITED" | "TERMINATED" => theme.overlay,
                        _ => theme.peach,
                    };
                    Row::new(vec![
                        Cell::from(text(&d["name"])).style(Style::new().fg(theme.text)),
                        Cell::from(status).style(Style::new().fg(color)),
                        Cell::from(text(&d["runtime"])),
                        Cell::from(text(&d["recipe"])),
                        Cell::from(text(&d["data_center"])),
                        Cell::from(text(&d["cost_per_hr"])),
                        Cell::from(text(&d["preset_id"])),
                    ])
                })
                .collect(),
        ),
        1 => (
            vec!["Time", "By", "Deployment", "Action", "Outcome"],
            vec![
                Constraint::Length(20),
                Constraint::Length(4),
                Constraint::Length(14),
                Constraint::Length(18),
                Constraint::Min(8),
            ],
            app.rows
                .iter()
                .map(|e| {
                    let by = text(&e["actor"]);
                    let outcome = text(&e["outcome"]);
                    Row::new(vec![
                        Cell::from(text(&e["time"])).style(Style::new().fg(theme.subtext)),
                        Cell::from(by.clone()).style(Style::new().fg(if by == "mcp" {
                            theme.mauve
                        } else {
                            theme.blue
                        })),
                        Cell::from(text(&e["deployment"])),
                        Cell::from(text(&e["kind"])).style(Style::new().fg(theme.text)),
                        Cell::from(outcome.clone()).style(Style::new().fg(if outcome == "ok" {
                            theme.green
                        } else {
                            theme.red
                        })),
                    ])
                })
                .collect(),
        ),
        2 => (
            vec![
                "Started",
                "Runtime",
                "Profile",
                "Streams",
                "TTFT p50",
                "TTFT p95",
                "tok/s",
                "$/Mtok",
                "ok/err/inc",
                "Variant",
            ],
            vec![
                Constraint::Length(20),
                Constraint::Length(9),
                Constraint::Length(12),
                Constraint::Length(7),
                Constraint::Length(9),
                Constraint::Length(9),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Length(11),
                Constraint::Min(8),
            ],
            app.rows
                .iter()
                .map(|b| {
                    let counts = format!(
                        "{}/{}/{}",
                        text(&b["completed"]),
                        text(&b["errored"]),
                        text(&b["incomplete"])
                    );
                    let errors = b["errored"].as_i64().unwrap_or(0) > 0;
                    Row::new(vec![
                        Cell::from(text(&b["started"])).style(Style::new().fg(theme.subtext)),
                        Cell::from(text(&b["runtime"])),
                        Cell::from(text(&b["profile"])).style(Style::new().fg(theme.text)),
                        Cell::from(text(&b["streams"])),
                        Cell::from(text(&b["ttft_p50_ms"])),
                        Cell::from(text(&b["ttft_p95_ms"])),
                        Cell::from(text(&b["output_tps"])).style(Style::new().fg(theme.teal)),
                        Cell::from(text(&b["cost_per_million_output_tokens"])).style(Style::new().fg(theme.peach)),
                        Cell::from(counts).style(Style::new().fg(if errors { theme.red } else { theme.text })),
                        Cell::from(text(&b["variant"])),
                    ])
                })
                .collect(),
        ),
        _ => (
            vec!["Run", "Name", "Version", "Deployment", "Status", "Winner", "Started"],
            vec![
                Constraint::Length(5),
                Constraint::Length(18),
                Constraint::Length(13),
                Constraint::Length(14),
                Constraint::Length(8),
                Constraint::Length(14),
                Constraint::Min(19),
            ],
            app.rows
                .iter()
                .map(|x| {
                    let status = text(&x["status"]);
                    let color = match status.as_str() {
                        "done" => theme.green,
                        "running" => theme.peach,
                        _ => theme.red,
                    };
                    Row::new(vec![
                        Cell::from(text(&x["run_id"])),
                        Cell::from(text(&x["name"])).style(Style::new().fg(theme.text)),
                        Cell::from(text(&x["version"])),
                        Cell::from(text(&x["deployment"])),
                        Cell::from(status).style(Style::new().fg(color)),
                        Cell::from(text(&x["ranking"][0]["variant"])).style(Style::new().fg(theme.mauve)),
                        Cell::from(text(&x["started"])).style(Style::new().fg(theme.subtext)),
                    ])
                })
                .collect(),
        ),
    };
    let empty = rows.is_empty();
    let table = Table::new(rows, widths)
        .header(Row::new(header).style(Style::new().fg(theme.subtext).add_modifier(Modifier::BOLD)))
        .row_highlight_style(theme.cursor_style(true))
        .block(
            Block::new()
                .borders(Borders::ALL)
                .border_style(Style::new().fg(theme.mauve))
                .title(VIEWS[app.view]),
        );
    frame.render_stateful_widget(table, body, &mut app.table);
    if empty {
        let hint = [
            "No deployments yet: `modelpnt deploy` or `modelpnt adopt NAME --pod-id POD_ID`.",
            "Nothing recorded yet.",
            "No benchmarks yet: `modelpnt benchmark run --profile short` or `modelpnt benchmark import DIR`.",
            "No experiments yet: `modelpnt experiment plan FILE`.",
        ][app.view];
        let inner = Rect {
            x: body.x + 2,
            y: body.y + 2,
            width: body.width.saturating_sub(4),
            height: 1,
        };
        frame.render_widget(Paragraph::new(hint).style(Style::new().fg(theme.overlay)), inner);
    }

    let selected = app.table.selected().and_then(|i| app.rows.get(i));
    let detail_text = selected.map_or_else(String::new, |row| {
        let shown = match app.view {
            1 => row["detail"].clone(),
            3 => row["ranking"].clone(),
            _ => row.clone(),
        };
        serde_json::to_string(&shown).unwrap_or_default()
    });
    frame.render_widget(
        Paragraph::new(detail_text)
            .style(Style::new().fg(theme.subtext))
            .wrap(Wrap { trim: true })
            .block(
                Block::new()
                    .borders(Borders::ALL)
                    .border_style(Style::new().fg(theme.surface2))
                    .title("Detail"),
            ),
        detail,
    );
    let keys = app
        .note
        .clone()
        .unwrap_or_else(|| "1-4/Tab views   ↑↓ jk select   g/G ends   r refresh   q quit".into());
    frame.render_widget(Paragraph::new(keys).style(Style::new().fg(theme.overlay)), foot);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};
    use serde_json::json;

    #[test]
    fn every_view_draws_with_and_without_rows() {
        let ledger = Ledger::in_memory().unwrap();
        let theme = Theme::catppuccin_mocha();
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        for filled in [false, true] {
            if filled {
                ledger
                    .record("mcp", Some("qwen4"), "deploy", "ok", json!({"runtime": "qwengine"}))
                    .unwrap();
                ledger.record("cli", Some("qwen4"), "stop", "error", json!({})).unwrap();
            }
            for (view, title) in VIEWS.iter().enumerate() {
                let mut app = App {
                    view,
                    table: TableState::default(),
                    rows: load(&ledger, view).unwrap(),
                    last_event: 0,
                    loaded: None,
                    note: None,
                };
                app.table.select(Some(0));
                terminal.draw(|frame| draw(frame, &mut app, &theme)).unwrap();
                let screen: String = terminal
                    .backend()
                    .buffer()
                    .content()
                    .iter()
                    .map(|c| c.symbol())
                    .collect();
                assert!(screen.contains("modelpnt") && screen.contains(title));
                if filled && view == 1 {
                    assert!(screen.contains("deploy") && screen.contains("mcp"));
                }
            }
        }
    }
}
