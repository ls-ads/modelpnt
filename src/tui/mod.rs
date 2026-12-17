//! The viewer: deployments, what is being done to them, and how they
//! measure. (VIEW-001)
//!
//! A face only: it reads the ledger and never calls a provider, so it can
//! sit open beside an agent and show each action as it lands, and needs no
//! network or credentials.

pub mod theme;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use anyhow::Result;
#[cfg(not(target_arch = "wasm32"))]
use ratatui::crossterm::event::{self, Event, KeyEventKind};
use ratatui::{
    Frame,
    crossterm::event::{KeyCode, KeyModifiers},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Cell, Paragraph, Row, Table, TableState, Wrap},
};
use serde_json::Value;

#[cfg(not(target_arch = "wasm32"))]
use crate::ledger::Ledger;
use theme::Theme;

const VIEWS: [&str; 4] = ["Deployments", "Activity", "Benchmarks", "Experiments"];

/// Every key, as `?` lists them. (IFACE-014, family convention 11.3, 11.4)
const KEYS: &[(&str, &str)] = &[
    ("gt / gT", "next / previous view"),
    ("Ngt", "view N (1-4)"),
    ("Tab / Shift-Tab", "move between the table and the detail"),
    ("j / k, ↓ / ↑", "down / up (with a count: 5j)"),
    ("gg / G", "first / last row (12gg: row 12)"),
    ("0", "first row"),
    ("Ctrl-d / Ctrl-u", "half a page down / up"),
    ("/", "find; Enter to search, Esc to cancel"),
    ("n / N", "next / previous match"),
    ("?", "this help; any key closes it"),
    ("Ctrl-l", "redraw and re-read the ledger"),
    ("q", "quit"),
    ("Ctrl-c", "quit (the viewer runs no work of its own)"),
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pane {
    Table,
    Detail,
}

struct App {
    view: usize,
    table: TableState,
    rows: Vec<Value>,
    last_event: i64,
    loaded: bool,
    /// The ledger's change counter at the last check, and when that was.
    last_version: Option<i64>,
    last_check: Option<std::time::Instant>,
    note: Option<String>,
    /// Digits typed before a motion, and a pending `g`.
    count: Option<usize>,
    pending_g: bool,
    focus: Pane,
    detail_scroll: u16,
    /// The search being typed, and the last one searched.
    typing: Option<String>,
    query: Option<String>,
    help: bool,
    /// Ctrl-l asked for the screen to be cleared and drawn afresh.
    clear: bool,
}

impl App {
    fn new(note: Option<String>) -> App {
        App {
            view: 0,
            table: TableState::default(),
            rows: Vec::new(),
            last_event: -1,
            last_version: None,
            last_check: None,
            loaded: false,
            note,
            count: None,
            pending_g: false,
            focus: Pane::Table,
            detail_scroll: 0,
            typing: None,
            query: None,
            help: false,
            clear: false,
        }
    }
}

#[derive(PartialEq, Debug)]
enum Outcome {
    Stay,
    Quit,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run(ledger: &Ledger) -> Result<()> {
    let (theme, problem) = theme::load();
    let mut terminal = ratatui::init();
    let mut app = App::new(problem);
    let result = (|| -> Result<()> {
        loop {
            follow(&mut app, ledger, std::time::Instant::now())?;
            terminal.draw(|frame| draw(frame, &mut app, &theme))?;
            if !event::poll(Duration::from_millis(500))? {
                continue;
            }
            let Event::Key(key) = event::read()? else { continue };
            if key.kind != KeyEventKind::Press {
                continue;
            }
            let page = terminal
                .size()
                .map(|s| usize::from(s.height.saturating_sub(12)).max(2))
                .unwrap_or(10);
            if press(&mut app, key.code, key.modifiers, page) == Outcome::Quit {
                return Ok(());
            }
            if std::mem::take(&mut app.clear) {
                terminal.clear()?;
            }
        }
    })();
    ratatui::restore();
    result
}

/// The least time between two checks of the ledger while idle. (11.5)
#[cfg(not(target_arch = "wasm32"))]
const CHECK_EVERY: Duration = Duration::from_secs(1);

/// Reload the view when another process has written to the ledger. A view's
/// own key reloads at once; otherwise the ledger's change counter is read
/// at most once a second: a local check, no table read and no remote call,
/// so it is not a polling loop. (VIEW-001, convention 11.5) Says whether it
/// reloaded.
#[cfg(not(target_arch = "wasm32"))]
fn follow(app: &mut App, ledger: &Ledger, now: std::time::Instant) -> Result<bool> {
    if app.loaded {
        if app.last_check.is_some_and(|at| now.duration_since(at) < CHECK_EVERY) {
            return Ok(false);
        }
        app.last_check = Some(now);
        let version = ledger.data_version()?;
        if app.last_version == Some(version) {
            return Ok(false);
        }
        app.last_version = Some(version);
        if ledger.last_event_id()? == app.last_event {
            return Ok(false);
        }
    } else {
        app.last_check = Some(now);
        app.last_version = Some(ledger.data_version()?);
    }
    let last = ledger.last_event_id()?;
    app.rows = load(ledger, app.view)?;
    app.last_event = last;
    app.loaded = true;
    let len = app.rows.len();
    app.table.select(if len == 0 {
        None
    } else {
        Some(app.table.selected().unwrap_or(0).min(len - 1))
    });
    Ok(true)
}

/// One key press. Pure, so the keys are tested without a terminal.
fn press(app: &mut App, code: KeyCode, modifiers: KeyModifiers, page: usize) -> Outcome {
    let ctrl = modifiers.contains(KeyModifiers::CONTROL);
    if ctrl && code == KeyCode::Char('c') {
        return Outcome::Quit;
    }
    // Ctrl-l redraws whatever else is going on; `run` clears the screen.
    if ctrl && code == KeyCode::Char('l') {
        app.clear = true;
    }
    if app.help {
        app.help = false;
        return Outcome::Stay;
    }
    if let Some(typing) = &mut app.typing {
        match code {
            KeyCode::Enter => {
                app.query = app.typing.take().filter(|q| !q.is_empty());
                find(app, true);
            }
            KeyCode::Esc => app.typing = None,
            KeyCode::Backspace => {
                typing.pop();
            }
            KeyCode::Char(c) => typing.push(c),
            _ => {}
        }
        return Outcome::Stay;
    }
    if ctrl {
        match code {
            KeyCode::Char('l') => app.loaded = false,
            KeyCode::Char('d') => step(app, page / 2, true),
            KeyCode::Char('u') => step(app, page / 2, false),
            _ => {}
        }
        app.count = None;
        app.pending_g = false;
        return Outcome::Stay;
    }
    if let KeyCode::Char(d @ '0'..='9') = code
        && (d != '0' || app.count.is_some())
    {
        let digit = (d as u8 - b'0') as usize;
        app.count = Some(app.count.unwrap_or(0).saturating_mul(10).saturating_add(digit));
        return Outcome::Stay;
    }
    let count = app.count.take();
    if std::mem::take(&mut app.pending_g) {
        match code {
            KeyCode::Char('g') => match count {
                Some(n) => select(app, n.saturating_sub(1)),
                None => select(app, 0),
            },
            KeyCode::Char('t') => {
                let view = match count {
                    Some(n) if (1..=VIEWS.len()).contains(&n) => n - 1,
                    Some(_) => app.view,
                    None => (app.view + 1) % VIEWS.len(),
                };
                switch(app, view);
            }
            KeyCode::Char('T') => switch(app, (app.view + VIEWS.len() - 1) % VIEWS.len()),
            _ => {}
        }
        return Outcome::Stay;
    }
    let n = count.unwrap_or(1);
    match code {
        KeyCode::Char('q') => return Outcome::Quit,
        KeyCode::Char('g') => {
            app.pending_g = true;
            app.count = count;
        }
        KeyCode::Char('G') | KeyCode::End => select(app, count.map_or(usize::MAX, |c| c.saturating_sub(1))),
        KeyCode::Char('0') | KeyCode::Home => select(app, 0),
        KeyCode::Down | KeyCode::Char('j') => step(app, n, true),
        KeyCode::Up | KeyCode::Char('k') => step(app, n, false),
        KeyCode::Tab | KeyCode::BackTab => {
            app.focus = if app.focus == Pane::Table {
                Pane::Detail
            } else {
                Pane::Table
            }
        }
        KeyCode::Char('/') => app.typing = Some(String::new()),
        KeyCode::Char('n') => find(app, true),
        KeyCode::Char('N') => find(app, false),
        KeyCode::Char('?') => app.help = true,
        _ => {}
    }
    Outcome::Stay
}

/// Move the focused pane by `n`: rows in the table, lines in the detail.
fn step(app: &mut App, n: usize, down: bool) {
    match app.focus {
        Pane::Detail => {
            let n = u16::try_from(n).unwrap_or(u16::MAX);
            app.detail_scroll = if down {
                app.detail_scroll.saturating_add(n)
            } else {
                app.detail_scroll.saturating_sub(n)
            };
        }
        Pane::Table => {
            let at = app.table.selected().unwrap_or(0);
            select(
                app,
                if down {
                    at.saturating_add(n)
                } else {
                    at.saturating_sub(n)
                },
            );
        }
    }
}

fn select(app: &mut App, row: usize) {
    if app.rows.is_empty() {
        app.table.select(None);
    } else {
        app.table.select(Some(row.min(app.rows.len() - 1)));
        app.detail_scroll = 0;
    }
}

/// The next (or previous) row whose text holds the query, wrapping.
fn find(app: &mut App, forward: bool) {
    let Some(query) = app.query.as_ref().map(|q| q.to_lowercase()) else {
        return;
    };
    let len = app.rows.len();
    let at = app.table.selected().unwrap_or(0);
    let hit = (1..=len)
        .map(|i| {
            if forward {
                (at + i) % len
            } else {
                (at + len - i % len) % len
            }
        })
        .find(|&i| app.rows[i].to_string().to_lowercase().contains(&query));
    match hit {
        Some(i) => select(app, i),
        None => app.note = Some(format!("no match for /{query}")),
    }
}

fn switch(app: &mut App, view: usize) {
    app.view = view;
    app.loaded = false;
    app.table.select(Some(0));
    app.detail_scroll = 0;
}

#[cfg(not(target_arch = "wasm32"))]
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
                Constraint::Length(16),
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
                        Cell::from(by.clone()).style(Style::new().fg(if by.starts_with("mcp") {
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
            vec!["Run", "Name", "Text", "Deployment", "Status", "Winner", "Started"],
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
                        Cell::from(text(&x["text_id"])),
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
                .border_style(if app.focus == Pane::Table {
                    Style::new().fg(theme.mauve)
                } else {
                    Style::new().fg(theme.surface2)
                })
                .title(VIEWS[app.view]),
        );
    frame.render_stateful_widget(table, body, &mut app.table);
    if empty {
        let hint = [
            "No deployments yet: `modelpnt deploy` or `modelpnt adopt NAME --resource-id POD_ID`.",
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
    let focused = |pane: Pane| {
        if app.focus == pane {
            Style::new().fg(theme.mauve)
        } else {
            Style::new().fg(theme.surface2)
        }
    };
    frame.render_widget(
        Paragraph::new(detail_text)
            .style(Style::new().fg(theme.subtext))
            .wrap(Wrap { trim: true })
            .scroll((app.detail_scroll, 0))
            .block(
                Block::new()
                    .borders(Borders::ALL)
                    .border_style(focused(Pane::Detail))
                    .title("Detail"),
            ),
        detail,
    );
    // The footer: a search being typed, else a note, else the key hints.
    let footer = match (&app.typing, &app.note) {
        (Some(typing), _) => format!("/{typing}"),
        (None, Some(note)) => note.clone(),
        (None, None) => "gt/gT views   Tab pane   jk move   gg/G ends   / find   ? keys   q quit".into(),
    };
    frame.render_widget(Paragraph::new(footer).style(Style::new().fg(theme.overlay)), foot);
    if app.help {
        let width = 64.min(frame.area().width);
        let height = (KEYS.len() as u16 + 2).min(frame.area().height);
        let area = Rect {
            x: frame.area().width.saturating_sub(width) / 2,
            y: frame.area().height.saturating_sub(height) / 2,
            width,
            height,
        };
        let lines: Vec<Line> = KEYS
            .iter()
            .map(|(key, what)| {
                Line::from(vec![
                    Span::styled(format!("{key:<18}"), Style::new().fg(theme.mauve)),
                    Span::styled(*what, Style::new().fg(theme.text)),
                ])
            })
            .collect();
        frame.render_widget(ratatui::widgets::Clear, area);
        frame.render_widget(
            Paragraph::new(lines).block(
                Block::new()
                    .borders(Borders::ALL)
                    .border_style(Style::new().fg(theme.mauve))
                    .title("Keys"),
            ),
            area,
        );
    }
}

#[cfg(target_arch = "wasm32")]
include!("../../terminal/view.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};
    use serde_json::json;

    fn app_with(rows: usize) -> App {
        let mut app = App::new(None);
        app.rows = (0..rows).map(|i| json!({"name": format!("row{i}")})).collect();
        app.table.select(Some(0));
        app
    }

    fn keys(app: &mut App, typed: &str) {
        for c in typed.chars() {
            press(app, KeyCode::Char(c), KeyModifiers::NONE, 10);
        }
    }

    #[test]
    fn counts_and_g_motions_move_and_switch_views() {
        let mut app = app_with(20);
        keys(&mut app, "5j");
        assert_eq!(app.table.selected(), Some(5));
        keys(&mut app, "12gg");
        assert_eq!(app.table.selected(), Some(11));
        keys(&mut app, "G");
        assert_eq!(app.table.selected(), Some(19));
        keys(&mut app, "0");
        assert_eq!(app.table.selected(), Some(0));
        press(&mut app, KeyCode::Char('d'), KeyModifiers::CONTROL, 10);
        assert_eq!(app.table.selected(), Some(5));
        keys(&mut app, "gt");
        assert_eq!(app.view, 1);
        keys(&mut app, "gT");
        assert_eq!(app.view, 0);
        keys(&mut app, "3gt");
        assert_eq!(app.view, 2);
        // A bare digit is a count, not a view switch.
        keys(&mut app, "4");
        assert_eq!(app.view, 2);
    }

    #[test]
    fn find_tab_help_and_quitting() {
        let mut app = app_with(5);
        keys(&mut app, "/row3");
        press(&mut app, KeyCode::Enter, KeyModifiers::NONE, 10);
        assert_eq!(app.table.selected(), Some(3));
        keys(&mut app, "n");
        assert_eq!(app.table.selected(), Some(3), "the only match wraps to itself");
        press(&mut app, KeyCode::Tab, KeyModifiers::NONE, 10);
        keys(&mut app, "3j");
        assert_eq!((app.table.selected(), app.detail_scroll), (Some(3), 3));
        keys(&mut app, "?");
        assert!(app.help);
        assert_eq!(
            press(&mut app, KeyCode::Char('q'), KeyModifiers::NONE, 10),
            Outcome::Stay
        );
        assert!(!app.help);
        assert_eq!(
            press(&mut app, KeyCode::Char('c'), KeyModifiers::CONTROL, 10),
            Outcome::Quit
        );
        assert_eq!(
            press(&mut app, KeyCode::Char('q'), KeyModifiers::NONE, 10),
            Outcome::Quit
        );
    }

    /// The backward keys: k, Ctrl-u and N, each the mirror of j, Ctrl-d
    /// and n. (IFACE-014)
    #[test]
    fn k_ctrl_u_and_n_move_back() {
        let mut app = app_with(20);
        keys(&mut app, "13gg");
        assert_eq!(app.table.selected(), Some(12));
        press(&mut app, KeyCode::Char('u'), KeyModifiers::CONTROL, 10);
        assert_eq!(app.table.selected(), Some(7), "half of a ten-row page up");
        keys(&mut app, "k");
        assert_eq!(app.table.selected(), Some(6));
        keys(&mut app, "3k");
        assert_eq!(app.table.selected(), Some(3));
        press(&mut app, KeyCode::Char('u'), KeyModifiers::CONTROL, 10);
        assert_eq!(app.table.selected(), Some(0), "stops at the first row");

        // row1 and row1x match /row1: N goes back through them, wrapping.
        let mut app = App::new(None);
        app.rows = ["row1", "other", "row1x", "other"]
            .iter()
            .map(|n| json!({"name": n}))
            .collect();
        app.table.select(Some(3));
        keys(&mut app, "/row1");
        press(&mut app, KeyCode::Enter, KeyModifiers::NONE, 10);
        assert_eq!(app.table.selected(), Some(0), "forward from the last row wraps");
        keys(&mut app, "N");
        assert_eq!(app.table.selected(), Some(2), "back from the first match wraps");
        keys(&mut app, "N");
        assert_eq!(app.table.selected(), Some(0));
    }

    /// `?` draws every key the viewer has, each beside what it does, and
    /// the family's keys are all among them. (IFACE-014)
    #[test]
    fn help_lists_every_key() {
        for family in [
            "gt", "gT", "Ngt", "Tab", "j", "k", "gg", "G", "Ctrl-d", "Ctrl-u", "/", "n", "N", "?", "Ctrl-l", "q",
            "Ctrl-c",
        ] {
            assert!(
                KEYS.iter()
                    .any(|(key, _)| key.split([' ', ',']).any(|word| word == family)),
                "help does not list {family}"
            );
        }
        let theme = Theme::catppuccin_mocha();
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = app_with(3);
        keys(&mut app, "?");
        terminal.draw(|frame| draw(frame, &mut app, &theme)).unwrap();
        let screen = lines(&terminal);
        for (key, what) in KEYS {
            let line = format!("{key:<18}{what}");
            assert!(
                screen.iter().any(|l| l.contains(&line)),
                "help does not show `{line}`:\n{}",
                screen.join("\n")
            );
        }
    }

    /// Ctrl-l asks for the screen to be cleared and reads the ledger again
    /// at once, without waiting for the once-a-second check. (IFACE-014)
    #[test]
    fn ctrl_l_redraws_and_rereads_the_ledger() {
        let path = std::env::temp_dir().join(format!("modelpnt-ctrl-l-{}.sqlite3", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let viewer = Ledger::open(&path).unwrap();
        let writer = Ledger::open(&path).unwrap();
        let mut app = App::new(None);
        app.view = 1;
        let now = std::time::Instant::now();
        assert!(follow(&mut app, &viewer, now).unwrap());
        let before = app.rows.len();
        writer.record("cli", Some("qwen4"), "stop", "ok", json!({})).unwrap();
        assert!(
            !follow(&mut app, &viewer, now).unwrap(),
            "within the second, not re-read"
        );
        assert!(!app.clear);
        press(&mut app, KeyCode::Char('l'), KeyModifiers::CONTROL, 10);
        assert!(app.clear, "Ctrl-l asks `run` to clear the screen");
        assert!(follow(&mut app, &viewer, now).unwrap(), "Ctrl-l re-reads at once");
        assert_eq!(app.rows.len(), before + 1);
        drop((viewer, writer));
        let _ = std::fs::remove_file(&path);
    }

    fn lines(terminal: &Terminal<TestBackend>) -> Vec<String> {
        let buffer = terminal.backend().buffer();
        buffer
            .content()
            .chunks(usize::from(buffer.area.width))
            .map(|row| row.iter().map(|c| c.symbol()).collect())
            .collect()
    }

    /// Each view shows its rows, and every column is read from the field
    /// of the same name in what the CLI and MCP list: a deployment, an
    /// action, a benchmark and an experiment are recorded, and each value
    /// is looked for in the table (not the detail pane, which shows the
    /// whole row). (VIEW-001, IFACE-001)
    #[test]
    fn every_view_shows_its_rows_by_the_fields_the_cli_and_mcp_name() {
        use crate::{
            install::For,
            ledger::{Benchmark, Deployment},
            ops::Ops,
            settings::Settings,
        };
        let ops = Ops {
            settings: Settings::default(),
            ledger: Ledger::in_memory().unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: std::env::temp_dir().join("modelpnt-view-fields.sqlite3"),
        };
        ops.ledger
            .save_deployment(&Deployment {
                name: "alpha".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod123".into(),
                data_center: Some("EU-RO-1".into()),
                status: Some("RUNNING".into()),
                cost_per_hr: Some(0.89),
                config_id: Some("p7f3e9".into()),
                ..Deployment::default()
            })
            .unwrap();
        ops.ledger
            .record("mcp:claude", Some("alpha"), "deploy", "ok", json!({}))
            .unwrap();
        ops.ledger
            .add_benchmark(&Benchmark {
                deployment: Some("alpha".into()),
                runtime: Some("vllm".into()),
                profile: "coding".into(),
                streams: Some(64),
                ttft_p50_ms: Some(123.0),
                ttft_p95_ms: Some(456.5),
                output_tps: Some(789.0),
                completed: Some(11),
                errored: Some(2),
                incomplete: Some(3),
                started_at: Some(1_700_000_000.0),
                variant: Some("kv4b".into()),
                cost_per_hr: Some(2.0),
                report: "r1".into(),
                metadata: json!({}),
                ..Benchmark::default()
            })
            .unwrap();
        let run = ops
            .ledger
            .start_experiment("kv-sweep", "1", "name = kv-sweep", "alpha")
            .unwrap();
        ops.ledger
            .finish_experiment(run, "done", &json!([{"variant": "kv-best"}]))
            .unwrap();

        // Per view: the list operation both faces call, and each column's
        // field with the column's width (a long value is cut to it).
        let views: [(&str, &[(&str, usize)]); 4] = [
            (
                "list_deployments",
                &[
                    ("name", 14),
                    ("status", 10),
                    ("runtime", 10),
                    ("recipe", 16),
                    ("data_center", 12),
                    ("cost_per_hr", 7),
                    ("preset_id", 12),
                ],
            ),
            (
                "list_events",
                &[
                    ("time", 20),
                    ("actor", 16),
                    ("deployment", 14),
                    ("kind", 18),
                    ("outcome", 8),
                ],
            ),
            (
                "list_benchmarks",
                &[
                    ("started", 20),
                    ("runtime", 9),
                    ("profile", 12),
                    ("streams", 7),
                    ("ttft_p50_ms", 9),
                    ("ttft_p95_ms", 9),
                    ("output_tps", 7),
                    ("cost_per_million_output_tokens", 7),
                    ("variant", 8),
                ],
            ),
            (
                "list_experiments",
                &[
                    ("run_id", 5),
                    ("name", 18),
                    ("text_id", 13),
                    ("deployment", 14),
                    ("status", 8),
                    ("started", 19),
                ],
            ),
        ];
        let theme = Theme::catppuccin_mocha();
        let mut terminal = Terminal::new(TestBackend::new(140, 30)).unwrap();
        for (view, (tool, fields)) in views.iter().enumerate() {
            let listed = crate::dispatch::call(
                &ops,
                tool,
                &json!({}),
                For::Person {
                    env_file: None,
                    db: None,
                },
            )
            .unwrap();
            let item = &listed["items"][0];
            let mut app = App::new(None);
            app.view = view;
            app.rows = load(&ops.ledger, view).unwrap();
            app.table.select(Some(0));
            terminal.draw(|frame| draw(frame, &mut app, &theme)).unwrap();
            // The table: below the tab line, above the 8-line detail pane.
            let table = lines(&terminal)[1..21].join("\n");
            for (field, width) in *fields {
                assert!(!item[*field].is_null(), "{tool} has no `{field}`: {item}");
                let shown: String = text(&item[*field]).chars().take(*width).collect();
                assert!(
                    table.contains(&shown),
                    "{}: `{field}` ({shown}) is not shown:\n{table}",
                    VIEWS[view]
                );
            }
            match view {
                2 => assert!(table.contains("11/2/3"), "completed/errored/incomplete:\n{table}"),
                3 => {
                    assert_eq!(item["ranking"][0]["variant"], "kv-best");
                    assert!(table.contains("kv-best"), "the winner:\n{table}");
                }
                _ => {}
            }
        }
    }

    #[test]
    fn the_viewer_follows_what_another_process_records() {
        let path = std::env::temp_dir().join(format!("modelpnt-follow-{}.sqlite3", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let viewer = Ledger::open(&path).unwrap();
        // Another connection to the same file, as the CLI or an agent is.
        let writer = Ledger::open(&path).unwrap();
        let mut app = App::new(None);
        app.view = VIEWS
            .iter()
            .position(|v| v.to_lowercase().contains("activ"))
            .unwrap_or(1);
        let start = std::time::Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        assert!(follow(&mut app, &viewer, at(0)).unwrap(), "the first tick loads");
        let before = app.rows.len();
        assert!(
            !follow(&mut app, &viewer, at(1)).unwrap(),
            "nothing new, nothing reloaded"
        );
        writer.record("cli", Some("qwen4"), "stop", "ok", json!({})).unwrap();
        // Checked at most once a second: a tick within the second waits.
        assert!(
            !follow(&mut app, &viewer, at(1)).unwrap(),
            "checked again within the second"
        );
        assert!(
            follow(&mut app, &viewer, at(2)).unwrap(),
            "a new event reloads the view"
        );
        assert_eq!(app.rows.len(), before + 1);
        // A view's own key reloads at once, whatever the clock.
        app.loaded = false;
        assert!(follow(&mut app, &viewer, at(2)).unwrap());
        drop((viewer, writer));
        let _ = std::fs::remove_file(&path);
    }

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
                let mut app = App::new(None);
                app.view = view;
                app.rows = load(&ledger, view).unwrap();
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

    /// The README's picture: the Benchmarks view drawn by `draw` on a
    /// made-up in-memory ledger, written as SVG in the theme's colours.
    /// No provider, key, file or real ledger is touched. Regenerate with
    /// `cargo test --lib readme_image -- --ignored`.
    #[test]
    #[ignore]
    fn readme_image() {
        use crate::ledger::{Benchmark, Deployment};
        let ledger = Ledger::in_memory().unwrap();
        ledger
            .save_deployment(&Deployment {
                name: "demo".into(),
                provider: "runpod".into(),
                recipe: "qwen4-35b-a3b".into(),
                runtime: "qwengine".into(),
                resource_id: "pod-demo".into(),
                data_center: Some("EU-XX-1".into()),
                status: Some("RUNNING".into()),
                cost_per_hr: Some(0.89),
                ..Deployment::default()
            })
            .unwrap();
        // runtime, profile, streams, TTFT p50 and p95, tok/s, ok/err/incomplete
        type Row<'a> = (&'a str, &'a str, i64, f64, f64, f64, (i64, i64, i64));
        let rows: [Row; 7] = [
            ("qwengine", "short", 1, 180.0, 213.0, 251.0, (185, 0, 1)),
            ("qwengine", "coding", 1, 539.0, 757.0, 211.0, (81, 0, 1)),
            ("qwengine", "document", 1, 1590.0, 1650.0, 101.0, (43, 0, 1)),
            ("qwengine", "concurrency", 2, 1010.0, 1180.0, 302.0, (115, 0, 2)),
            ("qwengine", "concurrency", 8, 5640.0, 6300.0, 304.0, (116, 0, 8)),
            ("vllm", "short", 1, 403.0, 430.0, 11.8, (9, 0, 1)),
            ("vllm", "coding", 1, 759.0, 837.0, 8.5, (3, 0, 1)),
        ];
        for (i, (runtime, profile, streams, p50, p95, tps, (ok, err, inc))) in rows.into_iter().enumerate() {
            ledger
                .add_benchmark(&Benchmark {
                    deployment: Some("demo".into()),
                    recipe: Some("qwen4-35b-a3b".into()),
                    runtime: Some(runtime.into()),
                    profile: profile.into(),
                    streams: Some(streams),
                    seconds: Some(90.0),
                    ttft_p50_ms: Some(p50),
                    ttft_p95_ms: Some(p95),
                    output_tps: Some(tps),
                    completed: Some(ok),
                    errored: Some(err),
                    incomplete: Some(inc),
                    started_at: Some(1_796_900_000.0 + 120.0 * i as f64),
                    cost_per_hr: Some(0.89),
                    report: "fixture".into(),
                    metadata: json!({}),
                    ..Benchmark::default()
                })
                .unwrap();
        }
        let theme = Theme::catppuccin_mocha();
        let (width, height) = (100u16, 24u16);
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        let mut app = App::new(None);
        app.view = 2;
        app.rows = load(&ledger, 2).unwrap();
        app.table.select(Some(0));
        terminal.draw(|frame| draw(frame, &mut app, &theme)).unwrap();
        let svg = to_svg(terminal.backend().buffer(), &theme, VIEWS_TITLE);
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/images/modelpnt.svg");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, svg).unwrap();
    }

    const VIEWS_TITLE: &str = "modelpnt's viewer on its Benchmarks view: seven runs of one deployment, \
        each with its runtime, workload, streams, time to first token, output tokens a second and cost \
        per million output tokens, and the selected run in full below";

    /// A drawn screen as SVG: a rectangle per background run, a text per
    /// foreground run, cell for cell.
    fn to_svg(buffer: &ratatui::buffer::Buffer, theme: &Theme, title: &str) -> String {
        use ratatui::style::{Color, Modifier};
        let hex = |c: Color, default: Color| {
            let c = if c == Color::Reset { default } else { c };
            match c {
                Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
                other => panic!("the theme drew a colour with no RGB value: {other:?}"),
            }
        };
        let escape = |s: &str| {
            s.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('\'', "&#x27;")
        };
        let background = Color::Rgb(0x1e, 0x1e, 0x2e);
        let (cw, ch, px, py) = (8.4, 18.0, 22.4, 14.0);
        let (w, h) = (
            buffer.area.width as f64 * cw + 2.0 * px,
            buffer.area.height as f64 * ch + 2.0 * py,
        );
        let mut out = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.1} {h:.1}\" width=\"{w:.0}\" height=\"{h:.0}\" \
             font-family=\"&#x27;Cascadia Mono&#x27;, &#x27;SF Mono&#x27;, Menlo, Consolas, &#x27;DejaVu Sans Mono&#x27;, \
             &#x27;Liberation Mono&#x27;, monospace\" font-size=\"14\" xml:space=\"preserve\" style=\"white-space:pre\">\n\
             <title>{}</title>\n<rect width=\"{w:.1}\" height=\"{h:.1}\" rx=\"8\" fill=\"{}\"/>\n",
            escape(title),
            hex(background, background)
        );
        let mut texts = String::new();
        for y in 0..buffer.area.height {
            let row: Vec<_> = (0..buffer.area.width).map(|x| &buffer[(x, y)]).collect();
            let top = py + y as f64 * ch;
            // Background runs.
            let mut x = 0;
            while x < row.len() {
                let bg = row[x].bg;
                let mut end = x + 1;
                while end < row.len() && row[end].bg == bg {
                    end += 1;
                }
                if bg != Color::Reset {
                    out += &format!(
                        "<rect x=\"{:.1}\" y=\"{top:.1}\" width=\"{:.1}\" height=\"{ch:.1}\" fill=\"{}\"/>\n",
                        px + x as f64 * cw,
                        (end - x) as f64 * cw,
                        hex(bg, background)
                    );
                }
                x = end;
            }
            // Foreground runs, blanks dropped.
            let mut x = 0;
            while x < row.len() {
                let (fg, bold) = (row[x].fg, row[x].modifier.contains(Modifier::BOLD));
                let mut end = x + 1;
                while end < row.len() && row[end].fg == fg && row[end].modifier.contains(Modifier::BOLD) == bold {
                    end += 1;
                }
                // Each word its own text, so a renderer that closes up
                // spaces cannot stretch the glyphs around them.
                let symbols: Vec<&str> = row[x..end].iter().map(|c| c.symbol()).collect();
                let mut i = 0;
                while i < symbols.len() {
                    if symbols[i] == " " {
                        i += 1;
                        continue;
                    }
                    let first = i;
                    while i < symbols.len() && symbols[i] != " " {
                        i += 1;
                    }
                    let word: String = symbols[first..i].concat();
                    let (start, cells) = (x + first, i - first);
                    texts += &format!(
                        "<text x=\"{:.1}\" y=\"{:.1}\" textLength=\"{:.1}\" lengthAdjust=\"spacingAndGlyphs\" fill=\"{}\"{}>{}</text>\n",
                        px + start as f64 * cw,
                        top + 13.0,
                        cells as f64 * cw,
                        hex(fg, theme.text),
                        if bold { " font-weight=\"bold\"" } else { "" },
                        escape(&word)
                    );
                }
                x = end;
            }
        }
        out + &texts + "</svg>\n"
    }
}
