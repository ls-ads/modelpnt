// Included in the native tui module for the browser build only. Reuse App,
// press, select, switch, draw and theme. Replace the live ledger with JSON.
pub(crate) struct Browser {
    app: App,
    snapshot: [Vec<Value>; 4],
}

fn snapshots(mut data: Value) -> [Vec<Value>; 4] {
    ["deployments", "activity", "benchmarks", "experiments"].map(|name| {
        let value = data.get_mut(name).map(Value::take).unwrap_or_default();
        match value {
            Value::Array(rows) => rows.into_iter().filter(Value::is_object).collect(),
            _ => Vec::new(),
        }
    })
}

impl Browser {
    pub(crate) fn new(data: Value) -> Self {
        let mut viewer = Self {
            app: App::new(None),
            snapshot: snapshots(data),
        };
        viewer.app.view = viewer.snapshot.iter().position(|rows| !rows.is_empty()).unwrap_or(0);
        viewer.reload();
        viewer
    }

    fn reload(&mut self) {
        let row = self.app.table.selected().unwrap_or(0);
        self.app.rows.clone_from(&self.snapshot[self.app.view]);
        self.app.loaded = true;
        self.app.clear = false;
        self.app.note = None;
        select(&mut self.app, row);
    }

    pub(crate) fn update(&mut self, data: Value) {
        self.snapshot = snapshots(data);
        self.reload();
    }

    pub(crate) fn key(&mut self, key: ratatui::crossterm::event::KeyEvent, height: u16) -> bool {
        let page = usize::from(height.saturating_sub(12)).max(2);
        let outcome = press(&mut self.app, key.code, key.modifiers, page);
        if !self.app.loaded {
            self.reload();
        }
        outcome == Outcome::Quit
    }

    pub(crate) fn draw(&mut self, frame: &mut Frame) {
        draw(frame, &mut self.app, &Theme::catppuccin_mocha());
    }

    pub(crate) fn effect(&mut self) -> Value {
        Value::Null
    }
}
