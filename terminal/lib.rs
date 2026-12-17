include!("runtime.rs");

// The browser only reads a supplied snapshot. No provider client or local
// SQLite ledger is linked into this target.
#[path = "../src/tui/mod.rs"]
#[allow(dead_code)]
mod tui;
use tui::Browser;

mod ledger {
    // Match the ledger's UTC display convention without parsing other strings.
    pub fn for_people(text: &str) -> String {
        let b = text.as_bytes();
        if b.len() == 20
            && b[10] == b'T'
            && b[19] == b'Z'
            && [4, 7].iter().all(|&i| b[i] == b'-')
            && [13, 16].iter().all(|&i| b[i] == b':')
        {
            format!("{} {}", &text[..10], &text[11..19])
        } else {
            text.to_owned()
        }
    }
}
