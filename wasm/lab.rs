//! Analyze successful single-stream latencies with the native load benchmark estimator.
#[path = "../src/percentiles.rs"]
mod percentiles;
fn analyze(input: &str) -> String {
    let Ok(samples) = input
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()
    else {
        return "Enter latency samples in milliseconds.".into();
    };
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite() || *v < 0. || *v > 86400000.) {
        return "Enter latency samples from 0 to 86,400,000 ms.".into();
    }
    let mut text = format!("{} successful requests", samples.len());
    for p in [50, 95, 99] {
        let value = percentiles::percentile(&samples, p as f64).unwrap();
        text.push_str(&format!("\np{p}    {value:.2} ms"));
    }
    text
}
use std::cell::RefCell;
thread_local! { static DATA: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) }; }

// SAFETY: the four names are unique in this standalone module. The host
// exchanges bounded bytes by value and never supplies a pointer.
#[unsafe(no_mangle)]
pub extern "C" fn clear() {
    DATA.with_borrow_mut(Vec::clear);
}

#[unsafe(no_mangle)]
pub extern "C" fn push(byte: u32) {
    DATA.with_borrow_mut(|b| {
        if b.len() <= 4096 {
            b.push(byte as u8);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn run() -> u32 {
    DATA.with_borrow_mut(|b| {
        let output = match std::str::from_utf8(b) {
            Ok(input) if input.len() <= 4096 => analyze(input),
            _ => "Use up to 4096 UTF-8 bytes.".into(),
        };
        *b = output.into_bytes();
        b.len() as u32
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn get(index: u32) -> u32 {
    DATA.with_borrow(|b| b.get(index as usize).copied().unwrap_or(0) as u32)
}
