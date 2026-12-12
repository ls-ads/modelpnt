//! Ctrl-C (and Ctrl-Break, console close, SIGTERM) for commands that make
//! things that bill.
//!
//! Killing the process mid-command would leave its Pods running. So the
//! first interrupt only raises a flag: every wait loop checks it through
//! [`sleep`] and returns an error, and that error takes the command's own
//! teardown path, the one a failure takes. A second interrupt exits at
//! once; what is left is still in the ledger, so `status` shows it.

use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, bail};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Install the handler, once, at the start of a command.
pub fn install() {
    let installed = ctrlc::set_handler(|| {
        if INTERRUPTED.swap(true, Ordering::SeqCst) {
            eprintln!("modelpnt: interrupted again: exiting; `modelpnt status` lists anything left billing");
            std::process::exit(130);
        }
        eprintln!("modelpnt: interrupted: tearing down what this command made (interrupt again to exit at once)");
    });
    // Without a handler the default applies: say so rather than fail.
    if installed.is_err() {
        eprintln!("modelpnt: cannot catch interrupts here; an interrupted command may leave Pods for `status`");
    }
}

pub fn requested() -> bool {
    INTERRUPTED.load(Ordering::SeqCst) || raised_here()
}

/// What a command's worker threads check: the interrupt as seen by the
/// thread that started them. Outside tests that is the process's flag.
#[derive(Clone)]
pub struct Watch(#[cfg(test)] std::sync::Arc<AtomicBool>);

/// Watch for an interrupt from other threads, on this thread's behalf.
pub fn watch() -> Watch {
    #[cfg(test)]
    return Watch(RAISED_HERE.with(std::sync::Arc::clone));
    #[cfg(not(test))]
    Watch()
}

impl Watch {
    pub fn requested(&self) -> bool {
        #[cfg(test)]
        if self.0.load(Ordering::SeqCst) {
            return true;
        }
        INTERRUPTED.load(Ordering::SeqCst)
    }

    /// Raise the interrupt for the watched thread, as Ctrl-C would.
    #[cfg(test)]
    pub fn raise(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

// Tests run side by side, so a test raises an interrupt for its own thread
// (and the workers it watches for) rather than for the whole process.
#[cfg(test)]
thread_local! {
    static RAISED_HERE: std::sync::Arc<AtomicBool> = std::sync::Arc::new(AtomicBool::new(false));
}

#[cfg(test)]
fn raised_here() -> bool {
    RAISED_HERE.with(|r| r.load(Ordering::SeqCst))
}

#[cfg(not(test))]
fn raised_here() -> bool {
    false
}

/// Fail if an interrupt arrived, so the caller's teardown runs.
pub fn check() -> Result<()> {
    if requested() {
        bail!("interrupted");
    }
    Ok(())
}

/// Sleep, waking within a fifth of a second of an interrupt.
pub fn sleep(duration: Duration) -> Result<()> {
    let end = Instant::now() + duration;
    loop {
        check()?;
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        thread::sleep(left.min(Duration::from_millis(200)));
    }
}

/// Raise an interrupt for the calling thread, as Ctrl-C would.
#[cfg(test)]
pub fn raise_for_test() {
    watch().raise();
}
