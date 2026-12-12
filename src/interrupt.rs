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

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read},
        path::Path,
        process::Stdio,
        sync::mpsc,
    };

    use super::*;

    /// Run only as a child of the test below, which signals it: the
    /// handler is process-wide, so it must not be installed in the test
    /// process itself.
    #[test]
    #[ignore = "run as a child by a_real_signal_tears_down_and_a_second_exits_at_once"]
    fn signalled_child() {
        let Some(ledger) = std::env::var_os("MODELPNT_SIGNAL_CHILD") else {
            return;
        };
        install();
        // What the command made before the signal, recorded at creation as
        // every command records what bills.
        let ledger = crate::ledger::Ledger::open(Path::new(&ledger)).unwrap();
        ledger
            .save_working_pod(&crate::ledger::WorkingPod {
                pod_id: "pod-left".into(),
                provider: "runpod".into(),
                data_center: "EU-RO-1".into(),
                purpose: "capacity search".into(),
                cost_per_hr: Some(0.89),
                teardown_error: None,
            })
            .unwrap();
        println!("CHILD-READY");
        // The first signal ends the wait, as it ends a command's wait loops.
        let first = sleep(Duration::from_secs(30));
        println!("CHILD-WAIT-ENDED {}", first.is_err());
        // A teardown that hangs: only a second signal ends the process.
        thread::sleep(Duration::from_secs(30));
        println!("CHILD-OUTLIVED");
    }

    // Sending a console control event on Windows needs the Win32 API,
    // which this crate reaches only through unsafe code; a Unix signal is
    // sent with `kill`.
    #[test]
    #[cfg_attr(not(unix), ignore = "a real signal is sent on Unix only")]
    fn a_real_signal_tears_down_and_a_second_exits_at_once() {
        let dir = std::env::temp_dir().join(format!("modelpnt-signal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.sqlite3");
        crate::ledger::Ledger::open(&path).unwrap();
        // The test binary again, as a system utility: an empty environment.
        let mut child = crate::child::system(std::env::current_exe().unwrap())
            .args([
                "interrupt::tests::signalled_child",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("MODELPNT_SIGNAL_CHILD", &path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id().to_string();
        let (lines, said) = mpsc::channel();
        let stdout = child.stdout.take().unwrap();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if lines.send(line).is_err() {
                    break;
                }
            }
        });
        let until = |token: &str| loop {
            match said.recv_timeout(Duration::from_secs(30)) {
                Ok(line) if line.contains(token) => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
        };
        let signal = || {
            crate::child::system("kill")
                .args(["-TERM", &pid])
                .status()
                .is_ok_and(|s| s.success())
        };
        assert!(until("CHILD-READY"), "the child started");

        // SIGTERM once: the wait ends with an error, so teardown can run.
        assert!(signal());
        assert!(until("CHILD-WAIT-ENDED true"), "the first signal ended the wait");

        // Again, while teardown hangs: the process exits at once.
        let began = Instant::now();
        assert!(signal());
        let status = child.wait().unwrap();
        assert!(began.elapsed() < Duration::from_secs(10), "{:?}", began.elapsed());
        assert_eq!(status.code(), Some(130));
        assert!(!until("CHILD-OUTLIVED"));
        let mut stderr = String::new();
        child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        assert!(stderr.contains("tearing down what this command made"), "{stderr}");
        assert!(
            stderr.contains("interrupted again: exiting; `modelpnt status`"),
            "{stderr}"
        );

        // What was left is in `status`, read from the ledger alone.
        let ops = crate::ops::Ops {
            settings: crate::settings::Settings::default(),
            ledger: crate::ledger::Ledger::open(&path).unwrap(),
            actor: "cli".into(),
            recipe: None,
            db_path: path.clone(),
        };
        let status = ops.status().unwrap();
        assert_eq!(status["working_pods"][0]["pod_id"], "pod-left", "{status}");
        drop(ops);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
