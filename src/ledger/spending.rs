//! Conservative MCP compute reservations, in US cents. Reservations never
//! expire or refund automatically: a lost response can still mean a charge.
use super::Ledger;
use anyhow::{Result, anyhow, ensure};
use rusqlite::{OptionalExtension, params};
use serde_json::{Value, json};

#[derive(Debug)]
pub(crate) struct Lease {
    end: i64,
    hourly: Option<i64>,
}

fn epoch(db: &rusqlite::Connection, time: &str) -> Result<i64> {
    db.query_row("SELECT unixepoch(?1)", [time], |r| r.get::<_, Option<i64>>(0))?
        .ok_or_else(|| anyhow!("invalid provider stop time"))
}

impl Lease {
    pub(crate) fn check(&self, ledger: &Ledger, instance: &crate::provider::Instance) -> Result<()> {
        let actual = instance
            .stop_at
            .as_ref()
            .and_then(|x| x.as_deref())
            .ok_or_else(|| anyhow!("provider omitted stop time"))?;
        ensure!(
            epoch(&ledger.db, actual)? == self.end,
            "provider returned a different stop time"
        );
        if let Some(rate) = self.hourly {
            let price = instance
                .cost_per_hr
                .ok_or_else(|| anyhow!("no hourly price returned"))?;
            ensure!(
                price.is_finite() && price > 0.0 && price <= rate as f64 / 100.0,
                "hourly price outside the reserved rate"
            );
        }
        Ok(())
    }
}

impl Ledger {
    /// Only the local CLI at a terminal can change the allocation.
    pub fn set_budget(&self, cap: i64, hourly: i64) -> Result<()> {
        ensure!(
            cap >= 0 && (1..=100_000_000).contains(&hourly),
            "use nonnegative total cents and positive hourly cents up to 100000000"
        );
        let tx = rusqlite::Transaction::new_unchecked(&self.db, rusqlite::TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS agent_budget (
            id INTEGER PRIMARY KEY CHECK(id=1), cap INTEGER NOT NULL,
            hourly INTEGER NOT NULL, reserved INTEGER NOT NULL
        );",
        )?;
        tx.execute(
            "INSERT INTO agent_budget VALUES(1,?1,?2,0)
        ON CONFLICT(id) DO UPDATE SET cap=excluded.cap,hourly=excluded.hourly",
            params![cap, hourly],
        )?;
        self.record(
            crate::ops::PERSON,
            None,
            "budget-set",
            "ok",
            json!({"cap_cents":cap,"hourly_cents":hourly}),
        )?;
        tx.commit()?;
        Ok(())
    }

    fn limits(&self) -> Result<Option<(i64, i64, i64)>> {
        if !self.db.table_exists(None, "agent_budget")? {
            return Ok(None);
        }
        let policy = self
            .db
            .query_row("SELECT cap,hourly,reserved FROM agent_budget WHERE id=1", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .optional()?;
        ensure!(policy.is_some(), "invalid budget configuration");
        Ok(policy)
    }

    pub fn budget(&self) -> Result<Value> {
        Ok(match self.limits()? {
            None => json!({"configured":false}),
            Some((cap, hourly, reserved)) => {
                json!({"configured":true,"cap_cents":cap,"hourly_cents":hourly,"reserved_cents":reserved,"remaining_cents":(cap-reserved).max(0)})
            }
        })
    }

    pub(crate) fn check_deadline(&self, stop: Option<&str>) -> Result<(i64, i64)> {
        let stop = stop.ok_or_else(|| {
            anyhow!("MCP compute needs a provider stop time: set runpod --stop-at to a UTC timestamp within 24 hours")
        })?;
        let end = epoch(&self.db, stop)?;
        let (now, canonical): (i64, String) = self.db.query_row(
            "SELECT unixepoch(),strftime('%Y-%m-%dT%H:%M:%SZ',?1,'unixepoch')",
            [end],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        ensure!(
            canonical == stop && (1..=86400).contains(&(end - now)),
            "MCP stop time must be YYYY-MM-DDTHH:MM:SSZ within the next 24 hours"
        );
        Ok((now, end))
    }
    pub(crate) fn reserve(&self, actor: &str, name: &str, stop: Option<&str>) -> Result<Lease> {
        self.reserve_at(actor, name, stop, None)
    }

    /// Reserve what a machine of a known hourly price can cost through its
    /// stop time, instead of the allowance's whole hourly rate. The price
    /// must still be inside that rate, and the lease later refuses a
    /// machine that turns out dearer than the price reserved.
    pub(crate) fn reserve_priced(&self, actor: &str, name: &str, stop: &str, usd_per_hour: f64) -> Result<Lease> {
        ensure!(
            usd_per_hour.is_finite() && usd_per_hour > 0.0 && usd_per_hour <= 1_000_000.0,
            "invalid hourly price"
        );
        self.reserve_at(
            actor,
            name,
            Some(stop),
            Some((usd_per_hour * 100.0 - 1e-6).ceil() as i64),
        )
    }

    fn reserve_at(&self, actor: &str, name: &str, stop: Option<&str>, price: Option<i64>) -> Result<Lease> {
        let tx = rusqlite::Transaction::new_unchecked(&self.db, rusqlite::TransactionBehavior::Immediate)?;
        let (now, end) = self.check_deadline(stop)?;
        let mut hourly = price;
        let mut cents = None;
        if let Some((cap, rate, used)) = self.limits()? {
            ensure!(
                (1..=100_000_000).contains(&rate) && cap >= 0 && used >= 0,
                "invalid budget configuration"
            );
            let charged = price.unwrap_or(rate);
            ensure!(
                charged <= rate,
                "hourly price of {charged} cents exceeds the ledger budget's hourly rate of {rate} cents"
            );
            let amount = ((end - now) * charged + 3599) / 3600;
            ensure!(
                amount <= cap - used,
                "MCP compute reservation of {amount} cents exceeds the remaining ledger budget"
            );
            tx.execute("UPDATE agent_budget SET reserved=reserved+?1 WHERE id=1", [amount])?;
            hourly = Some(charged);
            cents = Some(amount);
        }
        self.record(
            actor,
            Some(name),
            "compute-reservation",
            "ok",
            json!({"stop_at":stop,"reserved_cents":cents,"hourly_cents":hourly}),
        )?;
        tx.commit()?;
        Ok(Lease { end, hourly })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn deadline(ledger: &Ledger) -> String {
        ledger
            .db
            .query_row("SELECT strftime('%Y-%m-%dT%H:%M:%SZ','now','+1 hour')", [], |r| {
                r.get(0)
            })
            .unwrap()
    }
    #[test]
    fn deadline_is_required_and_checked() {
        let l = Ledger::in_memory().unwrap();
        for stop in [
            None,
            Some("tomorrow"),
            Some("2000-01-01T00:00:00Z"),
            Some("2999-01-01T00:00:00Z"),
        ] {
            assert!(l.reserve("mcp", "test", stop).is_err());
        }
        let stop = deadline(&l);
        l.set_budget(100, 100).unwrap();
        let lease = l.reserve("mcp", "test", Some(&stop)).unwrap();
        let mut instance = crate::provider::Instance::default();
        assert!(lease.check(&l, &instance).is_err());
        instance.stop_at = Some(Some(stop));
        assert!(lease.check(&l, &instance).is_err());
        instance.cost_per_hr = Some(1.01);
        assert!(lease.check(&l, &instance).is_err());
        instance.cost_per_hr = Some(1.00);
        lease.check(&l, &instance).unwrap();
    }
    /// A run with a known price reserves that price for every second up
    /// to its stop time, and the machine may cost no more than it.
    #[test]
    fn a_priced_reservation_holds_the_price_for_the_time_and_no_more() {
        let l = Ledger::in_memory().unwrap();
        let stop = deadline(&l);
        l.set_budget(100, 50).unwrap();
        let error = l.reserve_priced("mcp", "batch", &stop, 0.51).unwrap_err().to_string();
        assert!(error.contains("hourly rate"), "{error}");
        assert_eq!(l.budget().unwrap()["reserved_cents"], 0);
        // 31 cents an hour for the hour: 31 cents, not the rate's 50. A
        // fraction of a cent is charged as a whole one.
        let lease = l.reserve_priced("mcp", "batch", &stop, 0.31).unwrap();
        assert_eq!(l.budget().unwrap()["reserved_cents"], 31);
        l.reserve_priced("mcp", "batch", &stop, 0.305).unwrap();
        assert_eq!(l.budget().unwrap()["reserved_cents"], 62);
        // 38 cents are left: a 39 cent run does not fit.
        assert!(l.reserve_priced("mcp", "batch", &stop, 0.39).is_err());
        assert_eq!(l.budget().unwrap()["reserved_cents"], 62);
        let mut instance = crate::provider::Instance {
            stop_at: Some(Some(stop)),
            cost_per_hr: Some(0.32),
            ..Default::default()
        };
        assert!(lease.check(&l, &instance).is_err(), "dearer than reserved");
        instance.cost_per_hr = Some(0.31);
        lease.check(&l, &instance).unwrap();
    }
    #[test]
    fn reservations_survive_restart_and_compete_for_one_allowance() {
        let path = std::env::temp_dir().join(format!(
            "modelpnt-reserve-{}-{}.sqlite3",
            std::process::id(),
            crate::ledger::now()
        ));
        let l = Ledger::open(&path).unwrap();
        l.set_budget(100, 100).unwrap();
        let stop = deadline(&l);
        let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles = [1, 2].map(|_| {
            let other = Ledger::open_existing(&path).unwrap();
            let gate = gate.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                gate.wait();
                other.reserve("mcp", "agent", Some(&stop)).is_ok()
            })
        });
        assert_eq!(handles.map(|h| h.join().unwrap()).iter().filter(|v| **v).count(), 1);
        drop(l);
        let l = Ledger::open_existing(&path).unwrap();
        l.set_budget(100, 100).unwrap();
        assert_eq!(l.budget().unwrap()["reserved_cents"], 100);
        assert!(l.reserve("mcp", "agent", Some(&stop)).is_err());
        drop(l);
        std::fs::remove_file(path).unwrap();
    }
}
