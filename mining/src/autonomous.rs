//! The autonomous-covenant keeper (draft KIP "Autonomous Covenants").
//!
//! The keeper learns about autonomous coins from the transactions of new blocks (registration records and executions, see
//! [`kaspa_txscript::autonomous::discover`]) and, once a coin is due, builds its canonical execution. The mining manager then
//! inserts the execution into the mempool, from where it is relayed and mined like any transaction. Because every keeper builds
//! the same bytes, executions submitted by many nodes are one and the same transaction.
//!
//! Registry entries are hints, never trusted: before building, the keeper reads the coin from the virtual UTXO set, and the
//! execution is validated in full by the mempool. A coin that is gone, or whose execution is refused, is forgotten.

use kaspa_consensus_core::{
    api::ConsensusApi,
    tx::{MutableTransaction, Transaction, TransactionInput, TransactionOutpoint},
};
use kaspa_core::{debug, warn};
use kaspa_txscript::autonomous::{AutonomousCovenant, Discovered, discover};
use parking_lot::Mutex;
use std::collections::{BTreeSet, HashMap};

/// Queue key: (check score, outpoint) with the outpoint split into ordered parts.
type QueueKey = (u64, kaspa_hashes::Hash, u32);

fn key(at: u64, op: &TransactionOutpoint) -> QueueKey {
    (at, op.transaction_id, op.index)
}

/// How long (in DAA score) to wait before rebuilding an execution that was submitted but not yet accepted.
pub const RESUBMIT_AFTER: u64 = 20;
/// Most coins examined per new block.
pub const MAX_CHECKS_PER_BLOCK: usize = 64;
/// Most coins kept in the registry.
pub const MAX_ENTRIES: usize = 100_000;

#[derive(Clone, Debug)]
pub struct KeeperEntry {
    pub outpoint: TransactionOutpoint,
    pub covenant: AutonomousCovenant,
    pub data: Vec<u8>,
    /// Virtual DAA score from which the keeper looks at this coin again.
    pub check_at: u64,
    /// The first DAA score at which the coin's execution is valid, once known from its UTXO entry.
    pub due: Option<u64>,
    /// Executions submitted so far.
    pub submissions: u32,
}

#[derive(Default)]
struct Registry {
    entries: HashMap<TransactionOutpoint, KeeperEntry>,
    queue: BTreeSet<QueueKey>,
}

impl Registry {
    fn schedule(&mut self, outpoint: TransactionOutpoint, check_at: u64) {
        if let Some(e) = self.entries.get_mut(&outpoint) {
            self.queue.remove(&key(e.check_at, &outpoint));
            e.check_at = check_at;
            self.queue.insert(key(check_at, &outpoint));
        }
    }

    fn remove(&mut self, outpoint: &TransactionOutpoint) -> Option<KeeperEntry> {
        let e = self.entries.remove(outpoint)?;
        self.queue.remove(&key(e.check_at, outpoint));
        Some(e)
    }
}

/// An execution ready to submit, with the coin it spends.
pub struct DueExecution {
    pub outpoint: TransactionOutpoint,
    pub transaction: Transaction,
}

#[derive(Default)]
pub struct AutonomousKeeper {
    registry: Mutex<Registry>,
}

impl AutonomousKeeper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a coin (or refreshes its data). Returns false when the registry is full.
    pub fn register(&self, found: Discovered, check_at: u64) -> bool {
        let mut r = self.registry.lock();
        if let Some(e) = r.entries.get_mut(&found.outpoint) {
            e.covenant = found.covenant;
            e.data = found.data;
            return true;
        }
        if r.entries.len() >= MAX_ENTRIES {
            return false;
        }
        let outpoint = found.outpoint;
        r.entries.insert(
            outpoint,
            KeeperEntry { outpoint, covenant: found.covenant, data: found.data, check_at, due: None, submissions: 0 },
        );
        r.queue.insert(key(check_at, &outpoint));
        true
    }

    /// Registers every autonomous coin created by the transactions of a new block.
    pub fn observe_block(&self, block_daa_score: u64, transactions: &[Transaction]) {
        for tx in transactions.iter().skip(1) {
            for found in discover(tx) {
                debug!("[autonomous] found coin {} ({:?})", found.outpoint, found.covenant.template.id());
                if !self.register(found, block_daa_score) {
                    warn!("[autonomous] registry full ({MAX_ENTRIES}), ignoring new coins");
                    return;
                }
            }
        }
    }

    /// Forgets a coin (spent, or its execution was refused).
    pub fn forget(&self, outpoint: &TransactionOutpoint) {
        self.registry.lock().remove(outpoint);
    }

    pub fn len(&self) -> usize {
        self.registry.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn entries(&self) -> Vec<KeeperEntry> {
        let r = self.registry.lock();
        let mut v: Vec<_> = r.entries.values().cloned().collect();
        v.sort_by_key(|e| key(e.check_at, &e.outpoint));
        v
    }

    /// Looks at the coins whose check time has come and returns the executions that are due now.
    ///
    /// For each coin: read it from the virtual UTXO set (gone means spent: forget it); if its due score has passed, build the
    /// execution and look again after [`RESUBMIT_AFTER`]; otherwise look again at its due score.
    pub fn due_executions(&self, consensus: &dyn ConsensusApi) -> Vec<DueExecution> {
        let virtual_daa = consensus.get_virtual_daa_score();
        let candidates: Vec<KeeperEntry> = {
            let r = self.registry.lock();
            r.queue
                .iter()
                .take_while(|(at, _, _)| *at <= virtual_daa)
                .take(MAX_CHECKS_PER_BLOCK)
                .filter_map(|(_, id, index)| r.entries.get(&TransactionOutpoint::new(*id, *index)).cloned())
                .collect()
        };
        let mut out = vec![];
        for e in candidates {
            let mut probe = MutableTransaction::from_tx(Transaction::new(
                kaspa_consensus_core::constants::TX_VERSION_TOCCATA,
                vec![TransactionInput::new_with_compute_budget(e.outpoint, vec![], 0, 0)],
                vec![],
                0,
                Default::default(),
                0,
                vec![],
            ));
            if consensus.populate_mempool_transaction(&mut probe).is_err() {
                debug!("[autonomous] coin {} is spent, forgetting it", e.outpoint);
                self.forget(&e.outpoint);
                continue;
            }
            let entry = probe.entries[0].clone().expect("populated");
            let due = e.covenant.due_daa_score(entry.block_daa_score);
            if virtual_daa < due {
                let mut r = self.registry.lock();
                if let Some(x) = r.entries.get_mut(&e.outpoint) {
                    x.due = Some(due);
                }
                r.schedule(e.outpoint, due);
                continue;
            }
            match e.covenant.build_execution(e.outpoint, &entry, &e.data) {
                Ok(transaction) => {
                    let mut r = self.registry.lock();
                    if let Some(x) = r.entries.get_mut(&e.outpoint) {
                        x.due = Some(due);
                        x.submissions = x.submissions.saturating_add(1);
                    }
                    r.schedule(e.outpoint, virtual_daa.saturating_add(RESUBMIT_AFTER));
                    out.push(DueExecution { outpoint: e.outpoint, transaction });
                }
                Err(err) => {
                    warn!("[autonomous] cannot build the execution of {}: {err}; forgetting it", e.outpoint);
                    self.forget(&e.outpoint);
                }
            }
        }
        out
    }
}
