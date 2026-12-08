//! Autonomous covenants (draft KIP "Autonomous Covenants: Node-Executed Keyless Covenant Transitions").
//!
//! An autonomous coin is a P2SH covenant built from one of a small, closed set of templates. Its automatic branch needs no
//! signature, and every field of the transaction that spends it along that branch (its *execution*) is fixed by the coin itself,
//! so every node builds byte-identical executions with the same transaction id. Nodes running the keeper submit due executions;
//! the coin's `tip` is the execution's fee.
//!
//! Redeem script layout:
//! ```text
//! <"KAC" || template_id || template_version || params>  OpDrop
//! OpIf
//!     <manual branch: arbitrary owner script, may be empty (then the manual path is unspendable)>
//! OpElse
//!     <template body>
//! OpEndIf
//! ```
//! The automatic branch is selected by the signature script `OpFalse <redeem_script>`.

use crate::{
    EngineCtx, EngineFlags, TxScriptEngine,
    caches::Cache,
    opcodes::codes::*,
    parse_script, pay_to_script_hash_script,
    script_builder::{ScriptBuilder, ScriptBuilderError},
};
use blake2b_simd::Params;
use kaspa_consensus_core::{
    constants::{LOCK_TIME_THRESHOLD, MAX_SOMPI, SEQUENCE_LOCK_TIME_MASK, TX_VERSION_TOCCATA},
    hashing::sighash::SigHashReusedValuesUnsync,
    mass::{ComputeBudget, ScriptUnits},
    subnets::SUBNETWORK_ID_NATIVE,
    tx::{PopulatedTransaction, ScriptPublicKey, Transaction, TransactionInput, TransactionOutpoint, TransactionOutput, UtxoEntry},
};
use thiserror::Error;

/// Prefix of the marker push that opens every autonomous redeem script.
pub const MARKER: &[u8; 3] = b"KAC";
/// Prefix of a registration record carried in the payload of the transaction creating an autonomous coin.
pub const REGISTRATION_TAG: &[u8; 4] = b"KAC1";
/// The template version defined by this module.
pub const TEMPLATE_VERSION: u8 = 1;
/// Below this remainder (in sompi, beyond what the next step needs) a renew or stream coin ends instead of continuing.
pub const DUST_MIN: u64 = 10_000_000;

pub const TEMPLATE_RENEW: u8 = 0x01;
pub const TEMPLATE_STREAM: u8 = 0x02;
pub const TEMPLATE_RELEASE: u8 = 0x03;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum AutonomousError {
    #[error("script builder: {0}")]
    Builder(String),
    #[error("not an autonomous redeem script")]
    NotAutonomous,
    #[error("malformed template parameters")]
    BadParams,
    #[error("manual branch has unbalanced conditionals or does not parse")]
    BadManualBranch,
    #[error("coin value {0} is too small for one execution")]
    ValueTooSmall(u64),
    #[error("data does not match the coin's data hash")]
    DataMismatch,
    #[error("the execution failed the coin's own script: {0}")]
    ScriptFailed(String),
    #[error("compute budget out of range")]
    BudgetOutOfRange,
}

impl From<ScriptBuilderError> for AutonomousError {
    fn from(e: ScriptBuilderError) -> Self {
        AutonomousError::Builder(e.to_string())
    }
}

pub type AutonomousResult<T> = Result<T, AutonomousError>;

/// The closed set of templates (version 1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Template {
    /// Every `period` DAA score units, re-post the payload whose blake2b-256 is `data_hash` and keep the coin alive minus `tip`.
    /// When the coin can no longer pay two more tips plus `DUST_MIN`, the last execution pays the remainder to `end_spk`.
    Renew { period: u64, tip: u64, data_hash: [u8; 32], end_spk: ScriptPublicKey },
    /// Every `period` DAA score units, pay `amount` to `recipient_spk`; the rest minus `tip` continues. The last execution pays
    /// everything minus `tip` to the recipient.
    Stream { period: u64, amount: u64, tip: u64, recipient_spk: ScriptPublicKey },
    /// Once, after DAA score `deadline`, pay the whole coin minus `tip` to `dest_spk`.
    Release { deadline: u64, tip: u64, dest_spk: ScriptPublicKey },
}

impl Template {
    pub fn id(&self) -> u8 {
        match self {
            Template::Renew { .. } => TEMPLATE_RENEW,
            Template::Stream { .. } => TEMPLATE_STREAM,
            Template::Release { .. } => TEMPLATE_RELEASE,
        }
    }

    pub fn tip(&self) -> u64 {
        match self {
            Template::Renew { tip, .. } | Template::Stream { tip, .. } | Template::Release { tip, .. } => *tip,
        }
    }

    /// Parameter ranges every template must satisfy (checked on every decode and before building a script):
    /// sompi amounts at most `MAX_SOMPI`, so the template's sums (at most `2*amount + tip + DUST_MIN`) cannot overflow;
    /// a period from 1 to `SEQUENCE_LOCK_TIME_MASK`, the largest relative lock an input's sequence can carry;
    /// a deadline below `LOCK_TIME_THRESHOLD`, so the lock time stays a DAA score, never a time.
    /// Parameters come from untrusted transactions, so a violation is an error, never a panic.
    pub fn check(&self) -> AutonomousResult<()> {
        let ok = match self {
            Template::Renew { period, tip, .. } => (1..=SEQUENCE_LOCK_TIME_MASK).contains(period) && *tip <= MAX_SOMPI,
            Template::Stream { period, amount, tip, .. } => {
                (1..=SEQUENCE_LOCK_TIME_MASK).contains(period) && *amount <= MAX_SOMPI && *tip <= MAX_SOMPI
            }
            Template::Release { deadline, tip, .. } => *deadline < LOCK_TIME_THRESHOLD && *tip <= MAX_SOMPI,
        };
        if ok { Ok(()) } else { Err(AutonomousError::BadParams) }
    }
}

/// An autonomous covenant: a template plus an optional owner-controlled manual branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutonomousCovenant {
    pub template: Template,
    pub manual_branch: Vec<u8>,
}

/// A coin found in a transaction: a registration record or the successor created by an execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Discovered {
    pub outpoint: TransactionOutpoint,
    pub covenant: AutonomousCovenant,
    /// The `Renew` payload to re-post (empty for other templates).
    pub data: Vec<u8>,
}

/// Script public key serialisation used by the introspection opcodes (version big-endian, then the script).
pub fn spk_bytes(spk: &ScriptPublicKey) -> Vec<u8> {
    spk.version.to_be_bytes().into_iter().chain(spk.script().iter().copied()).collect()
}

/// blake2b-256, as computed by `OpBlake2b`.
pub fn data_hash(data: &[u8]) -> [u8; 32] {
    let h = Params::new().hash_length(32).to_state().update(data).finalize();
    h.as_bytes().try_into().expect("32 bytes")
}

// ---- parameter encoding (inside the marker push) ------------------------------------------------------------------

fn put_spk(out: &mut Vec<u8>, spk: &ScriptPublicKey) {
    out.extend_from_slice(&spk.version.to_le_bytes());
    out.extend_from_slice(&(spk.script().len() as u16).to_le_bytes());
    out.extend_from_slice(spk.script());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> AutonomousResult<&'a [u8]> {
        if self.0.len() < n {
            return Err(AutonomousError::BadParams);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u64(&mut self) -> AutonomousResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn u16(&mut self) -> AutonomousResult<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2 bytes")))
    }
    fn spk(&mut self) -> AutonomousResult<ScriptPublicKey> {
        let version = self.u16()?;
        let len = self.u16()? as usize;
        Ok(ScriptPublicKey::from_vec(version, self.take(len)?.to_vec()))
    }
}

impl AutonomousCovenant {
    pub fn new(template: Template) -> Self {
        Self { template, manual_branch: vec![] }
    }

    pub fn with_manual_branch(template: Template, manual_branch: Vec<u8>) -> AutonomousResult<Self> {
        check_manual_branch(&manual_branch)?;
        Ok(Self { template, manual_branch })
    }

    fn marker_data(&self) -> Vec<u8> {
        let mut out = MARKER.to_vec();
        out.push(self.template.id());
        out.push(TEMPLATE_VERSION);
        match &self.template {
            Template::Renew { period, tip, data_hash, end_spk } => {
                out.extend_from_slice(&period.to_le_bytes());
                out.extend_from_slice(&tip.to_le_bytes());
                out.extend_from_slice(data_hash);
                put_spk(&mut out, end_spk);
            }
            Template::Stream { period, amount, tip, recipient_spk } => {
                out.extend_from_slice(&period.to_le_bytes());
                out.extend_from_slice(&amount.to_le_bytes());
                out.extend_from_slice(&tip.to_le_bytes());
                put_spk(&mut out, recipient_spk);
            }
            Template::Release { deadline, tip, dest_spk } => {
                out.extend_from_slice(&deadline.to_le_bytes());
                out.extend_from_slice(&tip.to_le_bytes());
                put_spk(&mut out, dest_spk);
            }
        }
        out
    }

    fn decode_marker(data: &[u8]) -> AutonomousResult<Template> {
        if data.len() < 5 || &data[..3] != MARKER {
            return Err(AutonomousError::NotAutonomous);
        }
        if data[4] != TEMPLATE_VERSION {
            return Err(AutonomousError::NotAutonomous);
        }
        let mut r = Reader(&data[5..]);
        let t = match data[3] {
            TEMPLATE_RENEW => {
                let period = r.u64()?;
                let tip = r.u64()?;
                let data_hash: [u8; 32] = r.take(32)?.try_into().expect("32 bytes");
                Template::Renew { period, tip, data_hash, end_spk: r.spk()? }
            }
            TEMPLATE_STREAM => {
                let period = r.u64()?;
                let amount = r.u64()?;
                let tip = r.u64()?;
                Template::Stream { period, amount, tip, recipient_spk: r.spk()? }
            }
            TEMPLATE_RELEASE => {
                let deadline = r.u64()?;
                let tip = r.u64()?;
                Template::Release { deadline, tip, dest_spk: r.spk()? }
            }
            _ => return Err(AutonomousError::NotAutonomous),
        };
        if !r.0.is_empty() {
            return Err(AutonomousError::BadParams);
        }
        t.check()?;
        Ok(t)
    }

    fn prefix(&self) -> AutonomousResult<Vec<u8>> {
        Ok(ScriptBuilder::new().add_data(&self.marker_data())?.add_op(OpDrop)?.add_op(OpIf)?.drain())
    }

    fn suffix(&self) -> AutonomousResult<Vec<u8>> {
        let mut b = ScriptBuilder::new();
        b.add_op(OpElse)?;
        self.add_body(&mut b)?;
        b.add_op(OpEndIf)?;
        Ok(b.drain())
    }

    /// Amounts and scores are pushed as script numbers; all template parameters must fit in i64.
    fn num(v: u64) -> AutonomousResult<i64> {
        i64::try_from(v).map_err(|_| AutonomousError::BadParams)
    }

    fn sum(parts: &[u64]) -> AutonomousResult<u64> {
        parts.iter().try_fold(0u64, |a, b| a.checked_add(*b)).ok_or(AutonomousError::BadParams)
    }

    fn add_body(&self, b: &mut ScriptBuilder) -> AutonomousResult<()> {
        // One input only: the coin itself.
        b.add_op(OpTxInputCount)?.add_i64(1)?.add_op(OpNumEqualVerify)?;
        match &self.template {
            Template::Renew { period, tip, data_hash, end_spk } => {
                // relative lock: the input's sequence is at least `period`, so consensus admits the execution only once the coin
                // is `period` DAA score old (the execution's fields do not depend on the coin's DAA score)
                b.add_sequence(*period)?.add_op(OpCheckSequenceVerify)?;
                // blake2b(payload) == data_hash
                b.add_i64(0)?.add_op(OpTxPayloadLen)?.add_op(OpTxPayloadSubstr)?.add_op(OpBlake2b)?;
                b.add_data(data_hash)?.add_op(OpEqualVerify)?;
                // single output worth v - tip
                b.add_op(OpTxOutputCount)?.add_i64(1)?.add_op(OpNumEqualVerify)?;
                b.add_i64(0)?.add_op(OpTxInputAmount)?.add_i64(Self::num(*tip)?)?.add_op(OpSub)?;
                b.add_op(OpDup)?.add_i64(Self::num(Self::sum(&[*tip, DUST_MIN])?)?)?.add_op(OpGreaterThanOrEqual)?;
                b.add_op(OpIf)?;
                // continue: same script
                b.add_i64(0)?.add_op(OpTxOutputSpk)?.add_i64(0)?.add_op(OpTxInputSpk)?.add_op(OpEqualVerify)?;
                b.add_op(OpElse)?;
                // end: pay the remainder to end_spk
                b.add_i64(0)?.add_op(OpTxOutputSpk)?.add_data(&spk_bytes(end_spk))?.add_op(OpEqualVerify)?;
                b.add_op(OpEndIf)?;
                b.add_i64(0)?.add_op(OpTxOutputAmount)?.add_op(OpNumEqual)?;
            }
            Template::Stream { period, amount, tip, recipient_spk } => {
                b.add_sequence(*period)?.add_op(OpCheckSequenceVerify)?;
                b.add_op(OpTxPayloadLen)?.add_i64(0)?.add_op(OpNumEqualVerify)?;
                // output 0 always pays the recipient
                b.add_i64(0)?.add_op(OpTxOutputSpk)?.add_data(&spk_bytes(recipient_spk))?.add_op(OpEqualVerify)?;
                // rest = v - amount - tip
                b.add_i64(0)?.add_op(OpTxInputAmount)?.add_i64(Self::num(Self::sum(&[*amount, *tip])?)?)?.add_op(OpSub)?;
                b.add_op(OpDup)?.add_i64(Self::num(Self::sum(&[*amount, DUST_MIN])?)?)?.add_op(OpGreaterThanOrEqual)?;
                b.add_op(OpIf)?;
                // continue: [amount to recipient, rest to the same script]
                b.add_op(OpTxOutputCount)?.add_i64(2)?.add_op(OpNumEqualVerify)?;
                b.add_i64(0)?.add_op(OpTxOutputAmount)?.add_i64(Self::num(*amount)?)?.add_op(OpNumEqualVerify)?;
                b.add_i64(1)?.add_op(OpTxOutputSpk)?.add_i64(0)?.add_op(OpTxInputSpk)?.add_op(OpEqualVerify)?;
                b.add_i64(1)?.add_op(OpTxOutputAmount)?.add_op(OpNumEqual)?;
                b.add_op(OpElse)?;
                // end: everything minus tip to the recipient
                b.add_op(OpTxOutputCount)?.add_i64(1)?.add_op(OpNumEqualVerify)?;
                b.add_i64(Self::num(*amount)?)?.add_op(OpAdd)?;
                b.add_i64(0)?.add_op(OpTxOutputAmount)?.add_op(OpNumEqual)?;
                b.add_op(OpEndIf)?;
            }
            Template::Release { deadline, tip, dest_spk } => {
                // absolute lock: the deadline is a DAA score, not an age
                b.add_i64(Self::num(*deadline)?)?.add_op(OpCheckLockTimeVerify)?;
                b.add_op(OpTxPayloadLen)?.add_i64(0)?.add_op(OpNumEqualVerify)?;
                b.add_op(OpTxOutputCount)?.add_i64(1)?.add_op(OpNumEqualVerify)?;
                b.add_i64(0)?.add_op(OpTxOutputSpk)?.add_data(&spk_bytes(dest_spk))?.add_op(OpEqualVerify)?;
                b.add_i64(0)?.add_op(OpTxInputAmount)?.add_i64(Self::num(*tip)?)?.add_op(OpSub)?;
                b.add_i64(0)?.add_op(OpTxOutputAmount)?.add_op(OpNumEqual)?;
            }
        }
        Ok(())
    }

    pub fn redeem_script(&self) -> AutonomousResult<Vec<u8>> {
        self.template.check()?;
        let mut s = self.prefix()?;
        s.extend_from_slice(&self.manual_branch);
        s.extend_from_slice(&self.suffix()?);
        Ok(s)
    }

    pub fn script_public_key(&self) -> AutonomousResult<ScriptPublicKey> {
        Ok(pay_to_script_hash_script(&self.redeem_script()?))
    }

    /// Recognises an autonomous redeem script: the marker must decode, and the script must be exactly
    /// prefix || manual_branch || suffix for that template, with a well-formed manual branch.
    pub fn from_redeem_script(script: &[u8]) -> AutonomousResult<Self> {
        let first = parse_script::<PopulatedTransaction, SigHashReusedValuesUnsync>(script)
            .next()
            .ok_or(AutonomousError::NotAutonomous)?
            .map_err(|_| AutonomousError::NotAutonomous)?;
        if !first.is_push_opcode() {
            return Err(AutonomousError::NotAutonomous);
        }
        let template = Self::decode_marker(first.get_data())?;
        let probe = AutonomousCovenant { template, manual_branch: vec![] };
        let (prefix, suffix) = (probe.prefix()?, probe.suffix()?);
        if script.len() < prefix.len() + suffix.len() || !script.starts_with(&prefix) || !script.ends_with(&suffix) {
            return Err(AutonomousError::NotAutonomous);
        }
        let manual = script[prefix.len()..script.len() - suffix.len()].to_vec();
        AutonomousCovenant::with_manual_branch(probe.template, manual)
    }

    /// The first DAA score at which consensus (and the mempool, at the virtual DAA score) admits the execution.
    /// `Renew` and `Stream` carry a relative lock of `period`: valid once the DAA score reaches the coin's DAA score + `period`.
    /// `Release` carries the lock time `deadline`: valid once the DAA score is above it.
    pub fn due_daa_score(&self, coin_daa_score: u64) -> u64 {
        match &self.template {
            Template::Renew { period, .. } | Template::Stream { period, .. } => coin_daa_score.saturating_add(*period),
            Template::Release { deadline, .. } => deadline.saturating_add(1),
        }
    }

    /// The execution's input sequence and lock time. `Renew` and `Stream`: sequence `period` (a relative lock), lock time 0.
    /// `Release`: sequence 0, lock time `deadline`. Neither depends on the coin's DAA score, so the execution's id is fixed from
    /// the moment the coin exists.
    pub fn locks(&self) -> (u64, u64) {
        match &self.template {
            Template::Renew { period, .. } | Template::Stream { period, .. } => (*period, 0),
            Template::Release { deadline, .. } => (0, *deadline),
        }
    }

    /// Index of the successor output created by an execution of a coin worth `value`, if the coin continues.
    pub fn successor_index(&self, value: u64) -> Option<u32> {
        match &self.template {
            Template::Renew { tip, .. } => (value >= tip.saturating_mul(2).saturating_add(DUST_MIN)).then_some(0),
            Template::Stream { amount, tip, .. } => {
                (value >= amount.saturating_mul(2).saturating_add(*tip).saturating_add(DUST_MIN)).then_some(1)
            }
            Template::Release { .. } => None,
        }
    }

    fn outputs(&self, value: u64, own_spk: &ScriptPublicKey) -> AutonomousResult<Vec<TransactionOutput>> {
        let small = || AutonomousError::ValueTooSmall(value);
        Ok(match &self.template {
            Template::Renew { tip, end_spk, .. } => {
                let rest = value.checked_sub(*tip).filter(|r| *r > 0).ok_or_else(small)?;
                let spk = if self.successor_index(value).is_some() { own_spk.clone() } else { end_spk.clone() };
                vec![TransactionOutput::new(rest, spk)]
            }
            Template::Stream { amount, tip, recipient_spk, .. } => {
                if self.successor_index(value).is_some() {
                    vec![
                        TransactionOutput::new(*amount, recipient_spk.clone()),
                        TransactionOutput::new(value - amount - tip, own_spk.clone()),
                    ]
                } else {
                    let rest = value.checked_sub(*tip).filter(|r| *r > 0).ok_or_else(small)?;
                    vec![TransactionOutput::new(rest, recipient_spk.clone())]
                }
            }
            Template::Release { tip, dest_spk, .. } => {
                let rest = value.checked_sub(*tip).filter(|r| *r > 0).ok_or_else(small)?;
                vec![TransactionOutput::new(rest, dest_spk.clone())]
            }
        })
    }

    fn signature_script(&self) -> AutonomousResult<Vec<u8>> {
        Ok(ScriptBuilder::new().add_i64(0)?.add_data(&self.redeem_script()?)?.drain())
    }

    /// Builds the canonical execution of the coin `outpoint`/`entry`. `data` is the `Renew` payload (ignored otherwise).
    ///
    /// Every field is fixed by the coin: the Toccata version, one input with the template's sequence (see [`Self::locks`]) and the
    /// smallest compute budget covering the script, the template's outputs, the template's lock time, native subnetwork, no gas,
    /// and the payload. The coin's DAA score is not used: it decides only when the execution becomes valid. The execution is checked against
    /// the coin's own script before it is returned.
    pub fn build_execution(&self, outpoint: TransactionOutpoint, entry: &UtxoEntry, data: &[u8]) -> AutonomousResult<Transaction> {
        let payload = match &self.template {
            Template::Renew { data_hash: h, .. } => {
                if data_hash(data) != *h {
                    return Err(AutonomousError::DataMismatch);
                }
                data.to_vec()
            }
            _ => vec![],
        };
        let outputs = self.outputs(entry.amount, &entry.script_public_key)?;
        let (sequence, lock_time) = self.locks();
        let sig = self.signature_script()?;
        let make = |budget: u16| {
            Transaction::new(
                TX_VERSION_TOCCATA,
                vec![TransactionInput::new_with_compute_budget(outpoint, sig.clone(), sequence, budget)],
                outputs.clone(),
                lock_time,
                SUBNETWORK_ID_NATIVE,
                0,
                payload.clone(),
            )
        };
        // Script units do not depend on the committed budget: measure once with no limit, then commit the covering budget.
        let used = run_script(&make(0), entry, None)?;
        let budget = ComputeBudget::checked_covering_script_units(used).ok_or(AutonomousError::BudgetOutOfRange)?;
        let tx = make(budget.value());
        run_script(&tx, entry, Some(budget))?;
        Ok(tx)
    }

    /// The payload of a transaction that creates this coin at output `output_index` and registers it with keeper nodes.
    pub fn registration_payload(&self, output_index: u32, data: &[u8]) -> AutonomousResult<Vec<u8>> {
        let redeem = self.redeem_script()?;
        let mut out = REGISTRATION_TAG.to_vec();
        out.extend_from_slice(&output_index.to_le_bytes());
        out.extend_from_slice(&(redeem.len() as u32).to_le_bytes());
        out.extend_from_slice(&redeem);
        out.extend_from_slice(data);
        Ok(out)
    }
}

/// Runs the coin's script on `tx` (single input); returns the script units used.
fn run_script(tx: &Transaction, entry: &UtxoEntry, budget: Option<ComputeBudget>) -> AutonomousResult<ScriptUnits> {
    let cache = Cache::new(16);
    let reused = SigHashReusedValuesUnsync::new();
    let populated = PopulatedTransaction::new(tx, vec![entry.clone()]);
    let limit = match budget {
        Some(b) => kaspa_consensus_core::tx::ComputeCommit::from(b).allowed_script_units(),
        None => ScriptUnits(u64::MAX),
    };
    let mut vm = TxScriptEngine::from_transaction_input_with_script_units_limit(
        &populated,
        &tx.inputs[0],
        0,
        entry,
        EngineCtx::new(&cache).with_reused(&reused),
        EngineFlags::default(),
        limit,
    );
    vm.execute().map_err(|e| AutonomousError::ScriptFailed(e.to_string()))?;
    Ok(vm.used_script_units())
}

/// A manual branch must parse and keep its conditionals balanced, with no top-level `OpElse` (which would swap the branches).
fn check_manual_branch(script: &[u8]) -> AutonomousResult<()> {
    let mut depth: i64 = 0;
    for op in parse_script::<PopulatedTransaction, SigHashReusedValuesUnsync>(script) {
        let op = op.map_err(|_| AutonomousError::BadManualBranch)?;
        let v = op.value();
        if v == OpIf || v == OpNotIf {
            depth += 1;
        } else if v == OpEndIf {
            depth -= 1;
            if depth < 0 {
                return Err(AutonomousError::BadManualBranch);
            }
        } else if (v == OpElse && depth == 0) || v == OpVerIf || v == OpVerNotIf {
            return Err(AutonomousError::BadManualBranch);
        }
    }
    if depth != 0 {
        return Err(AutonomousError::BadManualBranch);
    }
    Ok(())
}

/// Parses a registration record (see [`AutonomousCovenant::registration_payload`]).
pub fn parse_registration(payload: &[u8]) -> Option<(u32, AutonomousCovenant, Vec<u8>)> {
    let rest = payload.strip_prefix(REGISTRATION_TAG.as_slice())?;
    let mut r = Reader(rest);
    let index = u32::from_le_bytes(r.take(4).ok()?.try_into().ok()?);
    let len = u32::from_le_bytes(r.take(4).ok()?.try_into().ok()?) as usize;
    let redeem = r.take(len).ok()?;
    let covenant = AutonomousCovenant::from_redeem_script(redeem).ok()?;
    Some((index, covenant, r.0.to_vec()))
}

/// Returns the redeem script of a signature script of the form `OpFalse <redeem>` (the automatic branch), if any.
fn automatic_branch_redeem(signature_script: &[u8]) -> Option<Vec<u8>> {
    let ops: Vec<_> =
        parse_script::<PopulatedTransaction, SigHashReusedValuesUnsync>(signature_script).collect::<Result<_, _>>().ok()?;
    if ops.len() != 2 || ops[0].value() != OpFalse || !ops[1].is_push_opcode() {
        return None;
    }
    Some(ops[1].get_data().to_vec())
}

/// Finds the autonomous coins a transaction creates: those named by a registration record in its payload, and the successor of
/// an execution. Each result is self-checked (its script public key matches the output, and `Renew` data matches its hash); the
/// coin may still be unspendable or already spent, which the keeper finds out when it validates the execution.
pub fn discover(tx: &Transaction) -> Vec<Discovered> {
    let mut found = vec![];
    let mut push = |index: u32, covenant: AutonomousCovenant, data: Vec<u8>| {
        let Some(output) = tx.outputs.get(index as usize) else { return };
        let Ok(spk) = covenant.script_public_key() else { return };
        if output.script_public_key != spk {
            return;
        }
        if let Template::Renew { data_hash: h, .. } = &covenant.template
            && data_hash(&data) != *h
        {
            return;
        }
        let data = if matches!(covenant.template, Template::Renew { .. }) { data } else { vec![] };
        found.push(Discovered { outpoint: TransactionOutpoint::new(tx.id(), index), covenant, data });
    };
    if let Some((index, covenant, data)) = parse_registration(&tx.payload) {
        push(index, covenant, data);
    }
    if tx.inputs.len() == 1
        && let Some(redeem) = automatic_branch_redeem(&tx.inputs[0].signature_script)
        && let Ok(covenant) = AutonomousCovenant::from_redeem_script(&redeem)
    {
        let index = match covenant.template {
            Template::Renew { .. } => Some(0),
            Template::Stream { .. } => Some(1),
            Template::Release { .. } => None,
        };
        if let Some(index) = index {
            push(index, covenant, tx.payload.clone());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaspa_consensus_core::{hashing::sighash::SigHashReusedValuesUnsync, tx::ComputeCommit};
    use kaspa_hashes::Hash;

    fn spk(tag: u8) -> ScriptPublicKey {
        // a P2PK-shaped script with a fake 32-byte key
        let mut s = vec![OpData32];
        s.extend_from_slice(&[tag; 32]);
        s.push(OpCheckSig);
        ScriptPublicKey::from_vec(0, s)
    }

    fn coin(cov: &AutonomousCovenant, amount: u64, daa: u64) -> (TransactionOutpoint, UtxoEntry) {
        (
            TransactionOutpoint::new(Hash::from_u64_word(7), 0),
            UtxoEntry::new(amount, cov.script_public_key().unwrap(), daa, false, None),
        )
    }

    /// Runs the full P2SH check of an arbitrary (possibly tampered) transaction against the coin.
    fn check(tx: &Transaction, entry: &UtxoEntry) -> Result<(), String> {
        let cache = Cache::new(16);
        let reused = SigHashReusedValuesUnsync::new();
        let populated = PopulatedTransaction::new(tx, vec![entry.clone()]);
        let mut vm = TxScriptEngine::from_transaction_input_with_script_units_limit(
            &populated,
            &tx.inputs[0],
            0,
            entry,
            EngineCtx::new(&cache).with_reused(&reused),
            EngineFlags::default(),
            ComputeCommit::from(ComputeBudget(u16::MAX)).allowed_script_units(),
        );
        vm.execute().map_err(|e| e.to_string())
    }

    fn tamper(tx: &Transaction, f: impl FnOnce(&mut Transaction)) -> Transaction {
        let mut t = tx.clone();
        f(&mut t);
        t.finalize();
        t
    }

    const KAS: u64 = 100_000_000;

    fn renew(data: &[u8]) -> AutonomousCovenant {
        AutonomousCovenant::new(Template::Renew { period: 600, tip: KAS / 100, data_hash: data_hash(data), end_spk: spk(9) })
    }

    #[test]
    fn renew_continues_and_rejects_tampering() {
        let data = b"world snapshot fingerprint".to_vec();
        let cov = renew(&data);
        let (op, entry) = coin(&cov, 5 * KAS, 1000);
        let tx = cov.build_execution(op, &entry, &data).unwrap();
        assert_eq!((tx.inputs[0].sequence, tx.lock_time), (600, 0));
        assert_eq!(cov.due_daa_score(entry.block_daa_score), 1600);
        assert_eq!(tx.outputs.len(), 1);
        assert_eq!(tx.outputs[0].value, 5 * KAS - KAS / 100);
        assert_eq!(tx.outputs[0].script_public_key, entry.script_public_key);
        check(&tx, &entry).unwrap();

        // the same coin always gives the same transaction, whatever DAA score it was accepted at (a reorg can move it)
        assert_eq!(cov.build_execution(op, &entry, &data).unwrap().id(), tx.id());
        let moved = UtxoEntry::new(entry.amount, entry.script_public_key.clone(), 1001, false, None);
        assert_eq!(cov.build_execution(op, &moved, &data).unwrap().id(), tx.id());

        // wrong data, a shorter relative lock, a disabled relative lock, a bigger fee, a redirected output, an extra output
        assert!(cov.build_execution(op, &entry, b"other").is_err());
        assert!(check(&tamper(&tx, |t| t.payload = b"other".to_vec()), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.inputs[0].sequence = 599), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.inputs[0].sequence = 600 | (1 << 63)), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.outputs[0].value -= 1), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.outputs[0].script_public_key = spk(1)), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.outputs.push(TransactionOutput::new(1, spk(1)))), &entry).is_err());
        // a longer relative lock is fine for the script (consensus decides when it is valid)
        check(&tamper(&tx, |t| t.inputs[0].sequence = 700), &entry).unwrap();
    }

    #[test]
    fn renew_ends_by_paying_the_end_script() {
        let data = b"x".to_vec();
        let cov = renew(&data);
        let tip = KAS / 100;
        // exactly at the threshold the coin continues; one sompi below it ends
        let (op, entry) = coin(&cov, 2 * tip + DUST_MIN, 50);
        let tx = cov.build_execution(op, &entry, &data).unwrap();
        assert_eq!(tx.outputs[0].script_public_key, entry.script_public_key);
        check(&tx, &entry).unwrap();
        let (op, entry) = coin(&cov, 2 * tip + DUST_MIN - 1, 50);
        let tx = cov.build_execution(op, &entry, &data).unwrap();
        assert_eq!(tx.outputs[0].script_public_key, spk(9));
        assert_eq!(tx.outputs[0].value, tip + DUST_MIN - 1);
        check(&tx, &entry).unwrap();
        // and it cannot continue once it is below
        assert!(check(&tamper(&tx, |t| t.outputs[0].script_public_key = entry.script_public_key.clone()), &entry).is_err());
    }

    #[test]
    fn stream_pays_each_period_then_the_rest() {
        let amount = KAS;
        let tip = KAS / 100;
        let cov = AutonomousCovenant::new(Template::Stream { period: 100, amount, tip, recipient_spk: spk(3) });
        let (op, entry) = coin(&cov, 10 * KAS, 0);
        let tx = cov.build_execution(op, &entry, &[]).unwrap();
        assert_eq!(tx.outputs.len(), 2);
        assert_eq!(tx.outputs[0].value, amount);
        assert_eq!(tx.outputs[1].value, 10 * KAS - amount - tip);
        check(&tx, &entry).unwrap();
        assert_eq!((tx.inputs[0].sequence, tx.lock_time), (100, 0));
        assert!(check(&tamper(&tx, |t| t.inputs[0].sequence = 99), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.outputs[0].value = 2 * amount), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.outputs.swap(0, 1)), &entry).is_err());
        assert!(check(&tamper(&tx, |t| t.payload = vec![1]), &entry).is_err());

        let (op, entry) = coin(&cov, 2 * amount + tip + DUST_MIN - 1, 0);
        let tx = cov.build_execution(op, &entry, &[]).unwrap();
        assert_eq!(tx.outputs.len(), 1);
        assert_eq!(tx.outputs[0].value, 2 * amount + DUST_MIN - 1);
        check(&tx, &entry).unwrap();
    }

    #[test]
    fn release_waits_for_its_deadline_and_keeps_the_manual_branch() {
        // manual branch: anyone revealing the preimage of `h` (a hash-lock claim, without a signature for the test)
        let secret = b"swap secret".to_vec();
        let h = data_hash(&secret);
        let manual = ScriptBuilder::new().add_op(OpBlake2b).unwrap().add_data(&h).unwrap().add_op(OpEqual).unwrap().drain();
        let cov =
            AutonomousCovenant::with_manual_branch(Template::Release { deadline: 5000, tip: KAS / 100, dest_spk: spk(4) }, manual)
                .unwrap();
        let (op, entry) = coin(&cov, 3 * KAS, 10);
        let tx = cov.build_execution(op, &entry, &[]).unwrap();
        assert_eq!((tx.inputs[0].sequence, tx.lock_time), (0, 5000));
        assert_eq!(cov.due_daa_score(entry.block_daa_score), 5001);
        check(&tx, &entry).unwrap();
        assert!(check(&tamper(&tx, |t| t.lock_time = 4999), &entry).is_err());

        // the manual branch: push the secret then OpTrue
        let redeem = cov.redeem_script().unwrap();
        let manual_sig = ScriptBuilder::new().add_data(&secret).unwrap().add_i64(1).unwrap().add_data(&redeem).unwrap().drain();
        let claim = tamper(&tx, |t| {
            t.inputs[0].signature_script = manual_sig.clone();
            t.lock_time = 0;
            t.outputs[0].script_public_key = spk(5);
        });
        check(&claim, &entry).unwrap();
        let wrong = ScriptBuilder::new().add_data(b"wrong").unwrap().add_i64(1).unwrap().add_data(&redeem).unwrap().drain();
        assert!(check(&tamper(&claim, |t| t.inputs[0].signature_script = wrong), &entry).is_err());
    }

    #[test]
    fn redeem_scripts_round_trip_and_reject_forgeries() {
        let data = b"d".to_vec();
        for cov in [
            renew(&data),
            AutonomousCovenant::new(Template::Stream { period: 1, amount: 2, tip: 3, recipient_spk: spk(1) }),
            AutonomousCovenant::with_manual_branch(
                Template::Release { deadline: 9, tip: 1, dest_spk: spk(2) },
                vec![OpIf, OpTrue, OpElse, OpFalse, OpEndIf],
            )
            .unwrap(),
        ] {
            let redeem = cov.redeem_script().unwrap();
            assert_eq!(AutonomousCovenant::from_redeem_script(&redeem).unwrap(), cov);
            // a body that differs from the template's is not recognised
            let mut forged = redeem.clone();
            let n = forged.len();
            forged[n - 2] = OpNop;
            assert!(AutonomousCovenant::from_redeem_script(&forged).is_err());
        }
        // a manual branch that would swap the branches is refused
        assert!(
            AutonomousCovenant::with_manual_branch(Template::Release { deadline: 9, tip: 1, dest_spk: spk(2) }, vec![OpElse]).is_err()
        );
        assert!(
            AutonomousCovenant::with_manual_branch(Template::Release { deadline: 9, tip: 1, dest_spk: spk(2) }, vec![OpIf]).is_err()
        );
    }

    #[test]
    fn hostile_parameters_are_refused_not_panicked_on() {
        // a marker as an attacker would write it, bypassing the constructors
        let marker = |template: u8, words: &[u64]| {
            let mut m = MARKER.to_vec();
            m.extend_from_slice(&[template, TEMPLATE_VERSION]);
            for w in words {
                m.extend_from_slice(&w.to_le_bytes());
            }
            if template == TEMPLATE_RENEW {
                m.extend_from_slice(&[7; 32]);
            }
            put_spk(&mut m, &spk(1));
            ScriptBuilder::new().add_data(&m).unwrap().drain()
        };
        let hostile = [
            marker(TEMPLATE_STREAM, &[1, u64::MAX, 1]), // amount + tip overflowed and crashed the keeper
            marker(TEMPLATE_STREAM, &[1, 1, u64::MAX]),
            marker(TEMPLATE_STREAM, &[1, MAX_SOMPI + 1, 1]),
            marker(TEMPLATE_STREAM, &[0, 1, 1]),
            marker(TEMPLATE_RENEW, &[1, u64::MAX]),
            marker(TEMPLATE_RENEW, &[LOCK_TIME_THRESHOLD, 1]),
            marker(TEMPLATE_RENEW, &[SEQUENCE_LOCK_TIME_MASK + 1, 1]), // a period no relative lock can carry
            marker(TEMPLATE_STREAM, &[SEQUENCE_LOCK_TIME_MASK + 1, 1, 1]),
            marker(TEMPLATE_RELEASE, &[LOCK_TIME_THRESHOLD, 1]), // a deadline the lock time would read as a time
            marker(TEMPLATE_RELEASE, &[1, u64::MAX]),
        ];
        for redeem in hostile {
            assert_eq!(AutonomousCovenant::from_redeem_script(&redeem), Err(AutonomousError::BadParams));
            let mut payload = REGISTRATION_TAG.to_vec();
            payload.extend_from_slice(&0u32.to_le_bytes());
            payload.extend_from_slice(&(redeem.len() as u32).to_le_bytes());
            payload.extend_from_slice(&redeem);
            assert!(parse_registration(&payload).is_none());
        }
        // the largest legal values still build and round-trip
        let max = AutonomousCovenant::new(Template::Stream {
            period: SEQUENCE_LOCK_TIME_MASK,
            amount: MAX_SOMPI,
            tip: MAX_SOMPI,
            recipient_spk: spk(1),
        });
        assert_eq!(AutonomousCovenant::from_redeem_script(&max.redeem_script().unwrap()).unwrap(), max);
        assert_eq!(max.successor_index(u64::MAX), Some(1));
        // and the constructors' scripts refuse what decoding refuses
        let bad = AutonomousCovenant::new(Template::Release { deadline: LOCK_TIME_THRESHOLD, tip: 1, dest_spk: spk(2) });
        assert_eq!(bad.redeem_script(), Err(AutonomousError::BadParams));
    }

    #[test]
    fn discovery_follows_registrations_and_executions() {
        let data = b"save of player 7".to_vec();
        let cov = renew(&data);
        let spk_cov = cov.script_public_key().unwrap();
        // the creating transaction carries a registration record for output 1
        let creating = Transaction::new(
            TX_VERSION_TOCCATA,
            vec![TransactionInput::new_with_compute_budget(TransactionOutpoint::new(Hash::from_u64_word(1), 0), vec![], 0, 0)],
            vec![TransactionOutput::new(KAS, spk(1)), TransactionOutput::new(5 * KAS, spk_cov.clone())],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            cov.registration_payload(1, &data).unwrap(),
        );
        let found = discover(&creating);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].outpoint, TransactionOutpoint::new(creating.id(), 1));
        assert_eq!(found[0].data, data);

        // a registration naming the wrong output, or with the wrong data, finds nothing
        let mut bad = creating.clone();
        bad.payload = cov.registration_payload(0, &data).unwrap();
        bad.finalize();
        assert!(discover(&bad).is_empty());
        bad.payload = cov.registration_payload(1, b"not it").unwrap();
        bad.finalize();
        assert!(discover(&bad).is_empty());

        // an execution reveals its successor
        let entry = UtxoEntry::new(5 * KAS, spk_cov, 100, false, None);
        let exec = cov.build_execution(found[0].outpoint, &entry, &data).unwrap();
        let next = discover(&exec);
        assert_eq!(
            next,
            vec![Discovered { outpoint: TransactionOutpoint::new(exec.id(), 0), covenant: cov.clone(), data: data.clone() }]
        );
    }

    fn to_hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Byte-level test vectors (also listed in the KIP). Any change to the encoding, the template bodies or the canonical
    /// execution changes these and must be a new template version.
    #[test]
    fn test_vectors() {
        let end = ScriptPublicKey::from_vec(0, {
            let mut s = vec![OpData32];
            s.extend_from_slice(&[0x11; 32]);
            s.push(OpCheckSig);
            s
        });
        let data = b"kaspa".to_vec();
        let cases = [
            (
                "renew",
                AutonomousCovenant::new(Template::Renew {
                    period: 600,
                    tip: 1_000_000,
                    data_hash: data_hash(&data),
                    end_spk: end.clone(),
                }),
                data.clone(),
            ),
            (
                "stream",
                AutonomousCovenant::new(Template::Stream {
                    period: 600,
                    amount: 20_000_000,
                    tip: 1_000_000,
                    recipient_spk: end.clone(),
                }),
                vec![],
            ),
            (
                "release",
                AutonomousCovenant::new(Template::Release { deadline: 1_000_000, tip: 1_000_000, dest_spk: end.clone() }),
                vec![],
            ),
        ];
        let outpoint = TransactionOutpoint::new(Hash::from_bytes([0x22; 32]), 0);
        let mut got = vec![];
        for (name, cov, data) in cases {
            let redeem = cov.redeem_script().unwrap();
            let spk = cov.script_public_key().unwrap();
            let entry = UtxoEntry::new(100_000_000, spk.clone(), 5_000, false, None);
            let exec = cov.build_execution(outpoint, &entry, &data).unwrap();
            println!("{name}: redeem {} ({} bytes)", to_hex(&redeem), redeem.len());
            println!("{name}: spk {}", to_hex(&spk_bytes(&spk)));
            println!("{name}: execution id {}", exec.id());
            got.push((name, to_hex(&spk_bytes(&spk)), exec.id().to_string()));
        }
        let expected: [(&str, &str, &str); 3] = TEST_VECTORS;
        for ((name, spk, id), (en, espk, eid)) in got.iter().zip(expected) {
            assert_eq!(*name, en);
            assert_eq!(spk, espk, "{name}: script public key changed");
            assert_eq!(id, eid, "{name}: execution id changed");
        }
    }

    const TEST_VECTORS: [(&str, &str, &str); 3] = [
        (
            "renew",
            "0000aa20bde81a625c0750dab3f0dc22e0507d3a3b93096b038bcf8122fafe852a74641187",
            "33d029fb52ad33036f445c3c4d38dc106ca1d680c9a58bac165e93e7f000452a",
        ),
        (
            "stream",
            "0000aa20915c938707ca3ee9b17594b7c6bbc09da7a70321fd239408a24b9cea2172b4f587",
            "349a728cad5fe3269c43a7a32138f154079ff89542a53c419f432f2af894d166",
        ),
        (
            "release",
            "0000aa20b5ee92d914db3ab2e6364c7d0bd094417262bd2ebad2a2333c7b7d7c42fdcafe87",
            "8eb06ba743a7d6eefbb92a91eee005bbf8a25c99d3402a3b4e8a1d0390d23bd1",
        ),
    ];

    #[test]
    fn budget_is_small() {
        let data = vec![7u8; 1000];
        let cov = renew(&data);
        let (op, entry) = coin(&cov, 5 * KAS, 0);
        let tx = cov.build_execution(op, &entry, &data).unwrap();
        let budget = tx.inputs[0].compute_commit.compute_budget().unwrap();
        println!("renew execution with a 1000-byte payload: compute budget {budget}, tx {} bytes", tx.payload.len());
        assert!(budget < 50, "{budget}");
    }
}
