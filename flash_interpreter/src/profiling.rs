//! Exclusive wall-clock attribution for the joint prover/verifier interpreter.
//!
//! Scopes run on the calling thread and include any Rayon work they await.
//! Worker CPU times are deliberately not summed into these wall-clock totals.
//! A nested scope is subtracted from its parent, including when it changes
//! sides (for example, a verifier check inside a sumcheck prover).
use serde::Serialize;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Side {
    Prover,
    Verifier,
    Setup,
    Runtime,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Self::Prover => "prover",
            Self::Verifier => "verifier",
            Self::Setup => "setup",
            Self::Runtime => "runtime",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct OperationTiming {
    pub(crate) side: Side,
    pub(crate) calls: u64,
    /// Exclusive wall seconds: nested operation timings are removed.
    pub(crate) seconds: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct TimingReport {
    pub(crate) prover_s: f64,
    pub(crate) verifier_s: f64,
    pub(crate) setup_s: f64,
    pub(crate) runtime_s: f64,
    /// Inclusive instruction-family wall seconds. These overlap the exclusive
    /// side/setup/runtime totals and must not be added to those totals.
    pub(crate) commit_s: f64,
    pub(crate) open_s: f64,
    pub(crate) sumcheck_s: f64,
    pub(crate) fractional_sumcheck_s: f64,
    pub(crate) operations: BTreeMap<String, OperationTiming>,
    /// A partition of the exclusive caller wall time into useful categories.
    pub(crate) breakdown: BTreeMap<String, CategoryTiming>,
    /// Summed per-worker elapsed times. Parallel entries overlap; these never
    /// contribute to the caller wall-clock or party totals above.
    pub(crate) parallel_work: BTreeMap<String, OperationTiming>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct CategoryTiming {
    pub(crate) prover_s: f64,
    pub(crate) verifier_s: f64,
    pub(crate) setup_s: f64,
    pub(crate) runtime_s: f64,
    pub(crate) total_s: f64,
    pub(crate) calls: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Phase { Commit, Open, Sumcheck, FractionalSumcheck }

impl Phase {
    fn index(self) -> usize {
        match self { Self::Commit => 0, Self::Open => 1, Self::Sumcheck => 2, Self::FractionalSumcheck => 3 }
    }
}

#[derive(Default)]
struct Collector {
    enabled: bool,
    suspensions: usize,
    stack: Vec<Duration>,
    sides: Vec<Side>,
    phase_depths: [usize; 4],
    report: TimingReport,
}

thread_local! {
    // Each interpreter/test thread has its own session. Scopes must not move
    // across threads; this also prevents tests running in parallel interfering.
    static COLLECTOR: RefCell<Collector> = RefCell::new(Collector::default());
}

/// Start a fresh interpreter timing session on this thread.
pub(crate) fn reset() {
    COLLECTOR.with(|state| {
        let mut state = state.borrow_mut();
        assert!(state.stack.is_empty(), "cannot reset timings inside an active scope");
        assert_eq!(state.suspensions, 0, "cannot reset suspended timings");
        assert_eq!(state.phase_depths, [0; 4], "cannot reset active phase timings");
        *state = Collector { enabled: true, ..Collector::default() };
    });
}

/// Read completed scopes. Drop the outer interpreter scope before calling.
pub(crate) fn snapshot() -> TimingReport {
    COLLECTOR.with(|state| {
        let mut report = state.borrow().report.clone();
        report.breakdown.clear();
        for (name, operation) in &report.operations {
            let category = report.breakdown.entry(category(name, operation.side).into()).or_default();
            match operation.side {
                Side::Prover => category.prover_s += operation.seconds,
                Side::Verifier => category.verifier_s += operation.seconds,
                Side::Setup => category.setup_s += operation.seconds,
                Side::Runtime => category.runtime_s += operation.seconds,
            }
            category.total_s += operation.seconds;
            category.calls += operation.calls;
        }
        report
    })
}

fn category(name: &str, side: Side) -> &'static str {
    let name = name.split_once('.').map_or(name, |(_, name)| name);
    if side == Side::Setup { return "setup"; }
    if name.starts_with("cache_hash") { return "cache_hash"; }
    if name.starts_with("cache_read") { return "cache_read"; }
    if name.starts_with("cache_write") { return "cache_write"; }
    if name.contains("parse") || name == "gadget_expand" { return "protocol_parse"; }
    if name.starts_with("input_") { return "input_decode"; }
    if name == "memory_cleanup" { return "memory_cleanup"; }
    if name == "observer" { return "progress_output"; }
    if name == "open_schedule" { return "opening_scheduling"; }
    if name.starts_with("witness_") || name == "vector_materialize" || name == "vector_arithmetic"
        { return "witness_compute"; }
    if name.starts_with("range_digits") { return "range_witness"; }
    if name.contains("multilinear_evaluation") || name == "polynomial_evaluate" { return "polynomial_evaluation"; }
    if name.contains("equality_basis") || name == "basis_tables" { return "equality_basis"; }
    if name == "projection" { return "polynomial_projections"; }
    if name.starts_with("public_permutation_") || name == "public_wiring" { return "public_arithmetic"; }
    if name.contains("binary_layout") || name == "binary_index" { return "binary_layout_and_index"; }
    if name.contains("homomorphic") { return "commitment_algebra"; }
    if name == "commit" { return "commitment_overhead"; }
    if name.contains("row_msm") || name.contains("row_commitments") { return "commitment_msm"; }
    if name.contains("row_blinding") || name.contains("commit_blinding") { return "commitment_blinding"; }
    if name.contains("row_normalization") { return "commitment_normalization"; }
    if name.contains("pairing_commitment") { return "commitment_pairing"; }
    if name == "opening_prepare" { return "opening_preparation"; }
    if name.starts_with("pcs_open") { return "opening_prove"; }
    if name == "pcs_verify" { return "opening_verify"; }
    if name.contains("challenge") { return "challenges"; }
    if name.starts_with("zk_scalar_commitment") || name.starts_with("zk_round_commitment") { return "zk_commitments"; }
    if name.starts_with("zk_multiplication") { return "zk_multiplication"; }
    if name.starts_with("zk_linear") { return "zk_linear_relations"; }
    if name == "zk_verifier_preparation" { return "zk_verifier_preparation"; }
    if name == "proof_size_accounting" { return "proof_size_accounting"; }
    if name.starts_with("zk_public_") || name == "reduction_authentication" || name == "range_binding" { return "public_arithmetic"; }
    if name.starts_with("fractional_") || name == "fractional sumcheck + verify" {
        if name.contains("compile") { return "fractional_compile"; }
        if name.contains("tree") { return "fractional_tree"; }
        if name.contains("leav") || name.contains("projection") { return "fractional_leaves_and_projections"; }
        if name.contains("fold") { return "fractional_folding"; }
        if matches!(name, "fractional_terminal" | "fractional_claim_update" | "fractional_roots_check" | "fractional_round") { return "fractional_verification"; }
        if name.contains("terminal_evaluation") { return "polynomial_evaluation"; }
        return "fractional_messages_and_reduction";
    }
    if name.starts_with("sumcheck_") || name == "sumcheck + verify" {
        if name.contains("compile") { return "sumcheck_compile"; }
        if name.contains("fold") { return "sumcheck_folding"; }
        if name.contains("table") || name.contains("projection") { return "sumcheck_tables_and_projections"; }
        if matches!(name, "sumcheck_round" | "sumcheck_terminal") { return "sumcheck_verification"; }
        return "sumcheck_messages_and_reduction";
    }
    if name.starts_with("range_") { return "range_gadgets"; }
    match side {
        Side::Prover => "other_prover_work",
        Side::Verifier => "other_verifier_work",
        Side::Runtime => "interpreter_overhead",
        Side::Setup => "setup",
    }
}

/// Run one Rayon task with an isolated collector. Its suboperations are useful
/// work diagnostics, but must not be subtracted from or added to caller wall
/// scopes. Restore even on panic or when a worker happens to be the caller.
pub(crate) fn capture_work<T>(side: Side, operation: &'static str, work: impl FnOnce() -> T)
    -> (T, BTreeMap<String, OperationTiming>)
{
    let previous = COLLECTOR.with(|state| std::mem::replace(&mut *state.borrow_mut(),
        Collector { enabled: true, ..Collector::default() }));
    let mut restore = RestoreCollector(Some(previous));
    let timer = scope(side, operation);
    let result = work();
    drop(timer);
    let operations = COLLECTOR.with(|state| std::mem::replace(&mut *state.borrow_mut(),
        restore.0.take().unwrap()).report.operations);
    (result, operations)
}

struct RestoreCollector(Option<Collector>);
impl Drop for RestoreCollector {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            COLLECTOR.with(|state| { *state.borrow_mut() = previous; });
        }
    }
}

pub(crate) fn merge_work(operations: BTreeMap<String, OperationTiming>) {
    COLLECTOR.with(|state| {
        let mut state = state.borrow_mut();
        for (name, operation) in operations {
            let total = state.report.parallel_work.entry(name).or_insert(OperationTiming {
                side: operation.side, calls: 0, seconds: 0.0,
            });
            total.calls += operation.calls;
            total.seconds += operation.seconds;
        }
    });
}

/// Shared polynomial/basis helpers inherit the party performing the work.
pub(crate) fn scope_current(operation: &'static str) -> Guard {
    let side = COLLECTOR.with(|state| state.borrow().sides.last().copied().unwrap_or(Side::Runtime));
    scope(side, operation)
}

/// Measure complete caller-wall time for an operation family, including its
/// nested prover/verifier scopes, setup, cache I/O and awaited Rayon work.
/// Nested guards for the same family count once, even if helper entrypoints
/// acquire another guard. The guard remains active across `suspend()`.
pub(crate) fn phase(phase: Phase) -> PhaseGuard {
    let active = COLLECTOR.with(|state| {
        let mut state = state.borrow_mut();
        if !state.enabled { return None; }
        let depth = state.phase_depths[phase.index()];
        state.phase_depths[phase.index()] += 1;
        Some((depth, (depth == 0).then(Instant::now)))
    });
    PhaseGuard { phase, active, _not_send: PhantomData }
}

pub(crate) struct PhaseGuard {
    phase: Phase,
    active: Option<(usize, Option<Instant>)>,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        let Some((depth, started)) = self.active else { return; };
        let elapsed = started.map(|started| started.elapsed().as_secs_f64());
        COLLECTOR.with(|state| {
            let mut state = state.borrow_mut();
            let active = &mut state.phase_depths[self.phase.index()];
            assert_eq!(*active, depth + 1, "phase timers dropped out of order");
            *active -= 1;
            if let Some(seconds) = elapsed {
                match self.phase {
                    Phase::Commit => state.report.commit_s += seconds,
                    Phase::Open => state.report.open_s += seconds,
                    Phase::Sumcheck => state.report.sumcheck_s += seconds,
                    Phase::FractionalSumcheck => state.report.fractional_sumcheck_s += seconds,
                }
            }
        });
    }
}

/// Suppress inner per-operation timers while a caller-wall scope measures
/// Rayon work. Otherwise whichever tasks happen to run on the calling thread
/// would contribute a nondeterministic subset of worker operation counts.
pub(crate) fn suspend() -> Suspension {
    let (enabled, depth) = COLLECTOR.with(|state| {
        let mut state = state.borrow_mut();
        let previous = (state.enabled, state.suspensions);
        state.enabled = false;
        state.suspensions += 1;
        previous
    });
    Suspension { enabled, depth, _not_send: PhantomData }
}

pub(crate) struct Suspension {
    enabled: bool,
    depth: usize,
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for Suspension {
    fn drop(&mut self) {
        COLLECTOR.with(|state| {
            let mut state = state.borrow_mut();
            assert_eq!(state.suspensions, self.depth + 1, "timing suspensions dropped out of order");
            state.suspensions -= 1;
            state.enabled = self.enabled;
        });
    }
}

pub(crate) struct Guard {
    started: Option<Instant>,
    side: Side,
    operation: &'static str,
    depth: usize,
    _not_send: PhantomData<Rc<()>>,
}

pub(crate) fn scope(side: Side, operation: &'static str) -> Guard {
    let active = COLLECTOR.with(|state| {
        let mut state = state.borrow_mut();
        if !state.enabled { return None; }
        let started = Instant::now();
        let depth = state.stack.len();
        state.stack.push(Duration::ZERO);
        state.sides.push(side);
        Some((started, depth))
    });
    Guard {
        started: active.map(|(started, _)| started),
        depth: active.map_or(0, |(_, depth)| depth),
        side,
        operation,
        _not_send: PhantomData,
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let Some(started) = self.started else { return; };
        let elapsed = started.elapsed();
        COLLECTOR.with(|state| {
            let mut state = state.borrow_mut();
            // A wrong drop order makes attribution ambiguous; guard lifetimes
            // should always follow ordinary lexical nesting.
            assert_eq!(state.stack.len(), self.depth + 1, "timing scopes dropped out of order");
            let children = state.stack.pop().unwrap();
            assert_eq!(state.sides.pop(), Some(self.side));
            if let Some(parent) = state.stack.last_mut() { *parent += elapsed; }
            let seconds = elapsed.saturating_sub(children).as_secs_f64();
            match self.side {
                Side::Prover => state.report.prover_s += seconds,
                Side::Verifier => state.report.verifier_s += seconds,
                Side::Setup => state.report.setup_s += seconds,
                Side::Runtime => state.report.runtime_s += seconds,
            }
            let key = format!("{}.{}", self.side.name(), self.operation);
            let operation = state.report.operations.entry(key).or_insert(OperationTiming {
                side: self.side, calls: 0, seconds: 0.0,
            });
            operation.calls += 1;
            operation.seconds += seconds;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn category_breakdown_is_an_exact_partition_of_each_party_and_runtime() {
        reset();
        {
            let _root = scope(Side::Runtime, "interpreter");
            { let _part = scope(Side::Prover, "sumcheck_message"); }
            { let _part = scope(Side::Verifier, "zk_linear_check"); }
            { let _part = scope(Side::Setup, "hyrax_setup"); }
            { let _part = scope(Side::Runtime, "cache_read"); }
            { let _part = scope(Side::Runtime, "memory_cleanup"); }
        }
        let report = snapshot();
        for (side, seconds) in [(Side::Prover,report.prover_s),(Side::Verifier,report.verifier_s),
                               (Side::Setup,report.setup_s),(Side::Runtime,report.runtime_s)] {
            let total: f64 = report.breakdown.values().map(|part| match side {
                Side::Prover => part.prover_s, Side::Verifier => part.verifier_s,
                Side::Setup => part.setup_s, Side::Runtime => part.runtime_s,
            }).sum();
            assert!((total-seconds).abs()<1e-9);
        }
        assert!(report.breakdown.contains_key("sumcheck_messages_and_reduction"));
        assert!(report.breakdown.contains_key("memory_cleanup"));
        let total: f64 = report.breakdown.values().map(|part| part.total_s).sum();
        let exclusive: f64 = report.operations.values().map(|part| part.seconds).sum();
        assert!((total-exclusive).abs()<1e-9);
    }

    #[test]
    fn parallel_suboperations_are_separate_work_and_restore_the_caller_collector() {
        reset();
        let work = {
            let _caller = scope(Side::Prover, "pcs_open");
            let _suspended = suspend();
            rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
                use rayon::prelude::*;
                (0..4).into_par_iter().map(|_| capture_work(Side::Prover, "pcs_opening_prover", || {
                    let _fold = scope_current("hyrax_opening_fold");
                    std::thread::sleep(Duration::from_millis(1));
                }).1).collect::<Vec<_>>()
            })
        };
        for part in work { merge_work(part); }
        let report = snapshot();
        assert_eq!(report.operations.len(),1);
        assert_eq!(report.operations["prover.pcs_open"].calls,1);
        assert_eq!(report.parallel_work["prover.hyrax_opening_fold"].calls,4);
        assert!(report.parallel_work["prover.hyrax_opening_fold"].seconds>0.0);
        let total: f64 = report.operations.values().map(|part|part.seconds).sum();
        assert_eq!(total,report.prover_s);
        assert_eq!(report.verifier_s,0.0);
    }

    #[test]
    fn isolated_work_restores_active_scopes_after_a_panic() {
        reset();
        {
            let _caller = scope(Side::Runtime,"interpreter");
            let failed = std::panic::catch_unwind(|| capture_work(Side::Prover,"pcs_opening_prover", || panic!("worker failure")));
            assert!(failed.is_err());
            { let _check = scope(Side::Verifier,"after_panic"); }
        }
        let report=snapshot();
        assert!(report.operations.contains_key("runtime.interpreter"));
        assert!(report.operations.contains_key("verifier.after_panic"));
        assert!(!report.operations.contains_key("prover.pcs_opening_prover"));
    }

    #[test]
    fn inclusive_phases_cover_nested_work_once_and_survive_suspension() {
        reset();
        let wall = Instant::now();
        {
            let _phase = phase(Phase::Sumcheck);
            {
                let _nested = phase(Phase::Sumcheck);
                let _prover = scope(Side::Prover, "phase_prover");
                std::thread::sleep(Duration::from_millis(2));
            }
            {
                let _verifier = scope(Side::Verifier, "phase_verifier");
                std::thread::sleep(Duration::from_millis(2));
            }
            let _suspend = suspend();
            std::thread::sleep(Duration::from_millis(2));
        }
        let wall = wall.elapsed().as_secs_f64();
        let report = snapshot();
        assert!(report.sumcheck_s >= report.prover_s + report.verifier_s);
        assert!(report.sumcheck_s <= wall, "nested phases counted twice");
        assert_eq!(report.commit_s + report.open_s + report.fractional_sumcheck_s, 0.0);
        assert!(serde_json::to_value(&report).unwrap()["sumcheck_s"].as_f64().unwrap() > 0.0);
        reset();
        assert_eq!(snapshot().sumcheck_s, 0.0);
    }

    #[test]
    fn nested_sides_partition_outer_wall_time_and_count_repeated_calls() {
        reset();
        let wall = Instant::now();
        {
            let _prover = scope(Side::Prover, "sumcheck");
            std::thread::sleep(Duration::from_millis(2));
            for _ in 0..2 {
                let _verifier = scope(Side::Verifier, "round");
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let wall = wall.elapsed().as_secs_f64();
        let report = snapshot();
        assert!(report.prover_s > 0.0 && report.verifier_s > 0.0);
        assert!(report.prover_s + report.verifier_s <= wall);
        assert_eq!(report.operations["verifier.round"].calls, 2);
        let sum: f64 = report.operations.values().map(|operation| operation.seconds).sum();
        assert!((sum - report.prover_s - report.verifier_s).abs() < 1e-9);
        let json = serde_json::to_value(report).unwrap();
        assert!(json["operations"]["prover.sumcheck"]["seconds"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn threads_have_independent_sessions_and_reset_clears_previous_runs() {
        reset();
        { let _scope = scope(Side::Setup, "key"); }
        std::thread::spawn(|| {
            reset();
            { let _scope = scope(Side::Verifier, "child"); }
            assert_eq!(snapshot().operations.len(), 1);
        }).join().unwrap();
        assert_eq!(snapshot().operations.len(), 1);
        assert!(snapshot().operations.contains_key("setup.key"));
        reset();
        assert!(snapshot().operations.is_empty());
    }

    #[test]
    fn suspension_omits_partial_worker_scopes_and_restores_nested_state() {
        reset();
        {
            let _outer = scope(Side::Prover, "pcs_open");
            let suspended = suspend();
            { let _ignored = scope(Side::Prover, "worker"); }
            {
                let _nested = suspend();
                { let _ignored = scope(Side::Verifier, "worker"); }
            }
            { let _ignored = scope(Side::Prover, "worker"); }
            drop(suspended);
            { let _restored = scope(Side::Verifier, "restored"); }
        }
        let report = snapshot();
        assert_eq!(report.operations.len(), 2);
        assert_eq!(report.operations["prover.pcs_open"].calls, 1);
        assert_eq!(report.operations["verifier.restored"].calls, 1);
    }
}
