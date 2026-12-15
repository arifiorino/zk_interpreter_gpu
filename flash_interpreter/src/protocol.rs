//! Interactive protocol interpreter. Prover witnesses and verifier-visible values
//! have separate scopes; every terminal claim must reach a commitment opening.
mod commit;
pub(crate) mod fractional_sumcheck;
pub(crate) mod gadgets;
pub(crate) mod history;
mod open;
pub(crate) mod parser;
mod prover;
mod reduction;
mod sumcheck;
mod verifier;
mod sealed;
pub(crate) mod synthetic;
#[cfg(test)]
mod synthetic_regression;
#[cfg(test)]
mod pcs_tests;

use crate::hyrax::{
    Commitment, State,
    binary::{BinaryKey, BinaryPolynomial},
    general::GeneralKey,
};
use crate::sumcheck::Claim;
use crate::profiling::{self, Side};
use crate::vector::{DenseVector, Vector};
use ark_bn254::Fr;
use ark_ff::{BigInteger, PrimeField, batch_inversion};
use ark_std::{One, Zero};
use num_bigint::BigUint;
use parser::{BinaryOp, CompareOp, Expr, Instruction};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

#[derive(Clone, Debug)]
enum Value {
    Integer(BigUint),
    Scalar(Fr),
    Point(Vec<Fr>),
    Boolean(bool),
    Text(String),
    List(Vec<Value>),
    Claim(Claim),
    Polynomial(Polynomial),
}

impl Value {
    fn uint(&self) -> Result<usize, String> {
        match self {
            Self::Integer(n) => {
                usize::try_from(n.clone()).map_err(|_| "integer exceeds usize".into())
            }
            _ => Err("expected an unsigned integer".into()),
        }
    }
    fn scalar(&self) -> Result<Fr, String> {
        match self {
            Self::Scalar(f) => Ok(*f),
            Self::Integer(n) => Ok(Fr::from_le_bytes_mod_order(&n.to_bytes_le())),
            _ => Err("expected a field element".into()),
        }
    }
    fn point(&self) -> Result<Vec<Fr>, String> {
        match self {
            Self::Point(p) => Ok(p.clone()),
            _ => Err("expected a random point".into()),
        }
    }
    fn text(&self) -> Result<&str, String> {
        match self {
            Self::Text(s) => Ok(s),
            _ => Err("expected a string".into()),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Linear {
    terms: BTreeMap<String, Fr>,
    constant: Fr,
}

impl Linear {
    /// The name of a vector that is exactly one declared term.
    fn atom(&self) -> Option<&str> {
        match self.terms.iter().next() {
            Some((name, c)) if self.terms.len() == 1 && c.is_one() && self.constant.is_zero() => {
                Some(name)
            }
            _ => None,
        }
    }

    fn add_scaled(&mut self, other: &Self, scale: Fr) {
        self.constant += other.constant * scale;
        for (name, &coefficient) in &other.terms {
            *self.terms.entry(name.clone()).or_default() += coefficient * scale;
        }
        self.terms.retain(|_, coefficient| !coefficient.is_zero());
    }
}

#[derive(Clone, Debug)]
enum Data {
    /// Shape-only fake witness. Materializing it is a benchmark bug.
    Synthetic(usize),
    Field(Arc<Vec<Fr>>),
    U64(Arc<Vec<u64>>),
    U16(Arc<Vec<u16>>),
    Binary(DenseVector),
}

impl Data {
    fn len(&self) -> usize {
        match self {
            Self::Synthetic(n) => *n,
            Self::Field(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::Binary(a) => a.len(),
        }
    }

    fn value(&self, index: usize) -> Fr {
        match self {
            Self::Synthetic(_) => Fr::from((index % 65521 + 1) as u64),
            Self::Field(v) => v[index],
            Self::U64(v) => Fr::from(v[index]),
            Self::U16(v) => Fr::from(v[index]),
            Self::Binary(a) => Fr::from(a.bit(index)),
        }
    }

    /// Entries of integer encodings, without field conversion.
    fn small(&self, index: usize) -> Option<u64> {
        match self {
            Self::U64(v) => Some(v[index]),
            Self::U16(v) => Some(v[index].into()),
            Self::Binary(a) => Some(a.bit(index).into()),
            Self::Field(_) | Self::Synthetic(_) => None,
        }
    }

    fn table(&self) -> Vec<Fr> {
        let _timing = profiling::scope_current("vector_materialize");
        assert!(!matches!(self, Self::Synthetic(_)), "synthetic verifier must not materialize a witness");
        if let Self::Field(values) = self {
            return values.as_ref().clone();
        }
        (0..self.len())
            .into_par_iter()
            .map(|i| self.value(i))
            .collect()
    }
}

#[derive(Clone, Debug)]
struct Polynomial {
    axes: Vec<usize>,
    values: Data,
    linear: Linear,
}

impl Polynomial {
    fn len(&self) -> usize {
        self.values.len()
    }
    fn value(&self, index: usize) -> Fr {
        self.values.value(index)
    }
    fn table(&self) -> Vec<Fr> {
        self.values.table()
    }
    fn binary(&self) -> Option<&DenseVector> {
        match &self.values {
            Data::Binary(a) => Some(a),
            _ => None,
        }
    }
    fn evaluate(&self, point: &[Fr]) -> Fr {
        let _timing = profiling::scope_current("polynomial_evaluate");
        if matches!(self.values, Data::Synthetic(_)) {
            return point.iter().fold(Fr::one(), |a, b| a + b);
        }
        if let Some(a) = self.binary() {
            let mut start = 0;
            let weights: Vec<_> = self
                .axes
                .iter()
                .map(|&bits| {
                    let result = crate::sumcheck::bookeeping(&point[start..start + bits]);
                    start += bits;
                    result
                })
                .collect();
            if weights.is_empty() {
                return Fr::from(a.bit(0));
            }
            // Build a reusable sparse index on the caller, before parallel
            // slices need it, so its wall cost can be reported consistently.
            let _ = a.sparse();
            return weights[0]
                .par_iter()
                .enumerate()
                .map(|(index, &weight)| {
                    let mut sum = Fr::zero();
                    a.visit_slice(0, index, &mut |other| {
                        sum += sumcheck::fixed_weight(&weights[1..], &self.axes[1..], other);
                    });
                    weight * sum
                })
                .sum();
        }
        crate::sumcheck::evaluate(self.table(), point)
    }
    fn num_vars(&self) -> usize {
        self.axes.iter().sum()
    }
    fn point(&self, points: Vec<Vec<Fr>>) -> Result<Vec<Fr>, String> {
        if points.len() == 1 && points[0].len() == self.num_vars() {
            return Ok(points.into_iter().next().unwrap());
        }
        if points.len() != self.axes.len()
            || points.iter().zip(&self.axes).any(|(p, &n)| p.len() != n)
        {
            return Err("polynomial arguments do not match its declared axes".into());
        }
        Ok(points.into_iter().flatten().collect())
    }
}

struct Committed {
    source: String,
    polynomial: Polynomial,
    scheme: Scheme,
    state: CommittedState,
    opened: bool,
    /// Commitments combined into a derived one; opening it also uses them.
    operands: Vec<String>,
}

enum CommittedState {
    Hyrax((Commitment, State)),
    Dory(crate::dory::Committed),
}

impl CommittedState {
    fn hyrax(&self) -> &(Commitment, State) {
        match self { Self::Hyrax(state) => state, _ => panic!("PCS state mismatch") }
    }
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Hyrax(state) => crate::hyrax::state_to_bytes(state),
            Self::Dory(state) => state.to_bytes(),
        }
    }
}

enum Scheme {
    Dory { key: Arc<crate::dory::Key>, witness: Data },
    /// The polynomial's own storage is the witness; its encoding picks the MSM.
    General { key: Arc<GeneralKey>, witness: Data },
    Binary {
        key: Arc<BinaryKey>,
        witness: std::sync::OnceLock<BinaryPolynomial>,
    },
}

struct Context {
    synthetic: bool,
    pcs: Pcs,
    cache: crate::cache::Cache,
    dory_keys: HashMap<usize, Arc<crate::dory::Key>>,
    hyrax_row_offset: i32,
    // The interpreter runs both parties in one process. `public` is its DSL
    // value cache, not a wire format: sealed entries retain prover-only values.
    // Only their commitments and Schnorr responses enter the verifier's view.
    zk: Option<ZkSession>,
    sealed: HashMap<String, crate::zk::Secret>,
    inputs: serde_json::Value,
    input_data: HashMap<String, (String, Data)>,
    public: HashMap<String, Value>,
    private: HashMap<String, Value>,
    polynomials: HashMap<String, Polynomial>,
    origins: HashMap<String, (String, Vec<Fr>)>,
    pending: HashMap<String, String>,
    commitments: HashMap<String, Committed>,
    keys: HashMap<(usize, usize), Arc<GeneralKey>>,
    binary_keys: HashMap<usize, Arc<BinaryKey>>,
    required_commitments: HashSet<String>,
    prover_rng: StdRng,
    verifier_rng: StdRng,
    challenged: bool,
    step: usize,
    challenge_steps: HashMap<String, usize>,
    public_steps: HashMap<String, usize>,
    claim_steps: HashMap<String, usize>,
    report: Report,
}

// The PCS opening scheduler shares Context across workers; scalar relations
// are recorded after those workers finish, under this short-lived lock.
struct ZkSession(std::sync::Mutex<crate::zk::Session>);
impl ZkSession {
    fn borrow_mut(&self) -> std::sync::MutexGuard<'_, crate::zk::Session> { self.0.lock().unwrap() }
    fn into_inner(self) -> crate::zk::Session { self.0.into_inner().unwrap() }
}

#[derive(Default, Debug)]
pub struct Report {
    pub timing: crate::profiling::TimingReport,
    pub cache: crate::cache::CacheStats,
    pub synthetic_failures: usize,
    pub synthetic_generation_s: f64,
    pub synthetic_pcs_s: f64,
    /// Summed per-opening times; unlike PCS wall time, these overlap in batches.
    pub synthetic_pcs_work_s: f64,
    pub synthetic_parallel_open_batches: usize,
    pub synthetic_pcs_transcript_s: f64,
    pub synthetic_pcs_msm_s: f64,
    pub synthetic_mul_verify_s: f64,
    pub synthetic_batch_verify_s: f64,
    pub zero_knowledge: bool,
    pub zk_round_commitments: usize,
    pub zk_scalar_commitments: usize,
    pub zk_product_proofs: usize,
    pub zk_linear_relations: usize,
    pub zk_proof_bytes: usize,
    pub steps: usize,
    pub commitments: usize,
    pub binary_commitments: usize,
    pub public_commitments: usize,
    pub derived_commitments: usize,
    pub openings: usize,
    pub sumchecks: usize,
    pub fractional_sumchecks: usize,
    /// Challenges sampled inside reductions; excludes verifier assignments and PCS openings.
    pub rounds: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Pcs { #[default] Hyrax, Dory }

impl std::str::FromStr for Pcs {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        match value { "hyrax" => Ok(Self::Hyrax), "dory" => Ok(Self::Dory),
            _ => Err("pcs must be hyrax or dory".into()) }
    }
}

#[derive(Default)]
pub(crate) struct RunOptions {
    pub pcs: Pcs,
    pub hyrax_row_offset: i32,
    pub cache_dir: Option<std::path::PathBuf>,
    pub cache_mode: crate::cache::CacheMode,
}

pub(crate) fn run_configured(
    source: &str, inputs: serde_json::Value, rng: &mut impl RngCore,
    observe: impl FnMut(usize, &str), zero_knowledge: bool, options: RunOptions,
) -> Result<Report, String> {
    run_internal(source, inputs, rng, observe, zero_knowledge, false, options)
}

pub fn run(
    source: &str,
    inputs: serde_json::Value,
    rng: &mut impl RngCore,
    observe: impl FnMut(usize, &str),
) -> Result<Report, String> {
    run_with_mode(source, inputs, rng, observe, true)
}

pub fn run_with_mode(
    source: &str,
    inputs: serde_json::Value,
    rng: &mut impl RngCore,
    observe: impl FnMut(usize, &str),
    zero_knowledge: bool,
) -> Result<Report, String> {
    run_with_options(source, inputs, rng, observe, zero_knowledge, 0)
}

pub(crate) fn run_with_options(
    source: &str, inputs: serde_json::Value, rng: &mut impl RngCore,
    observe: impl FnMut(usize, &str), zero_knowledge: bool, hyrax_row_offset: i32,
) -> Result<Report, String> {
    run_internal(source, inputs, rng, observe, zero_knowledge, false,
                 RunOptions { hyrax_row_offset, ..RunOptions::default() })
}

pub(crate) fn run_synthetic(source: &str, inputs: serde_json::Value, rng: &mut impl RngCore)
    -> Result<Report, String>
{
    run_synthetic_with_options(source, inputs, rng, 0)
}

pub(crate) fn run_synthetic_with_options(
    source: &str, inputs: serde_json::Value, rng: &mut impl RngCore, hyrax_row_offset: i32,
) -> Result<Report, String> {
    run_internal(source, inputs, rng, |_, _| {}, true, true,
                 RunOptions { hyrax_row_offset, ..RunOptions::default() })
}

fn run_internal(
    source: &str, inputs: serde_json::Value, rng: &mut impl RngCore,
    mut observe: impl FnMut(usize, &str), zero_knowledge: bool, synthetic: bool, options: RunOptions,
) -> Result<Report, String> {
    let hyrax_row_offset = options.hyrax_row_offset;
    if !(-16..=16).contains(&hyrax_row_offset) {
        return Err("hyrax row offset must be between -16 and 16".into());
    }
    if options.pcs == Pcs::Dory && hyrax_row_offset != 0 {
        return Err("--hyrax-row-offset applies only to Hyrax".into());
    }
    profiling::reset();
    let interpreter_timer = profiling::scope(Side::Runtime, "interpreter");
    let program = gadgets::program(source, &inputs)?;
    let required_commitments = program
        .iter()
        .filter_map(|(_, instruction)| match instruction {
            Instruction::Commit { polynomial, .. } => Some(polynomial.clone()),
            _ => None,
        })
        .collect();
    if !inputs.is_object() {
        return Err("inputs.json must be an object".into());
    }
    let mut ctx = Context {
        synthetic,
        pcs: options.pcs,
        cache: crate::cache::Cache::new(options.cache_dir, options.cache_mode)?,
        dory_keys: HashMap::new(),
        hyrax_row_offset,
        zk: if zero_knowledge {
            let (mut prover_seed, mut verifier_seed) = ([0; 32], [0; 32]);
            rng.fill_bytes(&mut prover_seed);
            rng.fill_bytes(&mut verifier_seed);
            Some(ZkSession(std::sync::Mutex::new(if synthetic {
                crate::zk::Session::new_synthetic(prover_seed, verifier_seed)
            } else { crate::zk::Session::new(prover_seed, verifier_seed) })))
        } else { None },
        sealed: HashMap::new(),
        inputs,
        input_data: HashMap::new(),
        public: HashMap::new(),
        private: HashMap::new(),
        polynomials: HashMap::new(),
        origins: HashMap::new(),
        pending: HashMap::new(),
        commitments: HashMap::new(),
        keys: HashMap::new(),
        binary_keys: HashMap::new(),
        required_commitments,
        prover_rng: StdRng::from_rng(&mut *rng).map_err(|e| e.to_string())?,
        verifier_rng: StdRng::from_rng(rng).map_err(|e| e.to_string())?,
        challenged: false,
        step: 0,
        challenge_steps: HashMap::new(),
        public_steps: HashMap::new(),
        claim_steps: HashMap::new(),
        report: Report::default(),
    };
    let mut next = 0;
    while next < program.len() {
        ctx.step = next;
        if matches!(program[next].1, Instruction::Open { .. }) {
            let mut end = next + 1;
            while end < program.len() && matches!(program[end].1, Instruction::Open { .. }) {
                end += 1;
            }
            if end > next + 1 && open::try_batch(&mut ctx, &program[next..end])? {
                for (line, _) in &program[next..end] {
                    ctx.report.steps += 1;
                    let _timing = profiling::scope(Side::Runtime, "observer");
                    observe(*line, "open + verify");
                }
                next = end;
                continue;
            }
        }
        let (line, instruction) = program[next].clone();
        next += 1;
        let label = match &instruction {
            Instruction::Prover { .. } => "prover",
            Instruction::Verifier { .. } | Instruction::Assert(_) => "verifier",
            Instruction::Challenge { .. } => "challenge",
            Instruction::Commit { .. } => "commit",
            Instruction::Open { .. } => "open + verify",
            Instruction::Sumcheck { .. } => "sumcheck + verify",
            Instruction::FractionalSumcheck { .. } => "fractional sumcheck + verify",
        };
        let side = match &instruction {
            Instruction::Verifier { .. } | Instruction::Assert(_) | Instruction::Challenge { .. } => Side::Verifier,
            _ => Side::Prover,
        };
        let phase_timer = match &instruction {
            Instruction::Sumcheck { .. } => Some(profiling::phase(profiling::Phase::Sumcheck)),
            Instruction::FractionalSumcheck { .. } => Some(profiling::phase(profiling::Phase::FractionalSumcheck)),
            _ => None,
        };
        let operation_timer = profiling::scope(side, label);
        let result = match instruction {
            Instruction::Prover { name, value } => if synthetic {
                synthetic::prover(&mut ctx, name, value)
            } else { prover::execute(&mut ctx, name, value) },
            Instruction::Verifier { name, value } => verifier::assign(&mut ctx, name, value),
            Instruction::Assert(value) => {
                let instruction = Instruction::Assert(value.clone());
                match gadgets::execute(&mut ctx, &instruction) {
                    Ok(true) => Ok(()),
                    Ok(false) => verifier::assert(&mut ctx, value),
                    Err(error) => Err(error),
                }
            }
            Instruction::Challenge { name, dimensions } => {
                verifier::challenge(&mut ctx, name, dimensions)
            }
            Instruction::Commit {
                commitment,
                polynomial,
            } => commit::execute(&mut ctx, commitment, polynomial),
            Instruction::Open {
                commitment,
                point,
                destination,
            } => open::execute(&mut ctx, commitment, point, destination),
            Instruction::Sumcheck {
                sum,
                claims,
                lambda,
            } => (|| {
                sumcheck::execute(&mut ctx, sum, claims.clone(), lambda)?;
                for claim in claims {
                    ctx.claim_steps.insert(claim, ctx.step);
                }
                Ok(())
            })(),
            Instruction::FractionalSumcheck {
                claims,
                dimensions,
                numerators,
                denominators,
            } => (|| {
                fractional_sumcheck::execute(
                    &mut ctx,
                    claims.clone(),
                    dimensions.clone(),
                    numerators.clone(),
                    denominators.clone(),
                )?;
                for claim in claims {
                    ctx.claim_steps.insert(claim, ctx.step);
                }
                Ok(())
            })(),
        };
        result.map_err(|error| format!("line {line}: {error}"))?;
        drop(operation_timer);
        drop(phase_timer);
        ctx.report.steps += 1;
        let _timing = profiling::scope(Side::Runtime, "observer");
        observe(line, label);
    }
    if !ctx.pending.is_empty() {
        let mut names: Vec<_> = ctx.pending.keys().cloned().collect();
        names.sort();
        return Err(format!(
            "unverified evaluation claims: {}",
            names.join(", ")
        ));
    }
    if ctx.commitments.values().any(|c| !c.opened)
        || ctx.report.sumchecks + ctx.report.fractional_sumchecks == 0
    {
        return Err("protocol must check a sumcheck and open every input commitment".into());
    }
    if let Some(zk) = ctx.zk.take() {
        let stats = zk.into_inner().finish().map_err(|error| format!(
            "line {}: final sumcheck / fractional sumcheck consistency mismatch: {error}",
            program.last().map_or(0, |(line, _)| *line)))?;
        ctx.report.zero_knowledge = true;
        ctx.report.zk_round_commitments = stats.round_commitments;
        ctx.report.zk_scalar_commitments = stats.scalar_commitments;
        ctx.report.zk_product_proofs = stats.multiplication_proofs;
        ctx.report.zk_linear_relations = stats.linear_relations;
        ctx.report.zk_proof_bytes = stats.proof_bytes;
        ctx.report.synthetic_failures += stats.synthetic_failures;
        ctx.report.synthetic_generation_s += stats.synthetic_generation_s;
        ctx.report.synthetic_mul_verify_s = stats.synthetic_mul_verify_s;
        ctx.report.synthetic_batch_verify_s = stats.synthetic_batch_verify_s;
    }
    ctx.report.cache = ctx.cache.summary();
    let mut report = std::mem::take(&mut ctx.report);
    {
        let _timing = profiling::scope(Side::Runtime, "memory_cleanup");
        drop(ctx);
        drop(program);
    }
    drop(interpreter_timer);
    report.timing = profiling::snapshot();
    Ok(report)
}

impl Context {
    /// A reduction can replace one claim or a fresh random linear combination
    /// of claims. Zero coefficients never retire an authentication obligation.
    fn finish_reduction(&mut self, sum: &Expr) -> Result<(), String> {
        reduction::finish_reduction(self, sum)
    }

    fn fresh(&self, name: &str) -> Result<(), String> {
        if self.public.contains_key(name)
            || self.private.contains_key(name)
            || self.polynomials.contains_key(name)
            || self.commitments.contains_key(name)
        {
            Err(format!("{name} is already defined"))
        } else {
            Ok(())
        }
    }

    fn eval(&self, expression: &Expr, private: bool) -> Result<Value, String> {
        if self.synthetic {
            if let Some(result) = synthetic::eval(self, expression, private) { return result; }
        }
        let eval = |e: &Expr| self.eval(e, private);
        match expression {
            Expr::Int(n) => Ok(Value::Integer((*n).into())),
            Expr::String(s) => Ok(Value::Text(s.clone())),
            Expr::Name(name) => self
                .public
                .get(name)
                .or_else(|| private.then(|| self.private.get(name)).flatten())
                .cloned()
                .or_else(|| {
                    private
                        .then(|| self.polynomials.get(name).cloned().map(Value::Polynomial))
                        .flatten()
                })
                .ok_or_else(|| format!("{name} is not a verifier-visible value or is undefined")),
            Expr::List(items) => Ok(Value::List(
                items.iter().map(eval).collect::<Result<_, _>>()?,
            )),
            Expr::Attribute(base, field) => match (eval(base)?, field.as_str()) {
                (Value::Claim(c), "point") => Ok(Value::Point(c.point)),
                (Value::Claim(c), "value") => Ok(Value::Scalar(c.value)),
                _ => Err(format!("unsupported attribute .{field}")),
            },
            Expr::Unary(_, value) => Ok(Value::Scalar(-eval(value)?.scalar()?)),
            Expr::Binary(BinaryOp::And, a, b) => match eval(a)? {
                Value::Boolean(false) => Ok(Value::Boolean(false)),
                Value::Boolean(true) => match eval(b)? {
                    Value::Boolean(b) => Ok(Value::Boolean(b)),
                    _ => Err("and requires booleans".into()),
                },
                _ => Err("and requires booleans".into()),
            },
            Expr::Binary(op, a, b) => arithmetic(*op, eval(a)?, eval(b)?),
            Expr::Compare(values, ops) => {
                let values = values.iter().map(eval).collect::<Result<Vec<_>, _>>()?;
                let mut result = true;
                for (i, op) in ops.iter().enumerate() {
                    let a = &values[i];
                    let b = &values[i + 1];
                    result &= match op {
                        CompareOp::Eq | CompareOp::Ne => {
                            let equal = match (a, b) {
                                (Value::Integer(a), Value::Integer(b)) => a == b,
                                (Value::Point(a), Value::Point(b)) => a == b,
                                _ => a.scalar()? == b.scalar()?,
                            };
                            equal == (*op == CompareOp::Eq)
                        }
                        CompareOp::Lt => integer(a)? < integer(b)?,
                        CompareOp::Le => integer(a)? <= integer(b)?,
                        CompareOp::Gt => integer(a)? > integer(b)?,
                        CompareOp::Ge => integer(a)? >= integer(b)?,
                    };
                }
                Ok(Value::Boolean(result))
            }
            Expr::Call(name, args) => {
                let args = args.iter().map(eval).collect::<Result<Vec<_>, _>>()?;
                if let Some(value) = history::evaluate(name, &args, private)? {
                    return Ok(value);
                }
                match (name.as_str(), args.as_slice()) {
                    ("ones", [Value::List(dimensions)]) => {
                        let axes = dimensions
                            .iter()
                            .map(Value::uint)
                            .collect::<Result<Vec<_>, _>>()?;
                        let len = crate::vector::domain_len(&axes)?;
                        Ok(Value::Polynomial(Polynomial {
                            axes,
                            values: if self.synthetic { Data::Synthetic(len) }
                                    else { Data::Field(Arc::new(vec![Fr::one(); len])) },
                            linear: Linear {
                                constant: Fr::one(),
                                ..Linear::default()
                            },
                        }))
                    }
                    ("public_uint", [key]) => Ok(Value::Integer(
                        self.inputs
                            .get(key.text()?)
                            .and_then(|v| v.as_u64())
                            .ok_or("public_uint requires a JSON unsigned integer")?
                            .into(),
                    )),
                    // Signed JSON i64 values become field scalars. They support
                    // field arithmetic/equality, not unsigned dimensions or ordering.
                    ("public_int", [key]) => {
                        let integer = self.inputs
                            .get(key.text()?)
                            .and_then(|value| value.as_i64())
                            .ok_or("public_int requires a JSON signed 64-bit integer")?;
                        let magnitude = Fr::from(integer.unsigned_abs());
                        Ok(Value::Scalar(if integer < 0 { -magnitude } else { magnitude }))
                    }
                    ("field_modulus", []) => Ok(Value::Integer(BigUint::from_bytes_le(
                        &Fr::MODULUS.to_bytes_le(),
                    ))),
                    ("pow2", [bits]) => {
                        let bits = bits.uint()?;
                        if bits >= Fr::MODULUS_BIT_SIZE as usize - 1 {
                            return Err("pow2 exponent exceeds the integer field range".into());
                        }
                        Ok(Value::Integer(BigUint::from(1u8) << bits))
                    }
                    ("key", [prefix, index]) => {
                        Ok(Value::Text(format!("{}_{}", prefix.text()?, index.uint()?)))
                    }
                    ("id", [point]) => Ok(Value::Scalar(
                        point
                            .point()?
                            .into_iter()
                            .fold(Fr::zero(), |value, bit| value + value + bit),
                    )),
                    ("head" | "tail", [point, size]) => {
                        let point = point.point()?;
                        let size = size.uint()?;
                        if size > point.len() {
                            return Err("point slice is out of bounds".into());
                        }
                        Ok(Value::Point(if name == "head" {
                            point[..size].to_vec()
                        } else {
                            point[point.len() - size..].to_vec()
                        }))
                    }
                    ("eq", [a, b]) => {
                        let (a, b) = (a.point()?, b.point()?);
                        if a.len() != b.len() {
                            return Err("equality points have different dimensions".into());
                        }
                        Ok(Value::Scalar(crate::sumcheck::eq(&a, &b)))
                    }
                    ("eq_product_point", [a, b]) => {
                        Ok(Value::Point(eq_product_point(&a.point()?, &b.point()?)?))
                    }
                    _ => {
                        if !private {
                            return Err(format!("verifier cannot call {name}"));
                        }
                        let poly = self
                            .polynomials
                            .get(name)
                            .ok_or_else(|| format!("unknown function {name}"))?;
                        let point =
                            poly.point(args.iter().map(Value::point).collect::<Result<_, _>>()?)?;
                        Ok(Value::Scalar(poly.evaluate(&point)))
                    }
                }
            }
            Expr::Lambda(_, _) => Err("lambdas are only supported by sumcheck".into()),
        }
    }
}

fn arithmetic(op: BinaryOp, a: Value, b: Value) -> Result<Value, String> {
    if let (Value::Polynomial(a), Value::Polynomial(b)) = (&a, &b) {
        let _timing = profiling::scope_current("vector_arithmetic");
        if a.axes != b.axes {
            return Err("vector arithmetic requires identical axes".into());
        }
        let linear = match op {
            BinaryOp::Add | BinaryOp::Sub => {
                let mut linear = a.linear.clone();
                let scale = if op == BinaryOp::Add {
                    Fr::one()
                } else {
                    -Fr::one()
                };
                linear.add_scaled(&b.linear, scale);
                linear
            }
            // An entrywise product is a new atomic vector, named by its factors.
            BinaryOp::Mul => match (a.linear.atom(), b.linear.atom()) {
                (Some(x), Some(y)) => Linear {
                    terms: [(format!("{}*{}", x.min(y), x.max(y)), Fr::one())].into(),
                    ..Linear::default()
                },
                _ => Linear {
                    terms: [(format!("({:?})*({:?})", a.linear, b.linear), Fr::one())].into(),
                    ..Linear::default()
                },
            },
            _ => return Err("vector arithmetic supports +, -, and entrywise *".into()),
        };
        if matches!(a.values, Data::Synthetic(_)) || matches!(b.values, Data::Synthetic(_)) {
            return Ok(Value::Polynomial(Polynomial {
                axes: a.axes.clone(), values: Data::Synthetic(a.len()), linear,
            }));
        }
        if let (BinaryOp::Mul, Data::Binary(left), Data::Binary(right)) = (op, &a.values, &b.values)
        {
            let words = left
                .packed()
                .par_iter()
                .zip(right.packed())
                .map(|(a, b)| a & b)
                .collect();
            return Ok(Value::Polynomial(Polynomial {
                axes: a.axes.clone(),
                values: Data::Binary(DenseVector::from_packed(a.axes.clone(), words)?),
                linear,
            }));
        }
        let small = |f: fn(u64, u64) -> Option<u64>| -> Option<Vec<u64>> {
            (0..a.len())
                .into_par_iter()
                .map(|i| f(a.values.small(i)?, b.values.small(i)?))
                .collect()
        };
        // Integer results stay compact unless they would leave the u64 range.
        let integers = match op {
            BinaryOp::Add => small(u64::checked_add),
            BinaryOp::Sub => small(u64::checked_sub),
            _ => small(u64::checked_mul),
        };
        let values = match integers {
            Some(values) => Data::U64(Arc::new(values)),
            None => Data::Field(Arc::new(
                (0..a.len())
                    .into_par_iter()
                    .map(|i| match op {
                        BinaryOp::Add => a.value(i) + b.value(i),
                        BinaryOp::Sub => a.value(i) - b.value(i),
                        _ => a.value(i) * b.value(i),
                    })
                    .collect(),
            )),
        };
        return Ok(Value::Polynomial(Polynomial {
            axes: a.axes.clone(),
            values,
            linear,
        }));
    }
    if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) {
        let (polynomial, scalar, left) = match (&a, &b) {
            (Value::Polynomial(p), value) => (Some(p), Some(value), true),
            (value, Value::Polynomial(p)) => (Some(p), Some(value), false),
            _ => (None, None, false),
        };
        if let (Some(p), Some(value)) = (polynomial, scalar) {
            let scalar = value.scalar()?;
            let mut linear = Linear::default();
            let coefficient = match op {
                BinaryOp::Mul => scalar,
                BinaryOp::Sub if !left => -Fr::one(),
                _ => Fr::one(),
            };
            linear.add_scaled(&p.linear, coefficient);
            if op != BinaryOp::Mul {
                linear.constant += if op == BinaryOp::Sub && left {
                    -scalar
                } else {
                    scalar
                };
            }
            if matches!(p.values, Data::Synthetic(_)) {
                return Ok(Value::Polynomial(Polynomial {
                    axes: p.axes.clone(), values: Data::Synthetic(p.len()), linear,
                }));
            }
            let integers: Option<Vec<u64>> = if let Value::Integer(integer) = value {
                u64::try_from(integer.clone()).ok().and_then(|scalar| {
                    (0..p.len())
                        .into_par_iter()
                        .map(|i| {
                            let entry = p.values.small(i)?;
                            match op {
                                BinaryOp::Add => entry.checked_add(scalar),
                                BinaryOp::Sub if left => entry.checked_sub(scalar),
                                BinaryOp::Sub => scalar.checked_sub(entry),
                                _ => entry.checked_mul(scalar),
                            }
                        })
                        .collect()
                })
            } else {
                None
            };
            let values = match integers {
                Some(values) => Data::U64(Arc::new(values)),
                None => Data::Field(Arc::new(
                    (0..p.len())
                        .into_par_iter()
                        .map(|i| match op {
                            BinaryOp::Add => p.value(i) + scalar,
                            BinaryOp::Sub if left => p.value(i) - scalar,
                            BinaryOp::Sub => scalar - p.value(i),
                            _ => scalar * p.value(i),
                        })
                        .collect(),
                )),
            };
            return Ok(Value::Polynomial(Polynomial {
                axes: p.axes.clone(),
                values,
                linear,
            }));
        }
    }
    if let (Value::Integer(a), Value::Integer(b)) = (&a, &b) {
        let value = match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub if a >= b => a - b,
            BinaryOp::Sub => return Err("unsigned integer subtraction underflow".into()),
            BinaryOp::Mul => a * b,
            BinaryOp::Shl => {
                let bits = usize::try_from(b.clone()).map_err(|_| "integer shift is too large")?;
                if bits > 256 {
                    return Err("integer shift is too large".into());
                }
                a << bits
            }
            BinaryOp::And => return Err("and requires booleans".into()),
        };
        return Ok(Value::Integer(value));
    }
    let (a, b) = (a.scalar()?, b.scalar()?);
    Ok(Value::Scalar(match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::And => return Err("and requires booleans".into()),
        BinaryOp::Shl => return Err("shifts require unsigned integers".into()),
    }))
}

fn integer(value: &Value) -> Result<&BigUint, String> {
    match value {
        Value::Integer(n) => Ok(n),
        _ => Err("expected an unsigned integer".into()),
    }
}

/// Normalize the product of two Boolean equality-weight tables.
pub(crate) fn eq_product_point(x: &[Fr], y: &[Fr]) -> Result<Vec<Fr>, String> {
    if x.len() != y.len() {
        return Err("equality points have different dimensions".into());
    }
    let mut denominators: Vec<_> = x
        .iter()
        .zip(y)
        .map(|(&x, &y)| (Fr::one() - x) * (Fr::one() - y) + x * y)
        .collect();
    if denominators.iter().any(Zero::is_zero) {
        return Err("singular equality product; start a fresh transcript".into());
    }
    batch_inversion(&mut denominators);
    Ok(x.iter()
        .zip(y)
        .zip(denominators)
        .map(|((&x, &y), inverse)| x * y * inverse)
        .collect())
}

#[cfg(test)]
mod public_int_tests {
    use super::*;
    use serde_json::json;

    const CLAIM: &str = r#"
verifier result = public_int("result")
prover X = input("X",[0],"field")
commit C_X X
sumcheck result [p_x] lambda i: X(i)
open C_X(p_x.point) = pi_x.value
"#;

    fn execute(source: &str, inputs: serde_json::Value, zk: bool) -> Result<Report, String> {
        run_with_mode(source, inputs, &mut StdRng::seed_from_u64(1313), |_, _| {}, zk)
    }

    #[test]
    fn public_int_binds_signed_i64_extremes_as_field_scalars() {
        for (integer, expected) in [
            (-1, -Fr::one()),
            (0, Fr::zero()),
            (i64::MIN, -Fr::from(1u64 << 63)),
            (i64::MAX, Fr::from(i64::MAX as u64)),
        ] {
            let inputs = json!({"result": integer, "X": [expected.to_string()]});
            assert!(execute(CLAIM, inputs.clone(), false).is_ok());
            let mut tampered = inputs;
            tampered["X"] = json!([(expected + Fr::one()).to_string()]);
            assert!(execute(CLAIM, tampered, false).is_err());
        }
    }

    #[test]
    fn public_int_rejects_nonintegers_and_values_outside_i64() {
        for result in [
            json!(-1.0), json!("-1"), json!(true), json!(null),
            json!((i64::MAX as u64) + 1), json!(u64::MAX),
            serde_json::from_str("-9223372036854775809").unwrap(),
        ] {
            let error = execute(CLAIM, json!({"result": result, "X": ["0"]}), false).unwrap_err();
            assert!(error.contains("JSON signed 64-bit integer"), "{error}");
        }
        let error = execute(CLAIM, json!({"X": ["0"]}), false).unwrap_err();
        assert!(error.contains("JSON signed 64-bit integer"), "{error}");
    }

    #[test]
    fn public_int_authenticates_an_unreachable_result_in_zk() {
        let source = r#"
verifier result = public_int("result")
prover Reach = input("Reach",[0],"u64")
commit C_Reach Reach
sumcheck 0 [p_reach] lambda i: Reach(i)*(1-Reach(i))
open C_Reach(p_reach.point) = pi_reach.value
open C_Reach(bit_point(0,0)) = reachable
verifier assert(result == 3*reachable-(1-reachable))
"#;
        for (reachable, result) in [(0, -1), (1, 3)] {
            let inputs = json!({"Reach": [reachable], "result": result});
            assert!(execute(source, inputs.clone(), true).unwrap().zero_knowledge);
            let mut tampered = inputs;
            tampered["result"] = json!(result + 1);
            assert!(execute(source, tampered, true).is_err());
        }
    }
}

#[cfg(test)]
mod phase_timing_tests {
    use super::*;
    use serde_json::json;

    fn wall(report: &Report) -> f64 {
        let timing = &report.timing;
        timing.prover_s + timing.verifier_s + timing.setup_s + timing.runtime_s
    }

    #[test]
    fn real_aat_reports_complete_separate_operation_families() {
        rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
            let data = crate::generate_data::aat(4, 3, 3,
                &mut StdRng::seed_from_u64(611), Some(4)).unwrap();
            let report = run(include_str!("../aat.protocol"), serde_json::to_value(data).unwrap(),
                &mut StdRng::seed_from_u64(612), |_, _| {}).unwrap();
            let timing = &report.timing;
            assert!(timing.commit_s > 0.0 && timing.open_s > 0.0);
            assert!(timing.sumcheck_s > 0.0 && timing.fractional_sumcheck_s > 0.0);
            assert!(timing.commit_s + timing.open_s + timing.sumcheck_s
                + timing.fractional_sumcheck_s <= wall(&report));
            assert!(timing.prover_s > 0.0 && timing.verifier_s > 0.0);
        });
    }

    #[test]
    fn batched_opening_phase_includes_proving_and_checking_once() {
        rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
            let report = run(include_str!("../legacy/mul.protocol"),
                json!({"n":2,"A":[1,2,3,4],"B":[2,3,4,5],"C":[2,6,12,20]}),
                &mut StdRng::seed_from_u64(613), |_, _| {}).unwrap();
            assert_eq!(report.openings, 3);
            let opening_crypto = report.timing.operations["prover.pcs_open"].seconds
                + report.timing.operations["verifier.pcs_verify"].seconds;
            assert!(report.timing.open_s >= opening_crypto);
            assert!(report.timing.open_s <= wall(&report));
            assert!(report.timing.sumcheck_s > 0.0);
            assert_eq!(report.timing.fractional_sumcheck_s, 0.0);
        });
    }
}
