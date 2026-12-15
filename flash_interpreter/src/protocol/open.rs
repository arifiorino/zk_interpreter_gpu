use super::{CommittedState, Context, Data, Expr, Scheme, Value, parser::Instruction};
use crate::{hyrax::Hyrax, sumcheck::Claim};
use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use std::collections::HashSet;
use crate::zk::Secret;
use crate::hyrax::Opening as HyraxOpening;
use crate::cache::Kind;
use crate::profiling::{scope, Side};
use ark_bn254::Fr;
use ark_serialize::CanonicalSerialize;
use std::time::Instant;

enum Opening {
    Hyrax(HyraxOpening),
    Dory(crate::dory::Opening),
}

impl Opening {
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            Self::Hyrax(opening) => opening.to_bytes(),
            Self::Dory(opening) => opening.to_bytes(),
        }
    }
    fn from_bytes(scheme: &Scheme, bytes: &[u8]) -> Result<Self, String> {
        match scheme {
            Scheme::Dory { .. } => crate::dory::Opening::from_bytes(bytes).map(Self::Dory),
            _ => HyraxOpening::from_bytes(bytes).map(Self::Hyrax),
        }
    }
}

struct Request {
    commitment: String,
    destination: String,
    root: String,
    pending: Option<String>,
    claim: Claim,
}

fn prepare(
    ctx: &Context,
    name: String,
    expression: &Expr,
    destination: String,
) -> Result<Request, String> {
    let _timing = scope(Side::Prover, "opening_prepare");
    let point = ctx.eval(expression, false)?.point()?;
    let committed = ctx
        .commitments
        .get(&name)
        .ok_or_else(|| format!("unknown commitment {name}"))?;
    if point.len() != committed.polynomial.num_vars() {
        return Err("opening point has the wrong dimension".into());
    }
    let pending = match expression {
        Expr::Attribute(base, field) if field == "point" => match base.as_ref() {
            Expr::Name(claim) if ctx.pending.contains_key(claim) => Some(claim.clone()),
            _ => None,
        },
        _ => None,
    };
    let expected = if let Some(claim) = &pending {
        if ctx.pending[claim] != committed.source {
            return Err("opening uses the wrong source commitment".into());
        }
        ctx.eval(
            &Expr::Attribute(Box::new(Expr::Name(claim.clone())), "value".into()),
            false,
        )?
        .scalar()?
    } else if let Some(value) = ctx.private.get(&destination) {
        if ctx.origins.get(&destination) != Some(&(committed.source.clone(), point.clone())) {
            return Err(
                "private opening value does not belong to this polynomial and point".into(),
            );
        }
        value.scalar()?
    } else if ctx.synthetic {
        // Stand-in scalar is carried only to reproduce the interpreter's
        // public wiring; no polynomial evaluation or witness is needed.
        Fr::from(1u64)
    } else {
        evaluate_compact(&committed.polynomial, &point)
    };
    let root = destination
        .strip_suffix(".value")
        .unwrap_or(&destination)
        .to_string();
    if !ctx.private.contains_key(&destination) {
        ctx.fresh(&root)?;
    }
    Ok(Request {
        commitment: name,
        destination,
        root,
        pending,
        claim: Claim {
            point,
            value: expected,
        },
    })
}

/// Direct openings need the clear value for the interpreter's prover cache.
/// Split the basis instead of cloning an entire field-valued witness table.
fn evaluate_compact(polynomial: &super::Polynomial, point: &[Fr]) -> Fr {
    let _timing = crate::profiling::scope_current("polynomial_evaluate");
    if polynomial.binary().is_some() { return polynomial.evaluate(point); }
    let split = point.len() / 2;
    let left = crate::sumcheck::bookeeping(&point[..split]);
    let right = crate::sumcheck::bookeeping(&point[split..]);
    left.par_iter().enumerate().map(|(row, weight)| {
        let offset = row * right.len();
        let value: Fr = right.iter().enumerate()
            .map(|(column, weight)| polynomial.value(offset + column) * weight).sum();
        *weight * value
    }).sum()
}

fn prove(ctx: &Context, request: &Request, rng: &mut StdRng) -> Result<Opening, String> {
    let committed = &ctx.commitments[&request.commitment];
    let opening = match &committed.scheme {
        Scheme::Dory { key, witness } => {
            let CommittedState::Dory(state) = &committed.state else { return Err("PCS state mismatch".into()); };
            return key.open(super::commit::dory_values(witness), state,
                &request.claim.point, rng, ctx.zk.is_some()).map(Opening::Dory);
        }
        Scheme::General { key, witness } => {
            let (state, point) = (committed.state.hyrax(), &request.claim.point);
            match witness {
                Data::Field(values) => key.open(values, state, point, rng),
                Data::U64(values) => key.open_small(values, state, point, rng),
                Data::U16(values) => key.open_small(values, state, point, rng),
                Data::Binary(_) => unreachable!("general witnesses store bits as field values"),
                Data::Synthetic(_) => unreachable!("synthetic openings never call the prover"),
            }
        }
        Scheme::Binary { key, witness } => {
            let witness = witness.get_or_init(|| {
                let binary = committed.polynomial.binary().expect("binary commitment witness");
                crate::hyrax::binary::BinaryPolynomial::from_packed_with_rows(
                    committed.polynomial.len(), binary.packed(), key.0.layout.rows())
            });
            key.open(witness, committed.state.hyrax(), &request.claim.point, rng)
        }
    };
    Ok(Opening::Hyrax(opening))
}

fn verify(ctx: &Context, request: &Request, opening: &Opening) -> Result<Option<Secret>, String> {
    let committed = &ctx.commitments[&request.commitment];
    if let Scheme::Dory { key, .. } = &committed.scheme {
        let (CommittedState::Dory(state), Opening::Dory(opening)) = (&committed.state, opening)
            else { return Err("PCS opening/backend mismatch".into()); };
        return key.verify(state, &request.claim.point, request.claim.value, opening, ctx.zk.is_some());
    }
    let Opening::Hyrax(opening) = opening else { return Err("PCS opening/backend mismatch".into()); };
    let state = committed.state.hyrax();
    let key = match &committed.scheme {
        Scheme::General { key, .. } => &key.0,
        Scheme::Binary { key, .. } => &key.0,
        Scheme::Dory { .. } => unreachable!(),
    };
    if ctx.zk.is_some() {
        if !key.verify_hidden(&state.0, &request.claim.point, &opening.proof) {
            return Err("Hyrax opening verification failed (hidden evaluation)".into());
        }
        return Ok(Some(Secret {
            value: opening.evaluation_value,
            blind: opening.evaluation_blinding,
            commitment: opening.proof[0].com_eval.into(),
            public: false,
        }));
    }
    let valid = key.verify(&state.0, &request.claim, opening);
    if valid { Ok(None) } else { Err("Hyrax opening verification failed".into()) }
}

fn opening_cache_key(ctx: &Context, request: &Request) -> Result<Option<[u8; 32]>, String> {
    if !ctx.cache.enabled(Kind::Opening) { return Ok(None); }
    let _timing = scope(Side::Runtime, "cache_hash");
    let committed = &ctx.commitments[&request.commitment];
    let mut hash = ctx.cache.key(b"opening-v1");
    match &committed.scheme {
        Scheme::Dory { key, .. } => { hash.update(b"dory-pcs-0.5.0"); hash.update(&key.id()); }
        Scheme::General { key, .. } => {
            hash.update(b"hyrax-bn254-v1");
            hash.update(&(key.num_vars() as u64).to_le_bytes());
            hash.update(&(key.rows() as u64).to_le_bytes());
        }
        Scheme::Binary { key, .. } => {
            hash.update(b"hyrax-bn254-v1");
            hash.update(&(key.0.layout.num_vars as u64).to_le_bytes());
            hash.update(&(key.0.layout.rows() as u64).to_le_bytes());
        }
    }
    hash.update(&[u8::from(ctx.zk.is_some())]);
    let state = committed.state.to_bytes()?;
    hash.update(&(state.len() as u64).to_le_bytes());
    hash.update(&state);
    hash.update(&(request.claim.point.len() as u64).to_le_bytes());
    for coordinate in &request.claim.point {
        coordinate.serialize_compressed(&mut hash).map_err(|error| error.to_string())?;
    }
    request.claim.value.serialize_compressed(&mut hash).map_err(|error| error.to_string())?;
    Ok(Some(hash.finish()))
}

/// Keep at most one worker-width of opening messages alive. Cache handling is
/// on the caller so I/O is charged to runtime, outside either party's crypto.
fn real_openings(ctx: &mut Context, requests: Vec<Request>, rngs: Vec<StdRng>) -> Result<(), String> {
    let _schedule = scope(Side::Runtime, "open_schedule");
    let width = rayon::current_num_threads().max(1);
    let mut remaining = requests.into_iter().zip(rngs).peekable();
    while remaining.peek().is_some() {
        let chunk: Vec<_> = remaining.by_ref().take(width).collect();
        let mut loaded = Vec::with_capacity(chunk.len());
        for (request, rng) in chunk {
            let cache_key = opening_cache_key(ctx, &request)?;
            let opening = if let Some(key) = cache_key {
                let _timing = scope(Side::Runtime, "cache_read");
                ctx.cache.get(Kind::Opening, &key)?.map(|bytes| {
                    Opening::from_bytes(&ctx.commitments[&request.commitment].scheme, &bytes)
                }).transpose()?
            } else { None };
            loaded.push((request, rng, cache_key, opening));
        }
        let generated = if loaded.iter().all(|(_, _, _, opening)| opening.is_some()) {
            std::iter::repeat_with(|| None).take(loaded.len()).collect()
        } else {
            let _timing = scope(Side::Prover, "pcs_open");
            let _details = crate::profiling::suspend();
            loaded.par_iter_mut().map(|(request, rng, _, opening)| {
                if opening.is_some() { return Ok(None); }
                let started = Instant::now();
                let (proof, work) = crate::profiling::capture_work(Side::Prover, "pcs_opening_prover", || prove(ctx, request, rng));
                Ok(Some((proof?, started.elapsed().as_secs_f64(), work)))
            }).collect::<Result<Vec<_>, String>>()?
        };
        let mut prepared = Vec::with_capacity(loaded.len());
        for ((request, _, cache_key, cached), generated) in loaded.into_iter().zip(generated) {
            let (opening, store) = match (cached, generated) {
                (Some(opening), None) => (opening, None),
                (None, Some((opening, seconds, work))) => {
                    crate::profiling::merge_work(work);
                    (opening, cache_key.map(|key| (key, seconds)))
                }
                _ => return Err("opening scheduler state mismatch".into()),
            };
            prepared.push((request, opening, store));
        }
        // Even exact cached proofs undergo all cryptographic verification and
        // scalar-relation checks against the current protocol's claims.
        let verified = {
            let _timing = scope(Side::Verifier, "pcs_verify");
            let _details = crate::profiling::suspend();
            prepared.par_iter().map(|(request, opening, _)| {
                let (result, work) = crate::profiling::capture_work(Side::Verifier, "pcs_opening_verifier", || verify(ctx, request, opening));
                result.map(|actual| (actual, work))
            })
                .collect::<Result<Vec<_>, String>>()?
        };
        for ((request, opening, store), (actual, work)) in prepared.into_iter().zip(verified) {
            crate::profiling::merge_work(work);
            if let Some((key, seconds)) = store {
                let _timing = scope(Side::Runtime, "cache_write");
                ctx.cache.put(Kind::Opening, &key, &opening.to_bytes()?, seconds)?;
            }
            seal(ctx, &request, actual)?;
            finish(ctx, request);
        }
    }
    Ok(())
}

fn seal(ctx: &mut Context, request: &Request, actual: Option<Secret>) -> Result<(), String> {
    if let Some(actual) = actual {
        let mut zk = ctx.zk.as_ref().unwrap().borrow_mut();
        let expected = if let Some(name) = &request.pending {
            ctx.sealed.get(name).cloned().ok_or("pending claim is missing its hidden commitment")?
        } else { zk.commit(request.claim.value) };
        zk.equal(&expected, &actual)?;
        ctx.sealed.insert(request.root.clone(), actual);
    }
    Ok(())
}

fn finish(ctx: &mut Context, request: Request) {
    if let Some(pending) = request.pending {
        ctx.pending.remove(&pending);
    }
    ctx.private.remove(&request.destination);
    ctx.origins.remove(&request.destination);
    let value = if request.root == request.destination {
        Value::Scalar(request.claim.value)
    } else {
        Value::Claim(request.claim)
    };
    ctx.public_steps.insert(request.root.clone(), ctx.step);
    ctx.public.insert(request.root, value);
    let committed = ctx.commitments.get_mut(&request.commitment).unwrap();
    committed.opened = true;
    for operand in std::mem::take(&mut committed.operands) {
        ctx.commitments.get_mut(&operand).unwrap().opened = true;
    }
    ctx.report.openings += 1;
}

fn synthetic_opening(ctx: &Context, request: &Request, rng: &mut StdRng) -> HyraxOpening {
    let committed = &ctx.commitments[&request.commitment];
    let key = match &committed.scheme {
        Scheme::General { key, .. } => &key.0,
        Scheme::Binary { key, .. } => &key.0,
        Scheme::Dory { .. } => unreachable!("synthetic verification is Hyrax-only"),
    };
    key.synthetic_opening(rng)
}

struct SyntheticResult {
    valid: bool,
    timing: crate::hyrax::SyntheticVerificationTiming,
    actual: Secret,
}

fn verify_synthetic(ctx: &Context, request: &Request, opening: &HyraxOpening) -> SyntheticResult {
    let committed = &ctx.commitments[&request.commitment];
    let key = match &committed.scheme {
        Scheme::General { key, .. } => &key.0,
        Scheme::Binary { key, .. } => &key.0,
        Scheme::Dory { .. } => unreachable!("synthetic verification is Hyrax-only"),
    };
    let (valid, timing) = key.verify_hidden_synthetic_profiled(
        &committed.state.hyrax().0, &request.claim.point, &opening.proof);
    SyntheticResult {
        valid, timing,
        actual: Secret {
            value: request.claim.value,
            blind: opening.evaluation_blinding,
            commitment: opening.proof[0].com_eval.into(),
            public: false,
        },
    }
}

fn finish_synthetic(ctx: &mut Context, request: Request, result: SyntheticResult) -> Result<(), String> {
    ctx.report.synthetic_pcs_work_s += result.timing.total_s;
    ctx.report.synthetic_pcs_transcript_s += result.timing.transcript_s;
    ctx.report.synthetic_pcs_msm_s += result.timing.msm_s;
    ctx.report.synthetic_failures += usize::from(!result.valid);
    seal(ctx, &request, Some(result.actual))?;
    finish(ctx, request);
    Ok(())
}

pub(super) fn execute(
    ctx: &mut Context,
    name: String,
    expression: Expr,
    destination: String,
) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Open);
    let request = prepare(ctx, name, &expression, destination)?;
    let mut rng = StdRng::from_rng(&mut ctx.prover_rng).map_err(|e| e.to_string())?;
    if ctx.synthetic {
        let started = Instant::now();
        let opening = synthetic_opening(ctx, &request, &mut rng);
        ctx.report.synthetic_generation_s += started.elapsed().as_secs_f64();
        let result = verify_synthetic(ctx, &request, &opening);
        ctx.report.synthetic_pcs_s += result.timing.total_s;
        return finish_synthetic(ctx, request, result);
    }
    real_openings(ctx, vec![request], vec![rng])
}

/// Only batch openings whose points and destinations are already independent.
/// Dependent instructions fall back to ordinary sequential execution.
pub(super) fn try_batch(
    ctx: &mut Context,
    instructions: &[(usize, Instruction)],
) -> Result<bool, String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Open);
    let requests = instructions
        .iter()
        .map(|(_, instruction)| {
            let Instruction::Open {
                commitment,
                point,
                destination,
            } = instruction
            else {
                unreachable!()
            };
            prepare(ctx, commitment.clone(), point, destination.clone())
        })
        .collect::<Result<Vec<_>, _>>();
    let Ok(requests) = requests else {
        return Ok(false);
    };
    let mut roots = HashSet::new();
    if requests.iter().any(|r| !roots.insert(&r.root)) {
        return Ok(false);
    }
    let rngs = requests
        .iter()
        .map(|_| StdRng::from_rng(&mut ctx.prover_rng))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if ctx.synthetic {
        // Complete fake-message preparation before starting any verifier. Only
        // this non-overlapping setup interval is subtracted from elapsed time.
        // Bound live response vectors to the number of workers. Preparation
        // can otherwise retain hundreds of large messages at the same time.
        let width = rayon::current_num_threads().max(1);
        let mut pending = requests.into_iter().zip(rngs).peekable();
        while pending.peek().is_some() {
            let chunk: Vec<_> = pending.by_ref().take(width).collect();
            let started = Instant::now();
            let prepared: Vec<_> = chunk.into_iter().map(|(request, mut rng)| {
                let opening = synthetic_opening(ctx, &request, &mut rng);
                (request, opening)
            }).collect();
            ctx.report.synthetic_generation_s += started.elapsed().as_secs_f64();
            let started = Instant::now();
            let results: Vec<_> = prepared.par_iter()
                .map(|(request, opening)| verify_synthetic(ctx, request, opening)).collect();
            ctx.report.synthetic_pcs_s += started.elapsed().as_secs_f64();
            ctx.report.synthetic_parallel_open_batches += usize::from(prepared.len() > 1);
            for ((request, _opening), result) in prepared.into_iter().zip(results) {
                finish_synthetic(ctx, request, result)?;
            }
        }
        return Ok(true);
    }
    real_openings(ctx, requests, rngs)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::UniformRand;
    use std::sync::Arc;

    #[test]
    fn compact_direct_evaluation_matches_multilinear_folding_for_all_encodings() {
        let mut rng = StdRng::seed_from_u64(807);
        for n in 0..=9 {
            let point = (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>();
            let integers = (0..1usize << n).map(|i| (i * 31 + 7) as u64).collect::<Vec<_>>();
            let field = integers.iter().copied().map(Fr::from).collect::<Vec<_>>();
            let expected = crate::sumcheck::evaluate(field.clone(), &point);
            for values in [Data::Field(Arc::new(field)), Data::U64(Arc::new(integers.clone())),
                Data::U16(Arc::new(integers.iter().map(|v| *v as u16).collect()))] {
                let polynomial = super::super::Polynomial {
                    axes: vec![n], values, linear: Default::default(),
                };
                assert_eq!(evaluate_compact(&polynomial, &point), expected);
            }
        }
    }
}
