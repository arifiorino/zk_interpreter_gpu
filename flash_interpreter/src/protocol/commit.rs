use super::{Committed, CommittedState, Context, Data, Expr, GeneralKey, Linear, Pcs, Scheme, Value, parser::BinaryOp};
use crate::hyrax::Hyrax;
use crate::hyrax::binary::{BinaryKey, BinaryPolynomial};
use crate::vector::Vector;
use ark_bn254::Fr;
use ark_std::{One, Zero};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) fn execute(ctx: &mut Context, name: String, source: String) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Commit);
    ctx.fresh(&name)?;
    let polynomial = ctx
        .polynomials
        .get(&source)
        .ok_or_else(|| format!("unknown polynomial {source}"))?
        .clone();
    let n = polynomial.num_vars();
    let (scheme, state) = if ctx.pcs == Pcs::Dory {
        let key = dory_key(ctx, n)?;
        let cache_key = commitment_cache_key(ctx, &polynomial, &key.id())?;
        // Dory uses the original compact storage for both commits and openings.
        let state = dory_commit_cached(ctx, &polynomial, &key, cache_key, false)?;
        (Scheme::Dory { key, witness: polynomial.values.clone() }, CommittedState::Dory(state))
    } else if ctx.synthetic {
        let key = general_key(ctx, n);
        let started = std::time::Instant::now();
        let state = key.0.synthetic_commitment(&mut ctx.prover_rng);
        ctx.report.synthetic_generation_s += started.elapsed().as_secs_f64();
        (Scheme::General { key, witness: Data::Synthetic(polynomial.len()) }, CommittedState::Hyrax(state))
    } else if let Some(a) = polynomial.binary() {
        let rows = rows(n, ctx.hyrax_row_offset);
        let _setup = crate::profiling::scope(crate::profiling::Side::Setup, "hyrax_key");
        let key = ctx
            .binary_keys
            .entry(n)
            .or_insert_with(|| Arc::new(BinaryKey::with_rows(n, rows)))
            .clone();
        drop(_setup);
        let witness = std::sync::OnceLock::new();
        let cache_key = commitment_cache_key(ctx, &polynomial, &hyrax_id(n, rows))?;
        let state = if let Some(state) = load_hyrax(ctx, cache_key, rows)? { state } else {
            let started = std::time::Instant::now();
            let packed = witness.get_or_init(|| BinaryPolynomial::from_packed_with_rows(a.len(), a.packed(), rows));
            let state = key.commit(packed, &mut ctx.prover_rng);
            store_hyrax(ctx, cache_key, &state, started.elapsed().as_secs_f64())?;
            state
        };
        ctx.report.binary_commitments += 1;
        (Scheme::Binary { key, witness }, CommittedState::Hyrax(state))
    } else {
        let key = general_key(ctx, n);
        let witness = field_witness(&polynomial);
        let cache_key = commitment_cache_key(ctx, &polynomial, &hyrax_id(n, key.rows()))?;
        let state = if let Some(state) = load_hyrax(ctx, cache_key, key.rows())? { state } else {
        let started = std::time::Instant::now();
        let state = match &witness {
            Data::Field(values) => key.commit(values, &mut ctx.prover_rng),
            Data::U64(values) => key.commit_small(values, &mut ctx.prover_rng),
            Data::U16(values) => key.commit_small(values, &mut ctx.prover_rng),
            Data::Binary(_) => unreachable!("binary vectors use the binary key"),
            Data::Synthetic(_) => unreachable!("synthetic commitments handled separately"),
        };
        store_hyrax(ctx, cache_key, &state, started.elapsed().as_secs_f64())?;
        state
        };
        (Scheme::General { key, witness }, CommittedState::Hyrax(state))
    };
    ctx.commitments.insert(
        name,
        Committed {
            source,
            polynomial,
            scheme,
            state,
            opened: false,
            operands: Vec::new(),
        },
    );
    ctx.report.commitments += 1;
    Ok(())
}

pub(super) fn public(ctx: &mut Context, name: String, expression: &Expr) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Commit);
    ctx.fresh(&name)?;
    if ctx.challenged {
        return Err("public commitments must precede challenges".into());
    }
    let Value::Polynomial(polynomial) = ctx.eval(expression, false)? else {
        return Err("commit_public expects a public vector".into());
    };
    if !polynomial.linear.terms.is_empty() {
        return Err("commit_public cannot expose a private vector".into());
    }
    if ctx.pcs == Pcs::Dory {
        let key = dory_key(ctx, polynomial.num_vars())?;
        let state = key.public_constant(polynomial.linear.constant)?;
        ctx.commitments.insert(name.clone(), Committed {
            source: name, scheme: Scheme::Dory { key, witness: polynomial.values.clone() },
            polynomial, state: CommittedState::Dory(state), opened: true, operands: Vec::new(),
        });
        ctx.report.public_commitments += 1;
        return Ok(());
    }
    let key = general_key(ctx, polynomial.num_vars());
    let state = key.commit_constant(polynomial.linear.constant);
    ctx.commitments.insert(
        name.clone(),
        Committed {
            source: name,
            scheme: Scheme::General {
                key,
                witness: field_witness(&polynomial),
            },
            polynomial,
            state: CommittedState::Hyrax(state),
            opened: true,
            operands: Vec::new(),
        },
    );
    ctx.report.public_commitments += 1;
    Ok(())
}

pub(super) fn is_expression(ctx: &Context, expression: &Expr) -> bool {
    match expression {
        Expr::Name(name) => ctx.commitments.contains_key(name),
        Expr::Binary(_, a, b) => is_expression(ctx, a) || is_expression(ctx, b),
        _ => false,
    }
}

fn coefficients(
    ctx: &Context,
    expression: &Expr,
    scale: Fr,
    terms: &mut BTreeMap<String, Fr>,
) -> Result<(), String> {
    match expression {
        Expr::Name(name) => *terms.entry(name.clone()).or_default() += scale,
        Expr::Binary(BinaryOp::Add | BinaryOp::Sub, a, b) => {
            coefficients(ctx, a, scale, terms)?;
            let sign = if matches!(expression, Expr::Binary(BinaryOp::Sub, _, _)) {
                -scale
            } else {
                scale
            };
            coefficients(ctx, b, sign, terms)?;
        }
        Expr::Binary(BinaryOp::Mul, a, b) if is_expression(ctx, a) && !is_expression(ctx, b) => {
            coefficients(ctx, a, scale * ctx.eval(b, false)?.scalar()?, terms)?
        }
        Expr::Binary(BinaryOp::Mul, a, b) if !is_expression(ctx, a) && is_expression(ctx, b) => {
            coefficients(ctx, b, scale * ctx.eval(a, false)?.scalar()?, terms)?
        }
        _ => {
            return Err(
                "commitment arithmetic supports linear combinations with public coefficients"
                    .into(),
            );
        }
    }
    Ok(())
}

pub(super) fn derive(ctx: &mut Context, name: String, expression: &Expr) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Commit);
    if ctx.has_sealed(expression) {
        return Err("commitment coefficients must be public".into());
    }
    ctx.fresh(&name)?;
    let mut coefficients_by_name = BTreeMap::new();
    coefficients(ctx, expression, Fr::one(), &mut coefficients_by_name)?;
    coefficients_by_name.retain(|_, c| !c.is_zero());
    let first = coefficients_by_name
        .keys()
        .next()
        .and_then(|n| ctx.commitments.get(n))
        .ok_or("derived commitment needs a commitment operand")?;
    if matches!(first.scheme, Scheme::Binary { .. }) {
        return Err("derived commitment arithmetic requires general commitments".into());
    }
    let mut linear = Linear::default();
    let mut terms = Vec::new();
    for (operand, coefficient) in &coefficients_by_name {
        let committed = ctx
            .commitments
            .get(operand)
            .ok_or_else(|| format!("unknown commitment {operand}"))?;
        let compatible = match (&first.scheme, &committed.scheme) {
            (Scheme::General { key: a, .. }, Scheme::General { key: b, .. }) => Arc::ptr_eq(a,b),
            (Scheme::Dory { key: a, .. }, Scheme::Dory { key: b, .. }) => Arc::ptr_eq(a,b),
            _ => false,
        };
        if !compatible || first.polynomial.axes != committed.polynomial.axes {
            return Err("commitment operands have incompatible dimensions or keys".into());
        }
        linear.add_scaled(&committed.polynomial.linear, *coefficient);
        terms.push((&committed.state, *coefficient));
    }
    let mut matches = ctx
        .polynomials
        .iter()
        .filter(|(_, poly)| poly.axes == first.polynomial.axes && poly.linear == linear);
    let (source, polynomial) = matches
        .next()
        .ok_or("no declared vector matches the derived commitment")?;
    if matches.next().is_some() {
        return Err("derived commitment has ambiguous vector aliases".into());
    }
    let (source, polynomial) = (source.clone(), polynomial.clone());
    let operands = coefficients_by_name.keys().cloned().collect();
    let (scheme, state) = match &first.scheme {
        Scheme::General { key, .. } => {
            let terms = terms.iter().map(|(state,c)| (state.hyrax(),*c)).collect::<Vec<_>>();
            (Scheme::General { key: key.clone(), witness: field_witness(&polynomial) },
             CommittedState::Hyrax(key.combine(&terms)))
        }
        Scheme::Dory { key, .. } => {
            let terms = terms.iter().map(|(state,c)| {
                let CommittedState::Dory(state) = state else { unreachable!() };
                (state,*c)
            }).collect::<Vec<_>>();
            (Scheme::Dory { key: key.clone(), witness: polynomial.values.clone() },
             CommittedState::Dory(key.combine(&terms)?))
        }
        _ => unreachable!(),
    };
    ctx.commitments.insert(
        name,
        Committed {
            source,
            scheme,
            polynomial,
            state,
            opened: false,
            operands,
        },
    );
    ctx.report.derived_commitments += 1;
    Ok(())
}

/// Shift the square split without changing the underlying vector domain.
/// Negative offsets trade fewer commitment rows for longer opening responses.
fn rows(n: usize, offset: i32) -> usize {
    1 << ((n / 2) as i32 + offset).clamp(0, n as i32)
}

fn general_key(ctx: &mut Context, n: usize) -> Arc<GeneralKey> {
    general_key_with_rows(ctx, n, rows(n, ctx.hyrax_row_offset))
}

fn general_key_with_rows(ctx: &mut Context, n: usize, rows: usize) -> Arc<GeneralKey> {
    let _timer = crate::profiling::scope(crate::profiling::Side::Setup, "hyrax_key");
    let started = std::time::Instant::now();
    let key = ctx.keys
        .entry((n, rows))
        .or_insert_with(|| Arc::new(GeneralKey::new(n, rows)))
        .clone();
    if ctx.synthetic { ctx.report.synthetic_generation_s += started.elapsed().as_secs_f64(); }
    key
}

/// General-key witnesses keep their compact encoding; only bits are widened.
fn field_witness(polynomial: &super::Polynomial) -> Data {
    match &polynomial.values {
        Data::Binary(_) => Data::Field(Arc::new(polynomial.table())),
        values => values.clone(),
    }
}

pub(super) fn dory_values(values: &Data) -> crate::dory::Values<'_> {
    match values {
        Data::Field(v) => crate::dory::Values::Field(v),
        Data::U64(v) => crate::dory::Values::U64(v),
        Data::U16(v) => crate::dory::Values::U16(v),
        Data::Binary(v) => crate::dory::Values::Binary(v),
        Data::Synthetic(_) => unreachable!("synthetic workloads use Hyrax only"),
    }
}

fn dory_key(ctx: &mut Context, n: usize) -> Result<Arc<crate::dory::Key>, String> {
    let _timer = crate::profiling::scope(crate::profiling::Side::Setup, "dory_key");
    if let Some(key) = ctx.dory_keys.get(&n) { return Ok(key.clone()); }
    let key = Arc::new(crate::dory::Key::new(n)?);
    ctx.dory_keys.insert(n, key.clone());
    Ok(key)
}

fn hyrax_id(n: usize, rows: usize) -> Vec<u8> {
    let mut result = b"hyrax-bn254-transparent-v1".to_vec();
    result.extend_from_slice(&(n as u64).to_le_bytes());
    result.extend_from_slice(&(rows as u64).to_le_bytes());
    result
}

fn commitment_cache_key(ctx: &Context, polynomial: &super::Polynomial, setup: &[u8])
    -> Result<Option<[u8;32]>, String>
{
    use ark_serialize::CanonicalSerialize;
    use crate::cache::Kind;
    if !ctx.cache.enabled(Kind::Commitment) { return Ok(None); }
    let _timer = crate::profiling::scope(crate::profiling::Side::Runtime, "cache_hash");
    let mut hash = ctx.cache.key(b"commitment-v2-chunk-tree");
    hash.update(&(setup.len() as u64).to_le_bytes());
    hash.update(setup);
    hash.update(&[u8::from(ctx.zk.is_some())]);
    hash.update(&(polynomial.num_vars() as u64).to_le_bytes());
    let chunks = match &polynomial.values {
        Data::Field(v) => {
            hash.update(b"field");
            witness_chunks(v, |value, bytes| value.serialize_compressed(bytes).expect("serialize field into memory"))
        }
        Data::U64(v) => { hash.update(b"u64"); witness_chunks(v, |value, bytes| bytes.extend_from_slice(&value.to_le_bytes())) }
        Data::U16(v) => { hash.update(b"u16"); witness_chunks(v, |value, bytes| bytes.extend_from_slice(&value.to_le_bytes())) }
        Data::Binary(v) => { hash.update(b"binary"); witness_chunks(v.packed(), |value, bytes| bytes.extend_from_slice(&value.to_le_bytes())) }
        Data::Synthetic(_) => return Err("synthetic data cannot enter proof caches".into()),
    };
    hash.update(&(chunks.len() as u64).to_le_bytes());
    for chunk in chunks { hash.update(&chunk); }
    Ok(Some(hash.finish()))
}

/// Fixed chunk boundaries keep cache identities independent of thread count.
/// Each worker encodes at most 2 MiB, even for a multi-terabyte witness.
fn witness_chunks<T: Sync>(values: &[T], encode: impl Fn(&T, &mut Vec<u8>) + Sync) -> Vec<[u8;32]> {
    use blake2::{Blake2s256, Digest};
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 16;
    values.par_chunks(CHUNK).enumerate().map(|(index, chunk)| {
        let mut bytes = Vec::with_capacity(chunk.len() * std::mem::size_of::<T>());
        for value in chunk { encode(value, &mut bytes); }
        let mut digest = Blake2s256::new();
        digest.update(b"zk-graphs-witness-chunk-v1");
        digest.update((index as u64).to_le_bytes());
        digest.update((chunk.len() as u64).to_le_bytes());
        digest.update(bytes);
        digest.finalize().into()
    }).collect()
}

fn load_hyrax(ctx: &Context, key: Option<[u8;32]>, rows: usize)
    -> Result<Option<(crate::hyrax::Commitment, crate::hyrax::State)>, String>
{
    let Some(key) = key else { return Ok(None); };
    let _timer = crate::profiling::scope(crate::profiling::Side::Runtime, "cache_read");
    ctx.cache.get(crate::cache::Kind::Commitment, &key)?
        .map(|bytes| crate::hyrax::state_from_bytes(&bytes, rows)).transpose()
}

fn store_hyrax(ctx: &Context, key: Option<[u8;32]>, state: &(crate::hyrax::Commitment, crate::hyrax::State), seconds:f64)
    -> Result<(), String>
{
    let Some(key) = key else { return Ok(()); };
    let _timer = crate::profiling::scope(crate::profiling::Side::Runtime, "cache_write");
    ctx.cache.put(crate::cache::Kind::Commitment, &key, &crate::hyrax::state_to_bytes(state)?, seconds)
}

fn dory_commit_cached(ctx: &mut Context, polynomial: &super::Polynomial, key: &crate::dory::Key, cache_key: Option<[u8;32]>, public_setup: bool)
    -> Result<crate::dory::Committed, String>
{
    if let Some(cache_key) = &cache_key {
        let _timer = crate::profiling::scope(crate::profiling::Side::Runtime, "cache_read");
        if let Some(bytes) = ctx.cache.get(crate::cache::Kind::Commitment, cache_key)? {
            return key.state_from_bytes(&bytes);
        }
    }
    let started = std::time::Instant::now();
    // Public table conversion belongs to the surrounding setup phase rather
    // than private prover work. Keep cache I/O scopes outside this suppression.
    let suppress_private_scopes = public_setup.then(crate::profiling::suspend);
    let state = key.commit(dory_values(&polynomial.values), &mut ctx.prover_rng, ctx.zk.is_some())?;
    drop(suppress_private_scopes);
    let seconds = started.elapsed().as_secs_f64();
    if let Some(cache_key) = &cache_key {
        let _timer = crate::profiling::scope(crate::profiling::Side::Runtime, "cache_write");
        ctx.cache.put(crate::cache::Kind::Commitment, cache_key, &state.to_bytes()?, seconds)?;
    }
    Ok(state)
}

pub(super) fn public_setup(ctx: &mut Context, name: String, args: &[Expr]) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Commit);
    let _timer = crate::profiling::scope(crate::profiling::Side::Setup, "public_table_setup");
    if ctx.challenged || args.len() != 3 {
        return Err(
            "public_commitment requires a setup table, axes, encoding before challenges".into(),
        );
    }
    let key = ctx.eval(&args[0], false)?.text()?.to_string();
    let Value::List(dimensions) = ctx.eval(&args[1], false)? else {
        return Err("public table axes must be a list".into());
    };
    let axes = dimensions
        .iter()
        .map(Value::uint)
        .collect::<Result<Vec<_>, _>>()?;
    let encoding = ctx.eval(&args[2], false)?.text()?.to_string();
    if encoding != "u64" {
        return Err("public setup tables currently require u64 encoding".into());
    }
    let bits: usize = axes.iter().sum();
    if bits >= usize::BITS as usize {
        return Err("public table dimensions exceed addressable memory".into());
    }
    if ctx.synthetic {
        // Persisted public table setups use their canonical square layout;
        // tuning private commitments must not invalidate reusable setup files.
        let imported = general_key_with_rows(ctx, bits, rows(bits, 0));
        let started = std::time::Instant::now();
        let state = imported.0.synthetic_commitment(&mut ctx.prover_rng);
        ctx.report.synthetic_generation_s += started.elapsed().as_secs_f64();
        let polynomial = super::Polynomial {
            axes, values: Data::Synthetic(1usize << bits),
            linear: Linear { terms: [(key.clone(), Fr::one())].into(), ..Linear::default() },
        };
        ctx.commitments.insert(name, Committed {
            source: key, scheme: Scheme::General { key: imported, witness: polynomial.values.clone() },
            polynomial, state: CommittedState::Hyrax(state), opened: false, operands: Vec::new(),
        });
        ctx.report.public_commitments += 1;
        return Ok(());
    }
    // Public tables are committed with the selected PCS. Legacy JSON setups
    // contain Hyrax parameters; Dory recomputes its deterministic commitment
    // from the public table once and can then reuse the benchmark cache.
    if ctx.pcs == Pcs::Dory {
        let values = super::prover::load_input(ctx, &key, &axes, &encoding, 1 << bits, &key)?;
        // Preserve the public table's existing statement anchor when migrating
        // a generated Hyrax setup to Dory. Re-committing unchecked input values
        // would allow a modified table to silently replace the public table.
        let setup = ctx.inputs.get("setup").and_then(|setup| setup.get(&key))
            .ok_or("missing reusable public table setup; generate setup first")?;
        let key_bytes: Vec<u8> = serde_json::from_value(setup.get("key")
            .ok_or("public setup is missing its key")?.clone()).map_err(|e| e.to_string())?;
        let commitment_bytes: Vec<u8> = serde_json::from_value(setup.get("commitment")
            .ok_or("public setup is missing its commitment")?.clone()).map_err(|e| e.to_string())?;
        let legacy_key = GeneralKey::from_bytes(&key_bytes)?;
        if legacy_key.num_vars() != bits || legacy_key.rows() != rows(bits,0) {
            return Err("public setup has incompatible dimensions or layout".into());
        }
        let anchored = legacy_key.public_state_from_bytes(&commitment_bytes)?;
        let Data::U64(public_values) = &values else { return Err("public table must use u64 values".into()); };
        let recomputed = legacy_key.commit_small_unblinded(public_values);
        if GeneralKey::commitment_bytes(&anchored.0)? != GeneralKey::commitment_bytes(&recomputed.0)? {
            return Err("public table does not match its reusable setup commitment".into());
        }
        if let Some(maximum) = ctx.public.get("max_weight") {
            use ark_ff::PrimeField;
            let maximum = maximum.scalar()?.into_bigint();
            if (0..values.len()).any(|i| values.value(i).into_bigint() > maximum) {
                return Err("public weights exceed max_weight".into());
            }
        }
        let polynomial = super::Polynomial { axes, values,
            linear: Linear { terms: [(key.clone(), Fr::one())].into(), ..Linear::default() } };
        let imported = dory_key(ctx, bits)?;
        let cache_key = commitment_cache_key(ctx, &polynomial, &imported.id())?;
        let state = dory_commit_cached(ctx, &polynomial, &imported, cache_key, true)?;
        ctx.commitments.insert(name, Committed {
            source: key, scheme: Scheme::Dory { key: imported, witness: polynomial.values.clone() },
            polynomial, state: CommittedState::Dory(state), opened: false, operands: Vec::new(),
        });
        ctx.report.public_commitments += 1;
        return Ok(());
    }
    let setup = ctx
        .inputs
        .get("setup")
        .and_then(|setup| setup.get(&key))
        .ok_or("missing reusable public table setup; generate setup first")?;
    let key_bytes: Vec<u8> = serde_json::from_value(
        setup
            .get("key")
            .ok_or("public setup is missing its key")?
            .clone(),
    )
    .map_err(|e| e.to_string())?;
    let commitment_bytes: Vec<u8> = serde_json::from_value(
        setup
            .get("commitment")
            .ok_or("public setup is missing its commitment")?
            .clone(),
    )
    .map_err(|e| e.to_string())?;
    // Imported keys must be the transparent key, so the cached key is equal.
    let imported = GeneralKey::from_bytes(&key_bytes)?;
    if imported.num_vars() != bits || imported.rows() != rows(bits, 0) {
        return Err("public setup has incompatible dimensions or layout".into());
    }
    let imported = general_key_with_rows(ctx, bits, rows(bits, 0));
    let state = imported.public_state_from_bytes(&commitment_bytes)?;
    let values = super::prover::load_input(ctx, &key, &axes, &encoding, 1 << bits, &key)?;
    if let Some(maximum) = ctx.public.get("max_weight") {
        let maximum = maximum.scalar()?;
        use ark_ff::PrimeField;
        if (0..values.len()).any(|i| values.value(i).into_bigint() > maximum.into_bigint()) {
            return Err("public weights exceed max_weight".into());
        }
    }
    let polynomial = super::Polynomial {
        axes,
        values,
        linear: Linear {
            terms: [(key.clone(), Fr::one())].into(),
            ..Linear::default()
        },
    };
    ctx.commitments.insert(
        name,
        Committed {
            source: key,
            scheme: Scheme::General {
                key: imported,
                witness: field_witness(&polynomial),
            },
            polynomial,
            state: CommittedState::Hyrax(state),
            opened: false,
            operands: Vec::new(),
        },
    );
    ctx.report.public_commitments += 1;
    Ok(())
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use crate::{generate_data, protocol};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value as Json, json};

    #[test]
    fn cache_fingerprints_bind_chunk_boundaries_and_ignore_worker_count() {
        let values = (0..(1 << 16) + 3).map(|i| i as u64).collect::<Vec<_>>();
        let fingerprint = |values: &[u64], threads| rayon::ThreadPoolBuilder::new()
            .num_threads(threads).build().unwrap().install(||
                witness_chunks(values, |v, out| out.extend_from_slice(&v.to_le_bytes())));
        let first = fingerprint(&values,1);
        assert_eq!(first, fingerprint(&values,4));
        let mut changed = values.clone();
        changed[1 << 16] += 1;
        let second = fingerprint(&changed,2);
        assert_eq!(first[0],second[0]);
        assert_ne!(first[1],second[1]);
        assert_ne!(first,fingerprint(&values[..values.len()-1],2));
    }

    #[test]
    fn hyrax_row_offsets_keep_the_domain_and_clamp_at_valid_boundaries() {
        for n in 0..=40 {
            assert_eq!(rows(n, 0), 1usize << (n / 2));
            for offset in -16..=16 {
                let row_count = rows(n, offset);
                assert!(row_count.is_power_of_two());
                assert!(row_count <= 1usize << n);
                let column_count = (1usize << n) / row_count;
                assert_eq!(row_count * column_count, 1usize << n);
            }
        }
        assert_eq!(rows(8, -2), 4);
        assert_eq!(rows(8, 2), 64);
        assert_eq!(rows(3, -16), 1);
        assert_eq!(rows(3, 16), 8);
    }

    #[test]
    fn hyrax_row_offsets_verify_general_binary_and_canonical_public_setup() {
        rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
            for (proof, source, dimensions, bits, f_bits) in [
                ("kcore", include_str!("../../no_kcore.protocol"), vec![3, 4], None, None),
                ("aat", include_str!("../../aat.protocol"), vec![4, 3, 3], Some(4), None),
                // The public f table and private vertex vectors both have 3 variables:
                // their canonical/tuned keys must coexist without a cache collision.
                ("fraudar", include_str!("../../fraudar.protocol"), vec![3, 3, 4], None, Some(3)),
            ] {
                let mut data = serde_json::to_value(generate_data::build(proof, &dimensions, 2, bits, 8, f_bits).unwrap()).unwrap();
                if proof == "fraudar" {
                    let values = data["f"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>();
                    data["setup"] = json!({"f":generate_data::public_setup(3, &values).unwrap()});
                }
                let metadata = Json::Object(data.as_object().unwrap().iter()
                    .filter(|(_, v)| v.is_number() || v.is_boolean() || v.is_string())
                    .map(|(k, v)| (k.clone(), v.clone())).collect());
                for offset in [-2, 2] {
                    for zero_knowledge in [false, true] {
                        let report = protocol::run_with_options(source, data.clone(),
                            &mut StdRng::seed_from_u64(431), |_, _| {}, zero_knowledge, offset)
                            .unwrap_or_else(|e| panic!("{proof}, offset {offset}, zk={zero_knowledge}: {e}"));
                        assert_eq!(report.synthetic_failures, 0);
                        assert!(report.openings > 0);
                    }
                    let fake = protocol::run_synthetic_with_options(source, metadata.clone(),
                        &mut StdRng::seed_from_u64(432), offset).unwrap();
                    assert!(fake.synthetic_failures > 0);
                }
            }
        });
    }
}
