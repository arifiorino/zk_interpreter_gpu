//! Time contractions and public wiring for batched iterative computations.
use super::{Data, Linear, Polynomial, Value};
use crate::vector::{DenseVector, Vector};
use crate::profiling::{scope, scope_current, Side};
use ark_bn254::Fr;
use ark_ff::{Field, PrimeField};
use ark_std::{One, Zero};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use std::sync::Arc;

/// Public ranks used by RICC's class-balanced sampler. Seeds are detector inputs.
pub(crate) fn permutation(seed: u64, bits: usize) -> Result<Vec<u64>, String> {
    let _timing = scope_current("public_permutation_prepare");
    if bits >= 32 {
        return Err("permutation requires a dimension below 32".into());
    }
    let mut ranks: Vec<_> = (0..1u64 << bits).collect();
    ranks.shuffle(&mut StdRng::seed_from_u64(seed));
    Ok(ranks)
}

pub(crate) fn permutation_value(ranks: &[u64], point: &[Fr]) -> Result<Fr, String> {
    let _timing = scope_current("public_permutation_evaluate");
    if ranks.len() != 1usize << point.len() {
        return Err("permutation point has the wrong dimension".into());
    }
    Ok(crate::sumcheck::bookeeping(point)
        .iter()
        .zip(ranks)
        .map(|(&weight, &rank)| weight * Fr::from(rank))
        .sum())
}

/// Non-cyclic successor wiring: sum_t eq(q,t) eq(s,t+1), excluding overflow.
pub(crate) fn shift_eq(q: &[Fr], s: &[Fr]) -> Result<Fr, String> {
    if q.len() != s.len() {
        return Err("shift equality points have different dimensions".into());
    }
    let (mut no_carry, mut carry) = (Fr::zero(), Fr::one());
    for (&q, &s) in q.iter().zip(s).rev() {
        no_carry =
            no_carry * ((Fr::one() - q) * (Fr::one() - s) + q * s) + carry * (Fr::one() - q) * s;
        carry *= q * (Fr::one() - s);
    }
    Ok(no_carry)
}

pub(super) fn shift_table(q: &[Fr]) -> Vec<Fr> {
    let _timing = scope_current("witness_shift_weights");
    let mut weights = crate::sumcheck::bookeeping(q);
    weights.rotate_right(1);
    weights[0] = Fr::zero();
    weights
}

pub(super) fn limb_dimension_for(limb_bits: usize, width: usize) -> Result<usize, String> {
    if !matches!(limb_bits, 8 | 16) || !matches!(width, 8 | 16 | 32 | 64 | 128 | 136)
        || width < limb_bits || width % limb_bits != 0
    {
        return Err("limb_weights requires 8/16-bit limbs and a supported width (8/16/32/64/128/136) divisible by the limb width".into());
    }
    Ok((width / limb_bits).next_power_of_two().ilog2() as usize)
}

/// MLE of little-endian digit weights, indexed with the usual MSB-first points.
pub(crate) fn limb_weight(point: &[Fr], limb_bits: usize) -> Result<Fr, String> {
    limb_weight_for(point, limb_bits, 64)
}

pub(crate) fn limb_weight_for(point: &[Fr], limb_bits: usize, width: usize) -> Result<Fr, String> {
    let dimension = limb_dimension_for(limb_bits, width)?;
    if point.len() != dimension {
        return Err("limb_weights point has the wrong dimension".into());
    }
    let limbs = width / limb_bits;
    if !limbs.is_power_of_two() {
        // IC1's 136-bit ordering gaps use 17 bytes in a 32-entry MLE.
        // Padding weights MUST be zero: allowing all 32 byte weights would
        // prove a 256-bit range and permit field wraparound instead.
        return Ok(crate::sumcheck::bookeeping(point).into_iter().take(limbs)
            .enumerate().map(|(index, weight)| {
                weight * Fr::from(2u64).pow([(limb_bits * index) as u64])
            }).sum());
    }
    Ok(point
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let exponent = limb_bits * (1 << (dimension - i - 1));
            let weight = Fr::from(2u64).pow([exponent as u64]);
            Fr::one() + r * (weight - Fr::one())
        })
        .product())
}

fn polynomial(value: &Value) -> Result<&Polynomial, String> {
    match value {
        Value::Polynomial(poly) => Ok(poly),
        _ => Err("history computations require polynomial arguments".into()),
    }
}

fn shape(poly: &Polynomial) -> Result<(usize, usize), String> {
    if poly.axes.len() != 2 {
        return Err("history requires [time, vertex] coordinate groups".into());
    }
    let vertices = crate::vector::domain_len(&poly.axes[1..])?;
    if poly.len() != crate::vector::domain_len(&poly.axes)? {
        return Err("history storage does not match its coordinate groups".into());
    }
    Ok((poly.axes[0], vertices))
}

/// Own disjoint vertex blocks while scanning contiguous portions of time rows.
fn contract_weights(poly: &Polynomial, weights: &[Fr], vertices: usize) -> Vec<Fr> {
    let _timing = scope(Side::Prover, "witness_history_matrix_scan");
    let mut values = vec![Fr::zero(); vertices];
    values
        .par_chunks_mut(1024)
        .enumerate()
        .for_each(|(block, out)| {
            let start = block * 1024;
            for (time, &weight) in weights.iter().enumerate() {
                if !weight.is_zero() {
                    let row = time * vertices + start;
                    for (offset, value) in out.iter_mut().enumerate() {
                        *value += weight * poly.value(row + offset);
                    }
                }
            }
        });
    values
}

pub(super) fn contract(poly: &Polynomial, q: &[Fr]) -> Result<Vec<Fr>, String> {
    let _timing = scope(Side::Prover, "witness_history_contraction");
    let (time_bits, vertices) = shape(poly)?;
    if q.len() != time_bits {
        return Err("history contraction point has the wrong dimension".into());
    }
    // Digit reconstruction has millions of score rows but only four/eight
    // output columns. Stream equality blocks instead of allocating all weights.
    if vertices <= 32 && time_bits > 12 {
        let (high, low) = q.split_at(time_bits - 10);
        let weights = crate::sumcheck::bookeeping(low);
        return Ok((0..1usize << high.len())
            .into_par_iter()
            .fold(
                || vec![Fr::zero(); vertices],
                |mut sums, block| {
                    let prefix: Fr = high
                        .iter()
                        .enumerate()
                        .map(|(i, &r)| {
                            if block >> (high.len() - i - 1) & 1 == 1 {
                                r
                            } else {
                                Fr::one() - r
                            }
                        })
                        .product();
                    for (row, &weight) in weights.iter().enumerate() {
                        let weight = prefix * weight;
                        let start = (block * 1024 + row) * vertices;
                        for (column, sum) in sums.iter_mut().enumerate() {
                            *sum += weight * poly.value(start + column);
                        }
                    }
                    sums
                },
            )
            .reduce(
                || vec![Fr::zero(); vertices],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            ));
    }
    Ok(contract_weights(
        poly,
        &crate::sumcheck::bookeeping(q),
        vertices,
    ))
}

fn derived(axes: Vec<usize>, values: Vec<Fr>, identity: String) -> Value {
    derived_data(axes, Data::Field(Arc::new(values)), identity)
}

fn derived_data(axes: Vec<usize>, values: Data, identity: String) -> Value {
    Value::Polynomial(Polynomial {
        axes,
        values,
        // This is an atomic witness, authenticated by explicit protocol reductions.
        linear: Linear {
            terms: [(identity, Fr::one())].into(),
            ..Linear::default()
        },
    })
}

fn boolean_index(point: &[Fr]) -> Option<usize> {
    point.iter().try_fold(0usize, |index, value| {
        if value.is_zero() {
            Some(index << 1)
        } else if value.is_one() {
            Some((index << 1) | 1)
        } else {
            None
        }
    })
}

fn slice_data(
    poly: &Polynomial,
    start: usize,
    length: usize,
    axes: &[usize],
) -> Result<Data, String> {
    let _timing = scope(Side::Prover, "witness_history_slice");
    Ok(match &poly.values {
        Data::Synthetic(_) => Data::Synthetic(length),
        Data::Field(values) => Data::Field(Arc::new(values[start..start + length].to_vec())),
        Data::U64(values) => Data::U64(Arc::new(values[start..start + length].to_vec())),
        Data::U16(values) => Data::U16(Arc::new(values[start..start + length].to_vec())),
        Data::Binary(values) => {
            let mut words = if start % 64 == 0 {
                values.packed()[start / 64..start / 64 + length.div_ceil(64)].to_vec()
            } else {
                vec![values.packed()[start / 64] >> (start % 64)]
            };
            if length % 64 != 0 {
                *words.last_mut().unwrap() &= (1u64 << (length % 64)) - 1;
            }
            Data::Binary(DenseVector::from_packed(axes.to_vec(), words)?)
        }
    })
}

fn contract_data(poly: &Polynomial, q: &[Fr]) -> Result<Data, String> {
    let (time_bits, vertices) = shape(poly)?;
    if q.len() != time_bits {
        return Err("history contraction point has the wrong dimension".into());
    }
    if let Some(row) = boolean_index(q) {
        return slice_data(poly, row * vertices, vertices, &poly.axes[1..]);
    }
    Ok(Data::Field(Arc::new(contract(poly, q)?)))
}

fn gather_native<T: Copy + Send + Sync>(
    source: &[T],
    indices: &Polynomial,
) -> Result<Vec<T>, String> {
    (0..indices.len())
        .into_par_iter()
        .map(|i| Ok(source[index(indices, i, source.len())?]))
        .collect()
}

fn gather_data(source: &Data, indices: &Polynomial) -> Result<Data, String> {
    let _timing = scope(Side::Prover, "witness_gather");
    Ok(match source {
        Data::Synthetic(_) => Data::Synthetic(indices.len()),
        Data::U64(values) => Data::U64(Arc::new(gather_native(values, indices)?)),
        Data::U16(values) => Data::U16(Arc::new(gather_native(values, indices)?)),
        Data::Field(values) => Data::Field(Arc::new(gather_native(values, indices)?)),
        Data::Binary(values) => {
            let words = (0..indices.len().div_ceil(64))
                .into_par_iter()
                .map(|word| {
                    let mut bits = 0u64;
                    for bit in 0..64.min(indices.len() - word * 64) {
                        let i = index(indices, word * 64 + bit, values.len())?;
                        bits |= u64::from(values.bit(i)) << bit;
                    }
                    Ok(bits)
                })
                .collect::<Result<Vec<_>, String>>()?;
            Data::Binary(DenseVector::from_packed(indices.axes.clone(), words)?)
        }
    })
}

fn index(poly: &Polynomial, i: usize, length: usize) -> Result<usize, String> {
    let value = match poly.values.small(i) {
        Some(value) => value,
        None => {
            let limbs = poly.value(i).into_bigint().0;
            if limbs[1..].iter().any(|&limb| limb != 0) {
                return Err("gather index is outside its source domain".into());
            }
            limbs[0]
        }
    };
    let value = usize::try_from(value).map_err(|_| "gather index exceeds usize")?;
    if value >= length {
        return Err("gather index is outside its source domain".into());
    }
    Ok(value)
}

/// Scatter streamed equality blocks, keeping one vertex vector and <=1024 weights.
fn routing_histogram(indices: &Polynomial, z: &[Fr], bits: usize) -> Result<Vec<Fr>, String> {
    let _timing = scope(Side::Prover, "witness_routing_histogram");
    if indices.axes.len() != 1 || z.len() != indices.num_vars() {
        return Err("routing_histogram requires flat indices and a matching edge point".into());
    }
    let vertices = crate::vector::domain_len(&[bits])?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(vertices)
        .map_err(|e| format!("cannot allocate routing histogram: {e}"))?;
    values.resize(vertices, Fr::zero());
    let (high, low) = z.split_at(z.len().saturating_sub(10));
    let weights = crate::sumcheck::bookeeping(low);
    for block in 0..1usize << high.len() {
        let prefix: Fr = high
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                if block >> (high.len() - i - 1) & 1 == 1 {
                    r
                } else {
                    Fr::one() - r
                }
            })
            .product();
        for (offset, &weight) in weights.iter().enumerate() {
            let edge = block * weights.len() + offset;
            values[index(indices, edge, vertices)?] += prefix * weight;
        }
    }
    Ok(values)
}

pub(super) fn evaluate(name: &str, args: &[Value], private: bool) -> Result<Option<Value>, String> {
    let value = match (name, args) {
        ("permutation", [seed, bits, point]) => Value::Scalar(permutation_value(
            &permutation(seed.uint()? as u64, bits.uint()?)?,
            &point.point()?,
        )?),
        ("bit_point", [index, bits]) => {
            let (index, bits) = (index.uint()?, bits.uint()?);
            if bits >= usize::BITS as usize || index >= 1usize << bits {
                return Err("bit_point index or dimension is outside its domain".into());
            }
            Value::Point(
                (0..bits)
                    .rev()
                    .map(|bit| Fr::from((index >> bit & 1) as u64))
                    .collect(),
            )
        }
        ("concat", points) => Value::Point(
            points
                .iter()
                .map(Value::point)
                .collect::<Result<Vec<_>, _>>()?
                .concat(),
        ),
        ("last_eq", [q]) => Value::Scalar(q.point()?.into_iter().product()),
        ("shift_eq", [q, s]) => Value::Scalar(shift_eq(&q.point()?, &s.point()?)?),
        ("limb_weights", [q, limb_bits]) => {
            Value::Scalar(limb_weight(&q.point()?, limb_bits.uint()?)?)
        }
        ("limb_weights", [q, limb_bits, width]) => Value::Scalar(limb_weight_for(
            &q.point()?,
            limb_bits.uint()?,
            width.uint()?,
        )?),
        ("contract", [history, q]) if private => {
            let (history, q) = (polynomial(history)?, q.point()?);
            derived_data(
                history
                    .axes
                    .get(1..)
                    .ok_or("history requires two coordinate groups")?
                    .to_vec(),
                contract_data(history, &q)?,
                format!("contract({:?},{q:?})", history.linear),
            )
        }
        ("contract_next", [history, final_state, q]) if private => {
            let _timing = scope(Side::Prover, "witness_contract_next");
            let (history, final_state, q) =
                (polynomial(history)?, polynomial(final_state)?, q.point()?);
            let (time_bits, vertices) = shape(history)?;
            if q.len() != time_bits
                || final_state.axes != history.axes[1..]
                || final_state.len() != vertices
            {
                return Err(
                    "contract_next history, final state, or point dimensions do not match".into(),
                );
            }
            if let Some(row) = boolean_index(&q) {
                let values = if row + 1 == 1usize << time_bits {
                    final_state.values.clone()
                } else {
                    slice_data(history, (row + 1) * vertices, vertices, &history.axes[1..])?
                };
                return Ok(Some(derived_data(
                    history.axes[1..].to_vec(),
                    values,
                    format!(
                        "contract_next({:?},{:?},{q:?})",
                        history.linear, final_state.linear
                    ),
                )));
            }
            let mut values = contract_weights(history, &shift_table(&q), vertices);
            let last: Fr = q.iter().copied().product();
            values
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, value)| *value += last * final_state.value(i));
            derived(
                history.axes[1..].to_vec(),
                values,
                format!(
                    "contract_next({:?},{:?},{q:?})",
                    history.linear, final_state.linear
                ),
            )
        }
        ("gather", [source, indices]) if private => {
            let (source, indices) = (polynomial(source)?, polynomial(indices)?);
            if source.axes.len() != 1 || indices.axes.len() != 1 {
                return Err("gather requires flat source and index vectors".into());
            }
            derived_data(
                indices.axes.clone(),
                gather_data(&source.values, indices)?,
                format!("gather({:?},{:?})", source.linear, indices.linear),
            )
        }
        ("gather", [history, q, indices]) if private => {
            let (history, q, indices) = (polynomial(history)?, q.point()?, polynomial(indices)?);
            if indices.axes.len() != 1 {
                return Err("gather requires a flat index vector".into());
            }
            let projected = contract_data(history, &q)?;
            derived_data(
                indices.axes.clone(),
                gather_data(&projected, indices)?,
                format!("gather({:?},{q:?},{:?})", history.linear, indices.linear),
            )
        }
        ("indicator", [indices, target]) if private => {
            let _timing = scope(Side::Prover, "witness_indicator");
            let (indices, target) = (polynomial(indices)?, target.scalar()?);
            let integer = target.into_bigint().0;
            let small = integer[1..]
                .iter()
                .all(|&word| word == 0)
                .then_some(integer[0]);
            let words = (0..indices.len().div_ceil(64))
                .into_par_iter()
                .map(|word| {
                    (0..64.min(indices.len() - word * 64)).fold(0u64, |bits, bit| {
                        let index = word * 64 + bit;
                        let equal = match (indices.values.small(index), small) {
                            (Some(a), Some(b)) => a == b,
                            _ => indices.value(index) == target,
                        };
                        bits | (u64::from(equal) << bit)
                    })
                })
                .collect();
            derived_data(
                indices.axes.clone(),
                Data::Binary(DenseVector::from_packed(indices.axes.clone(), words)?),
                format!("indicator({:?},{target:?})", indices.linear),
            )
        }
        ("next", [source, sentinel]) if private => {
            let _timing = scope(Side::Prover, "witness_shift");
            let source = polynomial(source)?;
            if source.axes.len() != 1 {
                return Err("next requires a flat vector".into());
            }
            let sentinel = sentinel.scalar()?;
            let integer = sentinel.into_bigint().0;
            let small = integer[1..]
                .iter()
                .all(|&word| word == 0)
                .then_some(integer[0]);
            let values = match (&source.values, small) {
                (Data::U64(values), Some(last)) => Data::U64(Arc::new(
                    values[1..].iter().copied().chain([last]).collect(),
                )),
                (Data::U16(values), Some(last)) if last <= u16::MAX as u64 => Data::U16(Arc::new(
                    values[1..].iter().copied().chain([last as u16]).collect(),
                )),
                (Data::Binary(values), Some(last)) if last <= 1 => {
                    let packed = values.packed();
                    let mut words: Vec<u64> = packed
                        .iter()
                        .enumerate()
                        .map(|(i, &word)| {
                            (word >> 1) | (packed.get(i + 1).copied().unwrap_or(0) << 63)
                        })
                        .collect();
                    words[(source.len() - 1) / 64] |= last << ((source.len() - 1) % 64);
                    Data::Binary(DenseVector::from_packed(source.axes.clone(), words)?)
                }
                _ => Data::Field(Arc::new(
                    (1..source.len())
                        .map(|i| source.value(i))
                        .chain([sentinel])
                        .collect(),
                )),
            };
            derived_data(
                source.axes.clone(),
                values,
                format!("next({:?},{sentinel:?})", source.linear),
            )
        }
        ("routing_histogram", [indices, z, bits]) if private => {
            let (indices, z, bits) = (polynomial(indices)?, z.point()?, bits.uint()?);
            derived(
                vec![bits],
                routing_histogram(indices, &z, bits)?,
                format!("routing_histogram({:?},{z:?},{bits})", indices.linear),
            )
        }
        (
            "contract" | "contract_next" | "gather" | "routing_histogram" | "indicator" | "next",
            _,
        ) if !private => {
            return Err(format!("verifier cannot call {name}"));
        }
        (
            "bit_point" | "last_eq" | "shift_eq" | "limb_weights" | "contract" | "contract_next"
            | "gather" | "routing_histogram" | "indicator" | "next",
            _,
        ) => {
            return Err(format!("invalid {name} arguments"));
        }
        _ => return Ok(None),
    };
    Ok(Some(value))
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    use crate::profiling;

    fn vector(axes: Vec<usize>, values: Vec<u64>, name: &str) -> Value {
        derived_data(axes, Data::U64(Arc::new(values)), name.to_string())
    }

    #[test]
    fn witness_history_timings_preserve_contractions_gathers_and_routing() {
        profiling::reset();
        {
            let _prover = scope(Side::Prover, "witness_history_test");
            let history = vector(vec![1,1], vec![1,2,3,4], "history");
            let q = Value::Point(vec![Fr::from(2)]);
            let projected = evaluate("contract", &[history,q], true).unwrap().unwrap();
            let source = polynomial(&projected).unwrap();
            assert_eq!((source.value(0), source.value(1)), (Fr::from(5), Fr::from(6)));
            let indices = vector(vec![1], vec![1,0], "indices");
            let gathered = evaluate("gather", &[projected.clone(),indices.clone()], true).unwrap().unwrap();
            let gathered = polynomial(&gathered).unwrap();
            assert_eq!((gathered.value(0), gathered.value(1)), (Fr::from(6), Fr::from(5)));
            let routed = evaluate("routing_histogram", &[
                indices.clone(),Value::Point(vec![Fr::from(3)]),Value::Integer(1u64.into())
            ], true).unwrap().unwrap();
            let routed = polynomial(&routed).unwrap();
            assert_eq!((routed.value(0),routed.value(1)), (Fr::from(3),-Fr::from(2)));
            let indicator = evaluate("indicator", &[indices,Value::Scalar(Fr::zero())], true).unwrap().unwrap();
            let indicator = polynomial(&indicator).unwrap();
            assert_eq!((indicator.value(0),indicator.value(1)), (Fr::zero(),Fr::one()));
            let shifted = evaluate("next", &[projected,Value::Scalar(Fr::from(9))], true).unwrap().unwrap();
            let shifted = polynomial(&shifted).unwrap();
            assert_eq!((shifted.value(0),shifted.value(1)), (Fr::from(6),Fr::from(9)));
        }
        let report = profiling::snapshot();
        for operation in ["witness_history_contraction", "witness_history_matrix_scan",
            "witness_gather", "witness_routing_histogram", "witness_indicator", "witness_shift"] {
            assert_eq!(report.operations[&format!("prover.{operation}")].calls, 1);
        }
    }

    #[test]
    fn public_permutation_work_inherits_its_calling_party() {
        profiling::reset();
        {
            let _verifier = scope(Side::Verifier, "public_permutation_test");
            let ranks = permutation(17,2).unwrap();
            assert_eq!(permutation_value(&ranks,&[Fr::zero(),Fr::zero()]).unwrap(), Fr::from(ranks[0]));
        }
        let report = profiling::snapshot();
        assert_eq!(report.operations["verifier.public_permutation_prepare"].calls, 1);
        assert_eq!(report.operations["verifier.public_permutation_evaluate"].calls, 1);
        assert!(!report.operations.contains_key("prover.public_permutation_prepare"));
    }
}
