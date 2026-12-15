use super::{Context, Data, Expr, Linear, Polynomial, Value};
use crate::vector::{DenseVector, SparseVector, Vector};
use crate::profiling::{scope, scope_current, Side};
use ark_bn254::Fr;
use ark_std::One;
use serde::Deserialize;
use std::sync::Arc;

pub(super) fn execute(ctx: &mut Context, name: String, expression: Expr) -> Result<(), String> {
    ctx.fresh(&name)?;
    if let Expr::Call(function, args) = &expression {
        // A staged anchor is allowed between independent subproofs. It must be
        // committed before fresh challenges test it; ordinary inputs stay fixed
        // before the first challenge. This does not authenticate earlier claims.
        if function == "input" || function == "stage_input" {
            if function == "input" && ctx.challenged {
                return Err("input witnesses must be fixed before challenges".into());
            }
            if args.len() != 3 {
                return Err(format!("{function} expects a name, axes, and encoding"));
            }
            let key = ctx.eval(&args[0], false)?;
            let dimensions = ctx.eval(&args[1], false)?;
            let encoding = ctx.eval(&args[2], false)?;
            let encoding = encoding.text()?;
            if !matches!(encoding, "field" | "u64" | "u16" | "binary") {
                return Err("unsupported input encoding".into());
            }
            let Value::List(dimensions) = dimensions else {
                return Err("input axes must be a list".into());
            };
            let axes = dimensions
                .iter()
                .map(Value::uint)
                .collect::<Result<Vec<_>, _>>()?;
            let len = crate::vector::domain_len(&axes)?;
            let key = key.text()?.to_string();
            let values = load_input(ctx, &key, &axes, encoding, len, &name)?;
            ctx.polynomials.insert(
                name.clone(),
                Polynomial {
                    axes,
                    values,
                    linear: Linear {
                        terms: [(name, Fr::one())].into(),
                        ..Linear::default()
                    },
                },
            );
            return Ok(());
        }
        if let Some(poly) = ctx.polynomials.get(function) {
            let points = args
                .iter()
                .map(|arg| ctx.eval(arg, true)?.point())
                .collect::<Result<_, _>>()?;
            ctx.origins
                .insert(name.clone(), (function.clone(), poly.point(points)?));
        }
    }
    let _timing = scope(Side::Prover, "witness_expression");
    let value = ctx.eval(&expression, true)?;
    if let Value::Polynomial(polynomial) = value {
        ctx.polynomials.insert(name, polynomial);
    } else {
        ctx.private.insert(name, value);
    }
    Ok(())
}

pub(super) fn load_input(
    ctx: &mut Context,
    key: &str,
    axes: &[usize],
    encoding: &str,
    len: usize,
    name: &str,
) -> Result<Data, String> {
    let _timing = scope_current("input_load");
    let values = if let Some((old_encoding, values)) = ctx.input_data.get(key) {
        if old_encoding != encoding {
            return Err("an input cannot be reloaded with a different encoding".into());
        }
        values.clone()
    } else {
        let raw = ctx
            .inputs
            .as_object_mut()
            .unwrap()
            .remove(key)
            .ok_or_else(|| format!("missing input {key}"))?;
        let values = load(raw, axes, encoding, len, name)?;
        ctx.input_data
            .insert(key.into(), (encoding.into(), values.clone()));
        values
    };
    if values.len() != len {
        return Err(format!(
            "{name} requires {len} entries, received {}",
            values.len()
        ));
    }
    if let Data::Binary(vector) = values {
        Ok(Data::Binary(if vector.axes() == axes {
            vector
        } else {
            let _timing = scope_current("input_rebind_axes");
            DenseVector::from_packed(axes.to_vec(), vector.packed().to_vec())?
        }))
    } else {
        Ok(values)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packed {
    words: Vec<u64>,
    sparse: Option<Sparse>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Sparse {
    Coordinates {
        offsets: Vec<Vec<usize>>,
        indices: Vec<Vec<u32>>,
    },
    // Read older inputs while keeping the runtime coordinate-agnostic.
    Legacy {
        row_offsets: Vec<usize>,
        columns: Vec<u32>,
        col_offsets: Vec<usize>,
        users: Vec<u32>,
    },
}

fn load(
    raw: serde_json::Value,
    axes: &[usize],
    encoding: &str,
    len: usize,
    name: &str,
) -> Result<Data, String> {
    let _timing = scope_current("input_decode");
    if encoding == "binary" && raw.is_object() {
        let packed: Packed =
            serde_json::from_value(raw).map_err(|e| format!("invalid packed binary input: {e}"))?;
        let _validation = scope_current("input_binary_validate");
        let sparse = packed
            .sparse
            .map(|sparse| {
                let (offsets, indices) = match sparse {
                    Sparse::Coordinates { offsets, indices } => (offsets, indices),
                    Sparse::Legacy {
                        row_offsets,
                        columns,
                        col_offsets,
                        users,
                    } => {
                        if axes.len() != 2 {
                            return Err("legacy sparse input requires two coordinate groups".into());
                        }
                        (vec![row_offsets, col_offsets], vec![columns, users])
                    }
                };
                SparseVector::from_parts(axes.to_vec(), offsets, indices)
            })
            .transpose()?;
        let vector = if sparse.is_some() {
            DenseVector::from_packed_with_sparse(axes.to_vec(), packed.words, sparse)?
        } else {
            DenseVector::from_packed(axes.to_vec(), packed.words)?
        };
        return Ok(Data::Binary(vector));
    }
    let serde_json::Value::Array(values) = raw else {
        return Err("input must be a JSON array or packed binary object".into());
    };
    if values.len() != len {
        return Err(format!(
            "{name} requires {len} entries, received {}",
            values.len()
        ));
    }
    match encoding {
        "binary" => {
            let mut words = vec![0u64; len.div_ceil(64)];
            for (i, value) in values.into_iter().enumerate() {
                let bit = value
                    .as_bool()
                    .or_else(|| value.as_u64().filter(|&n| n <= 1).map(|n| n == 1))
                    .ok_or("binary inputs must contain only zero or one")?;
                if bit {
                    words[i / 64] |= 1 << (i % 64);
                }
            }
            Ok(Data::Binary(DenseVector::from_packed(
                axes.to_vec(),
                words,
            )?))
        }
        "u16" => Ok(Data::U16(Arc::new(
            values
                .into_iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| u16::try_from(n).ok())
                        .ok_or("u16 inputs must be unsigned JSON integers at most 65535")
                })
                .collect::<Result<_, _>>()?,
        ))),
        "u64" => Ok(Data::U64(Arc::new(
            values
                .into_iter()
                .map(|v| {
                    v.as_u64()
                        .ok_or("u64 inputs must be unsigned JSON integers")
                })
                .collect::<Result<_, _>>()?,
        ))),
        _ => Ok(Data::Field(Arc::new(
            values
                .into_iter()
                .map(|v| {
                    if let Some(n) = v.as_u64() {
                        Ok(Fr::from(n))
                    } else if let Some(n) = v.as_i64() {
                        Ok(-Fr::from(n.unsigned_abs()))
                    } else if let Some(n) = v.as_str() {
                        n.parse::<Fr>()
                            .map_err(|_| "invalid decimal field input".to_string())
                    } else {
                        Err("field inputs must be JSON integers or decimal strings".to_string())
                    }
                })
                .collect::<Result<_, _>>()?,
        ))),
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    use crate::profiling;
    use serde_json::json;

    #[test]
    fn compact_input_decoding_inherits_the_public_setup_side() {
        profiling::reset();
        {
            let _setup = scope(Side::Setup, "public_input_test");
            let values = load(json!({"words":[2]}), &[1], "binary", 2, "table").unwrap();
            let Data::Binary(values) = values else { panic!("expected packed binary input"); };
            assert!(!values.bit(0) && values.bit(1));
        }
        let report = profiling::snapshot();
        assert_eq!(report.operations["setup.input_decode"].calls, 1);
        assert_eq!(report.operations["setup.input_binary_validate"].calls, 1);
        assert!(!report.operations.contains_key("prover.input_decode"));
    }
}
