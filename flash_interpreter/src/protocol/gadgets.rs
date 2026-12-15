//! Public loop expansion and an authenticated unsigned range-proof gadget.
//! A range check commits digits before choosing their recomposition points;
//! its acceptance comes from sumchecks, LogUp, and commitment openings.
use super::{
    Context, Data, Expr, Linear, Polynomial, Value, commit, fractional_sumcheck, history, open,
    parser::{self, BinaryOp, Instruction},
    sumcheck, verifier,
};
use ark_bn254::Fr;
use ark_ff::PrimeField;
use ark_std::{One, Zero};
use std::{collections::HashMap, sync::Arc};
use crate::profiling::{scope, Side};

enum Node {
    Line(usize, Instruction),
    Loop {
        line: usize,
        variable: String,
        bound: Expr,
        body: Vec<Node>,
    },
}

/// Loop bounds use prior public integer assignments and public_uint JSON values.
/// Bodies have hygienic local names;
/// lambda parameters remain local to their lambdas and are never substituted.
pub(crate) fn program(
    source: &str,
    inputs: &serde_json::Value,
) -> Result<Vec<(usize, Instruction)>, String> {
    let parsing = scope(Side::Runtime, "protocol_parse");
    let lines: Vec<_> = source
        .lines()
        .enumerate()
        .map(|(i, s)| (i + 1, s))
        .collect();
    let mut cursor = 0;
    let nodes = parse_block(&lines, &mut cursor, false)?;
    drop(parsing);
    let _expansion = scope(Side::Runtime, "gadget_expand");
    let mut out = Vec::new();
    expand(
        &nodes,
        inputs,
        &HashMap::new(),
        &HashMap::new(),
        "",
        &mut out,
    )?;
    Ok(out)
}

fn parse_block(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    nested: bool,
) -> Result<Vec<Node>, String> {
    let mut nodes = Vec::new();
    while let Some(&(line, source)) = lines.get(*cursor) {
        *cursor += 1;
        let text = source.trim();
        if matches!(text, "end" | "endfor") {
            return if nested {
                Ok(nodes)
            } else {
                Err(format!("line {line}: unexpected loop end"))
            };
        }
        if let Some(header) = text.strip_prefix("for ") {
            let header = header.trim_end_matches(':');
            let (variable, range) = header.split_once(" in ").ok_or_else(|| {
                format!("line {line}: expected for name in range(public_integer)")
            })?;
            let variable = variable.trim();
            if variable.is_empty()
                || !variable.chars().enumerate().all(|(i, c)| {
                    c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit())
                })
            {
                return Err(format!("line {line}: invalid loop variable"));
            }
            let Some(bound) = range
                .trim()
                .strip_prefix("range(")
                .and_then(|s| s.strip_suffix(')'))
            else {
                return Err(format!("line {line}: expected range(public_integer)"));
            };
            let bound = parser::expression(bound).map_err(|e| format!("line {line}: {e}"))?;
            let body = parse_block(lines, cursor, true).map_err(|e| {
                if e.starts_with("line ") {
                    e
                } else {
                    format!("line {line}: {e}")
                }
            })?;
            nodes.push(Node::Loop {
                line,
                variable: variable.into(),
                bound,
                body,
            });
        } else {
            let instruction = if let Some(call) = text.strip_prefix("verifier range_check") {
                Some(Instruction::Assert(
                    parser::expression(&format!("range_check{call}"))
                        .map_err(|e| format!("line {line}: {e}"))?,
                ))
            } else {
                parser::line(source).map_err(|e| format!("line {line}: {e}"))?
            };
            if let Some(instruction) = instruction {
                nodes.push(Node::Line(line, instruction));
            }
        }
    }
    if nested {
        Err("unterminated protocol loop".into())
    } else {
        Ok(nodes)
    }
}

fn bound(expression: &Expr, inputs: &serde_json::Value) -> Result<u64, String> {
    let value = match expression {
        Expr::Int(n) => *n,
        Expr::Name(name) => {
            return Err(format!(
                "loop bound {name} must be a previously defined public integer"
            ));
        }
        Expr::Call(name, args) if name == "public_uint" && args.len() == 1 => {
            let Expr::String(key) = &args[0] else {
                return Err("public loop bounds require a literal JSON key".into());
            };
            inputs
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("missing public loop bound {key}"))?
        }
        Expr::Binary(op, a, b) => {
            let (a, b) = (bound(a, inputs)?, bound(b, inputs)?);
            match op {
                BinaryOp::Add => a.checked_add(b),
                BinaryOp::Sub => a.checked_sub(b),
                BinaryOp::Mul => a.checked_mul(b),
                BinaryOp::Shl => u32::try_from(b)
                    .ok()
                    .and_then(|bits| 1u64.checked_shl(bits))
                    .and_then(|scale| a.checked_mul(scale)),
                BinaryOp::And => None,
            }
            .ok_or("public loop bound overflow")?
        }
        _ => return Err("loop bounds require public unsigned integer arithmetic".into()),
    };
    Ok(value)
}

fn definitions(instruction: &Instruction) -> Vec<String> {
    match instruction {
        Instruction::Prover { name, .. }
        | Instruction::Verifier { name, .. }
        | Instruction::Challenge { name, .. } => vec![name.clone()],
        Instruction::Commit { commitment, .. } => vec![commitment.clone()],
        Instruction::Open { destination, .. } => {
            vec![destination.split('.').next().unwrap().into()]
        }
        Instruction::Sumcheck { claims, .. } | Instruction::FractionalSumcheck { claims, .. } => {
            claims.clone()
        }
        Instruction::Assert(_) => Vec::new(),
    }
}

fn expr(value: &Expr, names: &HashMap<String, Expr>) -> Expr {
    match value {
        Expr::Name(name) => names.get(name).cloned().unwrap_or_else(|| value.clone()),
        Expr::Call(name, args) => Expr::Call(
            identifier(name, names),
            args.iter().map(|a| expr(a, names)).collect(),
        ),
        Expr::Attribute(base, field) => Expr::Attribute(Box::new(expr(base, names)), field.clone()),
        Expr::Unary(op, value) => Expr::Unary(*op, Box::new(expr(value, names))),
        Expr::Binary(op, a, b) => {
            Expr::Binary(*op, Box::new(expr(a, names)), Box::new(expr(b, names)))
        }
        Expr::List(values) => Expr::List(values.iter().map(|a| expr(a, names)).collect()),
        Expr::Compare(values, ops) => {
            Expr::Compare(values.iter().map(|a| expr(a, names)).collect(), ops.clone())
        }
        Expr::Lambda(parameters, body) => {
            let mut names = names.clone();
            for parameter in parameters {
                names.remove(parameter);
            }
            Expr::Lambda(parameters.clone(), Box::new(expr(body, &names)))
        }
        Expr::Int(_) | Expr::String(_) => value.clone(),
    }
}

fn identifier(name: &str, names: &HashMap<String, Expr>) -> String {
    match names.get(name) {
        Some(Expr::Name(name)) => name.clone(),
        _ => name.into(),
    }
}

fn instruction(value: &Instruction, names: &HashMap<String, Expr>) -> Instruction {
    let ids = |items: &[String]| items.iter().map(|s| identifier(s, names)).collect();
    let expressions = |items: &[Expr]| items.iter().map(|s| expr(s, names)).collect();
    match value {
        Instruction::Prover { name, value } => Instruction::Prover {
            name: identifier(name, names),
            value: expr(value, names),
        },
        Instruction::Verifier { name, value } => Instruction::Verifier {
            name: identifier(name, names),
            value: expr(value, names),
        },
        Instruction::Challenge { name, dimensions } => Instruction::Challenge {
            name: identifier(name, names),
            dimensions: dimensions.as_ref().map(|d| expr(d, names)),
        },
        Instruction::Assert(value) => Instruction::Assert(expr(value, names)),
        Instruction::Commit {
            commitment,
            polynomial,
        } => Instruction::Commit {
            commitment: identifier(commitment, names),
            polynomial: identifier(polynomial, names),
        },
        Instruction::Open {
            commitment,
            point,
            destination,
        } => {
            let (root, rest) = destination
                .split_once('.')
                .map_or((destination.as_str(), None), |(a, b)| (a, Some(b)));
            let mut destination = identifier(root, names);
            if let Some(rest) = rest {
                destination.push('.');
                destination.push_str(rest);
            }
            Instruction::Open {
                commitment: identifier(commitment, names),
                point: expr(point, names),
                destination,
            }
        }
        Instruction::Sumcheck {
            sum,
            claims,
            lambda,
        } => Instruction::Sumcheck {
            sum: expr(sum, names),
            claims: ids(claims),
            lambda: expr(lambda, names),
        },
        Instruction::FractionalSumcheck {
            claims,
            dimensions,
            numerators,
            denominators,
        } => Instruction::FractionalSumcheck {
            claims: ids(claims),
            dimensions: expressions(dimensions),
            numerators: expressions(numerators),
            denominators: expressions(denominators),
        },
    }
}

fn expand(
    nodes: &[Node],
    inputs: &serde_json::Value,
    names: &HashMap<String, Expr>,
    integers: &HashMap<String, Expr>,
    prefix: &str,
    out: &mut Vec<(usize, Instruction)>,
) -> Result<(), String> {
    let mut names = names.clone();
    let mut integers = integers.clone();
    if !prefix.is_empty() {
        for node in nodes {
            if let Node::Line(_, i) = node {
                for name in definitions(i) {
                    if matches!(names.get(&name), Some(Expr::Int(_))) {
                        return Err(format!("cannot redefine loop variable {name}"));
                    }
                    names.insert(name.clone(), Expr::Name(format!("{prefix}{name}")));
                }
            }
        }
    }
    for node in nodes {
        match node {
            Node::Line(line, i) => {
                if out.len() >= 1_000_000 {
                    return Err("expanded protocol exceeds one million instructions".into());
                }
                let instruction = instruction(i, &names);
                match &instruction {
                    Instruction::Verifier { name, value } => {
                        let value = expr(value, &integers);
                        if bound(&value, inputs).is_ok() {
                            integers.insert(name.clone(), value);
                        } else {
                            integers.remove(name);
                        }
                    }
                    Instruction::Challenge { name, .. } | Instruction::Prover { name, .. } => {
                        integers.remove(name);
                    }
                    _ => {}
                }
                out.push((*line, instruction));
            }
            Node::Loop {
                line,
                variable,
                bound: count,
                body,
            } => {
                let count = bound(&expr(&expr(count, &names), &integers), inputs)
                    .map_err(|e| format!("line {line}: {e}"))?;
                if count > 65_536 {
                    return Err(format!("line {line}: public loop bound exceeds 65536"));
                }
                for i in 0..count {
                    let mut iteration = names.clone();
                    iteration.insert(variable.clone(), Expr::Int(i));
                    expand(
                        body,
                        inputs,
                        &iteration,
                        &integers,
                        &format!("{prefix}__loop_{line}_{variable}_{i}_"),
                        out,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn name(name: &str) -> Expr {
    Expr::Name(name.into())
}
fn attribute(name: &str, field: &str) -> Expr {
    Expr::Attribute(Box::new(Expr::Name(name.into())), field.into())
}
fn call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::Call(name.into(), args)
}
fn binary(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::Binary(op, Box::new(a), Box::new(b))
}

/// Handle only the proof-backed range instruction; all ordinary instructions
/// continue through the normal interpreter.
pub(super) fn execute(ctx: &mut Context, instruction: &Instruction) -> Result<bool, String> {
    let Instruction::Assert(Expr::Call(function, args)) = instruction else {
        return Ok(false);
    };
    if function != "range_check" {
        return Ok(false);
    }
    range_check(ctx, args)?;
    Ok(true)
}

struct Binding {
    constant: Fr,
    terms: Vec<(String, Fr)>,
    prefix: Vec<Fr>,
}

fn binding(ctx: &Context, expression: &Expr, poly: &Polynomial) -> Result<Binding, String> {
    let _timing = scope(Side::Verifier, "range_binding");
    let (source, prefix) = if let Expr::Call(function, args) = expression {
        if function != "contract" || args.len() != 2 {
            return Err("range_check supports committed vectors, linear expressions, or contract(committed_history, point)".into());
        }
        let Value::Polynomial(source) = ctx.eval(&args[0], true)? else {
            return Err("range projection requires a polynomial".into());
        };
        let prefix = ctx.eval(&args[1], false)?.point()?;
        if source.axes.len() != 2 || prefix.len() != source.axes[0] || poly.axes != source.axes[1..]
        {
            return Err("range projection has incompatible coordinate groups".into());
        }
        (source, prefix)
    } else {
        (poly.clone(), Vec::new())
    };
    let exact = ctx
        .commitments
        .iter()
        .filter(|(_, c)| c.polynomial.axes == source.axes && c.polynomial.linear == source.linear)
        .map(|(n, _)| n)
        .min();
    if let Some(commitment) = exact {
        return Ok(Binding {
            constant: Fr::zero(),
            terms: vec![(commitment.clone(), Fr::one())],
            prefix,
        });
    }
    let mut terms = Vec::new();
    for (atom, &weight) in &source.linear.terms {
        let commitment = ctx
            .commitments
            .iter()
            .filter(|(_, c)| {
                c.polynomial.axes == source.axes && c.polynomial.linear.atom() == Some(atom)
            })
            .map(|(n, _)| n)
            .min()
            .ok_or_else(|| format!("range_check needs a commitment to {atom}"))?;
        terms.push((commitment.clone(), weight));
    }
    Ok(Binding {
        constant: source.linear.constant,
        terms,
        prefix,
    })
}

fn insert(ctx: &mut Context, source: String, axes: Vec<usize>, values: Data) -> Result<(), String> {
    ctx.fresh(&source)?;
    ctx.polynomials.insert(
        source.clone(),
        Polynomial {
            axes,
            values,
            linear: Linear {
                terms: [(source, Fr::one())].into(),
                ..Linear::default()
            },
        },
    );
    Ok(())
}

fn range_check(ctx: &mut Context, args: &[Expr]) -> Result<(), String> {
    let _timing = scope(Side::Prover, "range_gadget");
    let [Expr::List(expressions), Expr::List(widths), limb_bits] = args else {
        return Err("range_check expects ([vectors], [unsigned widths], limb_bits)".into());
    };
    if expressions.is_empty() || expressions.len() != widths.len() {
        return Err("range_check requires a nonempty matching vector/width list".into());
    }
    verifier::require_commitments(ctx)?;
    let limb_bits = ctx.eval(limb_bits, false)?.uint()?;
    let prefix = format!("__range_{}_", ctx.step);
    let mut counts = vec![
        0u64;
        1usize
            .checked_shl(limb_bits as u32)
            .filter(|_| matches!(limb_bits, 8 | 16))
            .ok_or("range_check requires 8-bit or 16-bit limbs")?
    ];
    let mut sources = Vec::new();
    for (i, (expression, width)) in expressions.iter().zip(widths).enumerate() {
        let width = ctx.eval(width, false)?.uint()?;
        let digit_bits = history::limb_dimension_for(limb_bits, width)?;
        let digit_count = 1usize << digit_bits;
        let Value::Polynomial(poly) = ctx.eval(expression, true)? else {
            return Err("range_check arguments must be vectors".into());
        };
        let binding = binding(ctx, expression, &poly)?;
        let length = poly
            .len()
            .checked_mul(digit_count)
            .ok_or("range digit length overflow")?;
        let mut digits = Vec::new();
        if !ctx.synthetic {
            let _digits = scope(Side::Prover, "range_digits");
            digits
                .try_reserve_exact(length)
                .map_err(|e| format!("cannot allocate range digits: {e}"))?;
            for index in 0..poly.len() {
                let integer = match poly.values.small(index) {
                    Some(value) => [value, 0, 0, 0],
                    None => poly.value(index).into_bigint().0,
                };
                for digit in 0..digit_count {
                    let shift = digit * limb_bits;
                    let value =
                        ((integer[shift / 64] >> (shift % 64)) & ((1u64 << limb_bits) - 1)) as u16;
                    counts[value as usize] = counts[value as usize]
                        .checked_add(1)
                        .ok_or("range histogram count exceeds u64")?;
                    digits.push(value);
                }
            }
        }
        let source = format!("{prefix}digits_{i}");
        let commitment = format!("{prefix}C_digits_{i}");
        insert(
            ctx,
            source.clone(),
            vec![poly.num_vars(), digit_bits],
            if ctx.synthetic { Data::Synthetic(length) } else { Data::U16(Arc::new(digits)) },
        )?;
        commit::execute(ctx, commitment.clone(), source.clone())?;
        sources.push((
            source,
            commitment,
            binding,
            width,
            poly.num_vars(),
            digit_bits,
        ));
    }
    let count_source = format!("{prefix}counts");
    let count_commitment = format!("{prefix}C_counts");
    insert(
        ctx,
        count_source.clone(),
        vec![limb_bits],
        if ctx.synthetic { Data::Synthetic(counts.len()) } else { Data::U64(Arc::new(counts)) },
    )?;
    commit::execute(ctx, count_commitment.clone(), count_source.clone())?;
    for (i, (source, commitment, binding, width, bits, _)) in sources.iter().enumerate() {
        let q = format!("{prefix}q_{i}");
        verifier::challenge(ctx, q.clone(), Some(Expr::Int(*bits as u64)))?;
        let mut point = binding.prefix.clone();
        point.extend(ctx.public[&q].point()?);
        let full_point = format!("{prefix}full_q_{i}");
        ctx.fresh(&full_point)?;
        ctx.public_steps.insert(full_point.clone(), ctx.step);
        ctx.public.insert(full_point.clone(), Value::Point(point));
        let mut expected = binding.constant;
        let mut hidden_terms = Vec::new();
        for (j, (commitment, weight)) in binding.terms.iter().enumerate() {
            let opening = format!("{prefix}source_{i}_{j}");
            open::execute(ctx, commitment.clone(), name(&full_point), opening.clone())?;
            expected += *weight * ctx.public[&opening].scalar()?;
            if let Some(secret) = ctx.sealed.get(&opening) {
                hidden_terms.push((*weight, secret.clone()));
            }
        }
        let value = format!("{prefix}value_{i}");
        ctx.fresh(&value)?;
        ctx.public_steps.insert(value.clone(), ctx.step);
        ctx.public.insert(value.clone(), Value::Scalar(expected));
        if ctx.zk.is_some() {
            ctx.sealed.insert(value.clone(), crate::zk::Secret::linear(&hidden_terms, binding.constant));
        }
        let claim = format!("{prefix}p_recompose_{i}");
        sumcheck::execute(
            ctx,
            name(&value),
            vec![claim.clone()],
            Expr::Lambda(
                vec!["digit".into()],
                Box::new(binary(
                    BinaryOp::Mul,
                    call(
                        "limb_weights",
                        vec![
                            name("digit"),
                            Expr::Int(limb_bits as u64),
                            Expr::Int(*width as u64),
                        ],
                    ),
                    call(source, vec![name(&q), name("digit")]),
                )),
            ),
        )?;
        ctx.claim_steps.insert(claim.clone(), ctx.step);
        open::execute(
            ctx,
            commitment.clone(),
            attribute(&claim, "point"),
            format!("{prefix}pi_recompose_{i}.value"),
        )?;
    }
    let beta = format!("{prefix}beta");
    verifier::challenge(ctx, beta.clone(), None)?;
    let mut dimensions = Vec::new();
    let mut numerators = Vec::new();
    let mut denominators = Vec::new();
    let mut claims = Vec::new();
    for (i, (source, _, _, _, bits, digit_bits)) in sources.iter().enumerate() {
        dimensions.push(Expr::Int((bits + digit_bits) as u64));
        numerators.push(Expr::Lambda(vec!["k".into()], Box::new(Expr::Int(1))));
        denominators.push(Expr::Lambda(
            vec!["k".into()],
            Box::new(binary(
                BinaryOp::Sub,
                name(&beta),
                call(source, vec![name("k")]),
            )),
        ));
        claims.push(format!("{prefix}p_digits_{i}"));
    }
    dimensions.push(Expr::Int(limb_bits as u64));
    numerators.push(Expr::Lambda(
        vec!["k".into()],
        Box::new(Expr::Unary(
            parser::UnaryOp::Neg,
            Box::new(call(&count_source, vec![name("k")])),
        )),
    ));
    denominators.push(Expr::Lambda(
        vec!["k".into()],
        Box::new(binary(
            BinaryOp::Sub,
            name(&beta),
            call("id", vec![name("k")]),
        )),
    ));
    let count_claim = format!("{prefix}p_counts");
    claims.push(count_claim.clone());
    fractional_sumcheck::execute(ctx, claims.clone(), dimensions, numerators, denominators)?;
    for claim in &claims {
        ctx.claim_steps.insert(claim.clone(), ctx.step);
    }
    for (i, (_, commitment, _, _, _, _)) in sources.iter().enumerate() {
        open::execute(
            ctx,
            commitment.clone(),
            attribute(&claims[i], "point"),
            format!("{prefix}pi_digits_{i}.value"),
        )?;
    }
    open::execute(
        ctx,
        count_commitment,
        attribute(&count_claim, "point"),
        format!("{prefix}pi_counts.value"),
    )?;
    Ok(())
}
