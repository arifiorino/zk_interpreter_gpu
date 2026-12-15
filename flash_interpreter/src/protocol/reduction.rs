//! Rules for retiring parent claims when a sumcheck combines them.
use super::{Context, Expr, Value, parser::BinaryOp};
use ark_bn254::Fr;
use ark_std::{One, Zero};
use std::collections::BTreeMap;
use crate::profiling::{scope, Side};

fn claim_value(expression: &Expr) -> Option<&str> {
    match expression {
        Expr::Attribute(base, field) if field == "value" => match base.as_ref() {
            Expr::Name(name) => Some(name),
            _ => None,
        },
        _ => None,
    }
}

struct Parent {
    coefficient: Fr,
    mixer: Option<String>,
    fixed_at: usize,
}

fn has_parent(ctx: &Context, expression: &Expr) -> bool {
    if claim_value(expression).is_some_and(|name| ctx.pending.contains_key(name)) {
        return true;
    }
    match expression {
        Expr::Binary(_, a, b) => has_parent(ctx, a) || has_parent(ctx, b),
        _ => false,
    }
}

fn scalar_age(ctx: &Context, expression: &Expr) -> usize {
    match expression {
        Expr::Name(name) => ctx
            .public_steps
            .get(name)
            .or_else(|| ctx.claim_steps.get(name))
            .copied()
            .unwrap_or(0),
        Expr::Attribute(base, _) | Expr::Unary(_, base) => scalar_age(ctx, base),
        Expr::Binary(_, a, b) => scalar_age(ctx, a).max(scalar_age(ctx, b)),
        Expr::Call(_, args) => args
            .iter()
            .map(|arg| scalar_age(ctx, arg))
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}
fn parents(
    ctx: &Context,
    expression: &Expr,
    scale: Fr,
    mixer: Option<String>,
    fixed_at: usize,
    terms: &mut BTreeMap<String, Parent>,
) -> Result<(), String> {
    if let Some(name) = claim_value(expression).filter(|name| ctx.pending.contains_key(*name)) {
        if terms
            .insert(
                name.into(),
                Parent {
                    coefficient: scale,
                    mixer,
                    fixed_at,
                },
            )
            .is_some()
        {
            return Err("each parent claim must occur once in a reduction".into());
        }
        return Ok(());
    }
    match expression {
        Expr::Binary(BinaryOp::Add, a, b) => {
            parents(ctx, a, scale, mixer.clone(), fixed_at, terms)?;
            parents(ctx, b, scale, mixer, fixed_at, terms)
        }
        Expr::Binary(BinaryOp::Sub, a, b) => {
            parents(ctx, a, scale, mixer.clone(), fixed_at, terms)?;
            parents(ctx, b, -scale, mixer, fixed_at, terms)
        }
        Expr::Binary(BinaryOp::Mul, a, b) => {
            let (parent, coefficient) = match (has_parent(ctx, a), has_parent(ctx, b)) {
                (true, false) => (a.as_ref(), b.as_ref()),
                (false, true) => (b.as_ref(), a.as_ref()),
                (false, false) => return Ok(()),
                _ => return Err("parent claims must enter a reduction linearly".into()),
            };
            let (mixer, age) = if let Expr::Name(name) = coefficient {
                if ctx.challenge_steps.contains_key(name) {
                    if mixer.is_some() {
                        return Err("parent coefficient must use one verifier scalar".into());
                    }
                    (Some(name.clone()), fixed_at)
                } else {
                    (mixer, fixed_at.max(scalar_age(ctx, coefficient)))
                }
            } else {
                (mixer, fixed_at.max(scalar_age(ctx, coefficient)))
            };
            parents(
                ctx,
                parent,
                scale * ctx.eval(coefficient, false)?.scalar()?,
                mixer,
                age,
                terms,
            )
        }
        _ => {
            ctx.eval(expression, false)?.scalar()?;
            Ok(())
        }
    }
}

pub(super) fn finish_reduction(ctx: &mut Context, sum: &Expr) -> Result<(), String> {
    let _timing = scope(Side::Verifier, "reduction_authentication");
    let mut terms = BTreeMap::new();
    parents(ctx, sum, Fr::one(), None, 0, &mut terms)?;
    if terms.values().any(|parent| parent.coefficient.is_zero()) {
        return Err("zero coefficients cannot authenticate parent claims".into());
    }
    if terms.len() > 1 {
        let last = terms
            .keys()
            .map(|name| ctx.claim_steps[name])
            .max()
            .unwrap();
        let mut fixed = 0;
        let mut mixers = std::collections::HashSet::new();
        for parent in terms.values() {
            if parent.fixed_at > last {
                return Err("fixed parent coefficients must precede the claims".into());
            }
            match parent
                .mixer
                .as_ref()
                .filter(|name| ctx.challenge_steps[*name] > last)
            {
                Some(name) if mixers.insert(name) => {}
                Some(_) => {
                    return Err(
                        "use independent fresh coefficients for different parent claims".into(),
                    );
                }
                None => fixed += 1,
            }
        }
        if fixed > 1 {
            return Err("combine parent claims using independent fresh verifier challenges".into());
        }
    }
    for name in terms.keys() {
        let Value::Claim(claim) = &ctx.public[name] else {
            return Err("reduction parent is not an evaluation claim".into());
        };
        if claim.point.len() != ctx.polynomials[&ctx.pending[name]].num_vars() {
            return Err("reduction parent has the wrong dimension".into());
        }
    }
    for name in terms.keys() {
        ctx.pending.remove(name);
    }
    Ok(())
}
