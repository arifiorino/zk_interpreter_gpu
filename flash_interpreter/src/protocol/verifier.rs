use super::{Context, Expr, Value, commit};
use ark_bn254::Fr;
use ark_std::UniformRand;

/// All declared anchors must be fixed before any reduction samples randomness.
/// Intermediate witnesses are authenticated by subsequent claim reductions.
pub(super) fn require_commitments(ctx: &Context) -> Result<(), String> {
    if ctx
        .required_commitments
        .iter()
        .filter(|source| ctx.polynomials.contains_key(*source))
        .any(|source| {
            !ctx.commitments
                .values()
                .any(|commitment| &commitment.source == source)
        })
    {
        return Err("commit all protocol anchors before sampling challenges".into());
    }
    Ok(())
}

pub(super) fn assign(ctx: &mut Context, name: String, expression: Expr) -> Result<(), String> {
    ctx.fresh(&name)?;
    if let Expr::Call(function, args) = &expression {
        if function == "public_commitment" {
            return commit::public_setup(ctx, name, args);
        }
        if function == "commit_public" {
            if args.len() != 1 {
                return Err("commit_public expects one vector".into());
            }
            return commit::public(ctx, name, &args[0]);
        }
    }
    if commit::is_expression(ctx, &expression) {
        return commit::derive(ctx, name, &expression);
    }
    let value = ctx.eval(&expression, false)?;
    if ctx.has_sealed(&expression) {
        ctx.sealed.insert(name.clone(), ctx.sealed_scalar(&expression)?);
    }
    ctx.public_steps.insert(name.clone(), ctx.step);
    ctx.public.insert(name, value);
    Ok(())
}

pub(super) fn assert(ctx: &mut Context, expression: Expr) -> Result<(), String> {
    if ctx.synthetic && !ctx.has_sealed(&expression) {
        return match ctx.eval(&expression, false)? {
            Value::Boolean(valid) => { ctx.report.synthetic_failures += usize::from(!valid); Ok(()) },
            _ => Err("assert expects a boolean expression".into()),
        };
    }
    if ctx.zk.is_some() { return ctx.sealed_assert(&expression); }
    match ctx.eval(&expression, false)? {
        Value::Boolean(true) => Ok(()),
        Value::Boolean(false) => Err("verifier assertion failed".into()),
        _ => Err("assert expects a boolean expression".into()),
    }
}

pub(super) fn challenge(
    ctx: &mut Context,
    name: String,
    dimensions: Option<Expr>,
) -> Result<(), String> {
    ctx.fresh(&name)?;
    let n = dimensions
        .as_ref()
        .map(|d| ctx.eval(d, false)?.uint())
        .transpose()?
        .unwrap_or(0);
    if n >= usize::BITS as usize {
        return Err("challenge dimension is too large".into());
    }
    require_commitments(ctx)?;
    let value = if dimensions.is_some() {
        Value::Point(crate::sumcheck::point(n, &mut ctx.verifier_rng))
    } else {
        Value::Scalar(Fr::rand(&mut ctx.verifier_rng))
    };
    ctx.challenge_steps.insert(name.clone(), ctx.step);
    ctx.public_steps.insert(name.clone(), ctx.step);
    ctx.public.insert(name, value);
    ctx.challenged = true;
    Ok(())
}
