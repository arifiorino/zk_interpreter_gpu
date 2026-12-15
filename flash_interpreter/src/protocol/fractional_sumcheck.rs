//! Fraction trees reduce a rational identity to vector evaluation claims.
use super::{
    Context, Data, Value,
    parser::{BinaryOp, Expr},
};
#[allow(dead_code)]
pub(crate) mod gkr;
use crate::sumcheck::Claim;
use crate::zk::Secret;
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::{One, Zero};
use gkr::Fraction;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;
use crate::profiling::{scope, Side};

/// A fixed-axis projection of an original committed polynomial. Different
/// projections of one source remain separate leaves and opening claims.
#[derive(Clone, PartialEq, Eq)]
struct Projection {
    source: String,
    axes: Vec<Option<Vec<Fr>>>,
}

impl Projection {
    fn point(&self, bound: &[Fr]) -> Vec<Fr> {
        self.axes
            .iter()
            .flat_map(|axis| axis.as_deref().unwrap_or(bound).iter().copied())
            .collect()
    }

    fn data(&self, ctx: &Context, bits: usize) -> Data {
        let polynomial = &ctx.polynomials[&self.source];
        if self.axes.len() == 1 && self.axes[0].is_none() {
            polynomial.values.clone()
        } else {
            Data::Field(Arc::new(super::sumcheck::projected_table(
                polynomial, &self.axes, bits,
            )))
        }
    }
}

/// One fraction side: an affine form in the leaf index, public equality
/// tables, and any number of private vectors.
#[derive(Clone, Default)]
struct Affine {
    constant: Fr,
    index: Fr,
    vectors: Vec<(Projection, Fr)>,
    equalities: Vec<(Vec<Fr>, Fr)>,
}

impl Affine {
    fn scalar(value: Fr) -> Self {
        Self {
            constant: value,
            ..Self::default()
        }
    }

    fn scale(mut self, scalar: Fr) -> Self {
        self.constant *= scalar;
        self.index *= scalar;
        let vectors = self.vectors.iter_mut().map(|(_, c)| c);
        vectors
            .chain(self.equalities.iter_mut().map(|(_, c)| c))
            .for_each(|c| *c *= scalar);
        self.prune()
    }

    fn add(mut self, other: Self) -> Self {
        self.constant += other.constant;
        self.index += other.index;
        for (name, coefficient) in other.vectors {
            match self.vectors.iter_mut().find(|(n, _)| *n == name) {
                Some((_, old)) => *old += coefficient,
                None => self.vectors.push((name, coefficient)),
            }
        }
        for (point, coefficient) in other.equalities {
            match self.equalities.iter_mut().find(|(p, _)| *p == point) {
                Some((_, old)) => *old += coefficient,
                None => self.equalities.push((point, coefficient)),
            }
        }
        self.prune()
    }

    fn prune(mut self) -> Self {
        self.vectors
            .retain(|(_, coefficient)| !coefficient.is_zero());
        self.equalities
            .retain(|(_, coefficient)| !coefficient.is_zero());
        self
    }

    fn is_constant(&self) -> bool {
        self.index.is_zero() && self.vectors.is_empty() && self.equalities.is_empty()
    }

    /// The public part of the form at a leaf index (or index point).
    fn public(&self, index: Fr, equality: Fr) -> Fr {
        self.constant + self.index * index + equality
    }

    fn equality_table(&self, bits: usize) -> Option<Vec<Fr>> {
        if self.equalities.is_empty() {
            return None;
        }
        let mut values = vec![Fr::zero(); 1 << bits];
        for (point, coefficient) in &self.equalities {
            values
                .par_iter_mut()
                .zip(crate::sumcheck::bookeeping(point))
                .for_each(|(v, e)| *v += *coefficient * e);
        }
        Some(values)
    }

    fn equality_value(&self, point: &[Fr]) -> Fr {
        self.equalities
            .iter()
            .map(|(q, coefficient)| *coefficient * crate::sumcheck::eq(q, point))
            .sum()
    }

    /// Private vectors and the public equality table, ready for leaf values.
    fn parts(&self, ctx: &Context, bits: usize, cache: &mut Vec<(Projection, Data)>) -> Leaf {
        Leaf {
            equality: self.equality_table(bits),
            vectors: self
                .vectors
                .iter()
                .map(|(projection, c)| {
                    if let Some((_, data)) = cache.iter().find(|(p, _)| p == projection) {
                        return (data.clone(), *c);
                    }
                    let data = projection.data(ctx, bits);
                    cache.push((projection.clone(), data.clone()));
                    (data, *c)
                })
                .collect(),
        }
    }
}

struct Leaf {
    equality: Option<Vec<Fr>>,
    vectors: Vec<(Data, Fr)>,
}

impl Leaf {
    fn value(&self, form: &Affine, i: usize) -> Fr {
        let e = self.equality.as_ref().map_or(Fr::zero(), |e| e[i]);
        self.vectors
            .iter()
            .fold(form.public(Fr::from(i as u64), e), |sum, (data, c)| {
                sum + *c * data.value(i)
            })
    }
}

fn compile(
    ctx: &Context,
    expression: &Expr,
    parameter: &str,
    bits: usize,
) -> Result<Affine, String> {
    if ctx.has_sealed(expression) {
        return Err("fractional lambda coefficients must be public".into());
    }
    match expression {
        Expr::Unary(_, value) => Ok(compile(ctx, value, parameter, bits)?.scale(-Fr::one())),
        Expr::Binary(operator, left, right) => {
            let left = compile(ctx, left, parameter, bits)?;
            let right = compile(ctx, right, parameter, bits)?;
            match operator {
                BinaryOp::Add => Ok(left.add(right)),
                BinaryOp::Sub => Ok(left.add(right.scale(-Fr::one()))),
                BinaryOp::Mul if left.is_constant() => Ok(right.scale(left.constant)),
                BinaryOp::Mul if right.is_constant() => Ok(left.scale(right.constant)),
                _ => Err("fraction leaves must be affine in their bound vector".into()),
            }
        }
        Expr::Call(name, arguments) if name == "eq" => {
            if arguments.len() != 2
                || arguments[1] != Expr::Name(parameter.to_owned())
                || arguments[0].uses(parameter)
            {
                return Err("fraction eq requires a public point and the lambda parameter".into());
            }
            let point = ctx.eval(&arguments[0], false)?.point()?;
            if point.len() != bits {
                return Err("fraction equality point has the wrong dimension".into());
            }
            Ok(Affine {
                equalities: vec![(point, Fr::one())],
                ..Affine::default()
            })
        }
        Expr::Call(name, arguments)
            if name == "id" && arguments.as_slice() == [Expr::Name(parameter.to_owned())] =>
        {
            Ok(Affine {
                index: Fr::one(),
                ..Affine::default()
            })
        }
        Expr::Call(name, arguments) if ctx.polynomials.contains_key(name) => {
            let polynomial = ctx
                .polynomials
                .get(name)
                .ok_or_else(|| format!("unknown fraction polynomial {name}"))?;
            let axes = if arguments.as_slice() == [Expr::Name(parameter.to_owned())] {
                if polynomial.num_vars() != bits {
                    return Err(format!(
                        "fraction polynomial {name} has the wrong dimension"
                    ));
                }
                vec![None]
            } else {
                if arguments.len() != polynomial.axes.len() {
                    return Err("fraction polynomial arguments must match declared axes".into());
                }
                let mut axes = Vec::new();
                let mut bound_count = 0;
                for (argument, &dimension) in arguments.iter().zip(&polynomial.axes) {
                    if argument == &Expr::Name(parameter.to_owned()) {
                        if dimension != bits {
                            return Err(
                                "fraction polynomial bound axis has the wrong dimension".into()
                            );
                        }
                        axes.push(None);
                        bound_count += 1;
                    } else {
                        if argument.uses(parameter) {
                            return Err(
                                "lambda parameter must be a direct polynomial-axis argument".into(),
                            );
                        }
                        let point = ctx.eval(argument, false)?.point()?;
                        if point.len() != dimension {
                            return Err("fixed fraction argument has the wrong dimension".into());
                        }
                        axes.push(Some(point));
                    }
                }
                if bound_count != 1 {
                    return Err(
                        "each fraction polynomial must use the lambda variable on exactly one axis"
                            .into(),
                    );
                }
                axes
            };
            Ok(Affine {
                vectors: vec![(
                    Projection {
                        source: name.clone(),
                        axes,
                    },
                    Fr::one(),
                )],
                ..Affine::default()
            })
        }
        Expr::Int(_) | Expr::Name(_) | Expr::Attribute(_, _) => {
            if expression.uses(parameter) {
                return Err("lambda parameter must be a direct polynomial-axis argument".into());
            }
            Ok(Affine::scalar(ctx.eval(expression, false)?.scalar()?))
        }
        _ => Err("unsupported fractional sumcheck expression".into()),
    }
}

fn lambda(ctx: &Context, expression: &Expr, bits: usize) -> Result<Affine, String> {
    let Expr::Lambda(parameters, body) = expression else {
        return Err("fractional sumcheck requires lambda expressions".into());
    };
    if parameters.len() != 1 {
        return Err("fractional sumcheck lambdas require one vector parameter".into());
    }
    compile(ctx, body, &parameters[0], bits)
}

/// A side's value at a leaf point, counting only vectors with known values.
fn form_value(form: &Affine, index: Fr, point: &[Fr], known: &[(Projection, Fr)]) -> Fr {
    form.vectors.iter().fold(
        form.public(index, form.equality_value(point)),
        |sum, (name, coefficient)| {
            sum + known
                .iter()
                .find(|(k, _)| k == name)
                .map_or(Fr::zero(), |(_, value)| *coefficient * value)
        },
    )
}

pub(super) fn execute(
    ctx: &mut Context,
    claims: Vec<String>,
    dimensions: Vec<Expr>,
    numerators: Vec<Expr>,
    denominators: Vec<Expr>,
) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::FractionalSumcheck);
    super::verifier::require_commitments(ctx)?;
    if dimensions.is_empty()
        || dimensions.len() != numerators.len()
        || dimensions.len() != denominators.len()
    {
        return Err("fractional sumcheck needs equally sized dimension and lambda lists".into());
    }
    let mut names = HashSet::new();
    for name in &claims {
        ctx.fresh(name)?;
        if !names.insert(name) {
            return Err(format!("duplicate fractional sumcheck claim {name}"));
        }
    }
    let mut sides = Vec::new();
    let mut leaves = Vec::new();
    let mut depths = HashSet::new();
    let mut synthetic_depths = Vec::new();
    let mut cache = Vec::new();
    let mut expected_claims = 0;
    for ((dimension, numerator), denominator) in
        dimensions.iter().zip(&numerators).zip(&denominators)
    {
        let bits = ctx.eval(dimension, false)?.uint()?;
        if bits >= usize::BITS as usize || bits >= 63 {
            return Err("fractional sumcheck dimension exceeds the supported range".into());
        }
        let (p, q) = {
            let _compilation = scope(Side::Runtime, "fractional_compile");
            (lambda(ctx, numerator, bits)?, lambda(ctx, denominator, bits)?)
        };
        // Each tree yields one claim per distinct vector, numerator first.
        let mut vectors: Vec<Projection> = Vec::new();
        for (name, _) in p.vectors.iter().chain(&q.vectors) {
            if !vectors.contains(name) {
                vectors.push(name.clone());
            }
        }
        expected_claims += vectors.len();
        if ctx.synthetic {
            synthetic_depths.push(bits);
            sides.push((vectors, p, q));
            depths.insert(bits);
            continue;
        }
        let projection = scope(Side::Prover, "fractional_projection");
        let (p_parts, q_parts) = (
            p.parts(ctx, bits, &mut cache),
            q.parts(ctx, bits, &mut cache),
        );
        drop(projection);
        let leaf_values = scope(Side::Prover, "fractional_leaves");
        leaves.push(
            (0..1usize << bits)
                .into_par_iter()
                .with_min_len(1024)
                .map(|i| Fraction {
                    p: p_parts.value(&p, i),
                    q: q_parts.value(&q, i),
                })
                .collect(),
        );
        drop(leaf_values);
        sides.push((vectors, p, q));
        depths.insert(bits);
    }
    if claims.len() != expected_claims {
        return Err(
            "fractional claims must match private vectors in first-appearance order".into(),
        );
    }
    let (terminal, hidden) = if let Some(zk) = &ctx.zk {
        let result = if ctx.synthetic {
            gkr::synthetic_hidden(&synthetic_depths, &mut ctx.verifier_rng, &mut zk.borrow_mut())?
        } else { gkr::prove_fractional_leaves_hidden(
            leaves, &mut ctx.verifier_rng, &mut zk.borrow_mut(),
        )? };
        let (claims, secrets): (Vec<_>, Vec<_>) = result.into_iter()
            .map(|((p, sp), (q, sq))| ((p, q), (sp, sq))).unzip();
        (claims, Some(secrets))
    } else {
        (gkr::prove_fractional_leaves_checked(leaves, &mut ctx.verifier_rng)?, None)
    };
    let mut claims = claims.into_iter();
    for (tree, ((vectors, p, q), (p_claim, q_claim))) in sides.into_iter().zip(terminal).enumerate() {
        let point = p_claim.point;
        let index = point
            .iter()
            .fold(Fr::zero(), |value, bit| value + value + bit);
        // Within a side, the prover supplies all but one unknown vector value;
        // the last is solved from the side's leaf claim. Both sides are then checked.
        let mut known: Vec<(Projection, Fr)> = Vec::new();
        for (form, claim) in [(&p, p_claim.value), (&q, q_claim.value)] {
            let unknown: Vec<_> = form
                .vectors
                .iter()
                .filter(|(name, _)| known.iter().all(|(k, _)| k != name))
                .collect();
            if let Some(((last, coefficient), supplied)) = unknown.split_last() {
                for (name, _) in supplied {
                    let value = if ctx.synthetic {
                        use ark_std::UniformRand;
                        Fr::rand(&mut ctx.prover_rng)
                    } else if name.axes.len() == 1 && name.axes[0].is_none() {
                        ctx.polynomials[&name.source].evaluate(&point)
                    } else {
                        let data = &cache.iter().find(|(p, _)| p == name).unwrap().1;
                        crate::sumcheck::evaluate(data.table(), &point)
                    };
                    known.push((name.clone(), value));
                }
                let partial = form_value(form, index, &point, &known);
                let inverse = coefficient
                    .inverse()
                    .ok_or("fraction vector has a zero coefficient")?;
                known.push((last.clone(), (claim - partial) * inverse));
            }
        }
        {
            let _timing = scope(Side::Verifier, "fractional_terminal");
            if (form_value(&p, index, &point, &known) != p_claim.value)
                | (form_value(&q, index, &point, &known) != q_claim.value)
            {
                if ctx.synthetic { ctx.report.synthetic_failures += 1; }
                else { return Err("fractional sumcheck public terminal expression mismatch".into()); }
            }
        }
        let hidden_known = if let Some(hidden) = &hidden {
            let mut zk = ctx.zk.as_ref().unwrap().borrow_mut();
            let secrets: Vec<_> = known.iter().map(|(projection, value)|
                (projection.clone(), zk.commit(*value))).collect();
            for (form, claim) in [(&p, &hidden[tree].0), (&q, &hidden[tree].1)] {
                let terms: Vec<_> = form.vectors.iter().map(|(projection, coefficient)| {
                    (*coefficient, secrets.iter().find(|(p, _)| p == projection).unwrap().1.clone())
                }).collect();
                let expected = Secret::linear(&terms, form.public(index, form.equality_value(&point)));
                zk.equal(&expected, claim)?;
            }
            Some(secrets)
        } else { None };
        for projection in vectors {
            let value = known.iter().find(|(p, _)| *p == projection).unwrap().1;
            let name = claims.next().unwrap();
            if let Some(secrets) = &hidden_known {
                ctx.sealed.insert(name.clone(), secrets.iter()
                    .find(|(p, _)| *p == projection).unwrap().1.clone());
            }
            ctx.pending.insert(name.clone(), projection.source.clone());
            ctx.public.insert(
                name,
                Value::Claim(Claim {
                    point: projection.point(&point),
                    value,
                }),
            );
        }
    }
    ctx.challenged = true;
    ctx.report.fractional_sumchecks += 1;
    ctx.report.rounds += depths.into_iter().map(|n| n * (n + 5) / 2).sum::<usize>();
    Ok(())
}
