//! Compile lambda arithmetic into a field expression. Polynomial calls are
//! projected onto the bound Boolean axis, then authenticated at the final point.
//! Public equality factors are recomputed by the verifier at that point.
use super::{Context, Expr, Polynomial, Value, history, parser::BinaryOp};
use crate::sumcheck::{Claim, bookeeping};
use crate::vector::Vector;
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::{One, Zero};
use rayon::prelude::*;
use std::collections::HashMap;
use crate::zk::{Secret, Session};
use ark_std::UniformRand;
use crate::profiling::{scope, Side};

enum Kernel {
    Constant(Fr),
    Factor(usize),
    Neg(Box<Kernel>),
    Binary(BinaryOp, Box<Kernel>, Box<Kernel>),
}

impl Kernel {
    fn hidden(&self, values: &[Secret], zk: &mut Session) -> Result<Secret, String> {
        Ok(match self {
            Self::Constant(c) => Secret::public(*c),
            Self::Factor(i) => values[*i].clone(),
            Self::Neg(k) => k.hidden(values, zk)?.scale(-Fr::one()),
            Self::Binary(op, a, b) => {
                let (a, b) = (a.hidden(values, zk)?, b.hidden(values, zk)?);
                match op {
                    BinaryOp::Add => a.add(&b),
                    BinaryOp::Sub => a.sub(&b),
                    BinaryOp::Mul => zk.mul(&a, &b)?,
                    _ => unreachable!(),
                }
            }
        })
    }
    fn evaluate(&self, values: &[Fr]) -> Fr {
        match self {
            Self::Constant(c) => *c,
            Self::Factor(i) => values[*i],
            Self::Neg(k) => -k.evaluate(values),
            Self::Binary(op, a, b) => {
                let (a, b) = (a.evaluate(values), b.evaluate(values));
                match op {
                    BinaryOp::Add => a + b,
                    BinaryOp::Sub => a - b,
                    BinaryOp::Mul => a * b,
                    BinaryOp::And | BinaryOp::Shl => unreachable!(),
                }
            }
        }
    }
    fn degree(&self) -> Result<usize, String> {
        match self {
            Self::Constant(_) => Ok(0),
            Self::Factor(_) => Ok(1),
            Self::Neg(k) => k.degree(),
            Self::Binary(BinaryOp::Mul, a, b) => a
                .degree()?
                .checked_add(b.degree()?)
                .ok_or("lambda degree overflow".into()),
            Self::Binary(_, a, b) => Ok(a.degree()?.max(b.degree()?)),
        }
    }
}

struct Factor {
    expression: Expr,
    data: FactorData,
}

enum FactorData {
    Polynomial {
        source: String,
        polynomial: Polynomial,
        // None marks the lambda's bound axis; other axes have public fixed points.
        axes: Vec<Option<Vec<Fr>>>,
        flattened: bool,
    },
    Equality(Vec<Fr>),
    ShiftEquality(Vec<Fr>),
    LimbWeights(usize, usize),
    Permutation {
        seed: u64,
        bits: usize,
        ranks: Vec<u64>,
    },
    Identity,
}

impl Factor {
    fn source(&self) -> Option<&str> {
        match &self.data {
            FactorData::Polynomial { source, .. } => Some(source),
            FactorData::Equality(_)
            | FactorData::ShiftEquality(_)
            | FactorData::LimbWeights(..)
            | FactorData::Permutation { .. }
            | FactorData::Identity => None,
        }
    }
    fn point(&self, bound: &[Fr]) -> Vec<Fr> {
        let FactorData::Polynomial {
            axes, flattened, ..
        } = &self.data
        else {
            return bound.to_vec();
        };
        if *flattened {
            return bound.to_vec();
        }
        axes.iter()
            .flat_map(|axis| axis.as_deref().unwrap_or(bound).iter().copied())
            .collect()
    }
    fn table(&self, bits: usize) -> Vec<Fr> {
        let (polynomial, axes, flattened) = match &self.data {
            FactorData::Polynomial {
                polynomial,
                axes,
                flattened,
                ..
            } => (polynomial, axes, flattened),
            FactorData::Equality(point) => return bookeeping(point),
            FactorData::ShiftEquality(point) => return history::shift_table(point),
            FactorData::LimbWeights(limb_bits, width) => {
                return (0..1 << bits)
                    .map(|i| if i < width / limb_bits {
                        Fr::from(2u64).pow([(limb_bits * i) as u64])
                    } else { Fr::zero() })
                    .collect();
            }
            FactorData::Identity => {
                return (0..1usize << bits).map(|i| Fr::from(i as u64)).collect();
            }
            FactorData::Permutation { ranks, .. } => {
                return ranks.iter().map(|&rank| Fr::from(rank)).collect();
            }
        };
        if axes.iter().all(Option::is_some) {
            let point: Vec<_> = axes
                .iter()
                .flat_map(|p| p.as_ref().unwrap())
                .copied()
                .collect();
            return vec![polynomial.evaluate(&point); 1 << bits];
        }
        if *flattened || (axes.len() == 1 && axes[0].is_none()) {
            return polynomial.table();
        }
        projected_table(polynomial, axes, bits)
    }
    fn public_value(&self, point: &[Fr]) -> Result<Option<Fr>, String> {
        Ok(match &self.data {
            FactorData::Equality(q) => Some(crate::sumcheck::eq(q, point)),
            FactorData::ShiftEquality(q) => Some(history::shift_eq(q, point)?),
            FactorData::LimbWeights(bits, width) => {
                Some(history::limb_weight_for(point, *bits, *width)?)
            }
            FactorData::Identity => Some(point.iter().fold(Fr::zero(), |v, &bit| v + v + bit)),
            FactorData::Permutation { ranks, .. } => {
                Some(history::permutation_value(ranks, point)?)
            }
            FactorData::Polynomial { .. } => None,
        })
    }
}

/// Contract fixed coordinate groups without widening the complete witness.
pub(super) fn projected_table(
    polynomial: &Polynomial,
    axes: &[Option<Vec<Fr>>],
    bits: usize,
) -> Vec<Fr> {
    let _timing = scope(Side::Prover, "projection");
    if axes.len() == 1 && axes[0].is_none() {
        return polynomial.table();
    }
    if axes.len() == 2 && axes[1].is_none() {
        if let Some(q) = &axes[0] {
            if q.iter().all(|r| r.is_zero() || r.is_one()) {
                let row = q
                    .iter()
                    .fold(0usize, |v, r| 2 * v + usize::from(r.is_one()));
                return (0..1usize << bits)
                    .into_par_iter()
                    .map(|i| polynomial.value((row << bits) + i))
                    .collect();
            }
        }
    }
    if polynomial.binary().is_none() && axes.len() == 2 {
        if let Some(q) = &axes[0] {
            return history::contract(polynomial, q).expect("validated history projection");
        }
    }
    let weights: Vec<_> = axes
        .iter()
        .map(|p| p.as_ref().map(|p| bookeeping(p)))
        .collect();
    let mut table = vec![Fr::zero(); 1 << bits];
    if let Some(vector) = polynomial.binary() {
        let bound_axis = axes.iter().position(Option::is_none).unwrap();
        let dimensions: Vec<_> = polynomial
            .axes
            .iter()
            .enumerate()
            .filter_map(|(axis, &bits)| (axis != bound_axis).then_some(bits))
            .collect();
        let fixed: Vec<_> = weights.into_iter().flatten().collect();
        table.par_iter_mut().enumerate().for_each(|(index, value)| {
            vector.visit_slice(bound_axis, index, &mut |other| {
                *value += fixed_weight(&fixed, &dimensions, other);
            });
        });
        return table;
    }
    if axes.len() == 2 {
        let weights = weights[1].as_ref().expect("one bound coordinate group");
        let width = weights.len();
        table.par_iter_mut().enumerate().for_each(|(row, out)| {
            *out = weights
                .iter()
                .enumerate()
                .map(|(column, &weight)| weight * polynomial.value(row * width + column))
                .sum();
        });
        return table;
    }
    // Contract the fixed axes in one pass, without constructing a dense
    // equality table over the entire vector.
    for index in 0..polynomial.len() {
        let value = polynomial.value(index);
        let mut remaining = polynomial.num_vars();
        let (mut coefficient, mut bound) = (Fr::one(), 0);
        for (&n, weight) in polynomial.axes.iter().zip(&weights) {
            remaining -= n;
            let i = (index >> remaining) & ((1usize << n) - 1);
            if let Some(weight) = weight {
                coefficient *= weight[i];
            } else {
                bound = i;
            }
        }
        table[bound] += value * coefficient;
    }
    table
}

/// Equality coefficient at a flat index of the fixed coordinate groups.
/// A single fixed group only needs a table read, preserving binary additions.
pub(super) fn fixed_weight(weights: &[Vec<Fr>], dimensions: &[usize], index: usize) -> Fr {
    if weights.len() == 1 {
        return weights[0][index];
    }
    let mut remaining: usize = dimensions.iter().sum();
    dimensions
        .iter()
        .zip(weights)
        .map(|(&bits, weights)| {
            remaining -= bits;
            weights[(index >> remaining) & ((1usize << bits) - 1)]
        })
        .product()
}

/// Projections of the same binary vector onto one coordinate group share a
/// traversal of its one positions, regardless of the number of groups.
fn factor_tables(factors: &[Factor], bits: usize) -> Vec<Vec<Fr>> {
    let _timing = scope(Side::Prover, "sumcheck_tables");
    let mut tables: Vec<Option<Vec<Fr>>> = (0..factors.len()).map(|_| None).collect();
    let mut projections: HashMap<(&str, usize), Vec<usize>> = HashMap::new();
    for (i, factor) in factors.iter().enumerate() {
        if let FactorData::Polynomial {
            source,
            polynomial,
            axes,
            flattened: false,
        } = &factor.data
        {
            if polynomial.binary().is_some() && axes.iter().any(Option::is_none) {
                let axis = axes.iter().position(Option::is_none).unwrap();
                projections.entry((source, axis)).or_default().push(i);
            }
        }
    }
    for ((_, bound_axis), group) in projections.iter().filter(|(_, group)| group.len() > 1) {
        let FactorData::Polynomial { polynomial, .. } = &factors[group[0]].data else {
            unreachable!()
        };
        let vector = polynomial.binary().unwrap();
        let dimensions: Vec<_> = polynomial
            .axes
            .iter()
            .enumerate()
            .filter_map(|(axis, &bits)| (axis != *bound_axis).then_some(bits))
            .collect();
        let weights: Vec<Vec<Vec<Fr>>> = group
            .iter()
            .map(|&i| {
                let FactorData::Polynomial { axes, .. } = &factors[i].data else {
                    unreachable!()
                };
                axes.iter()
                    .filter_map(Option::as_ref)
                    .map(|point| bookeeping(point))
                    .collect()
            })
            .collect();
        let mut values = vec![Fr::zero(); vector.axis_len(*bound_axis) * group.len()];
        values
            .par_chunks_mut(group.len())
            .enumerate()
            .for_each(|(index, sums)| {
                vector.visit_slice(*bound_axis, index, &mut |other| {
                    for (sum, weights) in sums.iter_mut().zip(&weights) {
                        *sum += fixed_weight(weights, &dimensions, other);
                    }
                });
            });
        for (projection, &factor) in group.iter().enumerate() {
            tables[factor] = Some(
                values
                    .chunks_exact(group.len())
                    .map(|v| v[projection])
                    .collect(),
            );
        }
    }
    tables
        .into_iter()
        .enumerate()
        .map(|(i, table)| table.unwrap_or_else(|| factors[i].table(bits)))
        .collect()
}

fn binary_booleanity(kernel: &Kernel, factors: &[Factor]) -> Option<(usize, usize, bool)> {
    let Kernel::Binary(BinaryOp::Mul, left, right) = kernel else {
        return None;
    };
    let Kernel::Binary(BinaryOp::Mul, a, b) = left.as_ref() else {
        return None;
    };
    let (Kernel::Factor(eq), Kernel::Factor(input)) = (a.as_ref(), b.as_ref()) else {
        return None;
    };
    if factors.len() != 2 || !matches!(factors[*eq].data, FactorData::Equality(_)) {
        return None;
    }
    let FactorData::Polynomial {
        polynomial,
        flattened,
        axes,
        ..
    } = &factors[*input].data
    else {
        return None;
    };
    if polynomial.binary().is_none() || !(*flattened || (axes.len() == 1 && axes[0].is_none())) {
        return None;
    }
    let Kernel::Binary(BinaryOp::Sub, a, b) = right.as_ref() else {
        return None;
    };
    match (a.as_ref(), b.as_ref()) {
        (Kernel::Constant(one), Kernel::Factor(i)) if one.is_one() && i == input => {
            Some((*eq, *input, true))
        }
        (Kernel::Factor(i), Kernel::Constant(one)) if one.is_one() && i == input => {
            Some((*eq, *input, false))
        }
        _ => None,
    }
}

struct Compiler<'a> {
    ctx: &'a Context,
    bound: &'a str,
    bits: Option<usize>,
    factors: Vec<Factor>,
}

impl Compiler<'_> {
    fn dimension(&mut self, bits: usize) -> Result<(), String> {
        if self.bits.is_some_and(|n| n != bits) {
            return Err("lambda variable has inconsistent dimensions".into());
        }
        self.bits = Some(bits);
        Ok(())
    }
    fn uses_bound(&self, expression: &Expr) -> bool {
        expression.uses(self.bound)
    }

    fn compile(&mut self, expression: &Expr) -> Result<Kernel, String> {
        match expression {
            Expr::Unary(_, value) => Ok(Kernel::Neg(Box::new(self.compile(value)?))),
            Expr::Binary(op @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul), a, b) => Ok(
                Kernel::Binary(*op, Box::new(self.compile(a)?), Box::new(self.compile(b)?)),
            ),
            Expr::Call(name, args) if name == "eq" || name == "shift_eq" => {
                if args.len() != 2 || args[1] != Expr::Name(self.bound.into()) {
                    return Err(format!(
                        "sumcheck {name} requires a public point and the lambda parameter"
                    ));
                }
                if self.uses_bound(&args[0]) {
                    return Err("sumcheck eq requires a public fixed point".into());
                }
                if let Some(i) = self
                    .factors
                    .iter()
                    .position(|f| &f.expression == expression)
                {
                    return Ok(Kernel::Factor(i));
                }
                let point = self.ctx.eval(&args[0], false)?.point()?;
                self.dimension(point.len())?;
                // Equal points share one table even when written differently.
                if let Some(i) = self.factors.iter().position(|f| match &f.data {
                    FactorData::Equality(p) if name == "eq" => *p == point,
                    FactorData::ShiftEquality(p) if name == "shift_eq" => *p == point,
                    _ => false,
                }) {
                    return Ok(Kernel::Factor(i));
                }
                let i = self.factors.len();
                self.factors.push(Factor {
                    expression: expression.clone(),
                    data: if name == "eq" {
                        FactorData::Equality(point)
                    } else {
                        FactorData::ShiftEquality(point)
                    },
                });
                Ok(Kernel::Factor(i))
            }
            Expr::Call(name, args) if name == "limb_weights" => {
                if !(2..=3).contains(&args.len())
                    || args[0] != Expr::Name(self.bound.into())
                    || args[1..].iter().any(|arg| self.uses_bound(arg))
                {
                    return Err(
                        "limb_weights requires the lambda parameter and public limb bits".into(),
                    );
                }
                let limb_bits = self.ctx.eval(&args[1], false)?.uint()?;
                let width = if args.len() == 3 {
                    self.ctx.eval(&args[2], false)?.uint()?
                } else {
                    64
                };
                self.dimension(history::limb_dimension_for(limb_bits, width)?)?;
                if let Some(i) = self.factors.iter().position(
                    |f| matches!(f.data, FactorData::LimbWeights(bits, w) if bits == limb_bits && w == width),
                ) {
                    return Ok(Kernel::Factor(i));
                }
                let i = self.factors.len();
                self.factors.push(Factor {
                    expression: expression.clone(),
                    data: FactorData::LimbWeights(limb_bits, width),
                });
                Ok(Kernel::Factor(i))
            }
            Expr::Call(name, args) if name == "permutation" => {
                if args.len() != 3
                    || args[2] != Expr::Name(self.bound.into())
                    || args[..2].iter().any(|arg| self.uses_bound(arg))
                {
                    return Err(
                        "permutation requires public seed, dimension, and lambda parameter".into(),
                    );
                }
                let seed = self.ctx.eval(&args[0], false)?.uint()? as u64;
                let bits = self.ctx.eval(&args[1], false)?.uint()?;
                self.dimension(bits)?;
                if let Some(i) = self.factors.iter().position(|factor| matches!(factor.data, FactorData::Permutation { seed: s, bits: b, .. } if s == seed && b == bits)) {
                    return Ok(Kernel::Factor(i));
                }
                let i = self.factors.len();
                self.factors.push(Factor {
                    expression: expression.clone(),
                    data: FactorData::Permutation {
                        seed,
                        bits,
                        ranks: history::permutation(seed, bits)?,
                    },
                });
                Ok(Kernel::Factor(i))
            }
            Expr::Call(name, args) if name == "id" => {
                if args.as_slice() != [Expr::Name(self.bound.into())] {
                    return Err("id requires the lambda parameter".into());
                }
                if let Some(i) = self
                    .factors
                    .iter()
                    .position(|f| matches!(f.data, FactorData::Identity))
                {
                    return Ok(Kernel::Factor(i));
                }
                let i = self.factors.len();
                self.factors.push(Factor {
                    expression: expression.clone(),
                    data: FactorData::Identity,
                });
                Ok(Kernel::Factor(i))
            }
            Expr::Call(name, args) if self.ctx.polynomials.contains_key(name) => {
                if let Some(i) = self
                    .factors
                    .iter()
                    .position(|f| &f.expression == expression)
                {
                    return Ok(Kernel::Factor(i));
                }
                let polynomial = self.ctx.polynomials[name].clone();
                let flattened = args.len() == 1 && args[0] == Expr::Name(self.bound.into());
                if flattened {
                    self.dimension(polynomial.num_vars())?;
                    let i = self.factors.len();
                    self.factors.push(Factor {
                        expression: expression.clone(),
                        data: FactorData::Polynomial {
                            source: name.clone(),
                            polynomial,
                            axes: vec![None],
                            flattened: true,
                        },
                    });
                    return Ok(Kernel::Factor(i));
                }
                if args.len() != polynomial.axes.len() {
                    return Err("sumcheck polynomial arguments must match declared axes".into());
                }
                let mut axes = Vec::new();
                let mut bound_count = 0;
                for (arg, &bits) in args.iter().zip(&polynomial.axes) {
                    if arg == &Expr::Name(self.bound.into()) {
                        self.dimension(bits)?;
                        axes.push(None);
                        bound_count += 1;
                    } else {
                        if self.uses_bound(arg) {
                            return Err(
                                "lambda parameter must be a direct polynomial-axis argument".into(),
                            );
                        }
                        let point = self.ctx.eval(arg, false)?.point()?;
                        if point.len() != bits {
                            return Err("fixed lambda argument has the wrong dimension".into());
                        }
                        axes.push(Some(point));
                    }
                }
                if bound_count > 1 {
                    return Err(
                        "each polynomial may use the lambda variable on at most one axis".into(),
                    );
                }
                let i = self.factors.len();
                self.factors.push(Factor {
                    expression: expression.clone(),
                    data: FactorData::Polynomial {
                        source: name.clone(),
                        polynomial,
                        axes,
                        flattened: false,
                    },
                });
                Ok(Kernel::Factor(i))
            }
            _ => {
                if self.uses_bound(expression) {
                    return Err("lambda parameter must be a direct polynomial-axis argument".into());
                }
                Ok(Kernel::Constant(
                    self.ctx.eval(expression, false)?.scalar()?,
                ))
            }
        }
    }
}

pub(super) fn execute(
    ctx: &mut Context,
    sum: Expr,
    claims: Vec<String>,
    lambda: Expr,
) -> Result<(), String> {
    let _phase = crate::profiling::phase(crate::profiling::Phase::Sumcheck);
    let compilation = scope(Side::Runtime, "sumcheck_compile");
    super::verifier::require_commitments(ctx)?;
    let Expr::Lambda(parameters, body) = lambda else {
        return Err("sumcheck requires a lambda".into());
    };
    if parameters.len() != 1 {
        return Err("this interpreter supports one vector-valued lambda parameter".into());
    }
    if ctx.has_sealed(&body) {
        return Err("hidden lambda coefficients require a separate committed reduction".into());
    }
    let mut compiler = Compiler {
        ctx,
        bound: &parameters[0],
        bits: None,
        factors: Vec::new(),
    };
    let kernel = compiler.compile(&body)?;
    let bits = compiler
        .bits
        .ok_or("cannot infer the lambda variable's dimension")?;
    let factors = compiler.factors;
    let private_count = factors.iter().filter(|f| f.source().is_some()).count();
    if claims.len() != private_count {
        return Err(format!(
            "lambda needs {} end claims in first-appearance order",
            private_count
        ));
    }
    for (i, name) in claims.iter().enumerate() {
        ctx.fresh(name)?;
        if claims[..i].contains(name) {
            return Err("duplicate sumcheck claim name".into());
        }
    }
    let total = ctx.eval(&sum, false)?.scalar()?;
    drop(compilation);
    let mut hidden_values = None;
    let (point, values) = if let Some(zk) = &ctx.zk {
        let mut running: crate::zk::Linear = ctx.sealed_scalar(&sum)?.into();
        let mut zk = zk.borrow_mut();
        let mut receive = |message: &[Fr], rng: &mut dyn rand::RngCore| {
            let _timing = scope(Side::Verifier, "sumcheck_round");
            let block = zk.block(message);
            let mut sums = vec![Fr::zero(); message.len()];
            sums[0] = Fr::one();
            sums[1] = Fr::one();
            let sum = zk.dot(&block, &sums);
            zk.equal_linear(&sum, &running)?;
            let r = {
                let _timing = scope(Side::Verifier, "sumcheck_challenge");
                Fr::rand(rng)
            };
            let interpolation = scope(Side::Verifier, "sumcheck_interpolation");
            let weights = (0..message.len()).map(|j| {
                let mut basis = vec![Fr::zero(); message.len()];
                basis[j] = Fr::one();
                crate::sumcheck::interpolate(&basis, r)
            }).collect::<Vec<_>>();
            running = zk.dot(&block, &weights);
            drop(interpolation);
            Ok(r)
        };
        let (point, values) = if ctx.synthetic {
            let degree = kernel.degree()?.max(1);
            let mut point = Vec::with_capacity(bits);
            for _ in 0..bits {
                let message: Vec<_> = (0..=degree).map(|_| Fr::rand(&mut ctx.prover_rng)).collect();
                point.push(receive(&message, &mut ctx.verifier_rng)?);
            }
            let values = factors.iter().map(|_| Fr::rand(&mut ctx.prover_rng)).collect();
            (point, values)
        } else if let Some((eq, input, positive)) = binary_booleanity(&kernel, &factors) {
            let FactorData::Equality(q) = &factors[eq].data else { unreachable!() };
            let FactorData::Polynomial { polynomial, .. } = &factors[input].data else { unreachable!() };
            let (point, evaluations) = crate::sumcheck::prove_binary_rounds(
                polynomial.binary().unwrap(), q, total, positive, &mut receive, &mut ctx.verifier_rng)?;
            let mut values = vec![Fr::zero(); factors.len()];
            values[eq] = evaluations[0];
            values[input] = evaluations[1];
            (point, values)
        } else {
            crate::sumcheck::prove_rounds(factor_tables(&factors, bits), kernel.degree()?.max(1), total,
                |values| kernel.evaluate(values), &mut receive, &mut ctx.verifier_rng)?
        };
        drop(receive);
        let secrets = factors.iter().zip(&values).map(|(factor, value)| {
            if factor.source().is_some() { zk.commit(*value) } else { Secret::public(*value) }
        }).collect::<Vec<_>>();
        let terminal = kernel.hidden(&secrets, &mut zk)?;
        zk.equal_linear(&running, &terminal.into())?;
        hidden_values = Some(secrets);
        (point, values)
    } else if let Some((eq, input, positive)) = binary_booleanity(&kernel, &factors)
    {
        let FactorData::Equality(q) = &factors[eq].data else {
            unreachable!()
        };
        let FactorData::Polynomial { polynomial, .. } = &factors[input].data else {
            unreachable!()
        };
        let (point, evaluations) = crate::sumcheck::prove_binary_booleanity(
            polynomial.binary().unwrap(),
            q,
            total,
            positive,
            &mut ctx.verifier_rng,
        )?;
        let mut values = vec![Fr::zero(); factors.len()];
        values[eq] = evaluations[0];
        values[input] = evaluations[1];
        (point, values)
    } else {
        crate::sumcheck::prove_checked(
            factor_tables(&factors, bits),
            kernel.degree()?.max(1),
            total,
            |values| kernel.evaluate(values),
            &mut ctx.verifier_rng,
        )?
    };
    {
        let _timing = scope(Side::Verifier, "sumcheck_terminal");
        for (factor, &value) in factors.iter().zip(&values) {
            if let Some(expected) = factor.public_value(&point)? {
                if value != expected {
                    if ctx.synthetic { ctx.report.synthetic_failures += 1; }
                    else { return Err("public sumcheck factor has an invalid terminal evaluation".into()); }
                }
            }
        }
        ctx.finish_reduction(&sum)?;
    }
    let mut claims = claims.into_iter();
    for (i, (factor, value)) in factors.into_iter().zip(values).enumerate() {
        let Some(source) = factor.source() else {
            continue;
        };
        let name = claims.next().expect("private claim count was checked");
        if let Some(secrets) = &hidden_values {
            ctx.sealed.insert(name.clone(), secrets[i].clone());
        }
        ctx.public.insert(
            name.clone(),
            Value::Claim(Claim {
                point: factor.point(&point),
                value,
            }),
        );
        ctx.pending.insert(name, source.into());
    }
    ctx.challenged = true;
    ctx.report.sumchecks += 1;
    ctx.report.rounds += bits;
    Ok(())
}
