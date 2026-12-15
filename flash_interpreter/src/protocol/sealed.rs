//! Scalar wiring for the joint interpreter. Clear values are prover caches;
//! verifier arithmetic uses Pedersen commitments and product/equality proofs.
use super::{
    parser::{BinaryOp, CompareOp},
    Context, Expr,
};
use crate::zk::Secret;
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::{One, Zero};

impl Context {
    pub(super) fn has_sealed(&self, expression: &Expr) -> bool {
        if self.zk.is_none() {
            return false;
        }
        match expression {
            Expr::Name(name) => self.sealed.contains_key(name),
            Expr::Attribute(base, field) if field == "value" => {
                matches!(base.as_ref(), Expr::Name(name) if self.sealed.contains_key(name))
            }
            Expr::Attribute(_, _) => false,
            Expr::Unary(_, a) => self.has_sealed(a),
            Expr::Binary(_, a, b) => self.has_sealed(a) || self.has_sealed(b),
            Expr::Compare(args, _) | Expr::Call(_, args) | Expr::List(args) => {
                args.iter().any(|a| self.has_sealed(a))
            }
            _ => false,
        }
    }

    pub(super) fn sealed_scalar(&self, expression: &Expr) -> Result<Secret, String> {
        match expression {
            Expr::Name(name) if self.sealed.contains_key(name) => Ok(self.sealed[name].clone()),
            Expr::Attribute(base, field) if field == "value" => {
                if let Expr::Name(name) = base.as_ref() {
                    if let Some(value) = self.sealed.get(name) {
                        return Ok(value.clone());
                    }
                }
                Ok(Secret::public(self.eval(expression, false)?.scalar()?))
            }
            Expr::Unary(_, a) => Ok(self.sealed_scalar(a)?.scale(-Fr::one())),
            Expr::Binary(op, a, b) if self.has_sealed(expression) => {
                let (a, b) = (self.sealed_scalar(a)?, self.sealed_scalar(b)?);
                match op {
                    BinaryOp::Add => Ok(a.add(&b)),
                    BinaryOp::Sub => Ok(a.sub(&b)),
                    BinaryOp::Mul => self.zk.as_ref().unwrap().borrow_mut().mul(&a, &b),
                    _ => Err("hidden scalars support only field arithmetic".into()),
                }
            }
            _ if self.has_sealed(expression) => Err("unsupported use of a hidden scalar".into()),
            _ => Ok(Secret::public(self.eval(expression, false)?.scalar()?)),
        }
    }

    pub(super) fn sealed_assert(&self, expression: &Expr) -> Result<(), String> {
        if let Expr::Binary(BinaryOp::And, a, b) = expression {
            self.sealed_assert(a)?;
            return self.sealed_assert(b);
        }
        if !self.has_sealed(expression) {
            return match self.eval(expression, false)? {
                super::Value::Boolean(true) => Ok(()),
                _ => Err("verifier assertion failed".into()),
            };
        }
        let Expr::Compare(values, ops) = expression else {
            return Err("hidden assertions require equality or inequality".into());
        };
        for (i, op) in ops.iter().enumerate() {
            let (a, b) = (
                self.sealed_scalar(&values[i])?,
                self.sealed_scalar(&values[i + 1])?,
            );
            let mut zk = self.zk.as_ref().unwrap().borrow_mut();
            match op {
                CompareOp::Eq => zk.equal(&a, &b)?,
                CompareOp::Ne => {
                    let difference = a.sub(&b);
                    let inverse = zk.commit(difference.value.inverse().unwrap_or_else(Fr::zero));
                    let unit = zk.mul(&difference, &inverse)?;
                    zk.equal(&unit, &Secret::public(Fr::one()))?;
                }
                _ => return Err("use a range proof for ordering hidden values".into()),
            }
        }
        Ok(())
    }
}
