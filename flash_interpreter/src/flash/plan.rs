//! Lower the supported sequence of DSL operations to the native product proof.
//! Every instruction must be consumed, including each terminal opening and the
//! equality between the opened output and the verifier's public first product.
use crate::protocol::parser::{self, Expr, Instruction};
use std::collections::{HashMap, HashSet};

#[derive(Debug, PartialEq)]
pub(super) struct Product {
    pub exponent: String,
    pub first: String,
    pub rows: [String; 3],
}

struct Program<'a> {
    lines: std::iter::Enumerate<std::str::Lines<'a>>,
    line: usize,
    symbols: HashSet<String>,
}

impl Program<'_> {
    fn next(&mut self) -> Result<Option<Instruction>, String> {
        for (offset, text) in self.lines.by_ref() {
            self.line = offset + 1;
            if let Some(instruction) = parser::line(text)? {
                return Ok(Some(instruction));
            }
        }
        Ok(None)
    }

    fn instruction(&mut self) -> Result<Instruction, String> {
        self.next()?
            .ok_or_else(|| "incomplete multiplication protocol".into())
    }

    fn bind(&mut self, name: &str) -> Result<(), String> {
        // Native lowering treats these calls as builtins in all scopes.
        if name.contains('.')
            || matches!(name, "bit_point" | "input" | "eq" | "public_uint")
            || !self.symbols.insert(name.to_owned())
        {
            return Err(format!("invalid or duplicate binding {name:?}"));
        }
        Ok(())
    }

    fn public_uint(&mut self) -> Result<(String, String), String> {
        if let Instruction::Verifier {
            name,
            value: Expr::Call(op, args),
        } = self.instruction()?
        {
            if let ("public_uint", [Expr::String(key)]) = (op.as_str(), args.as_slice()) {
                self.bind(&name)?;
                return Ok((name, key.clone()));
            }
        }
        Err("expected a verifier public_uint input".into())
    }

    fn assertion(&mut self, predicate: &str) -> Result<(), String> {
        if self.instruction()? == Instruction::Assert(parser::expression(predicate)?) {
            Ok(())
        } else {
            Err(format!("expected verifier assertion {predicate}"))
        }
    }

    fn row(&mut self, dim: &str) -> Result<(String, String), String> {
        if let Instruction::Prover {
            name,
            value: Expr::Call(op, args),
        } = self.instruction()?
        {
            if let ("input", [Expr::String(key), Expr::List(axes), Expr::String(ty)]) =
                (op.as_str(), args.as_slice())
            {
                if matches!(axes.as_slice(), [Expr::Name(axis)] if axis == dim) && ty == "field" {
                    self.bind(&name)?;
                    return Ok((name, key.clone()));
                }
            }
        }
        Err(format!(
            "expected a one-dimensional field input with axis {dim}"
        ))
    }

    fn opening(
        &mut self,
        expected_commitment: &str,
        at: &str,
        claim: bool,
    ) -> Result<String, String> {
        let Instruction::Open {
            commitment,
            point,
            destination,
        } = self.instruction()?
        else {
            return Err("expected a commitment opening".into());
        };
        if commitment != expected_commitment || point != parser::expression(at)? {
            return Err(format!("expected opening of {expected_commitment} at {at}"));
        }
        let output = if claim {
            destination
                .strip_suffix(".value")
                .ok_or("expected a claim value destination")?
        } else {
            &destination
        };
        self.bind(output)?;
        Ok(output.to_owned())
    }

    fn lower(&mut self) -> Result<Product, String> {
        let (n, exponent) = self.public_uint()?;
        let (public_first, first) = self.public_uint()?;
        self.assertion(&format!("0 <= {n} < 32"))?;
        let [(a, a_key), (b, b_key), (c, c_key)] = [self.row(&n)?, self.row(&n)?, self.row(&n)?];
        if [&exponent, &first, &a_key, &b_key, &c_key]
            .into_iter()
            .collect::<HashSet<_>>()
            .len()
            != 5
        {
            return Err(
                "expected distinct JSON keys for the public inputs and three witness rows".into(),
            );
        }
        let mut committed = HashMap::new();
        for _ in 0..3 {
            let Instruction::Commit {
                commitment,
                polynomial,
            } = self.instruction()?
            else {
                return Err("expected commitments to the three witness rows".into());
            };
            if ![&a, &b, &c].contains(&&polynomial) || committed.contains_key(&polynomial) {
                return Err(format!("unexpected commitment to row {polynomial}"));
            }
            self.bind(&commitment)?;
            committed.insert(polynomial, commitment);
        }
        let Instruction::Challenge {
            name: q,
            dimensions: Some(Expr::Name(axis)),
        } = self.instruction()?
        else {
            return Err("expected a verifier challenge point".into());
        };
        if axis != n {
            return Err("challenge point has the wrong dimension".into());
        }
        self.bind(&q)?;
        let Instruction::Sumcheck {
            sum: Expr::Int(0),
            claims,
            lambda: Expr::Lambda(index, body),
        } = self.instruction()?
        else {
            return Err("expected a zero-sum multiplication check".into());
        };
        let [i] = index.as_slice() else {
            return Err("expected one sumcheck variable".into());
        };
        self.bind(i)?;
        let residual = format!("eq({q},{i}) * ({a}({i}) * {b}({i}) - {c}({i}))");
        if *body != parser::expression(&residual)? || claims.len() != 3 {
            return Err(format!("expected three terminal claims for {residual}"));
        }
        for claim in &claims {
            self.bind(claim)?;
        }
        for (row, claim) in [&a, &b, &c].into_iter().zip(claims) {
            self.opening(&committed[row], &format!("{claim}.point"), true)?;
        }
        let opened = self.opening(&committed[&c], &format!("bit_point(0,{n})"), false)?;
        self.assertion(&format!("{opened} == {public_first}"))?;
        if self.next()?.is_some() {
            return Err("unexpected instruction after public output check".into());
        }
        Ok(Product {
            exponent,
            first,
            rows: [a_key, b_key, c_key],
        })
    }
}

pub(super) fn lower(source: &str) -> Result<Product, String> {
    let mut program = Program {
        lines: source.lines().enumerate(),
        line: 0,
        symbols: HashSet::new(),
    };
    program
        .lower()
        .map_err(|e| format!("FlashProve multiplication, line {}: {e}", program.line))
}
