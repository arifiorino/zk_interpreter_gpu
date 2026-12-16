//! Strict lowering for the FlashProve Goldilocks Poseidon relation.
//!
//! The builtin consumes commitments, not host-computed digest values. Its native
//! lowering proves every permutation gate and binds the resulting digest rows.
use crate::protocol::parser::{self, Expr, Instruction};
use std::collections::{HashMap, HashSet};

#[derive(Debug, PartialEq)]
pub(super) struct Poseidon {
    pub exponent: String,
    pub digests: [String; 4],
    pub rows: [String; 12],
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
            .ok_or_else(|| "incomplete Poseidon protocol".into())
    }

    fn bind(&mut self, name: &str) -> Result<(), String> {
        if name.contains('.')
            || matches!(
                name,
                "bit_point" | "input" | "public_uint" | "poseidon_goldilocks8"
            )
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

    fn lower(&mut self) -> Result<Poseidon, String> {
        let (n, exponent) = self.public_uint()?;
        let mut digest_names = Vec::with_capacity(4);
        let mut digests = Vec::with_capacity(4);
        for _ in 0..4 {
            let (name, key) = self.public_uint()?;
            digest_names.push(name);
            digests.push(key);
        }
        self.assertion(&format!("0 <= {n} < 15"))?;
        let mut row_names = Vec::with_capacity(12);
        let mut rows = Vec::with_capacity(12);
        for _ in 0..12 {
            let (name, key) = self.row(&n)?;
            row_names.push(name);
            rows.push(key);
        }
        if std::iter::once(&exponent)
            .chain(&digests)
            .chain(&rows)
            .collect::<HashSet<_>>()
            .len()
            != 17
        {
            return Err(
                "expected distinct JSON keys for all public inputs and twelve witness rows".into(),
            );
        }
        let mut committed = HashMap::new();
        for _ in 0..12 {
            let Instruction::Commit {
                commitment,
                polynomial,
            } = self.instruction()?
            else {
                return Err("expected commitments to the twelve witness rows".into());
            };
            if !row_names.contains(&polynomial) || committed.contains_key(&polynomial) {
                return Err(format!("unexpected commitment to row {polynomial}"));
            }
            self.bind(&commitment)?;
            committed.insert(polynomial, commitment);
        }
        let commitments = row_names
            .iter()
            .map(|row| committed[row].as_str())
            .collect::<Vec<_>>()
            .join(",");
        self.assertion(&format!("poseidon_goldilocks8({commitments})"))?;
        for (row, digest) in row_names[8..].iter().zip(digest_names) {
            let Instruction::Open {
                commitment,
                point,
                destination,
            } = self.instruction()?
            else {
                return Err("expected a public digest commitment opening".into());
            };
            if commitment != committed[row]
                || point != parser::expression(&format!("bit_point(0,{n})"))?
            {
                return Err(format!(
                    "expected opening of {} at bit_point(0,{n})",
                    committed[row]
                ));
            }
            self.bind(&destination)?;
            self.assertion(&format!("{destination} == {digest}"))?;
        }
        if self.next()?.is_some() {
            return Err("unexpected instruction after public digest checks".into());
        }
        Ok(Poseidon {
            exponent,
            digests: digests.try_into().unwrap(),
            rows: rows.try_into().unwrap(),
        })
    }
}

pub(super) fn lower(source: &str) -> Result<Poseidon, String> {
    let mut program = Program {
        lines: source.lines().enumerate(),
        line: 0,
        symbols: HashSet::new(),
    };
    program
        .lower()
        .map_err(|e| format!("FlashProve Poseidon, line {}: {e}", program.line))
}

#[cfg(test)]
mod tests {
    use super::*;
    const POSEIDON: &str = include_str!("../../poseidon.protocol");

    #[test]
    fn complete_relation_and_all_public_outputs_are_required() {
        let plan = lower(POSEIDON).unwrap();
        assert_eq!(plan.exponent, "n");
        assert_eq!(plan.digests, ["digest0", "digest1", "digest2", "digest3"]);
        assert_eq!(
            plan.rows,
            [
                "X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "H0", "H1", "H2", "H3"
            ]
        );
        for changed in [
            POSEIDON.replace("poseidon_goldilocks8", "fake_poseidon"),
            POSEIDON.replace("C_X0,C_X1", "C_X1,C_X0"),
            POSEIDON.replace("C_H2,C_H3)", "C_H2,C_H2)"),
            POSEIDON.replace("C_H2,C_H3)", "C_H2)"),
            POSEIDON.replace("C_H2,C_H3)", "C_H2,C_H3,C_H3)"),
            POSEIDON.replace("open C_H2(", "open C_H1("),
            POSEIDON.replace("bit_point(0,n)", "bit_point(1,n)"),
            POSEIDON.replace("assert(opened2 == digest2)", "assert(opened2 == digest1)"),
            POSEIDON.replace("commit C_X1 X1", "commit C_X1 X0"),
            POSEIDON.replace("input(\"X1\"", "input(\"X0\""),
            POSEIDON.replace("public_uint(\"digest1\")", "public_uint(\"n\")"),
            POSEIDON.replace("[n], \"field\"", "[n+1], \"field\""),
            POSEIDON.replace("0 <= n < 15", "0 <= n < 32"),
            POSEIDON.replace("prover X1 =", "prover X0 ="),
            POSEIDON.replace("verifier assert(opened3 == digest3)", ""),
            format!("{POSEIDON}\nverifier assert(0 == 1)"),
        ] {
            assert!(
                lower(&changed).is_err(),
                "accepted forged protocol:\n{changed}"
            );
        }
    }

    #[test]
    fn identifiers_keys_and_commitment_declaration_order_can_change_consistently() {
        let renamed = POSEIDON
            .replace("C_X0", "first_commitment")
            .replace("prover X0 =", "prover first_row =")
            .replace("first_commitment X0", "first_commitment first_row")
            .replace("\"X0\"", "\"input zero\"")
            .replace("\"digest0\"", "\"expected zero\"")
            .replace(
                "commit C_X1 X1\ncommit C_X2 X2",
                "commit C_X2 X2\ncommit C_X1 X1",
            );
        let plan = lower(&renamed).unwrap();
        assert_eq!(plan.rows[0], "input zero");
        assert_eq!(plan.digests[0], "expected zero");
    }
}
