//! Rust interpreter entry points for supported Goldilocks FlashProve relations.
mod plan;
mod poseidon;

use plan::Product;
use serde_json::Value;
use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MODULUS: u64 = 0xffff_ffff_0000_0001;
const USAGE: &str = "usage: flash_interpreter prove <protocol> <input.json> --pcs flash [--witness-bin PATH] [--proof FILE]\n       flash_interpreter verify <protocol> <public.json> <proof>\n       flash_interpreter benchmark <protocol> <log2-length> [--trials N]";

pub(super) fn requested(args: &[OsString]) -> bool {
    match args.first().and_then(|s| s.to_str()) {
        Some("benchmark" | "verify") => true,
        Some("prove") => args.get(3..).is_some_and(|opts| {
            opts.iter().any(|s| s == "--pcs=flash")
                || opts
                    .windows(2)
                    .any(|pair| pair[0] == "--pcs" && pair[1] == "flash")
        }),
        _ => false,
    }
}

// Reject incompatible CPU settings (e.g. --non-zk and deterministic seeds).
#[derive(Debug, Default, PartialEq)]
struct ProveOptions {
    output: Option<PathBuf>,
    witness: Option<PathBuf>,
}

fn prove_options(options: &[OsString]) -> Result<ProveOptions> {
    let mut options = options.iter();
    let mut pcs = None;
    let mut paths = ProveOptions::default();
    while let Some(flag) = options.next() {
        let name = flag.to_str().ok_or("invalid option")?;
        let (name, inline) = name
            .split_once('=')
            .map_or((name, None), |(k, v)| (k, Some(v)));
        if !matches!(name, "--pcs" | "--proof" | "--witness-bin") {
            return Err(format!("unsupported FlashProve option {name}").into());
        }
        let value = match inline {
            Some(value) => OsStr::new(value),
            None => options
                .next()
                .ok_or_else(|| format!("{name} needs a value"))?,
        };
        if value.is_empty() {
            return Err(format!("{name} needs a value").into());
        }
        if name == "--pcs" {
            if pcs.replace(value).is_some() {
                return Err("duplicate --pcs".into());
            }
        } else {
            let path = if name == "--proof" {
                &mut paths.output
            } else {
                &mut paths.witness
            };
            if path.replace(PathBuf::from(value)).is_some() {
                return Err(format!("duplicate {name}").into());
            }
        }
    }
    if pcs != Some(OsStr::new("flash")) {
        return Err("expected --pcs flash".into());
    }
    Ok(paths)
}

fn exponent(value: u64) -> Result<u64> {
    if !(10..=27).contains(&value) {
        return Err("FlashProve requires log2-length between 10 and 27".into());
    }
    Ok(value)
}

fn parameters(plan: &Product, inputs: &Value) -> Result<(u64, u64)> {
    let uint = |key: &str| {
        inputs
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("expected public unsigned integer {key:?}"))
    };
    let n = exponent(uint(&plan.exponent)?)?;
    let first = uint(&plan.first)?;
    if first >= MODULUS {
        return Err("public first product must be a canonical Goldilocks element".into());
    }
    Ok((n, first))
}

fn read_json(path: &OsStr) -> Result<Value> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn field_word(value: &Value) -> Option<u64> {
    let word = value.as_u64().or_else(|| value.as_str()?.parse().ok())?;
    (word < MODULUS).then_some(word)
}

#[cfg(test)]
fn write_rows(plan: &Product, inputs: &Value, n: u64, writer: &mut impl Write) -> Result<()> {
    write_field_rows(&plan.rows, inputs, n, writer)
}

fn write_field_rows(
    rows: &[String],
    inputs: &Value,
    n: u64,
    writer: &mut impl Write,
) -> Result<()> {
    for key in rows {
        let values = inputs
            .get(key)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("expected a private field row at {key:?}"))?;
        if values.len() != (1usize << n) {
            return Err(format!("row {key:?} must have 2^{n} entries").into());
        }
        for (i, item) in values.iter().enumerate() {
            let value = field_word(item)
                .ok_or_else(|| format!("{key}[{i}] must be a canonical Goldilocks integer"))?;
            writer.write_all(&value.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

struct Witness(PathBuf);

impl Drop for Witness {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl Witness {
    fn create(plan: &Product, inputs: &Value, n: u64) -> Result<Self> {
        Self::create_rows(&plan.rows, inputs, n)
    }

    fn create_rows(rows: &[String], inputs: &Value, n: u64) -> Result<Self> {
        let path =
            std::env::temp_dir().join(format!("flash-witness-{:032x}", rand::random::<u128>()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        let witness = Self(path);
        write_field_rows(rows, inputs, n, &mut BufWriter::new(file))?;
        Ok(witness)
    }
}

fn native(args: &[&OsStr]) -> Result<()> {
    native_backend("FLASH_MUL_BIN", "flash_mul", args)
}

fn native_backend(variable: &str, binary: &str, args: &[&OsStr]) -> Result<()> {
    let executable = std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("native/build")
                .join(binary)
        });
    let status = Command::new(&executable).args(args).status().map_err(|e| {
        format!(
            "could not launch {}: {e} (build with native/build.sh)",
            executable.display()
        )
    })?;
    if !status.success() {
        return Err(format!("FlashProve exited with {status}").into());
    }
    Ok(())
}

pub(super) fn run(args: &[OsString]) -> Result<()> {
    let start = Instant::now();
    let [action, protocol, input, extra @ ..] = args else {
        return Err(USAGE.into());
    };
    let source = fs::read_to_string(protocol)?;
    let plan = match plan::lower(&source) {
        Ok(plan) => plan,
        Err(product_error) => {
            let poseidon = poseidon::lower(&source)
                .map_err(|poseidon_error| format!("{product_error}\n{poseidon_error}"))?;
            run_poseidon(action, input, extra, &poseidon)?;
            eprintln!(
                "FlashProve interpreter wall time: {:.6} s",
                start.elapsed().as_secs_f64()
            );
            return Ok(());
        }
    };
    match action.to_str() {
        Some("prove") => {
            let options = prove_options(extra)?;
            let preparation = Instant::now();
            let inputs = read_json(input)?;
            let (n, first) = parameters(&plan, &inputs)?;
            let staged;
            let witness_path = if let Some(path) = &options.witness {
                if plan.rows.iter().any(|row| inputs.get(row).is_some()) {
                    return Err("--witness-bin expects only public inputs in the JSON file".into());
                }
                path
            } else {
                staged = Witness::create(&plan, &inputs, n)?;
                &staged.0
            };
            drop(inputs);
            eprintln!(
                "FlashProve input preparation: {:.6} s",
                preparation.elapsed().as_secs_f64()
            );
            let (n, first) = (n.to_string(), first.to_string());
            let mut native_args: Vec<&OsStr> = vec![
                "prove".as_ref(),
                n.as_ref(),
                first.as_ref(),
                witness_path.as_ref(),
                "1".as_ref(),
            ];
            if let Some(output) = options.output.as_ref() {
                native_args.push(output.as_ref());
            }
            native(&native_args)?;
        }
        Some("verify") => {
            let [proof] = extra else {
                return Err(USAGE.into());
            };
            let (n, first) = parameters(&plan, &read_json(input)?)?;
            native(&[
                "verify".as_ref(),
                n.to_string().as_ref(),
                first.to_string().as_ref(),
                proof,
            ])?;
        }
        Some("benchmark") => {
            let trials: u32 = match extra {
                [] => 3,
                [flag, count] if flag == "--trials" => count.to_str().ok_or(USAGE)?.parse()?,
                _ => return Err(USAGE.into()),
            };
            if trials == 0 {
                return Err("--trials must be positive".into());
            }
            let n = exponent(input.to_str().ok_or(USAGE)?.parse()?)?;
            native(&[
                "benchmark".as_ref(),
                n.to_string().as_ref(),
                trials.to_string().as_ref(),
            ])?;
        }
        _ => return Err(USAGE.into()),
    }
    eprintln!(
        "FlashProve interpreter wall time: {:.6} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn poseidon_exponent(value: u64) -> Result<u64> {
    if value > 14 {
        return Err("FlashProve Poseidon requires log2-batch between 0 and 14".into());
    }
    Ok(value)
}

fn poseidon_parameters(plan: &poseidon::Poseidon, inputs: &Value) -> Result<(u64, [u64; 4])> {
    let uint = |key: &str| {
        inputs
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("expected public unsigned integer {key:?}"))
    };
    let n = poseidon_exponent(uint(&plan.exponent)?)?;
    let mut digests = [0; 4];
    for (value, key) in digests.iter_mut().zip(&plan.digests) {
        *value = uint(key)?;
        if *value >= MODULUS {
            return Err(
                format!("public digest {key:?} must be a canonical Goldilocks element").into(),
            );
        }
    }
    Ok((n, digests))
}

fn run_poseidon(
    action: &OsStr,
    input: &OsStr,
    extra: &[OsString],
    plan: &poseidon::Poseidon,
) -> Result<()> {
    let native = |args: &[OsString]| {
        let borrowed = args.iter().map(OsString::as_os_str).collect::<Vec<_>>();
        native_backend("FLASH_POSEIDON_BIN", "flash_poseidon", &borrowed)
    };
    match action.to_str() {
        Some("prove") => {
            let options = prove_options(extra)?;
            let preparation = Instant::now();
            let inputs = read_json(input)?;
            let (n, digests) = poseidon_parameters(plan, &inputs)?;
            let staged;
            let witness_path = if let Some(path) = &options.witness {
                if plan.rows.iter().any(|row| inputs.get(row).is_some()) {
                    return Err("--witness-bin expects only public inputs in the JSON file".into());
                }
                path
            } else {
                staged = Witness::create_rows(&plan.rows, &inputs, n)?;
                &staged.0
            };
            drop(inputs);
            eprintln!(
                "FlashProve input preparation: {:.6} s",
                preparation.elapsed().as_secs_f64()
            );
            let mut args = vec![OsString::from("prove"), n.to_string().into()];
            args.extend(digests.map(|value| OsString::from(value.to_string())));
            args.push(witness_path.as_os_str().to_owned());
            args.push("1".into());
            if let Some(output) = options.output {
                args.push(output.into_os_string());
            }
            native(&args)
        }
        Some("verify") => {
            let [proof] = extra else {
                return Err(USAGE.into());
            };
            let (n, digests) = poseidon_parameters(plan, &read_json(input)?)?;
            let mut args = vec![OsString::from("verify"), n.to_string().into()];
            args.extend(digests.map(|value| OsString::from(value.to_string())));
            args.push(proof.clone());
            native(&args)
        }
        Some("benchmark") => {
            let trials: u32 = match extra {
                [] => 3,
                [flag, count] if flag == "--trials" => count.to_str().ok_or(USAGE)?.parse()?,
                _ => return Err(USAGE.into()),
            };
            if trials == 0 {
                return Err("--trials must be positive".into());
            }
            let n = poseidon_exponent(input.to_str().ok_or(USAGE)?.parse()?)?;
            native(&[
                "benchmark".into(),
                n.to_string().into(),
                trials.to_string().into(),
            ])
        }
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    const MUL: &str = include_str!("../mul.protocol");

    #[test]
    fn lowering_uses_protocol_bindings_and_input_keys() {
        let renamed = MUL
            .replace("C_A", "left_commitment")
            .replace("A(", "left(")
            .replace("prover A =", "prover left =")
            .replace("left_commitment A", "left_commitment left")
            .replace("\"A\"", "\"left row\"")
            .replace("\"first\"", "\"expected\"");
        let plan = plan::lower(&renamed).unwrap();
        assert_eq!(plan.rows, ["left row", "B", "C"]);
        assert_eq!(
            parameters(&plan, &json!({"n":10,"expected":32})).unwrap(),
            (10, 32)
        );
        let mut bytes = Vec::new();
        write_rows(
            &plan,
            &json!({"left row":[1,2],"B":["3",4],"C":[3,8]}),
            1,
            &mut bytes,
        )
        .unwrap();
        assert_eq!(
            bytes,
            [1u64, 2, 3, 4, 3, 8]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn unsupported_statements_do_not_reach_native_proving_or_verification() {
        for changed in [
            MUL.replace("A(i) * B(i)", "A(i) + B(i)"),
            MUL.replace("bit_point(0,n)", "bit_point(1,n)"),
            MUL.replace("C_B(p_B.point)", "C_A(p_B.point)"),
            MUL.replace(
                "assert(first_open == first)",
                "assert(first_open == first_open)",
            ),
            MUL.replace("commit C_B B", "commit C_B A"),
            MUL.replace("F^n", "F^(n+1)"),
            format!("{MUL}\nverifier assert(0 == 1)"),
            include_str!("../legacy/mul.protocol").to_owned(),
        ] {
            assert!(plan::lower(&changed).is_err(), "{changed}");
        }
    }

    #[test]
    fn invalid_witness_inputs_and_incompatible_options_are_rejected() {
        let plan = plan::lower(MUL).unwrap();
        for invalid in [
            json!(-1),
            json!(1.5),
            json!(MODULUS),
            json!("18446744073709551616"),
        ] {
            let input = json!({"A":[invalid],"B":[1],"C":[1]});
            assert!(write_rows(&plan, &input, 0, &mut Vec::new()).is_err());
        }
        assert!(
            write_rows(
                &plan,
                &json!({"A":[1,2],"B":[1],"C":[1]}),
                0,
                &mut Vec::new()
            )
            .is_err()
        );
        assert!(parameters(&plan, &json!({"n":10,"first":MODULUS})).is_err());
        for flags in [["--pcs=flash", "--seed=1"], ["--pcs=flash", "--pcs=dory"]] {
            assert!(prove_options(&flags.map(OsString::from)).is_err());
        }
    }

    #[test]
    fn binary_witness_and_proof_paths_are_independent() {
        let flags = [
            "--pcs=flash",
            "--witness-bin",
            "private.u64",
            "--proof=public.proof",
        ]
        .map(OsString::from);
        assert_eq!(
            prove_options(&flags).unwrap(),
            ProveOptions {
                witness: Some(PathBuf::from("private.u64")),
                output: Some(PathBuf::from("public.proof")),
            }
        );
        for flags in [
            vec!["--pcs=flash", "--witness-bin"],
            vec!["--pcs=flash", "--witness-bin=a", "--witness-bin=b"],
        ] {
            assert!(
                prove_options(&flags.into_iter().map(OsString::from).collect::<Vec<_>>()).is_err()
            );
        }
    }

    #[test]
    fn poseidon_public_parameters_are_canonical_and_batch_is_bounded() {
        let plan = poseidon::lower(include_str!("../poseidon.protocol")).unwrap();
        let mut input = json!({"n":0,"digest0":0,"digest1":1,"digest2":2,"digest3":MODULUS - 1});
        assert_eq!(
            poseidon_parameters(&plan, &input).unwrap(),
            (0, [0, 1, 2, MODULUS - 1])
        );
        input["n"] = json!(14);
        assert!(poseidon_parameters(&plan, &input).is_ok());
        for bad_n in [json!(15), json!(-1), json!(1.5), json!("1")] {
            input["n"] = bad_n;
            assert!(poseidon_parameters(&plan, &input).is_err());
        }
        input["n"] = json!(1);
        for key in &plan.digests {
            let old = input[key].clone();
            for bad_digest in [
                json!(MODULUS),
                json!(-1),
                json!(1.5),
                json!("1"),
                Value::Null,
            ] {
                input[key] = bad_digest;
                assert!(poseidon_parameters(&plan, &input).is_err());
            }
            input[key] = old;
        }
    }

    #[test]
    fn poseidon_witness_packs_all_twelve_rows_in_relation_order() {
        let plan = poseidon::lower(include_str!("../poseidon.protocol")).unwrap();
        let mut input = json!({});
        for (i, key) in plan.rows.iter().enumerate() {
            input[key] = json!([2 * i, (2 * i + 1).to_string()]);
        }
        let mut bytes = Vec::new();
        write_field_rows(&plan.rows, &input, 1, &mut bytes).unwrap();
        assert_eq!(
            bytes,
            (0u64..24).flat_map(u64::to_le_bytes).collect::<Vec<_>>()
        );
        for key in &plan.rows {
            let old = input[key].clone();
            for invalid in [
                json!([1]),
                json!([1, 2, 3]),
                json!([1, MODULUS]),
                json!([1, -1]),
                Value::Null,
            ] {
                input[key] = invalid;
                assert!(write_field_rows(&plan.rows, &input, 1, &mut Vec::new()).is_err());
            }
            input[key] = old;
        }
    }

    #[test]
    fn same_program_checks_the_public_product_with_original_interpreter() {
        use rand::{SeedableRng, rngs::StdRng};
        for (first, accepted) in [(6, true), (7, false)] {
            let inputs = json!({"n":1,"first":first,"A":[2,3],"B":[3,4],"C":[6,12]});
            let result =
                crate::protocol::run(MUL, inputs, &mut StdRng::seed_from_u64(7), |_, _| {});
            assert_eq!(result.is_ok(), accepted, "{:?}", result.err());
        }
    }
}
