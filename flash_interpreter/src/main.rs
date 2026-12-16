#![allow(non_snake_case)]

mod flash;
mod generate_data;
#[allow(dead_code)]
mod hyrax;
mod protocol;
mod profiling;
mod cache;
mod dory;
#[allow(dead_code)]
mod sumcheck;
#[cfg(test)]
mod test;
#[allow(dead_code)]
mod vector;
mod zk;

// Large prover tables are freed and reallocated often; reusing that memory
// avoids zero-filling fresh pages from the operating system each time.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if flash::requested(&args) {
        return flash::run(&args);
    }
    if matches!(args.first().and_then(|a| a.to_str()), Some("verify-only" | "verify-only-botnet")) {
        return synthetic_verification(&args);
    }
    match args.first().and_then(|arg| arg.to_str()) {
        Some("generate_data") => return generate_data::run(&args[1..]),
        Some("prove") if args.len() >= 3 => {}
        _ => {
            return Err(
                "usage: flash_interpreter generate_data <matmul|mul|is1|is3|is4|is5|ic1|ic2|ic9|ic13|kcore|AAT|fraudar|sybilrank|sybilfuse|copycatch|midas|ricc> <dimensions> [options]\n       flash_interpreter generate_data is1 n [--query-id ID --seed S --output PATH]\n       flash_interpreter generate_data is1 --input <person-table directory> [--query-id ID]\n       flash_interpreter generate_data is3 n m [--query-id ID --seed S --output PATH]\n       flash_interpreter generate_data is3 --input <person-table directory> [--query-id ID]\n       flash_interpreter generate_data is4 n [--query-id ID --seed S --output PATH]\n       flash_interpreter generate_data is4 --input <message-table directory> [--query-id ID]\n       flash_interpreter generate_data is5 n m [--query-id ID --seed S --output PATH]\n       flash_interpreter generate_data is5 --input <message-table directory> [--query-id ID]\n       flash_interpreter generate_data ic1 n m [--query-id ID --first-name NAME --first-name-code CODE --seed S --output PATH]\n       flash_interpreter generate_data ic1 --input <person-fact directory> [--query-id ID --first-name NAME --first-name-code CODE]\n       flash_interpreter generate_data ic2 n m k [--query-id ID --max-date ENCODED_DATE --seed S --output PATH]\n       flash_interpreter generate_data ic2 --input <message-fact directory> [--query-id ID --max-date ENCODED_DATE]\n       flash_interpreter generate_data ic9 n m k [--query-id ID --max-date ENCODED_DATE --seed S --output PATH]\n       flash_interpreter generate_data ic9 --input <message-fact directory> [--query-id ID --max-date ENCODED_DATE]\n       flash_interpreter generate_data ic13 n m [--source-id ID --target-id ID --seed S --output PATH]\n       flash_interpreter generate_data ic13 --input <person-fact directory> [--source-id ID --target-id ID]\n       flash_interpreter generate_data fraudar --input <twitter_rv.net> [options]\n       flash_interpreter generate_data sybilrank n m [--iterations 32 --score-bits 60 --trusted-count K --cutoff C --limb-bits 16]\n       flash_interpreter generate_data sybilfuse n m [--iterations 32 --score-bits B --weight-bits 8 --cutoff C --limb-bits 16]\n       flash_interpreter generate_data copycatch n p m [--iterations 4 --clusters 1 --pages 8 --min-users 50 --delta 16]\n       flash_interpreter generate_data midas n m [--ticks 32 --sketch-rows 4 --sketch-bits 8 --threshold S --limb-bits 8]\n       flash_interpreter generate_data ricc n m [--rounds 4 --iterations 8 --score-bits 20 --training-per-class K --sample-count K --max-sybil K]\n       flash_interpreter prove <protocol.protocol> <input.json> [--pcs hyrax|dory|flash] [--non-zk] [--hyrax-row-offset K] [--cache-dir PATH --cache-mode off|commitments|all] [--seed S]\n       flash_interpreter prove <mul.protocol|poseidon.protocol> <input.json> --pcs flash [--witness-bin PATH] [--proof FILE]\n       flash_interpreter verify <mul.protocol|poseidon.protocol> <public.json> <proof>\n       flash_interpreter benchmark <mul.protocol|poseidon.protocol> <log2-length> [--trials N]"
                    .into(),
            );
        }
    }
    let options = interpreter_options(&args[3..], false)?;
    let protocol_read_started = std::time::Instant::now();
    let source = std::fs::read_to_string(&args[1])?;
    let protocol_read_s = protocol_read_started.elapsed().as_secs_f64();
    let load_started = std::time::Instant::now();
    let inputs = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(&args[2])?))?;
    let input_load_s = load_started.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let mut last = start;
    let observe = |line, step: &str| {
        let now = std::time::Instant::now();
        println!(
            "line {line}: {step} OK ({:.3}s)",
            (now - last).as_secs_f64()
        );
        last = now;
    };
    use rand::SeedableRng;
    if options.seed_set {
        eprintln!("BENCHMARK REPLAY: fixed interpreter seed enabled; do not use --seed for fresh private proofs.");
    }
    if options.cache_mode != cache::CacheMode::Off {
        eprintln!("BENCHMARK CACHE: cached state contains secret blinds; repeated proofs reuse cached randomness. Verifier checks still run.");
    }
    let mut rng = if options.seed_set { rand::rngs::StdRng::seed_from_u64(options.seed) }
                  else { rand::rngs::StdRng::from_entropy() };
    let report = protocol::run_configured(&source, inputs, &mut rng, observe,
        !options.non_zk, protocol::RunOptions {
            pcs: options.pcs, hyrax_row_offset: options.hyrax_row_offset,
            cache_dir: options.cache_dir.clone(), cache_mode: options.cache_mode,
        })?;
    let elapsed = start.elapsed().as_secs_f64();
    let mut timing = serde_json::to_value(&report.timing)?;
    timing["pcs"] = serde_json::json!(if options.pcs == protocol::Pcs::Dory { "dory" } else { "hyrax" });
    timing["zero_knowledge"] = serde_json::json!(report.zero_knowledge);
    timing["cache"] = serde_json::to_value(&report.cache)?;
    timing["wall_s"] = serde_json::json!(elapsed);
    timing["input_load_s"] = serde_json::json!(input_load_s);
    timing["protocol_read_s"] = serde_json::json!(protocol_read_s);
    timing["outside_interpreter_s"] = serde_json::json!((elapsed - report.timing.prover_s
        - report.timing.verifier_s - report.timing.setup_s - report.timing.runtime_s).max(0.0));
    timing["threads"] = serde_json::json!(rayon::current_num_threads());
    timing["deterministic_replay"] = serde_json::json!(options.seed_set);
    println!("Timing: {timing}");
    if options.hyrax_row_offset != 0 {
        println!("Hyrax layout: row offset {} (public setup tables retain their canonical layout)", options.hyrax_row_offset);
    }
    if report.zero_knowledge {
        println!("ZK: {} round commitments, {} hidden scalar commitments, {} product proofs, {} linear relations, {} relation proof bytes",
            report.zk_round_commitments, report.zk_scalar_commitments, report.zk_product_proofs,
            report.zk_linear_relations, report.zk_proof_bytes);
    }
    println!(
        "Verified: {} commitments (+{} public, {} derived), {} openings, {} sumchecks, {} fractional sumchecks ({} reduction challenges), {:.6}s",
        report.commitments,
        report.public_commitments,
        report.derived_commitments,
        report.openings,
        report.sumchecks,
        report.fractional_sumchecks,
        report.rounds,
        elapsed,
    );
    Ok(())
}

/// Intentionally invalid, shape-correct messages: never a proof acceptance path.
fn synthetic_verification(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    use rand::SeedableRng;
    if args.len() < 3 {
        return Err("usage: flash_interpreter verify-only <protocol.protocol> <public-parameters.json> [--seed S] [--hyrax-row-offset K]\n       flash_interpreter verify-only-botnet <kcore|aat|fraudar|sybilrank|sybilfuse|copycatch|midas|ricc> <users-exponent> [--seed S] [--hyrax-row-offset K]".into());
    }
    let options = interpreter_options(&args[3..], true)?;
    let (source, parameters) = if args[0] == "verify-only-botnet" {
        let proof = args[1].to_str().ok_or("invalid property")?;
        let n: usize = args[2].to_str().ok_or("invalid exponent")?.parse()?;
        let parameters = protocol::synthetic::inputs(proof, n)?;
        let file = if proof == "kcore" { "no_kcore" } else { proof };
        (std::fs::read_to_string(format!("{file}.protocol"))?, parameters)
    } else {
        (std::fs::read_to_string(&args[1])?, serde_json::from_reader(
            std::io::BufReader::new(std::fs::File::open(&args[2])?))?)
    };
    eprintln!("SYNTHETIC BENCHMARK ONLY: fake proofs are expected to fail; no proof is accepted.");
    let mut rng = rand::rngs::StdRng::seed_from_u64(options.seed);
    let start = std::time::Instant::now();
    let report = if options.hyrax_row_offset == 0 {
        protocol::run_synthetic(&source, parameters.clone(), &mut rng)
    } else {
        protocol::run_synthetic_with_options(&source, parameters.clone(), &mut rng,
                                             options.hyrax_row_offset)
    }?;
    let elapsed = start.elapsed().as_secs_f64();
    if report.synthetic_generation_s > elapsed {
        return Err("synthetic timing accounting exceeded wall time".into());
    }
    println!("Synthetic verification: {}", serde_json::json!({
        "verification_s": elapsed - report.synthetic_generation_s,
        "setup_s": report.synthetic_generation_s,
        "hyrax_row_offset": options.hyrax_row_offset,
        "synthetic_pcs_s": report.synthetic_pcs_s,
        "synthetic_pcs_work_s": report.synthetic_pcs_work_s,
        "synthetic_parallel_open_batches": report.synthetic_parallel_open_batches,
        "synthetic_pcs_transcript_s": report.synthetic_pcs_transcript_s,
        "synthetic_pcs_msm_s": report.synthetic_pcs_msm_s,
        "synthetic_mul_verify_s": report.synthetic_mul_verify_s,
        "synthetic_batch_verify_s": report.synthetic_batch_verify_s,
        "synthetic_failures": report.synthetic_failures,
        "openings": report.openings, "sumchecks": report.sumchecks,
        "fractional_sumchecks": report.fractional_sumchecks, "rounds": report.rounds,
        "parameters": parameters,
        "zk_round_commitments": report.zk_round_commitments,
        "zk_product_proofs": report.zk_product_proofs,
        "zk_linear_relations": report.zk_linear_relations,
    }));
    Ok(())
}

#[derive(Default, Debug, PartialEq)]
struct InterpreterOptions {
    non_zk: bool,
    seed: u64,
    hyrax_row_offset: i32,
    pcs: protocol::Pcs,
    cache_dir: Option<std::path::PathBuf>,
    cache_mode: cache::CacheMode,
    seed_set: bool,
}

fn interpreter_options(args: &[std::ffi::OsString], synthetic: bool) -> Result<InterpreterOptions, String> {
    let mut options = InterpreterOptions::default();
    let mut seen = std::collections::HashSet::new();
    let mut cursor = 0;
    while cursor < args.len() {
        let token = args[cursor].to_str().ok_or("invalid interpreter option")?;
        cursor += 1;
        let (name, inline) = token.split_once('=').map_or((token, None), |(name, value)| (name, Some(value)));
        if !seen.insert(name.to_string()) { return Err(format!("duplicate option {name}")); }
        if name == "--non-zk" && !synthetic && inline.is_none() {
            options.non_zk = true;
            continue;
        }
        if name != "--hyrax-row-offset" && name != "--seed"
            && !(matches!(name, "--pcs" | "--cache-dir" | "--cache-mode") && !synthetic) {
            return Err(format!("unsupported interpreter option {name}"));
        }
        let value = match inline {
            Some(value) => value,
            None => {
                let value = args.get(cursor).and_then(|a| a.to_str()).ok_or_else(|| format!("{name} needs a value"))?;
                cursor += 1;
                value
            }
        };
        if name == "--seed" {
            options.seed = value.parse().map_err(|_| "seed must be an unsigned 64-bit integer")?;
            options.seed_set = true;
        } else if name == "--pcs" { options.pcs = value.parse()?;
        } else if name == "--cache-dir" {
            if value.is_empty() { return Err("cache directory cannot be empty".into()); }
            options.cache_dir = Some(value.into());
        } else if name == "--cache-mode" { options.cache_mode = value.parse()?;
        } else {
            options.hyrax_row_offset = value.parse().map_err(|_| "hyrax row offset must be an integer between -16 and 16")?;
            if !(-16..=16).contains(&options.hyrax_row_offset) {
                return Err("hyrax row offset must be between -16 and 16".into());
            }
        }
    }
    if options.pcs == protocol::Pcs::Dory && options.hyrax_row_offset != 0 {
        return Err("--hyrax-row-offset applies only to Hyrax".into());
    }
    if options.cache_mode != cache::CacheMode::Off && options.cache_dir.is_none() {
        return Err("--cache-mode requires --cache-dir".into());
    }
    Ok(options)
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    fn options(args: &[&str], synthetic: bool) -> Result<InterpreterOptions, String> {
        interpreter_options(&args.iter().map(std::ffi::OsString::from).collect::<Vec<_>>(), synthetic)
    }
    #[test]
    fn hyrax_layout_flags_preserve_modes_and_reject_ambiguous_options() {
        assert_eq!(options(&[], false).unwrap(), InterpreterOptions::default());
        assert_eq!(options(&["--hyrax-row-offset", "-2", "--non-zk"], false).unwrap(),
                   InterpreterOptions { non_zk:true, hyrax_row_offset:-2, ..InterpreterOptions::default() });
        assert_eq!(options(&["--seed=7", "--hyrax-row-offset=-3"], true).unwrap(),
                   InterpreterOptions { hyrax_row_offset:-3, seed:7, seed_set:true, ..InterpreterOptions::default() });
        for args in [vec!["--hyrax-row-offset"], vec!["--hyrax-row-offset", "17"],
                     vec!["--hyrax-row-offset", "-17"], vec!["--hyrax-row-offset=1", "--hyrax-row-offset=2"]] {
            assert!(options(&args, true).is_err());
        }
        assert!(options(&["--non-zk"], true).is_err());
        assert!(options(&["--seed", "7"], false).is_ok());
    }

    #[test]
    fn pcs_and_cache_flags_bind_the_requested_backend_and_mode() {
        let parsed = options(&["--pcs=dory", "--cache-dir", "/tmp/zk-cache", "--cache-mode=all", "--seed=9"], false).unwrap();
        assert_eq!(parsed.pcs, protocol::Pcs::Dory);
        assert_eq!(parsed.cache_mode, cache::CacheMode::All);
        assert_eq!(parsed.seed, 9);
        for args in [vec!["--pcs=unknown"], vec!["--cache-mode=all"],
                     vec!["--pcs=dory", "--hyrax-row-offset=2"],
                     vec!["--cache-mode=unknown"], vec!["--cache-dir="],
                     vec!["--pcs=dory", "--pcs=hyrax"]] {
            assert!(options(&args, false).is_err(), "{args:?}");
        }
        assert!(options(&["--pcs=dory"], true).is_err());
    }
}
