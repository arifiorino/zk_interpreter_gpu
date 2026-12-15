//! Real protocol acceptance, cache isolation, and rejection tests for both PCSs.
use super::{Pcs, Report, RunOptions, run_configured};
use crate::{cache::CacheMode, generate_data, profiling::Side};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MUL: &str = include_str!("../../legacy/mul.protocol");
static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let sequence = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!(
            "zk-graphs-pcs-tests-{}-{stamp}-{sequence}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

fn execute(source: &str, data: Value, pcs: Pcs, zk: bool, directory: Option<&Path>, mode: CacheMode)
    -> Result<Report, String>
{
    run_configured(source, data, &mut StdRng::seed_from_u64(97431), |_, _| {}, zk,
        RunOptions { pcs, cache_dir: directory.map(Path::to_path_buf), cache_mode: mode,
            ..RunOptions::default() })
}

fn multiplication() -> Value {
    json!({"n":2,"A":[1,2,3,4],"B":[2,3,4,5],"C":[2,6,12,20]})
}

fn verifier_calls(report: &Report) -> BTreeMap<String, u64> {
    // Caller-side PCS scopes are stable even when Rayon schedules the inner
    // Dory checks on different workers across runs.
    report.timing.operations.iter().filter(|(name, operation)| operation.side == Side::Verifier
        && name.as_str() == "verifier.pcs_verify")
        .map(|(name, operation)| (name.clone(), operation.calls)).collect()
}

fn assert_real_proof(report: &Report, zk: bool) {
    assert_eq!(report.zero_knowledge, zk);
    assert_eq!(report.synthetic_failures, 0);
    assert!(report.commitments > 0 && report.openings > 0);
    assert!(report.sumchecks + report.fractional_sumchecks > 0);
    assert!(report.timing.prover_s.is_finite() && report.timing.prover_s > 0.0);
    assert!(report.timing.verifier_s.is_finite() && report.timing.verifier_s > 0.0);
    if zk { assert!(report.zk_proof_bytes > 0); }
    else { assert_eq!(report.zk_proof_bytes, 0); }
}

fn graph_fixture(name: &str) -> (&'static str, Value) {
    let mut rng = StdRng::seed_from_u64(91);
    let (source, document) = match name {
        "kcore" => (include_str!("../../no_kcore.protocol"), generate_data::kcore(3, 4, &mut rng).unwrap()),
        "aat" => (include_str!("../../aat.protocol"), generate_data::aat(4, 3, 3, &mut rng, Some(4)).unwrap()),
        "fraudar" => (include_str!("../../fraudar.protocol"),
            generate_data::build("fraudar", &[3, 3, 4], 91, None, 8, Some(3)).unwrap()),
        "sybilrank" => (include_str!("../../sybilrank.protocol"),
            generate_data::sybilrank(3, 4, 2, 16, None, None, 8, &mut rng).unwrap()),
        "sybilfuse" => (include_str!("../../sybilfuse.protocol"),
            generate_data::sybilfuse(3, 4, 2, 16, 4, None, 8, &mut rng).unwrap()),
        "copycatch" => {
            let config = generate_data::CopyCatchConfig { iterations: 2, clusters: 1, pages: 2,
                min_users: 16, delta: 1, rho_num: 3, rho_den: 4, timestamp_bits: 8, plant_users: 0 };
            (include_str!("../../copycatch.protocol"),
                generate_data::copycatch(3, 3, 4, &config, 8, &mut rng).unwrap())
        }
        "midas" => {
            let config = generate_data::MidasConfig { ticks: 2, sketch_rows: 2, sketch_bits: 2, threshold: None };
            (include_str!("../../midas.protocol"), generate_data::midas(3, 4, &config, 8, &mut rng).unwrap())
        }
        "ricc" => (include_str!("../../ricc.protocol"),
            generate_data::ricc(3, 4, 1, 2, 8, Some(1), Some(1), None, 8, &mut rng).unwrap()),
        _ => panic!("unknown test fixture {name}"),
    };
    let mut data = serde_json::to_value(document).unwrap();
    if name == "fraudar" {
        let table = data["f"].as_array().unwrap().iter().map(|value| value.as_u64().unwrap()).collect::<Vec<_>>();
        data["setup"] = json!({"f":generate_data::public_setup(3, &table).unwrap()});
    }
    (source, data)
}

macro_rules! graph_test {
    ($test:ident, $algorithm:literal) => {
        #[test]
        fn $test() {
            rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
                let (source, data) = graph_fixture($algorithm);
                for zk in [false, true] {
                    let report = execute(source, data.clone(), Pcs::Dory, zk, None, CacheMode::Off)
                        .unwrap_or_else(|error| panic!("{} Dory zk={zk}: {error}", $algorithm));
                    assert_real_proof(&report, zk);
                }
            });
        }
    };
}

graph_test!(dory_kcore_real_protocol_in_both_modes, "kcore");
graph_test!(dory_aat_real_protocol_in_both_modes, "aat");
graph_test!(dory_fraudar_real_protocol_in_both_modes, "fraudar");
graph_test!(dory_sybilrank_real_protocol_in_both_modes, "sybilrank");
graph_test!(dory_sybilfuse_real_protocol_in_both_modes, "sybilfuse");
graph_test!(dory_copycatch_real_protocol_in_both_modes, "copycatch");
graph_test!(dory_midas_real_protocol_in_both_modes, "midas");
graph_test!(dory_ricc_real_protocol_in_both_modes, "ricc");

#[test]
fn dory_public_table_conversion_preserves_the_supplied_setup_anchor() {
    let (source, mut data) = graph_fixture("fraudar");
    let table = data["f"].as_array_mut().unwrap();
    let other = table.iter().position(|value| *value != table[0]).unwrap();
    table.swap(0, other);
    for zk in [false, true] {
        let error = execute(source, data.clone(), Pcs::Dory, zk, None, CacheMode::Off).unwrap_err();
        assert!(error.contains("does not match its reusable setup commitment"), "{error}");
    }
}

#[test]
fn cached_proofs_preserve_verifier_checks_for_both_backends_and_modes() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        for pcs in [Pcs::Hyrax, Pcs::Dory] {
            for zk in [false, true] {
                for mode in [CacheMode::Commitments, CacheMode::All] {
                    let directory = Directory::new();
                    let cold = execute(MUL, multiplication(), pcs, zk, Some(&directory.0), mode).unwrap();
                    let warm = execute(MUL, multiplication(), pcs, zk, Some(&directory.0), mode).unwrap();
                    assert_real_proof(&cold, zk);
                    assert_real_proof(&warm, zk);
                    assert_eq!(cold.cache.commitment_hits, 0, "{pcs:?} zk={zk} {mode:?}");
                    assert_eq!(cold.cache.commitment_misses, 3);
                    assert_eq!(warm.cache.commitment_hits, 3);
                    assert_eq!(warm.cache.commitment_misses, 0);
                    if mode == CacheMode::All {
                        assert_eq!(cold.cache.opening_hits, 0);
                        assert_eq!(cold.cache.opening_misses, 3);
                        assert_eq!(warm.cache.opening_hits, 3, "{pcs:?} zk={zk}");
                        assert_eq!(warm.cache.opening_misses, 0);
                    } else {
                        assert_eq!(warm.cache.opening_hits, 0);
                        assert_eq!(warm.cache.opening_misses, 0);
                    }
                    assert!(warm.cache.saved_compute_s > 0.0);
                    assert_eq!(cold.openings, warm.openings);
                    let checks = verifier_calls(&cold);
                    assert!(!checks.is_empty());
                    assert!(checks.contains_key("verifier.pcs_verify"), "{checks:?}");
                    assert_eq!(checks, verifier_calls(&warm), "cached verifier skipped work: {pcs:?} zk={zk}");
                }
            }
        }
    });
}

#[test]
fn changed_or_invalid_witnesses_cannot_reuse_stale_commitments() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        for pcs in [Pcs::Hyrax, Pcs::Dory] {
            for zk in [false, true] {
                let directory = Directory::new();
                execute(MUL, multiplication(), pcs, zk, Some(&directory.0), CacheMode::All).unwrap();
                let mut changed = multiplication();
                changed["A"][0] = json!(6);
                changed["C"][0] = json!(12);
                let report = execute(MUL, changed.clone(), pcs, zk, Some(&directory.0), CacheMode::All).unwrap();
                assert_real_proof(&report, zk);
                assert_eq!(report.cache.commitment_misses, 2);
                assert_eq!(report.cache.commitment_hits, 1);
                let repeat = execute(MUL, changed.clone(), pcs, zk, Some(&directory.0), CacheMode::All).unwrap();
                assert_eq!(repeat.cache.commitment_hits, 3);
                assert_eq!(repeat.cache.opening_hits, 3);
                changed["C"][0] = json!(13);
                assert!(execute(MUL, changed, pcs, zk, Some(&directory.0), CacheMode::All).is_err(),
                    "invalid witness accepted from cache: {pcs:?} zk={zk}");
            }
        }
    });
}

#[test]
fn cache_namespaces_separate_backends_modes_and_hyrax_layouts() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let directory = Directory::new();
        for zk in [false, true] {
            for pcs in [Pcs::Hyrax, Pcs::Dory] {
                let report = execute(MUL, multiplication(), pcs, zk, Some(&directory.0), CacheMode::All).unwrap();
                assert_eq!(report.cache.commitment_hits, 0, "cross-backend/mode hit: {pcs:?} zk={zk}");
                assert_eq!(report.cache.opening_hits, 0);
            }
        }
        let tuned = run_configured(MUL, multiplication(), &mut StdRng::seed_from_u64(97431), |_, _| {}, true,
            RunOptions { pcs: Pcs::Hyrax, hyrax_row_offset: 1, cache_dir: Some(directory.0.clone()), cache_mode: CacheMode::All })
            .unwrap();
        assert_eq!(tuned.cache.commitment_hits, 0);
        assert_eq!(tuned.cache.opening_hits, 0);
        for pcs in [Pcs::Hyrax, Pcs::Dory] {
            let report = execute(MUL, multiplication(), pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            assert_eq!(report.cache.commitment_hits, 3);
            assert_eq!(report.cache.opening_hits, 3);
        }
    });
}

#[test]
fn cache_shares_identical_ordered_vectors_across_names_but_not_permutations_or_padding() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let renamed = MUL.replace('A', "Source").replace('B', "Target").replace('C', "Products");
        for pcs in [Pcs::Hyrax, Pcs::Dory] {
            let directory = Directory::new();
            let original = multiplication();
            execute(MUL, original.clone(), pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            let renamed_data = json!({"n":2,"Source":original["A"],"Target":original["B"],"Products":original["C"]});
            let shared = execute(&renamed, renamed_data, pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            assert_eq!(shared.cache.commitment_hits, 3, "vector names unexpectedly changed cache identity: {pcs:?}");
            assert_eq!(shared.cache.opening_hits, 3, "matching renamed openings were not reused: {pcs:?}");

            let permuted = json!({"n":2,"A":[2,1,4,3],"B":[3,2,5,4],"C":[6,2,20,12]});
            let reordered = execute(MUL, permuted, pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            assert_eq!(reordered.cache.commitment_hits, 0, "edge order must be bound: {pcs:?}");
            assert_eq!(reordered.cache.opening_hits, 0);

            let padded = json!({"n":3,"A":[1,2,3,4,0,0,0,0],"B":[2,3,4,5,0,0,0,0],"C":[2,6,12,20,0,0,0,0]});
            let resized = execute(MUL, padded, pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            assert_eq!(resized.cache.commitment_hits, 0, "vector domain must be bound: {pcs:?}");
            assert_eq!(resized.cache.opening_hits, 0);

            let integer_encoded = MUL.replace("\"field\"", "\"u64\"");
            let encoded = execute(&integer_encoded, original, pcs, true, Some(&directory.0), CacheMode::All).unwrap();
            assert_eq!(encoded.cache.commitment_hits, 0, "encoding must be bound: {pcs:?}");
        }
    });
}

#[test]
fn connected_graph_detectors_share_endpoint_and_histogram_commitments() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let (rank_source, rank) = graph_fixture("sybilrank");
        let (fuse_source, fuse) = graph_fixture("sybilfuse");
        let (ricc_source, ricc) = graph_fixture("ricc");
        for name in ["A", "B", "c_A", "c_B"] {
            assert_eq!(rank[name], fuse[name], "SybilRank/SybilFuse generate different {name}");
            assert_eq!(rank[name], ricc[name], "SybilRank/RICC generate different {name}");
        }
        for pcs in [Pcs::Hyrax, Pcs::Dory] {
            let directory = Directory::new();
            execute(rank_source, rank.clone(), pcs, true, Some(&directory.0), CacheMode::Commitments).unwrap();
            for (name, source, data) in [("sybilfuse", fuse_source, fuse.clone()), ("ricc", ricc_source, ricc.clone())] {
                let report = execute(source, data, pcs, true, Some(&directory.0), CacheMode::Commitments).unwrap();
                assert_real_proof(&report, true);
                assert!(report.cache.commitment_hits >= 4, "{name}, {pcs:?}: {:?}", report.cache);
                assert!(report.cache.commitment_misses > 0, "new detector-specific vectors must be committed");
            }
        }
    });
}
