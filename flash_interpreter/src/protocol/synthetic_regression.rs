//! Verify synthetic scheduling against real proofs of identical public shapes.
use super::{Report, run, run_synthetic};
use crate::generate_data;
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};

fn compare(proof: &str, source: &str, mut data: Value) {
    if proof == "fraudar" {
        let bits = data["f_bits"].as_u64().unwrap() as usize;
        let table = data["f"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>();
        data["setup"] = json!({"f":generate_data::public_setup(bits, &table).unwrap()});
    }
    let metadata = Value::Object(data.as_object().unwrap().iter()
        .filter(|(_, value)| value.is_number() || value.is_boolean() || value.is_string())
        .map(|(key, value)| (key.clone(), value.clone())).collect());
    assert!(metadata.as_object().unwrap().values().all(|v| !v.is_array() && !v.is_object()));
    let actual = run(source, data, &mut StdRng::seed_from_u64(712), |_, _| {})
        .unwrap_or_else(|e| panic!("{proof}: real proof failed: {e}"));
    let fake = run_synthetic(source, metadata, &mut StdRng::seed_from_u64(713))
        .unwrap_or_else(|e| panic!("{proof}: synthetic workload failed: {e}"));
    // Binary commitment storage is intentionally replaced with general storage,
    // but both have exactly the same PCS verifier and wire dimensions.
    fn counts(report: &Report) -> [usize; 11] {
        [report.commitments, report.public_commitments, report.derived_commitments,
         report.openings, report.sumchecks, report.fractional_sumchecks, report.rounds,
         report.zk_round_commitments, report.zk_scalar_commitments,
         report.zk_product_proofs, report.zk_linear_relations]
    }
    assert_eq!(counts(&actual), counts(&fake), "{proof} verifier schedule differs");
    assert_eq!(actual.zk_proof_bytes, fake.zk_proof_bytes, "{proof} relation message shape differs");
    assert_eq!(actual.synthetic_failures, 0);
    assert!(fake.synthetic_failures > 0);
}

#[test]
fn all_botnet_synthetic_counts_match_small_real_proofs() {
    let mut rng = StdRng::seed_from_u64(811);
    let cases = [
        ("kcore", include_str!("../../no_kcore.protocol"), generate_data::build("kcore", &[3, 4], 2, None, 8, None).unwrap()),
        ("aat", include_str!("../../aat.protocol"), generate_data::build("aat", &[4, 3, 3], 2, Some(4), 8, None).unwrap()),
        ("fraudar", include_str!("../../fraudar.protocol"), generate_data::build("fraudar", &[3, 3, 4], 2, None, 8, None).unwrap()),
        ("sybilrank", include_str!("../../sybilrank.protocol"), generate_data::sybilrank(3, 4, 2, 60, Some(1), None, 8, &mut rng).unwrap()),
        ("sybilfuse", include_str!("../../sybilfuse.protocol"), generate_data::sybilfuse(3, 4, 2, 16, 8, None, 8, &mut rng).unwrap()),
        ("copycatch", include_str!("../../copycatch.protocol"), generate_data::copycatch(3, 3, 4,
            &generate_data::CopyCatchConfig { iterations:2, pages:2, min_users:2, ..Default::default() }, 8, &mut rng).unwrap()),
        ("midas", include_str!("../../midas.protocol"), generate_data::midas(3, 4,
            &generate_data::MidasConfig { ticks:2, sketch_rows:2, sketch_bits:2, threshold:None }, 8, &mut rng).unwrap()),
        ("ricc", include_str!("../../ricc.protocol"), generate_data::ricc(3, 4, 2, 2, 16, Some(1), Some(1), None, 8, &mut rng).unwrap()),
    ];
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        for (proof, source, document) in cases {
            compare(proof, source, serde_json::to_value(document).unwrap());
        }
    });
}

#[test]
fn synthetic_parallel_openings_preserve_checks_and_separate_setup_time() {
    // AAT's final three openings share one commitment and are independent.
    // Insert harmless verifier barriers to construct a sequential reference.
    let source = include_str!("../../aat.protocol");
    let sequential = source.replace("\nopen ", "\nverifier assert(1 == 1)\nopen ");
    let parameters = super::synthetic::inputs("aat", 6).unwrap();
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let mut reports = Vec::new();
        for program in [source, sequential.as_str()] {
            let start = std::time::Instant::now();
            let report = run_synthetic(program, parameters.clone(), &mut StdRng::seed_from_u64(912)).unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            assert!(report.synthetic_generation_s + report.synthetic_pcs_s <= elapsed);
            assert!(report.synthetic_pcs_transcript_s + report.synthetic_pcs_msm_s <= report.synthetic_pcs_work_s);
            reports.push(report);
        }
        assert!(reports[0].synthetic_parallel_open_batches > 0);
        assert_eq!(reports[1].synthetic_parallel_open_batches, 0);
        assert!(reports[0].synthetic_failures > 0);
        assert_eq!(reports[0].synthetic_failures, reports[1].synthetic_failures);
        assert_eq!(reports[0].openings, reports[1].openings);
        assert_eq!(reports[0].zk_linear_relations, reports[1].zk_linear_relations);
        assert_eq!(reports[0].zk_proof_bytes, reports[1].zk_proof_bytes);
    });
}
