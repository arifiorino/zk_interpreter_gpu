//! Tests for the shared proof runtime and implementations.

mod ic1;

mod sybilfuse_tests {
    use crate::{generate_data, protocol};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::collections::{HashSet, VecDeque};

    const SOURCE: &str = include_str!("../sybilfuse.protocol");
    const DIGITS: [&str; 8] = ["L_Q", "L_R", "L_G", "L_Q_F", "L_R_F", "L_G_F", "L_F", "L_J"];

    fn generate(iterations: usize, limb_bits: usize, cutoff: Option<u64>) -> Value {
        serde_json::to_value(
            generate_data::sybilfuse(
                3,
                4,
                iterations,
                16,
                8,
                cutoff,
                limb_bits,
                &mut StdRng::seed_from_u64(7),
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn execute(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(41), |_, _| {})
    }

    fn numbers(data: &Value, key: &str) -> Vec<u64> {
        data[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap())
            .collect()
    }

    fn digits(values: &[u64], bits: usize, width: usize) -> Vec<u64> {
        values
            .iter()
            .flat_map(|&value| {
                (0..width / bits).map(move |i| (value >> (i * bits)) & ((1u64 << bits) - 1))
            })
            .collect()
    }

    fn rebuild_ranges(data: &mut Value) {
        let bits = data["limb_bits"].as_u64().unwrap() as usize;
        let d = numbers(data, "D");
        let r = numbers(data, "R");
        let rf = numbers(data, "R_F");
        let f = numbers(data, "F");
        let cutoff = data["cutoff"].as_u64().unwrap();
        let values = [
            numbers(data, "Q"),
            r.clone(),
            r.iter()
                .enumerate()
                .map(|(i, &r)| d[i % d.len()].wrapping_sub(1).wrapping_sub(r))
                .collect(),
            numbers(data, "Q_F"),
            rf.clone(),
            rf.iter()
                .zip(&d)
                .map(|(&r, &d)| d.wrapping_sub(1).wrapping_sub(r))
                .collect(),
            f.clone(),
            f.iter().map(|&f| f.wrapping_sub(cutoff)).collect(),
        ];
        let mut histogram = vec![0u64; 1 << bits];
        for (key, values) in DIGITS.into_iter().zip(values) {
            let width = if matches!(key, "L_R" | "L_G" | "L_R_F" | "L_G_F") {
                data["r_bits"].as_u64().unwrap() as usize
            } else {
                64
            };
            let encoded = digits(&values, bits, width);
            for &digit in &encoded {
                histogram[digit as usize] += 1;
            }
            data[key] = json!(encoded);
        }
        data["c_limb"] = json!(histogram);
    }

    fn rebuild_weight_histogram(data: &mut Value) {
        let mut histogram = vec![0u64; 1 << data["weight_bits"].as_u64().unwrap()];
        let minimum = data["edge_min"].as_u64().unwrap();
        let maximum = data["edge_max"].as_u64().unwrap();
        for weight in numbers(data, "W") {
            histogram[(weight - minimum) as usize] += 1;
            histogram[(maximum - weight) as usize] += 1;
        }
        data["c_W"] = json!(histogram);
    }

    #[test]
    fn sybilfuse_trace_matches_independent_scalar_weighted_walk_and_range_tables() {
        for (iterations, limb_bits) in [(1, 8), (2, 16), (4, 8)] {
            let data = generate(iterations, limb_bits, Some(0));
            assert_eq!(data, generate(iterations, limb_bits, Some(0)));
            let (a, b, w, i, q, r, f, qf, rf) = (
                numbers(&data, "A"),
                numbers(&data, "B"),
                numbers(&data, "W"),
                numbers(&data, "I"),
                numbers(&data, "Q"),
                numbers(&data, "R"),
                numbers(&data, "F"),
                numbers(&data, "Q_F"),
                numbers(&data, "R_F"),
            );
            let vertices = i.len();
            let mut adjacency = vec![Vec::new(); vertices];
            let mut ca = vec![0u64; vertices];
            let mut cb = vec![0u64; vertices];
            let mut seen = HashSet::new();
            for ((&a, &b), &w) in a.iter().zip(&b).zip(&w) {
                assert!(a < b && b < vertices as u64 && seen.insert((a, b)));
                ca[a as usize] += 1;
                cb[b as usize] += 1;
                adjacency[a as usize].push((b as usize, w));
                adjacency[b as usize].push((a as usize, w));
                assert!(
                    (data["edge_min"].as_u64().unwrap()..=data["edge_max"].as_u64().unwrap())
                        .contains(&w)
                );
            }
            let mut reachable = HashSet::from([0]);
            let mut queue = VecDeque::from([0]);
            while let Some(vertex) = queue.pop_front() {
                for &(neighbor, _) in &adjacency[vertex] {
                    if reachable.insert(neighbor) {
                        queue.push_back(neighbor);
                    }
                }
            }
            assert_eq!(reachable.len(), vertices);
            assert_eq!(numbers(&data, "c_A"), ca);
            assert_eq!(numbers(&data, "c_B"), cb);
            let d: Vec<u64> = adjacency
                .iter()
                .map(|neighbors| neighbors.iter().map(|&(_, w)| w).sum())
                .collect();
            assert_eq!(numbers(&data, "D"), d);
            let scale = 1u64 << data["scale_bits"].as_u64().unwrap();
            assert_eq!(data["node_min"], json!(scale.div_ceil(10)));
            assert_eq!(data["node_max"], json!(9 * scale / 10));
            let edge_scale = 1u64 << data["weight_bits"].as_u64().unwrap();
            assert_eq!(data["edge_min"], json!(edge_scale.div_ceil(10)));
            assert_eq!(data["edge_max"], json!(9 * edge_scale / 10));
            assert!(
                i.iter()
                    .all(|v| (scale.div_ceil(10)..=9 * scale / 10).contains(v))
            );
            let mut raw = i;
            for t in 0..iterations {
                for v in 0..vertices {
                    assert_eq!(q[t * vertices + v], raw[v] / d[v]);
                    assert_eq!(r[t * vertices + v], raw[v] % d[v]);
                }
                let next: Vec<u64> = adjacency
                    .iter()
                    .map(|neighbors| {
                        neighbors
                            .iter()
                            .map(|&(u, weight)| weight * q[t * vertices + u])
                            .sum()
                    })
                    .collect();
                assert_eq!(
                    raw.iter().sum::<u64>() - next.iter().sum::<u64>(),
                    r[t * vertices..(t + 1) * vertices].iter().sum::<u64>()
                );
                raw = next;
            }
            assert_eq!(f, raw);
            assert_eq!(
                qf,
                f.iter().zip(&d).map(|(&f, &d)| f / d).collect::<Vec<_>>()
            );
            assert_eq!(
                rf,
                f.iter().zip(&d).map(|(&f, &d)| f % d).collect::<Vec<_>>()
            );
            assert!(f.iter().zip(&qf).any(|(f, q)| f != q));
            let mut rebuilt = data.clone();
            rebuild_ranges(&mut rebuilt);
            rebuild_weight_histogram(&mut rebuilt);
            for key in DIGITS.into_iter().chain(["c_limb", "c_W"]) {
                assert_eq!(data[key], rebuilt[key], "incorrect {key}");
            }
        }
    }

    #[test]
    fn sybilfuse_verifies_zero_time_axis_multiple_iterations_and_raw_cutoff() {
        for (iterations, limbs) in [(1, 8), (2, 8), (4, 8), (2, 16)] {
            let data = generate(iterations, limbs, None);
            let minimum_raw = *numbers(&data, "F").iter().min().unwrap();
            assert_eq!(data["cutoff"], json!(minimum_raw));
            assert!(minimum_raw > *numbers(&data, "Q_F").iter().max().unwrap());
            execute(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn sybilfuse_compact_remainders_support_small_and_large_degree_widths() {
        for (n, m, score_bits, weight_bits, limb_bits, remainder_bits) in
            [(1, 0, 62, 4, 8, 8), (3, 4, 60, 16, 16, 32)]
        {
            let data = serde_json::to_value(
                generate_data::sybilfuse(
                    n,
                    m,
                    2,
                    score_bits,
                    weight_bits,
                    None,
                    limb_bits,
                    &mut StdRng::seed_from_u64(7),
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(data["r_bits"], json!(remainder_bits));
            assert_eq!(
                numbers(&data, "L_R").len(),
                (1 << n) * 2 * remainder_bits / limb_bits
            );
            let mut rebuilt = data.clone();
            rebuild_ranges(&mut rebuilt);
            for key in DIGITS.into_iter().chain(["c_limb"]) {
                assert_eq!(data[key], rebuilt[key]);
            }
            execute(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn sybilfuse_rejects_interior_quotients_and_remainders_with_rebuilt_range_witnesses() {
        let data = generate(4, 8, Some(0));
        execute(SOURCE, data.clone()).unwrap();
        let q = numbers(&data, "Q");
        let row = 8;
        let other = (row + 1..row + 8)
            .find(|&index| q[index] != q[row])
            .unwrap();
        let mut changed = data.clone();
        changed["Q"].as_array_mut().unwrap().swap(row, other);
        rebuild_ranges(&mut changed);
        let error = execute(SOURCE, changed).unwrap_err();
        assert!(error.contains("fractional"), "{error}");

        let mut changed = data;
        let degree = changed["D"][0].as_u64().unwrap();
        changed["R"][row] = json!((changed["R"][row].as_u64().unwrap() + 1) % degree);
        rebuild_ranges(&mut changed);
        let error = execute(SOURCE, changed).unwrap_err();
        assert!(error.contains("fractional"), "{error}");
    }

    #[test]
    fn sybilfuse_rejects_noncanonical_division_even_when_raw_score_is_preserved() {
        let mut data = generate(4, 8, Some(0));
        execute(SOURCE, data.clone()).unwrap();
        let index = (8..24)
            .find(|&index| data["Q"][index].as_u64().unwrap() > 0)
            .unwrap();
        let degree = data["D"][index % 8].as_u64().unwrap();
        let q = data["Q"][index].as_u64().unwrap();
        let r = data["R"][index].as_u64().unwrap();
        data["Q"][index] = json!(q - 1);
        data["R"][index] = json!(r + degree);
        assert_eq!(degree * q + r, degree * (q - 1) + r + degree);
        // The unsigned 64-bit encoding of a negative D-1-R cannot satisfy
        // recomposition in the proof field, although every digit is in range.
        rebuild_ranges(&mut data);
        let error = execute(SOURCE, data).unwrap_err();
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn sybilfuse_authenticates_degrees_weights_initial_trust_and_raw_final_scores() {
        let data = generate(2, 8, Some(0));
        execute(SOURCE, data.clone()).unwrap();
        for key in ["D", "W", "I", "F"] {
            let mut changed = data.clone();
            let old = changed[key][0].as_u64().unwrap();
            changed[key][0] = json!(
                if key == "W" && old == changed["edge_max"].as_u64().unwrap() {
                    old - 1
                } else {
                    old + 1
                }
            );
            if key == "W" {
                rebuild_weight_histogram(&mut changed);
            }
            if key == "F" {
                let f = changed["F"][0].as_u64().unwrap();
                let d = changed["D"][0].as_u64().unwrap();
                changed["Q_F"][0] = json!(f / d);
                changed["R_F"][0] = json!(f % d);
            }
            rebuild_ranges(&mut changed);
            assert!(execute(SOURCE, changed).is_err(), "accepted changed {key}");
        }
    }

    #[test]
    fn sybilfuse_rejects_threshold_violation_with_consistent_unsigned_digits() {
        let mut data = generate(2, 8, None);
        execute(SOURCE, data.clone()).unwrap();
        data["cutoff"] = json!(data["cutoff"].as_u64().unwrap() + 1);
        rebuild_ranges(&mut data);
        let error = execute(SOURCE, data).unwrap_err();
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn sybilfuse_checks_both_affine_initial_trust_bounds() {
        let data = generate(1, 8, Some(0));
        execute(SOURCE, data.clone()).unwrap();
        for value in [
            data["node_min"].as_u64().unwrap() - 1,
            data["node_max"].as_u64().unwrap() + 1,
        ] {
            let mut changed = data.clone();
            changed["I"][0] = json!(value);
            let error = execute(SOURCE, changed).unwrap_err();
            assert!(error.contains("sumcheck"), "{error}");
        }
    }

    #[test]
    fn sybilfuse_product_and_gather_reductions_require_complete_authentication() {
        let data = generate(2, 8, Some(0));
        execute(SOURCE, data.clone()).unwrap();
        for opening in [
            "open C_W(p_W_product.point) = pi_W_product.value",
            "open C_H_A(p_H_A_gather.point) = pi_H_A_gather.value",
            "open C_Q(p_Q_gather.point) = pi_Q_gather.value",
            "open C_Q(p_Q_shift.point) = pi_Q_shift.value",
        ] {
            assert!(SOURCE.contains(opening));
            let source = SOURCE.replace(opening, "");
            let error = execute(&source, data.clone()).unwrap_err();
            assert!(error.contains("unverified evaluation claims"), "{error}");
        }
        let stale_point = SOURCE.replace("routing_histogram(A,rho,n)", "routing_histogram(A,z,n)");
        assert!(execute(&stale_point, data.clone()).is_err());
        let wrong_product = SOURCE
            .replace(
                "W(e)*(g_X_B*Q_B(e)+g_X_A*Q_A(e))",
                "g_X_B*Q_B(e)+g_X_A*Q_A(e)",
            )
            .replace(
                "p_Q_A_product,p_Q_B_product,p_W_product",
                "p_Q_A_product,p_Q_B_product",
            )
            .replace("open C_W(p_W_product.point) = pi_W_product.value", "");
        let error = execute(&wrong_product, data).unwrap_err();
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn sybilfuse_generator_rejects_invalid_graphs_widths_iterations_and_cutoffs() {
        for (n, m, t, score, weight, cutoff, limbs) in [
            (0, 0, 1, 16, 8, None, 8),
            (32, 5, 1, 16, 8, None, 8),
            (3, 63, 1, 16, 8, None, 8),
            (3, 2, 1, 16, 8, None, 8),
            (2, 3, 1, 16, 8, None, 8),
            (3, 4, 0, 16, 8, None, 8),
            (3, 4, 3, 16, 8, None, 8),
            (3, 4, 2048, 16, 8, None, 8),
            (3, 4, 1, 3, 8, None, 8),
            (3, 4, 1, 61, 8, None, 8),
            (3, 4, 1, 16, 3, None, 8),
            (3, 4, 1, 16, 17, None, 8),
            (3, 4, 1, 16, 8, Some(u64::MAX), 8),
            (3, 4, 1, 16, 8, None, 12),
        ] {
            assert!(
                generate_data::sybilfuse(
                    n,
                    m,
                    t,
                    score,
                    weight,
                    cutoff,
                    limbs,
                    &mut StdRng::seed_from_u64(7)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn sybilfuse_cli_rejects_inapplicable_and_invalid_options_before_writing() {
        for args in [
            vec!["sybilfuse", "3", "4", "--trusted-count", "2"],
            vec!["sybilfuse", "3", "4", "--iterations", "3"],
            vec!["sybilfuse", "3", "4", "--weight-bits", "17"],
            vec!["sybilfuse", "3", "4", "--score-bits", "61"],
            vec!["sybilfuse", "3", "4", "--cutoff", "18446744073709551615"],
        ] {
            let args: Vec<std::ffi::OsString> = args.into_iter().map(Into::into).collect();
            assert!(generate_data::run(&args).is_err());
        }
    }
}

mod sybilrank_tests {
    use crate::{generate_data, protocol, sumcheck};
    use ark_bn254::Fr;
    use ark_std::{One, UniformRand};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const SOURCE: &str = include_str!("../sybilrank.protocol");

    fn generate(n: usize, m: usize, iterations: usize, limbs: usize) -> Value {
        serde_json::to_value(
            generate_data::sybilrank(
                n,
                m,
                iterations,
                60,
                None,
                None,
                limbs,
                &mut StdRng::seed_from_u64(7),
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn execute(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(41), |_, _| {})
    }

    fn numbers(data: &Value, name: &str) -> Vec<u64> {
        data[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }

    #[test]
    fn successor_and_limb_kernels_match_dense_multilinear_extensions() {
        let mut rng = StdRng::seed_from_u64(5);
        for h in 0..=4 {
            let q = sumcheck::point(h, &mut rng);
            let s = sumcheck::point(h, &mut rng);
            let a = sumcheck::bookeeping(&q);
            let b = sumcheck::bookeeping(&s);
            let dense: Fr = (0..(1 << h) - 1).map(|i| a[i] * b[i + 1]).sum();
            assert_eq!(protocol::history::shift_eq(&q, &s).unwrap(), dense);
        }
        for bits in [8, 16] {
            let point = sumcheck::point(if bits == 8 { 3 } else { 2 }, &mut rng);
            let table = (0..64 / bits)
                .map(|i| Fr::from(1u64 << (bits * i)))
                .collect();
            assert_eq!(
                protocol::history::limb_weight(&point, bits).unwrap(),
                sumcheck::evaluate(table, &point)
            );
        }
        assert!(protocol::history::shift_eq(&[], &[Fr::one()]).is_err());
        assert!(protocol::history::limb_weight(&[], 16).is_err());
        assert!(protocol::history::limb_weight(&[Fr::rand(&mut rng)], 7).is_err());
    }

    #[test]
    fn fixed_point_trace_matches_an_independent_undirected_walk() {
        let data = generate(5, 7, 8, 8);
        let (a, b, q, r, f, rf) = (
            numbers(&data, "A"),
            numbers(&data, "B"),
            numbers(&data, "Q"),
            numbers(&data, "R"),
            numbers(&data, "F"),
            numbers(&data, "R_F"),
        );
        let vertices = 32;
        let mut degree = vec![0u64; vertices];
        let mut seen = std::collections::HashSet::new();
        for (&a, &b) in a.iter().zip(&b) {
            assert!(a < b && b < vertices as u64 && seen.insert((a, b)));
            degree[a as usize] += 1;
            degree[b as usize] += 1;
        }
        assert!(degree.iter().all(|&d| d > 0));
        let words = numbers(&data["S"], "words");
        let mass = data["seed_mass"].as_u64().unwrap();
        let mut trust: Vec<u64> = (0..vertices)
            .map(|v| mass * ((words[v / 64] >> (v % 64)) & 1))
            .collect();
        let scale = 1u64 << data["scale_bits"].as_u64().unwrap();
        assert_eq!(trust.iter().sum::<u64>(), scale);
        for t in 0..8 {
            for v in 0..vertices {
                assert_eq!(q[t * vertices + v], trust[v] / degree[v]);
                assert_eq!(r[t * vertices + v], trust[v] % degree[v]);
            }
            let mut next = vec![0; vertices];
            for (&a, &b) in a.iter().zip(&b) {
                next[a as usize] += q[t * vertices + b as usize];
                next[b as usize] += q[t * vertices + a as usize];
            }
            assert_eq!(
                trust.iter().sum::<u64>() - next.iter().sum::<u64>(),
                r[t * vertices..(t + 1) * vertices].iter().sum::<u64>()
            );
            trust = next;
        }
        for v in 0..vertices {
            assert_eq!(f[v], trust[v] / degree[v]);
            assert_eq!(rf[v], trust[v] % degree[v]);
        }
        let digits = numbers(&data, "L_Q");
        for (&score, limbs) in q.iter().zip(digits.chunks_exact(8)) {
            assert_eq!(
                score,
                limbs
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| l << (8 * i))
                    .sum::<u64>()
            );
        }
        assert_eq!(
            numbers(&data, "c_limb").iter().sum::<u64>(),
            (digits.len() + 2 * vertices * 8) as u64
        );
    }

    #[test]
    fn sybilrank_verifies_zero_time_axis_and_batched_iterations() {
        for (n, m, iterations, bits) in [(1, 0, 1, 8), (3, 4, 4, 8), (4, 5, 32, 8), (3, 4, 2, 16)] {
            let report = execute(SOURCE, generate(n, m, iterations, bits)).unwrap();
            assert_eq!(report.commitments, 16);
            assert_eq!(report.binary_commitments, 1);
            assert_eq!(report.fractional_sumchecks, 3);
            assert_eq!(report.sumchecks, 8);
        }
    }

    #[test]
    fn sybilrank_rejects_wrong_scores_remainders_degrees_limbs_and_cutoff() {
        let data = generate(3, 4, 4, 8);
        for key in [
            "Q", "R", "F", "R_F", "G", "G_F", "c_A", "L_Q", "L_F", "L_J", "c_limb", "c_rem",
        ] {
            let mut changed = data.clone();
            changed[key][0] = json!(changed[key][0].as_u64().unwrap() + 1);
            assert!(execute(SOURCE, changed).is_err(), "accepted changed {key}");
        }
        let mut changed = data.clone();
        changed["cutoff"] = json!(data["cutoff"].as_u64().unwrap() + 1);
        assert!(execute(SOURCE, changed).is_err());
        let missing_open =
            SOURCE.replace("open C_H_A(p_H_A_gather.point) = pi_H_A_gather.value", "");
        assert!(
            execute(&missing_open, data)
                .unwrap_err()
                .contains("unverified evaluation claims")
        );
    }

    #[test]
    fn time_batching_rejects_an_interior_iteration_with_consistent_range_witnesses() {
        let data = generate(3, 4, 4, 8);
        // Swap two complete score/digit records after initialization. The digit
        // multiset is unchanged, so only the iteration equations detect this.
        let q = numbers(&data, "Q");
        let row = 16;
        let other = (row + 1..row + 8).find(|&i| q[i] != q[row]).unwrap();
        let mut changed = data.clone();
        changed["Q"].as_array_mut().unwrap().swap(row, other);
        for digit in 0..8 {
            changed["L_Q"]
                .as_array_mut()
                .unwrap()
                .swap(row * 8 + digit, other * 8 + digit);
        }
        assert!(execute(SOURCE, changed).unwrap_err().contains("fractional"));

        // Change one interior division remainder, keeping its gap and all
        // range counts consistent. The batched walk must still reject it.
        let mut changed = data;
        let degree = changed["c_A"][0].as_u64().unwrap() + changed["c_B"][0].as_u64().unwrap();
        let remainder = (changed["R"][row].as_u64().unwrap() + 1) % degree;
        changed["R"][row] = json!(remainder);
        changed["G"][row] = json!(degree - 1 - remainder);
        let mut counts = vec![0u64; 1 << changed["d_bits"].as_u64().unwrap()];
        for key in ["R", "R_F", "G", "G_F"] {
            for value in numbers(&changed, key) {
                counts[value as usize] += 1;
            }
        }
        changed["c_rem"] = json!(counts);
        assert!(execute(SOURCE, changed).unwrap_err().contains("fractional"));
    }

    #[test]
    fn blocked_history_projection_is_authenticated_by_the_opposite_axis() {
        let source = r#"
prover Q = input("Q",[13,2],"u16")
commit C_Q Q
verifier q $= F^13
prover P = contract(Q,q)
commit C_P P
verifier r $= F^2
open C_P(r) = p
sumcheck p [p_Q] lambda t: eq(q,t)*Q(t,r)
open C_Q(p_Q.point) = pi_Q.value
"#;
        let values: Vec<u16> = (0..1 << 15).map(|i| (i * 37) as u16).collect();
        assert!(execute(source, json!({"Q":values})).is_ok());
    }

    #[test]
    fn routing_histogram_matches_an_independent_weighted_logup() {
        let source = r#"
verifier m = public_uint("m")
verifier n = public_uint("n")
prover I = input("I",[m],"u64")
commit C_I I
verifier z $= F^m
prover H = routing_histogram(I,z,n)
commit C_H H
verifier beta $= F
fractional_sumcheck [p_I,p_H] [m,n] [lambda e: eq(z,e),lambda v: -H(v)] [lambda e: beta-I(e),lambda v: beta-id(v)]
open C_I(p_I.point) = pi_I.value
open C_H(p_H.point) = pi_H.value
"#;
        for (m, n) in [(0, 0), (3, 3), (11, 3)] {
            let indices: Vec<u64> = (0..1 << m)
                .map(|e| ((e * 31 + 7) % (1 << n)) as u64)
                .collect();
            assert!(execute(source, json!({"m":m,"n":n,"I":indices})).is_ok());
        }
        // Out-of-range edges must be rejected even when they receive zero weight.
        let invalid = source.replace("verifier z $= F^m", "verifier z = bit_point(0,m)");
        assert!(
            execute(&invalid, json!({"m":1,"n":1,"I":[0,2]}))
                .unwrap_err()
                .contains("outside")
        );
    }

    #[test]
    fn routed_gathers_require_correct_histograms_fresh_mixers_and_prior_commitments() {
        let data = generate(3, 4, 4, 8);
        let wrong_histogram =
            SOURCE.replace("routing_histogram(A,z,n)", "routing_histogram(B,z,n)");
        assert!(execute(&wrong_histogram, data.clone()).is_err());
        let stale_mixer = SOURCE.replace("verifier g_1 $= F", "verifier g_1 = 1");
        assert!(
            execute(&stale_mixer, data.clone())
                .unwrap_err()
                .contains("coefficient")
        );
        let late_commitment = SOURCE.replace("commit C_H_A H_A\n", "").replace(
            "verifier beta_h_A $= F",
            "verifier beta_h_A $= F\ncommit C_H_A H_A",
        );
        assert!(
            execute(&late_commitment, data)
                .unwrap_err()
                .contains("commit all protocol anchors")
        );
    }

    #[test]
    fn fractional_grouped_calls_keep_distinct_projections_and_full_opening_points() {
        let source = r#"
prover Q = input("Q",[1,2],"u64")
commit C_Q Q
verifier a $= F^1
verifier b $= F^1
verifier alpha $= F
verifier beta $= F
fractional_sumcheck [p_a,p_b,p_c,p_d] [2,2] [lambda i: Q(a,i)+alpha*Q(b,i),lambda i: -Q(a,i)-alpha*Q(b,i)] [lambda i: beta-id(i),lambda i: beta-id(i)]
open C_Q(p_a.point) = pi_a.value
open C_Q(p_b.point) = pi_b.value
open C_Q(p_c.point) = pi_c.value
open C_Q(p_d.point) = pi_d.value
"#;
        let data = json!({"Q":[1,2,3,4,5,6,7,8]});
        let report = execute(source, data.clone()).unwrap();
        assert_eq!(report.openings, 4);
        assert_eq!(report.rounds, 7);
        let wrong = source.replace("Q(b,i)", "Q(i,b)");
        assert!(execute(&wrong, data).is_err());
    }

    #[test]
    fn invalid_sybilrank_generator_options_are_rejected() {
        for (n, m, t, scale, seeds, cutoff, bits) in [
            (0, 0, 4, 60, None, None, 8),
            (3, 2, 4, 60, None, None, 8),
            (3, 4, 3, 60, None, None, 8),
            (3, 4, 2048, 60, None, None, 8),
            (3, 4, 4, 63, None, None, 8),
            (3, 4, 4, 60, Some(3), None, 8),
            (3, 4, 4, 1, Some(8), None, 8),
            (3, 4, 4, 60, None, Some(u64::MAX), 8),
            (3, 4, 4, 60, None, None, 12),
        ] {
            assert!(
                generate_data::sybilrank(
                    n,
                    m,
                    t,
                    scale,
                    seeds,
                    cutoff,
                    bits,
                    &mut StdRng::seed_from_u64(1)
                )
                .is_err()
            );
        }
    }
}

fn prepare(inputs: &mut serde_json::Value) -> Result<(), String> {
    let bits = inputs["f_bits"]
        .as_u64()
        .filter(|&bits| bits <= 32)
        .ok_or("f_bits must be in [0,32]")? as usize;
    let values = inputs["f"]
        .as_array()
        .ok_or("setup requires the public f table")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .ok_or("f entries must be u64 integers".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    inputs["setup"] = serde_json::json!({"f":crate::generate_data::public_setup(bits,&values)?});
    Ok(())
}

mod fractional_gkr {
    use crate::{protocol::fractional_sumcheck::gkr::*, sumcheck};
    use ark_bn254::Fr;
    use ark_std::{One, Zero};
    use rand::{RngCore, SeedableRng, rngs::StdRng};

    fn rng() -> StdRng {
        StdRng::seed_from_u64(92)
    }

    fn range_tables(query_bits: usize, table_bits: usize) -> Vec<(Vec<Fr>, Vec<Fr>)> {
        let source: Vec<_> = (0..1 << query_bits)
            .map(|i| i % (1 << table_bits))
            .collect();
        let mut histogram = vec![0u64; 1 << table_bits];
        for &value in &source {
            histogram[value] += 1;
        }
        let beta = Fr::from(999);
        vec![
            (
                vec![Fr::one(); source.len()],
                source.iter().map(|&x| beta - Fr::from(x as u64)).collect(),
            ),
            (
                histogram.iter().map(|&count| -Fr::from(count)).collect(),
                (0..histogram.len())
                    .map(|i| beta - Fr::from(i as u64))
                    .collect(),
            ),
        ]
    }

    fn tree() -> Tree {
        Tree::new(
            (0..8)
                .map(|i| Fraction {
                    p: Fr::from(i + 1),
                    q: Fr::from(i + 101),
                })
                .collect(),
        )
    }

    #[test]
    fn tree_authenticates_wide_field_counts_and_terminal_values() {
        let counts = [1u64 << 34, 0, u64::MAX, 1];
        let denominators: Vec<_> = (0..4).map(|i| Fr::from(999 - i)).collect();
        let leaves = counts
            .iter()
            .zip(&denominators)
            .map(|(&count, &q)| Fraction {
                p: Fr::from(count),
                q,
            })
            .collect();
        let (proof, count, denominator) = Tree::new(leaves).prove_checked(&mut rng()).unwrap();
        assert_eq!(
            verify_tree(&proof, 2, &mut rng()),
            Some(vec![(count.clone(), denominator.clone())])
        );
        assert_eq!(
            count.value,
            sumcheck::evaluate(
                counts.iter().map(|&value| Fr::from(value)).collect(),
                &count.point
            )
        );
        assert_eq!(
            denominator.value,
            sumcheck::evaluate(denominators, &denominator.point)
        );
    }

    #[test]
    fn parallel_fraction_trees_match_single_worker() {
        let tables = range_tables(12, 8);
        let mut expected = None;
        for threads in [1, 4, 16] {
            let claims = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| prove_fractional_checked(tables.clone(), &mut rng()).unwrap());
            if let Some(ref expected) = expected {
                assert_eq!(&claims, expected);
            } else {
                expected = Some(claims);
            }
        }
    }

    #[test]
    fn zero_challenges_handle_zero_eq_factors() {
        use rand::rngs::mock::StepRng;
        let (proof, p, q) = tree().prove_checked(&mut StepRng::new(0, 0)).unwrap();
        assert_eq!(
            verify_tree(&proof, 3, &mut StepRng::new(0, 0)),
            Some(vec![(p, q)])
        );
        let tables = range_tables(3, 2);
        let claims = prove_fractional_checked(tables.clone(), &mut StepRng::new(0, 0)).unwrap();
        for ((numerator, denominator), (p, q)) in tables.into_iter().zip(claims) {
            assert_eq!(p.value, sumcheck::evaluate(numerator, &p.point));
            assert_eq!(q.value, sumcheck::evaluate(denominator, &q.point));
        }
    }

    #[test]
    fn checked_fractional_gkr_authenticates_leaves_with_different_dimensions() {
        for (query_bits, table_bits) in [(0, 0), (0, 2), (3, 1), (4, 3)] {
            let tables = range_tables(query_bits, table_bits);
            let claims = prove_fractional_checked(tables.clone(), &mut rng()).unwrap();
            for ((numerator, denominator), (p, q)) in tables.into_iter().zip(claims) {
                assert_eq!(p.point, q.point);
                assert_eq!(p.value, sumcheck::evaluate(numerator, &p.point));
                assert_eq!(q.value, sumcheck::evaluate(denominator, &q.point));
            }
        }
    }

    #[test]
    fn checked_fractional_gkr_rejects_false_roots_and_poles_before_randomness() {
        for tables in [
            vec![(vec![Fr::one()], vec![Fr::from(2)])],
            vec![(vec![Fr::one()], vec![Fr::zero()])],
            vec![(vec![Fr::one(); 3], vec![Fr::one(); 3])],
            vec![(vec![Fr::one(); 2], vec![Fr::one()])],
        ] {
            let mut actual = rng();
            let mut untouched = actual.clone();
            assert!(prove_fractional_checked(tables, &mut actual).is_err());
            assert_eq!(actual.next_u64(), untouched.next_u64());
        }
    }

    #[test]
    fn direct_fraction_leaves_preserve_claims_and_reject_malformed_trees() {
        for (query_bits, table_bits) in [(0, 0), (0, 3), (5, 2)] {
            let tables = range_tables(query_bits, table_bits);
            let leaves = tables
                .iter()
                .map(|(p, q)| p.iter().zip(q).map(|(&p, &q)| Fraction { p, q }).collect())
                .collect();
            let mut original = rng();
            let mut direct = original.clone();
            assert_eq!(
                prove_fractional_checked(tables, &mut original).unwrap(),
                prove_fractional_leaves_checked(leaves, &mut direct).unwrap()
            );
            assert_eq!(original.next_u64(), direct.next_u64());
        }
        for leaves in [
            vec![],
            vec![vec![]],
            vec![vec![
                Fraction {
                    p: Fr::zero(),
                    q: Fr::one()
                };
                3
            ]],
            vec![vec![Fraction {
                p: Fr::one(),
                q: Fr::zero(),
            }]],
            vec![vec![Fraction {
                p: Fr::one(),
                q: Fr::one(),
            }]],
        ] {
            let mut actual = rng();
            let mut untouched = actual.clone();
            assert!(prove_fractional_leaves_checked(leaves, &mut actual).is_err());
            assert_eq!(actual.next_u64(), untouched.next_u64());
        }
    }

    #[test]
    fn equal_depth_trees_share_challenges_and_leaf_points() {
        let mut tables = range_tables(4, 4);
        tables.extend(range_tables(4, 2));
        let claims = prove_fractional_checked(tables.clone(), &mut rng()).unwrap();
        for ((numerator, denominator), (p, q)) in tables.iter().zip(&claims) {
            assert_eq!(p.value, sumcheck::evaluate(numerator.clone(), &p.point));
            assert_eq!(q.value, sumcheck::evaluate(denominator.clone(), &q.point));
        }
        // Trees 0, 1, and 2 have 16 leaves; tree 3 has 4 and forms its own batch.
        assert!(
            claims[..3]
                .iter()
                .all(|(p, _)| p.point == claims[0].0.point)
        );
        assert_ne!(claims[3].0.point.len(), claims[0].0.point.len());
        let trees: Vec<_> = tables[..3]
            .iter()
            .map(|(p, q)| Tree::new(p.iter().zip(q).map(|(&p, &q)| Fraction { p, q }).collect()))
            .collect();
        let batch: Vec<_> = trees.iter().collect();
        let (proof, batch_claims) = prove_batch(&batch, &mut rng()).unwrap();
        assert_eq!(verify_tree(&proof, 4, &mut rng()), Some(batch_claims));
        let mut bad = proof.clone();
        bad.layers[3].children[2][1].q += Fr::one();
        assert!(verify_tree(&bad, 4, &mut rng()).is_none());
        let mut bad = proof;
        bad.layers[2].children.pop();
        assert!(verify_tree(&bad, 4, &mut rng()).is_none());
    }

    #[test]
    fn verifier_rejects_tampered_roots_messages_children_and_layer_counts() {
        let (proof, p, q) = tree().prove_checked(&mut rng()).unwrap();
        let check = |proof: &TreeProof| verify_tree(proof, 3, &mut rng());
        assert_eq!(check(&proof), Some(vec![(p, q)]));
        let mut bad = proof.clone();
        bad.roots[0].p += Fr::one();
        assert!(check(&bad).is_none());
        let mut bad = proof.clone();
        bad.layers[1].messages[0][2] += Fr::one();
        assert!(check(&bad).is_none());
        let mut bad = proof.clone();
        bad.layers[2].children[0][0].p += Fr::one();
        assert!(check(&bad).is_none());
        let mut bad = proof.clone();
        bad.layers.pop();
        assert!(check(&bad).is_none());
        let mut bad = proof;
        bad.layers[0].messages.push([Fr::one(); 3]);
        assert!(check(&bad).is_none());
    }
}

mod sumcheck {
    use crate::sumcheck::*;
    use ark_bn254::Fr;
    use ark_std::{One, Zero};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn product_reduces_to_input_evaluations() {
        let a: Vec<_> = (0..8).map(Fr::from).collect();
        let b: Vec<_> = (8..16).map(Fr::from).collect();
        let claim = a.iter().zip(&b).map(|(a, b)| *a * b).sum();
        let (r, values) = prove_checked(
            vec![a.clone(), b.clone()],
            2,
            claim,
            |v| v[0] * v[1],
            &mut StdRng::seed_from_u64(7),
        )
        .unwrap();
        assert_eq!(values, vec![evaluate(a, &r), evaluate(b, &r)]);
    }

    #[test]
    fn rejects_wrong_claim() {
        let error = prove_checked(
            vec![vec![Fr::one(); 4]],
            1,
            Fr::zero(),
            |v| v[0],
            &mut StdRng::seed_from_u64(7),
        )
        .unwrap_err();
        // The prover derives s(1) from the claim, so the terminal check rejects it.
        assert!(error.contains("sumcheck terminal mismatch"), "{error}");
    }
}

mod bit_plane_soundness {
    use crate::{
        hyrax::{Hyrax, general::GeneralKey},
        sumcheck::{self, Claim, bookeeping},
    };
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::{One, UniformRand, Zero};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn weighted_opening_and_bit_sumchecks_do_not_prove_range() {
        let mut rng = StdRng::seed_from_u64(12345);
        // Fix X before the verifier's challenges. 4 is outside the two-bit range.
        let values = vec![Fr::from(4); 2];
        let key = GeneralKey::new(1, 1);
        let committed = key.commit(&values, &mut rng);
        let mut forgeries = 0;
        for _ in 0..64 {
            let q = Fr::rand(&mut rng);
            let variance = Fr::from(25) * q * (Fr::one() - q);
            let Some(d) = variance.inverse().and_then(|v| (-Fr::from(6) * v).sqrt()) else {
                continue; // This explicit attack aborts for about half of the q's.
            };
            // Choose both intermediate polynomials after q, before sumcheck rounds.
            let mu = Fr::from(6) / Fr::from(5);
            let high = vec![mu - q * d, mu + (Fr::one() - q) * d];
            let low: Vec<_> = high
                .iter()
                .map(|&v| Fr::from(4) - Fr::from(2) * v)
                .collect();
            assert!(low.iter().chain(&high).any(|v| !v.is_zero() && !v.is_one()));
            let shared = StdRng::from_rng(&mut rng).unwrap();
            let claims: Vec<_> = [low, high]
                .into_iter()
                .map(|plane| {
                    // A true cubic message for the fake plane, with initial sum zero.
                    let (point, values) = sumcheck::prove_checked(
                        vec![bookeeping(&[q]), plane],
                        3,
                        Fr::zero(),
                        |v| v[0] * v[1] * (v[1] - Fr::one()),
                        &mut shared.clone(),
                    )
                    .unwrap();
                    assert_eq!(values[0], sumcheck::eq(&[q], &point));
                    Claim {
                        point,
                        value: values[1],
                    }
                })
                .collect();
            assert_eq!(claims[0].point, claims[1].point);
            let combined = Claim {
                point: claims[0].point.clone(),
                value: claims[0].value + Fr::from(2) * claims[1].value,
            };
            assert_eq!(combined.value, Fr::from(4));
            let opening = key.open(&values, &committed, &combined.point, &mut rng);
            assert!(key.verify(&committed.0, &combined, &opening));
            forgeries += 1;
        }
        assert!(
            forgeries >= 16,
            "the attack should succeed with constant probability"
        );
        println!("Accepted {forgeries}/64 forged two-bit range proofs for X=[4,4]");
    }
}

mod binary_hyrax {
    use crate::hyrax::{
        Hyrax, HyraxPCS,
        binary::{BinaryKey, BinaryPolynomial},
    };
    use crate::sumcheck;
    use crate::sumcheck::Claim;
    use ark_bn254::{Fr, G1Projective};
    use ark_ec::{CurveGroup, VariableBaseMSM};
    use ark_poly_commit::{LabeledCommitment, PolynomialCommitment, hyrax::HyraxCommitment};
    use ark_std::One;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn packed_rectangular_commitments_match_msm_and_authenticate_evaluations() {
        let mut rng = StdRng::seed_from_u64(94);
        for n in [0, 1, 5, 6, 9, 13] {
            let len = 1usize << n;
            for stride in [1, 3, usize::MAX] {
                let bits: Vec<_> = (0..len)
                    .map(|i| stride != usize::MAX && i % stride == 0)
                    .collect();
                let mut packed = vec![0u64; len.div_ceil(64)];
                for (i, &bit) in bits.iter().enumerate() {
                    packed[i / 64] |= u64::from(bit) << (i % 64);
                }
                for row_vars in 0..=n {
                    let rows = 1 << row_vars;
                    let cols = len / rows;
                    let poly = BinaryPolynomial::from_packed_with_rows(len, &packed, rows);
                    let key = BinaryKey::with_rows(n, rows);
                    let committed = key.commit(&poly, &mut rng);
                    let (commitment, state) = (&committed.0, &committed.1);
                    for row in 0..rows {
                        let scalars: Vec<_> = (0..cols)
                            .map(|col| Fr::from(bits[col * rows + row]))
                            .collect();
                        let expected = (G1Projective::msm(&key.0.key.com_key, &scalars).unwrap()
                            + key.0.key.h * state.randomness[row])
                            .into_affine();
                        assert_eq!(commitment.commitment().row_coms[row], expected);
                    }
                    let point = sumcheck::point(n, &mut rng);
                    let mut claim = Claim {
                        value: sumcheck::evaluate(
                            bits.iter().map(|&v| Fr::from(v)).collect(),
                            &point,
                        ),
                        point,
                    };
                    let opening = key.open(&poly, &committed, &claim.point, &mut rng);
                    assert_eq!(opening.proof[0].z.len(), cols);
                    assert!(key.verify(&commitment, &claim, &opening));
                    if rows == cols {
                        assert!(
                            HyraxPCS::check(
                                &key.0.key,
                                [commitment],
                                &key.0.point(&claim.point),
                                [claim.value],
                                &opening.proof,
                                // arkworks absorbs the key itself; start unkeyed.
                                &mut <ark_crypto_primitives::sponge::poseidon::PoseidonSponge<Fr> as ark_crypto_primitives::sponge::CryptographicSponge>::new(
                                    &key.0.sponge.parameters
                                ),
                                None,
                            )
                            .unwrap()
                        );
                    }
                    claim.value += Fr::one();
                    assert!(!key.verify(&commitment, &claim, &opening));
                }
            }
        }
    }

    #[test]
    fn rejects_wrong_witness_blinding_point_commitment_and_malformed_proof() {
        let mut rng = StdRng::seed_from_u64(72);
        let key = BinaryKey::with_rows(3, 2);
        let poly = BinaryPolynomial::from_packed_with_rows(8, &[0b00100010], 2);
        let mut committed = key.commit(&poly, &mut rng);
        let claim = Claim {
            point: vec![Fr::from(2), Fr::from(3), Fr::from(4)],
            value: Fr::from(-8),
        };
        let mut opening = key.open(&poly, &committed, &claim.point, &mut rng);
        assert!(key.verify(&committed.0, &claim, &opening));
        let wrong = BinaryPolynomial::from_packed_with_rows(8, &[0b00010010], 2);
        let wrong_opening = key.open(&wrong, &committed, &claim.point, &mut rng);
        assert!(!key.verify(&committed.0, &claim, &wrong_opening));
        committed.1.randomness[0] += Fr::one();
        let wrong_opening = key.open(&poly, &committed, &claim.point, &mut rng);
        assert!(!key.verify(&committed.0, &claim, &wrong_opening));
        let mut wrong_point = claim.clone();
        wrong_point.point[1] += Fr::one();
        assert!(!key.verify(&committed.0, &wrong_point, &opening));
        let other = BinaryKey::with_rows(3, 4);
        assert!(!other.verify(&committed.0, &claim, &opening));
        opening.proof[0].z[0] += Fr::one();
        assert!(!key.verify(&committed.0, &claim, &opening));
        opening.proof[0].z[0] -= Fr::one();
        let original_rows = committed.0.commitment().row_coms.clone();
        let mut rows = original_rows.clone();
        rows[0] = (rows[0] + key.0.key.h).into_affine();
        committed.0 =
            LabeledCommitment::new("binary".into(), HyraxCommitment { row_coms: rows }, Some(1));
        assert!(!key.verify(&committed.0, &claim, &opening));
        committed.0 = LabeledCommitment::new(
            "binary".into(),
            HyraxCommitment {
                row_coms: original_rows,
            },
            Some(1),
        );
        opening.proof[0].z.pop();
        assert!(!key.verify(&committed.0, &claim, &opening));
        opening.proof.clear();
        assert!(!key.verify(&committed.0, &claim, &opening));
    }

    #[test]
    #[should_panic(expected = "nonzero binary padding")]
    fn rejects_nonzero_padding() {
        BinaryPolynomial::from_packed_with_rows(4, &[1 << 4], 2);
    }

    #[test]
    #[should_panic(expected = "witness layout mismatch")]
    fn rejects_witness_with_different_dimensions() {
        let mut rng = StdRng::seed_from_u64(76);
        let key = BinaryKey::with_rows(6, 4);
        key.commit(
            &BinaryPolynomial::from_packed_with_rows(64, &[0b10000010], 8),
            &mut rng,
        );
    }
}

mod general_hyrax {
    use crate::hyrax::{Hyrax, general::GeneralKey};
    use crate::sumcheck;
    use crate::sumcheck::Claim;
    use ark_bn254::{Fr, G1Projective};
    use ark_ec::CurveGroup;
    use ark_std::UniformRand;

    #[test]
    fn small_scalar_msm_matches_arkworks_for_every_bit_width() {
        use ark_ec::VariableBaseMSM;
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(3);
        let key = GeneralKey::new(10, 1);
        let bases = &key.0.key.com_key;
        for bits in [0, 1, 2, 7, 13, 22, 40, 64] {
            for len in [1, 5, 64, bases.len()] {
                let scalars: Vec<u64> = (0..len)
                    .map(|_| rng.r#gen::<u64>() >> (64 - bits.max(1)) >> (bits == 0) as u32)
                    .collect();
                let field: Vec<_> = scalars.iter().map(|&s| Fr::from(s)).collect();
                assert_eq!(
                    crate::hyrax::msm_small(&bases[..len], &scalars),
                    G1Projective::msm(&bases[..len], &field).unwrap(),
                    "bits={bits} len={len}"
                );
            }
        }
    }

    #[test]
    fn small_integer_commitments_and_openings_match_field_witnesses() {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(5);
        for (n, rows) in [(0, 1), (3, 2), (6, 8)] {
            let key = GeneralKey::new(n, rows);
            let values: Vec<u64> = (0..1 << n).map(|_| rng.gen_range(0..1 << 20)).collect();
            let field: Vec<_> = values.iter().map(|&v| Fr::from(v)).collect();
            let small = key.commit_small(&values, &mut StdRng::seed_from_u64(9));
            let dense = key.commit(&field, &mut StdRng::seed_from_u64(9));
            assert_eq!(small.0.commitment().row_coms, dense.0.commitment().row_coms);
            let point: Vec<_> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            let claim = Claim {
                point: point.clone(),
                value: sumcheck::evaluate(field, &point),
            };
            let opening = key.open_small(&values, &small, &point, &mut rng);
            assert!(key.verify(&small.0, &claim, &opening));
            let wrong = Claim {
                value: claim.value + Fr::from(1),
                ..claim
            };
            assert!(!key.verify(&small.0, &wrong, &opening));
        }
    }
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn field_rows_and_openings_match_direct_computation() {
        let mut rng = StdRng::seed_from_u64(91);
        for n in [0, 1, 4, 7] {
            let values: Vec<_> = (0..1 << n).map(|_| Fr::rand(&mut rng)).collect();
            for row_vars in 0..=n {
                let key = GeneralKey::new(n, 1 << row_vars);
                let committed = key.commit(&values, &mut rng);
                for row in 0..1 << row_vars {
                    let expected: G1Projective = key
                        .0
                        .key
                        .com_key
                        .iter()
                        .enumerate()
                        .map(|(col, g)| *g * values[(col << row_vars) + row])
                        .sum();
                    assert_eq!(
                        committed.0.commitment().row_coms[row],
                        (expected + key.0.key.h * committed.1.randomness[row]).into_affine()
                    );
                }
                let point = sumcheck::point(n, &mut rng);
                let mut claim = Claim {
                    value: sumcheck::evaluate(values.clone(), &point),
                    point,
                };
                let opening = key.open(&values, &committed, &claim.point, &mut rng);
                assert!(key.verify(&committed.0, &claim, &opening));
                claim.value += Fr::from(1);
                assert!(!key.verify(&committed.0, &claim, &opening));
            }
        }
    }

    #[test]
    fn derived_delta_and_unblinded_constants_open_for_rectangular_layouts() {
        let mut rng = StdRng::seed_from_u64(417);
        for (bits, row_bits) in [(1, 0), (3, 1), (6, 2)] {
            let key = GeneralKey::new(bits, 1 << row_bits);
            let u: Vec<_> = (0..1 << bits).map(|_| Fr::rand(&mut rng)).collect();
            let v: Vec<_> = (0..1 << bits).map(|_| Fr::rand(&mut rng)).collect();
            let one = Fr::from(1);
            let ones = vec![one; u.len()];
            let delta: Vec<_> = v.iter().zip(&u).map(|(v, u)| *v - u - one).collect();
            let c_u = key.commit(&u, &mut rng);
            let c_v = key.commit(&v, &mut rng);
            let c_one = key.commit_constant(one);
            assert!(c_one.1.randomness.iter().all(|r| *r == Fr::from(0)));
            let c_delta = key.combine(&[(&c_v, one), (&c_u, -one), (&c_one, -one)]);
            let point = sumcheck::point(bits, &mut rng);
            let mut claim = Claim {
                value: sumcheck::evaluate(delta.clone(), &point),
                point: point.clone(),
            };
            let proof = key.open(&delta, &c_delta, &point, &mut rng);
            assert!(key.verify(&c_delta.0, &claim, &proof));
            claim.value += one;
            assert!(!key.verify(&c_delta.0, &claim, &proof));
            let constant_proof = key.open(&ones, &c_one, &point, &mut rng);
            assert!(key.verify(&c_one.0, &Claim { point, value: one }, &constant_proof));
        }
    }
}

mod affine_hyrax {
    use crate::hyrax::binary::{ones, sum_rows};
    use ark_bn254::{G1Affine, G1Projective};
    use ark_ec::AffineRepr;
    use ark_ec::CurveGroup;
    use ark_std::UniformRand;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn handles_identity_doubling_cancellation_and_uneven_rows() {
        let mut rng = StdRng::seed_from_u64(81);
        let (p, q) = (G1Affine::rand(&mut rng), G1Affine::rand(&mut rng));
        let bases = [G1Affine::zero(), p, p, -p, -p, q, -q, p];
        let rows: Vec<_> = (0..256u64).map(|mask| vec![mask]).collect();
        let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        for batch in [1, 2, 7, 64, 256, 512] {
            let got: Vec<_> = refs
                .chunks(batch)
                .flat_map(|rows| sum_rows(rows, &bases))
                .collect();
            for (sum, row) in got.iter().zip(&rows) {
                let expected: G1Projective = ones(row).map(|i| bases[i]).sum();
                assert_eq!(sum.into_affine(), expected.into_affine());
            }
        }
        assert!(sum_rows(&[], &bases).is_empty());
    }

    #[test]
    fn long_sparse_tail_matches_mixed_sums() {
        let mut rng = StdRng::seed_from_u64(84);
        let bases: Vec<_> = (0..512).map(|_| G1Affine::rand(&mut rng)).collect();
        let mut rows = vec![vec![7u64; 1]; 64];
        rows[0] = vec![u64::MAX; 8];
        rows[1] = vec![0; 8];
        let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        for (got, row) in sum_rows(&refs, &bases).iter().zip(&rows) {
            let expected: G1Projective = ones(row).map(|i| bases[i]).sum();
            assert_eq!(got.into_affine(), expected.into_affine());
        }
    }
    #[test]
    fn affine_formulas_match_arkworks_including_exceptional_cases() {
        let mut rng = StdRng::seed_from_u64(19);
        let zero = G1Affine::zero();
        let mut pairs = Vec::new();
        for _ in 0..128 {
            let p = G1Affine::rand(&mut rng);
            let q = G1Affine::rand(&mut rng);
            pairs.extend([(p, q), (p, p), (p, -p), (zero, p), (p, zero), (zero, zero)]);
        }
        let bases: Vec<_> = pairs.iter().flat_map(|&(p, q)| [p, q]).collect();
        let rows: Vec<_> = (0..pairs.len())
            .map(|i| {
                let mut packed = vec![0u64; bases.len().div_ceil(64)];
                for col in [2 * i, 2 * i + 1] {
                    packed[col / 64] |= 1 << (col % 64);
                }
                packed
            })
            .collect();
        let refs: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        for (actual, &(p, q)) in sum_rows(&refs, &bases).iter().zip(&pairs) {
            assert_eq!(actual.into_affine(), (p + q).into_affine());
        }
    }
}

mod vector_tests {
    use crate::vector::{DenseVector, SparseVector, Vector};

    #[test]
    fn indexes_match_dense_slices_across_word_boundaries() {
        for (r, c) in [(0, 0), (1, 0), (0, 5), (3, 1), (3, 5), (2, 6), (2, 7)] {
            let bits: Vec<_> = (0..1 << (r + c))
                .map(|i| (i * i + 3 * i + 1) % 7 < 3)
                .collect();
            let a = DenseVector::from_bits(vec![r, c], &bits);
            let sparse = SparseVector::new(&a);
            for row in 0..a.axis_len(0) {
                let columns: Vec<_> = (0..a.axis_len(1))
                    .filter(|&col| bits[row * a.axis_len(1) + col])
                    .map(|col| col as u32)
                    .collect();
                assert_eq!(sparse.slice(0, row), columns);
            }
            for col in 0..a.axis_len(1) {
                let users: Vec<_> = (0..a.axis_len(0))
                    .filter(|&row| bits[row * a.axis_len(1) + col])
                    .map(|row| row as u32)
                    .collect();
                assert_eq!(sparse.slice(1, col), users);
            }
            for vector in [&a as &dyn Vector, &sparse as &dyn Vector] {
                for index in 0..a.len() {
                    assert_eq!(vector.bit(index), bits[index]);
                }
                for row in 0..a.axis_len(0) {
                    let mut visited = Vec::new();
                    vector.visit_slice(0, row, &mut |column| visited.push(column));
                    assert_eq!(
                        visited,
                        sparse
                            .slice(0, row)
                            .iter()
                            .map(|&v| v as usize)
                            .collect::<Vec<_>>()
                    );
                }
                for column in 0..a.axis_len(1) {
                    let mut visited = Vec::new();
                    vector.visit_slice(1, column, &mut |row| visited.push(row));
                    assert_eq!(
                        visited,
                        sparse
                            .slice(1, column)
                            .iter()
                            .map(|&v| v as usize)
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_cache_is_shared_and_dense_inputs_use_bitsets() {
        let mut bits = vec![false; 1 << 12];
        for index in [1, 1030, 3000] {
            bits[index] = true;
        }
        let a = DenseVector::from_bits(vec![2, 10], &bits);
        let cloned = a.clone();
        assert!(std::ptr::eq(a.sparse().unwrap(), cloned.sparse().unwrap()));
        assert!(
            DenseVector::from_bits(vec![1, 3], &[true; 16])
                .sparse()
                .is_none()
        );
    }

    #[test]
    fn packed_vector_loader_validates_dimensions_and_unused_bits() {
        let bits = [true, false, true, true, false, false, true, false];
        let a = DenseVector::from_bits(vec![1, 2], &bits);
        let loaded = DenseVector::from_packed(vec![1, 2], a.packed().to_vec()).unwrap();
        assert_eq!(loaded.packed(), a.packed());
        for (i, bit) in bits.into_iter().enumerate() {
            assert_eq!(loaded.bit(i), bit);
        }
        assert!(DenseVector::from_packed(vec![1, 2], vec![]).is_err());
        assert!(DenseVector::from_packed(vec![1, 2], vec![1 << 8]).is_err());
        assert!(DenseVector::from_packed(vec![usize::MAX, 1], vec![]).is_err());
        assert!(DenseVector::from_packed(vec![0, 32], vec![]).is_err());
    }

    #[test]
    fn precomputed_sparse_index_is_checked_and_reused() {
        let parts = || {
            SparseVector::from_parts(
                vec![1, 2],
                vec![vec![0, 2, 3], vec![0, 1, 2, 2, 3]],
                vec![vec![0, 3, 1], vec![0, 1, 0]],
            )
            .unwrap()
        };
        let loaded =
            DenseVector::from_packed_with_sparse(vec![1, 2], vec![41], Some(parts())).unwrap();
        assert_eq!(loaded.sparse().unwrap().slice(0, 0), &[0, 3]);
        assert_eq!(loaded.sparse().unwrap().slice(1, 1), &[1]);
        assert!(DenseVector::from_packed_with_sparse(vec![1, 2], vec![25], Some(parts())).is_err());
        assert!(DenseVector::from_packed_with_sparse(vec![0, 3], vec![41], Some(parts())).is_err());
        let without_index =
            DenseVector::from_packed_with_sparse(vec![1, 2], vec![0], None).unwrap();
        assert!(without_index.sparse().is_none());

        assert!(
            SparseVector::from_parts(
                vec![1, 2],
                vec![vec![0, 4, 3], vec![0, 1, 2, 2, 3]],
                vec![vec![0, 3, 1], vec![0, 1, 0]],
            )
            .is_err()
        );
        assert!(
            SparseVector::from_parts(
                vec![1, 2],
                vec![vec![0, 2, 3], vec![0, 1, 2, 2, 3]],
                vec![vec![0, 0, 1], vec![0, 1, 0]],
            )
            .is_err()
        );
        assert!(
            SparseVector::from_parts(
                vec![1, 2],
                vec![vec![0, 2, 3], vec![0, 1, 2, 2, 3]],
                vec![vec![0, 3, 1], vec![0, 0, 0]],
            )
            .is_err()
        );
    }
}

mod vector_fixture_methods {
    use crate::vector::DenseVector;

    impl DenseVector {
        pub fn from_bits(axes: Vec<usize>, bits: &[bool]) -> Self {
            let variables: usize = axes.iter().sum();
            assert_eq!(bits.len(), 1usize << variables);
            let mut words = vec![0; bits.len().div_ceil(64)];
            for (i, &bit) in bits.iter().enumerate() {
                if bit {
                    words[i / 64] |= 1u64 << (i % 64);
                }
            }
            Self::from_packed(axes, words).unwrap()
        }
    }
}

mod protocol_parser_and_checked_sumcheck_tests {
    use crate::protocol::parser::{self, BinaryOp, Expr, Instruction, UnaryOp};
    use crate::sumcheck::{Verifier, prove_checked};
    use ark_bn254::Fr;
    use ark_std::{One, Zero};
    use rand::{RngCore, SeedableRng, rngs::StdRng};

    struct CountingRng {
        inner: StdRng,
        draws: usize,
    }

    impl CountingRng {
        fn new() -> Self {
            Self {
                inner: StdRng::seed_from_u64(2026),
                draws: 0,
            }
        }
    }

    impl RngCore for CountingRng {
        fn next_u32(&mut self) -> u32 {
            self.draws += 1;
            self.inner.next_u32()
        }

        fn next_u64(&mut self) -> u64 {
            self.draws += 1;
            self.inner.next_u64()
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            self.draws += 1;
            self.inner.fill_bytes(dest);
        }

        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
            self.draws += 1;
            self.inner.try_fill_bytes(dest)
        }
    }

    #[test]
    fn malformed_rounds_are_rejected_before_sampling_and_preserve_verifier_state() {
        let mut rng = CountingRng::new();
        let mut verifier = Verifier::new(1, 2, Fr::from(2)).unwrap();
        assert!(verifier.receive_round(&[Fr::one()], &mut rng).is_err());
        assert!(verifier.receive_round(&[Fr::one(); 4], &mut rng).is_err());
        assert!(
            verifier
                .receive_round(&[Fr::zero(); 3], &mut rng)
                .unwrap_err()
                .contains("round mismatch")
        );
        assert_eq!(rng.draws, 0);

        verifier.receive_round(&[Fr::one(); 3], &mut rng).unwrap();
        assert!(rng.draws > 0);
        verifier.finish(Fr::one()).unwrap();
        let draws = rng.draws;
        assert!(verifier.receive_round(&[Fr::one(); 3], &mut rng).is_err());
        assert_eq!(rng.draws, draws);
    }

    #[test]
    fn verifier_checks_completion_and_terminal_claim_without_witness_tables() {
        let mut verifier = Verifier::new(1, 1, Fr::from(2)).unwrap();
        assert!(verifier.finish(Fr::one()).unwrap_err().contains("missing"));
        verifier
            .receive_round(&[Fr::one(); 2], &mut CountingRng::new())
            .unwrap();
        assert!(
            verifier
                .finish(Fr::zero())
                .unwrap_err()
                .contains("terminal mismatch")
        );
        verifier.finish(Fr::one()).unwrap();
        assert!(Verifier::new(1, 0, Fr::zero()).is_err());
        assert!(Verifier::new(1, usize::MAX, Fr::zero()).is_err());
    }

    #[test]
    fn checked_sumcheck_validates_witness_shape_before_sampling() {
        let mut rng = CountingRng::new();
        for tables in [
            vec![],
            vec![vec![]],
            vec![vec![Fr::one(); 3]],
            vec![vec![Fr::one(); 2], vec![Fr::one(); 4]],
        ] {
            assert!(prove_checked(tables, 1, Fr::zero(), |v| v[0], &mut rng).is_err());
        }
        assert!(
            prove_checked(vec![vec![Fr::one(); 2]], 0, Fr::from(2), |v| v[0], &mut rng).is_err()
        );
        assert_eq!(rng.draws, 0);
    }

    #[test]
    fn checked_sumcheck_checks_zero_round_claims_without_randomness() {
        let mut rng = CountingRng::new();
        let tables = vec![vec![Fr::from(7)], vec![Fr::from(9)]];
        let (point, values) =
            prove_checked(tables.clone(), 2, Fr::from(63), |v| v[0] * v[1], &mut rng).unwrap();
        assert!(point.is_empty());
        assert_eq!(values, vec![Fr::from(7), Fr::from(9)]);
        assert!(
            prove_checked(tables, 2, Fr::from(62), |v| v[0] * v[1], &mut rng)
                .unwrap_err()
                .contains("terminal mismatch")
        );
        assert_eq!(rng.draws, 0);
    }

    #[test]
    fn actual_matmul_program_parses_all_instructions_and_lambda_calls() {
        let source = include_str!("../matmul.protocol");
        let instructions =
            crate::protocol::gadgets::program(source, &serde_json::json!({})).unwrap();
        assert_eq!(instructions.len(), 18);
        let mut counts = [0; 8];
        for (line, instruction) in &instructions {
            assert_eq!(
                parser::line(source.lines().nth(line - 1).unwrap()).unwrap(),
                Some(instruction.clone())
            );
            counts[match instruction {
                Instruction::Prover { .. } => 0,
                Instruction::Verifier { .. } => 1,
                Instruction::Assert(_) => 2,
                Instruction::Challenge { .. } => 3,
                Instruction::Commit { .. } => 4,
                Instruction::Open { .. } => 5,
                Instruction::Sumcheck { .. } => 6,
                Instruction::FractionalSumcheck { .. } => 7,
            }] += 1;
        }
        assert_eq!(counts, [4, 5, 1, 1, 3, 3, 1, 0]);
        let (_, sumcheck) = instructions
            .iter()
            .find(|(_, instruction)| matches!(instruction, Instruction::Sumcheck { .. }))
            .unwrap();
        let Instruction::Sumcheck {
            sum,
            claims,
            lambda,
        } = sumcheck
        else {
            unreachable!();
        };
        assert_eq!(sum, &Expr::Name("c_xy".into()));
        assert_eq!(claims, &["p_A", "p_B"]);
        assert_eq!(
            lambda,
            &Expr::Lambda(
                vec!["k".into()],
                Box::new(Expr::Binary(
                    BinaryOp::Mul,
                    Box::new(Expr::Call(
                        "A".into(),
                        vec![Expr::Name("x".into()), Expr::Name("k".into())],
                    )),
                    Box::new(Expr::Call(
                        "B".into(),
                        vec![Expr::Name("y".into()), Expr::Name("k".into())],
                    )),
                )),
            )
        );
    }

    #[test]
    fn lambda_parser_preserves_precedence_and_string_comments() {
        assert_eq!(
            parser::expression("lambda a, b: -a + b * 2").unwrap(),
            Expr::Lambda(
                vec!["a".into(), "b".into()],
                Box::new(Expr::Binary(
                    BinaryOp::Add,
                    Box::new(Expr::Unary(UnaryOp::Neg, Box::new(Expr::Name("a".into())))),
                    Box::new(Expr::Binary(
                        BinaryOp::Mul,
                        Box::new(Expr::Name("b".into())),
                        Box::new(Expr::Int(2)),
                    )),
                )),
            )
        );
        assert_eq!(
            parser::line("prover label = \"A#B\" # trailing comment").unwrap(),
            Some(Instruction::Prover {
                name: "label".into(),
                value: Expr::String("A#B".into()),
            })
        );
        assert_eq!(parser::line(" # comment only ").unwrap(), None);
    }

    #[test]
    fn parser_rejects_duplicate_parameters_malformed_and_host_code_syntax() {
        assert!(
            parser::expression("lambda k, k: k * k")
                .unwrap_err()
                .contains("duplicate lambda parameter")
        );
        for source in [
            "lambda k: (k + 1",
            "lambda k: k ** 2",
            "lambda k: k; print(k)",
            "__import__('os').system('touch unwanted')",
            "`echo unwanted`",
            "[k for k in range(4)]",
            "1 + 2 trailing",
        ] {
            assert!(parser::expression(source).is_err(), "accepted {source:?}");
        }
        assert!(parser::line("sumcheck c_xy [p_A, p_B] A(x, k)").is_err());
        let error = crate::protocol::gadgets::program(
            "# header\n\nprover x = 1; execute()\n",
            &serde_json::json!({}),
        )
        .unwrap_err();
        assert!(error.contains("line 3"), "{error}");
        assert!(error.contains("column"), "{error}");
    }
}

mod protocol_runtime_tests {
    use crate::protocol::{self, Report};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const MATMUL: &str = include_str!("../matmul.protocol");

    fn rectangular_inputs() -> Value {
        // A has two rows, B has four columns, and each dot product has two
        // terms. C is independently computed in row/column order.
        json!({
            "r": 1, "s": 1, "c": 2,
            "A": [1, 2, 3, 4],
            "B": [5, 6, 7, 8, -1, 9, 0, -2],
            "C": [17, 23, 17, -4, 39, 53, 33, -8]
        })
    }

    fn execute(source: &str, inputs: Value) -> Result<Report, String> {
        protocol::run(source, inputs, &mut StdRng::seed_from_u64(7001), |_, _| {})
    }

    fn assert_report(report: Report, rounds: usize) {
        assert_eq!(report.steps, 18);
        assert_eq!(report.commitments, 3);
        assert_eq!(report.openings, 3);
        assert_eq!(report.sumchecks, 1);
        assert_eq!(report.rounds, rounds);
    }

    #[test]
    fn matmul_protocol_proves_rectangular_inputs_and_observes_each_step() {
        let mut observed = Vec::new();
        let report = protocol::run(
            MATMUL,
            rectangular_inputs(),
            &mut StdRng::seed_from_u64(7001),
            |line, kind| observed.push((line, kind.to_owned())),
        )
        .unwrap();
        assert_report(report, 1);
        assert_eq!(observed.len(), 18);
        assert!(observed.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(
            observed
                .iter()
                .filter(|(_, kind)| kind == "open + verify")
                .count(),
            3
        );
        assert_eq!(
            observed
                .iter()
                .filter(|(_, kind)| kind == "sumcheck + verify")
                .count(),
            1
        );
    }

    #[test]
    fn matmul_protocol_checks_zero_round_and_scalar_cases() {
        let one_inner_entry = json!({
            "r": 1, "s": 0, "c": 2,
            "A": [2, 3],
            "B": [5, -1, 0, 7],
            "C": [10, -2, 0, 14, 15, -3, 0, 21]
        });
        assert_report(execute(MATMUL, one_inner_entry).unwrap(), 0);

        let scalar = json!({
            "r": 0, "s": 0, "c": 0,
            "A": [7], "B": [-3], "C": [-21]
        });
        assert_report(execute(MATMUL, scalar).unwrap(), 0);

        let all_zero = json!({
            "r": 1, "s": 1, "c": 1,
            "A": [0, 0, 0, 0],
            "B": [0, 0, 0, 0],
            "C": [0, 0, 0, 0]
        });
        assert_report(execute(MATMUL, all_zero).unwrap(), 1);
    }

    #[test]
    fn matmul_protocol_rejects_tampered_output() {
        let mut inputs = rectangular_inputs();
        inputs["C"][0] = json!(18);
        let error = execute(MATMUL, inputs).unwrap_err();
        assert!(error.contains("mismatch"), "{error}");
        assert!(error.contains("line"), "{error}");
    }

    #[test]
    fn matmul_protocol_requires_every_terminal_claim_to_be_opened() {
        let source = MATMUL.replace("open C_B(p_B.point) = pi_B.value", "");
        let error = execute(&source, rectangular_inputs()).unwrap_err();
        assert!(error.contains("unverified evaluation claims"), "{error}");
        assert!(error.contains("p_B"), "{error}");
    }

    #[test]
    fn matmul_protocol_binds_terminal_claims_to_their_source_commitment() {
        // A and B have identical dimensions, so dimension checking alone cannot
        // detect replacing the commitment used for B's terminal claim.
        let inputs = json!({
            "r": 1, "s": 1, "c": 1,
            "A": [1, 2, 3, 4],
            "B": [5, 6, 7, 8],
            "C": [17, 23, 39, 53]
        });
        let source = MATMUL.replace("open C_B(p_B.point)", "open C_A(p_B.point)");
        let error = execute(&source, inputs).unwrap_err();
        assert!(error.contains("wrong source commitment"), "{error}");
    }

    #[test]
    fn matmul_protocol_prevents_private_values_from_entering_verifier_scope() {
        let unpublished_evaluation = MATMUL.replace(
            "open C_C(q) = c_xy",
            "verifier leaked = c_xy\nopen C_C(q) = c_xy",
        );
        let private_fixed_argument = MATMUL
            .replace(
                "prover c_xy = C(x, y)",
                "prover secret_x = x\nprover c_xy = C(x, y)",
            )
            .replace("lambda k: A(x, k)", "lambda k: A(secret_x, k)");
        for source in [unpublished_evaluation, private_fixed_argument] {
            let error = execute(&source, rectangular_inputs()).unwrap_err();
            assert!(error.contains("not a verifier-visible value"), "{error}");
        }
    }

    #[test]
    fn matmul_protocol_rejects_bad_witness_shape_and_invalid_dimensions() {
        let mut bad_shape = rectangular_inputs();
        bad_shape["A"].as_array_mut().unwrap().pop();
        let error = execute(MATMUL, bad_shape).unwrap_err();
        assert!(
            error.contains("A requires 4 entries, received 3"),
            "{error}"
        );

        let mut out_of_range = rectangular_inputs();
        out_of_range["r"] = json!(32);
        let error = execute(MATMUL, out_of_range).unwrap_err();
        assert!(error.contains("assertion"), "{error}");

        let mut negative_dimension = rectangular_inputs();
        negative_dimension["s"] = json!(-1);
        let error = execute(MATMUL, negative_dimension).unwrap_err();
        assert!(error.contains("unsigned integer"), "{error}");
    }

    #[test]
    fn protocol_distinguishes_scalar_challenges_from_empty_points() {
        let source = MATMUL.replace(
            "verifier q $= F^(r + c)",
            "verifier beta $= F\nverifier assert(beta == beta)\nverifier empty $= F^0\nverifier empty_copy = head(empty, 0)\nverifier q $= F^(r + c)",
        );
        assert_eq!(execute(&source, rectangular_inputs()).unwrap().steps, 22);
    }

    #[test]
    fn lambda_parameters_cannot_accidentally_capture_outer_values() {
        let scalar_capture = MATMUL
            .replace("sumcheck c_xy", "verifier k = 1\nsumcheck c_xy")
            .replace("A(x, k) * B(y, k)", "A(x, k) * B(y, k) * k");
        let point_capture = MATMUL
            .replace("sumcheck c_xy", "verifier k = x\nsumcheck c_xy")
            .replace("A(x, k)", "A(head(k, r), k)");
        for source in [scalar_capture, point_capture] {
            let error = execute(&source, rectangular_inputs()).unwrap_err();
            assert!(error.contains("direct polynomial-axis argument"), "{error}");
        }
    }

    #[test]
    fn protocol_requires_commitments_before_the_output_challenge() {
        let source = MATMUL.replace("commit C_C C", "").replace(
            "verifier q $= F^(r + c)",
            "verifier q $= F^(r + c)\ncommit C_C C",
        );
        let error = execute(&source, rectangular_inputs()).unwrap_err();
        assert!(error.contains("before sampling challenges"), "{error}");
    }

    #[test]
    fn consecutive_openings_preserve_independent_and_dependent_protocol_steps() {
        let prefix = "prover X = input(\"X\", [2], \"field\")\n\
                      prover Y = input(\"Y\", [2], \"field\")\n\
                      commit C_X X\ncommit C_Y Y\n\
                      sumcheck 0 [p_X, p_Y] lambda i: X(i) - Y(i)\n\
                      open C_X(p_X.point) = pi_X.value\n";
        let independent = format!(
            "{prefix}open C_Y(p_Y.point) = pi_Y.value\n\
                                    verifier assert(pi_X.value == pi_Y.value)"
        );
        // The second opening reads a point published by the first opening.
        // The last opening separately authenticates Y's terminal sumcheck claim.
        let dependent = format!(
            "{prefix}open C_Y(pi_X.point) = pi_Y.value\n\
                                  open C_Y(p_Y.point) = checked_Y.value\n\
                                  verifier assert(pi_Y.value == checked_Y.value)"
        );
        for (source, openings) in [(independent, 2), (dependent, 3)] {
            let mut observed = Vec::new();
            let report = protocol::run(
                &source,
                json!({"X":[0,1,2,3],"Y":[0,1,2,3]}),
                &mut StdRng::seed_from_u64(7001),
                |line, kind| observed.push((line, kind.to_owned())),
            )
            .unwrap();
            assert_eq!(report.commitments, 2);
            assert_eq!(report.openings, openings);
            assert_eq!(report.sumchecks, 1);
            assert_eq!(observed.len(), report.steps);
            assert!(observed.windows(2).all(|pair| pair[0].0 < pair[1].0));
        }
    }
}

mod mul_protocol_tests {
    use crate::protocol::{self, Report};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const MUL: &str = include_str!("../legacy/mul.protocol");

    fn inputs() -> Value {
        json!({"n": 2, "A": [1, -2, 0, 4], "B": [5, 6, 7, -8], "C": [5, -12, 0, -32]})
    }

    fn run(source: &str, inputs: Value) -> Result<Report, String> {
        protocol::run(source, inputs, &mut StdRng::seed_from_u64(8011), |_, _| {})
    }

    #[test]
    fn pointwise_multiplication_proves_weighted_products_and_scalar_case() {
        for data in [inputs(), json!({"n": 0, "A": [-3], "B": [7], "C": [-21]})] {
            let n = data["n"].as_u64().unwrap() as usize;
            let report = run(MUL, data).unwrap();
            assert_eq!(report.steps, 14);
            assert_eq!(report.commitments, 3);
            assert_eq!(report.openings, 3);
            assert_eq!(report.sumchecks, 1);
            assert_eq!(report.rounds, n);
        }
    }

    #[test]
    fn pointwise_multiplication_rejects_changed_output_and_missing_openings() {
        let mut forged = inputs();
        forged["C"][0] = json!(6);
        assert!(run(MUL, forged).unwrap_err().contains("mismatch"));
        let missing = MUL.replace("open C_B(p_B.point) = pi_B.value", "");
        assert!(
            run(&missing, inputs())
                .unwrap_err()
                .contains("unverified evaluation claims")
        );
        let wrong = MUL.replace("open C_B(p_B.point)", "open C_A(p_B.point)");
        assert!(
            run(&wrong, inputs())
                .unwrap_err()
                .contains("wrong source commitment")
        );
    }

    #[test]
    fn public_equality_requires_matching_dimensions_and_only_private_end_claims() {
        let wrong_claims = MUL.replace("[p_A, p_B]", "[p_eq, p_A, p_B]");
        assert!(
            run(&wrong_claims, inputs())
                .unwrap_err()
                .contains("2 end claims")
        );
        let short_point = MUL.replace("eq(q, i)", "eq(head(q, 1), i)");
        assert!(
            run(&short_point, inputs())
                .unwrap_err()
                .contains("inconsistent dimensions")
        );
        let private_point = MUL
            .replace(
                "prover c_q = C(q)",
                "prover hidden_q = q\nprover c_q = C(q)",
            )
            .replace("eq(q, i)", "eq(hidden_q, i)");
        assert!(
            run(&private_point, inputs())
                .unwrap_err()
                .contains("not a verifier-visible value")
        );
    }
}

mod no_kcore_protocol_tests {
    use crate::protocol::{self, Report};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const KCORE: &str = include_str!("../no_kcore.protocol");

    fn inputs() -> Value {
        json!({
            "n": 2, "m": 2, "kbits": 2,
            "U": [0, 0, 1, 2], "V": [1, 3, 2, 3], "D": [2, 1, 1, 0],
            "c_D": [1, 2, 1, 0], "c_Delta": [3, 0, 1, 0], "c_V": [0, 1, 1, 2]
        })
    }

    fn run(source: &str, inputs: Value) -> Result<Report, String> {
        protocol::run(source, inputs, &mut StdRng::seed_from_u64(1907), |_, _| {})
    }

    #[test]
    fn proves_ranges_frequency_and_homomorphic_delta() {
        let one_edge = json!({
            "n": 1, "m": 0, "kbits": 1,
            "U": [0], "V": [1], "D": [1, 0],
            "c_D": [1, 1], "c_Delta": [1, 0], "c_V": [0, 1]
        });
        for data in [inputs(), one_edge] {
            let report = run(KCORE, data).unwrap();
            assert_eq!(report.commitments, 6);
            assert_eq!(report.public_commitments, 1);
            assert_eq!(report.derived_commitments, 1);
            assert_eq!(report.openings, 8);
            assert_eq!(report.sumchecks, 0);
            assert_eq!(report.fractional_sumchecks, 4);
        }
    }

    #[test]
    fn rejects_nonincreasing_orientation_and_invalid_endpoint() {
        let mut equal_endpoints = inputs();
        equal_endpoints["U"][0] = json!(1);
        equal_endpoints["D"] = json!([1, 2, 1, 0]);
        let mut outside_range = inputs();
        outside_range["V"][3] = json!(4);
        for data in [equal_endpoints, outside_range] {
            let error = run(KCORE, data).unwrap_err();
            assert!(error.contains("fractional sumcheck"), "{error}");
        }
    }

    #[test]
    fn rejects_false_frequency_histograms_and_degree_bound() {
        let mut wrong_frequency = inputs();
        wrong_frequency["D"] = json!([1, 2, 1, 0]);
        let mut bad_delta_counts = inputs();
        bad_delta_counts["c_Delta"] = json!([2, 1, 1, 0]);
        let mut bad_vertex_counts = inputs();
        bad_vertex_counts["c_V"] = json!([1, 0, 1, 2]);
        let mut bad_degree_counts = inputs();
        bad_degree_counts["c_D"] = json!([2, 1, 1, 0]);
        let mut too_small_bound = inputs();
        too_small_bound["kbits"] = json!(1);
        too_small_bound["c_D"] = json!([1, 2]);
        for data in [
            wrong_frequency,
            bad_delta_counts,
            bad_vertex_counts,
            bad_degree_counts,
            too_small_bound,
        ] {
            let error = run(KCORE, data).unwrap_err();
            assert!(error.contains("fractional sumcheck"), "{error}");
        }
    }

    #[test]
    fn binds_fractional_claims_and_requires_every_opening() {
        let missing = KCORE.replace("open C_c_D(p_c_D.point) = pi_c_D.value", "");
        let wrong_source = KCORE.replace("open C_c_V(p_c_V.point)", "open C_D(p_c_V.point)");
        let wrong_delta = KCORE.replace("C_V - C_U - C_one", "C_V - C_U + C_one");
        assert!(
            run(&missing, inputs())
                .unwrap_err()
                .contains("unverified evaluation claims")
        );
        assert!(
            run(&wrong_source, inputs())
                .unwrap_err()
                .contains("wrong source commitment")
        );
        let error = run(&wrong_delta, inputs()).unwrap_err();
        assert!(
            error.contains("derived commitment") || error.contains("Hyrax"),
            "{error}"
        );
    }

    #[test]
    fn rejects_fractional_dimension_and_claim_arity_mismatches() {
        let wrong_dimension = KCORE.replace("[m, n] [lambda e: 1", "[m + 1, n] [lambda e: 1");
        let wrong_claims = KCORE.replace("[p_U, p_D_hist]", "[p_U]");
        let missing_dimension = KCORE.replace("[m, n] [lambda e: 1", "[m] [lambda e: 1");
        for (source, reason) in [
            (wrong_dimension, "wrong dimension"),
            (wrong_claims, "fractional claims"),
            (missing_dimension, "equally sized"),
        ] {
            let error = run(&source, inputs()).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn fractional_lambdas_cannot_capture_a_shadowed_parameter() {
        let source = format!(
            "verifier e = 1\n{}",
            KCORE.replacen("lambda e: 1", "lambda e: e", 1)
        );
        let error = run(&source, inputs()).unwrap_err();
        assert!(error.contains("direct polynomial-axis argument"), "{error}");
    }

    #[test]
    fn fractional_challenges_freeze_inputs_allow_late_commits_of_fixed_vectors() {
        let source = "prover X = input(\"X\", [1], \"field\")\n\
             commit C_X X\n\
             fractional_sumcheck [p_left, p_right] [1, 1] [lambda i: X(i), lambda i: -X(i)] [lambda i: 1, lambda i: 1]\n\
             open C_X(p_left.point) = pi_left.value\n\
             open C_X(p_right.point) = pi_right.value\n\
             commit C_late X\n\
             open C_late(p_left.point) = pi_late.value";
        assert!(run(source, json!({"X": [2, 3]})).is_ok());
        let late_input = format!("{source}\nprover Y = input(\"Y\", [1], \"field\")");
        assert!(run(&late_input, json!({"X": [2, 3], "Y": [2, 3]})).is_err());
        let late_anchor = source.replace("commit C_X X\n", "").replace(
            "open C_X(p_left.point)",
            "commit C_X X\nopen C_X(p_left.point)",
        );
        assert!(run(&late_anchor, json!({"X": [2, 3]})).is_err());
    }

    #[test]
    fn unsigned_count_encoding_preserves_values_above_u32() {
        for count in [(1u64 << 32) + 1, u64::MAX] {
            let source = "prover counts = input(\"counts\", [0], \"u64\")\n\
                 commit C_counts counts\n\
                 verifier total = public_uint(\"total\")\n\
                 sumcheck total [p] lambda i: counts(i)\n\
                 open C_counts(p.point) = pi.value";
            assert!(run(source, json!({"counts": [count], "total": count})).is_ok());
        }
        for count in [json!(-1), json!(1.5), json!("3")] {
            let source = "prover counts = input(\"counts\", [0], \"u64\")";
            let error = run(source, json!({"counts": [count]})).unwrap_err();
            assert!(error.contains("unsigned JSON integers"), "{error}");
        }
    }
}

mod aat_protocol_tests {
    use crate::protocol::{self, Report};
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::{One, Zero};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const AAT: &str = include_str!("../aat.protocol");

    fn inputs(r: usize, c: usize, binary: Vec<u8>) -> Value {
        let rows = 1 << r;
        let cols = 1 << c;
        assert_eq!(binary.len(), rows * cols);
        let h: Vec<u16> = (0..rows * rows)
            .map(|index| {
                let (u, v) = (index / rows, index % rows);
                if u == v {
                    0
                } else {
                    (0..cols)
                        .filter(|&a| binary[u * cols + a] == 1 && binary[v * cols + a] == 1)
                        .count() as u16
                }
            })
            .collect();
        let bits = 16 - h.iter().copied().max().unwrap().leading_zeros() as usize;
        let mut counts = vec![0u64; 1 << bits];
        for &value in &h {
            counts[value as usize] += 1;
        }
        json!({"r":r,"c":c,"bits":bits,"A":binary,"H":h,"c_H":counts})
    }

    fn rectangular() -> Value {
        inputs(2, 2, vec![1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1])
    }

    fn run(source: &str, data: Value) -> Result<Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(9123), |_, _| {})
    }

    fn check_report(report: Report) {
        assert_eq!(report.commitments, 2);
        assert_eq!(report.binary_commitments, 1);
        assert_eq!(report.public_commitments, 0);
        assert_eq!(report.derived_commitments, 0);
        assert_eq!(report.openings, 5);
        assert_eq!(report.sumchecks, 2);
        assert_eq!(report.fractional_sumchecks, 1);
    }

    #[test]
    fn proves_rectangular_packed_and_scalar_axes_without_committing_h() {
        for data in [
            rectangular(),
            inputs(1, 3, vec![1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1]),
            inputs(3, 1, (0..16).map(|i| u8::from(i % 3 == 0)).collect()),
            inputs(0, 3, vec![1; 8]),
            inputs(2, 0, vec![1, 0, 1, 1]),
            inputs(0, 0, vec![1]),
            inputs(0, 0, vec![0]),
            inputs(2, 3, vec![0; 32]),
        ] {
            check_report(run(AAT, data).unwrap());
        }
        let mut packed = rectangular();
        let mut word = 0u64;
        for (index, value) in packed["A"].as_array().unwrap().iter().enumerate() {
            word |= value.as_u64().unwrap() << index;
        }
        packed["A"] = json!({"words":[word]});
        check_report(run(AAT, packed).unwrap());
    }

    #[test]
    fn rejects_false_gram_even_when_its_histogram_is_unchanged() {
        let mut same_counts = rectangular();
        let h = same_counts["H"].as_array_mut().unwrap();
        h.swap(1, 3);
        h.swap(4, 12);
        let error = run(AAT, same_counts).unwrap_err();
        assert!(
            error.contains("sumcheck") && error.contains("mismatch"),
            "{error}"
        );

        let mut diagonal = rectangular();
        diagonal["H"][0] = json!(1);
        diagonal["c_H"] = json!([9, 7]);
        assert!(run(AAT, diagonal).unwrap_err().contains("mismatch"));
    }

    #[test]
    fn rejects_changed_counts_and_insufficient_bound() {
        let mut wrong_counts = rectangular();
        wrong_counts["c_H"] = json!([9, 7]);
        assert!(
            run(AAT, wrong_counts)
                .unwrap_err()
                .contains("fractional sumcheck")
        );
        let mut too_small = rectangular();
        too_small["bits"] = json!(0);
        too_small["c_H"] = json!([16]);
        assert!(
            run(AAT, too_small)
                .unwrap_err()
                .contains("fractional sumcheck")
        );
    }

    #[test]
    fn requires_every_terminal_opening_and_its_correct_source() {
        for opening in [
            "open C_A(p_A_bit.point) = pi_A_bit.value",
            "open C_c_H(p_c_H.point) = pi_c_H.value",
            "open C_A(p_A_x_t.point) = pi_A_x_t.value",
            "open C_A(p_A_y_t.point) = pi_A_y_t.value",
            "open C_A(p_A_z_t.point) = pi_A_z_t.value",
        ] {
            let error = run(&AAT.replace(opening, ""), rectangular()).unwrap_err();
            assert!(error.contains("unverified evaluation claims"), "{error}");
        }
        let wrong_source = AAT.replace("open C_A(p_A_z_t.point)", "open C_c_H(p_A_z_t.point)");
        let mut same_dimensions = rectangular();
        same_dimensions["bits"] = json!(4);
        same_dimensions["c_H"]
            .as_array_mut()
            .unwrap()
            .resize(16, json!(0));
        let error = run(&wrong_source, same_dimensions).unwrap_err();
        assert!(error.contains("wrong source commitment"), "{error}");
    }

    #[test]
    fn unrelated_or_missing_reductions_cannot_discharge_h() {
        // This zero witness makes a proof of sum=0 valid, but it must still
        // explicitly discharge the H evaluation returned by LogUp.
        let zero = inputs(1, 1, vec![0; 4]);
        let unrelated = AAT.replace("sumcheck p_H.value", "sumcheck 0");
        let error = run(&unrelated, zero).unwrap_err();
        assert!(
            error.contains("unverified evaluation claims") && error.contains("p_H"),
            "{error}"
        );
        let incomplete = AAT
            .lines()
            .filter(|line| {
                !line.starts_with("sumcheck p_H.value") && !line.starts_with("open C_A(p_A_")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let error = run(&incomplete, rectangular()).unwrap_err();
        assert!(error.contains("unverified evaluation claims"), "{error}");
    }

    #[test]
    fn rejects_malformed_binary_and_u16_encodings_and_sparse_cache() {
        for value in [json!(2), json!(-1), json!(0.5), json!("1")] {
            let mut data = rectangular();
            data["A"][0] = value;
            assert!(run(AAT, data).is_err());
        }
        for value in [json!(65536), json!(-1), json!(0.5), json!("1")] {
            let mut data = rectangular();
            data["H"][0] = value;
            assert!(run(AAT, data).is_err());
        }
        for packed in [json!({"words":[]}), json!({"words":[1u64 << 16]})] {
            let mut data = rectangular();
            data["A"] = packed;
            assert!(run(AAT, data).is_err());
        }
        let mut data = inputs(1, 2, vec![1, 0, 0, 0, 1, 0, 0, 0]);
        data["A"] = json!({"words":[17],"sparse":{
            "offsets":[[0,1,2],[0,1,2,2,2]],
            "indices":[[0,1],[0,1]]
        }});
        assert!(run(AAT, data).is_err());
    }

    #[test]
    fn normalized_diagonal_matches_weight_products_and_rejects_singular_points() {
        let x = vec![Fr::from(2), Fr::from(3), Fr::from(7)];
        let y = vec![Fr::from(5), Fr::from(11), Fr::from(13)];
        let z = protocol::eq_product_point(&x, &y).unwrap();
        let alpha = crate::sumcheck::eq(&x, &y);
        let wx = crate::sumcheck::bookeeping(&x);
        let wy = crate::sumcheck::bookeeping(&y);
        let wz = crate::sumcheck::bookeeping(&z);
        for ((left, right), normalized) in wx.iter().zip(&wy).zip(&wz) {
            assert_eq!(*left * right, alpha * normalized);
        }
        assert!(protocol::eq_product_point(&[], &[]).unwrap().is_empty());
        assert!(protocol::eq_product_point(&x, &y[..2]).is_err());
        let one_third = Fr::from(3).inverse().unwrap();
        let singular_x = [Fr::from(2)];
        let singular_y = [one_third];
        assert!(crate::sumcheck::eq(&singular_x, &singular_y).is_zero());
        // The unnormalized weights remain nonzero although their sum is zero.
        assert!(!((Fr::one() - singular_x[0]) * (Fr::one() - singular_y[0])).is_zero());
        assert!(protocol::eq_product_point(&singular_x, &singular_y).is_err());
    }

    #[test]
    fn packed_booleanity_matches_generic_sumcheck_and_rejects_false_claims() {
        use crate::sumcheck::{bookeeping, prove_binary_booleanity, prove_checked};
        use crate::vector::DenseVector;
        use rand::RngCore;
        for (r, c) in [(0, 0), (0, 1), (2, 3)] {
            let bits: Vec<_> = (0..1 << (r + c))
                .map(|i| (i * i + 3 * i + 1) % 7 < 3)
                .collect();
            let a = DenseVector::from_bits(vec![r, c], &bits);
            let q: Vec<_> = (0..r + c).map(|i| Fr::from(i as u64 + 2)).collect();
            for positive in [true, false] {
                let mut generic_rng = StdRng::seed_from_u64(218);
                let mut binary_rng = generic_rng.clone();
                let generic = prove_checked(
                    vec![
                        bookeeping(&q),
                        bits.iter().map(|&bit| Fr::from(bit)).collect(),
                    ],
                    3,
                    Fr::zero(),
                    |v| {
                        if positive {
                            v[0] * v[1] * (Fr::one() - v[1])
                        } else {
                            v[0] * v[1] * (v[1] - Fr::one())
                        }
                    },
                    &mut generic_rng,
                )
                .unwrap();
                let binary =
                    prove_binary_booleanity(&a, &q, Fr::zero(), positive, &mut binary_rng).unwrap();
                assert_eq!(generic, binary);
                assert_eq!(generic_rng.next_u64(), binary_rng.next_u64());
            }
            let mut before = StdRng::seed_from_u64(218);
            let mut after = before.clone();
            assert!(prove_binary_booleanity(&a, &q, Fr::one(), true, &mut after).is_err());
            assert_eq!(before.next_u64(), after.next_u64());
        }
    }

    fn generate(dimensions: &[usize], bits: Option<usize>) -> Result<Value, String> {
        let data = crate::generate_data::build("AAT", dimensions, 0, bits, 1024, None)?;
        serde_json::to_value(data).map_err(|error| error.to_string())
    }

    #[test]
    fn generated_witnesses_match_independent_gram_and_execute_protocol() {
        for dimensions in [[0, 0, 0], [2, 2, 1], [1, 4, 3]] {
            let data = generate(&dimensions, None).unwrap();
            let r = data["r"].as_u64().unwrap() as usize;
            let c = data["c"].as_u64().unwrap() as usize;
            let words: Vec<_> = data["A"]["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            let binary: Vec<_> = (0..1 << (r + c))
                .map(|i| ((words[i / 64] >> (i % 64)) & 1) as u8)
                .collect();
            assert_eq!(
                binary.iter().map(|&v| usize::from(v)).sum::<usize>(),
                1 << data["q"].as_u64().unwrap()
            );
            let independent = inputs(r, c, binary);
            assert_eq!(data["H"], independent["H"]);
            assert_eq!(data["c_H"], independent["c_H"]);
            assert_eq!(data["bits"], independent["bits"]);
            check_report(run(AAT, data).unwrap());
        }
        check_report(run(AAT, generate(&[0, 0, 0], Some(2)).unwrap()).unwrap());
        for (dimensions, bits) in [
            ([3, 1, 1], None),
            ([2, 1, 1], Some(1)),
            ([0, 0, 0], Some(17)),
            ([16, 0, 16], None),
        ] {
            assert!(generate(&dimensions, bits).is_err());
        }
    }
}

mod grouped_vector_tests {
    use crate::{
        protocol,
        vector::{DenseVector, SparseVector, Vector},
    };
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    fn sparse_parts(axes: &[usize], bits: &[bool]) -> (Vec<Vec<usize>>, Vec<Vec<u32>>) {
        let mut offsets = Vec::new();
        let mut indices = Vec::new();
        for (axis, &width) in axes.iter().enumerate() {
            let suffix: usize = axes[axis + 1..].iter().sum();
            let mask = (1 << width) - 1;
            let mut starts = vec![0];
            let mut entries = Vec::new();
            for fixed in 0..1 << width {
                for (index, &one) in bits.iter().enumerate() {
                    if one && (index >> suffix) & mask == fixed {
                        let complement =
                            ((index >> (suffix + width)) << suffix) | (index & ((1 << suffix) - 1));
                        entries.push(complement as u32);
                    }
                }
                starts.push(entries.len());
            }
            offsets.push(starts);
            indices.push(entries);
        }
        (offsets, indices)
    }

    fn encoded(axes: &[usize], bits: &[bool]) -> Value {
        let vector = DenseVector::from_bits(axes.to_vec(), bits);
        let (offsets, indices) = sparse_parts(axes, bits);
        json!({"words":vector.packed(), "sparse":{"offsets":offsets,"indices":indices}})
    }

    fn run(source: &str, inputs: Value) -> Result<protocol::Report, String> {
        protocol::run(source, inputs, &mut StdRng::seed_from_u64(4271), |_, _| {})
    }

    #[test]
    fn coordinate_group_slices_match_flat_bits_for_dense_and_sparse_storage() {
        for axes in [
            vec![0],
            vec![7],
            vec![1, 2, 3],
            vec![2, 0, 2],
            vec![0, 0, 0],
            vec![2, 3, 1, 0],
        ] {
            let variables: usize = axes.iter().sum();
            let bits: Vec<_> = (0..1 << variables)
                .map(|i| (i * 7 + i * i + 3) % 11 < 4)
                .collect();
            let dense = DenseVector::from_bits(axes.clone(), &bits);
            let sparse = SparseVector::new(&dense);
            let (offsets, indices) = sparse_parts(&axes, &bits);
            let checked =
                SparseVector::from_parts(axes.clone(), offsets.clone(), indices.clone()).unwrap();
            let cached = DenseVector::from_packed_with_sparse(
                axes.clone(),
                dense.packed().to_vec(),
                Some(checked),
            )
            .unwrap();
            assert_eq!(dense.axes(), axes);
            assert_eq!(dense.num_vars(), variables);
            assert_eq!(sparse.num_ones(), bits.iter().filter(|&&one| one).count());
            for vector in [
                &dense as &dyn Vector,
                &sparse as &dyn Vector,
                &cached as &dyn Vector,
            ] {
                for (index, &one) in bits.iter().enumerate() {
                    assert_eq!(vector.bit(index), one);
                }
                for (axis, &width) in axes.iter().enumerate() {
                    for fixed in 0..1 << width {
                        let expected =
                            &indices[axis][offsets[axis][fixed]..offsets[axis][fixed + 1]];
                        assert_eq!(sparse.slice(axis, fixed), expected);
                        let mut visited = Vec::new();
                        vector.visit_slice(axis, fixed, &mut |index| visited.push(index as u32));
                        assert_eq!(visited, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_sparse_indexes_reject_disagreement_duplicates_and_wrong_bits() {
        let axes = vec![1, 1, 1];
        let bits = [true, false, false, false, false, false, false, true];
        let (offsets, indices) = sparse_parts(&axes, &bits);
        let mut disagree = indices.clone();
        disagree[1][1] = 2;
        assert!(SparseVector::from_parts(axes.clone(), offsets.clone(), disagree).is_err());
        let mut missing = offsets.clone();
        missing[2].pop();
        assert!(SparseVector::from_parts(axes.clone(), missing, indices.clone()).is_err());
        let mut out_of_range = indices.clone();
        out_of_range[0][0] = 4;
        assert!(SparseVector::from_parts(axes.clone(), offsets.clone(), out_of_range).is_err());
        let other_bits = [true, false, false, false, false, false, true, false];
        let (other_offsets, other_indices) = sparse_parts(&axes, &other_bits);
        let other = SparseVector::from_parts(axes.clone(), other_offsets, other_indices).unwrap();
        assert!(
            DenseVector::from_packed_with_sparse(axes.clone(), vec![129], Some(other)).is_err()
        );
        let (starts, mut entries) = sparse_parts(
            &axes,
            &[true, true, false, false, false, false, false, false],
        );
        entries[0][1] = entries[0][0];
        assert!(SparseVector::from_parts(axes, starts, entries).is_err());
    }

    #[test]
    fn one_group_binary_sumchecks_authenticate_dense_and_sparse_encodings() {
        let source = "verifier n = public_uint(\"n\")\n\
            prover A = input(\"A\", [n], \"binary\")\n\
            commit C_A A\n\
            verifier total = public_uint(\"total\")\n\
            sumcheck total [p] lambda u: A(u)\n\
            open C_A(p.point) = pi.value";
        for n in [0, 1, 7] {
            let bits: Vec<_> = (0..1 << n).map(|i| i % 71 == 0).collect();
            let total = bits.iter().filter(|&&one| one).count();
            for a in [
                json!(bits.iter().map(|&bit| u8::from(bit)).collect::<Vec<_>>()),
                encoded(&[n], &bits),
            ] {
                let report = run(source, json!({"n":n,"A":a,"total":total})).unwrap();
                assert_eq!(report.binary_commitments, 1);
                assert_eq!(report.rounds, n);
            }
            assert!(
                run(
                    source,
                    json!({"n":n,"A":encoded(&[n], &bits),"total":total+1})
                )
                .is_err()
            );
        }
    }

    #[test]
    fn middle_group_sumcheck_fuses_binary_projections_and_handles_zero_axes() {
        let source = "verifier r = public_uint(\"r\")\n\
            verifier s = public_uint(\"s\")\n\
            verifier c = public_uint(\"c\")\n\
            prover A = input(\"A\", [r, s, c], \"binary\")\n\
            prover C = input(\"C\", [r, r, r, c], \"field\")\n\
            commit C_A A\n\
            commit C_C C\n\
            verifier q $= F^(3*r+c)\n\
            verifier x = head(q, r)\n\
            verifier y = head(tail(q, 2*r+c), r)\n\
            verifier w = head(tail(q, r+c), r)\n\
            verifier z = tail(q, c)\n\
            prover total = C(x,y,w,z)\n\
            open C_C(q) = total\n\
            sumcheck total [p_x,p_y,p_w] lambda k: A(x,k,z)+A(y,k,z)+A(w,k,z)\n\
            open C_A(p_x.point) = pi_x.value\n\
            open C_A(p_y.point) = pi_y.value\n\
            open C_A(p_w.point) = pi_w.value";
        for (r, s, c) in [(1, 2, 1), (0, 2, 1), (1, 0, 2), (1, 2, 0), (0, 0, 0)] {
            let bits: Vec<_> = (0..1 << (r + s + c))
                .map(|i| (i * i + 3 * i + 1) % 7 < 3)
                .collect();
            let mask = (1 << r) - 1;
            let output: Vec<u64> = (0..1 << (3 * r + c))
                .map(|i| {
                    let x = (i >> (2 * r + c)) & mask;
                    let y = (i >> (r + c)) & mask;
                    let w = (i >> c) & mask;
                    let z = i & ((1 << c) - 1);
                    (0..1 << s)
                        .map(|k| {
                            [x, y, w]
                                .iter()
                                .map(|&left| u64::from(bits[(((left << s) | k) << c) | z]))
                                .sum::<u64>()
                        })
                        .sum()
                })
                .collect();
            for a in [
                json!(bits.iter().map(|&bit| u8::from(bit)).collect::<Vec<_>>()),
                encoded(&[r, s, c], &bits),
            ] {
                let data = json!({"r":r,"s":s,"c":c,"A":a,"C":output});
                let report = run(source, data.clone()).unwrap();
                assert_eq!(report.binary_commitments, 1);
                assert_eq!(report.openings, 4);
                assert_eq!(report.rounds, s);
                let mut wrong = data;
                wrong["C"][0] = json!(output[0] + 1);
                assert!(run(source, wrong).is_err());
            }
        }
    }

    #[test]
    fn one_input_can_be_reused_with_flat_and_three_group_axes() {
        let bits: Vec<_> = (0..64).map(|i| i % 17 == 0).collect();
        let source = "prover flat = input(\"A\", [6], \"binary\")\n\
            prover grouped = input(\"A\", [1,2,3], \"binary\")\n\
            commit C_flat flat\n\
            commit C_grouped grouped\n\
            sumcheck 0 [p_flat,p_grouped] lambda u: flat(u)-grouped(u)\n\
            open C_flat(p_flat.point) = pi_flat.value\n\
            open C_grouped(p_grouped.point) = pi_grouped.value";
        let report = run(source, json!({"A":encoded(&[6], &bits)})).unwrap();
        assert_eq!(report.binary_commitments, 2);
        assert_eq!(report.rounds, 6);
    }
}

mod fraudar_protocol_tests {
    use crate::protocol::{self, Report};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const FRAUDAR: &str = include_str!("../fraudar.protocol");

    fn generated(n_a: usize, n_b: usize, m: usize, seed: u64, f_bits: Option<usize>) -> Value {
        serde_json::to_value(
            crate::generate_data::build("fraudar", &[n_a, n_b, m], seed, None, 8, f_bits).unwrap(),
        )
        .unwrap()
    }

    fn execute(source: &str, mut data: Value) -> Result<Report, String> {
        if data.get("setup").is_none() {
            crate::test::prepare(&mut data)?;
        }
        protocol::run(source, data, &mut StdRng::seed_from_u64(841), |_, _| {})
    }

    fn fixture() -> Value {
        generated(1, 2, 3, 7, None)
    }

    fn numbers(data: &Value, key: &str) -> Vec<u64> {
        data[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }

    #[test]
    fn generated_counts_weights_and_orientation_match_independent_peeling() {
        for (n_a, n_b, m) in [(0, 0, 0), (1, 2, 3), (3, 1, 3), (2, 3, 3)] {
            let data = generated(n_a, n_b, m, 7, None);
            let (users, targets) = (1 << n_a, 1 << n_b);
            let (a, b) = (numbers(&data, "A"), numbers(&data, "B"));
            assert_eq!(a.len(), 1 << m);
            let pairs: std::collections::HashSet<_> = a.iter().zip(&b).collect();
            assert_eq!(pairs.len(), 1 << m);
            let mut c_b = vec![0u64; targets];
            for &target in &b {
                c_b[target as usize] += 1;
            }
            assert_eq!(numbers(&data, "c_B"), c_b);
            let mut c_a = vec![0u64; users];
            for &user in &a {
                c_a[user as usize] += 1;
            }
            assert_eq!(numbers(&data, "c_A"), c_a);
            let f_bits = 64 - c_b.iter().max().unwrap().leading_zeros() as usize;
            assert_eq!(data["f_bits"], json!(f_bits));
            let f = numbers(&data, "f");
            assert_eq!(f.len(), 1 << f_bits);
            for (degree, &weight) in f.iter().enumerate() {
                assert_eq!(weight, (8.0 / ((degree + 5) as f64).ln()).ceil() as u64);
            }
            let mut c_f = vec![0u64; 1 << f_bits];
            for &degree in &c_b {
                c_f[degree as usize] += 1;
            }
            assert_eq!(numbers(&data, "c_f"), c_f);
            let w: Vec<_> = c_b.iter().map(|&degree| f[degree as usize]).collect();
            let weights: Vec<_> = b.iter().map(|&target| w[target as usize]).collect();
            assert_eq!(numbers(&data, "w"), w);
            assert_eq!(numbers(&data, "W"), weights);
            let mut alive = vec![true; users + targets];
            let mut charged = vec![0u64; users + targets];
            let mut orientation = vec![0u64; 1 << m];
            for _ in 0..users + targets {
                let mut loads = vec![0u64; users + targets];
                for (edge, (&user, &target)) in a.iter().zip(&b).enumerate() {
                    if alive[user as usize] && alive[users + target as usize] {
                        loads[user as usize] += weights[edge];
                        loads[users + target as usize] += weights[edge];
                    }
                }
                let vertex = (0..alive.len())
                    .filter(|&v| alive[v])
                    .min_by_key(|&v| (loads[v], v))
                    .unwrap();
                charged[vertex] = loads[vertex];
                for (edge, (&user, &target)) in a.iter().zip(&b).enumerate() {
                    if vertex == users + target as usize && alive[user as usize] {
                        orientation[edge] = 1;
                    }
                }
                alive[vertex] = false;
            }
            assert_eq!(numbers(&data, "D_A"), charged[..users]);
            assert_eq!(numbers(&data, "D_B"), charged[users..]);
            let words = data["S"]["words"].as_array().unwrap();
            for (edge, &s) in orientation.iter().enumerate() {
                assert_eq!(words[edge / 64].as_u64().unwrap() >> (edge % 64) & 1, s);
            }
            assert_eq!(charged.iter().sum::<u64>(), weights.iter().sum::<u64>());
            let maximum = *charged.iter().max().unwrap();
            let kbits = 64 - maximum.leading_zeros() as usize;
            assert_eq!(data["kbits"], json!(kbits));
            let mut counts = vec![0u64; 1 << kbits];
            for &load in &charged {
                counts[load as usize] += 1;
            }
            assert_eq!(numbers(&data, "c_D"), counts);
            let report = execute(FRAUDAR, data).unwrap();
            assert_eq!(report.fractional_sumchecks, 3);
            assert_eq!(report.sumchecks, 1);
            assert_eq!(report.commitments, 11);
            assert_eq!(report.derived_commitments, 2);
        }
    }

    #[test]
    fn reusable_public_setup_works_for_different_graphs_with_fixed_table_domain() {
        let mut first = generated(2, 2, 3, 7, Some(3));
        crate::test::prepare(&mut first).unwrap();
        let mut second = generated(2, 2, 3, 9, Some(3));
        assert_eq!(first["f"], second["f"]);
        second["setup"] = first["setup"].clone();
        assert!(execute(FRAUDAR, first).is_ok());
        assert!(execute(FRAUDAR, second).is_ok());
    }

    #[test]
    fn rejects_changed_initial_vectors_counts_and_public_table() {
        let data = fixture();
        for name in ["c_A", "c_B", "c_D", "c_f", "w", "W", "D_A", "D_B"] {
            let mut wrong = data.clone();
            wrong[name][0] = json!(wrong[name][0].as_u64().unwrap() + 1);
            assert!(execute(FRAUDAR, wrong).is_err(), "accepted changed {name}");
        }
        for (name, dimension) in [("A", "n_A"), ("B", "n_B")] {
            let mut wrong = data.clone();
            wrong[name][0] = json!(1u64 << wrong[dimension].as_u64().unwrap());
            assert!(
                execute(FRAUDAR, wrong).is_err(),
                "accepted out-of-range {name}"
            );
        }
        let mut wrong = data.clone();
        let word = wrong["S"]["words"][0].as_u64().unwrap();
        wrong["S"]["words"][0] = json!(word ^ 1);
        assert!(execute(FRAUDAR, wrong).is_err());
        let mut wrong = data;
        crate::test::prepare(&mut wrong).unwrap();
        wrong["f"][2] = json!(wrong["f"][2].as_u64().unwrap() + 1);
        assert!(execute(FRAUDAR, wrong).is_err());
    }

    #[test]
    fn reusable_table_commitment_binds_weights_even_when_all_witnesses_are_adjusted() {
        let mut wrong = fixture();
        crate::test::prepare(&mut wrong).unwrap();
        let previous = wrong["f"][2].as_u64().unwrap();
        let replacement = previous - 1;
        wrong["f"][2] = json!(replacement);
        for name in ["w", "W"] {
            for value in wrong[name].as_array_mut().unwrap() {
                assert_eq!(value.as_u64().unwrap(), previous);
                *value = json!(replacement);
            }
        }
        let mut counts = vec![0u64; wrong["c_D"].as_array().unwrap().len()];
        for name in ["D_A", "D_B"] {
            for value in wrong[name].as_array_mut().unwrap() {
                let load = value.as_u64().unwrap();
                assert_eq!(load % previous, 0);
                let adjusted = load / previous * replacement;
                *value = json!(adjusted);
                counts[adjusted as usize] += 1;
            }
        }
        wrong["c_D"] = json!(counts);
        let error = execute(FRAUDAR, wrong).unwrap_err();
        assert!(
            error.contains("Hyrax opening verification failed"),
            "{error}"
        );
    }

    #[test]
    fn swapped_loads_with_unchanged_histogram_fail_the_load_identity() {
        let mut wrong = fixture();
        let user = wrong["D_A"][0].clone();
        let target = wrong["D_B"][2].clone();
        assert_ne!(user, target);
        wrong["D_A"][0] = target;
        wrong["D_B"][2] = user;
        let error = execute(FRAUDAR, wrong).unwrap_err();
        assert!(error.contains("roots do not sum to zero")
            || error.contains("zero-knowledge batched linear proof failed"), "{error}");
    }

    /// Shifting S by +t,-t,-t,+t around a 4-cycle whose targets share a weight
    /// preserves every load, so only the zero check S(1-S)=0 can reject it.
    #[test]
    fn fractional_orientation_with_unchanged_loads_fails_the_booleanity_check() {
        let field_s = FRAUDAR.replace(
            r#"prover S = input("S", [m], "binary")"#,
            r#"prover S = input("S", [m], "field")"#,
        );
        let mut found = false;
        for seed in 0..64 {
            let mut data = generated(2, 2, 4, seed, None);
            let (a, b, w) = (
                numbers(&data, "A"),
                numbers(&data, "B"),
                numbers(&data, "w"),
            );
            let edge = |u: u64, t: u64| a.iter().zip(&b).position(|p| p == (&u, &t));
            let cycle = (0..4u64)
                .flat_map(|u1| (u1 + 1..4).map(move |u2| (u1, u2)))
                .find_map(|(u1, u2)| {
                    (0..4u64)
                        .flat_map(|t1| (t1 + 1..4).map(move |t2| (t1, t2)))
                        .find_map(|(t1, t2)| {
                            let edges =
                                [edge(u1, t1)?, edge(u1, t2)?, edge(u2, t1)?, edge(u2, t2)?];
                            (w[t1 as usize] == w[t2 as usize]).then_some(edges)
                        })
                });
            let Some(edges) = cycle else { continue };
            let words = data["S"]["words"][0].as_u64().unwrap();
            let mut s: Vec<i64> = (0..16).map(|k| (words >> k & 1) as i64).collect();
            data["S"] = serde_json::json!(s);
            assert!(execute(&field_s, data.clone()).is_ok());
            for (edge, shift) in edges.into_iter().zip([1, -1, -1, 1]) {
                s[edge] += 2 * shift;
            }
            data["S"] = serde_json::json!(s);
            let error = execute(&field_s, data.clone()).unwrap_err();
            assert!(error.contains("sumcheck"), "{error}");
            // Without its zero-check term, the same cheating orientation is accepted.
            let unchecked = field_s.replace(" + delta * S(k) * (1 - S(k))", "");
            assert_ne!(unchecked, field_s);
            assert!(execute(&unchecked, data).is_ok());
            found = true;
            break;
        }
        assert!(found, "no generated graph contains an equal-weight 4-cycle");
    }

    #[test]
    fn protocol_requires_every_terminal_opening_and_commitment_stage() {
        let data = fixture();
        for line in FRAUDAR.lines().filter(|line| line.starts_with("open ")) {
            assert!(
                execute(&FRAUDAR.replace(line, ""), data.clone()).is_err(),
                "accepted missing {line}"
            );
        }
        for name in ["C_A A", "C_W W", "C_D_A D_A", "C_c_f c_f"] {
            let late = FRAUDAR.replace(&format!("commit {name}\n"), "").replace(
                "verifier beta_D $= F",
                &format!("verifier beta_D $= F\ncommit {name}"),
            );
            assert!(
                execute(&late, data.clone()).is_err(),
                "accepted late {name}"
            );
        }
    }

    #[test]
    fn combined_load_claims_require_independent_fresh_random_coefficients() {
        let data = fixture();
        let original = "p_X_A.value + gamma * p_X_B.value + epsilon * p_W.value";
        for (claim, lambda_from, lambda_to) in [
            (
                "p_X_A.value + gamma * p_X_B.value + gamma * p_W.value",
                "+ epsilon)",
                "+ gamma)",
            ),
            (
                "p_X_A.value + p_X_B.value + epsilon * p_W.value",
                "gamma * S(k)",
                "S(k)",
            ),
        ] {
            let source = FRAUDAR
                .replace(original, claim)
                .replace(lambda_from, lambda_to);
            assert!(execute(&source, data.clone()).is_err(), "accepted {claim}");
        }
        // The factored lambda relies on the batched point; a different one is rejected.
        let moved = FRAUDAR.replace("p_W.point == rho", "p_D_A.point == rho");
        assert!(execute(&moved, data.clone()).is_err());
        for assignment in ["verifier gamma = 1", "verifier gamma = beta_D"] {
            assert!(
                execute(
                    &FRAUDAR.replace("verifier gamma $= F", assignment),
                    data.clone()
                )
                .is_err()
            );
        }
    }
}

mod generated_inputs_tests {
    use crate::{generate_data, protocol};
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::Value;

    fn generate(proof: &str, dimensions: &[usize], seed: u64) -> Value {
        serde_json::to_value(generate_data::build(proof, dimensions, seed, None, 8, None).unwrap())
            .unwrap()
    }
    fn numbers(data: &Value, key: &str) -> Vec<u64> {
        data[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap())
            .collect()
    }
    fn histogram(values: &[u64], len: usize) -> Vec<u64> {
        let mut result = vec![0; len];
        for &value in values {
            result[value as usize] += 1;
        }
        result
    }
    fn prove(source: &str, data: Value) -> protocol::Report {
        protocol::run(source, data, &mut StdRng::seed_from_u64(455), |_, _| {}).unwrap()
    }

    #[test]
    fn matmul_inputs_use_column_inner_b_and_independently_correct_products() {
        for dimensions in [[0, 0, 0], [1, 0, 2], [2, 1, 3], [3, 2, 0]] {
            let data = generate("matmul", &dimensions, 15);
            assert_eq!(data, generate("matmul", &dimensions, 15));
            let (rows, inner, columns) =
                (1 << dimensions[0], 1 << dimensions[1], 1 << dimensions[2]);
            let a = numbers(&data, "A");
            let b = numbers(&data, "B");
            let c = numbers(&data, "C");
            assert_eq!(a.len(), rows * inner);
            assert_eq!(b.len(), columns * inner);
            assert_eq!(c.len(), rows * columns);
            assert!(a.iter().chain(&b).all(|&value| value < 256));
            for row in 0..rows {
                for column in 0..columns {
                    let expected = (0..inner)
                        .map(|k| a[row * inner + k] * b[column * inner + k])
                        .sum::<u64>();
                    assert_eq!(c[row * columns + column], expected);
                }
            }
            let report = prove(include_str!("../matmul.protocol"), data);
            assert_eq!(report.commitments, 3);
            assert_eq!(report.openings, 3);
            assert_eq!(report.rounds, dimensions[1]);
        }
    }

    #[test]
    fn mul_inputs_match_independent_pointwise_products() {
        for n in [0, 3, 7] {
            let data = generate("mul", &[n], 29);
            let a = numbers(&data, "A");
            let b = numbers(&data, "B");
            let c = numbers(&data, "C");
            assert_eq!(a.len(), 1 << n);
            assert_eq!(b.len(), a.len());
            assert_eq!(c.len(), a.len());
            assert_eq!(c, a.iter().zip(&b).map(|(a, b)| a * b).collect::<Vec<_>>());
            assert!(a.iter().chain(&b).all(|&value| value < 256));
            let report = prove(include_str!("../legacy/mul.protocol"), data);
            assert_eq!(report.commitments, 3);
            assert_eq!(report.openings, 3);
            assert_eq!(report.rounds, n);
        }
    }

    fn naive_degeneracy(vertices: usize, u: &[u64], v: &[u64]) -> usize {
        let mut alive = vec![true; vertices];
        let mut result = 0;
        for _ in 0..vertices {
            let mut degree = vec![0; vertices];
            for (&a, &b) in u.iter().zip(v) {
                if alive[a as usize] && alive[b as usize] {
                    degree[a as usize] += 1;
                    degree[b as usize] += 1;
                }
            }
            let vertex = (0..vertices)
                .filter(|&vertex| alive[vertex])
                .min_by_key(|&vertex| (degree[vertex], vertex))
                .unwrap();
            result = result.max(degree[vertex]);
            alive[vertex] = false;
        }
        result
    }

    #[test]
    fn core_decomposition_handles_isolates_trees_cycles_and_disconnected_cores() {
        let cases = [
            (4, vec![], 0),
            (5, vec![(0, 1), (0, 2), (0, 3), (0, 4)], 1),
            (4, vec![(0, 1), (1, 2), (2, 3), (3, 0)], 2),
            (6, vec![(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], 2),
        ];
        for (vertices, edges, expected) in cases {
            let u = edges.iter().map(|&(a, _)| a).collect::<Vec<u32>>();
            let v = edges.iter().map(|&(_, b)| b).collect::<Vec<u32>>();
            let (order, degeneracy) = generate_data::core_decomposition(vertices, &u, &v).unwrap();
            assert_eq!(degeneracy, expected);
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..vertices as u32).collect::<Vec<_>>());
            let mut labels = vec![0; vertices];
            for (label, &vertex) in order.iter().enumerate() {
                labels[vertex as usize] = label;
            }
            let mut outgoing = vec![0; vertices];
            for (&a, &b) in u.iter().zip(&v) {
                outgoing[labels[a as usize].min(labels[b as usize])] += 1;
            }
            assert_eq!(*outgoing.iter().max().unwrap(), expected as usize);
        }
        for (vertices, u, v) in [
            (0, vec![], vec![]),
            (2, vec![0], vec![]),
            (2, vec![0], vec![0]),
            (2, vec![0], vec![2]),
        ] {
            assert!(generate_data::core_decomposition(vertices, &u, &v).is_err());
        }
    }

    #[test]
    fn kcore_inputs_bind_orientation_counts_bounds_and_independent_degeneracy() {
        for (n, m) in [(1, 0), (3, 2), (4, 5), (5, 6)] {
            for seed in [0, 13, 29] {
                let data = generate("kcore", &[n, m], seed);
                let u = numbers(&data, "U");
                let v = numbers(&data, "V");
                let d = numbers(&data, "D");
                assert_eq!(u.len(), 1 << m);
                assert_eq!(v.len(), u.len());
                assert_eq!(d.len(), 1 << n);
                assert!(u.iter().zip(&v).all(|(&a, &b)| a < b && b < (1 << n)));
                assert_eq!(
                    u.iter()
                        .zip(&v)
                        .collect::<std::collections::HashSet<_>>()
                        .len(),
                    u.len()
                );
                assert_eq!(d, histogram(&u, 1 << n));
                assert_eq!(numbers(&data, "c_V"), histogram(&v, 1 << n));
                let delta = u
                    .iter()
                    .zip(&v)
                    .map(|(&a, &b)| b - a - 1)
                    .collect::<Vec<_>>();
                assert_eq!(numbers(&data, "c_Delta"), histogram(&delta, 1 << n));
                let bits = 64 - d.iter().max().unwrap().leading_zeros() as usize;
                assert_eq!(data["kbits"].as_u64().unwrap() as usize, bits);
                assert_eq!(data["K"].as_u64().unwrap(), 1 << bits);
                assert_eq!(numbers(&data, "c_D"), histogram(&d, 1 << bits));
                let independent = naive_degeneracy(1 << n, &u, &v);
                assert_eq!(data["degeneracy"].as_u64().unwrap() as usize, independent);
                assert_eq!(*d.iter().max().unwrap() as usize, independent);
                let report = prove(include_str!("../no_kcore.protocol"), data);
                assert_eq!(report.fractional_sumchecks, 4);
                assert_eq!(report.sumchecks, 0);
            }
        }
    }

    #[test]
    fn generator_seeds_and_proof_aliases_are_reproducible() {
        for (proof, alias, dimensions) in [
            ("AAT", "aat", vec![3, 2, 2]),
            ("kcore", "no_kcore", vec![3, 2]),
            ("fraudar", "FRAUDAR", vec![2, 2, 3]),
        ] {
            let data = generate(proof, &dimensions, 45);
            assert_eq!(data, generate(proof, &dimensions, 45));
            assert_eq!(data, generate(alias, &dimensions, 45));
        }
        assert_ne!(generate("mul", &[7], 45), generate("mul", &[7], 46));
    }

    #[test]
    fn generators_reject_invalid_proof_arity_dimensions_and_graph_capacity() {
        for (proof, dimensions) in [
            ("unknown", vec![1]),
            ("matmul", vec![1, 2]),
            ("mul", vec![1, 2]),
            ("kcore", vec![1]),
            ("AAT", vec![1, 2]),
            ("fraudar", vec![1, 2]),
            ("matmul", vec![0, 0, 32]),
            ("mul", vec![32]),
            ("kcore", vec![0, 0]),
            ("kcore", vec![33, 0]),
            ("kcore", vec![1, 1]),
            ("AAT", vec![3, 1, 1]),
            ("AAT", vec![0, 32, 0]),
            ("fraudar", vec![32, 0, 0]),
            ("fraudar", vec![1, 1, 3]),
        ] {
            assert!(
                generate_data::build(proof, &dimensions, 0, None, 8, None).is_err(),
                "accepted {proof} {dimensions:?}"
            );
        }
        for (proof, dimensions, bits, scale, f_bits) in [
            ("AAT", vec![2, 1, 1], Some(1), 8, None),
            ("AAT", vec![0, 0, 0], Some(17), 8, None),
            ("fraudar", vec![1, 1, 2], None, 0, None),
            ("fraudar", vec![1, 1, 2], None, 8, Some(0)),
            ("fraudar", vec![0, 0, 0], None, 8, Some(33)),
        ] {
            assert!(
                generate_data::build(proof, &dimensions, 0, bits, scale, f_bits).is_err(),
                "accepted {proof} {dimensions:?} bits={bits:?} scale={scale} f_bits={f_bits:?}"
            );
        }
    }
}

mod protocol_gadget_tests {
    use crate::protocol;
    use num_bigint::BigUint;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    fn run(source: &str, inputs: Value) -> Result<protocol::Report, String> {
        protocol::run(source, inputs, &mut StdRng::seed_from_u64(213), |_, _| {})
    }

    #[test]
    fn unsigned_range_gadget_proves_full_width_values_with_both_limb_sizes() {
        for limb_bits in [8, 16] {
            let widths: Vec<usize> = [8, 16, 32, 64, 128]
                .into_iter()
                .filter(|&width| width >= limb_bits)
                .collect();
            let mut source = String::new();
            let mut inputs = json!({});
            for &width in &widths {
                let name = format!("X{width}");
                source.push_str(&format!(
                    "prover {name} = input(\"{name}\", [1], \"field\")\ncommit C_{name} {name}\n"
                ));
                let maximum = (BigUint::from(1u8) << width) - BigUint::from(1u8);
                inputs[&name] = json!(["0", maximum.to_string()]);
            }
            let names = widths
                .iter()
                .map(|width| format!("X{width}"))
                .collect::<Vec<_>>()
                .join(", ");
            let bounds = widths
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            source.push_str(&format!(
                "verifier range_check([{names}], [{bounds}], {limb_bits})\n"
            ));
            let report = run(&source, inputs).unwrap();
            assert_eq!(report.sumchecks, widths.len());
            assert_eq!(report.fractional_sumchecks, 1);
            assert_eq!(report.commitments, 2 * widths.len() + 1);
        }
    }

    #[test]
    fn unsigned_range_gadget_authenticates_linear_combinations_and_history_slices() {
        let source = r#"
prover X = input("X", [1], "u64")
prover Y = input("Y", [1], "u64")
prover H = input("H", [2, 1], "u64")
commit C_X X
commit C_Y Y
commit C_H H
verifier range_check([2 * X + Y], [8], 8)
for t in range(4):
    verifier point = bit_point(t, 2)
    verifier range_check([contract(H, point)], [8], 8)
end
"#;
        let report = run(source, json!({"X":[1,2], "Y":[3,4], "H":[0,1,2,3,4,5,6,7]})).unwrap();
        assert_eq!(report.sumchecks, 5);
        assert_eq!(report.fractional_sumchecks, 5);

        let constant_rows = r#"
prover H = input("H", [2,1], "u64")
commit C_H H
verifier q $= F^2
verifier range_check([contract(H, q)], [8], 8)
"#;
        assert!(run(constant_rows, json!({"H":[7,8,7,8,7,8,7,8]})).is_ok());
    }

    #[test]
    fn unsigned_range_overflow_and_negative_values_fail_the_proof() {
        for width in [8usize, 16, 32, 64, 128] {
            let source = format!(
                "prover X = input(\"X\",[1],\"field\")\ncommit C_X X\nverifier range_check([X],[{width}],8)\n"
            );
            let oversized = (BigUint::from(1u8) << width).to_string();
            let error = run(&source, json!({"X":["0",oversized]})).unwrap_err();
            assert!(error.contains("sumcheck"), "width {width}: {error}");
        }
        let negative = r#"
prover X = input("X",[1],"u64")
prover Y = input("Y",[1],"u64")
commit C_X X
commit C_Y Y
verifier range_check([X-Y],[64],8)
"#;
        let error = run(negative, json!({"X":[0,2],"Y":[1,1]})).unwrap_err();
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn unsigned_range_gadget_rejects_missing_anchors_and_invalid_widths() {
        let missing = "prover X = input(\"X\",[1],\"u64\")\nverifier range_check([X],[8],8)\n";
        assert!(
            run(missing, json!({"X":[0,1]}))
                .unwrap_err()
                .contains("commitment")
        );
        let narrow =
            "prover X = input(\"X\",[1],\"u64\")\ncommit C_X X\nverifier range_check([X],[8],16)\n";
        assert!(
            run(narrow, json!({"X":[0,1]}))
                .unwrap_err()
                .contains("width")
        );
    }

    #[test]
    fn unsigned_range_proof_errors_preserve_the_instruction_source_line() {
        let source =
            "prover X = input(\"X\",[1],\"u64\")\ncommit C_X X\nverifier range_check([X],[8],8)\n";
        let error = run(source, json!({"X":[0,256]})).unwrap_err();
        assert!(error.starts_with("line 3:"), "{error}");
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn public_loops_are_hygienic_across_nested_and_repeated_headers() {
        let source = r#"
verifier iterations = public_uint("iterations")
verifier clusters = public_uint("clusters")
prover X = input("X",[1],"u64")
commit C_X X
for t in range(iterations):
    verifier marker = t
    verifier assert(marker == t)
    verifier q $= F^1
    sumcheck 3 [p_X] lambda t: X(t)
    open C_X(p_X.point) = pi_X.value
end
for t in range(iterations):
    verifier q $= F^1
    sumcheck 3 [p_X] lambda t: X(t)
    open C_X(p_X.point) = pi_X.value
end
for t in range(iterations):
    for k in range(clusters):
        verifier marker = t * clusters + k
        verifier assert(marker == t * clusters + k)
        verifier q $= F^1
        sumcheck 3 [p_X] lambda k: X(k)
        open C_X(p_X.point) = pi_X.value
    end
end
"#;
        let report = run(source, json!({"iterations":2,"clusters":2,"X":[1,2]})).unwrap();
        assert_eq!(report.sumchecks, 8);
    }

    #[test]
    fn public_loops_preserve_source_lines_and_allow_empty_bodies() {
        let source = "# source header\nfor t in range(2):\n    verifier assert(t < 1)\nend\n";
        assert!(run(source, json!({})).unwrap_err().starts_with("line 3:"));
        let malformed =
            "# source header\nfor t in range(1):\n    verifier range_check([X],[8],\nend\n";
        let error = run(malformed, json!({})).unwrap_err();
        assert!(error.starts_with("line 3:"), "{error}");
        let empty = r#"
prover X = input("X",[1],"u64")
commit C_X X
for t in range(0):
    verifier assert(1 == 0)
end
sumcheck 3 [p_X] lambda v: X(v)
open C_X(p_X.point) = pi_X.value
"#;
        assert_eq!(run(empty, json!({"X":[1,2]})).unwrap().sumchecks, 1);
    }

    #[test]
    fn public_loop_bounds_reject_shift_overflow() {
        let error = run(
            "for t in range(4 << 62):\n    verifier assert(1 == 0)\nend\n",
            json!({}),
        )
        .unwrap_err();
        assert!(error.contains("overflow"), "{error}");
    }

    #[test]
    fn public_loop_bounds_resolve_declared_aliases_instead_of_unrelated_json_names() {
        let source = r#"
prover X = input("X",[1],"u64")
commit C_X X
verifier alias = public_uint("rounds")+1
for t in range(alias):
    sumcheck 3 [p_X] lambda v: X(v)
    open C_X(p_X.point) = pi_X.value
end
"#;
        let report = run(source, json!({"X":[1,2],"rounds":2,"alias":0})).unwrap();
        assert_eq!(report.sumchecks, 3);
        for source in [
            "for t in range(future):\n    verifier assert(1 == 1)\nend\nverifier future = public_uint(\"future\")\n",
            "verifier random_value $= F\nfor t in range(random_value):\n    verifier assert(1 == 1)\nend\n",
            "prover private = 1\nfor t in range(private):\n    verifier assert(1 == 1)\nend\n",
        ] {
            let error = run(source, json!({"future":0,"random_value":0,"private":0})).unwrap_err();
            assert!(error.contains("public"), "{error}");
        }
    }

    #[test]
    fn unsigned_range_gadget_cannot_overwrite_existing_verifier_values() {
        for name in ["__range_3_value_0", "__range_3_full_q_0"] {
            let source = format!(
                "prover X = input(\"X\",[1],\"u64\")\ncommit C_X X\nverifier {name} = 7\nverifier range_check([X],[8],8)\n"
            );
            let error = run(&source, json!({"X":[0,1]})).unwrap_err();
            assert!(error.contains("already defined"), "{error}");
        }
    }

    #[test]
    fn packed_products_and_squares_of_linear_expressions_are_authenticated() {
        let source = r#"
prover X = input("X",[2],"binary")
prover Y = input("Y",[2],"binary")
prover P = X*Y
prover Difference = X-Y
prover Squared = Difference*Difference
commit C_X X
commit C_Y Y
commit C_P P
verifier q $= F^2
sumcheck 0 [p_P,p_X,p_Y] lambda u: eq(q,u)*(P(u)-X(u)*Y(u))
open C_P(p_P.point) = pi_P.value
open C_X(p_X.point) = pi_X.value
open C_Y(p_Y.point) = pi_Y.value
sumcheck 2 [p_squared] lambda u: Squared(u)
sumcheck p_squared.value [p_square_X,p_square_Y] lambda u: eq(p_squared.point,u)*(X(u)-Y(u))*(X(u)-Y(u))
open C_X(p_square_X.point) = pi_square_X.value
open C_Y(p_square_Y.point) = pi_square_Y.value
"#;
        let report = run(source, json!({"X":{"words":[12]},"Y":{"words":[10]}})).unwrap();
        assert_eq!(report.binary_commitments, 3);
        assert_eq!(report.sumchecks, 3);
    }
}

mod copycatch_core_tests {
    use crate::generate_data::{self, CopyCatchConfig, CopyCatchTrace};

    fn config() -> CopyCatchConfig {
        CopyCatchConfig {
            iterations: 4,
            clusters: 1,
            pages: 2,
            min_users: 1,
            delta: 2,
            rho_num: 3,
            rho_den: 4,
            timestamp_bits: 8,
            plant_users: 0,
        }
    }

    fn check_against_dense_reference(
        a: &[u32],
        b: &[u32],
        times: &[u64],
        seed_pages: &[u32],
        seed_centers: &[u64],
        config: &CopyCatchConfig,
        users: usize,
        pages: usize,
    ) -> CopyCatchTrace {
        let initial_centers: Vec<_> = seed_centers
            .iter()
            .flat_map(|&center| vec![center; pages])
            .collect();
        let trace = generate_data::copycatch_trace(
            a,
            b,
            times,
            seed_pages,
            &initial_centers,
            config,
            users,
            pages,
        )
        .unwrap();
        let mut matrix = vec![None; users * pages];
        for ((&u, &p), &t) in a.iter().zip(b).zip(times) {
            assert!(matrix[u as usize * pages + p as usize].replace(t).is_none());
        }
        let mut centers: Vec<_> = seed_centers.iter().flat_map(|&c| vec![c; pages]).collect();
        let mut selected = vec![false; pages * config.clusters];
        for (cluster, &page) in seed_pages.iter().enumerate() {
            selected[cluster * pages + page as usize] = true;
        }
        for step in 0..=config.iterations {
            assert_eq!(trace.states[step].centers, centers);
            assert_eq!(trace.states[step].selected_pages, selected);
            let mut scores = vec![0u64; config.clusters * users];
            let mut members = vec![false; config.clusters * users];
            let mut count = vec![0u64; config.clusters * pages];
            let mut sum = vec![0u64; config.clusters * pages];
            let mut vsum = vec![0u64; config.clusters * pages];
            for cluster in 0..config.clusters {
                let base = cluster * pages;
                let selected_count =
                    selected[base..base + pages].iter().filter(|&&v| v).count() as u128;
                for user in 0..users {
                    for page in 0..pages {
                        if let Some(time) = matrix[user * pages + page] {
                            if selected[base + page]
                                && time.abs_diff(centers[base + page]) <= config.delta
                            {
                                scores[cluster * users + user] += 1;
                            }
                        }
                    }
                    members[cluster * users + user] = u128::from(config.rho_den)
                        * u128::from(scores[cluster * users + user])
                        >= u128::from(config.rho_num) * selected_count;
                }
                for page in 0..pages {
                    for user in 0..users {
                        if let Some(time) = matrix[user * pages + page] {
                            let distance = time.abs_diff(centers[base + page]);
                            if members[cluster * users + user] && distance <= config.delta {
                                count[base + page] += 1;
                                sum[base + page] += time;
                                vsum[base + page] += distance * distance;
                            }
                        }
                    }
                }
            }
            assert_eq!(trace.steps[step].scores, scores);
            assert_eq!(trace.steps[step].members, members);
            assert_eq!(trace.steps[step].count, count);
            assert_eq!(trace.steps[step].sum, sum);
            assert_eq!(trace.steps[step].vsum, vsum);
            if step < config.iterations {
                for index in 0..centers.len() {
                    if count[index] > 0 {
                        centers[index] = sum[index] / count[index];
                    }
                }
                selected.fill(false);
                for cluster in 0..config.clusters {
                    let base = cluster * pages;
                    let mut remaining: Vec<_> = (0..pages).collect();
                    for _ in 0..config.pages {
                        let &best = remaining
                            .iter()
                            .max_by_key(|&&page| {
                                (
                                    count[base + page],
                                    std::cmp::Reverse(vsum[base + page]),
                                    std::cmp::Reverse(page),
                                )
                            })
                            .unwrap();
                        selected[base + best] = true;
                        remaining.retain(|&page| page != best);
                    }
                }
            }
        }
        trace
    }

    #[test]
    fn copycatch_closed_windows_fractional_thresholds_floor_means_and_zero_counts() {
        let trace = check_against_dense_reference(
            &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
            &[8, 12, 7, 13, 12, 9, 10, 10, 8, 12],
            &[0],
            &[10],
            &config(),
            4,
            4,
        );
        assert_eq!(trace.steps[0].members, [true, true, false, false]);
        assert_eq!(trace.steps[1].scores, [2, 2, 1, 1]);
        assert_eq!(trace.steps[1].members, [true, true, false, false]);
        assert_eq!(trace.steps[0].sum[1], 21);
        assert_eq!(trace.states[1].centers[1], 10);
        assert_eq!(trace.steps[0].count[3], 0);
        assert_eq!(trace.states[1].centers[3], 10);
        assert_eq!(trace.states[1].selected_pages, [true, true, false, false]);
        assert_eq!(trace.states.len(), 5);
        assert_eq!(trace.steps.len(), 5);
    }

    #[test]
    fn copycatch_breaks_count_ties_by_old_center_moment_then_page_id() {
        let mut config = config();
        config.pages = 1;
        config.delta = 3;
        config.rho_num = 1;
        config.rho_den = 1;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut time = Vec::new();
        for user in 0..4 {
            for page in 0..4 {
                a.push(user);
                b.push(page);
                time.push(match page {
                    0 => 11,
                    1 | 2 => 10,
                    _ => 12,
                });
            }
        }
        let trace = check_against_dense_reference(&a, &b, &time, &[0], &[10], &config, 4, 4);
        assert_eq!(trace.steps[0].count, [4, 4, 4, 4]);
        assert_eq!(trace.steps[0].vsum, [4, 0, 0, 16]);
        assert_eq!(trace.states[1].selected_pages, [false, true, false, false]);
    }

    #[test]
    fn copycatch_final_membership_is_recomputed_after_the_last_center_update() {
        let mut config = config();
        config.iterations = 1;
        config.pages = 1;
        let trace = check_against_dense_reference(
            &[0, 1, 2, 3],
            &[0, 0, 0, 0],
            &[8, 8, 8, 12],
            &[0],
            &[10],
            &config,
            4,
            2,
        );
        assert_eq!(trace.steps[0].members, [true, true, true, true]);
        assert_eq!(trace.states[1].centers[0], 9);
        assert_eq!(trace.steps[1].members, [true, true, true, false]);
    }

    #[test]
    fn copycatch_multiple_clusters_use_independent_page_centers() {
        let mut config = config();
        config.clusters = 2;
        let trace = check_against_dense_reference(
            &[0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 0, 1, 2, 3, 2, 3],
            &[8, 12, 10, 9, 40, 39, 42, 41],
            &[0, 2],
            &[10, 40],
            &config,
            4,
            4,
        );
        assert_eq!(
            trace.steps[0].members,
            [true, true, false, false, false, false, true, true]
        );
        assert_eq!(trace.states[1].centers, [9, 10, 10, 10, 40, 40, 41, 40]);
    }
}

mod copycatch_protocol_tests {
    use crate::{generate_data, protocol};
    use num_bigint::BigUint;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};

    const SOURCE: &str = include_str!("../copycatch.protocol");

    fn config(iterations: usize) -> generate_data::CopyCatchConfig {
        generate_data::CopyCatchConfig {
            iterations,
            clusters: 1,
            pages: 2,
            min_users: 8,
            delta: 1,
            rho_num: 3,
            rho_den: 4,
            timestamp_bits: 8,
            plant_users: 0,
        }
    }

    fn generate(config: &generate_data::CopyCatchConfig) -> Value {
        serde_json::to_value(
            generate_data::copycatch(2, 2, 3, config, 8, &mut StdRng::seed_from_u64(71)).unwrap(),
        )
        .unwrap()
    }

    fn run(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(109), |_, _| {})
    }

    fn increment(data: &mut Value, key: &str, index: usize) {
        let value = &mut data[key][index];
        *value = if let Some(integer) = value.as_u64() {
            json!(integer + 1)
        } else {
            let integer = value.as_str().unwrap().parse::<BigUint>().unwrap();
            json!((integer + BigUint::from(1u8)).to_string())
        };
    }

    fn flip_binary(data: &mut Value, key: &str, index: usize) {
        let value = &mut data[key]["words"][index / 64];
        *value = json!(value.as_u64().unwrap() ^ (1u64 << (index % 64)));
    }

    fn binary(data: &Value, key: &str, index: usize) -> bool {
        (data[key]["words"][index / 64].as_u64().unwrap() >> (index % 64)) & 1 == 1
    }

    fn complete_graph(times: Vec<u64>, config: &generate_data::CopyCatchConfig) -> Value {
        let a: Vec<_> = (0..4).flat_map(|user| vec![user; 4]).collect();
        let b: Vec<_> = (0..4).flat_map(|_| 0..4).collect();
        serde_json::to_value(
            generate_data::copycatch_from_edges(2, 2, a, b, times, vec![0], config, 8).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn copycatch_document_uses_closed_windows_and_exact_squared_distance_gaps() {
        let mut config = config(1);
        config.delta = 2;
        let data = complete_graph(
            vec![10, 10, 10, 10, 8, 12, 7, 13, 12, 8, 13, 7, 7, 13, 10, 10],
            &config,
        );
        assert!(binary(&data, "TimeMatch", 4));
        assert!(binary(&data, "TimeMatch", 5));
        assert!(!binary(&data, "TimeMatch", 6));
        assert!(!binary(&data, "TimeMatch", 7));
        for frame in 0..=config.iterations {
            for edge in 0..16 {
                let page = data["B"][edge].as_u64().unwrap() as usize;
                let time = data["Time"][edge].as_u64().unwrap();
                let center = data["Center"][frame * 4 + page].as_u64().unwrap();
                let distance = time.abs_diff(center) as i128;
                let matched = binary(&data, "TimeMatch", frame * 16 + edge);
                assert_eq!(matched, distance <= config.delta as i128);
                let gap = (config.delta as i128).pow(2) - distance.pow(2)
                    + if matched { 0 } else { 1i128 << 16 };
                assert_eq!(
                    data["TimeGap"][frame * 16 + edge].as_u64().unwrap(),
                    gap as u64
                );
            }
        }
        assert_eq!(
            (0..4)
                .map(|page| data["Center"][page].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [10, 10, 10, 10]
        );
        assert_eq!(
            (0..4)
                .map(|user| binary(&data, "Member", 4 + user))
                .collect::<Vec<_>>(),
            [true, true, true, false]
        );
    }

    #[test]
    fn copycatch_protocol_verifies_count_moment_and_page_id_tie_breaks() {
        let mut config = config(1);
        config.pages = 1;
        config.delta = 3;
        let data = complete_graph(
            vec![
                10, 10, 10, 10, 11, 10, 10, 12, 11, 10, 10, 12, 11, 10, 10, 12,
            ],
            &config,
        );
        assert_eq!(
            (0..4)
                .map(|page| data["Count"][page].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [4, 4, 4, 4]
        );
        assert_eq!(
            (0..4)
                .map(|page| data["Variance"][page].as_u64().unwrap())
                .collect::<Vec<_>>(),
            [3, 0, 0, 12]
        );
        assert_eq!(
            (0..4)
                .map(|page| binary(&data, "Selected", 4 + page))
                .collect::<Vec<_>>(),
            [false, true, false, false]
        );
        assert!(run(SOURCE, data).is_ok());
    }

    #[test]
    fn copycatch_generator_rejects_duplicate_likes_and_unsorted_keys() {
        let config = config(1);
        for (a, b) in [(vec![0, 0], vec![1, 1]), (vec![1, 0], vec![0, 0])] {
            let error =
                generate_data::copycatch_from_edges(2, 2, a, b, vec![10, 10], vec![0], &config, 8)
                    .err()
                    .unwrap();
            assert!(
                error.contains("sorted") || error.contains("duplicate"),
                "{error}"
            );
        }
    }

    #[test]
    fn copycatch_protocol_verifies_sparse_seeded_runs_and_final_mapper() {
        for iterations in [1, 2] {
            let data = generate(&config(iterations));
            let report = run(SOURCE, data.clone()).unwrap();
            assert!(report.binary_commitments >= 4);
            assert!(report.fractional_sumchecks > 2 * iterations);
            assert!(report.sumchecks > 4 * iterations);
            assert_eq!(data, generate(&config(iterations)));
        }
    }

    #[test]
    fn copycatch_protocol_verifies_zero_axes_and_multiple_searches() {
        for (n, p, m, clusters) in [(0, 0, 0, 1), (1, 1, 1, 2)] {
            let mut config = config(1);
            config.clusters = clusters;
            config.pages = 1;
            config.min_users = (1 << n) + 1;
            config.delta = 0;
            let data = serde_json::to_value(
                generate_data::copycatch(n, p, m, &config, 8, &mut StdRng::seed_from_u64(97))
                    .unwrap(),
            )
            .unwrap();
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn copycatch_protocol_rejects_corrupt_mapper_reducer_and_comparison_witnesses() {
        let data = generate(&config(2));
        run(SOURCE, data.clone()).unwrap();
        for key in [
            "Count",
            "Score",
            "Sum",
            "Variance",
            "Remainder",
            "MeanGap",
            "Center",
            "Time",
            "KeyGap",
            "TimeGap",
            "ThresholdGap",
            "RankGap",
            "Cut",
            "FinalGap",
            "c_A",
            "c_B",
        ] {
            let mut changed = data.clone();
            let index = if matches!(key, "Count" | "Score" | "Sum" | "Variance" | "Center") {
                4
            } else {
                0
            };
            increment(&mut changed, key, index);
            assert!(run(SOURCE, changed).is_err(), "accepted changed {key}");
        }
        for key in ["Member", "Selected", "Zero", "TimeMatch"] {
            let mut changed = data.clone();
            flip_binary(&mut changed, key, 4);
            assert!(run(SOURCE, changed).is_err(), "accepted changed {key}");
        }
    }

    #[test]
    fn copycatch_protocol_authenticates_the_seed_edge_and_seed_users_full_row() {
        let data = generate(&config(1));
        let mut changed = data.clone();
        let seed_user = changed["seed_user_0"].as_u64().unwrap();
        changed["seed_user_0"] = json!((seed_user + 1) % 4);
        assert!(run(SOURCE, changed).is_err());

        let mut changed = data;
        let seed_page = changed["seed_page_0"].as_u64().unwrap() as usize;
        increment(&mut changed, "Center", (seed_page + 1) % 4);
        assert!(run(SOURCE, changed).is_err());
    }

    #[test]
    fn copycatch_protocol_rejects_consistent_forged_membership_and_reducer_history() {
        let mut config = config(1);
        config.pages = 1;
        config.rho_num = 1;
        config.rho_den = 1;
        let mut data = complete_graph(vec![10; 16], &config);
        run(SOURCE, data.clone()).unwrap();
        // Omit user 3 from both mappers and rebuild every dependent count,
        // mean witness, threshold gap, rank cutoff, and final cardinality.
        // The resulting local trace is consistent and in range, but claims
        // score zero despite the user's matching Like on the selected Page.
        for frame in 0..2 {
            data["Score"][frame * 4 + 3] = json!(0);
            flip_binary(&mut data, "Member", frame * 4 + 3);
            data["ThresholdGap"][frame * 4 + 3] = json!(u64::MAX);
            for page in 0..4 {
                data["Count"][frame * 4 + page] = json!(3);
                data["Sum"][frame * 4 + page] = json!(30);
                data["MeanGap"][frame * 4 + page] = json!(2);
            }
        }
        let window = data["rank_window"].as_u64().unwrap();
        data["Cut"][0] = json!((3u128 * u128::from(window) * 4 + 3).to_string());
        data["FinalGap"][0] = json!(config.min_users - 1 - 3);
        let error = run(SOURCE, data).unwrap_err();
        assert!(error.contains("fractional"), "{error}");
    }

    #[test]
    fn copycatch_protocol_rejects_wrong_page_id_tie_with_preserved_cardinality() {
        let mut config = config(1);
        config.pages = 1;
        config.delta = 3;
        let mut data = complete_graph(
            vec![
                10, 10, 10, 10, 11, 10, 10, 12, 11, 10, 10, 12, 11, 10, 10, 12,
            ],
            &config,
        );
        run(SOURCE, data.clone()).unwrap();
        // Pages 1 and 2 have identical counts, moments, and timestamps for
        // every user. Swapping them preserves the complete mapper output;
        // only the deterministic Page-ID tie-break can distinguish them.
        flip_binary(&mut data, "Selected", 5);
        flip_binary(&mut data, "Selected", 6);
        let error = run(SOURCE, data).unwrap_err();
        assert!(error.contains("sumcheck"), "{error}");
    }

    #[test]
    fn copycatch_protocol_rejects_a_planted_detectable_cluster() {
        let mut planted = config(1);
        planted.pages = 2;
        planted.plant_users = 2;
        planted.min_users = 2;
        planted.rho_num = 1;
        planted.rho_den = 1;
        let data = generate(&planted);
        assert!(run(SOURCE, data).is_err());
    }

    #[test]
    fn copycatch_protocol_requires_its_terminal_authentication() {
        let source = SOURCE.replace(
            "open C_Member(p_final_member.point) = pi_final_member.value",
            "",
        );
        let error = run(&source, generate(&config(1))).unwrap_err();
        assert!(error.contains("unverified evaluation claims"), "{error}");
    }
}

mod midas_tests {
    use crate::{
        generate_data::{self, MidasConfig},
        protocol,
    };
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::collections::HashMap;

    const SOURCE: &str = include_str!("../midas.protocol");

    fn config(threshold: Option<u64>) -> MidasConfig {
        MidasConfig {
            ticks: 4,
            sketch_rows: 2,
            sketch_bits: 2,
            threshold,
        }
    }
    fn values(data: &Value, name: &str) -> Vec<u64> {
        data[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }
    fn run(data: Value) -> Result<protocol::Report, String> {
        protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(71), |_, _| {})
    }
    fn generate(threshold: Option<u64>) -> Value {
        serde_json::to_value(
            generate_data::midas(2, 3, &config(threshold), 8, &mut StdRng::seed_from_u64(47))
                .unwrap(),
        )
        .unwrap()
    }
    fn burst(threshold: Option<u64>) -> Value {
        serde_json::to_value(
            generate_data::midas_from_edges(
                2,
                vec![1; 8],
                vec![2; 8],
                vec![1, 1, 4, 4, 4, 4, 4, 4],
                &config(threshold),
                8,
                &mut StdRng::seed_from_u64(47),
            )
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn midas_generator_matches_independent_per_arrival_sketch_and_score() {
        let data = generate(None);
        assert_eq!(data, generate(None));
        let a = values(&data, "A");
        let b = values(&data, "B");
        let time = values(&data, "Time");
        let rows = data["sketch_rows"].as_u64().unwrap() as usize;
        let width = 1u64 << data["b"].as_u64().unwrap();
        let (observed_total, observed_tick) =
            (values(&data, "CountTotal"), values(&data, "CountTick"));
        let mut total = vec![0; rows * a.len()];
        let mut current = vec![0; rows * a.len()];
        for row in 0..rows {
            let ca = data[format!("hash_a_{row}")].as_u64().unwrap();
            let cb = data[format!("hash_b_{row}")].as_u64().unwrap();
            let cc = data[format!("hash_c_{row}")].as_u64().unwrap();
            let mut all = HashMap::<u64, u64>::new();
            let mut tick = HashMap::<(u64, u64), u64>::new();
            for e in 0..a.len() {
                let bucket = (((ca as u128 * a[e] as u128 + cb as u128 * b[e] as u128 + cc as u128)
                    % ((1u128 << 61) - 1)) as u64)
                    % width;
                total[row * a.len() + e] = *all.entry(bucket).and_modify(|v| *v += 1).or_insert(1);
                current[row * a.len() + e] = *tick
                    .entry((time[e], bucket))
                    .and_modify(|v| *v += 1)
                    .or_insert(1);
            }
        }
        assert_eq!(observed_total, total);
        assert_eq!(observed_tick, current);
        let mins = values(&data, "MinTotal");
        let mina = values(&data, "MinTick");
        let mut maximum = 0u128;
        for e in 0..a.len() {
            assert_eq!(
                mins[e],
                (0..rows).map(|row| total[row * a.len() + e]).min().unwrap()
            );
            assert_eq!(
                mina[e],
                (0..rows)
                    .map(|row| current[row * a.len() + e])
                    .min()
                    .unwrap()
            );
            if time[e] > 1 {
                let d = (mina[e] as u128 * time[e] as u128).abs_diff(mins[e] as u128);
                maximum = maximum.max((d * d).div_ceil(mins[e] as u128 * (time[e] - 1) as u128));
            }
        }
        assert_eq!(maximum, data["threshold"].as_u64().unwrap() as u128);
    }

    #[test]
    fn midas_protocol_accepts_count_min_stream_and_tick_one() {
        run(generate(None)).unwrap();
        let mut cfg = config(Some(0));
        cfg.sketch_rows = 1;
        let data = generate_data::midas_from_edges(
            2,
            vec![1; 4],
            vec![2; 4],
            vec![1; 4],
            &cfg,
            8,
            &mut StdRng::seed_from_u64(19),
        )
        .unwrap();
        run(serde_json::to_value(data).unwrap()).unwrap();
    }

    #[test]
    fn midas_protocol_accepts_single_event_zero_bit_axes() {
        let cfg = MidasConfig {
            ticks: 1,
            sketch_rows: 1,
            sketch_bits: 1,
            threshold: Some(0),
        };
        let data = generate_data::midas_from_edges(
            0,
            vec![0],
            vec![0],
            vec![1],
            &cfg,
            8,
            &mut StdRng::seed_from_u64(19),
        )
        .unwrap();
        run(serde_json::to_value(data).unwrap()).unwrap();
    }

    #[test]
    fn midas_protocol_checks_every_arrival_not_only_tick_ends() {
        let data = burst(None);
        assert_eq!(values(&data, "CountTick")[..8], [1, 2, 1, 2, 3, 4, 5, 6]);
        assert_eq!(data["threshold"], json!(11));
        run(data).unwrap();
        assert!(run(burst(Some(5))).is_err());
    }

    #[test]
    fn midas_rejects_tampered_hash_counters_minimum_and_time() {
        for name in [
            "HashPrimeQuotient",
            "HashRemainder",
            "Bucket",
            "CountTotal",
            "CountTick",
            "TotalCount",
            "TickCount",
            "TotalIndex",
            "TickIndex",
            "MinTotal",
            "MinTick",
            "Time",
        ] {
            let mut data = generate(None);
            let old = data[name][2].as_u64().unwrap();
            data[name][2] = json!(old + 1);
            assert!(run(data).is_err(), "accepted mutation of {name}");
        }
    }

    #[test]
    fn midas_requires_a_selected_minimum_and_authenticated_shifts() {
        let mut data = generate(None);
        data["SelectorTotal"]["words"][0] = json!(0);
        assert!(run(data).is_err());
        let data = generate(None);
        let source = SOURCE.replace(
            "open C_TotalGroup(p_group_shift_Total.point) = pi_p_group_shift_Total.value",
            "",
        );
        assert!(protocol::run(&source, data, &mut StdRng::seed_from_u64(71), |_, _| {}).is_err());
    }

    #[test]
    fn midas_generator_rejects_bad_shape_and_timestamp_order() {
        let mut rng = StdRng::seed_from_u64(7);
        assert!(
            generate_data::midas_from_edges(
                2,
                vec![1; 4],
                vec![2; 4],
                vec![1, 3, 2, 4],
                &config(None),
                8,
                &mut rng
            )
            .is_err()
        );
        assert!(
            generate_data::midas_from_edges(
                2,
                vec![1; 4],
                vec![2; 4],
                vec![0, 1, 2, 4],
                &config(None),
                8,
                &mut rng
            )
            .is_err()
        );
        assert!(
            generate_data::midas_from_edges(
                2,
                vec![4; 4],
                vec![2; 4],
                vec![1; 4],
                &config(None),
                8,
                &mut rng
            )
            .is_err()
        );
        let mut cfg = config(None);
        cfg.sketch_rows = 3;
        assert!(generate_data::midas(2, 3, &cfg, 8, &mut rng).is_err());
    }
}

mod ricc_tests {
    use crate::{generate_data, protocol};
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
    use serde_json::{Value, json};
    const SOURCE: &str = include_str!("../ricc.protocol");
    fn data(rounds: usize, iterations: usize) -> Value {
        serde_json::to_value(
            generate_data::ricc(
                3,
                4,
                rounds,
                iterations,
                16,
                Some(1),
                Some(1),
                None,
                8,
                &mut StdRng::seed_from_u64(91),
            )
            .unwrap(),
        )
        .unwrap()
    }
    fn run(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(93), |_, _| {})
    }
    fn values(data: &Value, key: &str) -> Vec<u64> {
        data[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect()
    }
    fn bit(data: &Value, key: &str, index: usize) -> bool {
        data[key]["words"][index / 64].as_u64().unwrap() >> (index % 64) & 1 == 1
    }
    fn flip(data: &mut Value, key: &str, index: usize) {
        let word = &mut data[key]["words"][index / 64];
        *word = json!(word.as_u64().unwrap() ^ (1u64 << (index % 64)));
    }
    fn increment(data: &mut Value, key: &str, index: usize) {
        data[key][index] = json!(data[key][index].as_u64().unwrap() + 1);
    }
    #[test]
    fn ricc_generator_matches_signed_paper_classifier_sampling_and_prior_updates() {
        let d = data(2, 4);
        let n = 1usize << d["n"].as_u64().unwrap();
        let rounds = d["rounds"].as_u64().unwrap() as usize;
        let iterations = d["iterations"].as_u64().unwrap() as usize;
        let offset = d["offset"].as_u64().unwrap() as i128;
        let theta = d["theta"].as_u64().unwrap() as i128;
        let wden = 1i128 << d["weight_bits"].as_u64().unwrap();
        let a = values(&d, "A");
        let b = values(&d, "B");
        let prior = values(&d, "Prior");
        let post = values(&d, "Posterior");
        for v in 0..n {
            assert_eq!(
                prior[v] as i128,
                offset + theta * i128::from(bit(&d, "TrainP", v))
                    - theta * i128::from(bit(&d, "TrainN", v))
            );
            assert!(!(bit(&d, "TrainP", v) && bit(&d, "TrainN", v)));
        }
        for classifier in 0..2 * rounds - 1 {
            let x = values(&d, &format!("X_{classifier}"));
            let r = values(&d, &format!("R_{classifier}"));
            let (rho_num, rho_den) = if classifier == 2 * rounds - 2 {
                (1i128, 1i128)
            } else {
                (4, 5)
            };
            let den = rho_den * wden;
            let mut score: Vec<_> = prior[classifier * n..(classifier + 1) * n]
                .iter()
                .map(|&x| x as i128 - offset)
                .collect();
            for time in 0..iterations {
                for v in 0..n {
                    assert_eq!(x[time * n + v] as i128, offset + score[v]);
                }
                let mut next = vec![0i128; n];
                for v in 0..n {
                    let neighbors = a.iter().zip(&b).filter_map(|(&u, &w)| {
                        if u as usize == v {
                            Some(w as usize)
                        } else if w as usize == v {
                            Some(u as usize)
                        } else {
                            None
                        }
                    });
                    let neighbor_sum: i128 = neighbors.map(|u| score[u]).sum();
                    let numerator = rho_num
                        * (wden * (prior[classifier * n + v] as i128 - offset) + neighbor_sum);
                    next[v] = numerator.div_euclid(den);
                    assert_eq!(r[time * n + v] as i128, numerator.rem_euclid(den));
                }
                score = next;
            }
            for v in 0..n {
                assert_eq!(post[classifier * n + v] as i128, offset + score[v]);
            }
        }
        let sample_count = d["sample_count"].as_u64().unwrap() as usize;
        for outer in 0..rounds - 1 {
            let mut rank: Vec<u64> = (0..n as u64).collect();
            rank.shuffle(&mut StdRng::seed_from_u64(
                d[format!("seed_{outer}")].as_u64().unwrap(),
            ));
            let mut classes = [Vec::new(), Vec::new()];
            for v in 0..n {
                let label = post[2 * outer * n + v] as i128 >= offset;
                assert_eq!(bit(&d, "Label", outer * n + v), label);
                classes[usize::from(label)].push((rank[v], v));
            }
            for class in &mut classes {
                class.sort_unstable();
            }
            let selected: std::collections::HashSet<_> = classes
                .iter()
                .flat_map(|class| class[..sample_count].iter().map(|&(_, v)| v))
                .collect();
            for v in 0..n {
                let k = outer * n + v;
                let chosen = selected.contains(&v);
                assert_eq!(bit(&d, "Sample", k), chosen);
                let label = bit(&d, "Label", k);
                let sampled = offset
                    + if chosen {
                        if label { theta } else { -theta }
                    } else {
                        0
                    };
                assert_eq!(prior[(2 * outer + 1) * n + v] as i128, sampled);
                let difference = if bit(&d, "TrainP", v) || bit(&d, "TrainN", v) {
                    0
                } else {
                    post[(2 * outer + 1) * n + v] as i128 - post[2 * outer * n + v] as i128
                };
                assert_eq!(
                    prior[(2 * outer + 2) * n + v] as i128,
                    prior[2 * outer * n + v] as i128 + difference.div_euclid(200)
                );
                assert_eq!(
                    d["LearnR"][k].as_u64().unwrap() as i128,
                    difference.rem_euclid(200)
                );
            }
        }
        let flagged = (0..n)
            .filter(|&v| {
                !bit(&d, "TrainP", v)
                    && !bit(&d, "TrainN", v)
                    && post[(2 * rounds - 2) * n + v] as i128 >= offset
            })
            .count() as u64;
        assert_eq!(d["max_sybil"].as_u64().unwrap(), flagged);
    }
    #[test]
    fn ricc_proves_single_iteration_and_time_batched_multiple_rounds() {
        for (rounds, iterations) in [(1, 1), (1, 2), (2, 2)] {
            run(SOURCE, data(rounds, iterations)).unwrap();
        }
    }
    #[test]
    fn ricc_rejects_changes_to_classifier_learning_and_classification_witnesses() {
        let base = data(2, 2);
        for (key, index) in [
            ("Prior", 0),
            ("Posterior", 0),
            ("X_0", 8),
            ("R_0", 0),
            ("X_1", 8),
            ("R_1", 0),
            ("X_2", 8),
            ("R_2", 0),
            ("LearnR", 0),
            ("LabelGap", 0),
            ("PriorityGap", 0),
            ("FinalLabelGap", 0),
            ("FinalGap", 0),
            ("c_A", 0),
        ] {
            let mut changed = base.clone();
            increment(&mut changed, key, index);
            assert!(
                run(SOURCE, changed).is_err(),
                "accepted altered {key}[{index}]"
            );
        }
        for key in ["TrainP", "TrainN", "Label", "Sample", "FinalLabel"] {
            let mut changed = base.clone();
            flip(&mut changed, key, 0);
            assert!(run(SOURCE, changed).is_err(), "accepted altered {key}");
        }
    }
    #[test]
    fn ricc_authenticates_public_sampler_and_final_unbuffered_classifier() {
        let base = data(2, 2);
        let mut changed = base.clone();
        changed["seed_0"] = json!(base["seed_0"].as_u64().unwrap().wrapping_add(1));
        assert!(run(SOURCE, changed).is_err());
        let mut changed = base.clone();
        let cut = base["CutPos"][0].as_u64().unwrap();
        changed["CutPos"][0] = json!(if cut == 8 { cut - 1 } else { cut + 1 });
        assert!(run(SOURCE, changed).is_err());
        let mut changed = base.clone();
        changed["rho_num_2"] = json!(4);
        changed["rho_den_2"] = json!(5);
        assert!(run(SOURCE, changed).is_err());
        let malformed = SOURCE.replace("sumcheck p_next.value-last_eq(q)*end_value", "sumcheck 0");
        assert!(run(&malformed, base).is_err());
    }
    #[test]
    fn ricc_generator_rejects_noncanonical_dimensions_counts_and_acceptance_policies() {
        for (n, m, rounds, iterations, bits, train, sample, bound) in [
            (1, 0, 1, 1, 16, 1, 1, None),
            (3, 4, 3, 1, 16, 1, 1, None),
            (3, 4, 1, 3, 16, 1, 1, None),
            (3, 4, 1, 1, 51, 1, 1, None),
            (3, 4, 1, 1, 16, 5, 1, None),
            (3, 4, 1, 1, 16, 1, 5, None),
            (3, 4, 1, 1, 16, 1, 1, Some(8)),
        ] {
            assert!(
                generate_data::ricc(
                    n,
                    m,
                    rounds,
                    iterations,
                    bits,
                    Some(train),
                    Some(sample),
                    bound,
                    8,
                    &mut StdRng::seed_from_u64(91)
                )
                .is_err()
            );
        }
        let d = data(1, 2);
        let flagged = d["max_sybil"].as_u64().unwrap();
        if flagged > 0 {
            assert!(
                generate_data::ricc(
                    3,
                    4,
                    1,
                    2,
                    16,
                    Some(1),
                    Some(1),
                    Some(flagged - 1),
                    8,
                    &mut StdRng::seed_from_u64(91)
                )
                .is_err()
            );
        }
    }
}

mod detector_runtime_tests {
    use crate::{protocol, sumcheck};
    use ark_bn254::Fr;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::json;

    #[test]
    fn public_permutation_is_unique_and_authenticated_in_sumcheck() {
        let ranks = protocol::history::permutation(17, 3).unwrap();
        let mut sorted = ranks.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
        let point = vec![Fr::from(2u64), Fr::from(3u64), Fr::from(5u64)];
        let expected: Fr = sumcheck::bookeeping(&point)
            .iter()
            .zip(&ranks)
            .map(|(&weight, &rank)| weight * Fr::from(rank))
            .sum();
        assert_eq!(
            protocol::history::permutation_value(&ranks, &point).unwrap(),
            expected
        );
        let total: u64 = ranks
            .iter()
            .enumerate()
            .map(|(i, &rank)| (i as u64 + 1) * rank)
            .sum();
        let source = r#"
verifier seed = public_uint("seed")
verifier total = public_uint("total")
prover X = input("X",[3],"u64")
commit C_X X
sumcheck total [p_x] lambda v: X(v)*permutation(seed,3,v)
open C_X(p_x.point) = pi_x.value
"#;
        let data = json!({"seed":17,"total":total,"X":[1,2,3,4,5,6,7,8]});
        let report = protocol::run(
            source,
            data.clone(),
            &mut StdRng::seed_from_u64(4),
            |_, _| {},
        )
        .unwrap();
        assert_eq!(report.openings, 1); // Public ranks do not create a witness claim.
        let mut invalid = data;
        invalid["total"] = json!(total + 1);
        assert!(protocol::run(source, invalid, &mut StdRng::seed_from_u64(4), |_, _| {}).is_err());
        assert!(protocol::history::permutation(17, 32).is_err());
    }

    #[test]
    fn staged_inputs_preserve_ordinary_input_ordering_and_need_authentication() {
        let source = r#"
verifier old_challenge $= F
prover X = stage_input("X",[1],"u64")
commit C_X X
verifier q $= F^1
sumcheck 0 [p_x] lambda v: eq(q,v)*X(v)
open C_X(p_x.point) = pi_x.value
"#;
        let data = json!({"X":[0,0]});
        protocol::run(
            source,
            data.clone(),
            &mut StdRng::seed_from_u64(3),
            |_, _| {},
        )
        .unwrap();
        let ordinary = source.replace("stage_input(", "input(");
        assert!(
            protocol::run(
                &ordinary,
                data.clone(),
                &mut StdRng::seed_from_u64(3),
                |_, _| {}
            )
            .unwrap_err()
            .contains("before challenges")
        );
        let missing = source.replace("commit C_X X", "");
        assert!(
            protocol::run(
                &missing,
                data.clone(),
                &mut StdRng::seed_from_u64(3),
                |_, _| {}
            )
            .is_err()
        );
        let mut invalid = data;
        invalid["X"] = json!([1, 0]);
        assert!(protocol::run(source, invalid, &mut StdRng::seed_from_u64(3), |_, _| {}).is_err());
    }
}

mod is4_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{
        fs,
        sync::atomic::{AtomicUsize, Ordering},
    };

    const SOURCE: &str = include_str!("../zkgraph_is4.protocol");

    fn fixture(query: u64) -> Value {
        serde_json::to_value(
            generate_data::is4_witness(
                vec![[11, 0, 101, 1001], [13, 0, 103, 1003]],
                vec![[17, 201, 0, 2001]],
                query,
            )
            .unwrap(),
        )
        .unwrap()
    }

    fn run(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(731), |_, _| {})
    }

    fn field(value: &Value) -> Fr {
        value.as_str().unwrap().parse().unwrap()
    }

    fn rebuild_inverses(data: &mut Value) {
        let rows = 1 << data["n"].as_u64().unwrap();
        let query = Fr::from(data["query_id"].as_u64().unwrap());
        data["W"] = json!(
            (0..rows)
                .map(|i| {
                    let id = data["T"][i].as_u64().unwrap();
                    ((Fr::from(id) - query).inverse().unwrap_or_else(Fr::zero)
                        * Fr::from(u64::MAX - id))
                    .to_string()
                })
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn is4_proves_comment_image_and_text_posts_with_column_major_padding() {
        for query in [11, 13, 17] {
            let data = fixture(query);
            assert_eq!(data["n"], 2);
            assert_eq!(data["W"][3], "0");
            assert_eq!(
                data["T"],
                json!([
                    11,
                    13,
                    17,
                    u64::MAX,
                    0,
                    0,
                    201,
                    0,
                    101,
                    103,
                    0,
                    0,
                    1001,
                    1003,
                    2001,
                    0,
                ])
            );
            let report = run(SOURCE, data).unwrap();
            assert_eq!(
                (report.commitments, report.openings, report.sumchecks),
                (2, 3, 1)
            );
            assert_eq!(report.rounds, 2);
        }
        let text_post = serde_json::to_value(
            generate_data::is4_witness(vec![[11, 0, 101, 1001]], vec![[19, 203, 303, 2003]], 19)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(text_post["message_content"], 303);
        assert_eq!(text_post["is_image"], 0);
        run(SOURCE, text_post).unwrap();
    }

    #[test]
    fn is4_supports_a_single_message_and_zero_sumcheck_rounds() {
        let data = serde_json::to_value(
            generate_data::is4_witness(vec![], vec![[7, 99, 0, 42]], 7).unwrap(),
        )
        .unwrap();
        assert_eq!(data["n"], 0);
        assert_eq!(data["W"].as_array().unwrap().len(), 1);
        let report = run(SOURCE, data).unwrap();
        assert_eq!((report.rounds, report.openings), (0, 3));
    }

    #[test]
    fn is4_authenticates_each_public_result_and_the_content_branch() {
        for key in [
            "image",
            "content",
            "creation_date",
            "query_id",
            "message_content",
            "is_image",
        ] {
            let mut data = fixture(13);
            data[key] = json!(data[key].as_u64().unwrap() + 1);
            if key == "content" {
                data["message_content"] = data["content"].clone();
            }
            assert!(run(SOURCE, data).is_err(), "accepted altered {key}");
        }
        let mut data = fixture(17);
        data["image"] = json!(202);
        data["message_content"] = json!(202);
        assert!(run(SOURCE, data).is_err());
        for flag in [0, 2] {
            let mut data = fixture(17);
            data["is_image"] = json!(flag);
            assert!(run(SOURCE, data).is_err());
        }
    }

    #[test]
    fn is4_inverse_constraints_bind_nonmatches_but_allow_arbitrary_match_inverse() {
        let mut data = fixture(13);
        data["W"][0] = json!("0");
        assert!(run(SOURCE, data).is_err());
        let mut data = fixture(13);
        data["W"][1] = json!("1234567");
        run(SOURCE, data).unwrap();
    }

    #[test]
    fn is4_rejects_missing_and_duplicate_matches_even_with_consistent_inverses() {
        for id in [13, 29] {
            let mut data = fixture(13);
            data["T"][if id == 13 { 0 } else { 1 }] = json!(id);
            rebuild_inverses(&mut data);
            assert!(run(SOURCE, data).is_err());
        }
        assert!(generate_data::is4_witness(vec![[13, 0, 5, 8]], vec![[13, 7, 0, 9]], 13).is_err());
        assert!(generate_data::is4_witness(vec![[11, 0, 5, 8]], vec![], 13).is_err());
        assert!(generate_data::is4_witness(vec![], vec![], 13).is_err());
    }

    #[test]
    fn is4_requires_all_terminal_openings_and_correct_input_dimensions() {
        for line in [
            "open C_T(p_id.point) = pi_id.value",
            "open C_W(p_W.point) = pi_W.value",
            "open C_T(p_row.point) = pi_row.value",
        ] {
            assert!(
                run(&SOURCE.replace(line, ""), fixture(13)).is_err(),
                "accepted missing {line}"
            );
        }
        for key in ["T", "W"] {
            let mut data = fixture(13);
            data[key].as_array_mut().unwrap().pop();
            assert!(run(SOURCE, data).is_err());
        }
        let mut data = fixture(13);
        data["n"] = json!(1);
        assert!(run(SOURCE, data).is_err());
    }

    #[test]
    fn is4_generator_is_deterministic_and_batch_inverses_match_each_row() {
        for n in [0, 1, 4] {
            let generate = || {
                serde_json::to_value(
                    generate_data::is4(n, Some(2), &mut StdRng::seed_from_u64(941)).unwrap(),
                )
                .unwrap()
            };
            let data = generate();
            assert_eq!(data, generate());
            assert_eq!(data["n"], n);
            let rows = 1usize << n;
            for i in 0..rows {
                let difference = Fr::from(data["T"][i].as_u64().unwrap()) - Fr::from(2u64);
                let inverse = field(&data["W"][i]);
                if difference.is_zero() {
                    assert!(inverse.is_zero());
                } else {
                    let id = data["T"][i].as_u64().unwrap();
                    assert_eq!(difference * inverse, Fr::from(u64::MAX - id));
                }
            }
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn is4_rejects_reserved_ids_and_unsupported_dimensions() {
        assert!(generate_data::is4(63, None, &mut StdRng::seed_from_u64(1)).is_err());
        assert!(generate_data::is4(1, Some(u64::MAX), &mut StdRng::seed_from_u64(1)).is_err());
        assert!(generate_data::is4_witness(vec![[1, 0, 3, 4]], vec![], u64::MAX).is_err());
        assert!(
            generate_data::is4_witness(vec![[1, 0, 3, 4], [u64::MAX, 0, 0, 0]], vec![], 1).is_err()
        );
        let mut data = fixture(13);
        data["query_id"] = json!(u64::MAX);
        assert!(run(SOURCE, data).is_err());
        let mut data = fixture(13);
        data["n"] = json!(61);
        assert!(run(SOURCE, data).is_err());
    }

    #[test]
    fn is4_csv_import_preserves_reference_unicode_quotes_and_date_encodings() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_is4_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("comment.csv"),
            "id|creationDate|locationIP|browserUsed|content|length\n11|2011-08-17T14:26:59.961+0000|x|y|\"hé|\"\"x\"\"\"|6\n").unwrap();
        fs::write(directory.join("post.csv"),
            "id|imageFile|creationDate|locationIP|browserUsed|language|content|length\n17|图.png|2012-01-02T00:00:00.000+0000|x|y|en||0\n").unwrap();
        let comment = generate_data::is4_from_file(&directory, 11);
        let post = generate_data::is4_from_file(&directory, 17);
        fs::write(directory.join("post.csv"),
            "id|imageFile|creationDate|locationIP|browserUsed|language|content|length\n17|x|bad-date|x|y|en||0\n").unwrap();
        let malformed = generate_data::is4_from_file(&directory, 17);
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| {
            text.chars()
                .enumerate()
                .map(|(i, ch)| (i as u64 + 1) * ch as u64)
                .sum::<u64>()
        };
        let comment = serde_json::to_value(comment.unwrap()).unwrap();
        assert_eq!(comment["content"], encode("hé|\"x\""));
        assert_eq!(comment["creation_date"], 734272);
        run(SOURCE, comment).unwrap();
        let post = serde_json::to_value(post.unwrap()).unwrap();
        assert_eq!(post["message_content"], encode("图.png"));
        assert_eq!(post["creation_date"], 2012 * 365 + 30 + 2);
        run(SOURCE, post).unwrap();
        assert!(malformed.is_err());
    }
}

mod is5_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_is5.protocol");

    fn fixture(query: u64) -> Value {
        serde_json::to_value(generate_data::is5_witness(
            vec![[11, 101], [13, 103]], vec![[17, 107]],
            vec![[101, 201, 301], [103, 203, 303], [107, 207, 307]], query,
        ).unwrap()).unwrap()
    }

    fn run(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(735), |_, _| {})
    }

    fn rebuild_inverses(data: &mut Value, persons: bool) {
        let (table, witness, bits, query) = if persons {
            ("P", "W_P", "n", "person_id")
        } else {
            ("E", "W_E", "m", "query_id")
        };
        let query = Fr::from(data[query].as_u64().unwrap());
        data[witness] = json!((0..1usize << data[bits].as_u64().unwrap())
            .map(|i| {
                let id = data[table][i].as_u64().unwrap();
                ((Fr::from(id) - query).inverse().unwrap_or_else(Fr::zero)
                    * Fr::from(u64::MAX - id)).to_string()
            }).collect::<Vec<_>>());
    }

    #[test]
    fn is5_proves_comments_and_posts_with_independent_column_major_tables() {
        for query in [11, 13, 17] {
            let data = fixture(query);
            assert_eq!(data["E"], json!([11, 13, 17, u64::MAX, 101, 103, 107, 0]));
            assert_eq!(data["P"], json!([
                101, 103, 107, u64::MAX, 201, 203, 207, 0,
                301, 303, 307, 0, 0, 0, 0, 0,
            ]));
            assert_eq!(data["W_E"][3], "0");
            assert_eq!(data["W_P"][3], "0");
            let report = run(SOURCE, data).unwrap();
            assert_eq!((report.commitments, report.openings, report.sumchecks), (4, 6, 2));
            assert_eq!(report.rounds, 4);
        }
        let data = serde_json::to_value(generate_data::is5_witness(
            vec![[11, 101]], vec![[17, 107]],
            vec![[101, 201, 301], [103, 203, 303], [107, 207, 307]], 17,
        ).unwrap()).unwrap();
        assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(2), Some(1)));
        run(SOURCE, data).unwrap();
    }

    #[test]
    fn is5_supports_one_person_and_message_without_sumcheck_rounds() {
        let data = serde_json::to_value(generate_data::is5_witness(
            vec![], vec![[7, 99]], vec![[99, 0, 42]], 7,
        ).unwrap()).unwrap();
        assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(0), Some(0)));
        let report = run(SOURCE, data).unwrap();
        assert_eq!((report.rounds, report.openings), (0, 6));
    }

    #[test]
    fn is5_binds_query_names_and_creator_to_the_same_message() {
        for key in ["query_id", "person_id", "first_name", "last_name"] {
            let mut data = fixture(13);
            data[key] = json!(data[key].as_u64().unwrap() + 1);
            assert!(run(SOURCE, data).is_err(), "accepted altered {key}");
        }
        let mut data = fixture(13);
        for (key, value) in [("person_id", 107), ("first_name", 207), ("last_name", 307)] {
            data[key] = json!(value);
        }
        rebuild_inverses(&mut data, true);
        assert!(run(SOURCE, data).is_err(), "accepted another valid person's complete row");
    }

    #[test]
    fn is5_binds_nonmatch_and_padding_inverses_but_not_the_match_inverse() {
        for witness in ["W_E", "W_P"] {
            for (row, value) in [(0, "0"), (3, "1")] {
                let mut data = fixture(13);
                data[witness][row] = json!(value);
                assert!(run(SOURCE, data).is_err(), "accepted corrupt {witness}[{row}]");
            }
            let mut data = fixture(13);
            data[witness][1] = json!("1234567");
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn is5_generator_rejects_missing_or_duplicate_message_and_creator() {
        let people = || vec![[101, 201, 301]];
        for (comments, posts) in [
            (vec![], vec![]),
            (vec![[11, 101]], vec![]),
            (vec![[13, 101]], vec![[13, 101]]),
        ] {
            assert!(generate_data::is5_witness(comments, posts, people(), 13).is_err());
        }
        for people in [vec![], vec![[103, 203, 303]], vec![[101, 201, 301], [101, 202, 302]]] {
            assert!(generate_data::is5_witness(vec![[13, 101]], vec![], people, 13).is_err());
        }
    }

    #[test]
    fn is5_rejects_missing_and_duplicate_matches_with_consistent_inverse_witnesses() {
        for persons in [false, true] {
            for duplicate in [false, true] {
                let mut data = fixture(13);
                let (table, row, id) = match (persons, duplicate) {
                    (false, false) => ("E", 1, 29),
                    (false, true) => ("E", 0, 13),
                    (true, false) => ("P", 1, 109),
                    (true, true) => ("P", 0, 103),
                };
                data[table][row] = json!(id);
                rebuild_inverses(&mut data, persons);
                assert!(run(SOURCE, data).is_err(), "accepted {table} duplicate={duplicate}");
            }
        }
    }

    #[test]
    fn is5_requires_all_six_openings_and_correct_sources_and_dimensions() {
        for line in [
            "open C_E(p_E_id.point) = pi_E_id.value",
            "open C_W_E(p_W_E.point) = pi_W_E.value",
            "open C_E(p_E_row.point) = pi_E_row.value",
            "open C_P(p_P_id.point) = pi_P_id.value",
            "open C_W_P(p_W_P.point) = pi_W_P.value",
            "open C_P(p_P_row.point) = pi_P_row.value",
        ] {
            assert!(run(&SOURCE.replace(line, ""), fixture(13)).is_err(), "accepted missing {line}");
        }
        for (old, new) in [
            ("open C_E(p_E_id.point)", "open C_P(p_E_id.point)"),
            ("open C_E(p_E_row.point)", "open C_E(p_E_id.point)"),
            ("open C_W_P(p_W_P.point)", "open C_W_E(p_W_P.point)"),
        ] {
            assert!(run(&SOURCE.replace(old, new), fixture(13)).is_err());
        }
        for key in ["E", "P", "W_E", "W_P"] {
            let mut data = fixture(13);
            data[key].as_array_mut().unwrap().pop();
            assert!(run(SOURCE, data).is_err(), "accepted short {key}");
        }
        let mut data = fixture(13);
        data["m"] = json!(1);
        assert!(run(SOURCE, data).is_err());
    }

    #[test]
    fn is5_generation_is_deterministic_and_scaled_inverses_hold_for_both_tables() {
        for (n, m) in [(0, 0), (1, 3), (3, 1)] {
            let generate = || serde_json::to_value(generate_data::is5(
                n, m, None, &mut StdRng::seed_from_u64(945),
            ).unwrap()).unwrap();
            let data = generate();
            assert_eq!(data, generate());
            assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(n as u64), Some(m as u64)));
            for (table, witness, bits, query) in [
                ("E", "W_E", m, "query_id"), ("P", "W_P", n, "person_id"),
            ] {
                for i in 0..1usize << bits {
                    let id = data[table][i].as_u64().unwrap();
                    let difference = Fr::from(id) - Fr::from(data[query].as_u64().unwrap());
                    let inverse: Fr = data[witness][i].as_str().unwrap().parse().unwrap();
                    if difference.is_zero() { assert!(inverse.is_zero()); }
                    else { assert_eq!(difference * inverse, Fr::from(u64::MAX - id)); }
                }
            }
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn is5_rejects_reserved_ids_and_unsupported_dimensions() {
        for (n, m, query) in [(61, 1, None), (1, 62, None), (1, 1, Some(u64::MAX))] {
            assert!(generate_data::is5(n, m, query, &mut StdRng::seed_from_u64(1)).is_err());
        }
        for (edges, people, query) in [
            (vec![[1, 2]], vec![[2, 3, 4]], u64::MAX),
            (vec![[u64::MAX, 2]], vec![[2, 3, 4]], 1),
            (vec![[1, u64::MAX]], vec![[2, 3, 4]], 1),
            (vec![[1, 2]], vec![[2, 3, 4], [u64::MAX, 5, 6]], 1),
        ] {
            assert!(generate_data::is5_witness(edges, vec![], people, query).is_err());
        }
        for (key, value) in [("n", 61), ("m", 62), ("query_id", u64::MAX), ("person_id", u64::MAX)] {
            let mut data = fixture(13);
            data[key] = json!(value);
            assert!(run(SOURCE, data).is_err(), "accepted invalid {key}");
        }
    }

    #[test]
    fn is5_csv_import_encodes_quoted_unicode_names_and_rejects_bad_ids() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_is5_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("comment_hasCreator_person.csv"), "Comment.id|Person.id\n11|101\n").unwrap();
        fs::write(directory.join("post_hasCreator_person.csv"), "Post.id|Person.id\n17|103\n").unwrap();
        fs::write(directory.join("person_0_0.csv"),
            "id|firstName|lastName|gender\n101|\"hé|\"\"x\"\"\"|图|x\n103|Ada|Lovelace|x\n").unwrap();
        let comment = generate_data::is5_from_file(&directory, 11);
        let post = generate_data::is5_from_file(&directory, 17);
        fs::write(directory.join("post_hasCreator_person.csv"), "Post.id|Person.id\n17|not-an-id\n").unwrap();
        let malformed = generate_data::is5_from_file(&directory, 17);
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| text.chars().enumerate()
            .map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
        let comment = serde_json::to_value(comment.unwrap()).unwrap();
        assert_eq!(comment["person_id"], 101);
        assert_eq!(comment["first_name"], encode("hé|\"x\""));
        assert_eq!(comment["last_name"], encode("图"));
        run(SOURCE, comment).unwrap();
        let post = serde_json::to_value(post.unwrap()).unwrap();
        assert_eq!(post["first_name"], encode("Ada"));
        assert_eq!(post["last_name"], encode("Lovelace"));
        run(SOURCE, post).unwrap();
        assert!(malformed.is_err());
    }
}

mod is1_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_is1.protocol");
    const FIELDS: [&str; 7] = ["first_name", "last_name", "gender", "birthday",
        "creation_date", "location_ip", "browser_used"];

    fn people() -> Vec<[u64; 8]> {
        vec![[11, 101, 201, 1, 301, 401, 501, 601],
            [13, 103, 203, 0, 303, 403, 503, 603],
            [17, 107, 207, 1, 307, 407, 507, 607]]
    }

    fn witness(persons: Vec<[u64; 8]>, locations: Vec<[u64; 2]>, query: u64) -> Value {
        serde_json::to_value(generate_data::is1_witness(persons, locations, query).unwrap()).unwrap()
    }

    fn fixture() -> Value { witness(people(), vec![[11, 701], [13, 703], [17, 707]], 13) }

    fn run(source: &str, data: Value) -> Result<protocol::Report, String> {
        protocol::run(source, data, &mut StdRng::seed_from_u64(731), |_, _| {})
    }

    fn rebuild_inverses(data: &mut Value, table: &str, bits: &str, auxiliary: &str) {
        let query = Fr::from(data["query_id"].as_u64().unwrap());
        data[auxiliary] = json!((0..1usize << data[bits].as_u64().unwrap()).map(|i| {
            let id = data[table][i].as_u64().unwrap();
            ((Fr::from(id) - query).inverse().unwrap_or_else(Fr::zero)
                * Fr::from(u64::MAX - id)).to_string()
        }).collect::<Vec<_>>());
    }

    #[test]
    fn is1_proves_column_major_profiles_and_locations_with_independent_padding() {
        let data = fixture();
        assert_eq!(data["P"], json!([
            11, 13, 17, u64::MAX, 101, 103, 107, 0, 201, 203, 207, 0, 1, 0, 1, 0,
            301, 303, 307, 0, 401, 403, 407, 0, 501, 503, 507, 0, 601, 603, 607, 0,
        ]));
        assert_eq!(data["L"], json!([11, 13, 17, u64::MAX, 701, 703, 707, 0]));
        for (key, value) in FIELDS.into_iter().zip(people()[1][1..].iter()) {
            assert_eq!(data[key], *value);
        }
        assert_eq!(data["city_id"], 703);
        assert_eq!(data["W_P"][3], "0");
        assert_eq!(data["W_L"][3], "0");
        let report = run(SOURCE, data).unwrap();
        assert_eq!((report.commitments, report.openings, report.sumchecks, report.rounds), (4, 6, 2, 4));
        let data = witness(people(), vec![[13, 703], [17, 707]], 13);
        assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(2), Some(1)));
        run(SOURCE, data).unwrap();
    }

    #[test]
    fn is1_supports_single_rows_and_zero_sumcheck_rounds() {
        let data = witness(vec![people()[0]], vec![[11, 701]], 11);
        assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(0), Some(0)));
        let report = run(SOURCE, data).unwrap();
        assert_eq!((report.rounds, report.openings), (0, 6));
    }

    #[test]
    fn is1_binds_every_result_and_both_tables_to_the_query() {
        for key in FIELDS.into_iter().chain(["query_id", "city_id"]) {
            let mut data = fixture();
            data[key] = json!(data[key].as_u64().unwrap() + 1);
            assert!(run(SOURCE, data).is_err(), "accepted altered {key}");
        }
        let mut data = fixture();
        for (key, value) in FIELDS.into_iter().zip(people()[0][1..].iter()) {
            data[key] = json!(*value);
        }
        assert!(run(SOURCE, data).is_err(), "accepted another person's complete profile");
        let mut data = fixture();
        data["city_id"] = json!(701);
        assert!(run(SOURCE, data).is_err(), "accepted another person's city");
    }

    #[test]
    fn is1_enforces_inverse_constraints_at_nonmatches_and_padding() {
        for auxiliary in ["W_P", "W_L"] {
            for (row, value) in [(0, "0"), (3, "1")] {
                let mut data = fixture();
                data[auxiliary][row] = json!(value);
                assert!(run(SOURCE, data).is_err(), "accepted corrupt {auxiliary}[{row}]");
            }
            let mut data = fixture();
            data[auxiliary][1] = json!("1234567");
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn is1_rejects_missing_or_duplicate_matches_in_both_tables() {
        for table in ["P", "L"] {
            let (bits, auxiliary) = if table == "P" { ("n", "W_P") } else { ("m", "W_L") };
            for duplicate in [false, true] {
                let mut data = fixture();
                data[table][if duplicate { 0 } else { 1 }] = json!(if duplicate { 13 } else { 29 });
                rebuild_inverses(&mut data, table, bits, auxiliary);
                assert!(run(SOURCE, data).is_err(), "accepted {table} duplicate={duplicate}");
            }
        }
        for persons in [vec![], vec![people()[0]], vec![people()[1], people()[1]]] {
            assert!(generate_data::is1_witness(persons, vec![[13, 703]], 13).is_err());
        }
        for locations in [vec![], vec![[11, 701]], vec![[13, 703], [13, 707]]] {
            assert!(generate_data::is1_witness(people(), locations, 13).is_err());
        }
    }

    #[test]
    fn is1_requires_all_six_openings_and_correct_sources_and_dimensions() {
        for line in [
            "open C_P(p_P_id.point) = pi_P_id.value",
            "open C_W_P(p_W_P.point) = pi_W_P.value",
            "open C_P(p_P_row.point) = pi_P_row.value",
            "open C_L(p_L_id.point) = pi_L_id.value",
            "open C_W_L(p_W_L.point) = pi_W_L.value",
            "open C_L(p_L_row.point) = pi_L_row.value",
        ] {
            assert!(run(&SOURCE.replace(line, ""), fixture()).is_err(), "accepted missing {line}");
        }
        for (old, new) in [
            ("open C_P(p_P_id.point)", "open C_L(p_P_id.point)"),
            ("open C_P(p_P_row.point)", "open C_P(p_P_id.point)"),
            ("open C_W_P(p_W_P.point)", "open C_W_L(p_W_P.point)"),
        ] {
            assert!(run(&SOURCE.replace(old, new), fixture()).is_err());
        }
        for key in ["P", "L", "W_P", "W_L"] {
            let mut data = fixture();
            data[key].as_array_mut().unwrap().pop();
            assert!(run(SOURCE, data).is_err(), "accepted short {key}");
        }
        let mut data = fixture();
        data["m"] = json!(1);
        assert!(run(SOURCE, data).is_err());
    }

    #[test]
    fn is1_synthetic_generation_is_deterministic_and_inverse_identities_hold() {
        for n in [0, 1, 3] {
            let generate = || serde_json::to_value(generate_data::is1(
                n, None, &mut StdRng::seed_from_u64(941),
            ).unwrap()).unwrap();
            let data = generate();
            assert_eq!(data, generate());
            assert_eq!(data["n"], n);
            for (table, auxiliary, bits) in [("P", "W_P", "n"), ("L", "W_L", "m")] {
                for i in 0..1usize << data[bits].as_u64().unwrap() {
                    let id = data[table][i].as_u64().unwrap();
                    let difference = Fr::from(id) - Fr::from(data["query_id"].as_u64().unwrap());
                    let inverse: Fr = data[auxiliary][i].as_str().unwrap().parse().unwrap();
                    if difference.is_zero() { assert!(inverse.is_zero()); }
                    else { assert_eq!(difference * inverse, Fr::from(u64::MAX - id)); }
                }
            }
            run(SOURCE, data).unwrap();
        }
    }

    #[test]
    fn is1_rejects_reserved_ids_and_unsupported_dimensions() {
        for (n, query) in [(60, None), (1, Some(u64::MAX))] {
            assert!(generate_data::is1(n, query, &mut StdRng::seed_from_u64(1)).is_err());
        }
        let mut invalid_person = people()[0];
        invalid_person[0] = u64::MAX;
        for (persons, locations, query) in [
            (people(), vec![[13, 703]], u64::MAX),
            (vec![people()[1], invalid_person], vec![[13, 703]], 13),
            (people(), vec![[13, 703], [u64::MAX, 707]], 13),
        ] {
            assert!(generate_data::is1_witness(persons, locations, query).is_err());
        }
        for (key, value) in [("n", 60), ("m", 62), ("query_id", u64::MAX)] {
            let mut data = fixture();
            data[key] = json!(value);
            assert!(run(SOURCE, data).is_err(), "accepted invalid {key}");
        }
    }

    #[test]
    fn is1_csv_import_encodes_profiles_and_rejects_malformed_fields() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_is1_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        let header = "id|firstName|lastName|gender|birthday|creationDate|locationIP|browserUsed\n";
        let profile = "13|\"hé|\"\"x\"\"\"|图|male|1990-02-03|2010-04-05T06:07:08.000+0000|1.2.3.4|Firefox\n";
        fs::write(directory.join("person_0_0.csv"), format!("{header}{profile}")).unwrap();
        fs::write(directory.join("person_isLocatedIn_place_0_0.csv"), "Person.id|Place.id\n13|703\n").unwrap();
        let result = generate_data::is1_from_file(&directory, 13);
        let mut errors = Vec::new();
        for bad_profile in [profile.replace("1.2.3.4", "999.2.3.4"), profile.replace("1990-02-03", "not-a-date"), profile.replace("13|", "bad-id|")] {
            fs::write(directory.join("person_0_0.csv"), format!("{header}{bad_profile}")).unwrap();
            errors.push(generate_data::is1_from_file(&directory, 13));
        }
        fs::write(directory.join("person_0_0.csv"), format!("{header}{profile}")).unwrap();
        fs::write(directory.join("person_isLocatedIn_place_0_0.csv"), "Person.id|Place.id\n13|bad-city\n").unwrap();
        errors.push(generate_data::is1_from_file(&directory, 13));
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| text.chars().enumerate()
            .map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
        let data = serde_json::to_value(result.unwrap()).unwrap();
        for (key, value) in [("first_name", encode("hé|\"x\"")), ("last_name", encode("图")),
            ("gender", 1), ("birthday", 1990 * 365 + 2 * 30 + 3),
            ("creation_date", 2010 * 365 + 4 * 30 + 5), ("location_ip", 0x01020304),
            ("browser_used", encode("Firefox")), ("city_id", 703)] {
            assert_eq!(data[key], value, "incorrect {key}");
        }
        run(SOURCE, data).unwrap();
        assert!(errors.iter().all(Result::is_err));
    }
}

mod zk_tests {
    use crate::{generate_data, hyrax::{Key, Hyrax, general::GeneralKey, binary::{BinaryKey, BinaryPolynomial}}, protocol, zk::{self, Linear, Secret, Session}};
    use ark_bn254::Fr;
    use ark_ec::{AffineRepr, CurveGroup};
    use ark_ff::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::json;

    fn f(value: u64) -> Fr { Fr::from(value) }
    fn session(seed: u8) -> Session { Session::new([seed; 32], [91; 32]) }

    #[test]
    fn hidden_scalar_aliases_and_assertions_stay_committed_and_coefficients_fail_closed() {
        let source = include_str!("../legacy/mul.protocol");
        let input = serde_json::to_value(generate_data::mul(2, &mut StdRng::seed_from_u64(9)).unwrap()).unwrap();
        let run = |source: &str| protocol::run(source, input.clone(), &mut StdRng::seed_from_u64(5), |_,_| {});
        let alias = source.replace("open C_C(q) = c_q",
            "open C_C(q) = c_q\nverifier square = c_q * c_q\nverifier assert(square == c_q * c_q)");
        assert!(run(&alias).unwrap().zk_product_proofs >= 3);
        assert!(run(&format!("{source}\nverifier assert(c_q != c_q)\n")).is_err());
        let coefficient = source.replace("eq(q, i) * A(i)", "eq(q, i) * c_q * A(i)");
        assert!(run(&coefficient).unwrap_err().contains("hidden lambda coefficients"));
    }

    #[test]
    fn transparent_generators_share_h_without_value_base_collisions() {
        let smallest = Key::new(0, 1);
        for (variables, rows) in [(1, 1), (4, 1), (4, 4), (4, 16)] {
            let key = Key::new(variables, rows);
            assert_eq!(key.key.h, smallest.key.h);
            assert_eq!(key.key.com_key[0], smallest.key.com_key[0]);
            assert!(!key.key.com_key.contains(&key.key.h));
        }
    }

    #[test]
    fn batch_verifier_rejects_tampering_with_every_message_and_statement() {
        let mut prover = session(7);
        let block = prover.block(&[f(2), f(3), f(5)]);
        let output = prover.dot(&block, &[f(1), f(4), f(2)]);
        let target = prover.commit(f(24));
        prover.equal_linear(&output, &Linear::from(target.clone())).unwrap();
        prover.equal(&target, &Secret::public(f(24))).unwrap();
        let (stats, statement, challenges, proof) = prover.finish_proof().unwrap();
        assert_eq!(stats.round_commitments, 1);
        assert_eq!(stats.scalar_commitments, 1);
        assert_eq!(stats.linear_relations, 2);
        assert!(zk::verify_batch(&statement, &challenges, &proof));
        let g = zk::scalar_commitment(f(1), Fr::zero());
        for modification in 0..12 {
            let mut bad = proof.clone();
            match modification {
                0 => bad.masks[0] += g,
                1 => bad.output_mask += g,
                2 => bad.responses[0][0] += f(1),
                3 => bad.blinding_responses[0] += f(1),
                4 => bad.output_blinding_response += f(1),
                5 => bad.equality_mask += g,
                6 => bad.equality_blinding_response += f(1),
                7 => { bad.masks.pop(); },
                8 => { bad.responses[0].pop(); },
                9 => { bad.blinding_responses.pop(); },
                10 => { bad.responses.pop(); },
                _ => bad.responses[0].push(f(1)),
            }
            assert!(!zk::verify_batch(&statement, &challenges, &bad), "proof field {modification}");
        }
        for modification in 0..7 {
            let mut bad = statement.clone();
            match modification {
                0 => bad.blocks[0].commitment += g,
                1 => bad.blocks[0].width += 1,
                2 => bad.rows[0].terms[0].weights[0] += f(1),
                3 => bad.rows[0].output += g,
                4 => bad.rows[0].terms[0].block = 1,
                5 => bad.equalities[0].0 += g,
                _ => bad.equalities[0].1 += g,
            }
            assert!(!zk::verify_batch(&bad, &challenges, &proof), "statement field {modification}");
        }
        for modification in 0..5 {
            let mut bad = challenges.clone();
            match modification {
                0 => bad.rows[0] += f(1),
                1 => bad.equalities[0] += f(1),
                2 => bad.schnorr += f(1),
                3 => bad.schnorr = Fr::zero(),
                _ => { bad.rows.pop(); },
            }
            assert!(!zk::verify_batch(&statement, &bad, &proof), "challenge field {modification}");
        }
    }

    fn two_round_sumcheck(first: [u64; 2], second: [u64; 2]) -> Session {
        let mut prover = session(81);
        let first = prover.block(&first.map(f));
        let initial_sum = prover.dot(&first, &[f(1), f(1)]);
        prover.equal_linear(&initial_sum, &Linear::from(Secret::public(f(1)))).unwrap();
        // The caller chooses r1 only after committing to the first message.
        let first_evaluation = prover.dot(&first, &[-f(2), f(3)]);
        let second = prover.block(&second.map(f));
        let second_sum = prover.dot(&second, &[f(1), f(1)]);
        prover.equal_linear(&second_sum, &first_evaluation).unwrap();
        // Likewise, r2=4 is used only after the second message is fixed.
        let final_evaluation = prover.dot(&second, &[-f(3), f(4)]);
        prover.equal_linear(&final_evaluation, &Linear::from(Secret::public(f(12)))).unwrap();
        prover
    }

    #[test]
    fn adjacent_rounds_share_a_sparse_matrix_row_without_scalar_commitments() {
        let (stats, statement, challenges, proof) = two_round_sumcheck([0, 1], [0, 3]).finish_proof().unwrap();
        assert_eq!(stats.round_commitments, 2);
        assert_eq!(stats.scalar_commitments, 0);
        assert_eq!(stats.linear_relations, 3);
        assert_eq!(statement.rows.len(), 3);
        assert_eq!(statement.rows.iter().map(|row| row.terms.len()).collect::<Vec<_>>(), [1, 2, 1]);
        assert!(statement.equalities.is_empty());
        assert!(zk::verify_batch(&statement, &challenges, &proof));
        for (first, second) in [([1, 1], [0, 3]), ([0, 2], [0, 3]),
            ([0, 1], [1, 3]), ([0, 1], [0, 4])] {
            assert!(two_round_sumcheck(first, second).finish().is_err());
        }
        let g = zk::scalar_commitment(f(1), Fr::zero());
        for modification in 0..9 {
            let mut bad = statement.clone();
            match modification {
                0 | 1 => bad.blocks[modification].commitment += g,
                2 | 3 => bad.rows[1].terms[modification-2].weights[1] += f(1),
                4 | 5 => bad.rows[1].terms[modification-4].block = bad.blocks.len(),
                6 | 7 => { bad.rows[1].terms[modification-6].weights.pop(); },
                _ => bad.rows[1].output += g,
            }
            assert!(!zk::verify_batch(&bad, &challenges, &proof), "sparse row modification {modification}");
        }
    }

    #[test]
    fn linear_evaluations_do_not_send_messages_or_advance_commitment_randomness() {
        let (mut prover, mut control) = (session(82), session(82));
        let first = prover.block(&[f(0), f(1)]);
        assert_eq!(first.commitment, control.block(&[f(0), f(1)]).commitment);
        let sum = prover.dot(&first, &[f(1), f(1)]);
        let evaluation = prover.dot(&first, &[-f(2), f(3)]);
        assert_eq!(sum.value, f(1));
        assert_eq!(evaluation.value, f(3));
        prover.equal_linear(&sum, &Linear::from(Secret::public(f(1)))).unwrap();
        let second = prover.block(&[f(0), f(3)]);
        assert_eq!(second.commitment, control.block(&[f(0), f(3)]).commitment);
        let next_sum = prover.dot(&second, &[f(1), f(1)]);
        prover.equal_linear(&next_sum, &evaluation).unwrap();
        let stats = prover.finish().unwrap();
        assert_eq!(stats.round_commitments, 2);
        assert_eq!(stats.scalar_commitments, 0);
    }

    #[test]
    fn fresh_masks_hide_equal_values_and_false_equalities_fail_group_checks() {
        let mut first = session(1);
        let mut second = session(2);
        assert_ne!(first.commit(f(13)).commitment, second.commit(f(13)).commitment);
        let b1 = first.block(&[f(3), f(4)]);
        let b2 = second.block(&[f(3), f(4)]);
        assert_ne!(b1.commitment, b2.commitment);
        let (_, _, _, p1) = first.finish_proof().unwrap();
        let (_, _, _, p2) = second.finish_proof().unwrap();
        assert_ne!(p1.responses, p2.responses);
        let mut bad = session(3);
        let value = bad.commit(f(2));
        bad.equal(&value, &Secret::public(f(3))).unwrap();
        assert!(bad.finish().is_err());
        let mut bad = session(4);
        let mut value = bad.commit(f(2));
        value.commitment += zk::scalar_commitment(f(1), Fr::zero());
        bad.equal(&value, &Secret::public(f(2))).unwrap();
        assert!(bad.finish().is_err());
    }

    #[test]
    fn product_sigma_proof_checks_all_responses_and_all_three_commitments() {
        let (a, b, ra, rb, rc, d, rd, re, challenge) = (f(3), f(7), f(11), f(13), f(17), f(19), f(23), f(29), f(31));
        let (ca, cb, cc) = (zk::scalar_commitment(a, ra), zk::scalar_commitment(b, rb), zk::scalar_commitment(a*b, rc));
        let h = Key::new(0, 1).key.h.into_group();
        let proof = zk::MultiplicationProof { d: zk::scalar_commitment(d, rd), e: cb*d+h*re,
            z: d+challenge*a, z_r: rd+challenge*ra, z_e: re+challenge*(rc-a*rb) };
        assert!(zk::verify_mul(ca, cb, cc, challenge, &proof));
        let g = zk::scalar_commitment(f(1), Fr::zero());
        for modification in 0..5 {
            let mut bad = proof.clone();
            match modification { 0 => bad.d += g, 1 => bad.e += g, 2 => bad.z += f(1),
                3 => bad.z_r += f(1), _ => bad.z_e += f(1) }
            assert!(!zk::verify_mul(ca, cb, cc, challenge, &bad));
        }
        for (a, b, c, challenge) in [(ca+g, cb, cc, challenge), (ca, cb+g, cc, challenge),
            (ca, cb, cc+g, challenge), (ca, cb, cc, Fr::zero()), (ca, cb, cc, challenge+f(1))] {
            assert!(!zk::verify_mul(a, b, c, challenge, &proof));
        }
        let mut prover = session(5);
        let (left, right) = (prover.commit(a), prover.commit(b));
        let product = prover.mul(&left, &right).unwrap();
        prover.equal(&product, &Secret::public(a*b)).unwrap();
        assert_eq!(prover.finish().unwrap().multiplication_proofs, 1);
    }

    #[test]
    fn ordinary_and_fractional_protocols_verify_in_both_modes_and_reject_bad_witnesses() {
        let fractional = "prover X = input(\"X\", [1], \"field\")\nprover Y = input(\"Y\", [1], \"field\")\ncommit C_X X\ncommit C_Y Y\nfractional_sumcheck [p_X,p_Y] [1,1] [lambda i: X(i),lambda i: -Y(i)] [lambda i: 1,lambda i: 1]\nopen C_X(p_X.point) = pi_X.value\nopen C_Y(p_Y.point) = pi_Y.value";
        for (source, mut input, output) in [
            (include_str!("../legacy/mul.protocol"), serde_json::to_value(generate_data::mul(2, &mut StdRng::seed_from_u64(9)).unwrap()).unwrap(), "C"),
            (include_str!("../matmul.protocol"), serde_json::to_value(generate_data::matmul(1, 2, 1, &mut StdRng::seed_from_u64(9)).unwrap()).unwrap(), "C"),
            (fractional, json!({"X":[2,3],"Y":[1,4]}), "Y"),
        ] {
            let default = protocol::run(source, input.clone(), &mut StdRng::seed_from_u64(10), |_,_| {}).unwrap();
            assert!(default.zero_knowledge && default.zk_proof_bytes > 0);
            if default.fractional_sumchecks > 0 { assert!(default.zk_product_proofs > 0); }
            else { assert!(default.zk_round_commitments > 0); }
            for mode in [true, false] {
                let report = protocol::run_with_mode(source, input.clone(), &mut StdRng::seed_from_u64(10), |_,_| {}, mode).unwrap();
                assert_eq!(report.zero_knowledge, mode);
                assert_eq!(report.zk_proof_bytes > 0, mode);
            }
            input[output][0] = json!(input[output][0].as_u64().unwrap()+1);
            for mode in [true, false] {
                assert!(protocol::run_with_mode(source, input.clone(), &mut StdRng::seed_from_u64(10), |_,_| {}, mode).is_err());
            }
        }
    }

    #[test]
    fn general_hyrax_openings_hide_evaluations_and_reject_changed_wire_messages() {
        let key = GeneralKey::new(2, 2);
        let mut rng = StdRng::seed_from_u64(705);
        let values = [f(1), f(2), f(3), f(4)];
        let point = [f(2), f(3)];
        let committed = key.commit(&values, &mut rng);
        let first = key.open(&values, &committed, &point, &mut rng);
        let second = key.open(&values, &committed, &point, &mut rng);
        assert_eq!(first.proof[0].com_eval, zk::scalar_commitment(f(8), first.evaluation_blinding).into_affine());
        assert_ne!(first.proof[0].com_eval, second.proof[0].com_eval);
        assert!(key.0.verify_hidden(&committed.0, &point, &first.proof));
        assert!(key.0.verify_hidden(&committed.0, &point, &second.proof));
        let g = zk::scalar_commitment(f(1), Fr::zero());
        for modification in 0..6 {
            let mut bad = first.proof.clone();
            match modification {
                0 => bad[0].com_eval = (bad[0].com_eval.into_group()+g).into_affine(),
                1 => bad[0].z[0] += f(1),
                2 => bad[0].com_d = (bad[0].com_d.into_group()+g).into_affine(),
                3 => bad[0].com_b = (bad[0].com_b.into_group()+g).into_affine(),
                4 => bad[0].z_d += f(1),
                _ => bad[0].z_b += f(1),
            }
            assert!(!key.0.verify_hidden(&committed.0, &point, &bad));
        }
        assert!(!key.0.verify_hidden(&committed.0, &[f(3), f(3)], &first.proof));
        assert!(!key.0.verify_hidden(&committed.0, &point, &Vec::new()));
    }

    #[test]
    fn binary_hyrax_uses_the_same_hidden_evaluation_commitments() {
        let key = BinaryKey::with_rows(2, 2);
        let values = BinaryPolynomial::from_packed_with_rows(4, &[0b1101], 2);
        let mut rng = StdRng::seed_from_u64(706);
        let committed = key.commit(&values, &mut rng);
        let point = [f(2), f(3)];
        let opening = key.open(&values, &committed, &point, &mut rng);
        assert_eq!(opening.proof[0].com_eval, zk::scalar_commitment(f(4), opening.evaluation_blinding).into_affine());
        assert!(key.0.verify_hidden(&committed.0, &point, &opening.proof));
        let mut bad = opening.proof.clone();
        bad[0].com_eval = (bad[0].com_eval.into_group()+key.0.key.com_key[0]).into_affine();
        assert!(!key.0.verify_hidden(&committed.0, &point, &bad));
        assert!(!key.0.verify_hidden(&committed.0, &[], &opening.proof));
    }

    #[test]
    fn graph_protocols_default_to_hidden_rounds_and_reject_modified_auxiliaries() {
        for (source, mut input, bad_vector) in [
            (include_str!("../no_kcore.protocol"), serde_json::to_value(generate_data::kcore(3, 4, &mut StdRng::seed_from_u64(77)).unwrap()).unwrap(), "c_D"),
            (include_str!("../aat.protocol"), serde_json::to_value(generate_data::aat(3, 2, 2, &mut StdRng::seed_from_u64(78), None).unwrap()).unwrap(), "H"),
        ] {
            let report = protocol::run(source, input.clone(), &mut StdRng::seed_from_u64(79), |_,_| {}).unwrap();
            assert!(report.zero_knowledge && report.zk_product_proofs > 0 && report.zk_proof_bytes > 0);
            input[bad_vector][0] = json!(input[bad_vector][0].as_u64().unwrap()+1);
            assert!(protocol::run(source, input, &mut StdRng::seed_from_u64(79), |_,_| {}).is_err());
        }
    }

    #[test]
    fn parallel_batch_checks_match_single_worker_and_reject_one_changed_block() {
        let mut prover = session(61);
        for index in 0..100 {
            let block = prover.block(&[f(index), f(2), f(3)]);
            let value = prover.dot(&block, &[f(1), f(2), f(3)]);
            prover.equal_linear(&value, &Linear::from(Secret::public(f(index+13)))).unwrap();
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let (stats, statement, challenges, proof) = pool.install(|| prover.finish_proof()).unwrap();
        assert_eq!(stats.round_commitments, 100);
        let mut bad = proof.clone();
        bad.responses[73][1] += f(1);
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            assert!(pool.install(|| zk::verify_batch(&statement, &challenges, &proof)));
            assert!(!pool.install(|| zk::verify_batch(&statement, &challenges, &bad)));
        }
    }
}


mod is3_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::{Field, PrimeField};
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_is3.protocol");
    const OUTPUT_FIELDS: [&str; 4] = [
        "friend_id", "first_name", "last_name", "friendship_date",
    ];

    fn witness(people: Vec<[u64; 3]>, edges: Vec<[u64; 3]>, query: u64) -> Value {
        serde_json::to_value(generate_data::is3_witness(people, edges, query).unwrap()).unwrap()
    }

    fn fixture() -> Value {
        witness(
            vec![[7, 70, 700], [11, 110, 1100], [13, 130, 1300], [17, 170, 1700]],
            vec![
                [7, 13, 30], [11, 7, 30], [7, 17, 10], [7, 7, 20],
                [7, 13, 30], [11, 13, 99], [17, 13, 88],
            ],
            7,
        )
    }

    fn run(data: Value) -> Result<protocol::Report, String> {
        protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(733), |_, _| {})
    }

    fn column_rows(data: &Value, table: &str, dimension: &str) -> Vec<[u64; 4]> {
        let size = 1usize << data[dimension].as_u64().unwrap();
        (0..size).map(|row| std::array::from_fn(|column| {
            data[table][column * size + row].as_u64().unwrap()
        })).collect()
    }

    fn results(data: &Value) -> Vec<[u64; 4]> {
        column_rows(data, "R", "r")[..data["result_count"].as_u64().unwrap() as usize].to_vec()
    }

    fn key(row: [u64; 4]) -> u128 {
        (u128::from(u64::MAX - row[3]) << 64) | u128::from(row[0])
    }

    fn field_key(value: u128) -> Fr {
        Fr::from_le_bytes_mod_order(&value.to_le_bytes())
    }

    fn binary_values(data: &Value, name: &str, dimension: &str) -> Vec<u64> {
        (0..1usize << data[dimension].as_u64().unwrap()).map(|index| {
            (data[name]["words"][index / 64].as_u64().unwrap() >> (index % 64)) & 1
        }).collect()
    }

    fn binary_input(values: &[u64]) -> Value {
        let mut words = vec![0u64; values.len().div_ceil(64)];
        for (index, &value) in values.iter().enumerate() {
            words[index / 64] |= value << (index % 64);
        }
        json!({"words": words})
    }

    fn set_bit(data: &mut Value, name: &str, index: usize, value: u64) {
        let word = data[name]["words"][index / 64].as_u64().unwrap();
        data[name]["words"][index / 64] = json!((word & !(1 << (index % 64))) | (value << (index % 64)));
    }

    // Keep every output-dependent auxiliary consistent with an attack. This
    // makes rejection exercise the committed input relation rather than stale
    // public fields, stale lookup counts, or a stale ordering witness.
    fn replace_results(data: &mut Value, rows: Vec<[u64; 4]>) {
        let count = rows.len();
        let size = 1usize << data["r"].as_u64().unwrap();
        assert!(count <= size);
        let mut padded = rows;
        padded.resize(size, [u64::MAX, 0, 0, 0]);
        data["R"] = json!((0..4).flat_map(|column| {
            padded.iter().map(move |row| row[column])
        }).collect::<Vec<_>>());
        data["Active"] = binary_input(&(0..size).map(|i| u64::from(i < count)).collect::<Vec<_>>());
        data["result_count"] = json!(count);
        let people = column_rows(data, "P", "n");
        let mut histogram = vec![0u64; people.len()];
        for row in &padded[..count] {
            if let Some(index) = people.iter().position(|person| person[..3] == row[..3]) {
                histogram[index] += 1;
            }
        }
        data["H"] = json!(histogram);
        data["Gap"] = json!((0..size).map(|index| {
            let next = padded.get(index + 1).map(|row| key(*row)).unwrap_or(u128::MAX);
            (field_key(next) - field_key(key(padded[index]))).to_string()
        }).collect::<Vec<_>>());
        let object = data.as_object_mut().unwrap();
        object.retain(|name, _| !OUTPUT_FIELDS.iter().any(|field| name.starts_with(&format!("{field}_"))));
        for (index, row) in padded[..count].iter().enumerate() {
            for (column, field) in OUTPUT_FIELDS.iter().enumerate() {
                object.insert(format!("{field}_{index}"), json!(row[column]));
            }
        }
    }

    fn rebuild_incidence(data: &mut Value) {
        let query = Fr::from(data["query_id"].as_u64().unwrap());
        let edges = column_rows(data, "E", "m");
        let differences: Vec<Fr> = edges.iter().map(|row| {
            (Fr::from(row[0]) - query) * (Fr::from(row[1]) - query)
        }).collect();
        data["S"] = binary_input(&differences.iter().map(|d| u64::from(d.is_zero())).collect::<Vec<_>>());
        data["W"] = json!(differences.iter().map(|d| {
            d.inverse().unwrap_or_else(Fr::zero).to_string()
        }).collect::<Vec<_>>());
    }

    #[test]
    fn is3_proves_complete_undirected_multiset_with_self_loops_and_tie_breaks() {
        let data = fixture();
        assert_eq!(results(&data), vec![
            [11, 110, 1100, 30], [13, 130, 1300, 30], [13, 130, 1300, 30],
            [7, 70, 700, 20], [17, 170, 1700, 10],
        ]);
        assert_eq!(binary_values(&data, "S", "m"), vec![1, 1, 1, 1, 1, 0, 0, 0]);
        assert_eq!(data["H"], json!([1, 1, 2, 1]));
        assert_eq!(column_rows(&data, "E", "m")[7], [u64::MAX, u64::MAX, 0, 0]);
        assert_eq!(&column_rows(&data, "R", "r")[5..], &[[u64::MAX, 0, 0, 0]; 3]);
        let report = run(data.clone()).unwrap();
        assert!(report.zero_knowledge && report.zk_proof_bytes > 0);
        let plain = protocol::run_with_mode(
            SOURCE, data, &mut StdRng::seed_from_u64(733), |_, _| {}, false,
        ).unwrap();
        assert!(!plain.zero_knowledge && plain.zk_proof_bytes == 0);
        assert_eq!((report.sumchecks, report.fractional_sumchecks),
            (plain.sumchecks, plain.fractional_sumchecks));
    }

    #[test]
    fn is3_handles_empty_single_and_extreme_u64_ordering_keys() {
        for data in [
            witness(vec![], vec![], 7),
            witness(vec![[11, 0, u64::MAX]], vec![[11, 7, 0]], 7),
            witness(vec![[11, 110, 1100]], vec![[11, 13, 99]], 7),
            witness(
                vec![[0, u64::MAX, 0], [u64::MAX - 1, 0, u64::MAX]],
                vec![[7, u64::MAX - 1, u64::MAX], [0, 7, 0]], 7,
            ),
        ] {
            run(data).unwrap();
        }
    }

    #[test]
    fn is3_binds_every_public_output_field_count_and_query() {
        for field in OUTPUT_FIELDS {
            let mut data = fixture();
            let name = format!("{field}_0");
            data[&name] = json!(data[&name].as_u64().unwrap() + 1);
            assert!(run(data).is_err(), "accepted altered public {name}");
        }
        let mut data = fixture();
        data["result_count"] = json!(4);
        assert!(run(data).is_err(), "accepted a shortened public result count");
        let mut data = fixture();
        data["query_id"] = json!(11);
        rebuild_incidence(&mut data);
        assert!(run(data).is_err(), "accepted old results for a different query with valid incidence witnesses");
    }

    #[test]
    fn is3_rejects_omitted_duplicated_and_extra_rows_with_refreshed_auxiliaries() {
        let base = fixture();
        let original = results(&base);
        let mut omitted = original.clone();
        omitted.remove(1);
        let mut duplicated = original.clone();
        duplicated[4] = original[1];
        duplicated.sort_by_key(|row| key(*row));
        let mut extra = original.clone();
        extra.push([11, 110, 1100, 99]);
        extra.sort_by_key(|row| key(*row));
        for (attack, rows) in [("omitted", omitted), ("duplicated", duplicated), ("extra", extra)] {
            let mut data = base.clone();
            replace_results(&mut data, rows);
            assert!(run(data).is_err(), "accepted {attack} row with consistent output witnesses");
        }
    }

    #[test]
    fn is3_rejects_false_names_and_dates_even_when_public_output_matches() {
        for column in [1, 2, 3] {
            let mut data = fixture();
            let mut rows = results(&data);
            rows[0][column] += 1;
            replace_results(&mut data, rows);
            assert!(run(data).is_err(), "accepted altered result column {column}");
        }
    }

    #[test]
    fn is3_rejects_unsorted_dates_and_ties_with_modular_negative_gap_witnesses() {
        for (left, right) in [(3, 4), (0, 1)] {
            let mut data = fixture();
            let mut rows = results(&data);
            rows.swap(left, right);
            replace_results(&mut data, rows);
            let negative_gap: Fr = data["Gap"][left].as_str().unwrap().parse().unwrap();
            assert_eq!(negative_gap, field_key(key(column_rows(&data, "R", "r")[left + 1]))
                - field_key(key(column_rows(&data, "R", "r")[left])));
            assert!(run(data).is_err(), "accepted reversed ordering at rows {left}/{right}");
        }
    }

    #[test]
    fn is3_authenticates_shifted_keys_and_requires_edge_profile_and_result_openings() {
        let mut data = fixture();
        let mut rows = results(&data);
        rows.swap(0, 1);
        replace_results(&mut data, rows);
        // A dishonest NextKey=Key+Gap can satisfy the local ordering equation
        // with a positive gap even for reversed IDs. The shift sumcheck must
        // tie that witness to the actual next row of the committed result.
        data["Gap"][0] = json!("2");
        assert!(data["Gap"].as_array().unwrap().iter()
            .all(|gap| gap.as_str().unwrap().parse::<u128>().is_ok()));
        let changed = SOURCE.replace("prover NextKey = next(Key,sentinel)", "prover NextKey = Key+Gap");
        assert_ne!(changed, SOURCE);
        assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(733), |_, _| {}).is_err());
        let shift_line = changed.lines().position(|line| line.starts_with("sumcheck p_next_key.value")).unwrap() + 1;
        let error = protocol::run_with_mode(
            &changed, data, &mut StdRng::seed_from_u64(733), |_, _| {}, false,
        ).unwrap_err();
        assert!(error.starts_with(&format!("line {shift_line}:")),
            "attack should pass range/local-order checks and fail shift authentication: {error}");
        for line in [
            "open C_E(p_edge_date.point) = pi_edge_date.value",
            "open C_P(p_person_first.point) = pi_person_first.value",
            "open C_R(p_shift_id.point) = pi_shift_id.value",
        ] {
            let changed = SOURCE.replace(line, "");
            assert_ne!(changed, SOURCE);
            assert!(protocol::run(&changed, fixture(), &mut StdRng::seed_from_u64(733), |_, _| {}).is_err(),
                "accepted missing {line}");
        }
    }

    #[test]
    fn is3_rejects_incidence_inverse_histogram_and_active_prefix_attacks() {
        for (field, index, value) in [
            ("S", 0, json!(0)), ("S", 5, json!(1)), ("S", 7, json!(1)),
            ("W", 5, json!("0")), ("W", 7, json!("0")),
            ("H", 2, json!(1)), ("Gap", 0, json!("1")),
        ] {
            let mut data = fixture();
            if field == "S" { set_bit(&mut data, field, index, value.as_u64().unwrap()); }
            else { data[field][index] = value; }
            assert!(run(data).is_err(), "accepted altered {field}[{index}]");
        }
        let mut data = fixture();
        set_bit(&mut data, "Active", 2, 0);
        set_bit(&mut data, "Active", 5, 1);
        assert!(run(data).is_err(), "accepted a hole in Active with the correct total count");
    }

    #[test]
    fn is3_profile_lookup_is_membership_and_missing_selected_profiles_fail() {
        let people = vec![[11, 110, 1100], [11, 111, 1111], [13, 130, 1300]];
        let mut data = witness(people, vec![[7, 11, 30], [7, 13, 20]], 7);
        assert_eq!(results(&data)[0], [11, 110, 1100, 30]);
        assert_eq!(column_rows(&data, "P", "n")[3], [u64::MAX, 0, 0, 0]);
        run(data.clone()).unwrap();
        let mut rows = results(&data);
        rows[0] = [11, 111, 1111, 30];
        replace_results(&mut data, rows);
        run(data).unwrap();
        assert!(generate_data::is3_witness(vec![[13, 130, 1300]], vec![[7, 11, 30]], 7).is_err());
    }

    #[test]
    fn is3_synthetic_generation_is_deterministic_and_incidence_inverses_are_valid() {
        for (n, m) in [(0, 0), (2, 3)] {
            let generate = || serde_json::to_value(generate_data::is3(
                n, m, Some(7), &mut StdRng::seed_from_u64(933),
            ).unwrap()).unwrap();
            let data = generate();
            assert_eq!(data, generate());
            assert_eq!((data["n"].as_u64(), data["m"].as_u64()), (Some(n as u64), Some(m as u64)));
            for (index, edge) in column_rows(&data, "E", "m").iter().enumerate() {
                let difference = (Fr::from(edge[0]) - Fr::from(7)) * (Fr::from(edge[1]) - Fr::from(7));
                let inverse: Fr = data["W"][index].as_str().unwrap().parse().unwrap();
                assert_eq!(difference * inverse, Fr::from(1 - binary_values(&data, "S", "m")[index]));
            }
            run(data).unwrap();
        }
        assert!(generate_data::is3(61, 1, None, &mut StdRng::seed_from_u64(1)).is_err());
        assert!(generate_data::is3(1, 61, None, &mut StdRng::seed_from_u64(1)).is_err());
        for (people, edges, query) in [
            (vec![], vec![], u64::MAX),
            (vec![[u64::MAX, 1, 2]], vec![], 7),
            (vec![], vec![[u64::MAX, 13, 3]], 7),
            (vec![], vec![[13, u64::MAX, 3]], 7),
        ] {
            assert!(generate_data::is3_witness(people, edges, query).is_err());
        }
    }

    #[test]
    fn is3_csv_matches_reference_unicode_and_day_only_date_encoding() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_is3_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("person_0_0.csv"),
            "id|firstName|lastName|gender\n11|\"hé|\"\"x\"\"\"|图|x\n13|Ada|Lovelace|x\n").unwrap();
        fs::write(directory.join("person_knows_person_0_0.csv"),
            "Person.id|Person.id|creationDate\n7|13|2010-01-02T23:59:59.000+0000\n11|7|2010-01-02T00:00:00.000+0000\n").unwrap();
        let imported = generate_data::is3_from_file(&directory, 7);
        fs::write(directory.join("person_knows_person_0_0.csv"),
            "Person.id|Person.id|creationDate\n7|13|not-a-date\n").unwrap();
        let malformed_date = generate_data::is3_from_file(&directory, 7);
        fs::write(directory.join("person_knows_person_0_0.csv"),
            "Person.id|Person.id|creationDate\n7|not-an-id|2010-01-02\n").unwrap();
        let malformed_id = generate_data::is3_from_file(&directory, 7);
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| text.chars().enumerate()
            .map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
        let imported = serde_json::to_value(imported.unwrap()).unwrap();
        assert_eq!(results(&imported), vec![
            [11, encode("hé|\"x\""), encode("图"), 2010 * 365 + 30 + 2],
            [13, encode("Ada"), encode("Lovelace"), 2010 * 365 + 30 + 2],
        ]);
        run(imported).unwrap();
        assert!(malformed_date.is_err());
        assert!(malformed_id.is_err());
    }
}


mod ic2_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::PrimeField;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_ic2.protocol");
    const OUTPUT_FIELDS: [&str; 6] = [
        "person_id", "first_name", "last_name", "message_id", "message_content", "creation_date",
    ];

    fn fixture() -> Value {
        serde_json::to_value(generate_data::ic2_witness(
            vec![[7, 70, 700], [11, 110, 1100], [13, 130, 1300], [17, 170, 1700]],
            vec![[7, 11], [11, 7], [7, 13], [7, 7], [11, 17]],
            vec![[10, 0, 100, 1010], [20, 0, 99, 1020], [30, 0, 101, 1030],
                [40, 0, 100, 1040], [50, 0, 98, 0]],
            vec![[10, 5010, 100, 0], [60, 5060, 100, 6060]],
            vec![[10, 11], [10, 11], [20, 13], [30, 11], [40, 17], [50, 7]],
            vec![[10, 13], [60, 11]], 7, 100,
        ).unwrap()).unwrap()
    }

    fn many_messages(too_new: usize, eligible: usize) -> Value {
        let mut messages = Vec::new();
        let mut creators = Vec::new();
        for index in 0..too_new {
            messages.push([index as u64, 0, 200 + index as u64, 5000 + index as u64]);
            creators.push([index as u64, 11]);
        }
        for index in 0..eligible {
            messages.push([100 + index as u64, 0, 100 - index as u64, 6000 + index as u64]);
            creators.push([100 + index as u64, 11]);
        }
        // This eligible-date message would rank first if the friend predicate
        // were omitted, but person 17 is not adjacent to query 7.
        messages.push([99, 0, 100, 9999]);
        creators.push([99, 17]);
        serde_json::to_value(generate_data::ic2_witness(
            vec![[11, 110, 1100], [17, 170, 1700]], vec![[11, 7]],
            messages, vec![], creators, vec![], 7, 100,
        ).unwrap()).unwrap()
    }

    fn run(data: Value) -> Result<protocol::Report, String> {
        protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(732), |_, _| {})
    }

    fn rows<const N: usize>(data: &Value, table: &str, dimension: &str) -> Vec<[u64; N]> {
        let size = 1usize << data[dimension].as_u64().unwrap();
        (0..size).map(|index| std::array::from_fn(|column| {
            data[table][column * size + index].as_u64().unwrap()
        })).collect()
    }

    fn bits(data: &Value, name: &str, dimension: &str) -> Vec<u64> {
        (0..1usize << data[dimension].as_u64().unwrap()).map(|index| {
            (data[name]["words"][index / 64].as_u64().unwrap() >> (index % 64)) & 1
        }).collect()
    }

    fn set_bit(data: &mut Value, name: &str, index: usize, value: u64) {
        let word = data[name]["words"][index / 64].as_u64().unwrap();
        data[name]["words"][index / 64] = json!((word & !(1 << (index % 64))) | (value << (index % 64)));
    }

    fn prefix(size: usize, count: usize) -> Value {
        let mut words = vec![0u64; size.div_ceil(64)];
        for index in 0..count { words[index / 64] |= 1 << (index % 64); }
        json!({"words": words})
    }

    fn eligible_rows(data: &Value) -> Vec<[u64; 8]> {
        let count = bits(data, "RActive", "c").into_iter().sum::<u64>() as usize;
        rows::<8>(data, "R", "c")[..count].to_vec()
    }

    fn outputs(data: &Value) -> Vec<[u64; 6]> {
        rows::<8>(data, "R", "c")[..data["result_count"].as_u64().unwrap() as usize]
            .iter().map(|row| row[..6].try_into().unwrap()).collect()
    }

    fn order_key(row: &[u64; 8]) -> u128 {
        (u128::from(u64::MAX - row[5]) << 64) | u128::from(row[3])
    }

    fn field(value: u128) -> Fr { Fr::from_le_bytes_mod_order(&value.to_le_bytes()) }

    fn fill_top_names(data: &Value, candidates: &mut [[u64; 8]]) {
        let people = rows::<4>(data, "P", "n");
        for row in candidates.iter_mut().take(20) {
            let profile = people.iter().find(|person| person[0] == row[0]).unwrap();
            row[1..3].copy_from_slice(&profile[1..3]);
        }
    }

    // Refresh the whole proposed answer, its public values, profile counts,
    // prefix bits, and ordering gaps; input tables and joins remain committed.
    fn replace_results(data: &mut Value, candidates: Vec<[u64; 8]>) {
        let eligible = candidates.len();
        let count = eligible.min(20);
        let size = 1usize << data["c"].as_u64().unwrap();
        assert!(eligible <= size);
        let mut padded = candidates;
        padded.resize(size, [u64::MAX, 0, 0, u64::MAX, 0, 0, 2, 0]);
        data["R"] = json!((0..8).flat_map(|column| {
            padded.iter().map(move |row| row[column])
        }).collect::<Vec<_>>());
        data["RActive"] = prefix(size, eligible);
        data["Top"] = prefix(size, count);
        data["result_count"] = json!(count);
        data["RGap"] = json!((0..size).map(|index| {
            let next = padded.get(index + 1).map(order_key).unwrap_or(u128::MAX);
            (field(next) - field(order_key(&padded[index]))).to_string()
        }).collect::<Vec<_>>());
        let people = rows::<4>(data, "P", "n");
        let mut hp = vec![0u64; people.len()];
        for row in &padded[..count] {
            if let Some(index) = people.iter().position(|person| person[..3] == row[..3]) { hp[index] += 1; }
        }
        data["HP"] = json!(hp);
        let object = data.as_object_mut().unwrap();
        object.retain(|name, _| !OUTPUT_FIELDS.iter().any(|field| name.starts_with(&format!("{field}_"))));
        for (index, row) in padded[..count].iter().enumerate() {
            for (column, name) in OUTPUT_FIELDS.iter().enumerate() {
                object.insert(format!("{name}_{index}"), json!(row[column]));
            }
        }
    }

    fn set_join(data: &mut Value, row: usize, column: usize, value: u64) {
        let size = 1usize << data["c"].as_u64().unwrap();
        data["J"][column * size + row] = json!(value);
    }

    #[test]
    fn ic2_preserves_typed_creator_multiplicities_but_deduplicates_undirected_friends() {
        let data = fixture();
        assert_eq!(outputs(&data), vec![
            [11, 110, 1100, 10, 1010, 100], [11, 110, 1100, 10, 1010, 100],
            [13, 130, 1300, 10, 5010, 100], [11, 110, 1100, 60, 6060, 100],
            [13, 130, 1300, 20, 1020, 99], [7, 70, 700, 50, 0, 98],
        ]);
        assert_eq!(eligible_rows(&data).iter().map(|row| row[6]).collect::<Vec<_>>(), vec![0, 0, 1, 1, 0, 0]);
        let dictionary = data["V"].as_array().unwrap();
        let friend_index = dictionary.iter().position(|id| id == &json!(11)).unwrap();
        assert_eq!(data["D"][friend_index], 2);
        assert_eq!(bits(&data, "F", "v")[friend_index], 1);
        let report = run(data.clone()).unwrap();
        assert!(report.zero_knowledge && report.zk_proof_bytes > 0);
        let plain = protocol::run_with_mode(
            SOURCE, data, &mut StdRng::seed_from_u64(732), |_, _| {}, false,
        ).unwrap();
        assert!(!plain.zero_knowledge && plain.zk_proof_bytes == 0);
        assert_eq!((report.sumchecks, report.fractional_sumchecks),
            (plain.sumchecks, plain.fractional_sumchecks));
    }

    #[test]
    fn ic2_filters_all_candidates_before_limit_and_includes_the_cutoff_date() {
        let data = many_messages(21, 25);
        assert_eq!(data["result_count"], 20);
        assert_eq!(eligible_rows(&data).len(), 25);
        assert_eq!(outputs(&data), (0..20).map(|index| {
            [11, 110, 1100, 100 + index, 6000 + index, 100 - index]
        }).collect::<Vec<_>>());
        run(data).unwrap();
        let exactly_twenty = many_messages(0, 20);
        assert_eq!(exactly_twenty["result_count"], 20);
        run(exactly_twenty).unwrap();
    }

    #[test]
    fn ic2_handles_empty_single_and_extreme_cutoff_values() {
        for data in [
            generate_data::ic2_witness(vec![], vec![], vec![], vec![], vec![], vec![], 7, 0).unwrap(),
            generate_data::ic2_witness(vec![[7, 0, u64::MAX]], vec![[7, 7]],
                vec![], vec![[0, u64::MAX, 0, 0]], vec![], vec![[0, 7]], 7, 0).unwrap(),
            generate_data::ic2_witness(vec![[11, 110, 1100]], vec![[7, 11]],
                vec![[u64::MAX - 1, 0, u64::MAX, 1]], vec![], vec![[u64::MAX - 1, 11]], vec![], 7, u64::MAX).unwrap(),
            generate_data::ic2_witness(vec![[11, 110, 1100]], vec![[7, 11]],
                vec![[1, 0, u64::MAX, 1]], vec![], vec![[1, 11]], vec![], 7, 0).unwrap(),
        ] { run(serde_json::to_value(data).unwrap()).unwrap(); }
    }

    #[test]
    fn ic2_rejects_sorted_answers_that_omit_the_true_best_candidate() {
        let base = many_messages(0, 25);
        let mut data = base.clone();
        let mut candidates = eligible_rows(&data);
        candidates.remove(0);
        fill_top_names(&data, &mut candidates);
        replace_results(&mut data, candidates);
        assert_eq!(data["result_count"], 20);
        assert!(run(data).is_err(), "accepted a sorted top20 missing the best eligible message");
        let mut data = base;
        let mut candidates = eligible_rows(&data);
        candidates[0] = candidates[24];
        candidates.sort_by_key(order_key);
        fill_top_names(&data, &mut candidates);
        replace_results(&mut data, candidates);
        assert!(run(data).is_err(), "accepted a duplicate lower-ranked message replacing the best");
    }

    #[test]
    fn ic2_binds_every_public_result_field_query_cutoff_and_count() {
        for name in OUTPUT_FIELDS {
            let mut data = fixture();
            let key = format!("{name}_0");
            data[&key] = json!(data[&key].as_u64().unwrap() + 1);
            assert!(run(data).is_err(), "accepted altered public {key}");
        }
        for (name, value) in [("query_id", 11), ("max_date", 99), ("result_count", 5)] {
            let mut data = fixture();
            data[name] = json!(value);
            assert!(run(data).is_err(), "accepted altered public {name}");
        }
    }

    #[test]
    fn ic2_authenticates_creator_type_date_and_display_with_refreshed_output_witnesses() {
        for attack in 0..5 {
            let mut data = fixture();
            let mut candidates = eligible_rows(&data);
            match attack {
                0 => candidates[0][..3].copy_from_slice(&[13, 130, 1300]),
                1 => candidates[0] = candidates[2],
                2 => candidates[0][5] = 102,
                3 => candidates[2][4] = 1,
                _ => candidates[3][4] = 5060,
            }
            candidates.sort_by_key(order_key);
            replace_results(&mut data, candidates);
            assert!(run(data).is_err(), "accepted result substitution {attack}");
        }
    }

    #[test]
    fn ic2_rejects_forged_date_and_friend_flags_even_with_matching_selected_results() {
        // Excluding an equality-cutoff row is invalid even when the result
        // multiset, count, names, prefixes, and gaps all agree with that flag.
        let mut data = fixture();
        set_join(&mut data, 0, 4, 0);
        set_join(&mut data, 0, 5, 0);
        let mut candidates = eligible_rows(&data);
        candidates.remove(0);
        replace_results(&mut data, candidates);
        assert!(run(data).is_err(), "accepted false dateOK at the inclusive cutoff");
        let mut data = fixture();
        set_join(&mut data, 3, 4, 1);
        set_join(&mut data, 3, 5, 1);
        data["DateGap"][3] = json!(u64::MAX);
        let mut candidates = eligible_rows(&data);
        candidates.push([11, 110, 1100, 30, 1030, 101, 0, 0]);
        candidates.sort_by_key(order_key);
        replace_results(&mut data, candidates);
        assert!(run(data).is_err(), "accepted a too-new message through a wrapped date gap");
        let mut data = fixture();
        set_join(&mut data, 4, 3, 1);
        set_join(&mut data, 4, 5, 1);
        let mut candidates = eligible_rows(&data);
        candidates.push([17, 170, 1700, 40, 1040, 100, 0, 0]);
        candidates.sort_by_key(order_key);
        replace_results(&mut data, candidates);
        assert!(run(data).is_err(), "accepted a better-ranked nonfriend message");
    }

    #[test]
    fn ic2_rejects_unsorted_dates_and_id_ties_with_modular_gap_witnesses() {
        for (left, right) in [(4, 5), (2, 3)] {
            let mut data = fixture();
            let mut candidates = eligible_rows(&data);
            candidates.swap(left, right);
            replace_results(&mut data, candidates);
            assert!(data["RGap"][left].as_str().unwrap().parse::<u128>().is_err());
            assert!(run(data).is_err(), "accepted unsorted rows {left}/{right}");
        }
    }

    #[test]
    fn ic2_authenticates_next_rows_and_requires_filter_message_and_top_openings() {
        let mut data = fixture();
        let mut candidates = eligible_rows(&data);
        candidates.swap(2, 3);
        replace_results(&mut data, candidates);
        data["RGap"][2] = json!("50");
        assert!(data["RGap"].as_array().unwrap().iter()
            .all(|gap| gap.as_str().unwrap().parse::<u128>().is_ok()));
        let changed = SOURCE.replace(
            "prover NextResultKey = next(ResultKey,sentinel)", "prover NextResultKey = ResultKey+RGap",
        );
        assert_ne!(changed, SOURCE);
        assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(732), |_, _| {}).is_err());
        let shift_line = changed.lines().position(|line| line.starts_with("sumcheck p_nkey.value")).unwrap() + 1;
        let error = protocol::run_with_mode(
            &changed, data, &mut StdRng::seed_from_u64(732), |_, _| {}, false,
        ).unwrap_err();
        assert!(error.starts_with(&format!("line {shift_line}:")),
            "forged next keys should pass local ordering and fail shift authentication: {error}");
        for line in [
            "open C_J(p_isfriend.point) = pi_isfriend.value",
            "open C_M(p_mdate2.point) = pi_mdate2.value",
            "open C_Top(p_shift_top.point) = pi_shift_top.value",
        ] {
            let changed = SOURCE.replace(line, "");
            assert_ne!(changed, SOURCE);
            assert!(protocol::run(&changed, fixture(), &mut StdRng::seed_from_u64(732), |_, _| {}).is_err(),
                "accepted missing {line}");
        }
    }

    #[test]
    fn ic2_authenticates_lookup_counts_prefixes_inverse_and_gap_witnesses() {
        for (name, index, value) in [
            ("DateGap", 0, json!(1)), ("HV", 0, json!(999)), ("HM", 0, json!(999)),
            ("HP", 1, json!(0)), ("VGap", 2, json!(0)), ("MGap", 0, json!("0")),
            ("RGap", 3, json!("0")), ("ContentInv", 0, json!("0")),
        ] {
            let mut data = fixture();
            assert_ne!(data[name][index], value, "test mutation must change {name}[{index}]");
            data[name][index] = value;
            assert!(run(data).is_err(), "accepted altered {name}[{index}]");
        }
        for name in ["RActive", "Top"] {
            let mut data = fixture();
            set_bit(&mut data, name, 2, 0);
            set_bit(&mut data, name, 6, 1);
            assert!(run(data).is_err(), "accepted a {name} prefix hole preserving its total count");
        }
        let mut data = fixture();
        set_bit(&mut data, "Empty", 0, 1);
        assert!(run(data).is_err(), "accepted image fallback for nonempty content");
    }

    #[test]
    fn ic2_rejects_duplicate_typed_messages_dangling_creators_and_missing_top_profiles() {
        let people = || vec![[11, 110, 1100]];
        let knows = || vec![[7, 11]];
        assert!(generate_data::ic2_witness(people(), knows(),
            vec![[1, 0, 10, 20], [1, 0, 11, 21]], vec![], vec![[1, 11]], vec![], 7, 100).is_err());
        assert!(generate_data::ic2_witness(people(), knows(),
            vec![[1, 0, 10, 20]], vec![], vec![], vec![[1, 11]], 7, 100).is_err());
        assert!(generate_data::ic2_witness(people(), knows(),
            vec![], vec![], vec![[999, 17]], vec![], 7, 100).is_err());
        assert!(generate_data::ic2_witness(vec![], knows(),
            vec![[1, 0, 10, 20]], vec![], vec![[1, 11]], vec![], 7, 100).is_err());
        let mut data = fixture();
        data["C"][0] = json!(999);
        assert!(run(data).is_err(), "accepted a dangling committed creator edge");
        // Preserve every join while making two different comment payloads
        // claim the same typed ID. Only authenticated key uniqueness rules
        // out this otherwise consistent ambiguous message table.
        let mut data = fixture();
        data["M"][1] = json!(10);
        data["C"][2] = json!(10);
        let messages = rows::<8>(&data, "M", "t");
        let key = |row: &[u64; 8]| (u128::from(row[1]) << 64) + u128::from(row[0]);
        data["MGap"] = json!(messages.iter().enumerate().map(|(index, row)| {
            let next = messages.get(index + 1).map(key).unwrap_or(3u128 << 64);
            (field(next) - field(key(row)) - Fr::from(1)).to_string()
        }).collect::<Vec<_>>());
        let mut candidates = eligible_rows(&data);
        candidates[4][3] = 10;
        replace_results(&mut data, candidates);
        assert!(data["MGap"][0].as_str().unwrap().parse::<u128>().is_err());
        assert!(run(data).is_err(), "accepted duplicate typed message IDs with consistent joins");
    }

    #[test]
    fn ic2_profile_lookup_allows_duplicate_ids_and_only_needs_names_for_top20() {
        let data = generate_data::ic2_witness(vec![[11, 110, 1100], [11, 111, 1111]], vec![[7, 11]],
            vec![[1, 0, 10, 20]], vec![], vec![[1, 11]], vec![], 7, 100).unwrap();
        let mut data = serde_json::to_value(data).unwrap();
        assert_eq!(outputs(&data)[0][..3], [11, 110, 1100]);
        let mut candidates = eligible_rows(&data);
        candidates[0][1..3].copy_from_slice(&[111, 1111]);
        replace_results(&mut data, candidates);
        run(data).unwrap();
        let messages = (0..21).map(|i| [i, 0, 100 - i, 1000 + i]).collect();
        let creators = (0..21).map(|i| [i, if i == 20 { 99 } else { 11 }]).collect();
        let data = generate_data::ic2_witness(vec![[11, 110, 1100]], vec![[7, 11], [7, 99]],
            messages, vec![], creators, vec![], 7, 100).unwrap();
        let data = serde_json::to_value(data).unwrap();
        assert_eq!(data["result_count"], 20);
        assert_eq!(eligible_rows(&data)[20][0], 99);
        run(data).unwrap();
    }

    #[test]
    fn ic2_csv_preserves_reference_text_and_day_encoding_and_synthetic_inputs_are_repeatable() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_ic2_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        for (name, contents) in [
            ("person_0_0.csv", "id|firstName|lastName\n11|Ada|图\n"),
            ("person_knows_person_0_0.csv", "Person.id|Person.id|creationDate\n11|7|2010-01-01\n"),
            ("comment.csv", "id|creationDate|locationIP|browserUsed|content|length\n1|2010-01-02T23:59:59.000+0000|x|y|\"hé|\"\"x\"\"\"|6\n"),
            ("post.csv", "id|imageFile|creationDate|locationIP|browserUsed|language|content|length\n1|图.png|2010-01-02T00:00:00.000+0000|x|y|en||0\n"),
            ("comment_hasCreator_person.csv", "Comment.id|Person.id\n1|11\n"),
            ("post_hasCreator_person.csv", "Post.id|Person.id\n1|11\n"),
        ] { fs::write(directory.join(name), contents).unwrap(); }
        let date = 2010 * 365 + 30 + 2;
        let imported = generate_data::ic2_from_file(&directory, 7, date);
        fs::write(directory.join("post_hasCreator_person.csv"), "Post.id|Person.id\n1|bad-id\n").unwrap();
        let malformed = generate_data::ic2_from_file(&directory, 7, date);
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| text.chars().enumerate()
            .map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
        let imported = serde_json::to_value(imported.unwrap()).unwrap();
        assert_eq!(outputs(&imported), vec![
            [11, encode("Ada"), encode("图"), 1, encode("hé|\"x\""), date],
            [11, encode("Ada"), encode("图"), 1, encode("图.png"), date],
        ]);
        run(imported).unwrap();
        assert!(malformed.is_err());
        let synthetic = || serde_json::to_value(generate_data::ic2(
            2, 3, 3, Some(7), Some(736000), &mut StdRng::seed_from_u64(932),
        ).unwrap()).unwrap();
        let data = synthetic();
        assert_eq!(data, synthetic());
        run(data).unwrap();
    }
}


mod ic13_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::Field;
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{collections::{HashMap, VecDeque}, fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_ic13.protocol");

    fn witness(persons: Vec<u64>, edges: Vec<[u64; 2]>, source: u64, target: u64) -> Value {
        serde_json::to_value(generate_data::ic13_witness(persons, edges, source, target).unwrap()).unwrap()
    }

    fn fixture() -> Value {
        witness(vec![1, 2, 3, 4, 8, 9], vec![[1, 2], [3, 2], [3, 4], [8, 9]], 1, 4)
    }

    fn run(data: Value) -> Result<protocol::Report, String> {
        protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(713), |_, _| {})
    }

    fn numbers(data: &Value, name: &str) -> Vec<u64> {
        data[name].as_array().unwrap().iter().map(|value| value.as_u64().unwrap()).collect()
    }

    fn rows<const N: usize>(data: &Value, table: &str, dimension: &str) -> Vec<[u64; N]> {
        let size = 1usize << data[dimension].as_u64().unwrap();
        (0..size).map(|index| std::array::from_fn(|column| {
            data[table][column * size + index].as_u64().unwrap()
        })).collect()
    }

    fn bit_values(data: &Value, name: &str) -> Vec<u64> {
        (0..1usize << data["n"].as_u64().unwrap()).map(|index| {
            (data[name]["words"][index / 64].as_u64().unwrap() >> (index % 64)) & 1
        }).collect()
    }

    fn packed(bits: &[u64]) -> Value {
        let mut words = vec![0u64; bits.len().div_ceil(64)];
        for (index, &bit) in bits.iter().enumerate() { words[index / 64] |= bit << (index % 64); }
        json!({"words": words})
    }

    fn vertex(data: &Value, id: u64) -> usize {
        rows::<2>(data, "P", "n").iter().position(|row| row[0] == id).unwrap()
    }

    fn oracle(persons: &[u64], edges: &[[u64; 2]], source: u64, target: u64) -> i64 {
        let mut adjacency: HashMap<u64, Vec<u64>> = persons.iter().map(|&id| (id, vec![])).collect();
        for &[a, b] in edges {
            adjacency.get_mut(&a).unwrap().push(b);
            adjacency.get_mut(&b).unwrap().push(a);
        }
        let mut distances = HashMap::from([(source, 0i64)]);
        let mut queue = VecDeque::from([source]);
        while let Some(id) = queue.pop_front() {
            for &neighbor in &adjacency[&id] {
                if !distances.contains_key(&neighbor) {
                    distances.insert(neighbor, distances[&id] + 1);
                    queue.push_back(neighbor);
                }
            }
        }
        distances.get(&target).copied().unwrap_or(-1)
    }

    fn rebuild_query_indicators(data: &mut Value) {
        let people = rows::<2>(data, "P", "n");
        for (public, selector, inverse) in [("person1_id", "S", "SW"), ("person2_id", "T", "TW")] {
            let query = data[public].as_u64().unwrap();
            data[selector] = packed(&people.iter().map(|row| u64::from(row[0] == query)).collect::<Vec<_>>());
            data[inverse] = json!(people.iter().map(|row| {
                (Fr::from(row[0]) - Fr::from(query)).inverse().unwrap_or_else(Fr::zero).to_string()
            }).collect::<Vec<_>>());
        }
    }

    // Rebuild every dependent lookup and endpoint witness after altering a
    // proposed distance/reachability/predecessor certificate. Rejection must
    // therefore come from the graph property, not stale auxiliary vectors.
    fn rebuild_certificate(data: &mut Value) {
        let people = rows::<2>(data, "P", "n");
        let edges = rows::<2>(data, "E", "m");
        let distances = numbers(data, "D");
        let reach = bit_values(data, "Reach");
        let predecessors = numbers(data, "Pred");
        let source = data["person1_id"].as_u64().unwrap();
        let mut indices = HashMap::new();
        for (index, row) in people.iter().enumerate() { indices.entry(row[0]).or_insert(index); }
        let mut pd = vec![0u64; people.len()];
        let mut hp = vec![0u64; people.len()];
        let mut hf = vec![0u64; edges.len()];
        let mut hr = vec![0u64; edges.len()];
        for (index, row) in people.iter().enumerate() {
            if reach[index] == 0 || row[0] == source { continue; }
            if let Some(&parent) = indices.get(&predecessors[index]) {
                pd[index] = distances[parent];
                hp[parent] += 1;
            }
            if let Some(edge) = edges.iter().position(|edge| *edge == [row[0], predecessors[index]]) {
                hf[edge] += 1;
            } else if let Some(edge) = edges.iter().position(|edge| *edge == [predecessors[index], row[0]]) {
                hr[edge] += 1;
            }
        }
        let mut j = vec![0u64; edges.len() * 4];
        let mut hj = vec![0u64; people.len()];
        for (index, &[a, b]) in edges.iter().enumerate() {
            let (a_row, b_row) = (indices[&a], indices[&b]);
            hj[a_row] += 1;
            hj[b_row] += 1;
            j[index] = distances[a_row];
            j[edges.len() + index] = distances[b_row];
            j[2 * edges.len() + index] = reach[a_row];
            j[3 * edges.len() + index] = reach[b_row];
        }
        let target = indices[&data["person2_id"].as_u64().unwrap()];
        data["shortest_path_length"] = json!(if reach[target] == 0 { -1 } else { distances[target] as i64 });
        for (name, values) in [("PD", pd), ("HP", hp), ("HF", hf), ("HR", hr), ("J", j), ("HJ", hj)] {
            data[name] = json!(values);
        }
    }

    #[test]
    fn ic13_matches_independent_bfs_for_cycles_diamonds_orientations_and_components() {
        for (persons, edges, source, target) in [
            (vec![4, 1, 3, 2], vec![[2, 1], [3, 2], [4, 3]], 1, 4),
            (vec![40, 10, 30, 20, 50, 60],
                vec![[10, 20], [30, 10], [20, 40], [40, 30], [20, 30], [50, 60]], 10, 40),
            (vec![1, 2, 3, 4], vec![[1, 2], [3, 4]], 1, 4),
            (vec![1, 2, 3, 4], vec![[1, 2], [3, 4]], 3, 3),
            (vec![1, 2, 3], vec![[1, 1], [1, 2], [1, 2], [2, 1], [2, 3], [3, 3]], 1, 3),
        ] {
            let expected = oracle(&persons, &edges, source, target);
            let data = witness(persons, edges, source, target);
            assert_eq!(data["shortest_path_length"].as_i64(), Some(expected));
            let report = run(data).unwrap();
            assert!(report.zero_knowledge && report.zk_proof_bytes > 0);
        }
        let data = fixture();
        let hidden = run(data.clone()).unwrap();
        let plain = protocol::run_with_mode(
            SOURCE, data, &mut StdRng::seed_from_u64(713), |_, _| {}, false,
        ).unwrap();
        assert!(!plain.zero_knowledge && plain.zk_proof_bytes == 0);
        assert_eq!((hidden.sumchecks, hidden.fractional_sumchecks),
            (plain.sumchecks, plain.fractional_sumchecks));
    }

    #[test]
    fn ic13_handles_no_edges_single_person_and_extreme_valid_ids() {
        for (persons, edges, source, target, expected) in [
            (vec![0], vec![], 0, 0, 0),
            (vec![1, 2], vec![], 1, 2, -1),
            (vec![u64::MAX - 1], vec![[u64::MAX - 1, u64::MAX - 1]], u64::MAX - 1, u64::MAX - 1, 0),
            (vec![u64::MAX - 1, 0, u64::MAX - 2],
                vec![[u64::MAX - 1, u64::MAX - 2], [u64::MAX - 2, 0]], 0, u64::MAX - 1, 2),
        ] {
            let data = witness(persons, edges, source, target);
            assert_eq!(data["shortest_path_length"], expected);
            assert!(rows::<2>(&data, "P", "n").contains(&[u64::MAX, 0]));
            run(data).unwrap();
        }
    }

    #[test]
    fn ic13_binds_signed_output_and_both_queries_with_refreshed_indicators() {
        for distance in [-2, -1, 0, 1, 2, 4] {
            let mut data = fixture();
            data["shortest_path_length"] = json!(distance);
            assert!(run(data).is_err(), "accepted false public distance {distance}");
        }
        for (name, id) in [("person1_id", 2), ("person2_id", 3)] {
            let mut data = fixture();
            data[name] = json!(id);
            rebuild_query_indicators(&mut data);
            assert!(run(data).is_err(), "accepted altered {name} with correct equality indicators");
        }
        let mut data = witness(vec![1, 2], vec![], 1, 2);
        data["shortest_path_length"] = json!(0);
        assert!(run(data).is_err(), "accepted zero instead of signed -1 for an unreachable target");
    }

    #[test]
    fn ic13_rejects_longer_valid_paths_using_both_undirected_edge_inequalities() {
        for shortcut in [[1, 4], [4, 1]] {
            let mut data = witness(vec![1, 2, 3, 4], vec![[1, 2], [2, 3], [3, 4], shortcut], 1, 4);
            assert_eq!(data["shortest_path_length"], 1);
            for (id, distance, parent) in [(1, 0, 1), (2, 1, 1), (3, 2, 2), (4, 3, 3)] {
                let index = vertex(&data, id);
                data["D"][index] = json!(distance);
                data["Pred"][index] = json!(parent);
            }
            rebuild_certificate(&mut data);
            assert_eq!(data["shortest_path_length"], 3);
            assert!(run(data.clone()).is_err(), "accepted a nonminimal path with shortcut {shortcut:?}");
            let inequality_line = SOURCE.lines().position(|line| line.starts_with(
                "verifier range_check([EdgeGap,ReverseGap]"
            )).unwrap() + 1;
            let error = protocol::run_with_mode(
                SOURCE, data.clone(), &mut StdRng::seed_from_u64(713), |_, _| {}, false,
            ).unwrap_err();
            assert!(error.starts_with(&format!("line {inequality_line}:")),
                "coherent longer-path certificate should fail the edge inequalities: {error}");
            if shortcut[0] == 1 {
                data["FakeGap"] = json!(vec![1u64; 1usize << data["m"].as_u64().unwrap()]);
                let changed = SOURCE.replace("prover EdgeGap = 1+contract(J,a0)-contract(J,a1)",
                    "prover EdgeGap = input(\"FakeGap\",[m],\"u64\")");
                assert_ne!(changed, SOURCE);
                assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(713), |_, _| {}).is_err());
                let link_line = changed.lines().position(|line| line.starts_with(
                    "sumcheck 0 [p_reach_a,p_reach_b,p_edge_gap"
                )).unwrap() + 1;
                let error = protocol::run_with_mode(
                    &changed, data, &mut StdRng::seed_from_u64(713), |_, _| {}, false,
                ).unwrap_err();
                assert!(error.starts_with(&format!("line {link_line}:")),
                    "forged bounded gaps should fail their explicit link to committed labels: {error}");
            }
        }
    }

    #[test]
    fn ic13_rejects_hiding_a_reachable_vertex_or_the_entire_reachable_suffix() {
        for hidden in [vec![4], vec![2, 3, 4]] {
            let mut data = fixture();
            let mut reach = bit_values(&data, "Reach");
            for id in hidden {
                let index = vertex(&data, id);
                reach[index] = 0;
                data["D"][index] = json!(0);
                data["Pred"][index] = json!(id);
            }
            data["Reach"] = packed(&reach);
            rebuild_certificate(&mut data);
            assert_eq!(data["shortest_path_length"], -1);
            assert!(run(data).is_err(), "accepted an unreachability claim crossing a real edge");
        }
    }

    #[test]
    fn ic13_rejects_a_fake_reachable_island_and_a_second_zero_distance_root() {
        let mut data = witness(vec![1, 2, 8, 9], vec![[1, 2], [8, 9]], 1, 8);
        let mut reach = bit_values(&data, "Reach");
        for (id, distance, parent) in [(8, 0, 9), (9, 1, 8)] {
            let index = vertex(&data, id);
            reach[index] = 1;
            data["D"][index] = json!(distance);
            data["Pred"][index] = json!(parent);
        }
        data["Reach"] = packed(&reach);
        rebuild_certificate(&mut data);
        assert!(run(data).is_err(), "accepted a disconnected island with cyclic predecessors");
        let mut data = witness(vec![1, 2], vec![[1, 2]], 1, 2);
        let index = vertex(&data, 2);
        data["D"][index] = json!(0);
        rebuild_certificate(&mut data);
        assert!(run(data).is_err(), "accepted a reached nonsource at distance zero");
        let mut data = fixture();
        let index = vertex(&data, 8);
        data["D"][index] = json!(5);
        rebuild_certificate(&mut data);
        assert!(run(data).is_err(), "accepted a nonzero distance on an unreachable vertex");
    }

    #[test]
    fn ic13_authenticates_predecessor_edges_and_predecessor_distances() {
        let mut data = witness(vec![1, 2, 3, 4], vec![[1, 2], [1, 3], [2, 4]], 1, 4);
        let index = vertex(&data, 4);
        data["Pred"][index] = json!(3);
        rebuild_certificate(&mut data);
        assert_eq!(data["PD"][index], 1);
        assert_eq!(data["D"][index], 2);
        assert!(run(data).is_err(), "accepted a correct-distance parent with no edge to its child");
        let mut data = fixture();
        let index = vertex(&data, 4);
        data["PD"][index] = json!(0);
        assert!(run(data).is_err(), "accepted a false predecessor distance");
    }

    #[test]
    fn ic13_authenticates_endpoint_labels_histograms_inverses_and_padding() {
        for (name, index, value) in [
            ("J", 0, json!(99)), ("HJ", 0, json!(99)), ("HP", 0, json!(99)),
            ("HF", 0, json!(99)), ("HR", 0, json!(99)), ("PGap", 0, json!(1)),
            ("SW", 6, json!("0")), ("TW", 6, json!("0")),
        ] {
            let mut data = fixture();
            assert_ne!(data[name][index], value);
            data[name][index] = value;
            assert!(run(data).is_err(), "accepted altered {name}[{index}]");
        }
        let mut data = fixture();
        let padding = vertex(&data, u64::MAX);
        let mut reach = bit_values(&data, "Reach");
        reach[padding] = 1;
        data["Reach"] = packed(&reach);
        rebuild_certificate(&mut data);
        assert!(run(data).is_err(), "accepted a reached padding vertex");
    }

    #[test]
    fn ic13_authenticates_next_ids_and_requires_predecessor_endpoint_and_output_openings() {
        let mut data = fixture();
        data["PGap"][0] = json!(1);
        let changed = SOURCE.replace("prover NextID = next(contract(P,id_column),padding_id)",
            "prover NextID = contract(P,id_column)+contract(P,active_column)+PGap");
        assert_ne!(changed, SOURCE);
        assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(713), |_, _| {}).is_err());
        let shift_line = changed.lines().position(|line| line.starts_with("sumcheck p_next.value")).unwrap() + 1;
        let error = protocol::run_with_mode(
            &changed, data, &mut StdRng::seed_from_u64(713), |_, _| {}, false,
        ).unwrap_err();
        assert!(error.starts_with(&format!("line {shift_line}:")),
            "forged next-ID witness should fail its authenticated shift: {error}");
        for line in [
            "open C_J(p_da.point) = pi_da.value",
            "open C_EdgeGap(p_edge_gap.point) = pi_edge_gap.value",
            "open C_PD(p_pred_d.point) = pi_pred_d.value",
            "open C_HR(p_hr.point) = pi_hr.value",
            "open C_D(p_output_d.point) = pi_output_d.value",
        ] {
            let changed = SOURCE.replace(line, "");
            assert_ne!(changed, SOURCE);
            assert!(protocol::run(&changed, fixture(), &mut StdRng::seed_from_u64(713), |_, _| {}).is_err(),
                "accepted missing {line}");
        }
    }

    #[test]
    fn ic13_rejects_missing_or_duplicate_ids_dangling_edges_and_invalid_domains() {
        for (people, edges, source, target) in [
            (vec![], vec![], 1, 1), (vec![1], vec![], 1, 2), (vec![1], vec![], 2, 1),
            (vec![1, 1, 2], vec![[1, 2]], 1, 2),
            (vec![1, 2], vec![[1, 3]], 1, 2), (vec![1, 2], vec![[3, 2]], 1, 2),
            (vec![1, u64::MAX], vec![], 1, 1),
            (vec![1, 2], vec![[1, u64::MAX]], 1, 2),
            (vec![1], vec![], u64::MAX, 1), (vec![1], vec![], 1, u64::MAX),
        ] {
            assert!(generate_data::ic13_witness(people, edges, source, target).is_err());
        }
        for (name, value) in [("n", 62), ("m", 61), ("person1_id", u64::MAX), ("person2_id", u64::MAX)] {
            let mut data = fixture();
            data[name] = json!(value);
            assert!(run(data).is_err(), "accepted invalid public {name}");
        }
        for name in ["person1_id", "person2_id"] {
            let mut data = fixture();
            data[name] = json!(77);
            rebuild_query_indicators(&mut data);
            assert!(run(data).is_err(), "accepted absent {name} with correct all-zero equality indicators");
        }
        let mut data = fixture();
        data["E"][0] = json!(77);
        assert!(run(data).is_err(), "accepted an unknown committed edge endpoint");
        // Duplicate a nonquery vertex in the disconnected component, then
        // refresh every affected edge/lookup/indicator. The unsigned ordering
        // gap must still forbid two active copies of the same vertex ID.
        let mut data = fixture();
        let duplicate = vertex(&data, 9);
        data["P"][duplicate] = json!(8);
        let edge_size = 1usize << data["m"].as_u64().unwrap();
        data["E"][edge_size + 3] = json!(8);
        data["PGap"][duplicate - 1] = json!(u64::MAX);
        data["PGap"][duplicate] = json!(u64::MAX - 9);
        rebuild_query_indicators(&mut data);
        rebuild_certificate(&mut data);
        assert!(run(data).is_err(), "accepted duplicate active vertex IDs with consistent lookup witnesses");
    }

    #[test]
    fn ic13_csv_import_and_repeatable_synthetic_inputs_match_independent_bfs() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "zk_graphs_ic13_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("person_0_0.csv"), "id|firstName\n3|C\n1|A\n2|B\n9|D\n").unwrap();
        fs::write(directory.join("person_knows_person_0_0.csv"),
            "Person.id|Person.id|creationDate\n2|1|not-used\n3|2|not-used\n").unwrap();
        let reached = generate_data::ic13_from_file(&directory, 1, 3);
        let unreachable = generate_data::ic13_from_file(&directory, 1, 9);
        fs::write(directory.join("person_knows_person_0_0.csv"),
            "Person.id|Person.id|creationDate\n2|bad-id|not-used\n").unwrap();
        let malformed = generate_data::ic13_from_file(&directory, 1, 3);
        fs::remove_dir_all(&directory).unwrap();
        for (data, expected) in [(reached.unwrap(), 2), (unreachable.unwrap(), -1)] {
            let data = serde_json::to_value(data).unwrap();
            assert_eq!(data["shortest_path_length"], expected);
            run(data).unwrap();
        }
        assert!(malformed.is_err());
        for (n, m) in [(0, 0), (2, 3)] {
            let generate = || serde_json::to_value(generate_data::ic13(
                n, m, Some(7), if n == 0 { None } else { Some(9) }, &mut StdRng::seed_from_u64(913),
            ).unwrap()).unwrap();
            let data = generate();
            assert_eq!(data, generate());
            let persons: Vec<_> = rows::<2>(&data, "P", "n").iter()
                .filter(|row| row[1] == 1).map(|row| row[0]).collect();
            let edges: Vec<_> = rows::<2>(&data, "E", "m").into_iter()
                .filter(|row| row[0] != u64::MAX).collect();
            assert_eq!(data["shortest_path_length"].as_i64(), Some(oracle(&persons, &edges,
                data["person1_id"].as_u64().unwrap(), data["person2_id"].as_u64().unwrap())));
            run(data).unwrap();
        }
        for (n, m, source, target) in [(61, 0, None, None), (0, 61, None, None), (0, 0, Some(7), Some(9))] {
            assert!(generate_data::ic13(n, m, source, target, &mut StdRng::seed_from_u64(913)).is_err());
        }
    }
}

mod ic9_tests {
    use crate::{generate_data, protocol};
    use ark_bn254::Fr;
    use ark_ff::{Field, PrimeField};
    use ark_std::Zero;
    use rand::{SeedableRng, rngs::StdRng};
    use serde_json::{Value, json};
    use std::{collections::{HashMap, HashSet}, fs, sync::atomic::{AtomicUsize, Ordering}};

    const SOURCE: &str = include_str!("../zkgraph_ic9.protocol");
    const OUTPUT_FIELDS: [&str; 6] = [
        "person_id", "first_name", "last_name", "message_id", "message_content", "creation_date",
    ];

    fn people() -> Vec<[u64; 3]> {
        [7, 11, 13, 17, 19, 23, 29].into_iter().map(|id| [id, id * 10, id * 100]).collect()
    }

    fn graph() -> Vec<[u64; 2]> {
        vec![[7, 11], [11, 7], [13, 7], [11, 17], [17, 13], [17, 19],
            [7, 7], [11, 11], [23, 29], [17, 11]]
    }

    fn fixture() -> Value {
        serde_json::to_value(generate_data::ic9_witness(
            people(), graph(),
            vec![[10, 0, 99, 1010], [20, 0, 98, 1020], [30, 0, 100, 1030],
                [40, 0, 99, 1040], [50, 0, 97, 1050], [60, 0, 99, 1060],
                [70, 0, 99, 1070], [80, 0, 99, 1080], [90, 0, 101, 1090]],
            vec![[10, 5010, 99, 0], [100, 5100, 99, 6100]],
            vec![[10, 11], [10, 11], [20, 13], [30, 11], [40, 17], [50, 7],
                [60, 19], [70, 23], [80, 99], [90, 17]],
            vec![[10, 17], [100, 13]], 7, 100,
        ).unwrap()).unwrap()
    }

    fn many_messages(too_new: usize, eligible: usize) -> Value {
        let mut messages = Vec::new();
        let mut creators = Vec::new();
        for index in 0..too_new {
            messages.push([index as u64, 0, 200 + index as u64, 5000 + index as u64]);
            creators.push([index as u64, 17]);
        }
        for index in 0..eligible {
            messages.push([100 + index as u64, 0, 99 - index as u64, 6000 + index as u64]);
            creators.push([100 + index as u64, if index % 2 == 0 { 11 } else { 17 }]);
        }
        // Each excluded row would precede the genuine answer without its
        // respective strict-date, root-exclusion, or radius-two predicate.
        for (id, date, creator) in [(97, 99, 7), (98, 100, 17), (99, 99, 19)] {
            messages.push([id, 0, date, 9000 + id]);
            creators.push([id, creator]);
        }
        serde_json::to_value(generate_data::ic9_witness(
            people(), vec![[7, 11], [11, 17], [17, 19]],
            messages, vec![], creators, vec![], 7, 100,
        ).unwrap()).unwrap()
    }

    fn run(data: Value) -> Result<protocol::Report, String> {
        protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(739), |_, _| {})
    }

    fn numbers(data: &Value, name: &str) -> Vec<u64> {
        data[name].as_array().unwrap().iter().map(|value| value.as_u64().unwrap()).collect()
    }

    fn rows<const N: usize>(data: &Value, table: &str, dimension: &str) -> Vec<[u64; N]> {
        let size = 1usize << data[dimension].as_u64().unwrap();
        (0..size).map(|index| std::array::from_fn(|column| {
            data[table][column * size + index].as_u64().unwrap()
        })).collect()
    }

    fn bits(data: &Value, name: &str, dimension: &str) -> Vec<u64> {
        (0..1usize << data[dimension].as_u64().unwrap()).map(|index| {
            (data[name]["words"][index / 64].as_u64().unwrap() >> (index % 64)) & 1
        }).collect()
    }

    fn packed(values: &[u64]) -> Value {
        let mut words = vec![0u64; values.len().div_ceil(64)];
        for (index, &value) in values.iter().enumerate() { words[index / 64] |= value << (index % 64); }
        json!({"words": words})
    }

    fn set_bit(data: &mut Value, name: &str, index: usize, value: u64) {
        let word = data[name]["words"][index / 64].as_u64().unwrap();
        data[name]["words"][index / 64] = json!((word & !(1 << (index % 64))) | (value << (index % 64)));
    }

    fn dictionary_index(data: &Value, id: u64) -> usize {
        numbers(data, "V").iter().position(|&value| value == id).unwrap()
    }

    fn oracle(edges: &[[u64; 2]], root: u64) -> HashSet<u64> {
        let mut adjacency: HashMap<u64, HashSet<u64>> = HashMap::new();
        for &[a, b] in edges {
            adjacency.entry(a).or_default().insert(b);
            adjacency.entry(b).or_default().insert(a);
        }
        let mut reached = HashSet::from([root]);
        let mut frontier = reached.clone();
        for _ in 0..2 {
            frontier = frontier.iter().flat_map(|id| adjacency.get(id).into_iter().flatten().copied())
                .filter(|id| !reached.contains(id)).collect();
            reached.extend(&frontier);
        }
        reached.remove(&root);
        reached
    }

    fn assert_membership_matches_oracle(data: &Value) {
        let root = data["query_id"].as_u64().unwrap();
        let edges: Vec<_> = rows::<2>(data, "E", "m").into_iter().filter(|row| row[0] != u64::MAX).collect();
        let expected = oracle(&edges, root);
        let actual: HashSet<_> = numbers(data, "V").into_iter().zip(bits(data, "F", "v"))
            .filter_map(|(id, bit)| (bit == 1).then_some(id)).collect();
        assert_eq!(actual, expected);
    }

    fn eligible_rows(data: &Value) -> Vec<[u64; 8]> {
        let count = bits(data, "RActive", "c").into_iter().sum::<u64>() as usize;
        rows::<8>(data, "R", "c")[..count].to_vec()
    }

    fn outputs(data: &Value) -> Vec<[u64; 6]> {
        rows::<8>(data, "R", "c")[..data["result_count"].as_u64().unwrap() as usize]
            .iter().map(|row| row[..6].try_into().unwrap()).collect()
    }

    fn order_key(row: &[u64; 8]) -> u128 {
        (u128::from(u64::MAX - row[5]) << 64) | u128::from(row[3])
    }

    fn field(value: u128) -> Fr { Fr::from_le_bytes_mod_order(&value.to_le_bytes()) }

    fn fill_top_names(data: &Value, candidates: &mut [[u64; 8]]) {
        let people = rows::<4>(data, "P", "n");
        for row in candidates.iter_mut().take(20) {
            if let Some(profile) = people.iter().find(|person| person[0] == row[0]) {
                row[1..3].copy_from_slice(&profile[1..3]);
            }
        }
    }

    // Refresh every answer-dependent witness, including public outputs. A
    // forged answer must fail its relation to the committed source tables.
    fn replace_results(data: &mut Value, candidates: Vec<[u64; 8]>) {
        let eligible = candidates.len();
        let count = eligible.min(20);
        let size = 1usize << data["c"].as_u64().unwrap();
        assert!(eligible <= size);
        let mut padded = candidates;
        padded.resize(size, [u64::MAX, 0, 0, u64::MAX, 0, 0, 2, 0]);
        data["R"] = json!((0..8).flat_map(|column| padded.iter().map(move |row| row[column])).collect::<Vec<_>>());
        data["RActive"] = packed(&(0..size).map(|i| u64::from(i < eligible)).collect::<Vec<_>>());
        data["Top"] = packed(&(0..size).map(|i| u64::from(i < count)).collect::<Vec<_>>());
        data["result_count"] = json!(count);
        data["RGap"] = json!((0..size).map(|index| {
            let next = padded.get(index + 1).map(order_key).unwrap_or(u128::MAX);
            (field(next) - field(order_key(&padded[index]))).to_string()
        }).collect::<Vec<_>>());
        let people = rows::<4>(data, "P", "n");
        let mut hp = vec![0u64; people.len()];
        for row in &padded[..count] {
            if let Some(index) = people.iter().position(|person| person[..3] == row[..3]) { hp[index] += 1; }
        }
        data["HP"] = json!(hp);
        let object = data.as_object_mut().unwrap();
        object.retain(|name, _| !OUTPUT_FIELDS.iter().any(|field| name.starts_with(&format!("{field}_"))));
        for (index, row) in padded[..count].iter().enumerate() {
            for (column, name) in OUTPUT_FIELDS.iter().enumerate() {
                object.insert(format!("{name}_{index}"), json!(row[column]));
            }
        }
    }

    fn results_from_join(data: &mut Value) {
        let joined = rows::<8>(data, "J", "c");
        let mut candidates: Vec<_> = rows::<4>(data, "C", "c").iter().zip(&joined)
            .filter(|(_, j)| j[5] == 1)
            .map(|(creator, j)| [creator[2], 0, 0, creator[0], j[7], j[1], creator[1], 0]).collect();
        candidates.sort_by_key(order_key);
        fill_top_names(data, &mut candidates);
        replace_results(data, candidates);
    }

    fn join_from_support(data: &mut Value) {
        let dictionary = numbers(data, "V");
        let flags = bits(data, "F", "v");
        let creators = rows::<4>(data, "C", "c");
        let size = creators.len();
        for (index, creator) in creators.iter().enumerate() {
            let flag = flags[dictionary.iter().position(|&id| id == creator[2]).unwrap()];
            data["J"][3 * size + index] = json!(flag);
            data["J"][5 * size + index] = json!(flag * data["J"][4 * size + index].as_u64().unwrap()
                * data["J"][6 * size + index].as_u64().unwrap());
        }
        results_from_join(data);
    }

    fn support_from_counts(data: &mut Value) {
        let counts = numbers(data, "K");
        let roots = bits(data, "Root", "v");
        data["KInv"] = json!(counts.iter().map(|&count| {
            Fr::from(count).inverse().unwrap_or_else(Fr::zero).to_string()
        }).collect::<Vec<_>>());
        data["F"] = packed(&counts.iter().zip(roots).map(|(&count, root)| u64::from(count != 0 && root == 0)).collect::<Vec<_>>());
        join_from_support(data);
    }

    fn counts_from_gather(data: &mut Value) {
        let dictionary = numbers(data, "V");
        let mut counts = numbers(data, "D");
        let gather = rows::<2>(data, "G", "m");
        for (edge, flags) in rows::<2>(data, "E", "m").iter().zip(&gather) {
            for side in 0..2 {
                let index = dictionary.iter().position(|&id| id == edge[side]).unwrap();
                counts[index] += flags[1 - side];
            }
        }
        data["K"] = json!(counts);
        support_from_counts(data);
    }

    fn propagate_direct_counts(data: &mut Value) {
        let dictionary = numbers(data, "V");
        let degree = numbers(data, "D");
        let one_hop: Vec<_> = degree.iter().map(|&count| u64::from(count != 0)).collect();
        data["OneHop"] = packed(&one_hop);
        data["FInv"] = json!(degree.iter().map(|&count| {
            Fr::from(count).inverse().unwrap_or_else(Fr::zero).to_string()
        }).collect::<Vec<_>>());
        let edges = rows::<2>(data, "E", "m");
        data["G"] = json!((0..2).flat_map(|side| edges.iter().map(|edge| {
            one_hop[dictionary.iter().position(|&id| id == edge[side]).unwrap()]
        }).collect::<Vec<_>>()).collect::<Vec<_>>());
        counts_from_gather(data);
    }

    fn rebuild_from_edges(data: &mut Value) {
        let dictionary = numbers(data, "V");
        let people = rows::<4>(data, "P", "n");
        let edges = rows::<2>(data, "E", "m");
        let query = data["query_id"].as_u64().unwrap();
        let mut degree = vec![0u64; dictionary.len()];
        let mut hg = vec![0u64; dictionary.len()];
        let mut h_graph = vec![0u64; people.len()];
        let mut selected = vec![0u64; edges.len()];
        for (index, &[a, b]) in edges.iter().enumerate() {
            if a == query || b == query {
                selected[index] = 1;
                let friend = if a == query { b } else { a };
                degree[dictionary.iter().position(|&id| id == friend).unwrap()] += 1;
            }
            for id in [a, b] {
                hg[dictionary.iter().position(|&value| value == id).unwrap()] += 1;
                h_graph[people.iter().position(|row| row[0] == id).unwrap()] += 1;
            }
        }
        h_graph[people.iter().position(|row| row[0] == query).unwrap()] += 1;
        for (name, root) in [("W", query), ("EdgeInv", u64::MAX)] {
            data[name] = json!(edges.iter().map(|&[a, b]| {
                ((Fr::from(a) - Fr::from(root)) * (Fr::from(b) - Fr::from(root)))
                    .inverse().unwrap_or_else(Fr::zero).to_string()
            }).collect::<Vec<_>>());
        }
        data["S"] = packed(&selected);
        data["D"] = json!(degree);
        data["HG"] = json!(hg);
        data["HGraph"] = json!(h_graph);
        propagate_direct_counts(data);
    }

    #[test]
    fn ic9_proves_distinct_radius_two_membership_and_preserves_typed_creator_multiplicity() {
        let data = fixture();
        assert_membership_matches_oracle(&data);
        assert_eq!(outputs(&data), vec![
            [11, 110, 1100, 10, 1010, 99], [11, 110, 1100, 10, 1010, 99],
            [17, 170, 1700, 10, 5010, 99], [17, 170, 1700, 40, 1040, 99],
            [13, 130, 1300, 100, 6100, 99], [13, 130, 1300, 20, 1020, 98],
        ]);
        assert_eq!(data["D"][dictionary_index(&data, 11)], 2);
        assert_eq!(data["K"][dictionary_index(&data, 17)], 3);
        assert_eq!(data["K"][dictionary_index(&data, 7)], 6);
        assert_eq!(bits(&data, "F", "v")[dictionary_index(&data, 7)], 0);
        let report = run(data.clone()).unwrap();
        assert!(report.zero_knowledge && report.zk_proof_bytes > 0);
        let plain = protocol::run_with_mode(SOURCE, data, &mut StdRng::seed_from_u64(739), |_, _| {}, false).unwrap();
        assert!(!plain.zero_knowledge && plain.zk_proof_bytes == 0);
        assert_eq!((report.sumchecks, report.fractional_sumchecks), (plain.sumchecks, plain.fractional_sumchecks));
    }

    #[test]
    fn ic9_filters_every_candidate_before_limit_including_root_distance_and_strict_date() {
        for eligible in [20, 25] {
            let data = many_messages(21, eligible);
            assert_eq!(data["result_count"], 20);
            assert_eq!(eligible_rows(&data).len(), eligible);
            assert_eq!(outputs(&data), (0..20).map(|index| {
                let person = if index % 2 == 0 { 11 } else { 17 };
                [person, person * 10, person * 100, 100 + index, 6000 + index, 99 - index]
            }).collect::<Vec<_>>());
            assert_membership_matches_oracle(&data);
            run(data).unwrap();
        }
    }

    #[test]
    fn ic9_handles_no_edges_root_self_loops_and_extreme_strict_cutoffs() {
        let empty = generate_data::ic9_witness(vec![[7, 0, 0]], vec![], vec![], vec![], vec![], vec![], 7, 0).unwrap();
        let self_only = generate_data::ic9_witness(vec![[7, 0, 0]], vec![[7, 7]],
            vec![[1, 0, 0, 10]], vec![], vec![[1, 7]], vec![], 7, 1).unwrap();
        for data in [empty, self_only] {
            let data = serde_json::to_value(data).unwrap();
            assert_eq!(data["result_count"], 0);
            assert_membership_matches_oracle(&data);
            run(data).unwrap();
        }
        for (cutoff, expected) in [(0, 0), (1, 1), (u64::MAX, 2)] {
            let data = generate_data::ic9_witness(vec![[0, 0, 0], [u64::MAX - 1, 0, u64::MAX]],
                vec![[u64::MAX - 1, 0]],
                vec![[0, 0, 0, 1], [1, 0, u64::MAX, 2], [u64::MAX - 1, 0, u64::MAX - 1, 3]],
                vec![], vec![[0, u64::MAX - 1], [1, u64::MAX - 1], [u64::MAX - 1, u64::MAX - 1]], vec![], 0, cutoff).unwrap();
            let data = serde_json::to_value(data).unwrap();
            assert_eq!(data["result_count"], expected);
            assert!(rows::<4>(&data, "P", "n").contains(&[u64::MAX, 0, 0, 0]));
            run(data).unwrap();
        }
    }

    #[test]
    fn ic9_rejects_missing_best_and_duplicate_lower_results_with_consistent_answer_witnesses() {
        for duplicate in [false, true] {
            let mut data = many_messages(0, 25);
            let mut candidates = eligible_rows(&data);
            if duplicate { candidates[0] = candidates[24]; candidates.sort_by_key(order_key); }
            else { candidates.remove(0); }
            fill_top_names(&data, &mut candidates);
            replace_results(&mut data, candidates);
            assert_eq!(data["result_count"], 20);
            assert!(run(data).is_err(), "accepted a sorted top20 that excludes the genuine best message");
        }
    }

    #[test]
    fn ic9_rejects_hidden_two_hop_and_promoted_distant_people_with_refreshed_joins_and_outputs() {
        for (id, count) in [(17, 0), (19, 1), (23, 1)] {
            let mut data = fixture();
            let index = dictionary_index(&data, id);
            data["K"][index] = json!(count);
            support_from_counts(&mut data);
            assert_eq!(bits(&data, "F", "v")[index], u64::from(count != 0));
            assert!(run(data).is_err(), "accepted false radius-two support for person {id}");
        }
    }

    #[test]
    fn ic9_authenticates_direct_counts_and_gather_flags_before_two_hop_expansion() {
        for (id, count) in [(17, 1), (11, 0)] {
            let mut data = fixture();
            let index = dictionary_index(&data, id);
            data["D"][index] = json!(count);
            propagate_direct_counts(&mut data);
            assert!(run(data).is_err(), "accepted forged direct support for {id} propagated through all downstream witnesses");
        }
        let mut data = fixture();
        let edges = rows::<2>(&data, "E", "m");
        let edge = edges.iter().position(|&row| row == [17, 19]).unwrap();
        data["G"][edge] = json!(1);
        counts_from_gather(&mut data);
        assert_eq!(bits(&data, "F", "v")[dictionary_index(&data, 19)], 1);
        assert!(run(data).is_err(), "accepted a false endpoint direct flag with consistent walk counts and results");
    }

    #[test]
    fn ic9_rejects_mixed_padding_edges_as_a_forged_two_hop_bridge() {
        for reverse in [false, true] {
            let mut data = fixture();
            let edges = rows::<2>(&data, "E", "m");
            let padding = edges.iter().position(|row| *row == [u64::MAX; 2]).unwrap();
            for (offset, mut edge) in [[7, u64::MAX], [u64::MAX, 23]].into_iter().enumerate() {
                if reverse { edge.reverse(); }
                data["E"][padding + offset] = json!(edge[0]);
                data["E"][edges.len() + padding + offset] = json!(edge[1]);
            }
            rebuild_from_edges(&mut data);
            assert_eq!(bits(&data, "F", "v")[dictionary_index(&data, 23)], 1);
            assert!(outputs(&data).iter().any(|row| row[0] == 23));
            assert!(run(data.clone()).is_err(), "accepted MAX padding as an intermediate person");
            let edge_line = SOURCE.lines().position(|line| line.starts_with("sumcheck 0 [p_ea,")).unwrap() + 1;
            let error = protocol::run_with_mode(SOURCE, data, &mut StdRng::seed_from_u64(739), |_, _| {}, false).unwrap_err();
            assert!(error.starts_with(&format!("line {edge_line}:")),
                "consistent mixed-padding bridge must fail edge canonicality: {error}");
        }
    }

    #[test]
    fn ic9_authenticates_root_equality_and_exclusion_even_when_root_has_positive_walk_counts() {
        for (id, root) in [(7, 0), (17, 1)] {
            let mut data = fixture();
            let index = dictionary_index(&data, id);
            set_bit(&mut data, "Root", index, root);
            data["RootInv"][index] = json!("0");
            support_from_counts(&mut data);
            assert!(run(data).is_err(), "accepted a false root indicator for {id} with consistent support/results");
        }
        let mut data = fixture();
        let root = dictionary_index(&data, 7);
        set_bit(&mut data, "F", root, 1);
        join_from_support(&mut data);
        assert!(outputs(&data).iter().any(|row| row[0] == 7));
        assert!(run(data).is_err(), "accepted the root as a message creator despite the exact root flag");
    }

    #[test]
    fn ic9_binds_public_results_query_and_cutoff_and_rejects_forged_strict_date_flags() {
        for name in OUTPUT_FIELDS {
            let mut data = fixture();
            let key = format!("{name}_0");
            data[&key] = json!(data[&key].as_u64().unwrap() + 1);
            assert!(run(data).is_err(), "accepted altered public {key}");
        }
        for (name, value) in [("query_id", 11), ("max_date", 99), ("result_count", 5)] {
            let mut data = fixture();
            data[name] = json!(value);
            assert!(run(data).is_err(), "accepted altered public {name}");
        }
        for (row, date_ok) in [(3, 1), (0, 0)] {
            let mut data = fixture();
            let size = 1usize << data["c"].as_u64().unwrap();
            data["J"][4 * size + row] = json!(date_ok);
            if date_ok == 1 { data["DateGap"][row] = json!(u64::MAX); }
            join_from_support(&mut data);
            assert!(run(data).is_err(), "accepted a forged strict date flag at creator row {row}");
        }
    }

    #[test]
    fn ic9_authenticates_result_payloads_and_rejects_unsorted_dates_and_id_ties() {
        for attack in 0..6 {
            let mut data = fixture();
            let mut candidates = eligible_rows(&data);
            match attack {
                0 => candidates[0][..3].copy_from_slice(&[13, 130, 1300]),
                1 => candidates[0][6] = 1,
                2 => candidates[2][4] = 1,
                3 => candidates[4][4] = 5100,
                4 => candidates.swap(3, 4),
                _ => candidates.swap(4, 5),
            }
            replace_results(&mut data, candidates);
            if attack >= 4 {
                assert!(data["RGap"].as_array().unwrap().iter().any(|gap| gap.as_str().unwrap().parse::<u128>().is_err()));
            }
            assert!(run(data).is_err(), "accepted forged result payload/order attack {attack}");
        }
    }

    #[test]
    fn ic9_authenticates_graph_domain_counts_inverses_and_prefixes() {
        for name in ["HG", "HGraph", "HV", "HM", "HP"] {
            let mut data = fixture();
            data[name][0] = json!(data[name][0].as_u64().unwrap() + 1);
            assert!(run(data).is_err(), "accepted forged {name} multiplicity");
        }
        for (name, id) in [("RootInv", 17), ("KInv", 17), ("FInv", 11)] {
            let mut data = fixture();
            let index = dictionary_index(&data, id);
            data[name][index] = json!("0");
            assert!(run(data).is_err(), "accepted forged {name}");
        }
        for name in ["RActive", "Top"] {
            let mut data = fixture();
            set_bit(&mut data, name, 2, 0);
            set_bit(&mut data, name, 6, 1);
            assert!(run(data).is_err(), "accepted a {name} prefix hole preserving its count");
        }
        for id in [7, 19] {
            let mut data = fixture();
            let profile = rows::<4>(&data, "P", "n").iter().position(|row| row[0] == id).unwrap();
            data["P"][profile] = json!(31);
            assert!(run(data).is_err(), "accepted missing graph/root profile {id} even though it has no result row");
        }
        let data = generate_data::ic9_witness(people(), vec![[11, 13]],
            vec![], vec![], vec![], vec![], 7, 100).unwrap();
        let mut data = serde_json::to_value(data).unwrap();
        data["P"][0] = json!(31);
        assert!(run(data).is_err(), "accepted an absent isolated root with every graph endpoint still present");
        let mut data = fixture();
        data["VGap"][0] = json!(data["VGap"][0].as_u64().unwrap() + 1);
        assert!(run(data).is_err(), "accepted an unauthenticated dictionary gap");
    }

    #[test]
    fn ic9_authenticates_next_results_and_requires_graph_and_support_openings() {
        let mut data = fixture();
        let mut candidates = eligible_rows(&data);
        candidates.swap(3, 4);
        replace_results(&mut data, candidates);
        data["RGap"][3] = json!("60");
        assert!(data["RGap"].as_array().unwrap().iter().all(|gap| gap.as_str().unwrap().parse::<u128>().is_ok()));
        let changed = SOURCE.replace("prover NextResultKey = next(ResultKey,sentinel)", "prover NextResultKey = ResultKey+RGap");
        assert_ne!(changed, SOURCE);
        assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(739), |_, _| {}).is_err());
        let shift_line = changed.lines().position(|line| line.starts_with("sumcheck p_nkey.value")).unwrap() + 1;
        let error = protocol::run_with_mode(&changed, data, &mut StdRng::seed_from_u64(739), |_, _| {}, false).unwrap_err();
        assert!(error.starts_with(&format!("line {shift_line}:")),
            "forged bounded next-result gaps must fail shift authentication: {error}");
        for line in [
            "open C_G(p_ga.point) = pi_ga.value", "open C_K(p_count_k.point) = pi_count_k.value",
            "open C_Root(p_root.point) = pi_root.value", "open C_HGraph(p_hgraph.point) = pi_hgraph.value",
        ] {
            let changed = SOURCE.replace(line, "");
            assert_ne!(changed, SOURCE);
            assert!(protocol::run(&changed, fixture(), &mut StdRng::seed_from_u64(739), |_, _| {}).is_err(), "accepted missing {line}");
        }
    }

    #[test]
    fn ic9_rejects_invalid_graph_and_message_domains_but_allows_duplicate_profile_tuples() {
        for (persons, edges, query) in [
            (vec![], vec![], 7), (vec![[11, 1, 2]], vec![], 7),
            (vec![[7, 1, 2]], vec![[7, 11]], 7), (vec![[7, 1, 2]], vec![[11, 7]], 7),
            (vec![[7, 1, 2], [u64::MAX, 3, 4]], vec![], 7),
            (vec![[7, 1, 2]], vec![[7, u64::MAX]], 7), (vec![[7, 1, 2]], vec![], u64::MAX),
        ] {
            assert!(generate_data::ic9_witness(persons, edges, vec![], vec![], vec![], vec![], query, 100).is_err());
        }
        for (comments, posts, cc, pc) in [
            (vec![[1, 0, 1, 2], [1, 0, 2, 3]], vec![], vec![[1, 11]], vec![]),
            (vec![[1, 0, 1, 2]], vec![], vec![], vec![[1, 11]]),
            (vec![], vec![], vec![[999, 99]], vec![]),
        ] {
            assert!(generate_data::ic9_witness(people(), graph(), comments, posts, cc, pc, 7, 100).is_err());
        }
        let mut data = fixture();
        data["C"][0] = json!(999);
        assert!(run(data).is_err(), "accepted a dangling typed creator edge");
        let data = generate_data::ic9_witness(vec![[7, 70, 700], [11, 110, 1100], [11, 111, 1111]],
            vec![[7, 11]], vec![[1, 0, 10, 20]], vec![], vec![[1, 11]], vec![], 7, 100).unwrap();
        let mut data = serde_json::to_value(data).unwrap();
        assert_eq!(outputs(&data)[0][..3], [11, 110, 1100]);
        let mut candidates = eligible_rows(&data);
        candidates[0][1..3].copy_from_slice(&[111, 1111]);
        replace_results(&mut data, candidates);
        run(data).unwrap();
    }

    #[test]
    fn ic9_csv_and_repeatable_synthetic_inputs_obey_two_hops_and_strict_day_encoding() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!("zk_graphs_ic9_{}_{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&directory).unwrap();
        for (name, contents) in [
            ("person_0_0.csv", "id|firstName|lastName\n7|Root|R\n11|Mid|M\n17|Ada|图\n"),
            ("person_knows_person_0_0.csv", "Person.id|Person.id|creationDate\n11|7|unused\n17|11|unused\n"),
            ("comment.csv", "id|creationDate|locationIP|browserUsed|content|length\n1|2010-01-02T23:59:59.000+0000|x|y|hello|5\n"),
            ("post.csv", "id|imageFile|creationDate|locationIP|browserUsed|language|content|length\n1|图.png|2010-01-02T00:00:00.000+0000|x|y|en||0\n"),
            ("comment_hasCreator_person.csv", "Comment.id|Person.id\n1|17\n"),
            ("post_hasCreator_person.csv", "Post.id|Person.id\n1|17\n"),
        ] { fs::write(directory.join(name), contents).unwrap(); }
        let date = 2010 * 365 + 30 + 2;
        let at_cutoff = generate_data::ic9_from_file(&directory, 7, date);
        let after_cutoff = generate_data::ic9_from_file(&directory, 7, date + 1);
        fs::write(directory.join("person_knows_person_0_0.csv"), "Person.id|Person.id\n11|bad-id\n").unwrap();
        let malformed = generate_data::ic9_from_file(&directory, 7, date + 1);
        fs::remove_dir_all(&directory).unwrap();
        let encode = |text: &str| text.chars().enumerate().map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
        let excluded = serde_json::to_value(at_cutoff.unwrap()).unwrap();
        assert_eq!(excluded["result_count"], 0);
        run(excluded).unwrap();
        let included = serde_json::to_value(after_cutoff.unwrap()).unwrap();
        assert_eq!(outputs(&included), vec![
            [17, encode("Ada"), encode("图"), 1, encode("hello"), date],
            [17, encode("Ada"), encode("图"), 1, encode("图.png"), date],
        ]);
        run(included).unwrap();
        assert!(malformed.is_err());
        let synthetic = || serde_json::to_value(generate_data::ic9(
            2, 3, 3, Some(7), Some(736000), &mut StdRng::seed_from_u64(939),
        ).unwrap()).unwrap();
        let data = synthetic();
        assert_eq!(data, synthetic());
        assert_membership_matches_oracle(&data);
        run(data).unwrap();
    }
}
