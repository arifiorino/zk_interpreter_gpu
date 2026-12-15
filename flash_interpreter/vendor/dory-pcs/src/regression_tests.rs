//! Local regression coverage for the vendored upstream protocol.
use super::*;
use crate::backends::arkworks::{
    ArkDoryProof, ArkFr, ArkworksPolynomial, Blake2bTranscript, G1Routines, G2Routines, BN254,
};
use crate::primitives::arithmetic::{Field, Group};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};

fn polynomial(n: usize) -> ArkworksPolynomial {
    ArkworksPolynomial::new(
        (0..1 << n)
            .map(|i| ArkFr::from_u64((i * i + 3 * i + 7) as u64))
            .collect(),
    )
}

fn check(
    commitment: <BN254 as primitives::arithmetic::PairingCurve>::GT,
    point: &[ArkFr],
    proof: &ArkDoryProof,
    setup: &VerifierSetup<BN254>,
) -> bool {
    let mut transcript = Blake2bTranscript::new(b"vendored-dory-test");
    verify::<_, BN254, G1Routines, G2Routines, _>(
        commitment,
        ArkFr::zero(),
        point,
        proof,
        setup.clone(),
        &mut transcript,
    )
    .is_ok()
}

#[test]
fn hidden_openings_bind_points_and_survive_serialization_for_odd_and_even_shapes() {
    let prover = ProverSetup::<BN254>::new(6);
    let verifier = prover.to_verifier_setup();
    for n in 0..=6 {
        let poly = polynomial(n);
        let (nu, sigma) = (n / 2, n.div_ceil(2));
        let (commitment, rows, blind) = poly
            .commit::<BN254, ZK, G1Routines>(nu, sigma, &prover)
            .unwrap();
        let point = (0..n)
            .map(|i| ArkFr::from_u64(i as u64 + 2))
            .collect::<Vec<_>>();
        let mut transcript = Blake2bTranscript::new(b"vendored-dory-test");
        let (proof, r_y) = prove::<_, BN254, G1Routines, G2Routines, _, _, ZK>(
            &poly,
            &point,
            rows,
            blind,
            nu,
            sigma,
            &prover,
            &mut transcript,
        )
        .unwrap();
        assert!(proof.final_message.is_none());
        assert_eq!(
            proof.y_com.unwrap(),
            prover.g1_vec[0].scale(&poly.evaluate(&point)) + prover.h1.scale(&r_y.unwrap())
        );
        assert!(check(commitment, &point, &proof, &verifier));
        let mut bytes = Vec::new();
        proof.serialize_compressed(&mut bytes).unwrap();
        let restored = ArkDoryProof::deserialize_compressed(bytes.as_slice()).unwrap();
        assert_eq!(proof, restored);
        assert!(check(commitment, &point, &restored, &verifier));
        if n > 0 {
            let mut other_point = point.clone();
            other_point[0] = other_point[0] + ArkFr::one();
            assert!(!check(commitment, &other_point, &proof, &verifier));
        }
    }
}

#[test]
fn hidden_openings_reject_changed_commitments_and_every_message_family() {
    let prover = ProverSetup::<BN254>::new(4);
    let verifier = prover.to_verifier_setup();
    let poly = polynomial(4);
    let (commitment, rows, blind) = poly.commit::<BN254, ZK, G1Routines>(2, 2, &prover).unwrap();
    let point = vec![ArkFr::from_u64(3); 4];
    let mut transcript = Blake2bTranscript::new(b"vendored-dory-test");
    let (proof, _) = prove::<_, BN254, G1Routines, G2Routines, _, _, ZK>(
        &poly,
        &point,
        rows,
        blind,
        2,
        2,
        &prover,
        &mut transcript,
    )
    .unwrap();
    assert!(!check(commitment + prover.ht, &point, &proof, &verifier));
    for family in 0..9 {
        let mut bad = proof.clone();
        match family {
            0 => bad.y_com = Some(bad.y_com.unwrap() + prover.h1),
            1 => bad.e2 = Some(bad.e2.unwrap() + prover.h2),
            2 => bad.vmv_message.c = bad.vmv_message.c + prover.ht,
            3 => bad.first_messages[0].d1_left = bad.first_messages[0].d1_left + prover.ht,
            4 => bad.second_messages[0].e1_plus = bad.second_messages[0].e1_plus + prover.h1,
            5 => {
                bad.sigma1_proof.as_mut().unwrap().z1 =
                    bad.sigma1_proof.as_ref().unwrap().z1 + ArkFr::one()
            }
            6 => {
                bad.sigma2_proof.as_mut().unwrap().z1 =
                    bad.sigma2_proof.as_ref().unwrap().z1 + ArkFr::one()
            }
            7 => {
                bad.scalar_product_proof.as_mut().unwrap().r1 =
                    bad.scalar_product_proof.as_ref().unwrap().r1 + ArkFr::one()
            }
            _ => {
                bad.first_messages.pop();
            }
        }
        assert!(
            !check(commitment, &point, &bad, &verifier),
            "accepted tampered family {family}"
        );
    }
}

#[test]
fn transparent_openings_verify_homomorphic_combinations_and_reject_wrong_values() {
    let prover = ProverSetup::<BN254>::new(4);
    let verifier = prover.to_verifier_setup();
    let left = polynomial(4);
    let right = ArkworksPolynomial::new((0..16).map(|i| ArkFr::from_u64(i + 11)).collect());
    let combined = ArkworksPolynomial::new(
        (0..16)
            .map(|i| ArkFr::from_u64(3 * (i * i + 3 * i + 7) + 5 * (i + 11)))
            .collect(),
    );
    let (c1, rows1, _) = left
        .commit::<BN254, Transparent, G1Routines>(2, 2, &prover)
        .unwrap();
    let (c2, rows2, _) = right
        .commit::<BN254, Transparent, G1Routines>(2, 2, &prover)
        .unwrap();
    let a = ArkFr::from_u64(3);
    let b = ArkFr::from_u64(5);
    let commitment = c1.scale(&a) + c2.scale(&b);
    let rows = rows1
        .iter()
        .zip(&rows2)
        .map(|(x, y)| x.scale(&a) + y.scale(&b))
        .collect();
    let point = vec![ArkFr::from_u64(2); 4];
    let mut transcript = Blake2bTranscript::new(b"vendored-dory-test");
    let (proof, blind) = prove::<_, BN254, G1Routines, G2Routines, _, _, Transparent>(
        &combined,
        &point,
        rows,
        ArkFr::zero(),
        2,
        2,
        &prover,
        &mut transcript,
    )
    .unwrap();
    assert!(blind.is_none());
    for wrong in [false, true] {
        let value = combined.evaluate(&point) + if wrong { ArkFr::one() } else { ArkFr::zero() };
        let mut transcript = Blake2bTranscript::new(b"vendored-dory-test");
        let valid = verify::<_, BN254, G1Routines, G2Routines, _>(
            commitment,
            value,
            &point,
            &proof,
            verifier.clone(),
            &mut transcript,
        )
        .is_ok();
        assert_eq!(valid, !wrong);
    }
}
