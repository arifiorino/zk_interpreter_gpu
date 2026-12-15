// Check the Groth16 pairing equation on the host using an independent
// BN254 implementation. The benchmark has no public QAP variables and the
// constant wire has zero coefficients. These keys are for testing only.
use halo2curves_axiom::{
    bn256::{pairing, Fq, Fq2, Fr, G1Affine, G2Affine, G1, G2},
    ff::PrimeField,
    group::{cofactor::CofactorGroup, Curve},
    CurveAffine,
};
use std::{
    collections::BTreeSet,
    io::{self, BufRead},
};

fn scalar(i: u64) -> Fr {
    let mut limbs = [0u64; 4];
    for (j, limb) in limbs.iter_mut().enumerate() {
        let z = (4 * i + j as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        *limb = z ^ (z >> 31);
    }
    limbs[3] = (limbs[3] & 0xffffffff) | (((limbs[3] >> 32) % 0x30644e72) << 32);
    Fr::from_raw(limbs)
}

fn fq(hex: &str) -> Fq {
    assert_eq!(hex.len(), 64);
    let mut bytes = [0u8; 32];
    for (i, b) in bytes.iter_mut().rev().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    Fq::from_repr(bytes).unwrap()
}

fn main() {
    let alpha = (G1::generator() * scalar(1001)).to_affine();
    let beta = (G2::generator() * scalar(1002)).to_affine();
    let delta = (G2::generator() * scalar(1003)).to_affine();
    let fixed = pairing(&alpha, &beta);
    let mut seen = BTreeSet::new();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        if !line.starts_with("points ") {
            continue;
        }
        let cols: Vec<_> = line.split_whitespace().collect();
        assert_eq!(cols.len(), 11);
        let k = cols[1].parse::<u32>().unwrap();
        let rep = cols[2].parse::<u32>().unwrap();
        assert!(seen.insert((k, rep)), "duplicate proof");
        let p = |i| fq(cols[i]);
        let a = G1Affine::from_xy(p(3), p(4)).unwrap();
        let b = G2Affine::from_xy(Fq2 { c0: p(5), c1: p(6) }, Fq2 { c0: p(7), c1: p(8) }).unwrap();
        let c = G1Affine::from_xy(p(9), p(10)).unwrap();
        assert!(bool::from(G2::from(b).is_torsion_free()));
        assert_eq!(
            pairing(&a, &b),
            fixed + pairing(&c, &delta),
            "bad Groth16 pairing"
        );
        println!("cuZK 2^{k} rep {rep} pairing verified");
    }
    let max_k = std::env::args().nth(1).map_or(22, |s| s.parse().unwrap());
    let min_k = std::env::args().nth(2).map_or(10, |s| s.parse().unwrap());
    let trials = std::env::args().nth(3).map_or(3, |s| s.parse().unwrap());
    assert!((10..=26).contains(&max_k) && (10..=max_k).contains(&min_k));
    assert_eq!((max_k - min_k) % 2, 0);
    let expected = (min_k..=max_k)
        .step_by(2)
        .flat_map(|k| (0..=trials).map(move |r| (k, r)))
        .collect();
    assert_eq!(seen, expected, "incomplete proof set");
}
