// CPU references using the pinned upstream Halo2 implementation on Vesta and Fp.
use ff::{Field, PrimeField};
use group::{Curve, Group};
use halo2_proofs::{
    arithmetic::{best_fft, best_multiexp},
    pasta::{Eq as Vesta, EqAffine, Fp},
};
use rayon::prelude::*;
use std::time::Instant;

// Same 32-byte little-endian scalars as ../primitives/scalars.h. They also fit Pasta Fp.
fn scalar(i: u64) -> Fp {
    let mut limbs = [0u64; 4];
    for (j, x) in limbs.iter_mut().enumerate() {
        let z = (4 * i + j as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        *x = z ^ (z >> 31);
    }
    limbs[3] = (limbs[3] & 0xffffffff) | (((limbs[3] >> 32) % 0x30644e72) << 32);
    Fp::from_raw(limbs)
}

fn msm(k: u32) {
    let n = 1usize << k;
    let g = Vesta::generator();
    let mut p = Vesta::identity();
    let projective: Vec<_> = (0..n)
        .map(|_| {
            p += g;
            p
        })
        .collect();
    let mut bases = vec![EqAffine::default(); n];
    Vesta::batch_normalize(&projective, &mut bases);
    drop(projective);
    let scalars: Vec<_> = (0..n as u64).map(scalar).collect();
    let sum = scalars
        .iter()
        .enumerate()
        .fold(Fp::zero(), |a, (i, s)| a + *s * Fp::from(i as u64 + 1));
    let expected = g * sum;
    for rep in 0..=5 {
        let start = Instant::now();
        let result = best_multiexp(&scalars, &bases);
        let dt = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(result, expected);
        if rep > 0 {
            println!("halo_cpu,msm,{k},{k},{rep},{dt:.6}");
        }
    }
    eprintln!("halo_cpu Vesta MSM k={k} verified");
}

fn ntt(k: u32) {
    let n = 1usize << k;
    let mut w = Fp::root_of_unity();
    for _ in k..Fp::S {
        w = w.square();
    }
    let inv_w = w.invert().unwrap();
    let inv_n = Fp::from(n as u64).invert().unwrap();
    let input: Vec<_> = (0..n as u64)
        .map(|i| Fp::from(1 + (17 * i + 3) % 65521))
        .collect();
    let dc = input.iter().fold(Fp::zero(), |a, b| a + b);
    for rep in 0..=5 {
        let mut values = input.clone();
        let start = Instant::now();
        best_fft(&mut values, w, k);
        let dt = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(values[0], dc);
        best_fft(&mut values, inv_w, k);
        assert!(values.iter().zip(&input).all(|(a, b)| *a * inv_n == *b));
        if rep > 0 {
            println!("halo_cpu,ntt,{k},{k},{rep},{dt:.6}");
        }
    }
    eprintln!("halo_cpu Pasta Fp forward NTT k={k} verified");
}

fn pointwise(k: u32, op: &str) {
    let n = 1usize << k;
    let table = |a, b| {
        (0..n as u64)
            .map(|i| Fp::from(1u64 + (a * i + b) % 65521u64))
            .collect::<Vec<_>>()
    };
    let a = table(17u64, 3u64);
    let b = table(31u64, 7u64);
    let c: Vec<_> = a.iter().zip(&b).map(|(x, y)| *x * y).collect();
    let mut out = vec![Fp::zero(); n];
    if op == "mul" {
        for rep in 0..=5 {
            let start = Instant::now();
            out.par_iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = a[i] * b[i]);
            let dt = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(out, c);
            if rep > 0 {
                println!("halo_cpu,{op},{k},{k},{rep},{dt:.6}");
            }
        }
    } else {
        // Same bare H = (A*B-C)/(X^n-1) as the two BN254 CUDA adapters.
        // Shift to tD with t^n=-1 and absorb inverse FFT scaling into the shifts.
        let mut t = Fp::root_of_unity();
        for _ in (k + 1)..Fp::S {
            t = t.square();
        }
        let w = t.square();
        let inv_w = w.invert().unwrap();
        let inv_n = Fp::from(n as u64).invert().unwrap();
        let inv_z = (-Fp::from(2)).invert().unwrap();
        let shifts = |t: Fp| {
            (0..n)
                .scan(inv_n, |x, _| {
                    let curr = *x;
                    *x *= t;
                    Some(curr)
                })
                .collect::<Vec<_>>()
        };
        let shift = shifts(t);
        let unshift = shifts(t.invert().unwrap());
        let mean = |x: &[Fp]| x.iter().fold(Fp::zero(), |s, v| s + v) * inv_n;
        let h0 = mean(&c) - mean(&a) * mean(&b);
        let ifft = |v: &mut [Fp], scale: &[Fp]| {
            best_fft(v, inv_w, k);
            v.par_iter_mut().zip(scale).for_each(|(x, r)| *x *= r);
        };
        let mut reference = Vec::new();
        for rep in 0..=5 {
            let mut x = a.clone();
            let mut y = b.clone();
            let mut z = c.clone();
            let start = Instant::now();
            for v in [&mut x, &mut y, &mut z] {
                ifft(v, &shift);
                best_fft(v, w, k);
            }
            out.par_iter_mut()
                .enumerate()
                .for_each(|(i, h)| *h = (x[i] * y[i] - z[i]) * inv_z);
            ifft(&mut out, &unshift);
            let dt = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(out[0], h0);
            assert_eq!(out[n - 1], Fp::zero());
            if rep == 0 {
                reference = out.clone();
            } else {
                assert_eq!(out, reference);
                println!("halo_cpu,{op},{k},{k},{rep},{dt:.6}");
            }
        }
    }
    eprintln!("halo_cpu Pasta Fp {op} k={k} verified");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let op = args.next().expect("msm, ntt, mul or bare_quotient");
    for k in args.map(|s| s.parse::<u32>().unwrap()) {
        assert!((10..=22).contains(&k));
        match op.as_str() {
            "ntt" => ntt(k),
            "msm" => msm(k),
            "mul" | "bare_quotient" => pointwise(k, &op),
            _ => panic!("unknown operation"),
        }
    }
}
