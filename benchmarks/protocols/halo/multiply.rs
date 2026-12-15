// Standalone one-proof benchmark shared by the upstream Halo2 and Axiom GPU crates.
use halo::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{
        create_proof, keygen_pk, keygen_vk, verify_proof, Advice, Circuit, Column,
        ConstraintSystem, Error, Fixed,
    },
    poly::Rotation,
    transcript::{Blake2bRead, Blake2bWrite, Challenge255},
};
#[cfg(feature = "bench-gpu")]
use halo::{
    halo2curves::bn256::{Bn256, Fr},
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::{ProverSHPLONK, VerifierSHPLONK},
        strategy::SingleStrategy,
    },
    transcript::{TranscriptReadBuffer, TranscriptWriterBuffer},
};
#[cfg(not(feature = "bench-gpu"))]
use halo::{
    pasta::{EqAffine, Fp as Fr},
    plonk::SingleVerifier,
    poly::commitment::Params,
};
#[cfg(feature = "bench-gpu")]
use halo2_axiom_gpu as halo;
#[cfg(not(feature = "bench-gpu"))]
use halo2_proofs as halo;
use rand_core::OsRng;
use std::time::Instant;

#[derive(Clone)]
struct Products<'a> {
    n: usize,
    witness: Option<&'a [[Fr; 3]]>,
}

fn public_output() -> bool {
    std::env::var_os("HALO_PUBLIC").is_some()
}

impl Circuit<Fr> for Products<'_> {
    type Config = ([Column<Advice>; 3], Column<Fixed>, Option<Column<Fixed>>);
    type FloorPlanner = SimpleFloorPlanner;
    #[cfg(feature = "bench-gpu")]
    type Params = ();

    fn without_witnesses(&self) -> Self {
        Self {
            n: self.n,
            witness: None,
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        let advice = [
            meta.advice_column(),
            meta.advice_column(),
            meta.advice_column(),
        ];
        let q = meta.fixed_column();
        meta.create_gate("pointwise multiply", |meta| {
            let [a, b, c] = advice.map(|col| meta.query_advice(col, Rotation::cur()));
            vec![meta.query_fixed(q, Rotation::cur()) * (a * b - c)]
        });
        let q_first = public_output().then(|| {
            let first = meta.fixed_column();
            let output = meta.instance_column();
            meta.create_gate("publish first product", |meta| {
                let c = meta.query_advice(advice[2], Rotation::cur());
                let public = meta.query_instance(output, Rotation::cur());
                vec![meta.query_fixed(first, Rotation::cur()) * (c - public)]
            });
            first
        });
        (advice, q, q_first)
    }

    fn synthesize(
        &self,
        (cols, q, q_first): Self::Config,
        mut layout: impl Layouter<Fr>,
    ) -> Result<(), Error> {
        layout.assign_region(
            || "pointwise multiply",
            |mut region| {
                if let Some(first) = q_first {
                    #[cfg(feature = "bench-gpu")]
                    region.assign_fixed(first, 0, Fr::from(1));
                    #[cfg(not(feature = "bench-gpu"))]
                    region.assign_fixed(|| "first", first, 0, || Value::known(Fr::from(1)))?;
                }
                for row in 0..self.n {
                    for (i, col) in cols.iter().enumerate() {
                        let val = self
                            .witness
                            .map_or_else(Value::unknown, |v| Value::known(v[row][i]));
                        #[cfg(feature = "bench-gpu")]
                        region.assign_advice(*col, row, val);
                        #[cfg(not(feature = "bench-gpu"))]
                        region.assign_advice(|| "value", *col, row, || val)?;
                    }
                    #[cfg(feature = "bench-gpu")]
                    region.assign_fixed(q, row, Fr::from(1));
                    #[cfg(not(feature = "bench-gpu"))]
                    region.assign_fixed(|| "active", q, row, || Value::known(Fr::from(1)))?;
                }
                Ok(())
            },
        )
    }
}

fn main() {
    let backend = match (cfg!(feature = "bench-gpu"), public_output()) {
        (true, false) => "halo_gpu",
        (true, true) => "halo_gpu_public",
        (false, false) => "halo_cpu",
        (false, true) => "halo_cpu_public",
    };
    for k in std::env::args()
        .skip(1)
        .map(|arg| arg.parse::<u32>().unwrap())
    {
        assert!((10..=26).contains(&k));
        let domain = k + 1; // Reserve the protocol's unusable blinding and boundary rows.
        let n = 1usize << k;
        eprintln!("{backend} k={k} setting up 2^{domain} rows");
        let setup = Instant::now();
        let inputs: Vec<[Fr; 3]> = (0..n as u64)
            .map(|i| {
                let a = Fr::from(1 + (17 * i + 3) % 65521);
                let b = Fr::from(1 + (31 * i + 7) % 65521);
                [a, b, a * b]
            })
            .collect();
        let circuit = Products {
            n,
            witness: Some(&inputs),
        };
        #[cfg(feature = "bench-gpu")]
        let params = rayon::ThreadPoolBuilder::new()
            .num_threads(24)
            .build()
            .unwrap()
            .install(|| ParamsKZG::<Bn256>::setup(domain, OsRng));
        // Allow other GPU benchmarks to run during the CPU-only SRS generation.
        #[cfg(feature = "bench-gpu")]
        let _gpu_guard = std::env::var_os("HALO_GPU_LOCK").map(|path| {
            eprintln!("{backend} k={k} parameters ready");
            let file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(path)
                .unwrap();
            file.lock().unwrap();
            file
        });
        #[cfg(not(feature = "bench-gpu"))]
        let params: Params<EqAffine> = match std::env::var("HALO_SETUP_THREADS") {
            Ok(n) => rayon::ThreadPoolBuilder::new()
                .num_threads(n.parse().unwrap())
                .build()
                .unwrap()
                .install(|| Params::new(domain)),
            Err(_) => Params::new(domain),
        };
        let empty = circuit.without_witnesses();
        let vk = keygen_vk(&params, &empty).expect("keygen_vk");
        let pk = keygen_pk(&params, vk, &empty).expect("keygen_pk");
        let output = [inputs[0][2]];
        let instances: &[&[&[Fr]]] = if public_output() {
            &[&[&output]]
        } else {
            &[&[]]
        };
        eprintln!(
            "{backend} k={k} setup {:.3}s",
            setup.elapsed().as_secs_f64()
        );
        let trials = std::env::var("TRIALS").map_or(3, |n| n.parse::<usize>().unwrap());
        assert!(trials > 0);
        for rep in 0..=trials {
            halo::bench_timer::sync();
            let start = Instant::now();
            let mut writer = Blake2bWrite::<_, _, Challenge255<_>>::init(vec![]);
            #[cfg(feature = "bench-gpu")]
            create_proof::<KZGCommitmentScheme<Bn256>, ProverSHPLONK<_>, _, _, _, _>(
                &params,
                &pk,
                std::slice::from_ref(&circuit),
                instances,
                OsRng,
                &mut writer,
            )
            .expect("create_proof");
            #[cfg(not(feature = "bench-gpu"))]
            create_proof(
                &params,
                &pk,
                std::slice::from_ref(&circuit),
                instances,
                OsRng,
                &mut writer,
            )
            .expect("create_proof");
            let proof = writer.finalize();
            halo::bench_timer::sync();
            let total = start.elapsed().as_secs_f64() * 1000.;
            let quotient = halo::bench_timer::take_ms();
            assert!(quotient > 0. && quotient < total);
            let mut reader = Blake2bRead::<_, _, Challenge255<_>>::init(&proof[..]);
            #[cfg(feature = "bench-gpu")]
            verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<_>, _, _, _>(
                &params,
                pk.get_vk(),
                SingleStrategy::new(&params),
                instances,
                &mut reader,
            )
            .expect("verify_proof");
            #[cfg(feature = "bench-gpu")]
            if rep == 0 && public_output() {
                let wrong = [output[0] + Fr::from(1)];
                let mut reader = Blake2bRead::<_, _, Challenge255<_>>::init(&proof[..]);
                assert!(
                    verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<_>, _, _, _>(
                        &params,
                        pk.get_vk(),
                        SingleStrategy::new(&params),
                        &[&[&wrong]],
                        &mut reader
                    )
                    .is_err()
                );
                eprintln!("{backend} k={k} rejected wrong public output");
            }
            #[cfg(not(feature = "bench-gpu"))]
            verify_proof(
                &params,
                pk.get_vk(),
                SingleVerifier::new(&params),
                instances,
                &mut reader,
            )
            .expect("verify_proof");
            eprintln!("{backend} k={k} rep={rep} verified {} bytes proof {total:.3} ms, quotient {quotient:.3} ms",proof.len());
            if rep > 0 {
                println!("{backend},proof,{k},{domain},{rep},{total:.6}");
                println!("{backend},quotient,{k},{domain},{rep},{quotient:.6}");
            }
        }
    }
}
