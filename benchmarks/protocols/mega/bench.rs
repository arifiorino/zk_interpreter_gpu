use anyhow::Result;
use boojum::field::goldilocks::GoldilocksField as GPU;
use boojum_cuda::{
    context::Context,
    ntt::batch_ntt_out_of_place,
    ops_simple::{mul, mul_into_x, mul_sub},
};
use cudart::device::{device_synchronize, set_device};
use cudart::memory::{memory_copy, DeviceAllocation};
use cudart::stream::CudaStream;
use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use plonky2::field::types::{Field, PrimeField64};
use plonky2::gates::noop::NoopGate;
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::CircuitConfig;
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use std::time::Instant;

fn f(i: usize) -> u64 {
    1 + ((17 * i + 3) % 65521) as u64
}
fn g(i: usize) -> u64 {
    1 + ((31 * i + 7) % 65521) as u64
}

fn prove(k: u32, reps: usize) -> Result<()> {
    let n = 1usize << k;
    let inputs: Vec<_> = (0..n)
        .flat_map(|i| [F::from_canonical_u64(f(i)), F::from_canonical_u64(g(i))])
        .collect();
    for rep in 0..=reps {
        // The native prover releases witness buffers after replay. Each proof
        // gets an independent setup, excluded from its synchronized timer.
        let config = CircuitConfig::standard_recursion_config();
        let per_row = config.num_routed_wires / 4;
        let mut builder = CircuitBuilder::<F, 2>::new(config);
        let targets = builder.add_virtual_targets(2 * n);
        for pair in targets.chunks_exact(2) {
            // Distinct witness targets prevent multiplication deduplication.
            // ArithmeticGate generates and constrains the output wire.
            let z = builder.mul(pair[0], pair[1]);
            // Empty public inputs failed GPU proof verification. Expose
            // exactly one result so the verifier also checks its value.
            if targets[0] == pair[0] {
                builder.register_public_input(z)
            }
        }
        assert_eq!(builder.num_gates(), n.div_ceil(per_row));
        // The bit-reversal CUDA kernel works on 32x32 tiles and computes
        // log_n - 10 as unsigned. Require a padded domain of at least 1024.
        while builder.num_gates() <= 512 {
            builder.add_gate(NoopGate, vec![]);
        }
        let mut data = builder.build_gpu::<PoseidonGoldilocksConfig>(&targets, [0; 4]);
        let domain = data.common.degree_bits();
        device_synchronize()?;
        let start = Instant::now();
        let proof = data.prove(&inputs)?;
        device_synchronize()?;
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        let quotient = plonky2::integration::quotient_elapsed_ms();
        assert!(quotient > 0.0 && quotient <= elapsed);
        assert_eq!(
            proof.public_inputs,
            vec![F::from_canonical_u64(f(0) * g(0))]
        );
        data.verify(proof)?;
        eprintln!("MegaZK verified 2^{k} products on domain 2^{domain}, rep {rep}");
        if rep > 0 {
            println!("mega,proof,{k},{domain},{rep},{elapsed:.6}");
            println!("mega,quotient,{k},{domain},{rep},{quotient:.6}");
        }
    }
    Ok(())
}

type Buffer = DeviceAllocation<GPU>;

fn upload(values: &[GPU]) -> Result<Buffer> {
    let mut buffer = Buffer::alloc(values.len())?;
    memory_copy(&mut buffer, values)?;
    Ok(buffer)
}

fn encode(x: F) -> GPU {
    GPU::from_nonreduced_u64(x.to_canonical_u64())
}

fn measure(
    op: &str,
    k: u32,
    reps: usize,
    expected: &[F],
    mut run: impl FnMut(&mut Buffer, &mut [GPU]) -> Result<()>,
) -> Result<()> {
    let n = 1usize << k;
    assert_eq!(n, expected.len());
    let mut actual = vec![encode(F::ZERO); n];
    let mut output = Buffer::alloc(n)?;
    for rep in 0..=reps {
        device_synchronize()?;
        let start = Instant::now();
        run(&mut output, &mut actual)?;
        device_synchronize()?;
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        if op != "ntt_host" {
            memory_copy(&mut actual, &output)?;
        }
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.to_reduced_u64(), b.to_canonical_u64());
        }
        if rep > 0 {
            println!("mega,{op},{k},{k},{rep},{elapsed:.6}");
        }
    }
    eprintln!("MegaZK verified 2^{k} {op} against CPU");
    Ok(())
}

fn primitives(k: u32, reps: usize) -> Result<()> {
    let n = 1usize << k;
    let ctx = Context::create(12, 12)?;
    let stream = CudaStream::default();
    let transform = |input: &mut Buffer, output: &mut Buffer, inverse| {
        batch_ntt_out_of_place(
            input, output, k, 1, 0, 0, n as u32, n as u32, false, inverse, 0, 0, &stream,
        )
    };
    let a: Vec<_> = (0..n).map(|i| F::from_canonical_u64(f(i))).collect();
    let b: Vec<_> = (0..n).map(|i| F::from_canonical_u64(g(i))).collect();
    let c: Vec<_> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
    let host: Vec<_> = a.iter().copied().map(encode).collect();
    let mut x = upload(&host)?;
    let mut y = upload(&b.iter().copied().map(encode).collect::<Vec<_>>())?;
    let mut z = upload(&c.iter().copied().map(encode).collect::<Vec<_>>())?;

    measure("mul", k, reps, &c, |out, _| Ok(mul(&x, &y, out, &stream)?))?;
    let expected = PolynomialCoeffs::new(a.clone()).fft().values;
    measure("ntt", k, reps, &expected, |out, _| {
        Ok(transform(&mut x, out, false)?)
    })?;
    measure("ntt_host", k, reps, &expected, |out, actual| {
        memory_copy(&mut x, &host)?;
        transform(&mut x, out, false)?;
        memory_copy(actual, out)?;
        Ok(())
    })?;

    // On t*D with t of order 2n, X^n-1 equals -2. Precompute both
    // coefficient twists, then use the same seven transforms as BN254.
    let t = F::primitive_root_of_unity(k as usize + 1);
    let shift = upload(&t.powers().take(n).map(encode).collect::<Vec<_>>())?;
    let unshift = upload(&t.inverse().powers().take(n).map(encode).collect::<Vec<_>>())?;
    let inv_z = upload(&[encode((-F::TWO).inverse())])?;
    let mut tmp = Buffer::alloc(n)?;
    let mut ax = Buffer::alloc(n)?;
    let mut by = Buffer::alloc(n)?;
    let mut cz = Buffer::alloc(n)?;

    // Independent CPU check. C is (A*B) mod (X^n-1), so the upper
    // n coefficients of the ordinary product equal the quotient.
    let product = &PolynomialValues::new(a).ifft() * &PolynomialValues::new(b).ifft();
    measure("bare_quotient", k, reps, &product.coeffs[n..], |out, _| {
        for (input, coset) in [(&mut x, &mut ax), (&mut y, &mut by), (&mut z, &mut cz)] {
            transform(input, &mut tmp, true)?;
            mul_into_x(&mut tmp, &shift, &stream)?;
            transform(&mut tmp, coset, false)?;
        }
        mul_sub(&ax, &by, &cz, out, &stream)?;
        mul_into_x(out, &inv_z, &stream)?;
        transform(out, &mut tmp, true)?;
        mul(&tmp, &unshift, out, &stream)?;
        Ok(())
    })?;
    ctx.destroy()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let reps = args[2].parse()?;
    set_device(0)?;
    for arg in &args[3..] {
        let k = arg.parse()?;
        match args[1].as_str() {
            "proof" => prove(k, reps)?,
            "primitives" => primitives(k, reps)?,
            _ => anyhow::bail!("expected proof or primitives"),
        }
    }
    Ok(())
}
