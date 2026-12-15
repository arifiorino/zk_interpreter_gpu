// One end-to-end Proof of SQL projection over a committed table.
// benchmark_accessor.rs is copied unmodified from proof-of-sql-benches.
mod benchmark_accessor;
use benchmark_accessor::BenchmarkAccessor;
use nova_snark::{
    provider::hyperkzg::{CommitmentEngine, CommitmentKey, EvaluationEngine},
    traits::{commitment::CommitmentEngineTrait, evaluation::EvaluationEngineTrait},
};
use proof_of_sql::{
    base::database::{
        Column, ColumnField, ColumnRef, ColumnType, OwnedColumn, OwnedTable, TableRef,
    },
    proof_primitive::hyperkzg::{
        nova_commitment_key_to_hyperkzg_public_setup, BNScalar, HyperKZGCommitment,
        HyperKZGCommitmentEvaluationProof, HyperKZGEngine,
    },
    sql::{
        proof::VerifiableQueryResult,
        proof_exprs::{AliasedDynProofExpr, DynProofExpr},
        proof_plans::DynProofPlan,
    },
};
use std::{
    fs::OpenOptions,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[link(name = "cudart")]
extern "C" {
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetDeviceCount(n: *mut i32) -> i32;
}

fn sync() {
    assert_eq!(unsafe { cudaDeviceSynchronize() }, 0);
}

fn row_count(k: usize) -> usize {
    assert!(k >= 10, "expected a log2 size of at least 10");
    let n = u32::try_from(k)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .expect("log2 size is too large for this machine");
    // Budget for the SRS, host-side multilinear polynomials, prover scratch
    // and query results. This estimate also bounds the integer input formula.
    let estimate = n.checked_mul(2048).expect("host memory estimate overflow");
    let available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            let field = info
                .lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))?;
            field.split_whitespace().next()?.parse::<usize>().ok()
        })
        .and_then(|kib| kib.checked_mul(1024));
    if let Some(bytes) = available {
        assert!(
            estimate <= bytes,
            "2^{k} rows need an estimated {} MiB of host RAM, only {} MiB available",
            estimate >> 20,
            bytes >> 20
        );
    }
    n
}

fn run(k: usize, reps: usize, first_only: bool) {
    let (label, implementation) = if first_only {
        ("SQL LIMIT 1", "sql_first")
    } else {
        ("SQL", "sql")
    };
    let n = row_count(k);
    let setup_start = Instant::now();
    let ck: CommitmentKey<HyperKZGEngine> = CommitmentEngine::setup(b"bench", n);
    let (_, vk) = EvaluationEngine::setup(&ck);
    let srs = nova_commitment_key_to_hyperkzg_public_setup(&ck);
    let setup = srs.as_slice();
    drop(ck);
    let a: Vec<_> = (0..n as i64).map(|i| 1 + (17 * i + 3) % 65521).collect();
    let b: Vec<_> = (0..n as i64).map(|i| 1 + (31 * i + 7) % 65521).collect();
    let table = TableRef::new("sxt", "products");
    let col = |name: &str| {
        DynProofExpr::new_column(ColumnRef::new(
            table.clone(),
            name.into(),
            ColumnType::BigInt,
        ))
    };
    let plan = DynProofPlan::new_projection(
        vec![AliasedDynProofExpr {
            expr: DynProofExpr::try_new_multiply(col("a"), col("b")).unwrap(),
            alias: "c".into(),
        }],
        DynProofPlan::new_table(
            table.clone(),
            vec![
                ColumnField::new("a".into(), ColumnType::BigInt),
                ColumnField::new("b".into(), ColumnType::BigInt),
            ],
        ),
    );

    // SliceExec invokes the entire child projection for all n rows in both
    // rounds, then proves that the filter selects the first product.
    // Building the plan directly prevents a LIMIT pushdown optimization.
    let (plan, public_rows) = if first_only {
        (DynProofPlan::new_slice(plan, 0, Some(1)), 1)
    } else {
        (plan, n)
    };

    // CPU-only setup can proceed while another benchmark holds the GPU.
    eprintln!(
        "{label} 2^{k} setup took {:.3}s",
        setup_start.elapsed().as_secs_f64()
    );
    let _guard = std::env::var_os("GPU_LOCK").map(|path| {
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .unwrap();
        file.lock().unwrap();
        file
    });
    let mut devices = 0;
    assert_eq!(unsafe { cudaGetDeviceCount(&mut devices) }, 0);
    assert_eq!(devices, 1);
    blitzar::compute::init_backend();
    let mut accessor = BenchmarkAccessor::<HyperKZGCommitment>::default();
    accessor.insert_table(
        table,
        &[
            ("a".into(), Column::BigInt(&a)),
            ("b".into(), Column::BigInt(&b)),
        ],
        &setup,
    );
    for rep in 0..=reps {
        sync();
        let started_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros();
        let start = Instant::now();
        let proof = VerifiableQueryResult::<HyperKZGCommitmentEvaluationProof>::new(
            &plan,
            &accessor,
            &setup,
            &[],
        )
        .unwrap();
        sync();
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let finished_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros();
        eprintln!("window,{implementation},{k},{rep},{started_us},{finished_us}");
        if rep == 0 {
            // Change one result in the public product vector while keeping the proof.
            let mut invalid = proof.clone();
            let mut columns = invalid.result.into_inner();
            let OwnedColumn::Decimal75(_, _, products) = columns.values_mut().next().unwrap()
            else {
                panic!("expected multiplication output")
            };
            products[0] = BNScalar::from(33_i64);
            invalid.result = OwnedTable::try_new(columns).unwrap();
            assert!(invalid.verify(&plan, &accessor, &&vk, &[]).is_err());
            eprintln!("{label} 2^{k} rejected wrong first product");
        }
        let result = proof.verify(&plan, &accessor, &&vk, &[]).unwrap().table;
        assert_eq!(result.num_columns(), 1);
        assert_eq!(result.num_rows(), public_rows);
        let OwnedColumn::Decimal75(_, 0, products) = result.column_by_index(0).unwrap() else {
            panic!("expected exact decimal result")
        };
        for (i, p) in products.iter().enumerate() {
            assert_eq!(*p, BNScalar::from(a[i] * b[i]));
        }
        eprintln!("{label} 2^{k} rep {rep} verified query result with {public_rows} public values, proof {ms:.6} ms");
        if rep > 0 {
            println!("{implementation},proof,{k},{k},{rep},{ms:.6}");
        }
    }
}
fn main() {
    let mut args = std::env::args().skip(1);
    let first_only = match args.next().as_deref() {
        Some("all") => false,
        Some("first") => true,
        _ => panic!("expected all or first, reps and log2 sizes"),
    };
    let reps = args.next().unwrap().parse().unwrap();
    for k in args {
        run(k.parse().unwrap(), reps, first_only);
    }
}
