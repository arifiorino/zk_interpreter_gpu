// Included in the compact multiply driver after its regular warmup checks.
// This is an untimed diagnostic. All measured proofs still use OsRng.
{
    if rep == 0 && std::env::var_os("HALO_CHECK_COMPACT").is_some() {
        use rand::SeedableRng;
        let paired_proof = |batch| {
            halo::bench_timer::set_row_limit(batch);
            let mut writer = Blake2bWrite::<_, _, Challenge255<_>>::init(vec![]);
            create_proof::<KZGCommitmentScheme<Bn256>, ProverSHPLONK<_>, _, _, _, _>(
                &params,
                &pk,
                std::slice::from_ref(&circuit),
                instances,
                rand::rngs::StdRng::seed_from_u64(0x48414c4f),
                &mut writer,
            )
            .expect("paired proof generation");
            let bytes = writer.finalize();
            halo::bench_timer::sync();
            let _ = halo::bench_timer::take_ms();
            let mut reader = Blake2bRead::<_, _, Challenge255<_>>::init(&bytes[..]);
            verify_proof::<KZGCommitmentScheme<Bn256>, VerifierSHPLONK<_>, _, _, _>(
                &params,
                pk.get_vk(),
                SingleStrategy::new(&params),
                instances,
                &mut reader,
            )
            .expect("paired proof verification");
            bytes
        };
        let resident = paired_proof(0);
        // Exercise 16 quotient batches and 4 MSM chunks at a smaller scale.
        let rows = (n >> 3).clamp(1 << 11, halo::bench_timer::ROW_LIMIT);
        let compact = paired_proof(rows);
        halo::bench_timer::set_row_limit(halo::bench_timer::ROW_LIMIT);
        assert_eq!(resident, compact, "resident and compact proofs differ");
        eprintln!(
            "{backend} k={k} matched two independently verified {}-byte proofs with {rows} rows per compact batch",
            compact.len()
        );
    }
}
