// Included in plonk/evaluation.rs of the disposable compact build.
// Only the public or private single-circuit Products benchmark reaches here.
// Keep both actual fixed columns for the public circuit. l0, l_last and
// l_active_row only enter lookup and permutation constraints, absent here.
fn compact_h<C: CurveAffine>(
    evaluator: &Evaluator<C>,
    pk: &GpuProvingKey<'_, C>,
    advice: &[Polynomial<C::ScalarExt, Coeff, Device>],
    instance: &[Polynomial<C::ScalarExt, Coeff, Device>],
    challenges: &[C::ScalarExt],
    y: C::ScalarExt,
) -> Result<crate::poly::MaybeDevice<C::ScalarExt, ExtendedLagrangeCoeff>, crate::plonk::GpuError>
where
    C::ScalarExt: WithSmallOrderMulGroup<3>,
{
    assert!(pk.cs.lookups.is_empty() && pk.cs.permutation.columns.is_empty());
    assert_eq!(pk.cs_degree, 3);
    assert_eq!(advice.len(), 3);
    assert!(instance.len() <= 1);
    let fixed = pk.fixed_polys_device().expect("fixed coefficients unavailable");
    assert_eq!(fixed.len(), 1 + instance.len());
    let domain = &pk.domain;
    let n = 1usize << domain.k();
    let factors = domain.extended_len() / n;
    assert_eq!(factors, 2);
    let mut omega = C::ScalarExt::ONE;
    let mut parts = Vec::with_capacity(factors);
    let inputs: Vec<_> = fixed.iter().chain(advice).chain(instance).collect();
    for _ in 0..factors {
        // Same coset transforms and rule evaluator as evaluate_h_inner.
        let transformed: Vec<_> = domain
            .coeff_to_extended_part_many_device_device_inputs(inputs.clone(), omega)?
            .into_iter()
            .map(Polynomial::<C::ScalarExt, LagrangeCoeff, Device>::from_device)
            .collect();
        let (fixed_part, rest) = transformed.split_at(fixed.len());
        let (advice_part, instance_part) = rest.split_at(advice.len());
        let mut pool = ColumnPool::<C::ScalarExt>::new(n);
        pool.try_init_device(Some(fixed_part), &[], advice_part, instance_part)?;
        let values = quotient_device(evaluator, n, &pool, challenges, 1, y, None)?;
        parts.push(crate::poly::MaybeDevice::Device(Polynomial::from_device(values)));
        omega *= domain.get_extended_omega();
    }
    domain.extended_from_lagrange_vec_device(parts)
}
