//! Shape-only witnesses for the explicitly non-validating verifier benchmark.
//! These placeholders must never enter the normal proving path.
use super::{Context, Data, Expr, Linear, Polynomial, Value};
use ark_bn254::Fr;
use ark_std::One;
use serde_json::{Value as Json, json};

fn polynomial(axes: Vec<usize>, identity: String) -> Result<Value, String> {
    let length = crate::vector::domain_len(&axes)?;
    Ok(Value::Polynomial(Polynomial {
        axes,
        values: Data::Synthetic(length),
        linear: Linear { terms: [(identity, Fr::one())].into(), ..Linear::default() },
    }))
}

fn poly(value: &Value) -> Result<&Polynomial, String> {
    match value {
        Value::Polynomial(value) => Ok(value),
        _ => Err("synthetic history operation requires a polynomial".into()),
    }
}

/// Replace private witness transformations by their shapes, while retaining
/// their exact symbolic identities for the interpreter's authentication checks.
/// Public operations, including RICC's permutation evaluation, still execute.
pub(super) fn eval(ctx: &Context, expression: &Expr, private: bool) -> Option<Result<Value, String>> {
    let Expr::Call(name, arguments) = expression else { return None };
    if !matches!(name.as_str(), "contract" | "contract_next" | "gather" | "routing_histogram" | "indicator" | "next") {
        return None;
    }
    Some((|| {
        if !private { return Err(format!("verifier cannot call {name}")); }
        let args = arguments.iter().map(|a| ctx.eval(a, true)).collect::<Result<Vec<_>, _>>()?;
        match (name.as_str(), args.as_slice()) {
            ("contract", [history, q]) => {
                let (history, q) = (poly(history)?, q.point()?);
                if history.axes.len() != 2 || q.len() != history.axes[0] {
                    return Err("history contraction point has the wrong dimension".into());
                }
                polynomial(history.axes[1..].to_vec(), format!("contract({:?},{q:?})", history.linear))
            }
            ("contract_next", [history, final_state, q]) => {
                let (history, final_state, q) = (poly(history)?, poly(final_state)?, q.point()?);
                if history.axes.len() != 2 || q.len() != history.axes[0] || final_state.axes != history.axes[1..] {
                    return Err("contract_next history, final state, or point dimensions do not match".into());
                }
                polynomial(history.axes[1..].to_vec(), format!("contract_next({:?},{:?},{q:?})", history.linear, final_state.linear))
            }
            ("gather", [source, indices]) => {
                let (source, indices) = (poly(source)?, poly(indices)?);
                if source.axes.len() != 1 || indices.axes.len() != 1 {
                    return Err("gather requires flat source and index vectors".into());
                }
                polynomial(indices.axes.clone(), format!("gather({:?},{:?})", source.linear, indices.linear))
            }
            ("gather", [history, q, indices]) => {
                let (history, q, indices) = (poly(history)?, q.point()?, poly(indices)?);
                if history.axes.len() != 2 || q.len() != history.axes[0] || indices.axes.len() != 1 {
                    return Err("gather history, point, or index dimensions do not match".into());
                }
                polynomial(indices.axes.clone(), format!("gather({:?},{q:?},{:?})", history.linear, indices.linear))
            }
            ("indicator", [indices, target]) => {
                let (indices, target) = (poly(indices)?, target.scalar()?);
                polynomial(indices.axes.clone(), format!("indicator({:?},{target:?})", indices.linear))
            }
            ("next", [source, sentinel]) => {
                let source = poly(source)?;
                if source.axes.len() != 1 { return Err("next requires a flat vector".into()); }
                let sentinel = sentinel.scalar()?;
                polynomial(source.axes.clone(), format!("next({:?},{sentinel:?})", source.linear))
            }
            ("routing_histogram", [indices, z, bits]) => {
                let (indices, z, bits) = (poly(indices)?, z.point()?, bits.uint()?);
                if indices.axes.len() != 1 || z.len() != indices.num_vars() {
                    return Err("routing_histogram requires flat indices and a matching edge point".into());
                }
                polynomial(vec![bits], format!("routing_histogram({:?},{z:?},{bits})", indices.linear))
            }
            _ => Err(format!("invalid synthetic {name} arguments")),
        }
    })())
}

pub(super) fn prover(ctx: &mut Context, name: String, expression: Expr) -> Result<(), String> {
    ctx.fresh(&name)?;
    if let Expr::Call(function, args) = &expression {
        if matches!(function.as_str(), "input" | "stage_input") {
            if function == "input" && ctx.challenged {
                return Err("input witnesses must be fixed before challenges".into());
            }
            if args.len() != 3 { return Err(format!("{function} expects a name, axes, and encoding")); }
            let key = ctx.eval(&args[0], false)?.text()?.to_string();
            let Value::List(dimensions) = ctx.eval(&args[1], false)? else {
                return Err("input axes must be a list".into());
            };
            let encoding = ctx.eval(&args[2], false)?.text()?.to_string();
            if !matches!(encoding.as_str(), "field" | "u64" | "u16" | "binary") {
                return Err("unsupported input encoding".into());
            }
            let axes = dimensions.iter().map(Value::uint).collect::<Result<Vec<_>, _>>()?;
            let Value::Polynomial(value) = polynomial(axes, name.clone())? else { unreachable!() };
            if let Some((old_encoding, old_values)) = ctx.input_data.get(&key) {
                if old_encoding != &encoding || old_values.len() != value.len() {
                    return Err("an input cannot be reloaded with a different shape or encoding".into());
                }
            }
            ctx.input_data.insert(key, (encoding, value.values.clone()));
            ctx.polynomials.insert(name, value);
            return Ok(());
        }
        if let Some(poly) = ctx.polynomials.get(function) {
            let points = args.iter().map(|arg| ctx.eval(arg, true)?.point()).collect::<Result<_, _>>()?;
            ctx.origins.insert(name.clone(), (function.clone(), poly.point(points)?));
        }
    }
    match ctx.eval(&expression, true)? {
        Value::Polynomial(polynomial) => { ctx.polynomials.insert(name, polynomial); }
        value => { ctx.private.insert(name, value); }
    }
    Ok(())
}

fn limb_bits(n: usize, iterations: usize) -> usize {
    if (1usize << n).saturating_mul(iterations + 2) < 1 << 14 { 8 } else { 16 }
}

/// Public configuration for a synthetic 16-edges-per-user workload. Detector
/// iteration/precision defaults match the generators. Values normally derived
/// from a random graph are explicitly representative, not measured statistics;
/// callers can replace them with an original run's input_parameters metadata.
pub(crate) fn inputs(proof: &str, n: usize) -> Result<Json, String> {
    if !(6..=28).contains(&n) { return Err("synthetic botnet users exponent must be in 6..=28".into()); }
    let m = n + 4;
    let users = 1u64 << n;
    let mut out = match proof {
        "kcore" | "no_kcore" => json!({"n":n,"m":m,"kbits":5}),
        "aat" => json!({"q":m,"r":n,"c":n,"bits":6}),
        "fraudar" => json!({"n_A":n,"n_B":n,"m":m,"kbits":12,"f_bits":6,
                            "weight_scale":1024,"max_weight":637}),
        "sybilrank" => {
            let limbs = limb_bits(n,32);
            json!({"n":n,"m":m,"h":5,"iterations":32,"scale_bits":60,"seed_count":users/32,
                   "seed_mass":(1u64<<60)/(users/32),"cutoff":0,"d_bits":7,"limb_bits":limbs,
                   "l":(64/limbs).ilog2()})
        }
        "sybilfuse" => {
            let scale = 48.min(63-n);
            let node_scale = 1u64 << scale;
            let limbs = limb_bits(n,32);
            json!({"n":n,"m":m,"h":5,"iterations":32,"scale_bits":scale,"weight_bits":8,
                   "cutoff":0,"node_min":node_scale.div_ceil(10),"node_max":9*node_scale/10,
                   "edge_min":26,"edge_max":230,"limb_bits":limbs,"l":(64/limbs).ilog2(),
                   "r_bits":16,"l_r":(16/limbs).ilog2()})
        }
        "copycatch" => json!({"n":n,"p":n,"m":m,"h":2,"g":0,"hc":3,"iterations":4,"clusters":1,
            "pages":8,"min_users":50,"delta":16,"rho_num":95,"rho_den":100,"timestamp_bits":16,
            "time_cmp_bits":32,"rank_window":(1u64<<m)*256+1,"limb_bits":8,
            "seed_edge_0":0,"seed_user_0":0,"seed_page_0":0}),
        "midas" => {
            let mut result = json!({"n":n,"m":m,"h":5,"r":2,"b":8,"ticks":32,"sketch_rows":4,
                "threshold":1,"limb_bits":limb_bits(m,4),"key_bits":64,"group_bits":32,"score_bits":64});
            for row in 0..4 {
                result[format!("hash_a_{row}")] = json!(2*row+1);
                result[format!("hash_b_{row}")] = json!(row+1);
                result[format!("hash_c_{row}")] = json!(3*row+1);
            }
            result
        }
        "ricc" => {
            let mut result = json!({"n":n,"m":m,"h":3,"g":2,"run_bits":3,"rounds":4,"iterations":8,
                "score_bits":20,"theta":1<<20,"offset":1u64<<30,"weight_bits":8,"r_bits":16,
                "learning_den":200,"training_per_class":users/32,"sample_count":users/32,
                "max_sybil":users-2*(users/32),"limb_bits":limb_bits(n,8)});
            for run in 0..7 { result[format!("rho_num_{run}")] = json!(if run==6 {1} else {4}); result[format!("rho_den_{run}")] = json!(if run==6 {1} else {5}); }
            for round in 0..4 { result[format!("seed_{round}")] = json!(round+1); }
            result
        }
        _ => return Err(format!("unknown synthetic botnet algorithm {proof}")),
    };
    out["synthetic_parameter_policy"] = json!("generator defaults with representative graph-dependent bounds; use original input_parameters to match an existing run");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scaling_and_dynamic_public_parameters_match_generator_rules() {
        for n in 6..=28 {
            let users = 1u64 << n;
            let rank = inputs("sybilrank",n).unwrap();
            assert_eq!(rank["iterations"],32);
            assert_eq!(rank["seed_count"],users/32);
            assert_eq!(rank["seed_mass"].as_u64().unwrap() * (users/32),1u64<<60);
            assert_eq!(rank["limb_bits"],if users * 34 < 1<<14 {8} else {16});
            let fuse = inputs("sybilfuse",n).unwrap();
            let scale = 1u64 << 48.min(63-n);
            assert_eq!(fuse["node_min"],scale.div_ceil(10));
            assert_eq!(fuse["node_max"],9*scale/10);
            assert_eq!(fuse["limb_bits"].as_u64().unwrap() * (1u64 << fuse["l_r"].as_u64().unwrap()),16);
            let copy = inputs("copycatch",n).unwrap();
            assert_eq!(copy["rank_window"],(1u64 << (n+4))*256+1);
            let midas = inputs("midas",n).unwrap();
            assert_eq!(midas["limb_bits"],if (users*16)*6 < 1<<14 {8} else {16});
            for row in 0..4 { for prefix in ["hash_a", "hash_b", "hash_c"] {
                assert!(midas[format!("{prefix}_{row}")].as_u64().unwrap() < (1<<61)-1);
            }}
            let ricc = inputs("ricc",n).unwrap();
            assert_eq!(ricc["max_sybil"],users-2*(users/32));
            for run in 0..7 {
                assert_eq!(ricc[format!("rho_num_{run}")],if run==6 {1} else {4});
                assert_eq!(ricc[format!("rho_den_{run}")],if run==6 {1} else {5});
            }
        }
    }

    #[test]
    fn metadata_is_small_for_every_botnet_size() {
        for proof in ["kcore","aat","fraudar","sybilrank","sybilfuse","copycatch","midas","ricc"] {
            for n in 6..=28 {
                let metadata = inputs(proof,n).unwrap();
                assert!(metadata.to_string().len() < 4096);
                assert!(metadata.as_object().unwrap().values().all(|v| !v.is_array()));
                let filename = if proof == "kcore" { "no_kcore" } else { proof };
                let source = std::fs::read_to_string(format!("{filename}.protocol")).unwrap();
                assert!(!super::super::gadgets::program(&source,&metadata).unwrap().is_empty());
            }
        }
        assert!(inputs("unknown",6).is_err());
        assert!(inputs("kcore",29).is_err());
    }
}
