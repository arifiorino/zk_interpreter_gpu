//! Graph witnesses and reusable public-table setup, written as streamed JSON.
mod ic1;
pub(crate) use ic1::{Ic1Tables, ic1, ic1_from_file, ic1_witness};

use crate::hyrax::general::GeneralKey;
use ark_bn254::Fr;
use ark_ff::batch_inversion;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque, hash_map::Entry},
    error::Error,
    ffi::OsString,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

pub(crate) type Document = BTreeMap<String, Data>;

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum Data {
    Uint(u64),
    U32(Vec<u32>),
    U64(Vec<u64>),
    U16(Vec<u16>),
    Binary(BinaryInput),
    Json(Value),
}

#[derive(Serialize)]
pub(crate) struct BinaryInput {
    words: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse: Option<SparseAux>,
}

#[derive(Serialize)]
pub(crate) struct SparseAux {
    offsets: [Vec<usize>; 2],
    indices: [Vec<u32>; 2],
}

fn document<const N: usize>(entries: [(&str, Data); N]) -> Document {
    entries
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

fn bit_length(value: u64) -> usize {
    (u64::BITS - value.leading_zeros()) as usize
}

fn dimension(bits: usize) -> Result<usize, String> {
    u32::try_from(bits)
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits))
        .ok_or_else(|| "dimension exceeds addressable memory".into())
}

fn zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|e| format!("cannot allocate {len} entries: {e}"))?;
    values.resize(len, T::default());
    Ok(values)
}

/// Counts of each value in a domain of `len` buckets.
fn histogram<T: Copy + Into<u64>>(values: &[T], len: usize) -> Result<Vec<u64>, String> {
    let mut counts = zeros::<u64>(len)?;
    for &value in values {
        counts[value.into() as usize] += 1;
    }
    Ok(counts)
}

/// Fixed RNG chunks make samples independent of the Rayon worker count.
fn random_ranks(values: &mut [u64], domain: u64, rng: &mut StdRng) {
    const CHUNK: usize = 1 << 18;
    let seeds: Vec<_> = (0..values.len().div_ceil(CHUNK))
        .map(|_| {
            let mut seed = [0; 32];
            rng.fill(&mut seed);
            seed
        })
        .collect();
    values
        .par_chunks_mut(CHUNK)
        .zip(seeds)
        .for_each(|(chunk, seed)| {
            let mut rng = StdRng::from_seed(seed);
            for rank in chunk {
                *rank = rng.gen_range(0..domain);
            }
        });
}

/// Exact uniform subsets without a hash-table entry for every graph edge.
fn sample(domain: u64, count: usize, rng: &mut StdRng) -> Result<Vec<u64>, String> {
    let count_u64 = u64::try_from(count).map_err(|_| "sample size exceeds u64")?;
    if count_u64 > domain {
        return Err("too many edges for a simple graph".into());
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if count_u64 > domain / 4 {
        let len = usize::try_from(domain).map_err(|_| "sample domain exceeds usize")?;
        let mut ranks = Vec::new();
        ranks
            .try_reserve_exact(len)
            .map_err(|e| format!("cannot allocate sample domain: {e}"))?;
        ranks.extend(0..domain);
        if count < len {
            for index in 0..count {
                let other = rng.gen_range(index..len);
                ranks.swap(index, other);
            }
            ranks.truncate(count);
        }
        ranks.par_sort_unstable();
        return Ok(ranks);
    }
    let mut ranks = zeros(count)?;
    random_ranks(&mut ranks, domain, rng);
    ranks.par_sort_unstable();
    ranks.dedup();
    while ranks.len() < count {
        let start = ranks.len();
        ranks.resize(count, 0);
        random_ranks(&mut ranks[start..], domain, rng);
        ranks.par_sort_unstable();
        ranks.dedup();
    }
    Ok(ranks)
}

trait EdgeIndex: Copy + Default {
    fn from_index(index: usize) -> Self;
    fn index(self) -> usize;
}
impl EdgeIndex for u32 {
    fn from_index(index: usize) -> Self {
        index as u32
    }
    fn index(self) -> usize {
        self as usize
    }
}
impl EdgeIndex for u64 {
    fn from_index(index: usize) -> Self {
        index as u64
    }
    fn index(self) -> usize {
        self as usize
    }
}

fn less(loads: &[u64], left: u32, right: u32) -> bool {
    (loads[left as usize], left) < (loads[right as usize], right)
}

fn down(heap: &mut [u32], positions: &mut [u32], loads: &[u64], mut position: usize) {
    let vertex = heap[position];
    while position * 2 + 1 < heap.len() {
        let mut child = position * 2 + 1;
        if child + 1 < heap.len() && less(loads, heap[child + 1], heap[child]) {
            child += 1;
        }
        if !less(loads, heap[child], vertex) {
            break;
        }
        heap[position] = heap[child];
        positions[heap[position] as usize] = position as u32;
        position = child;
    }
    heap[position] = vertex;
    positions[vertex as usize] = position as u32;
}

fn weighted_peeling<I: EdgeIndex>(
    a: &[u32],
    b: &[u32],
    weights: &[u64],
    users: usize,
    targets: usize,
) -> Result<(BinaryInput, Vec<u64>, Vec<u64>), String> {
    let vertices = users.checked_add(targets).ok_or("vertex count overflow")?;
    let mut offsets = zeros::<usize>(vertices + 1)?;
    let mut loads = zeros::<u64>(vertices)?;
    for edge in 0..a.len() {
        for vertex in [a[edge] as usize, users + b[edge] as usize] {
            offsets[vertex + 1] += 1;
            loads[vertex] += weights[edge];
        }
    }
    for index in 1..offsets.len() {
        offsets[index] += offsets[index - 1];
    }
    let mut cursor = offsets[..vertices].to_vec();
    let mut incident = zeros::<I>(offsets[vertices])?;
    for edge in 0..a.len() {
        for vertex in [a[edge] as usize, users + b[edge] as usize] {
            incident[cursor[vertex]] = I::from_index(edge);
            cursor[vertex] += 1;
        }
    }
    drop(cursor);
    let mut heap = zeros::<u32>(vertices)?;
    for (index, vertex) in heap.iter_mut().enumerate() {
        *vertex = index as u32;
    }
    let mut positions = heap.clone();
    let mut alive = zeros::<bool>(vertices)?;
    alive.fill(true);
    for position in (0..vertices / 2).rev() {
        down(&mut heap, &mut positions, &loads, position);
    }
    let mut words = zeros::<u64>(a.len().div_ceil(64))?;
    let mut d_a = zeros::<u64>(users)?;
    let mut d_b = zeros::<u64>(targets)?;
    while !heap.is_empty() {
        let vertex = heap[0] as usize;
        let last = heap.pop().unwrap();
        alive[vertex] = false;
        if vertex < users {
            d_a[vertex] = loads[vertex];
        } else {
            d_b[vertex - users] = loads[vertex];
        }
        if !heap.is_empty() {
            heap[0] = last;
            positions[last as usize] = 0;
            down(&mut heap, &mut positions, &loads, 0);
        }
        for entry in &incident[offsets[vertex]..offsets[vertex + 1]] {
            let edge = entry.index();
            let neighbor = if vertex < users {
                users + b[edge] as usize
            } else {
                a[edge] as usize
            };
            if !alive[neighbor] {
                continue;
            }
            if vertex >= users {
                words[edge / 64] |= 1 << (edge % 64);
            }
            loads[neighbor] -= weights[edge];
            let mut position = positions[neighbor] as usize;
            while position > 0 && less(&loads, neighbor as u32, heap[(position - 1) / 2]) {
                let parent = (position - 1) / 2;
                heap[position] = heap[parent];
                positions[heap[position] as usize] = position as u32;
                position = parent;
            }
            heap[position] = neighbor as u32;
            positions[neighbor] = position as u32;
        }
    }
    Ok((
        BinaryInput {
            words,
            sparse: None,
        },
        d_a,
        d_b,
    ))
}

fn weighted_orientation(
    a: &[u32],
    b: &[u32],
    weights: &[u64],
    users: usize,
    targets: usize,
) -> Result<(BinaryInput, Vec<u64>, Vec<u64>), String> {
    let vertices = users.checked_add(targets).ok_or("vertex count overflow")?;
    if a.len() != b.len()
        || a.len() != weights.len()
        || vertices as u64 > u32::MAX as u64 + 1
        || a.iter().any(|&v| v as usize >= users)
        || b.iter().any(|&v| v as usize >= targets)
        || weights.iter().map(|&w| w as u128).sum::<u128>() > u64::MAX as u128
    {
        return Err("invalid weighted graph or total weight exceeds u64".into());
    }
    if (a.len() as u64) <= u32::MAX as u64 + 1 {
        weighted_peeling::<u32>(a, b, weights, users, targets)
    } else {
        weighted_peeling::<u64>(a, b, weights, users, targets)
    }
}

fn fraudar(
    n_a: usize,
    n_b: usize,
    m: usize,
    rng: &mut StdRng,
    weight_scale: u64,
    f_bits: Option<usize>,
) -> Result<Document, String> {
    if n_a >= 32 || n_b >= 32 || m >= 63 || m > n_a + n_b || weight_scale == 0 {
        return Err(
            "fraudar requires n_A,n_B < 32, m < 63, m <= n_A+n_B, and a positive weight scale"
                .into(),
        );
    }
    let (users, targets, edges) = (dimension(n_a)?, dimension(n_b)?, dimension(m)?);
    println!("FRAUDAR: generating {edges} edges...");
    let ranks = sample((users as u64) * (targets as u64), edges, rng)?;
    let mut a = zeros::<u32>(edges)?;
    let mut b = zeros::<u32>(edges)?;
    for (edge, rank) in ranks.into_iter().enumerate() {
        let target = rank % targets as u64;
        a[edge] = (rank / targets as u64) as u32;
        b[edge] = target as u32;
    }
    fraudar_witness(n_a, n_b, a, b, weight_scale, f_bits)
}

fn fraudar_witness(
    n_a: usize,
    n_b: usize,
    a: Vec<u32>,
    b: Vec<u32>,
    weight_scale: u64,
    f_bits: Option<usize>,
) -> Result<Document, String> {
    if f_bits.is_some_and(|bits| bits > 32) {
        return Err("f-bits must be in [0,32]".into());
    }
    let (users, targets, edges) = (dimension(n_a)?, dimension(n_b)?, a.len());
    let c_a = histogram(&a, users)?;
    let c_b = histogram(&b, targets)?;
    let maximum = c_b.iter().copied().max().unwrap_or(0);
    let f_bits = f_bits.unwrap_or_else(|| bit_length(maximum));
    let f_len = dimension(f_bits)?;
    if maximum >= f_len as u64 {
        return Err("target degrees exceed the lookup table domain".into());
    }
    let mut f = zeros::<u64>(f_len)?;
    for (degree, weight) in f.iter_mut().enumerate() {
        *weight = (weight_scale as f64 / (degree as f64 + 5.0).ln()).ceil() as u64;
    }
    let max_weight = f[0];
    (edges as u64)
        .checked_mul(max_weight)
        .ok_or("total edge weight exceeds u64")?;
    let c_f = histogram(&c_b, f_len)?;
    let w: Vec<_> = c_b.par_iter().map(|&degree| f[degree as usize]).collect();
    let weights: Vec<_> = b.par_iter().map(|&target| w[target as usize]).collect();
    println!("FRAUDAR: calculating weighted orientation...");
    let (orientation, d_a, d_b) = weighted_orientation(&a, &b, &weights, users, targets)?;
    let maximum = d_a.iter().chain(&d_b).copied().max().unwrap_or(0);
    let kbits = bit_length(maximum);
    if kbits > 32 {
        return Err("oriented loads require more than 32 range bits".into());
    }
    let mut c_d = histogram(&d_a, dimension(kbits)?)?;
    for &load in &d_b {
        c_d[load as usize] += 1;
    }
    println!("FRAUDAR: auxiliary data ready.");
    Ok(document([
        ("n_A", Data::Uint(n_a as u64)),
        ("n_B", Data::Uint(n_b as u64)),
        ("m", Data::Uint(edges.ilog2() as u64)),
        ("kbits", Data::Uint(kbits as u64)),
        ("f_bits", Data::Uint(f_bits as u64)),
        ("weight_scale", Data::Uint(weight_scale)),
        ("max_weight", Data::Uint(max_weight)),
        ("f", Data::U64(f)),
        ("A", Data::U32(a)),
        ("B", Data::U32(b)),
        ("S", Data::Binary(orientation)),
        ("c_A", Data::U64(c_a)),
        ("c_B", Data::U64(c_b)),
        ("c_f", Data::U64(c_f)),
        ("w", Data::U64(w)),
        ("W", Data::U64(weights)),
        ("D_A", Data::U64(d_a)),
        ("D_B", Data::U64(d_b)),
        ("c_D", Data::U64(c_d)),
    ]))
}

/// USER FOLLOWER records become follower-to-target edges with compact account IDs.
fn fraudar_from_file(
    path: &Path,
    weight_scale: u64,
    f_bits: Option<usize>,
) -> Result<Document, String> {
    if weight_scale == 0 || f_bits.is_some_and(|bits| bits > 32) {
        return Err("a positive weight scale and f-bits in [0,32] are required".into());
    }
    println!("FRAUDAR: reading {}...", path.display());
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let (mut a, mut b, mut account_ids, mut counts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::<u64>::new());
    let mut ids = HashMap::<u64, u32>::new();
    let mut line = String::new();
    let mut line_number = 0;
    while reader.read_line(&mut line).map_err(|e| e.to_string())? != 0 {
        line_number += 1;
        let mut columns = line.split_whitespace();
        if let Some(target) = columns.next() {
            let invalid = || {
                format!(
                    "{} line {line_number}: expected two unsigned account IDs",
                    path.display()
                )
            };
            let target = target.parse::<u64>().map_err(|_| invalid())?;
            let user = columns
                .next()
                .ok_or_else(invalid)?
                .parse::<u64>()
                .map_err(|_| invalid())?;
            if columns.next().is_some() {
                return Err(invalid());
            }
            let mut compact = |id| -> Result<u32, String> {
                Ok(match ids.entry(id) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        if account_ids.len() >= 1usize << 31 {
                            return Err("too many accounts for FRAUDAR's u32 vertex indices".into());
                        }
                        let index = account_ids.len() as u32;
                        account_ids.push(id);
                        counts.push(0);
                        *entry.insert(index)
                    }
                })
            };
            let target = compact(target)?;
            a.push(compact(user)?);
            b.push(target);
            counts[target as usize] += 1;
        }
        line.clear();
    }
    if a.is_empty() {
        return Err("followers file contains no edges".into());
    }
    drop(ids);
    let accounts = account_ids.len();
    let original_edges = a.len();
    let edges = original_edges
        .checked_next_power_of_two()
        .ok_or("edge domain overflow")?;
    let padding = edges - original_edges;
    let n_b = bit_length((accounts - 1) as u64);
    let mut n_a = n_b;
    let mut users = dimension(n_a)?;
    let mut popular: Vec<_> = (0..accounts as u32)
        .filter(|&id| counts[id as usize] > 0)
        .collect();
    // Each dummy user follows each selected popular target at most once.
    while (users - accounts) as u128 * (popular.len() as u128) < padding as u128 {
        n_a += 1;
        if n_a >= 32 {
            return Err("dummy users exceed FRAUDAR's u32 vertex domain".into());
        }
        users = dimension(n_a)?;
    }
    if padding > 0 {
        let dummy_users = users - accounts;
        let target_count = padding.div_ceil(dummy_users);
        let by_popularity =
            |a: &u32, b: &u32| counts[*b as usize].cmp(&counts[*a as usize]).then(a.cmp(b));
        popular.select_nth_unstable_by(target_count - 1, by_popularity);
        popular.truncate(target_count);
        popular.sort_unstable_by(by_popularity);
        a.try_reserve_exact(padding).map_err(|e| e.to_string())?;
        b.try_reserve_exact(padding).map_err(|e| e.to_string())?;
        for offset in 0..padding {
            a.push((accounts + offset % dummy_users) as u32);
            b.push(popular[offset / dummy_users]);
        }
    }
    drop(counts);
    drop(popular);
    println!(
        "FRAUDAR: loaded {accounts} accounts and {original_edges} edges; added {} dummy users and {padding} dummy edges.",
        users - accounts,
    );
    let mut data = fraudar_witness(n_a, n_b, a, b, weight_scale, f_bits)?;
    data.insert("account_count".into(), Data::Uint(accounts as u64));
    data.insert("account_ids".into(), Data::U64(account_ids));
    data.insert(
        "original_edge_count".into(),
        Data::Uint(original_edges as u64),
    );
    Ok(data)
}

pub(crate) fn build(
    proof: &str,
    dims: &[usize],
    seed: u64,
    bits: Option<usize>,
    weight_scale: u64,
    f_bits: Option<usize>,
) -> Result<Document, String> {
    let mut rng = StdRng::seed_from_u64(seed);
    match (proof.to_ascii_lowercase().as_str(), dims) {
        ("matmul", &[r, s, c]) => matmul(r, s, c, &mut rng),
        ("mul", &[n]) => mul(n, &mut rng),
        ("is1" | "zkgraph_is1", &[n]) => is1(n, None, &mut rng),
        ("is3" | "zkgraph_is3", &[n, m]) => is3(n, m, None, &mut rng),
        ("is4" | "zkgraph_is4", &[n]) => is4(n, None, &mut rng),
        ("is5" | "zkgraph_is5", &[n, m]) => is5(n, m, None, &mut rng),
        ("ic1" | "zkgraph_ic1", &[n, m]) => ic1(n, m, None, None, &mut rng),
        ("ic2" | "zkgraph_ic2", &[n, m, k]) => ic2(n, m, k, None, None, &mut rng),
        ("ic9" | "zkgraph_ic9", &[n, m, k]) => ic9(n, m, k, None, None, &mut rng),
        ("ic13" | "zkgraph_ic13", &[n, m]) => ic13(n, m, None, None, &mut rng),
        ("kcore" | "no_kcore", &[n, m]) => kcore(n, m, &mut rng),
        ("aat", &[q, r, c]) => aat(q, r, c, &mut rng, bits),
        ("fraudar", &[n_a, n_b, m]) => fraudar(n_a, n_b, m, &mut rng, weight_scale, f_bits),
        ("sybilrank", &[n, m]) => {
            sybilrank(n, m, 32, 60, None, None, sybilrank_limb_bits(n, 32), &mut rng)
        }
        ("sybilfuse", &[n, m]) => sybilfuse(
            n, m, 32, 48.min(63usize.saturating_sub(n)), 8, None,
            sybilrank_limb_bits(n, 32), &mut rng,
        ),
        ("midas", &[n,m]) => midas(n,m,&MidasConfig { ticks:32, sketch_rows:4, sketch_bits:8, threshold:None },8,&mut rng),
        ("ricc", &[n,m]) => ricc(n,m,4,8,20,None,None,None,sybilrank_limb_bits(n,8),&mut rng),
        ("copycatch", &[n,p,m]) => {
            let config = CopyCatchConfig {pages:8.min(dimension(p)?),..CopyCatchConfig::default()};
            copycatch(n,p,m,&config,8,&mut rng)
        }
        _ => {
            Err("expected matmul r s c | mul n | is1 n | is3 n m | is4 n | is5 n m | ic1 n m | ic2 n m k | ic9 n m k | ic13 n m | kcore n m | AAT q r c | fraudar n_A n_B m | sybilrank n m | sybilfuse n m | copycatch n p m | midas n m | ricc n m".into())
        }
    }
}

// Small traces benefit from the 256-entry table; larger traces use half as many digits.
fn sybilrank_limb_bits(n: usize, iterations: usize) -> usize {
    if n < usize::BITS as usize
        && (1usize << n).saturating_mul(iterations.saturating_add(2)) < 1 << 14
    {
        8
    } else {
        16
    }
}

/// The cycle gives a connected graph; other edges are sampled without replacement.
fn connected_simple_graph(
    vertices: usize,
    edges: usize,
    rng: &mut StdRng,
) -> Result<(Vec<u64>, Vec<u64>), String> {
    let pairs = (vertices as u64) * (vertices as u64 - 1) / 2;
    let backbone = if vertices == 2 { 1 } else { vertices };
    if edges < backbone || edges as u64 > pairs {
        return Err(
            "edge count must fit a connected simple graph (at least one cycle for n >= 2)".into(),
        );
    }
    let mut a = zeros::<u64>(edges)?;
    let mut b = zeros::<u64>(edges)?;
    let mut excluded = zeros::<u64>(backbone)?;
    for edge in 0..backbone {
        let (left, right) = if edge == vertices - 1 {
            (0, edge)
        } else {
            (edge, edge + 1)
        };
        a[edge] = left as u64;
        b[edge] = right as u64;
        excluded[edge] = left as u64 + (right as u64) * (right as u64 - 1) / 2;
    }
    excluded.sort_unstable();
    let mut ranks = sample(pairs - backbone as u64, edges - backbone, rng)?;
    let mut skipped = 0;
    for rank in &mut ranks {
        while skipped < excluded.len() && excluded[skipped] <= *rank + skipped as u64 {
            skipped += 1;
        }
        *rank += skipped as u64;
    }
    a[backbone..]
        .par_iter_mut()
        .zip(&mut b[backbone..])
        .zip(ranks.par_iter())
        .for_each(|((a, b), &rank)| {
            let upper = ((1 + 8 * u128::from(rank)).isqrt() + 1) / 2;
            *a = (u128::from(rank) - upper * (upper - 1) / 2) as u64;
            *b = upper as u64;
        });
    Ok((a, b))
}

/// Fixed-point SybilRank on a connected simple graph containing a cycle.
pub(crate) fn sybilrank(
    n: usize,
    m: usize,
    iterations: usize,
    score_bits: usize,
    trusted_count: Option<usize>,
    cutoff: Option<u64>,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if !(1..32).contains(&n)
        || m >= 63
        || !iterations.is_power_of_two()
        || iterations > 1024
        || !(1..=62).contains(&score_bits)
        || !matches!(limb_bits, 8 | 16)
    {
        return Err("sybilrank requires 1 <= n < 32, m < 63, power-of-two iterations <= 1024, score-bits in [1,62], and limb-bits 8 or 16".into());
    }
    let (vertices, edges) = (dimension(n)?, dimension(m)?);
    let scale = 1u64 << score_bits;
    let seed_count = trusted_count.unwrap_or((vertices / 32).max(1));
    if !seed_count.is_power_of_two() || seed_count > vertices || seed_count as u64 > scale {
        return Err(
            "trusted-count must be a power of two, at most the vertex count and trust scale".into(),
        );
    }
    let h = iterations.ilog2() as usize;
    let limbs_per_score = 64 / limb_bits;
    let l = limbs_per_score.ilog2() as usize;
    let trace_len = dimension(n + h)?;
    let limb_len = dimension(n + h + l)?;
    let pairs = (vertices as u64) * (vertices as u64 - 1) / 2;
    let backbone = if vertices == 2 { 1 } else { vertices };
    if edges < backbone || edges as u64 > pairs {
        return Err(
            "edge count must fit a connected simple graph (at least one cycle for n >= 2)".into(),
        );
    }
    println!(
        "SybilRank: generating {vertices} vertices and {edges} edges ({limb_bits}-bit limbs)..."
    );
    let (a, b) = connected_simple_graph(vertices, edges, rng)?;
    let c_a = histogram(&a, vertices)?;
    let c_b = histogram(&b, vertices)?;
    let degrees: Vec<_> = c_a.iter().zip(&c_b).map(|(&a, &b)| a + b).collect();
    let d_bits = bit_length(*degrees.iter().max().unwrap());
    let mut offsets = zeros::<usize>(vertices + 1)?;
    for vertex in 0..vertices {
        offsets[vertex + 1] = offsets[vertex]
            .checked_add(degrees[vertex] as usize)
            .ok_or("adjacency size overflow")?;
    }
    let mut adjacency = zeros::<u32>(offsets[vertices])?;
    let mut cursor = offsets[..vertices].to_vec();
    for (&left, &right) in a.iter().zip(&b) {
        adjacency[cursor[left as usize]] = right as u32;
        cursor[left as usize] += 1;
        adjacency[cursor[right as usize]] = left as u32;
        cursor[right as usize] += 1;
    }
    drop(cursor);
    let seed_mass = scale / seed_count as u64;
    let mut seeds = BinaryInput {
        words: zeros(vertices.div_ceil(64))?,
        sparse: None,
    };
    let mut trust = zeros::<u64>(vertices)?;
    for seed in sample(vertices as u64, seed_count, rng)? {
        seeds.words[seed as usize / 64] |= 1 << (seed as usize % 64);
        trust[seed as usize] = seed_mass;
    }
    let mut q = zeros::<u64>(trace_len)?;
    let mut r = zeros::<u64>(trace_len)?;
    let mut g = zeros::<u64>(trace_len)?;
    let mut l_q = zeros::<u16>(limb_len)?;
    println!("SybilRank: calculating {iterations} iterations...");
    for iteration in 0..iterations {
        let row = iteration * vertices;
        let q_row = &mut q[row..row + vertices];
        q_row
            .par_iter_mut()
            .zip(&mut r[row..row + vertices])
            .zip(&mut g[row..row + vertices])
            .zip(
                l_q[limbs_per_score * row..limbs_per_score * (row + vertices)]
                    .par_chunks_exact_mut(limbs_per_score),
            )
            .enumerate()
            .for_each(|(vertex, (((q, r), g), limbs))| {
                *q = trust[vertex] / degrees[vertex];
                *r = trust[vertex] % degrees[vertex];
                *g = degrees[vertex] - 1 - *r;
                split_limbs(*q, limb_bits, limbs);
            });
        trust
            .par_iter_mut()
            .enumerate()
            .for_each(|(vertex, trust)| {
                *trust = adjacency[offsets[vertex]..offsets[vertex + 1]]
                    .iter()
                    .map(|&neighbor| q_row[neighbor as usize])
                    .sum();
            });
    }
    drop(adjacency);
    drop(offsets);
    let mut f = zeros::<u64>(vertices)?;
    let mut r_f = zeros::<u64>(vertices)?;
    let mut g_f = zeros::<u64>(vertices)?;
    let mut l_f = zeros::<u16>(dimension(n + l)?)?;
    f.par_iter_mut()
        .zip(&mut r_f)
        .zip(&mut g_f)
        .zip(l_f.par_chunks_exact_mut(limbs_per_score))
        .enumerate()
        .for_each(|(vertex, (((f, r), g), limbs))| {
            *f = trust[vertex] / degrees[vertex];
            *r = trust[vertex] % degrees[vertex];
            *g = degrees[vertex] - 1 - *r;
            split_limbs(*f, limb_bits, limbs);
        });
    drop(trust);
    drop(degrees);
    let minimum = *f.iter().min().unwrap();
    let automatic = cutoff.is_none();
    let cutoff = cutoff.unwrap_or(minimum);
    if cutoff > minimum {
        return Err(format!(
            "cutoff {cutoff} exceeds the minimum final score {minimum}"
        ));
    }
    if automatic {
        println!(
            "SybilRank: automatically selected cutoff={cutoff} from the minimum final score; specify --cutoff for an independent bound."
        );
    }
    let mut l_j = zeros::<u16>(dimension(n + l)?)?;
    l_j.par_chunks_exact_mut(limbs_per_score)
        .zip(&f)
        .for_each(|(limbs, &value)| split_limbs(value - cutoff, limb_bits, limbs));
    let mut c_limb = histogram(&l_q, 1 << limb_bits)?;
    for &value in l_f.iter().chain(&l_j) {
        c_limb[value as usize] += 1;
    }
    let mut c_rem = histogram(&r, dimension(d_bits)?)?;
    for &value in g.iter().chain(&r_f).chain(&g_f) {
        c_rem[value as usize] += 1;
    }
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("h", Data::Uint(h as u64)),
        ("iterations", Data::Uint(iterations as u64)),
        ("scale_bits", Data::Uint(score_bits as u64)),
        ("seed_count", Data::Uint(seed_count as u64)),
        ("seed_mass", Data::Uint(seed_mass)),
        ("cutoff", Data::Uint(cutoff)),
        ("d_bits", Data::Uint(d_bits as u64)),
        ("limb_bits", Data::Uint(limb_bits as u64)),
        ("l", Data::Uint(l as u64)),
        ("cutoff_autogenerated", Data::Json(json!(automatic))),
        ("A", Data::U64(a)),
        ("B", Data::U64(b)),
        ("c_A", Data::U64(c_a)),
        ("c_B", Data::U64(c_b)),
        ("S", Data::Binary(seeds)),
        ("Q", Data::U64(q)),
        ("R", Data::U64(r)),
        ("G", Data::U64(g)),
        ("F", Data::U64(f)),
        ("R_F", Data::U64(r_f)),
        ("G_F", Data::U64(g_f)),
        ("L_Q", Data::U16(l_q)),
        ("L_F", Data::U16(l_f)),
        ("L_J", Data::U16(l_j)),
        ("c_limb", Data::U64(c_limb)),
        ("c_rem", Data::U64(c_rem)),
    ]))
}

/// Weighted integer propagation. Incident edge indices share one symmetric weight.
fn sybilfuse_trace<I: EdgeIndex + Sync>(
    a: &[u64],
    b: &[u64],
    weights: &[u64],
    degrees: &[u64],
    initial: &[u64],
    iterations: usize,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>), String> {
    let vertices = degrees.len();
    let mut offsets = zeros::<usize>(vertices + 1)?;
    for (&left, &right) in a.iter().zip(b) {
        offsets[left as usize + 1] += 1;
        offsets[right as usize + 1] += 1;
    }
    for vertex in 0..vertices {
        offsets[vertex + 1] = offsets[vertex + 1]
            .checked_add(offsets[vertex])
            .ok_or("weighted adjacency size overflow")?;
    }
    let mut incident = zeros::<I>(offsets[vertices])?;
    let mut cursor = offsets[..vertices].to_vec();
    for (edge, (&left, &right)) in a.iter().zip(b).enumerate() {
        for vertex in [left as usize, right as usize] {
            incident[cursor[vertex]] = I::from_index(edge);
            cursor[vertex] += 1;
        }
    }
    drop(cursor);
    let len = vertices
        .checked_mul(iterations)
        .ok_or("SybilFuse trace size overflow")?;
    let mut q = zeros::<u64>(len)?;
    let mut r = zeros::<u64>(len)?;
    let mut raw = initial.to_vec();
    for iteration in 0..iterations {
        let row = iteration * vertices;
        let q_row = &mut q[row..row + vertices];
        q_row
            .par_iter_mut()
            .zip(&mut r[row..row + vertices])
            .enumerate()
            .for_each(|(vertex, (q, r))| {
                *q = raw[vertex] / degrees[vertex];
                *r = raw[vertex] % degrees[vertex];
            });
        raw.par_iter_mut()
            .enumerate()
            .try_for_each(|(vertex, value)| {
                let total = incident[offsets[vertex]..offsets[vertex + 1]]
                    .iter()
                    .try_fold(0u128, |total, edge| {
                        let edge = edge.index();
                        let neighbor = if a[edge] as usize == vertex {
                            b[edge]
                        } else {
                            a[edge]
                        } as usize;
                        total
                            .checked_add(u128::from(weights[edge]) * u128::from(q_row[neighbor]))
                            .ok_or("SybilFuse weighted score exceeds u128")
                    })?;
                *value = u64::try_from(total).map_err(|_| "SybilFuse score exceeds u64")?;
                Ok::<_, &str>(())
            })?;
    }
    Ok((q, r, raw))
}

fn trust_digits(values: &[u64], bits: usize, limb_bits: usize) -> Result<Vec<u16>, String> {
    let width = bits / limb_bits;
    let mut digits = zeros::<u16>(
        values
            .len()
            .checked_mul(width)
            .ok_or("trust digit size overflow")?,
    )?;
    digits
        .par_chunks_exact_mut(width)
        .zip(values)
        .for_each(|(limbs, &value)| split_limbs(value, limb_bits, limbs));
    Ok(digits)
}

fn remainder_digits(
    remainders: &[u64],
    degrees: &[u64],
    bits: usize,
    limb_bits: usize,
) -> Result<Vec<u16>, String> {
    let width = bits / limb_bits;
    let mut digits = zeros::<u16>(
        remainders
            .len()
            .checked_mul(width)
            .ok_or("remainder digit size overflow")?,
    )?;
    digits
        .par_chunks_exact_mut(width)
        .zip(remainders)
        .enumerate()
        .for_each(|(index, (limbs, &value))| {
            split_limbs(degrees[index % degrees.len()] - 1 - value, limb_bits, limbs)
        });
    Ok(digits)
}

/// Synthetic local trust followed by floor-quantized weighted random walks.
pub(crate) fn sybilfuse(
    n: usize,
    m: usize,
    iterations: usize,
    score_bits: usize,
    weight_bits: usize,
    cutoff: Option<u64>,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if !(1..32).contains(&n)
        || m >= 63
        || !iterations.is_power_of_two()
        || iterations > 1024
        || score_bits < 4
        || n.saturating_add(score_bits) > 63
        || !(4..=16).contains(&weight_bits)
        || !matches!(limb_bits, 8 | 16)
    {
        return Err("sybilfuse requires 1 <= n < 32, m < 63, power-of-two iterations <= 1024, score-bits >= 4 with n+score-bits <= 63, weight-bits in [4,16], and limb-bits 8 or 16".into());
    }
    let (vertices, edges) = (dimension(n)?, dimension(m)?);
    let (a, b) = connected_simple_graph(vertices, edges, rng)?;
    let c_a = histogram(&a, vertices)?;
    let c_b = histogram(&b, vertices)?;
    let node_scale = 1u64 << score_bits;
    let edge_scale = 1u64 << weight_bits;
    let node_min = node_scale.div_ceil(10);
    let node_max = (9 * u128::from(node_scale) / 10) as u64;
    let edge_min = edge_scale.div_ceil(10);
    let edge_max = 9 * edge_scale / 10;
    let mut initial = zeros::<u64>(vertices)?;
    let mut weights = zeros::<u64>(edges)?;
    random_ranks(&mut initial, node_max - node_min + 1, rng);
    random_ranks(&mut weights, edge_max - edge_min + 1, rng);
    initial.par_iter_mut().for_each(|value| *value += node_min);
    weights.par_iter_mut().for_each(|value| *value += edge_min);
    let mut c_w = zeros::<u64>(1 << weight_bits)?;
    for &weight in &weights {
        c_w[(weight - edge_min) as usize] += 1;
        c_w[(edge_max - weight) as usize] += 1;
    }
    let mut degrees = zeros::<u64>(vertices)?;
    for ((&left, &right), &weight) in a.iter().zip(&b).zip(&weights) {
        for vertex in [left as usize, right as usize] {
            degrees[vertex] = degrees[vertex]
                .checked_add(weight)
                .ok_or("SybilFuse weighted degree exceeds u64")?;
        }
    }
    let r_bits = limb_bits.max(bit_length(*degrees.iter().max().unwrap()).next_power_of_two());
    println!(
        "SybilFuse: {vertices} vertices, {edges} edges, {iterations} iterations; node and edge trust are synthetic independent samples, not learned classifiers."
    );
    let (q, r, f) = if edges <= u32::MAX as usize {
        sybilfuse_trace::<u32>(&a, &b, &weights, &degrees, &initial, iterations)?
    } else {
        sybilfuse_trace::<u64>(&a, &b, &weights, &degrees, &initial, iterations)?
    };
    let q_f: Vec<_> = f.par_iter().zip(&degrees).map(|(&f, &d)| f / d).collect();
    let r_f: Vec<_> = f.par_iter().zip(&degrees).map(|(&f, &d)| f % d).collect();
    let minimum = *f.iter().min().unwrap();
    let automatic = cutoff.is_none();
    let cutoff = cutoff.unwrap_or(minimum);
    if cutoff > minimum {
        return Err(format!(
            "cutoff {cutoff} exceeds the minimum final raw score {minimum}"
        ));
    }
    if automatic {
        println!(
            "SybilFuse: automatically selected cutoff={cutoff} from the measured minimum raw score; specify --cutoff for an independent criterion."
        );
    }
    let l_q = trust_digits(&q, 64, limb_bits)?;
    let l_r = trust_digits(&r, r_bits, limb_bits)?;
    let l_g = remainder_digits(&r, &degrees, r_bits, limb_bits)?;
    let l_q_f = trust_digits(&q_f, 64, limb_bits)?;
    let l_r_f = trust_digits(&r_f, r_bits, limb_bits)?;
    let l_g_f = remainder_digits(&r_f, &degrees, r_bits, limb_bits)?;
    let l_f = trust_digits(&f, 64, limb_bits)?;
    let mut l_j = zeros::<u16>(vertices * (64 / limb_bits))?;
    l_j.par_chunks_exact_mut(64 / limb_bits)
        .zip(&f)
        .for_each(|(limbs, &value)| split_limbs(value - cutoff, limb_bits, limbs));
    let mut c_limb = zeros::<u64>(1 << limb_bits)?;
    for digits in [&l_q, &l_r, &l_g, &l_q_f, &l_r_f, &l_g_f, &l_f, &l_j] {
        for &digit in digits {
            c_limb[digit as usize] += 1;
        }
    }
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("h", Data::Uint(iterations.ilog2() as u64)),
        ("iterations", Data::Uint(iterations as u64)),
        ("scale_bits", Data::Uint(score_bits as u64)),
        ("weight_bits", Data::Uint(weight_bits as u64)),
        ("node_min", Data::Uint(node_min)),
        ("node_max", Data::Uint(node_max)),
        ("edge_min", Data::Uint(edge_min)),
        ("edge_max", Data::Uint(edge_max)),
        ("cutoff", Data::Uint(cutoff)),
        ("limb_bits", Data::Uint(limb_bits as u64)),
        ("l", Data::Uint((64usize / limb_bits).ilog2() as u64)),
        ("r_bits", Data::Uint(r_bits as u64)),
        ("l_r", Data::Uint((r_bits / limb_bits).ilog2() as u64)),
        ("cutoff_autogenerated", Data::Json(json!(automatic))),
        ("A", Data::U64(a)),
        ("B", Data::U64(b)),
        ("c_A", Data::U64(c_a)),
        ("c_B", Data::U64(c_b)),
        ("W", Data::U64(weights)),
        ("c_W", Data::U64(c_w)),
        ("D", Data::U64(degrees)),
        ("I", Data::U64(initial)),
        ("Q", Data::U64(q)),
        ("R", Data::U64(r)),
        ("Q_F", Data::U64(q_f)),
        ("R_F", Data::U64(r_f)),
        ("F", Data::U64(f)),
        ("L_Q", Data::U16(l_q)),
        ("L_R", Data::U16(l_r)),
        ("L_G", Data::U16(l_g)),
        ("L_Q_F", Data::U16(l_q_f)),
        ("L_R_F", Data::U16(l_r_f)),
        ("L_G_F", Data::U16(l_g_f)),
        ("L_F", Data::U16(l_f)),
        ("L_J", Data::U16(l_j)),
        ("c_limb", Data::U64(c_limb)),
    ]))
}

fn split_limbs(value: u64, limb_bits: usize, limbs: &mut [u16]) {
    for (index, limb) in limbs.iter_mut().enumerate() {
        *limb = ((value >> (limb_bits * index)) & ((1u64 << limb_bits) - 1)) as u16;
    }
}

/// Integer-time CopyCatch: exact comparisons and floor-quantized centers.
pub(crate) struct CopyCatchConfig {
    pub iterations: usize,
    pub clusters: usize,
    pub pages: usize,
    pub min_users: u64,
    pub delta: u64,
    pub rho_num: u64,
    pub rho_den: u64,
    pub timestamp_bits: usize,
    pub plant_users: usize,
}

impl Default for CopyCatchConfig {
    fn default() -> Self {
        Self {
            iterations: 4,
            clusters: 1,
            pages: 8,
            min_users: 50,
            delta: 16,
            rho_num: 95,
            rho_den: 100,
            timestamp_bits: 16,
            plant_users: 0,
        }
    }
}

pub(crate) struct CopyCatchState {
    pub centers: Vec<u64>,
    pub selected_pages: Vec<bool>,
}

pub(crate) struct CopyCatchStep {
    pub scores: Vec<u64>,
    pub members: Vec<bool>,
    pub count: Vec<u64>,
    pub sum: Vec<u64>,
    pub vsum: Vec<u64>,
}

pub(crate) struct CopyCatchTrace {
    pub states: Vec<CopyCatchState>,
    pub steps: Vec<CopyCatchStep>,
}

fn copycatch_validate(config: &CopyCatchConfig, users: usize, pages: usize) -> Result<(), String> {
    if users == 0
        || pages == 0
        || !users.is_power_of_two()
        || !pages.is_power_of_two()
        || users > u32::MAX as usize
        || pages > u32::MAX as usize
        || !config.iterations.is_power_of_two()
        || config.iterations > 1024
        || !config.clusters.is_power_of_two()
        || config.clusters > 1 << 16
        || config.pages == 0
        || config.pages > pages
        || config.min_users == 0
        || config.min_users >= 1 << 63
        || config.rho_num == 0
        || config.rho_num > config.rho_den
        || config.rho_den >= 1 << 32
        || !matches!(config.timestamp_bits, 8 | 16 | 32)
    {
        return Err("invalid CopyCatch dimensions, iterations, cluster size, timestamp width, or thresholds".into());
    }
    if config.delta >= 1u64 << config.timestamp_bits {
        return Err("CopyCatch delta must fit the timestamp domain".into());
    }
    Ok(())
}

/// Build sparse adjacency once. Every iteration scans user/page incident edges
/// in parallel; timestamp-match vectors of edge length are never materialized.
pub(crate) fn copycatch_trace(
    a: &[u32],
    b: &[u32],
    time: &[u64],
    seed_pages: &[u32],
    seed_centers: &[u64],
    config: &CopyCatchConfig,
    users: usize,
    pages: usize,
) -> Result<CopyCatchTrace, String> {
    if a.len() <= u32::MAX as usize {
        copycatch_trace_indexed::<u32>(a, b, time, seed_pages, seed_centers, config, users, pages)
    } else {
        copycatch_trace_indexed::<u64>(a, b, time, seed_pages, seed_centers, config, users, pages)
    }
}

fn copycatch_trace_indexed<I: EdgeIndex + Sync>(
    a: &[u32],
    b: &[u32],
    time: &[u64],
    seed_pages: &[u32],
    seed_centers: &[u64],
    config: &CopyCatchConfig,
    users: usize,
    pages: usize,
) -> Result<CopyCatchTrace, String> {
    copycatch_validate(config, users, pages)?;
    if a.len() != b.len()
        || a.len() != time.len()
        || seed_pages.len() != config.clusters
        || seed_centers.len() != config.clusters * pages
        || seed_pages.iter().any(|&page| page as usize >= pages)
        || seed_centers
            .iter()
            .any(|&center| center >= 1u64 << config.timestamp_bits)
    {
        return Err("invalid CopyCatch graph or seed shapes".into());
    }
    let mut offsets = [zeros::<usize>(users + 1)?, zeros::<usize>(pages + 1)?];
    for ((&user, &page), &timestamp) in a.iter().zip(b).zip(time) {
        if user as usize >= users
            || page as usize >= pages
            || timestamp >= 1u64 << config.timestamp_bits
        {
            return Err("CopyCatch endpoint or timestamp is outside its domain".into());
        }
        offsets[0][user as usize + 1] += 1;
        offsets[1][page as usize + 1] += 1;
    }
    for axis in &mut offsets {
        for index in 1..axis.len() {
            axis[index] += axis[index - 1];
        }
    }
    let mut cursor = [offsets[0][..users].to_vec(), offsets[1][..pages].to_vec()];
    let mut incident = [zeros::<I>(a.len())?, zeros::<I>(a.len())?];
    for (edge, (&user, &page)) in a.iter().zip(b).enumerate() {
        for (axis, vertex) in [(0, user as usize), (1, page as usize)] {
            incident[axis][cursor[axis][vertex]] = I::from_index(edge);
            cursor[axis][vertex] += 1;
        }
    }
    drop(cursor);
    for user in 0..users {
        let row = &mut incident[0][offsets[0][user]..offsets[0][user + 1]];
        row.sort_unstable_by_key(|edge| b[edge.index()]);
        if row
            .windows(2)
            .any(|pair| b[pair[0].index()] == b[pair[1].index()])
        {
            return Err("CopyCatch graph contains duplicate user-Page edges".into());
        }
    }
    let width = config
        .clusters
        .checked_mul(pages)
        .ok_or("CopyCatch trace size overflow")?;
    let user_width = config
        .clusters
        .checked_mul(users)
        .ok_or("CopyCatch trace size overflow")?;
    let mut initial = CopyCatchState {
        centers: seed_centers.to_vec(),
        selected_pages: zeros(width)?,
    };
    for cluster in 0..config.clusters {
        initial.selected_pages[cluster * pages + seed_pages[cluster] as usize] = true;
    }
    let mut trace = CopyCatchTrace {
        states: vec![initial],
        steps: Vec::new(),
    };
    for iteration in 0..=config.iterations {
        let current = trace.states.last().unwrap();
        let selected: Vec<usize> = current
            .selected_pages
            .chunks_exact(pages)
            .map(|row| row.iter().filter(|&&bit| bit).count())
            .collect();
        let mut scores = zeros::<u64>(user_width)?;
        scores
            .par_iter_mut()
            .enumerate()
            .for_each(|(index, score)| {
                let (cluster, user) = (index / users, index % users);
                *score = incident[0][offsets[0][user]..offsets[0][user + 1]]
                    .iter()
                    .filter(|&&entry| {
                        let edge = entry.index();
                        let page = b[edge] as usize;
                        current.selected_pages[cluster * pages + page]
                            && time[edge].abs_diff(current.centers[cluster * pages + page])
                                <= config.delta
                    })
                    .count() as u64;
            });
        let members: Vec<_> = scores
            .par_iter()
            .enumerate()
            .map(|(index, &score)| {
                u128::from(config.rho_den) * u128::from(score)
                    >= u128::from(config.rho_num) * selected[index / users] as u128
            })
            .collect();
        let statistics: Vec<[u64; 3]> = (0..width)
            .into_par_iter()
            .map(|index| {
                let (cluster, page) = (index / pages, index % pages);
                let center = current.centers[index];
                let mut stats = [0u64; 3];
                for &entry in &incident[1][offsets[1][page]..offsets[1][page + 1]] {
                    let edge = entry.index();
                    let distance = time[edge].abs_diff(center);
                    if members[cluster * users + a[edge] as usize] && distance <= config.delta {
                        stats[0] = stats[0].checked_add(1).ok_or("CopyCatch count overflow")?;
                        stats[1] = stats[1]
                            .checked_add(time[edge])
                            .ok_or("CopyCatch sum overflow")?;
                        stats[2] = stats[2]
                            .checked_add(distance * distance)
                            .ok_or("CopyCatch moment overflow")?;
                    }
                }
                Ok(stats)
            })
            .collect::<Result<_, String>>()?;
        let mut step = CopyCatchStep {
            scores,
            members,
            count: zeros(width)?,
            sum: zeros(width)?,
            vsum: zeros(width)?,
        };
        for (index, [count, sum, vsum]) in statistics.into_iter().enumerate() {
            step.count[index] = count;
            step.sum[index] = sum;
            step.vsum[index] = vsum;
        }
        if iteration < config.iterations {
            let mut next = CopyCatchState {
                centers: zeros(width)?,
                selected_pages: zeros(width)?,
            };
            next.centers
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, center)| {
                    *center = if step.count[index] == 0 {
                        current.centers[index]
                    } else {
                        step.sum[index] / step.count[index]
                    };
                });
            next.selected_pages
                .par_chunks_mut(pages)
                .enumerate()
                .for_each(|(cluster, row)| {
                    let base = cluster * pages;
                    let mut order: Vec<_> = (0..pages).collect();
                    order.select_nth_unstable_by(config.pages - 1, |&a, &b| {
                        step.count[base + b]
                            .cmp(&step.count[base + a])
                            .then(step.vsum[base + a].cmp(&step.vsum[base + b]))
                            .then(a.cmp(&b))
                    });
                    for &page in &order[..config.pages] {
                        row[page] = true;
                    }
                });
            trace.states.push(next);
        }
        trace.steps.push(step);
    }
    Ok(trace)
}

fn packed_bits(bits: &[bool]) -> Result<BinaryInput, String> {
    let mut words = zeros::<u64>(bits.len().div_ceil(64))?;
    words.par_iter_mut().enumerate().for_each(|(word, output)| {
        for (bit, &value) in bits[word * 64..((word + 1) * 64).min(bits.len())]
            .iter()
            .enumerate()
        {
            *output |= u64::from(value) << bit;
        }
    });
    Ok(BinaryInput {
        words,
        sparse: None,
    })
}

fn comparison_gap(left: u128, right: u128, bits: usize) -> Result<(bool, u64), String> {
    let result = left >= right;
    let gap = left as i128 - right as i128 + if result { 0 } else { 1i128 << bits };
    Ok((
        result,
        u64::try_from(gap).map_err(|_| "CopyCatch comparison exceeds its integer width")?,
    ))
}

/// Generate sparse Likes and optional synchronized users for negative tests.
pub(crate) fn copycatch(
    n: usize,
    p: usize,
    m: usize,
    config: &CopyCatchConfig,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if n >= 32 || p >= 32 || n + p >= 63 || m >= 63 {
        return Err("CopyCatch requires n,p<32, n+p<63, and m<63".into());
    }
    let (users, pages, edges) = (dimension(n)?, dimension(p)?, dimension(m)?);
    copycatch_validate(config, users, pages)?;
    let planted = config
        .plant_users
        .checked_mul(config.clusters)
        .and_then(|users| users.checked_mul(config.pages))
        .ok_or("CopyCatch planted graph size overflow")?;
    if config
        .plant_users
        .checked_mul(config.clusters)
        .is_none_or(|count| count > users)
        || planted > edges
    {
        return Err(
            "planted users and their Page edges must fit the requested graph dimensions".into(),
        );
    }
    let domain = (users as u64) * (pages as u64);
    let mut fixed = zeros::<u64>(planted)?;
    for cluster in 0..config.clusters {
        for offset in 0..config.plant_users {
            for page in 0..config.pages {
                let user = cluster * config.plant_users + offset;
                let target = (cluster * config.pages + page) % pages;
                fixed[(cluster * config.plant_users + offset) * config.pages + page] =
                    (user * pages + target) as u64;
            }
        }
    }
    fixed.par_sort_unstable();
    let mut extra = sample(domain - planted as u64, edges - planted, rng)?;
    let mut skipped = 0;
    for rank in &mut extra {
        while skipped < fixed.len() && fixed[skipped] <= *rank + skipped as u64 {
            skipped += 1;
        }
        *rank += skipped as u64;
    }
    fixed.extend(extra);
    fixed.par_sort_unstable();
    let mut a = zeros::<u32>(edges)?;
    let mut b = zeros::<u32>(edges)?;
    let mut time = zeros::<u64>(edges)?;
    random_ranks(&mut time, 1u64 << config.timestamp_bits, rng);
    let mut seeds = Vec::with_capacity(config.clusters);
    for (edge, &rank) in fixed.iter().enumerate() {
        a[edge] = (rank / pages as u64) as u32;
        b[edge] = (rank % pages as u64) as u32;
        if config.plant_users > 0 {
            let user = a[edge] as usize;
            let cluster = user / config.plant_users;
            if cluster < config.clusters {
                let first = (cluster * config.pages) % pages;
                let page = b[edge] as usize;
                if (page + pages - first) % pages < config.pages {
                    time[edge] = ((cluster as u64 + 1) * (2 * config.delta + 1))
                        % (1u64 << config.timestamp_bits);
                }
            }
        }
    }
    for cluster in 0..config.clusters {
        let edge = if config.plant_users == 0 {
            rng.gen_range(0..edges)
        } else {
            let key =
                (cluster * config.plant_users * pages + (cluster * config.pages) % pages) as u64;
            fixed
                .binary_search(&key)
                .map_err(|_| "missing planted CopyCatch seed")?
        };
        seeds.push(edge);
    }
    drop(fixed);
    println!(
        "CopyCatch: generating {users} users, {pages} Pages, {edges} Likes and {} searches...",
        config.clusters
    );
    copycatch_from_edges(n, p, a, b, time, seeds, config, limb_bits)
}

/// Serialize all mapper/reducer witnesses; values are never repaired during proving.
pub(crate) fn copycatch_from_edges(
    n: usize,
    p: usize,
    a: Vec<u32>,
    b: Vec<u32>,
    time: Vec<u64>,
    seed_edges: Vec<usize>,
    config: &CopyCatchConfig,
    limb_bits: usize,
) -> Result<Document, String> {
    if n >= 32
        || p >= 32
        || n + p >= 63
        || !a.len().is_power_of_two()
        || a.len() != b.len()
        || a.len() != time.len()
        || seed_edges.len() != config.clusters
        || !matches!(limb_bits, 8 | 16)
        || limb_bits > config.timestamp_bits
    {
        return Err("invalid CopyCatch graph shapes, seed count, or limb width".into());
    }
    let (users, pages, edges) = (dimension(n)?, dimension(p)?, a.len());
    copycatch_validate(config, users, pages)?;
    if a.iter().any(|&user| user as usize >= users)
        || b.iter().any(|&page| page as usize >= pages)
        || time
            .iter()
            .any(|&value| value >= 1u64 << config.timestamp_bits)
    {
        return Err("CopyCatch endpoint or timestamp is outside its domain".into());
    }
    let m = edges.ilog2() as usize;
    let h = config.iterations.ilog2() as usize;
    let g = config.clusters.ilog2() as usize;
    let hc = h + 1 + g;
    let rank_window = (edges as u128)
        .checked_mul(u128::from(config.delta) * u128::from(config.delta))
        .and_then(|value| value.checked_add(1))
        .and_then(|value| u64::try_from(value).ok())
        .ok_or("CopyCatch ranking window exceeds u64")?;
    (edges as u128)
        .checked_mul(u128::from(rank_window))
        .and_then(|value| value.checked_add(1))
        .and_then(|value| value.checked_mul(pages as u128))
        .ok_or("CopyCatch page ranks exceed u128")?;
    if m + config.timestamp_bits >= 64
        || (config.rho_den as u128) * (edges as u128) >= 1u128 << 64
        || (config.rho_num as u128) * (pages as u128) >= 1u128 << 64
    {
        return Err("CopyCatch arithmetic exceeds the protocol's integer bounds".into());
    }
    let keys: Vec<_> = a
        .iter()
        .zip(&b)
        .map(|(&user, &page)| (user as u64) * (pages as u64) + u64::from(page))
        .collect();
    if keys.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(
            "CopyCatch edges must be strictly sorted and contain no duplicate user-Page pairs"
                .into(),
        );
    }
    let mut key_gap = zeros::<u64>(edges)?;
    for edge in 0..edges {
        let following = if edge + 1 == edges {
            (users as u64) * (pages as u64)
        } else {
            keys[edge + 1]
        };
        key_gap[edge] = following
            .checked_sub(keys[edge] + 1)
            .ok_or("CopyCatch edge key is out of range")?;
    }
    drop(keys);
    let mut seed_pages = Vec::with_capacity(config.clusters);
    let mut seed_centers = zeros::<u64>(config.clusters * pages)?;
    for (cluster, &edge) in seed_edges.iter().enumerate() {
        if edge >= edges {
            return Err("CopyCatch seed edge is out of bounds".into());
        }
        seed_pages.push(b[edge]);
        let user = a[edge];
        let first = a.partition_point(|&value| value < user);
        let last = a.partition_point(|&value| value <= user);
        for index in first..last {
            seed_centers[cluster * pages + b[index] as usize] = time[index];
        }
    }
    let trace = copycatch_trace(
        &a,
        &b,
        &time,
        &seed_pages,
        &seed_centers,
        config,
        users,
        pages,
    )?;
    let frames = dimension(hc)?;
    let page_len = frames
        .checked_mul(pages)
        .ok_or("CopyCatch page trace size overflow")?;
    let user_len = frames
        .checked_mul(users)
        .ok_or("CopyCatch user trace size overflow")?;
    let edge_len = frames
        .checked_mul(edges)
        .ok_or("CopyCatch edge trace size overflow")?;
    let mut center = zeros::<u64>(page_len)?;
    let mut selected = zeros::<bool>(page_len)?;
    let mut score = zeros::<u64>(user_len)?;
    let mut member = zeros::<bool>(user_len)?;
    let mut count = zeros::<u64>(page_len)?;
    let mut sum = zeros::<u64>(page_len)?;
    let mut variance = zeros::<u64>(page_len)?;
    let mut remainder = zeros::<u64>(page_len)?;
    let mut mean_gap = zeros::<u64>(page_len)?;
    let mut zero = zeros::<bool>(page_len)?;
    let mut time_match = zeros::<bool>(edge_len)?;
    let mut time_gap = zeros::<u64>(edge_len)?;
    let mut threshold_gap = zeros::<u64>(user_len)?;
    let mut cut = vec!["0".to_owned(); frames];
    let mut rank_gap = vec!["0".to_owned(); page_len];
    for t in 0..2 * config.iterations {
        let state = &trace.states[t.min(config.iterations)];
        let base = t * config.clusters * pages;
        center[base..base + state.centers.len()].copy_from_slice(&state.centers);
        selected[base..base + state.selected_pages.len()].copy_from_slice(&state.selected_pages);
        if t > config.iterations {
            continue;
        }
        let step = &trace.steps[t];
        score[t * config.clusters * users..(t + 1) * config.clusters * users]
            .copy_from_slice(&step.scores);
        member[t * config.clusters * users..(t + 1) * config.clusters * users]
            .copy_from_slice(&step.members);
        count[base..base + step.count.len()].copy_from_slice(&step.count);
        sum[base..base + step.sum.len()].copy_from_slice(&step.sum);
        variance[base..base + step.vsum.len()].copy_from_slice(&step.vsum);
        for index in 0..step.count.len() {
            let value = step.count[index];
            zero[base + index] = value == 0;
            remainder[base + index] = if value == 0 {
                0
            } else {
                step.sum[index] % value
            };
            mean_gap[base + index] = if value == 0 {
                0
            } else {
                value - 1 - remainder[base + index]
            };
        }
        time_match[t * config.clusters * edges..(t + 1) * config.clusters * edges]
            .par_iter_mut()
            .zip(&mut time_gap[t * config.clusters * edges..(t + 1) * config.clusters * edges])
            .enumerate()
            .try_for_each(|(index, (flag, gap))| {
                let (cluster, edge) = (index / edges, index % edges);
                let distance =
                    time[edge].abs_diff(state.centers[cluster * pages + b[edge] as usize]) as u128;
                (*flag, *gap) = comparison_gap(
                    u128::from(config.delta) * u128::from(config.delta),
                    distance * distance,
                    2 * config.timestamp_bits,
                )?;
                Ok::<_, String>(())
            })?;
        for cluster in 0..config.clusters {
            let frame = t * config.clusters + cluster;
            let cardinality = if t == 0 { 1 } else { config.pages };
            for user in 0..users {
                let index = cluster * users + user;
                let (_, gap) = comparison_gap(
                    u128::from(config.rho_den) * u128::from(step.scores[index]),
                    u128::from(config.rho_num) * (cardinality as u128),
                    64,
                )?;
                threshold_gap[frame * users + user] = gap;
            }
            if t < config.iterations {
                let base = cluster * pages;
                let ranks: Vec<_> = (0..pages)
                    .map(|page| {
                        ((step.count[base + page] as u128) * (rank_window as u128)
                            - step.vsum[base + page] as u128)
                            * (pages as u128)
                            + (pages - 1 - page) as u128
                    })
                    .collect();
                let mut order = ranks.clone();
                order.select_nth_unstable_by(config.pages - 1, |a, b| b.cmp(a));
                let cutoff = order[config.pages - 1];
                cut[frame] = cutoff.to_string();
                for page in 0..pages {
                    rank_gap[frame * pages + page] = ranks[page].wrapping_sub(cutoff).to_string();
                }
            }
        }
    }
    let final_gap: Vec<_> = trace.steps[config.iterations]
        .members
        .chunks_exact(users)
        .map(|row| config.min_users as i64 - 1 - row.iter().filter(|&&bit| bit).count() as i64)
        .collect();
    let c_a = histogram(&a, users)?;
    let c_b = histogram(&b, pages)?;
    let mut data = document([
        ("n", Data::Uint(n as u64)),
        ("p", Data::Uint(p as u64)),
        ("m", Data::Uint(m as u64)),
        ("h", Data::Uint(h as u64)),
        ("g", Data::Uint(g as u64)),
        ("hc", Data::Uint(hc as u64)),
        ("iterations", Data::Uint(config.iterations as u64)),
        ("clusters", Data::Uint(config.clusters as u64)),
        ("pages", Data::Uint(config.pages as u64)),
        ("min_users", Data::Uint(config.min_users)),
        ("delta", Data::Uint(config.delta)),
        ("rho_num", Data::Uint(config.rho_num)),
        ("rho_den", Data::Uint(config.rho_den)),
        ("timestamp_bits", Data::Uint(config.timestamp_bits as u64)),
        (
            "time_cmp_bits",
            Data::Uint((2 * config.timestamp_bits) as u64),
        ),
        ("rank_window", Data::Uint(rank_window)),
        ("limb_bits", Data::Uint(limb_bits as u64)),
        ("A", Data::U32(a)),
        ("B", Data::U32(b)),
        ("Time", Data::U64(time)),
        ("KeyGap", Data::U64(key_gap)),
        ("c_A", Data::U64(c_a)),
        ("c_B", Data::U64(c_b)),
        ("Center", Data::U64(center)),
        ("Selected", Data::Binary(packed_bits(&selected)?)),
        ("Score", Data::U64(score)),
        ("Member", Data::Binary(packed_bits(&member)?)),
        ("Count", Data::U64(count)),
        ("Sum", Data::U64(sum)),
        ("Variance", Data::U64(variance)),
        ("Remainder", Data::U64(remainder)),
        ("MeanGap", Data::U64(mean_gap)),
        ("Zero", Data::Binary(packed_bits(&zero)?)),
        ("TimeMatch", Data::Binary(packed_bits(&time_match)?)),
        ("TimeGap", Data::U64(time_gap)),
        ("ThresholdGap", Data::U64(threshold_gap)),
        ("Cut", Data::Json(json!(cut))),
        ("RankGap", Data::Json(json!(rank_gap))),
        ("FinalGap", Data::Json(json!(final_gap))),
    ]);
    for (cluster, &edge) in seed_edges.iter().enumerate() {
        let Data::U32(a) = &data["A"] else {
            unreachable!()
        };
        let Data::U32(b) = &data["B"] else {
            unreachable!()
        };
        let (user, page) = (a[edge], b[edge]);
        data.insert(format!("seed_edge_{cluster}"), Data::Uint(edge as u64));
        data.insert(format!("seed_user_{cluster}"), Data::Uint(u64::from(user)));
        data.insert(format!("seed_page_{cluster}"), Data::Uint(u64::from(page)));
    }
    Ok(data)
}

pub(crate) fn public_setup(bits: usize, table: &[u64]) -> Result<Value, String> {
    if bits > 32 || table.len() != dimension(bits)? {
        return Err("f table has an incorrect setup dimension".into());
    }
    let values: Vec<_> = table.iter().copied().map(Fr::from).collect();
    let key = GeneralKey::new(bits, 1 << (bits / 2));
    let (commitment, _) = key.commit_unblinded(&values);
    Ok(json!({"key":key.to_bytes()?,"commitment":GeneralKey::commitment_bytes(&commitment)?}))
}

#[derive(Serialize, Deserialize)]
struct SetupCache {
    f_bits: usize,
    weight_scale: u64,
    max_weight: u64,
    f: Vec<u64>,
    setup: Value,
}

fn write_json(path: &Path, document: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let mut writer = BufWriter::with_capacity(1 << 20, File::create(path)?);
    serde_json::to_writer(&mut writer, document)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn add_setup(data: &mut Document, filename: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let uint = |key: &str| match data.get(key) {
        Some(Data::Uint(n)) => *n,
        _ => unreachable!(),
    };
    let (bits, scale, maximum) = (
        uint("f_bits") as usize,
        uint("weight_scale"),
        uint("max_weight"),
    );
    let Data::U64(table) = &data["f"] else {
        unreachable!()
    };
    let default = PathBuf::from(format!("fraudar_setup_{bits}_{scale}.json"));
    let path = filename.unwrap_or(&default);
    let existing = File::open(path)
        .ok()
        .and_then(|file| serde_json::from_reader::<_, SetupCache>(BufReader::new(file)).ok());
    // Stale caches (other tables, keys, or transcript parameters) are rebuilt.
    let valid = |cache: &SetupCache| -> Option<()> {
        let object = &cache.setup["f"];
        let key: Vec<u8> = serde_json::from_value(object["key"].clone()).ok()?;
        let commitment: Vec<u8> = serde_json::from_value(object["commitment"].clone()).ok()?;
        let imported = GeneralKey::from_bytes(&key).ok()?;
        (imported.num_vars() == bits && imported.rows() == 1 << (bits / 2)).then_some(())?;
        imported
            .public_state_from_bytes(&commitment)
            .ok()
            .map(|_| ())
    };
    let setup = if let Some(cache) = existing.filter(|cache| {
        cache.f_bits == bits
            && cache.weight_scale == scale
            && cache.max_weight == maximum
            && cache.f == *table
            && valid(cache).is_some()
    }) {
        cache.setup
    } else {
        let setup = json!({"f":public_setup(bits,table)?});
        let cache = SetupCache {
            f_bits: bits,
            weight_scale: scale,
            max_weight: maximum,
            f: table.clone(),
            setup: setup.clone(),
        };
        write_json(path, &cache)?;
        setup
    };
    data.insert("setup".into(), Data::Json(setup));
    Ok(())
}

/// MIDAS' two Count-Min sketches are queried after each arrival, not at tick end.
pub(crate) struct MidasConfig {
    pub(crate) ticks: usize,
    pub(crate) sketch_rows: usize,
    pub(crate) sketch_bits: usize,
    pub(crate) threshold: Option<u64>,
}

fn midas_validate(
    n: usize,
    m: usize,
    config: &MidasConfig,
    limb_bits: usize,
) -> Result<(), String> {
    if n > 30
        || m > 31
        || !config.ticks.is_power_of_two()
        || config.ticks > 1 << 16
        || !config.sketch_rows.is_power_of_two()
        || config.sketch_rows > 16
        || !(1..=20).contains(&config.sketch_bits)
        || !matches!(limb_bits, 8 | 16)
    {
        return Err("MIDAS requires n<=30, m<=31, power-of-two ticks<=65536 and rows<=16, sketch bits 1..20, and 8/16-bit limbs".into());
    }
    Ok(())
}

pub(crate) fn midas(
    n: usize,
    m: usize,
    config: &MidasConfig,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    midas_validate(n, m, config, limb_bits)?;
    let (vertices, edges) = (dimension(n)?, dimension(m)?);
    println!("MIDAS: generating {vertices} vertices, {edges} timestamped edge arrivals...");
    let mut a = zeros::<u64>(edges)?;
    let mut b = zeros::<u64>(edges)?;
    random_ranks(&mut a, vertices as u64, rng);
    random_ranks(&mut b, vertices as u64, rng);
    let time = (0..edges)
        .map(|edge| ((edge as u128 * config.ticks as u128) / edges as u128 + 1) as u64)
        .collect();
    midas_from_edges(n, a, b, time, config, limb_bits, rng)
}

/// Generate from a supplied ordered stream, including repeated pairs and bursts.
pub(crate) fn midas_from_edges(
    n: usize,
    a: Vec<u64>,
    b: Vec<u64>,
    time: Vec<u64>,
    config: &MidasConfig,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if a.is_empty() || !a.len().is_power_of_two() || a.len() != b.len() || a.len() != time.len() {
        return Err("MIDAS stream arrays must have equal nonzero power-of-two lengths".into());
    }
    let (edges, m) = (a.len(), a.len().ilog2() as usize);
    midas_validate(n, m, config, limb_bits)?;
    let vertices = dimension(n)?;
    if a.iter().chain(&b).any(|&v| v as usize >= vertices)
        || time.iter().any(|&t| t == 0 || t as usize > config.ticks)
        || time.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(
            "MIDAS endpoints must be in range and timestamps positive, in range, and nondecreasing"
                .into(),
        );
    }
    const PRIME: u64 = (1 << 61) - 1;
    let (rows, width) = (config.sketch_rows, dimension(config.sketch_bits)?);
    let len = edges
        .checked_mul(rows)
        .ok_or("MIDAS trace length overflows usize")?;
    let mut prime_q = zeros::<u64>(len)?;
    let mut remainder = zeros::<u64>(len)?;
    let mut bucket_q = zeros::<u64>(len)?;
    let mut bucket = zeros::<u64>(len)?;
    let mut count_total = zeros::<u64>(len)?;
    let mut count_tick = zeros::<u64>(len)?;
    let mut hash_coefficients = Vec::with_capacity(rows);
    println!("MIDAS: computing {rows} sketch rows of {width} counters and sorted access traces...");
    for row in 0..rows {
        let hash_a = rng.gen_range(1..PRIME);
        let hash_b = rng.gen_range(1..PRIME);
        let hash_c = rng.gen_range(0..PRIME);
        hash_coefficients.push([hash_a, hash_b, hash_c]);
        let mut total = zeros::<u64>(width)?;
        let mut current = zeros::<u64>(width)?;
        let mut previous_tick = 0;
        for e in 0..edges {
            let k = row * edges + e;
            let hash = u128::from(hash_a) * u128::from(a[e])
                + u128::from(hash_b) * u128::from(b[e])
                + u128::from(hash_c);
            prime_q[k] = (hash / u128::from(PRIME)) as u64;
            remainder[k] = (hash % u128::from(PRIME)) as u64;
            bucket_q[k] = remainder[k] / width as u64;
            bucket[k] = remainder[k] % width as u64;
            if time[e] != previous_tick {
                current.fill(0);
                previous_tick = time[e];
            }
            let index = bucket[k] as usize;
            total[index] += 1;
            current[index] += 1;
            count_total[k] = total[index];
            count_tick[k] = current[index];
        }
    }
    let mut min_total = zeros::<u64>(edges)?;
    let mut min_tick = zeros::<u64>(edges)?;
    let mut select_total = zeros::<bool>(len)?;
    let mut select_tick = zeros::<bool>(len)?;
    let mut gap_total = zeros::<u64>(len)?;
    let mut gap_tick = zeros::<u64>(len)?;
    let mut required_threshold = 0u64;
    for e in 0..edges {
        let row_s = (0..rows)
            .min_by_key(|&row| count_total[row * edges + e])
            .unwrap();
        let row_a = (0..rows)
            .min_by_key(|&row| count_tick[row * edges + e])
            .unwrap();
        min_total[e] = count_total[row_s * edges + e];
        min_tick[e] = count_tick[row_a * edges + e];
        select_total[row_s * edges + e] = true;
        select_tick[row_a * edges + e] = true;
        for row in 0..rows {
            let k = row * edges + e;
            gap_total[k] = count_total[k] - min_total[e];
            gap_tick[k] = count_tick[k] - min_tick[e];
        }
        if time[e] > 1 {
            let difference =
                (u128::from(min_tick[e]) * u128::from(time[e])).abs_diff(u128::from(min_total[e]));
            let numerator = difference * difference;
            let denominator = u128::from(min_total[e]) * u128::from(time[e] - 1);
            let ceiling = numerator.div_ceil(denominator);
            required_threshold = required_threshold
                .max(u64::try_from(ceiling).map_err(|_| "MIDAS score threshold exceeds u64")?);
        }
    }
    let automatic = config.threshold.is_none();
    let threshold = config.threshold.unwrap_or(required_threshold);
    if automatic {
        println!(
            "MIDAS: automatic threshold {threshold} is the ceiling of the largest generated score; use --threshold for an independent bound."
        );
    } else if threshold < required_threshold {
        println!(
            "MIDAS: at least one edge exceeds threshold {threshold}; generated proof will reject."
        );
    }
    let score_slack: Vec<String> = (0..edges)
        .map(|e| {
            let difference =
                (u128::from(min_tick[e]) * u128::from(time[e])).abs_diff(u128::from(min_total[e]));
            let numerator = difference * difference;
            let budget = u128::from(threshold) * u128::from(min_total[e]) * u128::from(time[e] - 1);
            if budget >= numerator {
                (budget - numerator).to_string()
            } else {
                format!("-{}", numerator - budget)
            }
        })
        .collect();
    let time_gap = time
        .iter()
        .enumerate()
        .map(|(e, &t)| time.get(e + 1).copied().unwrap_or(config.ticks as u64 + 1) - t)
        .collect();
    let mut data = document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("h", Data::Uint(config.ticks.ilog2() as u64)),
        ("r", Data::Uint(rows.ilog2() as u64)),
        ("b", Data::Uint(config.sketch_bits as u64)),
        ("ticks", Data::Uint(config.ticks as u64)),
        ("sketch_rows", Data::Uint(rows as u64)),
        ("threshold", Data::Uint(threshold)),
        ("threshold_autogenerated", Data::Json(json!(automatic))),
        ("limb_bits", Data::Uint(limb_bits as u64)),
        (
            "key_bits",
            Data::Uint(
                if m + config.ticks.ilog2() as usize + config.sketch_bits <= 64 {
                    64
                } else {
                    128
                },
            ),
        ),
        (
            "group_bits",
            Data::Uint(
                if config.ticks.ilog2() as usize + config.sketch_bits <= 32 {
                    32
                } else {
                    64
                },
            ),
        ),
        (
            "score_bits",
            Data::Uint(
                if (u128::from(threshold) * edges as u128 * config.ticks as u128) < (1u128 << 64) {
                    64
                } else {
                    128
                },
            ),
        ),
        ("A", Data::U64(a)),
        ("B", Data::U64(b)),
        ("Time", Data::U64(time.clone())),
        ("TimeGap", Data::U64(time_gap)),
        ("MinTotal", Data::U64(min_total)),
        ("MinTick", Data::U64(min_tick)),
        ("HashPrimeQuotient", Data::U64(prime_q)),
        ("HashRemainder", Data::U64(remainder)),
        ("HashBucketQuotient", Data::U64(bucket_q)),
        ("Bucket", Data::U64(bucket.clone())),
        ("GapTotal", Data::U64(gap_total)),
        ("GapTick", Data::U64(gap_tick)),
        ("SelectorTotal", Data::Binary(packed_bits(&select_total)?)),
        ("SelectorTick", Data::Binary(packed_bits(&select_tick)?)),
        ("ScoreSlack", Data::Json(json!(score_slack))),
    ]);
    for (row, coefficients) in hash_coefficients.into_iter().enumerate() {
        for (name, value) in ["a", "b", "c"].into_iter().zip(coefficients) {
            data.insert(format!("hash_{name}_{row}"), Data::Uint(value));
        }
    }
    for (prefix, counts, limit) in [
        ("Total", count_total, width as u64),
        ("Tick", count_tick, config.ticks as u64 * width as u64),
    ] {
        let mut groups = zeros::<u64>(len)?;
        let mut indices = zeros::<u64>(len)?;
        let mut counters = zeros::<u64>(len)?;
        let mut same = zeros::<bool>(len)?;
        let mut key_gap = vec![String::new(); len];
        let mut group_gap = zeros::<u64>(len)?;
        for row in 0..rows {
            let group = |e: usize| {
                bucket[row * edges + e]
                    + if prefix == "Tick" {
                        (time[e] - 1) * width as u64
                    } else {
                        0
                    }
            };
            let mut order: Vec<usize> = (0..edges).collect();
            order.par_sort_unstable_by_key(|&e| (group(e), e));
            for position in 0..edges {
                let e = order[position];
                let k = row * edges + position;
                let value = group(e);
                let (next_group, next_index) = order
                    .get(position + 1)
                    .map(|&next| (group(next), next as u64))
                    .unwrap_or((limit, 0));
                groups[k] = value;
                indices[k] = e as u64;
                counters[k] = counts[row * edges + e];
                same[k] = next_group == value;
                group_gap[k] = if same[k] { 0 } else { next_group - value - 1 };
                let key = u128::from(value) * edges as u128 + e as u128;
                let next_key = u128::from(next_group) * edges as u128 + u128::from(next_index);
                key_gap[k] = (next_key - key - 1).to_string();
            }
        }
        data.insert(format!("Count{prefix}"), Data::U64(counts));
        data.insert(format!("{prefix}Group"), Data::U64(groups));
        data.insert(format!("{prefix}Index"), Data::U64(indices));
        data.insert(format!("{prefix}Count"), Data::U64(counters));
        data.insert(format!("{prefix}Same"), Data::Binary(packed_bits(&same)?));
        data.insert(format!("{prefix}KeyGap"), Data::Json(json!(key_gap)));
        data.insert(format!("{prefix}GroupGap"), Data::U64(group_gap));
    }
    Ok(data)
}

/// Paper-defined RICC (SybilSCAR backbone), with exact signed floor rounding.
/// Sampling seeds are public detector randomness and must be fixed independently
/// after the accepted graph and original training labels, not chosen by a prover.
pub(crate) fn ricc(
    n: usize,
    m: usize,
    rounds: usize,
    iterations: usize,
    score_bits: usize,
    training_per_class: Option<usize>,
    sample_count: Option<usize>,
    max_sybil: Option<u64>,
    limb_bits: usize,
    rng: &mut StdRng,
) -> Result<Document, String> {
    use rand::seq::SliceRandom;
    if !(2..32).contains(&n)
        || m >= 63
        || !rounds.is_power_of_two()
        || rounds > 128
        || !iterations.is_power_of_two()
        || iterations > 1024
        || !(8..=50).contains(&score_bits)
        || !matches!(limb_bits, 8 | 16)
    {
        return Err("ricc requires 2 <= n < 32, m < 63, power-of-two rounds <= 128, power-of-two iterations <= 1024, score-bits in [8,50], and limb-bits 8 or 16".into());
    }
    let (vertices, edges) = (dimension(n)?, dimension(m)?);
    let (a, b) = connected_simple_graph(vertices, edges, rng)?;
    let c_a = histogram(&a, vertices)?;
    let c_b = histogram(&b, vertices)?;
    let degree: Vec<u64> = c_a.iter().zip(&c_b).map(|(a, b)| a + b).collect();
    let mut offsets = zeros::<usize>(vertices + 1)?;
    for v in 0..vertices {
        offsets[v + 1] = offsets[v]
            .checked_add(degree[v] as usize)
            .ok_or("RICC adjacency size overflow")?;
    }
    let mut adjacent = zeros::<u32>(offsets[vertices])?;
    let mut cursor = offsets[..vertices].to_vec();
    for (&u, &v) in a.iter().zip(&b) {
        adjacent[cursor[u as usize]] = v as u32;
        cursor[u as usize] += 1;
        adjacent[cursor[v as usize]] = u as u32;
        cursor[v as usize] += 1;
    }
    drop(cursor);
    let max_degree = *degree.iter().max().unwrap();
    let weight_den = (2 * max_degree).next_power_of_two();
    let weight_bits = weight_den.ilog2() as usize;
    let largest_den = 5 * weight_den;
    let r_bits = [8usize, 16, 32, 64]
        .into_iter()
        .find(|&b| b >= limb_bits && u128::from(largest_den) <= (1u128 << b))
        .unwrap_or(64);
    let training = training_per_class.unwrap_or((vertices / 32).max(1));
    let sampled = sample_count.unwrap_or(training);
    if training == 0
        || training.checked_mul(2).is_none_or(|v| v > vertices)
        || sampled == 0
        || sampled > vertices / 2
    {
        return Err(
            "RICC requires 0 < 2*training-per-class <= users and 0 < sample-count <= users/2"
                .into(),
        );
    }
    let h = iterations.ilog2() as usize;
    let g = rounds.ilog2() as usize;
    let run_bits = g + 1;
    let runs = 2 * rounds - 1;
    let theta = 1u64 << score_bits;
    let offset = 1u64 << (score_bits + 10);
    let learning_den = 200u64;
    let mut order: Vec<usize> = (0..vertices).collect();
    order.shuffle(rng);
    let mut train_p = zeros::<u64>(vertices.div_ceil(64))?;
    let mut train_n = zeros::<u64>(vertices.div_ceil(64))?;
    let mut trained = zeros::<bool>(vertices)?;
    let mut prior = zeros::<u64>(dimension(run_bits + n)?)?;
    let mut posterior = zeros::<u64>(dimension(run_bits + n)?)?;
    prior[..vertices].fill(offset);
    for (i, &v) in order[..2 * training].iter().enumerate() {
        trained[v] = true;
        if i < training {
            train_p[v / 64] |= 1 << (v % 64);
            prior[v] += theta;
        } else {
            train_n[v / 64] |= 1 << (v % 64);
            prior[v] -= theta;
        }
    }
    let outer_len = dimension(g + n)?;
    let mut labels = zeros::<u64>(outer_len.div_ceil(64))?;
    let mut samples = zeros::<u64>(outer_len.div_ceil(64))?;
    let mut label_gap = zeros::<u64>(outer_len)?;
    let mut priority_gap = zeros::<u64>(outer_len)?;
    let mut learn_r = zeros::<u64>(outer_len)?;
    let mut cuts_p = vec![1u64; rounds];
    let mut cuts_n = vec![1u64; rounds];
    let mut result = document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("h", Data::Uint(h as u64)),
        ("g", Data::Uint(g as u64)),
        ("run_bits", Data::Uint(run_bits as u64)),
        ("rounds", Data::Uint(rounds as u64)),
        ("iterations", Data::Uint(iterations as u64)),
        ("score_bits", Data::Uint(score_bits as u64)),
        ("theta", Data::Uint(theta)),
        ("offset", Data::Uint(offset)),
        ("weight_bits", Data::Uint(weight_bits as u64)),
        ("r_bits", Data::Uint(r_bits as u64)),
        ("learning_den", Data::Uint(learning_den)),
        ("training_per_class", Data::Uint(training as u64)),
        ("sample_count", Data::Uint(sampled as u64)),
        ("limb_bits", Data::Uint(limb_bits as u64)),
    ]);
    // The constant edge coefficient is 2W=1/weight_den; rho=4/5 during
    // optimization and rho=1 in the final run, as in paper Eq. (4).
    let classify = |q: &[u64],
                    rho_num: i128,
                    rho_den: i128|
     -> Result<(Vec<u64>, Vec<u64>, Vec<u64>), String> {
        let den = rho_den * i128::from(weight_den);
        let mut current = q.to_vec();
        let mut x = zeros::<u64>(dimension(h + n)?)?;
        let mut rem = zeros::<u64>(dimension(h + n)?)?;
        for time in 0..iterations {
            x[time * vertices..(time + 1) * vertices].copy_from_slice(&current);
            let mut next = zeros::<u64>(vertices)?;
            next.par_iter_mut()
                .zip(&mut rem[time * vertices..(time + 1) * vertices])
                .enumerate()
                .try_for_each(|(v, (value, r))| -> Result<(), String> {
                    let sum: i128 = adjacent[offsets[v]..offsets[v + 1]]
                        .iter()
                        .map(|&u| i128::from(current[u as usize]) - i128::from(offset))
                        .sum();
                    let numerator = rho_num
                        * (i128::from(weight_den) * (i128::from(q[v]) - i128::from(offset)) + sum);
                    *value = u64::try_from(i128::from(offset) + numerator.div_euclid(den))
                        .map_err(
                            |_| "RICC signed score exceeds the unsigned-offset representation",
                        )?;
                    *r = numerator.rem_euclid(den) as u64;
                    Ok(())
                })?;
            current = next;
        }
        Ok((x, rem, current))
    };
    let updates = rounds - 1;
    println!(
        "RICC: {vertices} users, {edges} edges; {rounds} paper iterations ({updates} learning updates) and {iterations} classifier iterations"
    );
    for outer in 0..rounds - 1 {
        let run = 2 * outer;
        let q = &prior[run * vertices..(run + 1) * vertices];
        let (x, r, f) = classify(q, 4, 5)?;
        posterior[run * vertices..(run + 1) * vertices].copy_from_slice(&f);
        result.insert(format!("X_{run}"), Data::U64(x));
        result.insert(format!("R_{run}"), Data::U64(r));
        let seed = rng.r#gen::<u64>();
        let mut ranks: Vec<u64> = (0..vertices as u64).collect();
        ranks.shuffle(&mut StdRng::seed_from_u64(seed));
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        for v in 0..vertices {
            let positive_label = f[v] >= offset;
            let k = outer * vertices + v;
            if positive_label {
                labels[k / 64] |= 1 << (k % 64);
                label_gap[k] = f[v] - offset;
                positive.push((ranks[v], v));
            } else {
                label_gap[k] = f[v].wrapping_sub(offset);
                negative.push((ranks[v], v));
            }
        }
        if positive.len() < sampled || negative.len() < sampled {
            return Err(format!(
                "RICC round {outer}: each predicted class must contain sample-count={sampled} nodes (positive {}, negative {}); reduce --sample-count",
                positive.len(),
                negative.len()
            ));
        }
        positive.select_nth_unstable(sampled - 1);
        negative.select_nth_unstable(sampled - 1);
        let cut_p = positive[sampled - 1].0 + 1;
        let cut_n = negative[sampled - 1].0 + 1;
        let sample_row = (run + 1) * vertices;
        for v in 0..vertices {
            let k = outer * vertices + v;
            let pos = f[v] >= offset;
            let cut = if pos { cut_p } else { cut_n };
            let selected = ranks[v] < cut;
            if selected {
                samples[k / 64] |= 1 << (k % 64);
            }
            priority_gap[k] = ((ranks[v] as i128) - (cut as i128)
                + if selected { 1i128 << 32 } else { 0 }) as u64;
            prior[sample_row + v] = if selected {
                if pos { offset + theta } else { offset - theta }
            } else {
                offset
            };
        }
        result.insert(format!("seed_{outer}"), Data::Uint(seed));
        cuts_p[outer] = cut_p;
        cuts_n[outer] = cut_n;
        let (xs, rs, fs) = classify(&prior[sample_row..sample_row + vertices], 4, 5)?;
        posterior[sample_row..sample_row + vertices].copy_from_slice(&fs);
        result.insert(format!("X_{}", run + 1), Data::U64(xs));
        result.insert(format!("R_{}", run + 1), Data::U64(rs));
        let next = (run + 2) * vertices;
        for v in 0..vertices {
            let difference = if trained[v] {
                0
            } else {
                i128::from(fs[v]) - i128::from(f[v])
            };
            let adjustment = difference.div_euclid(i128::from(learning_den));
            prior[next + v] = u64::try_from(i128::from(prior[run * vertices + v]) + adjustment)
                .map_err(|_| "RICC prior exceeds the unsigned-offset representation")?;
            learn_r[outer * vertices + v] = difference.rem_euclid(i128::from(learning_den)) as u64;
        }
        println!("RICC: learning update {}/{}", outer + 1, rounds - 1);
    }
    let final_run = runs - 1;
    let (x, r, f) = classify(
        &prior[final_run * vertices..(final_run + 1) * vertices],
        1,
        1,
    )?;
    posterior[final_run * vertices..(final_run + 1) * vertices].copy_from_slice(&f);
    result.insert(format!("X_{final_run}"), Data::U64(x));
    result.insert(format!("R_{final_run}"), Data::U64(r));
    let mut final_labels = zeros::<u64>(vertices.div_ceil(64))?;
    let mut final_gaps = zeros::<u64>(vertices)?;
    let mut flagged = 0u64;
    for v in 0..vertices {
        if f[v] >= offset {
            final_labels[v / 64] |= 1 << (v % 64);
            final_gaps[v] = f[v] - offset;
            flagged += u64::from(!trained[v]);
        } else {
            final_gaps[v] = f[v].wrapping_sub(offset);
        }
    }
    let bound = max_sybil.unwrap_or(flagged);
    if bound > (vertices - 2 * training) as u64 || bound < flagged {
        return Err(format!(
            "RICC flags {flagged} previously unlabeled users; --max-sybil must be between that and {}",
            vertices - 2 * training
        ));
    }
    if max_sybil.is_none() {
        println!(
            "RICC: automatic max_sybil={flagged} reports this run; specify --max-sybil for an independent acceptance policy"
        );
    }
    for run in 0..runs {
        result.insert(
            format!("rho_num_{run}"),
            Data::Uint(if run == final_run { 1 } else { 4 }),
        );
        result.insert(
            format!("rho_den_{run}"),
            Data::Uint(if run == final_run { 1 } else { 5 }),
        );
    }
    for (key, data) in [
        ("A", Data::U64(a)),
        ("B", Data::U64(b)),
        ("c_A", Data::U64(c_a)),
        ("c_B", Data::U64(c_b)),
        (
            "TrainP",
            Data::Binary(BinaryInput {
                words: train_p,
                sparse: None,
            }),
        ),
        (
            "TrainN",
            Data::Binary(BinaryInput {
                words: train_n,
                sparse: None,
            }),
        ),
        ("Prior", Data::U64(prior)),
        ("Posterior", Data::U64(posterior)),
        (
            "Label",
            Data::Binary(BinaryInput {
                words: labels,
                sparse: None,
            }),
        ),
        (
            "Sample",
            Data::Binary(BinaryInput {
                words: samples,
                sparse: None,
            }),
        ),
        ("LabelGap", Data::U64(label_gap)),
        ("PriorityGap", Data::U64(priority_gap)),
        ("LearnR", Data::U64(learn_r)),
        ("CutPos", Data::U64(cuts_p)),
        ("CutNeg", Data::U64(cuts_n)),
        (
            "FinalLabel",
            Data::Binary(BinaryInput {
                words: final_labels,
                sparse: None,
            }),
        ),
        ("FinalLabelGap", Data::U64(final_gaps)),
        ("FinalGap", Data::U64(vec![bound - flagged])),
        ("max_sybil", Data::Uint(bound)),
    ] {
        result.insert(key.into(), data);
    }
    Ok(result)
}

pub(crate) fn run(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    let mut proof = args
        .first()
        .and_then(|arg| arg.to_str())
        .ok_or("missing proof name")?
        .to_ascii_lowercase();
    if proof == "zkgraph_is1" {
        proof = "is1".into();
    } else if proof == "zkgraph_is3" {
        proof = "is3".into();
    } else if proof == "zkgraph_is4" {
        proof = "is4".into();
    } else if proof == "zkgraph_is5" {
        proof = "is5".into();
    } else if proof == "zkgraph_ic1" {
        proof = "ic1".into();
    } else if proof == "zkgraph_ic2" {
        proof = "ic2".into();
    } else if proof == "zkgraph_ic9" {
        proof = "ic9".into();
    } else if proof == "zkgraph_ic13" {
        proof = "ic13".into();
    }
    let (mut dims, mut seed, mut bits, mut weight_scale, mut f_bits) =
        (Vec::new(), 0, None, 1024, None);
    let (mut setup, mut output, mut input, mut skip_setup) = (None, None, None, false);
    let mut query_id = None;
    let mut first_name = None;
    let mut max_date = None;
    let (mut source_id, mut target_id) = (None, None);
    let (mut iterations, mut score_bits, mut trusted_count, mut cutoff) = (
        match proof.as_str() {
            "copycatch" => 4,
            "ricc" => 8,
            _ => 32,
        },
        None,
        None,
        None,
    );
    let mut weight_bits = 8;
    let mut limb_bits = None;
    let mut copycatch_config = CopyCatchConfig::default();
    let mut copycatch_pages = None;
    let mut midas_config = MidasConfig {
        ticks: 32,
        sketch_rows: 4,
        sketch_bits: 8,
        threshold: None,
    };
    let (mut rounds, mut training_per_class, mut sample_count, mut max_sybil) =
        (4, None, None, None);
    let mut index = 1;
    while index < args.len() {
        let option = args[index].to_str().ok_or("option is not UTF-8")?;
        if (option == "--bits" && proof != "aat")
            || (matches!(
                option,
                "--weight-scale" | "--f-bits" | "--setup" | "--skip-setup"
            ) && proof != "fraudar")
            || (option == "--input" && !matches!(proof.as_str(), "fraudar" | "is1" | "is3" | "is4" | "is5" | "ic1" | "ic2" | "ic9" | "ic13"))
            || (option == "--query-id" && !matches!(proof.as_str(), "is1" | "is3" | "is4" | "is5" | "ic1" | "ic2" | "ic9"))
            || (matches!(option, "--first-name" | "--first-name-code") && proof != "ic1")
            || (option == "--max-date" && !matches!(proof.as_str(), "ic2" | "ic9"))
            || (matches!(option, "--source-id" | "--target-id") && proof != "ic13")
            || (option == "--score-bits"
                && !matches!(proof.as_str(), "sybilrank" | "sybilfuse" | "ricc"))
            || (option == "--cutoff" && !matches!(proof.as_str(), "sybilrank" | "sybilfuse"))
            || (matches!(
                option,
                "--ticks" | "--sketch-rows" | "--sketch-bits" | "--threshold"
            ) && proof != "midas")
            || (matches!(
                option,
                "--rounds" | "--training-per-class" | "--sample-count" | "--max-sybil"
            ) && proof != "ricc")
            || (option == "--trusted-count" && proof != "sybilrank")
            || (option == "--weight-bits" && proof != "sybilfuse")
            || (option == "--iterations"
                && !matches!(
                    proof.as_str(),
                    "sybilrank" | "sybilfuse" | "copycatch" | "ricc"
                ))
            || (option == "--limb-bits"
                && !matches!(
                    proof.as_str(),
                    "sybilrank" | "sybilfuse" | "copycatch" | "midas" | "ricc"
                ))
            || (matches!(
                option,
                "--clusters"
                    | "--pages"
                    | "--min-users"
                    | "--delta"
                    | "--rho-num"
                    | "--rho-den"
                    | "--timestamp-bits"
                    | "--plant-users"
            ) && proof != "copycatch")
        {
            return Err(format!("option {option} does not apply to {proof}").into());
        }
        if option == "--skip-setup" {
            skip_setup = true;
            index += 1;
            continue;
        }
        if option.starts_with("--") {
            index += 1;
            let value = args.get(index).ok_or("missing option value")?;
            match option {
                "--setup" => setup = Some(PathBuf::from(value)),
                "--output" => output = Some(PathBuf::from(value)),
                "--input" => input = Some(PathBuf::from(value)),
                _ => {
                    let value = value.to_str().ok_or("numeric option is not UTF-8")?;
                    match option {
                        "--seed" => seed = value.parse()?,
                        "--query-id" => query_id = Some(value.parse()?),
                        "--first-name" => first_name = Some(zkgraph_string(value)),
                        "--first-name-code" => first_name = Some(value.parse()?),
                        "--max-date" => max_date = Some(value.parse()?),
                        "--source-id" => source_id = Some(value.parse()?),
                        "--target-id" => target_id = Some(value.parse()?),
                        "--bits" => bits = Some(value.parse()?),
                        "--weight-scale" => weight_scale = value.parse()?,
                        "--f-bits" => f_bits = Some(value.parse()?),
                        "--iterations" => iterations = value.parse()?,
                        "--ticks" => midas_config.ticks = value.parse()?,
                        "--sketch-rows" => midas_config.sketch_rows = value.parse()?,
                        "--sketch-bits" => midas_config.sketch_bits = value.parse()?,
                        "--threshold" => midas_config.threshold = Some(value.parse()?),
                        "--rounds" => rounds = value.parse()?,
                        "--training-per-class" => training_per_class = Some(value.parse()?),
                        "--sample-count" => sample_count = Some(value.parse()?),
                        "--max-sybil" => max_sybil = Some(value.parse()?),
                        "--score-bits" => score_bits = Some(value.parse()?),
                        "--weight-bits" => weight_bits = value.parse()?,
                        "--trusted-count" => trusted_count = Some(value.parse()?),
                        "--cutoff" => cutoff = Some(value.parse()?),
                        "--limb-bits" => limb_bits = Some(value.parse()?),
                        "--clusters" => copycatch_config.clusters = value.parse()?,
                        "--pages" => copycatch_pages = Some(value.parse()?),
                        "--min-users" => copycatch_config.min_users = value.parse()?,
                        "--delta" => copycatch_config.delta = value.parse()?,
                        "--rho-num" => copycatch_config.rho_num = value.parse()?,
                        "--rho-den" => copycatch_config.rho_den = value.parse()?,
                        "--timestamp-bits" => copycatch_config.timestamp_bits = value.parse()?,
                        "--plant-users" => copycatch_config.plant_users = value.parse()?,
                        _ => return Err(format!("unknown option {option}").into()),
                    }
                }
            }
        } else {
            dims.push(option.parse()?);
        }
        index += 1;
    }
    let mut data = if let Some(path) = input {
        if !dims.is_empty() {
            return Err("omit dimensions with --input; they are calculated from the file".into());
        }
        if proof == "is1" {
            is1_from_file(&path, query_id.unwrap_or(IS1_QUERY_ID))?
        } else if proof == "is3" {
            is3_from_file(&path, query_id.unwrap_or(IS3_QUERY_ID))?
        } else if proof == "is4" {
            is4_from_file(&path, query_id.unwrap_or(IS4_QUERY_ID))?
        } else if proof == "is5" {
            is5_from_file(&path, query_id.unwrap_or(IS4_QUERY_ID))?
        } else if proof == "ic1" {
            ic1_from_file(&path, query_id.unwrap_or(ic1::QUERY_ID), first_name.unwrap_or(ic1::FIRST_NAME))?
        } else if proof == "ic2" {
            ic2_from_file(&path, query_id.unwrap_or(IC2_QUERY_ID), max_date.unwrap_or(IC2_MAX_DATE))?
        } else if proof == "ic9" {
            ic9_from_file(&path, query_id.unwrap_or(IC9_QUERY_ID), max_date.unwrap_or(IC2_MAX_DATE))?
        } else if proof == "ic13" {
            ic13_from_file(&path, source_id.unwrap_or(IC13_SOURCE_ID), target_id.unwrap_or(IC13_TARGET_ID))?
        } else {
            fraudar_from_file(&path, weight_scale, f_bits)?
        }
    } else if proof == "is1" {
        let [n] = dims.as_slice() else {
            return Err("expected is1 n or is1 --input <directory>".into());
        };
        is1(*n, query_id, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "is3" {
        let [n, m] = dims.as_slice() else {
            return Err("expected is3 n m or is3 --input <directory>".into());
        };
        is3(*n, *m, query_id, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "is4" {
        let [n] = dims.as_slice() else {
            return Err("expected is4 n or is4 --input <directory>".into());
        };
        is4(*n, query_id, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "is5" {
        let [n, m] = dims.as_slice() else {
            return Err("expected is5 n m or is5 --input <directory>".into());
        };
        is5(*n, *m, query_id, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "ic1" {
        let [n, m] = dims.as_slice() else {
            return Err("expected ic1 n m or ic1 --input <directory>".into());
        };
        ic1(*n, *m, query_id, first_name, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "ic2" {
        let [n, m, k] = dims.as_slice() else {
            return Err("expected ic2 n m k or ic2 --input <directory>".into());
        };
        ic2(*n, *m, *k, query_id, max_date, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "ic9" {
        let [n, m, k] = dims.as_slice() else {
            return Err("expected ic9 n m k or ic9 --input <directory>".into());
        };
        ic9(*n, *m, *k, query_id, max_date, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "ic13" {
        let [n, m] = dims.as_slice() else {
            return Err("expected ic13 n m or ic13 --input <directory>".into());
        };
        ic13(*n, *m, source_id, target_id, &mut StdRng::seed_from_u64(seed))?
    } else if proof == "sybilrank" {
        let [n, m] = dims.as_slice() else {
            return Err("expected sybilrank n m".into());
        };
        sybilrank(
            *n,
            *m,
            iterations,
            score_bits.unwrap_or(60),
            trusted_count,
            cutoff,
            limb_bits.unwrap_or_else(|| sybilrank_limb_bits(*n, iterations)),
            &mut StdRng::seed_from_u64(seed),
        )?
    } else if proof == "sybilfuse" {
        let [n, m] = dims.as_slice() else {
            return Err("expected sybilfuse n m".into());
        };
        sybilfuse(
            *n,
            *m,
            iterations,
            score_bits.unwrap_or(48.min(63usize.saturating_sub(*n))),
            weight_bits,
            cutoff,
            limb_bits.unwrap_or_else(|| sybilrank_limb_bits(*n, iterations)),
            &mut StdRng::seed_from_u64(seed),
        )?
    } else if proof == "midas" {
        let [n, m] = dims.as_slice() else {
            return Err("expected midas n m".into());
        };
        midas(
            *n,
            *m,
            &midas_config,
            limb_bits.unwrap_or_else(|| sybilrank_limb_bits(*m, midas_config.sketch_rows)),
            &mut StdRng::seed_from_u64(seed),
        )?
    } else if proof == "ricc" {
        let [n, m] = dims.as_slice() else {
            return Err("expected ricc n m".into());
        };
        ricc(
            *n,
            *m,
            rounds,
            iterations,
            score_bits.unwrap_or(20),
            training_per_class,
            sample_count,
            max_sybil,
            limb_bits.unwrap_or_else(|| sybilrank_limb_bits(*n, iterations)),
            &mut StdRng::seed_from_u64(seed),
        )?
    } else if proof == "copycatch" {
        let [n, p, m] = dims.as_slice() else {
            return Err("expected copycatch n p m".into());
        };
        copycatch_config.iterations = iterations;
        copycatch_config.pages = copycatch_pages.unwrap_or(8.min(dimension(*p)?));
        copycatch(
            *n,
            *p,
            *m,
            &copycatch_config,
            limb_bits.unwrap_or(8),
            &mut StdRng::seed_from_u64(seed),
        )?
    } else {
        build(&proof, &dims, seed, bits, weight_scale, f_bits)?
    };
    if proof == "fraudar" && !skip_setup {
        add_setup(&mut data, setup.as_deref())?;
    }
    let filename = output.unwrap_or_else(|| {
        PathBuf::from(format!(
            "{}_input.json",
            if proof == "kcore" { "no_kcore" } else { &proof }
        ))
    });
    write_json(&filename, &data)?;
    println!("{}", filename.display());
    let mut parameters = serde_json::Map::new();
    for (name, value) in &data {
        match value {
            Data::Uint(value) => {
                parameters.insert(name.clone(), json!(value));
            }
            Data::Json(Value::Bool(value)) => {
                parameters.insert(name.clone(), json!(value));
            }
            Data::Json(Value::Number(value)) => {
                parameters.insert(name.clone(), Value::Number(value.clone()));
            }
            _ => {}
        }
    }
    parameters.insert("seed".into(), json!(seed));
    println!("Parameters: {}", Value::Object(parameters));
    if matches!(proof.as_str(), "kcore" | "no_kcore") {
        if let (Data::Uint(degeneracy), Data::Uint(k)) = (&data["degeneracy"], &data["K"]) {
            println!("degeneracy={degeneracy}; proving no {k}-core (K=2^kbits)");
        }
    }
    Ok(())
}

const IS1_QUERY_ID: u64 = 933;
const IS3_QUERY_ID: u64 = 4194;
const IS4_QUERY_ID: u64 = 1236950581248;
const IS4_PADDING_ID: u64 = u64::MAX;
const IC2_QUERY_ID: u64 = 13194139533606;
const IC9_QUERY_ID: u64 = 21990232556585;
const IC2_MAX_DATE: u64 = 1354060800000;
const IC13_SOURCE_ID: u64 = 17592186055119;
const IC13_TARGET_ID: u64 = 8796093025131;

fn zkgraph_string(value: &str) -> u64 {
    value.chars().enumerate().fold(0u64, |sum, (index, ch)| {
        sum.wrapping_add((index as u64 + 1).wrapping_mul(ch as u64))
    })
}

fn selection_inverse(ids: &[u64], query: u64) -> Vec<String> {
    let mut inverse: Vec<_> = ids
        .par_iter()
        .map(|&id| Fr::from(id) - Fr::from(query))
        .collect();
    batch_inversion(&mut inverse);
    // Padded rows have zero witnesses, saving MSM work and JSON space.
    inverse
        .into_par_iter()
        .zip(ids)
        .map(|(inverse, &id)| (inverse * Fr::from(u64::MAX - id)).to_string())
        .collect()
}

/// The union table has four columns: message ID, image, content, creation date.
pub(crate) fn is4_witness(
    comments: Vec<[u64; 4]>,
    posts: Vec<[u64; 4]>,
    query: u64,
) -> Result<Document, String> {
    if query == IS4_PADDING_ID {
        return Err("the is4 query ID is reserved for padding".into());
    }
    let mut selected = None;
    for row in comments.iter().chain(&posts) {
        if row[0] == IS4_PADDING_ID {
            return Err("reserved is4 padding ID occurs in the input".into());
        }
        if row[0] == query && selected.replace(*row).is_some() {
            return Err(format!("is4 query ID {query} occurs more than once"));
        }
    }
    let [_, image, content, creation_date] =
        selected.ok_or_else(|| format!("is4 query ID {query} does not occur in the input"))?;
    let rows = comments.len().checked_add(posts.len()).ok_or("is4 row count overflow")?;
    let size = rows.checked_next_power_of_two().ok_or("is4 row count overflow")?;
    if size.trailing_zeros() >= 61 {
        return Err("is4 n must be a base-two exponent in [0, 61)".into());
    }
    let mut table = zeros::<u64>(size.checked_mul(4).ok_or("is4 table size overflow")?)?;
    table[..size].fill(IS4_PADDING_ID);
    for (index, row) in comments.iter().chain(&posts).enumerate() {
        for column in 0..4 {
            table[column * size + index] = row[column];
        }
    }
    let inverse = selection_inverse(&table[..size], query);
    Ok(document([
        ("n", Data::Uint(size.trailing_zeros() as u64)),
        ("T", Data::U64(table)),
        ("W", Data::Json(json!(inverse))),
        ("query_id", Data::Uint(query)),
        ("image", Data::Uint(image)),
        ("content", Data::Uint(content)),
        ("creation_date", Data::Uint(creation_date)),
        ("is_image", Data::Uint(u64::from(content == 0))),
        ("message_content", Data::Uint(if content == 0 { image } else { content })),
        ("comment_rows", Data::Uint(comments.len() as u64)),
        ("post_rows", Data::Uint(posts.len() as u64)),
    ]))
}

pub(crate) fn is4(n: usize, query: Option<u64>, rng: &mut StdRng) -> Result<Document, String> {
    if n >= 61 {
        return Err("is4 n must be a base-two exponent in [0, 61)".into());
    }
    let size = dimension(n)?;
    let query = query.unwrap_or(IS4_QUERY_ID);
    if query == IS4_PADDING_ID {
        return Err("the is4 query ID is reserved for padding".into());
    }
    let selected = rng.gen_range(0..size);
    let mut rows = zeros::<[u64; 4]>(size)?;
    for (index, row) in rows.iter_mut().enumerate() {
        let id = index as u64 + 1;
        *row = [
            if index == selected { query } else { id + u64::from(id >= query) },
            if index >= size / 2 { rng.gen_range(1..1_000_000) } else { 0 },
            if index >= size / 2 && index % 2 == 0 { 0 } else { rng.gen_range(1..1_000_000) },
            730_000 + rng.gen_range(0..3650),
        ];
    }
    let posts = rows.split_off(size / 2);
    is4_witness(rows, posts, query)
}

pub(crate) fn is4_from_file(directory: &Path, query: u64) -> Result<Document, String> {
    let comments = is4_read_table(&directory.join("comment.csv"), false)?;
    let posts = is4_read_table(&directory.join("post.csv"), true)?;
    is4_witness(comments, posts, query)
}

fn is4_read_table(path: &Path, post: bool) -> Result<Vec<[u64; 4]>, String> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'|')
        .from_path(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut rows = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 4], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |index| record.get(index).ok_or_else(|| format!("missing column {index}"));
            let encoded = |index| -> Result<u64, String> {
                Ok(zkgraph_string(cell(index)?))
            };
            let creation_date = zkgraph_date(cell(if post { 2 } else { 1 })?)?;
            Ok([
                cell(0)?.parse::<u64>().map_err(|error| error.to_string())?,
                if post { encoded(1)? } else { 0 },
                encoded(if post { 6 } else { 4 })?,
                creation_date,
            ])
        };
        rows.push(parse().map_err(|error| format!("{} row {}: {error}", path.display(), index + 2))?);
    }
    Ok(rows)
}

/// P=[person, first, last, gender, birthday, creation, IP, browser]; L=[person, city].
pub(crate) fn is1_witness(
    persons: Vec<[u64; 8]>,
    locations: Vec<[u64; 2]>,
    query: u64,
) -> Result<Document, String> {
    if query == u64::MAX {
        return Err("the is1 query ID is reserved for padding".into());
    }
    let mut person = None;
    for row in &persons {
        if row[0] == u64::MAX {
            return Err("reserved is1 padding ID occurs in the person table".into());
        }
        if row[0] == query && person.replace(*row).is_some() {
            return Err(format!("is1 query ID {query} occurs more than once in the person table"));
        }
    }
    let [_, first_name, last_name, gender, birthday, creation_date, location_ip, browser_used] =
        person.ok_or_else(|| format!("is1 query ID {query} does not occur in the person table"))?;
    let mut city = None;
    for &[id, location] in &locations {
        if id == u64::MAX || location == u64::MAX {
            return Err("reserved is1 padding ID occurs in the location table".into());
        }
        if id == query && city.replace(location).is_some() {
            return Err(format!("is1 query ID {query} occurs more than once in the location table"));
        }
    }
    let city_id = city.ok_or_else(|| format!("is1 query ID {query} does not occur in the location table"))?;
    let (n, p, w_p) = selection_table(persons.iter().copied(), persons.len(), query)?;
    let (m, l, w_l) = selection_table(locations.iter().copied(), locations.len(), query)?;
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("P", Data::U64(p)),
        ("L", Data::U64(l)),
        ("W_P", Data::Json(json!(w_p))),
        ("W_L", Data::Json(json!(w_l))),
        ("query_id", Data::Uint(query)),
        ("first_name", Data::Uint(first_name)),
        ("last_name", Data::Uint(last_name)),
        ("gender", Data::Uint(gender)),
        ("birthday", Data::Uint(birthday)),
        ("creation_date", Data::Uint(creation_date)),
        ("location_ip", Data::Uint(location_ip)),
        ("browser_used", Data::Uint(browser_used)),
        ("city_id", Data::Uint(city_id)),
        ("person_rows", Data::Uint(persons.len() as u64)),
        ("location_rows", Data::Uint(locations.len() as u64)),
    ]))
}

pub(crate) fn is1(n: usize, query: Option<u64>, rng: &mut StdRng) -> Result<Document, String> {
    if n >= 60 {
        return Err("is1 n must be a base-two exponent in [0, 60)".into());
    }
    let size = dimension(n)?;
    let query = query.unwrap_or(IS1_QUERY_ID);
    if query == u64::MAX {
        return Err("the is1 query ID is reserved for padding".into());
    }
    let selected = rng.gen_range(0..size);
    let mut persons = zeros::<[u64; 8]>(size)?;
    let mut locations = zeros::<[u64; 2]>(size)?;
    for (index, row) in persons.iter_mut().enumerate() {
        let id = index as u64 + 1;
        let id = if index == selected { query } else { id + u64::from(id >= query) };
        *row = [
            id, rng.gen_range(1..1_000_000), rng.gen_range(1..1_000_000),
            rng.gen_range(0..2), 720_000 + rng.gen_range(0..3650),
            734_000 + rng.gen_range(0..3650), rng.gen_range(0..=u32::MAX) as u64,
            rng.gen_range(1..100_000),
        ];
        locations[index] = [id, rng.gen_range(1..1_000_000)];
    }
    is1_witness(persons, locations, query)
}

pub(crate) fn is1_from_file(directory: &Path, query: u64) -> Result<Document, String> {
    let path = directory.join("person_0_0.csv");
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'|')
        .from_path(&path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut persons = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 8], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |column| record.get(column).ok_or_else(|| format!("missing column {column}"));
            Ok([
                cell(0)?.parse::<u64>().map_err(|error| error.to_string())?,
                zkgraph_string(cell(1)?), zkgraph_string(cell(2)?),
                match cell(3)? {
                    "male" => 1,
                    "female" => 0,
                    value => return Err(format!("invalid gender {value:?}")),
                },
                zkgraph_date(cell(4)?)?, zkgraph_date(cell(5)?)?,
                u32::from(cell(6)?.parse::<std::net::Ipv4Addr>().map_err(|error| error.to_string())?) as u64,
                zkgraph_string(cell(7)?),
            ])
        };
        persons.push(parse().map_err(|error| format!("{} row {}: {error}", path.display(), index + 2))?);
    }
    let locations = zkgraph_read_table(&directory.join("person_isLocatedIn_place_0_0.csv"), [false; 2])?;
    is1_witness(persons, locations, query)
}

fn zkgraph_date(value: &str) -> Result<u64, String> {
    let parts = value.split('T').next().unwrap_or(value).split('-')
        .map(|part| part.parse::<u64>().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let [year, month, day] = parts.as_slice() else {
        return Err("expected date YYYY-MM-DD".into());
    };
    if !(1..=12).contains(month) || !(1..=31).contains(day) {
        return Err("invalid date month or day".into());
    }
    year.checked_mul(365)
        .and_then(|value| month.checked_mul(30).and_then(|month| value.checked_add(month)))
        .and_then(|value| value.checked_add(*day))
        .ok_or_else(|| "date encoding overflow".into())
}

/// All incident KNOWS rows, including repeated edges, ordered by date descending
/// and friend ID ascending. Duplicate person IDs use the first matching profile.
pub(crate) fn is3_witness(
    persons: Vec<[u64; 3]>,
    edges: Vec<[u64; 3]>,
    query: u64,
) -> Result<Document, String> {
    if query == u64::MAX {
        return Err("the is3 query ID is reserved for padding".into());
    }
    let mut profiles = HashMap::new();
    for (index, row) in persons.iter().enumerate() {
        if row[0] == u64::MAX {
            return Err("reserved is3 padding ID occurs in the person table".into());
        }
        profiles.entry(row[0]).or_insert(index);
    }
    let mut results = Vec::new();
    for &[a, b, date] in &edges {
        if a == u64::MAX || b == u64::MAX {
            return Err("reserved is3 padding ID occurs in the KNOWS table".into());
        }
        if a == query || b == query {
            let friend = if a == query { b } else { a };
            let &person = profiles.get(&friend)
                .ok_or_else(|| format!("is3 friend ID {friend} does not occur in the person table"))?;
            let [_, first, last] = persons[person];
            results.push(([friend, first, last, date], person));
        }
    }
    // The public output-binding loops share the interpreter's 65,536 limit.
    if results.len() > 65_536 {
        return Err("is3 supports at most 65536 results (the public-loop limit)".into());
    }
    results.sort_by(|(a, _), (b, _)| b[3].cmp(&a[3]).then_with(|| a[0].cmp(&b[0])));

    let padded_size = |count: usize| -> Result<usize, String> {
        let size = count.checked_next_power_of_two().ok_or("is3 row count overflow")?.max(1);
        if size.trailing_zeros() >= 61 {
            return Err("is3 table exponents must be below 61".into());
        }
        Ok(size)
    };
    let people = padded_size(persons.len())?;
    let relations = padded_size(edges.len())?;
    let outputs = padded_size(results.len())?;
    let mut p = zeros::<u64>(people.checked_mul(4).ok_or("is3 person table size overflow")?)?;
    let mut e = zeros::<u64>(relations.checked_mul(4).ok_or("is3 KNOWS table size overflow")?)?;
    let mut r = zeros::<u64>(outputs.checked_mul(4).ok_or("is3 result table size overflow")?)?;
    p[..people].fill(u64::MAX);
    e[..2 * relations].fill(u64::MAX);
    r[..outputs].fill(u64::MAX);
    for (index, row) in persons.iter().enumerate() {
        for column in 0..3 {
            p[column * people + index] = row[column];
        }
    }
    let mut selected = zeros::<bool>(relations)?;
    for (index, row) in edges.iter().enumerate() {
        for column in 0..3 {
            e[column * relations + index] = row[column];
        }
        selected[index] = row[0] == query || row[1] == query;
    }
    let mut active = zeros::<bool>(outputs)?;
    let mut counts = zeros::<u64>(people)?;
    for (index, (row, person)) in results.iter().enumerate() {
        for column in 0..4 {
            r[column * outputs + index] = row[column];
        }
        active[index] = true;
        counts[*person] += 1;
    }
    let query_field = Fr::from(query);
    let mut inverse: Vec<_> = (0..relations).into_par_iter().map(|index| {
        (Fr::from(e[index]) - query_field) * (Fr::from(e[relations + index]) - query_field)
    }).collect();
    batch_inversion(&mut inverse);
    let inverse: Vec<_> = inverse.into_par_iter().map(|value| value.to_string()).collect();
    let keys: Vec<_> = (0..outputs).map(|index| {
        (u128::from(u64::MAX - r[3 * outputs + index]) << 64) + u128::from(r[index])
    }).collect();
    let gaps: Vec<_> = keys.iter().enumerate().map(|(index, key)| {
        (keys.get(index + 1).copied().unwrap_or(u128::MAX) - key).to_string()
    }).collect();
    let mut data = document([
        ("n", Data::Uint(people.trailing_zeros() as u64)),
        ("m", Data::Uint(relations.trailing_zeros() as u64)),
        ("r", Data::Uint(outputs.trailing_zeros() as u64)),
        ("query_id", Data::Uint(query)),
        ("result_count", Data::Uint(results.len() as u64)),
        ("P", Data::U64(p)),
        ("E", Data::U64(e)),
        ("R", Data::U64(r)),
        ("S", Data::Binary(packed_bits(&selected)?)),
        ("W", Data::Json(json!(inverse))),
        ("Active", Data::Binary(packed_bits(&active)?)),
        ("H", Data::U64(counts)),
        ("Gap", Data::Json(json!(gaps))),
        ("person_rows", Data::Uint(persons.len() as u64)),
        ("knows_rows", Data::Uint(edges.len() as u64)),
    ]);
    for (index, (row, _)) in results.iter().enumerate() {
        for (column, name) in ["friend_id", "first_name", "last_name", "friendship_date"].iter().enumerate() {
            data.insert(format!("{name}_{index}"), Data::Uint(row[column]));
        }
    }
    Ok(data)
}

pub(crate) fn is3(
    n: usize,
    m: usize,
    query: Option<u64>,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if n >= 61 || m >= 61 {
        return Err("is3 exponents must satisfy 0 <= n,m < 61".into());
    }
    let query = query.unwrap_or(IS3_QUERY_ID);
    if query == u64::MAX {
        return Err("the is3 query ID is reserved for padding".into());
    }
    let (people, relations) = (dimension(n)?, dimension(m)?);
    let selected = rng.gen_range(0..people);
    let mut persons = zeros::<[u64; 3]>(people)?;
    for (index, row) in persons.iter_mut().enumerate() {
        let id = index as u64 + 1;
        *row = [
            if index == selected { query } else { id + u64::from(id >= query) },
            rng.gen_range(1..1_000_000),
            rng.gen_range(1..1_000_000),
        ];
    }
    let mut edges = zeros::<[u64; 3]>(relations)?;
    for (index, row) in edges.iter_mut().enumerate() {
        *row = [
            if index == 0 { query } else { persons[rng.gen_range(0..people)][0] },
            if index == 1 { query } else { persons[rng.gen_range(0..people)][0] },
            734_000 + rng.gen_range(0..3650),
        ];
    }
    is3_witness(persons, edges, query)
}

pub(crate) fn is3_from_file(directory: &Path, query: u64) -> Result<Document, String> {
    let persons = zkgraph_read_table(&directory.join("person_0_0.csv"), [false, true, true])?;
    let path = directory.join("person_knows_person_0_0.csv");
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'|')
        .from_path(&path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut edges = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 3], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |column| record.get(column).ok_or_else(|| format!("missing column {column}"));
            Ok([
                cell(0)?.parse::<u64>().map_err(|error| error.to_string())?,
                cell(1)?.parse::<u64>().map_err(|error| error.to_string())?,
                zkgraph_date(cell(2)?)?,
            ])
        };
        edges.push(parse().map_err(|error| format!("{} row {}: {error}", path.display(), index + 2))?);
    }
    is3_witness(persons, edges, query)
}

fn ic2_size(count: usize, column_bits: usize) -> Result<usize, String> {
    let size = count.checked_next_power_of_two().ok_or("ic2 row count overflow")?.max(1);
    if size.trailing_zeros() as usize + column_bits >= 63 {
        return Err("ic2 table dimensions exceed supported exponents".into());
    }
    Ok(size)
}

fn ic2_columns<const N: usize>(rows: &[[u64; N]], size: usize, padding: [u64; N]) -> Result<Vec<u64>, String> {
    let mut table = zeros::<u64>(size.checked_mul(N).ok_or("ic2 table size overflow")?)?;
    for index in 0..size {
        let row = rows.get(index).unwrap_or(&padding);
        for column in 0..N {
            table[column * size + index] = row[column];
        }
    }
    Ok(table)
}

fn ic2_inverses(mut values: Vec<Fr>) -> Vec<String> {
    batch_inversion(&mut values);
    values.into_par_iter().map(|value| value.to_string()).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MessageTop20Mode {
    Ic2,
    Ic9,
}

impl MessageTop20Mode {
    fn name(self) -> &'static str {
        match self { Self::Ic2 => "ic2", Self::Ic9 => "ic9" }
    }

    fn query(self) -> u64 {
        match self { Self::Ic2 => IC2_QUERY_ID, Self::Ic9 => IC9_QUERY_ID }
    }
}

/// IC2 filters all friend-created messages before taking the first twenty.
/// Raw message rows are [id,image,date,content]; typed message IDs are unique.
pub(crate) fn ic2_witness(
    persons: Vec<[u64; 3]>,
    knows: Vec<[u64; 2]>,
    comments: Vec<[u64; 4]>,
    posts: Vec<[u64; 4]>,
    comment_creators: Vec<[u64; 2]>,
    post_creators: Vec<[u64; 2]>,
    query: u64,
    max_date: u64,
) -> Result<Document, String> {
    message_top20_witness(persons, knows, comments, posts, comment_creators, post_creators, query, max_date, MessageTop20Mode::Ic2)
}

/// IC9 uses distinct non-root persons within two hops and a strict date cutoff.
pub(crate) fn ic9_witness(
    persons: Vec<[u64; 3]>,
    knows: Vec<[u64; 2]>,
    comments: Vec<[u64; 4]>,
    posts: Vec<[u64; 4]>,
    comment_creators: Vec<[u64; 2]>,
    post_creators: Vec<[u64; 2]>,
    query: u64,
    max_date: u64,
) -> Result<Document, String> {
    message_top20_witness(persons, knows, comments, posts, comment_creators, post_creators, query, max_date, MessageTop20Mode::Ic9)
}

fn message_top20_witness(
    persons: Vec<[u64; 3]>,
    knows: Vec<[u64; 2]>,
    comments: Vec<[u64; 4]>,
    posts: Vec<[u64; 4]>,
    comment_creators: Vec<[u64; 2]>,
    post_creators: Vec<[u64; 2]>,
    query: u64,
    max_date: u64,
    mode: MessageTop20Mode,
) -> Result<Document, String> {
    let proof = mode.name();
    if query == u64::MAX {
        return Err(format!("the {proof} query ID is reserved for padding"));
    }
    let mut ids = BTreeSet::from([u64::MAX]);
    let mut profiles = HashMap::new();
    for (index, row) in persons.iter().enumerate() {
        if row[0] == u64::MAX {
            return Err(format!("reserved {proof} padding ID occurs in the person table"));
        }
        profiles.entry(row[0]).or_insert(index);
        ids.insert(row[0]);
    }
    if mode == MessageTop20Mode::Ic9 && !profiles.contains_key(&query) {
        return Err("ic9 query ID does not occur in the person table".into());
    }
    let mut friend_counts = HashMap::<u64, u64>::new();
    for &[a, b] in &knows {
        if a == u64::MAX || b == u64::MAX {
            return Err(format!("reserved {proof} padding ID occurs in the KNOWS table"));
        }
        if mode == MessageTop20Mode::Ic9 && (!profiles.contains_key(&a) || !profiles.contains_key(&b)) {
            return Err("ic9 KNOWS endpoints must occur in the person table".into());
        }
        ids.extend([a, b]);
        if a == query || b == query {
            *friend_counts.entry(if a == query { b } else { a }).or_default() += 1;
        }
    }
    let mut messages = Vec::new();
    for (kind, rows) in [(0, &comments), (1, &posts)] {
        for &[id, image, date, content] in rows {
            if id == u64::MAX {
                return Err(format!("reserved {proof} padding ID occurs in a message table"));
            }
            messages.push([id, kind, image, date, content, 0, 0, 0]);
        }
    }
    messages.sort_unstable_by_key(|row| (row[1], row[0]));
    if messages.windows(2).any(|pair| pair[0][..2] == pair[1][..2]) {
        return Err(format!("{proof} requires unique message IDs within each message type"));
    }
    let message_size = ic2_size(messages.len().checked_add(1).ok_or("ic2 message count overflow")?, 3)?;
    for dummy in 0..message_size - messages.len() {
        messages.push([dummy as u64, 2, 0, 0, 0, 0, 0, 0]);
    }
    let message_index: HashMap<_, _> = messages.iter().enumerate()
        .map(|(index, row)| ((row[1], row[0]), index)).collect();
    let mut creators = Vec::new();
    for (kind, rows) in [(0, &comment_creators), (1, &post_creators)] {
        for &[message, person] in rows {
            if message == u64::MAX || person == u64::MAX {
                return Err(format!("reserved {proof} padding ID occurs in a creator table"));
            }
            if !message_index.contains_key(&(kind, message)) {
                return Err(format!("{proof} message type {kind} ID {message} does not occur in its message table"));
            }
            creators.push([message, kind, person, 0]);
            ids.insert(person);
        }
    }
    let creator_size = ic2_size(creators.len(), 3)?;
    creators.resize(creator_size, [0, 2, u64::MAX, 0]);
    let dictionary_size = ic2_size(ids.len(), 0)?;
    let mut unused = 0;
    while ids.len() < dictionary_size {
        ids.insert(unused);
        unused += 1;
    }
    let dictionary: Vec<_> = ids.into_iter().collect();
    let dictionary_index: HashMap<_, _> = dictionary.iter().enumerate()
        .map(|(index, &id)| (id, index)).collect();
    let degree: Vec<_> = dictionary.iter().map(|id| friend_counts.get(id).copied().unwrap_or(0)).collect();
    let one_hop: Vec<_> = degree.iter().map(|&count| count != 0).collect();
    let two_hop = if mode == MessageTop20Mode::Ic9 {
        let mut counts = degree.clone();
        for &[a, b] in &knows {
            let (a_row, b_row) = (dictionary_index[&a], dictionary_index[&b]);
            counts[a_row] += u64::from(one_hop[b_row]);
            counts[b_row] += u64::from(one_hop[a_row]);
        }
        Some(counts)
    } else { None };
    let friend: Vec<_> = match &two_hop {
        Some(counts) => counts.iter().zip(&dictionary).map(|(&count, &id)| count != 0 && id != query).collect(),
        None => one_hop.clone(),
    };
    let friend_inverse = ic2_inverses(degree.iter().map(|&count| Fr::from(count)).collect());
    let radix = 1u128 << 64;
    let dictionary_gap: Vec<_> = dictionary.iter().enumerate().map(|(index, &id)| {
        (dictionary.get(index + 1).map(|&next| u128::from(next)).unwrap_or(radix) - u128::from(id) - 1) as u64
    }).collect();
    let message_key = |row: &[u64; 8]| u128::from(row[1]) * radix + u128::from(row[0]);
    let message_gap: Vec<_> = messages.iter().enumerate().map(|(index, row)| {
        (messages.get(index + 1).map(message_key).unwrap_or(3 * radix) - message_key(row) - 1).to_string()
    }).collect();
    let mut hv = zeros::<u64>(dictionary_size)?;
    let mut hm = zeros::<u64>(message_size)?;
    let mut joined = zeros::<[u64; 8]>(creator_size)?;
    let mut date_gap = zeros::<u64>(creator_size)?;
    let mut empty = zeros::<bool>(creator_size)?;
    let mut eligible = Vec::new();
    for (index, &[message, kind, person, _]) in creators.iter().enumerate() {
        let person_row = dictionary_index[&person];
        let message_row = message_index[&(kind, message)];
        hv[person_row] += 1;
        hm[message_row] += 1;
        let [_, _, image, date, content, ..] = messages[message_row];
        let strict = u64::from(mode == MessageTop20Mode::Ic9);
        let before = if strict == 1 { date < max_date } else { date <= max_date };
        let active = kind != 2;
        let qualifies = active && friend[person_row] && before;
        let display = if content != 0 { content } else { image };
        joined[index] = [image, date, content, u64::from(friend[person_row]), u64::from(before), u64::from(qualifies), u64::from(active), display];
        date_gap[index] = if before { max_date - date - strict } else { (radix + u128::from(max_date) - u128::from(date) - u128::from(strict)) as u64 };
        empty[index] = content == 0;
        if qualifies {
            eligible.push([person, 0, 0, message, display, date, kind, 0]);
        }
    }
    eligible.sort_by(|a, b| b[5].cmp(&a[5]).then_with(|| a[3].cmp(&b[3])));
    let result_count = eligible.len().min(20);
    let people_count = persons.len().checked_add(usize::from(mode == MessageTop20Mode::Ic9))
        .ok_or("message-query person count overflow")?;
    let people_size = ic2_size(people_count, 2)?;
    let mut hp = zeros::<u64>(people_size)?;
    for row in eligible.iter_mut().take(result_count) {
        let &person_row = profiles.get(&row[0])
            .ok_or_else(|| format!("{proof} result creator ID {} does not occur in the person table", row[0]))?;
        row[1] = persons[person_row][1];
        row[2] = persons[person_row][2];
        hp[person_row] += 1;
    }
    let mut r_active = zeros::<bool>(creator_size)?;
    r_active[..eligible.len()].fill(true);
    let mut top = zeros::<bool>(creator_size)?;
    top[..result_count].fill(true);
    eligible.resize(creator_size, [u64::MAX, 0, 0, u64::MAX, 0, 0, 2, 0]);
    let result_key = |row: &[u64; 8]| (u128::from(u64::MAX - row[5]) << 64) + u128::from(row[3]);
    let result_gap: Vec<_> = eligible.iter().enumerate().map(|(index, row)| {
        (eligible.get(index + 1).map(result_key).unwrap_or(u128::MAX) - result_key(row)).to_string()
    }).collect();
    let edge_size = ic2_size(knows.len(), 1)?;
    let edge_table = ic2_columns(&knows, edge_size, [u64::MAX; 2])?;
    let mut selected = zeros::<bool>(edge_size)?;
    for (index, &[a, b]) in knows.iter().enumerate() {
        selected[index] = a == query || b == query;
    }
    let q = Fr::from(query);
    let inverse = ic2_inverses((0..edge_size).map(|index| {
        (Fr::from(edge_table[index]) - q) * (Fr::from(edge_table[edge_size + index]) - q)
    }).collect());
    let people: Vec<_> = persons.iter().map(|&[id, first, last]| [id, first, last, 0]).collect();
    let content_inverse = ic2_inverses(joined.iter().map(|row| Fr::from(row[2])).collect());
    let mut extras = Document::new();
    if let Some(counts) = two_hop {
        let mut g = zeros::<u64>(2 * edge_size)?;
        let mut hg = zeros::<u64>(dictionary_size)?;
        let mut h_graph = zeros::<u64>(people_size)?;
        for index in 0..edge_size {
            for side in 0..2 {
                let id = edge_table[side * edge_size + index];
                let row = dictionary_index[&id];
                g[side * edge_size + index] = u64::from(one_hop[row]);
                hg[row] += 1;
                h_graph[profiles.get(&id).copied().unwrap_or(persons.len())] += 1;
            }
        }
        h_graph[profiles[&query]] += 1;
        let root: Vec<_> = dictionary.iter().map(|&id| id == query).collect();
        let root_inverse = ic2_inverses(dictionary.iter().map(|&id| Fr::from(id) - q).collect());
        let k_inverse = ic2_inverses(counts.iter().map(|&count| Fr::from(count)).collect());
        let padding_id = Fr::from(u64::MAX);
        let edge_inverse = ic2_inverses((0..edge_size).map(|index| {
            (Fr::from(edge_table[index]) - padding_id) * (Fr::from(edge_table[edge_size + index]) - padding_id)
        }).collect());
        extras = document([
            ("OneHop", Data::Binary(packed_bits(&one_hop)?)),
            ("K", Data::U64(counts)),
            ("KInv", Data::Json(json!(k_inverse))),
            ("Root", Data::Binary(packed_bits(&root)?)),
            ("RootInv", Data::Json(json!(root_inverse))),
            ("EdgeInv", Data::Json(json!(edge_inverse))),
            ("G", Data::U64(g)),
            ("HG", Data::U64(hg)),
            ("HGraph", Data::U64(h_graph)),
        ]);
    }
    let mut data = document([
        ("n", Data::Uint(people_size.trailing_zeros() as u64)),
        ("m", Data::Uint(edge_size.trailing_zeros() as u64)),
        ("t", Data::Uint(message_size.trailing_zeros() as u64)),
        ("c", Data::Uint(creator_size.trailing_zeros() as u64)),
        ("v", Data::Uint(dictionary_size.trailing_zeros() as u64)),
        ("query_id", Data::Uint(query)),
        ("max_date", Data::Uint(max_date)),
        ("result_count", Data::Uint(result_count as u64)),
        ("P", Data::U64(ic2_columns(&people, people_size, [u64::MAX, 0, 0, 0])?)),
        ("E", Data::U64(edge_table)),
        ("M", Data::U64(ic2_columns(&messages, message_size, [0; 8])?)),
        ("C", Data::U64(ic2_columns(&creators, creator_size, [0; 4])?)),
        ("S", Data::Binary(packed_bits(&selected)?)),
        ("W", Data::Json(json!(inverse))),
        ("V", Data::U64(dictionary)),
        ("D", Data::U64(degree)),
        ("F", Data::Binary(packed_bits(&friend)?)),
        ("FInv", Data::Json(json!(friend_inverse))),
        ("VGap", Data::U64(dictionary_gap)),
        ("HV", Data::U64(hv)),
        ("HM", Data::U64(hm)),
        ("MGap", Data::Json(json!(message_gap))),
        ("J", Data::U64(ic2_columns(&joined, creator_size, [0; 8])?)),
        ("DateGap", Data::U64(date_gap)),
        ("Empty", Data::Binary(packed_bits(&empty)?)),
        ("ContentInv", Data::Json(json!(content_inverse))),
        ("R", Data::U64(ic2_columns(&eligible, creator_size, [0; 8])?)),
        ("RActive", Data::Binary(packed_bits(&r_active)?)),
        ("Top", Data::Binary(packed_bits(&top)?)),
        ("RGap", Data::Json(json!(result_gap))),
        ("HP", Data::U64(hp)),
    ]);
    data.extend(extras);
    for (index, row) in eligible.iter().take(result_count).enumerate() {
        for (column, name) in ["person_id", "first_name", "last_name", "message_id", "message_content", "creation_date"].iter().enumerate() {
            data.insert(format!("{name}_{index}"), Data::Uint(row[column]));
        }
    }
    Ok(data)
}

pub(crate) fn ic2(
    n: usize,
    m: usize,
    k: usize,
    query: Option<u64>,
    max_date: Option<u64>,
    rng: &mut StdRng,
) -> Result<Document, String> {
    message_top20(n, m, k, query, max_date, rng, MessageTop20Mode::Ic2)
}

pub(crate) fn ic9(
    n: usize,
    m: usize,
    k: usize,
    query: Option<u64>,
    max_date: Option<u64>,
    rng: &mut StdRng,
) -> Result<Document, String> {
    message_top20(n, m, k, query, max_date, rng, MessageTop20Mode::Ic9)
}

fn message_top20(
    n: usize,
    m: usize,
    k: usize,
    query: Option<u64>,
    max_date: Option<u64>,
    rng: &mut StdRng,
    mode: MessageTop20Mode,
) -> Result<Document, String> {
    let person_limit = if mode == MessageTop20Mode::Ic9 { 60 } else { 61 };
    let proof = mode.name();
    if n >= person_limit || m >= 62 || k >= 59 {
        return Err(format!("{proof} exponents must satisfy n < {person_limit}, m < 62, and k < 59"));
    }
    let query = query.unwrap_or(mode.query());
    if query == u64::MAX {
        return Err(format!("the {proof} query ID is reserved for padding"));
    }
    let max_date = max_date.unwrap_or(IC2_MAX_DATE);
    let (people_size, edge_size, message_size) = (dimension(n)?, dimension(m)?, dimension(k)?);
    let mut people = zeros::<[u64; 3]>(people_size)?;
    for (index, row) in people.iter_mut().enumerate() {
        let id = index as u64;
        *row = [if index == 0 { query } else { id + u64::from(id >= query) }, rng.gen_range(1..1_000_000), rng.gen_range(1..1_000_000)];
    }
    let mut knows = zeros::<[u64; 2]>(edge_size)?;
    for (index, row) in knows.iter_mut().enumerate() {
        *row = [if index == 0 { query } else { people[rng.gen_range(0..people_size)][0] }, people[rng.gen_range(0..people_size)][0]];
    }
    let first_friend = knows[0][1];
    let mut messages = zeros::<[u64; 4]>(message_size)?;
    let mut creators = zeros::<[u64; 2]>(message_size)?;
    for index in 0..message_size {
        let content = if index % 3 == 0 { 0 } else { rng.gen_range(1..1_000_000) };
        messages[index] = [index as u64, if index < message_size / 2 { 0 } else { rng.gen_range(1..1_000_000) }, 734_000 + rng.gen_range(0..3650), content];
        creators[index] = [index as u64, if index == 0 { first_friend } else { people[rng.gen_range(0..people_size)][0] }];
    }
    let posts = messages.split_off(message_size / 2);
    let post_creators = creators.split_off(message_size / 2);
    match mode {
        MessageTop20Mode::Ic2 => ic2_witness(people, knows, messages, posts, creators, post_creators, query, max_date),
        MessageTop20Mode::Ic9 => ic9_witness(people, knows, messages, posts, creators, post_creators, query, max_date),
    }
}

pub(crate) fn ic2_from_file(directory: &Path, query: u64, max_date: u64) -> Result<Document, String> {
    message_top20_from_file(directory, query, max_date, MessageTop20Mode::Ic2)
}

pub(crate) fn ic9_from_file(directory: &Path, query: u64, max_date: u64) -> Result<Document, String> {
    message_top20_from_file(directory, query, max_date, MessageTop20Mode::Ic9)
}

fn message_top20_from_file(directory: &Path, query: u64, max_date: u64, mode: MessageTop20Mode) -> Result<Document, String> {
    let persons = zkgraph_read_table(&directory.join("person_0_0.csv"), [false, true, true])?;
    let knows = zkgraph_read_table(&directory.join("person_knows_person_0_0.csv"), [false; 2])?;
    let reorder = |rows: Vec<[u64; 4]>| rows.into_iter().map(|[id, image, content, date]| [id, image, date, content]).collect();
    let comments = reorder(is4_read_table(&directory.join("comment.csv"), false)?);
    let posts = reorder(is4_read_table(&directory.join("post.csv"), true)?);
    let comment_creators = zkgraph_read_table(&directory.join("comment_hasCreator_person.csv"), [false; 2])?;
    let post_creators = zkgraph_read_table(&directory.join("post_hasCreator_person.csv"), [false; 2])?;
    message_top20_witness(persons, knows, comments, posts, comment_creators, post_creators, query, max_date, mode)
}

/// An undirected BFS certificate with explicit reachability and predecessor
/// witnesses. Padding vertices are inactive and never join a real graph edge.
pub(crate) fn ic13_witness(
    mut persons: Vec<u64>,
    knows: Vec<[u64; 2]>,
    source: u64,
    target: u64,
) -> Result<Document, String> {
    if source == u64::MAX || target == u64::MAX {
        return Err("ic13 query IDs are reserved for padding".into());
    }
    persons.sort_unstable();
    if persons.last() == Some(&u64::MAX) {
        return Err("reserved ic13 padding ID occurs in the person table".into());
    }
    if persons.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("ic13 requires unique person IDs".into());
    }
    let indices: HashMap<_, _> = persons.iter().enumerate().map(|(index, &id)| (id, index)).collect();
    let &source_row = indices.get(&source).ok_or("ic13 source does not occur in the person table")?;
    let &target_row = indices.get(&target).ok_or("ic13 target does not occur in the person table")?;
    let people = persons.len().checked_add(1).and_then(usize::checked_next_power_of_two)
        .ok_or("ic13 person table size overflow")?;
    let edges = knows.len().checked_next_power_of_two().ok_or("ic13 edge table size overflow")?.max(1);
    if people.trailing_zeros() >= 62 || edges.trailing_zeros() >= 61 {
        return Err("ic13 dimensions must satisfy n < 62 and m < 61".into());
    }
    let mut adjacency = zeros::<Vec<(usize, usize, bool)>>(persons.len())?;
    for (edge, &[a, b]) in knows.iter().enumerate() {
        if a == u64::MAX || b == u64::MAX {
            return Err("reserved ic13 padding ID occurs in the KNOWS table".into());
        }
        let &a_row = indices.get(&a)
            .ok_or_else(|| format!("ic13 edge endpoint {a} does not occur in the person table"))?;
        let &b_row = indices.get(&b)
            .ok_or_else(|| format!("ic13 edge endpoint {b} does not occur in the person table"))?;
        // The flag records whether (child,parent) matches the original orientation.
        adjacency[a_row].push((b_row, edge, false));
        adjacency[b_row].push((a_row, edge, true));
    }
    let mut distance = vec![u64::MAX; persons.len()];
    let mut parents = zeros::<Option<(usize, usize, bool)>>(persons.len())?;
    let mut queue = VecDeque::from([source_row]);
    distance[source_row] = 0;
    while let Some(vertex) = queue.pop_front() {
        for &(neighbor, edge, forward) in &adjacency[vertex] {
            if distance[neighbor] == u64::MAX {
                distance[neighbor] = distance[vertex] + 1;
                parents[neighbor] = Some((vertex, edge, forward));
                queue.push_back(neighbor);
            }
        }
    }
    let shortest = if distance[target_row] == u64::MAX {
        -1
    } else {
        i64::try_from(distance[target_row]).map_err(|_| "ic13 shortest path exceeds i64")?
    };
    let mut p = zeros::<u64>(people.checked_mul(2).ok_or("ic13 person table size overflow")?)?;
    p[..people].fill(u64::MAX);
    p[..persons.len()].copy_from_slice(&persons);
    p[people..people + persons.len()].fill(1);
    let mut d = zeros::<u64>(people)?;
    let mut reach = zeros::<bool>(people)?;
    let mut pred = p[..people].to_vec();
    let mut pd = zeros::<u64>(people)?;
    let mut hp = zeros::<u64>(people)?;
    let mut hf = zeros::<u64>(edges)?;
    let mut hr = zeros::<u64>(edges)?;
    for index in 0..persons.len() {
        if distance[index] != u64::MAX {
            d[index] = distance[index];
            reach[index] = true;
        }
        if let Some((parent, edge, forward)) = parents[index] {
            pred[index] = persons[parent];
            pd[index] = distance[parent];
            hp[parent] += 1;
            if forward { hf[edge] += 1; } else { hr[edge] += 1; }
        }
    }
    let mut s = zeros::<bool>(people)?;
    let mut t = zeros::<bool>(people)?;
    s[source_row] = true;
    t[target_row] = true;
    let sw = ic2_inverses(p[..people].iter().map(|&id| Fr::from(id) - Fr::from(source)).collect());
    let tw = ic2_inverses(p[..people].iter().map(|&id| Fr::from(id) - Fr::from(target)).collect());
    let p_gap: Vec<_> = (0..people).map(|index| {
        let next = p.get(index + 1).copied().filter(|_| index + 1 < people).unwrap_or(u64::MAX);
        next - p[index] - p[people + index]
    }).collect();
    let mut e = zeros::<u64>(edges.checked_mul(2).ok_or("ic13 edge table size overflow")?)?;
    e.fill(u64::MAX);
    let mut j = zeros::<u64>(edges.checked_mul(4).ok_or("ic13 edge gather size overflow")?)?;
    let mut hj = zeros::<u64>(people)?;
    for index in 0..edges {
        let [a, b] = knows.get(index).copied().unwrap_or([u64::MAX; 2]);
        e[index] = a;
        e[edges + index] = b;
        let a_row = indices.get(&a).copied().unwrap_or(persons.len());
        let b_row = indices.get(&b).copied().unwrap_or(persons.len());
        hj[a_row] += 1;
        hj[b_row] += 1;
        j[index] = d[a_row];
        j[edges + index] = d[b_row];
        j[2 * edges + index] = u64::from(reach[a_row]);
        j[3 * edges + index] = u64::from(reach[b_row]);
    }
    Ok(document([
        ("n", Data::Uint(people.trailing_zeros() as u64)),
        ("m", Data::Uint(edges.trailing_zeros() as u64)),
        ("person1_id", Data::Uint(source)),
        ("person2_id", Data::Uint(target)),
        ("shortest_path_length", Data::Json(json!(shortest))),
        ("P", Data::U64(p)),
        ("E", Data::U64(e)),
        ("D", Data::U64(d)),
        ("Reach", Data::Binary(packed_bits(&reach)?)),
        ("Pred", Data::U64(pred)),
        ("PD", Data::U64(pd)),
        ("S", Data::Binary(packed_bits(&s)?)),
        ("T", Data::Binary(packed_bits(&t)?)),
        ("SW", Data::Json(json!(sw))),
        ("TW", Data::Json(json!(tw))),
        ("PGap", Data::U64(p_gap)),
        ("J", Data::U64(j)),
        ("HJ", Data::U64(hj)),
        ("HP", Data::U64(hp)),
        ("HF", Data::U64(hf)),
        ("HR", Data::U64(hr)),
    ]))
}

pub(crate) fn ic13(
    n: usize,
    m: usize,
    source: Option<u64>,
    target: Option<u64>,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if n >= 61 || m >= 61 {
        return Err("ic13 synthetic exponents must satisfy n < 61 and m < 61".into());
    }
    let source = source.unwrap_or(IC13_SOURCE_ID);
    let target = target.unwrap_or(if n == 0 { source } else { IC13_TARGET_ID });
    if source == u64::MAX || target == u64::MAX {
        return Err("ic13 query IDs are reserved for padding".into());
    }
    if n == 0 && source != target {
        return Err("one ic13 person cannot contain distinct source and target IDs".into());
    }
    let people = dimension(n)?;
    let mut persons = zeros::<u64>(people)?;
    persons[0] = source;
    let mut start = 1;
    if source != target {
        persons[1] = target;
        start = 2;
    }
    let mut id = 0;
    for person in &mut persons[start..] {
        while id == source || id == target { id += 1; }
        *person = id;
        id += 1;
    }
    let mut knows = zeros::<[u64; 2]>(dimension(m)?)?;
    for (index, edge) in knows.iter_mut().enumerate() {
        *edge = [
            if index == 0 { source } else { persons[rng.gen_range(0..people)] },
            if index == 1 { target } else { persons[rng.gen_range(0..people)] },
        ];
    }
    ic13_witness(persons, knows, source, target)
}

pub(crate) fn ic13_from_file(directory: &Path, source: u64, target: u64) -> Result<Document, String> {
    let persons = zkgraph_read_table(&directory.join("person_0_0.csv"), [false])?
        .into_iter().map(|[id]| id).collect();
    let knows = zkgraph_read_table(&directory.join("person_knows_person_0_0.csv"), [false; 2])?;
    ic13_witness(persons, knows, source, target)
}

/// Tables are column-major; E=[message, creator] and P=[person, first, last, 0].
pub(crate) fn is5_witness(
    comments: Vec<[u64; 2]>,
    posts: Vec<[u64; 2]>,
    persons: Vec<[u64; 3]>,
    query: u64,
) -> Result<Document, String> {
    if query == u64::MAX {
        return Err("the is5 query ID is reserved for padding".into());
    }
    let mut selected = None;
    for &[message, creator] in comments.iter().chain(&posts) {
        if message == u64::MAX || creator == u64::MAX {
            return Err("reserved is5 padding ID occurs in the input".into());
        }
        if message == query && selected.replace(creator).is_some() {
            return Err(format!("is5 query ID {query} occurs more than once"));
        }
    }
    let person =
        selected.ok_or_else(|| format!("is5 query ID {query} does not occur in the input"))?;
    let mut selected_person = None;
    for row in &persons {
        if row[0] == u64::MAX {
            return Err("reserved is5 padding ID occurs in the input".into());
        }
        if row[0] == person && selected_person.replace(*row).is_some() {
            return Err(format!("is5 creator ID {person} occurs more than once"));
        }
    }
    let [_, first, last] = selected_person
        .ok_or_else(|| format!("is5 creator ID {person} does not occur in the person table"))?;
    let rows = comments
        .len()
        .checked_add(posts.len())
        .ok_or("is5 row count overflow")?;
    let (m, edges, w_e) = selection_table(comments.iter().chain(&posts).copied(), rows, query)?;
    let (n, people, w_p) = selection_table(
        persons
            .iter()
            .map(|&[id, first, last]| [id, first, last, 0]),
        persons.len(),
        person,
    )?;
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("E", Data::U64(edges)),
        ("P", Data::U64(people)),
        ("W_E", Data::Json(json!(w_e))),
        ("W_P", Data::Json(json!(w_p))),
        ("query_id", Data::Uint(query)),
        ("person_id", Data::Uint(person)),
        ("first_name", Data::Uint(first)),
        ("last_name", Data::Uint(last)),
        ("comment_rows", Data::Uint(comments.len() as u64)),
        ("post_rows", Data::Uint(posts.len() as u64)),
        ("person_rows", Data::Uint(persons.len() as u64)),
    ]))
}

fn selection_table<const C: usize>(
    rows: impl Iterator<Item = [u64; C]>,
    count: usize,
    query: u64,
) -> Result<(usize, Vec<u64>, Vec<String>), String> {
    let size = count
        .checked_next_power_of_two()
        .ok_or("selection row count overflow")?;
    let bits = size.trailing_zeros() as usize;
    if bits + C.trailing_zeros() as usize >= 63 {
        return Err("selection table dimensions exceed supported exponents".into());
    }
    let mut table = zeros::<u64>(size.checked_mul(C).ok_or("selection table size overflow")?)?;
    table[..size].fill(u64::MAX);
    for (index, row) in rows.enumerate() {
        for column in 0..C {
            table[column * size + index] = row[column];
        }
    }
    let inverse = selection_inverse(&table[..size], query);
    Ok((bits, table, inverse))
}

pub(crate) fn is5(
    n: usize,
    m: usize,
    query: Option<u64>,
    rng: &mut StdRng,
) -> Result<Document, String> {
    if n >= 61 || m >= 62 {
        return Err("is5 exponents must satisfy 0 <= n < 61 and 0 <= m < 62".into());
    }
    let (people, messages) = (dimension(n)?, dimension(m)?);
    let query = query.unwrap_or(IS4_QUERY_ID);
    if query == u64::MAX {
        return Err("the is5 query ID is reserved for padding".into());
    }
    let selected = rng.gen_range(0..messages);
    let mut persons = zeros::<[u64; 3]>(people)?;
    for (index, row) in persons.iter_mut().enumerate() {
        *row = [
            index as u64 + 1,
            rng.gen_range(1..1_000_000),
            rng.gen_range(1..1_000_000),
        ];
    }
    let mut rows = zeros::<[u64; 2]>(messages)?;
    for (index, row) in rows.iter_mut().enumerate() {
        let id = index as u64 + 1;
        *row = [
            if index == selected {
                query
            } else {
                id + u64::from(id >= query)
            },
            rng.gen_range(1..=people as u64),
        ];
    }
    let posts = rows.split_off(messages / 2);
    is5_witness(rows, posts, persons, query)
}

pub(crate) fn is5_from_file(directory: &Path, query: u64) -> Result<Document, String> {
    let comments = zkgraph_read_table(&directory.join("comment_hasCreator_person.csv"), [false; 2])?;
    let posts = zkgraph_read_table(&directory.join("post_hasCreator_person.csv"), [false; 2])?;
    let persons = zkgraph_read_table(&directory.join("person_0_0.csv"), [false, true, true])?;
    is5_witness(comments, posts, persons, query)
}

fn zkgraph_read_table<const C: usize>(
    path: &Path,
    encoded: [bool; C],
) -> Result<Vec<[u64; C]>, String> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'|')
        .from_path(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    reader
        .records()
        .enumerate()
        .map(|(index, record)| {
            let parse = || -> Result<[u64; C], String> {
                let record = record.as_ref().map_err(|error| error.to_string())?;
                let mut row = [0; C];
                for column in 0..C {
                    let cell = record
                        .get(column)
                        .ok_or_else(|| format!("missing column {column}"))?;
                    row[column] = if encoded[column] {
                        zkgraph_string(cell)
                    } else {
                        cell.parse::<u64>().map_err(|error| error.to_string())?
                    };
                }
                Ok(row)
            };
            parse().map_err(|error| format!("{} row {}: {error}", path.display(), index + 2))
        })
        .collect()
}

pub(crate) fn matmul(r: usize, s: usize, c: usize, rng: &mut StdRng) -> Result<Document, String> {
    if [r, s, c].iter().any(|&bits| bits >= 32) {
        return Err("r, s and c must be base-two exponents in [0, 32)".into());
    }
    let (rows, inner, cols) = (dimension(r)?, dimension(s)?, dimension(c)?);
    let mut a = zeros::<u32>(dimension(r + s)?)?;
    let mut b = zeros::<u32>(dimension(c + s)?)?;
    for value in a.iter_mut().chain(&mut b) {
        *value = rng.gen_range(0..256);
    }
    let mut product = zeros::<u64>(dimension(r + c)?)?;
    product
        .par_chunks_mut(cols)
        .enumerate()
        .for_each(|(row, output)| {
            let left = &a[row * inner..(row + 1) * inner];
            for (column, value) in output.iter_mut().enumerate() {
                *value = left
                    .iter()
                    .zip(&b[column * inner..(column + 1) * inner])
                    .map(|(&a, &b)| u64::from(a) * u64::from(b))
                    .sum();
            }
        });
    debug_assert_eq!(product.len(), rows * cols);
    Ok(document([
        ("r", Data::Uint(r as u64)),
        ("s", Data::Uint(s as u64)),
        ("c", Data::Uint(c as u64)),
        ("A", Data::U32(a)),
        ("B", Data::U32(b)),
        ("C", Data::U64(product)),
    ]))
}

pub(crate) fn mul(n: usize, rng: &mut StdRng) -> Result<Document, String> {
    if n >= 32 {
        return Err("n must be a base-two exponent in [0, 32)".into());
    }
    let mut a = zeros::<u32>(dimension(n)?)?;
    let mut b = zeros::<u32>(a.len())?;
    for value in a.iter_mut().chain(&mut b) {
        *value = rng.gen_range(0..256);
    }
    let product: Vec<u32> = a.iter().zip(&b).map(|(&a, &b)| a * b).collect();
    let first = u64::from(product[0]);
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("first", Data::Uint(first)),
        ("A", Data::U32(a)),
        ("B", Data::U32(b)),
        ("C", Data::U32(product)),
    ]))
}

/// Linear-time Batagelj-Zaversnik core peeling and graph degeneracy.
pub(crate) fn core_decomposition(
    vertices: usize,
    u: &[u32],
    v: &[u32],
) -> Result<(Vec<u32>, u32), String> {
    if vertices == 0 || vertices as u128 > 1u128 << 32 || u.len() != v.len() {
        return Err("invalid graph dimensions".into());
    }
    let mut degree = zeros::<u32>(vertices)?;
    for (&a, &b) in u.iter().zip(v) {
        if a == b || a as usize >= vertices || b as usize >= vertices {
            return Err("invalid simple-graph edge".into());
        }
        for vertex in [a, b] {
            degree[vertex as usize] = degree[vertex as usize]
                .checked_add(1)
                .ok_or("vertex degree exceeds u32")?;
        }
    }
    let mut offsets = zeros::<usize>(vertices + 1)?;
    for (vertex, &count) in degree.iter().enumerate() {
        offsets[vertex + 1] = offsets[vertex]
            .checked_add(count as usize)
            .ok_or("adjacency size overflow")?;
    }
    let mut adjacency = zeros::<u32>(offsets[vertices])?;
    let mut cursor = offsets[..vertices].to_vec();
    for (&a, &b) in u.iter().zip(v) {
        adjacency[cursor[a as usize]] = b;
        cursor[a as usize] += 1;
        adjacency[cursor[b as usize]] = a;
        cursor[b as usize] += 1;
    }
    drop(cursor);
    let mut buckets = zeros::<usize>(*degree.iter().max().unwrap() as usize + 1)?;
    for &count in &degree {
        buckets[count as usize] += 1;
    }
    let mut start = 0;
    for bucket in &mut buckets {
        let count = *bucket;
        *bucket = start;
        start += count;
    }
    let mut order = zeros::<u32>(vertices)?;
    let mut position = zeros::<usize>(vertices)?;
    for (vertex, &count) in degree.iter().enumerate() {
        let bucket = &mut buckets[count as usize];
        position[vertex] = *bucket;
        order[*bucket] = vertex as u32;
        *bucket += 1;
    }
    for count in (1..buckets.len()).rev() {
        buckets[count] = buckets[count - 1];
    }
    buckets[0] = 0;
    let mut degeneracy = 0;
    for index in 0..vertices {
        let vertex = order[index] as usize;
        degeneracy = degeneracy.max(degree[vertex]);
        for &neighbor in &adjacency[offsets[vertex]..offsets[vertex + 1]] {
            let neighbor = neighbor as usize;
            if degree[neighbor] > degree[vertex] {
                let count = degree[neighbor] as usize;
                let old = position[neighbor];
                let new = buckets[count];
                let other = order[new] as usize;
                order.swap(old, new);
                position[other] = old;
                position[neighbor] = new;
                buckets[count] += 1;
                degree[neighbor] -= 1;
            }
        }
    }
    Ok((order, degeneracy))
}

pub(crate) fn kcore(n: usize, m: usize, rng: &mut StdRng) -> Result<Document, String> {
    if !(1..=32).contains(&n) || m >= 63 {
        return Err("kcore requires 1 <= n <= 32 and 0 <= m < 63".into());
    }
    let (vertices, edges) = (dimension(n)?, dimension(m)?);
    let pairs = (vertices as u64) * (vertices as u64 - 1) / 2;
    if edges as u64 > pairs {
        return Err("too many edges for a simple graph".into());
    }
    let ranks = sample(pairs, edges, rng)?;
    let mut u = zeros::<u32>(edges)?;
    let mut v = zeros::<u32>(edges)?;
    for (edge, rank) in ranks.into_iter().enumerate() {
        let upper = ((1 + 8 * u128::from(rank)).isqrt() + 1) / 2;
        let lower = u128::from(rank) - upper * (upper - 1) / 2;
        u[edge] = lower as u32;
        v[edge] = upper as u32;
    }
    let (order, degeneracy) = core_decomposition(vertices, &u, &v)?;
    let mut labels = zeros::<u32>(vertices)?;
    for (label, &vertex) in order.iter().enumerate() {
        labels[vertex as usize] = label as u32;
    }
    drop(order);
    let mut d = zeros::<u64>(vertices)?;
    let mut c_v = zeros::<u64>(vertices)?;
    let mut c_delta = zeros::<u64>(vertices)?;
    for (a, b) in u.iter_mut().zip(&mut v) {
        let (left, right) = (labels[*a as usize], labels[*b as usize]);
        *a = left.min(right);
        *b = left.max(right);
        d[*a as usize] += 1;
        c_v[*b as usize] += 1;
        c_delta[(*b - *a - 1) as usize] += 1;
    }
    drop(labels);
    let bits = bit_length(*d.iter().max().unwrap());
    let c_d = histogram(&d, dimension(bits)?)?;
    Ok(document([
        ("n", Data::Uint(n as u64)),
        ("m", Data::Uint(m as u64)),
        ("kbits", Data::Uint(bits as u64)),
        ("K", Data::Uint(1u64 << bits)),
        ("degeneracy", Data::Uint(u64::from(degeneracy))),
        ("U", Data::U32(u)),
        ("V", Data::U32(v)),
        ("D", Data::U64(d)),
        ("c_D", Data::U64(c_d)),
        ("c_Delta", Data::U64(c_delta)),
        ("c_V", Data::U64(c_v)),
    ]))
}

/// AAT currently materializes both tables. Reject an impossible request before
/// allocating its sampled edges, packed matrix, or quadratic Gram witness.
fn aat_check_memory(r: usize, c: usize, budget: Option<u128>) -> Result<(), String> {
    let packed_a = (1u128 << (r + c)).div_ceil(64) * 8;
    let gram_h = (1u128 << (2 * r)) * 2;
    let minimum = packed_a + gram_h;
    if let Some(budget) = budget {
        if minimum > budget {
            return Err(format!(
                "AAT preflight: minimum {minimum} bytes exceeds memory budget {budget} bytes: \
                 packed A={packed_a} bytes; u16 H={gram_h} bytes. These quadratic tables \
                 coexist before prover scratch, JSON, or PCS work; caching does not remove them. \
                 No graph was allocated or proof run."
            ));
        }
    }
    Ok(())
}

fn aat_memory_budget() -> Result<Option<u128>, String> {
    let configured = match std::env::var("ZK_GRAPHS_AAT_MAX_MEMORY_GIB") {
        Ok(value) => {
            let gib: f64 = value.parse().map_err(|_| "ZK_GRAPHS_AAT_MAX_MEMORY_GIB must be a positive finite number")?;
            if !gib.is_finite() || gib <= 0.0 || gib > (1u64 << 32) as f64 {
                return Err("ZK_GRAPHS_AAT_MAX_MEMORY_GIB must be finite, positive, and at most 2^32".into());
            }
            Some((gib * (1u64 << 30) as f64) as u128)
        }
        Err(std::env::VarError::NotPresent) => None,
        Err(_) => return Err("ZK_GRAPHS_AAT_MAX_MEMORY_GIB must be valid text".into()),
    };
    let mut available = None;
    if let Ok(info) = std::fs::read_to_string("/proc/meminfo") {
        let read = |name: &str| info.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key == name).then(|| value.split_whitespace().next()?.parse::<u128>().ok().map(|kb| kb * 1024)).flatten()
        });
        available = read("MemAvailable").or_else(|| read("MemTotal"));
    }
    #[cfg(target_os = "macos")]
    if available.is_none() {
        available = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|output| output.trim().parse::<u128>().ok());
    }
    Ok(match (configured, available.filter(|&bytes| bytes > 0)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    })
}

pub(crate) fn aat(
    q: usize,
    r: usize,
    c: usize,
    rng: &mut StdRng,
    bits: Option<usize>,
) -> Result<Document, String> {
    if q >= 63 || r >= 32 || c >= 32 || r + c >= 63 {
        return Err("AAT requires 0 <= q < 63, 0 <= r,c < 32, r+c < 63".into());
    }
    if q > r + c {
        return Err("2^q ones cannot fit in a 2^r by 2^c matrix".into());
    }
    if bits.is_some_and(|bits| bits > 16) {
        return Err("range bits must be in [0,16] and strictly bound H".into());
    }
    aat_check_memory(r, c, aat_memory_budget()?)?;
    let (rows, cols, length, count) = (
        dimension(r)?,
        dimension(c)?,
        dimension(r + c)?,
        dimension(q)?,
    );
    if count as u128 > rows as u128 * u128::from(u16::MAX) {
        return Err("a user has more than 65535 actions (u16 Gram limit)".into());
    }
    let mut entries = sample(length as u64, count, rng)?;
    entries.sort_unstable();
    let mut words = zeros::<u64>(length.div_ceil(64))?;
    let mut row_offsets = zeros::<usize>(rows + 1)?;
    let mut col_offsets = zeros::<usize>(cols + 1)?;
    let mut columns = zeros::<u32>(count)?;
    for (entry, &index) in entries.iter().enumerate() {
        let (user, action) = (index as usize / cols, index as usize % cols);
        words[index as usize / 64] |= 1u64 << (index % 64);
        row_offsets[user + 1] += 1;
        col_offsets[action + 1] += 1;
        columns[entry] = action as u32;
    }
    if row_offsets.iter().any(|&count| count > u16::MAX as usize) {
        return Err("a user has more than 65535 actions (u16 Gram limit)".into());
    }
    for offsets in [&mut row_offsets, &mut col_offsets] {
        for index in 1..offsets.len() {
            offsets[index] += offsets[index - 1];
        }
    }
    let mut users = zeros::<u32>(count)?;
    let mut cursor = col_offsets[..cols].to_vec();
    for index in entries {
        let (user, action) = (index as usize / cols, index as usize % cols);
        users[cursor[action]] = user as u32;
        cursor[action] += 1;
    }
    drop(cursor);
    let mut h = zeros::<u16>(dimension(2 * r)?)?;
    h.par_chunks_mut(rows)
        .enumerate()
        .try_for_each(|(u, row)| {
            for &action in &columns[row_offsets[u]..row_offsets[u + 1]] {
                let action = action as usize;
                for &v in &users[col_offsets[action]..col_offsets[action + 1]] {
                    if v as usize != u {
                        row[v as usize] = row[v as usize]
                            .checked_add(1)
                            .ok_or("Gram entries exceed u16")?;
                    }
                }
            }
            Ok::<(), String>(())
        })?;
    let maximum = u64::from(*h.par_iter().max().unwrap());
    let bits = bits.unwrap_or_else(|| bit_length(maximum));
    if maximum >= 1u64 << bits {
        return Err("range bits must be in [0,16] and strictly bound H".into());
    }
    let counts = histogram(&h, dimension(bits)?)?;
    let sparse = if count <= length / 64 {
        Some(SparseAux {
            offsets: [row_offsets, col_offsets],
            indices: [columns, users],
        })
    } else {
        None
    };
    Ok(document([
        ("q", Data::Uint(q as u64)),
        ("r", Data::Uint(r as u64)),
        ("c", Data::Uint(c as u64)),
        ("bits", Data::Uint(bits as u64)),
        ("A", Data::Binary(BinaryInput { words, sparse })),
        ("H", Data::U16(h)),
        ("c_H", Data::U64(counts)),
    ]))
}

#[cfg(test)]
mod aat_preflight_tests {
    use super::*;

    #[test]
    fn aat_preflight_rejects_quadratic_tables_before_allocation() {
        // 2^28 users/actions: 8 PiB packed A and 128 PiB u16 H.
        let packed_a = 1u128 << 53;
        let gram_h = 1u128 << 57;
        let error = aat_check_memory(28, 28, Some(2500u128 << 30)).unwrap_err();
        assert!(error.contains(&format!("packed A={packed_a}")));
        assert!(error.contains(&format!("u16 H={gram_h}")));
        assert!(error.contains("No graph was allocated"));
        assert!(aat_check_memory(28, 28, Some(packed_a + gram_h)).is_ok());
    }

    #[test]
    fn aat_preflight_handles_rectangles_and_small_packed_domains() {
        // A has two bits but occupies one u64; H has one u16 cell.
        assert!(aat_check_memory(0, 1, Some(9)).is_err());
        assert!(aat_check_memory(0, 1, Some(10)).is_ok());
        // A=2^12 bits=512 bytes, H=2^8 u16=512 bytes.
        assert!(aat_check_memory(4, 8, Some(1023)).is_err());
        assert!(aat_check_memory(4, 8, Some(1024)).is_ok());
        assert!(aat_check_memory(4, 8, None).is_ok());
    }
}
