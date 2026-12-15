use crate::{generate_data::{self, Ic1Tables}, protocol};
use ark_bn254::Fr;
use ark_ff::Field;
use ark_std::Zero;
use num_bigint::BigUint;
use rand::{SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::{collections::{HashMap, HashSet, VecDeque}, fs, sync::atomic::{AtomicUsize, Ordering}};

const SOURCE: &str = include_str!("../../zkgraph_ic1.protocol");
const MAIN_FIELDS: [(&str, usize); 9] = [
    ("friend_id", 0), ("last_name", 2), ("distance", 8), ("birthday", 4),
    ("creation_date", 5), ("gender", 3), ("browser_used", 7), ("location_ip", 6), ("city_name", 10),
];
const COLLECTION_FIELDS: [&str; 5] = [
    "collection_friend_id", "collection_kind", "collection_value", "collection_year", "collection_place",
];

fn person(id: u64, first: u64, last: u64) -> [u64; 8] {
    [id, first, last, id % 2, id.wrapping_add(1000), id.wrapping_add(2000),
        id.wrapping_add(3000), id.wrapping_add(4000)]
}

fn tables(persons: Vec<[u64; 8]>, knows: Vec<[u64; 2]>) -> Ic1Tables {
    let locations = persons.iter().enumerate().map(|(i, row)| [row[0], 1000 + i as u64]).collect();
    let places = persons.iter().enumerate().map(|(i, _)| [1000 + i as u64, 10000 + i as u64, 0]).collect();
    Ic1Tables { persons, knows, emails: vec![], languages: vec![], locations, places,
        study: vec![], work: vec![], organisations: vec![], org_locations: vec![] }
}

fn fixture_tables() -> Ic1Tables {
    let mut input = tables(vec![
        person(1, 42, 0), person(2, 42, 30), person(3, 43, 1), person(4, 42, 20),
        person(5, 42, 20), person(6, 42, 10), person(7, 42, 0), person(8, 42, 0),
        person(9, 42, 10), person(10, 42, 1),
    ], vec![[1, 2], [3, 1], [1, 9], [2, 4], [4, 3], [3, 5], [4, 6], [6, 5],
        [6, 7], [8, 10], [2, 1], [1, 1], [4, 4]]);
    input.places.extend([[5000, 30000, 0], [5001, 30001, 0], [5002, 30002, 1]]);
    input.organisations = vec![[201, 0, 20001], [202, 0, 20002], [203, 1, 20003], [204, 1, 20004]];
    input.org_locations = vec![[201, 5000], [202, 5001], [203, 5002], [204, 5002]];
    input.emails = vec![[9, 9001], [9, 9001], [9, 9002], [2, 2001], [4, 4001], [7, 7001], [1, 1001], [3, 3001]];
    input.languages = vec![[9, 90], [9, 91], [2, 20], [4, 40], [4, 40], [6, 60], [8, 80]];
    input.study = vec![[9, 201, 2000], [9, 201, 2000], [2, 202, 2001], [4, 201, 2002], [7, 201, 2003]];
    input.work = vec![[9, 203, 2010], [9, 204, 2011], [5, 203, 2012], [5, 203, 2012], [7, 204, 2013]];
    input
}

fn many_tables() -> Ic1Tables {
    let mut persons = vec![person(1, 42, 0)];
    let mut knows = vec![];
    for i in 0..25 {
        persons.push(person(100 + i, 42, 10 + i / 3));
        knows.push([100 + i, 1]);
    }
    // These profiles sort ahead by name but fail the first-name/radius filters.
    for (id, first) in [(200, 43), (201, 43), (202, 43), (203, 42), (204, 42)] {
        persons.push(person(id, first, 0));
    }
    knows.extend([[1, 200], [200, 201], [201, 202], [202, 203]]);
    let mut input = tables(persons, knows);
    input.emails = (100..125).map(|id| [id, id + 1000]).chain([[1, 999], [203, 998], [204, 997]]).collect();
    input
}

fn witness(input: Ic1Tables, root: u64, name: u64) -> Value {
    serde_json::to_value(generate_data::ic1_witness(input, root, name).unwrap()).unwrap()
}

fn fixture() -> Value { witness(fixture_tables(), 1, 42) }

fn run(data: Value) -> Result<protocol::Report, String> {
    protocol::run(SOURCE, data, &mut StdRng::seed_from_u64(731), |_, _| {})
}

fn numbers(data: &Value, name: &str) -> Vec<u64> {
    data[name].as_array().unwrap().iter().map(|value| value.as_u64().unwrap()).collect()
}

fn rows<const N: usize>(data: &Value, name: &str, dimension: &str) -> Vec<[u64; N]> {
    let size = 1usize << data[dimension].as_u64().unwrap();
    (0..size).map(|i| std::array::from_fn(|column| data[name][column * size + i].as_u64().unwrap())).collect()
}

fn bits(data: &Value, name: &str, dimension: &str) -> Vec<u64> {
    (0..1usize << data[dimension].as_u64().unwrap()).map(|i| {
        (data[name]["words"][i / 64].as_u64().unwrap() >> (i % 64)) & 1
    }).collect()
}

fn packed(values: &[u64]) -> Value {
    let mut words = vec![0u64; values.len().div_ceil(64)];
    for (i, &value) in values.iter().enumerate() { words[i / 64] |= value << (i % 64); }
    json!({"words": words})
}

fn set_bit(data: &mut Value, name: &str, index: usize, value: u64) {
    let word = data[name]["words"][index / 64].as_u64().unwrap();
    data[name]["words"][index / 64] = json!((word & !(1 << (index % 64))) | (value << (index % 64)));
}

fn vertex(data: &Value, id: u64) -> usize {
    rows::<8>(data, "P", "n").iter().position(|row| row[0] == id).unwrap()
}

fn public_main(data: &Value) -> Vec<[u64; 9]> {
    (0..data["result_count"].as_u64().unwrap()).map(|i| {
        std::array::from_fn(|column| data[format!("{}_{i}", MAIN_FIELDS[column].0)].as_u64().unwrap())
    }).collect()
}

fn public_collections(data: &Value) -> Vec<[u64; 5]> {
    (0..data["collection_count"].as_u64().unwrap()).map(|i| {
        std::array::from_fn(|column| data[format!("{}_{i}", COLLECTION_FIELDS[column])].as_u64().unwrap())
    }).collect()
}

// Independent unrestricted BFS, then query filtering/top20, then complete joins
// over the original ten tables. It never consumes proof labels or joined rows.
fn oracle(input: &Ic1Tables, root: u64, name: u64) -> (Vec<[u64; 9]>, Vec<[u64; 5]>) {
    let mut adjacency: HashMap<u64, HashSet<u64>> = HashMap::new();
    for &[a, b] in &input.knows {
        adjacency.entry(a).or_default().insert(b);
        adjacency.entry(b).or_default().insert(a);
    }
    let mut distance = HashMap::from([(root, 0u64)]);
    let mut queue = VecDeque::from([root]);
    while let Some(id) = queue.pop_front() {
        for &other in adjacency.get(&id).into_iter().flatten() {
            if !distance.contains_key(&other) {
                distance.insert(other, distance[&id] + 1);
                queue.push_back(other);
            }
        }
    }
    let mut selected: Vec<_> = input.persons.iter().filter(|p| p[0] != root && p[1] == name
        && distance.get(&p[0]).is_some_and(|&d| d <= 3)).collect();
    selected.sort_by_key(|p| (distance[&p[0]], p[2], p[0]));
    selected.truncate(20);
    let places: HashMap<_, _> = input.places.iter().map(|row| (row[0], row[1])).collect();
    let locations: HashMap<_, _> = input.locations.iter().map(|row| (row[0], row[1])).collect();
    let org_locations: HashMap<_, _> = input.org_locations.iter().map(|row| (row[0], row[1])).collect();
    let organisations: HashMap<_, _> = input.organisations.iter().map(|row| (row[0], row[2])).collect();
    let main = selected.iter().map(|p| [p[0], p[2], distance[&p[0]], p[4], p[5], p[3], p[7], p[6], places[&locations[&p[0]]]]).collect();
    let ids: HashSet<_> = selected.iter().map(|p| p[0]).collect();
    let mut collections = vec![];
    for (kind, relation) in [(0, &input.emails), (1, &input.languages)] {
        for &[id, value] in relation {
            if ids.contains(&id) { collections.push([id, kind, value, 0, 0]); }
        }
    }
    for (kind, relation) in [(2, &input.study), (3, &input.work)] {
        for &[id, org, year] in relation {
            if ids.contains(&id) {
                collections.push([id, kind, organisations[&org], year, places[&org_locations[&org]]]);
            }
        }
    }
    collections.sort();
    (main, collections)
}

fn assert_oracle(data: &Value, input: &Ic1Tables, root: u64, name: u64) {
    let (main, expected_collections) = oracle(input, root, name);
    assert_eq!(public_main(data), main);
    let mut actual_collections = public_collections(data);
    actual_collections.sort();
    assert_eq!(actual_collections, expected_collections);
}

fn candidate_rows(data: &Value) -> Vec<[u64; 16]> {
    let count = bits(data, "RActive", "n").into_iter().sum::<u64>() as usize;
    rows::<16>(data, "R", "n")[..count].to_vec()
}

fn collection_rows(data: &Value) -> Vec<[u64; 8]> {
    rows::<8>(data, "Q", "h")[..data["collection_count"].as_u64().unwrap() as usize].to_vec()
}

fn replace_collections(data: &mut Value, output: Vec<[u64; 8]>) {
    let count = output.len();
    let size = 1usize << data["h"].as_u64().unwrap();
    assert!(count <= size);
    let mut padded = output;
    padded.resize(size, [u64::MAX, 4, 0, 0, 0, 0, 0, 0]);
    data["Q"] = json!((0..8).flat_map(|column| padded.iter().map(move |row| row[column])).collect::<Vec<_>>());
    data["QActive"] = packed(&(0..size).map(|i| u64::from(i < count)).collect::<Vec<_>>());
    data["collection_count"] = json!(count);
    let object = data.as_object_mut().unwrap();
    object.retain(|key, _| !COLLECTION_FIELDS.iter().any(|name| key.starts_with(&format!("{name}_"))));
    for (i, row) in padded[..count].iter().enumerate() {
        for (column, name) in COLLECTION_FIELDS.iter().enumerate() { object.insert(format!("{name}_{i}"), json!(row[column])); }
    }
}

fn collections_from_enrichment(data: &mut Value) {
    let relation = rows::<4>(data, "T", "h");
    let enrichment = rows::<4>(data, "N", "h");
    let mut output: Vec<_> = relation.iter().zip(enrichment).filter(|(_, n)| n[2] == 1)
        .map(|(t, n)| [t[0], t[1], n[0], t[3], n[1], 0, 0, 0]).collect();
    let positions: HashMap<_, _> = candidate_rows(data).iter().take(20).enumerate().map(|(i, row)| (row[0], i)).collect();
    output.sort_by_key(|row| (positions.get(&row[0]).copied().unwrap_or(usize::MAX), row[1], row[2], row[3], row[4]));
    replace_collections(data, output);
}

fn collections_from_selection(data: &mut Value) {
    let people = rows::<8>(data, "P", "n");
    let selected = bits(data, "Selected", "n");
    let relation = rows::<4>(data, "T", "h");
    for (i, row) in relation.iter().enumerate() {
        let p = people.iter().position(|p| p[0] == row[0]).unwrap();
        data["N"][2 * relation.len() + i] = json!(selected[p]);
    }
    collections_from_enrichment(data);
}

fn packed_key(row: &[u64; 16]) -> Fr {
    let radix = Fr::from(2).pow([64]);
    Fr::from(row[8]) * radix.square() + Fr::from(row[2]) * radix + Fr::from(row[0])
}

// Rebuild the complete answer, every public scalar, prefix, ordering gap,
// selected-person flag and nested collection after a forged candidate change.
fn replace_results(data: &mut Value, candidates: Vec<[u64; 16]>) {
    let count = candidates.len().min(20);
    let eligible = candidates.len();
    let size = 1usize << data["n"].as_u64().unwrap();
    assert!(eligible <= size);
    let mut padded = candidates;
    padded.resize(size, [u64::MAX, 0, u64::MAX, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0]);
    data["R"] = json!((0..16).flat_map(|column| padded.iter().map(move |row| row[column])).collect::<Vec<_>>());
    data["RActive"] = packed(&(0..size).map(|i| u64::from(i < eligible)).collect::<Vec<_>>());
    data["Top"] = packed(&(0..size).map(|i| u64::from(i < count)).collect::<Vec<_>>());
    data["result_count"] = json!(count);
    data["RGap"] = json!((0..size).map(|i| {
        (padded.get(i + 1).map(packed_key).unwrap_or(Fr::from(2).pow([136]) - Fr::from(1)) - packed_key(&padded[i])).to_string()
    }).collect::<Vec<_>>());
    let ids: HashSet<_> = padded[..count].iter().map(|row| row[0]).collect();
    data["Selected"] = packed(&rows::<8>(data, "P", "n").iter().map(|p| u64::from(ids.contains(&p[0]))).collect::<Vec<_>>());
    let object = data.as_object_mut().unwrap();
    object.retain(|key, _| !MAIN_FIELDS.iter().any(|(name, _)| key.starts_with(&format!("{name}_"))));
    for (i, row) in padded[..count].iter().enumerate() {
        for (name, column) in MAIN_FIELDS { object.insert(format!("{name}_{i}"), json!(row[column])); }
    }
    collections_from_selection(data);
}

fn results_from_candidate_flags(data: &mut Value) {
    let people = rows::<8>(data, "P", "n");
    let locations = rows::<2>(data, "L", "n");
    let distances = numbers(data, "D");
    let cities = numbers(data, "CName");
    let flags = bits(data, "Candidate", "n");
    let mut candidates: Vec<_> = people.iter().enumerate().filter(|(i, _)| flags[*i] == 1).map(|(i, p)| {
        let mut row = [0u64; 16];
        row[..8].copy_from_slice(p);
        row[8..11].copy_from_slice(&[distances[i], locations[i][1], cities[i]]);
        row
    }).collect();
    candidates.sort_by_key(|row| (row[8], row[2], row[0]));
    replace_results(data, candidates);
}

fn candidates_from_flags(data: &mut Value) {
    let active = bits(data, "A", "n");
    let names = bits(data, "NameMatch", "n");
    let roots = bits(data, "Root", "n");
    let far = bits(data, "Far", "n");
    data["Candidate"] = packed(&(0..active.len()).map(|i| active[i] * names[i] * (1 - roots[i]) * (1 - far[i])).collect::<Vec<_>>());
    results_from_candidate_flags(data);
}

// Rebuild all lookup counts and edge labels after changing a capped-distance
// certificate. No stale predecessor/gather/result witness can cause rejection.
fn rebuild_labels(data: &mut Value) {
    let people = rows::<8>(data, "P", "n");
    let edges = rows::<2>(data, "E", "m");
    let distances = numbers(data, "D");
    let mut predecessors = numbers(data, "Pred");
    let query = data["query_id"].as_u64().unwrap();
    let name = data["query_first_name"].as_u64().unwrap();
    let mut indices = HashMap::new();
    for (i, row) in people.iter().enumerate() { indices.entry(row[0]).or_insert(i); }
    let roots: Vec<_> = people.iter().map(|row| u64::from(row[0] == query)).collect();
    let far: Vec<_> = distances.iter().map(|&d| u64::from(d == 4)).collect();
    data["Root"] = packed(&roots);
    data["Far"] = packed(&far);
    data["NameMatch"] = packed(&people.iter().map(|row| u64::from(row[1] == name)).collect::<Vec<_>>());
    for (key, values) in [
        ("RootInv", people.iter().map(|p| Fr::from(p[0]) - Fr::from(query)).collect::<Vec<_>>()),
        ("NameInv", people.iter().map(|p| Fr::from(p[1]) - Fr::from(name)).collect()),
        ("DInv", distances.iter().map(|&d| Fr::from(d)).collect()),
        ("FarInv", distances.iter().map(|&d| Fr::from(d) - Fr::from(4)).collect()),
    ] { data[key] = json!(values.into_iter().map(|v| v.inverse().unwrap_or_else(Fr::zero).to_string()).collect::<Vec<_>>()); }
    let mut pd = vec![4u64; people.len()];
    let mut hp = vec![0u64; people.len()];
    let mut hf = vec![0u64; edges.len()];
    let mut hr = vec![0u64; edges.len()];
    for (i, p) in people.iter().enumerate() {
        if roots[i] == 1 || far[i] == 1 { predecessors[i] = u64::MAX; continue; }
        if let Some(&parent) = indices.get(&predecessors[i]) { pd[i] = distances[parent]; hp[parent] += 1; }
        if let Some(edge) = edges.iter().position(|edge| *edge == [p[0], predecessors[i]]) { hf[edge] += 1; }
        else if let Some(edge) = edges.iter().position(|edge| *edge == [predecessors[i], p[0]]) { hr[edge] += 1; }
    }
    let mut j = vec![0u64; 2 * edges.len()];
    let mut hj = vec![0u64; people.len()];
    for (i, edge) in edges.iter().enumerate() {
        for side in 0..2 { let p = indices[&edge[side]]; j[side * edges.len() + i] = distances[p]; hj[p] += 1; }
    }
    data["EdgeInv"] = json!(edges.iter().map(|&[a, b]| {
        ((Fr::from(a) - Fr::from(u64::MAX)) * (Fr::from(b) - Fr::from(u64::MAX)))
            .inverse().unwrap_or_else(Fr::zero).to_string()
    }).collect::<Vec<_>>());
    for (key, values) in [("Pred", predecessors), ("PD", pd), ("HP", hp), ("HF", hf), ("HR", hr), ("J", j), ("HJ", hj)] {
        data[key] = json!(values);
    }
    candidates_from_flags(data);
}

#[test]
fn ic1_matches_independent_bfs_and_every_join_with_complete_duplicate_preserving_collections() {
    let input = fixture_tables();
    let data = witness(input.clone(), 1, 42);
    assert_oracle(&data, &input, 1, 42);
    assert_eq!(public_main(&data).iter().map(|row| row[0]).collect::<Vec<_>>(), vec![9, 2, 4, 5, 6]);
    assert_eq!(data["collection_count"], 19);
    let hidden = run(data.clone()).unwrap();
    assert!(hidden.zero_knowledge && hidden.zk_proof_bytes > 0);
    let plain = protocol::run_with_mode(SOURCE, data.clone(), &mut StdRng::seed_from_u64(731), |_, _| {}, false).unwrap();
    assert_eq!((hidden.sumchecks, hidden.fractional_sumchecks), (plain.sumchecks, plain.fractional_sumchecks));
    assert!(!plain.zero_knowledge && plain.zk_proof_bytes == 0);
    let mut reordered = data;
    let mut collections = collection_rows(&reordered);
    collections.reverse();
    replace_collections(&mut reordered, collections);
    run(reordered).unwrap();
}

#[test]
fn ic1_filters_all_profiles_before_top20_and_enriches_every_selected_person() {
    let input = many_tables();
    let data = witness(input.clone(), 1, 42);
    assert_oracle(&data, &input, 1, 42);
    assert_eq!(data["result_count"], 20);
    assert_eq!(candidate_rows(&data).len(), 25);
    assert_eq!(data["collection_count"], 20);
    assert_eq!(public_main(&data).iter().map(|row| row[0]).collect::<Vec<_>>(), (100..120).collect::<Vec<_>>());
    run(data).unwrap();
}

#[test]
fn ic1_handles_empty_lists_source_only_zero_encoded_names_and_full_width_order_keys() {
    for (input, root, name, expected) in [
        (tables(vec![person(1, 42, 0)], vec![]), 1, 42, 0),
        (tables(vec![person(1, 0, 0), person(2, 0, 0)], vec![[2, 1]]), 1, 0, 1),
        (tables(vec![person(0, u64::MAX, 0), person(u64::MAX - 1, u64::MAX, u64::MAX), person(2, u64::MAX, 0)],
            vec![[0, u64::MAX - 1], [u64::MAX - 1, 2]]), 0, u64::MAX, 2),
    ] {
        let data = witness(input.clone(), root, name);
        assert_eq!(data["result_count"], expected);
        assert_eq!(data["collection_count"], 0);
        assert_oracle(&data, &input, root, name);
        run(data).unwrap();
    }
}

#[test]
fn ic1_rejects_nonminimal_hidden_and_promoted_distances_with_fully_refreshed_certificates() {
    for reverse in [false, true] {
        let mut input = fixture_tables();
        input.knows.retain(|edge| *edge != [2, 1]);
        if reverse { input.knows[0].reverse(); }
        let mut data = witness(input, 1, 42);
        let (two, four) = (vertex(&data, 2), vertex(&data, 4));
        data["D"][two] = json!(3);
        data["Pred"][two] = json!(4);
        data["Pred"][four] = json!(3);
        rebuild_labels(&mut data);
        assert_eq!(data["PD"][two], 2);
        assert!(run(data).is_err(), "accepted a longer valid predecessor path despite a direct shortcut");
    }
    for (id, distance, predecessor) in [(6, 4, u64::MAX), (7, 3, 4), (8, 1, 1)] {
        let mut data = fixture();
        let p = vertex(&data, id);
        data["D"][p] = json!(distance);
        data["Pred"][p] = json!(predecessor);
        if id == 8 {
            let other = vertex(&data, 10);
            data["D"][other] = json!(2);
            data["Pred"][other] = json!(8);
        }
        rebuild_labels(&mut data);
        assert!(run(data).is_err(), "accepted a forged capped distance for person {id}");
    }
}

#[test]
fn ic1_rejects_false_name_root_and_top_membership_flags_with_matching_downstream_outputs() {
    let mut data = fixture();
    let p = vertex(&data, 3);
    set_bit(&mut data, "NameMatch", p, 1);
    data["NameInv"][p] = json!("0");
    candidates_from_flags(&mut data);
    assert!(public_main(&data).iter().any(|row| row[0] == 3));
    assert!(run(data).is_err(), "accepted a different first name through a forged match flag");
    let mut data = fixture();
    let p = vertex(&data, 1);
    set_bit(&mut data, "Root", p, 0);
    candidates_from_flags(&mut data);
    assert!(run(data).is_err(), "accepted the root as a zero-distance result");
    for (id, selected) in [(9, 0), (7, 1)] {
        let mut data = fixture();
        let p = vertex(&data, id);
        set_bit(&mut data, "Selected", p, selected);
        collections_from_selection(&mut data);
        assert!(run(data).is_err(), "accepted false top20 membership for collection owner {id}");
    }
}

#[test]
fn ic1_rejects_sorted_top20_with_a_missing_best_or_duplicated_lower_candidate() {
    for duplicate in [false, true] {
        let mut data = witness(many_tables(), 1, 42);
        let mut candidates = candidate_rows(&data);
        if duplicate { candidates[0] = candidates[24]; candidates.sort_by_key(|r| (r[8], r[2], r[0])); }
        else { candidates.remove(0); }
        replace_results(&mut data, candidates);
        assert_eq!(data["result_count"], 20);
        assert!(run(data).is_err(), "accepted incomplete sorted top20 with refreshed nested collections");
    }
}

#[test]
fn ic1_binds_all_public_profile_collection_and_query_fields() {
    for (name, _) in MAIN_FIELDS {
        let mut data = fixture();
        let key = format!("{name}_0");
        data[&key] = json!(data[&key].as_u64().unwrap() + 1);
        assert!(run(data).is_err(), "accepted altered public {key}");
    }
    for name in COLLECTION_FIELDS {
        let mut data = fixture();
        let key = format!("{name}_0");
        data[&key] = json!(data[&key].as_u64().unwrap() + 1);
        assert!(run(data).is_err(), "accepted altered public {key}");
    }
    for (name, value) in [("query_id", 2), ("query_first_name", 43), ("result_count", 4), ("collection_count", 18)] {
        let mut data = fixture();
        data[name] = json!(value);
        assert!(run(data).is_err(), "accepted altered public {name}");
    }
}

#[test]
fn ic1_proves_complete_nested_multisets_for_all_four_relation_kinds() {
    for kind in 0..4 {
        for duplicate in [false, true] {
            let mut data = fixture();
            let mut collections = collection_rows(&data);
            let index = collections.iter().position(|row| row[1] == kind).unwrap();
            if duplicate {
                let other = collections.iter().position(|row| row[1] == kind && *row != collections[index]).unwrap();
                collections[index] = collections[other];
            } else { collections.remove(index); }
            replace_collections(&mut data, collections);
            assert!(run(data).is_err(), "accepted omitted/duplicated kind {kind} row with a consistent public count");
        }
    }
}

#[test]
fn ic1_authenticates_collection_owners_years_types_and_full_org_place_enrichment() {
    for column in [0, 1, 3] {
        let mut data = fixture();
        let mut collections = collection_rows(&data);
        let index = collections.iter().position(|row| row[1] == 2).unwrap();
        collections[index][column] = if column == 0 { 2 } else { collections[index][column] + 1 };
        replace_collections(&mut data, collections);
        assert!(run(data).is_err(), "accepted altered collection column {column}");
    }
    for column in [0, 1] {
        let mut data = fixture();
        let relation = rows::<4>(&data, "T", "h");
        let index = relation.iter().position(|row| row[0] == 9 && row[1] == 2).unwrap();
        let offset = column * relation.len() + index;
        data["N"][offset] = json!(data["N"][offset].as_u64().unwrap() + 1);
        collections_from_enrichment(&mut data);
        assert!(run(data).is_err(), "accepted forged organisation name/location with matching public collections");
    }
    let mut data = fixture();
    let relation = rows::<4>(&data, "T", "h");
    let index = relation.iter().position(|row| row[0] == 9 && row[1] == 2).unwrap();
    set_bit(&mut data, "IsOrg", index, 0);
    data["N"][index] = json!(relation[index][2]);
    data["N"][relation.len() + index] = json!(0);
    collections_from_enrichment(&mut data);
    assert!(run(data).is_err(), "accepted an organisation ID as an unjoined scalar collection value");
}

#[test]
fn ic1_authenticates_all_candidate_profiles_cities_and_three_level_ordering() {
    for (left, right) in [(0, 1), (2, 3), (1, 4)] {
        let mut data = fixture();
        let mut candidates = candidate_rows(&data);
        candidates.swap(left, right);
        replace_results(&mut data, candidates);
        assert!(data["RGap"].as_array().unwrap().iter().any(|gap| gap.as_str().unwrap().parse::<BigUint>().unwrap().bits() > 136));
        assert!(run(data).is_err(), "accepted inverted lastname/ID/distance ordering");
    }
    let mut data = witness(many_tables(), 1, 42);
    let mut candidates = candidate_rows(&data);
    candidates[24][10] += 1;
    replace_results(&mut data, candidates);
    assert!(run(data).is_err(), "accepted a false city for a private candidate outside the public top20");
    let mut data = fixture();
    let p = vertex(&data, 9);
    data["CName"][p] = json!(data["CName"][p].as_u64().unwrap() + 1);
    results_from_candidate_flags(&mut data);
    assert!(run(data).is_err(), "accepted a forged person-city name propagated into every result");
}

#[test]
fn ic1_authenticates_shifted_ordering_keys_and_requires_graph_join_and_collection_openings() {
    let mut data = fixture();
    let mut candidates = candidate_rows(&data);
    candidates.swap(2, 3);
    replace_results(&mut data, candidates);
    data["RGap"][2] = json!("1");
    assert!(data["RGap"].as_array().unwrap().iter().all(|gap| gap.as_str().unwrap().parse::<BigUint>().unwrap().bits() <= 136));
    let changed = SOURCE.replace("prover NextRKey = next(RKey,sentinel)", "prover NextRKey = RKey+RGap");
    assert_ne!(changed, SOURCE);
    assert!(protocol::run(&changed, data.clone(), &mut StdRng::seed_from_u64(731), |_, _| {}).is_err());
    let line = changed.lines().position(|line| line.starts_with("sumcheck p_ordering_5.value")).unwrap() + 1;
    let error = protocol::run_with_mode(&changed, data, &mut StdRng::seed_from_u64(731), |_, _| {}, false).unwrap_err();
    assert!(error.starts_with(&format!("line {line}:")), "bounded forged gaps must fail authenticated next-row linkage: {error}");
    for line in [
        "open C_J(p_edge_labels_1.point) = checked_p_edge_labels_1",
        "open C_CName(p_locations_2.point) = checked_p_locations_2",
        "open C_Selected(p_owners_5.point) = checked_p_owners_5",
        "open C_OName(p_organisation_joins_9.point) = checked_p_organisation_joins_9",
        "open C_Q(p_collections_11.point) = checked_p_collections_11",
        "open C_QActive(p_collection_shift_0.point) = checked_p_collection_shift_0",
    ] {
        let changed = SOURCE.replace(line, "");
        assert_ne!(changed, SOURCE);
        assert!(protocol::run(&changed, fixture(), &mut StdRng::seed_from_u64(731), |_, _| {}).is_err(), "accepted missing {line}");
    }
}

#[test]
fn ic1_authenticates_padding_histograms_inverses_and_output_prefixes() {
    for name in ["HJ", "HP", "HF", "HR", "HB", "HT", "HO", "PGap", "BGap", "OGap"] {
        let mut data = fixture();
        data[name][0] = json!(data[name][0].as_u64().unwrap() + 1);
        assert!(run(data).is_err(), "accepted forged {name}");
    }
    for (name, id) in [("RootInv", 2), ("NameInv", 3), ("DInv", 2), ("FarInv", 2)] {
        let mut data = fixture();
        let index = vertex(&data, id);
        data[name][index] = json!("0");
        assert!(run(data).is_err(), "accepted forged {name}");
    }
    for name in ["RActive", "Top", "QActive"] {
        let mut data = fixture();
        let count = data[if name == "QActive" { "collection_count" } else { "result_count" }].as_u64().unwrap() as usize;
        set_bit(&mut data, name, 1, 0);
        set_bit(&mut data, name, count, 1);
        assert!(run(data).is_err(), "accepted a {name} prefix hole retaining cardinality");
    }
    let mut data = fixture();
    let edges = rows::<2>(&data, "E", "m");
    let padding = edges.iter().position(|edge| *edge == [u64::MAX; 2]).unwrap();
    data["E"][padding] = json!(6);
    rebuild_labels(&mut data);
    // D(6)=3 and D(MAX)=4 satisfy the distance inequalities; canonical edge
    // padding must independently forbid this mixed real/padding endpoint.
    assert!(run(data).is_err(), "accepted a mixed-padding edge with consistent bounded labels");
}

#[test]
fn ic1_rejects_invalid_keys_foreign_keys_locations_and_city_country_or_org_types() {
    for attack in 0..15 {
        let mut input = fixture_tables();
        match attack {
            0 => input.persons.push(input.persons[0]),
            1 => input.places.push(input.places[0]),
            2 => input.organisations.push(input.organisations[0]),
            3 => { input.persons.remove(0); },
            4 => input.knows.push([1, 999]),
            5 => input.locations.push(input.locations[0]),
            6 => { input.locations.remove(0); },
            7 => { input.org_locations.remove(0); },
            8 => input.emails.push([999, 1]),
            9 => input.study[0][1] = 203,
            10 => input.work[0][1] = 201,
            11 => input.study[0][1] = 999,
            12 => input.locations[0][1] = 5002,
            13 => input.org_locations[0][1] = 5002,
            _ => input.org_locations[2][1] = 5000,
        }
        assert!(generate_data::ic1_witness(input, 1, 42).is_err(), "accepted invalid source-domain attack {attack}");
    }
    for (table, dimension, width, id, column, value) in [
        ("B", "p", 4, 1000, 2, 1), ("O", "o", 4, 201, 1, 1),
    ] {
        let mut data = fixture();
        let size = 1usize << data[dimension].as_u64().unwrap();
        assert_eq!(data[table].as_array().unwrap().len(), size * width);
        let row = (0..size).find(|&i| data[table][i].as_u64() == Some(id)).unwrap();
        data[table][column * size + row] = json!(value);
        assert!(run(data).is_err(), "accepted an invalid committed {table} type with unchanged joined names");
    }
    let mut data = fixture();
    data["T"][0] = json!(999);
    assert!(run(data).is_err(), "accepted an unknown collection owner");
}

#[test]
fn ic1_csv_uses_encoded_name_equality_numeric_sorting_and_reference_profile_encodings() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!("zk_graphs_ic1_{}_{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::create_dir(&directory).unwrap();
    for (name, contents) in [
        ("person_0_0.csv", "id|firstName|lastName|gender|birthday|creationDate|locationIP|browserUsed\n1|Root|R|male|1980-01-01|2010-01-02T01:00:00.000+0000|1.2.3.4|Firefox\n2|ab|z|female|1981-02-03|2010-01-02T23:59:59.000+0000|10.20.30.40|Chrome\n3|ca|Aa|male|1982-03-04|2010-01-02T00:00:00.000+0000|5.6.7.8|Safari\n"),
        ("person_knows_person_0_0.csv", "Person.id|Person.id|creationDate\n2|1|unused\n1|3|unused\n"),
        ("person_isLocatedIn_place_0_0.csv", "Person.id|Place.id\n1|10\n2|10\n3|10\n"),
        ("place_0_0.csv", "id|name|url|type\n10|图城|unused|city\n"),
        ("person_email_emailaddress_0_0.csv", "Person.id|email\n2|\"hé|x\"\n2|\"hé|x\"\n"),
        ("person_speaks_language_0_0.csv", "Person.id|language\n3|en\n"),
        ("person_studyAt_organisation_0_0.csv", "Person.id|Organisation.id|classYear\n"),
        ("person_workAt_organisation_0_0.csv", "Person.id|Organisation.id|workFrom\n"),
        ("organisation_0_0.csv", "id|type|name|url\n"),
        ("organisation_isLocatedIn_place_0_0.csv", "Organisation.id|Place.id\n"),
    ] { fs::write(directory.join(name), contents).unwrap(); }
    let encode = |text: &str| text.chars().enumerate().map(|(i, ch)| (i as u64 + 1) * ch as u64).sum::<u64>();
    assert_eq!(encode("ab"), encode("ca"));
    let imported = generate_data::ic1_from_file(&directory, 1, encode("ab"));
    fs::write(directory.join("place_0_0.csv"), "id|name|url|type\n10|图城|unused|country\n").unwrap();
    let malformed = generate_data::ic1_from_file(&directory, 1, encode("ab"));
    fs::remove_dir_all(&directory).unwrap();
    let data = serde_json::to_value(imported.unwrap()).unwrap();
    assert_eq!(public_main(&data), vec![
        [2, encode("z"), 1, 1981 * 365 + 2 * 30 + 3, 2010 * 365 + 30 + 2, 0, encode("Chrome"), u32::from_be_bytes([10, 20, 30, 40]) as u64, encode("图城")],
        [3, encode("Aa"), 1, 1982 * 365 + 3 * 30 + 4, 2010 * 365 + 30 + 2, 1, encode("Safari"), u32::from_be_bytes([5, 6, 7, 8]) as u64, encode("图城")],
    ]);
    let mut actual = public_collections(&data);
    actual.sort();
    assert_eq!(actual, vec![[2, 0, encode("hé|x"), 0, 0], [2, 0, encode("hé|x"), 0, 0], [3, 1, encode("en"), 0, 0]]);
    run(data).unwrap();
    assert!(malformed.is_err());
    let generate = || serde_json::to_value(generate_data::ic1(3, 4, Some(1), Some(42), &mut StdRng::seed_from_u64(931)).unwrap()).unwrap();
    let data = generate();
    assert_eq!(data, generate());
    run(data).unwrap();
}

#[test]
fn ic1_136_bit_limb_weights_match_an_explicit_padded_multilinear_extension() {
    let mut points: Vec<Vec<Fr>> = (0..32).map(|index| {
        (0..5).map(|bit| Fr::from(((index >> (4 - bit)) & 1) as u64)).collect()
    }).collect();
    points.push([2u64, 3, 5, 7, 11].into_iter().map(Fr::from).collect());
    points.push([13u64, 17, 19, 23, 29].into_iter().map(Fr::from).collect());
    for point in points {
        let expected: Fr = (0..17usize).map(|index| {
            let basis: Fr = point.iter().enumerate().map(|(bit, &coordinate)| {
                if (index >> (4 - bit)) & 1 == 1 { coordinate } else { Fr::from(1) - coordinate }
            }).product();
            basis * Fr::from(2).pow([(8 * index) as u64])
        }).sum();
        assert_eq!(protocol::history::limb_weight_for(&point, 8, 136).unwrap(), expected);
    }
    assert!(protocol::history::limb_weight_for(&[Fr::from(0); 4], 8, 136).is_err());
    assert!(protocol::history::limb_weight_for(&[Fr::from(0); 4], 16, 136).is_err());
}

#[test]
fn ic1_136_bit_range_accepts_its_maximum_and_rejects_overflow_negative_and_sixteen_bit_limbs() {
    let source = "prover X = input(\"X\",[1],\"field\")\ncommit C_X X\nverifier range_check([X],[136],8)\n";
    let limit = BigUint::from(1u64) << 136usize;
    let maximum = &limit - BigUint::from(1u64);
    let report = protocol::run(source, json!({"X": [(BigUint::from(1u64) << 128usize).to_string(), maximum.to_string()]}),
        &mut StdRng::seed_from_u64(731), |_, _| {}).unwrap();
    assert!(report.zero_knowledge && report.zk_proof_bytes > 0);
    for value in [limit.to_string(), (-Fr::from(1)).to_string()] {
        let error = protocol::run(source, json!({"X": ["0", value]}), &mut StdRng::seed_from_u64(731), |_, _| {}).unwrap_err();
        assert!(error.contains("sumcheck"), "out-of-range value must fail its proof: {error}");
    }
    let error = protocol::run(&source.replace("[136],8", "[136],16"), json!({"X": ["0", "1"]}),
        &mut StdRng::seed_from_u64(731), |_, _| {}).unwrap_err();
    assert!(error.contains("width"), "136-bit bounds require 8-bit limbs: {error}");
}
