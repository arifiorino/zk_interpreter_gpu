//! Full IC1 witnesses: bounded shortest paths, top twenty profiles, and collections.
use super::*;
use num_bigint::BigUint;

pub(super) const QUERY_ID: u64 = 30786325583618;
pub(super) const FIRST_NAME: u64 = 1034; // zkGraph's encoding of "Chau".
const PAD: u64 = u64::MAX;

#[derive(Clone, Default)]
pub(crate) struct Ic1Tables {
    pub(crate) persons: Vec<[u64; 8]>,
    pub(crate) knows: Vec<[u64; 2]>,
    pub(crate) emails: Vec<[u64; 2]>,
    pub(crate) languages: Vec<[u64; 2]>,
    pub(crate) locations: Vec<[u64; 2]>,
    pub(crate) places: Vec<[u64; 3]>,
    pub(crate) study: Vec<[u64; 3]>,
    pub(crate) work: Vec<[u64; 3]>,
    pub(crate) organisations: Vec<[u64; 3]>,
    pub(crate) org_locations: Vec<[u64; 2]>,
}

fn canonical<const C: usize>(rows: &mut [[u64; C]], name: &str) -> Result<HashMap<u64, usize>, String> {
    rows.sort_unstable_by_key(|row| row[0]);
    if rows.last().is_some_and(|row| row[0] == PAD) {
        return Err(format!("ic1 reserves u64::MAX for padding in {name}"));
    }
    if rows.windows(2).any(|pair| pair[0][0] == pair[1][0]) {
        return Err(format!("ic1 requires unique IDs in {name}"));
    }
    Ok(rows.iter().enumerate().map(|(index, row)| (row[0], index)).collect())
}

fn table_size(count: usize, extra: bool, limit: u32, name: &str) -> Result<usize, String> {
    let size = count.checked_add(usize::from(extra)).and_then(usize::checked_next_power_of_two)
        .ok_or_else(|| format!("ic1 {name} table size overflow"))?.max(1);
    if size.trailing_zeros() >= limit {
        return Err(format!("ic1 {name} exponent must be below {limit}"));
    }
    Ok(size)
}

fn id_gaps<const C: usize>(rows: &[[u64; C]], size: usize) -> Vec<u64> {
    (0..size).map(|i| {
        let current = rows.get(i).map_or(PAD, |row| row[0]);
        let next = rows.get(i + 1).map_or(PAD, |row| row[0]);
        next - current - u64::from(i < rows.len())
    }).collect()
}

fn prefix(count: usize, size: usize) -> Result<BinaryInput, String> {
    let mut values = zeros::<bool>(size)?;
    values[..count].fill(true);
    packed_bits(&values)
}

fn location_map(
    rows: &mut [[u64; 2]],
    entities: &HashMap<u64, usize>,
    places: &HashMap<u64, usize>,
    name: &str,
) -> Result<HashMap<u64, u64>, String> {
    canonical(rows, name)?;
    if rows.len() != entities.len() {
        return Err(format!("ic1 requires exactly one {name} row per entity"));
    }
    for &[entity, place] in rows.iter() {
        if !entities.contains_key(&entity) || !places.contains_key(&place) {
            return Err(format!("ic1 {name} references a missing entity or place"));
        }
    }
    Ok(rows.iter().map(|&[entity, place]| (entity, place)).collect())
}

/// Inputs are valid SNB tables with unique entity IDs and one location per entity.
/// Repeated KNOWS, email, language, study, and work rows retain their multiplicity.
pub(crate) fn ic1_witness(mut tables: Ic1Tables, query: u64, first_name: u64) -> Result<Document, String> {
    if query == PAD {
        return Err("ic1 query ID is reserved for padding".into());
    }
    let persons = canonical(&mut tables.persons, "person")?;
    let places = canonical(&mut tables.places, "place")?;
    let organisations = canonical(&mut tables.organisations, "organisation")?;
    let &root_row = persons.get(&query).ok_or("ic1 query ID does not occur in the person table")?;
    if tables.organisations.iter().any(|row| row[1] > 1) {
        return Err("ic1 organisation type must be 0 (university) or 1 (company)".into());
    }
    if tables.places.iter().any(|row| row[2] > 2) {
        return Err("ic1 place type must be 0 (city), 1 (country), or 2 (continent)".into());
    }
    let locations = location_map(&mut tables.locations, &persons, &places, "person location")?;
    let org_locations = location_map(&mut tables.org_locations, &organisations, &places, "organisation location")?;
    if tables.locations.iter().any(|row| tables.places[places[&row[1]]][2] != 0) {
        return Err("ic1 persons must be located in cities".into());
    }
    if tables.organisations.iter().any(|row| tables.places[places[&org_locations[&row[0]]]][2] != row[1]) {
        return Err("ic1 universities/companies must be located in cities/countries respectively".into());
    }
    let n = table_size(tables.persons.len(), true, 59, "person")?;
    let m = table_size(tables.knows.len(), false, 62, "KNOWS")?;
    let p = table_size(tables.places.len(), true, 61, "place")?;
    let o = table_size(tables.organisations.len(), true, 61, "organisation")?;
    let relation_count = tables.emails.len().checked_add(tables.languages.len())
        .and_then(|count| count.checked_add(tables.study.len()))
        .and_then(|count| count.checked_add(tables.work.len()))
        .ok_or("ic1 collection source count overflow")?;
    let h = table_size(relation_count, false, 60, "collection")?;

    let mut adjacency = zeros::<Vec<(usize, usize, bool)>>(tables.persons.len())?;
    for (edge, &[a, b]) in tables.knows.iter().enumerate() {
        let &ar = persons.get(&a).ok_or_else(|| format!("ic1 KNOWS endpoint {a} does not occur in person"))?;
        let &br = persons.get(&b).ok_or_else(|| format!("ic1 KNOWS endpoint {b} does not occur in person"))?;
        // The flag says whether (child, parent) follows the source edge orientation.
        adjacency[ar].push((br, edge, false));
        adjacency[br].push((ar, edge, true));
    }
    let mut distance = vec![4u64; n];
    let mut parents = zeros::<Option<(usize, usize, bool)>>(n)?;
    let mut queue = VecDeque::from([root_row]);
    distance[root_row] = 0;
    while let Some(vertex) = queue.pop_front() {
        if distance[vertex] == 3 { continue; }
        for &(neighbor, edge, forward) in &adjacency[vertex] {
            if distance[neighbor] == 4 {
                distance[neighbor] = distance[vertex] + 1;
                parents[neighbor] = Some((vertex, edge, forward));
                queue.push_back(neighbor);
            }
        }
    }
    let mut pred = vec![PAD; n];
    let mut pd = vec![4u64; n];
    let mut hp = zeros::<u64>(n)?;
    let mut hf = zeros::<u64>(m)?;
    let mut hr = zeros::<u64>(m)?;
    for (index, parent) in parents.iter().enumerate() {
        if let Some(&(vertex, edge, forward)) = parent.as_ref() {
            pred[index] = tables.persons[vertex][0];
            pd[index] = distance[vertex];
            hp[vertex] += 1;
            if forward { hf[edge] += 1; } else { hr[edge] += 1; }
        }
    }
    let mut hj = zeros::<u64>(n)?;
    let mut j = zeros::<[u64; 2]>(m)?;
    for (index, row) in j.iter_mut().enumerate() {
        let [a, b] = tables.knows.get(index).copied().unwrap_or([PAD; 2]);
        let ar = persons.get(&a).copied().unwrap_or(tables.persons.len());
        let br = persons.get(&b).copied().unwrap_or(tables.persons.len());
        *row = [distance[ar], distance[br]];
        hj[ar] += 1;
        hj[br] += 1;
    }
    let mut hb = zeros::<u64>(p)?;
    let mut city_name = zeros::<u64>(n)?;
    for (index, row) in tables.persons.iter().enumerate() {
        let place = places[&locations[&row[0]]];
        city_name[index] = tables.places[place][1];
        hb[place] += 1;
    }
    let mut org_name = zeros::<u64>(o)?;
    for (index, row) in tables.organisations.iter().enumerate() {
        let place = places[&org_locations[&row[0]]];
        org_name[index] = tables.places[place][1];
        hb[place] += 1;
    }
    let mut root = zeros::<bool>(n)?;
    root[root_row] = true;
    let far: Vec<_> = distance.iter().map(|&d| d == 4).collect();
    let mut name_match = vec![first_name == 0; n];
    let mut candidate = zeros::<bool>(n)?;
    let mut candidates = Vec::new();
    for (index, row) in tables.persons.iter().enumerate() {
        name_match[index] = row[1] == first_name;
        candidate[index] = name_match[index] && !root[index] && !far[index];
        if candidate[index] { candidates.push(index); }
    }
    candidates.sort_unstable_by_key(|&i| (distance[i], tables.persons[i][2], tables.persons[i][0]));
    let result_count = candidates.len().min(20);
    let mut selected = zeros::<bool>(n)?;
    let mut result_position = HashMap::new();
    for (position, &index) in candidates.iter().take(result_count).enumerate() {
        selected[index] = true;
        result_position.insert(tables.persons[index][0], position);
    }
    let r_padding = [PAD, 0, PAD, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0];
    let mut results = vec![r_padding; n];
    for (index, &person) in candidates.iter().enumerate() {
        results[index][..8].copy_from_slice(&tables.persons[person]);
        results[index][8] = distance[person];
        results[index][9] = locations[&tables.persons[person][0]];
        results[index][10] = city_name[person];
    }
    let packed_key = |row: &[u64; 16]| {
        (BigUint::from(row[8]) << 128usize) + (BigUint::from(row[2]) << 64usize) + BigUint::from(row[0])
    };
    let sentinel = (BigUint::from(1u64) << 136usize) - BigUint::from(1u64);
    let result_gap: Vec<_> = results.iter().enumerate().map(|(index, row)| {
        (results.get(index + 1).map(&packed_key).unwrap_or_else(|| sentinel.clone()) - packed_key(row)).to_string()
    }).collect();

    let mut tagged = Vec::with_capacity(relation_count);
    for (kind, rows) in [(0, &tables.emails), (1, &tables.languages)] {
        for &[person, value] in rows { tagged.push([person, kind, value, 0]); }
    }
    for (kind, rows) in [(2, &tables.study), (3, &tables.work)] {
        for &[person, organisation, year] in rows { tagged.push([person, kind, organisation, year]); }
    }
    let mut enrichment = zeros::<[u64; 4]>(h)?;
    let mut is_org = zeros::<bool>(h)?;
    let mut ht = zeros::<u64>(n)?;
    let mut ho = zeros::<u64>(o)?;
    let mut collections = Vec::new();
    for (index, &[person, kind, item, year]) in tagged.iter().enumerate() {
        let &person_row = persons.get(&person)
            .ok_or_else(|| format!("ic1 collection person {person} does not occur in person"))?;
        ht[person_row] += 1;
        let (value, place) = if kind >= 2 {
            let &org = organisations.get(&item)
                .ok_or_else(|| format!("ic1 collection organisation {item} does not occur in organisation"))?;
            if tables.organisations[org][1] != kind - 2 {
                return Err("ic1 study/work must reference a university/company respectively".into());
            }
            ho[org] += 1;
            is_org[index] = true;
            (tables.organisations[org][2], org_name[org])
        } else { (item, 0) };
        enrichment[index] = [value, place, u64::from(selected[person_row]), 1];
        if selected[person_row] {
            collections.push([person, kind, value, year, place, 0, 0, 0]);
        }
    }
    ht[tables.persons.len()] += (h - tagged.len()) as u64;
    collections.sort_by_key(|row| (result_position[&row[0]], row[1], row[2], row[3], row[4]));
    let collection_count = collections.len();
    if collection_count > 65_536 {
        return Err("ic1 supports at most 65536 public collection rows (the public-loop limit)".into());
    }
    let p_table = ic2_columns(&tables.persons, n, [PAD, 0, 0, 0, 0, 0, 0, 0])?;
    let e_table = ic2_columns(&tables.knows, m, [PAD; 2])?;
    let t_table = ic2_columns(&tagged, h, [PAD, 4, 0, 0])?;
    let org_rows: Vec<_> = tables.organisations.iter().map(|&[id, kind, name]| [id, kind, name, 0]).collect();
    let place_rows: Vec<_> = tables.places.iter().map(|&[id, name, kind]| [id, name, kind, 0]).collect();
    let pad = Fr::from(PAD);
    let query_field = Fr::from(query);
    let name_field = Fr::from(first_name);
    let root_inverse = ic2_inverses(p_table[..n].iter().map(|&id| Fr::from(id) - query_field).collect());
    let name_inverse = ic2_inverses(p_table[n..2*n].iter().map(|&name| Fr::from(name) - name_field).collect());
    let distance_inverse = ic2_inverses(distance.iter().map(|&d| Fr::from(d)).collect());
    let far_inverse = ic2_inverses(distance.iter().map(|&d| Fr::from(d) - Fr::from(4u64)).collect());
    let edge_inverse = ic2_inverses((0..m).map(|i| (Fr::from(e_table[i]) - pad) * (Fr::from(e_table[m+i]) - pad)).collect());
    let t_inverse = ic2_inverses(t_table[..h].iter().map(|&id| Fr::from(id) - pad).collect());
    let mut data = document([
        ("n", Data::Uint(n.trailing_zeros() as u64)),
        ("m", Data::Uint(m.trailing_zeros() as u64)),
        ("p", Data::Uint(p.trailing_zeros() as u64)),
        ("o", Data::Uint(o.trailing_zeros() as u64)),
        ("h", Data::Uint(h.trailing_zeros() as u64)),
        ("query_id", Data::Uint(query)),
        ("query_first_name", Data::Uint(first_name)),
        ("result_count", Data::Uint(result_count as u64)),
        ("collection_count", Data::Uint(collection_count as u64)),
        ("P", Data::U64(p_table)),
        ("A", Data::Binary(prefix(tables.persons.len(), n)?)),
        ("PGap", Data::U64(id_gaps(&tables.persons, n))),
        ("L", Data::U64(ic2_columns(&tables.locations, n, [PAD; 2])?)),
        ("CName", Data::U64(city_name)),
        ("B", Data::U64(ic2_columns(&place_rows, p, [PAD, 0, 3, 0])?)),
        ("BA", Data::Binary(prefix(tables.places.len(), p)?)),
        ("BGap", Data::U64(id_gaps(&tables.places, p))),
        ("O", Data::U64(ic2_columns(&org_rows, o, [PAD, 2, 0, 0])?)),
        ("OA", Data::Binary(prefix(tables.organisations.len(), o)?)),
        ("OGap", Data::U64(id_gaps(&tables.organisations, o))),
        ("OL", Data::U64(ic2_columns(&tables.org_locations, o, [PAD; 2])?)),
        ("OName", Data::U64(org_name)),
        ("HB", Data::U64(hb)),
        ("E", Data::U64(e_table)),
        ("EdgeInv", Data::Json(json!(edge_inverse))),
        ("D", Data::U64(distance)),
        ("Root", Data::Binary(packed_bits(&root)?)),
        ("RootInv", Data::Json(json!(root_inverse))),
        ("DInv", Data::Json(json!(distance_inverse))),
        ("Far", Data::Binary(packed_bits(&far)?)),
        ("FarInv", Data::Json(json!(far_inverse))),
        ("Pred", Data::U64(pred)),
        ("PD", Data::U64(pd)),
        ("J", Data::U64(ic2_columns(&j, m, [4; 2])?)),
        ("HJ", Data::U64(hj)),
        ("HP", Data::U64(hp)),
        ("HF", Data::U64(hf)),
        ("HR", Data::U64(hr)),
        ("NameMatch", Data::Binary(packed_bits(&name_match)?)),
        ("NameInv", Data::Json(json!(name_inverse))),
        ("Candidate", Data::Binary(packed_bits(&candidate)?)),
        ("R", Data::U64(ic2_columns(&results, n, r_padding)?)),
        ("RActive", Data::Binary(prefix(candidates.len(), n)?)),
        ("Top", Data::Binary(prefix(result_count, n)?)),
        ("RGap", Data::Json(json!(result_gap))),
        ("Selected", Data::Binary(packed_bits(&selected)?)),
        ("T", Data::U64(t_table)),
        ("N", Data::U64(ic2_columns(&enrichment, h, [0; 4])?)),
        ("TInv", Data::Json(json!(t_inverse))),
        ("IsOrg", Data::Binary(packed_bits(&is_org)?)),
        ("HT", Data::U64(ht)),
        ("HO", Data::U64(ho)),
        ("Q", Data::U64(ic2_columns(&collections, h, [PAD, 4, 0, 0, 0, 0, 0, 0])?)),
        ("QActive", Data::Binary(prefix(collection_count, h)?)),
    ]);
    for (index, row) in results.iter().take(result_count).enumerate() {
        for (name, column) in [("friend_id", 0), ("last_name", 2), ("distance", 8), ("birthday", 4),
            ("creation_date", 5), ("gender", 3), ("browser_used", 7), ("location_ip", 6), ("city_name", 10)] {
            data.insert(format!("{name}_{index}"), Data::Uint(row[column]));
        }
    }
    for (index, row) in collections.iter().enumerate() {
        for (column, name) in ["friend_id", "kind", "value", "year", "place"].iter().enumerate() {
            data.insert(format!("collection_{name}_{index}"), Data::Uint(row[column]));
        }
    }
    Ok(data)
}

pub(crate) fn ic1(n: usize, m: usize, query: Option<u64>, first_name: Option<u64>, rng: &mut StdRng) -> Result<Document, String> {
    if n >= 58 || m >= 62 {
        return Err("ic1 synthetic exponents must satisfy n < 58 and m < 62".into());
    }
    let query = query.unwrap_or(QUERY_ID);
    let first_name = first_name.unwrap_or(FIRST_NAME);
    if query == PAD { return Err("ic1 query ID is reserved for padding".into()); }
    let (people, edges) = (dimension(n)?, dimension(m)?);
    let mut tables = Ic1Tables::default();
    tables.places = vec![[0, 1401, 0], [1, 1402, 0], [2, 1403, 1]];
    tables.organisations = vec![[0, 0, 2401], [1, 1, 2402], [2, 1, 2403]];
    tables.org_locations = vec![[0, 0], [1, 2], [2, 2]];
    tables.persons = zeros::<[u64; 8]>(people)?;
    for (index, person) in tables.persons.iter_mut().enumerate() {
        let id = if index == 0 { query } else { index as u64 + u64::from(index as u64 >= query) };
        *person = [id, if index % 4 != 3 { first_name } else { first_name.wrapping_add(1) },
            rng.gen_range(1..10_000), rng.gen_range(0..2), 720_000 + rng.gen_range(0..3650),
            734_000 + rng.gen_range(0..3650), rng.gen_range(0..=u32::MAX) as u64, rng.gen_range(1..100_000)];
        tables.locations.push([id, (index % 2) as u64]);
        // Include empty and repeated collection values in ordinary synthetic cases.
        for entry in 0..index % 3 { tables.emails.push([id, 10_000 + index as u64 * 10 + entry as u64]); }
        for entry in 0..1 + index % 2 { tables.languages.push([id, 200 + entry as u64]); }
        if index % 2 == 0 { tables.study.push([id, 0, 2000 + (index % 20) as u64]); }
        if index % 3 != 0 { tables.work.push([id, 1, 2010]); }
        if index % 5 == 0 { tables.work.extend([[id, 2, 2012]; 2]); }
    }
    tables.knows = zeros::<[u64; 2]>(edges)?;
    for (index, edge) in tables.knows.iter_mut().enumerate() {
        *edge = if index + 1 < people {
            [tables.persons[index / 2][0], tables.persons[index + 1][0]]
        } else {
            [tables.persons[rng.gen_range(0..people)][0], tables.persons[rng.gen_range(0..people)][0]]
        };
    }
    // Use the re-exported API so both generator entry points stay exercised.
    super::ic1_witness(tables, query, first_name)
}

pub(crate) fn ic1_from_file(directory: &Path, query: u64, first_name: u64) -> Result<Document, String> {
    let person_path = directory.join("person_0_0.csv");
    let mut reader = csv::ReaderBuilder::new().delimiter(b'|').from_path(&person_path)
        .map_err(|error| format!("{}: {error}", person_path.display()))?;
    let mut persons = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 8], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |column| record.get(column).ok_or_else(|| format!("missing column {column}"));
            Ok([cell(0)?.parse::<u64>().map_err(|error| error.to_string())?, zkgraph_string(cell(1)?), zkgraph_string(cell(2)?),
                match cell(3)? { "male" => 1, "female" => 0, value => return Err(format!("invalid gender {value:?}")) },
                zkgraph_date(cell(4)?)?, zkgraph_date(cell(5)?)?,
                u32::from(cell(6)?.parse::<std::net::Ipv4Addr>().map_err(|error| error.to_string())?) as u64,
                zkgraph_string(cell(7)?)])
        };
        persons.push(parse().map_err(|error| format!("{} row {}: {error}", person_path.display(), index + 2))?);
    }
    let org_path = directory.join("organisation_0_0.csv");
    let mut reader = csv::ReaderBuilder::new().delimiter(b'|').from_path(&org_path)
        .map_err(|error| format!("{}: {error}", org_path.display()))?;
    let mut organisations = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 3], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |column| record.get(column).ok_or_else(|| format!("missing column {column}"));
            Ok([cell(0)?.parse::<u64>().map_err(|error| error.to_string())?,
                match cell(1)? { "university" => 0, "company" => 1, value => return Err(format!("invalid organisation type {value:?}")) },
                zkgraph_string(cell(2)?)])
        };
        organisations.push(parse().map_err(|error| format!("{} row {}: {error}", org_path.display(), index + 2))?);
    }
    let place_path = directory.join("place_0_0.csv");
    let mut reader = csv::ReaderBuilder::new().delimiter(b'|').from_path(&place_path)
        .map_err(|error| format!("{}: {error}", place_path.display()))?;
    let mut places = Vec::new();
    for (index, record) in reader.records().enumerate() {
        let parse = || -> Result<[u64; 3], String> {
            let record = record.as_ref().map_err(|error| error.to_string())?;
            let cell = |column| record.get(column).ok_or_else(|| format!("missing column {column}"));
            Ok([cell(0)?.parse::<u64>().map_err(|error| error.to_string())?, zkgraph_string(cell(1)?),
                match cell(3)? { "city" => 0, "country" => 1, "continent" => 2, value => return Err(format!("invalid place type {value:?}")) }])
        };
        places.push(parse().map_err(|error| format!("{} row {}: {error}", place_path.display(), index + 2))?);
    }
    let tables = super::Ic1Tables {
        persons, organisations, places,
        knows: zkgraph_read_table(&directory.join("person_knows_person_0_0.csv"), [false; 2])?,
        emails: zkgraph_read_table(&directory.join("person_email_emailaddress_0_0.csv"), [false, true])?,
        languages: zkgraph_read_table(&directory.join("person_speaks_language_0_0.csv"), [false, true])?,
        locations: zkgraph_read_table(&directory.join("person_isLocatedIn_place_0_0.csv"), [false; 2])?,
        study: zkgraph_read_table(&directory.join("person_studyAt_organisation_0_0.csv"), [false; 3])?,
        work: zkgraph_read_table(&directory.join("person_workAt_organisation_0_0.csv"), [false; 3])?,
        org_locations: zkgraph_read_table(&directory.join("organisation_isLocatedIn_place_0_0.csv"), [false; 2])?,
    };
    ic1_witness(tables, query, first_name)
}
