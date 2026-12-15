//! Exact-input benchmark caches. Entries include prover blinding state and must
//! stay private. A cache hit saves prover computation, never verifier checks.
//!
//! Callers bind the PCS version, transparent setup/layout, witness encoding and
//! contents in commitment keys. Opening keys additionally bind the complete
//! commitment, evaluation point, and proof mode. `saved_compute_s` is historical
//! computation from the entry's creation, not fresh proof time.
use blake2::{Blake2s256, Digest};
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}};
use std::time::Instant;

const MAGIC: &[u8; 16] = b"ZKGRAPHS-CACHE\0\0";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 104;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum CacheMode {
    #[default]
    Off,
    Commitments,
    All,
}

impl FromStr for CacheMode {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "commitments" => Ok(Self::Commitments),
            "all" => Ok(Self::All),
            _ => Err("cache mode must be off, commitments, or all".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind { Commitment, Opening }

impl Kind {
    fn tag(self) -> u8 { match self { Self::Commitment => 1, Self::Opening => 2 } }
    fn directory(self) -> &'static str {
        match self { Self::Commitment => "commitments", Self::Opening => "openings" }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct CacheStats {
    pub(crate) commitment_hits: u64,
    pub(crate) commitment_misses: u64,
    pub(crate) opening_hits: u64,
    pub(crate) opening_misses: u64,
    pub(crate) read_s: f64,
    pub(crate) write_s: f64,
    pub(crate) hash_s: f64,
    pub(crate) saved_compute_s: f64,
    pub(crate) corruptions: u64,
}

struct Inner {
    directory: Option<PathBuf>,
    mode: CacheMode,
    stats: Mutex<CacheStats>,
}

#[derive(Clone)]
pub(crate) struct Cache(Arc<Inner>);

impl Cache {
    pub(crate) fn new(directory: Option<PathBuf>, mode: CacheMode) -> Result<Self, String> {
        if mode != CacheMode::Off {
            let directory = directory.as_ref().ok_or("--cache-mode requires --cache-dir")?;
            private_directory(directory)?;
            private_directory(&directory.join(Kind::Commitment.directory()))?;
            if mode == CacheMode::All {
                private_directory(&directory.join(Kind::Opening.directory()))?;
            }
        }
        Ok(Self(Arc::new(Inner { directory, mode, stats: Mutex::new(CacheStats::default()) })))
    }

    pub(crate) fn enabled(&self, kind: Kind) -> bool {
        match self.0.mode {
            CacheMode::Off => false,
            CacheMode::Commitments => kind == Kind::Commitment,
            CacheMode::All => true,
        }
    }

    /// Stream canonical encodings directly into the digest. Chunk boundaries
    /// have no effect; frame variable-length fields with their lengths.
    pub(crate) fn key(&self, domain: &[u8]) -> KeyBuilder {
        let mut digest = Blake2s256::new();
        digest.update(b"zk-graphs-pcs-cache-key");
        digest.update(VERSION.to_le_bytes());
        digest.update((domain.len() as u64).to_le_bytes());
        digest.update(domain);
        KeyBuilder { digest, started: Instant::now(), stats: self.0.clone() }
    }

    pub(crate) fn summary(&self) -> CacheStats { self.0.stats.lock().unwrap().clone() }

    pub(crate) fn get(&self, kind: Kind, key: &[u8; 32]) -> Result<Option<Vec<u8>>, String> {
        if !self.enabled(kind) { return Ok(None); }
        let started = Instant::now();
        let result = self.read_entry(kind, key);
        let mut stats = self.0.stats.lock().unwrap();
        stats.read_s += started.elapsed().as_secs_f64();
        match result {
            Ok(ReadResult::Hit(payload, saved)) => {
                match kind {
                    Kind::Commitment => stats.commitment_hits += 1,
                    Kind::Opening => stats.opening_hits += 1,
                }
                stats.saved_compute_s += saved;
                Ok(Some(payload))
            }
            Ok(miss) => {
                if matches!(miss, ReadResult::Corrupt) { stats.corruptions += 1; }
                match kind {
                    Kind::Commitment => stats.commitment_misses += 1,
                    Kind::Opening => stats.opening_misses += 1,
                }
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn put(&self, kind: Kind, key: &[u8; 32], payload: &[u8], compute_s: f64)
        -> Result<(), String>
    {
        if !self.enabled(kind) { return Ok(()); }
        if !compute_s.is_finite() || compute_s < 0.0 {
            return Err("cached computation time must be finite and nonnegative".into());
        }
        let started = Instant::now();
        let target = self.path(kind, key);
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary = target.with_extension(format!("tmp-{}-{sequence}", std::process::id()));
        let result = (|| -> io::Result<()> {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)] {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options.open(&temporary)?;
            let length = payload.len() as u64;
            let digest = payload_digest(kind, key, compute_s, length, payload);
            file.write_all(MAGIC)?;
            file.write_all(&VERSION.to_le_bytes())?;
            file.write_all(&[kind.tag(), 0, 0, 0])?;
            file.write_all(key)?;
            file.write_all(&digest)?;
            file.write_all(&compute_s.to_le_bytes())?;
            file.write_all(&length.to_le_bytes())?;
            file.write_all(payload)?;
            file.sync_all()?;
            drop(file);
            // Concurrent writers may produce different valid random blinds for
            // the same witness. Atomic replacement keeps either complete entry.
            fs::rename(&temporary, &target)
        })();
        self.0.stats.lock().unwrap().write_s += started.elapsed().as_secs_f64();
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary);
            return Err(format!("write PCS cache {}: {error}", target.display()));
        }
        Ok(())
    }

    fn path(&self, kind: Kind, key: &[u8; 32]) -> PathBuf {
        let hexadecimal = key.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        self.0.directory.as_ref().expect("enabled cache directory")
            .join(kind.directory()).join(format!("{hexadecimal}.cache"))
    }

    fn read_entry(&self, kind: Kind, key: &[u8; 32]) -> Result<ReadResult, String> {
        let path = self.path(kind, key);
        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(ReadResult::Missing),
            Err(error) => return Err(format!("read PCS cache {}: {error}", path.display())),
        };
        let metadata = file.metadata().map_err(|error| error.to_string())?;
        if !metadata.is_file() || metadata.len() < HEADER_LEN as u64 { return Ok(ReadResult::Corrupt); }
        let mut header = [0u8; HEADER_LEN];
        if let Err(error) = file.read_exact(&mut header) {
            return if error.kind() == io::ErrorKind::UnexpectedEof { Ok(ReadResult::Corrupt) }
                else { Err(format!("read PCS cache {}: {error}", path.display())) };
        }
        if &header[..16] != MAGIC || header[16..20] != VERSION.to_le_bytes()
            || header[20..24] != [kind.tag(), 0, 0, 0] || &header[24..56] != key
        { return Ok(ReadResult::Corrupt); }
        let saved = f64::from_le_bytes(header[88..96].try_into().unwrap());
        let length = u64::from_le_bytes(header[96..104].try_into().unwrap());
        if !saved.is_finite() || saved < 0.0
            || length.checked_add(HEADER_LEN as u64) != Some(metadata.len())
        { return Ok(ReadResult::Corrupt); }
        let Ok(length_usize) = usize::try_from(length) else { return Ok(ReadResult::Corrupt); };
        let mut payload = Vec::new();
        payload.try_reserve_exact(length_usize)
            .map_err(|error| format!("allocate PCS cache payload: {error}"))?;
        file.read_to_end(&mut payload).map_err(|error| format!("read PCS cache {}: {error}", path.display()))?;
        if payload.len() != length_usize
            || header[56..88] != payload_digest(kind, key, saved, length, &payload)
        { return Ok(ReadResult::Corrupt); }
        Ok(ReadResult::Hit(payload, saved))
    }
}

enum ReadResult { Missing, Corrupt, Hit(Vec<u8>, f64) }

fn payload_digest(kind: Kind, key: &[u8; 32], compute_s: f64, length: u64, payload: &[u8]) -> [u8; 32] {
    let mut digest = Blake2s256::new();
    digest.update(MAGIC);
    digest.update(VERSION.to_le_bytes());
    digest.update([kind.tag()]);
    digest.update(key);
    digest.update(compute_s.to_le_bytes());
    digest.update(length.to_le_bytes());
    digest.update(payload);
    digest.finalize().into()
}

fn private_directory(path: &Path) -> Result<(), String> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)] {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(|error| format!("create PCS cache {}: {error}", path.display()))?;
    #[cfg(unix)] {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .map_err(|error| format!("protect PCS cache {}: {error}", path.display()))?;
    }
    Ok(())
}

pub(crate) struct KeyBuilder {
    digest: Blake2s256,
    started: Instant,
    stats: Arc<Inner>,
}

impl KeyBuilder {
    pub(crate) fn update(&mut self, bytes: &[u8]) { self.digest.update(bytes); }
    pub(crate) fn finish(self) -> [u8; 32] {
        let key = self.digest.finalize().into();
        self.stats.stats.lock().unwrap().hash_s += self.started.elapsed().as_secs_f64();
        key
    }
}

impl Write for KeyBuilder {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCache { cache: Cache, path: PathBuf }
    impl TestCache {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("zk-graphs-cache-test-{}-{}",
                std::process::id(), TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)));
            let cache = Cache::new(Some(path.clone()), CacheMode::All).unwrap();
            Self { cache, path }
        }
    }
    impl Drop for TestCache { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.path); } }

    #[test]
    fn streaming_keys_domains_and_cache_modes() {
        let test = TestCache::new();
        let mut first = test.cache.key(b"hyrax-v1");
        first.update(b"abc"); first.update(b"def");
        let mut second = test.cache.key(b"hyrax-v1");
        second.write_all(b"abcdef").unwrap();
        assert_eq!(first.finish(), second.finish());
        assert_ne!(test.cache.key(b"hyrax-v1").finish(), test.cache.key(b"dory-v1").finish());
        assert!(test.cache.summary().hash_s > 0.0);
        let off = Cache::new(None, CacheMode::Off).unwrap();
        assert!(!off.enabled(Kind::Commitment));
        assert!(off.get(Kind::Opening, &[0; 32]).unwrap().is_none());
        assert!(Cache::new(None, CacheMode::All).is_err());
        let commitments = Cache::new(Some(test.path.clone()), CacheMode::Commitments).unwrap();
        assert!(commitments.enabled(Kind::Commitment));
        assert!(!commitments.enabled(Kind::Opening));
    }

    #[test]
    fn entries_match_kind_key_and_report_historical_compute() {
        let test = TestCache::new();
        let key = [7; 32];
        assert!(test.cache.get(Kind::Commitment, &key).unwrap().is_none());
        test.cache.put(Kind::Commitment, &key, b"private commitment state", 3.25).unwrap();
        assert_eq!(test.cache.get(Kind::Commitment, &key).unwrap().unwrap(), b"private commitment state");
        assert!(test.cache.get(Kind::Opening, &key).unwrap().is_none());
        assert!(test.cache.get(Kind::Commitment, &[8; 32]).unwrap().is_none());
        let stats = test.cache.summary();
        assert_eq!((stats.commitment_hits, stats.commitment_misses, stats.opening_misses), (1, 2, 1));
        assert_eq!(stats.saved_compute_s, 3.25);
        assert_eq!(stats.corruptions, 0);
        #[cfg(unix)] {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&test.path).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(fs::metadata(test.cache.path(Kind::Commitment, &key)).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn corrupted_headers_truncation_and_payloads_are_misses() {
        let test = TestCache::new();
        let key = [9; 32];
        for offset in [0, 16, 20, 24, 56, 88, 96, HEADER_LEN] {
            test.cache.put(Kind::Opening, &key, b"opening", 1.0).unwrap();
            let path = test.cache.path(Kind::Opening, &key);
            let mut bytes = fs::read(&path).unwrap();
            bytes[offset] ^= 0x40;
            fs::write(&path, bytes).unwrap();
            assert!(test.cache.get(Kind::Opening, &key).unwrap().is_none(), "offset {offset}");
        }
        test.cache.put(Kind::Opening, &key, b"opening", 1.0).unwrap();
        let path = test.cache.path(Kind::Opening, &key);
        let bytes = fs::read(&path).unwrap();
        for length in [0, 16, HEADER_LEN - 1, HEADER_LEN, bytes.len() - 1] {
            fs::write(&path, &bytes[..length]).unwrap();
            assert!(test.cache.get(Kind::Opening, &key).unwrap().is_none());
        }
        assert_eq!(test.cache.summary().corruptions, 13);
        assert!(test.cache.put(Kind::Opening, &key, b"", f64::NAN).is_err());
    }

    #[test]
    fn concurrent_writes_publish_only_complete_entries_and_share_counters() {
        let test = TestCache::new();
        let key = [11; 32];
        let workers = (0..8).map(|worker| {
            let cache = test.cache.clone();
            std::thread::spawn(move || {
                let payload = vec![worker; 8192];
                for _ in 0..4 {
                    cache.put(Kind::Commitment, &key, &payload, 0.5).unwrap();
                    let loaded = cache.get(Kind::Commitment, &key).unwrap().unwrap();
                    assert_eq!(loaded.len(), 8192);
                    assert!(loaded.iter().all(|byte| *byte == loaded[0]));
                }
            })
        }).collect::<Vec<_>>();
        for worker in workers { worker.join().unwrap(); }
        let stats = test.cache.summary();
        assert_eq!(stats.commitment_hits, 32);
        assert_eq!(stats.corruptions, 0);
        assert_eq!(stats.saved_compute_s, 16.0);
    }
}
