"""Stream the first oracle's salts through a reusable GPU buffer.

Apply only to disposable build copies. Keep the same draw, ChaCha20 block
indices, salt comparisons, transform, leaf hashes and global leaf positions.
Each rewrite checks its source context against the pinned FlashProve version.
"""
from pathlib import Path
import sys

src = Path("FlashProve/prover/engine")
out = Path(sys.argv[1])


def replace(old, new, count=1):
    global text
    if text.count(old) != count:
        raise ValueError(f"Unexpected source revision in {name} at {old}")
    text = text.replace(old, new)


# Preserve the ledger's single salt draw. again_words_card already generates
# any subrange. Extend the existing held check to compare an aligned subrange
# against the corresponding original ChaCha20 blocks. The layout in memory
# starts at zero, so the offset affects only the generator's counter.
name = "stream_coins.cuh"
text = (src / name).read_text()
replace("size_t n, unsigned long long *held) {",
        "size_t n, unsigned long long *held, u64 first_call) {")
replace("""  if (call * COIN_LANES < n) {
    u32 o[16];
    chacha20_block(o, key.w, (u32)call, stream, 0, (u32)(call >> 32));""",
        """  if (call * COIN_LANES < n) {
    u32 o[16];
    const u64 original_call = first_call + call;
    chacha20_block(o, key.w, (u32)original_call, stream, 0, (u32)(original_call >> 32));""")
replace("  // Compares a whole draw,",
        """  void reserve_salt_words(size_t words) {
    laid_ += words;
    open(false, words * 8);
  }
  // Compares a whole draw,""")
replace("""  void held_card(u32 s, bool elements, const u64 *laid, size_t n, cudaStream_t stream) {
    drawn(s, elements, 0, elements ? n : 8 * n);
    BLK_REQUIRE(ledger()[s - COIN_FIRST_STREAM].count == (elements ? n : 8 * n),""",
        """  void held_card(u32 s, bool elements, const u64 *laid, size_t n, cudaStream_t stream,
                 u64 first = 0, u64 whole = 0) {
    BLK_REQUIRE(!whole || (!elements && first % COIN_LANES == 0), "expected aligned salt words");
    drawn(s, elements, first * 8, elements ? n : 8 * n);
    BLK_REQUIRE(ledger()[s - COIN_FIRST_STREAM].count == (elements ? n : 8 * (whole ? whole : n)),""")
replace("(key(), s, laid, n, held_.get());",
        "(key(), s, laid, n, held_.get(), first / COIN_LANES);", 2)
(out / name).write_text(text)

# Pass the draw to the host-side encoder launcher, never the GPU kernel.
name = "encode.cuh"
text = (src / name).read_text()
replace('#include "engine/device.cuh"',
        '#include "engine/device.cuh"\n#include "engine/stream_coins.cuh"')
replace("LeafChain chain, cudaStream_t stream = 0);",
        "LeafChain chain, cudaStream_t stream = 0, CardStreamCoins *salt_source = nullptr, u32 draw = 0);")
(out / name).write_text(text)

# encoder.py has already reduced the row workspace to three long codewords.
# k_last_pass processes 256 leaves per CUDA block. A tile's global index
# drives all transform factors, tags, mask positions and output addresses.
# Only its input salts use the tile's relative index in the current launch.
name = "encode_kernels.cuh"
text = (out / name).read_text()
replace("u32 slab, LeafChainT<Fn> chain) {",
        "u32 slab, LeafChainT<Fn> chain, u32 first_tile) {")
replace("""  last_pass_symbols<SKIP>(symbols, factors, work, sources, table, log_n, real, live, blockIdx.x);
  const u64 n = (u64)1 << log_n, x = ((u64)blockIdx.x << 8) + threadIdx.x;
  if (x >= n) return;
  const u32 words = chain.words()""",
        """  const u32 tile = first_tile + blockIdx.x;
  last_pass_symbols<SKIP>(symbols, factors, work, sources, table, log_n, real, live, tile);
  const u64 n = (u64)1 << log_n, x = ((u64)tile << 8) + threadIdx.x;
  const u64 local_x = ((u64)blockIdx.x << 8) + threadIdx.x;
  if (x >= n) return;
  const u32 words = chain.words()""")
replace("chain.salt + x * chain.salt_words", "chain.salt + local_x * chain.salt_words")
replace("LeafChain chain, cudaStream_t stream) {",
        "LeafChain chain, cudaStream_t stream, CardStreamCoins *salt_source, u32 draw) {")
replace("  chain.cv = cv_.get();",
        """  chain.cv = cv_.get();
  const unsigned tiles = tiles_of(log_n);
  const unsigned batches = salt_source ? 16 : 1;
  const unsigned batch_tiles = tiles / batches;
  const size_t batch_words = size_t(batch_tiles) * 256 * chain.salt_words;
  Card<u64> salts;
  if (salt_source) {
    BLK_REQUIRE(slabs == 1 && tiles >= batches && tiles % batches == 0,
                "expected a single-slab oracle with 16 equal batches of tiles");
    salts.resize(batch_words);
    chain.salt = salts.get();
  }""")
replace("""      k_last_pass<HashFn, decltype(skip)::value><<<tiles_of(log_n), ENCODE_THREADS, 0, stream>>>(
          work_.get(), passed ? nullptr : sources, table, (int)log_n, real, live, (u32)k, chain);""",
        """      for (unsigned batch = 0; batch < batches; ++batch) {
        const size_t first = batch * batch_words;
        if (salt_source) salt_source->again_words_card(draw, first, salts.get(), batch_words, stream);
        k_last_pass<HashFn, decltype(skip)::value><<<batch_tiles, ENCODE_THREADS, 0, stream>>>(
            work_.get(), passed ? nullptr : sources, table, (int)log_n, real, live, (u32)k, chain, batch * batch_tiles);
        ENGINE_CK(cudaGetLastError());
        if (salt_source)
          salt_source->held_card(draw, false, salts.get(), batch_words, stream, first,
                                 size_t(chain.salt_words) << log_n);
      }""")
(out / name).write_text(text)

# Apply only to the first matching main oracle, whose salts are regenerated
# for openings anyway. The normal path remains available for bytewise tests.
name = "engine_gpu.cuh"
text = (src / name).read_text()
replace("  void keep(const TreeKeep &k) { mine(), keep_ = k; }",
        """  void keep(const TreeKeep &k) { mine(), keep_ = k; }
  void stream_salts_for(unsigned log_n) { stream_salt_log_n_ = log_n; }
  size_t streamed_words() const { return streamed_words_; }""")
replace("  TreeKeep keep_;",
        """  TreeKeep keep_;
  unsigned stream_salt_log_n_ = 0;
  size_t streamed_words_ = 0;""")
replace("    draw_bytes(c->salt, ((size_t)1 << shape.log_n) * salt_words, coins, card); // a salt for each leaf",
        """    const bool tiled = streams && stream_salt_log_n_ && !streamed_words_ &&
                       shape.has_main() && shape.log_n == stream_salt_log_n_;
    if (tiled) {
      streamed_words_ = salt_words << shape.log_n;
      streams->reserve_salt_words(streamed_words_);
    } else {
      draw_bytes(c->salt, salt_words << shape.log_n, coins, card);
    }""")
replace("root = c->root = make(*c, true);",
        "root = c->root = make(*c, true, tiled ? streams : nullptr);")
replace("""      BLK_REQUIRE(c->salt.size() == salts, "commit: the salts have another number of words than the shape says");
      look->held_card(salt_stream, false, c->salt.get(), salts, stream_);""",
        """      if (!tiled) {
        BLK_REQUIRE(c->salt.size() == salts, "commit: the salts have another number of words than the shape says");
        look->held_card(salt_stream, false, c->salt.get(), salts, stream_);
      } // With streaming the same comparison ran immediately after each batch of leaf hashes.""")
replace("Digest make(Committed &c, bool salts_stay = false) {",
        "Digest make(Committed &c, bool salts_stay = false, CardStreamCoins *salt_source = nullptr) {")
replace("encoder_.leaves(rows, shape.log_n, tables_of_codes_, chain, stream_);",
        "encoder_.leaves(rows, shape.log_n, tables_of_codes_, chain, stream_, salt_source, c.salt_stream);")
(out / name).write_text(text)
