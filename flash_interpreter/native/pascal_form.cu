// Exact structured-form materialization with ordinary sm_61 integer arithmetic.
#include "pascal_form_device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace pascal_form_device {
namespace {
using pascal_device::F;
using Word = std::uint64_t;
constexpr unsigned THREADS = 256;
constexpr unsigned FACTOR_BITS = 10;
constexpr unsigned FACTOR_SIZE = 1u << FACTOR_BITS;
constexpr unsigned MAX_GROUPS = 7;

void require(bool good, const char* what) {
  if (!good) throw std::runtime_error(std::string("Pascal coefficient form: ") + what);
}
void checked(cudaError_t error, const char* what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("Pascal coefficient form: ") + what + ": " + cudaGetErrorString(error));
}
unsigned blocks(std::size_t work) {
  return static_cast<unsigned>(std::min<std::size_t>((work + THREADS - 1) / THREADS, 65535));
}
struct Allocation {
  void* ptr = nullptr;
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { if (bytes) checked(cudaMalloc(&ptr, bytes), "allocate scratch"); }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
  ~Allocation() { if (ptr) cudaFree(ptr); }
  template<class T> T* as() const { return static_cast<T*>(ptr); }
};
struct Queue {
  cudaStream_t stream = nullptr;
  Queue() { checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream"); }
  ~Queue() { if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); } }
};
struct Meter {
  struct Span { cudaEvent_t begin = nullptr, end = nullptr; unsigned phase = 0; };
  std::vector<Span> spans;
  Timing* timing;
  cudaStream_t stream;
  explicit Meter(Timing* t, cudaStream_t s) : timing(t), stream(s) { if (t) *t = {}; }
  ~Meter() { for (auto& s : spans) { if (s.begin) cudaEventDestroy(s.begin); if (s.end) cudaEventDestroy(s.end); } }
  void begin(unsigned phase) {
    if (!timing) return;
    spans.push_back({});
    auto& s = spans.back(); s.phase = phase;
    checked(cudaEventCreate(&s.begin), "create start timing event");
    checked(cudaEventCreate(&s.end), "create end timing event");
    checked(cudaEventRecord(s.begin, stream), "record start timing event");
  }
  void end() { if (timing) checked(cudaEventRecord(spans.back().end, stream), "record end timing event"); }
  void finish() {
    checked(cudaStreamSynchronize(stream), "complete coefficient form");
    if (!timing) return;
    for (auto& s : spans) {
      float ms = 0;
      checked(cudaEventElapsedTime(&ms, s.begin, s.end), "read timing");
      if (s.phase == 0) timing->upload_ms += ms;
      else if (s.phase == 1) timing->kernel_ms += ms;
      else timing->download_ms += ms;
    }
  }
};
struct Dense {
  const Word* data = nullptr;
  std::size_t rows = 0, length = 0;
  unsigned log_rows = 0, degree = 1;
};
struct Config {
  E scalar;
  Word mask = 0, value = 0;
  unsigned real = 0, dense_count = 0;
  E pairs[126];
  unsigned dense_vars[63];
  Dense dense;
  std::size_t first = 0;
  bool has_dense = false;
};
struct Term { E scale; Word mask, value; Dense table; };

__device__ inline bool equal(const E& a, const E& b) {
  return a.c[0].value == b.c[0].value && a.c[1].value == b.c[1].value && a.c[2].value == b.c[2].value;
}
__device__ inline E times(const E& a, const E& b) {
  if (!(b.c[1].value | b.c[2].value))
    return {{a.c[0] * b.c[0], a.c[1] * b.c[0], a.c[2] * b.c[0]}};
  return a * b;
}
__device__ inline Word insert_choices(Word index, Word mask, Word value) {
  // Insert the fixed bits from low to high; the other bits retain their order.
  while (mask) {
    const Word bit = mask & (~mask + 1);
    const Word low = bit - 1;
    index = (index & low) | ((index & ~low) << 1);
    mask ^= bit;
  }
  return index | value;
}
__device__ inline Word remove_choices(Word index, Word mask) {
  // Remove from high to low so the remaining mask positions do not move.
  while (mask) {
    const unsigned at = 63u - static_cast<unsigned>(__clzll(mask));
    const Word bit = Word{1} << at;
    const Word low = bit - 1;
    index = (index & low) | ((index >> 1) & ~low);
    mask ^= bit;
  }
  return index;
}
__device__ inline std::size_t physical(Word index, unsigned row_bits, unsigned column_bits) {
  return ((index & ((Word{1} << row_bits) - 1)) << column_bits) | (index >> row_bits);
}
__device__ inline E entry(const Dense& dense, Word index) {
  const Word row = index & ((Word{1} << dense.log_rows) - 1);
  if (row >= dense.rows) return E::zero();
  const Word* p = dense.data + (row * dense.length + (index >> dense.log_rows)) * dense.degree;
  if (dense.degree == 1) return E::from({p[0]});
  return {{{p[0]}, {p[1]}, {p[2]}}};
}

// At most seven independent tables of 1,024 factors. This avoids multiplying a
// full tensor's variable list at every output entry, and avoids an O(2^vars)
// temporary expansion. Dense variables with pair (1,1) are cheap here.
__global__ void factors(const Config* config, E* lookup) {
  const Config& c = *config;
  const unsigned group = blockIdx.y;
  const unsigned first = group * FACTOR_BITS;
  const unsigned count = min(FACTOR_BITS, c.real - first);
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (1u << count)) return;
  E v = E::from({1});
  for (unsigned bit = 0; bit < count; ++bit) {
    const E& p = c.pairs[2 * (first + bit) + ((index >> bit) & 1)];
    if (!(p.c[1].value | p.c[2].value) && p.c[0].value == 1) continue;
    v = times(v, p);
  }
  lookup[group * FACTOR_SIZE + index] = v;
}
__global__ void scatter_tensor(E* out, unsigned row_bits, unsigned column_bits,
                                const Config* config, const E* lookup) {
  const Config& c = *config;
  const Word n = Word{1} << c.real;
  const Word stride = static_cast<Word>(blockDim.x) * gridDim.x;
  for (Word at = static_cast<Word>(blockIdx.x) * blockDim.x + threadIdx.x; at < n; at += stride) {
    E v = c.scalar;
    for (unsigned first = 0, group = 0; first < c.real; first += FACTOR_BITS, ++group)
      v = times(v, lookup[group * FACTOR_SIZE + ((at >> first) & (FACTOR_SIZE - 1))]);
    const Word index = insert_choices(at, c.mask, c.value);
    if (c.has_dense) {
      Word dense_index = 0;
      for (unsigned b = 0; b < c.dense_count; ++b)
        dense_index |= ((index >> c.dense_vars[b]) & 1) << b;
      v = times(v, entry(c.dense, c.first + dense_index));
    }
    const auto pos = physical(index, row_bits, column_bits);
    out[pos] += v;
  }
}
__global__ void scatter_entries(E* out, unsigned row_bits, unsigned column_bits,
                                 const Entry* entries, std::size_t count) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    if (i && entries[i - 1].index == entries[i].index) continue;
    E v = entries[i].coefficient;
    for (std::size_t j = i + 1; j < count && entries[j].index == entries[i].index; ++j) v += entries[j].coefficient;
    out[physical(entries[i].index, row_bits, column_bits)] += v;
  }
}
__global__ void scatter_term(E* out, unsigned row_bits, unsigned column_bits,
                              Term term, Word count) {
  const Word stride = static_cast<Word>(blockDim.x) * gridDim.x;
  for (Word i = static_cast<Word>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    const Word index = insert_choices(i, term.mask, term.value);
    out[physical(index, row_bits, column_bits)] += times(term.scale, entry(term.table, i));
  }
}
__global__ void compare(const E* actual, Term expected, Word count, unsigned row_bits, unsigned column_bits, unsigned* mismatch) {
  const Word stride = static_cast<Word>(blockDim.x) * gridDim.x;
  for (Word i = static_cast<Word>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    E wanted = E::zero();
    if ((i & expected.mask) == expected.value)
      wanted = times(expected.scale, entry(expected.table, remove_choices(i, expected.mask)));
    if (!equal(actual[physical(i, row_bits, column_bits)], wanted)) atomicExch(mismatch, 1u);
  }
}

using DenseKey = std::tuple<const Word*, std::size_t, std::size_t, unsigned, unsigned>;
struct Uploaded {
  std::map<DenseKey, Dense> map;
  std::vector<Allocation> allocations;
  std::vector<std::pair<const Word*, Dense>> pending;
  cudaStream_t stream;
  explicit Uploaded(cudaStream_t s) : stream(s) {}
  Dense get(const DenseView& view) {
    require(view.degree == 1 || view.degree == 3, "dense table must be over F or E");
    require(view.log_rows < 63 && view.rows <= (Word{1} << view.log_rows), "invalid dense table row count");
    require(view.length && (!view.rows || view.data), "invalid dense table storage");
    const auto maximum = std::numeric_limits<std::size_t>::max();
    require(view.rows <= maximum / view.length / view.degree / sizeof(Word), "dense table size overflows");
    require(view.length <= maximum >> view.log_rows, "dense logical length overflows");
    const DenseKey key{view.data, view.rows, view.length, view.log_rows, view.degree};
    auto known = map.find(key);
    if (known != map.end()) return known->second;
    const auto bytes = view.rows * view.length * view.degree * sizeof(Word);
    allocations.emplace_back(bytes);
    const Word* data = allocations.back().as<Word>();
    Dense dense{data, view.rows, view.length, view.log_rows, view.degree};
    if (bytes) pending.emplace_back(view.data, dense);
    map.emplace(key, dense);
    return dense;
  }
  void upload() {
    for (const auto& pair : pending) {
      const auto& dense = pair.second;
      checked(cudaMemcpyAsync(const_cast<Word*>(dense.data), pair.first,
                              dense.rows * dense.length * dense.degree * sizeof(Word),
                              cudaMemcpyHostToDevice, stream), "upload dense table");
    }
  }
};
void dimensions(unsigned vars, unsigned row_bits) {
  require(vars < std::numeric_limits<std::size_t>::digits - 5 && row_bits <= vars, "invalid form dimensions");
}
void choices(Word mask, Word value, unsigned vars) {
  require((mask >> vars) == 0, "choice mask extends beyond form");
  (void)value;
}
Term term_config(const EngineTerm& t, unsigned vars, Uploaded& uploaded) {
  choices(t.choice_mask, t.choice_value, vars);
  const unsigned real = vars - static_cast<unsigned>(__builtin_popcountll(t.choice_mask));
  Dense dense = uploaded.get(t.table);
  require((Word{1} << real) == (t.table.length << t.table.log_rows), "engine term has the wrong logical length");
  return {t.scale, t.choice_mask, t.choice_value, dense};
}

Term expected_config(const EngineTerm& t, unsigned vars, Uploaded& uploaded) {
  // A hint may point to a longer table; under_choices_at reads only the needed
  // prefix. Bits outside the form's variables are always zero.
  const Word mask = t.choice_mask & ((Word{1} << vars) - 1);
  if (t.choice_value & ~mask) return {t.scale, mask, t.choice_value, {}};
  const unsigned real = vars - static_cast<unsigned>(__builtin_popcountll(mask));
  Dense dense = uploaded.get(t.table);
  require((Word{1} << real) <= (t.table.length << t.table.log_rows), "hint table is too short");
  return {t.scale, mask, t.choice_value, dense};
}

// Enqueue all uploads first, then all arithmetic on one stream. Keeping uploaded
// table storage alive through synchronization also permits sharing slices.
void materialize(E* output, unsigned vars, unsigned row_bits,
                 const std::vector<Tensor>& tensors, const std::vector<Entry>& entries,
                 const std::vector<EngineTerm>& terms, Queue& queue, Meter& meter,
                 const EngineTerm* expected, bool* matches) {
  Uploaded uploaded(queue.stream);
  std::vector<Config> configs;
  std::vector<Term> device_terms;
  configs.reserve(tensors.size()); device_terms.reserve(terms.size());
  for (const auto& tensor : tensors) {
    choices(tensor.choice_mask, tensor.choice_value, vars);
    const unsigned real = vars - static_cast<unsigned>(__builtin_popcountll(tensor.choice_mask));
    require(tensor.pairs.size() == 2 * real, "tensor has the wrong pair count");
    Config c{};
    c.scalar = tensor.scalar; c.mask = tensor.choice_mask; c.value = tensor.choice_value; c.real = real;
    std::copy(tensor.pairs.begin(), tensor.pairs.end(), c.pairs);
    c.has_dense = tensor.has_dense;
    require(tensor.dense_vars.empty() || tensor.has_dense, "dense variables have no factor");
    if (tensor.has_dense) {
      c.dense = uploaded.get(tensor.dense); c.first = tensor.first;
      require(tensor.dense_vars.size() <= vars, "too many dense variables");
      c.dense_count = static_cast<unsigned>(tensor.dense_vars.size());
      Word dense_mask = 0;
      for (unsigned i = 0; i < c.dense_count; ++i) {
        const unsigned bit = tensor.dense_vars[i];
        require(bit < vars && !((tensor.choice_mask >> bit) & 1), "dense variable is not a real variable");
        require(!((dense_mask >> bit) & 1), "duplicate dense variable");
        dense_mask |= Word{1} << bit; c.dense_vars[i] = bit;
        const unsigned pair = bit - static_cast<unsigned>(__builtin_popcountll(tensor.choice_mask & ((Word{1} << bit) - 1)));
        for (unsigned side = 0; side < 2; ++side) {
          const E& p = tensor.pairs[2 * pair + side];
          require(p.c[0].value == 1 && p.c[1].value == 0 && p.c[2].value == 0, "dense variable pair is not (1,1)");
        }
      }
      const Word length = tensor.dense.length << tensor.dense.log_rows;
      require(tensor.first <= length && (Word{1} << c.dense_count) <= length - tensor.first, "dense slice extends beyond table");
    }
    configs.push_back(c);
  }
  for (const auto& t : terms) device_terms.push_back(term_config(t, vars, uploaded));
  Term wanted{};
  if (expected) wanted = expected_config(*expected, vars, uploaded);
  std::vector<Entry> sorted = entries;
  for (const auto& e : sorted) require((e.index >> vars) == 0, "sparse entry extends beyond form");
  std::sort(sorted.begin(), sorted.end(), [](const Entry& a, const Entry& b) { return a.index < b.index; });
  Allocation config_memory(configs.size() * sizeof(Config));
  Allocation sparse_memory(sorted.size() * sizeof(Entry));
  Allocation lookup_memory(configs.empty() ? 0 : MAX_GROUPS * FACTOR_SIZE * sizeof(E));
  Allocation mismatch(expected ? sizeof(unsigned) : 0);
  meter.begin(0);
  uploaded.upload();
  if (!configs.empty()) checked(cudaMemcpyAsync(config_memory.ptr, configs.data(), configs.size() * sizeof(Config), cudaMemcpyHostToDevice, queue.stream), "upload tensor metadata");
  if (!sorted.empty()) checked(cudaMemcpyAsync(sparse_memory.ptr, sorted.data(), sorted.size() * sizeof(Entry), cudaMemcpyHostToDevice, queue.stream), "upload sparse entries");
  meter.end();
  meter.begin(1);
  if (expected) checked(cudaMemsetAsync(mismatch.ptr, 0, sizeof(unsigned), queue.stream), "clear comparison status");
  for (std::size_t i = 0; i < configs.size(); ++i) {
    const auto real = configs[i].real;
    if (configs[i].value & ~configs[i].mask) continue;
    if (real) {
      const unsigned groups = (real + FACTOR_BITS - 1) / FACTOR_BITS;
      factors<<<dim3(FACTOR_SIZE / THREADS, groups), THREADS, 0, queue.stream>>>(config_memory.as<Config>() + i, lookup_memory.as<E>());
      checked(cudaGetLastError(), "launch tensor factor tables");
    }
    scatter_tensor<<<blocks(Word{1} << real), THREADS, 0, queue.stream>>>(output, row_bits, vars - row_bits, config_memory.as<Config>() + i, lookup_memory.as<E>());
    checked(cudaGetLastError(), "launch tensor scatter");
  }
  if (!sorted.empty()) {
    scatter_entries<<<blocks(sorted.size()), THREADS, 0, queue.stream>>>(output, row_bits, vars - row_bits, sparse_memory.as<Entry>(), sorted.size());
    checked(cudaGetLastError(), "launch sparse scatter");
  }
  for (std::size_t i = 0; i < terms.size(); ++i) {
    if (terms[i].choice_value & ~terms[i].choice_mask) continue;
    const Word count = Word{1} << (vars - static_cast<unsigned>(__builtin_popcountll(terms[i].choice_mask)));
    scatter_term<<<blocks(count), THREADS, 0, queue.stream>>>(output, row_bits, vars - row_bits, device_terms[i], count);
    checked(cudaGetLastError(), "launch engine term scatter");
  }
  if (expected) {
    compare<<<blocks(Word{1} << vars), THREADS, 0, queue.stream>>>(output, wanted, Word{1} << vars, row_bits, vars - row_bits, mismatch.as<unsigned>());
    checked(cudaGetLastError(), "launch exact hint comparison");
  }
  meter.end();
  unsigned different = 0;
  if (expected) {
    meter.begin(2);
    checked(cudaMemcpyAsync(&different, mismatch.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, queue.stream), "download hint comparison");
    meter.end();
  }
  meter.finish();
  if (matches) *matches = different == 0;
}
}  // namespace

void add_to(E* output, unsigned vars, unsigned row_bits,
            const std::vector<Tensor>& tensors, const std::vector<Entry>& entries,
            const std::vector<EngineTerm>& terms, Timing* timing) {
  dimensions(vars, row_bits);
  require(output != nullptr, "null output");
  Queue queue;
  Meter meter(timing, queue.stream);
  materialize(output, vars, row_bits, tensors, entries, terms, queue, meter, nullptr, nullptr);
}
void clear(E* output, unsigned vars) {
  dimensions(vars, 0);
  require(output != nullptr, "null output");
  checked(cudaMemset(output, 0, (std::size_t{1} << vars) * sizeof(E)), "clear form coefficients");
  checked(cudaDeviceSynchronize(), "complete clearing coefficients");
}
bool check_output(const E* output, unsigned vars, unsigned row_bits,
                  const EngineTerm& expected, Timing* timing) {
  dimensions(vars, row_bits);
  require(output != nullptr, "null output");
  Queue queue;
  Meter meter(timing, queue.stream);
  Uploaded uploaded(queue.stream);
  const Term wanted = expected_config(expected, vars, uploaded);
  Allocation mismatch(sizeof(unsigned));
  meter.begin(0);
  uploaded.upload();
  meter.end();
  meter.begin(1);
  checked(cudaMemsetAsync(mismatch.ptr, 0, sizeof(unsigned), queue.stream), "clear comparison status");
  compare<<<blocks(Word{1} << vars), THREADS, 0, queue.stream>>>(output, wanted, Word{1} << vars, row_bits, vars - row_bits, mismatch.as<unsigned>());
  checked(cudaGetLastError(), "launch exact hint comparison");
  meter.end();
  unsigned different = 0;
  meter.begin(2);
  checked(cudaMemcpyAsync(&different, mismatch.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost, queue.stream), "download hint comparison");
  meter.end();
  meter.finish();
  return different == 0;
}

bool check(unsigned vars, const std::vector<Tensor>& tensors,
           const std::vector<Entry>& entries, const std::vector<EngineTerm>& terms,
           const EngineTerm& expected, Timing* timing) {
  dimensions(vars, 0);
  Queue queue;
  Meter meter(timing, queue.stream);
  Allocation coefficients((std::size_t{1} << vars) * sizeof(E));
  checked(cudaMemsetAsync(coefficients.ptr, 0, (std::size_t{1} << vars) * sizeof(E), queue.stream), "clear hint coefficients");
  bool matches = false;
  materialize(coefficients.as<E>(), vars, 0, tensors, entries, terms, queue, meter, &expected, &matches);
  return matches;
}
}  // namespace pascal_form_device
