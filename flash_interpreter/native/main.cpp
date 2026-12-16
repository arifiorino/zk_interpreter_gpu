#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>

#include "accelerator.h"
#ifdef FLASH_PASCAL
#include "pascal.h"
#include "pascal_commit.h"
#include "pascal_coins.h"
#include "pascal_fold.h"
#include "phase_timing.h"
#endif
#include "product.h"
#if defined(FLASH_CPU_REFERENCE) || defined(FLASH_PASCAL)
#include "engine/engine_cpu.h"
namespace runner {
auto new_engine() { return std::make_unique<blk::EngineCpu>(); }
#ifdef FLASH_PASCAL
using flash_pascal::new_coins;
void initialize() {
  blk::coins_own_test();
  flash_pascal::initialize();
  flash_pascal::check_coins_startup();
}
using flash_pascal::sync;
using flash_pascal::check_capacity;
#else
auto new_coins(const blk::Digest &digest) { return blk::run_coins_without_a_seed(digest); }
void initialize() { blk::coins_own_test(); }
void sync() {}
void check_capacity(unsigned) {}
#endif
}
#ifdef FLASH_PASCAL
constexpr const char *BACKEND = "cuda_pascal_sumcheck";
#else
constexpr const char *BACKEND = "cpu_reference";
#endif
#else
constexpr const char *BACKEND = "cuda";
namespace runner = flash_gpu;
#endif

const char *commitment_backend() {
#ifdef FLASH_PASCAL
  return flash_pascal::gpu_commitments_enabled() ? "cuda_pascal" : "cpu_reference";
#elif defined(FLASH_CPU_REFERENCE)
  return "cpu_reference";
#else
  return "cuda";
#endif
}

const char *fold_backend() {
#ifdef FLASH_PASCAL
  return flash_pascal::gpu_folds_enabled() ? "cuda_pascal" : "cpu_reference";
#elif defined(FLASH_CPU_REFERENCE)
  return "cpu_reference";
#else
  return "cuda";
#endif
}

namespace {
using namespace blk;
using Clock = std::chrono::steady_clock;

u64 number(const std::string &arg, u64 low, u64 high, const char *name) {
  u64 value;
  const char *end = arg.data() + arg.size();
  auto result = std::from_chars(arg.data(), end, value);
  if (result.ec != std::errc() || result.ptr != end || value < low || value > high)
    throw std::runtime_error(std::string(name) + " must be an integer in [" +
                             std::to_string(low) + ", " + std::to_string(high) + "]");
  return value;
}

// Use the same code lengths, grouping and masking plan as the pinned H100 sweep.
ToyRun plan(unsigned log_n, F first) {
  unsigned len = log_n;
  std::vector<StageChoice> stages;
  do {
    unsigned fold = len > 12 ? std::min(len - 11, 5u) : 1;
    len -= fold;
    stages.push_back({fold, std::min(fold, 2u), len + 3, 12});
  } while (len > 12);
  unsigned last = std::max(14u, len + 3);
  stages.push_back({0, 0, last, last});
  auto setting = setting_goldilocks();
  setting.hash_block_bytes = HASH_BLOCK_BYTES;
  auto run = toy_size(setting, log_n, log_n + 2, 11, stages, "multiplication with first product");
  if (run.plan->refused() || !run.plan->holds())
    throw std::runtime_error("public proof parameters rejected: " + run.plan->why_not());
  run.shape.first = E::from(first);
  return run;
}

std::ifstream input_file(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() < 0)
    throw std::runtime_error(std::string("cannot read file: ") + path);
  return input;
}

Table read_witness(unsigned log_n, F first, const char *path) {
  static_assert(sizeof(F) == sizeof(u64) && std::is_trivially_copyable_v<F>);
  static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
  const size_t n = size_t(1) << log_n;
  auto input = input_file(path);
  const size_t bytes = 3 * n * sizeof(F);
  if (size_t(input.tellg()) != bytes)
    throw std::runtime_error("witness must contain three rows of exactly 2^LOG_N little-endian u64s");
  Table witness(1, 3, n);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(witness.a.data()), bytes))
    throw std::runtime_error("incomplete witness");
  for (const F &word : witness.a)
    if (word.v >= P) throw std::runtime_error("witness contains a noncanonical Goldilocks word");
  if (witness.a[2*n] != first) throw std::runtime_error("C[0] differs from the public first product");
  for (size_t i = 0; i < n; ++i)
    if (witness.a[i] * witness.a[n+i] != witness.a[2*n+i])
      throw std::runtime_error("product relation fails at index " + std::to_string(i));
  return witness;
}

Table benchmark_witness(unsigned log_n) {
  const size_t n = size_t(1) << log_n;
  Table witness(1, 3, n);
  for (size_t i = 0; i < n; ++i) {
    witness.a[i] = F{1 + (17*i + 3) % 65521};
    witness.a[n+i] = F{1 + (31*i + 7) % 65521};
    witness.a[2*n+i] = witness.a[i] * witness.a[n+i];
  }
  return witness;
}

void verify(const ToyRun &run, const u8 *proof, size_t bytes) {
  if (bytes == 0 || bytes > run.plan->size_of(0).bytes)
    throw std::runtime_error("invalid proof length");
  const char *reason = nullptr;
  if (!toy_verify(run, proof, bytes, &reason))
    throw std::runtime_error(std::string("verification failed: ") + (reason ? reason : "invalid proof"));
}

void verify_file(const ToyRun &run, const char *path) {
  auto input = input_file(path);
  auto bytes = size_t(input.tellg());
  if (!bytes || bytes > run.plan->size_of(0).bytes)
    throw std::runtime_error("invalid proof file length");
  std::vector<u8> proof(bytes);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(proof.data()), bytes))
    throw std::runtime_error("incomplete proof");
  verify(run, proof.data(), bytes);
  std::puts("{\"verified\":true}");
}

void save_proof(const char *path, const Writer &proof) {
  std::string tmp = std::string(path) + ".XXXXXX";
  int fd = mkstemp(tmp.data());
  if (fd < 0) throw std::runtime_error("cannot create temporary proof output");
  FILE *file = fdopen(fd, "wb");
  bool saved = false;
  if (file) {
    bool written = std::fwrite(proof.data(), 1, proof.size(), file) == proof.size();
    saved = std::fclose(file) == 0 && written;
  } else {
    close(fd);
  }
  if (!saved || std::rename(tmp.c_str(), path) != 0) {
    std::remove(tmp.c_str());
    throw std::runtime_error("could not save verified proof");
  }
}

#ifdef FLASH_PASCAL
// Compare every unmasked round with the reference before relying on the full
// protocol's end-to-end test. Non-base challenges also exercise cubic-field folds.
void self_test_pascal() {
  constexpr unsigned log_n = 10;
  runner::initialize();
  runner::check_capacity(log_n);
  Table witness = benchmark_witness(log_n);
  witness.a.back() = F{P - 1};  // nonzero product residual for the comparison
  std::vector<E> point(log_n);
  for (unsigned i = 0; i < log_n; ++i)
    point[i] = E{{F{P - i - 7}, F{i + 2}, F{P - 19 * i - 1}}};
  auto claim = toy_claim(point);
  auto summand = toy_summand();
  std::vector<std::vector<E>> maps(3, std::vector<E>(witness.len));
  for (size_t row = 0; row < maps.size(); ++row)
    for (size_t j = 0; j < witness.len; ++j) maps[row][j] = witness.at(row, j);
  SumcheckCpu<E> cpu(summand, claim.vars, std::move(maps));
  auto gpu = flash_pascal::inner(witness, point);
  for (unsigned i = 0; i < log_n; ++i) {
    if (gpu->round() != cpu.round())
      throw std::runtime_error("Pascal sumcheck coefficients differ at round " + std::to_string(i));
    auto challenge = point[(i + 1) % log_n] + E::one();
    gpu->bind(challenge);
    cpu.bind(challenge);
  }
  if (gpu->end_values() != cpu.end_values())
    throw std::runtime_error("Pascal final evaluations differ from the CPU reference");
  std::puts("{\"backend\":\"cuda_pascal_sumcheck\",\"rounds_checked\":10}");
}
#endif

double ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void prove(unsigned log_n, F first, const Table &witness, unsigned trials,
           bool warmup, const char *output) {
  auto setup_start = Clock::now();
  auto run = plan(log_n, first);
  runner::initialize();
  runner::check_capacity(log_n);
  CoinInputs inputs;
  inputs.add("the public file", run.shape.text).number("first product", first.v);
  Digest digest = inputs.add("the witness", witness.a.data(), witness.a.size()).finish();
  std::fprintf(stderr, "native_setup_ms=%.6f\n", ms(setup_start, Clock::now()));
  for (int trial = warmup ? -1 : 0; trial < int(trials); ++trial) {
    auto coins = runner::new_coins(digest);
    auto engine = runner::new_engine();
    Writer proof;
    runner::sync();
    #ifdef FLASH_PASCAL
    flash_timing::reset();
    #endif
    auto start = Clock::now();
    toy_prove(run, witness, *engine, *coins, proof);
    runner::sync();
    auto proved = Clock::now();
    verify(run, proof.data(), proof.size());
    auto checked = Clock::now();
    #ifdef FLASH_PASCAL
    flash_timing::report(trial, commitment_backend(), fold_backend(), ms(start, proved));
    #endif
    if (trial == (warmup ? -1 : 0)) {
      auto wrong = plan(log_n, first + F::one());
      if (toy_verify(wrong, proof.data(), proof.size()))
        throw std::runtime_error("verifier accepted a different first product");
      auto damaged = proof.bytes();
      damaged[damaged.size()/2] ^= 1;
      if (toy_verify(run, damaged.data(), damaged.size()))
        throw std::runtime_error("verifier accepted a damaged proof");
    }
    if (trial < 0) continue;
    if (output && trial == int(trials) - 1) save_proof(output, proof);
    std::printf("{\"backend\":\"%s\",\"commitment_backend\":\"%s\",\"fold_backend\":\"%s\",\"trial\":%d,\"prove_ms\":%.6f,\"verify_ms\":%.6f,\"proof_bytes\":%zu,\"verified\":true}\n",
                BACKEND, commitment_backend(), fold_backend(), trial, ms(start, proved), ms(proved, checked), proof.size());
    std::fflush(stdout);
  }
  wipe(&digest, sizeof(digest));
}
} // namespace

int main(int argc, char **argv) {
  try {
    const std::string command = argc > 1 ? argv[1] : "";
#ifdef FLASH_PASCAL
    if (command == "fold-self-test" && argc == 2) {
      runner::initialize();
      flash_pascal::self_test_folding();
      return 0;
    }
    if (command == "coins-self-test" && argc == 2) {
      runner::initialize();
      flash_pascal::self_test_coins();
      return 0;
    }
    if (command == "commit-self-test" && argc == 2) {
      runner::initialize();
      flash_pascal::self_test_commitments();
      return 0;
    }
    if (command == "self-test" && argc == 2) {
      self_test_pascal();
      return 0;
    }
#endif
    const bool benchmark = command == "benchmark" && argc == 4;
    const bool check = command == "verify" && argc == 5;
    const bool make = command == "prove" && (argc == 6 || argc == 7);
    if (!benchmark && !check && !make)
      throw std::runtime_error("usage: flash_mul prove LOG_N FIRST WITNESS TRIALS [PROOF] | verify LOG_N FIRST PROOF | benchmark LOG_N TRIALS");
    const unsigned log_n = number(argv[2], 10, 27, "LOG_N");
    const F first{benchmark ? 32 : number(argv[3], 0, P-1, "FIRST")};
    if (check) {
      verify_file(plan(log_n, first), argv[4]);
    } else {
      unsigned trials = number(argv[benchmark ? 3 : 5], 1, 1000000, "TRIALS");
      auto witness_start = Clock::now();
      auto witness = benchmark ? benchmark_witness(log_n) : read_witness(log_n, first, argv[4]);
      std::fprintf(stderr, "native_witness_prep_ms=%.6f\n", ms(witness_start, Clock::now()));
      prove(log_n, first, witness, trials, benchmark || trials > 1, argc == 7 ? argv[6] : nullptr);
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "flash_mul: %s\n", e.what());
    return 1;
  }
}
