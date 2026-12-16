#pragma once
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace flash_timing {
using Clock = std::chrono::steady_clock;
enum Phase {
  CommitTotal, Randomness, Encode, Leaves, Nodes,
  FoldPrepare, FoldRound, FoldBind, FoldFinish, Evaluate, Open,
  SumcheckPrepare, SumcheckRound, SumcheckBind, SumcheckFinish,
  GpuUpload, GpuKernel, GpuDownload, Count
};
inline constexpr const char *names[] = {
  "commit_total_ms", "commit_randomness_ms", "encode_ms", "merkle_leaves_ms", "merkle_nodes_ms",
  "fold_prepare_ms", "fold_round_ms", "fold_bind_ms", "fold_finish_ms", "evaluate_ms", "open_ms",
  "sumcheck_prepare_ms", "sumcheck_round_ms", "sumcheck_bind_ms", "sumcheck_finish_ms",
  "commit_gpu_upload_ms", "commit_gpu_kernel_ms", "commit_gpu_download_ms"
};
inline thread_local std::array<double, Count> totals{};
inline bool enabled() {
  static const bool value = [] {
    const char *setting = std::getenv("FLASH_PHASE_TIMING");
    return !setting || std::strcmp(setting, "0") != 0;
  }();
  return value;
}
inline void reset() { totals.fill(0); }
inline void add(Phase phase, double milliseconds) {
  if (enabled()) totals[phase] += milliseconds;
}
class Scope {
public:
  explicit Scope(Phase phase) : phase_(phase), start_(enabled() ? Clock::now() : Clock::time_point{}) {}
  ~Scope() {
    if (enabled()) add(phase_, std::chrono::duration<double, std::milli>(Clock::now() - start_).count());
  }
private:
  Phase phase_;
  Clock::time_point start_;
};
// commit_total is inclusive; its subphases and CUDA-event timings must not be
// added to it. The other engine/sumcheck phases are disjoint from commit_total.
inline void report(int trial, const char *commitment_backend, const char *fold_backend, double prove_ms) {
  if (!enabled()) return;
  double accounted = totals[CommitTotal];
  for (unsigned i = FoldPrepare; i <= SumcheckFinish; ++i) accounted += totals[i];
  std::fprintf(stderr, "{\"phase_timing\":{\"trial\":%d,\"commitment_backend\":\"%s\",\"fold_backend\":\"%s\",\"prove_ms\":%.6f", trial, commitment_backend, fold_backend, prove_ms);
  for (unsigned i = 0; i < Count; ++i) std::fprintf(stderr, ",\"%s\":%.6f", names[i], totals[i]);
  std::fprintf(stderr, ",\"other_prove_ms\":%.6f}}\n", prove_ms - accounted);
}
}
