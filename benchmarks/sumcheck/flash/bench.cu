#include <chrono>
#include "hiding/transcript.cuh"
#include "tests/door_test_host.cuh"

template <class X> static X *dalC(size_t n) {
  X *buffer;
  CK(cudaMalloc(&buffer, n * sizeof(X)));
  return buffer;
}
#include "flash_csumcheck.cuh"

// Check the proof bytes and the GPU's Fiat-Shamir challenges using FlashProve's
// host channel. The hidden polynomial uses psi(X) = X for plain sums. Its last
// variable has a constant mask, and each variable has linear and quadratic masks.
static bool verify(Run &run, std::vector<T> &proof, const std::vector<T> &r, T target, T a, T b) {
  run.sent();
  const size_t slots = CSumcheck::slots(r.size(), 0, 0);
  auto masks = down(run.d + PAD, slots);
  run.message(proof.data(), 1, true);
  const T eps = run.answer(blk::R_PSC_EPSILON, 1, Run::EPSILON)[0];
  T claim = F::add(proof[0], F::mul(eps, target));
  T hiding = F::zero();
  size_t k = 0;
  for (size_t j = 0; j < r.size(); ++j) {
    T *msg = &proof[1 + 2 * j];
    run.message(msg, 2);
    const T z = run.answer(blk::R_PSC_ROUND, 1, Run::COIN)[0];
    if (!same(z, r[j])) return false;
    const T c1 = F::sub(claim, F::add(F::add(msg[0], msg[0]), msg[1]));
    claim = F::add(msg[0], F::mul(z, F::add(c1, F::mul(z, msg[1]))));
    const T c0 = j + 1 == r.size() ? masks[k++] : F::zero();
    hiding = F::add(c0, F::mul(z, F::add(hiding, F::add(masks[k], F::mul(z, masks[k+1])))));
    k += 2;
  }
  return run.through() && same(claim, F::add(hiding, F::mul(eps, F::mul(a, b))));
}

// Evaluate the original multilinear tables independently using the host field.
static T evaluate(std::vector<T> &v, const std::vector<T> &r) {
  size_t half = v.size() / 2;
  for (T z : r) {
    for (size_t i = 0; i < half; ++i)
      v[i] = F::add(v[i], F::mul(z, F::sub(v[i + half], v[i])));
    half /= 2;
  }
  return v[0];
}

static void benchmark(CSumcheck &prover, int log_n) {
  constexpr int warmups = 2, trials = warmups + 9;
  const size_t n = size_t(1) << log_n;
  std::vector<T> f(n), g(n);
  // n <= 2^22, so this sum of 16-bit products fits in the base field.
  u64 target = 0;
  for (size_t i = 0; i < n; ++i) {
    const u64 a = 1 + (17 * i + 3) % 65521, b = 1 + (31 * i + 7) % 65521;
    f[i] = ext_base(a);
    g[i] = ext_base(b);
    target += a * b;
  }
  T *x = dalC<T>(n), *y = dalC<T>(n);
  T *challenges = dalC<T>(log_n), *ends = dalC<T>(2 * trials);
  const size_t slots = CSumcheck::slots(log_n, 0, 0);
  std::vector<std::vector<T>> proofs(trials, std::vector<T>(slots));
  std::vector<std::vector<T>> points(trials, std::vector<T>(log_n));
  std::unique_ptr<Run> runs[trials];
  double times[trials], host_times[trials];
  for (auto &run : runs) {
    run = std::make_unique<Run>([&](blk::Plan &plan) {
      blk::PscSize size;
      size.degree.assign(log_n, 3); // coefficient count
      size.values = size.degree_Y = 0;
      size.with_Y = false; // no endpoint opening, both original tables are public
      blk::plan_psc(plan, "inner product", size);
    }, false);
  }
  using Clock = std::chrono::steady_clock;
  for (int t = 0; t < trials; ++t) {
    CK(cudaDeviceSynchronize());
    const auto host_start = Clock::now();
    CK(cudaMemcpy(x, f.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(y, g.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    const auto start = Clock::now();
    prover.run(1, log_n, n, x, y, nullptr, runs[t]->tr, runs[t]->d, challenges, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    times[t] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    CK(cudaMemcpy(proofs[t].data(), runs[t]->d, slots * sizeof(T), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(points[t].data(), challenges, log_n * sizeof(T), cudaMemcpyDeviceToHost));
    host_times[t] = std::chrono::duration<double, std::milli>(Clock::now() - host_start).count();
    CK(cudaMemcpyAsync(ends + 2*t, x, sizeof(T), cudaMemcpyDeviceToDevice));
    CK(cudaMemcpyAsync(ends + 2*t+1, y, sizeof(T), cudaMemcpyDeviceToDevice));
  }

  const auto folded = down(ends, 2 * trials);
  for (int t = 0; t < trials; ++t) {
    Run &run = *runs[t];
    const auto &r = points[t];
    const T a = folded[2*t], b = folded[2*t+1];
    if (!verify(run, proofs[t], r, ext_base(target), a, b) ||
        (t == trials - 1 && (!same(a, evaluate(f, r)) || !same(b, evaluate(g, r))))) {
      fprintf(stderr, "FlashProve verification failed at 2^%d on trial %d\n", log_n, t);
      exit(1);
    }
    CK(cudaFree(run.stretch.tr));
    CK(cudaFree(run.stretch.lent));
    CK(cudaFree(run.stretch.drew));
    CK(cudaFree(run.stretch.log));
    CK(cudaFree(run.d));
    CK(cudaFree(run.closing));
  }
  for (T *p : {x, y, challenges, ends}) CK(cudaFree(p));
  fprintf(stderr, "FlashProve 2^%d passed transcript and sum checks, plus a CPU endpoint check\n", log_n);
  for (int t = warmups; t < trials; ++t) {
    printf("flash_resident,%d,%d,%.6f\n", log_n, t + 1 - warmups, times[t]);
    printf("flash_host,%d,%d,%.6f\n", log_n, t + 1 - warmups, host_times[t]);
  }
  fflush(stdout);
}

int main() {
  CSumcheck prover;
  prover.setup();
  for (int log_n = 10; log_n <= 22; ++log_n) benchmark(prover, log_n);
  CK(cudaFree(prover.part));
}
