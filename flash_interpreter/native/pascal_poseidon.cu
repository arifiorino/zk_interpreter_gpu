// Fixed eight-to-four original Poseidon trace on NVIDIA Pascal (sm_61).
#include "pascal_poseidon_device.h"
#include "pascal_field.h"
#include "poseidon_constants.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace pascal_poseidon {
namespace {
using Word = std::uint64_t;
using pascal_device::F;
constexpr unsigned GATES = 512;
constexpr unsigned INPUTS = 12;
constexpr unsigned THREADS = 128;
constexpr std::size_t CHUNK_HASHES = 4096;
static_assert(8 + 4 * (flash_poseidon::FULL_ROUNDS * flash_poseidon::WIDTH +
                      flash_poseidon::PARTIAL_ROUNDS) == 480);

__constant__ Word round_constants[flash_poseidon::ROUNDS][flash_poseidon::WIDTH];
__constant__ Word mds_circ[flash_poseidon::WIDTH];
__constant__ Word mds_diag[flash_poseidon::WIDTH];

void checked(cudaError_t result, const char* operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string("Pascal Poseidon: ") + operation +
                             ": " + cudaGetErrorString(result));
}

__device__ void gate(Word* gates, std::size_t hashes, std::size_t hash,
                     unsigned index, F a, F b, F c) {
  gates[index * hashes + hash] = a.value;
  gates[(GATES + index) * hashes + hash] = b.value;
  gates[(2 * GATES + index) * hashes + hash] = c.value;
}

__global__ void trace_kernel(const Word* inputs, std::size_t hashes, Word* gates) {
  const std::size_t hash = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (hash >= hashes) return;
  F state[flash_poseidon::WIDTH] = {};
  for (unsigned lane = 0; lane < 8; ++lane) {
    state[lane] = F{inputs[lane * hashes + hash]};
    gate(gates, hashes, hash, lane, state[lane], F{1}, state[lane]);
  }
  unsigned next_gate = 8;
  for (unsigned round = 0; round < flash_poseidon::ROUNDS; ++round) {
    const bool full = round < flash_poseidon::FULL_ROUNDS / 2 ||
                     round >= flash_poseidon::FULL_ROUNDS / 2 + flash_poseidon::PARTIAL_ROUNDS;
    for (unsigned lane = 0; lane < flash_poseidon::WIDTH; ++lane)
      state[lane] = state[lane] + F{round_constants[round][lane]};
    const unsigned nonlinear_lanes = full ? flash_poseidon::WIDTH : 1;
    for (unsigned lane = 0; lane < nonlinear_lanes; ++lane) {
      const F x = state[lane];
      const F x2 = x * x;
      const F x4 = x2 * x2;
      const F x6 = x4 * x2;
      const F x7 = x6 * x;
      gate(gates, hashes, hash, next_gate++, x, x, x2);
      gate(gates, hashes, hash, next_gate++, x2, x2, x4);
      gate(gates, hashes, hash, next_gate++, x4, x2, x6);
      gate(gates, hashes, hash, next_gate++, x6, x, x7);
      state[lane] = x7;
    }
    F mixed[flash_poseidon::WIDTH];
    for (unsigned row = 0; row < flash_poseidon::WIDTH; ++row) {
      F sum = state[row] * F{mds_diag[row]};
      #pragma unroll
      for (unsigned column = 0; column < flash_poseidon::WIDTH; ++column)
        sum = sum + state[(row + column) % flash_poseidon::WIDTH] * F{mds_circ[column]};
      mixed[row] = sum;
    }
    #pragma unroll
    for (unsigned lane = 0; lane < flash_poseidon::WIDTH; ++lane) state[lane] = mixed[lane];
  }
  for (unsigned lane = 0; lane < 4; ++lane)
    gate(gates, hashes, hash, 480 + lane, state[lane], F{1}, F{inputs[(8 + lane) * hashes + hash]});
  for (unsigned index = 484; index < GATES; ++index)
    gate(gates, hashes, hash, index, F{0}, F{0}, F{0});
}

struct Workspace {
  cudaStream_t stream = nullptr;
  Word* inputs = nullptr;
  Word* gates = nullptr;

  ~Workspace() {
    if (stream) cudaStreamSynchronize(stream);
    if (inputs) cudaFree(inputs);
    if (gates) cudaFree(gates);
    if (stream) cudaStreamDestroy(stream);
  }
};
} // namespace

void trace(const Word* host_inputs, std::size_t hashes, Word* host_gates) {
  if (!hashes || hashes > std::numeric_limits<std::size_t>::max() / (3 * GATES * sizeof(Word)))
    throw std::runtime_error("Pascal Poseidon: invalid hash count");
  if (!host_inputs || !host_gates)
    throw std::runtime_error("Pascal Poseidon: null host array");
  const std::size_t capacity = std::min(hashes, CHUNK_HASHES);
  Workspace workspace;
  checked(cudaStreamCreateWithFlags(&workspace.stream, cudaStreamNonBlocking), "create stream");
  checked(cudaMalloc(reinterpret_cast<void**>(&workspace.inputs), INPUTS * capacity * sizeof(Word)),
          "allocate input chunk");
  checked(cudaMalloc(reinterpret_cast<void**>(&workspace.gates), 3 * GATES * capacity * sizeof(Word)),
          "allocate trace chunk");
  checked(cudaMemcpyToSymbolAsync(round_constants, flash_poseidon::ROUND_CONSTANTS,
                                  sizeof(round_constants), 0, cudaMemcpyHostToDevice, workspace.stream),
          "upload round constants");
  checked(cudaMemcpyToSymbolAsync(mds_circ, flash_poseidon::MDS_CIRC,
                                  sizeof(mds_circ), 0, cudaMemcpyHostToDevice, workspace.stream),
          "upload MDS circulant");
  checked(cudaMemcpyToSymbolAsync(mds_diag, flash_poseidon::MDS_DIAG,
                                  sizeof(mds_diag), 0, cudaMemcpyHostToDevice, workspace.stream),
          "upload MDS diagonal");
  for (std::size_t first = 0; first < hashes; first += capacity) {
    const std::size_t count = std::min(capacity, hashes - first);
    const std::size_t host_pitch = hashes * sizeof(Word);
    const std::size_t device_pitch = count * sizeof(Word);
    checked(cudaMemcpy2DAsync(workspace.inputs, device_pitch,
                              host_inputs + first, host_pitch,
                              device_pitch, INPUTS, cudaMemcpyHostToDevice, workspace.stream),
            "upload input rows");
    trace_kernel<<<static_cast<unsigned>((count + THREADS - 1) / THREADS), THREADS,
                   0, workspace.stream>>>(workspace.inputs, count, workspace.gates);
    checked(cudaGetLastError(), "launch hash trace");
    checked(cudaMemcpy2DAsync(host_gates + first, host_pitch,
                              workspace.gates, device_pitch,
                              device_pitch, 3 * GATES, cudaMemcpyDeviceToHost, workspace.stream),
            "download trace rows");
  }
  checked(cudaStreamSynchronize(workspace.stream), "finish hash trace");
}
} // namespace pascal_poseidon
