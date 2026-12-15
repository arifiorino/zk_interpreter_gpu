#pragma once
#include <cuda_runtime.h>
// Legacy CDP1 entry points in the vendored headers are unavailable on Hopper.
// Fail loudly if any such path is used. The benchmark calls the host-launched
// variants whose synchronization remains unchanged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define cudaDeviceSynchronize() __trap()
#endif
