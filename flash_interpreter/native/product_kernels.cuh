#pragma once


namespace product_kernels {


// The source table stays available for every oracle opening. Sumcheck works
// on a separate extension-field copy, using the same row order as Table.
template <class F, class E>
__global__ void lift_maps(const F *abc, E *maps, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    maps[i] = E::from(abc[i]);
}

// Sum out the low variable of an equality vector by adding adjacent pairs.
// This leaves the equality weights of the variables to the right.
template <class E>
__global__ void marginalize(const E *src, E *dst, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    dst[i] = src[2*i] + src[2*i+1];
}

// Match SumcheckCpu::round in blocks/engine/sumcheck_cpu.h for the
// degree-two summand Y1*Y2-U1 in blocks/toy/product.h. The native PSC
// layer supplies the masks, challenges and equality weight on this variable.
template <unsigned Threads, class E>
__global__ void product_round(const E *abc, const E *weights, size_t n, E *sums) {
  const E *a = abc, *b = a+n, *c = b+n;
  E h0=E::zero(), h1=E::zero(), h2=E::zero();
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n/2; i+=blockDim.x*gridDim.x) {
    size_t j=2*i;
    E x=a[j], y=b[j], z=c[j];
    E dx=a[j+1]-x, dy=b[j+1]-y, dz=c[j+1]-z;
    E w=weights[i];
    h0 += w*(x*y-z);
    h1 += w*(dx*y+x*dy-dz);
    h2 += w*(dx*dy);
  }
  __shared__ E parts[Threads][3];
  unsigned tid=threadIdx.x;
  parts[tid][0]=h0; parts[tid][1]=h1; parts[tid][2]=h2;
  __syncthreads();
  for (unsigned step=blockDim.x/2; step; step/=2) {
    if (tid<step) {
      for (unsigned j=0; j<3; j++) parts[tid][j]+=parts[tid+step][j];
    }
    __syncthreads();
  }
  if (tid<3) sums[3*blockIdx.x+tid]=parts[0][tid];
}

} // namespace product_kernels
