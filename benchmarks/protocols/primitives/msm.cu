#include "common.cuh"
#include "scalars.h"
#include <array>
#include <blitzar_api.h>

using Handle = utils::FFITraitObject;
extern "C" uint64_t _halo2_multiexp_workspace_size(uint64_t);
extern "C" uint64_t _halo2_multiexp_device_scalars_device_bases_workspace_size(uint64_t);
extern "C" RustError _halo2_multiexp(const Handle*, const Handle*, const Handle*, uint64_t, void*, uint64_t, cudaStream_t);
extern "C" RustError _halo2_multiexp_device_scalars_device_bases(const void*, const void*, const Handle*, uint64_t, void*, uint64_t, cudaStream_t);

// Test bases P_i = (i+1)G. The last point needs the extra 2^k G entry.
__global__ void make_bases(const G1* doubles, Aff* bases, unsigned n) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    G1 p = G1::zero();
    unsigned bits = i + 1;
    for (unsigned b=0; bits; ++b, bits>>=1)
        if (bits & 1) p = p + doubles[b];
    bases[i] = G1::to_affine(p);
}
__global__ void to_mont(Fr* s, Aff* p, unsigned n) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        s[i] = Fr::to_montgomery(s[i]);
        p[i] = Aff::to_montgomery(p[i]);
    }
}

static constexpr int max_exponent=27;

static void run(Sizes sizes) {
    const bool icicle=sizes.backend==Backend::all || sizes.backend==Backend::icicle;
    const bool halo=sizes.backend==Backend::all || sizes.backend==Backend::halo_gpu;
    const bool blitzar=sizes.backend==Backend::all || sizes.backend==Backend::blitzar;
    int max_k=sizes.last;
    unsigned count = 1u << max_k;
    static_assert(sizeof(Fr)==32 && sizeof(Aff)==64 && sizeof(G1)==96);
    if (blitzar) {
        unsetenv("BLITZAR_BACKEND");
        const sxt_config cfg{SXT_GPU_BACKEND, 0};
        require(sxt_init(&cfg)==0, "Blitzar init failed");
    }

    std::array<G1,max_exponent+1> doubles{};
    doubles[0] = G1::generator();
    for (int j=1; j<=max_k; ++j) doubles[j] = G1::dbl(doubles[j-1]);
    std::vector<Fr> s(count), m(halo ? count : 0);
    std::vector<Aff> p(icicle ? count : 0), b(halo || blitzar ? count : 0);
    for (unsigned i=0; i<count; ++i) dense_scalar(s[i].export_limbs(),i);
    // Keep only the inputs of the active measurement on device. Generate both
    // encodings once and perform all device-path uploads before the warmup.
    {
        Buffer<G1> table(max_k+1);
        table.upload(doubles.data(),max_k+1);
        Buffer<Aff> dp(count);
        make_bases<<<(count+127)/128,128>>>(table.p,dp.p,count);
        if (icicle) dp.read(p.data(),count);
        if (halo || blitzar) {
            Buffer<Fr> ds(count);
            ds.upload(s.data(),count);
            to_mont<<<(count+127)/128,128>>>(ds.p,dp.p,count);
            if (halo) ds.read(m.data(),count);
            dp.read(b.data(),count);
        }
    }
    std::vector<sxt_bn254_g1> bases(blitzar ? count : 0);
    for (unsigned i=0; i<bases.size(); ++i) {
        std::memcpy(bases[i].X,&b[i].x,32);
        std::memcpy(bases[i].Y,&b[i].y,32);
        bases[i].infinity=0;
    }
    if (!halo) std::vector<Aff>().swap(b);
    for (int k=sizes.first; k<=max_k; k+=2) {
        const unsigned n = 1u<<k;
        // CPU reference: sum suffix sums to compute sum_i (i+1)*s_i.
        Fr sum = Fr::zero(), suffix = Fr::zero();
        for (unsigned i=n; i--;) {
            suffix = suffix + s[i];
            sum = sum + suffix;
        }
        Aff ref = G1::to_affine(sum * G1::generator());
        Aff ref_m = Aff::to_montgomery(ref);
        G1 out{};
        if (icicle) for (bool device : {true,false}) {
            Buffer<Fr> ds(device ? n : 0);
            Buffer<Aff> dp(device ? n : 0);
            if (device) {
                ds.upload(s.data(),n);
                dp.upload(p.data(),n);
            }
            auto config = msm::default_msm_config();
            config.are_scalars_on_device = config.are_points_on_device = device;
            measure("icicle",device?"msm":"msm_host",k,[&] {
                check(bn254_msm_cuda(device?ds.p:s.data(), device?dp.p:p.data(), n, config, &out));
            },[&] { require(G1::to_affine(out)==ref, "ICICLE MSM mismatch"); });
        }
        if (halo) for (bool device : {true,false}) {
            Buffer<Fr> dm(device ? n : 0);
            Buffer<Aff> db(device ? n : 0);
            if (device) {
                dm.upload(m.data(),n);
                db.upload(b.data(),n);
            }
            const size_t bytes = device ? _halo2_multiexp_device_scalars_device_bases_workspace_size(n)
                                        : _halo2_multiexp_workspace_size(n);
            std::fprintf(stderr,"Halo2 %s 2^%d workspace %zu bytes\n",device?"device":"host",k,bytes);
            Buffer<unsigned char> scratch(bytes);
            Handle scalar{reinterpret_cast<uint64_t*>(m.data())}, point{reinterpret_cast<uint64_t*>(b.data())};
            Handle result{reinterpret_cast<uint64_t*>(&out)};
            measure("halo_gpu",device?"msm":"msm_host",k,[&] {
                if (device) check(_halo2_multiexp_device_scalars_device_bases(dm.p,db.p,&result,n,scratch.p,bytes,0));
                else check(_halo2_multiexp(&scalar,&point,&result,n,scratch.p,bytes,0));
            },[&] { require(out.x==ref_m.x && out.y==ref_m.y, "Halo2 MSM mismatch"); });
        }
        if (!blitzar) continue;
        const sxt_sequence_descriptor desc{32,n,reinterpret_cast<const uint8_t*>(s.data()),0};
        sxt_bn254_g1 r{};
        measure("blitzar","msm_host",k,[&] {
            sxt_bn254_g1_uncompressed_compute_pedersen_commitments_with_generators(&r,1,&desc,bases.data());
        },[&] { require(!r.infinity && !std::memcmp(r.X,&ref_m.x,32) && !std::memcmp(r.Y,&ref_m.y,32),
                      "Blitzar MSM mismatch"); });
    }
}
int main(int argc, char** argv) { return sweep(argc,argv,max_exponent,true,run); }
