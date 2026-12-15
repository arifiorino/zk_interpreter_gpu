#include "common.cuh"
#include "ff/alt_bn128.cuh"

enum NTT_TYPE { FFT=1, iFFT=2 };
extern "C" uint64_t _halo2_fft_normal_to_device_workspace_size(uint32_t, uint32_t, uint32_t);
extern "C" uint64_t _halo2_fft_normal_workspace_size(uint32_t, uint32_t, uint32_t);
extern "C" RustError _halo2_fft_normal_to_device(NTT_TYPE,uint32_t,const void*,void*,const void*,const void*,void*,uint64_t,cudaStream_t);
extern "C" RustError _halo2_fft_normal(NTT_TYPE,uint32_t,const void*,void*,const void*,const void*,void*,uint64_t,cudaStream_t);

__host__ __device__ Fr power(Fr x, unsigned exponent) {
    Fr y=Fr::one();
    while (exponent) {
        if (exponent & 1) y=y*x;
        exponent >>= 1;
        x=x*x;
    }
    return y;
}

__host__ __device__ Fr encode(Fr value, bool mont) {
    return mont ? Fr::to_montgomery(value) : value;
}

__global__ void prepare(Fr* a, Fr* b, Fr* c, Fr* shift, Fr* unshift, Fr t, Fr ti, bool mont) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    Fr x=Fr::from(1+(17*i+3)%65521), y=Fr::from(1+(31*i+7)%65521);
    a[i]=encode(x,mont); b[i]=encode(y,mont); c[i]=encode(x*y,mont);
    shift[i]=encode(power(t,i),mont);
    unshift[i]=encode(power(ti,i),mont);
}

// Both adapters use the corresponding backend's field representation.
__global__ void multiply(const Fr* a, const Fr* b, Fr* out, bool mont) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#ifdef __CUDA_ARCH__
    if (mont) {
        reinterpret_cast<fr_t*>(out)[i] = reinterpret_cast<const fr_t*>(a)[i] * reinterpret_cast<const fr_t*>(b)[i];
        return;
    }
#endif
    out[i]=a[i]*b[i];
}

__global__ void divide(const Fr* a, const Fr* b, const Fr* c, const Fr* inv_z, Fr* out, bool mont) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#ifdef __CUDA_ARCH__
    if (mont) {
        const auto x=reinterpret_cast<const fr_t*>(a)[i];
        const auto y=reinterpret_cast<const fr_t*>(b)[i];
        const auto z=reinterpret_cast<const fr_t*>(c)[i];
        reinterpret_cast<fr_t*>(out)[i]=(x*y-z)*reinterpret_cast<const fr_t*>(inv_z)[0];
        return;
    }
#endif
    out[i]=(a[i]*b[i]-c[i])*inv_z[0];
}

static void run_size(int k, device_context::DeviceContext& ctx, bool last) {
    unsigned n=1u<<k, blocks=n/128;
    Fr w=Fr::omega(k), t=Fr::omega(k+1), ti=Fr::inverse(t);
    require(t*t==w && power(t,n)==Fr::neg(Fr::one()),"bad coset generator");
    Fr inv_n=Fr::inverse(Fr::from(n)), inv_z=Fr::inverse(Fr::neg(Fr::from(2)));
    Fr div_m=Fr::to_montgomery(inv_n);
    Fr roots[] = {Fr::to_montgomery(w),Fr::to_montgomery(Fr::inverse(w))};
    Buffer<Fr> omega(2), denom(1), a(n), b(n), c(n), tmp(n), out(n), shift(n), unshift(n);
    omega.upload(roots,2);
    size_t bytes=std::max({_halo2_fft_normal_workspace_size(FFT,k,k),
        _halo2_fft_normal_to_device_workspace_size(FFT,k,k),
        _halo2_fft_normal_to_device_workspace_size(iFFT,k,k)});
    std::vector<Fr> host_a(n), host_out(n), host_c(n), device_out(n), roundtrip(n);
    std::vector<Fr> fft_reference(n), quotient_reference(n);
    Fr sum_a=Fr::zero(), sum_b=Fr::zero(), sum_c=Fr::zero();
    for (unsigned i=0; i<n; ++i) {
        Fr x=Fr::from(1+(17*i+3)%65521), y=Fr::from(1+(31*i+7)%65521);
        sum_a=sum_a+x; sum_b=sum_b+y; sum_c=sum_c+x*y;
    }
    // Evaluate (A*B-C)/(X^n-1) at zero from the input sums.
    Fr h0 = sum_c*inv_n - (sum_a*inv_n)*(sum_b*inv_n);
    for (bool mont : {false,true}) {
        // Free the fast-twiddle domain before allocating the last Halo2
        // workspace. This also covers a single --only invocation.
        if (mont && last) {
            check(bn254_release_domain(ctx));
            check(cudaDeviceSynchronize());
        }
        Buffer<unsigned char> scratch(mont ? bytes : 0);
        const char* name=mont ? "halo_gpu" : "icicle";
        auto cfg=ntt::default_ntt_config<Fr>();
        cfg.are_inputs_on_device=cfg.are_outputs_on_device=cfg.is_async=true;
        auto transform=[&](NTT_TYPE dir,const Fr* src,Fr* dst) {
            if (mont) check(_halo2_fft_normal_to_device(dir,k,src,dst,omega.p+(dir==iFFT),&div_m,scratch.p,bytes,0));
            else check(bn254_ntt_cuda(src,n,dir==FFT?ntt::NTTDir::kForward:ntt::NTTDir::kInverse,cfg,dst));
        };
        Fr factor=encode(inv_z,mont);
        denom.upload(&factor,1);
        prepare<<<blocks,128>>>(a.p,b.p,c.p,shift.p,unshift.p,t,ti,mont);
        a.read(host_a.data(),n);
        c.read(host_c.data(),n);
        measure(name,"mul",k,[&] { multiply<<<blocks,128>>>(a.p,b.p,out.p,mont); },[&] {
            out.read(device_out.data(),n);
            require(device_out==host_c,"pointwise multiply mismatch");
        });
        measure(name,"ntt",k,[&] { transform(FFT,a.p,out.p); },[&] {
            out.read(device_out.data(),n);
            require(device_out[0]==encode(sum_a,mont),"bad DC coefficient");
            transform(iFFT,out.p,tmp.p);
            tmp.read(roundtrip.data(),n);
            require(roundtrip==host_a,"NTT round trip failed");
        });
        if (!mont) fft_reference=device_out;
        else for (unsigned i=0; i<n; ++i)
            require(device_out[i]==Fr::to_montgomery(fft_reference[i]),"forward NTT backends disagree");
        auto host_cfg=ntt::default_ntt_config<Fr>();
        measure(name,"ntt_host",k,[&] {
            if (mont) check(_halo2_fft_normal(FFT,k,host_a.data(),host_out.data(),roots,&div_m,scratch.p,bytes,0));
            else check(bn254_ntt_cuda(host_a.data(),n,ntt::NTTDir::kForward,host_cfg,host_out.data()));
        },[&] { require(host_out==device_out,"host NTT mismatch"); });

        // Bare quotient only. Interpolate A, B and C, move them onto t*D,
        // divide there by t^n-1 = -2, then recover the coefficients of H.
        // Since deg H <= n-2 the shifted domain needs just n points.
        Buffer<Fr> shifted(size_t{3}*n);
        auto coset=[&](const Fr* src,Fr* dst) {
            transform(iFFT,src,tmp.p);
            multiply<<<blocks,128>>>(tmp.p,shift.p,tmp.p,mont);
            transform(FFT,tmp.p,dst);
        };
        std::vector<Fr> first;
        measure(name,"bare_quotient",k,[&] {
            coset(a.p,shifted.p);
            coset(b.p,shifted.p+n);
            coset(c.p,shifted.p+2*n);
            divide<<<blocks,128>>>(shifted.p,shifted.p+n,shifted.p+2*n,denom.p,out.p,mont);
            transform(iFFT,out.p,tmp.p);
            multiply<<<blocks,128>>>(tmp.p,unshift.p,out.p,mont);
        },[&] {
            out.read(device_out.data(),n);
            require(device_out[0]==encode(h0,mont) && device_out.back()==Fr::zero(),"bad quotient constant or degree");
            if (first.empty()) first=device_out;
            else require(first==device_out,"quotient changed between runs");
        });
        if (!mont) quotient_reference=device_out;
        else for (unsigned i=0; i<n; ++i)
            require(device_out[i]==Fr::to_montgomery(quotient_reference[i]),"quotient backends disagree");
    }
}
static void run(Sizes sizes) {
    auto ctx=device_context::get_default_device_context();
    Fr root=Fr::omega(sizes.last);
    check(bn254_initialize_domain(&root,ctx,true));
    for (int k=sizes.first;k<=sizes.last;k+=2) run_size(k,ctx,k+2>sizes.last);
}
// BN254 Fr has 2-adicity 28. The quotient needs a primitive 2^(k+1)-th
// root. At k<=27 the largest input numerator 31*(2^k-1)+7 fits in uint32_t.
int main(int argc, char** argv) { return sweep(argc,argv,27,false,run); }
