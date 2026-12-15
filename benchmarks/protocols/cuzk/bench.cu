#include "common.cuh"

__global__ void fill(State* s, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i<n) {
        s->a[i] = input_a(i);
        s->b[i] = input_b(i);
        s->c[i] = s->a[i] * s->b[i];
    }
}

__global__ void fill_msm(State* s, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i>=n) return;
    uint32_t words[8];
    dense_scalar(words,i);
    libff::bigint<4> scalar;
    for (int j=0;j<4;++j) scalar.data[j] = words[2*j] | (uint64_t(words[2*j+1])<<32);
    s->a[i] = F(s->field.params,scalar);
    s->b[i] = s->a[i] * F(s->field.params,i+1);
    G p = s->group.one() * (i+1ul);
    // Compute affine bases outside timing, avoiding the legacy CDP batch inverse.
    auto exp = *p.Z.params->modulus;
    exp -= libff::bigint<4>(2ul);
    auto inv = p.Z ^ exp;
    p.X *= inv.squared();
    p.Y *= inv.squared()*inv;
    p.Z = p.Z.one();
    s->bases[i] = p;
}

__global__ void check_msm(State* s,G* out) {
    if(*out != s->b[0] * s->group.one() || !out->is_well_formed()) s->error=1;
}
__global__ void check_dc(State* s,uint64_t a) {
    if(s->a[0]!=F(s->field.params,a)) {
        printf("dc %lu expected %lu\n",s->a[0].as_ulong(), a);
        s->error=1;
    }
}
__global__ void check_roundtrip(State* s,int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i<n && s->a[i] != input_a(i)) atomicExch(&s->error, 1);
}
__global__ void check_constant(State* s, int n, uint64_t a, uint64_t b, uint64_t c) {
    // At X=0, each interpolated polynomial is the mean of its evaluations.
    auto params=s->field.params;
    F size(params,n);
    F x=s->a[0]*size*size;
    F y=F(params,c)*size - F(params,a)*F(params,b);
    if (x != y || !s->a[n-1].is_zero()) {
        printf("x %lu y %lu leading %lu coset %lu\n",x.as_ulong(),y.as_ulong(),s->a[n-1].as_ulong(),s->coset.as_ulong());
        s->error=1;
    }
}

// Independent off-domain check via Lagrange interpolation at X=7.
// Accumulate n*A(X), n*B(X), n*(C(X)+Z(X)*H(X)) reusing the input buffers.
__global__ void evaluate(State* s,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto exp=*s->field.params->modulus;
    exp -= libff::bigint<4>(2ul);
    F x(s->field.params,7);
    F root=s->dom.omega ^ (unsigned long)i;
    F z=(x ^ (unsigned long)n)-s->field.one();
    F weight=z*root*((x-root)^exp);
    F h=s->a[i]*(x ^ (unsigned long)i);
    F a=input_a(i), b=input_b(i);
    if(i<3) printf("i%u root %lx inv ok %d weight %lx h %lx a %lx b %lx z %lx\n", i,root.as_ulong(), ((x-root)^exp)*(x-root)==x.one(),weight.as_ulong(),s->a[i].as_ulong(),a.as_ulong(),b.as_ulong(),z.as_ulong());
    s->a[i]=a*weight;
    s->b[i]=b*weight;
    s->c[i]=(a*b)*weight+F(s->field.params,n)*z*h;
}
__global__ void check_identity(State* s,int n) {
    F left=s->a[0]*s->b[0];
    F right=s->c[0]*F(s->field.params,n);
    if (left!=right) {printf("final L %lx R %lx A %lx B %lx C %lx\n",left.as_ulong(),right.as_ulong(),s->a[0].as_ulong(),s->b[0].as_ulong(),s->c[0].as_ulong()); s->error=2;}
}
int main(int argc, char** argv) {
    int first=argc>1?atoi(argv[1]):10, last=argc>2?atoi(argv[2]):22;
    const char* operation=argc>3?argv[3]:"all";
    const bool all=!strcmp(operation,"all");
    const bool need_msm=all || !strcmp(operation,"msm");
    const bool need_fields=all || !strcmp(operation,"ntt") || !strcmp(operation,"quotient");
    const int requested_trials=argc>4?atoi(argv[4]):0;
    if (first<10 || first>last || last>max_log_n || (!need_msm && !need_fields) ||
        (argc>4 && requested_trials<1) || argc>5) {
        fprintf(stderr,"Usage: bench [first [last [all|msm|ntt|quotient [trials]]]]\n");
        return 2;
    }
    int maxn=1<<last;
    // Each FFT releases its N/2 twiddles. MSM has a larger workspace and
    // uses the same serial allocator after the FFT and quotient trials.
    const size_t arena_size=need_msm ? msm_arena_bytes<G>(maxn)
                                     : arena_margin + (maxn/2)*sizeof(F);
    const size_t table_size=maxn*((need_fields ? 3 : 2)*sizeof(F) + (need_msm ? sizeof(G) : 0));
    check_workspace(arena_size,table_size);
    void* arena=allocate<char>(arena_size);
    libstl::initAllocator(arena,arena_size);
    auto s=allocate<State>(1);
    init<<<1,1>>>(s);
    CHECK(cudaDeviceSynchronize());
    auto a=allocate<F>(maxn), b=allocate<F>(maxn);
    auto c=need_fields ? allocate<F>(maxn) : nullptr;
    auto g=need_msm ? allocate<G>(maxn) : nullptr;
    size_t mark;
    libstl::lock_host(mark);
    for(int k=first;k<=last;k+=2) {
        const int n=1<<k;
        resize<<<1,1>>>(s,n,a,b,c,g);
        CHECK(cudaDeviceSynchronize());
        uint64_t sum_a=0,sum_b=0,sum_c=0;
        for (int i=0;i<n;++i) {
            uint64_t x=1+(17*i+3)%65521, y=1+(31*i+7)%65521;
            sum_a+=x;sum_b+=y;sum_c+=x*y;
        }
        for (const char* op : {"ntt","quotient","msm"}) {
            if (!all && strcmp(op,operation)) continue;
            const bool msm=!strcmp(op,"msm"), ntt=!strcmp(op,"ntt");
            const int trials=requested_trials ? requested_trials : (msm || ntt ? 5 : 3);
            if (msm) {
                fill_msm<<<n/128,128>>>(s,n);
                for(int h=n/2;h;h/=2) reduce<<<(h+127)/128,128>>>(&s->b,h);
                CHECK(cudaDeviceSynchronize());
            }
            for (int rep=0;rep<=trials;++rep) {
                if (!msm) fill<<<n/128,128>>>(s,n);
                CHECK(cudaDeviceSynchronize());
                G* result=nullptr;
                auto start=Clock::now();
                if (msm) {
                    result = libff::p_multi_exp_faster_multi_GPU_host<G,F,
                        libff::multi_exp_method_naive_plain>(s->bases,s->a,s->field,s->group,blocks,threads);
                } else if (ntt) s->dom.ppFFT_host(s->a,count);
                else quotient(s);
                CHECK(cudaDeviceSynchronize());
                auto end=Clock::now();
                CHECK(cudaGetLastError());
                if(msm) check_msm<<<1,1>>>(s,result);
                else if(ntt) {
                    check_dc<<<1,1>>>(s,sum_a);
                    s->dom.ppiFFT_host(s->a,count);
                    check_roundtrip<<<n/128,128>>>(s,n);
                } else {
                    check_constant<<<1,1>>>(s,n,sum_a,sum_b,sum_c);
                    evaluate<<<n/128,128>>>(s,n);
                    for(int h=n/2;h;h/=2) {
                        reduce<<<(h+127)/128,128>>>(&s->a,h);
                        reduce<<<(h+127)/128,128>>>(&s->b,h);
                        reduce<<<(h+127)/128,128>>>(&s->c,h);
                    }
                    check_identity<<<1,1>>>(s,n);
                }
                CHECK(cudaDeviceSynchronize());
                int error;
                CHECK(cudaMemcpy(&error,&s->error,sizeof(error),cudaMemcpyDeviceToHost));
                if(error) { fprintf(stderr,"cuZK %s 2^%d: verification failed code %d\n",op,k,error); return 1; }
                if(rep) printf("cuzk,%s,%d,%d,%d,%.6f\n",op,k,k,rep,
                    std::chrono::duration<double,std::milli>(end-start).count());
                libstl::resetlock_host(mark);
            }
            fflush(stdout);
            fprintf(stderr,"cuZK %s 2^%d verified\n",op,k);
        }
    }
    if (g) CHECK(cudaFree(g));
    if (c) CHECK(cudaFree(c));
    CHECK(cudaFree(b)); CHECK(cudaFree(a));
    CHECK(cudaFree(s)); CHECK(cudaFree(arena));
}
