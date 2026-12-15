#include "common.cuh"

// Specialized Groth16 for A_i B_i = C_i, with 3n private variables and no
// public inputs. The proving key omits identically zero query entries.
// This test uses KNOWN deterministic trapdoors. Never reuse this key.
using G2 = libff::alt_bn128_G2;
using GV = libstl::vector<G>;
using G2V = libstl::vector<G2>;
struct Key {
    F tau, alpha, beta, delta, inv_delta, z, z_over_n;
    F a_at_tau, b_at_tau;
    G alpha_g, beta_g, delta_g;
    G2 beta_h, delta_h, h;
    GV lagrange_g, private_g, quotient_g;
    G2V lagrange_h;
    FV a, b, witness;
#ifdef CUZK_SPLIT_PRIVATE
    GV private_ab, private_c;
    FV witness_ab, witness_c;
#endif
};
struct Proof {
    G A, C;
    G2 B;
};

template<class T>
__device__ void view(libstl::vector<T>& v, T* data, int n) {
    v._data=data;
    v._size=n;
}
__device__ F deterministic_scalar(uint32_t i) {
    uint32_t words[8];
    dense_scalar(words,i);
    libff::bigint<4> value;
    for (int j=0;j<4;++j) value.data[j] = words[2*j] | (uint64_t(words[2*j+1])<<32);
    return F(&libff::alt_bn128_fp_params_r,value);
}
__global__ void key_init(Key* q, State* s, int n, G* others, G2* ht, F* v) {
    new(q) Key();
    q->tau=deterministic_scalar(1000);
    q->alpha=deterministic_scalar(1001);
    q->beta=deterministic_scalar(1002);
    q->delta=deterministic_scalar(1003);
    q->inv_delta=q->delta.inverse();
    q->z=(q->tau ^ (unsigned long)n)-s->field.one();
    q->z_over_n=q->z*F(s->field.params,n).inverse();
    G g=s->group.one();
    q->h=G2(&libff::g2_params).one();
    q->alpha_g=q->alpha*g;
    q->beta_g=q->beta*g;
    q->delta_g=q->delta*g;
    q->beta_h=q->beta*q->h;
    q->delta_h=q->delta*q->h;
    view(q->a,v,n);
    view(q->b,v+n,n);
    view(q->witness,v,3*n);
    view(q->lagrange_g,s->bases._data,n);
    view(q->lagrange_h,ht,n);
    view(q->private_g,others,3*n);
    view(q->quotient_g,others+3*n,n);
#ifdef CUZK_SPLIT_PRIVATE
    // Contiguous views of the same key and witness, with no new tables.
    view(q->private_ab,others,2*n);
    view(q->private_c,others+2*n,n);
    view(q->witness_ab,v,2*n);
    view(q->witness_c,v+2*n,n);
#endif
}
__device__ __noinline__ G affine(G p) {
    auto exp=*p.Z.params->modulus;
    exp -= libff::bigint<4>(2ul);
    auto inv=p.Z ^ exp;
    p.X*=inv.squared();
    p.Y*=inv.squared()*inv;
    p.Z=p.Z.one();
    return p;
}
__device__ __noinline__ G2 affine(G2 p) {
    auto exp=*p.Z.c0.params->modulus;
    exp -= libff::bigint<4>(2ul);
    auto t=(p.Z.c0.squared()+p.Z.c1.squared()) ^ exp;
    libff::alt_bn128_Fq2 inv(p.Z.params,p.Z.c0*t,-(p.Z.c1*t));
    p.X=p.X*inv.squared();
    p.Y=p.Y*(inv.squared()*inv);
    p.Z=p.Z.one();
    return p;
}

__global__ void setup(Key* q, State* s, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto exp=*s->field.params->modulus;
    exp -= libff::bigint<4>(2ul);
    F root=s->dom.omega ^ (unsigned long)i;
    F li=q->z_over_n * root * ((q->tau - root) ^ exp);
    q->witness[i]=input_a(i);
    q->witness[n+i]=input_b(i);
    q->witness[2*n+i]=input_a(i)*input_b(i);
    s->a[i]=li*input_a(i);
    s->b[i]=li*input_b(i);
    G g=s->group.one();
    q->lagrange_g[i]=affine(li*g);
    q->lagrange_h[i]=affine(li*q->h);
    F li_over_delta=li*q->inv_delta;
    q->private_g[i]=affine((li_over_delta*q->beta)*g);
    q->private_g[n+i]=affine((li_over_delta*q->alpha)*g);
    q->private_g[2*n+i]=affine(li_over_delta*g);
    q->quotient_g[i]=affine((((q->tau ^ (unsigned long)i)*q->z)*q->inv_delta)*g);
}

__global__ void save_reference(Key* q, State* s) {
    q->a_at_tau=s->a[0];
    q->b_at_tau=s->b[0];
}

__global__ void assemble(Proof* p, Key* q, int rep,
                         G* a, G* b, G2* bh, G* l, G* h) {
    F r=deterministic_scalar(2000+2*rep);
    F t=deterministic_scalar(2001+2*rep);
    p->A=q->alpha_g+*a+r*q->delta_g;
    p->B=q->beta_h+*bh+t*q->delta_h;
    G b1=q->beta_g+*b+t*q->delta_g;
    p->C=*l+*h+t*p->A+r*b1-(r*t)*q->delta_g;
}

// With a known test key, all three expected points can be derived directly
// from the witness at tau, independently of both the FFTs and the MSMs.
__global__ void verify(Proof* p, Key* q, State* s, int rep) {
    F r=deterministic_scalar(2000+2*rep);
    F t=deterministic_scalar(2001+2*rep);
    F a=q->alpha+q->a_at_tau+r*q->delta;
    F b=q->beta+q->b_at_tau+t*q->delta;
    F c=(a*b-q->alpha*q->beta)*q->inv_delta;
    if(p->A!=a*s->group.one()) s->error|=1;
    if(p->B!=b*q->h) s->error|=2;
    if(p->C!=c*s->group.one()) s->error|=4;
    // Independently check the twist using b = 3/(9 + u), u^2 = -1.
    auto h=affine(p->B);
    libff::alt_bn128_Fq2 twist(h.Z.params,
        libff::alt_bn128_Fq(h.Z.c0.params, "19485874751759354771024239261021720505790618469301721065564631296452457478373"),
        libff::alt_bn128_Fq(h.Z.c0.params, "266929791119991161246907387137283842545076965332900288569378510910307636690"));
    if(!p->A.is_well_formed()) s->error|=8;
    if(!p->C.is_well_formed()) s->error|=16;
    if(h.Y.squared()!=h.X.squared()*h.X+twist) s->error|=32;
}

template<class T> T* msm(libstl::vector<T>& g,FV& a, State* s,T& proto) {
    return libff::p_multi_exp_faster_multi_GPU_host<T,F,libff::multi_exp_method_naive_plain>(
        g,a,s->field,proto,blocks,threads);
}

#ifdef CUZK_SPLIT_PRIVATE
__global__ void combine_private(G* ab, const G* c) {
    *ab = *ab + *c;
}
#endif

// Emit canonical affine coordinates for an independent pairing check.
__global__ void export_points(Proof* p, uint64_t* coords) {
    G a=affine(p->A), c=affine(p->C);
    G2 b=affine(p->B);
    auto put=[] __device__ (uint64_t* out, const auto& value) {
        auto canonical=value.as_bigint();
        for(int j=0;j<4;++j) out[j]=canonical.data[3-j];
    };
    put(coords,a.X); put(coords+4,a.Y);
    put(coords+8,b.X.c0); put(coords+12,b.X.c1);
    put(coords+16,b.Y.c0); put(coords+20,b.Y.c1);
    put(coords+24,c.X); put(coords+28,c.Y);
}

int main(int argc, char** argv) {
    int first=argc>1?atoi(argv[1]):10, last=argc>2?atoi(argv[2]):22;
    int trials=argc>3?atoi(argv[3]):3;
    if (first<10 || first>last || last>max_log_n || trials<1 || argc>4) return 2;
    int maxn=1<<last;
#ifdef CUZK_SPLIT_PRIVATE
    const bool recycle=true;
    const size_t private_entries=2*maxn;
    fprintf(stderr,"cuZK private MSM split into 2N + N points\n");
#else
    const size_t private_entries=3*maxn;
#ifdef CUZK_RECYCLE_WORKSPACE
    const bool recycle=last>=24;
#else
    const bool recycle=false;
#endif
#endif
    // MSM calls are sequential. Each releases all but its result, so only
    // the larger of the longest G1 and N-entry G2 arenas is needed.
    const size_t g1_bytes=msm_arena_bytes<G>(private_entries,recycle);
    const size_t g2_bytes=msm_arena_bytes<G2>(maxn);
    size_t arena_size=g1_bytes>g2_bytes ? g1_bytes : g2_bytes;
    const size_t column_bytes=maxn*sizeof(F);
    if(recycle) {
        // Quotient needs three columns and N/2 twiddles. Its N-point MSM
        // still needs the first column. All later MSMs can reuse the lot.
        const size_t fft_bytes=arena_margin+3*column_bytes+column_bytes/2;
        const size_t h_bytes=column_bytes+msm_arena_bytes<G>(maxn,true);
        if(fft_bytes>arena_size) arena_size=fft_bytes;
        if(h_bytes>arena_size) arena_size=h_bytes;
        fprintf(stderr,"cuZK reusing all three quotient columns for MSM scratch\n");
    }
    check_workspace(arena_size,maxn*(sizeof(F)*(recycle?3:6)+sizeof(G)*5+sizeof(G2)));
    void* arena=allocate<char>(arena_size);
    libstl::initAllocator(arena,arena_size);
    auto s=allocate<State>(1);
    init<<<1,1>>>(s);
    CHECK(cudaDeviceSynchronize());
    auto q=allocate<Key>(1);
    auto p=allocate<Proof>(1);
    auto coords=allocate<uint64_t>(32);
    size_t columns_begin=0, after_a=0;
    F *a, *b, *c;
    G* saved_h=nullptr;
    if(recycle) {
        // State and field parameters are below columns_begin. The key,
        // witness, proof and saved H point all live outside the arena.
        saved_h=allocate<G>(1);
        libstl::lock_host(columns_begin);
        a=static_cast<F*>(libstl::allocate_host(column_bytes));
        libstl::lock_host(after_a);
        b=static_cast<F*>(libstl::allocate_host(column_bytes));
        c=static_cast<F*>(libstl::allocate_host(column_bytes));
    } else {
        a=allocate<F>(maxn); b=allocate<F>(maxn); c=allocate<F>(maxn);
    }
    auto g=allocate<G>(maxn);
    auto ht=allocate<G2>(maxn);
    auto others=allocate<G>(4*maxn);
    auto v=allocate<F>(3*maxn);
    for(int k=first;k<=last;k+=2) {
        const int n=1<<k;
        resize<<<1,1>>>(s,n,a,b,c,g);
        key_init<<<1,1>>>(q,s,n,others,ht,v);
        setup<<<n/64,64>>>(q,s,n);
        for(int h=n/2;h;h/=2) {
            reduce<<<(h+127)/128,128>>>(&s->a,h);
            reduce<<<(h+127)/128,128>>>(&s->b,h);
        }
        save_reference<<<1,1>>>(q,s);
        CHECK(cudaDeviceSynchronize());
        fprintf(stderr,"cuZK Groth16 2^%d key loaded\n",k);
        size_t mark;
        libstl::lock_host(mark);
        for(int rep=0;rep<=trials;++rep) {
            CHECK(cudaDeviceSynchronize());
            auto start=Clock::now();
            CHECK(cudaMemcpy(a,v,n*sizeof(F),cudaMemcpyDeviceToDevice));
            CHECK(cudaMemcpy(b,v+n,n*sizeof(F),cudaMemcpyDeviceToDevice));
            CHECK(cudaMemcpy(c,v+2*n,n*sizeof(F),cudaMemcpyDeviceToDevice));
            quotient(s);
            if(recycle) {
                libstl::resetlock_host(after_a);
                G* h=msm(q->quotient_g,s->a,s,s->group);
                CHECK(cudaMemcpy(saved_h,h,sizeof(G),cudaMemcpyDeviceToDevice));
                libstl::resetlock_host(columns_begin);
            }
            G* ag=msm(q->lagrange_g,q->a,s,s->group);
            G* bg=msm(q->lagrange_g,q->b,s,s->group);
            G2* bh=msm(q->lagrange_h,q->b,s,q->h);
#ifdef CUZK_SPLIT_PRIVATE
            G* lg=msm(q->private_ab,q->witness_ab,s,s->group);
            G* lc=msm(q->private_c,q->witness_c,s,s->group);
            combine_private<<<1,1>>>(lg,lc);
#else
            G* lg=msm(q->private_g,q->witness,s,s->group);
#endif
            G* hg=recycle ? saved_h : msm(q->quotient_g,s->a,s,s->group);
            assemble<<<1,1>>>(p,q,rep,ag,bg,bh,lg,hg);
            CHECK(cudaDeviceSynchronize());
            auto end=Clock::now();
            CHECK(cudaGetLastError());
            verify<<<1,1>>>(p,q,s,rep);
            CHECK(cudaDeviceSynchronize());
            int error;
            CHECK(cudaMemcpy(&error,&s->error,sizeof(error),cudaMemcpyDeviceToHost));
            uint64_t raw[32];
            export_points<<<1,1>>>(p,coords);
            CHECK(cudaMemcpy(raw,coords,sizeof(raw),cudaMemcpyDeviceToHost));
            fprintf(stderr,"points %d %d",k,rep);
            for(int j=0;j<32;++j) {
                if(j%4==0) fprintf(stderr," ");
                fprintf(stderr,"%016lx",(unsigned long)raw[j]);
            }
            fprintf(stderr,"\n");
            if(error) {
                fprintf(stderr,"cuZK Groth16 2^%d: verification failed code %d\n",k,error);
                return 1;
            }
            if(rep) printf("cuzk,proof,%d,%d,%d,%.6f\n",k,k,rep,
                std::chrono::duration<double,std::milli>(end-start).count());
            fflush(stdout);
            libstl::resetlock_host(mark);
        }
        fprintf(stderr,"cuZK proof 2^%d verified\n",k);
    }
    CHECK(cudaFree(coords));
    CHECK(cudaFree(v)); CHECK(cudaFree(others)); CHECK(cudaFree(ht));
    CHECK(cudaFree(g));
    if(recycle) CHECK(cudaFree(saved_h));
    else { CHECK(cudaFree(c)); CHECK(cudaFree(b)); CHECK(cudaFree(a)); }
    CHECK(cudaFree(q)); CHECK(cudaFree(p)); CHECK(cudaFree(s)); CHECK(cudaFree(arena));
}
