#pragma once
// Benchmark adapter. The release has Merkle and sumcheck kernels but no
// polynomial opening protocol. This adds a Ligero-style row opening using
// Reed-Solomon encoding over TensorZKP's field. No hiding or security claim.
#include <array>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <vector>
#include "spmm/wgspmm/merkle_blake3.cuh"

namespace pcs {
using F = BabyBear8;
using Digest = std::array<uint8_t,32>;
using Vec = std::vector<F>;
static_assert(sizeof(F)==32);
constexpr int QUERIES=256;

struct Shape {
    int k, row_bits, rows, cols, width, n;
    explicit Shape(int k) : k(k) {
        if (k<10 || k>28) throw std::invalid_argument("PCS supports k=10..28");
        row_bits=(k-6)/2;
        rows=1<<row_bits;
        cols=(1<<k)/rows;
        width=4*cols;
        n=width*rows; // 2^(k+2), represented by a positive signed int.
    }
    // Keep the original full-tree path at k <= 22. For larger exponents,
    // process 2^22 contiguous leaves at a time. Both the number of leaves
    // and the number of rows in a column are powers of two.
    int scratch_leaves() const { return k<=22 ? n : (1<<22); }

    // Compact mode reuses a single encoded matrix for all commitments and
    // openings. The gate uses its four N-element quarters between those steps.
    // Excludes CUDA context overhead and allocator granularity.
    size_t proof_device_bytes(bool compact=false) const {
        const size_t count=size_t(1)<<k;
        const size_t levels=k+2-row_bits;
        const size_t table=(count+2*rows+2*cols+QUERIES*rows)*sizeof(F)
            + (16ul*width+8ul*QUERIES*levels)*sizeof(uint32_t)
            + (width/2)*sizeof(BabyBear)+QUERIES*sizeof(int);
        const size_t gate=(5*k+2)*sizeof(F)+32*k*sizeof(uint64_t)+32;
        const size_t large_arrays=(compact ? 1ul : 4ul)*n*sizeof(F);
        const size_t scratch=16ul*scratch_leaves()*sizeof(uint32_t);
        return 3*table+gate+scratch+large_arrays;
    }
};

inline BabyBear power(BabyBear x, unsigned exp) {
    BabyBear y(1);
    while (exp) {
        if (exp&1) y=y*x;
        x=x*x;
        exp>>=1;
    }
    return y;
}
inline BabyBear generator(int width) {
    auto w=power(31,(BabyBear::P-1)/width);
    if (power(w,width/2)!=BabyBear(BabyBear::P-1)) throw std::runtime_error("wrong root order");
    return w;
}

__host__ __device__ inline F scale(F x, BabyBear s) {
    return {{{x.c0.c0.c0*s,x.c0.c0.c1*s},{x.c0.c1.c0*s,x.c0.c1.c1*s}},
            {{x.c1.c0.c0*s,x.c1.c0.c1*s},{x.c1.c1.c0*s,x.c1.c1.c1*s}}};
}

// Matrix rows are coefficient vectors. Encode each on a subgroup of 4*cols
// points. Keep a whole column contiguous so its leaves form a Merkle subtree.
__global__ void transpose_pad(const F* input, F* code, int row_bits, int cols, int width_bits) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned row=i&((1u<<row_bits)-1);
    unsigned j=__brev(i>>row_bits)>>(32-width_bits);
    code[i]=j<cols ? input[row*cols+j] : F{};
}
__global__ void butterflies(F* code, const BabyBear* tw, int half, int stride, int rb) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned j=(i>>rb)&(half-1);
    unsigned gap=half<<rb, left=i+(i&~(gap-1u));
    F a=code[left], b=scale(code[left+gap],tw[j*stride]);
    code[left]=a+b;
    code[left+gap]=a-b;
}

// Project the original coefficient matrix to a random row combination for
// the code test and to a second polynomial for the actual MLE opening.
__global__ void project(const F* mat, const F* weights, F* out, int rows, int cols) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    F u{},v{};
    for (int r=0;r<rows;++r) {
        F value=mat[r*cols+x];
        u=u+weights[r]*value;
        v=v+weights[rows+r]*value;
    }
    out[x]=u;
    out[cols+x]=v;
}
__global__ void extract(const F* code, const uint32_t* tree, const int* indexes,
                        F* values, uint32_t* paths, int rows, int width, int levels) {
    int query=blockIdx.x;
    unsigned c=indexes[query];
    for (int i=threadIdx.x;i<rows;i+=blockDim.x) values[query*rows+i]=code[c*rows+i];
    for (int i=threadIdx.x;i<levels*8;i+=blockDim.x) {
        int lvl=i>>3;
        int node=((width+c)>>lvl)^1;
        paths[query*levels*8+i]=tree[8*node+(i&7)];
    }
}

template<class T> struct DeviceArray {
    T* p=nullptr;
    explicit DeviceArray(size_t n) { if (n) CUDA_CALL(cudaMalloc(&p,n*sizeof(T))); }
    DeviceArray(const DeviceArray&)=delete;
    ~DeviceArray() { if (p) cudaFree(p); }
    void upload(const T* host,size_t n) {
        CUDA_CALL(cudaMemcpy(p,host,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    void download(T* host,size_t n) const {
        CUDA_CALL(cudaMemcpy(host,p,n*sizeof(T),cudaMemcpyDeviceToHost));
    }
};

inline Digest derive(const Digest& seed,uint32_t tag,uint32_t index) {
    uint8_t bytes[40];
    std::memcpy(bytes,seed.data(),32);
    blake3::store_le_u32(bytes+32,tag);
    blake3::store_le_u32(bytes+36,index);
    Digest out;
    blake3::hash_short(bytes,40,out.data());
    return out;
}
inline Vec eq_weights(const F* point,int k) {
    Vec v(1<<k);
    v[0]=Utils::from_poly_coeffs(1u);
    for (int j=0;j<k;++j) {
        for (int i=(1<<j)-1;i>=0;--i) {
            F z=v[i]*point[j];
            v[2*i]=v[i]-z;
            v[2*i+1]=z;
        }
    }
    return v;
}
inline Vec projection_weights(const Shape& s,const Vec& point,const Digest& seed) {
    Vec weights(s.rows);
    for (int i=0;i<s.rows;++i) {
        auto d=derive(seed,0x52535754,i);
        weights[i]=sumcheck_d1_blake3::bytes32_to_babybear8(d.data());
    }
    auto w=eq_weights(point.data(),s.row_bits);
    weights.insert(weights.end(),w.begin(),w.end());
    return weights;
}

// Absorb both response polynomials before selecting any query. Each invocation
// of TensorZKP's hash_short fits in one BLAKE3 chunk, including the chaining state.
inline std::array<int,QUERIES> queries(const Shape& s, const Digest& seed, const Vec& polys) {
    Digest state=derive(seed,0x5253504c,s.k);
    for (size_t i=0;i<polys.size();i+=31) {
        uint8_t msg[1024];
        size_t n=std::min<size_t>(31,polys.size()-i);
        std::memcpy(msg,state.data(),32);
        std::memcpy(msg+32,polys.data()+i,n*32);
        blake3::hash_short(msg,32+n*32,state.data());
    }
    std::vector<bool> taken(s.width);
    std::array<int,QUERIES> indices;
    int filled=0;
    for (uint32_t j=0;filled<QUERIES;++j) {
        Digest digest=derive(state,0x52535152,j);
        for (int lane=0;lane<8 && filled<QUERIES;++lane) {
            int pos=blake3::load_le_u32(digest.data()+lane*4)&(s.width-1);
            if (!taken[pos]) indices[filled++]=pos;
            taken[pos]=true;
        }
    }
    return indices;
}

struct Opening {
    Vec polys, values;
    std::vector<Digest> paths;
    size_t bytes() const { return 32*(polys.size()+values.size()+paths.size()); }
};
struct Table {
    Shape s;
    int levels;
    bool compact;
    DeviceArray<F> original;
    std::shared_ptr<DeviceArray<F>> code;
    DeviceArray<F> weights, projected, values;
    // Keep only the column roots and upper tree after each commitment.
    // Tables with sequential commits can share the full tree scratch space.
    std::shared_ptr<DeviceArray<uint32_t>> scratch;
    DeviceArray<uint32_t> tree, paths;
    DeviceArray<BabyBear> tw;
    DeviceArray<int> indices;
    explicit Table(int k,const Table* share=nullptr,bool compact=false):
        s(k),levels(k+2-s.row_bits),compact(compact),original(1<<k),
        code(compact && share ? share->code : std::make_shared<DeviceArray<F>>(s.n)),
        weights(s.rows*2),projected(s.cols*2),values(QUERIES*s.rows),
        scratch(share ? share->scratch : std::make_shared<DeviceArray<uint32_t>>(16ul*s.scratch_leaves())),
        tree(16ul*s.width),paths(8*QUERIES*levels),tw(s.width/2),indices(QUERIES) {
        if (share && (share->s.k!=k || share->compact!=compact))
            throw std::invalid_argument("incompatible shared PCS workspace");
        std::vector<BabyBear> powers(s.width/2);
        auto w=generator(s.width);
        powers[0]=BabyBear(1);
        for (int i=1;i<s.width/2;++i) powers[i]=powers[i-1]*w;
        tw.upload(powers.data(),powers.size());
    }
    void encode_original() {
        transpose_pad<<<s.n/256,256>>>(original.p,code->p,s.row_bits,s.cols,levels);
        for (int h=1;h<s.width;h*=2)
            butterflies<<<s.n/512,256>>>(code->p,tw.p,h,s.width/(2*h),s.row_bits);
    }
    Digest commit(const F* input) {
        CUDA_CALL(cudaMemcpy(original.p,input,sizeof(F)*(1<<s.k),cudaMemcpyDeviceToDevice));
        return commit_original();
    }
    Digest commit_original() {
        encode_original();
        if (s.k<=22) {
            merkle_blake3::leaf_hash_kernel<<<s.n/256,256>>>(code->p,scratch->p+8*s.n,s.n);
            for (int n=s.n/2;n;n/=2)
                merkle_blake3::internal_hash_kernel<<<(n+255)/256,256>>>(scratch->p+16*n,scratch->p+8*n,n);
            CUDA_CALL(cudaGetLastError());
            CUDA_CALL(cudaMemcpy(tree.p+8,scratch->p+8,(2*s.width-1)*32,cudaMemcpyDeviceToDevice));
        } else {
            // Each chunk contains complete columns. Keep exactly the original
            // column roots, in order, and build the same upper tree from them.
            const int chunk=s.scratch_leaves(), columns=chunk/s.rows;
            auto* tmp=scratch->p;
            for (int from=0;from<s.n;from+=chunk) {
                merkle_blake3::leaf_hash_kernel<<<chunk/256,256>>>(
                    code->p+from,tmp+8ul*chunk,chunk);
                for (int n=chunk/2;n>columns;n/=2)
                    merkle_blake3::internal_hash_kernel<<<(n+255)/256,256>>>(
                        tmp+16ul*n,tmp+8ul*n,n);
                const int base=s.width+from/s.rows;
                merkle_blake3::internal_hash_kernel<<<(columns+255)/256,256>>>(
                    tmp+16ul*columns,tree.p+8ul*base,columns);
            }
            for (int n=s.width/2;n;n/=2)
                merkle_blake3::internal_hash_kernel<<<(n+255)/256,256>>>(
                    tree.p+16ul*n,tree.p+8ul*n,n);
            CUDA_CALL(cudaGetLastError());
        }
        Digest root;
        CUDA_CALL(cudaMemcpy(root.data(),tree.p+8,32,cudaMemcpyDeviceToHost));
        return root;
    }
    Opening open(const Vec& point,const Digest& seed) {
        if (point.size()!=size_t(s.k)) throw std::invalid_argument("wrong point length");
        auto w=projection_weights(s,point,seed);
        weights.upload(w.data(),w.size());
        project<<<s.cols/128,128>>>(original.p,weights.p,projected.p,s.rows,s.cols);
        Opening pf;
        pf.polys.resize(2*s.cols);
        projected.download(pf.polys.data(),pf.polys.size());
        auto at=queries(s,seed,pf.polys);
        indices.upload(at.data(),at.size());
        // The shared code buffer was overwritten by other commitments and the
        // gate. Rebuild only the encoded matrix. The retained tree is intact.
        if (compact) encode_original();
        extract<<<QUERIES,128>>>(code->p,tree.p,indices.p,values.p,paths.p,s.rows,s.width,levels);
        CUDA_CALL(cudaGetLastError());
        pf.values.resize(QUERIES*s.rows);
        pf.paths.resize(QUERIES*levels);
        values.download(pf.values.data(),pf.values.size());
        CUDA_CALL(cudaMemcpy(pf.paths.data(),paths.p,32*pf.paths.size(),cudaMemcpyDeviceToHost));
        return pf;
    }
};

// Separate scalar CPU encoder for checking the two projected polynomials.
inline Vec encode(const Shape& s,const F* coeff) {
    Vec v(s.width);
    std::copy(coeff,coeff+s.cols,v.begin());
    for (int i=1,j=0;i<s.width;++i) {
        int bit=s.width/2;
        for (;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if (i<j) std::swap(v[i],v[j]);
    }
    for (int h=1;h<s.width;h*=2) {
        BabyBear step=generator(2*h);
        for (int start=0;start<s.width;start+=2*h) {
            BabyBear w(1);
            for (int j=start;j<start+h;++j,w=w*step) {
                F a=v[j], b=scale(v[j+h],w);
                v[j]=a+b;
                v[j+h]=a-b;
            }
        }
    }
    return v;
}
inline Digest pair_hash(const Digest& a,const Digest& b) {
    uint8_t buf[64];
    std::memcpy(buf,a.data(),32);
    std::memcpy(buf+32,b.data(),32);
    Digest d;
    blake3::hash_short(buf,64,d.data());
    return d;
}
inline bool canonical(const F& x) {
    uint32_t words[8];
    std::memcpy(words,&x,32);
    for (auto v:words) if (v>=BabyBear::P) return false;
    return true;
}
inline bool verify(int k,const Digest& root,const Vec& point,const Digest& seed,
                   const F& claim,const Opening& pf) {
    Shape s(k);
    int levels=k+2-s.row_bits;
    if (point.size()!=size_t(k) || pf.paths.size()!=size_t(QUERIES*levels) ||
        pf.polys.size()!=size_t(2*s.cols) || pf.values.size()!=size_t(QUERIES*s.rows)) return false;
    for (auto& x:pf.polys) if (!canonical(x)) return false;
    auto col=eq_weights(point.data()+s.row_bits,k-s.row_bits);
    F result{};
    for (int i=0;i<s.cols;++i) result=result+col[i]*pf.polys[s.cols+i];
    if (result!=claim) return false;
    auto w=projection_weights(s,point,seed);
    auto at=queries(s,seed,pf.polys);
    auto random=encode(s,pf.polys.data()),eval=encode(s,pf.polys.data()+s.cols);
    std::vector<Digest> nodes(s.rows);
    for (int j=0;j<QUERIES;++j) {
        int x=at[j];
        F u{},v{};
        for (int i=0;i<s.rows;++i) {
            const auto& f=pf.values[j*s.rows+i];
            if (!canonical(f)) return false;
            u=u+w[i]*f;
            v=v+w[s.rows+i]*f;
            blake3::hash_short(reinterpret_cast<const uint8_t*>(&f),32,nodes[i].data());
        }
        if (u!=random[x] || v!=eval[x]) return false;
        for (int n=s.rows/2;n;n/=2)
            for (int i=0;i<n;++i) nodes[i]=pair_hash(nodes[2*i],nodes[2*i+1]);
        Digest d=nodes[0];
        for (int h=0;h<levels;++h,x>>=1) {
            const auto& sib=pf.paths[levels*j+h];
            d=(x&1)?pair_hash(sib,d):pair_hash(d,sib);
        }
        if (d!=root) return false;
    }
    return true;
}
} // namespace pcs
