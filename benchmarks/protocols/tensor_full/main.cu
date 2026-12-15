#include "gate.cuh"
#include <cstdlib>

static F interpolate(const F* h, F z) {
    // Lagrange basis at TensorZKP's actual evaluation points 0, 1, -1, 2.
    const F one=Utils::from_poly_coeffs(1u), two=Utils::from_poly_coeffs(2u);
    const F half=Utils::from_poly_coeffs((BabyBear::P+1u)/2u);
    const F sixth=Utils::from_poly_coeffs(uint32_t((5ull*BabyBear::P+1)/6));
    return (h[0]*(z-one)*(z+one)*(z-two) - h[1]*z*(z+one)*(z-two))*half
         + (h[3]*z*(z-one)*(z+one) - h[2]*z*(z-one)*(z-two))*sixth;
}

// The verifier receives k, one public result, and the proof. It has no
// witness access, GPU state, or prover-supplied challenges.
static bool verify(int k, F first, const Proof& p) {
    if (p.messages.size()!=size_t(4*k) || !pcs::canonical(p.c_r)) return false;
    for (const auto& f : p.messages) if (!pcs::canonical(f)) return false;
    for (const auto& f : p.ab_z) if (!pcs::canonical(f)) return false;
    Transcript tr(k,first,p.roots);
    Vec r=tr.draw_point(k), z(k);
    const F rho=tr.append(2,0,&p.c_r,1);
    F claim=p.c_r+rho*first;
    const F one=Utils::from_poly_coeffs(1u);
    F eq=one, is_first=one;
    for (int j=0;j<k;++j) {
        const F* h=p.messages.data()+4*j;
        if (claim!=h[0]+h[1]) return false;
        z[j]=tr.append(3,j,h,4);
        claim=interpolate(h,z[j]);
        eq=eq*((one-r[j])*(one-z[j])+r[j]*z[j]);
        is_first=is_first*(one-z[j]);
    }
    if (claim!=p.ab_z[0]*p.ab_z[1]*(eq+rho*is_first)) return false;
    tr.append(4,0,p.ab_z.data(),2);
    return pcs::verify(k,p.roots[0],z,tr.opening_seed(0),p.ab_z[0],p.openings[0])
        && pcs::verify(k,p.roots[1],z,tr.opening_seed(1),p.ab_z[1],p.openings[1])
        && pcs::verify(k,p.roots[2],r,tr.opening_seed(2),p.c_r,p.openings[2]);
}

static long long epoch_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

enum class Mode { resident, compact, compare };

// Compare every fixed-width field in the proof, excluding container metadata.
static bool identical(const Proof& a, const Proof& b) {
    auto same=[](const auto& x, const auto& y) {
        return x.size()==y.size() &&
               std::memcmp(x.data(),y.data(),x.size()*sizeof(x[0]))==0;
    };
    if (!same(a.roots,b.roots) || std::memcmp(&a.c_r,&b.c_r,sizeof(F)) ||
        !same(a.messages,b.messages) || !same(a.ab_z,b.ab_z)) return false;
    for (size_t i=0;i<a.openings.size();++i) {
        const auto& x=a.openings[i];
        const auto& y=b.openings[i];
        if (!same(x.polys,y.polys) || !same(x.values,y.values) || !same(x.paths,y.paths))
            return false;
    }
    return true;
}

static void run(int k, int trials, Mode mode) {
    const pcs::Shape shape(k);
    const bool compact=mode==Mode::compact;
    size_t free_bytes,total_bytes;
    CUDA_CALL(cudaMemGetInfo(&free_bytes,&total_bytes));
    const size_t need=shape.proof_device_bytes(compact);
    std::fprintf(stderr,"tensor 2^%d workspace %.2f MiB, %.2f MiB free, mode=%s\n",
                 k,need/1048576.,free_bytes/1048576.,
                 mode==Mode::compare ? "compare" : compact ? "compact" : "resident");
    require(need<=free_bytes,"insufficient free GPU memory for this size");
    const int n=1<<k;
    const F first=Utils::from_poly_coeffs(32u), one=Utils::from_poly_coeffs(1u);
    Vec x(n),y(n),c(n);
    for (unsigned i=0;i<unsigned(n);++i) {
        x[i]=Utils::from_poly_coeffs(1u+uint32_t((i*17ull+3u)%65521u));
        y[i]=Utils::from_poly_coeffs(1u+uint32_t((i*31ull+7u)%65521u));
        c[i]=x[i]*y[i];
    }
    require(c[0]==first,"bad first product");
    if (mode==Mode::compare) {
        // Destroy the resident workspace before allocating the compact one.
        auto generate=[&](bool small) {
            Workspace ws(k,small);
            Proof p=ws.prove(x,y,c,first);
            CUDA_CALL(cudaDeviceSynchronize());
            CUDA_CALL(cudaGetLastError());
            require(verify(k,first,p),"comparison proof verification failed");
            return p;
        };
        const auto resident=generate(false);
        const auto reduced=generate(true);
        require(identical(resident,reduced),"resident and compact proofs differ");
        std::fprintf(stderr,"tensor 2^%d verified identical resident and compact proofs, %zu bytes\n",
                     k,resident.bytes());
        return;
    }
    Workspace ws(k,compact);
    for (int rep=0;rep<=trials;++rep) {
        CUDA_CALL(cudaDeviceSynchronize());
        const auto wall_start=epoch_us();
        auto start=Clock::now();
        Proof p=ws.prove(x,y,c,first);
        CUDA_CALL(cudaDeviceSynchronize());
        auto end=Clock::now();
        const auto wall_stop=epoch_us();
        std::fprintf(stderr,"window,tensor,%d,%d,%lld,%lld\n",k,rep,wall_start,wall_stop);
        CUDA_CALL(cudaGetLastError());
        require(verify(k,first,p),"proof verification failed");
        double ms=std::chrono::duration<double,std::milli>(end-start).count();
        std::fprintf(stderr,"tensor 2^%d rep %d verified %zu bytes %.6f ms\n",k,rep,p.bytes(),ms);
        if (rep>0) {
            std::printf("tensor,proof,%d,%d,%d,%.6f\n",k,k,rep,ms);
            std::fflush(stdout);
        } else {
            require(!verify(k,first+one,p),"accepted incorrect public result");
            p.messages[2]=p.messages[2]+one;
            require(!verify(k,first,p),"accepted modified round message");
            p.messages[2]=p.messages[2]-one;
            p.openings[0].paths[0][0]^=1;
            require(!verify(k,first,p),"accepted modified Merkle path");
            c[n-1]=c[n-1]+one;
            auto invalid=ws.prove(x,y,c,first);
            require(!verify(k,first,invalid),"accepted incorrect last product");
            c[n-1]=c[n-1]-one;
            std::fprintf(stderr,"tensor 2^%d rejected incorrect public result, round message, Merkle path and last product\n",k);
        }
    }
}

int main(int argc, char** argv) {
    try {
        require(d1::blake3_self_check(),"BLAKE3 self-check failed");
        cudaDeviceProp prop{};
        CUDA_CALL(cudaGetDeviceProperties(&prop,0));
        require(std::strstr(prop.name,"H100")!=nullptr,"expected an H100");
        size_t free_bytes,total;
        CUDA_CALL(cudaMemGetInfo(&free_bytes,&total));
        std::fprintf(stderr,"GPU %s, %zu MiB free\n",prop.name,free_bytes>>20);
        if (argc>1 && !std::strcmp(argv[1],"--check-compact")) {
            if (argc==2) run(23,0,Mode::compare);
            else for (int i=2;i<argc;++i) run(std::stoi(argv[i]),0,Mode::compare);
            return 0;
        }
        const char* mode_env=std::getenv("TENSOR_COMPACT");
        require(!mode_env || !std::strcmp(mode_env,"0") || !std::strcmp(mode_env,"1"),
                "TENSOR_COMPACT must be 0 or 1");
        Mode mode=mode_env && *mode_env=='1' ? Mode::compact : Mode::resident;
        const char* count=std::getenv("TRIALS");
        int trials=count ? std::stoi(count) : 3;
        require(trials>0 && trials<=100,"TRIALS must be in 1..100");
        if (argc>1) for (int i=1;i<argc;++i) run(std::stoi(argv[i]),trials,mode);
        else for (int k=10;k<=22;k+=2) run(k,trials,mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"tensor: %s\n",e.what());
        return 1;
    }
    return 0;
}
