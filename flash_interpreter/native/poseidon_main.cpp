#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include "accelerator.h"
#ifdef FLASH_PASCAL
#include "pascal.h"
#include "pascal_commit.h"
#include "pascal_coins.h"
#include "pascal_fold.h"
#include "pascal_poseidon_device.h"
#include "phase_timing.h"
#elif !defined(FLASH_CPU_REFERENCE)
#error "Poseidon supports the Pascal GPU and CPU reference builds"
#endif
#include "poseidon_proof.h"
#include "engine/engine_cpu.h"
namespace {
using namespace blk;
namespace poseidon = flash_poseidon;
using Clock = std::chrono::steady_clock;
#ifdef FLASH_PASCAL
constexpr const char *BACKEND = "cuda_pascal_sumcheck", *TRACE_BACKEND = "cuda_pascal";
const char *commitment_backend() { return flash_pascal::gpu_commitments_enabled() ? "cuda_pascal" : "cpu_reference"; }
const char *fold_backend() { return flash_pascal::gpu_folds_enabled() ? "cuda_pascal" : "cpu_reference"; }
void initialize() { coins_own_test(); flash_pascal::initialize(); flash_pascal::check_coins_startup(); }
void sync() { flash_pascal::sync(); }
auto coins_for(const Digest &digest) { return flash_pascal::new_coins(digest); }
#else
constexpr const char *BACKEND = "cpu_reference", *TRACE_BACKEND = "cpu_reference";
const char *commitment_backend() { return "cpu_reference"; }
const char *fold_backend() { return "cpu_reference"; }
void initialize() { coins_own_test(); }
void sync() {}
auto coins_for(const Digest &digest) { return run_coins_without_a_seed(digest); }
#endif
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b-a).count(); }
u64 number(const std::string &arg, u64 low, u64 high, const char *name) {
  u64 value;
  auto r = std::from_chars(arg.data(), arg.data()+arg.size(), value);
  if (r.ec != std::errc() || r.ptr != arg.data()+arg.size() || value < low || value > high)
    throw std::runtime_error(std::string(name)+" must be an integer in ["+std::to_string(low)+", "+std::to_string(high)+"]");
  return value;
}
poseidon::Run plan(unsigned log_batch, const std::array<F,4> &digest) {
  unsigned len = log_batch+poseidon::GATE_BITS;
  std::vector<StageChoice> stages;
  do {
    unsigned fold = len > 12 ? std::min(len-11,5u) : 1;
    len -= fold;
    stages.push_back({fold,std::min(fold,2u),len+3,std::min(12u,len+3)});
  } while (len > 12);
  unsigned last = std::max(14u,len+3);
  stages.push_back({0,0,last,last});
  auto setting = setting_goldilocks(); setting.hash_block_bytes = HASH_BLOCK_BYTES;
  auto run = poseidon::size(setting,log_batch+poseidon::GATE_BITS,log_batch+poseidon::GATE_BITS+2,11,stages,"Poseidon fixed eight to four");
  if (run.plan->refused() || !run.plan->holds()) throw std::runtime_error("public proof parameters rejected: "+run.plan->why_not());
  for (unsigned j=0;j<4;++j) run.shape.digest[j]=E::from(digest[j]);
  return run;
}
std::ifstream input_file(const char *path) {
  std::ifstream input(path,std::ios::binary|std::ios::ate);
  if (!input || input.tellg()<0) throw std::runtime_error(std::string("cannot read file: ")+path);
  return input;
}
Table read_witness(unsigned log_batch,const char *path) {
  static_assert(sizeof(F)==sizeof(u64) && std::is_trivially_copyable_v<F>);
  static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
  const size_t n=size_t(1)<<log_batch, bytes=12*n*sizeof(F);
  auto input=input_file(path);
  if (size_t(input.tellg())!=bytes) throw std::runtime_error("witness must contain twelve rows X0..X7,H0..H3 of 2^LOG_BATCH little-endian u64s");
  Table witness(1,12,n); input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(witness.a.data()),bytes)) throw std::runtime_error("incomplete witness");
  for (const F &word:witness.a) if (word.v>=P) throw std::runtime_error("witness contains a noncanonical Goldilocks word");
  return witness;
}
Table benchmark_witness(unsigned log_batch) {
  const size_t n=size_t(1)<<log_batch; Table witness(1,12,n);
  for (size_t i=0;i<n;++i) {
    std::array<F,poseidon::WIDTH> state{};
    for (unsigned lane=0;lane<8;++lane) witness.a[lane*n+i]=state[lane]=F{1+(17*i+31*lane+3)%65521};
    auto output=poseidon::permute(state);
    for (unsigned lane=0;lane<4;++lane) witness.a[(8+lane)*n+i]=output[lane];
  }
  return witness;
}
std::array<F,4> first_digest(const Table &witness) {
  std::array<F,4> digest; for (unsigned j=0;j<4;++j) digest[j]=witness.a[(8+j)*witness.len]; return digest;
}
Table trace(const Table &witness) {
#ifdef FLASH_PASCAL
  Table result(1,3,witness.len*poseidon::GATES);
  pascal_poseidon::trace(reinterpret_cast<const u64 *>(witness.a.data()),witness.len,reinterpret_cast<u64 *>(result.a.data()));
  return result;
#else
  return poseidon::trace_cpu(witness);
#endif
}
void require_verified(const poseidon::Run &run,const u8 *proof,size_t bytes) {
  if (!bytes || bytes>run.plan->size_of(0).bytes) throw std::runtime_error("invalid proof length");
  const char *reason=nullptr;
  if (!poseidon::verify(run,proof,bytes,&reason)) throw std::runtime_error(std::string("verification failed: ")+(reason?reason:"invalid proof"));
}
void verify_file(const poseidon::Run &run,const char *path) {
  auto input=input_file(path); const size_t bytes=size_t(input.tellg());
  if (!bytes || bytes>run.plan->size_of(0).bytes) throw std::runtime_error("invalid proof file length");
  std::vector<u8> proof(bytes); input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(proof.data()),bytes)) throw std::runtime_error("incomplete proof");
  require_verified(run,proof.data(),bytes); std::puts("{\"protocol\":\"poseidon\",\"verified\":true}");
}
void save_proof(const char *path,const Writer &proof) {
  std::string tmp=std::string(path)+".XXXXXX"; int fd=mkstemp(tmp.data());
  if (fd<0) throw std::runtime_error("cannot create temporary proof output");
  FILE *file=fdopen(fd,"wb"); bool saved=false;
  if (file) { bool written=std::fwrite(proof.data(),1,proof.size(),file)==proof.size(); saved=std::fclose(file)==0 && written; } else close(fd);
  if (!saved || std::rename(tmp.c_str(),path)!=0) { std::remove(tmp.c_str()); throw std::runtime_error("could not save verified proof"); }
}
void prove(unsigned log_batch,const std::array<F,4> &digest,const Table &witness,unsigned trials,bool warmup,const char *output) {
  auto setup_start=Clock::now(); auto run=plan(log_batch,digest); (void)poseidon::circuit(); initialize();
#ifdef FLASH_PASCAL
  flash_pascal::check_capacity(log_batch+poseidon::GATE_BITS);
#endif
  CoinInputs inputs; inputs.add("the public file",run.shape.text);
  for (unsigned j=0;j<4;++j) inputs.number(("first digest word "+std::to_string(j)).c_str(),digest[j].v);
  Digest seed=inputs.add("the witness",witness.a.data(),witness.a.size()).finish();
  std::fprintf(stderr,"native_setup_ms=%.6f\n",ms(setup_start,Clock::now()));
  for (int trial=warmup?-1:0;trial<int(trials);++trial) {
    auto coins=coins_for(seed); auto engine=std::make_unique<EngineCpu>(); Writer proof; sync();
#ifdef FLASH_PASCAL
    flash_timing::reset();
#endif
    auto start=Clock::now(); auto gates=trace(witness); auto traced=Clock::now();
    poseidon::prove(run,gates,*engine,*coins,proof); sync(); auto proved=Clock::now();
    require_verified(run,proof.data(),proof.size()); auto checked=Clock::now();
#ifdef FLASH_PASCAL
    flash_timing::report(trial,commitment_backend(),fold_backend(),ms(start,proved));
#endif
    if (trial==(warmup?-1:0)) {
      for (unsigned j=0;j<4;++j) {
        auto wrong_digest=digest; wrong_digest[j]=wrong_digest[j]+F::one(); auto wrong=plan(log_batch,wrong_digest);
        if (poseidon::verify(wrong,proof.data(),proof.size())) throw std::runtime_error("verifier accepted a different public digest");
      }
      auto damaged=proof.bytes(); damaged[damaged.size()/2]^=1;
      if (poseidon::verify(run,damaged.data(),damaged.size())) throw std::runtime_error("verifier accepted a damaged proof");
    }
    if (trial<0) continue;
    if (output && trial==int(trials)-1) save_proof(output,proof);
    std::printf("{\"protocol\":\"poseidon\",\"backend\":\"%s\",\"trace_backend\":\"%s\",\"commitment_backend\":\"%s\",\"fold_backend\":\"%s\",\"trial\":%d,\"hashes\":%zu,\"hashes_per_second\":%.6f,\"prove_ms\":%.6f,\"trace_ms\":%.6f,\"verify_ms\":%.6f,\"proof_bytes\":%zu,\"verified\":true}\n",BACKEND,TRACE_BACKEND,commitment_backend(),fold_backend(),trial,witness.len,witness.len*1000.0/ms(start,proved),ms(start,proved),ms(start,traced),ms(proved,checked),proof.size());
    std::fflush(stdout);
  }
  wipe(&seed,sizeof(seed));
}
void self_test() {
  poseidon::check_known_answers(); initialize(); unsigned cases=0;
  for (unsigned log_batch:{0u,1u,5u,10u}) {
    auto witness=benchmark_witness(log_batch); auto reference=poseidon::trace_cpu(witness); auto actual=trace(witness);
    if (actual.a!=reference.a) throw std::runtime_error("Poseidon GPU trace differs from CPU reference at log batch "+std::to_string(log_batch));
    const auto &circuit=poseidon::circuit();
    for (unsigned g=0;g<poseidon::ACTIVE_GATES;++g) {
      F left=circuit.left[g].constant,right=circuit.right[g].constant;
      for (unsigned k=0;k<poseidon::GATES;++k) {
        const F value=actual.a[2*actual.len+k*witness.len];
        left=left+circuit.left[g].terms[k]*value; right=right+circuit.right[g].terms[k]*value;
      }
      if (actual.a[g*witness.len]!=left || actual.a[actual.len+g*witness.len]!=right) throw std::runtime_error("Poseidon affine wiring differs at gate "+std::to_string(g));
    }
    ++cases;
  }
#ifdef FLASH_PASCAL
  constexpr unsigned log_batch=10,vars=log_batch+poseidon::GATE_BITS;
  auto witness=benchmark_witness(log_batch); auto gates=trace(witness); gates.a.back()=F{P-1};
  std::vector<E> point(vars);
  for (unsigned i=0;i<vars;++i) point[i]=E{{F{P-i-7},F{i+2},F{P-19*i-1}}};
  auto claim=toy_claim(point); auto summand=toy_summand();
  std::vector<std::vector<E>> maps(3,std::vector<E>(gates.len));
  for (unsigned row=0;row<3;++row) for (size_t j=0;j<gates.len;++j) maps[row][j]=gates.at(row,j);
  SumcheckCpu<E> cpu(summand,claim.vars,std::move(maps)); auto gpu=flash_pascal::inner(gates,point);
  for (unsigned round=0;round<vars;++round) {
    if (gpu->round()!=cpu.round()) throw std::runtime_error("Poseidon gate sumcheck differs at round "+std::to_string(round));
    const E challenge=point[(round+1)%vars]+E::one(); gpu->bind(challenge); cpu.bind(challenge);
  }
  if (gpu->end_values()!=cpu.end_values()) throw std::runtime_error("Poseidon final sumcheck values differ");
  constexpr unsigned rounds_checked=vars;
#else
  constexpr unsigned rounds_checked=0;
#endif
  std::printf("{\"protocol\":\"poseidon\",\"backend\":\"%s\",\"known_answers_checked\":%u,\"trace_cases_checked\":%u,\"active_gates\":%u,\"rounds_checked\":%u}\n",BACKEND,poseidon::KNOWN_ANSWER_COUNT,cases,poseidon::ACTIVE_GATES,rounds_checked);
}
// Preserve every multiplication while corrupting one internal input. The
// verifier's affine wiring argument, independent of witness validation, rejects.
void invalid_wiring(bool right) {
  constexpr unsigned log_batch = 1;
  auto witness = benchmark_witness(log_batch);
  // Use the second hash so none of the four public first-hash words changes.
  // Right-only: A=C=0 at input gate 0, so changing B preserves A*B=C and all
  // left equations. Left-only: output C has no consumers, so repairing its
  // product after changing A preserves every right equation.
  if (right) {
    witness.a[1] = F::zero();
    std::array<F, poseidon::WIDTH> state{};
    for (unsigned lane = 0; lane < 8; ++lane) state[lane] = witness.a[lane * witness.len + 1];
    const auto result = poseidon::permute(state);
    for (unsigned lane = 0; lane < 4; ++lane) witness.a[(8 + lane) * witness.len + 1] = result[lane];
  }
  auto gates = poseidon::trace_cpu(witness);
  const size_t index = (right ? 0 : poseidon::OUTPUT_GATE) * witness.len + 1;
  gates.a[(right ? gates.len : 0) + index] = gates.a[(right ? gates.len : 0) + index] + F::one();
  gates.a[2 * gates.len + index] = gates.a[index] * gates.a[gates.len + index];
  for (size_t j=0;j<gates.len;++j) if (gates.a[j]*gates.a[gates.len+j]!=gates.a[2*gates.len+j]) throw std::runtime_error("adversarial test did not preserve gate products");
  auto run=plan(log_batch,first_digest(witness)); initialize(); CoinInputs inputs;
  Digest seed=inputs.add("adversarial Poseidon wiring test",gates.a.data(),gates.a.size()).finish();
  auto coins=coins_for(seed); EngineCpu engine; Writer proof;
  std::fprintf(stderr,"adversarial_trace_products_valid=true changed_%s_wiring=true\n",right?"right":"left");
  poseidon::prove(run,gates,engine,*coins,proof); sync();
  if (poseidon::verify(run,proof.data(),proof.size())) throw std::runtime_error("verifier accepted invalid Poseidon wiring");
  std::printf("{\"protocol\":\"poseidon\",\"invalid_wiring_rejected\":true,\"side\":\"%s\"}\n",right?"right":"left");
}
}
int main(int argc,char **argv) {
  try {
    const std::string command=argc>1?argv[1]:"";
    if (command=="self-test" && argc==2) { self_test(); return 0; }
    if (command=="invalid-wiring" && argc==3) {
      const std::string side=argv[2]; if (side!="left" && side!="right") throw std::runtime_error("invalid-wiring expects left or right");
      invalid_wiring(side=="right"); return 0;
    }
    const bool benchmark=command=="benchmark" && argc==4,check=command=="verify" && argc==8,make=command=="prove" && (argc==9 || argc==10);
    if (!benchmark && !check && !make) throw std::runtime_error("usage: flash_poseidon prove LOG_BATCH D0 D1 D2 D3 WITNESS TRIALS [PROOF] | verify LOG_BATCH D0 D1 D2 D3 PROOF | benchmark LOG_BATCH TRIALS");
    const unsigned log_batch=number(argv[2],0,14,"LOG_BATCH"); std::array<F,4> digest{};
    if (!benchmark) for (unsigned j=0;j<4;++j) digest[j]=F{number(argv[3+j],0,P-1,"DIGEST_WORD")};
    if (check) verify_file(plan(log_batch,digest),argv[7]);
    else {
      const unsigned trials=number(argv[benchmark?3:8],1,1000000,"TRIALS"); auto start=Clock::now();
      auto witness=benchmark?benchmark_witness(log_batch):read_witness(log_batch,argv[7]); if (benchmark) digest=first_digest(witness);
      std::fprintf(stderr,"native_witness_prep_ms=%.6f\n",ms(start,Clock::now()));
      prove(log_batch,digest,witness,trials,benchmark || trials>1,argc==10?argv[9]:nullptr);
    }
  } catch (const std::exception &e) { std::fprintf(stderr,"flash_poseidon: %s\n",e.what()); return 1; }
}
