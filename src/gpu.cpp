#include "core.hpp"
#include "word128.hpp"
#include "driver.hpp"
#include "wide.hpp"
#include "device_source.hpp"
#include "memory_pool.hpp"
#include <algorithm>
#include <type_traits>
#include <memory>
#include <chrono>
#include <cstring>
#include <random>
#include <map>
#include <atomic>
#include <iostream>
#include <iterator>
namespace gnfs {
static_assert(sizeof(Poly)==40 && sizeof(Tile)==56 && sizeof(Entry)==32 && sizeof(Candidate)==24 && sizeof(Side)==544 && sizeof(Result)==1112 && sizeof(Options)==64 && sizeof(WideSpec)==12, "host ABI mismatch");
static U cache_hash(const char* data,size_t n){U h=14695981039346656037ULL;for(size_t i=0;i<n;i++){h^=static_cast<unsigned char>(data[i]);h*=1099511628211ULL;}return h;}
static fs::path cubin_path(int major,int minor){auto dir=std::getenv("GNFS_NVRTC_CACHE");if(!dir||!*dir||std::getenv("GNFS_NVRTC"))return {};std::string key=std::string("cuda13.0.2;std=c++17;fmad=false;ftz=false;")+std::to_string(major)+"."+std::to_string(minor)+";"+std::to_string(cache_hash(device_source,std::strlen(device_source)));return fs::path(dir)/(key+".cubin-cache");}
static std::vector<char> read_cubin(const fs::path& p){if(p.empty())return {};std::ifstream in(p,std::ios::binary);U n=0,h=0;if(!in.read(reinterpret_cast<char*>(&n),sizeof n)||!in.read(reinterpret_cast<char*>(&h),sizeof h)||!n||n>64*1024*1024)return {};std::vector<char> data(static_cast<size_t>(n));if(!in.read(data.data(),data.size())||in.peek()!=EOF||cache_hash(data.data(),data.size())!=h)return {};return data;}
static void save_cubin(const fs::path& p,const std::vector<char>& data){if(p.empty()||data.empty()||data.size()>64*1024*1024)return;try{fs::create_directories(p.parent_path());auto tmp=p;tmp+="."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+"."+std::to_string(std::random_device{}())+".tmp";std::ofstream out(tmp,std::ios::binary|std::ios::trunc);U n=data.size(),h=cache_hash(data.data(),data.size());out.write(reinterpret_cast<const char*>(&n),sizeof n);out.write(reinterpret_cast<const char*>(&h),sizeof h);out.write(data.data(),data.size());out.close();std::error_code ec;if(out)fs::rename(tmp,p,ec);fs::remove(tmp,ec);}catch(const std::exception&){/* cache is an optional optimization */}}
std::vector<char> compile_device_code(int major,int minor,bool cache){auto started=std::chrono::steady_clock::now();auto path=cache?cubin_path(major,minor):fs::path{};auto cached=read_cubin(path);if(!cached.empty()){std::cerr<<log_stamp()<<"nvrtc cache=hit compile_seconds=0 setup_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";return cached;}
 const auto rtc_path=fs::canonical(nvrtc_path());
#ifdef _WIN32
 // NVRTC loads builtins by name later, inside nvrtcCompileProgram. Loading
 // NVRTC with LOAD_WITH_ALTERED_SEARCH_PATH alone does not cover that call.
 // Pin the matching builtins DLL from the same Bazel repository for the
 // entire compilation, including destruction of the NVRTC program.
 const auto builtins_path=rtc_path.parent_path()/L"nvrtc-builtins64_130.dll";
 if(!fs::is_regular_file(builtins_path))
     throw std::runtime_error("NVRTC builtins runfile missing: "+builtins_path.string());
 Library builtins(builtins_path,true);
 Library rtc(rtc_path,true);
#else
 // NVRTC dlopens libnvrtc-builtins.so.13.0 by soname inside nvrtcCompileProgram.
 // Pin the matching builtins DSO from the same Bazel repository first so glibc
 // resolves the already-loaded DT_SONAME without requiring LD_LIBRARY_PATH.
 const auto builtins_path=rtc_path.parent_path()/"libnvrtc-builtins.so.13.0";
 if(!fs::is_regular_file(builtins_path))
     throw std::runtime_error("NVRTC builtins runfile missing: "+builtins_path.string());
 Library builtins(builtins_path,true);
 Library rtc(rtc_path,false);
#endif
#define RTC(name,signature) using name##_t=int(*)signature;auto name=rtc.sym<name##_t>(#name)
 RTC(nvrtcCreateProgram,(Handle*,const char*,const char*,int,const char* const*,const char* const*));RTC(nvrtcCompileProgram,(Handle,int,const char* const*));RTC(nvrtcGetProgramLogSize,(Handle,size_t*));RTC(nvrtcGetProgramLog,(Handle,char*));RTC(nvrtcGetCUBINSize,(Handle,size_t*));RTC(nvrtcGetCUBIN,(Handle,char*));RTC(nvrtcDestroyProgram,(Handle*));
#undef RTC
 auto ok=[](int r,const char* n){if(r)throw std::runtime_error(std::string(n)+": NVRTC error "+std::to_string(r));};Handle program=nullptr;ok(nvrtcCreateProgram(&program,device_source,"gnfs_device.cu",0,nullptr,nullptr),"nvrtcCreateProgram");std::vector<char> code;
 try{std::string arch="--gpu-architecture=sm_"+std::to_string(major)+std::to_string(minor);const char* opts[]={arch.c_str(),"--std=c++17","--fmad=false","--ftz=false"};int status=nvrtcCompileProgram(program,4,opts);if(status){size_t n=0;nvrtcGetProgramLogSize(program,&n);std::vector<char> log(n+1,0);if(n)nvrtcGetProgramLog(program,log.data());throw std::runtime_error(std::string("NVRTC compilation failed: ")+log.data());}size_t n=0;ok(nvrtcGetCUBINSize(program,&n),"nvrtcGetCUBINSize");code.resize(n);ok(nvrtcGetCUBIN(program,code.data()),"nvrtcGetCUBIN");}catch(...){nvrtcDestroyProgram(&program);throw;}ok(nvrtcDestroyProgram(&program),"nvrtcDestroyProgram");
 auto compiled=std::chrono::steady_clock::now();save_cubin(path,code);std::cerr<<log_stamp()<<"nvrtc cache="<<(path.empty()?"disabled":"miss")<<" compile_seconds="<<std::chrono::duration<double>(compiled-started).count()<<" setup_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<"\n";return code;
}
static std::string dispatch_profile="auto";
void configure_gpu_dispatch(const std::string& profile){DispatchPolicy::select(profile,false);dispatch_profile=profile;}
Driver::Driver(){
 if(timing&&profile)throw std::runtime_error("GNFS_KERNEL_TIMING cannot be combined with synchronous GNFS_PROFILE");
 if(timing)if(auto v=std::getenv("GNFS_KERNEL_SAMPLE_EVERY")){std::string s(v);if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("GNFS_KERNEL_SAMPLE_EVERY must be positive");auto n=std::stoull(s);if(!n||n>UINT32_MAX)throw std::runtime_error("GNFS_KERNEL_SAMPLE_EVERY is out of range");sample_every=unsigned(n);}
 check(cuInit(0),"cuInit");int ordinal=0;if(auto v=std::getenv("GNFS_GPU_DEVICE")){std::string s(v);if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("GNFS_GPU_DEVICE must be a nonnegative integer");size_t at=0;unsigned long x=std::stoul(s,&at);if(at!=s.size()||x>INT_MAX)throw std::runtime_error("GNFS_GPU_DEVICE is out of range");ordinal=int(x);}check(cuDeviceGet(&dev,ordinal),"cuDeviceGet");int major=0,minor=0;check(cuDeviceGetAttribute(&major,75,dev),"compute major");check(cuDeviceGetAttribute(&minor,76,dev),"compute minor");
 int watchdog=0;check(cuDeviceGetAttribute(&watchdog,17,dev),"kernel execution timeout attribute");
 int mps=0;int mps_r=cuDeviceGetAttribute(&mps,115/*CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED*/,dev);
 mem_pools_supported=(mps_r==0)?mps:0;
 int sh_std=0,sh_opt=0;
 if(cuDeviceGetAttribute(&sh_std,8/*CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK*/,dev)==0&&sh_std>0)max_shared_bytes=sh_std;
 if(cuDeviceGetAttribute(&sh_opt,97/*CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN*/,dev)==0&&sh_opt>0)max_optin_shared_bytes=sh_opt;
 else max_optin_shared_bytes=max_shared_bytes;
 check(cuDeviceGetAttribute(&sm_count,16/*CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT*/,dev),"multiprocessor count");
 check(cuDeviceGetAttribute(&max_threads_per_sm,39/*CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR*/,dev),"threads per multiprocessor");
 dispatch=DispatchPolicy::select(dispatch_profile,watchdog!=0);
 if(dispatch.bounded){
  if(auto value=std::getenv("GNFS_DISPATCH_MAX_POINTS"))dispatch.set_point_limit(value);
  if(auto value=std::getenv("GNFS_DISPATCH_COF_MAX_JOBS"))dispatch.set_cof_max_jobs(value);
  if(auto value=std::getenv("GNFS_DISPATCH_WIDE_COF_MAX_JOBS"))dispatch.set_wide_cof_max_jobs(value);
  if(auto value=std::getenv("GNFS_DISPATCH_COF_BUDGET_MS"))dispatch.set_cof_time_budget_ms(value);
  if(auto value=std::getenv("GNFS_DISPATCH_COF_MAX_CHUNKS"))dispatch.set_cof_max_chunks(value);
  if(auto value=std::getenv("GNFS_DISPATCH_WIDE_CURVES"))dispatch.set_wide_cof_max_curves(value);
  if(auto value=std::getenv("GNFS_DISPATCH_WIDE_BRENT_STEPS"))dispatch.set_wide_cof_brent_steps(value);
  if(auto value=std::getenv("GNFS_DISPATCH_COF_BRENT_STEPS"))dispatch.set_cof_brent_steps(value);
  if(auto value=std::getenv("GNFS_DISPATCH_FK_MAX_TASKS"))dispatch.set_fk_max_tasks(value);
  // Issue #90: Do not force per-launch event timing in default bounded runs; keep
  // full event timing opt-in via GNFS_KERNEL_TIMING=1 (requiring sample_every=1).
  if(timing&&sample_every!=1)throw std::runtime_error("bounded dispatch requires GNFS_KERNEL_SAMPLE_EVERY=1");
 }
 const char* cof_mode=!dispatch.bounded?"gpu":(dispatch.gpu_cofactor_enabled()?"gpu-bounded":"cpu");
 std::cerr<<log_stamp()<<"gpu_dispatch profile="<<(dispatch.bounded?"bounded":"throughput")<<" watchdog="<<watchdog<<" point_limit="<<dispatch.point_limit()<<" observed_limit_ms="<<dispatch.observed_limit_ms()<<" timing="<<(timing?"full":"guarded")<<" cofactor="<<cof_mode<<" cof_max_jobs="<<dispatch.cof_max_jobs<<" wide_cof_max_jobs="<<dispatch.wide_cof_max_jobs<<" cof_budget_ms="<<dispatch.cof_time_budget_ms<<" cof_max_chunks="<<dispatch.cof_max_chunks<<" wide_curves="<<dispatch.wide_cof_max_curves<<" wide_brent_steps="<<dispatch.wide_cof_brent_steps<<" fk_max_tasks="<<dispatch.fk_max_tasks<<" max_dynamic_shared="<<max_dynamic_shared_bytes()<<"\n";
 auto code=compile_device_code(major,minor,true);
 check(cuDevicePrimaryCtxRetain(&ctx,dev),"cuDevicePrimaryCtxRetain");try{check(cuCtxSetCurrent(ctx),"cuCtxSetCurrent");int status=cuModuleLoadData(&module,code.data());if(status){auto fresh=compile_device_code(major,minor,false);check(cuModuleLoadData(&module,fresh.data()),"cuModuleLoadData fresh");save_cubin(cubin_path(major,minor),fresh);}int fmax=0;if(cuFuncGetAttribute(&fmax,0,function("cof_coop"))==0&&fmax>0)cof_coop_max_threads=fmax;}catch(...){cuDevicePrimaryCtxRelease_v2(dev);ctx=nullptr;throw;}
}
static Driver& driver(){static Driver d;return d;}
#define CK(x) driver().check(driver().x,#x)
// Pool reuse across streams and eviction require completed CUDA events.
// Ledger (#44): relaxed counters only, no synchronization. requested = bytes asked by Dev,
// bucket = rounded blocks handed out, cached = blocks in the free lists,
// reserved = bucket + cached (device memory held by cuMemAlloc).
struct Ledger{std::atomic<U> requested{0},requested_peak{0},bucket{0},bucket_peak{0},cached{0},reserved{0},reserved_peak{0},allocs{0},hits{0},trims{0},h2d{0},d2h{0};
 static void up(std::atomic<U>& x,std::atomic<U>& peak,U n){U v=x.fetch_add(n,std::memory_order_relaxed)+n,p=peak.load(std::memory_order_relaxed);while(v>p&&!peak.compare_exchange_weak(p,v,std::memory_order_relaxed)){}}
 static void down(std::atomic<U>& x,U n){x.fetch_sub(n,std::memory_order_relaxed);}};
struct SharingStats{std::atomic<U> hits{0},builds{0},bypass{0},wait_ns{0},live{0},peak{0},raw_builds{0},generated_roots{0},resident_calls{0},resident_wait_ns{0},resident_hold_ns{0};};
static SharingStats& sharing_stats(){static SharingStats s;return s;}
struct CompactionStats{
 std::atomic<U> filtered{0},kept{0},res_uncompressed{0},res_compressed{0},pre_peak{0},post_peak{0},overlap_peak{0},overlap_ns_total{0},overlap_ns_max{0},compacted_tiles{0},uncompacted_tiles{0};
 static void peak(std::atomic<U>& p,U v){U cur=p.load(std::memory_order_relaxed);while(v>cur&&!p.compare_exchange_weak(cur,v,std::memory_order_relaxed)){}}
};
static CompactionStats& compaction_stats(){static CompactionStats s;return s;}
static Ledger& ledger(){static Ledger l;return l;}
struct PoolBackend {
 using Ptr=CUdeviceptr;using Stream=Handle;using Event=Handle;
 bool allocate(Ptr& p,size_t n){int r=driver().cuMemAlloc_v2(&p,n);if(r!=2)driver().check(r,"cuMemAlloc_v2");return !r;}
 void free(Ptr p){CK(cuMemFree_v2(p));}
 Event create(){Event e=nullptr;CK(cuEventCreate(&e,2/*DISABLE_TIMING*/));return e;}
 void destroy(Event e){driver().cuEventDestroy_v2(e);}
 bool record(Event e,Stream s) noexcept{return driver().cuEventRecord(e,s)==0;}
 bool complete(Event e){int r=driver().cuEventQuery(e);if(r==600)return false;driver().check(r,"pool cuEventQuery");return true;}
 [[noreturn]] void exhausted(const char* message){throw CudaError(2,message);}
};
enum class PoolMode { Event, Async, Legacy };
static PoolMode parse_pool_mode(){
 const char* v=std::getenv("GNFS_GPU_POOL_MODE");
 if(!v||!*v||std::strcmp(v,"event")==0)return PoolMode::Event;
 if(std::strcmp(v,"async")==0)return PoolMode::Async;
 if(std::strcmp(v,"legacy")==0)return PoolMode::Legacy;
 throw std::runtime_error(std::string("unknown GNFS_GPU_POOL_MODE: ")+v+" (expected event, async, or legacy)");
}
static const char* pool_mode_name(PoolMode m){
 switch(m){case PoolMode::Event:return "event";case PoolMode::Async:return "async";case PoolMode::Legacy:return "legacy";}
 return "event";
}
static size_t pool_cache_cap(size_t budget,PoolMode mode){
 constexpr size_t mib=1024u*1024u;
 if(mode==PoolMode::Legacy)return budget;
 if(const char* v=std::getenv("GNFS_GPU_CACHE_LIMIT_MIB")){
  std::string s(v);
  if(!s.empty()){
   if(s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("GNFS_GPU_CACHE_LIMIT_MIB must be a nonnegative integer");
   unsigned long long x=std::stoull(s);
   if(x>SIZE_MAX/mib)return budget;
   return std::min(budget,size_t(x)*mib);
  }
 }
 size_t adaptive=std::clamp(budget/8,size_t(256)*mib,size_t(2048)*mib);
 return std::min(budget,adaptive);
}
class AsyncDriverPool {
 struct Block {CUdeviceptr ptr;size_t size,requested;Handle stream;const char* purpose;};
 struct GroupKey {
  Handle stream;const char* purpose;
  bool operator==(const GroupKey& o)const{return stream==o.stream&&(purpose==o.purpose||std::strcmp(purpose,o.purpose)==0);}
 };
 struct GroupKeyHash {
  size_t operator()(const GroupKey& k)const{
   size_t h=std::hash<Handle>{}(k.stream)^14695981039346656037ULL;
   for(const char* p=k.purpose;*p;++p){h^=static_cast<unsigned char>(*p);h*=1099511628211ULL;}
   return h;
  }
 };
 Handle mempool=nullptr;size_t budget=0,cache_limit=0;std::mutex mutex;
 std::unordered_map<CUdeviceptr,Block> live;PoolStats stats;
 using Key=std::pair<Handle,std::string>;
 std::unordered_map<GroupKey,PoolStats,GroupKeyHash> groups;
 PoolStats& group(Handle s,const char* p){return groups[GroupKey{s,p?p:"test"}];}
 static void add_live(PoolStats& s,size_t n,size_t size){s.requested+=n;s.live+=size;s.requested_peak=std::max(s.requested_peak,s.requested);s.live_peak=std::max(s.live_peak,s.live);s.padding_peak=std::max(s.padding_peak,s.live-s.requested);}
 void trim_unlocked(){if(mempool)driver().cuMemPoolTrimTo(mempool,0);}
public:
 struct DriverPoolStats {uint64_t reserved_current=0,reserved_high=0,used_current=0,used_high=0;};
 AsyncDriverPool(size_t limit,size_t cache):budget(limit),cache_limit(std::min(limit,cache)){
  if(!limit)throw std::invalid_argument("GPU memory budget must be positive");
  auto& d=driver();
  if(!d.has_async_mempool())throw std::runtime_error("CUDA stream-ordered memory pools are not supported on this device/driver");
  d.check(d.cuDeviceGetDefaultMemPool(&mempool,d.dev),"cuDeviceGetDefaultMemPool");
  uint64_t threshold=uint64_t(cache_limit);
  d.check(d.cuMemPoolSetAttribute(mempool,4/*CU_MEMPOOL_ATTR_RELEASE_THRESHOLD*/,&threshold),"cuMemPoolSetAttribute");
 }
 // Issue #25: release pool mutex around cuMemAllocAsync/cuMemFreeAsync so concurrent
 // worker streams never serialize on driver allocation calls, and never mark work_dirty
 // on cuMemFreeAsync (eliminating spurious trailing stream sync in ~StreamLease).
 CUdeviceptr get(size_t n,Handle stream,bool,const char* purpose){
  size_t size=n?n:256;const char* tag=purpose?purpose:"test";
  {
   std::unique_lock<std::mutex> lock(mutex);
   if(size>budget||stats.reserved>budget-size){
    ++stats.budget_retries;++stats.evictions;
    lock.unlock();trim_unlocked();lock.lock();
   }
   if(size>budget||stats.reserved>budget-size)throw CudaError(2,"GPU memory budget exhausted; reduce --gpu-inflight or increase --gpu-memory-budget-mib");
   stats.reserved+=size;stats.reserved_peak=std::max(stats.reserved_peak,stats.reserved);
  }
  CUdeviceptr ptr=0;
  int r=driver().cuMemAllocAsync(&ptr,size,stream);
  if(r==2){
   {std::lock_guard<std::mutex> lock(mutex);++stats.ooms;++stats.evictions;}
   trim_unlocked();
   r=driver().cuMemAllocAsync(&ptr,size,stream);
   if(r==2){
    std::lock_guard<std::mutex> lock(mutex);stats.reserved-=size;
    throw CudaError(2,"CUDA allocation exhausted");
   }
  }
  if(r){
   std::lock_guard<std::mutex> lock(mutex);stats.reserved-=size;
   driver().check(r,"cuMemAllocAsync");
  }
  try{
   std::lock_guard<std::mutex> lock(mutex);
   live.emplace(ptr,Block{ptr,size,n,stream,tag});
   ++stats.allocs;
   auto& g=group(stream,tag);g.reserved+=size;g.reserved_peak=std::max(g.reserved_peak,g.reserved);++g.allocs;add_live(g,n,size);add_live(stats,n,size);
  }catch(...){
   {std::lock_guard<std::mutex> lock(mutex);stats.reserved-=size;}
   driver().cuMemFreeAsync(ptr,stream);throw;
  }
  return ptr;
 }
 void put(CUdeviceptr ptr,bool done=false) noexcept {
  Block b{};
  {
   std::lock_guard<std::mutex> lock(mutex);
   auto i=live.find(ptr);if(i==live.end())std::terminate();
   b=i->second;live.erase(i);
   auto& g=group(b.stream,b.purpose);g.requested-=b.requested;g.live-=b.size;g.reserved-=b.size;
   stats.requested-=b.requested;stats.live-=b.size;stats.reserved-=b.size;
  }
  Handle free_stream=(done&&current_stream())?current_stream():b.stream;
  driver().cuMemFreeAsync(ptr,free_stream);
 }
 void completed(Handle){}
 void trim(){{std::lock_guard<std::mutex> lock(mutex);++stats.evictions;}trim_unlocked();}
 PoolStats snapshot(){std::lock_guard<std::mutex> lock(mutex);return stats;}
 std::map<Key,PoolStats> breakdown(){
  std::lock_guard<std::mutex> lock(mutex);
  std::map<Key,PoolStats> out;
  for(const auto& kv:groups)out.emplace(Key{kv.first.stream,std::string(kv.first.purpose)},kv.second);
  return out;
 }
 DriverPoolStats driver_stats()const{
  DriverPoolStats ds;
  if(!mempool||!driver().cuMemPoolGetAttribute)return ds;
  auto& d=driver();
  d.cuMemPoolGetAttribute(mempool,5/*CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT*/,&ds.reserved_current);
  d.cuMemPoolGetAttribute(mempool,6/*CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH*/,&ds.reserved_high);
  d.cuMemPoolGetAttribute(mempool,7/*CU_MEMPOOL_ATTR_USED_MEM_CURRENT*/,&ds.used_current);
  d.cuMemPoolGetAttribute(mempool,8/*CU_MEMPOOL_ATTR_USED_MEM_HIGH*/,&ds.used_high);
  return ds;
 }
 size_t limit()const{return budget;}
 size_t cache_cap()const{return cache_limit;}
};
static size_t memory_budget_override=0;
void configure_gpu_memory(U bytes){if(bytes>SIZE_MAX)throw std::runtime_error("GPU memory budget exceeds address space");memory_budget_override=size_t(bytes);}
struct Pool {
 PoolBackend backend;
 PoolMode mode;
 size_t budget_bytes=0,cache_cap_bytes=0;
 std::unique_ptr<BoundedPool<PoolBackend>> bounded;
 std::unique_ptr<AsyncDriverPool> async_pool;
 Pool():mode(parse_pool_mode()){
  size_t available=0,total=0;CK(cuMemGetInfo_v2(&available,&total));
  size_t automatic=available-available/5;
  budget_bytes=memory_budget_override?std::min(memory_budget_override,automatic):automatic;
  cache_cap_bytes=pool_cache_cap(budget_bytes,mode);
  std::cerr<<log_stamp()<<"gpu_pool budget_bytes="<<budget_bytes<<" available_bytes="<<available<<" total_bytes="<<total<<" requested_budget_bytes="<<memory_budget_override<<" pool_mode="<<pool_mode_name(mode)<<" mem_pools_supported="<<driver().mem_pools_supported<<" cache_limit_bytes="<<cache_cap_bytes<<"\n";
  if(mode==PoolMode::Async){
   async_pool=std::make_unique<AsyncDriverPool>(budget_bytes,cache_cap_bytes);
  }else if(mode==PoolMode::Legacy){
   PoolPolicy legacy_policy;legacy_policy.pow2_classes=true;legacy_policy.allow_cross_stream=false;legacy_policy.trim_on_completed=false;legacy_policy.trim_on_get=false;
   bounded=std::make_unique<BoundedPool<PoolBackend>>(backend,budget_bytes,cache_cap_bytes,legacy_policy);
  }else{
   bounded=std::make_unique<BoundedPool<PoolBackend>>(backend,budget_bytes,cache_cap_bytes);
  }
 }
 static size_t bucket(size_t n);
 CUdeviceptr get(size_t bytes,bool shared=false,const char* purpose=nullptr){const char* p=purpose?purpose:current_kernel_stage();return async_pool?async_pool->get(bytes,current_stream(),shared,p):bounded->get(bytes,current_stream(),shared,p);}
 void put(CUdeviceptr p,size_t,bool done=false) noexcept{if(async_pool)async_pool->put(p,done);else bounded->put(p,done);}
 void trim(){if(async_pool)async_pool->trim();else bounded->trim();}
 void completed(){if(async_pool)async_pool->completed(current_stream());else bounded->completed(current_stream());}
 PoolStats snapshot(){return async_pool?async_pool->snapshot():bounded->snapshot();}
 std::map<std::pair<Handle,std::string>,PoolStats> breakdown(){return async_pool?async_pool->breakdown():bounded->breakdown();}
 size_t limit()const{return async_pool?async_pool->limit():bounded->limit();}
 size_t cache_cap()const{return async_pool?async_pool->cache_cap():bounded->cache_cap();}
 AsyncDriverPool::DriverPoolStats async_driver_stats()const{return async_pool?async_pool->driver_stats():AsyncDriverPool::DriverPoolStats{};}
};
static Pool& pool(){static Pool* p=new Pool;return *p;}
size_t Pool::bucket(size_t n){auto m=pool().mode;if(m==PoolMode::Legacy)return legacy_memory_class(n);if(m==PoolMode::Async)return n;return memory_class(n);}
GpuMemoryStats gpu_memory_snapshot(){
 auto s=pool().snapshot();auto& g=ledger();
 return {s.requested,s.requested_peak,s.live,s.live_peak,s.cached,s.reserved,s.reserved_peak,s.allocs,s.hits,s.evictions,g.h2d.load(),g.d2h.load()};
}
GpuMemoryStats gpu_memory_stats(){
 auto& e=sharing_stats();auto counter=[](const std::atomic<U>& x){return static_cast<unsigned long long>(x.load(std::memory_order_relaxed));};
 fprintf(stderr,"%sentry_sharing hits=%llu builds=%llu bypass=%llu lock_wait_ns=%llu live_bytes=%llu peak_bytes=%llu "
  "raw_builds=%llu generated_roots=%llu resident_lock_calls=%llu resident_wait_ns=%llu resident_hold_ns=%llu\n",
  log_stamp().c_str(),counter(e.hits),counter(e.builds),counter(e.bypass),counter(e.wait_ns),counter(e.live),counter(e.peak),
  counter(e.raw_builds),counter(e.generated_roots),counter(e.resident_calls),counter(e.resident_wait_ns),counter(e.resident_hold_ns));
 auto& c=compaction_stats();
 fprintf(stderr,"%scofactor_compaction filtered_candidates=%llu kept_candidates=%llu res_uncompressed_bytes=%llu res_compressed_bytes=%llu "
  "pre_bytes_peak=%llu post_bytes_peak=%llu overlap_bytes_peak=%llu overlap_ns_total=%llu overlap_ns_max=%llu compacted_tiles=%llu uncompacted_tiles=%llu\n",
  log_stamp().c_str(),counter(c.filtered),counter(c.kept),counter(c.res_uncompressed),counter(c.res_compressed),
  counter(c.pre_peak),counter(c.post_peak),counter(c.overlap_peak),counter(c.overlap_ns_total),counter(c.overlap_ns_max),counter(c.compacted_tiles),counter(c.uncompacted_tiles));
 auto s=pool().snapshot();auto& g=ledger();
 fprintf(stderr,"%sgpu_pool current_requested=%zu current_live_rounded=%zu current_reserved=%zu free_cached=%zu padding=%zu padding_peak=%zu cache_limit=%zu budget=%zu evictions=%zu budget_retries=%zu allocation_ooms=%zu cross_stream_hits=%zu event_queries=%zu pool_mode=%s",
  log_stamp().c_str(),s.requested,s.live,s.reserved,s.cached,s.live-s.requested,s.padding_peak,pool().cache_cap(),pool().limit(),s.evictions,s.budget_retries,s.ooms,s.cross_stream_hits,s.event_queries,pool_mode_name(pool().mode));
 if(pool().mode==PoolMode::Async){
  auto ds=pool().async_driver_stats();
  fprintf(stderr," driver_reserved_current=%llu driver_reserved_high=%llu driver_used_current=%llu driver_used_high=%llu",
   (unsigned long long)ds.reserved_current,(unsigned long long)ds.reserved_high,(unsigned long long)ds.used_current,(unsigned long long)ds.used_high);
 }
 fprintf(stderr,"\n");
 for(auto& kv:pool().breakdown()){auto& g=kv.second;
 fprintf(stderr,"%sgpu_pool_group stream=%p purpose=%s requested=%zu requested_peak=%zu live_rounded=%zu live_rounded_peak=%zu reserved=%zu reserved_peak=%zu free_cached=%zu padding=%zu padding_peak=%zu allocs=%zu cache_hits=%zu\n",log_stamp().c_str(),kv.first.first,kv.first.second.c_str(),g.requested,g.requested_peak,g.live,g.live_peak,g.reserved,g.reserved_peak,g.cached,g.live-g.requested,g.padding_peak,g.allocs,g.hits);}
 return {s.requested,s.requested_peak,s.live,s.live_peak,s.cached,s.reserved,s.reserved_peak,s.allocs,s.hits,s.evictions,g.h2d.load(),g.d2h.load()};
}
// All copies are stream-ordered on this thread's stream (never the legacy stream,
// which would not order against non-blocking streams). Host-to-device copies from
// pageable memory are staged before the call returns; get/dtoh wait for the stream.
static void dtoh_reserve(size_t bytes){if(bytes)driver().current_pinned()->reserve(bytes);}
static void dtoh_async(void* dst,CUdeviceptr src,size_t bytes){if(!bytes)return;ledger().d2h.fetch_add(bytes,std::memory_order_relaxed);auto* pb=driver().current_pinned();void* target=pb->stage(dst,bytes);int r=driver().cuMemcpyDtoHAsync_v2(target?target:dst,src,bytes,current_stream());if(r){pb->discard();driver().check(r,"cuMemcpyDtoHAsync_v2");}driver().mark_stream_dirty();}
static void dtoh(void* dst,CUdeviceptr src,size_t bytes){if(!bytes)return;dtoh_async(dst,src,bytes);driver().synchronize_stream();}
template<class T> struct Dev{CUdeviceptr p=0;size_t n;explicit Dev(size_t n_,bool shared=false,const char* purpose=nullptr):n(n_){if(n>SIZE_MAX/sizeof(T))throw std::runtime_error("device allocation size overflow");if(n)p=pool().get(n*sizeof(T),shared,purpose);}~Dev(){release();}void release(bool done=false){if(p){pool().put(p,n*sizeof(T),done);p=0;n=0;}}Dev(const Dev&)=delete;Dev(Dev&& o) noexcept:p(o.p),n(o.n){o.p=0;o.n=0;}Dev& operator=(Dev&& o) noexcept{if(this!=&o){release();p=o.p;n=o.n;o.p=0;o.n=0;}return *this;}void upload(const T* a){if(n){ledger().h2d.fetch_add(n*sizeof(T),std::memory_order_relaxed);CK(cuMemcpyHtoDAsync_v2(p,a,n*sizeof(T),current_stream()));driver().mark_stream_dirty();}}void zero(){if(n){CK(cuMemsetD8Async(p,0,n*sizeof(T),current_stream()));driver().mark_stream_dirty();}}T get(size_t i){T a;dtoh(&a,p+i*sizeof(T),sizeof(T));return a;}};
// Non-blocking streams, leased by the thread that runs one tile and returned idle.
// Shared immutable entry tables stay alive until this stream's last reader has
// completed, including early-return, chunk-split and allocation-failure paths.
static std::vector<std::shared_ptr<void>>& stream_holds(){thread_local std::vector<std::shared_ptr<void>> v;return v;}
struct StreamLease{Handle s=nullptr;
 static std::mutex& m(){static auto* x=new std::mutex;return *x;}static std::vector<Handle>& idle(){static auto* v=new std::vector<Handle>;return *v;}
 StreamLease(){{std::lock_guard<std::mutex> l(m());if(!idle().empty()){s=idle().back();idle().pop_back();}}if(!s)CK(cuStreamCreate(&s,1/*CU_STREAM_NON_BLOCKING*/));current_stream()=s;driver().attach_timer(s);}
 ~StreamLease(){bool complete=false;driver().discard_staged();try{driver().synchronize_if_dirty();complete=true;stream_holds().clear();pool().completed();}catch(...){
   // Failed synchronization cannot establish that readers are finished. Retain
   // their tables for the process lifetime rather than recycle pending memory.
   static auto* failed=new std::vector<std::shared_ptr<void>>;
   std::lock_guard<std::mutex> l(m());failed->insert(failed->end(),stream_holds().begin(),stream_holds().end());stream_holds().clear();
  }driver().detach_timer();current_stream()=nullptr;if(complete){std::lock_guard<std::mutex> l(m());idle().push_back(s);}}
 StreamLease(const StreamLease&)=delete;};
constexpr int BLOCK=128;
inline int grid(U n){return int((n+BLOCK-1)/BLOCK);}
#define K(name,n,...) driver().launch(#name,grid(n),BLOCK,__VA_ARGS__)
template<class T> void scan(CUdeviceptr in,CUdeviceptr out,V n,CUdeviceptr sum=0){if(!n)return;V blocks=V(grid(n));Dev<T> totals(blocks==1&&sum?0:blocks);driver().launch(sizeof(T)==8?"scan_block64":"scan_block32",blocks,BLOCK,in,out,blocks==1&&sum?sum:totals.p,n);if(blocks>1){Dev<T> offsets(blocks);scan<T>(totals.p,offsets.p,blocks,sum);driver().launch(sizeof(T)==8?"scan_add64":"scan_add32",blocks,BLOCK,out,offsets.p,n);}}
void gpu_bitmap_rank(CUdeviceptr bits,CUdeviceptr rank,CUdeviceptr count,unsigned nw){
 if(!nw){CK(cuMemsetD8Async(count,0,sizeof(V),current_stream()));driver().mark_stream_dirty();return;}
 V blocks=V(grid(nw));Dev<V> totals(blocks==1?0:blocks);
 driver().launch("bit_scan_block",blocks,BLOCK,bits,rank,blocks==1?count:totals.p,V(nw));
 if(blocks>1){Dev<V> offsets(blocks);scan<V>(totals.p,offsets.p,blocks,count);K(scan_add32,nw,rank,offsets.p,V(nw));}
}
// Device-resident factor base (one per side), replaced only when the host vector changes.
struct EntryContext{std::shared_ptr<const FactorBaseIdentity> identity;bool reuse=false,split=false;};
static EntryContext& entry_context(){thread_local EntryContext c;return c;}
struct Resident{const FBRoot* host=nullptr;size_t n=0;std::shared_ptr<const FactorBaseIdentity> identity;std::unique_ptr<Dev<FBRoot>> dev;V density_min=0,bucket_min=0;double density=0,bucket_density=0;}; // density: cached sum of 1/mod over roots with mod >= density_min
static std::array<Resident,2>& resident(){static auto* r=new std::array<Resident,2>;return *r;}
static std::mutex& resident_mutex(){static auto* m=new std::mutex;return *m;} // tiles in flight share the resident base
// Host lock telemetry only: no CUDA event, synchronization or ownership change.
struct ResidentLock{
 using Clock=std::chrono::steady_clock;std::unique_lock<std::mutex> lock{resident_mutex(),std::defer_lock};Clock::time_point acquired;
 ResidentLock(){auto started=Clock::now();lock.lock();acquired=Clock::now();auto& s=sharing_stats();s.resident_calls.fetch_add(1,std::memory_order_relaxed);s.resident_wait_ns.fetch_add(U(std::chrono::duration_cast<std::chrono::nanoseconds>(acquired-started).count()),std::memory_order_relaxed);}
 ~ResidentLock(){sharing_stats().resident_hold_ns.fetch_add(U(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-acquired).count()),std::memory_order_relaxed);}
};
// Entries per side: [base | extra], each sorted by modulus.  Dense congruences
// (mod < w) get one row per thread in the score pass and are resieved by trial
// division; the others are walked in row chunks.  The special-q's own root divides
// every point of its lattice: it is never walked, its weight is a constant score
// bias and q joins the trial-division list.
struct Group{V lo,hi;bool dense;bool cooperative=false;bool fk=false;V skip=UINT32_MAX;};
struct SideEntries{std::shared_ptr<Dev<DeviceEntry>> es;std::shared_ptr<Dev<ExceptionEntry>> exceptions;std::vector<Group> groups;std::shared_ptr<Dev<V>> trial,roots;std::shared_ptr<Dev<U>> recip,rrecip;V ntrial=0,nroots=0,bias=0;double density=0,bucket_density=0;}; // recip: Barrett constants floor((2^64-1)/p) of the trial primes; density: sum of 1/mod over sparse roots (expected hits per point)
static constexpr V WALK_CHUNK=64;
// Resieve output of walk/walk_fk/trial_hits/bucket_hits (layout shared with the device).
struct HitOut{CUdeviceptr bits=0,rank=0,cnt=0,off=0,primes=0,queue=0,state=0,coarse=0;V stride=0,qcap=0,hcap=0;int mode=0,wide=0;};
static_assert(sizeof(HitOut)==88,"HitOut ABI");
// Dense resieve primes: 2 tests the lattice-row congruence of each dense root with mod == p
// (dense_rows), 1 tests (a,b) against those roots (dense_hits), 0 divides the norm by each
// dense prime (trial_hits). Primes with a root the test cannot take (divisor > 1), and
// q, use trial division.

static V env_v(const char* k,V d){auto v=std::getenv(k);return v&&*v?V(std::stoul(v)):d;}
static V resieve_coord(){static V c=env_v("GNFS_RESIEVE_COORD",2);return c;}
// The fused path wins for large rows; the measured 2048-wide RSA100 region
// did not benefit and stays on the legacy path unless explicitly forced.
static bool fused_enabled(Tile t){return !std::getenv("GNFS_NO_GATHER")&&env_v("GNFS_FUSED_SIEVE",t.w>=4096);}
// Issue #14: Fused rows default to 8192-column segments (32 KiB of uint32 scores) when
// w > 12288, or 16384-column segments (64 KiB opt-in shared memory) when GNFS_FUSED_OPTIN_64K=1
// or GNFS_FUSED_SEGMENT_BITS=14 on GPUs with >= 64 KiB opt-in shared memory.
// With proven-safe 16-bit saturated scores (GNFS_FUSED_SCORE16=1), 16384 columns fit in 32 KiB.
static V segment_shift(Tile t,bool score16=false){
 V b=env_v("GNFS_FUSED_SEGMENT_BITS",0);
 if(b)return std::min<V>(b,31);
 if(score16)return U(t.w)*2<=48*1024?31:14;
 if(U(t.w)*4<=48*1024)return 31;
 if(env_v("GNFS_FUSED_OPTIN_64K",0)&&driver().max_dynamic_shared_bytes()>=65536)return U(t.w)*4<=65536?31:14;
 return 13;
}
// Issue #14: Row-band localized fused scoring & marking. Default auto-enables for large tiles
// (t.h >= 2048 && w*h >= 16M) with band height 1024 while keeping RSA-110 (4K x 2K) single-band.
static V fused_row_band(Tile t){
 if(const char* v=std::getenv("GNFS_FUSED_ROW_BAND")){
  if(*v){V b=V(std::stoul(v));return b==0||b>=t.h?t.h:b;}
 }
 if(t.h>=2048&&U(t.w)*t.h>=(U(1)<<24))return std::min<V>(t.h,1024u);
 return t.h;
}
static V coop_max(){static V c=env_v("GNFS_COOP_MAX",512);return c;} // warp-per-entry below this modulus
// Resieve (modes 1-3) uses FK above this modulus; below it the row walk is as fast.
// RSA-129: w*128 was the joint optimum of the legacy score and resieve; with the
// warp-aggregated fused bucket walk it moved to about w*32 (w=8192 and 16384).
static V fk_min(Tile t){static V f=env_v("GNFS_FK_MIN",0);return f?f:V(std::min<U>(U(t.w)*(fused_enabled(t)?32:128),UINT32_MAX));}
static SideEntries build_entries_raw(int side,Tile t,const std::vector<FBRoot>& base,const std::vector<FBRoot>& extra,CUdeviceptr error_p,bool shared=false){
 auto& r=resident()[size_t(side)];ResidentLock resident_lock;
 // A replacement waits for every stream (other tiles may still read the old base), and
 // the new upload completes before any other stream can see it.
 if(r.identity!=entry_context().identity||r.host!=base.data()||r.n!=base.size()){if(r.dev)CK(cuCtxSynchronize());r.dev=std::make_unique<Dev<FBRoot>>(base.size(),false,"resident");r.dev->upload(base.data());driver().synchronize_stream();r.host=base.data();r.n=base.size();r.identity=entry_context().identity;r.density_min=r.bucket_min=0;}
 SideEntries s;V nb=V(base.size()),nx=V(extra.size());s.es=std::make_shared<Dev<DeviceEntry>>(size_t(nb)+nx,shared);
 V capacity=V(std::min<size_t>({s.es->n,std::max<size_t>(1,s.es->n/8),std::max<V>(1,env_v("GNFS_ENTRY_EXCEPTION_CAP",256))}));s.exceptions=std::make_shared<Dev<ExceptionEntry>>(capacity,shared);
 Dev<V> count(1);count.zero();Dev<FBRoot> x(nx);if(nx)x.upload(extra.data());
 if(nb)K(make_entries,nb,r.dev->p,nb,t,s.es->p,s.exceptions->p,capacity,count.p,error_p);
 if(nx)K(make_entries,nx,x.p,nx,t,s.es->p+U(nb)*sizeof(DeviceEntry),s.exceptions->p,capacity,count.p,error_p);
 if(driver().profile){V total=count.get(0);driver().count("entry_exceptions",total);driver().count("entry_exception_fallbacks",total>capacity?total-capacity:0);}
 std::vector<V> tp,rt;U det=tile_q(t);if(side==1&&det>UINT32_MAX)s.bias+=weight(det);
 auto add=[&](const std::vector<FBRoot>& v,V offset){V nv=V(v.size()),dense=V(std::lower_bound(v.begin(),v.end(),t.w,[](const FBRoot& z,V w){return z.mod<w;})-v.begin());
  for(V i=0;i<dense;i++){tp.push_back(v[i].p);if(v[i].mod!=v[i].p||!resieve_coord())continue;if(resieve_coord()==1){rt.push_back(v[i].p);rt.push_back(v[i].r);rt.push_back(v[i].projective!=0);continue;}
   rt.push_back(v[i].p);rt.push_back(offset+i);}V fm=fk_min(t);auto density=[&]{double d=0;for(auto at=std::lower_bound(v.begin(),v.end(),fm,[](const FBRoot& z,V m){return z.mod<m;});at!=v.end();++at)d+=1.0/at->mod;return d;};
  if(&v==&base){if(r.density_min!=fm){r.density=density();r.density_min=fm;}s.density+=r.density;}else s.density+=density();
  auto bucket_density=[&]{double d=0;for(auto at=v.begin()+dense;at!=v.end();++at)d+=1.0/at->mod;return d;};
  if(&v==&base){if(r.bucket_min!=t.w){r.bucket_density=bucket_density();r.bucket_min=t.w;}s.bucket_density+=r.bucket_density;}else s.bucket_density+=bucket_density();
  std::vector<V> skip;if(det>1&&det<=UINT32_MAX){auto at=std::lower_bound(v.begin(),v.end(),V(det),[](const FBRoot& z,V m){return z.mod<m;});for(;at!=v.end()&&at->mod==det;++at){bool ok=true;Entry e=make_entry(*at,t,ok);if(ok&&e.step==1&&e.rowcoef==0){skip.push_back(V(at-v.begin()));s.bias+=e.weight;tp.push_back(e.p);}}}
  V fm_idx=V(std::lower_bound(v.begin(),v.end(),fm,[](const FBRoot& z,V m){return z.mod<m;})-v.begin());
  V fk_boundary=std::max(fm_idx,dense);
  // Issue #94: Keep the FK range unified when a single special-q root falls inside it,
  // passing its relative skip index to FK kernels instead of splitting into an under-filled group.
  V fk_skip_abs=UINT32_MAX;
  if(skip.size()==1&&skip[0]>=fk_boundary){fk_skip_abs=offset+skip[0];skip.clear();}
  V lo=0;for(V k:skip){if(k>lo)s.groups.push_back({offset+lo,offset+k,false});lo=k+1;}
  // split [lo,nv) at the dense boundary
  std::vector<Group> tmp;for(auto g:s.groups)tmp.push_back(g);s.groups.clear();tmp.push_back({offset+lo,offset+nv,false});
  V small=offset+V(std::upper_bound(v.begin(),v.end(),std::min<V>(coop_max(),t.w-1),[](V m,const FBRoot& z){return m<z.mod;})-v.begin());
  for(auto g:tmp){V a=g.lo,b=g.hi,d=offset+dense;if(a<std::min(b,small))s.groups.push_back({a,std::min(b,small),true,true});if(std::max(a,small)<std::min(b,d))s.groups.push_back({std::max(a,small),std::min(b,d),true});V f=offset+fk_boundary;if(std::max(a,d)<std::min(b,f))s.groups.push_back({std::max(a,d),std::min(b,f),false});if(std::max(a,f)<b){V flo=std::max(a,f);V fskip=(fk_skip_abs>=flo&&fk_skip_abs<b)?(fk_skip_abs-flo):UINT32_MAX;s.groups.push_back({flo,b,false,false,true,fskip});}}};
 std::vector<Group> all;add(base,0);all=s.groups;s.groups.clear();add(extra,nb);all.insert(all.end(),s.groups.begin(),s.groups.end());s.groups=all;
 std::sort(tp.begin(),tp.end());tp.erase(std::unique(tp.begin(),tp.end()),tp.end());
 V rw=resieve_coord()==1?3:2;
 if(resieve_coord()&&!rt.empty()){std::vector<V> cp;for(size_t i=0;i<rt.size();i+=rw)cp.push_back(rt[i]);std::sort(cp.begin(),cp.end());std::vector<V> rest;std::set_difference(tp.begin(),tp.end(),cp.begin(),cp.end(),std::back_inserter(rest));tp=rest;
  s.nroots=V(rt.size()/rw);s.roots=std::make_shared<Dev<V>>(size_t(s.nroots)*(rw==3?3:4),shared);
  if(rw==2){std::vector<std::pair<V,V>> pr(s.nroots);for(V i=0;i<s.nroots;i++)pr[i]={rt[2*i],rt[2*i+1]};std::stable_sort(pr.begin(),pr.end(),[](auto& x,auto& y){return x.first<y.first;});
   std::vector<V> idx(s.nroots),gs;for(V i=0;i<s.nroots;i++){idx[i]=pr[i].second;if(!i||pr[i].first!=pr[i-1].first)gs.push_back(i);}gs.push_back(s.nroots);
   Dev<V> di(idx.size()),dg(gs.size());di.upload(idx.data());dg.upload(gs.data());K(dense_prep,gs.size()-1,s.es->p,di.p,dg.p,V(gs.size()-1),t,s.roots->p);}
  else s.roots->upload(rt.data());if(rw==3){std::vector<U> rr(s.nroots);for(V i=0;i<s.nroots;i++)rr[i]=UINT64_MAX/rt[3*i];s.rrecip=std::make_shared<Dev<U>>(rr.size(),shared);s.rrecip->upload(rr.data());}}
 s.ntrial=V(tp.size());s.trial=std::make_shared<Dev<V>>(tp.size(),shared);s.trial->upload(tp.data());
 std::vector<U> rp(tp.size());for(size_t i=0;i<tp.size();i++)rp[i]=UINT64_MAX/tp[i];s.recip=std::make_shared<Dev<U>>(rp.size(),shared);s.recip->upload(rp.data());
 driver().count("entry_builds",1);driver().count("entry_generated",U(nb)+nx);
 driver().count("entry_requested_bytes",U(s.es->n)*sizeof(DeviceEntry)+U(s.exceptions->n)*sizeof(ExceptionEntry));
 driver().count("entry_rounded_bytes",(s.es->n?Pool::bucket(s.es->n*sizeof(DeviceEntry)):0)+(s.exceptions->n?Pool::bucket(s.exceptions->n*sizeof(ExceptionEntry)):0));
 if(driver().profile&&s.es->n){Dev<V> normals(1);normals.zero();K(entry_stats,s.es->n,s.es->p,V(s.es->n),normals.p);driver().count("entry_normal",normals.get(0));}
 sharing_stats().raw_builds.fetch_add(1,std::memory_order_relaxed);sharing_stats().generated_roots.fetch_add(U(nb)+nx,std::memory_order_relaxed);
 return s;}
// Only executing stream leases retain tables: the index owns weak references.
// No completed-q LRU or persistent device cache. Width-dependent dense row origins
// are private to each tile; the full basis, job identity and extra roots form the key.
struct EntryRecord{
 std::shared_ptr<const FactorBaseIdentity> identity;
 SideEntries data;Dev<V> error{1,true};Handle ready=nullptr;U bytes=0;bool published=false;
 ~EntryRecord(){
  // A published record's last owner is dropped only after every reader completed.
  // Return these blocks to a dedicated cross-stream pool. Unpublished failures
  // still use the producer's stream-ordered pool and cannot race future readers.
  if(published){data.es->release(true);data.exceptions->release(true);data.trial->release(true);data.recip->release(true);if(data.roots)data.roots->release(true);if(data.rrecip)data.rrecip->release(true);error.release(true);}
  if(ready)driver().cuEventDestroy_v2(ready);if(bytes)Ledger::down(sharing_stats().live,bytes);
 }
};
struct EntrySharing{
 std::mutex mutex;std::map<std::vector<U>,std::weak_ptr<EntryRecord>> live;
};
static EntrySharing& entry_sharing(){static auto* c=new EntrySharing;return *c;}
static SideEntries build_entries(int side,Tile t,const std::vector<FBRoot>& base,const std::vector<FBRoot>& extra,CUdeviceptr error_p){
 auto& ctx=entry_context();auto& stats=sharing_stats();
 // No publication/event overhead if a basis cannot recur, unless internally split.
 if(!env_v("GNFS_ENTRY_SHARING",1)||(!ctx.reuse&&!ctx.split)){stats.bypass.fetch_add(1,std::memory_order_relaxed);return build_entries_raw(side,t,base,extra,error_p);}
 std::vector<U> key{U(reinterpret_cast<uintptr_t>(ctx.identity.get())),U(side),U(reinterpret_cast<uintptr_t>(base.data())),U(base.size()),U(t.a0),U(t.a1),U(t.b0),U(t.b1),t.w};
 for(auto z:extra){key.push_back(z.p);key.push_back(z.mod);key.push_back(z.r);key.push_back(z.projective);}
 auto& cache=entry_sharing();auto started=std::chrono::steady_clock::now();std::unique_lock<std::mutex> lock(cache.mutex);
 stats.wait_ns.fetch_add(U(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count()),std::memory_order_relaxed);
 for(auto i=cache.live.begin();i!=cache.live.end();)if(i->second.expired())i=cache.live.erase(i);else ++i;
 std::shared_ptr<EntryRecord> record;
 auto found=cache.live.find(key);if(found!=cache.live.end())record=found->second.lock();
 if(record)stats.hits.fetch_add(1,std::memory_order_relaxed);
 else{
  stats.builds.fetch_add(1,std::memory_order_relaxed);record=std::make_shared<EntryRecord>();record->identity=ctx.identity;record->error.zero();
  Tile origin=t;origin.lo=origin.j0=0;record->data=build_entries_raw(side,origin,base,extra,record->error.p,true);
  auto rounded=[](size_t n,size_t element){return n?U(Pool::bucket(n*element)):U(0);};auto& s=record->data;
  record->bytes=rounded(s.es->n,sizeof(DeviceEntry))+rounded(s.exceptions->n,sizeof(ExceptionEntry))+rounded(s.trial->n,4)+rounded(s.recip->n,8)+rounded(s.roots?s.roots->n:0,4)+rounded(s.rrecip?s.rrecip->n:0,8)+256;
  Ledger::up(stats.live,stats.peak,record->bytes);
  CK(cuEventCreate(&record->ready,2));CK(cuEventRecord(record->ready,current_stream()));cache.live[key]=record;
 }
 auto& holds=stream_holds();auto held=std::find(holds.begin(),holds.end(),record);if(held!=holds.end())holds.erase(held);holds.push_back(record);record->published=true;lock.unlock();
 // Keep each reader's reference through its checked completion, on all exit paths.
 CK(cuStreamWaitEvent(current_stream(),record->ready,0));driver().mark_stream_dirty();
 SideEntries out=record->data;V nr=resieve_coord()==2?out.nroots:0;
 if(nr)out.roots=std::make_shared<Dev<V>>(size_t(nr)*4);
 K(entry_tile,std::max<V>(nr,1),nr,record->data.roots?record->data.roots->p:CUdeviceptr(0),nr?out.roots->p:CUdeviceptr(0),t,record->error.p,error_p);
 return out;
}
static void walk_all(const SideEntries& s,Tile t,CUdeviceptr score,HitOut h){
 int mode=h.mode;
 const bool tile_fk_ok=t.lo<=0&&t.lo>-I(t.w)&&t.j0>=0;
 const V fk_rcap=2048;
 std::unique_ptr<Dev<V>> fk_rare,fk_nrare;
 for(auto g:s.groups){if(g.lo==g.hi||(mode!=0&&g.dense))continue;V ne=g.hi-g.lo,chunk=g.dense?1:WALK_CHUNK;U tasks=U(ne)*((t.h+chunk-1)/chunk);CUdeviceptr es=s.es->p+U(g.lo)*sizeof(DeviceEntry);
  if(mode==0&&g.cooperative){for(U base=0;base<tasks;){U count=std::min<U>(tasks-base,U(1)<<19);K(walk_small,count*32,es,ne,t,base,count,score);base+=count;}continue;}
  std::chrono::steady_clock::time_point t0;if(driver().profile)t0=std::chrono::steady_clock::now();
  if(g.fk){
   U fk_cap=driver().dispatch.fk_task_chunk_size(U(1)<<24);
   if(tile_fk_ok){
    if(!fk_rare){fk_rare=std::make_unique<Dev<V>>(fk_rcap);fk_nrare=std::make_unique<Dev<V>>(1);}
    fk_nrare->zero();
    for(U base=0;base<ne;){U count=std::min<U>(U(ne)-base,fk_cap);K(walk_fk_fast,count,es,ne,g.skip,t,base,count,score,h,fk_rare->p,fk_rcap,fk_nrare->p);base+=count;}
    U rtasks=U(fk_rcap)*((t.h+31)/32);
    for(U base=0;base<rtasks;){U count=std::min<U>(rtasks-base,fk_cap);K(walk_fk_rare,count,es,t,fk_rare->p,fk_rcap,fk_nrare->p,base,count,score,h);base+=count;}
   }else{
    U n=U(ne)*((t.h+63)/64);for(U base=0;base<n;){U count=std::min<U>(n-base,fk_cap);K(walk_fk,count,es,ne,g.skip,t,base,count,score,h);base+=count;}
   }
  }
  // Bounded launches keep each kernel far below display-driver watchdog limits.
  else{U walk_cap=driver().dispatch.fk_task_chunk_size(U(1)<<24);for(U base=0;base<tasks;){U count=std::min<U>(tasks-base,walk_cap);K(walk,count,es,ne,t,chunk,base,count,score,h);base+=count;}}
  if(driver().profile){auto& p=driver().profile_time["walk mode="+std::to_string(mode)+(g.dense?" dense":g.fk?" fk":" sparse")];p.first+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();p.second++;}}}
// Threads per cooperative cofactor block: every resident thread of the GPU divided
// among the m jobs, capped at 512 (matching __launch_bounds__(512,2) -> <=64 regs/thread, Issue #92).
// Issue #25: reads cached device attributes from Driver without per-launch CUDA queries.
static V coop_threads(V m){auto& d=driver();
 U want=U(d.sm_count)*U(d.max_threads_per_sm)/std::max<V>(m,1);want=std::min<U>(want,std::min<U>(U(d.cof_coop_max_threads),512u));want=want/32*32;return V(std::max<U>(want,32));}
// Mode-0 score of one side: bucketed sparse hits plus a shared-memory row sieve.
// Falls back to walk_all when a row does not fit in 48 KB of shared memory.
static void score_side(const SideEntries& s,Tile t,CUdeviceptr score){
 if(U(t.w)*4>48*1024||std::getenv("GNFS_NO_GATHER")){walk_all(s,t,score,HitOut{});return;}
 std::chrono::steady_clock::time_point t0;if(driver().profile)t0=std::chrono::steady_clock::now();
 V cap=V(std::min<double>(double(t.w)*s.density*1.25+256,double(t.w)));Dev<V> buckets(size_t(t.h)*cap),bcount(t.h);bcount.zero();
 std::vector<V> ranges;for(auto g:s.groups){if(g.lo==g.hi)continue;if(g.dense){ranges.push_back(g.lo);ranges.push_back(g.hi);ranges.push_back(g.cooperative);continue;}
  V ne=g.hi-g.lo;CUdeviceptr es=s.es->p+U(g.lo)*sizeof(DeviceEntry);U fk_cap=driver().dispatch.fk_task_chunk_size(U(1)<<24);if(!g.fk){U tasks=U(ne)*((t.h+WALK_CHUNK-1)/WALK_CHUNK);for(U base=0;base<tasks;){U count=std::min<U>(tasks-base,fk_cap);K(walk,count,es,ne,t,WALK_CHUNK,base,count,score,HitOut{});base+=count;}continue;}
  U n=U(ne)*((t.h+63)/64);for(U base=0;base<n;){U count=std::min<U>(n-base,fk_cap);K(fk_scatter,count,es,ne,g.skip,t,base,count,buckets.p,bcount.p,cap,score);base+=count;}}
 Dev<V> rg(ranges.size());rg.upload(ranges.data());
 driver().launch_shared("row_sieve",t.h,256,t.w*4,s.es->p,rg.p,V(ranges.size()/3),t,buckets.p,bcount.p,cap,score);
 if(driver().profile){auto& p=driver().profile_time["score_side"];p.first+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();p.second++;}}
// Side-0 fused buckets with the prime of every record (hp/hs): side 0 only stores hits
// at side-1 survivors, so the side-0 resieve scans them instead of walking its roots.
struct Captured{Dev<V> buckets,bcount,boff,spill,state,hp,hs;V keys,nseg,shift,cap,scap;bool packed=false;
 Captured(V keys_,V nseg_,V shift_,V cap_,V scap_,V nstate,bool primes):buckets(size_t(keys_)*cap_),bcount(keys_),boff(0),spill(2*size_t(scap_)),state(nstate),hp(primes?size_t(keys_)*cap_:0),hs(primes?scap_:0),keys(keys_),nseg(nseg_),shift(shift_),cap(cap_),scap(scap_),packed(false){}
 Captured(V keys_,V nseg_,V shift_,Dev<V>&& boff_,Dev<V>&& buckets_,Dev<V>&& hp_):buckets(std::move(buckets_)),bcount(0),boff(std::move(boff_)),spill(0),state(0),hp(std::move(hp_)),hs(0),keys(keys_),nseg(nseg_),shift(shift_),cap(0),scap(0),packed(true){}
};
static bool resieve_buckets(){static bool b=env_v("GNFS_RESIEVE_BUCKETS",1)!=0;return b;}
static V fused_threads(const char* name){
 thread_local std::array<std::pair<const char*,V>,8> tls{};
 for(const auto& e:tls)if(e.first&&(e.first==name||std::strcmp(e.first,name)==0))return e.second;
 static std::mutex mu;static std::unordered_map<std::string,V> cache;
 V max_t=0;
 {std::lock_guard<std::mutex> l(mu);auto it=cache.find(name);if(it!=cache.end())max_t=it->second;}
 if(!max_t){int m=0;auto& d=driver();d.check(d.cuFuncGetAttribute(&m,0,d.function(name)),name);max_t=V(m);std::lock_guard<std::mutex> l(mu);cache[name]=max_t;}
 V out=std::max<V>(32,std::min(env_v("GNFS_FUSED_THREADS",512),max_t)/32*32);
 for(auto& e:tls)if(!e.first){e={name,out};break;}
 return out;
}
static const char* exact_side_list_dev_kernel(V L){
 if(L<=4)return "exact_side_list_dev_4";
 if(L<=8)return "exact_side_list_dev_8";
 if(L<=16)return "exact_side_list_dev_16";
 return "exact_side_list_dev";
}
static const char* wide_pack_kernel(V R0,V R1){
 if(R0<=4&&R1<=8)return "wide_pack_4_8";
 if(R0<=4&&R1<=16)return "wide_pack_4_16";
 if(R0<=8&&R1<=16)return "wide_pack_8_16";
 return "wide_pack";
}
// All sparse hits are bucketed, so a row segment can finish both scoring and the
// conservative norm test without a global per-point score array. Proven side 1
// marks gate side 0's bucket writes and norm work. Issue #14 adds row-band
// localization (reusing band-sized gate/bucket/list buffers across bands),
// 2-pass packed buckets & local band overflow rescue, 64 KiB opt-in shared memory,
// and runtime-proven saturated 16-bit shared-memory scores.
static bool fused_mark(Tile t,WideSpec sp,const std::array<SideEntries,2>& ent,CUdeviceptr co,CUdeviceptr signs,CUdeviceptr dc,CUdeviceptr fc,U margin0,U margin1,int shift0,int shift1,int coeff_shift0,int coeff_shift1,CUdeviceptr bits,CUdeviceptr error,std::unique_ptr<Captured>& captured,std::unique_ptr<Dev<V>>& rank,V& nc,V& err,bool& ranked){
 if(!fused_enabled(t))return false;
 const V R0=spec_limbs(sp,0),R1=spec_limbs(sp,1);
 // Runtime proof check for 16-bit saturated scores: every non-overflowing norm on side s
 // has floor(log2|norm|) <= 32*R_s - 1, so threshold 44*wfloorbits <= 44*(32*max(R0,R1)-1).
 // When this upper bound <= 65535 and bias + 65535 fits uint32, saturating sh[x] at 65535
 // is provably predicate-identical to 32-bit scoring for every point in the tile.
 const U max_thresh=44ULL*(32ULL*std::max(R0,R1)-1ULL);
 const bool want_score16=env_v("GNFS_FUSED_SCORE16",0)!=0;
 const bool use_score16=want_score16&&max_thresh<=65535ULL&&ent[0].bias<=(UINT32_MAX-65535u)&&ent[1].bias<=(UINT32_MAX-65535u);
 if(want_score16&&!use_score16)driver().count("fused_score16_rejected",1);
 const bool packed_mode=env_v("GNFS_FUSED_PACKED_BUCKET",0)!=0;
 const bool local_rescue=env_v("GNFS_FUSED_LOCAL_RESCUE",1)!=0;
 const V n=t.w*t.h,nw=V((U(n)+31)/32);
 const V shift=segment_shift(t,use_score16);
 const V seg=V(std::min<U>(t.w,U(1)<<shift));
 const V nseg=V((U(t.w)+seg-1)/seg);
 const V shared_bytes=use_score16?((seg+1)/2)*4u:seg*4u;
 if(shared_bytes>driver().max_dynamic_shared_bytes()||seg>(1u<<21))return false;
 const V band_h=fused_row_band(t);
 const V num_bands=(t.h+band_h-1)/band_h;
 const V max_keys=band_h*nseg;
 const V band_points=band_h*t.w;
 const V band_nw=V((U(band_points)+31)/32);
 V capacity=env_v("GNFS_FUSED_LIST_CAP",std::max<V>(band_points/16,1024));
 capacity=std::max<V>(1,std::min(capacity,band_points));
 const V scap=std::max<V>(1,env_v("GNFS_FUSED_SPILL_CAP",V(std::min<U>(U(8)*t.w,U(1)<<22))));
 const V base_rcap=2048;
 auto fk_sub_splits=[](V,V)->V{
  V ov=env_v("GNFS_FK_SUB_SPLITS",0);
  return ov?std::min<V>(ov,8u):1u;
 };
 auto rpm_kernel=[&](bool packed){
  if(packed)return use_score16?"row_pre_mark_packed_s16":"row_pre_mark_packed";
  return use_score16?"row_pre_mark_s16":"row_pre_mark";
 };
 // Precompute and upload dense ranges once per tile (reused across all bands).
 std::array<std::unique_ptr<Dev<V>>,2> ranges_dev;
 std::array<V,2> nranges{0,0},ngroups{0,0};
 for(int side=0;side<2;side++){
  std::vector<V> ranges;
  for(auto g:ent[side].groups){
   if(g.lo==g.hi)continue;
   if(g.dense){ranges.push_back(g.lo);ranges.push_back(g.hi);ranges.push_back(g.cooperative);}
   else if(g.fk)++ngroups[side];
  }
  nranges[side]=V(ranges.size()/3);
  ranges_dev[side]=std::make_unique<Dev<V>>(ranges.size());
  if(!ranges.empty())ranges_dev[side]->upload(ranges.data());
 }
 auto side_bucket_cap=[&](int side){
  double fraction=side?1.0:1.0/32;
  V cap=std::max<V>(1,V(std::min<double>(seg,double(seg)*ent[side].bucket_density*fraction*1.25+256)));
  return std::min<V>(seg,std::max<V>(1,env_v("GNFS_FUSED_BUCKET_CAP",cap)));
 };
 // 2-pass packed bucket helper (used both for GNFS_FUSED_PACKED_BUCKET=1 and local band rescue).
 auto run_packed_side=[&](int side,V row_lo,V bh,CUdeviceptr gate_p,CUdeviceptr pos_p,CUdeviceptr sc_p,Dev<V>& bcount_buf,std::unique_ptr<Captured>* cap_out,bool& list_overflow)->bool{
  const auto& e=ent[side];
  const V bkeys=bh*nseg,bnch=(bh+63)/64,brnch=(bh+31)/32,ng=ngroups[side];
  const CUdeviceptr mask=side?CUdeviceptr(0):gate_p;
  const V first=side?2:0,degree=side?sp.degree:1;
  V rcap=base_rcap;
  for(int attempt=0;attempt<2;attempt++){
   Dev<V> boff(bkeys+1),state(3+ng),rare(size_t(rcap)*ng);
   bcount_buf.zero();state.zero();
   auto walk_count=[&](CUdeviceptr es,V ne,V skip_id,V sub_sp,int kind,U tasks,CUdeviceptr list,CUdeviceptr nlist){
    U cap_t=driver().dispatch.fk_task_chunk_size(U(1)<<24);
    for(U base=0;base<tasks;){U amount=std::min<U>(tasks-base,cap_t);
     if(kind==1)driver().launch("bucket_walk_fk_count",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,skip_id,sub_sp,t,row_lo,bh,base,amount,mask,bcount_buf.p,nseg,shift,list,rcap,nlist,state.p);
     else driver().launch("bucket_walk_count",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,t,row_lo,bh,base,amount,kind,mask,bcount_buf.p,nseg,shift,list,rcap,nlist,state.p);
     base+=amount;}
   };
   V fkg=0;
   for(auto g:e.groups){
    if(g.lo==g.hi||g.dense)continue;
    V ne=g.hi-g.lo;CUdeviceptr es=e.es->p+U(g.lo)*sizeof(DeviceEntry);
    if(!g.fk){walk_count(es,ne,UINT32_MAX,1,0,U((ne+31)/32)*32*bnch,0,0);continue;}
    CUdeviceptr list=rare.p+U(fkg)*rcap*sizeof(V),nlist=state.p+U(3+fkg)*sizeof(V);fkg++;
    V sp_sub=fk_sub_splits(ne,bh);
    walk_count(es,ne,g.skip,sp_sub,1,U(ne)*sp_sub,list,nlist);walk_count(es,ne,UINT32_MAX,1,2,U(rcap)*brnch,list,nlist);
   }
   driver().count("fused_root_walks",1);
   scan<V>(bcount_buf.p,boff.p,bkeys+1);
   std::vector<V> st(3+ng,0);V total_hits=0;
   dtoh_async(st.data(),state.p,st.size()*sizeof(V));
   dtoh_async(&total_hits,boff.p+U(bkeys)*sizeof(V),sizeof(V));
   driver().synchronize_stream();
   if(st[0]){
    if(attempt==0&&(st[0]&2u)){
     V max_r=0;for(V g=0;g<ng;g++)max_r=std::max(max_r,st[3+g]);
     if(max_r>rcap&&max_r<=65536){rcap=max_r;continue;}
    }
    return false;
   }
   bool capture_primes=cap_out!=nullptr&&!side&&resieve_buckets();
   Dev<V> packed_buckets(total_hits),packed_hp(capture_primes?total_hits:0);
   if(total_hits){
    bcount_buf.zero();
    auto walk_emit=[&](CUdeviceptr es,V ne,V skip_id,V sub_sp,int kind,U tasks,CUdeviceptr list,CUdeviceptr nlist){
     U cap_t=driver().dispatch.fk_task_chunk_size(U(1)<<24);
     for(U base=0;base<tasks;){U amount=std::min<U>(tasks-base,cap_t);
      if(kind==1)driver().launch("bucket_walk_fk_emit",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,skip_id,sub_sp,t,row_lo,bh,base,amount,mask,boff.p,packed_buckets.p,bcount_buf.p,nseg,shift,list,rcap,nlist,packed_hp.p);
      else driver().launch("bucket_walk_emit",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,t,row_lo,bh,base,amount,kind,mask,boff.p,packed_buckets.p,bcount_buf.p,nseg,shift,list,rcap,nlist,packed_hp.p);
      base+=amount;}
    };
    fkg=0;
    for(auto g:e.groups){
     if(g.lo==g.hi||g.dense)continue;
     V ne=g.hi-g.lo;CUdeviceptr es=e.es->p+U(g.lo)*sizeof(DeviceEntry);
     if(!g.fk){walk_emit(es,ne,UINT32_MAX,1,0,U((ne+31)/32)*32*bnch,0,0);continue;}
     CUdeviceptr list=rare.p+U(fkg)*rcap*sizeof(V),nlist=state.p+U(3+fkg)*sizeof(V);fkg++;
     V sp_sub=fk_sub_splits(ne,bh);
     walk_emit(es,ne,g.skip,sp_sub,1,U(ne)*sp_sub,list,nlist);walk_emit(es,ne,UINT32_MAX,1,2,U(rcap)*brnch,list,nlist);
    }
    driver().count("fused_root_walks",1);
   }
   const char* kname=rpm_kernel(true);
   U smargin=side?margin1:margin0;
   driver().launch_shared(kname,bkeys,fused_threads(kname),shared_bytes,e.es->p,ranges_dev[side]->p,nranges[side],t,row_lo,nseg,shift,packed_buckets.p,boff.p,V(0),CUdeviceptr(0),V(0),mask,state.p,dc+U(first)*sizeof(double),fc+U(first)*sizeof(float),degree,e.bias,smargin,side?shift1:shift0,side?coeff_shift1:coeff_shift0,pos_p,sc_p,capacity,side?gate_p:CUdeviceptr(0));
   V amount=state.get(2);
   U rare_n=0;for(V g=0;g<ng;g++)rare_n+=st[3+g];
   driver().count(side?"fused_bucket_records1":"fused_bucket_records0",total_hits);
   driver().count(side?"fused_bucket_slots1":"fused_bucket_slots0",total_hits);
   driver().count(side?"fused_bucket_stored1":"fused_bucket_stored0",total_hits);
   driver().count(side?"fused_rare1":"fused_rare0",rare_n);
   driver().count(side?"fused_side1_uncertain":"fused_side0_kept",amount);
   if(amount>capacity){list_overflow=true;return false;}
   if(amount)K(exact_side_list,amount,amount,pos_p,sc_p,t,sp,co+(side?U(2)*R0*sizeof(V):0),signs+U(first)*sizeof(V),degree,e.bias,smargin,side==0,side?row_lo*t.w:V(0),side?gate_p:bits,error);
   if(capture_primes)*cap_out=std::make_unique<Captured>(bkeys,nseg,shift,std::move(boff),std::move(packed_buckets),std::move(packed_hp));
   return true;
  }
  return false;
 };
 auto record_success_counts=[&](){
  driver().count("fused_row_bands",num_bands);
  if(packed_mode)driver().count("fused_packed_tiles",1);
  if(use_score16)driver().count("fused_score16_tiles",1);
  if(shared_bytes>48*1024)driver().count("fused_optin_64k_tiles",1);
  driver().count("fused_tiles",1);
 };
 // Mode A: 2-pass packed bucket mode (zero fixed-stride slot waste, zero spill).
 if(packed_mode){
  Dev<V> gate(band_nw),positions(capacity),scores(capacity),bcount_buf(max_keys+1);
  for(V b=0;b<num_bands;b++){
   V row_lo=b*band_h,bh=std::min<V>(band_h,t.h-row_lo);
   gate.zero();
   for(int side:{1,0}){
    bool list_ov=false;
    if(!run_packed_side(side,row_lo,bh,gate.p,positions.p,scores.p,bcount_buf,(!side&&num_bands==1)?&captured:nullptr,list_ov)){
     driver().count(list_ov?"fused_list_fallback":"fused_bucket_fallback",1);
     return false;
    }
   }
  }
  record_success_counts();return true;
 }
 const V cap1=side_bucket_cap(1),cap0=side_bucket_cap(0);
 const char* fixed_rpm=rpm_kernel(false);
 const V fixed_threads=fused_threads(fixed_rpm);
 // Issue #94 Layer 2B: 2-stage SMEM coarse-bin aggregation for Side 1 ungated FK walks.
 const V max_ncoarse=(max_keys+31u)>>5;
 const double expected_s1_fk=double(band_points)*ent[1].density;
 const V coarse_cap=max_ncoarse?V(std::max<double>(expected_s1_fk/double(max_ncoarse)*1.5+1024.0,2048.0)):0u;
 const size_t coarse_bytes=size_t(max_ncoarse)*coarse_cap*sizeof(V);
 const bool can_use_coarse=env_v("GNFS_FK_COARSE",1)!=0&&ngroups[1]>0&&seg<=16384u&&max_keys<=2048u&&max_ncoarse>0&&(!memory_budget_override||coarse_bytes<=pool().limit()/16);
 Dev<V> coarse_buf(can_use_coarse?size_t(max_ncoarse)*coarse_cap:0);
 Dev<V> coarse_cnt(can_use_coarse?size_t(max_ncoarse)*32u:0);
 auto run_fixed_walk=[&](int side,V row_lo,V bh,CUdeviceptr mask,CUdeviceptr buckets_p,CUdeviceptr bcount_p,V cap,CUdeviceptr spill_p,CUdeviceptr rare_p,CUdeviceptr state_p,CUdeviceptr hp_p,CUdeviceptr hs_p){
  const auto& e=ent[side];V bnch=(bh+63)/64,brnch=(bh+31)/32,fkg=0;
  const V bkeys=bh*nseg,ncoarse=(bkeys+31u)>>5;
  const bool use_coarse=can_use_coarse&&side==1&&!mask&&!hp_p&&ncoarse>0&&ncoarse<=max_ncoarse;
  bool emitted_coarse=false;
  if(use_coarse)coarse_cnt.zero();
  auto walk=[&](CUdeviceptr es,V ne,V skip_id,V sub_sp,int kind,U tasks,CUdeviceptr list,CUdeviceptr nlist){
   U cap_t=driver().dispatch.fk_task_chunk_size(U(1)<<24);
   for(U base=0;base<tasks;){U amount=std::min<U>(tasks-base,cap_t);
    if(kind==1){
     if(use_coarse){
      driver().launch("bucket_walk_fk_coarse",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,skip_id,sub_sp,t,row_lo,bh,base,amount,nseg,shift,ncoarse,coarse_cap,coarse_buf.p,coarse_cnt.p,buckets_p,bcount_p,cap,spill_p,scap,list,base_rcap,nlist,state_p);
      emitted_coarse=true;
     }else{
      driver().launch("bucket_walk_fk",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,skip_id,sub_sp,t,row_lo,bh,base,amount,mask,buckets_p,bcount_p,cap,nseg,shift,spill_p,scap,list,base_rcap,nlist,state_p,hp_p,hs_p);
     }
    }else driver().launch("bucket_walk",V((amount+BLOCK-1)/BLOCK),BLOCK,es,ne,t,row_lo,bh,base,amount,kind,mask,buckets_p,bcount_p,cap,nseg,shift,spill_p,scap,list,base_rcap,nlist,state_p,hp_p,hs_p);
    base+=amount;}
  };
  for(auto g:e.groups){
   if(g.lo==g.hi||g.dense)continue;
   V ne=g.hi-g.lo;CUdeviceptr es=e.es->p+U(g.lo)*sizeof(DeviceEntry);
   if(!g.fk){walk(es,ne,UINT32_MAX,1,0,U((ne+31)/32)*32*bnch,0,0);continue;}
   CUdeviceptr list=rare_p+U(fkg)*base_rcap*sizeof(V),nlist=state_p+U(3+fkg)*sizeof(V);fkg++;
   V sp_sub=fk_sub_splits(ne,bh);
   walk(es,ne,g.skip,sp_sub,1,U(ne)*sp_sub,list,nlist);walk(es,ne,UINT32_MAX,1,2,U(base_rcap)*brnch,list,nlist);
  }
  if(emitted_coarse){
   driver().launch("coarse_scatter_buckets",ncoarse*4u,256u,ncoarse,coarse_cap,coarse_buf.p,coarse_cnt.p,buckets_p,bcount_p,cap,spill_p,scap,state_p);
  }
 };
 // Mode B: Profiled path with full per-band telemetry and local band rescue.
 if(driver().profile){
  Dev<V> gate(band_nw),positions(capacity),scores(capacity);
  Dev<V> shared_buckets(num_bands>1?size_t(max_keys)*std::max(cap1,cap0):0);
  Dev<V> shared_bcount(num_bands>1?size_t(max_keys)+1:0);
  Dev<V> shared_spill(num_bands>1?2*size_t(scap):0);
  Dev<V> rescue_bcount(0);
  for(V b=0;b<num_bands;b++){
   V row_lo=b*band_h,bh=std::min<V>(band_h,t.h-row_lo),bkeys=bh*nseg;
   gate.zero();
   for(int side:{1,0}){
    const auto& e=ent[side];
    V cap=side?cap1:cap0,ng=ngroups[side],first=side?2:0,degree=side?sp.degree:1;
    CUdeviceptr mask=side?CUdeviceptr(0):gate.p;
    std::unique_ptr<Captured> bk;
    Dev<V> local_state(num_bands>1?3+ng:0),rare(size_t(base_rcap)*ng);
    CUdeviceptr buckets_p=0,bcount_p=0,spill_p=0,state_p=0,hp_p=0,hs_p=0;
    if(num_bands==1){
     bk=std::make_unique<Captured>(bkeys,nseg,shift,cap,scap,3+ng,!side&&resieve_buckets());
     bk->bcount.zero();bk->state.zero();
     buckets_p=bk->buckets.p;bcount_p=bk->bcount.p;spill_p=bk->spill.p;state_p=bk->state.p;hp_p=bk->hp.p;hs_p=bk->hs.p;
    }else{
     shared_bcount.zero();local_state.zero();
     buckets_p=shared_buckets.p;bcount_p=shared_bcount.p;spill_p=shared_spill.p;state_p=local_state.p;
    }
    run_fixed_walk(side,row_lo,bh,mask,buckets_p,bcount_p,cap,spill_p,rare.p,state_p,hp_p,hs_p);
    driver().count("fused_root_walks",1);
    U smargin=side?margin1:margin0;
    driver().launch_shared(fixed_rpm,bkeys,fixed_threads,shared_bytes,e.es->p,ranges_dev[side]->p,nranges[side],t,row_lo,nseg,shift,buckets_p,bcount_p,cap,spill_p,scap,mask,state_p,dc+U(first)*sizeof(double),fc+U(first)*sizeof(float),degree,e.bias,smargin,side?shift1:shift0,side?coeff_shift1:coeff_shift0,positions.p,scores.p,capacity,side?gate.p:CUdeviceptr(0));
    std::vector<V> st(3+ng);dtoh(st.data(),state_p,st.size()*sizeof(V));
    if(st[0]&&local_rescue){
     bk.reset();
     driver().count("fused_local_rescues",1);
     if(!rescue_bcount.n)rescue_bcount=Dev<V>(max_keys+1);
     bool list_ov=false;
     if(!run_packed_side(side,row_lo,bh,gate.p,positions.p,scores.p,rescue_bcount,(!side&&num_bands==1)?&captured:nullptr,list_ov)){
      driver().count(list_ov?"fused_list_fallback":"fused_bucket_fallback",1);
      return false;
     }
     continue;
    }
    std::vector<V> bc(bkeys);dtoh(bc.data(),bcount_p,bc.size()*sizeof(V));
    U records=0,stored=0,full=0;V most=0;for(V x:bc){records+=x;stored+=std::min(x,cap);full+=x>cap;most=std::max(most,x);}
    U rare_n=0;for(V g=0;g<ng;g++)rare_n+=st[3+g];
    driver().count(side?"fused_bucket_records1":"fused_bucket_records0",records);driver().count(side?"fused_bucket_slots1":"fused_bucket_slots0",U(bkeys)*cap);driver().count(side?"fused_bucket_stored1":"fused_bucket_stored0",stored);driver().count(side?"fused_bucket_full_keys1":"fused_bucket_full_keys0",full);driver().count(side?"fused_spilled1":"fused_spilled0",st[1]);driver().count(side?"fused_rare1":"fused_rare0",rare_n);driver().count(side?"fused_bucket_max_fill1_permille_sum":"fused_bucket_max_fill0_permille_sum",U(most)*1000/cap);
    if(st[0]){driver().count("fused_bucket_fallback",1);return false;}
    V amount=st[2];driver().count(side?"fused_side1_uncertain":"fused_side0_kept",amount);
    if(amount>capacity){driver().count("fused_list_fallback",1);return false;}
    if(amount)K(exact_side_list,amount,amount,positions.p,scores.p,t,sp,co+(side?U(2)*R0*sizeof(V):0),signs+U(first)*sizeof(V),degree,e.bias,smargin,side==0,side?row_lo*t.w:V(0),side?gate.p:bits,error);
    if(!side&&num_bands==1&&bk&&bk->hp.p)captured=std::move(bk);
   }
  }
  record_success_counts();return true;
 }
 // Mode C: Merged 1-sync fused path (single-band or multi-band) with device-side guards.
 // Single-band releases side 1's buckets before allocating side 0's captured buckets.
 // Multi-band allocates one band-sized reusable bucket/gate/list set across all bands
 // and checks all bands in a single D2H sync, rescuing only overflowed band(s) locally.
 const V state_stride=3+std::max(ngroups[0],ngroups[1]);
 const V blocks=std::min<V>(V(grid(capacity)),256u);
 Dev<V> all_states(size_t(num_bands)*2*state_stride);all_states.zero();
 std::unique_ptr<Captured> bk0;
 {
  Dev<V> gate(band_nw),positions(capacity),scores(capacity);
  Dev<V> rare(size_t(base_rcap)*std::max<V>(1,std::max(ngroups[0],ngroups[1])));
  if(num_bands==1){
   gate.zero();
   CUdeviceptr st1_p=all_states.p;
   {
    const auto& e=ent[1];
    Dev<V> buckets(size_t(max_keys)*cap1),bcount(max_keys),spill(2*size_t(scap));bcount.zero();
    run_fixed_walk(1,0,band_h,CUdeviceptr(0),buckets.p,bcount.p,cap1,spill.p,rare.p,st1_p,CUdeviceptr(0),CUdeviceptr(0));
    coarse_buf.release();coarse_cnt.release();
    driver().launch_shared(fixed_rpm,max_keys,fixed_threads,shared_bytes,e.es->p,ranges_dev[1]->p,nranges[1],t,V(0),nseg,shift,buckets.p,bcount.p,cap1,spill.p,scap,CUdeviceptr(0),st1_p,dc+U(2)*sizeof(double),fc+U(2)*sizeof(float),sp.degree,e.bias,margin1,shift1,coeff_shift1,positions.p,scores.p,capacity,gate.p);
    driver().launch(exact_side_list_dev_kernel(R1),blocks,BLOCK,st1_p,CUdeviceptr(0),capacity,positions.p,scores.p,t,sp,co+U(2)*R0*sizeof(V),signs+U(2)*sizeof(V),sp.degree,e.bias,margin1,false,V(0),gate.p,error);
   }
   {
    const auto& e=ent[0];
    bk0=std::make_unique<Captured>(max_keys,nseg,shift,cap0,scap,3+ngroups[0],resieve_buckets());
    bk0->bcount.zero();bk0->state.zero();
    run_fixed_walk(0,0,band_h,gate.p,bk0->buckets.p,bk0->bcount.p,cap0,bk0->spill.p,rare.p,bk0->state.p,bk0->hp.p,bk0->hs.p);
    driver().launch_shared(fixed_rpm,max_keys,fixed_threads,shared_bytes,e.es->p,ranges_dev[0]->p,nranges[0],t,V(0),nseg,shift,bk0->buckets.p,bk0->bcount.p,cap0,bk0->spill.p,scap,gate.p,bk0->state.p,dc,fc,V(1),e.bias,margin0,shift0,coeff_shift0,positions.p,scores.p,capacity,CUdeviceptr(0));
    driver().launch(exact_side_list_dev_kernel(R0),blocks,BLOCK,bk0->state.p,st1_p,capacity,positions.p,scores.p,t,sp,co,signs,V(1),e.bias,margin0,true,V(0),bits,error);
   }
  }else{
   Dev<V> buckets(size_t(max_keys)*std::max(cap1,cap0)),bcount(max_keys),spill(2*size_t(scap));
   for(V b=0;b<num_bands;b++){
    V row_lo=b*band_h,bh=std::min<V>(band_h,t.h-row_lo),bkeys=bh*nseg;
    CUdeviceptr st1_p=all_states.p+U(2*b)*state_stride*sizeof(V);
    CUdeviceptr st0_p=all_states.p+U(2*b+1)*state_stride*sizeof(V);
    gate.zero();
    {
     const auto& e=ent[1];bcount.zero();
     run_fixed_walk(1,row_lo,bh,CUdeviceptr(0),buckets.p,bcount.p,cap1,spill.p,rare.p,st1_p,CUdeviceptr(0),CUdeviceptr(0));
     driver().launch_shared(fixed_rpm,bkeys,fixed_threads,shared_bytes,e.es->p,ranges_dev[1]->p,nranges[1],t,row_lo,nseg,shift,buckets.p,bcount.p,cap1,spill.p,scap,CUdeviceptr(0),st1_p,dc+U(2)*sizeof(double),fc+U(2)*sizeof(float),sp.degree,e.bias,margin1,shift1,coeff_shift1,positions.p,scores.p,capacity,gate.p);
     driver().launch(exact_side_list_dev_kernel(R1),blocks,BLOCK,st1_p,CUdeviceptr(0),capacity,positions.p,scores.p,t,sp,co+U(2)*R0*sizeof(V),signs+U(2)*sizeof(V),sp.degree,e.bias,margin1,false,row_lo*t.w,gate.p,error);
    }
    {
     const auto& e=ent[0];bcount.zero();
     run_fixed_walk(0,row_lo,bh,gate.p,buckets.p,bcount.p,cap0,spill.p,rare.p,st0_p,CUdeviceptr(0),CUdeviceptr(0));
     driver().launch_shared(fixed_rpm,bkeys,fixed_threads,shared_bytes,e.es->p,ranges_dev[0]->p,nranges[0],t,row_lo,nseg,shift,buckets.p,bcount.p,cap0,spill.p,scap,gate.p,st0_p,dc,fc,V(1),e.bias,margin0,shift0,coeff_shift0,positions.p,scores.p,capacity,CUdeviceptr(0));
     driver().launch(exact_side_list_dev_kernel(R0),blocks,BLOCK,st0_p,st1_p,capacity,positions.p,scores.p,t,sp,co,signs,V(1),e.bias,margin0,true,V(0),bits,error);
    }
   }
  }
 }
 rank=std::make_unique<Dev<V>>(nw);
 Dev<V> count(1);
 gpu_bitmap_rank(bits,rank->p,count.p,nw);
 std::vector<V> host_states(size_t(num_bands)*2*state_stride,0);
 V st0_single[3]={};
 if(num_bands==1){
  dtoh_async(host_states.data(),all_states.p,3*sizeof(V));
  dtoh_async(st0_single,bk0->state.p,sizeof(st0_single));
 }else{
  dtoh_async(host_states.data(),all_states.p,host_states.size()*sizeof(V));
 }
 dtoh_async(&nc,count.p,sizeof(V));
 dtoh_async(&err,error,sizeof(V));
 driver().synchronize_stream();
 std::vector<V> rescue_bands;
 for(V b=0;b<num_bands;b++){
  const V* s1=host_states.data()+size_t(2*b)*state_stride;
  const V* s0=(num_bands==1)?st0_single:(host_states.data()+size_t(2*b+1)*state_stride);
  if(s1[2]>capacity||s0[2]>capacity){rank.reset();driver().count("fused_list_fallback",1);return false;}
  if(s1[0]||s0[0])rescue_bands.push_back(b);
 }
 if(!rescue_bands.empty()){
  if(!local_rescue){rank.reset();driver().count("fused_bucket_fallback",1);return false;}
  bk0.reset();
  Dev<V> gate(band_nw),positions(capacity),scores(capacity),bcount_buf(max_keys+1);
  for(V b:rescue_bands){
   V row_lo=b*band_h,bh=std::min<V>(band_h,t.h-row_lo);
   driver().count("fused_local_rescues",1);
   gate.zero();
   for(int side:{1,0}){
    bool list_ov=false;
    if(!run_packed_side(side,row_lo,bh,gate.p,positions.p,scores.p,bcount_buf,(!side&&num_bands==1)?&captured:nullptr,list_ov)){
     rank.reset();driver().count(list_ov?"fused_list_fallback":"fused_bucket_fallback",1);return false;
    }
   }
  }
  gpu_bitmap_rank(bits,rank->p,count.p,nw);
  dtoh_async(&nc,count.p,sizeof(V));
  dtoh_async(&err,error,sizeof(V));
  driver().synchronize_stream();
 }else if(num_bands==1&&bk0&&bk0->hp.p){
  captured=std::move(bk0);
 }
 ranked=true;
 driver().count("fused_root_walks",U(num_bands)*2);
 record_success_counts();return true;
}
// One side's resieve CSR: offsets (32-bit unless wide) and hit primes. The CSR is built
// in the buffer of the inline slots, so slots and CSR are never held side by side.
struct Csr{std::unique_ptr<Dev<V>> off,primes;bool wide=false;U hits=0;CUdeviceptr o()const{return off?off->p:0;}U bytes()const{return (off?U(off->n):0)*4+(primes?U(primes->n):0)*4;}};
// Resieve of one side. One pass emits into `slots` inline slots per candidate and a
// bounded queue of (candidate, prime) pairs; the offsets come from a scan of the counts,
// then the slots are compacted in place (csr_fits/slots_inplace) and only queued pairs
// are placed again. The counts, the scan and the state words (after the offsets) are
// read with one D2H. A full queue, a slot layout that cannot be compacted in place, or
// GNFS_RESIEVE_SLOTS=0 frees the slots and counts, scans and emits instead; a 32-bit
// count above hcap recounts with 64-bit offsets. Side 0 of a fused tile scans its
// captured buckets instead of walking its roots.
static V resieve_slots(){static V s=std::min<V>(64,env_v("GNFS_RESIEVE_SLOTS",16));return s;}
// Every hit of a candidate is a distinct prime power dividing its norm (< 2^(32L)) or a
// distinct dense prime, so 64*L+64 bounds a candidate's hits; the 32-bit CSR also checks
// it at emission. 32-bit offsets are used only when nc*hcap <= UINT32_MAX.
static V resieve_hcap(V L){static V c=env_v("GNFS_RESIEVE_HIT_CAP",0);return c?c:64*L+64;}
static bool resieve_wide(){static bool w=env_v("GNFS_RESIEVE_WIDE_CSR",0)!=0;return w;}
static std::vector<U> csr_offsets(const Csr& c,V n){std::vector<U> o(size_t(n)+1);if(c.wide)dtoh(o.data(),c.o(),o.size()*8);else{std::vector<V> v(o.size());dtoh(v.data(),c.o(),v.size()*4);std::copy(v.begin(),v.end(),o.begin());}return o;}
// Profile only (#15/#4 metrics): per-candidate hits split into dense (trial/coordinate)
// and sparse, duplicates, slot fill, queue, CSR bytes; one line per tile and side with
// the sparse roots walked, the lattice points they enumerate and the dense primes tested.
static void resieve_stats(int side,const SideEntries& e,const Captured* cap,Tile t,V nc,V S,V queued,const Csr& c,U live,U live_master){
 auto& d=driver();std::string sd=std::to_string(side);auto off=csr_offsets(c,nc);std::vector<V> ps(off[nc]);if(!ps.empty())dtoh(ps.data(),c.primes->p,ps.size()*4);
 std::vector<V> dense(e.ntrial);if(e.ntrial)dtoh(dense.data(),e.trial->p,dense.size()*4);if(e.nroots){V rw=e.rrecip?3:4;std::vector<V> rt(size_t(e.nroots)*rw);dtoh(rt.data(),e.roots->p,rt.size()*4);for(V i=0;i<e.nroots;i++)dense.push_back(rt[rw*i]);}std::sort(dense.begin(),dense.end());
 U used=0,dup=0;for(V i=0;i<nc;i++){U n=off[i+1]-off[i];used+=std::min<U>(n,S);std::vector<V> v(ps.begin()+size_t(off[i]),ps.begin()+size_t(off[i+1]));std::sort(v.begin(),v.end());size_t u=size_t(std::unique(v.begin(),v.end())-v.begin());dup+=v.size()-u;
  U dn=0;for(size_t k=0;k<u;k++)dn+=std::binary_search(dense.begin(),dense.end(),v[k]);
  d.count("rh"+sd+"_"+std::to_string(std::min<U>(n,256)),1);d.count("rd"+sd+"_"+std::to_string(std::min<U>(dn,256)),1);d.count("rs"+sd+"_"+std::to_string(std::min<U>(n-dn,256)),1);d.peak("resieve_hits_max"+sd,n);}
 d.count("resieve_candidates"+sd,nc);d.count("resieve_dup"+sd,dup);d.count("resieve_slot_used"+sd,used);d.count("resieve_slot_total"+sd,U(nc)*S);d.count("resieve_queued"+sd,queued);d.peak("resieve_queue_peak"+sd,queued);
 d.count("resieve_csr_bytes"+sd,(U(nc)+1)*(c.wide?8:4)+off[nc]*4);d.count("resieve_csr_wide"+sd,c.wide);d.count("resieve_live_bytes"+sd,live);d.peak("resieve_live_peak"+sd,live);d.count("resieve_live_master_bytes"+sd,live_master);d.peak("resieve_live_master_peak"+sd,live_master);
 U roots=0,visits=0,records=0;if(!cap){Dev<U> tot(1);tot.zero();for(auto g:e.groups)if(g.lo!=g.hi&&!g.dense){if(g.skip!=UINT32_MAX){V s=g.lo+g.skip;if(s>g.lo){roots+=s-g.lo;K(entry_hits,s-g.lo,e.es->p+U(g.lo)*sizeof(DeviceEntry),s-g.lo,t,tot.p);}if(s+1<g.hi){roots+=g.hi-(s+1);K(entry_hits,g.hi-(s+1),e.es->p+U(s+1)*sizeof(DeviceEntry),g.hi-(s+1),t,tot.p);}}else{roots+=g.hi-g.lo;K(entry_hits,g.hi-g.lo,e.es->p+U(g.lo)*sizeof(DeviceEntry),g.hi-g.lo,t,tot.p);}}visits=tot.get(0);}
 else if(cap->packed){records=cap->buckets.n;}
 else{std::vector<V> bc(cap->keys);dtoh(bc.data(),cap->bcount.p,bc.size()*4);for(V x:bc)records+=x;}
 fprintf(stderr,"%sprofile resieve_tile side=%d candidates=%u sparse_roots_walked=%llu lattice_points_enumerated=%llu bucket_records_scanned=%llu trial_primes=%u coordinate_roots=%u hits=%llu\n",log_stamp().c_str(),side,nc,(unsigned long long)roots,(unsigned long long)visits,(unsigned long long)records,e.ntrial,e.nroots,(unsigned long long)off[nc]);}
static U resieve_side(int side,const SideEntries& e,const Captured* cap,Tile t,V nc,V R0,V R1,CUdeviceptr cs,CUdeviceptr res,CUdeviceptr bits,CUdeviceptr rank,CUdeviceptr coarse,Csr& out,U prev,U prev_master,bool try_slots=true,bool force_wide=false){
 V L=side?R1:R0;V S=try_slots?resieve_slots():0,hcap=resieve_hcap(L),qcap=S?std::max<V>(1,env_v("GNFS_RESIEVE_QUEUE_CAP",std::max<V>(nc,1024))):0,queued=0;bool wide=force_wide||resieve_wide()||U(nc)*hcap>UINT32_MAX,exact=false;U live=0;
 auto emit=[&](HitOut h){if(cap){if(cap->packed){if(cap->buckets.n)K(bucket_hits_packed,U(cap->keys)*32,cap->keys,cap->nseg,cap->shift,t,cap->boff.p,cap->buckets.p,cap->hp.p,h);}else K(bucket_hits,U(cap->keys)*32,cap->keys,cap->nseg,cap->shift,t,cap->buckets.p,cap->bcount.p,cap->hp.p,cap->cap,cap->spill.p,cap->hs.p,cap->state.p,cap->scap,h);}else walk_all(e,t,0,h);
  if(e.nroots){if(e.rrecip)K(dense_hits,U(nc)*32,nc,cs,e.roots->p,e.rrecip->p,e.nroots,h);else K(dense_rows,U(nc)*32,nc,cs,t.w,e.roots->p,e.nroots,R0,R1,res,side,h);}if(e.ntrial)K(trial_hits,U(nc)*32,nc,R0,R1,res,side,e.trial->p,e.recip->p,e.ntrial,h);};
 // offsets [0,nc] then state[3]; total and state come back in one copy
 auto start=[&](Dev<V>& cnt){out.off=std::make_unique<Dev<V>>(size_t(nc+1)*(wide?2:1)+3);out.off->zero();cnt.zero();return out.off->p+(U(nc)+1)*(wide?8:4);};
 auto finish=[&](Dev<V>& cnt,V* st,bool fits){if(wide)scan<U>(cnt.p,out.off->p,nc+1);else scan<V>(cnt.p,out.off->p,nc+1);if(fits)K(csr_fits,U(nc)+1,nc,S,out.off->p,int(wide),out.off->p+(U(nc)+1)*(wide?8:4));
  unsigned char buf[20];size_t ob=wide?8:4;dtoh(buf,out.off->p+U(nc)*ob,ob+12);U total=0;std::memcpy(&total,buf,ob);std::memcpy(st,buf+ob,12);if(total>SIZE_MAX/sizeof(V))throw std::runtime_error("resieve CSR size overflow; reduce tile dimensions");return total;};
 if(S){Dev<V> cnt(size_t(nc+1)*(wide?2:1));CUdeviceptr state=start(cnt);auto slots=std::make_unique<Dev<V>>(size_t(nc)*S);Dev<V> queue(2*size_t(qcap));
  emit({bits,rank,cnt.p,0,slots->p,queue.p,state,coarse,S,qcap,hcap,3,int(wide)});V st[3];U total=finish(cnt,st,true);queued=st[0];
  live=prev+U(slots->n)*4+U(queue.n)*4+U(cnt.n)*4+U(out.off->n)*4;
  if(!st[1]&&st[0]<=qcap&&!st[2]){exact=true;out.hits=total;if(total){V T=std::max<V>(32,std::min<V>(1024,8192/S)/32*32);Dev<V> sync(2);sync.zero();driver().launch_shared("slots_inplace",(nc+T-1)/T,T,T*S*4,nc,S,out.off->p,int(wide),slots->p,sync.p);driver().peak("resieve_inplace_blocks",(nc+T-1)/T);if(queued)driver().count("resieve_inplace_queued",queued);
    if(queued){cnt.zero();K(queue_csr,queued,queued,S,queue.p,cnt.p,out.off->p,int(wide),slots->p);}out.primes=std::move(slots);}}
  else{driver().count(st[1]?"resieve_fallback_hcap":st[0]>qcap?"resieve_fallback_queue":"resieve_fallback_fit",1);driver().count("resieve_fallback",1);if(st[1])wide=true;}}
 while(!exact){Dev<V> cnt(size_t(nc+1)*(wide?2:1));CUdeviceptr state=start(cnt);emit({bits,rank,cnt.p,0,0,0,state,coarse,0,0,hcap,1,int(wide)});V st[3];U total=finish(cnt,st,false);
  if(!wide&&st[1]){wide=true;driver().count("resieve_wide_fallback",1);continue;}
  out.hits=total;if(total){out.primes=std::make_unique<Dev<V>>(static_cast<size_t>(total));cnt.zero();emit({bits,rank,cnt.p,out.off->p,out.primes->p,0,state,coarse,0,0,hcap,2,int(wide)});}
  live=std::max(live,prev+U(cnt.n)*4+out.bytes());exact=true;}
 out.wide=wide;
 // master held 64 slots, 64-bit counts and offsets and the CSR together (plus the other side's CSR)
 if(driver().profile)resieve_stats(side,e,cap,t,nc,S,queued,out,live,prev_master+U(nc)*64*4+2*(U(nc)+1)*8+out.hits*4);
 return out.hits;}
struct ChunkSplit{};
// Every successful chunk ends in checked D2H copies, and ChunkSplit is raised
// only after checked count/error copies. Those readers have completed. Keep the
// latest two side tables for the next internal chunk, not every previous width.
static void entry_chunk_complete(){pool().completed();auto& holds=stream_holds();if(holds.size()>2)holds.erase(holds.begin(),holds.end()-2);}
static V candidate_chunk(){static V c=std::max<V>(1,env_v("GNFS_CANDIDATE_CHUNK",1u<<21));return c;}
// GPU-resident ECM (B1, B2) prime-power / stage-2 prime schedule cache (Issue #5 / PERF-05).
// Eliminates per-tile CPU schedule generation, per-tile H2D upload, and per-curve prime(q) scans.
struct EcmSchedule {
 std::unique_ptr<Dev<U>> powers, primes2;
 V npowers=0, nprimes2=0;
};
static const EcmSchedule& ecm_schedule(V b1,V b2){
 thread_local V tls_b1=UINT32_MAX,tls_b2=UINT32_MAX;
 thread_local const EcmSchedule* tls_ptr=nullptr;
 if(tls_ptr&&tls_b1==b1&&tls_b2==b2)return *tls_ptr;
 static std::mutex mu;
 static std::map<std::pair<V,V>,std::unique_ptr<EcmSchedule>>* cache=new std::map<std::pair<V,V>,std::unique_ptr<EcmSchedule>>();
 std::lock_guard<std::mutex> lock(mu);
 auto key=std::make_pair(b1,b2);
 auto it=cache->find(key);
 if(it!=cache->end()){tls_b1=b1;tls_b2=b2;tls_ptr=it->second.get();return *tls_ptr;}
 std::vector<U> p1,p2;
 for(U p=2;p<=std::max(b1,b2);p++)if(prime(p)){
  if(p<=b1){U k=p;while(k<=b1/p)k*=p;p1.push_back(k);}
  else if(p<=b2)p2.push_back(p);
 }
 auto sc=std::make_unique<EcmSchedule>();
 sc->npowers=V(p1.size());sc->nprimes2=V(p2.size());
 sc->powers=std::make_unique<Dev<U>>(p1.size());
 sc->primes2=std::make_unique<Dev<U>>(p2.size());
 if(sc->npowers)sc->powers->upload(p1.data());
 if(sc->nprimes2)sc->primes2->upload(p2.data());
 // Synchronize upload on current stream so other worker streams can read safely.
 driver().synchronize_stream();
 auto& ref=*sc;
 (*cache)[key]=std::move(sc);
 return ref;
}
static WideBatch gpu_wide_chunk(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec sp,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound,bool keep_rejected){
 current_kernel_stage()="setup";
 WideBatch b;b.has_hits=true;for(auto& x:b.hit_offsets)x.push_back(0);V n=t.w*t.h;b.points=n;V R0=spec_limbs(sp,0),R1=spec_limbs(sp,1);if(R0<1||R1<1||R0>64||R1>64)throw std::runtime_error("norm exceeds 64 GPU limbs; reduce tile or use --cpu");
 auto bound_limbs=[&](int side){V w=side?R1:R0;size_t off=side?size_t(R0):0;while(w>1&&!bound[off+w-1])--w;return w;};
 V L0=bound_limbs(0),L1=bound_limbs(1),R=L0+L1;
 bool fac32=side_options(o,0).lp<=(U(1)<<32)&&side_options(o,1).lp<=(U(1)<<32);
 b.res_limbs={L0,L1};b.factor_stride=std::min<V>(o.k,64);b.factors_are_32=fac32;
 // Issue #25: single pre-zeroed 256-byte tile control block (replaces 12+ tiny
 // Dev<V> allocations and cuMemsetD8Async calls per tile).
 // Layout (uint32 word offsets):
 //  [0] error, [4] nc_count, [8..9] sync0, [12..13] sync1,
 //  [16] cof_cnt0, [17] cof_cur0, [20] cof_cnt1, [21] cof_cur1,
 //  [24..31] wide_cnt/cur[0..3] (cnt at 24+2*k, cur at 25+2*k),
 //  [36] still_pending, [40..49] cof_stats[5] (uint64), [52] wide_chunk_cnt
 Dev<V> ctrl(64);ctrl.zero();
 auto ctrl_ptr=[&](V word)->CUdeviceptr{return ctrl.p+U(word)*sizeof(V);};
 CUdeviceptr error_p=ctrl_ptr(0);
 std::array<SideEntries,2> ent;for(int side=0;side<2;side++)ent[side]=build_entries(side,t,*base[side],extra[side],error_p);
 // Survivors live in a 1-bit map (n/32 words); rank = exclusive popcount prefix per word.
 V nw=V((U(n)+31)/32);
 std::vector<double> dv(signs.size());for(size_t j=0;j<signs.size();j++){V w=j<2?R0:R1;size_t off=j<2?j*size_t(R0):size_t(2)*R0+(j-2)*size_t(R1);double v=0;for(V k=w;k--;)v=v*4294967296.0+coeff[off+k];dv[j]=signs[j]?-v:v;}
 std::vector<float> fv(dv.begin(),dv.end());
 // Power-of-two scale per side keeping every float term below about 2^100.
 auto ext=[](I c0,I c1,I lo,I hi){return double(mag(c0))*std::max(std::fabs(double(lo)),std::fabs(double(hi)))+double(mag(c1))*std::fabs(double(hi));};
 double M=std::max({ext(t.a0,t.a1,t.lo,t.lo+I(t.w)),ext(t.b0,t.b1,t.lo,t.lo+I(t.w)),1.0});M=std::max(M,double(mag(t.j0)+t.h)*std::max(double(mag(t.a1)),double(mag(t.b1))));
 auto shift=[&](V first,V d){double c=1;for(V k=0;k<=d;k++)c=std::max(c,std::fabs(dv[first+k]));double need=(std::log2(c)+double(d)*std::log2(M)+double(d+1)-100)/double(d);if(!std::isfinite(need))return 0;return int(std::max(0.0,std::ceil(need)));};
 int shift0=shift(0,1),shift1=shift(2,sp.degree);
 U margin0=side_cofactor_margin(o,0),margin1=side_cofactor_margin(o,1);bool marked=false,ranked=false,use_fused=!o.all&&fused_enabled(t);std::unique_ptr<Captured> captured;std::unique_ptr<Dev<V>> rank;V nc=0,err=0;
 std::vector<float> fused_fc;
 std::pair<int,int> fs0{0,0},fs1{0,0};
 if(use_fused){
  // Normalize coefficients as well as coordinates in the fused FP32 pass.
  // This prevents powers of a very small scaled b from underflowing before
  // multiplication by a large coefficient. All nonzero FP32 coefficients stay normal.
  fused_fc.resize(fv.size());
  auto fused_scale=[&](V first,V d){double largest=1,smallest=INFINITY;for(V k=0;k<=d;k++)if(dv[first+k]){largest=std::max(largest,std::fabs(dv[first+k]));smallest=std::min(smallest,std::fabs(dv[first+k]));}
   int e=0;if(std::isfinite(largest))e=int(std::max(0.0,std::min(std::floor(std::log2(largest))-20,std::floor(std::log2(smallest))+100)));
   for(V k=0;k<=d;k++)fused_fc[first+k]=float(std::ldexp(dv[first+k],-e));
   double need=(std::log2(largest)-e+double(d)*std::log2(M)+double(d+1)-100)/d;
   int q=std::isfinite(need)?int(std::max(0.0,std::ceil(need))):0;return std::pair<int,int>{q,e};};
  fs0=fused_scale(0,1);fs1=fused_scale(2,sp.degree);
 }
 // Issue #25: pack all small per-tile H2D constant arrays into one 16B-aligned transfer.
 auto align16=[](size_t x){return (x+15u)&~size_t(15u);};
 const size_t sz_co=coeff.size()*sizeof(V),sz_sg=signs.size()*sizeof(V),sz_bd=bound.size()*sizeof(V),sz_dv=dv.size()*sizeof(double),sz_fv=fv.size()*sizeof(float),sz_ff=fused_fc.size()*sizeof(float);
 const size_t off_co=0,off_sg=align16(off_co+sz_co),off_bd=align16(off_sg+sz_sg),off_dv=align16(off_bd+sz_bd),off_fv=align16(off_dv+sz_dv),off_ff=align16(off_fv+sz_fv),pack_bytes=align16(off_ff+sz_ff);
 std::vector<unsigned char> h2d_host(pack_bytes,0);
 if(sz_co)std::memcpy(h2d_host.data()+off_co,coeff.data(),sz_co);
 if(sz_sg)std::memcpy(h2d_host.data()+off_sg,signs.data(),sz_sg);
 if(sz_bd)std::memcpy(h2d_host.data()+off_bd,bound.data(),sz_bd);
 if(sz_dv)std::memcpy(h2d_host.data()+off_dv,dv.data(),sz_dv);
 if(sz_fv)std::memcpy(h2d_host.data()+off_fv,fv.data(),sz_fv);
 if(sz_ff)std::memcpy(h2d_host.data()+off_ff,fused_fc.data(),sz_ff);
 Dev<unsigned char> h2d_pack(pack_bytes);h2d_pack.upload(h2d_host.data());
 CUdeviceptr co_p=h2d_pack.p+off_co,sg_p=h2d_pack.p+off_sg,bd_p=h2d_pack.p+off_bd,dco_p=h2d_pack.p+off_dv,fco_p=h2d_pack.p+off_fv,fused_co_p=h2d_pack.p+off_ff;
 Dev<V> bits(nw);bits.zero();
 current_kernel_stage()="sieve";
 if(use_fused){
  marked=fused_mark(t,sp,ent,co_p,sg_p,dco_p,fused_co_p,margin0,margin1,fs0.first,fs1.first,fs0.second,fs1.second,bits.p,error_p,captured,rank,nc,err,ranked);
 }
 if(!marked){
  if(use_fused)bits.zero();captured.reset();rank.reset();ranked=false;
  if(env_v("GNFS_UNFUSED_SINGLE_SCORE",1)){
   // Single-score two-stage unfused fallback (Issue #14 / MEM-02):
   // Stage 1 evaluates side 1 into `bits`; Stage 2 reuses the same score buffer for side 0
   // and monotonically clears failing bits (1024 MiB -> 528 MiB at 16K x 8K, -48.4% VRAM).
   Dev<V> score(n);
   V cap=std::max<V>(n/16,1024);Dev<V> list(o.all?0:cap),lc(1);
   int shifts[2]={shift0,shift1};
   U margins[2]={margin0,margin1};
   for(int step=0;step<2;step++){
    int side=step==0?1:0;
    score.zero();score_side(ent[side],t,score.p);
    bool full=o.all;
    if(!full){
     lc.zero();
     K(pre_mark_side,n,t,side,sp.degree,dco_p,fco_p,score.p,ent[side].bias,margins[side],bits.p,list.p,lc.p,cap,shifts[side]);
     V m=lc.get(0);driver().count(side?"premarked1":"premarked0",m);
     if(m>cap)full=true;
     else if(m)K(wide_mark_side_list,m,list.p,m,side,t,sp,co_p,sg_p,score.p,ent[side].bias,o,margins[side],bits.p,error_p);
    }
    if(full)K(wide_mark_side,n,t,side,sp,co_p,sg_p,dco_p,score.p,ent[side].bias,o,margins[side],bits.p,error_p);
   }
  }else{
   Dev<V> s0(n),s1(n);s0.zero();s1.zero();CUdeviceptr score[]={s0.p,s1.p};
   for(int side=0;side<2;side++)score_side(ent[side],t,score[side]);
   bool full=o.all;if(!full){V cap=std::max<V>(n/16,1024);Dev<V> list(cap),lc(1);lc.zero();K(pre_mark,n,t,sp.degree,dco_p,fco_p,s0.p,s1.p,ent[0].bias,ent[1].bias,margin0,margin1,list.p,lc.p,cap,shift0,shift1);V m=lc.get(0);driver().count("premarked",m);if(m>cap)full=true;else K(wide_mark_list,m,list.p,m,t,sp,co_p,sg_p,s0.p,s1.p,ent[0].bias,ent[1].bias,o,margin0,margin1,bits.p,error_p);}
   if(full)K(wide_mark,n,t,sp,co_p,sg_p,dco_p,s0.p,s1.p,ent[0].bias,ent[1].bias,o,margin0,margin1,bits.p,error_p);
  }
 }

 // Diagnostic only: compare every marked bit against independent unfused scoring
 // and the full exact mark kernel. These full-size scores are not performance data.
 bool audited=false;
 if(marked&&env_v("GNFS_SIEVE_BITMAP_AUDIT",0)){
  audited=true;
  Dev<V> s0(n),s1(n),reference(nw),first(1);s0.zero();s1.zero();reference.zero();
  score_side(ent[0],t,s0.p);score_side(ent[1],t,s1.p);
  K(wide_mark,n,t,sp,co_p,sg_p,dco_p,s0.p,s1.p,ent[0].bias,ent[1].bias,o,margin0,margin1,reference.p,error_p);
  V missing=UINT32_MAX;first.upload(&missing);K(bitmap_compare,nw,nw,bits.p,reference.p,first.p);V mismatch=first.get(0);
  if(mismatch!=UINT32_MAX)throw std::logic_error("fused/unfused exact mark bitmap mismatch at word "+std::to_string(mismatch));
  fprintf(stderr,"%ssieve_bitmap_audit width=%u height=%u matched_words=%u points=%u\n",log_stamp().c_str(),t.w,t.h,nw,n);
 }
 if(!ranked){
  rank=std::make_unique<Dev<V>>(nw);
  CUdeviceptr nc_p=ctrl_ptr(4);
  gpu_bitmap_rank(bits.p,rank->p,nc_p,nw);dtoh_async(&nc,nc_p,sizeof(V));dtoh_async(&err,error_p,sizeof(V));driver().synchronize_stream();
 }else if(audited){
  V e2=0;dtoh(&e2,error_p,sizeof(V));err|=e2;
 }
 if(err)throw std::logic_error("GPU limb bound overflow or entry inverse failure");if(nc>candidate_chunk()&&(t.h>1||t.w>1))throw ChunkSplit{};driver().count("points",n);driver().count("marked",nc);if(!nc)return b;
 current_kernel_stage()="resieve";
 Dev<Candidate> cs(nc);Dev<V> res(size_t(nc)*(R0+R1));{Dev<V> pos(nc);K(bits_list,nw,nw,bits.p,rank->p,pos.p);driver().launch(wide_pack_kernel(R0,R1),grid(nc),BLOCK,nc,t,sp,co_p,sg_p,pos.p,cs.p,res.p,error_p);}
 Dev<V> coarse((U(nw)+255)/256);K(coarse_bits,U(coarse.n)*32,nw,bits.p,coarse.p);
 std::array<Csr,2> csr;
 Dev<V> m(nc+1),o2(nc+1);V no=0;err=0;
 if(resieve_slots()>0&&!driver().profile){
  // Merged 1-sync resieve + strip + filter path (Issue #3 / PERF-03):
  // side 0 -> side 1 -> wide_strip_special_guarded -> wide_filter -> scan in one sync.
  V S=resieve_slots(),hcap=resieve_hcap(std::max(R0,R1));
  V qcap=std::max<V>(1,env_v("GNFS_RESIEVE_QUEUE_CAP",std::max<V>(nc,1024)));
  bool wide=resieve_wide()||U(nc)*hcap>UINT32_MAX;
  size_t ob=wide?8:4;
  V T=std::max<V>(32,std::min<V>(1024,8192/S)/32*32);
  V qblocks=std::min<V>(V(grid(qcap)),256u);
  for(int side=0;side<2;side++){
   const auto& e=ent[side];
   const Captured* cap=side?nullptr:captured.get();
   csr[side].wide=wide;
   csr[side].off=std::make_unique<Dev<V>>(size_t(nc+1)*(wide?2:1)+3);
   csr[side].off->zero();
   CUdeviceptr state=csr[side].off->p+(U(nc)+1)*ob;
   {
    Dev<V> cnt(size_t(nc+1)*(wide?2:1));cnt.zero();
    auto slots=std::make_unique<Dev<V>>(size_t(nc)*S);
    Dev<V> queue(2*size_t(qcap));
    HitOut h{bits.p,rank->p,cnt.p,0,slots->p,queue.p,state,coarse.p,S,qcap,hcap,3,int(wide)};
    if(cap){if(cap->packed){if(cap->buckets.n)K(bucket_hits_packed,U(cap->keys)*32,cap->keys,cap->nseg,cap->shift,t,cap->boff.p,cap->buckets.p,cap->hp.p,h);}else K(bucket_hits,U(cap->keys)*32,cap->keys,cap->nseg,cap->shift,t,cap->buckets.p,cap->bcount.p,cap->hp.p,cap->cap,cap->spill.p,cap->hs.p,cap->state.p,cap->scap,h);}
    else walk_all(e,t,0,h);
    if(e.nroots){if(e.rrecip)K(dense_hits,U(nc)*32,nc,cs.p,e.roots->p,e.rrecip->p,e.nroots,h);else K(dense_rows,U(nc)*32,nc,cs.p,t.w,e.roots->p,e.nroots,R0,R1,res.p,side,h);}
    if(e.ntrial)K(trial_hits,U(nc)*32,nc,R0,R1,res.p,side,e.trial->p,e.recip->p,e.ntrial,h);
    if(wide)scan<U>(cnt.p,csr[side].off->p,nc+1);else scan<V>(cnt.p,csr[side].off->p,nc+1);
    K(csr_fits,U(nc)+1,nc,S,csr[side].off->p,int(wide),state);
    CUdeviceptr sync_p=ctrl_ptr(side?12u:8u);
    driver().launch_shared("slots_inplace_guarded",(nc+T-1)/T,T,T*S*4,nc,S,csr[side].off->p,int(wide),slots->p,sync_p,state,qcap);
    cnt.zero();
    driver().launch("queue_csr_guarded",qblocks,BLOCK,S,queue.p,cnt.p,csr[side].off->p,int(wide),slots->p,state,qcap);
    K(wide_strip_csr_guarded,nc,R0,R1,nc,res.p,side,csr[side].off->p,int(wide),slots->p,state,qcap);
    csr[side].primes=std::move(slots);
   }
  }
  CUdeviceptr st0_dev=csr[0].off->p+(U(nc)+1)*ob;
  CUdeviceptr st1_dev=csr[1].off->p+(U(nc)+1)*ob;
  if(tile_q(t)>UINT32_MAX)K(wide_strip_special_guarded,nc,nc,R0,R1,res.p,tile_q(t),st0_dev,qcap,st1_dev,qcap);
  m.zero();K(wide_filter,nc,nc,R0,R1,res.p,bd_p,m.p);scan<V>(m.p,o2.p,nc+1);
  unsigned char buf0[20]={},buf1[20]={};
  dtoh_async(buf0,csr[0].off->p+U(nc)*ob,ob+12);
  dtoh_async(buf1,csr[1].off->p+U(nc)*ob,ob+12);
  dtoh_async(&err,error_p,sizeof(V));
  dtoh_async(&no,o2.p+U(nc)*sizeof(V),sizeof(V));
  driver().synchronize_stream();
  U total[2]={0,0};V st[2][3]={};
  std::memcpy(&total[0],buf0,ob);std::memcpy(st[0],buf0+ob,12);
  std::memcpy(&total[1],buf1,ob);std::memcpy(st[1],buf1+ob,12);
  bool ok[2]={!st[0][1]&&st[0][0]<=qcap&&!st[0][2],!st[1][1]&&st[1][0]<=qcap&&!st[1][2]};
  for(int side=0;side<2;side++){
   if(!ok[side])continue;
   if(total[side]>SIZE_MAX/sizeof(V))throw std::runtime_error("resieve CSR size overflow; reduce tile dimensions");
   csr[side].hits=total[side];
   if(!total[side])csr[side].primes.reset();
   driver().count(side?"hits1":"hits0",total[side]);
  }
  if(!ok[0]||!ok[1]){
   for(int side=0;side<2;side++){
    if(ok[side])continue;
    driver().count(st[side][1]?"resieve_fallback_hcap":st[side][0]>qcap?"resieve_fallback_queue":"resieve_fallback_fit",1);
    driver().count("resieve_fallback",1);
    csr[side]=Csr{};
    U hits=resieve_side(side,ent[side],side?nullptr:captured.get(),t,nc,R0,R1,cs.p,res.p,bits.p,rank->p,coarse.p,csr[side],side?csr[0].bytes():0,side?(U(nc)+1)*8+csr[0].hits*4:0,false,st[side][1]!=0);
    driver().count(side?"hits1":"hits0",hits);
    if(hits)K(wide_strip_csr,nc,R0,R1,nc,res.p,side,csr[side].o(),int(csr[side].wide),csr[side].primes->p);
   }
   if(tile_q(t)>UINT32_MAX)K(wide_strip_special,nc,nc,R0,R1,res.p,tile_q(t));
   m.zero();K(wide_filter,nc,nc,R0,R1,res.p,bd_p,m.p);scan<V>(m.p,o2.p,nc+1);
   err=0;no=0;
   dtoh_async(&err,error_p,sizeof(V));
   dtoh_async(&no,o2.p+U(nc)*sizeof(V),sizeof(V));
   driver().synchronize_stream();
  }
  captured.reset();
 }else{
  for(int side=0;side<2;side++){
   U hits=resieve_side(side,ent[side],side?nullptr:captured.get(),t,nc,R0,R1,cs.p,res.p,bits.p,rank->p,coarse.p,csr[side],side?csr[0].bytes():0,side?(U(nc)+1)*8+csr[0].hits*4:0);
   if(!side)captured.reset();driver().count(side?"hits1":"hits0",hits);if(hits)K(wide_strip_csr,nc,R0,R1,nc,res.p,side,csr[side].o(),int(csr[side].wide),csr[side].primes->p);
  }
  if(tile_q(t)>UINT32_MAX)K(wide_strip_special,nc,nc,R0,R1,res.p,tile_q(t));
  m.zero();K(wide_filter,nc,nc,R0,R1,res.p,bd_p,m.p);scan<V>(m.p,o2.p,nc+1);
  dtoh_async(&err,error_p,sizeof(V));dtoh_async(&no,o2.p+U(nc)*sizeof(V),sizeof(V));driver().synchronize_stream();
 }
 rank.reset();bits.release();coarse.release();h2d_pack.release();for(auto& e:ent){e.es.reset();e.trial.reset();e.recip.reset();}
 if(err)throw std::logic_error("GPU limb bound overflow");driver().count("filtered",no);b.rejected=nc-no;if(!no)return b;
 const bool use_soa=!keep_rejected&&env_v("GNFS_COF_SOA",1)!=0;
 // Issue #25: defer intermediate filtered-CSR compaction to the final certificate stage
 // when the nc-sized CSR fits comfortably in VRAM budget (eliminates Sync #3 + 6-8 kernels).
 const U csr_total_bytes=csr[0].bytes()+csr[1].bytes();
 const U defer_cap=U(env_v("GNFS_CSR_DEFER_MAX_MIB",16))*1024u*1024u;
 const U budget_safe_cap=memory_budget_override?(pool().limit()/8):defer_cap;
 const bool defer_csr=!driver().profile&&(csr_total_bytes<=std::min(defer_cap,budget_safe_cap));
 Dev<V> out_pos(no),ores(size_t(no)*R),out_orig(defer_csr?no:0);
 if(defer_csr){
  K(wide_output_idx,nc,nc,R0,R1,L0,L1,no,int(use_soa),m.p,o2.p,cs.p,res.p,out_pos.p,ores.p,out_orig.p,error_p);
  m.release();o2.release();
 }else{
  K(wide_output,nc,nc,R0,R1,L0,L1,no,int(use_soa),m.p,o2.p,cs.p,res.p,out_pos.p,ores.p,error_p);
 }
 cs.release();res.release();
 auto& cs_stats=compaction_stats();
 cs_stats.filtered.fetch_add(no,std::memory_order_relaxed);
 cs_stats.res_uncompressed.fetch_add(U(no)*(R0+R1)*sizeof(V),std::memory_order_relaxed);
 cs_stats.res_compressed.fetch_add(U(no)*R*sizeof(V),std::memory_order_relaxed);
 std::array<Csr,2> filtered;
 if(!defer_csr){
  for(int side=0;side<2;side++){
   auto& c=csr[side];if(!c.hits){c=Csr{};continue;}
   auto& f=filtered[side];f.wide=c.wide;f.off=std::make_unique<Dev<V>>(size_t(no+1)*(c.wide?2:1));
   Dev<V> sizes(f.off->n);sizes.zero();
   K(hit_sizes,nc,nc,m.p,o2.p,c.o(),int(c.wide),sizes.p,int(c.wide));
   if(c.wide)scan<U>(sizes.p,f.o(),no+1);else scan<V>(sizes.p,f.o(),no+1);
  }
 }
 // Residuals are bounded by lp^k, independent of the original N size. Residuals
 // through 128 bits run on the GPU; the host checks every published certificate.
 current_kernel_stage()="cofactor";
 Dev<V> statuses(size_t(no)*2),fac(size_t(no)*2*b.factor_stride*(fac32?1:2));fac.zero();
 // Audit mode keeps the unstaged kernel: the host re-checks every GPU rejection.
 const bool side_has_wide[2]={L0>2,L1>2};
 const bool has_wide=side_has_wide[0]||side_has_wide[1];
 bool use_wide=has_wide&&env_v("GNFS_GPU_WIDE_COFACTOR",1)!=0;
 const auto& policy=driver().dispatch;
 const bool bounded_cof=policy.bounded;
 const bool run_gpu_cof=policy.gpu_cofactor_enabled();
 const auto cof_start=std::chrono::steady_clock::now();
 U cof_chunks=0;
 bool cof_budget_hit=false;
 auto cof_elapsed_ms=[&](){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-cof_start).count();};
 auto cof_allow_chunk=[&](){
  if(!bounded_cof)return true;
  if(cof_budget_hit)return false;
  if(!policy.can_launch_cof_chunk(cof_elapsed_ms(),cof_chunks)){cof_budget_hit=true;return false;}
  return true;
 };
 const bool staged_cof=!o.audit&&(!bounded_cof||run_gpu_cof);
 const bool dev_control=staged_cof&&!driver().profile&&env_v("GNFS_COF_DEV_CONTROL",1)!=0;
 // Optional CUDA Graph capture for the device-controlled 64-bit cofactor + keep chain (Issue #25).
 const bool use_cuda_graph=dev_control&&defer_csr&&!keep_rejected&&!bounded_cof&&!use_wide&&!driver().timing&&env_v("GNFS_CUDA_GRAPH",0)!=0&&driver().has_cuda_graphs();
 if(dev_control){
  if(!defer_csr){
   // Legacy intermediate CSR sync (only when CSR exceeded defer cap or under tight budget).
   bool need_sync=false;
   for(int side=0;side<2;side++){
    if(!csr[side].hits)continue;
    auto& f=filtered[side];
    dtoh_async(&f.hits,f.o()+U(no)*(f.wide?8:4),f.wide?8:4);
    need_sync=true;
   }
   if(need_sync)driver().synchronize_stream();
   current_kernel_stage()="resieve";
   for(int side=0;side<2;side++){
    auto& c=csr[side];if(!c.hits)continue;
    auto& f=filtered[side];
    if(f.hits>SIZE_MAX/sizeof(V))throw std::runtime_error("filtered CSR size overflow");
    if(f.hits){f.primes=std::make_unique<Dev<V>>(static_cast<size_t>(f.hits));K(hit_compact,nc,nc,m.p,o2.p,c.o(),int(c.wide),c.primes->p,f.o(),int(c.wide),f.primes->p);}
    c=std::move(f);
   }
   m.release();o2.release();
   current_kernel_stage()="cofactor";
  }
  Dev<V> cof_list(no);
  const auto& ecm64=ecm_schedule(o.ecm_b1,o.ecm_b2);
  Options stage64=o;
  if(bounded_cof&&policy.cof_brent_steps<stage64.rho)stage64.rho=V(policy.cof_brent_steps);
  const V max_jobs_64=bounded_cof?V(std::min<U>(policy.cof_max_jobs,U(UINT32_MAX))):0u;
  auto launch_cof64_chain=[&](CUdeviceptr keep_p,CUdeviceptr stats_p){
   K(cof_quick,U(no)*2,no,L0,L1,ores.p,o,b.factor_stride,statuses.p,fac.p,int(fac32),int(use_soa));
   if(use_wide)K(cof_wide_quick,U(no)*2,no,L0,L1,ores.p,statuses.p,int(use_soa));
   for(V side=0;side<2;side++){
    if(bounded_cof&&!cof_allow_chunk())break;
    CUdeviceptr cnt_p=ctrl_ptr(side?20u:16u),cur_p=ctrl_ptr(side?21u:17u);
    K(cof_select_side,no,no,side,statuses.p,cof_list.p,cnt_p);
    V est_m=side==0?std::max<V>(1u,no/4):std::max<V>(1u,no/16);
    V threads=coop_threads(est_m);
    V cap_jobs=max_jobs_64?std::min<V>(no,max_jobs_64):no;
    V blk_per_sm=std::max<V>(1u,std::min<V>(V(driver().max_threads_per_sm),1024u)/threads);
    V max_grid=std::max<V>(1u,V(driver().sm_count)*blk_per_sm);
    V gblocks=std::min<V>(cap_jobs,max_grid);
    driver().launch("cof_coop_dev",gblocks,threads,cof_list.p,cnt_p,max_jobs_64,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage64,b.factor_stride,statuses.p,fac.p,int(fac32),ecm64.powers->p,ecm64.npowers,ecm64.primes2->p,ecm64.nprimes2);
    ++cof_chunks;
    if(bounded_cof&&max_jobs_64&&no>max_jobs_64){
     V m_side=0;dtoh(&m_side,cnt_p,sizeof(V));
     CUdeviceptr chunk_cnt_p=ctrl_ptr(52);
     for(V off=max_jobs_64;off<m_side;){
      if(!cof_allow_chunk())break;
      V chunk=V(policy.cof_chunk_size(m_side-off,false));
      CK(cuMemcpyHtoDAsync_v2(chunk_cnt_p,&chunk,sizeof(V),current_stream()));driver().mark_stream_dirty();
      driver().launch("cof_coop",chunk,coop_threads(chunk),cof_list.p+U(off)*sizeof(V),chunk_cnt_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage64,b.factor_stride,statuses.p,fac.p,int(fac32),ecm64.powers->p,ecm64.npowers,ecm64.primes2->p,ecm64.nprimes2);
      ++cof_chunks;
      off+=chunk;
      if(off<m_side)driver().synchronize_stream();
     }
    }
   }
   if(!bounded_cof)K(cof_finish,U(no)*2,V(no*2),statuses.p);
   if(keep_p)K(cof_keep,no,no,statuses.p,keep_p,stats_p);
  };
  if(use_cuda_graph){
   // Pre-allocate keep before capture; capture pure kernel sequence on this stream.
   Dev<V> g_keep(no+1),koff(no+1);g_keep.zero();
   CUdeviceptr stats_p=ctrl_ptr(40);
   Handle graph=nullptr,exec=nullptr;
   auto& drv=driver();
   drv.check(drv.cuStreamBeginCapture_v2(current_stream(),2/*CU_STREAM_CAPTURE_MODE_THREAD_LOCAL*/),"cuStreamBeginCapture_v2");
   try{
    launch_cof64_chain(g_keep.p,stats_p);
    drv.check(drv.cuStreamEndCapture(current_stream(),&graph),"cuStreamEndCapture");
   }catch(...){
    Handle abandoned=nullptr;drv.cuStreamEndCapture(current_stream(),&abandoned);if(abandoned)drv.cuGraphDestroy(abandoned);throw;
   }
   try{
    drv.check(drv.cuGraphInstantiateWithFlags(&exec,graph,0),"cuGraphInstantiateWithFlags");
    drv.check(drv.cuGraphLaunch(exec,current_stream()),"cuGraphLaunch");
    drv.mark_stream_dirty();
   }catch(...){
    if(exec)drv.cuGraphExecDestroy(exec);if(graph)drv.cuGraphDestroy(graph);throw;
   }
   drv.cuGraphExecDestroy(exec);drv.cuGraphDestroy(graph);
   cof_list.release();
   // Finish certificate stage directly from g_keep.
   current_kernel_stage()="certificate";
   b.filtered_candidates=no;
   cs_stats.compacted_tiles.fetch_add(1,std::memory_order_relaxed);
   scan<V>(g_keep.p,koff.p,no+1);
   std::array<std::unique_ptr<Dev<U>>,2> hit_dst;
   std::array<U,2> hit_count{0,0};
   for(int side=0;side<2;side++){
    auto& c=csr[side];if(!c.hits)continue;
    Dev<U> sizes(no+1);hit_dst[side]=std::make_unique<Dev<U>>(no+1);sizes.zero();
    K(hit_sizes_idx,no,no,g_keep.p,koff.p,out_orig.p,c.o(),int(c.wide),sizes.p,1);
    scan<U>(sizes.p,hit_dst[side]->p,no+1);
   }
   V nk=0;err=0;U st[5]={};
   dtoh_async(&nk,koff.p+U(no)*sizeof(V),sizeof(V));
   dtoh_async(st,stats_p,sizeof(st));
   dtoh_async(&err,error_p,sizeof(V));
   for(int side=0;side<2;side++)if(hit_dst[side])dtoh_async(&hit_count[side],hit_dst[side]->p+U(no)*sizeof(U),sizeof(U));
   driver().synchronize_stream();
   if(err)throw std::logic_error("GPU residual width overflow");
   b.gpu_cofactor_sides=st[0];b.gpu_rejected_sides=st[1];
   cs_stats.kept.fetch_add(nk,std::memory_order_relaxed);
   if(!nk){b.hit_offsets[0].assign(1,0);b.hit_offsets[1].assign(1,0);return b;}
   for(int side=0;side<2;side++){b.hit_offsets[side].assign(size_t(nk)+1,0);if(hit_count[side]>SIZE_MAX/sizeof(V))throw std::runtime_error("certificate size overflow");}
   std::array<std::unique_ptr<Dev<V>>,2> hit_packed;
   for(int side=0;side<2;side++){
    auto& c=csr[side];
    if(hit_count[side]){hit_packed[side]=std::make_unique<Dev<V>>(static_cast<size_t>(hit_count[side]));K(hit_compact_idx,no,no,g_keep.p,koff.p,out_orig.p,c.o(),int(c.wide),c.primes->p,hit_dst[side]->p,1,hit_packed[side]->p);b.hit_primes[side].resize(static_cast<size_t>(hit_count[side]));}
    c=Csr{};
   }
   Dev<V> cpos(nk),cres(size_t(nk)*R),cstat(size_t(nk)*2),cfac(size_t(nk)*2*b.factor_stride*(fac32?1:2));
   K(cof_compact,no,no,R,b.factor_stride,int(fac32),int(use_soa),g_keep.p,koff.p,out_pos.p,ores.p,statuses.p,fac.p,cpos.p,cres.p,cstat.p,cfac.p);
   out_pos.release();ores.release();statuses.release();fac.release();g_keep.release();koff.release();out_orig.release();
   std::vector<V> pos(nk);b.residuals.resize(size_t(nk)*R);b.factor_status.resize(size_t(nk)*2);
   if(b.factor_stride){if(fac32)b.factors32.resize(size_t(nk)*2*b.factor_stride);else b.factors.resize(size_t(nk)*2*b.factor_stride);}
   size_t d2h_total=pos.size()*sizeof(V)+b.residuals.size()*sizeof(V)+b.factor_status.size()*sizeof(V);
   if(b.factor_stride)d2h_total+=fac32?b.factors32.size()*sizeof(V):b.factors.size()*sizeof(U);
   for(int side=0;side<2;side++)if(hit_count[side])d2h_total+=b.hit_offsets[side].size()*sizeof(U)+size_t(hit_count[side])*sizeof(V);
   dtoh_reserve(d2h_total);
   for(int side=0;side<2;side++)if(hit_count[side]){dtoh_async(b.hit_offsets[side].data(),hit_dst[side]->p,b.hit_offsets[side].size()*sizeof(U));dtoh_async(b.hit_primes[side].data(),hit_packed[side]->p,size_t(hit_count[side])*sizeof(V));}
   dtoh_async(pos.data(),cpos.p,pos.size()*sizeof(V));dtoh_async(b.residuals.data(),cres.p,b.residuals.size()*sizeof(V));dtoh_async(b.factor_status.data(),cstat.p,b.factor_status.size()*sizeof(V));
   if(b.factor_stride){if(fac32)dtoh_async(b.factors32.data(),cfac.p,b.factors32.size()*sizeof(V));else dtoh_async(b.factors.data(),cfac.p,b.factors.size()*sizeof(U));}
   driver().synchronize_stream();
   b.candidates.resize(nk);for(V i=0;i<nk;i++)b.candidates[i]=point(t,pos[i]);
   return b;
  }
  launch_cof64_chain(CUdeviceptr(0),CUdeviceptr(0));
  cof_list.release();
 }else{
  Dev<V> cof_list(staged_cof?no:0),cof_count(staged_cof?1:0),cof_chunk_count(staged_cof&&bounded_cof?1:0);
  bool run_side0_select=false;
  if(staged_cof){
   K(cof_quick,U(no)*2,no,L0,L1,ores.p,o,b.factor_stride,statuses.p,fac.p,int(fac32),int(use_soa));
   if(use_wide)K(cof_wide_quick,U(no)*2,no,L0,L1,ores.p,statuses.p,int(use_soa));
   if(!bounded_cof||cof_allow_chunk()){
    run_side0_select=true;
    cof_count.zero();K(cof_select_side,no,no,V(0),statuses.p,cof_list.p,cof_count.p);
   }
  }
  // Merge filtered CSR hit-count D2H with cof_select_side(0) D2H into one sync.
  bool need_sync=false;
  if(!defer_csr){
   for(int side=0;side<2;side++){
    if(!csr[side].hits)continue;
    auto& f=filtered[side];
    dtoh_async(&f.hits,f.o()+U(no)*(f.wide?8:4),f.wide?8:4);
    need_sync=true;
   }
  }
  V m0=0;
  if(run_side0_select){dtoh_async(&m0,cof_count.p,sizeof(V));need_sync=true;}
  if(need_sync)driver().synchronize_stream();
  if(!defer_csr){
   current_kernel_stage()="resieve";
   for(int side=0;side<2;side++){
    auto& c=csr[side];if(!c.hits)continue;
    auto& f=filtered[side];
    if(f.hits>SIZE_MAX/sizeof(V))throw std::runtime_error("filtered CSR size overflow");
    driver().count("resieve_hits_before_filter",c.hits);driver().count("resieve_hits_after_filter",f.hits);
    if(f.hits){f.primes=std::make_unique<Dev<V>>(static_cast<size_t>(f.hits));K(hit_compact,nc,nc,m.p,o2.p,c.o(),int(c.wide),c.primes->p,f.o(),int(c.wide),f.primes->p);}
    c=std::move(f);
   }
   m.release();o2.release();
   current_kernel_stage()="cofactor";
  }
  if(bounded_cof&&!run_gpu_cof){K(cof_quick,U(no)*2,no,L0,L1,ores.p,o,b.factor_stride,statuses.p,fac.p,int(fac32),int(use_soa));K(cof_pending_cpu,U(no)*2,V(no*2),statuses.p);}
  else if(o.audit){const auto& ecm64=ecm_schedule(o.ecm_b1,o.ecm_b2);K(wide_cofactor,U(no)*2,no,L0,L1,ores.p,int(use_soa),out_pos.p,o,b.factor_stride,statuses.p,fac.p,int(fac32),ecm64.powers->p,ecm64.npowers,ecm64.primes2->p,ecm64.nprimes2);if(use_wide)K(cof_wide_quick,U(no)*2,no,L0,L1,ores.p,statuses.p,int(use_soa));}
  else{
   const EcmSchedule* ecm64=nullptr;
   for(V side=0;side<2;side++){
    V m_side=0;
    if(side==0){
     if(!run_side0_select)break;
     m_side=m0;
    }else{
     if(bounded_cof&&!cof_allow_chunk())break;
     cof_count.zero();K(cof_select_side,no,no,side,statuses.p,cof_list.p,cof_count.p);
     m_side=cof_count.get(0);
    }
    driver().count(side?"pending1":"pending0",m_side);
    if(!m_side)continue;
    if(!ecm64)ecm64=&ecm_schedule(o.ecm_b1,o.ecm_b2);
    if(!bounded_cof){
     driver().launch("cof_coop",m_side,coop_threads(m_side),cof_list.p,cof_count.p,no,L0,L1,ores.p,int(use_soa),out_pos.p,o,b.factor_stride,statuses.p,fac.p,int(fac32),ecm64->powers->p,ecm64->npowers,ecm64->primes2->p,ecm64->nprimes2);
    }else{
     Options stage64=o;
     if(policy.cof_brent_steps<stage64.rho)stage64.rho=V(policy.cof_brent_steps);
     for(V off=0;off<m_side;){
      if(!cof_allow_chunk()){driver().count("cof_budget_cpu_handoff",m_side-off);break;}
      V chunk=V(policy.cof_chunk_size(m_side-off,false));
      CUdeviceptr cptr=cof_count.p;
      if(off!=0||chunk!=m_side){cof_chunk_count.upload(&chunk);cptr=cof_chunk_count.p;}
      driver().launch("cof_coop",chunk,coop_threads(chunk),cof_list.p+U(off)*sizeof(V),cptr,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage64,b.factor_stride,statuses.p,fac.p,int(fac32),ecm64->powers->p,ecm64->npowers,ecm64->primes2->p,ecm64->nprimes2);
      ++cof_chunks;
      off+=chunk;
      if(off<m_side)driver().synchronize_stream();
     }
    }
   }
   if(!bounded_cof)K(cof_finish,U(no)*2,V(no*2),statuses.p);
  }
 }
 if(use_wide&&(!bounded_cof||run_gpu_cof)){
  Dev<V> list(no);
  Dev<WideCarry> wide_carry(size_t(no)*2);wide_carry.zero();
  V carry_skip_eligible=(std::min<V>(o.ecm_b1,100)==o.ecm_b1&&o.ecm_b2==0)?1u:0u;
  if(dev_control){
   // Issue #25: device-controlled 128-bit cofactoring. Skips sides with L_s <= 2 statically,
   // eliminates all 4 pre-syncs in throughput mode and 3 of 4 (1-side wide) in bounded mode.
   const V wide_max_grid=std::max<V>(1u,V(driver().sm_count)*4u);
   const V hist_grid=std::min<V>(V(grid(no)),256u);
   Dev<V> ordered(o.k<=4&&no>=128?no:0),hist(o.k<=4&&no>=128?129:0),offsets(o.k<=4&&no>=128?129:0);
   for(V pass=0;pass<2;pass++){
    Options stage=o;V partial=pass==0;
    if(partial){stage.curves=std::min<V>(o.curves,2);stage.ecm_b1=std::min<V>(o.ecm_b1,100);stage.ecm_b2=0;stage.rho=std::min<V>(o.rho,2048);}
    const auto& sched=ecm_schedule(stage.ecm_b1,stage.ecm_b2);
    for(V side=0;side<2;side++){
     if(!side_has_wide[side])continue;
     if(bounded_cof&&!cof_allow_chunk())break;
     V slot=pass*2+side;
     CUdeviceptr cnt_p=ctrl_ptr(24u+2u*slot),cur_p=ctrl_ptr(25u+2u*slot);
     K(cof_wide_select,no,no,side,statuses.p,list.p,cnt_p);
     if(partial){
      V max_j=bounded_cof?V(std::min<U>(policy.wide_cof_max_jobs,U(UINT32_MAX))):0u;
      V cap_j=max_j?std::min<V>(no,max_j):no;
      V gb=std::min<V>(cap_j,wide_max_grid);
      driver().launch("cof_wide_split",gb,32,list.p,cnt_p,V(1),UINT32_MAX,max_j,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
      ++cof_chunks;
      if(bounded_cof&&max_j&&no>max_j){
       V nwide=0;dtoh(&nwide,cnt_p,sizeof(V));
       CUdeviceptr chunk_cnt_p=ctrl_ptr(52);
       for(V off=max_j;off<nwide;){
        if(!cof_allow_chunk())break;
        V chunk=V(policy.cof_chunk_size(nwide-off,true));
        CK(cuMemcpyHtoDAsync_v2(chunk_cnt_p,&chunk,sizeof(V),current_stream()));driver().mark_stream_dirty();
        driver().launch("cof_wide_split",chunk,32,list.p+U(off)*sizeof(V),chunk_cnt_p,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
        ++cof_chunks;
        off+=chunk;
        if(off<nwide)driver().synchronize_stream();
       }
      }
     }else if(!bounded_cof){
      if(o.k>4||no<128){
       driver().launch("cof_wide_split",std::min<V>(no,wide_max_grid),32,list.p,cnt_p,V(1),UINT32_MAX,V(0),cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
      }else{
       hist.zero();
       driver().launch("cof_wide_hist_dev",hist_grid,BLOCK,cnt_p,V(128),no,L0,L1,ores.p,int(use_soa),list.p,hist.p);
       scan<V>(hist.p,offsets.p,129);
       driver().launch("cof_wide_order_dev",hist_grid,BLOCK,cnt_p,V(128),no,L0,L1,ores.p,int(use_soa),list.p,offsets.p,ordered.p);
       driver().launch("cof_wide_split",std::min<V>(V(127),wide_max_grid),32,list.p,cnt_p,V(1),V(128),V(0),cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
       V hi8=no>=1024?1024u:UINT32_MAX;
       driver().launch("cof_wide_split8",std::min<V>((std::min<V>(no,1023u)+3u)/4u,wide_max_grid),32,ordered.p,cnt_p,V(128),hi8,V(0),cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
       if(no>=1024){
        driver().launch("cof_wide_split4",std::min<V>((no+7u)/8u,wide_max_grid),32,ordered.p,cnt_p,V(1024),UINT32_MAX,V(0),cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible);
       }
      }
     }else{
      // Bounded full pass: launch chunk 0 slice 0 without pre-sync, then read {still_pending, nwide} in 1 D2H.
      V chunk0=V(policy.cof_chunk_size(no,true));
      V curve_slice=V(policy.wide_curves_per_slice(stage.curves));
      U brent_slice=policy.wide_brent_steps_per_slice(stage.rho);
      CUdeviceptr pend_p=ctrl_ptr(36),chunk_cnt_p=ctrl_ptr(52);
      bool do_order=(o.k<=4&&no>=128);
      if(do_order){
       hist.zero();
       driver().launch("cof_wide_hist_dev",hist_grid,BLOCK,cnt_p,V(128),no,L0,L1,ores.p,int(use_soa),list.p,hist.p);
       scan<V>(hist.p,offsets.p,129);
       driver().launch("cof_wide_order_dev",hist_grid,BLOCK,cnt_p,V(128),no,L0,L1,ores.p,int(use_soa),list.p,offsets.p,ordered.p);
      }
      Dev<Brent128Lane> brent_ckpt(size_t(chunk0)*32u);
      auto launch_slice0=[&](){
       if(!do_order){
        driver().launch("cof_wide_split_sliced",std::min<V>(chunk0,wide_max_grid),32,list.p,cnt_p,V(1),UINT32_MAX,chunk0,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
       }else{
        driver().launch("cof_wide_split_sliced",std::min<V>(std::min<V>(chunk0,127u),wide_max_grid),32,list.p,cnt_p,V(1),V(128),chunk0,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
        V hi8=no>=1024?1024u:UINT32_MAX;
        driver().launch("cof_wide_split8_sliced",std::min<V>((chunk0+3u)/4u,wide_max_grid),32,ordered.p,cnt_p,V(128),hi8,chunk0,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
        if(no>=1024){
         driver().launch("cof_wide_split4_sliced",std::min<V>((chunk0+7u)/8u,wide_max_grid),32,ordered.p,cnt_p,V(1024),UINT32_MAX,chunk0,cur_p,no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
        }
       }
      };
      if(side==1&&side_has_wide[0]){CK(cuMemsetD8Async(pend_p,0,sizeof(V),current_stream()));driver().mark_stream_dirty();}
      launch_slice0();
      ++cof_chunks;
      V rem_pending=0,nwide=0;
      dtoh_async(&rem_pending,pend_p,sizeof(V));
      dtoh_async(&nwide,cnt_p,sizeof(V));
      driver().synchronize_stream();
      if(nwide){
       V width=o.k<=4?(nwide>=1024?4:nwide>=128?8:32):32,jobs=32/width;
       CUdeviceptr work=width<32?ordered.p:list.p;
       const char* sliced_kernel=width==4?"cof_wide_split4_sliced":width==8?"cof_wide_split8_sliced":"cof_wide_split_sliced";
       V first_chunk=std::min<V>(nwide,chunk0);
       if(rem_pending){
        CUdeviceptr cptr=cnt_p;
        if(first_chunk!=nwide){CK(cuMemcpyHtoDAsync_v2(chunk_cnt_p,&first_chunk,sizeof(V),current_stream()));driver().mark_stream_dirty();cptr=chunk_cnt_p;}
        while(rem_pending){
         if(!cof_allow_chunk())break;
         CK(cuMemsetD8Async(pend_p,0,sizeof(V),current_stream()));driver().mark_stream_dirty();
         driver().launch(sliced_kernel,(first_chunk+jobs-1)/jobs,32,work,cptr,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
         ++cof_chunks;
         dtoh(&rem_pending,pend_p,sizeof(V));
        }
       }
       for(V off=first_chunk;off<nwide;){
        if(!cof_allow_chunk())break;
        V chunk=V(policy.cof_chunk_size(nwide-off,true));
        CK(cuMemcpyHtoDAsync_v2(chunk_cnt_p,&chunk,sizeof(V),current_stream()));driver().mark_stream_dirty();
        while(true){
         if(!cof_allow_chunk())break;
         CK(cuMemsetD8Async(pend_p,0,sizeof(V),current_stream()));driver().mark_stream_dirty();
         driver().launch(sliced_kernel,(chunk+jobs-1)/jobs,32,work+U(off)*sizeof(V),chunk_cnt_p,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched.powers->p,sched.npowers,sched.primes2->p,sched.nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,pend_p);
         ++cof_chunks;
         dtoh(&rem_pending,pend_p,sizeof(V));
         if(!rem_pending)break;
        }
        off+=chunk;
       }
      }
     }
     K(cof_wide_skip,U(no)*2,V(no*2),statuses.p);
    }
   }
  }else{
   Dev<V> count(1),chunk_count(bounded_cof?1:0);
   for(V pass=0;pass<2;pass++){
    Options stage=o;V partial=pass==0;
    if(partial){stage.curves=std::min<V>(o.curves,2);stage.ecm_b1=std::min<V>(o.ecm_b1,100);stage.ecm_b2=0;stage.rho=std::min<V>(o.rho,2048);}
    const EcmSchedule* sched=nullptr;
    for(V side=0;side<2;side++){
     if(!side_has_wide[side])continue;
     if(bounded_cof&&!cof_allow_chunk())break;
     count.zero();K(cof_wide_select,no,no,side,statuses.p,list.p,count.p);V nwide=count.get(0);driver().count(partial?(side?"wide_cheap1":"wide_cheap0"):(side?"wide_pending1":"wide_pending0"),nwide);
     if(nwide){
      if(!sched)sched=&ecm_schedule(stage.ecm_b1,stage.ecm_b2);
      V width=o.k<=4&&!partial?(nwide>=1024?4:nwide>=128?8:32):32,jobs=32/width;
      Dev<V> ordered(width<32?nwide:0);CUdeviceptr work=list.p;
      if(width<32){Dev<V> hist(129),offsets(129);hist.zero();K(cof_wide_hist,nwide,nwide,no,L0,L1,ores.p,int(use_soa),list.p,hist.p);scan<V>(hist.p,offsets.p,129);K(cof_wide_order,nwide,nwide,no,L0,L1,ores.p,int(use_soa),list.p,offsets.p,ordered.p);work=ordered.p;}
      const char* kernel=width==4?"cof_wide_split4":width==8?"cof_wide_split8":"cof_wide_split";
      if(!bounded_cof){
       driver().launch(kernel,(nwide+jobs-1)/jobs,32,work,count.p,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched->powers->p,sched->npowers,sched->primes2->p,sched->nprimes2,partial,wide_carry.p,carry_skip_eligible);
      }else if(partial){
       for(V off=0;off<nwide;){
        if(!cof_allow_chunk()){driver().count("wide_cof_budget_cpu_handoff",nwide-off);break;}
        V chunk=V(policy.cof_chunk_size(nwide-off,true));
        CUdeviceptr cptr=count.p;
        if(off!=0||chunk!=nwide){chunk_count.upload(&chunk);cptr=chunk_count.p;}
        driver().launch(kernel,(chunk+jobs-1)/jobs,32,work+U(off)*sizeof(V),cptr,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched->powers->p,sched->npowers,sched->primes2->p,sched->nprimes2,partial,wide_carry.p,carry_skip_eligible);
        ++cof_chunks;
        off+=chunk;
        if(off<nwide)driver().synchronize_stream();
       }
      }else{
       const char* sliced_kernel=width==4?"cof_wide_split4_sliced":width==8?"cof_wide_split8_sliced":"cof_wide_split_sliced";
       V curve_slice=V(policy.wide_curves_per_slice(stage.curves));
       U brent_slice=policy.wide_brent_steps_per_slice(stage.rho);
       Dev<V> still_pending(1);
       for(V off=0;off<nwide;){
        if(!cof_allow_chunk()){driver().count("wide_cof_budget_cpu_handoff",nwide-off);break;}
        V chunk=V(policy.cof_chunk_size(nwide-off,true));
        CUdeviceptr cptr=count.p;
        if(off!=0||chunk!=nwide){chunk_count.upload(&chunk);cptr=chunk_count.p;}
        Dev<Brent128Lane> brent_ckpt(size_t(chunk)*width);
        while(true){
         if(!cof_allow_chunk()){driver().count("wide_cof_budget_cpu_handoff",nwide-off);break;}
         still_pending.zero();
         driver().launch(sliced_kernel,(chunk+jobs-1)/jobs,32,work+U(off)*sizeof(V),cptr,V(0),UINT32_MAX,V(0),CUdeviceptr(0),no,L0,L1,ores.p,int(use_soa),out_pos.p,stage,b.factor_stride,statuses.p,fac.p,int(fac32),sched->powers->p,sched->npowers,sched->primes2->p,sched->nprimes2,partial,wide_carry.p,carry_skip_eligible,curve_slice,brent_slice,brent_ckpt.p,still_pending.p);
         ++cof_chunks;
         V rem_pending=still_pending.get(0);
         if(!rem_pending)break;
        }
        off+=chunk;
       }
      }
     }
     K(cof_wide_skip,U(no)*2,V(no*2),statuses.p);
    }
   }
  }
  if(bounded_cof)K(cof_pending_cpu,U(no)*2,V(no*2),statuses.p);
 }else if(bounded_cof){
  if(run_gpu_cof)K(cof_pending_cpu,U(no)*2,V(no*2),statuses.p);
 }else if(has_wide)K(cof_wide_cpu,U(no)*2,V(no*2),statuses.p);
 // Compact surviving candidates (accepted, CPU fallback, or arithmetic error) before D2H;
 // audit/exact-audit modes retain all filtered candidates for reference comparisons.
 current_kernel_stage()="certificate";
 b.filtered_candidates=no;
 if(keep_rejected){
  cs_stats.uncompacted_tiles.fetch_add(1,std::memory_order_relaxed);
  cs_stats.kept.fetch_add(no,std::memory_order_relaxed);
  Dev<V> keep(o.audit?0:no);if(!o.audit)K(cof_keep,no,no,statuses.p,keep.p,CUdeviceptr(0));
  std::array<std::unique_ptr<Dev<U>>,2> hit_dst;
  std::array<U,2> hit_count{0,0};
  for(int side=0;side<2;side++){
   b.hit_offsets[side].assign(size_t(no)+1,0);auto& c=csr[side];if(!c.hits)continue;
   Dev<U> sizes(no+1);hit_dst[side]=std::make_unique<Dev<U>>(no+1);sizes.zero();
   if(defer_csr)K(hit_sizes_idx,no,no,keep.p,CUdeviceptr(0),out_orig.p,c.o(),int(c.wide),sizes.p,1);
   else K(hit_sizes,no,no,keep.p,CUdeviceptr(0),c.o(),int(c.wide),sizes.p,1);
   scan<U>(sizes.p,hit_dst[side]->p,no+1);
  }
  bool need_hit_sync=false;
  for(int side=0;side<2;side++){
   if(!hit_dst[side])continue;
   dtoh_async(&hit_count[side],hit_dst[side]->p+U(no)*sizeof(U),sizeof(U));
   need_hit_sync=true;
  }
  if(need_hit_sync)driver().synchronize_stream();
  for(int side=0;side<2;side++)if(hit_count[side]>SIZE_MAX/sizeof(V))throw std::runtime_error("certificate size overflow");
  std::array<std::unique_ptr<Dev<V>>,2> hit_packed;
  for(int side=0;side<2;side++){
   auto& c=csr[side];
   if(hit_count[side]){
    hit_packed[side]=std::make_unique<Dev<V>>(static_cast<size_t>(hit_count[side]));
    if(defer_csr)K(hit_compact_idx,no,no,keep.p,CUdeviceptr(0),out_orig.p,c.o(),int(c.wide),c.primes->p,hit_dst[side]->p,1,hit_packed[side]->p);
    else K(hit_compact,no,no,keep.p,CUdeviceptr(0),c.o(),int(c.wide),c.primes->p,hit_dst[side]->p,1,hit_packed[side]->p);
    b.hit_primes[side].resize(static_cast<size_t>(hit_count[side]));
   }
   c=Csr{};
  }
  std::vector<V> pos(no);err=0;b.residuals.resize(size_t(no)*R);b.factor_status.resize(size_t(no)*2);
  if(b.factor_stride){
   if(fac32)b.factors32.resize(size_t(no)*2*b.factor_stride);
   else b.factors.resize(size_t(no)*2*b.factor_stride);
  }
  size_t d2h_total=pos.size()*sizeof(V)+b.residuals.size()*sizeof(V)+b.factor_status.size()*sizeof(V);
  if(b.factor_stride)d2h_total+=fac32?b.factors32.size()*sizeof(V):b.factors.size()*sizeof(U);
  for(int side=0;side<2;side++)if(hit_count[side])d2h_total+=b.hit_offsets[side].size()*sizeof(U)+size_t(hit_count[side])*sizeof(V);
  dtoh_reserve(d2h_total);
  for(int side=0;side<2;side++){
   if(hit_count[side]){
    dtoh_async(b.hit_offsets[side].data(),hit_dst[side]->p,b.hit_offsets[side].size()*sizeof(U));
    dtoh_async(b.hit_primes[side].data(),hit_packed[side]->p,size_t(hit_count[side])*sizeof(V));
   }
  }
  dtoh_async(pos.data(),out_pos.p,pos.size()*sizeof(V));
  dtoh_async(b.residuals.data(),ores.p,b.residuals.size()*sizeof(V));
  dtoh_async(b.factor_status.data(),statuses.p,b.factor_status.size()*sizeof(V));
  if(b.factor_stride){
   if(fac32)dtoh_async(b.factors32.data(),fac.p,b.factors32.size()*sizeof(V));
   else dtoh_async(b.factors.data(),fac.p,b.factors.size()*sizeof(U));
  }
  dtoh_async(&err,error_p,sizeof(V));driver().synchronize_stream();
  if(err)throw std::logic_error("GPU residual width overflow");
  b.candidates.resize(no);for(V i=0;i<no;i++)b.candidates[i]=point(t,pos[i]);
  U gs=0,gr=0,ok=0,ok0=0,ok1=0;
  for(V i=0;i<no;i++){V s0=b.factor_status[2*i],s1=b.factor_status[2*i+1];gs+=(s0!=COF_STATUS_FALLBACK)+(s1!=COF_STATUS_FALLBACK);gr+=(s0==COF_STATUS_REJECT)+(s1==COF_STATUS_REJECT);bool x=s0<COF_STATUS_ARITH_ERROR,y=s1<COF_STATUS_ARITH_ERROR;ok0+=x;ok1+=y;ok+=x&&y;}
  b.gpu_cofactor_sides=gs;b.gpu_rejected_sides=gr;
  if(driver().profile){driver().count("cof_ok0",ok0);driver().count("cof_ok1",ok1);driver().count("cof_both",ok);}
  return b;
 }
 cs_stats.compacted_tiles.fetch_add(1,std::memory_order_relaxed);
 Dev<V> keep(no+1),koff(no+1);keep.zero();
 CUdeviceptr stats_p=ctrl_ptr(40);
 K(cof_keep,no,no,statuses.p,keep.p,stats_p);scan<V>(keep.p,koff.p,no+1);
 // Merge cof_keep and hit_sizes into one sync (Issue #3 / PERF-03): sizes[nk..no]
 // remain zero, so hit_dst[side][0..nk] are the exact nk+1 offsets and hit_dst[side][no]
 // equals hit_count[side].
 std::array<std::unique_ptr<Dev<U>>,2> hit_dst;
 std::array<U,2> hit_count{0,0};
 for(int side=0;side<2;side++){
  auto& c=csr[side];if(!c.hits)continue;
  Dev<U> sizes(no+1);hit_dst[side]=std::make_unique<Dev<U>>(no+1);sizes.zero();
  if(defer_csr)K(hit_sizes_idx,no,no,keep.p,koff.p,out_orig.p,c.o(),int(c.wide),sizes.p,1);
  else K(hit_sizes,no,no,keep.p,koff.p,c.o(),int(c.wide),sizes.p,1);
  scan<U>(sizes.p,hit_dst[side]->p,no+1);
 }
 V nk=0;err=0;U st[5]={};
 dtoh_async(&nk,koff.p+U(no)*sizeof(V),sizeof(V));
 dtoh_async(st,stats_p,sizeof(st));
 dtoh_async(&err,error_p,sizeof(V));
 for(int side=0;side<2;side++){
  if(hit_dst[side])dtoh_async(&hit_count[side],hit_dst[side]->p+U(no)*sizeof(U),sizeof(U));
 }
 driver().synchronize_stream();
 if(err)throw std::logic_error("GPU residual width overflow");
 b.gpu_cofactor_sides=st[0];b.gpu_rejected_sides=st[1];
 cs_stats.kept.fetch_add(nk,std::memory_order_relaxed);
 if(driver().profile){driver().count("cof_ok0",st[2]);driver().count("cof_ok1",st[3]);driver().count("cof_both",st[4]);driver().count("cof_kept",nk);}
 if(!nk){b.hit_offsets[0].assign(1,0);b.hit_offsets[1].assign(1,0);return b;}
 for(int side=0;side<2;side++){
  b.hit_offsets[side].assign(size_t(nk)+1,0);
  if(hit_count[side]>SIZE_MAX/sizeof(V))throw std::runtime_error("certificate size overflow");
 }
 std::array<std::unique_ptr<Dev<V>>,2> hit_packed;
 for(int side=0;side<2;side++){
  auto& c=csr[side];
  if(hit_count[side]){
   hit_packed[side]=std::make_unique<Dev<V>>(static_cast<size_t>(hit_count[side]));
   if(defer_csr)K(hit_compact_idx,no,no,keep.p,koff.p,out_orig.p,c.o(),int(c.wide),c.primes->p,hit_dst[side]->p,1,hit_packed[side]->p);
   else K(hit_compact,no,no,keep.p,koff.p,c.o(),int(c.wide),c.primes->p,hit_dst[side]->p,1,hit_packed[side]->p);
   b.hit_primes[side].resize(static_cast<size_t>(hit_count[side]));
  }
  c=Csr{};
 }
 const U pre_bytes=(U(out_pos.n)+U(ores.n)+U(statuses.n)+U(fac.n))*sizeof(V);
 auto overlap_start=std::chrono::steady_clock::now();
 Dev<V> cpos(nk),cres(size_t(nk)*R),cstat(size_t(nk)*2),cfac(size_t(nk)*2*b.factor_stride*(fac32?1:2));
 const U post_bytes=(U(cpos.n)+U(cres.n)+U(cstat.n)+U(cfac.n))*sizeof(V);
 K(cof_compact,no,no,R,b.factor_stride,int(fac32),int(use_soa),keep.p,koff.p,out_pos.p,ores.p,statuses.p,fac.p,cpos.p,cres.p,cstat.p,cfac.p);
 out_pos.release();ores.release();statuses.release();fac.release();keep.release();koff.release();out_orig.release();
 U overlap_ns=U(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-overlap_start).count());
 CompactionStats::peak(cs_stats.pre_peak,pre_bytes);
 CompactionStats::peak(cs_stats.post_peak,post_bytes);
 CompactionStats::peak(cs_stats.overlap_peak,pre_bytes+post_bytes);
 cs_stats.overlap_ns_total.fetch_add(overlap_ns,std::memory_order_relaxed);
 CompactionStats::peak(cs_stats.overlap_ns_max,overlap_ns);
 std::vector<V> pos(nk);b.residuals.resize(size_t(nk)*R);b.factor_status.resize(size_t(nk)*2);
 if(b.factor_stride){
  if(fac32)b.factors32.resize(size_t(nk)*2*b.factor_stride);
  else b.factors.resize(size_t(nk)*2*b.factor_stride);
 }
 size_t d2h_total=pos.size()*sizeof(V)+b.residuals.size()*sizeof(V)+b.factor_status.size()*sizeof(V);
 if(b.factor_stride)d2h_total+=fac32?b.factors32.size()*sizeof(V):b.factors.size()*sizeof(U);
 for(int side=0;side<2;side++)if(hit_count[side])d2h_total+=b.hit_offsets[side].size()*sizeof(U)+size_t(hit_count[side])*sizeof(V);
 dtoh_reserve(d2h_total);
 for(int side=0;side<2;side++){
  if(hit_count[side]){
   dtoh_async(b.hit_offsets[side].data(),hit_dst[side]->p,b.hit_offsets[side].size()*sizeof(U));
   dtoh_async(b.hit_primes[side].data(),hit_packed[side]->p,size_t(hit_count[side])*sizeof(V));
  }
 }
 dtoh_async(pos.data(),cpos.p,pos.size()*sizeof(V));
 dtoh_async(b.residuals.data(),cres.p,b.residuals.size()*sizeof(V));
 dtoh_async(b.factor_status.data(),cstat.p,b.factor_status.size()*sizeof(V));
 if(b.factor_stride){
  if(fac32)dtoh_async(b.factors32.data(),cfac.p,b.factors32.size()*sizeof(V));
  else dtoh_async(b.factors.data(),cfac.p,b.factors.size()*sizeof(U));
 }
 driver().synchronize_stream();
 b.candidates.resize(nk);for(V i=0;i<nk;i++)b.candidates[i]=point(t,pos[i]);
 return b;
}
// Bounded chunks: a tile whose candidates exceed GNFS_CANDIDATE_CHUNK (2^21) is split
// by rows, so every resieve/cofactor buffer of a chunk is bounded by the chunk; --all
// (about 0.61 of the points are candidates) splits before sieving. CUDA allocation
// exhaustion also splits. Row splitting preserves row-major candidate order and
// logical tile coordinates; at h=1 split columns.
static WideBatch gpu_split(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec sp,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound,bool keep_rejected){
 bool one=t.h==1&&t.w==1;if(!one&&U(t.w)*t.h>driver().dispatch.point_limit())driver().count("dispatch_chunk_presplits",1);
 else if(o.all&&!one&&U(t.w)*t.h>U(candidate_chunk())*3/2)driver().count("candidate_chunk_presplits",1);
 else try{auto batch=gpu_wide_chunk(t,base,extra,o,sp,coeff,signs,bound,keep_rejected);entry_chunk_complete();return batch;}catch(const ChunkSplit&){driver().count("candidate_chunk_splits",1);entry_chunk_complete();}catch(const CudaError& e){if(e.code!=2)throw;if(one)throw std::runtime_error(std::string("GPU memory budget cannot fit the minimum chunk and resident tables: ")+e.what());driver().discard_staged();driver().synchronize_stream();stream_holds().clear();pool().completed();pool().trim();driver().count("memory_chunk_splits",1);}
 Tile left=t,right=t;V offset;
 if(t.h>1){left.h=t.h/2;right.h=t.h-left.h;right.j0+=left.h;offset=left.h*t.w;}
 else{left.w=t.w/2;right.w=t.w-left.w;right.lo+=left.w;offset=left.w;}
 entry_context().split=true;
 auto a=gpu_split(left,base,extra,o,sp,coeff,signs,bound,keep_rejected),b=gpu_split(right,base,extra,o,sp,coeff,signs,bound,keep_rejected);
 for(auto& c:b.candidates)c.pos+=offset;
 a.points+=b.points;a.rejected+=b.rejected;a.filtered_candidates+=b.filtered_candidates;a.gpu_cofactor_sides+=b.gpu_cofactor_sides;a.gpu_rejected_sides+=b.gpu_rejected_sides;
 a.candidates.insert(a.candidates.end(),b.candidates.begin(),b.candidates.end());a.residuals.insert(a.residuals.end(),b.residuals.begin(),b.residuals.end());a.factor_status.insert(a.factor_status.end(),b.factor_status.begin(),b.factor_status.end());a.factors.insert(a.factors.end(),b.factors.begin(),b.factors.end());a.factors32.insert(a.factors32.end(),b.factors32.begin(),b.factors32.end());a.factor_stride=std::max(a.factor_stride,b.factor_stride);for(int side=0;side<2;side++){U start=a.hit_primes[side].size();for(size_t i=1;i<b.hit_offsets[side].size();i++)a.hit_offsets[side].push_back(start+b.hit_offsets[side][i]);a.hit_primes[side].insert(a.hit_primes[side].end(),b.hit_primes[side].begin(),b.hit_primes[side].end());}return a;
}
WideBatch gpu_wide_batch(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec sp,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound,const std::shared_ptr<const FactorBaseIdentity>& identity,bool reuse_entries,bool keep_rejected){
 // The pipeline may call from a worker thread; bind the primary context there.
 driver().check(driver().cuCtxSetCurrent(driver().ctx),"cuCtxSetCurrent");
 static std::mutex budget_mutex;std::unique_lock<std::mutex> budget_lock(budget_mutex,std::defer_lock);if(memory_budget_override)budget_lock.lock();
 entry_context()={identity,reuse_entries};
 auto sorted=[](const std::vector<FBRoot>& v){return std::is_sorted(v.begin(),v.end(),[](const FBRoot& a,const FBRoot& b){return a.mod<b.mod;});};
 StreamLease lease; // this tile's work runs on its own stream, concurrently with other tiles
 for(int side=0;side<2;side++){ResidentLock resident_lock;auto& r=resident()[size_t(side)];bool fresh=r.identity!=identity||r.host!=base[side]->data()||r.n!=base[side]->size();if((fresh&&!sorted(*base[side]))||!sorted(extra[side]))throw std::logic_error("factor-base roots must be sorted by modulus");} // the base is checked once per upload
 return gpu_split(t,base,extra,o,sp,coeff,signs,bound,keep_rejected);
}

}
