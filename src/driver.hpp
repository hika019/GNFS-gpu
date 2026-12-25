#pragma once
#include "log.hpp"
#include "kernel_timing.hpp"
#include "dispatch_policy.hpp"
#include <atomic>
#include <memory>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <string>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define CUDA_CALL __stdcall
#else
#include <dlfcn.h>
#include <unistd.h>
#define CUDA_CALL
#endif
namespace gnfs {
namespace fs=std::filesystem;
inline fs::path executable_path(){
#ifdef _WIN32
 std::wstring b(32768,L'\0'); auto n=GetModuleFileNameW(nullptr,b.data(),DWORD(b.size()));if(!n||n>=b.size())throw std::runtime_error("GetModuleFileNameW failed");b.resize(n);return b;
#else
 return fs::read_symlink("/proc/self/exe");
#endif
}
inline fs::path nvrtc_path(){
#ifdef _WIN32
 const std::string filename="nvrtc64_130_0.dll";
#else
 const std::string filename="libnvrtc.so.13";
#endif
 if(auto p=std::getenv("GNFS_NVRTC"))return fs::path(p);
 auto exe=executable_path();auto manifest=exe;manifest+=".runfiles_manifest";
 std::vector<fs::path> manifests{manifest};if(auto p=std::getenv("RUNFILES_MANIFEST_FILE"))manifests.insert(manifests.begin(),p);
 for(auto m:manifests){std::ifstream f(m);std::string line;while(std::getline(f,line)){auto at=line.find(' ');if(at==std::string::npos)continue;auto key=line.substr(0,at);if(key.size()>filename.size()&&key.compare(key.size()-filename.size(),filename.size(),filename)==0&&key[key.size()-filename.size()-1]=='/')return fs::path(line.substr(at+1));}}
 auto dir=exe;dir+=".runfiles";std::vector<fs::path> roots{dir};if(auto p=std::getenv("RUNFILES_DIR"))roots.insert(roots.begin(),p);
 for(auto root:roots){std::error_code ec;for(fs::directory_iterator i(root,ec),end;i!=end&&!ec;i.increment(ec)){for(auto sub:{"bin/x64","bin","lib/x64","lib","lib64"}){auto p=i->path()/sub/filename;if(fs::exists(p,ec))return p;ec.clear();}}}
 throw std::runtime_error("NVRTC runfile not found; use bazel run or set GNFS_NVRTC to absolute library path");
}
struct Library{
#ifdef _WIN32
 HMODULE h; explicit Library(const fs::path& p,bool full=false):h(full?LoadLibraryExW(p.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH):LoadLibraryW(p.c_str())){if(!h)throw std::runtime_error("LoadLibrary failed: "+p.string()+" error "+std::to_string(GetLastError()));} ~Library(){FreeLibrary(h);} template<class T>T sym(const char* n){auto p=GetProcAddress(h,n);if(!p)throw std::runtime_error(std::string("missing symbol ")+n);return reinterpret_cast<T>(p);} template<class T>T try_sym(const char* n){auto p=GetProcAddress(h,n);return p?reinterpret_cast<T>(p):nullptr;}
#else
 void* h;explicit Library(const fs::path& p,bool global=false):h(dlopen(p.c_str(),RTLD_NOW|(global?RTLD_GLOBAL:RTLD_LOCAL))){if(!h)throw std::runtime_error(std::string("dlopen: ")+dlerror());}~Library(){dlclose(h);} template<class T>T sym(const char* n){auto p=dlsym(h,n);if(!p)throw std::runtime_error(std::string("missing symbol ")+n);return reinterpret_cast<T>(p);} template<class T>T try_sym(const char* n){auto p=dlsym(h,n);return p?reinterpret_cast<T>(p):nullptr;}
#endif
 Library(const Library&)=delete;
};
// Compile the real GNFS device source without creating a CUDA context.
std::vector<char> compile_device_code(int major,int minor,bool cache=false);
using CUdeviceptr=unsigned long long;using Handle=void*;
// rank has nw uint32 words; count is a separate scalar. Tail bits must be zero.
void gpu_bitmap_rank(CUdeviceptr bits,CUdeviceptr rank,CUdeviceptr count,unsigned nw);
// CUDA stream used by launches and memory operations issued from this host thread
// (nullptr = legacy default stream). gpu_wide_batch leases one per tile in flight.
inline Handle& current_stream(){thread_local Handle s=nullptr;return s;}
inline const char*& current_kernel_stage(){thread_local const char* s="setup";return s;}
struct CudaError: std::runtime_error { int code; CudaError(int r,const std::string& s):std::runtime_error(s),code(r){} };
struct Driver {
#ifdef _WIN32
 Library lib{L"nvcuda.dll"};
#else
 Library lib{"libcuda.so.1"};
#endif
#define API(name,signature) using name##_t=int(CUDA_CALL*)signature; name##_t name=lib.sym<name##_t>(#name)
 API(cuInit,(unsigned)); API(cuDeviceGet,(int*,int)); API(cuDeviceGetAttribute,(int*,int,int)); API(cuDevicePrimaryCtxRetain,(Handle*,int)); API(cuDevicePrimaryCtxRelease_v2,(int)); API(cuCtxSetCurrent,(Handle)); API(cuModuleLoadData,(Handle*,const void*)); API(cuModuleUnload,(Handle)); API(cuModuleGetFunction,(Handle*,Handle,const char*)); API(cuMemAlloc_v2,(CUdeviceptr*,size_t)); API(cuMemFree_v2,(CUdeviceptr)); API(cuMemcpyHtoD_v2,(CUdeviceptr,const void*,size_t)); API(cuMemcpyDtoH_v2,(void*,CUdeviceptr,size_t)); API(cuMemcpyDtoD_v2,(CUdeviceptr,CUdeviceptr,size_t)); API(cuMemsetD8_v2,(CUdeviceptr,unsigned char,size_t)); API(cuLaunchKernel,(Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void**,void**)); API(cuCtxSynchronize,()); API(cuGetErrorString,(int,const char**)); API(cuFuncGetAttribute,(int*,int,Handle));
 API(cuStreamCreate,(Handle*,unsigned)); API(cuStreamSynchronize,(Handle)); API(cuMemcpyHtoDAsync_v2,(CUdeviceptr,const void*,size_t,Handle)); API(cuMemcpyDtoHAsync_v2,(void*,CUdeviceptr,size_t,Handle)); API(cuMemsetD8Async,(CUdeviceptr,unsigned char,size_t,Handle));
 API(cuMemHostAlloc,(void**,size_t,unsigned)); API(cuMemFreeHost,(void*));
 API(cuEventCreate,(Handle*,unsigned)); API(cuEventDestroy_v2,(Handle)); API(cuEventRecord,(Handle,Handle)); API(cuEventSynchronize,(Handle)); API(cuEventElapsedTime,(float*,Handle,Handle));
 API(cuMemGetInfo_v2,(size_t*,size_t*)); API(cuEventQuery,(Handle));
 API(cuStreamWaitEvent,(Handle,Handle,unsigned));
#undef API
#define OPT_API(name,signature) using name##_t=int(CUDA_CALL*)signature; name##_t name=lib.try_sym<name##_t>(#name)
 OPT_API(cuFuncSetAttribute,(Handle,int,int));
 OPT_API(cuMemAllocAsync,(CUdeviceptr*,size_t,Handle));
 OPT_API(cuMemFreeAsync,(CUdeviceptr,Handle));
 OPT_API(cuDeviceGetDefaultMemPool,(Handle*,int));
 OPT_API(cuMemPoolSetAttribute,(Handle,int,void*));
 OPT_API(cuMemPoolGetAttribute,(Handle,int,void*));
 OPT_API(cuMemPoolTrimTo,(Handle,size_t));
 OPT_API(cuStreamBeginCapture_v2,(Handle,int));
 OPT_API(cuStreamEndCapture,(Handle,Handle*));
 OPT_API(cuGraphInstantiateWithFlags,(Handle*,Handle,unsigned long long));
 OPT_API(cuGraphExecUpdate_v2,(Handle,Handle,void*));
 OPT_API(cuGraphLaunch,(Handle,Handle));
 OPT_API(cuGraphExecDestroy,(Handle));
 OPT_API(cuGraphDestroy,(Handle));
#undef OPT_API
 void check(int r,const char* n){if(r){const char* s=nullptr;cuGetErrorString(r,&s);throw CudaError(r,std::string(n)+": "+(s?s:std::to_string(r)));}}
 DispatchPolicy dispatch;std::atomic<bool> dispatch_failed{false};std::atomic<unsigned long long> dispatch_syncs{0};
 int dev=0,mem_pools_supported=0,max_shared_bytes=48*1024,max_optin_shared_bytes=48*1024,sm_count=0,max_threads_per_sm=0,cof_coop_max_threads=512;Handle ctx=nullptr,module=nullptr;std::unordered_map<std::string,Handle> kernels;std::unordered_map<Handle,unsigned> func_shared_cap;
 bool has_cuda_graphs()const{return cuStreamBeginCapture_v2&&cuStreamEndCapture&&cuGraphInstantiateWithFlags&&cuGraphLaunch&&cuGraphExecDestroy&&cuGraphDestroy;}
 unsigned max_dynamic_shared_bytes()const{int m=cuFuncSetAttribute?std::max(max_shared_bytes,max_optin_shared_bytes):max_shared_bytes;return m>0?unsigned(m):0u;}
 void ensure_dynamic_shared(Handle f,unsigned shared,const char* name){
  if(shared<=unsigned(max_shared_bytes))return;
  if(!cuFuncSetAttribute||shared>unsigned(max_optin_shared_bytes))throw std::runtime_error(std::string(name)+": requested dynamic shared memory ("+std::to_string(shared)+") exceeds device opt-in limit ("+std::to_string(max_optin_shared_bytes)+")");
  std::lock_guard<std::mutex> l(mutex);
  auto& cap=func_shared_cap[f];
  if(cap<shared){check(cuFuncSetAttribute(f,8/*CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES*/,int(shared)),"cuFuncSetAttribute");cap=shared;}
 }
 bool has_async_mempool()const{return mem_pools_supported!=0&&cuMemAllocAsync&&cuMemFreeAsync&&cuDeviceGetDefaultMemPool&&cuMemPoolSetAttribute&&cuMemPoolGetAttribute&&cuMemPoolTrimTo;}
 Driver(); ~Driver(){if(ctx)cuCtxSetCurrent(ctx);report();timers.clear();pinned.clear();if(module)cuModuleUnload(module);if(ctx){cuCtxSetCurrent(nullptr);cuDevicePrimaryCtxRelease_v2(dev);}}
 bool timing=std::getenv("GNFS_KERNEL_TIMING")&&std::string(std::getenv("GNFS_KERNEL_TIMING"))=="1";unsigned sample_every=1;
 bool sync_event_enabled=!(std::getenv("GNFS_SYNC_EVENT")&&std::strcmp(std::getenv("GNFS_SYNC_EVENT"),"0")==0);
 bool use_sync_event()const{const char* v=std::getenv("GNFS_SYNC_EVENT");return v?std::strcmp(v,"0")!=0:sync_event_enabled;}
 using Timer=KernelTiming<Driver>;std::map<Handle,std::unique_ptr<Timer>> timers;
 static Timer*& active_timer(){thread_local Timer* p=nullptr;return p;}
 // Per-stream reusable pinned host buffers (Issue #3 / #25): a 4 KiB scalar
 // buffer for Dev::get / batched scalar D2H reads and a bounded (up to 8 MiB)
 // staging buffer for vector D2H transfers, freed in ~Driver() before ctx release.
 struct PinnedBuffer {
  static constexpr size_t SCALAR_CAP=4096;
  static constexpr size_t STAGING_CAP=8u*1024*1024;
  struct Pending{void* dst;const void* src;size_t bytes;};
  Driver* drv=nullptr;
  Handle sync_event=nullptr;
  bool dirty=false;
  unsigned char* scalar=nullptr;
  unsigned char* staging=nullptr;
  size_t staging_cap=0,scalar_used=0,staging_used=0;
  std::vector<Pending> pending;
  explicit PinnedBuffer(Driver* d):drv(d){}
  PinnedBuffer(const PinnedBuffer&)=delete;
  PinnedBuffer& operator=(const PinnedBuffer&)=delete;
  ~PinnedBuffer(){
   if(sync_event&&drv)drv->cuEventDestroy_v2(sync_event);
   if(scalar&&drv)drv->cuMemFreeHost(scalar);
   if(staging&&drv)drv->cuMemFreeHost(staging);
  }
  static size_t align16(size_t n){return (n+15u)&~size_t(15u);}
  void reserve(size_t want){
   if(staging_used||!want||want<=staging_cap)return;
   size_t target=std::min(want,STAGING_CAP);
   if(target<=staging_cap)return;
   size_t cap=65536;
   while(cap<target&&cap<STAGING_CAP)cap<<=1;
   cap=std::min(cap,STAGING_CAP);
   void* p=nullptr;
   if(drv->cuMemHostAlloc(&p,cap,0)!=0)return;
   if(staging)drv->cuMemFreeHost(staging);
   staging=static_cast<unsigned char*>(p);
   staging_cap=cap;
  }
  void* stage(void* dst,size_t bytes){
   if(!bytes)return nullptr;
   size_t a=align16(bytes);
   if(bytes<=256){
    if(!scalar){
     void* p=nullptr;
     if(drv->cuMemHostAlloc(&p,SCALAR_CAP,0)==0)scalar=static_cast<unsigned char*>(p);
    }
    if(scalar&&scalar_used+a<=SCALAR_CAP){
     void* p=scalar+scalar_used;scalar_used+=a;
     pending.push_back({dst,p,bytes});
     return p;
    }
   }
   if(bytes<=STAGING_CAP){
    if(!staging_used&&a>staging_cap)reserve(a);
    if(staging&&staging_used+a<=staging_cap){
     void* p=staging+staging_used;staging_used+=a;
     pending.push_back({dst,p,bytes});
     return p;
    }
   }
   return nullptr;
  }
  void complete(){
   for(const auto& e:pending)std::memcpy(e.dst,e.src,e.bytes);
   pending.clear();scalar_used=0;staging_used=0;
  }
  void discard() noexcept {pending.clear();scalar_used=0;staging_used=0;}
 };
 std::map<Handle,std::unique_ptr<PinnedBuffer>> pinned;
 static PinnedBuffer*& active_pinned(){thread_local PinnedBuffer* p=nullptr;return p;}
 PinnedBuffer* current_pinned(){
  if(auto* p=active_pinned())return p;
  Handle s=current_stream();
  std::lock_guard<std::mutex> l(mutex);
  auto& p=pinned[s];
  if(!p)p=std::make_unique<PinnedBuffer>(this);
  return p.get();
 }
 void discard_staged() noexcept {
  if(auto* p=active_pinned()){p->discard();return;}
  std::lock_guard<std::mutex> l(mutex);
  auto it=pinned.find(current_stream());
  if(it!=pinned.end())it->second->discard();
 }
 void mark_stream_dirty(){
  if(auto* p=active_pinned()){p->dirty=true;return;}
  current_pinned()->dirty=true;
 }
 Handle event_create(){Handle e=nullptr;check(cuEventCreate(&e,0),"cuEventCreate");return e;}
 void event_destroy(Handle e){if(e)cuEventDestroy_v2(e);}
 void event_record(Handle e){check(cuEventRecord(e,current_stream()),"cuEventRecord");}
 double event_elapsed(Handle a,Handle b){float ms=0;check(cuEventElapsedTime(&ms,a,b),"cuEventElapsedTime");return ms;}
 void attach_timer(Handle stream){current_kernel_stage()="setup";std::lock_guard<std::mutex> l(mutex);auto& p=pinned[stream];if(!p)p=std::make_unique<PinnedBuffer>(this);active_pinned()=p.get();if(!timing)return;auto& t=timers[stream];if(!t)t=std::make_unique<Timer>(*this,sample_every);active_timer()=t.get();}
 void synchronize_stream(){
  auto* pb=active_pinned();
  if(!pb)pb=current_pinned();
  try{
   if(!profile&&use_sync_event()){
    if(!pb->sync_event)check(cuEventCreate(&pb->sync_event,2/*CU_EVENT_DISABLE_TIMING*/),"cuEventCreate");
    check(cuEventRecord(pb->sync_event,current_stream()),"cuEventRecord");
    check(cuEventSynchronize(pb->sync_event),"cuEventSynchronize");
   }else{
    check(cuStreamSynchronize(current_stream()),"cuStreamSynchronize");
   }
   pb->complete();
   pb->dirty=false;
   if(active_timer())active_timer()->drain(dispatch.observed_limit_ms());
  }
  catch(...){if(pb){pb->discard();pb->dirty=true;}if(dispatch.bounded)dispatch_failed=true;throw;}
 }
 void synchronize_if_dirty(){
  auto* pb=active_pinned();
  if(!pb){std::lock_guard<std::mutex> l(mutex);auto it=pinned.find(current_stream());if(it!=pinned.end())pb=it->second.get();}
  if((!pb||(!pb->dirty&&pb->pending.empty()))&&(!active_timer()||active_timer()->pending_count()==0))return;
  synchronize_stream();
 }
 void detach_timer(){active_timer()=nullptr;active_pinned()=nullptr;}
 void report_timing(){if(!timing)return;std::map<std::string,KernelStats> all;size_t pairs=0,pending=0;for(auto& kv:timers){pairs+=kv.second->event_pairs();pending+=kv.second->pending_count();for(auto& s:kv.second->stats)all[s.first].merge(s.second);}
  fprintf(stderr,"%skernel_timing sample_every=%u streams=%zu event_pairs=%zu pending=%zu extra_syncs=%llu\n",log_stamp().c_str(),sample_every,timers.size(),pairs,pending,dispatch_syncs.load());
  for(auto& kv:all){auto at=kv.first.find('/');auto& s=kv.second;fprintf(stderr,"%skernel_time stage=%s kernel=%s launches=%llu samples=%llu dropped=%llu sample_ms=%.9g estimated_ms=%.9g min_ms=%.9g max_ms=%.9g p50_upper_ms=%.9g p95_upper_ms=%.9g p99_upper_ms=%.9g\n",log_stamp().c_str(),kv.first.substr(0,at).c_str(),kv.first.substr(at+1).c_str(),(unsigned long long)s.launches,(unsigned long long)s.samples,(unsigned long long)s.dropped,s.total_ms,s.samples?s.total_ms*s.launches/s.samples:0,s.samples?s.min_ms:0,s.max_ms,s.quantile(.5),s.quantile(.95),s.quantile(.99));}}
 // GNFS_PROFILE=1 synchronizes after every launch and reports per-kernel wall time at exit (diagnostics only).
 // Profiling also runs one tile at a time (the host pipeline checks profile).
 bool profile=std::getenv("GNFS_PROFILE")!=nullptr;std::unordered_map<std::string,std::pair<double,unsigned long long>> profile_time;std::unordered_map<std::string,unsigned long long> profile_count;void count(const std::string& k,unsigned long long v){if(profile){std::lock_guard<std::mutex> l(mutex);profile_count[k]+=v;}}void peak(const std::string& k,unsigned long long v){if(profile){std::lock_guard<std::mutex> l(mutex);auto& x=profile_count[k];if(v>x)x=v;}}
 std::mutex mutex; // guards the kernel-handle cache and the profile counters across tile threads
 // Issue #25: lock-free per-thread kernel handle cache keyed by (module, name),
 // eliminating global mutex contention and std::string allocation on every kernel launch.
 struct ThreadFuncCache {
  static constexpr size_t SLOTS=128;
  struct Entry{const char* key=nullptr;Handle func=nullptr;};
  Handle mod=nullptr;
  Entry entries[SLOTS]={};
  static size_t hash_str(const char* s){size_t h=14695981039346656037ULL;for(;*s;++s){h^=static_cast<unsigned char>(*s);h*=1099511628211ULL;}return h;}
  Handle lookup(Handle m,const char* name){
   if(mod!=m){mod=m;std::memset(entries,0,sizeof(entries));return nullptr;}
   size_t idx=hash_str(name)&(SLOTS-1);
   for(size_t p=0;p<SLOTS;++p){
    auto& e=entries[(idx+p)&(SLOTS-1)];
    if(!e.key)return nullptr;
    if(e.key==name||std::strcmp(e.key,name)==0)return e.func;
   }
   return nullptr;
  }
  void insert(Handle m,const char* stable_key,Handle func){
   if(mod!=m){mod=m;std::memset(entries,0,sizeof(entries));}
   size_t idx=hash_str(stable_key)&(SLOTS-1);
   for(size_t p=0;p<SLOTS;++p){
    auto& e=entries[(idx+p)&(SLOTS-1)];
    if(!e.key||e.key==stable_key||std::strcmp(e.key,stable_key)==0){e.key=stable_key;e.func=func;return;}
   }
  }
 };
 Handle function(const char* name){
  thread_local ThreadFuncCache tc;
  if(Handle cached=tc.lookup(module,name))return cached;
  std::lock_guard<std::mutex> l(mutex);
  auto i=kernels.find(name);
  if(i!=kernels.end()){tc.insert(module,i->first.c_str(),i->second);return i->second;}
  Handle f=nullptr;check(cuModuleGetFunction(&f,module,name),name);
  auto ins=kernels.emplace(name,f).first;
  tc.insert(module,ins->first.c_str(),f);
  return f;
 }
 template<class... A>void launch(const char* name,unsigned blocks,unsigned threads,A... args){launch_shared(name,blocks,threads,0u,args...);}
 template<class... A>void launch_shared(const char* name,unsigned blocks,unsigned threads,unsigned shared,A... args){if(!blocks)return;if(dispatch_failed)throw std::runtime_error("GPU dispatch stopped after time-budget or driver failure; restart from committed relation shards");Handle f=function(name);if(shared>unsigned(max_shared_bytes))ensure_dynamic_shared(f,shared,name);void* params[]={static_cast<void*>(&args)...};std::chrono::steady_clock::time_point t0;if(profile){check(cuCtxSynchronize(),"profile sync");t0=std::chrono::steady_clock::now();}auto timer=active_timer();auto ticket=timer?timer->begin(current_kernel_stage(),name):Timer::none;try{check(cuLaunchKernel(f,blocks,1,1,threads,1,1,shared,current_stream(),params,nullptr),name);mark_stream_dirty();if(timer)timer->end(ticket);}catch(...){if(dispatch.bounded)dispatch_failed=true;if(timer)timer->cancel(ticket);throw;}if(dispatch.bounded&&timer&&timer->pending_count()>=192){++dispatch_syncs;synchronize_stream();}if(profile){check(cuCtxSynchronize(),name);std::lock_guard<std::mutex> l(mutex);auto& p=profile_time[name];double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();p.first+=seconds;p.second++;if(dispatch.bounded&&seconds>1.0){dispatch_failed=true;throw std::runtime_error("GPU profiled dispatch exceeded time budget");}}}
 void report(){report_timing();if(!profile)return;for(auto& kv:profile_time)fprintf(stderr,"%sprofile kernel=%s seconds=%.4f launches=%llu\n",log_stamp().c_str(),kv.first.c_str(),kv.second.first,kv.second.second);for(auto& kv:profile_count)fprintf(stderr,"%sprofile count=%s total=%llu\n",log_stamp().c_str(),kv.first.c_str(),kv.second);}
};
}
