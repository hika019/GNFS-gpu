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
 HMODULE h; explicit Library(const fs::path& p,bool full=false):h(full?LoadLibraryExW(p.c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH):LoadLibraryW(p.c_str())){if(!h)throw std::runtime_error("LoadLibrary failed: "+p.string()+" error "+std::to_string(GetLastError()));} ~Library(){FreeLibrary(h);} template<class T>T sym(const char* n){auto p=GetProcAddress(h,n);if(!p)throw std::runtime_error(std::string("missing symbol ")+n);return reinterpret_cast<T>(p);}
#else
 void* h;explicit Library(const fs::path& p,bool global=false):h(dlopen(p.c_str(),RTLD_NOW|(global?RTLD_GLOBAL:RTLD_LOCAL))){if(!h)throw std::runtime_error(std::string("dlopen: ")+dlerror());}~Library(){dlclose(h);} template<class T>T sym(const char* n){auto p=dlsym(h,n);if(!p)throw std::runtime_error(std::string("missing symbol ")+n);return reinterpret_cast<T>(p);}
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
 API(cuEventCreate,(Handle*,unsigned)); API(cuEventDestroy_v2,(Handle)); API(cuEventRecord,(Handle,Handle)); API(cuEventElapsedTime,(float*,Handle,Handle));
 API(cuMemGetInfo_v2,(size_t*,size_t*)); API(cuEventQuery,(Handle));
 API(cuStreamWaitEvent,(Handle,Handle,unsigned));
#undef API
 void check(int r,const char* n){if(r){const char* s=nullptr;cuGetErrorString(r,&s);throw CudaError(r,std::string(n)+": "+(s?s:std::to_string(r)));}}
 DispatchPolicy dispatch;std::atomic<bool> dispatch_failed{false};std::atomic<unsigned long long> dispatch_syncs{0};
 int dev=0;Handle ctx=nullptr,module=nullptr;std::unordered_map<std::string,Handle> kernels;
 Driver(); ~Driver(){if(ctx)cuCtxSetCurrent(ctx);report();timers.clear();if(module)cuModuleUnload(module);if(ctx){cuCtxSetCurrent(nullptr);cuDevicePrimaryCtxRelease_v2(dev);}}
 bool timing=std::getenv("GNFS_KERNEL_TIMING")&&std::string(std::getenv("GNFS_KERNEL_TIMING"))=="1";unsigned sample_every=1;
 using Timer=KernelTiming<Driver>;std::map<Handle,std::unique_ptr<Timer>> timers;
 static Timer*& active_timer(){thread_local Timer* p=nullptr;return p;}
 Handle event_create(){Handle e=nullptr;check(cuEventCreate(&e,0),"cuEventCreate");return e;}
 void event_destroy(Handle e){if(e)cuEventDestroy_v2(e);}
 void event_record(Handle e){check(cuEventRecord(e,current_stream()),"cuEventRecord");}
 double event_elapsed(Handle a,Handle b){float ms=0;check(cuEventElapsedTime(&ms,a,b),"cuEventElapsedTime");return ms;}
 void attach_timer(Handle stream){current_kernel_stage()="setup";if(!timing)return;std::lock_guard<std::mutex> l(mutex);auto& t=timers[stream];if(!t)t=std::make_unique<Timer>(*this,sample_every);active_timer()=t.get();}
 void synchronize_stream(){try{check(cuStreamSynchronize(current_stream()),"cuStreamSynchronize");if(active_timer())active_timer()->drain(dispatch.observed_limit_ms());}catch(...){if(dispatch.bounded)dispatch_failed=true;throw;}}
 void detach_timer(){active_timer()=nullptr;}
 void report_timing(){if(!timing)return;std::map<std::string,KernelStats> all;size_t pairs=0,pending=0;for(auto& kv:timers){pairs+=kv.second->event_pairs();pending+=kv.second->pending_count();for(auto& s:kv.second->stats)all[s.first].merge(s.second);}
  fprintf(stderr,"%skernel_timing sample_every=%u streams=%zu event_pairs=%zu pending=%zu extra_syncs=%llu\n",log_stamp().c_str(),sample_every,timers.size(),pairs,pending,dispatch_syncs.load());
  for(auto& kv:all){auto at=kv.first.find('/');auto& s=kv.second;fprintf(stderr,"%skernel_time stage=%s kernel=%s launches=%llu samples=%llu dropped=%llu sample_ms=%.9g estimated_ms=%.9g min_ms=%.9g max_ms=%.9g p50_upper_ms=%.9g p95_upper_ms=%.9g p99_upper_ms=%.9g\n",log_stamp().c_str(),kv.first.substr(0,at).c_str(),kv.first.substr(at+1).c_str(),(unsigned long long)s.launches,(unsigned long long)s.samples,(unsigned long long)s.dropped,s.total_ms,s.samples?s.total_ms*s.launches/s.samples:0,s.samples?s.min_ms:0,s.max_ms,s.quantile(.5),s.quantile(.95),s.quantile(.99));}}
 // GNFS_PROFILE=1 synchronizes after every launch and reports per-kernel wall time at exit (diagnostics only).
 // Profiling also runs one tile at a time (the host pipeline checks profile).
 bool profile=std::getenv("GNFS_PROFILE")!=nullptr;std::unordered_map<std::string,std::pair<double,unsigned long long>> profile_time;std::unordered_map<std::string,unsigned long long> profile_count;void count(const std::string& k,unsigned long long v){if(profile){std::lock_guard<std::mutex> l(mutex);profile_count[k]+=v;}}void peak(const std::string& k,unsigned long long v){if(profile){std::lock_guard<std::mutex> l(mutex);auto& x=profile_count[k];if(v>x)x=v;}}
 std::mutex mutex; // guards the kernel-handle cache and the profile counters across tile threads
 Handle function(const char* name){std::lock_guard<std::mutex> l(mutex);auto i=kernels.find(name);if(i!=kernels.end())return i->second;Handle f=nullptr;check(cuModuleGetFunction(&f,module,name),name);kernels.emplace(name,f);return f;}
 template<class... A>void launch(const char* name,unsigned blocks,unsigned threads,A... args){launch_shared(name,blocks,threads,0u,args...);}
 template<class... A>void launch_shared(const char* name,unsigned blocks,unsigned threads,unsigned shared,A... args){if(!blocks)return;if(dispatch_failed)throw std::runtime_error("GPU dispatch stopped after time-budget or driver failure; restart from committed relation shards");Handle f=function(name);void* params[]={static_cast<void*>(&args)...};auto t0=std::chrono::steady_clock::now();if(profile)check(cuCtxSynchronize(),"profile sync");t0=std::chrono::steady_clock::now();auto timer=active_timer();auto ticket=timer?timer->begin(current_kernel_stage(),name):Timer::none;try{check(cuLaunchKernel(f,blocks,1,1,threads,1,1,shared,current_stream(),params,nullptr),name);if(timer)timer->end(ticket);}catch(...){if(dispatch.bounded)dispatch_failed=true;if(timer)timer->cancel(ticket);throw;}if(dispatch.bounded&&timer&&timer->pending_count()>=64){++dispatch_syncs;synchronize_stream();}if(profile){check(cuCtxSynchronize(),name);std::lock_guard<std::mutex> l(mutex);auto& p=profile_time[name];double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();p.first+=seconds;p.second++;if(dispatch.bounded&&seconds>1.0){dispatch_failed=true;throw std::runtime_error("GPU profiled dispatch exceeded time budget");}}}
 void report(){report_timing();if(!profile)return;for(auto& kv:profile_time)fprintf(stderr,"%sprofile kernel=%s seconds=%.4f launches=%llu\n",log_stamp().c_str(),kv.first.c_str(),kv.second.first,kv.second.second);for(auto& kv:profile_count)fprintf(stderr,"%sprofile count=%s total=%llu\n",log_stamp().c_str(),kv.first.c_str(),kv.second);}
};
}
