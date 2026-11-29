#include "core.hpp"
#include "driver.hpp"
#include "device_source.hpp"
#include <algorithm>
#include <type_traits>
namespace gnfs {
static_assert(sizeof(Poly)==40 && sizeof(Tile)==56 && sizeof(Entry)==32 && sizeof(Candidate)==24 && sizeof(Side)==544 && sizeof(Result)==1112 && sizeof(Options)==36, "host ABI mismatch");
std::vector<char> compile_device_code(int major,int minor){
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
#endif
 Library rtc(rtc_path,true);
#define RTC(name,signature) using name##_t=int(*)signature;auto name=rtc.sym<name##_t>(#name)
 RTC(nvrtcCreateProgram,(Handle*,const char*,const char*,int,const char* const*,const char* const*));RTC(nvrtcCompileProgram,(Handle,int,const char* const*));RTC(nvrtcGetProgramLogSize,(Handle,size_t*));RTC(nvrtcGetProgramLog,(Handle,char*));RTC(nvrtcGetCUBINSize,(Handle,size_t*));RTC(nvrtcGetCUBIN,(Handle,char*));RTC(nvrtcDestroyProgram,(Handle*));
#undef RTC
 auto ok=[](int r,const char* n){if(r)throw std::runtime_error(std::string(n)+": NVRTC error "+std::to_string(r));};Handle program=nullptr;ok(nvrtcCreateProgram(&program,device_source,"gnfs_device.cu",0,nullptr,nullptr),"nvrtcCreateProgram");std::vector<char> code;
 try{std::string arch="--gpu-architecture=sm_"+std::to_string(major)+std::to_string(minor);const char* opts[]={arch.c_str(),"--std=c++17","--fmad=false"};int status=nvrtcCompileProgram(program,3,opts);if(status){size_t n=0;nvrtcGetProgramLogSize(program,&n);std::vector<char> log(n+1,0);if(n)nvrtcGetProgramLog(program,log.data());throw std::runtime_error(std::string("NVRTC compilation failed: ")+log.data());}size_t n=0;ok(nvrtcGetCUBINSize(program,&n),"nvrtcGetCUBINSize");code.resize(n);ok(nvrtcGetCUBIN(program,code.data()),"nvrtcGetCUBIN");}catch(...){nvrtcDestroyProgram(&program);throw;}ok(nvrtcDestroyProgram(&program),"nvrtcDestroyProgram");
 return code;
}
Driver::Driver(){
 check(cuInit(0),"cuInit");check(cuDeviceGet(&dev,0),"cuDeviceGet");int major=0,minor=0;check(cuDeviceGetAttribute(&major,75,dev),"compute major");check(cuDeviceGetAttribute(&minor,76,dev),"compute minor");
 auto code=compile_device_code(major,minor);
 check(cuDevicePrimaryCtxRetain(&ctx,dev),"cuDevicePrimaryCtxRetain");try{check(cuCtxSetCurrent(ctx),"cuCtxSetCurrent");check(cuModuleLoadData(&module,code.data()),"cuModuleLoadData");}catch(...){cuDevicePrimaryCtxRelease_v2(dev);ctx=nullptr;throw;}
}
static Driver& driver(){static Driver d;return d;}
#define CK(x) driver().check(driver().x,#x)
template<class T> struct Dev{CUdeviceptr p=0;size_t n;explicit Dev(size_t n_):n(n_){if(n)CK(cuMemAlloc_v2(&p,n*sizeof(T)));}~Dev(){if(p){driver().cuCtxSynchronize();driver().cuMemFree_v2(p);}}Dev(const Dev&)=delete;void upload(const T* a){if(n)CK(cuMemcpyHtoD_v2(p,a,n*sizeof(T)));}void zero(){if(n)CK(cuMemsetD8_v2(p,0,n*sizeof(T)));}T get(size_t i){T a;CK(cuMemcpyDtoH_v2(&a,p+i*sizeof(T),sizeof(T)));return a;}};
constexpr int BLOCK=128;
inline int grid(U n){return int((n+BLOCK-1)/BLOCK);}
#define K(name,n,...) driver().launch(#name,grid(n),BLOCK,__VA_ARGS__)
template<class T> void scan(CUdeviceptr in,CUdeviceptr out,V n){if(!n)return;Dev<T> a(n),b(n);CK(cuMemcpyDtoD_v2(a.p,in,n*sizeof(T)));for(V s=1;s<n;s*=2){driver().launch(sizeof(T)==8?"scan_step64":"scan_step32",grid(n),BLOCK,a.p,b.p,n,s);std::swap(a.p,b.p);}CK(cuMemsetD8_v2(out,0,sizeof(T)));if(n>1)CK(cuMemcpyDtoD_v2(out+sizeof(T),a.p,(n-1)*sizeof(T)));}
static void sort(CUdeviceptr k,CUdeviceptr v,CUdeviceptr ko,CUdeviceptr vo,V n){V total=1;while(total<n)total*=2;Dev<V> a(total),b(total);K(pad_pairs,total,k,v,a.p,b.p,n,total);for(V stage=2;stage<=total;stage*=2)for(V j=stage/2;j;j/=2)K(bitonic,total,a.p,b.p,total,j,stage);CK(cuMemcpyDtoD_v2(ko,a.p,n*sizeof(V)));CK(cuMemcpyDtoD_v2(vo,b.p,n*sizeof(V)));}
static void events(CUdeviceptr e,V ne,Tile t,CUdeviceptr rank,CUdeviceptr score,CUdeviceptr results,V nc,int side){if(!ne)return;U tasks=U(ne)*t.h;if(tasks>=INT_MAX)throw std::runtime_error("task cap");Dev<U> cnt(tasks+1),off(tasks+1);cnt.zero();K(count_rows,tasks,e,ne,t,rank,cnt.p);scan<U>(cnt.p,off.p,int(tasks+1));U n=off.get(tasks);if(!n)return;if(n>INT_MAX||n>U(32)*1024*1024)throw std::runtime_error("event cap: reduce tile height or --batch");Dev<V> k(n),v(n),ko(n),vo(n);K(emit,tasks,e,ne,t,rank,off.p,k.p,v.p);sort(k.p,v.p,ko.p,vo.p,int(n));if(rank){Dev<V> begin(nc),end(nc);begin.zero();end.zero();K(index_events,n,ko.p,V(n),begin.p,end.p);K(trial,nc,results,nc,side,vo.p,begin.p,end.p);}else{K(reduce_scores,n,ko.p,vo.p,V(n),score);}}
Batch gpu_batch(Poly f,Tile t,const std::array<std::vector<Entry>,2>& es,Options o){Batch b;V n=t.w*t.h;b.points=n;Dev<V> s0(n),s1(n);CUdeviceptr scores[]={s0.p,s1.p};std::array<std::vector<Entry>,2> large;for(int s=0;s<2;s++){std::vector<Entry> small;for(auto e:es[s])((e.mod<=o.small)?small:large[s]).push_back(e);Dev<Entry> d(small.size());d.upload(small.data());K(direct,n,d.p,V(small.size()),t,scores[s]);for(size_t i=0;i<large[s].size();i+=o.batch){V count=V(std::min<size_t>(o.batch,large[s].size()-i));Dev<Entry> e(count);e.upload(large[s].data()+i);events(e.p,count,t,CUdeviceptr(0),scores[s],CUdeviceptr(0),0,s);}if(o.audit){std::vector<V> got(n);CK(cuMemcpyDtoH_v2(got.data(),scores[s],n*sizeof(V)));for(V i=0;i<n;i++){V ref=0;for(auto e:es[s])if(hit(e,t,i))ref+=e.weight;if(ref!=got[i])throw std::runtime_error("GPU score mismatch");}}}
Dev<V> mark(n+1),off(n+1),rank(n);mark.zero();K(flags,n,f,t,s0.p,s1.p,o,mark.p);scan<V>(mark.p,off.p,int(n+1));V nc=off.get(n);b.candidates=nc;if(!nc)return b;Dev<Result> r(nc);r.zero();K(pack,n,f,t,mark.p,off.p,rank.p,r.p);for(int s=0;s<2;s++)for(size_t i=0;i<es[s].size();i+=o.batch){V count=V(std::min<size_t>(o.batch,es[s].size()-i));Dev<Entry> e(count);e.upload(es[s].data()+i);events(e.p,count,t,rank.p,CUdeviceptr(0),r.p,nc,s);}
K(classification,2*nc,r.p,nc,o);for(int stage=0;stage<2;stage++){Dev<V> m(2*nc+1),sc(2*nc+1),q(2*nc);m.zero();K(queue_flags,2*nc,r.p,nc,m.p);scan<V>(m.p,sc.p,int(2*nc+1));V count=sc.get(2*nc);if(count){K(queue_pack,2*nc,m.p,sc.p,nc,q.p);K(cofactor,count,r.p,q.p,count,o,stage==1);}}
Dev<V> om(nc+1),oo(nc+1),stats(2);om.zero();stats.zero();K(output_flags,nc,r.p,nc,om.p,stats.p,o.audit);scan<V>(om.p,oo.p,int(nc+1));V count=oo.get(nc);b.unresolved=stats.get(0);b.overflow=stats.get(1);if(count){Dev<Result> out(count);K(output_pack,nc,r.p,nc,om.p,oo.p,out.p);b.results.resize(count);CK(cuMemcpyDtoH_v2(b.results.data(),out.p,count*sizeof(Result)));}return b;}
}
