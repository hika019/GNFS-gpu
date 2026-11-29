#include "core.hpp"
#include "driver.hpp"
#include "wide.hpp"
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
template<class T> struct Dev{CUdeviceptr p=0;size_t n;explicit Dev(size_t n_):n(n_){if(n>SIZE_MAX/sizeof(T))throw std::runtime_error("device allocation size overflow");if(n)CK(cuMemAlloc_v2(&p,n*sizeof(T)));}~Dev(){if(p){driver().cuCtxSynchronize();driver().cuMemFree_v2(p);}}void release(){if(p){CK(cuCtxSynchronize());CK(cuMemFree_v2(p));p=0;n=0;}}Dev(const Dev&)=delete;void upload(const T* a){if(n)CK(cuMemcpyHtoD_v2(p,a,n*sizeof(T)));}void zero(){if(n)CK(cuMemsetD8_v2(p,0,n*sizeof(T)));}T get(size_t i){T a;CK(cuMemcpyDtoH_v2(&a,p+i*sizeof(T),sizeof(T)));return a;}};
constexpr int BLOCK=128;
inline int grid(U n){return int((n+BLOCK-1)/BLOCK);}
#define K(name,n,...) driver().launch(#name,grid(n),BLOCK,__VA_ARGS__)
template<class T> void scan(CUdeviceptr in,CUdeviceptr out,V n){if(!n)return;V blocks=V(grid(n));Dev<T> totals(blocks);driver().launch(sizeof(T)==8?"scan_block64":"scan_block32",blocks,BLOCK,in,out,totals.p,n);if(blocks>1){Dev<T> offsets(blocks);scan<T>(totals.p,offsets.p,blocks);driver().launch(sizeof(T)==8?"scan_add64":"scan_add32",blocks,BLOCK,out,offsets.p,n);}}
static WideBatch gpu_wide_chunk(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,WideSpec sp,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound){
 WideBatch b;V n=t.w*t.h;b.points=n;V L=sp.limbs;
 Dev<U> s0(n),s1(n);s0.zero();s1.zero();CUdeviceptr score[]={s0.p,s1.p};
 for(int side=0;side<2;side++){
   std::vector<Entry> small,large;for(auto e:es[side])(e.mod<=o.small?small:large).push_back(e);
   if(!small.empty()){Dev<Entry> d(small.size());d.upload(small.data());K(wide_direct,n,d.p,V(small.size()),t,score[side]);}
   if(!large.empty()){if(large.size()>UINT32_MAX)throw std::runtime_error("factor base exceeds entry index representation");Dev<Entry> d(large.size());d.upload(large.data());U tasks=U(large.size())*t.h;U batch=std::min<U>(U(o.batch)*t.h,U(1)<<27);for(U base=0;base<tasks;){U count=std::min(tasks-base,batch);K(wide_score,count,d.p,V(large.size()),t,base,count,score[side]);base+=count;}}
 }
 Dev<V> co(coeff.size()),sg(signs.size()),bd(bound.size()),norms(size_t(n)*2*L),scratch(size_t(n)*2*L),mark(n+1),off(n+1),error(1);co.upload(coeff.data());sg.upload(signs.data());bd.upload(bound.data());mark.zero();error.zero();
 K(wide_norms,n,t,sp,co.p,sg.p,s0.p,s1.p,o,norms.p,scratch.p,mark.p,error.p);if(error.get(0))throw std::logic_error("GPU limb bound overflow");s0.release();s1.release();scratch.release();co.release();sg.release();error.release();scan<V>(mark.p,off.p,n+1);V nc=off.get(n);if(!nc)return b;
 Dev<Candidate> cs(nc);Dev<V> res(size_t(nc)*2*L);K(wide_pack,n,t,L,mark.p,off.p,norms.p,cs.p,res.p);
 Dev<V> rank(n);K(wide_rank,n,n,mark.p,off.p,rank.p);norms.release();mark.release();off.release();
 for(int side=0;side<2;side++){
   if(es[side].empty())continue;
   if(es[side].size()>UINT32_MAX)throw std::runtime_error("factor base exceeds entry index representation");
   Dev<Entry> d(es[side].size());d.upload(es[side].data());U tasks=U(es[side].size())*t.h;
   Dev<U> cnt(nc+1),idx(nc+1);cnt.zero();
   for(U base=0;base<tasks;){U count=std::min<U>(tasks-base,U(1)<<27);K(wide_hit_count,count,d.p,t,base,count,rank.p,cnt.p);base+=count;}
   scan<U>(cnt.p,idx.p,nc+1);U hits=idx.get(nc);if(!hits)continue;
   if(hits>SIZE_MAX/sizeof(V))throw std::runtime_error("resieve CSR size overflow; reduce tile dimensions");
   Dev<V> primes(static_cast<size_t>(hits));cnt.zero();
   for(U base=0;base<tasks;){U count=std::min<U>(tasks-base,U(1)<<27);K(wide_hit_emit,count,d.p,t,base,count,rank.p,idx.p,cnt.p,primes.p);base+=count;}
   K(wide_strip_csr,nc,L,nc,res.p,side,idx.p,primes.p);
 }
 rank.release();Dev<V> m(nc+1),o2(nc+1);m.zero();K(wide_filter,nc,nc,L,res.p,bd.p,m.p);scan<V>(m.p,o2.p,nc+1);V no=o2.get(nc);b.rejected=nc-no;if(!no)return b;Dev<Candidate> out(no);Dev<V> ores(size_t(no)*2*L);K(wide_output,nc,nc,L,m.p,o2.p,cs.p,res.p,out.p,ores.p);cs.release();res.release();m.release();o2.release();bd.release();b.candidates.resize(no);b.residuals.resize(size_t(no)*2*L);CK(cuMemcpyDtoH_v2(b.candidates.data(),out.p,no*sizeof(Candidate)));CK(cuMemcpyDtoH_v2(b.residuals.data(),ores.p,b.residuals.size()*sizeof(V)));
 // Residuals are bounded by lp^k, independent of the original N size. Default k=2
 // and uint32 lp imply a 64-bit bound. Wider sides remain exact CPU fallback.
 b.factor_stride=std::min<V>(o.k,64);Dev<V> statuses(size_t(no)*2),fac(size_t(no)*2*b.factor_stride);fac.zero();
 K(wide_cofactor,U(no)*2,no,L,ores.p,out.p,o,b.factor_stride,statuses.p,fac.p);
 b.factor_status.resize(size_t(no)*2);b.factors.resize(size_t(no)*2*b.factor_stride);
 CK(cuMemcpyDtoH_v2(b.factor_status.data(),statuses.p,b.factor_status.size()*sizeof(V)));if(!b.factors.empty())CK(cuMemcpyDtoH_v2(b.factors.data(),fac.p,b.factors.size()*sizeof(V)));
 return b;
}
// Split only when CUDA reports allocation exhaustion. Row splitting preserves
// row-major candidate order and logical tile coordinates; at h=1 split columns.
WideBatch gpu_wide_batch(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,WideSpec sp,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound){
 try{return gpu_wide_chunk(t,es,o,sp,coeff,signs,bound);}catch(const CudaError& e){if(e.code!=2||(t.h==1&&t.w==1))throw;}
 Tile left=t,right=t;V offset;
 if(t.h>1){left.h=t.h/2;right.h=t.h-left.h;right.j0+=left.h;offset=left.h*t.w;}
 else{left.w=t.w/2;right.w=t.w-left.w;right.lo+=left.w;offset=left.w;}
 auto a=gpu_wide_batch(left,es,o,sp,coeff,signs,bound),b=gpu_wide_batch(right,es,o,sp,coeff,signs,bound);
 for(auto& c:b.candidates)c.pos+=offset;
 a.points+=b.points;a.rejected+=b.rejected;a.candidates.insert(a.candidates.end(),b.candidates.begin(),b.candidates.end());a.residuals.insert(a.residuals.end(),b.residuals.begin(),b.residuals.end());a.factor_status.insert(a.factor_status.end(),b.factor_status.begin(),b.factor_status.end());a.factors.insert(a.factors.end(),b.factors.begin(),b.factors.end());a.factor_stride=std::max(a.factor_stride,b.factor_stride);return a;
}

}
