#include "src/driver.hpp"
#include "src/word128.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <cassert>
#include <algorithm>
#include <iostream>
#include <random>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
static Big big(W128 a){return (Big(a.hi)<<64)+a.lo;}
static W128 word(Big a){return {U((a&((Big(1)<<64)-1)).convert_to<U>()),U((a>>64).convert_to<U>())};}
static Big bgcd(Big a,Big b){while(b!=0){Big t=a%b;a=b;b=t;}return a;}
int main(){
 try{
  std::mt19937_64 rng(582431);std::vector<W128> in;
  for(unsigned i=0;i<10000;i++){
   W128 n(rng()|1,rng());if(i%3==0)n.hi=0;if(n<W128(3))n=3;
   in.push_back(n);in.emplace_back(rng(),rng());in.emplace_back(rng(),rng());
  }
  for(W128 n:{W128(UINT64_MAX,UINT64_MAX),W128(1,U(1)<<63),W128(3,U(1)<<63),W128(1,1),W128(3)})
   for(W128 a:{W128(),W128(1),n-W128(1),W128(UINT64_MAX,UINT64_MAX)})
    for(W128 b:{W128(),W128(1),n-W128(1),W128(UINT64_MAX,UINT64_MAX)}){in.push_back(n);in.push_back(a);in.push_back(b);}
  V count=V(in.size()/3);std::vector<W128> out(size_t(count)*9);Driver d;CUdeviceptr input=0,output=0;
  d.check(d.cuMemAlloc_v2(&input,in.size()*sizeof(W128)),"allocate input");
  d.check(d.cuMemAlloc_v2(&output,out.size()*sizeof(W128)),"allocate output");
  d.check(d.cuMemcpyHtoD_v2(input,in.data(),in.size()*sizeof(W128)),"upload cases");
  d.launch("w128_arithmetic_probe",(count+127)/128,128,count,input,output);
  d.check(d.cuCtxSynchronize(),"GPU128 probe");
  d.check(d.cuMemcpyDtoH_v2(out.data(),output,out.size()*sizeof(W128)),"read results");
  d.cuMemFree_v2(output);d.cuMemFree_v2(input);
  for(V i=0;i<count;i++){
   W128 nw=in[3*i],aw=in[3*i+1],bw=in[3*i+2];Big n=big(nw),a=big(aw),b=big(bw),g=bgcd(a,n);auto result=out.data()+9*U(i);
   assert(big(result[0])==a*b%n);assert(big(result[1])==(a+b)%n);Big diff=(a-b)%n;if(diff<0)diff+=n;assert(big(result[2])==diff);
   assert(big(result[3])==g);assert(big(result[5])==g);if(g==1)assert(big(result[4])*a%n==1);
   if(b!=0){assert(big(result[6])==a/b);assert(big(result[7])==a%b);}assert(big(result[8])==a%n);
   WMont128 m(nw);W128 ar=word(a%n),br=word(b%n),ig;
   assert(m.dec(m.prod(m.enc(ar),m.enc(br)))==result[0]);assert(wgcd128(aw,nw)==result[3]);
   W128 inverse=winv128(ar,nw,ig);assert(ig==result[5]);if(g==1)assert(inverse==result[4]);
  }
  std::cout<<count<<" GPU full128 arithmetic cases, carry boundaries, division/GCD/inverse and host/Boost reference OK\n";
  // Drive the production classifier/selector/factor kernels on known smooth
  // inputs throughout 65..128 bits, a large prime, and an overflowing input.
  std::vector<Big> numbers;std::vector<std::vector<U>> expected;
  for(unsigned bits:{65u,66u,79u,95u,96u,97u,111u,120u,121u,127u,128u}){
   unsigned exponent=(bits-1)/4;std::vector<U> ps;Big n=1;
   for(unsigned j=0;j<4;j++){unsigned e=j<3?exponent:bits-1-3*exponent;U p=(U(1)<<e)+31*j;while(!prime(p))++p;ps.push_back(p);n*=p;}
   assert(boost::multiprecision::msb(n)+1==bits);numbers.push_back(n);expected.push_back(ps);
  }
  numbers.push_back((Big(1)<<127)-1);expected.emplace_back();
  numbers.push_back((Big(1)<<128)+123);expected.emplace_back();
  V nc=V(numbers.size()),L=5,stride=4;Options options;options.lp=U(1)<<39;options.k=4;options.curves=8;options.ecm_b1=2000;options.rho=1<<20;
  std::vector<V> residuals(size_t(nc)*2*L),status(size_t(nc)*2);std::vector<Candidate> coordinates(nc);
  for(V i=0;i<nc;i++){Big x=numbers[i];for(V j=0;j<L;j++){residuals[U(i)*2*L+j]=(x&0xffffffff).convert_to<V>();x>>=32;}residuals[(U(i)*2+1)*L]=1;status[2*i]=UINT32_MAX-3;coordinates[i]={i,1,1};}
  std::vector<U> powers;for(U p=2;p<=options.ecm_b1;p++)if(prime(p)){U k=p;while(k<=options.ecm_b1/p)k*=p;powers.push_back(k);}
  std::vector<CUdeviceptr> allocations;
  auto allocate=[&](size_t bytes,const void* source){CUdeviceptr ptr=0;d.check(d.cuMemAlloc_v2(&ptr,bytes),"factor probe allocation");allocations.push_back(ptr);if(source)d.check(d.cuMemcpyHtoD_v2(ptr,source,bytes),"factor probe upload");return ptr;};
  CUdeviceptr res=allocate(residuals.size()*sizeof(V),residuals.data()),st=allocate(status.size()*sizeof(V),status.data());
  CUdeviceptr cs=allocate(coordinates.size()*sizeof(Candidate),coordinates.data()),list=allocate(nc*sizeof(V),nullptr),nlist=allocate(sizeof(V),nullptr);
  CUdeviceptr fac=allocate(U(nc)*2*stride*sizeof(U),nullptr),schedule=allocate(powers.size()*sizeof(U),powers.data());
  CUdeviceptr histogram=allocate(129*sizeof(V),nullptr),ordered=allocate(nc*sizeof(V),nullptr);
  const auto starting=status;
  for(V width:{4u,8u,32u})for(V curves:{8u,0u}){
  const char* kernel=width==4?"cof_wide_split4":width==8?"cof_wide_split8":"cof_wide_split";
  options.curves=curves;
  d.check(d.cuMemcpyHtoD_v2(st,starting.data(),starting.size()*sizeof(V)),"reset factor statuses");
  d.check(d.cuMemsetD8_v2(nlist,0,sizeof(V)),"clear list count");
  d.launch("cof_wide_quick",(2*nc+127)/128,128,nc,L,res,st);
  d.launch("cof_wide_select",(nc+127)/128,128,nc,V(0),st,list,nlist);
  V pending=0;d.check(d.cuMemcpyDtoH_v2(&pending,nlist,sizeof(V)),"factor list size");
  d.check(d.cuMemsetD8_v2(histogram,0,129*sizeof(V)),"clear size histogram");
  d.launch("cof_wide_hist",(pending+127)/128,128,pending,L,res,list,histogram);
  std::vector<V> bins(129);d.check(d.cuMemcpyDtoH_v2(bins.data(),histogram,bins.size()*sizeof(V)),"size histogram");
  V offset=0;for(auto& bin:bins){V count=bin;bin=offset;offset+=count;}assert(offset==pending);
  d.check(d.cuMemcpyHtoD_v2(histogram,bins.data(),bins.size()*sizeof(V)),"size offsets");
  d.launch("cof_wide_order",(pending+127)/128,128,pending,L,res,list,histogram,ordered);
  std::vector<V> order(pending);d.check(d.cuMemcpyDtoH_v2(order.data(),ordered,order.size()*sizeof(V)),"ordered work");
  for(V j=1;j<pending;j++)assert(boost::multiprecision::msb(numbers[order[j-1]/2])<=boost::multiprecision::msb(numbers[order[j]/2]));
  d.check(d.cuMemcpyHtoD_v2(list,order.data(),order.size()*sizeof(V)),"sorted factor work");
  Options cheap=options;cheap.curves=0;cheap.rho=0;
  d.launch(kernel,(pending+32/width-1)/(32/width),32,list,nlist,L,res,cs,cheap,stride,st,fac,CUdeviceptr(0),V(0),CUdeviceptr(0),V(0),V(1));
  d.check(d.cuMemcpyDtoH_v2(status.data(),st,status.size()*sizeof(V)),"partial search status");
  for(V i=0;i<nc-2;i++)assert(status[2*i]==UINT32_MAX-3);
  d.launch(kernel,(pending+32/width-1)/(32/width),32,list,nlist,L,res,cs,options,stride,st,fac,schedule,V(powers.size()),CUdeviceptr(0),V(0),V(0));
  d.check(d.cuCtxSynchronize(),"GPU full128 factoring");
  std::vector<U> factors(U(nc)*2*stride);d.check(d.cuMemcpyDtoH_v2(status.data(),st,status.size()*sizeof(V)),"factor status");
  d.check(d.cuMemcpyDtoH_v2(factors.data(),fac,factors.size()*sizeof(U)),"prime certificates");
  for(V i=0;i<nc;i++){
   if(i==nc-1){assert(status[2*i]==UINT32_MAX);continue;}
   if(expected[i].empty()){assert(status[2*i]==UINT32_MAX-1);continue;}
   assert(status[2*i]==expected[i].size());std::vector<U> found;
   for(V j=0;j<status[2*i];j++)found.push_back(factors[U(i)*2*stride+j]);
   std::sort(found.begin(),found.end());std::sort(expected[i].begin(),expected[i].end());assert(found==expected[i]);
  }
  }
  for(auto ptr:allocations)d.cuMemFree_v2(ptr);
  std::cout<<"GPU 65..128-bit ECM/Brent factorizations, partial search retry, 127-bit prime rejection and 129-bit overflow detection OK\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
