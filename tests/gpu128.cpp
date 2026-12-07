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
  std::vector<V> residuals(size_t(nc)*2*L),status(size_t(nc)*2),positions(nc);
  for(V i=0;i<nc;i++){Big x=numbers[i];for(V j=0;j<L;j++){residuals[U(i)*2*L+j]=(x&0xffffffff).convert_to<V>();x>>=32;}residuals[(U(i)*2+1)*L]=1;status[2*i]=UINT32_MAX-3;positions[i]=i;}
  std::vector<U> powers;for(U p=2;p<=options.ecm_b1;p++)if(prime(p)){U k=p;while(k<=options.ecm_b1/p)k*=p;powers.push_back(k);}
  std::vector<CUdeviceptr> allocations;
  auto allocate=[&](size_t bytes,const void* source){CUdeviceptr ptr=0;d.check(d.cuMemAlloc_v2(&ptr,bytes),"factor probe allocation");allocations.push_back(ptr);if(source)d.check(d.cuMemcpyHtoD_v2(ptr,source,bytes),"factor probe upload");return ptr;};
  CUdeviceptr res=allocate(residuals.size()*sizeof(V),residuals.data()),st=allocate(status.size()*sizeof(V),status.data());
  CUdeviceptr cs=allocate(positions.size()*sizeof(V),positions.data()),list=allocate(nc*sizeof(V),nullptr),nlist=allocate(sizeof(V),nullptr);
  CUdeviceptr fac=allocate(U(nc)*2*stride*sizeof(U),nullptr),schedule=allocate(powers.size()*sizeof(U),powers.data());
  CUdeviceptr histogram=allocate(129*sizeof(V),nullptr),ordered=allocate(nc*sizeof(V),nullptr);
  const auto starting=status;
  for(V width:{4u,8u,32u})for(V curves:{8u,0u}){
  const char* kernel=width==4?"cof_wide_split4":width==8?"cof_wide_split8":"cof_wide_split";
  options.curves=curves;
  d.check(d.cuMemcpyHtoD_v2(st,starting.data(),starting.size()*sizeof(V)),"reset factor statuses");
  d.check(d.cuMemsetD8_v2(nlist,0,sizeof(V)),"clear list count");
  d.launch("cof_wide_quick",(2*nc+127)/128,128,nc,L,L,res,st);
  d.launch("cof_wide_select",(nc+127)/128,128,nc,V(0),st,list,nlist);
  V pending=0;d.check(d.cuMemcpyDtoH_v2(&pending,nlist,sizeof(V)),"factor list size");
  d.check(d.cuMemsetD8_v2(histogram,0,129*sizeof(V)),"clear size histogram");
  d.launch("cof_wide_hist",(pending+127)/128,128,pending,L,L,res,list,histogram);
  std::vector<V> bins(129);d.check(d.cuMemcpyDtoH_v2(bins.data(),histogram,bins.size()*sizeof(V)),"size histogram");
  V offset=0;for(auto& bin:bins){V count=bin;bin=offset;offset+=count;}assert(offset==pending);
  d.check(d.cuMemcpyHtoD_v2(histogram,bins.data(),bins.size()*sizeof(V)),"size offsets");
  d.launch("cof_wide_order",(pending+127)/128,128,pending,L,L,res,list,histogram,ordered);
  std::vector<V> order(pending);d.check(d.cuMemcpyDtoH_v2(order.data(),ordered,order.size()*sizeof(V)),"ordered work");
  for(V j=1;j<pending;j++)assert(boost::multiprecision::msb(numbers[order[j-1]/2])<=boost::multiprecision::msb(numbers[order[j]/2]));
  d.check(d.cuMemcpyHtoD_v2(list,order.data(),order.size()*sizeof(V)),"sorted factor work");
  Options cheap=options;cheap.curves=0;cheap.rho=0;
  d.launch(kernel,(pending+32/width-1)/(32/width),32,list,nlist,L,L,res,cs,cheap,stride,st,fac,int(0),CUdeviceptr(0),V(0),CUdeviceptr(0),V(0),V(1));
  d.check(d.cuMemcpyDtoH_v2(status.data(),st,status.size()*sizeof(V)),"partial search status");
  for(V i=0;i<nc-2;i++)assert(status[2*i]==UINT32_MAX-3);
  d.launch(kernel,(pending+32/width-1)/(32/width),32,list,nlist,L,L,res,cs,options,stride,st,fac,int(0),schedule,V(powers.size()),CUdeviceptr(0),V(0),V(0));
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
  // Issue #17: side-specific (L0,L1) checked conversion, 32-bit factor overflow check,
  // and cof_keep/cof_compact preservation of fallback and COF_ARITH_ERROR.
  {
   const V FL=6,L0=2,L1=4,R=L0+L1,M=3;
   std::vector<Candidate> c_in{{10,1,2},{20,3,4},{30,5,6}};
   std::vector<V> mark{1,0,1},off{0,1,1};
   std::vector<V> r_in(size_t(M)*2*FL,0);
   r_in[0]=0x11111111u;r_in[1]=0x22222222u;
   r_in[FL+0]=0x33333333u;r_in[FL+1]=0x44444444u;r_in[FL+2]=0x55555555u;r_in[FL+3]=0x66666666u;
   r_in[2*2*FL+0]=0x77777777u;r_in[2*2*FL+1]=0x88888888u;
   r_in[(2*2+1)*FL+0]=0x99999999u;r_in[(2*2+1)*FL+3]=0xaaaaaaaau;
   // Unmarked candidate 1 has nonzero high limbs; must not trigger overflow.
   r_in[2*FL+3]=0xdeadbeefu;r_in[3*FL+5]=0xbadc0de0u;
   CUdeviceptr d_cs=allocate(c_in.size()*sizeof(Candidate),c_in.data());
   CUdeviceptr d_mk=allocate(mark.size()*sizeof(V),mark.data());
   CUdeviceptr d_of=allocate(off.size()*sizeof(V),off.data());
   CUdeviceptr d_rin=allocate(r_in.size()*sizeof(V),r_in.data());
   CUdeviceptr d_opos=allocate(2*sizeof(V),nullptr),d_ores=allocate(2*R*sizeof(V),nullptr),d_err=allocate(sizeof(V),nullptr);
   d.check(d.cuMemsetD8_v2(d_err,0,sizeof(V)),"clear wide_output error");
   d.launch("wide_output",1,32,M,FL,L0,L1,d_mk,d_of,d_cs,d_rin,d_opos,d_ores,d_err);
   V err=99;std::vector<V> opos(2),ores(2*R);
   d.check(d.cuMemcpyDtoH_v2(&err,d_err,sizeof(V)),"read wide_output error");
   d.check(d.cuMemcpyDtoH_v2(opos.data(),d_opos,opos.size()*sizeof(V)),"read wide_output pos");
   d.check(d.cuMemcpyDtoH_v2(ores.data(),d_ores,ores.size()*sizeof(V)),"read wide_output res");
   assert(err==0 && opos==std::vector<V>({10,30}));
   assert(ores[0]==0x11111111u && ores[1]==0x22222222u && ores[2]==0x33333333u && ores[3]==0x44444444u && ores[4]==0x55555555u && ores[5]==0x66666666u);
   assert(ores[6]==0x77777777u && ores[7]==0x88888888u && ores[8]==0x99999999u && ores[9]==0u && ores[10]==0u && ores[11]==0xaaaaaaaau);
   // Nonzero high limb on side 0 triggers error.
   r_in[L0]=1u;d.check(d.cuMemcpyHtoD_v2(d_rin,r_in.data(),r_in.size()*sizeof(V)),"upload side0 overflow");
   d.check(d.cuMemsetD8_v2(d_err,0,sizeof(V)),"clear error");
   d.launch("wide_output",1,32,M,FL,L0,L1,d_mk,d_of,d_cs,d_rin,d_opos,d_ores,d_err);
   d.check(d.cuMemcpyDtoH_v2(&err,d_err,sizeof(V)),"read side0 overflow");assert(err==1);
   // Nonzero high limb on side 1 triggers error.
   r_in[L0]=0u;r_in[(2*2+1)*FL+L1]=1u;d.check(d.cuMemcpyHtoD_v2(d_rin,r_in.data(),r_in.size()*sizeof(V)),"upload side1 overflow");
   d.check(d.cuMemsetD8_v2(d_err,0,sizeof(V)),"clear error");
   d.launch("wide_output",1,32,M,FL,L0,L1,d_mk,d_of,d_cs,d_rin,d_opos,d_ores,d_err);
   d.check(d.cuMemcpyDtoH_v2(&err,d_err,sizeof(V)),"read side1 overflow");assert(err==1);
   // Checked 32-bit factor width: 31-bit prime succeeds, 33-bit prime sets COF_ARITH_ERROR.
   U p31=2147483647ULL,p33=8589934583ULL;assert(prime(p31)&&prime(p33));
   std::vector<V> qres{V(p31),0u,V(p33&0xffffffffu),V(p33>>32),0u}; // 1 candidate, L0=2, L1=3
   std::vector<V> qst(2,0),qfac(2*stride,0);
   Options qopt;qopt.lp=U(1)<<36;qopt.k=4;
   CUdeviceptr d_qres=allocate(qres.size()*sizeof(V),qres.data()),d_qst=allocate(qst.size()*sizeof(V),qst.data()),d_qfac=allocate(qfac.size()*sizeof(V),qfac.data());
   d.launch("cof_quick",1,32,V(1),V(2),V(3),d_qres,qopt,stride,d_qst,d_qfac,int(1));
   d.check(d.cuMemcpyDtoH_v2(qst.data(),d_qst,qst.size()*sizeof(V)),"read fac32 statuses");
   d.check(d.cuMemcpyDtoH_v2(qfac.data(),d_qfac,qfac.size()*sizeof(V)),"read fac32 factors");
   assert(qst[0]==1 && qfac[0]==V(p31) && qst[1]==UINT32_MAX-5);
   // cof_keep + cof_compact: preserves accepted, CPU fallback, and COF_ARITH_ERROR (even with rejected partner).
   const V Kno=6,KR=5,Kstride=2;
   std::vector<V> kpos{100,101,102,103,104,105};
   std::vector<V> kres(Kno*KR);for(V i=0;i<Kno*KR;i++)kres[i]=1000+i;
   std::vector<V> kst{1,2, UINT32_MAX-1,1, UINT32_MAX,1, UINT32_MAX,UINT32_MAX-1, UINT32_MAX-5,UINT32_MAX-1, 2,UINT32_MAX-5};
   std::vector<V> kkeep(Kno,0),koff{0,1,1,2,2,3};
   std::vector<U> kstats(5,0);
   CUdeviceptr d_kpos=allocate(kpos.size()*sizeof(V),kpos.data()),d_kres=allocate(kres.size()*sizeof(V),kres.data());
   CUdeviceptr d_kst=allocate(kst.size()*sizeof(V),kst.data()),d_kkeep=allocate(kkeep.size()*sizeof(V),nullptr);
   CUdeviceptr d_koff=allocate(koff.size()*sizeof(V),koff.data()),d_kstats=allocate(kstats.size()*sizeof(U),kstats.data());
   d.launch("cof_keep",1,128,Kno,d_kst,d_kkeep,d_kstats);
   d.check(d.cuMemcpyDtoH_v2(kkeep.data(),d_kkeep,kkeep.size()*sizeof(V)),"read cof_keep");
   d.check(d.cuMemcpyDtoH_v2(kstats.data(),d_kstats,kstats.size()*sizeof(U)),"read cof_keep stats");
   assert(kkeep==std::vector<V>({1,0,1,0,1,1}));
   assert(kstats[0]==10 && kstats[1]==3 && kstats[2]==2 && kstats[3]==3 && kstats[4]==1);
   const std::vector<V> kept_idx{0,2,4,5};
   for(int f32:{1,0}){
    std::vector<V> cpos(4),cres(4*KR),cst(8);
    CUdeviceptr d_cpos=allocate(cpos.size()*sizeof(V),nullptr),d_cres=allocate(cres.size()*sizeof(V),nullptr),d_cst=allocate(cst.size()*sizeof(V),nullptr);
    if(f32){
     std::vector<V> kfac(Kno*2*Kstride),cfac(4*2*Kstride);for(size_t i=0;i<kfac.size();i++)kfac[i]=V(5000+i);
     CUdeviceptr d_kfac=allocate(kfac.size()*sizeof(V),kfac.data()),d_cfac=allocate(cfac.size()*sizeof(V),nullptr);
     d.launch("cof_compact",1,128,Kno,KR,Kstride,1,d_kkeep,d_koff,d_kpos,d_kres,d_kst,d_kfac,d_cpos,d_cres,d_cst,d_cfac);
     d.check(d.cuMemcpyDtoH_v2(cpos.data(),d_cpos,cpos.size()*sizeof(V)),"read cpos32");
     d.check(d.cuMemcpyDtoH_v2(cres.data(),d_cres,cres.size()*sizeof(V)),"read cres32");
     d.check(d.cuMemcpyDtoH_v2(cst.data(),d_cst,cst.size()*sizeof(V)),"read cst32");
     d.check(d.cuMemcpyDtoH_v2(cfac.data(),d_cfac,cfac.size()*sizeof(V)),"read cfac32");
     for(size_t j=0;j<kept_idx.size();j++){V i=kept_idx[j];assert(cpos[j]==kpos[i]&&cst[2*j]==kst[2*i]&&cst[2*j+1]==kst[2*i+1]);
      for(V w=0;w<KR;w++)assert(cres[j*KR+w]==kres[i*KR+w]);
      for(V w=0;w<2*Kstride;w++)assert(cfac[j*2*Kstride+w]==kfac[i*2*Kstride+w]);}
    }else{
     std::vector<U> kfac(Kno*2*Kstride),cfac(4*2*Kstride);for(size_t i=0;i<kfac.size();i++)kfac[i]=(U(1)<<40)+i;
     CUdeviceptr d_kfac=allocate(kfac.size()*sizeof(U),kfac.data()),d_cfac=allocate(cfac.size()*sizeof(U),nullptr);
     d.launch("cof_compact",1,128,Kno,KR,Kstride,0,d_kkeep,d_koff,d_kpos,d_kres,d_kst,d_kfac,d_cpos,d_cres,d_cst,d_cfac);
     d.check(d.cuMemcpyDtoH_v2(cpos.data(),d_cpos,cpos.size()*sizeof(V)),"read cpos64");
     d.check(d.cuMemcpyDtoH_v2(cres.data(),d_cres,cres.size()*sizeof(V)),"read cres64");
     d.check(d.cuMemcpyDtoH_v2(cst.data(),d_cst,cst.size()*sizeof(V)),"read cst64");
     d.check(d.cuMemcpyDtoH_v2(cfac.data(),d_cfac,cfac.size()*sizeof(U)),"read cfac64");
     for(size_t j=0;j<kept_idx.size();j++){V i=kept_idx[j];assert(cpos[j]==kpos[i]&&cst[2*j]==kst[2*i]&&cst[2*j+1]==kst[2*i+1]);
      for(V w=0;w<KR;w++)assert(cres[j*KR+w]==kres[i*KR+w]);
      for(V w=0;w<2*Kstride;w++)assert(cfac[j*2*Kstride+w]==kfac[i*2*Kstride+w]);}
    }
   }
  }
  for(auto ptr:allocations)d.cuMemFree_v2(ptr);
  std::cout<<"GPU 65..128-bit ECM/Brent factorizations, asymmetric (L0,L1) checked conversion, fac32 overflow check, and survivor/error compaction OK\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
