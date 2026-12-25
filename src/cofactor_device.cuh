// 65..128-bit staged cofactorization. The 64-bit path remains unchanged.
struct CofGroup {
 V lane,width,mask;
 __device__ explicit CofGroup(V w):lane(threadIdx.x%w),width(w),mask((0xffffffffu>>(32-w))<<((threadIdx.x&31)/w*w)){}
 __device__ void sync()const{__syncwarp(mask);}
 __device__ bool any(bool x)const{return __any_sync(mask,x);}
 __device__ bool all(bool x)const{return __all_sync(mask,x);}
};
template<int Stack>struct CofState {
 W128 stack[Stack],value;U output[Stack],small_value;WMont128 modulus;
 V pick,curve_skip,brent_active;int top,nf,state,kind;
};
__device__ inline bool cof_load128(const V* res,V no,V L0,V L1,V i,W128& n,int soa){
 V k=i>>1,s=i&1,len=s?L1:L0;
 if(soa){
  V base=s?L0:0;
  for(V j=4;j<len;j++)if(res[U(base+j)*no+k])return false;
  U lo=res[U(base)*no+k];if(len>1)lo|=U(res[U(base+1)*no+k])<<32;
  U hi=len>2?U(res[U(base+2)*no+k]):0;if(len>3)hi|=U(res[U(base+3)*no+k])<<32;
  n={lo,hi};return true;
 }
 const V* r=res+U(k)*(L0+L1)+(s?L0:0);
 for(V j=4;j<len;j++)if(r[j])return false;
 n={U(r[0])|(len>1?U(r[1])<<32:0),(len>2?U(r[2]):0)|(len>3?U(r[3])<<32:0)};return true;
}
extern "C" __global__ void cof_wide_quick(V nc,V L0,V L1,const V* res,V* status,int soa){
 V tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=2*nc)return;
 V i=soa?(tid>=nc?(tid-nc)*2+1:tid*2):tid;
 if(status[i]!=COF_WIDE_PENDING)return;
 W128 n;if(!cof_load128(res,nc,L0,L1,i,n,soa)){status[i]=UINT32_MAX;return;}
 if(!n.hi)return;
 if((n.lo&1)&&wprime128(WMont128(n)))status[i]=UINT32_MAX-1;
}
extern "C" __global__ void cof_wide_cpu(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&status[i]==COF_WIDE_PENDING)status[i]=UINT32_MAX;}
extern "C" __global__ void cof_wide_select(V n,V side,const V* status,V* list,V* count){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;i=2*i+side;if(status[i]==COF_WIDE_PENDING&&status[i^1]!=UINT32_MAX-1)list[atomicAdd(count,1u)]=i;}
extern "C" __global__ void cof_wide_skip(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&status[i]==COF_WIDE_PENDING&&status[i^1]==UINT32_MAX-1)status[i]=UINT32_MAX-1;}
// Pack similar-sized residuals into each warp. This changes scheduling only;
// coordinates still determine every candidate's search seeds.
extern "C" __global__ void cof_wide_hist(V n,V no,V L0,V L1,const V* res,int soa,const V* list,V* hist){V j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;W128 x;cof_load128(res,no,L0,L1,list[j],x,soa);atomicAdd(hist+wbits128(x),1u);}
extern "C" __global__ void cof_wide_order(V n,V no,V L0,V L1,const V* res,int soa,const V* list,V* offsets,V* ordered){V j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;W128 x;cof_load128(res,no,L0,L1,list[j],x,soa);ordered[atomicAdd(offsets+wbits128(x),1u)]=list[j];}
extern "C" __global__ void cof_wide_hist_dev(const V* count,V min_n,V no,V L0,V L1,const V* res,int soa,const V* list,V* hist){V n=*count;if(n<min_n)return;for(V j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x){W128 x;cof_load128(res,no,L0,L1,list[j],x,soa);atomicAdd(hist+wbits128(x),1u);}}
extern "C" __global__ void cof_wide_order_dev(const V* count,V min_n,V no,V L0,V L1,const V* res,int soa,const V* list,V* offsets,V* ordered){V n=*count;if(n<min_n)return;for(V j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x){W128 x;cof_load128(res,no,L0,L1,list[j],x,soa);ordered[atomicAdd(offsets+wbits128(x),1u)]=list[j];}}
__device__ U group_brent64(U n,U seed,U budget,V* pick,U* value,const CofGroup& cg){
 V lane=cg.lane;if(!(n&1))return 2;if(!budget||n<4)return 0;Mont64 m(n);U sd=seed+2*U(lane),c=m.enc(sd%(n-1)+1),y=m.enc(sd%(n-3)+2),x=y,ys=y,q=m.one,g=1,r=1,used=0;bool dead=false;
 while(true){x=y;for(U i=0;i<r;i++)y=add(m.prod(y,y),c,n);used+=r;bool any=false;
  for(U k=0;k<r;){ys=y;U lim=r-k<64?r-k:64;for(U i=0;i<lim;i++){y=add(m.prod(y,y),c,n);q=m.prod(q,x>y?x-y:y-x);}g=dead?1:gcd(q,n);k+=lim;if(cg.any(g!=1)){any=true;break;}}
  used+=r;r*=2;
  if(any){U d=0;if(g==n){for(V i=0;i<=64;i++){ys=add(m.prod(ys,ys),c,n);g=gcd(x>ys?x-ys:ys-x,n);if(g!=1)break;}}if(g>1&&g<n)d=g;else if(g!=1)dead=true;
   if(lane==0)*pick=UINT32_MAX;cg.sync();if(d)atomicMin(pick,lane);cg.sync();V w=*pick;if(w!=UINT32_MAX){if(lane==w)*value=d;cg.sync();U f=*value;cg.sync();return f;}}
  if(cg.all(dead)||used>budget)return 0;}}
__device__ U group_ecm64(U n,U seed,Options o,const U* powers,V npowers,const U* primes2,V nprimes2,V* pick,U* value,const CofGroup& cg,V curve_skip=0){
 if(curve_skip>=o.curves)return 0;
 V rem=o.curves-curve_skip,waves=(rem-1)/cg.width+1;
 for(V wave=0;wave<waves;++wave){
  U ju=U(curve_skip)+U(wave)*cg.width+cg.lane;V j=V(ju);U d=0;
  if(ju<o.curves){
   d=ecm_sched(n,6+seed%100000+17*ju,powers,npowers,primes2,nprimes2);
   if(d<=1||d>=n||n%d)d=0;
  }
  if(cg.any(d!=0)){
   if(!cg.lane)*pick=UINT32_MAX;cg.sync();
   if(d)atomicMin(pick,j);cg.sync();
   V winner=*pick;
   if(winner!=UINT32_MAX&&ju==U(winner))*value=d;cg.sync();
   U result=*value;cg.sync();
   return result;
  }
 }
 return 0;
}
__device__ W128 coop_ecm128(const WMont128& m,U seed,Options o,const U* powers,V npowers,const U* primes2,V nprimes2,V* pick,W128* value,const CofGroup& cg,V curve_skip=0,V curve_limit=0,bool* paused_out=nullptr,V* next_skip_out=nullptr){
 if(paused_out)*paused_out=false;
 if(next_skip_out)*next_skip_out=o.curves;
 if(curve_skip>=o.curves)return {};
 V end_curve=o.curves;
 if(curve_limit&&U(curve_skip)+curve_limit<o.curves)end_curve=curve_skip+curve_limit;
 V rem=end_curve-curve_skip,waves=(rem-1)/cg.width+1;
 for(V wave=0;wave<waves;++wave){
  U ju=U(curve_skip)+U(wave)*cg.width+cg.lane;V j=V(ju);W128 d{};
  if(ju<end_curve){
   d=wecm128(m,6+seed%100000+17*ju,powers,npowers,primes2,nprimes2);
   if(!(d>W128(1)&&d<m.n))d={};
  }
  if(cg.any(d!=W128())){
   if(cg.lane==0)*pick=UINT32_MAX;cg.sync();
   if(d!=W128())atomicMin(pick,j);cg.sync();
   V winner=*pick;
   if(winner!=UINT32_MAX&&ju==U(winner))*value=d;cg.sync();
   W128 result=*value;cg.sync();
   return result;
  }
 }
 if(end_curve<o.curves){
  if(paused_out)*paused_out=true;
  if(next_skip_out)*next_skip_out=end_curve;
 }
 return {};
}
__device__ W128 coop_brent128_impl(const WMont128& m,U seed,U budget,V* pick,W128* value,const CofGroup& cg,Brent128Lane* ckpt,bool resume,U step_limit,bool* paused_out){
 if(paused_out)*paused_out=false;
 W128 c,y,x,ys,q,g(1);U r,k_pos,used;V phase,dead;
 if(resume&&ckpt){
  Brent128Lane st=ckpt[cg.lane];
  x=st.x;y=st.y;c=st.c;r=st.r;k_pos=st.k_pos;used=st.used;phase=st.phase;dead=st.dead;
 }else{
  U sd=seed+2*U(cg.lane);
  c=m.enc(sd+1);y=m.enc(sd+2);x=y;r=1;k_pos=0;used=0;phase=0;dead=0;
 }
 U slice_used=0;
 while(true){
  if(phase==0){
   if(k_pos==0)x=y;
   U rem=r-k_pos;
   U todo=(step_limit&&rem>step_limit-slice_used)?(step_limit-slice_used):rem;
   for(U j=0;j<todo;j++)y=m.plus(m.prod(y,y),c);
   k_pos+=todo;used+=todo;slice_used+=todo;
   if(k_pos<r){
    if(ckpt)ckpt[cg.lane]={x,y,c,r,k_pos,used,0u,dead};
    if(paused_out)*paused_out=true;
    return {};
   }
   k_pos=0;phase=1;
  }
  bool any=false;g=W128(1);ys=y;
  while(k_pos<r){
   if(step_limit&&slice_used>=step_limit){
    if(ckpt)ckpt[cg.lane]={x,y,c,r,k_pos,used,1u,dead};
    if(paused_out)*paused_out=true;
    return {};
   }
   ys=y;U count=r-k_pos<64?r-k_pos:64;q=m.one;
   for(U j=0;j<count;j++){y=m.plus(m.prod(y,y),c);q=m.prod(q,x>y?x-y:y-x);}
   g=dead?W128(1):wgcd128(q,m.n);k_pos+=count;used+=count;slice_used+=count;
   if(cg.any(g!=W128(1))){any=true;break;}
  }
  if(k_pos<r)used+=(r-k_pos);
  r*=2;k_pos=0;phase=0;
  if(any){
   W128 d{};
   if(g==m.n){for(unsigned j=0;j<64;j++){ys=m.plus(m.prod(ys,ys),c);g=wgcd128(x>ys?x-ys:ys-x,m.n);if(g!=W128(1))break;}}
   if(g>W128(1)&&g<m.n)d=g;else if(g!=W128(1))dead=1;
   if(cg.lane==0)*pick=UINT32_MAX;cg.sync();if(d!=W128())atomicMin(pick,cg.lane);cg.sync();V winner=*pick;
   if(winner!=UINT32_MAX){if(cg.lane==winner)*value=d;cg.sync();W128 result=*value;cg.sync();return result;}
  }
  if(cg.all(dead!=0)||used>budget)return {};
 }
}
__device__ W128 coop_brent128(const WMont128& m,U seed,U budget,V* pick,W128* value,const CofGroup& cg){
 return coop_brent128_impl(m,seed,budget,pick,value,cg,nullptr,false,0,nullptr);
}
template<int Width,int Stack>__device__ void wide_split_one_job(V job,const V* list,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible,V max_curves_slice,U max_brent_steps,Brent128Lane* brent_ckpt,V* still_pending,CofState<Stack>& st,const CofGroup& cg){
 V i=list[job],lane=cg.lane;
 if(status[i]!=COF_WIDE_PENDING)return;
 W128 original;cof_load128(res,no,L0,L1,i,original,soa);o=side_options(o,i%2);
 U seed=U(pos[i/2])+31*(i%2)+1;
 auto& stack=st.stack;auto& value=st.value;auto& output=st.output;auto& small_value=st.small_value;
 auto& modulus=st.modulus;auto& pick=st.pick;auto& curve_skip=st.curve_skip;auto& brent_active=st.brent_active;auto& top=st.top;auto& nf=st.nf;auto& state=st.state;auto& kind=st.kind;
 if(!lane){
  state=0;brent_active=0;
  if(!partial&&carry&&(carry[i].flags&1u)&&carry[i].top>0&&int(carry[i].top)<=Stack&&int(carry[i].nf)<=Stack){
   top=int(carry[i].top);nf=int(carry[i].nf);
   for(int k=0;k<top;k++)stack[k]=carry[i].stack[k];
   for(int k=0;k<nf;k++)output[k]=carry[i].output[k];
   curve_skip=carry[i].curve_skip;
   brent_active=(carry[i].flags&2u)?1u:0u;
  }else{
   top=1;nf=0;stack[0]=original;curve_skip=0;brent_active=0;
  }
 }
 bool sliced_pause=false,save_brent=false;V save_skip=0;
 while(true){cg.sync();if(state||!top)break;W128 x=stack[top-1];V skip=curve_skip;V ba=brent_active;
  if(!lane){kind=x==W128(1)?1:(!x.hi&&prime(x.lo)?2:0);
   if(!kind&&x.hi&&(x.lo&1)){modulus.init(x);if(x!=original&&wprime128(modulus))kind=3;}
   if(!kind&&top+nf+1>int(o.k))kind=3;}
  cg.sync();
  if(kind==1){if(!lane){--top;curve_skip=0;brent_active=0;}continue;}
  if(kind==2){if(!lane){--top;curve_skip=0;brent_active=0;if(x.lo>o.lp||nf>=int(o.k))state=2;else output[nf++]=x.lo;}continue;}
  if(kind==3){if(!lane)state=2;continue;}
  W128 d{};bool paused=false;V next_skip=0;bool next_brent=false;
  if(!(x.lo&1))d=2;
  else if(!x.hi){
   U rho_cap=(max_brent_steps&&max_brent_steps<o.rho)?max_brent_steps:o.rho;
   U part=group_brent64(x.lo,seed,rho_cap,&pick,&small_value,cg);
   if(!part)part=group_ecm64(x.lo,seed,o,powers,npowers,primes2,nprimes2,&pick,&small_value,cg,skip);
   d=part;
  }else{
   bool ran_ecm=false;
   if(!ba&&skip<o.curves){
    ran_ecm=true;
    bool ecm_p=false;V ecm_next=o.curves;
    d=coop_ecm128(modulus,seed,o,powers,npowers,primes2,nprimes2,&pick,&value,cg,skip,max_curves_slice,&ecm_p,&ecm_next);
    if(d==W128()&&ecm_p){paused=true;next_skip=ecm_next;next_brent=false;}
   }
   if(d==W128()&&!paused){
    U budget=wbudget128(x,o);
    if(budget){
     if(ran_ecm&&max_curves_slice>0&&!partial){
      paused=true;next_skip=o.curves;next_brent=false;
     }else{
      bool bp=false;
      Brent128Lane* job_ckpt=brent_ckpt?(brent_ckpt+U(job)*Width):nullptr;
      d=coop_brent128_impl(modulus,seed,budget,&pick,&value,cg,job_ckpt,ba!=0,max_brent_steps,&bp);
      if(d==W128()&&bp){paused=true;next_skip=o.curves;next_brent=true;}
     }
    }
   }
  }
  if(!lane){
   if(paused){
    state=3;sliced_pause=true;save_skip=next_skip;save_brent=next_brent;
   }else{
    curve_skip=0;brent_active=0;
    if(d==W128()){state=partial?3:5;}
    else if(d<=W128(1)||d>=x||top+1>Stack)state=4;
    else{W128 rem,quot=wdiv128(x,d,rem);if(rem!=W128())state=4;else{--top;if(d>quot){stack[top++]=d;stack[top++]=quot;}else{stack[top++]=quot;stack[top++]=d;}}}
   }
  }
 }
 if(!lane){
  if(state==3){
   if(carry&&top>0&&top<=WIDE_CARRY_MAX&&nf<=WIDE_CARRY_MAX){
    WideCarry& wc=carry[i];
    for(int k=0;k<top;k++)wc.stack[k]=stack[k];
    for(int k=0;k<nf;k++)wc.output[k]=output[k];
    wc.top=V(top);wc.nf=V(nf);
    wc.curve_skip=sliced_pause?save_skip:(carry_skip_eligible?o.curves:0);
    wc.flags=1u|(save_brent?2u:0u);
    if(sliced_pause&&still_pending)atomicAdd(still_pending,1u);
   }else if(sliced_pause){
    state=5;
   }
  }
  if(state){status[i]=state==4?COF_ARITH_ERROR:(state==3?COF_WIDE_PENDING:(state==5?UINT32_MAX:UINT32_MAX-1));}
  else if(nf>int(stride)){status[i]=COF_ARITH_ERROR;}
  else if(fac32){
   bool bad=false;
   for(int j=0;j<nf;j++)if(output[j]>UINT32_MAX){bad=true;break;}
   if(bad)status[i]=COF_ARITH_ERROR;
   else{for(int j=0;j<nf;j++)((V*)factors)[U(i)*stride+j]=V(output[j]);status[i]=V(nf);}
  }else{
   for(int j=0;j<nf;j++)((U*)factors)[U(i)*stride+j]=output[j];
   status[i]=V(nf);
  }
 }
 cg.sync();
}
template<int Width>__device__ void wide_split_group(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible,V max_curves_slice=0,U max_brent_steps=0,Brent128Lane* brent_ckpt=nullptr,V* still_pending=nullptr){
 V total=*count;if(total<min_n||total>=max_n)return;
 V limit=(max_jobs&&max_jobs<total)?max_jobs:total;
 constexpr int Jobs=32/Width,Stack=Width==32?MAXF:4;
 V initial_slots=gridDim.x*V(Jobs);
 V job=blockIdx.x*V(Jobs)+threadIdx.x/Width;
 if(job>=limit)return;
 CofGroup cg(Width);
 __shared__ CofState<Stack> shared[Jobs];
 auto& st=shared[threadIdx.x/Width];
 while(job<limit){
  wide_split_one_job<Width,Stack>(job,list,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible,max_curves_slice,max_brent_steps,brent_ckpt,still_pending,st,cg);
  if(!cursor||initial_slots>=limit)break;
  V next_j=0;
  if(cg.lane==0)next_j=initial_slots+atomicAdd(cursor,1u);
  job=__shfl_sync(cg.mask,next_j,0);
 }
}
extern "C" __global__ void cof_wide_split(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible){wide_split_group<32>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible);}
extern "C" __global__ void cof_wide_split8(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible){wide_split_group<8>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible);}
extern "C" __global__ void cof_wide_split4(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible){wide_split_group<4>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible);}
extern "C" __global__ void cof_wide_split_sliced(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible,V max_curves_slice,U max_brent_steps,Brent128Lane* brent_ckpt,V* still_pending){wide_split_group<32>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible,max_curves_slice,max_brent_steps,brent_ckpt,still_pending);}
extern "C" __global__ void cof_wide_split8_sliced(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible,V max_curves_slice,U max_brent_steps,Brent128Lane* brent_ckpt,V* still_pending){wide_split_group<8>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible,max_curves_slice,max_brent_steps,brent_ckpt,still_pending);}
extern "C" __global__ void cof_wide_split4_sliced(const V* list,const V* count,V min_n,V max_n,V max_jobs,V* cursor,V no,V L0,V L1,const V* res,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2,V partial,WideCarry* carry,V carry_skip_eligible,V max_curves_slice,U max_brent_steps,Brent128Lane* brent_ckpt,V* still_pending){wide_split_group<4>(list,count,min_n,max_n,max_jobs,cursor,no,L0,L1,res,soa,pos,o,stride,status,factors,fac32,powers,npowers,primes2,nprimes2,partial,carry,carry_skip_eligible,max_curves_slice,max_brent_steps,brent_ckpt,still_pending);}
// Independent GPU/Boost tests exercise arithmetic at the full 128-bit boundary.
extern "C" __global__ void w128_arithmetic_probe(V n,const W128* in,W128* out){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 W128 modulus=in[3*i],a=in[3*i+1],b=in[3*i+2],ar,br,g,rem;wdiv128(a,modulus,ar);wdiv128(b,modulus,br);WMont128 m(modulus);
 W128* dst=out+9*U(i);dst[0]=m.dec(m.prod(m.enc(ar),m.enc(br)));dst[1]=m.plus(ar,br);dst[2]=m.minus(ar,br);dst[3]=wgcd128(a,modulus);
 dst[4]=winv128(ar,modulus,g);dst[5]=g;dst[6]=b==W128()?W128():wdiv128(a,b,rem);dst[7]=b==W128()?a:rem;dst[8]=m.dec(m.enc(a));
}
