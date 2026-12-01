// 65..128-bit staged cofactorization. The 64-bit path remains unchanged.
__device__ inline bool cof_load128(const V* res,V L,V i,W128& n){
 const V* r=res+U(i)*L;for(V j=4;j<L;j++)if(r[j])return false;
 n={U(r[0])|(L>1?U(r[1])<<32:0),(L>2?U(r[2]):0)|(L>3?U(r[3])<<32:0)};return true;
}
extern "C" __global__ void cof_wide_quick(V nc,V L,const V* res,V* status){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2*nc||status[i]!=COF_WIDE_PENDING)return;
 W128 n;if(!cof_load128(res,L,i,n)){status[i]=UINT32_MAX;return;}
 if(!n.hi)return;
 if((n.lo&1)&&wprime128(WMont128(n)))status[i]=UINT32_MAX-1;
}
extern "C" __global__ void cof_wide_cpu(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&status[i]==COF_WIDE_PENDING)status[i]=UINT32_MAX;}
extern "C" __global__ void cof_wide_select(V n,V side,const V* status,V* list,V* count){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;i=2*i+side;if(status[i]==COF_WIDE_PENDING&&status[i^1]!=UINT32_MAX-1)list[atomicAdd(count,1u)]=i;}
extern "C" __global__ void cof_wide_skip(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&status[i]==COF_WIDE_PENDING&&status[i^1]==UINT32_MAX-1)status[i]=UINT32_MAX-1;}
__device__ W128 coop_ecm128(const WMont128& m,U seed,Options o,const U* powers,V npowers,const U* primes2,V nprimes2,V* pick,W128* value){
 W128 d{};V which=UINT32_MAX;
 for(V j=threadIdx.x;j<o.curves;j+=blockDim.x){d=wecm128(m,6+seed%100000+17*U(j),powers,npowers,primes2,nprimes2);if(d>W128(1)&&d<m.n){which=j;break;}}
 if(threadIdx.x==0)*pick=UINT32_MAX;__syncthreads();if(which!=UINT32_MAX)atomicMin(pick,which);__syncthreads();V winner=*pick;
 if(winner!=UINT32_MAX&&which==winner)*value=d;__syncthreads();W128 result=winner==UINT32_MAX?W128():*value;__syncthreads();return result;
}
__device__ W128 coop_brent128(const WMont128& m,U seed,U budget,V* pick,W128* value){
 U sd=seed+2*U(threadIdx.x),r=1,used=0;W128 c=m.enc(sd+1),y=m.enc(sd+2),x=y,ys=y,q=m.one,g(1);bool dead=false;
 while(true){x=y;for(U j=0;j<r;j++)y=m.plus(m.prod(y,y),c);used+=r;bool any=false;
  for(U k=0;k<r;){ys=y;U count=r-k<64?r-k:64;q=m.one;for(U j=0;j<count;j++){y=m.plus(m.prod(y,y),c);q=m.prod(q,x>y?x-y:y-x);}
   g=dead?W128(1):wgcd128(q,m.n);k+=count;if(__syncthreads_or(g!=W128(1))){any=true;break;}}
  used+=r;r*=2;
  if(any){W128 d{};if(g==m.n){for(unsigned j=0;j<64;j++){ys=m.plus(m.prod(ys,ys),c);g=wgcd128(x>ys?x-ys:ys-x,m.n);if(g!=W128(1))break;}}
   if(g>W128(1)&&g<m.n)d=g;else if(g!=W128(1))dead=true;
   if(threadIdx.x==0)*pick=UINT32_MAX;__syncthreads();if(d!=W128())atomicMin(pick,threadIdx.x);__syncthreads();V winner=*pick;
   if(winner!=UINT32_MAX){if(threadIdx.x==winner)*value=d;__syncthreads();W128 result=*value;__syncthreads();return result;}}
  if(__syncthreads_and(dead)||used>budget)return {};
 }
}
extern "C" __global__ void cof_wide_split(const V* list,const V* count,V L,const V* res,const Candidate* cs,Options o,V stride,V* status,U* factors,const U* powers,V npowers,const U* primes2,V nprimes2,V partial){
 if(blockIdx.x>=*count)return;V i=list[blockIdx.x],lane=threadIdx.x;W128 original;cof_load128(res,L,i,original);o=side_options(o,i%2);
 U seed=U(cs[i/2].pos)+31*(i%2)+1;
 __shared__ W128 stack[MAXF],value;__shared__ U output[MAXF],small_value;
 __shared__ WMont128 modulus;__shared__ V pick;__shared__ int top,nf,state,kind;
 if(!lane){top=1;nf=0;state=0;stack[0]=original;}
 while(true){__syncthreads();if(state||!top)break;W128 x=stack[top-1];
  if(!lane){kind=x==W128(1)?1:(!x.hi&&prime(x.lo)?2:0);
   if(!kind&&x.hi&&(x.lo&1)){modulus.init(x);if(x!=original&&wprime128(modulus))kind=3;}
   if(!kind&&top+nf+1>int(o.k))kind=3;}
  __syncthreads();
  if(kind==1){if(!lane)--top;continue;}
  if(kind==2){if(!lane){--top;if(x.lo>o.lp||nf>=int(o.k))state=2;else output[nf++]=x.lo;}continue;}
  if(kind==3){if(!lane)state=2;continue;}
  W128 d{};
  if(!(x.lo&1))d=2;
  else if(!x.hi){U part=coop_brent(x.lo,seed,o.rho,&pick,&small_value);if(!part)part=coop_ecm(x.lo,seed,o,&pick,&small_value);d=part;}
  else{d=coop_ecm128(modulus,seed,o,powers,npowers,primes2,nprimes2,&pick,&value);if(d==W128()){U budget=wbudget128(x,o);if(budget)d=coop_brent128(modulus,seed,budget,&pick,&value);}}
  if(!lane){if(d==W128()){state=partial?3:2;}else if(d<=W128(1)||d>=x||top+1>MAXF)state=4;
   else{W128 rem,quot=wdiv128(x,d,rem);if(rem!=W128())state=4;else{--top;stack[top++]=d;stack[top++]=quot;}}}
 }
 if(lane)return;
 if(state){status[i]=state==4?COF_ARITH_ERROR:(state==3?COF_WIDE_PENDING:UINT32_MAX-1);return;}
 if(nf>int(stride)){status[i]=COF_ARITH_ERROR;return;}
 status[i]=V(nf);for(int j=0;j<nf;j++)factors[U(i)*stride+j]=output[j];
}
// Independent GPU/Boost tests exercise arithmetic at the full 128-bit boundary.
extern "C" __global__ void w128_arithmetic_probe(V n,const W128* in,W128* out){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 W128 modulus=in[3*i],a=in[3*i+1],b=in[3*i+2],ar,br,g,rem;wdiv128(a,modulus,ar);wdiv128(b,modulus,br);WMont128 m(modulus);
 W128* dst=out+9*U(i);dst[0]=m.dec(m.prod(m.enc(ar),m.enc(br)));dst[1]=m.plus(ar,br);dst[2]=m.minus(ar,br);dst[3]=wgcd128(a,modulus);
 dst[4]=winv128(ar,modulus,g);dst[5]=g;dst[6]=b==W128()?W128():wdiv128(a,b,rem);dst[7]=b==W128()?a:rem;dst[8]=m.dec(m.enc(a));
}
