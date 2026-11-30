// Exclusive scan: each block scans its own 128 elements, then host recursively scans block totals.
template<class T> __device__ void scan_block(const T* in,T* out,T* totals,V n,T* a){
 V lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
 a[lane]=i<n?in[i]:0;__syncthreads();
 for(V step=1;step<blockDim.x;step*=2){V k=(lane+1)*2*step-1;if(k<blockDim.x)a[k]+=a[k-step];__syncthreads();}
 if(lane==0){totals[blockIdx.x]=a[blockDim.x-1];a[blockDim.x-1]=0;}__syncthreads();
 for(V step=blockDim.x/2;step;step/=2){V k=(lane+1)*2*step-1;if(k<blockDim.x){T x=a[k-step];a[k-step]=a[k];a[k]+=x;}__syncthreads();}
 if(i<n)out[i]=a[lane];
}
extern "C" __global__ void scan_block32(const V* in,V* out,V* totals,V n){__shared__ V a[128];scan_block(in,out,totals,n,a);}
extern "C" __global__ void scan_block64(const U* in,U* out,U* totals,V n){__shared__ U a[128];scan_block(in,out,totals,n,a);}
extern "C" __global__ void scan_add32(V* out,const V* off,V n){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=off[blockIdx.x];}
extern "C" __global__ void scan_add64(U* out,const U* off,V n){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=off[blockIdx.x];}
// inside namespace gnfs in generated NVRTC source
// Factor-base roots are resident on the device; each tile pulls them back to its
// lattice here instead of on the host (the CPU loop dominated large tiles).
extern "C" __global__ void make_entries(const FBRoot* rs,V n,Tile t,Entry* out,V* error){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;bool ok=true;out[i]=make_entry(rs[i],t,ok);if(!ok)atomicExch(error,1);}
// Sieve walk. One thread owns one congruence over `chunk` consecutive rows.
// For divisor==1 (almost all entries) the first hit of row y is (a*y+b) mod m,
// updated by one addition per row; other entries use the exact row() pullback.
// mode 0: add log weight; mode 1: count hits of ranked candidates; mode 2: emit primes.
extern "C" __global__ void walk(const Entry* es,V ne,Tile t,V chunk,U base,U count,int mode,V* score,const V* rank,U* cnt,const U* off,V* primes){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;Entry e=es[id%ne];V y0=V(id/ne)*chunk;if(y0>=t.h)return;V y1=t.h-y0<chunk?t.h:y0+chunk;
 auto act=[&](V pos){if(mode==0){atomicAdd(score+pos,e.weight);return;}V j=rank[pos];if(j==UINT32_MAX)return;U z=atomicAdd((unsigned long long*)(cnt+j),1ULL);if(mode==2)primes[off[j]+z]=e.p;};
 if(e.divisor==1&&e.step==e.mod){U m=e.step,a=mul(e.slope,e.rowcoef,m);Row r=row(e,t,y0);U x=r.first;for(V y=y0;y<y1;y++){for(U xx=x;xx<t.w;xx+=m)act(y*t.w+V(xx));x+=a;if(x>=m)x-=m;}return;}
 for(V y=y0;y<y1;y++){Row r=row(e,t,y);for(V k=0;k<r.count;k++)act(y*t.w+r.first+k*r.step);}
}
// Small moduli have thousands of hits per row. Share each congruence across a
// warp so the p=2 thread does not serialize an entire half-row of atomic adds.
extern "C" __global__ void walk_small(const Entry* es,V ne,Tile t,U base,U count,V* score){
 U thread=U(blockIdx.x)*blockDim.x+threadIdx.x,warp=thread/32;if(warp>=count)return;
 V lane=threadIdx.x%32;U id=base+warp;Entry e=es[id%ne];V y=V(id/ne);Row r{};
 if(lane==0)r=row(e,t,y);
 r.first=__shfl_sync(0xffffffff,r.first,0);r.step=__shfl_sync(0xffffffff,r.step,0);r.count=__shfl_sync(0xffffffff,r.count,0);
 for(V k=lane;k<r.count;k+=32)atomicAdd(score+y*t.w+r.first+k*r.step,e.weight);
}
// Norms are evaluated in thread-local limbs; only survivors are stored (wide_pack).
#define WMAX 64
// Conservative early reject: a double evaluation of the homogeneous norm with an
// error bound far above the true rounding error (2^-40 of the sum of |terms|).
// Rejects only when the exact floor(log2|norm|) provably exceeds the threshold,
// so the surviving set equals the exact multi-limb test; NaN/inf never reject.
__device__ inline bool surely_above(const double* dc,V degree,double a,double b,U allowance){
 if(degree>64)return false; // keep the 2^-40 error margin conservative at high degree
 // Homogeneous Horner: O(degree) operations, including the sum of absolute
 // monomials used by the conservative rounding bound. No division by b.
 double sum=dc[degree],abs_sum=fabs(sum),bp=1;
 for(V k=degree;k--;){bp*=b;double term=dc[k]*bp;sum=sum*a+term;abs_sum=abs_sum*fabs(a)+fabs(term);}
 double low=fabs(sum)-abs_sum*0x1p-40;if(!(low>=4.0))return false;int e=ilogb(low);return e>=2&&U(allowance)<44*U(e-1);}
extern "C" __global__ void wide_mark(Tile t,WideSpec sp,const V* co,const V* signs,const double* dco,const V* s0,const V* s1,V bias0,V bias1,Options o,V* mark,V* error){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;Candidate c=point(t,i);if(c.b==0)return;V L=sp.limbs;V n[WMAX],neg[WMAX],tmp[WMAX];U margin=U(o.k)*weight(o.lp)+U(o.slack)+128;
 if(!o.all&&mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53)){double fa=double(c.a),fb=double(c.b);if(surely_above(dco,1,fa,fb,s0[i]+bias0+margin)||surely_above(dco+2,sp.degree,fa,fb,s1[i]+bias1+margin))return;}
 if(!wnorm(n,neg,tmp,co,signs,1,L,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n,L)||(!o.all&&s0[i]+bias0+margin<44*wfloorbits(n,L)))return;
 if(!wnorm(n,neg,tmp,co+U(2)*L,signs+2,sp.degree,L,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n,L)||(!o.all&&s1[i]+bias1+margin<44*wfloorbits(n,L)))return;
 mark[i]=gcd(mag(c.a),mag(c.b))==1;}
extern "C" __global__ void wide_pack(Tile t,WideSpec sp,const V* co,const V* signs,const V* mark,const V* off,Candidate* cs,V* residuals,V* error){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h||!mark[i])return;V L=sp.limbs,k=off[i];Candidate c=point(t,i);cs[k]=c;V* r=residuals+U(k)*2*L;V neg[WMAX],tmp[WMAX];
 if(!wnorm(r,neg,tmp,co,signs,1,L,c.a,c.b)||!wnorm(r+L,neg,tmp,co+U(2)*L,signs+2,sp.degree,L,c.a,c.b))atomicExch(error,1);}
// Resieve of the dense factor-base primes (mod < tile width) by trial division of the
// few survivors: walking every hit of a small prime costs ~w*h/p per entry, while
// survivors are ~1e-4 of the points.  Records each dividing prime once (the host
// divides out the full power).  mode 1: count; mode 2: emit.
extern "C" __global__ void trial_hits(V nc,V L,const V* norms,int side,const V* primes,V np,int mode,U* cnt,const U* off,V* out){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;const V* n=norms+(U(i)*2+side)*L;V len=L;while(len&&!n[len-1])--len;U local=0;
 for(V k=0;k<np;k++){V p=primes[k];if(wrem(n,p,len))continue;if(mode==1)local++;else{U z=atomicAdd((unsigned long long*)(cnt+i),1ULL);out[off[i]+z]=p;}}
 if(mode==1&&local)atomicAdd((unsigned long long*)(cnt+i),local);}
extern "C" __global__ void wide_rank(V n,const V* mark,const V* off,V* rank){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)rank[i]=mark[i]?off[i]:UINT32_MAX;}
extern "C" __global__ void wide_strip_csr(V L,V nc,V* residuals,int side,const U* off,const V* primes){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;V* n=residuals+(U(i)*2+side)*L;for(U j=off[i];j<off[i+1];j++){V p=primes[j];while(!wrem(n,p,L))wdiv(n,p,L);}}
extern "C" __global__ void wide_filter(V nc,V L,const V* res,const V* bound,V* mark){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc)mark[i]=wcmp(res+U(i)*2*L,bound,L)<=0&&wcmp(res+(U(i)*2+1)*L,bound,L)<=0;}
extern "C" __global__ void wide_output(V nc,V L,const V* mark,const V* off,const Candidate* cs,const V* res,Candidate* out,V* outres){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||!mark[i])return;V k=off[i];out[k]=cs[i];wcopy(outres+U(k)*2*L,res+U(i)*2*L,2*L);}

// Keep only the resieve certificates of surviving candidates; CSR order within a row
// is immaterial (atomic emit order). The host validates the exact norm product.
extern "C" __global__ void hit_sizes(V nc,const V* mark,const V* off,const U* old,U* sizes){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc&&mark[i])sizes[off[i]]=old[i+1]-old[i];}
extern "C" __global__ void hit_compact(V nc,const V* mark,const V* off,const U* old,const V* primes,const U* dst,V* output){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||!mark[i])return;U start=dst[off[i]];for(U j=old[i];j<old[i+1];j++)output[start+j-old[i]]=primes[j];}
extern "C" __global__ void wide_cofactor(V nc,V L,const V* residuals,const Candidate* cs,Options o,V stride,V* status,V* factors){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2*nc)return;const V* r=residuals+U(i)*L;
 for(V j=2;j<L;j++)if(r[j]){status[i]=UINT32_MAX;return;}
 U n=r[0];if(L>1)n|=U(r[1])<<32;
 Side s{};s.rem=n;classify(s,o);U seed=U(cs[i/2].pos)+31*(i%2)+1;
 if(!s.status)split_stage(s,o,false,seed);if(!s.status)split_stage(s,o,true,seed);
 if(s.status==2){status[i]=UINT32_MAX-1;return;}if(s.status!=1||s.size>stride){status[i]=UINT32_MAX;return;}
 status[i]=s.size;for(V j=0;j<s.size;j++)factors[U(i)*stride+j]=V(s.factors[j]);
}
