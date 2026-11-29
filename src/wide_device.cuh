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
extern "C" __global__ void wide_direct(const Entry* es,V ne,Tile t,U* score){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;U v=0;for(V j=0;j<ne;j++)if(hit(es[j],t,i))v+=es[j].weight;score[i]=v;}
extern "C" __global__ void wide_score(const Entry* es,V ne,Tile t,U base,U count,U* score){U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;V y=V(id%t.h);Entry e=es[id/t.h];Row r=row(e,t,y);for(V k=0;k<r.count;k++){V pos=y*t.w+r.first+k*r.step;atomicAdd((unsigned long long*)(score+pos),U(e.weight));}}
// One thread per sparse congruence; skip empty row intervals by exact floor sums.
// mode 0: score; mode 1: count; mode 2: emit. Dense entries use row-parallel kernels.
extern "C" __global__ void sparse_events(const Entry* es,V ne,Tile t,int mode,U* score,const V* rank,U* cnt,const U* off,V* primes){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ne)return;Entry e=es[i];SparseRows s=sparse_rows(e,t);U hits=sparse_prefix(s,s.h);V y=0;for(U k=0;k<hits;k++){y=sparse_select(s,k,y);V x=V((s.a*y+s.b)%s.m);V pos=y*t.w+x;if(mode==0)atomicAdd((unsigned long long*)(score+pos),U(e.weight));else{V j=rank[pos];if(j!=UINT32_MAX){U z=atomicAdd((unsigned long long*)(cnt+j),1ULL);if(mode==2)primes[off[j]+z]=e.p;}}++y;}}
extern "C" __global__ void wide_norms(Tile t,WideSpec sp,const V* co,const V* signs,const U* s0,const U* s1,Options o,V* norms,V* scratch,V* mark,V* error){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;Candidate c=point(t,i);if(c.b<=0||gcd(mag(c.a),mag(c.b))!=1)return;V L=sp.limbs;V* n0=norms+U(i)*2*L;V* n1=n0+L;V* neg=scratch+U(i)*2*L;V* tmp=neg+L;U margin=U(o.k)*weight(o.lp)+U(o.slack)+128;
 if(!wnorm(n0,neg,tmp,co,signs,1,L,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n0,L)||(!o.all&&s0[i]+margin<44*wfloorbits(n0,L)))return;
 if(!wnorm(n1,neg,tmp,co+U(2)*L,signs+2,sp.degree,L,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n1,L))return;mark[i]=o.all||s1[i]+margin>=44*wfloorbits(n1,L);}

extern "C" __global__ void wide_pack(Tile t,V L,const V* mark,const V* off,const V* norms,Candidate* cs,V* residuals){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h||!mark[i])return;V k=off[i];cs[k]=point(t,i);wcopy(residuals+U(k)*2*L,norms+U(i)*2*L,2*L);}
extern "C" __global__ void wide_rank(V n,const V* mark,const V* off,V* rank){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)rank[i]=mark[i]?off[i]:UINT32_MAX;}
extern "C" __global__ void wide_hit_count(const Entry* es,Tile t,U base,U count,const V* rank,U* cnt){U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;V y=V(id%t.h);Row r=row(es[id/t.h],t,y);for(V k=0;k<r.count;k++){V j=rank[y*t.w+r.first+k*r.step];if(j!=UINT32_MAX)atomicAdd((unsigned long long*)(cnt+j),1ULL);}}
extern "C" __global__ void wide_hit_emit(const Entry* es,Tile t,U base,U count,const V* rank,const U* off,U* cursor,V* primes){U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;V y=V(id%t.h);Entry e=es[id/t.h];Row r=row(e,t,y);for(V k=0;k<r.count;k++){V j=rank[y*t.w+r.first+k*r.step];if(j!=UINT32_MAX){U z=atomicAdd((unsigned long long*)(cursor+j),1ULL);primes[off[j]+z]=e.p;}}}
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
