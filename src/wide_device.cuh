// Exclusive scan: each block scans its own 128 elements, then host recursively scans block totals.
template<class T,bool Bits=false> __device__ void scan_block(const T* in,T* out,T* totals,V n,T* a){
 V lane=threadIdx.x,i=blockIdx.x*blockDim.x+lane;
 a[lane]=i<n?(Bits?T(__popc(V(in[i]))):in[i]):0;__syncthreads();
 for(V step=1;step<blockDim.x;step*=2){V k=(lane+1)*2*step-1;if(k<blockDim.x)a[k]+=a[k-step];__syncthreads();}
 if(lane==0){totals[blockIdx.x]=a[blockDim.x-1];a[blockDim.x-1]=0;}__syncthreads();
 for(V step=blockDim.x/2;step;step/=2){V k=(lane+1)*2*step-1;if(k<blockDim.x){T x=a[k-step];a[k-step]=a[k];a[k]+=x;}__syncthreads();}
 if(i<n)out[i]=a[lane];
}
extern "C" __global__ void scan_block32(const V* in,V* out,V* totals,V n){__shared__ V a[128];scan_block(in,out,totals,n,a);}
// Read bitmap words directly: no tile-sized popcount temporary or sentinel.
extern "C" __global__ void bit_scan_block(const V* bits,V* rank,V* totals,V nw){__shared__ V a[128];scan_block<V,true>(bits,rank,totals,nw,a);}
extern "C" __global__ void scan_block64(const U* in,U* out,U* totals,V n){__shared__ U a[128];scan_block(in,out,totals,n,a);}
extern "C" __global__ void scan_add32(V* out,const V* off,V n){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=off[blockIdx.x];}
extern "C" __global__ void scan_add64(U* out,const U* off,V n){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=off[blockIdx.x];}
// inside namespace gnfs in generated NVRTC source
// Factor-base roots are resident on the device; each tile pulls them back to its
// lattice here instead of on the host (the CPU loop dominated large tiles).
extern "C" __global__ void make_entries(const FBRoot* rs,V n,Tile t,DeviceEntry* out,ExceptionEntry* exceptions,V capacity,V* count,V* error){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;bool ok=true;Entry e=make_entry(rs[i],t,ok);
 if(e.divisor==1&&e.step==e.mod)out[i]=DeviceEntry(e);
 else{V k=atomicAdd(count,1u);if(k<capacity){exceptions[k]=ExceptionEntry(e);out[i]=DeviceEntry(e,exceptions+k,k);}else out[i]=DeviceEntry(rs[i],e.weight);}
 if(!ok)atomicExch(error,1);
}
// Shared tables are built at lo=j0=0. Only the row-origin term in dense roots
// changes per tile. Forward shared arithmetic errors even on another stream.
extern "C" __global__ void entry_tile(V nr,const V* roots,V* shifted,Tile t,const V* source_error,V* error){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(!i&&*source_error)atomicExch(error,1u);if(i>=nr)return;
 const V* a=roots+4*U(i);V* b=shifted+4*U(i);for(V k=0;k<4;k++)b[k]=a[k];
 if(a[3]>1)b[2]=V(sub(mul(a[1],mod(t.j0,a[0]),a[0]),mod(t.lo,a[0]),a[0]));
}
// Profile-only normal/exception ratio; no counters in the production kernel.
extern "C" __global__ void entry_stats(const DeviceEntry* es,V n,V* normals){
 V i=blockIdx.x*blockDim.x+threadIdx.x;bool normal=i<n&&!(es[i].weight&0x80000000u);
 V mask=__ballot_sync(0xffffffffu,normal);if(!(threadIdx.x&31))atomicAdd(normals,V(__popc(mask)));
}
// Sieve walk. One thread owns one congruence over `chunk` consecutive rows.
// For divisor==1 (almost all entries) the first hit of row y is (a*y+b) mod m,
// updated by one addition per row; other entries use the exact row() pullback.
// mode 0 (h.mode): add log weight.  Resieve modes (ranked candidates only): 1 count
// hits, 2 emit into the exact CSR `off`, 3 count and emit into `stride` inline slots
// per candidate; later hits of a candidate go to a bounded queue of (candidate, prime)
// pairs, so only those are placed again. state: [0] queue attempts (above qcap the host
// reruns count+emit), [1] a 32-bit count passed hcap, [2] the in-place CSR does not fit.
// Counts and CSR offsets are 32-bit unless `wide`: the host takes 32 bits only when
// nc*hcap <= UINT32_MAX, and every 32-bit count is checked against hcap (state[1], then
// a 64-bit recount), so no offset can wrap.
// The 1-bit candidate map (n/8 bytes, L2-resident) filters hits; the candidate index
// is the exclusive per-word prefix `rank` plus the popcount of the lower bits of the word.
// A coarse map (1 bit per 256 positions, n/2048 bytes, mostly L1-resident) rejects most
// hits first; candidates are about 2e-4 of the points.
struct HitOut{const V* bits;const V* rank;void* cnt;const void* off;V* primes;V* queue;V* state;const V* coarse;V stride,qcap,hcap;int mode,wide;};
static_assert(sizeof(HitOut)==88,"HitOut ABI");
__device__ inline U off_at(const void* o,int wide,U i){return wide?((const U*)o)[i]:U(((const V*)o)[i]);}
__device__ inline U hit_slot(const HitOut& h,V j,V n){if(h.wide)return atomicAdd((unsigned long long*)h.cnt+j,(unsigned long long)n);V z=atomicAdd((V*)h.cnt+j,n);if(U(z)+n>h.hcap)atomicExch(h.state+1,1u);return z;}
// One thread per coarse bit (8 words of bits), one warp per coarse word.
extern "C" __global__ void coarse_bits(V nw,const V* bits,V* coarse){V c=blockIdx.x*blockDim.x+threadIdx.x,any=0;for(V i=0;i<8;i++){V w=c*8+i;if(w<nw)any|=bits[w];}V r=__ballot_sync(0xffffffffu,any!=0);if((c&31)==0&&c*8<nw)coarse[c>>5]=r;}
__device__ inline V bit_rank(const V* bits,const V* rank,V pos,bool& hit){V w=bits[pos>>5],b=pos&31;hit=(w>>b)&1;return rank[pos>>5]+__popc(w&((1u<<b)-1));}
__device__ inline void hit_emit(const HitOut& h,V j,V p){U z=hit_slot(h,j,1);if(h.mode==2)h.primes[off_at(h.off,h.wide,j)+z]=p;else if(h.mode==3){if(z<h.stride)h.primes[U(j)*h.stride+z]=p;else{V s=atomicAdd(h.state,1u);if(s<h.qcap){h.queue[2*U(s)]=j;h.queue[2*U(s)+1]=p;}}}}
__device__ inline void hit_at(const HitOut& h,V pos,V p){V c=pos>>8;if(!((__ldg(h.coarse+(c>>5))>>(c&31))&1))return;bool hit;V j=bit_rank(h.bits,h.rank,pos,hit);if(hit)hit_emit(h,j,p);}
extern "C" __global__ void walk(const DeviceEntry* es,V ne,Tile t,V chunk,U base,U count,V* score,HitOut h){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;Entry e=es[id%ne].get(t);V y0=V(id/ne)*chunk;if(y0>=t.h)return;V y1=t.h-y0<chunk?t.h:y0+chunk;
 auto act=[&](V pos){if(!h.mode)atomicAdd(score+pos,e.weight);else hit_at(h,pos,e.p);};
 if(e.divisor==1&&e.step==e.mod){U m=e.step,a=mul(e.slope,e.rowcoef,m);Row r=row(e,t,y0);U x=r.first;for(V y=y0;y<y1;y++){for(U xx=x;xx<t.w;xx+=m)act(y*t.w+V(xx));x+=a;if(x>=m)x-=m;}return;}
 for(V y=y0;y<y1;y++){Row r=row(e,t,y);for(V k=0;k<r.count;k++)act(y*t.w+r.first+k*r.step);}
}
// Sparse congruences (mod >= w): one thread per entry enumerates only its hits with
// the Franke-Kleinjung basis (about w*h/mod of them) instead of visiting every row.
// Thread id = chunk*ne + entry: chunk 0 runs FK for eligible entries; entries that are
// not eligible (divisor > 1, unusual tile origin) walk rows [chunk*64, +64) exactly
// as in walk, so no single thread ever owns a full-height row loop.
extern "C" __global__ void walk_fk(const DeviceEntry* es,V ne,Tile t,U base,U count,V* score,HitOut h){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;Entry e=es[id%ne].get(t);V chunk=V(id/ne);bool ok=fk_ok(e,t);if(ok&&chunk)return;
 auto act=[&](V pos){if(!h.mode)atomicAdd(score+pos,e.weight);else hit_at(h,pos,e.p);};
 if(ok){I w=t.w,ht=t.h;FK f=fk_reduce(I(e.mod),I(mul(e.slope,e.rowcoef,e.mod)),w);I x=-t.lo,y=-t.j0;while(y<0)fk_next(f,w,x,y);while(y<ht){act(V(y)*t.w+V(x));fk_next(f,w,x,y);}return;}
 V y0=chunk*64;if(y0>=t.h)return;V y1=t.h-y0<64?t.h:y0+64;for(V y=y0;y<y1;y++){Row r=row(e,t,y);for(V k=0;k<r.count;k++)act(y*t.w+r.first+k*r.step);}
}
// Score pass in the shape of a block sieve (cf. the GATHER/SCATTER split of SIQS GPU
// sievers).  fk_scatter enumerates the hits of every sparse congruence and appends
// (x<<11 | weight) to the bucket of its row; a bucket overflow (or an entry without
// an FK basis) adds straight to global memory, so the score is exact either way.
// row_sieve then owns one row in shared memory: the dense congruences (mod < w) and
// the row's bucket are accumulated with shared atomics and the row is added to global
// memory once, coalesced.  Weights are < 2048 (64*ln(2^32) < 1420) and w <= 2^21.
extern "C" __global__ void fk_scatter(const DeviceEntry* es,V ne,Tile t,U base,U count,V* buckets,V* bcount,V cap,V* score){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;Entry e=es[id%ne].get(t);V chunk=V(id/ne);bool ok=fk_ok(e,t);if(ok&&chunk)return;
 auto act=[&](V y,V x){V k=atomicAdd(bcount+y,1u);if(k<cap)buckets[U(y)*cap+k]=(x<<11)|e.weight;else atomicAdd(score+U(y)*t.w+x,e.weight);};
 if(ok){I w=t.w,h=t.h;FK f=fk_reduce(I(e.mod),I(mul(e.slope,e.rowcoef,e.mod)),w);I x=-t.lo,y=-t.j0;while(y<0)fk_next(f,w,x,y);while(y<h){act(V(y),V(x));fk_next(f,w,x,y);}return;}
 V y0=chunk*64;if(y0>=t.h)return;V y1=t.h-y0<64?t.h:y0+64;for(V y=y0;y<y1;y++){Row r=row(e,t,y);for(V k=0;k<r.count;k++)atomicAdd(score+U(y)*t.w+r.first+k*r.step,e.weight);}
}
// ranges: triples (lo, hi, cooperative) of dense entries; cooperative ranges (small
// moduli, many hits per row) are walked by a whole warp per entry. One block scores
// the column segment [x0,x0+sw) of row y; key selects its bucket. Spilled records
// of a full bucket are found by scanning the side's bounded spill pool.
__device__ inline void row_scores(const DeviceEntry* es,const V* ranges,V nr,Tile t,V y,V x0,V sw,V key,const V* buckets,const V* bcount,V cap,const V* spill,V scap,const V* state,V* sh){
 V tid=threadIdx.x,nt=blockDim.x,lane=tid&31,warp=tid>>5,nw=nt>>5;bool whole=sw==t.w;
 for(V x=tid;x<sw;x+=nt)sh[x]=0;__syncthreads();
 for(V g=0;g<nr;g++){V lo=ranges[3*g],hi=ranges[3*g+1];
  if(ranges[3*g+2]){for(V i=lo+warp;i<hi;i+=nw){Entry e=es[i].get(t);Row r{};if(lane==0){r=row(e,t,y);if(!whole)r=row_segment(r,x0,x0+sw);}r.first=__shfl_sync(0xffffffffu,r.first,0);r.step=__shfl_sync(0xffffffffu,r.step,0);r.count=__shfl_sync(0xffffffffu,r.count,0);for(V k=lane;k<r.count;k+=32)atomicAdd(sh+r.first+k*r.step,e.weight);}}
  else for(V i=lo+tid;i<hi;i+=nt){Entry e=es[i].get(t);Row r=row(e,t,y);if(!whole)r=row_segment(r,x0,x0+sw);for(V k=0;k<r.count;k++)atomicAdd(sh+r.first+k*r.step,e.weight);}}
 V c=bcount[key],n=c<cap?c:cap;const V* b=buckets+U(key)*cap;for(V k=tid;k<n;k+=nt){V v=b[k];atomicAdd(sh+(v>>11),v&2047u);}
 if(spill&&c>cap){V m=state[1]<scap?state[1]:scap;for(V k=tid;k<m;k+=nt)if(spill[2*U(k)]==key){V v=spill[2*U(k)+1];atomicAdd(sh+(v>>11),v&2047u);}}
 __syncthreads();
}
extern "C" __global__ void row_sieve(const DeviceEntry* es,const V* ranges,V nr,Tile t,const V* buckets,const V* bcount,V cap,V* score){
 extern __shared__ V sh[];row_scores(es,ranges,nr,t,blockIdx.x,0,t.w,blockIdx.x,buckets,bcount,cap,nullptr,0,nullptr,sh);
 V* out=score+U(blockIdx.x)*t.w;for(V x=threadIdx.x;x<t.w;x+=blockDim.x)out[x]+=sh[x];
}

// Region-local scoring and side-to-side gating, inspired by Cognition's glas
// (cado-nfs-public b5ca9c4). Independent implementation: exact uint32 scores,
// existing conservative norm bounds and no Hopper-specific instructions.
// Every sparse hit goes to the bucket of its (row, column segment):
// key = y*nseg + (x>>shift), record = ((x-x0)<<11) | weight (segment-relative column < 2^21). A full bucket spills
// (key, record) pairs into one bounded pool per side. state: [0] invalid (pool or
// rare list exhausted; the caller reruns the legacy path), [1] spilled records,
// [2] row_pre_mark list length, [3+g] rare entries of FK group g.
// hp/hs (side 0 only, else null): the prime of each bucket/spill record, kept for the resieve.
__device__ inline void bucket_store(V key,V k,V n,V x,V step,V weight,V* buckets,V cap,V* spill,V scap,V* state,V p,V* hp,V* hs){
 V in=k<cap?(cap-k<n?cap-k:n):0;V* b=buckets+U(key)*cap+k;for(V j=0;j<in;j++)b[j]=((x+j*step)<<11)|weight;if(hp)for(V j=0;j<in;j++)hp[U(key)*cap+k+j]=p;
 if(in==n)return;V m=n-in,s=atomicAdd(state+1,m);
 for(V j=0;j<m;j++){if(s+j>=scap){atomicExch(state,1u);return;}spill[2*U(s+j)]=key;spill[2*U(s+j)+1]=((x+(in+j)*step)<<11)|weight;if(hs)hs[s+j]=p;}}
// kind 0: rows [64c,64c+64) of mod >= w congruences. A warp holds 32 consecutive
// entries of one chunk (consecutive warps take different chunks), so its lanes
// share rows: one atomic per row and warp reserves slots for all hitting lanes.
// kind 1: one thread per entry enumerates its FK hits; entries without an FK basis
// join the rare list. kind 2: rows [64c,64c+64) of each rare entry.
extern "C" __global__ void bucket_walk(const DeviceEntry* es,V ne,Tile t,U base,U count,int kind,const V* gate,V* buckets,V* bcount,V cap,V nseg,V shift,V* spill,V scap,V* rare,V rcap,V* nrare,V* state,V* hp,V* hs){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;if(id>=count)return;id+=base;V nch=(t.h+63)/64,entry,chunk;
 if(kind==0){U wi=id/32,ei=wi/nch*32+(id&31);if(ei>=ne)return;entry=V(ei);chunk=V(wi%nch);}
 else if(kind==1){if(id>=ne)return;entry=V(id);chunk=0;}
 else{U slot=id/nch;if(slot>=rcap||slot>=*nrare)return;entry=rare[slot];chunk=V(id%nch);}
 Entry e=es[entry].get(t);
 auto put=[&](V y,V x){V pos=y*t.w+x;if(gate&&!((gate[pos>>5]>>(pos&31))&1))return;V sg=x>>shift,key=y*nseg+sg;bucket_store(key,atomicAdd(bcount+key,1u),1,x-(sg<<shift),0,e.weight,buckets,cap,spill,scap,state,e.p,hp,hs);};
 if(kind==1){if(!fk_ok(e,t)){V r=atomicAdd(nrare,1u);if(r<rcap)rare[r]=entry;else atomicExch(state,1u);return;}
  FK f=fk_reduce(I(e.mod),I(mul(e.slope,e.rowcoef,e.mod)),t.w);I x=-t.lo,y=-t.j0;while(y<0)fk_next(f,t.w,x,y);while(y<I(t.h)){put(V(y),V(x));fk_next(f,t.w,x,y);}return;}
 V y0=chunk*64;if(y0>=t.h)return;V y1=t.h-y0<64?t.h:y0+64;
 if(kind==0&&e.divisor==1&&e.step==e.mod&&e.mod>=t.w){U m=e.step,a=mul(e.slope,e.rowcoef,m),x=row(e,t,y0).first;V lane=threadIdx.x&31;
  for(V y=y0;y<y1;y++){bool have=x<t.w;if(have&&gate){V pos=y*t.w+V(x);have=(gate[pos>>5]>>(pos&31))&1;}
   unsigned want=__ballot_sync(__activemask(),have);
   if(have){V sg=V(x)>>shift,key=y*nseg+sg;unsigned peers=__match_any_sync(want,key);int lead=__ffs(peers)-1;V k=0;if(lane==V(lead))k=atomicAdd(bcount+key,V(__popc(peers)));
    k=__shfl_sync(peers,k,lead)+V(__popc(peers&((1u<<lane)-1)));bucket_store(key,k,1,V(x)-(sg<<shift),0,e.weight,buckets,cap,spill,scap,state,e.p,hp,hs);}
   x+=a;if(x>=m)x-=m;}
  return;}
 for(V y=y0;y<y1;y++){Row r=row(e,t,y);if(!r.count)continue;if(gate){for(V k=0;k<r.count;k++)put(y,r.first+k*r.step);continue;}
  for(V sg=r.first>>shift,last=(r.first+(r.count-1)*r.step)>>shift;sg<=last;sg++){U x0=U(sg)<<shift,x1=x0+(U(1)<<shift);Row q=row_segment(r,V(x0),V(x1<t.w?x1:t.w));if(!q.count)continue;
   V key=y*nseg+sg;bucket_store(key,atomicAdd(bcount+key,q.count),q.count,q.first,q.step,e.weight,buckets,cap,spill,scap,state,e.p,hp,hs);}}
}
// Small moduli have thousands of hits per row. Share each congruence across a
// warp so the p=2 thread does not serialize an entire half-row of atomic adds.
extern "C" __global__ void walk_small(const DeviceEntry* es,V ne,Tile t,U base,U count,V* score){
 U thread=U(blockIdx.x)*blockDim.x+threadIdx.x,warp=thread/32;if(warp>=count)return;
 V lane=threadIdx.x%32;U id=base+warp;Entry e=es[id%ne].get(t);V y=V(id/ne);Row r{};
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
// Host WideSpec ABI mirror: {limbs (side 1), degree, limbs0 (side 0, 0 => limbs)}.
// Named DeviceWideSpec so tools/generate_device.py's legacy WideSpec declaration does not collide.
struct DeviceWideSpec { V limbs, degree, limbs0; };
static_assert(sizeof(DeviceWideSpec)==12,"DeviceWideSpec ABI");
__device__ inline V spec_limbs(DeviceWideSpec sp,int side){return side?sp.limbs:(sp.limbs0?sp.limbs0:sp.limbs);}
// Exact multi-limb survivor test of point i (the reference semantics); survivors set
// bit i of the zeroed candidate bitmap.
__device__ inline void exact_mark(V i,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* s0,const V* s1,V bias0,V bias1,Options o,U margin0,U margin1,V* bits,V* error){Candidate c=point(t,i);if(c.b==0)return;V R0=spec_limbs(sp,0),R1=spec_limbs(sp,1);V n[WMAX],neg[WMAX],tmp[WMAX];
 if(!wnorm(n,neg,tmp,co,signs,1,R0,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n,R0)||(!o.all&&s0[i]+bias0+margin0<44*wfloorbits(n,R0)))return;
 if(!wnorm(n,neg,tmp,co+U(2)*R0,signs+2,sp.degree,R1,c.a,c.b)){atomicExch(error,1);return;}
 if(wzero(n,R1)||(!o.all&&s1[i]+bias1+margin1<44*wfloorbits(n,R1)))return;
 if(gcd(mag(c.a),mag(c.b))==1)atomicOr(bits+(i>>5),1u<<(i&31));}
// margin = k*weight(lp)+slack+128, computed once on the host.
// Float version of surely_above for the prefilter (consumer GPUs run FP64 at 1/64
// rate).  a and b arrive scaled by 2^-shift (exact) so that the terms stay far below
// FLT_MAX; the norm is then F(a,b) = F(a',b')*2^(degree*shift).  Horner in float has
// relative error about (3d+5)*2^-24 of the sum of |terms| (conversions included), plus
// an absolute underflow error below 2^-140; the bound 2^-14*sum + 2^-120 is far above
// both for degree <= 64.  inf/NaN never reject, so every rejection here is also a
// rejection of the exact test.
__device__ inline bool surely_above_f(const float* fc,V degree,float a,float b,int shift,U allowance){
 if(degree>64)return false;float sum=fc[degree],abs_sum=fabsf(sum),bp=1;
 for(V k=degree;k--;){bp*=b;float term=fc[k]*bp;sum=sum*a+term;abs_sum=abs_sum*fabsf(a)+fabsf(term);}
 float low=fabsf(sum)-abs_sum*0x1p-14f-0x1p-120f;if(!(low>=0x1p-100f)||isinf(low))return false;int e=((__float_as_int(low)>>23)&255)-127+int(degree)*shift;return e>=2&&U(allowance)<44*U(e-1);}
// int64 -> float through 32-bit halves (2 roundings, inside the error bound above).
// Magnitude split avoids the cancellation of a signed high half (x=-5 -> -2^32+(2^32-5)).
__device__ inline float i64f(I x){U m=mag(x);float f=__uint2float_rn(unsigned(m>>32))*4294967296.0f+__uint2float_rn(unsigned(m));return x<0?-f:f;}
// Classify the *exact* integer log threshold from the existing conservative
// Horner interval. Only a range wholly within one power-of-two bin can decide;
// cancellation, subnormals, infinities and bin boundaries use integer limbs.
__device__ inline int norm_decision_f(const float* fc,V d,float a,float b,int shift,int coeff_shift,U allowance){
 if(d>64)return 0;float v=fc[d],av=fabsf(v),bp=1,bp_error=0,underflow=0;
 // Gradual-underflow error, including a tiny b^k subsequently multiplied by
 // a large coefficient. The relative bound alone cannot cover that case.
 for(V k=d;k--;){bp*=b;bp_error=bp_error*fabsf(b)+0x1p-148f;float term=fc[k]*bp;v=v*a+term;av=av*fabsf(a)+fabsf(term);underflow=underflow*fabsf(a)+fabsf(fc[k])*bp_error+0x1p-146f;}
 float err=av*0x1p-14f+4*underflow+0x1p-120f,lo=fabsf(v)-err,hi=fabsf(v)+err;
 if(!(lo>=0x1p-100f)||isinf(hi))return 0;
 int el=((__float_as_int(lo)>>23)&255)-127,eh=((__float_as_int(hi)>>23)&255)-127;
 if(el!=eh||el+int(d)*shift+coeff_shift<0)return 0;
 return allowance>=44*U(el+int(d)*shift+coeff_shift)?1:-1;
}
__device__ inline int norm_decision_d(const double* dc,V d,double a,double b,U allowance){
 if(d>64)return 0;double v=dc[d],av=fabs(v),bp=1;
 for(V k=d;k--;){bp*=b;double term=dc[k]*bp;v=v*a+term;av=av*fabs(a)+fabs(term);}
 double err=av*0x1p-40,lo=fabs(v)-err,hi=fabs(v)+err;
 if(!(lo>=4.0)||isinf(hi))return 0;int el=ilogb(lo),eh=ilogb(hi);
 if(el!=eh)return 0;return allowance>=44*U(el)?1:-1;
}
// Scores stay in shared memory. A proven side-1 pass sets the gate directly;
// only uncertain norms leave for the limb kernel. Side 0 emits proven/uncertain
// positions; the high position bit records a proof, and the final kernel checks
// primitive coordinates. Tile positions are <2^30, so bit 31 is always free.
extern "C" __global__ void row_pre_mark(const DeviceEntry* es,const V* ranges,V nr,Tile t,V nseg,V shift,const V* buckets,const V* bcount,V bcap,const V* spill,V scap,const V* gate,V* state,const double* dc,const float* fc,V degree,V bias,U margin,int shift_f,int coeff_shift,V* positions,V* scores,V capacity,V* output_gate){
 if(*state)return;extern __shared__ V sh[];V key=blockIdx.x,y=key/nseg,x0=(key-y*nseg)<<shift;U span=U(1)<<shift;V sw=U(t.w-x0)<span?t.w-x0:V(span);
 if(gate){bool active=false;for(V x=threadIdx.x;x<sw;x+=blockDim.x){V i=y*t.w+x0+x;active|=(gate[i>>5]>>(i&31))&1;}if(!__syncthreads_or(active))return;}
 row_scores(es,ranges,nr,t,y,x0,sw,key,buckets,bcount,bcap,spill,scap,state,sh);
 for(V x=threadIdx.x;x<sw;x+=blockDim.x){V i=y*t.w+x0+x;if(gate&&!((gate[i>>5]>>(i&31))&1))continue;Candidate c=point(t,i);if(c.b==0)continue;
  if(!((mag(c.a)|mag(c.b))&1)||(c.a%3==0&&c.b%3==0))continue;
  U allowance=U(V(sh[x]+bias))+margin;
  float fa=ldexpf(i64f(c.a),-shift_f),fb=ldexpf(i64f(c.b),-shift_f);int decision=0;
  if((!c.a||fabsf(fa)>=0x1p-100f)&&fabsf(fb)>=0x1p-100f)decision=norm_decision_f(fc,degree,fa,fb,shift_f,coeff_shift,allowance);
  if(!decision&&mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53))decision=norm_decision_d(dc,degree,double(c.a),double(c.b),allowance);
  if(decision<0)continue;
  if(decision>0&&output_gate){atomicOr(output_gate+(i>>5),1u<<(i&31));continue;}
  V k=atomicAdd(state+2,1u);if(k<capacity){positions[k]=i|(decision>0?1u<<31:0);scores[k]=sh[x];}}
}
extern "C" __global__ void exact_side_list(V amount,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){
 V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=amount)return;V pos=positions[k],i=pos&0x7fffffffu;Candidate c=point(t,i);if(final&&gcd(mag(c.a),mag(c.b))!=1)return;
 if(pos>>31){atomicOr(bits+(i>>5),1u<<(i&31));return;}
 V L=spec_limbs(sp,final?0:1);
 V n[WMAX],neg[WMAX],tmp[WMAX];if(!wnorm(n,neg,tmp,co,signs,degree,L,c.a,c.b)){atomicExch(error,1);return;}
 if(!wzero(n,L)&&U(V(scores[k]+bias))+margin>=44*wfloorbits(n,L))atomicOr(bits+(i>>5),1u<<(i&31));
}
template<V CAP>
__device__ inline void exact_side_list_dev_impl(const V* state,const V* prev_state,V capacity,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){
 if((prev_state&&(prev_state[0]||prev_state[2]>capacity))||state[0]||state[2]>capacity)return;
 V amount=state[2],L=spec_limbs(sp,final?0:1);
 for(V k=blockIdx.x*blockDim.x+threadIdx.x;k<amount;k+=gridDim.x*blockDim.x){
  V pos=positions[k],i=pos&0x7fffffffu;Candidate c=point(t,i);if(final&&gcd(mag(c.a),mag(c.b))!=1)continue;
  if(pos>>31){atomicOr(bits+(i>>5),1u<<(i&31));continue;}
  V n[CAP],neg[CAP],tmp[CAP];if(!wnorm_cap<CAP>(n,neg,tmp,co,signs,degree,L,c.a,c.b)){atomicExch(error,1);continue;}
  if(!wzero_c<CAP>(n)&&U(V(scores[k]+bias))+margin>=44*wfloorbits_c<CAP>(n))atomicOr(bits+(i>>5),1u<<(i&31));
 }
}
extern "C" __global__ void exact_side_list_dev_4(const V* state,const V* prev_state,V capacity,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){exact_side_list_dev_impl<4>(state,prev_state,capacity,positions,scores,t,sp,co,signs,degree,bias,margin,final,bits,error);}
extern "C" __global__ void exact_side_list_dev_8(const V* state,const V* prev_state,V capacity,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){exact_side_list_dev_impl<8>(state,prev_state,capacity,positions,scores,t,sp,co,signs,degree,bias,margin,final,bits,error);}
extern "C" __global__ void exact_side_list_dev_16(const V* state,const V* prev_state,V capacity,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){exact_side_list_dev_impl<16>(state,prev_state,capacity,positions,scores,t,sp,co,signs,degree,bias,margin,final,bits,error);}
extern "C" __global__ void exact_side_list_dev(const V* state,const V* prev_state,V capacity,const V* positions,const V* scores,Tile t,DeviceWideSpec sp,const V* co,const V* signs,V degree,V bias,U margin,bool final,V* bits,V* error){
 if((prev_state&&(prev_state[0]||prev_state[2]>capacity))||state[0]||state[2]>capacity)return;
 V amount=state[2],L=spec_limbs(sp,final?0:1);
 for(V k=blockIdx.x*blockDim.x+threadIdx.x;k<amount;k+=gridDim.x*blockDim.x){
  V pos=positions[k],i=pos&0x7fffffffu;Candidate c=point(t,i);if(final&&gcd(mag(c.a),mag(c.b))!=1)continue;
  if(pos>>31){atomicOr(bits+(i>>5),1u<<(i&31));continue;}
  V n[WMAX],neg[WMAX],tmp[WMAX];if(!wnorm(n,neg,tmp,co,signs,degree,L,c.a,c.b)){atomicExch(error,1);continue;}
  if(!wzero(n,L)&&U(V(scores[k]+bias))+margin>=44*wfloorbits(n,L))atomicOr(bits+(i>>5),1u<<(i&31));
 }
}
extern "C" __global__ void wide_mark(Tile t,DeviceWideSpec sp,const V* co,const V* signs,const double* dco,const V* s0,const V* s1,V bias0,V bias1,Options o,U margin0,U margin1,V* bits,V* error){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;Candidate c=point(t,i);if(c.b==0)return;
 if(!o.all&&mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53)){double fa=double(c.a),fb=double(c.b);if(surely_above(dco,1,fa,fb,s0[i]+bias0+margin0)||surely_above(dco+2,sp.degree,fa,fb,s1[i]+bias1+margin1))return;}
 exact_mark(i,t,sp,co,signs,s0,s1,bias0,bias1,o,margin0,margin1,bits,error);}
// Two-kernel form of wide_mark: a light kernel (no limb arrays, full occupancy) runs
// the conservative double test on every point and appends the few points it cannot
// reject; the exact test then runs on that list only.  Same marks as wide_mark; on
// list overflow the host reruns wide_mark.
extern "C" __global__ void pre_mark(Tile t,V degree,const double* dco,const float* fco,const V* s0,const V* s1,V bias0,V bias1,U margin0,U margin1,V* list,V* count,V cap,int shift0,int shift1){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;Candidate c=point(t,i);if(c.b==0)return;
 {float fa=i64f(c.a),fb=i64f(c.b);if(surely_above_f(fco+2,degree,ldexpf(fa,-shift1),ldexpf(fb,-shift1),shift1,s1[i]+bias1+margin1))return;if(surely_above_f(fco,1,ldexpf(fa,-shift0),ldexpf(fb,-shift0),shift0,s0[i]+bias0+margin0))return;}
 if(mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53)){double fa=double(c.a),fb=double(c.b);if(surely_above(dco,1,fa,fb,s0[i]+bias0+margin0)||surely_above(dco+2,degree,fa,fb,s1[i]+bias1+margin1))return;}
 V k=atomicAdd(count,1u);if(k<cap)list[k]=i;}
extern "C" __global__ void wide_mark_list(const V* list,V m,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* s0,const V* s1,V bias0,V bias1,Options o,U margin0,U margin1,V* bits,V* error){V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=m)return;exact_mark(list[k],t,sp,co,signs,s0,s1,bias0,bias1,o,margin0,margin1,bits,error);}
// Two-stage single-score mark kernels (Issue #14 / MEM-02, verified in proofs/Mem02.lean):
// side=1 sets passing bits into `bits`; side=0 reuses the same score buffer and
// monotonically clears failing bits with atomicAnd, cutting unfused score VRAM by 48.4%.
__device__ inline void exact_mark_side(V i,int side,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* sc,V bias,Options o,U margin,V* bits,V* error){
 if(side==0&&!(bits[i>>5]&(1u<<(i&31))))return;
 Candidate c=point(t,i);
 if(c.b==0){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 if(side==0&&gcd(mag(c.a),mag(c.b))!=1){atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 V R0=spec_limbs(sp,0),L=spec_limbs(sp,side);V n[WMAX],neg[WMAX],tmp[WMAX];
 const V* cptr=side?co+U(2)*R0:co;
 const V* sptr=side?signs+2:signs;
 V deg=side?sp.degree:1;
 if(!wnorm(n,neg,tmp,cptr,sptr,deg,L,c.a,c.b)){atomicExch(error,1);if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 bool ok=!wzero(n,L)&&(o.all||U(sc[i])+bias+margin>=44*wfloorbits(n,L));
 if(side==1){if(ok)atomicOr(bits+(i>>5),1u<<(i&31));}
 else if(!ok){atomicAnd(bits+(i>>5),~(1u<<(i&31)));}
}
extern "C" __global__ void pre_mark_side(Tile t,int side,V degree,const double* dco,const float* fco,const V* sc,V bias,U margin,V* bits,V* list,V* count,V cap,int shift){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;
 if(side==0&&!(bits[i>>5]&(1u<<(i&31))))return;
 Candidate c=point(t,i);
 if(c.b==0){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 U allow=U(sc[i])+bias+margin;
 const float* fc=side?fco+2:fco;
 const double* dc=side?dco+2:dco;
 V deg=side?degree:1;
 {float fa=i64f(c.a),fb=i64f(c.b);if(surely_above_f(fc,deg,ldexpf(fa,-shift),ldexpf(fb,-shift),shift,allow)){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}}
 if(mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53)){if(surely_above(dc,deg,double(c.a),double(c.b),allow)){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}}
 V k=atomicAdd(count,1u);if(k<cap)list[k]=i;
}
extern "C" __global__ void wide_mark_side(Tile t,int side,DeviceWideSpec sp,const V* co,const V* signs,const double* dco,const V* sc,V bias,Options o,U margin,V* bits,V* error){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=t.w*t.h)return;
 if(side==0&&!(bits[i>>5]&(1u<<(i&31))))return;
 Candidate c=point(t,i);
 if(c.b==0){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 if(!o.all&&mag(c.a)<(U(1)<<53)&&mag(c.b)<(U(1)<<53)){
  const double* dc=side?dco+2:dco;V deg=side?sp.degree:1;
  if(surely_above(dc,deg,double(c.a),double(c.b),U(sc[i])+bias+margin)){if(side==0)atomicAnd(bits+(i>>5),~(1u<<(i&31)));return;}
 }
 exact_mark_side(i,side,t,sp,co,signs,sc,bias,o,margin,bits,error);
}
extern "C" __global__ void wide_mark_side_list(const V* list,V m,int side,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* sc,V bias,Options o,U margin,V* bits,V* error){
 V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=m)return;
 exact_mark_side(list[k],side,t,sp,co,signs,sc,bias,o,margin,bits,error);
}
// Candidate bitmap -> exclusive per-word prefix (scan of bit_counts) -> positions in
// row-major order.  Only n/32 words are scanned instead of one 32-bit flag per point.
extern "C" __global__ void bit_counts(V nw,const V* bits,V* counts){V k=blockIdx.x*blockDim.x+threadIdx.x;if(k<nw)counts[k]=__popc(bits[k]);else if(k==nw)counts[k]=0;}
extern "C" __global__ void bitmap_compare(V nw,const V* a,const V* b,V* first){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nw&&a[i]!=b[i])atomicMin(first,i);}
extern "C" __global__ void bits_list(V nw,const V* bits,const V* rank,V* pos){V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=nw)return;V b=bits[k],o=rank[k];while(b){pos[o++]=k*32+V(__ffs(b)-1);b&=b-1;}}
// Exercise production bit_rank and point reconstruction independently of sieving.
extern "C" __global__ void bitmap_rank_probe(V nc,Tile t,const V* positions,const V* bits,const V* rank,V* ranks,V* present,Candidate* coords){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;bool found;ranks[i]=bit_rank(bits,rank,positions[i],found);present[i]=found;coords[i]=point(t,positions[i]);}
template<V CAP0,V CAP1>
__device__ inline void wide_pack_impl(V nc,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* pos,Candidate* cs,V* residuals,V* error){
 V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=nc)return;
 V R0=spec_limbs(sp,0),R1=spec_limbs(sp,1);
 Candidate c=point(t,pos[k]);cs[k]=c;
 V* r=residuals+U(k)*(R0+R1);
 {
  V n[CAP0],neg[CAP0],tmp[CAP0];
  if(!wnorm_cap<CAP0>(n,neg,tmp,co,signs,1,R0,c.a,c.b)){atomicExch(error,1);return;}
  wstore_c<CAP0>(r,n,R0);
 }
 {
  V n[CAP1],neg[CAP1],tmp[CAP1];
  if(!wnorm_cap<CAP1>(n,neg,tmp,co+U(2)*R0,signs+2,sp.degree,R1,c.a,c.b)){atomicExch(error,1);return;}
  wstore_c<CAP1>(r+R0,n,R1);
 }
}
extern "C" __global__ void wide_pack_4_8(V nc,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* pos,Candidate* cs,V* residuals,V* error){wide_pack_impl<4,8>(nc,t,sp,co,signs,pos,cs,residuals,error);}
extern "C" __global__ void wide_pack_4_16(V nc,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* pos,Candidate* cs,V* residuals,V* error){wide_pack_impl<4,16>(nc,t,sp,co,signs,pos,cs,residuals,error);}
extern "C" __global__ void wide_pack_8_16(V nc,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* pos,Candidate* cs,V* residuals,V* error){wide_pack_impl<8,16>(nc,t,sp,co,signs,pos,cs,residuals,error);}
extern "C" __global__ void wide_pack(V nc,Tile t,DeviceWideSpec sp,const V* co,const V* signs,const V* pos,Candidate* cs,V* residuals,V* error){V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=nc)return;V R0=spec_limbs(sp,0),R1=spec_limbs(sp,1);Candidate c=point(t,pos[k]);cs[k]=c;V* r=residuals+U(k)*(R0+R1);V n[WMAX],neg[WMAX],tmp[WMAX];
 if(!wnorm(n,neg,tmp,co,signs,1,R0,c.a,c.b)){atomicExch(error,1);return;}
 wcopy(r,n,R0);
 if(!wnorm(n,neg,tmp,co+U(2)*R0,signs+2,sp.degree,R1,c.a,c.b)){atomicExch(error,1);return;}
 wcopy(r+R0,n,R1);}
// Barrett reduction by a 32-bit p with m=floor((2^64-1)/p): the estimate q is at most
// two below floor(x/p), so two conditional subtractions give the exact quotient and
// remainder for every x < 2^64 (no 64-bit hardware division on the GPU).
__device__ inline U bdivmod(U x,V p,U m,U& r){U q=__umul64hi(x,m);r=x-q*p;if(r>=p){r-=p;q++;}if(r>=p){r-=p;q++;}return q;}
__device__ inline V brem(const V* a,V p,U m,V len){U r=0;for(V i=len;i--;)bdivmod((r<<32)|a[i],p,m,r);return V(r);}
__device__ inline void bdiv(V* a,V p,U m,V len){U r=0;for(V i=len;i--;)a[i]=V(bdivmod((r<<32)|a[i],p,m,r));}
__device__ inline V wlen(const V* a,V L){while(L&&!a[L-1])--L;return L;}
// Resieve of the dense factor-base primes (mod < tile width) by trial division of the
// few survivors: walking every hit of a small prime costs ~w*h/p per entry, while
// survivors are ~1e-4 of the points.  One warp per candidate, primes split across
// lanes; recip[k]=floor((2^64-1)/primes[k]).  Records each dividing prime once (the
// host divides out the full power).  mode 1: count; mode 2: emit CSR; mode 3: slots.
extern "C" __global__ void trial_hits(V nc,V R0,V R1,const V* norms,int side,const V* primes,const U* recip,V np,HitOut h){
 U i=(U(blockIdx.x)*blockDim.x+threadIdx.x)>>5;V lane=threadIdx.x&31;if(i>=nc)return; // warp-uniform
 V L=side?R1:R0;const V* n=norms+U(i)*(R0+R1)+(side?R0:0);V len=wlen(n,L);U local=0;
 for(V k=lane;k<np;k+=32){V p=primes[k];if(brem(n,p,recip[k],len))continue;if(h.mode==1)local++;else hit_emit(h,V(i),p);}
 if(h.mode==1){for(V s=16;s;s>>=1)local+=__shfl_down_sync(0xffffffffu,local,s);if(lane==0&&local)hit_slot(h,V(i),V(local));}}
// Dense primes by coordinate congruence instead of norm division: a coprime (a,b) is
// divisible by p on this side iff a == r*b (mod p) for an affine root r, or b == r*a for a
// projective one, and at most one root of p can match. roots: (p, r, projective) of the
// dense roots with mod == p; recip[k]=floor((2^64-1)/p). Prime powers are found by the
// strip (it removes every power of each hit prime).
extern "C" __global__ void dense_hits(V nc,const Candidate* cs,const V* roots,const U* recip,V nr,HitOut h){
 U i=(U(blockIdx.x)*blockDim.x+threadIdx.x)>>5;V lane=threadIdx.x&31;if(i>=nc)return;Candidate c=cs[i];U am=mag(c.a),bm=mag(c.b),local=0;
 for(V k=lane;k<nr;k+=32){V p=roots[3*k];U m=recip[k],x,y,t;bdivmod(am,p,m,x);bdivmod(bm,p,m,y);if(c.a<0&&x)x=p-x;if(c.b<0&&y)y=p-y;bool pr=roots[3*k+2];bdivmod(U(roots[3*k+1])*(pr?x:y),p,m,t);if(t!=(pr?y:x))continue;if(h.mode==1)local++;else hit_emit(h,V(i),p);}
 if(h.mode==1){for(V s=16;s;s>>=1)local+=__shfl_down_sync(0xffffffffu,local,s);if(lane==0&&local)hit_slot(h,V(i),V(local));}}
// Dense primes by the lattice-row congruence of the sieve itself: a dense root with
// divisor 1 hits row y at x == A*y+B (mod m), m = p < w, so (x,y) of a candidate is tested
// with 32-bit arithmetic (A*y+B < w*h < 2^32; M = floor(2^32/m), one correction).
// roots: (m, A, B, M) per root with mod == p (dense_prep, from the tile's entries, one
// thread per prime). If the congruence cannot take a root of p (divisor > 1), p is
// trial-divided once instead (M = 0 on its first root, M = 1 skips the others). At most
// one root of p hits a coprime point, so each prime is emitted at most once.
extern "C" __global__ void dense_prep(const DeviceEntry* es,const V* idx,const V* groups,V ng,Tile t,V* roots){V g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=ng)return;bool all=true;
 for(V k=groups[g];k<groups[g+1];k++){Entry e=es[idx[k]].get(t);V* q=roots+4*U(k);q[0]=e.p;if(e.divisor!=1||e.step!=e.mod){all=false;continue;}q[1]=V(mul(e.slope,e.rowcoef,e.mod));q[2]=row(e,t,0).first;q[3]=V((U(1)<<32)/e.mod);}
 if(!all)for(V k=groups[g];k<groups[g+1];k++){V* q=roots+4*U(k);q[1]=q[2]=0;q[3]=k==groups[g]?0:1;}}
extern "C" __global__ void dense_rows(V nc,const Candidate* cs,V w,const V* roots,V nr,V R0,V R1,const V* norms,int side,HitOut h){
 U i=(U(blockIdx.x)*blockDim.x+threadIdx.x)>>5;V lane=threadIdx.x&31;if(i>=nc)return;V pos=cs[i].pos,y=pos/w,x=pos-y*w;U local=0;V L=side?R1:R0;const V* n=norms+U(i)*(R0+R1)+(side?R0:0);V len=wlen(n,L);
 auto red=[](V v,V m,V M){V r=v-__umulhi(v,M)*m;return r>=m?r-m:r;};
 for(V k=lane;k<nr;k+=32){const V* q=roots+4*k;V m=q[0],M=q[3];if(M==1||(M?red(q[1]*y+q[2],m,M)!=red(x,m,M):brem(n,m,~U(0)/m,len)!=0))continue;if(h.mode==1)local++;else hit_emit(h,V(i),m);}
 if(h.mode==1){for(V s=16;s;s>>=1)local+=__shfl_down_sync(0xffffffffu,local,s);if(lane==0&&local)hit_slot(h,V(i),V(local));}}
// The CSR is built in the slot buffer: candidate j's inline hits move from j*stride to
// off[j]. csr_fits flags state[2] unless off[j] <= j*stride for every j <= nc; then a
// write never reaches the slots of a later candidate. Each block stages its tile of
// candidates in shared memory, takes a ticket (tiles in ticket order) and passes a
// staged-counter on in ticket order before writing, so every earlier tile has been
// staged and no unread slot is overwritten. A block waits only for blocks that already
// hold earlier tickets (they are running), so the wait always ends.
extern "C" __global__ void csr_fits(V nc,V stride,const void* off,int wide,V* state){V j=blockIdx.x*blockDim.x+threadIdx.x;if(j<=nc&&off_at(off,wide,j)>U(j)*stride)atomicExch(state+2,1u);}
extern "C" __global__ void slots_inplace(V nc,V stride,const void* off,int wide,V* buf,V* sync){extern __shared__ V sh[];__shared__ V ticket;V T=blockDim.x,lane=threadIdx.x;
 if(!lane)ticket=atomicAdd(sync,1u);__syncthreads();V base=ticket*T;if(base>=nc)return;V n=nc-base<T?nc-base:T;U src=U(base)*stride;
 for(V k=lane;k<n*stride;k+=T)sh[k]=buf[src+k];__syncthreads();
 if(!lane){while(*(volatile V*)(sync+1)!=ticket){}__threadfence();atomicExch(sync+1,ticket+1);}__syncthreads();
 if(lane<n){U o=off_at(off,wide,base+lane),c=off_at(off,wide,base+lane+1)-o;if(c>stride)c=stride;for(U k=0;k<c;k++)buf[o+k]=sh[lane*stride+k];}}
extern "C" __global__ void slots_inplace_guarded(V nc,V stride,const void* off,int wide,V* buf,V* sync,const V* state,V qcap){
 if(state[1]||state[0]>qcap||state[2]||off_at(off,wide,nc)==0)return;
 extern __shared__ V sh[];__shared__ V ticket;V T=blockDim.x,lane=threadIdx.x;
 if(!lane)ticket=atomicAdd(sync,1u);__syncthreads();V base=ticket*T;if(base>=nc)return;V n=nc-base<T?nc-base:T;U src=U(base)*stride;
 for(V k=lane;k<n*stride;k+=T)sh[k]=buf[src+k];__syncthreads();
 if(!lane){while(*(volatile V*)(sync+1)!=ticket){}__threadfence();atomicExch(sync+1,ticket+1);}__syncthreads();
 if(lane<n){U o=off_at(off,wide,base+lane),c=off_at(off,wide,base+lane+1)-o;if(c>stride)c=stride;for(U k=0;k<c;k++)buf[o+k]=sh[lane*stride+k];}
}
// Queued pairs fill the rest of their candidate's range (fill is zeroed).
extern "C" __global__ void queue_csr(V nq,V stride,const V* queue,V* fill,const void* off,int wide,V* primes){V s=blockIdx.x*blockDim.x+threadIdx.x;if(s>=nq)return;V j=queue[2*U(s)];V z=atomicAdd(fill+j,1u);primes[off_at(off,wide,j)+stride+z]=queue[2*U(s)+1];}
extern "C" __global__ void queue_csr_guarded(V stride,const V* queue,V* fill,const void* off,int wide,V* primes,const V* state,V qcap){
 if(state[1]||state[0]>qcap||state[2])return;
 V nq=state[0];
 for(V s=blockIdx.x*blockDim.x+threadIdx.x;s<nq;s+=gridDim.x*blockDim.x){V j=queue[2*U(s)];V z=atomicAdd(fill+j,1u);primes[off_at(off,wide,j)+stride+z]=queue[2*U(s)+1];}
}
// Profile only: lattice points a walk of es[0,ne) enumerates (its hits in the tile).
extern "C" __global__ void entry_hits(const DeviceEntry* es,V ne,Tile t,U* total){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ne)return;Entry e=es[i].get(t);U n=0;
 if(e.divisor==1&&e.step==e.mod&&e.mod>=t.w)n=sparse_prefix(sparse_rows(e,t),t.h);else for(V y=0;y<t.h;y++)n+=row(e,t,y).count;atomicAdd((unsigned long long*)total,(unsigned long long)n);}
// Side-0 resieve from its gated fused buckets: bucket_walk stored the prime of every
// sparse side-0 hit at a side-1 survivor (a superset of the candidates) beside its
// record, so no side-0 root is walked again. One warp per (row, segment) key, then
// a grid-stride pass over the spilled records.
extern "C" __global__ void bucket_hits(V keys,V nseg,V shift,Tile t,const V* buckets,const V* bcount,const V* hp,V cap,const V* spill,const V* hs,const V* bstate,V scap,HitOut h){
 U id=U(blockIdx.x)*blockDim.x+threadIdx.x;V key=V(id>>5),lane=V(id&31);
 if(key<keys){V c=bcount[key],n=c<cap?c:cap,y=key/nseg,x0=(key-y*nseg)<<shift;const V* b=buckets+U(key)*cap;const V* q=hp+U(key)*cap;for(V k=lane;k<n;k+=32)hit_at(h,y*t.w+x0+(b[k]>>11),q[k]);}
 V m=bstate[1]<scap?bstate[1]:scap;for(U k=id;k<m;k+=U(gridDim.x)*blockDim.x){V sk=spill[2*k],y=sk/nseg,x0=(sk-y*nseg)<<shift;hit_at(h,y*t.w+x0+(spill[2*k+1]>>11),hs[k]);}}
extern "C" __global__ void wide_strip_csr(V R0,V R1,V nc,V* residuals,int side,const void* off,int wide,const V* primes){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;V L=side?R1:R0;V* n=residuals+U(i)*(R0+R1)+(side?R0:0);
 for(U j=off_at(off,wide,i),e=off_at(off,wide,i+1);j<e;j++){V p=primes[j];U m=~U(0)/p;V len=wlen(n,L);while(!brem(n,p,m,len)){bdiv(n,p,m,len);len=wlen(n,len);}}}
extern "C" __global__ void wide_strip_csr_guarded(V R0,V R1,V nc,V* residuals,int side,const void* off,int wide,const V* primes,const V* state,V qcap){
 if(state[1]||state[0]>qcap||state[2]||off_at(off,wide,nc)==0)return;
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;V L=side?R1:R0;V* n=residuals+U(i)*(R0+R1)+(side?R0:0);
 for(U j=off_at(off,wide,i),e=off_at(off,wide,i+1);j<e;j++){V p=primes[j];U m=~U(0)/p;V len=wlen(n,L);while(!brem(n,p,m,len)){bdiv(n,p,m,len);len=wlen(n,len);}}
}
extern "C" __global__ void wide_filter(V nc,V R0,V R1,const V* res,const V* bound,V* mark){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc){const V* r=res+U(i)*(R0+R1);mark[i]=wcmp(r,bound,R0)<=0&&wcmp(r+R0,bound+R0,R1)<=0;}}
extern "C" __global__ void wide_strip_special(V nc,V R0,V R1,V* res,U q){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;V* n=res+U(i)*(R0+R1)+R0;if(wzero(n,R1))return;while(!wrem64(n,q,R1))wdiv64(n,q,R1);}
extern "C" __global__ void wide_strip_special_guarded(V nc,V R0,V R1,V* res,U q,const V* st0,V qcap0,const V* st1,V qcap1){
 if(st0[1]||st0[0]>qcap0||st0[2]||st1[1]||st1[0]>qcap1||st1[2])return;
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc)return;V* n=res+U(i)*(R0+R1)+R0;if(wzero(n,R1))return;while(!wrem64(n,q,R1))wdiv64(n,q,R1);
}
extern "C" __global__ void wide_output(V nc,V R0,V R1,V L0,V L1,V no,int soa,const V* mark,const V* off,const Candidate* cs,const V* res,V* out_pos,V* outres,V* error){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||!mark[i])return;
 V k=off[i];out_pos[k]=cs[i].pos;
 const V* src0=res+U(i)*(R0+R1);const V* src1=src0+R0;
 if(soa){
  for(V j=0;j<L0;j++)outres[U(j)*no+k]=src0[j];
  for(V j=L0;j<R0;j++)if(src0[j])atomicExch(error,1u);
  for(V j=0;j<L1;j++)outres[U(L0+j)*no+k]=src1[j];
  for(V j=L1;j<R1;j++)if(src1[j])atomicExch(error,1u);
 }else{
  V* dst0=outres+U(k)*(L0+L1);V* dst1=dst0+L0;
  for(V j=0;j<L0;j++)dst0[j]=src0[j];
  for(V j=L0;j<R0;j++)if(src0[j])atomicExch(error,1u);
  for(V j=0;j<L1;j++)dst1[j]=src1[j];
  for(V j=L1;j<R1;j++)if(src1[j])atomicExch(error,1u);
 }
}

// Keep only the resieve certificates of surviving candidates (mark; null keeps all) at
// index to[i] (null: i); CSR order within a row is immaterial (atomic emit order). The
// host validates the exact norm product. Offsets of old/sizes/dst: 64-bit iff *wide.
extern "C" __global__ void hit_sizes(V nc,const V* mark,const V* to,const void* old,int wide,void* sizes,int swide){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||(mark&&!mark[i]))return;V k=to?to[i]:i;U n=off_at(old,wide,i+1)-off_at(old,wide,i);if(swide)((U*)sizes)[k]=n;else ((V*)sizes)[k]=V(n);}
extern "C" __global__ void hit_compact(V nc,const V* mark,const V* to,const void* old,int wide,const V* primes,const void* dst,int dwide,V* output){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||(mark&&!mark[i]))return;U start=off_at(dst,dwide,to?to[i]:i),a=off_at(old,wide,i),b=off_at(old,wide,i+1);for(U j=a;j<b;j++)output[start+j-a]=primes[j];}
// Staged cofactorization.  Only ~1% of the filtered candidates are relations, and a
// candidate needs both sides, so the expensive splitting runs side by side on a
// compacted list: the cheap classification (bound, primality) of both sides first,
// then the split of one side, then the split of the other side only for candidates
// whose first side survived.  Compaction keeps every warp on uniform rho/ECM work.
// Status: count of factors, UINT32_MAX (host decides), UINT32_MAX-1 (rejected; set
// also for a side skipped because the other side was rejected), COF_PENDING (internal).
#define COF_PENDING (UINT32_MAX-2)
#define COF_WIDE_PENDING (UINT32_MAX-3)
#define COF_ARITH_ERROR (UINT32_MAX-5)
__device__ inline bool cof_load(const V* residuals,V no,V L0,V L1,V i,U& n,int soa){
 V k=i>>1,s=i&1,len=s?L1:L0;
 if(soa){
  V base=s?L0:0;
  for(V j=2;j<len;j++)if(residuals[U(base+j)*no+k])return false;
  n=residuals[U(base)*no+k];
  if(len>1)n|=U(residuals[U(base+1)*no+k])<<32;
  return true;
 }
 const V* r=residuals+U(k)*(L0+L1)+(s?L0:0);
 for(V j=2;j<len;j++)if(r[j])return false;
 n=r[0];if(len>1)n|=U(r[1])<<32;return true;
}
__device__ inline void cof_store(Side& s,V i,V stride,V* status,void* factors,int fac32){if(s.status==2){status[i]=UINT32_MAX-1;return;}if(s.status!=1||s.size>stride){status[i]=UINT32_MAX;return;}if(fac32){for(V j=0;j<s.size;j++)if(s.factors[j]>UINT32_MAX){status[i]=COF_ARITH_ERROR;return;}for(V j=0;j<s.size;j++)((V*)factors)[U(i)*stride+j]=V(s.factors[j]);}else{for(V j=0;j<s.size;j++)((U*)factors)[U(i)*stride+j]=s.factors[j];}status[i]=s.size;}
// Watchdog profile: unresolved work reaches the existing CPU verifier, with
// unchanged cofactor search options; a GPU work cap must never mean rejection.
extern "C" __global__ void cof_pending_cpu(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&(status[i]==COF_PENDING||status[i]==COF_WIDE_PENDING))status[i]=UINT32_MAX;}
// Register-only fast classifier matching classify()+cof_store() bit-for-bit without
// allocating a 544-byte Side struct in local memory (Issue #8 / PERF-08).
extern "C" __global__ void cof_quick(V nc,V L0,V L1,const V* residuals,Options o,V stride,V* status,void* factors,int fac32,int soa){
 V tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=2*nc)return;
 V i=soa?(tid>=nc?(tid-nc)*2+1:tid*2):tid;
 U n;if(!cof_load(residuals,nc,L0,L1,i,n,soa)){status[i]=COF_WIDE_PENDING;return;}
 if(n==1){status[i]=0;return;}
 o=side_options(o,i&1);
 U bound=1;
 if(o.lp==0){bound=o.k?0:1;}
 else{for(V j=0;j<o.k;j++){if(bound>UINT64_MAX/o.lp){bound=UINT64_MAX;break;}bound*=o.lp;}}
 if(o.mfb0&&o.mfb0<64){U cap=(U(1)<<o.mfb0)-1;if(cap<bound)bound=cap;}
 if(n>bound){status[i]=UINT32_MAX-1;return;}
 if(prime(n)){
  if(n>o.lp||o.k==0){status[i]=UINT32_MAX-1;return;}
  if(stride<1){status[i]=UINT32_MAX;return;}
  if(fac32){
   if(n>UINT32_MAX){status[i]=COF_ARITH_ERROR;return;}
   ((V*)factors)[U(i)*stride]=V(n);
  }else{
   ((U*)factors)[U(i)*stride]=n;
  }
  status[i]=1;
  return;
 }
 status[i]=COF_PENDING;
}
// Collect every pending side whose other side was not rejected by cof_quick.
// List order is atomic order; each job's result depends only on its own seed.
extern "C" __global__ void cof_select(V jobs,const V* status,V* list,V* count){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=jobs)return;if(status[i]==COF_PENDING&&status[i^1]!=UINT32_MAX-1)list[atomicAdd(count,1u)]=i;}
// Two-phase 64-bit selection (Issue #6 / PERF-06): select only one side at a time
// so that a definitive reject on side 0 skips side 1 before launching cof_coop.
extern "C" __global__ void cof_select_side(V n,V side,const V* status,V* list,V* count){V k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;V i=2*k+side;if(status[i]==COF_PENDING&&status[i^1]!=UINT32_MAX-1)list[atomicAdd(count,1u)]=i;}
// One thread block per cofactor. A few hundred cofactors per tile cannot fill the
// GPU, so a single Brent walk is pure latency; instead every thread walks its own
// map x^2+c in lockstep (same doubling schedule, block vote after each gcd batch)
// and the lowest thread with a proper factor wins.  The first four threads use the
// seeds of the sequential retries.  The final prime factorization is unique, so the
// relation set does not depend on which walk succeeds first.
__device__ U coop_brent(U n,U seed,U budget,V* pick,U* value){
 V lane=threadIdx.x;if(!(n&1))return 2;if(!budget||n<4)return 0;Mont64 m(n);U sd=seed+2*U(lane),c=m.enc(sd%(n-1)+1),y=m.enc(sd%(n-3)+2),x=y,ys=y,q=m.one,g=1,r=1,used=0;bool dead=false;
 while(true){x=y;for(U i=0;i<r;i++)y=add(m.prod(y,y),c,n);used+=r;bool any=false;
  for(U k=0;k<r;){ys=y;U lim=r-k<64?r-k:64;for(U i=0;i<lim;i++){y=add(m.prod(y,y),c,n);q=m.prod(q,x>y?x-y:y-x);}g=dead?1:gcd(q,n);k+=lim;if(__syncthreads_or(g!=1)){any=true;break;}}
  used+=r;r*=2;
  if(any){U d=0;if(g==n){for(V i=0;i<=64;i++){ys=add(m.prod(ys,ys),c,n);g=gcd(x>ys?x-ys:ys-x,n);if(g!=1)break;}}if(g>1&&g<n)d=g;else if(g!=1)dead=true;
   if(lane==0)*pick=UINT32_MAX;__syncthreads();if(d)atomicMin(pick,lane);__syncthreads();V w=*pick;if(w!=UINT32_MAX){if(lane==w)*value=d;__syncthreads();U f=*value;__syncthreads();return f;}}
  if(__syncthreads_and(dead)||used>budget)return 0;}}
// Parallel ECM fallback: threads cover curves [0, o.curves) in block-sized waves,
// independent of blockDim.x, with block-wide early exit on the first wave that finds
// a factor (lowest curve index wins). Every thread must call; result is block-uniform.
__device__ U coop_ecm(U n,U seed,Options o,const U* powers,V npowers,const U* primes2,V nprimes2,V* pick,U* value){
 if(!o.curves)return 0;
 V lane=threadIdx.x,width=blockDim.x,waves=(o.curves-1)/width+1;
 for(V wave=0;wave<waves;++wave){
  U ju=U(wave)*width+lane;V j=V(ju);U d=0;
  if(ju<o.curves){
   d=ecm_sched(n,6+seed%100000+17*ju,powers,npowers,primes2,nprimes2);
   if(d<=1||d>=n||n%d)d=0;
  }
  if(__syncthreads_or(d!=0)){
   if(lane==0)*pick=UINT32_MAX;
   __syncthreads();
   if(d)atomicMin(pick,j);
   __syncthreads();
   V w=*pick;
   if(w!=UINT32_MAX&&ju==U(w))*value=d;
   __syncthreads();
   U f=*value;
   __syncthreads();
   return f;
  }
 }
 return 0;
}
// Same factor tree as split_stage, driven block-uniformly from shared memory.
extern "C" __global__ void cof_coop(const V* list,const V* count,V no,V L0,V L1,const V* residuals,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2){
 if(blockIdx.x>=*count)return;V lane=threadIdx.x,i=list[blockIdx.x];U n;cof_load(residuals,no,L0,L1,i,n,soa);o=side_options(o,i%2);Side s{};s.rem=n;U seed=U(pos[i/2])+31*(i%2)+1;
 // cof_select supplies only composites already classified as pending. Subsequent
 // factor-tree primality tests run once per block, not once per Brent walker.
 __shared__ U st[MAXF],ou[MAXF],value;__shared__ V pick;__shared__ int top,cnt,state,kind;
 if(lane==0){st[0]=n;top=1;cnt=0;state=0;}
 while(true){__syncthreads();if(state!=0||top==0)break;U x=st[top-1];if(lane==0)kind=x==1?1:(x!=n&&prime(x)?2:0);__syncthreads();
  if(kind==1){if(lane==0)top--;continue;}
  if(kind==2){if(lane==0){top--;if(x>o.lp||int(s.size-s.small)+cnt>=int(o.k))state=2;else ou[cnt++]=x;}continue;}
  U d=coop_brent(x,seed,o.rho,&pick,&value);if(!d)d=coop_ecm(x,seed,o,powers,npowers,primes2,nprimes2,&pick,&value);
  if(lane==0){if(d<=1||d>=x||x%d||top+1>MAXF)state=3;else{top--;st[top++]=d;st[top++]=x/d;}}}
 if(lane)return;if(state==0){bool ok=true;for(int j=0;j<cnt&&ok;j++)ok=append(s,ou[j],o);if(ok)s.status=1;}else if(state>0)s.status=V(state);cof_store(s,i,stride,status,factors,fac32);}
// Clear only definitive cofactor rejects, preserving CPU fallbacks (UINT32_MAX) and
// arithmetic errors (COF_ARITH_ERROR) even when the partner side was rejected.
// Optional stats[5]: (gpu_sides, gpu_rejects, ok0, ok1, ok_both) across all no candidates.
extern "C" __global__ void cof_keep(V no,const V* status,V* keep,U* stats){
 V k=blockIdx.x*blockDim.x+threadIdx.x;bool in=k<no;
 V s0=in?status[2*k]:0,s1=in?status[2*k+1]:0;
 bool r0=in&&(s0==UINT32_MAX-1),r1=in&&(s1==UINT32_MAX-1);
 bool e0=in&&(s0==COF_ARITH_ERROR),e1=in&&(s1==COF_ARITH_ERROR);
 if(in&&keep)keep[k]=(e0||e1)||!(r0||r1);
 if(!stats)return;
 V gs=__popc(__ballot_sync(0xffffffffu,in&&s0!=UINT32_MAX))+__popc(__ballot_sync(0xffffffffu,in&&s1!=UINT32_MAX));
 V gr=__popc(__ballot_sync(0xffffffffu,r0))+__popc(__ballot_sync(0xffffffffu,r1));
 bool ok0=in&&s0<COF_ARITH_ERROR,ok1=in&&s1<COF_ARITH_ERROR;
 V c0=__popc(__ballot_sync(0xffffffffu,ok0)),c1=__popc(__ballot_sync(0xffffffffu,ok1)),cb=__popc(__ballot_sync(0xffffffffu,ok0&&ok1));
 if((threadIdx.x&31)==0){
  if(gs)atomicAdd((unsigned long long*)(stats+0),(unsigned long long)gs);
  if(gr)atomicAdd((unsigned long long*)(stats+1),(unsigned long long)gr);
  if(c0)atomicAdd((unsigned long long*)(stats+2),(unsigned long long)c0);
  if(c1)atomicAdd((unsigned long long*)(stats+3),(unsigned long long)c1);
  if(cb)atomicAdd((unsigned long long*)(stats+4),(unsigned long long)cb);
 }
}
extern "C" __global__ void cof_compact(V no,V R,V stride,int fac32,int soa,const V* keep,const V* off,const V* in_pos,const V* in_res,const V* in_st,const void* in_fac,V* out_pos,V* out_res,V* out_st,void* out_fac){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=no||!keep[i])return;
 V k=off[i];out_pos[k]=in_pos[i];
 V* dr=out_res+U(k)*R;
 if(soa){for(V j=0;j<R;j++)dr[j]=in_res[U(j)*no+i];}
 else{const V* sr=in_res+U(i)*R;for(V j=0;j<R;j++)dr[j]=sr[j];}
 out_st[2*k]=in_st[2*i];out_st[2*k+1]=in_st[2*i+1];
 U n=U(2)*stride;
 if(fac32){const V* sf=(const V*)in_fac+U(i)*n;V* df=(V*)out_fac+U(k)*n;for(U j=0;j<n;j++)df[j]=sf[j];}
 else{const U* sf=(const U*)in_fac+U(i)*n;U* df=(U*)out_fac+U(k)*n;for(U j=0;j<n;j++)df[j]=sf[j];}
}
extern "C" __global__ void cof_finish(V n,V* status){V i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n&&status[i]==COF_PENDING)status[i]=UINT32_MAX-1;}
extern "C" __global__ void wide_cofactor(V nc,V L0,V L1,const V* residuals,int soa,const V* pos,Options o,V stride,V* status,void* factors,int fac32,const U* powers,V npowers,const U* primes2,V nprimes2){
 V i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=2*nc)return;U n;
 if(!cof_load(residuals,nc,L0,L1,i,n,soa)){status[i]=COF_WIDE_PENDING;return;}
 o=side_options(o,i%2);Side s{};s.rem=n;classify(s,o);U seed=U(pos[i/2])+31*(i%2)+1;
 if(!s.status)split_stage_sched(s,o,false,seed,powers,npowers,primes2,nprimes2);if(!s.status)split_stage_sched(s,o,true,seed,powers,npowers,primes2,nprimes2);
 cof_store(s,i,stride,status,factors,fac32);
}
