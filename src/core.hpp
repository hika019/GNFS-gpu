#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <stdexcept>
#include <cmath>
#include <climits>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
namespace gnfs {
using U=uint64_t; using I=int64_t; using V=uint32_t;
constexpr int MAXF=64;
struct Poly { I c[4]; I m; }; // monic cubic, f(m)=N
struct Tile { I a0,a1,b0,b1,lo,j0; V w,h; };
// The determinant is +/-special-q. Unsigned products avoid intermediate signed
// overflow; lattice construction bounds q by INT64_MAX.
HD inline U tile_q(Tile t){U d=U(t.a0)*U(t.b1)-U(t.a1)*U(t.b0);return d>>63?U(0)-d:d;}
struct Entry { V p,mod,r,weight,step,slope,divisor,rowcoef; }; // affine pullback; step=m/gcd(A,m)
struct FBRoot { V p,mod,r,projective; }; // immutable prime-power root
HD inline Entry make_entry(FBRoot z,Tile t,bool& ok);
// Exceptional pullbacks retain every congruence field except the unused root r.
struct ExceptionEntry {
 V p,mod,weight,step,slope,divisor,rowcoef;
 HD ExceptionEntry() = default;
 HD explicit ExceptionEntry(Entry e):p(e.p),mod(e.mod),weight(e.weight),step(e.step),slope(e.slope),divisor(e.divisor),rowcoef(e.rowcoef){}
 HD operator Entry()const{return {p,mod,0,weight,step,slope,divisor,rowcoef};}
};
// Normal roots need only p, modulus, the combined slope alpha and integer weight.
// The weight's high bit tags exceptions (weights are < 2048). Their first two
// words hold an immutable exception address; alpha holds its slot index.
// Keep the full CPU Entry as an independent reference and for legacy audits.
struct DeviceEntry {
 V p,mod,alpha,weight;
 HD DeviceEntry() = default;
 HD DeviceEntry(Entry e,const ExceptionEntry* exception=nullptr,V index=0){
  if(e.divisor==1&&e.step==e.mod){p=e.p;mod=e.mod;alpha=V(U(e.slope)*e.rowcoef%e.mod);weight=e.weight;}
  else{U address=reinterpret_cast<U>(exception);p=V(address);mod=V(address>>32);alpha=index;weight=e.weight|0x80000000u;}
 }
 // If the bounded exception table fills, keep the original root inline and
 // reconstruct just that exceptional pullback at its consumer. No host wait,
 // pointer to temporary FB storage, allocation retry or dropped root is needed.
 HD DeviceEntry(FBRoot z,V w):p(z.p),mod(z.mod),alpha(z.r),weight(w|0xc0000000u|(z.projective?0x20000000u:0)){}
 HD Entry get(Tile t)const{
  if(weight&0x80000000u){if(weight&0x40000000u){bool ok=true;return make_entry(FBRoot{p,mod,alpha,V((weight>>29)&1)},t,ok);}return Entry(*reinterpret_cast<const ExceptionEntry*>((U(mod)<<32)|p));}
  return {p,mod,0,weight,mod,alpha,1,1};
 }
};
static_assert(sizeof(DeviceEntry)==16&&sizeof(ExceptionEntry)==28,"device entry ABI");
struct Row { V first,step,count; };
struct Candidate { V pos; I a,b; };
struct Side { U n,rem; U factors[MAXF]; V size,small,status; }; // 0 pending, 1 done, 2 reject, 3 unresolved, 4 overflow
struct Result { Candidate c; Side s[2]; };
struct Options { U lp=1000; V small=32, batch=128, slack=0, k=2, rho=1000, curves=4, ecm_b1=100, ecm_b2=0, lpb0=0, lpb1=0, mfb0=128, mfb1=128; bool all=false, audit=false; };
HD inline Options side_options(Options o,int side){V b=side?o.lpb1:o.lpb0,limit=side?o.mfb1:o.mfb0;if(b)o.lp=U(1)<<b;o.lpb0=o.lpb1=0;o.mfb0=limit;o.mfb1=0;return o;}
HD inline U gcd(U a,U b){while(b){U t=a%b;a=b;b=t;}return a;}
HD inline U mag(I a){return a<0?U(-(a+1))+1:U(a);}
HD inline U mod(I a,U n){U r=mag(a)%n;return a<0&&r?n-r:r;}
HD inline U add(U a,U b,U n){return a>=n-b?a-(n-b):a+b;}
HD inline U sub(U a,U b,U n){return a>=b?a-b:n-(b-a);}
HD inline U mul(U a,U b,U n){if(n<=UINT32_MAX)return a*b%n; U r=0;while(b){if(b&1)r=add(r,a,n);b>>=1;if(b)a=add(a,a,n);}return r;}
HD inline U powmod(U a,U e,U n){U r=1%n;a%=n;while(e){if(e&1)r=mul(r,a,n);e>>=1;if(e)a=mul(a,a,n);}return r;}
// Portable high half of 64x64 multiplication. CUDA uses the native intrinsic.
HD inline U high_mul(U a,U b){
#ifdef GNFS_DEVICE
 return __umul64hi((unsigned long long)a,(unsigned long long)b);
#else
 U al=V(a),ah=a>>32,bl=V(b),bh=b>>32;U x=al*bl,y=ah*bl+(x>>32),z=al*bh+V(y);return ah*bh+(y>>32)+(z>>32);
#endif
}
// Montgomery radix R=2^64 for odd n. No 128-bit host/compiler dependency.
struct Mont64{U n,neg_inv,one,r2;
 HD explicit Mont64(U mod):n(mod){U x=1;for(int i=0;i<6;i++)x*=2-n*x;neg_inv=0-x;one=(U(0)-n)%n;r2=mul(one,one,n);}
 HD U prod(U a,U b)const{U lo=a*b,hi=high_mul(a,b),m=lo*neg_inv,mh=high_mul(m,n);U t=hi+mh;bool carry=t<hi;U z=t+(lo!=0);carry=carry||z<t;return carry||z>=n?z-n:z;}
 HD U enc(U a)const{return prod(a%n,r2);}
 HD U dec(U a)const{return prod(a,1);}
 HD U pow(U a,U e)const{U r=one;while(e){if(e&1)r=prod(r,a);e>>=1;if(e)a=prod(a,a);}return r;}
};
HD inline bool prime(U n){if(n<2)return false; const U small[]={2,3,5,7,11,13,17,19,23,29,31,37};for(U p:small){if(n==p)return true;if(n%p==0)return false;} U d=n-1;int s=0;while(!(d&1)){d>>=1;++s;}const U bs[]={2,325,9375,28178,450775,9780504,1795265022};Mont64 m(n);U minus=n-m.one;for(U b:bs){if(b%n==0)continue;U x=m.pow(m.enc(b),d);if(x==m.one||x==minus)continue;bool ok=false;for(int j=1;j<s;j++){x=m.prod(x,x);if(x==minus){ok=true;break;}}if(!ok)return false;}return true;}
HD inline U inv(U a,U n,U &g){U r=n,t=a%n,x=0,y=1;while(t){U q=r/t,z=r%t;r=t;t=z;U v=sub(x,mul(q%n,y,n),n);x=y;y=v;}g=r;return x;}
HD inline Candidate point(Tile t,V pos){I i=t.lo+pos%t.w,j=t.j0+pos/t.w;return {pos,t.a0*i+t.a1*j,t.b0*i+t.b1*j};}
// Pull a factor-base root back to the tile lattice.  Shared by the host and the
// device so GPU-built entries are bit-identical to the CPU reference.
HD inline V weight(U p);
HD inline Entry make_entry(FBRoot z,Tile t,bool& ok){U m=z.mod,r=z.r;bool pr=z.projective!=0;U A=sub(mod(pr?t.b0:t.a0,m),mul(r,mod(pr?t.a0:t.b0,m),m),m),C=sub(mod(pr?t.b1:t.a1,m),mul(r,mod(pr?t.a1:t.b1,m),m),m),d=gcd(A,m),step=m/d,g=1,sl=0;if(step>1){sl=sub(0,inv(A/d,step,g),step);if(g!=1)ok=false;}return {z.p,z.mod,z.r,weight(z.p),V(step),V(sl),V(d),V(C)};}
HD inline Row row(Entry e,Tile t,V y){U j=mod(t.j0+y,e.mod);U bj=U(e.rowcoef)*j%e.mod;if(bj%e.divisor)return {0,1,0};U p=e.step;U r=p==1?0:sub(mul(e.slope,bj/e.divisor,p),mod(t.lo,p),p);return {V(r),V(p),r>=t.w?0:V(1+(t.w-1-r)/p)};}
// Exact Euclidean floor sum for tile-sized inputs.  n < 2^30, m <= 2^32-1,
// a < m, b < 2m at the external call, so all products/results fit uint64.
HD inline U floor_sum(U n,U m,U a,U b){U ans=0;while(n){if(a>=m){ans+=(n*(n-1)/2)*(a/m);a%=m;}if(b>=m){ans+=n*(b/m);b%=m;}U y=a*n+b;if(y<m)break;n=y/m;b=y%m;U tmp=m;m=a;a=tmp;}return ans;}
// Franke-Kleinjung enumeration of the hits of a congruence i = R*j (mod m), m >= w,
// in the strip 0 <= x < w (x = i - lo).  The reduced basis a=(a0,a1), b=(b0,b1)
// satisfies -w < a0 <= 0 <= b0 < w, b0 - a0 >= w, a1,b1 >= 0, and the next strip
// point (in increasing y) is p+a, p+b or p+a+b: O(1) per hit instead of O(1) per row.
// Degenerate bases (b0 == 0 or a0 == 0) keep a single column and step by b or a.
struct FK{I a0,a1,b0,b1;};
HD inline FK fk_reduce(I m,I R,I w){
 if(m<=1073741823&&w<=1073741823){
  int a0=-int(m),a1=0,b0=int(R),b1=1,wi=int(w);
  while(true){
   if(b0<wi){if(b0>0){int k=(1-wi-a0+b0-1)/b0;a0+=k*b0;a1+=k*b1;}break;}
   int k=(-a0)/b0;a0+=k*b0;a1+=k*b1;
   if(a0>-wi){if(a0<0){int d=-a0,k2=(b0-wi+d)/d;b0+=k2*a0;b1+=k2*a1;}break;}
   k=b0/(-a0);b0+=k*a0;b1+=k*a1;
  }
  return {I(a0),I(a1),I(b0),I(b1)};
 }
 I a0=-m,a1=0,b0=R,b1=1;
 while(true){
  if(b0<w){if(b0>0){I k=(1-w-a0+b0-1)/b0;a0+=k*b0;a1+=k*b1;}break;}
  I k=(-a0)/b0;a0+=k*b0;a1+=k*b1;
  if(a0>-w){if(a0<0){I d=-a0,k2=(b0-w+d)/d;b0+=k2*a0;b1+=k2*a1;}break;}
  k=b0/(-a0);b0+=k*a0;b1+=k*a1;}
 return {a0,a1,b0,b1};}
HD inline void fk_next(const FK& f,I w,I& x,I& y){if(x>=-f.a0){x+=f.a0;y+=f.a1;}else if(x<w-f.b0){x+=f.b0;y+=f.b1;}else{x+=f.a0+f.b0;y+=f.a1+f.b1;}} // b0-a0>=w: at most one of the first two holds
HD inline I fk_floor_div(I a,I b){I q=a/b,r=a-q*b;return r<0?q-1:q;}
HD inline I fk_floor_div_fast(I num,I m){
#ifdef __CUDA_ARCH__
 float inv=__frcp_rn(float(m));
#else
 float inv=1.0f/float(m);
#endif
 I q=I(float(num)*inv),r=num-q*m;
 while(r<0){--q;r+=m;}
 while(r>=m){++q;r-=m;}
 return q;
}
// Deterministic short-vector predicate (Issue #94): detects rare FK bases that can
// produce >t_run diagonal hits in a band and cause long warp/grid straggler tails.
HD inline bool fk_is_short(const FK& f,V w,V band_h,I t_run){
 return f.b0==0||f.a0==0||(f.a1*t_run<I(band_h)&&(-f.a0)*t_run<I(w))||(f.b1*t_run<I(band_h)&&f.b0*t_run<I(w));
}
// Exact O(1) jump to the first FK hit with y >= y_lo (Issue #94).
// Uses Cramer's rule on det(a,b) = -m with single-precision reciprocal + exact integer correction.
HD inline void fk_jump_to(const FK& f,I m,Tile t,I y_lo,I& x,I& y){
 x=-t.lo;y=-t.j0;
 I j_lo=I(t.j0)+y_lo;
 if(j_lo>0&&f.a0<0&&f.b0>0&&f.a1>0&&f.b1>0&&m<=(I(1)<<31)&&I(t.w)<=(I(1)<<20)&&j_lo<=(I(1)<<20)){
  I ti=t.lo+f.b0;
  I u=fk_floor_div_fast(f.b0*j_lo-f.b1*ti,m);
  I v=fk_floor_div_fast(f.a1*ti-f.a0*j_lo,m);
  x=u*f.a0+v*f.b0-t.lo;
  y=u*f.a1+v*f.b1-I(t.j0);
  if(x>=I(t.w)){x-=f.b0;y-=f.b1;}
 }
 while(y<y_lo)fk_next(f,I(t.w),x,y);
}
// Entries eligible for FK in a tile: the lattice origin (i,j)=(0,0) is the strip
// point x=-lo, y=-j0 from which the enumeration starts.
HD inline bool fk_ok(Entry e,Tile t){return e.divisor==1&&e.step==e.mod&&e.mod>=t.w&&t.lo<=0&&t.lo>-I(t.w)&&t.j0>=0;}
struct SparseRows{U m,a,b;V w,h;};
HD inline bool use_sparse(Entry e,Tile t){return e.divisor==1&&U(e.step)>U(t.w)*8&&t.h>=64&&U(e.step)*2>=U(t.w)*t.h;}
HD inline SparseRows sparse_rows(Entry e,Tile t){U m=e.step,a=mul(e.slope,e.rowcoef,m),b=sub(mul(a,mod(t.j0,m),m),mod(t.lo,m),m);return {m,a,b,t.w,t.h};}
// Indicator for residue < w = floor((x+m)/m)-floor((x+m-w)/m).
HD inline U sparse_prefix(SparseRows s,V n){return floor_sum(n,s.m,s.a,s.b+s.m)-floor_sum(n,s.m,s.a,s.b+s.m-s.w);}
// Select the row containing the k-th hit, given k < sparse_prefix(s,s.h).
HD inline V sparse_select(SparseRows s,U k,V lo){V hi=s.h;while(lo<hi){V mid=lo+(hi-lo)/2;if(sparse_prefix(s,mid+1)>k)hi=mid;else lo=mid+1;}return lo;}
// Hits of a row inside the column segment [x0,x1), first relative to x0. Fused
// sieving splits rows wider than its shared-memory budget into such segments.
HD inline Row row_segment(Row r,V x0,V x1){if(!r.count||r.first>=x1)return {0,1,0};V k0=r.first>=x0?0:(x0-r.first+r.step-1)/r.step,k1=(x1-r.first+r.step-1)/r.step;if(k1>r.count)k1=r.count;if(k0>=k1)return {0,1,0};return {r.first+k0*r.step-x0,r.step,k1-k0};}
HD inline bool hit(Entry e,Tile t,V pos){Row r=row(e,t,pos/t.w);V x=pos%t.w;return r.count&&x>=r.first&&(x-r.first)%r.step==0;}
HD inline bool times(I a,I b,I &r){U x=mag(a),y=mag(b);if(y&&x>U(INT64_MAX)/y)return false;r=a*b;return true;}
HD inline bool plus(I a,I b,I &r){if((b>0&&a>INT64_MAX-b)||(b<0&&a<INT64_MIN-b))return false;r=a+b;return true;}
HD inline bool norm(Poly f,Candidate c,int side,I &n){I a=c.a,b=c.b,v,tmp,bp=1;if(!side){return times(f.m,b,tmp)&&plus(a,-tmp,n);}v=f.c[3];for(int k=2;k>=0;--k){if(!times(bp,b,bp)||!times(v,a,v)||!times(f.c[k],bp,tmp)||!plus(v,tmp,v))return false;}n=v;return true;}
HD inline V weight(U p){return V(64.0*log(double(p))+0.5);}
struct SideMarginBreakdown {
 U cofactor_bound;
 U quantization_margin;
 U fp_error_margin;
 U uncounted_power_margin;
 U slack;
 HD U total()const{return cofactor_bound+quantization_margin+fp_error_margin+uncounted_power_margin+slack;}
};
HD inline U mfb_weight_upper(V mfb){return (U(mfb)*4436142ULL+99999ULL)/100000ULL;}
HD inline SideMarginBreakdown side_margin_breakdown(Options o,int side){
 Options so=side_options(o,side);
 U bound=U(o.k)*weight(so.lp);
 V mfb=side?o.mfb1:o.mfb0;
 if(mfb){U cap=mfb_weight_upper(mfb);if(cap<bound)bound=cap;}
 // Calibrated conservative safety budget per side:
 // 32 (weight quantization rounding) + 16 (FP/scale boundary) + 80 (uncounted prime powers > powerlimit) = 128.
 return {bound,32,16,80,U(o.slack)};
}
HD inline U side_cofactor_margin(Options o,int side){return side_margin_breakdown(o,side).total();}
HD inline U cofactor_margin(Options o){U m0=side_cofactor_margin(o,0),m1=side_cofactor_margin(o,1);return m0>m1?m0:m1;}
HD inline bool keep(Poly f,Tile t,V pos,V s0,V s1,Options o){Candidate c=point(t,pos);if(c.b<=0||gcd(mag(c.a),mag(c.b))!=1)return false;I a,b;if(!norm(f,c,0,a)||!norm(f,c,1,b))return true; if(!a||!b)return false;if(o.all)return true;double m0=64.0*o.k*log(double(side_options(o,0).lp))+o.slack+64,m1=64.0*o.k*log(double(side_options(o,1).lp))+o.slack+64;return double(s0)+m0>=64.0*log(double(mag(a)))&&double(s1)+m1>=64.0*log(double(mag(b)));}
HD inline void init(Side &s,Poly f,Candidate c,int side){s.n=s.rem=0;s.size=s.small=0;s.status=0;I n;if(!norm(f,c,side,n)){s.status=4;return;}s.n=s.rem=mag(n);if(!s.n)s.status=2;}
HD inline void strip(Side &s,U p){if(s.status||p<2)return;while(s.rem%p==0){if(s.size==MAXF){s.status=3;return;}s.factors[s.size++]=p;s.rem/=p;}s.small=s.size;}
HD inline bool append(Side &s,U p,Options o){if(p>o.lp||s.size-s.small>=o.k){s.status=2;return false;}if(s.size==MAXF){s.status=3;return false;}s.factors[s.size++]=p;return true;}
HD inline void classify(Side &s,Options o){if(s.status)return;if(s.rem==1){s.status=1;return;}U bound=1;for(V i=0;i<o.k;i++){if(bound>UINT64_MAX/o.lp){bound=UINT64_MAX;break;}bound*=o.lp;}if(o.mfb0&&o.mfb0<64){U cap=(U(1)<<o.mfb0)-1;if(cap<bound)bound=cap;}if(s.rem>bound){s.status=2;return;}if(prime(s.rem)){if(append(s,s.rem,o))s.status=1;}}
HD inline U rho(U n,U seed,V budget){if(!(n&1))return 2;Mont64 m(n);U c=m.enc(seed%(n-1)+1),x=m.enc(2),y=x;for(V i=0;i<budget;i++){x=add(m.prod(x,x),c,n);y=add(m.prod(y,y),c,n);y=add(m.prod(y,y),c,n);U g=gcd(x>y?x-y:y-x,n);if(g>1)return g<n?g:0;}return 0;}
// Brent's cycle variant with batched gcd (64 products per gcd). Expected
// ~1.25*sqrt(p) squarings for the smallest prime p, so a budget of a few
// sqrt(lp) splits two-large-prime cofactors almost surely.
HD inline U brent(U n,U seed,U budget){if(!(n&1))return 2;if(n<4)return 0;Mont64 m(n);U c=m.enc(seed%(n-1)+1),y=m.enc(seed%(n-3)+2),x=y,ys=y,q=m.one,g=1,r=1,used=0;
 while(g==1){x=y;for(U i=0;i<r;i++)y=add(m.prod(y,y),c,n);used+=r;U k=0;while(k<r&&g==1){ys=y;U lim=r-k<64?r-k:64;for(U i=0;i<lim;i++){y=add(m.prod(y,y),c,n);q=m.prod(q,x>y?x-y:y-x);}g=gcd(q,n);k+=lim;}used+=r;r*=2;if(g==1&&used>budget)return 0;}
 if(g==n){for(U i=0;i<=r;i++){ys=add(m.prod(ys,ys),c,n);g=gcd(x>ys?x-ys:ys-x,n);if(g!=1)break;}}return g>1&&g<n?g:0;}
struct XZ{U x,z;};
HD inline XZ dbl(XZ p,U a24,U n){U u=add(p.x,p.z,n),v=sub(p.x,p.z,n);u=mul(u,u,n);v=mul(v,v,n);U d=sub(u,v,n);return {mul(u,v,n),mul(d,add(v,mul(a24,d,n),n),n)};}
HD inline XZ diffadd(XZ p,XZ q,XZ d,U n){U a=mul(add(p.x,p.z,n),sub(q.x,q.z,n),n),b=mul(sub(p.x,p.z,n),add(q.x,q.z,n),n);U s=add(a,b,n),t=sub(a,b,n);return {mul(d.z,mul(s,s,n),n),mul(d.x,mul(t,t,n),n)};}
HD inline XZ ladder(XZ p,U k,U a24,U n){if(k==1)return p;XZ a=p,b=dbl(p,a24,n);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){XZ c=diffadd(a,b,p,n);if(k&(U(1)<<bit)){a=c;b=dbl(b,a24,n);}else{b=c;a=dbl(a,a24,n);}}return a;}
HD inline XZ mdbl(XZ p,U a24,const Mont64& m){U n=m.n,u=add(p.x,p.z,n),v=sub(p.x,p.z,n);u=m.prod(u,u);v=m.prod(v,v);U d=sub(u,v,n);return {m.prod(u,v),m.prod(d,add(v,m.prod(a24,d),n))};}
HD inline XZ madden(XZ p,XZ q,XZ d,const Mont64& m){U n=m.n,a=m.prod(add(p.x,p.z,n),sub(q.x,q.z,n)),b=m.prod(sub(p.x,p.z,n),add(q.x,q.z,n)),s=add(a,b,n),t=sub(a,b,n);return {m.prod(d.z,m.prod(s,s)),m.prod(d.x,m.prod(t,t))};}
HD inline XZ mladder(XZ p,U k,U a24,const Mont64& m){if(k==1)return p;if(!k)return {m.one,0};XZ a=p,b=mdbl(p,a24,m);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){XZ c=madden(a,b,p,m);if(k&(U(1)<<bit)){a=c;b=mdbl(b,a24,m);}else{b=c;a=mdbl(a,a24,m);}}return a;}
HD inline void mladder_pair(XZ p,U k,U a24,const Mont64& m,XZ& a,XZ& b){a=p;b=mdbl(p,a24,m);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){XZ c=madden(a,b,p,m);if(k&(U(1)<<bit)){a=c;b=mdbl(b,a24,m);}else{b=c;a=mdbl(a,a24,m);}}}
// Map half-residue r in {1,7,11,13,17,19,23,29} (coprime to D=60) to baby-step slot 0..7.
HD inline int bsgs_idx(U r){switch(V(r)){case 1:return 0;case 7:return 1;case 11:return 2;case 13:return 3;case 17:return 4;case 19:return 5;case 23:return 6;case 29:return 7;default:return -1;}}
struct EcmPrimeArray{const U* p;V n,i;HD V mark()const{return i;}HD bool next(U& q){if(i>=n)return false;q=p[i++];return true;}HD EcmPrimeArray slice(V s,V e)const{return {p,e,s};}};
struct EcmPrimeScan{U cur,hi;HD U mark()const{return cur;}HD bool next(U& q){while(cur<=hi){U x=cur++;if(prime(x)){q=x;return true;}}return false;}HD EcmPrimeScan slice(U s,U e)const{return {s,e>0?e-1:0};}};
// Stage-2 BSGS (wheel D=60) with batched product GCD (64 primes/GCD) and localization fallback.
template<class PrimeSrc>
HD inline U ecm_stage2_bsgs64(U n,XZ p,U a24,const Mont64& m,PrimeSrc src){
 U q=0;auto q_mark=src.mark();bool have_q=false;
 while(true){
  q_mark=src.mark();
  if(!src.next(q))return 0;
  if(q>29){have_q=true;break;}
  XZ x=mladder(p,q,a24,m);U g=gcd(x.z,n);if(g>1&&g<n)return g;
 }
 if(!have_q)return 0;
 // Build the 8 baby steps B[0..7] = [r]P for r in {1,7,11,13,17,19,23,29} and S = [60]P.
 XZ B[8];
 XZ p2=mdbl(p,a24,m),p3=madden(p2,p,p,m),p4=mdbl(p2,a24,m),p5=madden(p3,p2,p,m),p6=mdbl(p3,a24,m);
 B[0]=p;
 B[1]=madden(p4,p3,p,m);      // 7P
 B[2]=madden(p6,p5,p,m);      // 11P
 B[3]=madden(B[1],p6,p,m);    // 13P
 B[4]=madden(B[2],p6,p5,m);   // 17P
 B[5]=madden(B[3],p6,B[1],m); // 19P
 B[6]=madden(B[4],p6,B[2],m); // 23P
 B[7]=madden(B[6],p6,B[4],m); // 29P
 XZ p10=mdbl(p5,a24,m),p15=madden(p10,p5,p5,m),p30=mdbl(p15,a24,m),S=mdbl(p30,a24,m);
 U init_acc=S.z;for(int k=1;k<8;k++)init_acc=m.prod(init_acc,B[k].z);
 U g=gcd(init_acc,n);
 if(g>1){
  if(g<n)return g;
  g=gcd(S.z,n);if(g>1&&g<n)return g;
  for(int k=1;k<8;k++){g=gcd(B[k].z,n);if(g>1&&g<n)return g;}
 }
 auto batch_start=q_mark;
 U cur_j=0,acc=m.one;XZ G{},G_prev{};V batch_cnt=0;
 while(true){
  U tj=(q+29)/60,r=q>=60*tj?q-60*tj:60*tj-q;int idx=bsgs_idx(r);
  if(idx<0){
   XZ x=mladder(p,q,a24,m);g=gcd(x.z,n);if(g>1&&g<n)return g;
  }else{
   if(cur_j==0||tj<cur_j){
    if(tj==1){G=S;G_prev={m.one,0};}else mladder_pair(S,tj-1,a24,m,G_prev,G);
    cur_j=tj;acc=m.prod(acc,G.z);
   }else while(cur_j<tj){
    if(cur_j==1){G_prev=G;G=mdbl(S,a24,m);cur_j=2;}
    else{XZ Gn=madden(G,S,G_prev,m);G_prev=G;G=Gn;++cur_j;}
    acc=m.prod(acc,G.z);
   }
   U diff=sub(m.prod(G.x,B[idx].z),m.prod(G.z,B[idx].x),n);
   acc=m.prod(acc,diff);
   ++batch_cnt;
  }
  auto next_mark=src.mark();
  bool more=src.next(q);
  if(batch_cnt==0)batch_start=next_mark;
  if(batch_cnt==64||(!more&&batch_cnt>0)){
   g=gcd(acc,n);
   if(g>1){
    if(g<n)return g;
    // Localization fallback when g == n: check individual primes via ladder, then replay BSGS steps/diffs.
    PrimeSrc rep=src.slice(batch_start,next_mark);U qk=0;
    while(rep.next(qk)){XZ x=mladder(p,qk,a24,m);g=gcd(x.z,n);if(g>1&&g<n)return g;}
    PrimeSrc rep2=src.slice(batch_start,next_mark);U rj=0;XZ rG{},rG_prev{};
    while(rep2.next(qk)){
     U rtj=(qk+29)/60,rr=qk>=60*rtj?qk-60*rtj:60*rtj-qk;int ridx=bsgs_idx(rr);if(ridx<0)continue;
     if(rj==0||rtj<rj){
      if(rtj==1){rG=S;rG_prev={m.one,0};}else mladder_pair(S,rtj-1,a24,m,rG_prev,rG);
      rj=rtj;g=gcd(rG.z,n);if(g>1&&g<n)return g;
     }else while(rj<rtj){
      if(rj==1){rG_prev=rG;rG=mdbl(S,a24,m);rj=2;}
      else{XZ rGn=madden(rG,S,rG_prev,m);rG_prev=rG;rG=rGn;++rj;}
      g=gcd(rG.z,n);if(g>1&&g<n)return g;
     }
     g=gcd(B[ridx].z,n);if(g>1&&g<n)return g;
     U rdiff=sub(m.prod(rG.x,B[ridx].z),m.prod(rG.z,B[ridx].x),n);
     g=gcd(rdiff,n);if(g>1&&g<n)return g;
    }
   }
   acc=m.one;batch_cnt=0;batch_start=next_mark;
  }
  if(!more)break;
 }
 return 0;
}
// Stage 2 uses D=60 BSGS with batched product GCD and localization fallback.
HD inline U ecm(U n,U sigma,V B,V B2=0){if(!(n&1))return 2;Mont64 m(n);U s=m.enc(sigma),u=sub(m.prod(s,s),m.enc(5),n),v=m.prod(m.enc(4),s);XZ p{m.prod(m.prod(u,u),u),m.prod(m.prod(v,v),v)};U t=sub(v,u,n),num=m.prod(m.prod(m.prod(t,t),t),add(m.prod(m.enc(3),u),v,n)),den=m.prod(m.enc(16),m.prod(p.x,v)),g;U di=inv(m.dec(den),n,g);if(g>1)return g<n?g:0;U a24=m.prod(num,m.enc(di));for(U q=2;q<=B;q++)if(prime(q)){U power=q;while(power<=B/q)power*=q;p=mladder(p,power,a24,m);g=gcd(p.z,n);if(g>1)return g<n?g:0;}if(B2>B)return ecm_stage2_bsgs64(n,p,a24,m,EcmPrimeScan{U(B)+1,U(B2)});return 0;}
// Precomputed-schedule 64-bit ECM (Issue #5 / PERF-05): eliminates per-curve prime(q) scans.
// Keep Stage-2 BSGS out-of-line on device so B2==0 hot paths retain low register pressure and fast NVRTC compiles.
#ifdef GNFS_DEVICE
__device__ __noinline__
#else
inline
#endif
U ecm_stage2_bsgs64_arr(U n,XZ p,U a24,const Mont64& m,const U* primes2,V nprimes2){
 return ecm_stage2_bsgs64(n,p,a24,m,EcmPrimeArray{primes2,nprimes2,0});
}
HD inline U ecm_sched(U n,U sigma,const U* powers,V npowers,const U* primes2,V nprimes2){
 if(!(n&1))return 2;
 Mont64 m(n);U s=m.enc(sigma),u=sub(m.prod(s,s),m.enc(5),n),v=m.prod(m.enc(4),s);
 XZ p{m.prod(m.prod(u,u),u),m.prod(m.prod(v,v),v)};
 U t=sub(v,u,n),num=m.prod(m.prod(m.prod(t,t),t),add(m.prod(m.enc(3),u),v,n)),den=m.prod(m.enc(16),m.prod(p.x,v)),g;
 U di=inv(m.dec(den),n,g);if(g>1)return g<n?g:0;
 U a24=m.prod(num,m.enc(di));
 if(powers)for(V j=0;j<npowers;j++){p=mladder(p,powers[j],a24,m);g=gcd(p.z,n);if(g>1)return g<n?g:0;}
 if(primes2&&nprimes2)return ecm_stage2_bsgs64_arr(n,p,a24,m,primes2,nprimes2);
 return 0;
}
HD inline void split_stage(Side &s,Options o,bool use_ecm,U seed){if(s.status)return;U stack[MAXF],out[MAXF];int top=1,count=0;stack[0]=s.rem;while(top){U n=stack[--top];if(n==1)continue;if(prime(n)){if(n>o.lp||s.size-s.small+count>=o.k){s.status=2;return;}out[count++]=n;continue;}U d=0;for(V j=0;j<(use_ecm?o.curves:4)&&!d;j++)d=use_ecm?ecm(n,6+seed%100000+17*j,o.ecm_b1,o.ecm_b2):brent(n,seed+2*j,o.rho);if(d<=1||d>=n||n%d){if(use_ecm)s.status=3;return;}if(top+2>MAXF){s.status=3;return;}stack[top++]=d;stack[top++]=n/d;}for(int i=0;i<count;i++)if(!append(s,out[i],o))return;s.status=1;}
HD inline void split_stage_sched(Side &s,Options o,bool use_ecm,U seed,const U* powers,V npowers,const U* primes2,V nprimes2){if(s.status)return;U stack[MAXF],out[MAXF];int top=1,count=0;stack[0]=s.rem;while(top){U n=stack[--top];if(n==1)continue;if(prime(n)){if(n>o.lp||s.size-s.small+count>=o.k){s.status=2;return;}out[count++]=n;continue;}U d=0;for(V j=0;j<(use_ecm?o.curves:4)&&!d;j++)d=use_ecm?ecm_sched(n,6+seed%100000+17*j,powers,npowers,primes2,nprimes2):brent(n,seed+2*j,o.rho);if(d<=1||d>=n||n%d){if(use_ecm)s.status=3;return;}if(top+2>MAXF){s.status=3;return;}stack[top++]=d;stack[top++]=n/d;}for(int i=0;i<count;i++)if(!append(s,out[i],o))return;s.status=1;}
struct Batch {std::vector<Result> results; U candidates=0,points=0,unresolved=0,overflow=0;};
std::vector<Entry> entries(Poly f,Tile t,int side,V B,V power);
Batch cpu_batch(Poly f,Tile t,const std::array<std::vector<Entry>,2>& es,Options o);
#ifndef CPU_ONLY
Batch gpu_batch(Poly f,Tile t,const std::array<std::vector<Entry>,2>& es,Options o);
#endif
}
