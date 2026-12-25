#pragma once
#include "core.hpp"
namespace gnfs {
// Shared host/device arithmetic. Every operation has defined unsigned carries,
// including moduli immediately below 2^128. No CUDA 128-bit integer is required.
struct W128 { U lo,hi; HD W128()=default; HD W128(U l,U h=0):lo(l),hi(h){} };
HD inline bool operator==(W128 a,W128 b){return a.lo==b.lo&&a.hi==b.hi;}
HD inline bool operator!=(W128 a,W128 b){return !(a==b);}
HD inline bool operator<(W128 a,W128 b){return a.hi<b.hi||(a.hi==b.hi&&a.lo<b.lo);}
HD inline bool operator>(W128 a,W128 b){return b<a;}
HD inline bool operator<=(W128 a,W128 b){return !(b<a);}
HD inline bool operator>=(W128 a,W128 b){return !(a<b);}
HD inline W128 operator+(W128 a,W128 b){U lo=a.lo+b.lo;return {lo,a.hi+b.hi+U(lo<a.lo)};}
HD inline W128 operator-(W128 a,W128 b){return {a.lo-b.lo,a.hi-b.hi-U(a.lo<b.lo)};}
HD inline W128 operator>>(W128 a,unsigned k){if(!k)return a;if(k>=128)return {};if(k>=64)return {a.hi>>(k-64),0};return {(a.lo>>k)|(a.hi<<(64-k)),a.hi>>k};}
HD inline W128 operator<<(W128 a,unsigned k){if(!k)return a;if(k>=128)return {};if(k>=64)return {0,a.lo<<(k-64)};return {a.lo<<k,(a.hi<<k)|(a.lo>>(64-k))};}
HD inline unsigned wctz64(U a){
#ifdef GNFS_DEVICE
 return unsigned(__ffsll((long long)a)-1);
#elif defined(__GNUC__) || defined(__clang__)
 return unsigned(__builtin_ctzll(a));
#else
 unsigned k=0;while(!(a&1)){a>>=1;++k;}return k;
#endif
}
HD inline unsigned wbits64(U a){
#ifdef GNFS_DEVICE
 return 64-unsigned(__clzll(a));
#elif defined(__GNUC__) || defined(__clang__)
 return 64-unsigned(__builtin_clzll(a));
#else
 unsigned k=0;while(a){a>>=1;++k;}return k;
#endif
}
HD inline unsigned wbits128(W128 a){return a.hi?64+wbits64(a.hi):(a.lo?wbits64(a.lo):0);}
HD inline unsigned wctz128(W128 a){return a.lo?wctz64(a.lo):64+wctz64(a.hi);}
HD inline W128 wgcd128(W128 a,W128 b){
 if(a==W128())return b;if(b==W128())return a;
 unsigned x=wctz128(a),y=wctz128(b),common=x<y?x:y;a=a>>x;
 do{b=b>>wctz128(b);if(a>b){W128 t=a;a=b;b=t;}b=b-a;}while(b!=W128());
 return a<<common;
}
HD inline W128 wdiv128(W128 a,W128 b,W128& rem){
 W128 q{};rem={};for(int bit=127;bit>=0;--bit){bool carry=(rem.hi>>63)!=0;rem=rem<<1;
  rem.lo|=bit>=64?((a.hi>>(bit-64))&1):((a.lo>>bit)&1);
  if(carry||rem>=b){rem=rem-b;if(bit>=64)q.hi|=U(1)<<(bit-64);else q.lo|=U(1)<<bit;}}
 return q;
}
HD inline W128 wmul128_small(W128 a,U b,bool& overflow){U h=high_mul(a.lo,b),lo=a.hi*b,hi=lo+h;overflow=high_mul(a.hi,b)!=0||hi<lo;return {a.lo*b,hi};}
struct WMont128 {
 W128 n,one,r2;U ni;
 HD WMont128()=default;
 HD explicit WMont128(W128 value){init(value);}
 HD W128 plus(W128 a,W128 b)const{W128 r=a+b;return r<a||r>=n?r-n:r;}
 HD W128 minus(W128 a,W128 b)const{return a>=b?a-b:n-(b-a);}
 HD void init(W128 value){n=value;U x=1;for(int i=0;i<6;i++)x*=2-n.lo*x;ni=0-x;
  one=1;for(int i=0;i<128;i++)one=plus(one,one);r2=one;for(int i=0;i<128;i++)r2=plus(r2,r2);}
 HD W128 prod(W128 a,W128 b)const{
  // Four radix-2^32 CIOS rounds use native GPU 32-bit wide products rather
  // than emulated 64x64 high products. t[4]/t[5] retain the top carries.
  V av[4]={V(a.lo),V(a.lo>>32),V(a.hi),V(a.hi>>32)};
  V bv[4]={V(b.lo),V(b.lo>>32),V(b.hi),V(b.hi>>32)};
  V nv[4]={V(n.lo),V(n.lo>>32),V(n.hi),V(n.hi>>32)},t[6]={};
#ifdef GNFS_DEVICE
#pragma unroll
#endif
  for(unsigned i=0;i<4;i++){
   U carry=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
   for(unsigned j=0;j<4;j++){U z=U(av[j])*bv[i]+t[j]+carry;t[j]=V(z);carry=z>>32;}
   U z=U(t[4])+carry;t[4]=V(z);t[5]=V(z>>32);V q=t[0]*V(ni);carry=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
   for(unsigned j=0;j<4;j++){U v=U(q)*nv[j]+t[j]+carry;if(j)t[j-1]=V(v);carry=v>>32;}
   z=U(t[4])+carry;t[3]=V(z);t[4]=t[5]+V(z>>32);
  }
  W128 r(U(t[0])|(U(t[1])<<32),U(t[2])|(U(t[3])<<32));return t[4]||r>=n?r-n:r;
 }
 HD W128 enc(W128 a)const{if(a>=n){W128 rem;wdiv128(a,n,rem);a=rem;}return prod(a,r2);}
 HD W128 dec(W128 a)const{return prod(a,1);}
 HD W128 pow(W128 a,W128 e)const{W128 r=one;while(e!=W128()){if(e.lo&1)r=prod(r,a);e=e>>1;if(e!=W128())a=prod(a,a);}return r;}
};
HD inline W128 whalfmod128(W128 x,W128 n){if(!(x.lo&1))return x>>1;W128 s=x+n;bool carry=s<x;s=s>>1;if(carry)s.hi|=U(1)<<63;return s;}
HD inline W128 winv128(W128 a,W128 n,W128& g){
 W128 u=a,v=n,x=1,y=0;WMont128 m;m.n=n;
 while(u!=W128()&&v!=W128()&&u!=W128(1)&&v!=W128(1)){
  while(!(u.lo&1)){u=u>>1;x=whalfmod128(x,n);}while(!(v.lo&1)){v=v>>1;y=whalfmod128(y,n);}
  if(u>=v){u=u-v;x=m.minus(x,y);}else{v=v-u;y=m.minus(y,x);}
 }
 if(u==W128(1)){g=1;return x;}if(v==W128(1)){g=1;return y;}g=u==W128()?v:u;return {};
}
HD inline bool wprime128(const WMont128& m){
 if(!m.n.hi)return prime(m.n.lo);
 W128 d=m.n-W128(1);unsigned s=wctz128(d);d=d>>s;
 const U bases[]={2,3,5,7,11,13,17,19,23,29,31,37};
 for(U b:bases){W128 x=m.pow(m.enc(b),d);if(x==m.one||x==m.n-m.one)continue;bool pass=false;
  for(unsigned j=1;j<s;j++){x=m.prod(x,x);if(x==m.n-m.one){pass=true;break;}}if(!pass)return false;}
 return true;
}
struct WXZ { W128 x,z; };
// Compact cheap -> full and bounded-slice cofactorization carry-over state for 65..128-bit sides (Issues #5, #46).
// flags bit 0: carry state valid; bit 1: Brent128Lane checkpoint active for stack[top-1].
constexpr int WIDE_CARRY_MAX=8;
struct WideCarry { W128 stack[WIDE_CARRY_MAX]; U output[WIDE_CARRY_MAX]; V top,nf,curve_skip,flags; };
static_assert(sizeof(WideCarry)==208,"WideCarry ABI");
struct Brent128Lane { W128 x,y,c; U r,k_pos,used; V phase,dead; };
static_assert(sizeof(Brent128Lane)==80,"Brent128Lane ABI");
HD inline WXZ wdbl128(WXZ p,W128 a,const WMont128& m){W128 u=m.plus(p.x,p.z),v=m.minus(p.x,p.z);u=m.prod(u,u);v=m.prod(v,v);W128 d=m.minus(u,v);return {m.prod(u,v),m.prod(d,m.plus(v,m.prod(a,d)))};}
HD inline WXZ wadd128(WXZ p,WXZ q,WXZ d,const WMont128& m){W128 a=m.prod(m.plus(p.x,p.z),m.minus(q.x,q.z)),b=m.prod(m.minus(p.x,p.z),m.plus(q.x,q.z)),s=m.plus(a,b),t=m.minus(a,b);return {m.prod(d.z,m.prod(s,s)),m.prod(d.x,m.prod(t,t))};}
HD inline WXZ wladder128(WXZ p,U k,W128 a,const WMont128& m){if(k==1)return p;if(!k)return {m.one,W128()};WXZ x=p,y=wdbl128(p,a,m);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){WXZ z=wadd128(x,y,p,m);if(k&(U(1)<<bit)){x=z;y=wdbl128(y,a,m);}else{y=z;x=wdbl128(x,a,m);}}return x;}
HD inline void wladder128_pair(WXZ p,U k,W128 a,const WMont128& m,WXZ& x,WXZ& y){x=p;y=wdbl128(p,a,m);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){WXZ z=wadd128(x,y,p,m);if(k&(U(1)<<bit)){x=z;y=wdbl128(y,a,m);}else{y=z;x=wdbl128(x,a,m);}}}
// Out-of-line on device so B2==0 hot paths avoid register pressure from BSGS baby steps.
#ifdef GNFS_DEVICE
__device__ __noinline__
#else
inline
#endif
W128 wecm128_stage2_bsgs(const WMont128& m,WXZ p,W128 a,const U* primes2,V nprimes2){
 W128 g;
 V idx0=0;
 while(idx0<nprimes2&&primes2[idx0]<=29){
  WXZ x=wladder128(p,primes2[idx0],a,m);g=wgcd128(x.z,m.n);if(g>W128(1)&&g<m.n)return g;
  ++idx0;
 }
 if(idx0>=nprimes2)return {};
 WXZ B[8];
 WXZ p2=wdbl128(p,a,m),p3=wadd128(p2,p,p,m),p4=wdbl128(p2,a,m),p5=wadd128(p3,p2,p,m),p6=wdbl128(p3,a,m);
 B[0]=p;
 B[1]=wadd128(p4,p3,p,m);      // 7P
 B[2]=wadd128(p6,p5,p,m);      // 11P
 B[3]=wadd128(B[1],p6,p,m);    // 13P
 B[4]=wadd128(B[2],p6,p5,m);   // 17P
 B[5]=wadd128(B[3],p6,B[1],m); // 19P
 B[6]=wadd128(B[4],p6,B[2],m); // 23P
 B[7]=wadd128(B[6],p6,B[4],m); // 29P
 WXZ p10=wdbl128(p5,a,m),p15=wadd128(p10,p5,p5,m),p30=wdbl128(p15,a,m),S=wdbl128(p30,a,m);
 W128 init_acc=S.z;for(int k=1;k<8;k++)init_acc=m.prod(init_acc,B[k].z);
 g=wgcd128(init_acc,m.n);
 if(g>W128(1)){
  if(g<m.n)return g;
  g=wgcd128(S.z,m.n);if(g>W128(1)&&g<m.n)return g;
  for(int k=1;k<8;k++){g=wgcd128(B[k].z,m.n);if(g>W128(1)&&g<m.n)return g;}
 }
 U cur_j=0;W128 acc=m.one;WXZ G{},G_prev{};V batch_start=idx0,batch_cnt=0;
 for(V j=idx0;j<nprimes2;j++){
  U q=primes2[j],tj=(q+29)/60,r=q>=60*tj?q-60*tj:60*tj-q;int bi=bsgs_idx(r);
  if(bi<0){
   WXZ x=wladder128(p,q,a,m);g=wgcd128(x.z,m.n);if(g>W128(1)&&g<m.n)return g;
  }else{
   if(cur_j==0||tj<cur_j){
    if(tj==1){G=S;G_prev={m.one,W128()};}else wladder128_pair(S,tj-1,a,m,G_prev,G);
    cur_j=tj;acc=m.prod(acc,G.z);
   }else while(cur_j<tj){
    if(cur_j==1){G_prev=G;G=wdbl128(S,a,m);cur_j=2;}
    else{WXZ Gn=wadd128(G,S,G_prev,m);G_prev=G;G=Gn;++cur_j;}
    acc=m.prod(acc,G.z);
   }
   W128 diff=m.minus(m.prod(G.x,B[bi].z),m.prod(G.z,B[bi].x));
   acc=m.prod(acc,diff);
   ++batch_cnt;
  }
  if(batch_cnt==0)batch_start=j+1;
  if(batch_cnt==64||(j+1==nprimes2&&batch_cnt>0)){
   g=wgcd128(acc,m.n);
   if(g>W128(1)){
    if(g<m.n)return g;
    for(V k=batch_start;k<=j;k++){
     WXZ x=wladder128(p,primes2[k],a,m);g=wgcd128(x.z,m.n);if(g>W128(1)&&g<m.n)return g;
    }
    U rj=0;WXZ rG{},rG_prev{};
    for(V k=batch_start;k<=j;k++){
     U qk=primes2[k],rtj=(qk+29)/60,rr=qk>=60*rtj?qk-60*rtj:60*rtj-qk;int rbi=bsgs_idx(rr);if(rbi<0)continue;
     if(rj==0||rtj<rj){
      if(rtj==1){rG=S;rG_prev={m.one,W128()};}else wladder128_pair(S,rtj-1,a,m,rG_prev,rG);
      rj=rtj;g=wgcd128(rG.z,m.n);if(g>W128(1)&&g<m.n)return g;
     }else while(rj<rtj){
      if(rj==1){rG_prev=rG;rG=wdbl128(S,a,m);rj=2;}
      else{WXZ rGn=wadd128(rG,S,rG_prev,m);rG_prev=rG;rG=rGn;++rj;}
      g=wgcd128(rG.z,m.n);if(g>W128(1)&&g<m.n)return g;
     }
     g=wgcd128(B[rbi].z,m.n);if(g>W128(1)&&g<m.n)return g;
     W128 rdiff=m.minus(m.prod(rG.x,B[rbi].z),m.prod(rG.z,B[rbi].x));
     g=wgcd128(rdiff,m.n);if(g>W128(1)&&g<m.n)return g;
    }
   }
   acc=m.one;batch_cnt=0;batch_start=j+1;
  }
 }
 return {};
}
HD inline W128 wecm128(const WMont128& m,U sigma,const U* powers,V npowers,const U* primes2,V nprimes2){
 W128 s=m.enc(sigma),u=m.minus(m.prod(s,s),m.enc(5)),v=m.prod(m.enc(4),s);
 WXZ p{m.prod(m.prod(u,u),u),m.prod(m.prod(v,v),v)};
 W128 t=m.minus(v,u),num=m.prod(m.prod(m.prod(t,t),t),m.plus(m.prod(m.enc(3),u),v)),den=m.prod(m.enc(16),m.prod(p.x,v)),g;
 W128 inverse=winv128(m.dec(den),m.n,g);if(g>W128(1))return g<m.n?g:W128();
 W128 a=m.prod(num,m.enc(inverse));
 if(powers)for(V j=0;j<npowers;j++)p=wladder128(p,powers[j],a,m);
 g=wgcd128(p.z,m.n);if(g>W128(1))return g<m.n?g:W128();
 if(primes2&&nprimes2)return wecm128_stage2_bsgs(m,p,a,primes2,nprimes2);
 return {};
}
HD inline U wbudget128(W128 n,Options o){unsigned needed=1;W128 capacity(o.lp);while(capacity<n){bool overflow;capacity=wmul128_small(capacity,o.lp,overflow);++needed;if(needed>o.k)return 0;if(overflow)break;}
 unsigned bits=wbits128(n),small=(bits+needed-1)/needed,shift=(small+1)/2;U budget=shift>=61?UINT64_MAX:U(8)<<shift;return budget<o.rho?budget:o.rho;}
}
