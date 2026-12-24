#pragma once
// Shared by CPU tests and the NVRTC source. All arrays have L little-endian limbs.
namespace gnfs {
HD inline void wz(V* a,V L){for(V i=0;i<L;i++)a[i]=0;}
HD inline bool wzero(const V* a,V L){for(V i=0;i<L;i++)if(a[i])return false;return true;}
HD inline void wcopy(V* a,const V* b,V L){for(V i=0;i<L;i++)a[i]=b[i];}
HD inline int wcmp(const V* a,const V* b,V L){for(V i=L;i--;)if(a[i]!=b[i])return a[i]<b[i]?-1:1;return 0;}
HD inline bool wadd(V* a,const V* b,V L){U c=0;for(V i=0;i<L;i++){U t=U(a[i])+b[i]+c;a[i]=V(t);c=t>>32;}return c!=0;}
HD inline void wsub(V* a,const V* b,V L){U borrow=0;for(V i=0;i<L;i++){U x=a[i],y=U(b[i])+borrow;a[i]=V(x-y);borrow=x<y;}}
HD inline bool wmul(V* a,U m,V L){U carry=0;if(m<=UINT32_MAX){for(V i=0;i<L;i++){U x=U(a[i])*m+carry;a[i]=V(x);carry=x>>32;}return carry!=0;}for(V i=0;i<L;i++){U x=a[i];U lo=x*V(m)+(carry&UINT32_MAX);U hi=x*(m>>32)+(carry>>32)+(lo>>32);a[i]=V(lo);carry=hi;}return carry!=0;}
HD inline V wrem(const V* a,V p,V L){while(L&&!a[L-1])--L;U r=0;for(V i=L;i--;)r=((r<<32)|a[i])%p;return V(r);}
HD inline void wdiv(V* a,V p,V L){while(L&&!a[L-1])--L;U r=0;for(V i=L;i--;){U x=(r<<32)|a[i];a[i]=V(x/p);r=x%p;}}
// Bit division for a 64-bit special-q <= INT64_MAX. r<p keeps each doubling
// within uint64 even when the original norm spans many limbs.
HD inline U wrem64(const V* a,U p,V L){U r=0;for(V i=L;i--;)for(int j=31;j>=0;--j){r=(r<<1)|((a[i]>>j)&1);if(r>=p)r-=p;}return r;}
HD inline void wdiv64(V* a,U p,V L){U r=0;for(V i=L;i--;){V q=0;for(int j=31;j>=0;--j){r=(r<<1)|((a[i]>>j)&1);if(r>=p){r-=p;q|=V(1)<<j;}}a[i]=q;}}
HD inline U wfloorbits(const V* a,V L){for(V i=L;i--;)if(a[i]){V x=a[i];U k=0;while(x>>=1)++k;return U(i)*32+k;}return 0;}
// Signed-magnitude helpers for balanced block homogeneous norm evaluation.
// Uses only the three caller-provided V[L] buffers (out, neg, temp) with zero recursion.
HD inline bool wadd_signed(V* a,bool& sa,V* b,bool sb,V L){
 if(sa==sb){if(wadd(a,b,L))return false;if(sa&&wzero(a,L))sa=false;return true;}
 int c=wcmp(a,b,L);
 if(c<0){wsub(b,a,L);wcopy(a,b,L);sa=sb;}
 else if(c>0)wsub(a,b,L);
 else{wz(a,L);sa=false;}
 return true;
}
HD inline bool wmul_pow(V* a,U base,V exp,V L){
 if(!exp)return true;
 if(!base){wz(a,L);return true;}
 if(base==1)return true;
 if(exp>=2&&base<=UINT32_MAX){
  U sq=base*base;
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
  while(exp>=2){if(wmul(a,sq,L))return false;exp-=2;}
 }
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
 for(V i=0;i<exp;i++)if(wmul(a,base,L))return false;
 return true;
}
HD inline void wterm(V* dst,bool& sgn,const V* co,const V* signs,V degree,V L,V i,I a,I b){
 wcopy(dst,co+U(i)*L,L);
 sgn=(signs[i]!=0)^((a<0)&&((i&1)!=0))^((b<0)&&(((degree-i)&1)!=0));
}
// abs homogeneous norm via balanced signed-magnitude block evaluation.
// Every intermediate magnitude is bounded by max(sum_+ |term|, sum_- |term|) <= sum |term|,
// so no cancellation or intermediate growth can overflow the host-proven bound.
HD inline bool wnorm(V* out,V* neg,V* temp,const V* co,const V* signs,V degree,V L,I a,I b){
 if(degree==0){wcopy(out,co,L);return true;}
 U ma=mag(a),mb=mag(b);
 if(!ma||!mb){wcopy(out,co+(ma?U(degree)*L:0),L);return wmul_pow(out,ma?ma:mb,degree,L);}
 if(degree==1){
  bool s0=false,s1=false;
  wterm(out,s0,co,signs,1,L,0,a,b);
  wterm(temp,s1,co,signs,1,L,1,a,b);
  if((mb>1&&wmul(out,mb,L))||(ma>1&&wmul(temp,ma,L)))return false;
  return wadd_signed(out,s0,temp,s1,L);
 }
 bool so=false;
 V lo=0;
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
 while(lo<=degree){
  V rem=degree-lo+1;
  V w=(lo==0)?((rem==3||rem==6)?3u:2u):(lo==2&&rem>=5)?2u:((rem==2||rem==4||rem==5)?2u:3u);
  V* dst=lo?neg:out;
  bool sd=false;
  wterm(dst,sd,co,signs,degree,L,lo,a,b);
  V end=lo?w+1:w;
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
  for(V j=1;j<end;j++){
   bool merge=(j==w);
   V* lhs=merge?out:dst;
   bool sl=merge?so:sd;
   V* rhs=merge?neg:temp;
   bool sr=sd;
   if(!merge)wterm(rhs,sr,co,signs,degree,L,lo+j,a,b);
   if(!wmul_pow(lhs,mb,merge?w:1u,L))return false;
   if(!wmul_pow(rhs,ma,merge?lo:j,L))return false;
   if(!wadd_signed(lhs,sl,rhs,sr,L))return false;
   if(merge)so=sl;else sd=sl;
  }
  if(!lo)so=sd;
  lo+=w;
 }
 return true;
}
// Compile-time capacity-specialized norm evaluation (Issue #8 / PERF-08).
// All accesses to out/neg/temp use compile-time constant indices and never alias
// across buffers, allowing NVVM/ptxas to promote limb arrays into registers and
// eliminate local-memory spills while preserving exact overflow parity at L <= CAP.
template<V CAP> HD inline void wz_c(V* a){
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++)a[i]=0;
}
template<V CAP> HD inline bool wzero_c(const V* a){
 V acc=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++)acc|=a[i];
 return acc==0;
}
template<V CAP> HD inline void wcopy_c(V* a,const V* b){
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++)a[i]=b[i];
}
template<V CAP> HD inline void wload_c(V* dst,const V* src,V L){
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++)dst[i]=i<L?src[i]:0u;
}
template<V CAP> HD inline void wstore_c(V* dst,const V* src,V L){
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++)if(i<L)dst[i]=src[i];
}
template<V CAP> HD inline U wfloorbits_c(const V* a){
 V top=0,idx=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++){if(a[i]){top=a[i];idx=i;}}
 if(!top)return 0;
#ifdef GNFS_DEVICE
 return U(idx)*32+U(31-__clz(top));
#else
 U k=0;while(top>>=1)++k;return U(idx)*32+k;
#endif
}
template<V CAP> HD inline int wcmp_c(const V* a,const V* b){
 int res=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++){if(a[i]!=b[i])res=a[i]<b[i]?-1:1;}
 return res;
}
template<V CAP> HD inline bool wadd_c(V* a,const V* b,V L){
 U c=0;bool ov=false;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++){
  U t=U(a[i])+b[i]+c;
  a[i]=V(t);
  c=t>>32;
  if(i>=L&&a[i])ov=true;
 }
 return c!=0||ov;
}
template<V CAP> HD inline void wsub_c(V* a,const V* b){
 U borrow=0;
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++){
  U x=a[i],y=U(b[i])+borrow;
  a[i]=V(x-y);
  borrow=x<y;
 }
}
template<V CAP> HD inline bool wmul_c(V* a,U m,V L){
 U carry=0;bool ov=false;
 if(m<=UINT32_MAX){
#ifdef GNFS_DEVICE
#pragma unroll
#endif
  for(V i=0;i<CAP;i++){
   U x=U(a[i])*m+carry;
   a[i]=V(x);
   carry=x>>32;
   if(i>=L&&a[i])ov=true;
  }
  return carry!=0||ov;
 }
#ifdef GNFS_DEVICE
#pragma unroll
#endif
 for(V i=0;i<CAP;i++){
  U x=a[i];
  U lo=x*V(m)+(carry&UINT32_MAX);
  U hi=x*(m>>32)+(carry>>32)+(lo>>32);
  a[i]=V(lo);
  carry=hi;
  if(i>=L&&a[i])ov=true;
 }
 return carry!=0||ov;
}
template<V CAP> HD inline bool wadd_signed_c(V* a,bool& sa,V* b,bool sb,V L){
 if(sa==sb){if(wadd_c<CAP>(a,b,L))return false;if(sa&&wzero_c<CAP>(a))sa=false;return true;}
 int c=wcmp_c<CAP>(a,b);
 if(c<0){wsub_c<CAP>(b,a);wcopy_c<CAP>(a,b);sa=sb;}
 else if(c>0)wsub_c<CAP>(a,b);
 else{wz_c<CAP>(a);sa=false;}
 return true;
}
template<V CAP> HD inline bool wmul_pow_c(V* a,U base,V exp,V L){
 if(!exp)return true;
 if(!base){wz_c<CAP>(a);return true;}
 if(base==1)return true;
 if(exp>=2&&base<=UINT32_MAX){
  U sq=base*base;
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
  while(exp>=2){if(wmul_c<CAP>(a,sq,L))return false;exp-=2;}
 }
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
 for(V i=0;i<exp;i++)if(wmul_c<CAP>(a,base,L))return false;
 return true;
}
template<V CAP> HD inline void wterm_c(V* dst,bool& sgn,const V* co,const V* signs,V degree,V L,V i,I a,I b){
 wload_c<CAP>(dst,co+U(i)*L,L);
 sgn=(signs[i]!=0)^((a<0)&&((i&1)!=0))^((b<0)&&(((degree-i)&1)!=0));
}
template<V CAP> HD inline bool wnorm_cap(V* out,V* neg,V* temp,const V* co,const V* signs,V degree,V L,I a,I b){
 if(!L||L>CAP)return false;
 if(degree==0){wload_c<CAP>(out,co,L);return true;}
 U ma=mag(a),mb=mag(b);
 if(!ma||!mb){wload_c<CAP>(out,co+(ma?U(degree)*L:0),L);return wmul_pow_c<CAP>(out,ma?ma:mb,degree,L);}
 if(degree==1){
  bool s0=false,s1=false;
  wterm_c<CAP>(out,s0,co,signs,1,L,0,a,b);
  wterm_c<CAP>(temp,s1,co,signs,1,L,1,a,b);
  if((mb>1&&wmul_c<CAP>(out,mb,L))||(ma>1&&wmul_c<CAP>(temp,ma,L)))return false;
  return wadd_signed_c<CAP>(out,s0,temp,s1,L);
 }
 V rem0=degree+1;
 V w0=(rem0==3||rem0==6)?3u:2u;
 bool so=false;
 wterm_c<CAP>(out,so,co,signs,degree,L,0,a,b);
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
 for(V j=1;j<w0;j++){
  bool sr=false;
  wterm_c<CAP>(temp,sr,co,signs,degree,L,j,a,b);
  if(mb>1&&wmul_c<CAP>(out,mb,L))return false;
  if(!wmul_pow_c<CAP>(temp,ma,j,L))return false;
  if(!wadd_signed_c<CAP>(out,so,temp,sr,L))return false;
 }
 V lo=w0;
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
 while(lo<=degree){
  V rem=degree-lo+1;
  V w=(lo==2&&rem>=5)?2u:((rem==2||rem==4||rem==5)?2u:3u);
  bool sd=false;
  wterm_c<CAP>(neg,sd,co,signs,degree,L,lo,a,b);
#ifdef GNFS_DEVICE
#pragma unroll 1
#endif
  for(V j=1;j<w;j++){
   bool sr=false;
   wterm_c<CAP>(temp,sr,co,signs,degree,L,lo+j,a,b);
   if(mb>1&&wmul_c<CAP>(neg,mb,L))return false;
   if(!wmul_pow_c<CAP>(temp,ma,j,L))return false;
   if(!wadd_signed_c<CAP>(neg,sd,temp,sr,L))return false;
  }
  if(!wmul_pow_c<CAP>(out,mb,w,L))return false;
  if(!wmul_pow_c<CAP>(neg,ma,lo,L))return false;
  if(!wadd_signed_c<CAP>(out,so,neg,sd,L))return false;
  lo+=w;
 }
 return true;
}
}
