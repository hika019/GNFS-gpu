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
// abs homogeneous norm, with separate positive/negative accumulators.
// No cancellation or intermediate growth can overflow the host-proven bound.
HD inline bool wnorm(V* out,V* neg,V* temp,const V* co,const V* signs,V degree,V L,I a,I b){wz(out,L);wz(neg,L);for(V i=0;i<=degree;i++){wcopy(temp,co+U(i)*L,L);for(V j=0;j<i;j++)if(wmul(temp,mag(a),L))return false;for(V j=i;j<degree;j++)if(wmul(temp,mag(b),L))return false;bool minus=(signs[i]!=0)^((a<0)&&(i&1))^((b<0)&&((degree-i)&1));if(wadd(minus?neg:out,temp,L))return false;}if(wcmp(out,neg,L)<0){wsub(neg,out,L);wcopy(out,neg,L);}else wsub(out,neg,L);return true;}
}
