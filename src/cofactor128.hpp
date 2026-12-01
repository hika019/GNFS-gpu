#pragma once
#include "core.hpp"
#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <vector>

namespace gnfs {
using C128=boost::multiprecision::uint128_t;
using C256=boost::multiprecision::uint256_t;
inline C128 cgcd(C128 a,C128 b){while(b){C128 t=a%b;a=b;b=t;}return a;}
// Full 128-bit odd moduli; preserve the 257th bit of Montgomery reduction.
// No division is performed by the inner Montgomery multiply.
struct Mont128 {
 C128 n,neg_inv,one,r2;
 explicit Mont128(C128 value):n(value){
  if(n<3||!(n&1))throw std::invalid_argument("Mont128 requires an odd 3..128-bit modulus");
  C128 x=1;for(int i=0;i<7;i++)x*=C128(2)-n*x;neg_inv=C128(0)-x;
  one=C128((C256(1)<<128)%n);r2=C128(C256(one)*one%n);
 }
 C128 reduce(C256 t)const{C128 m=C128(t)*neg_inv;C256 sum=t+C256(m)*n;bool carry=sum<t;C128 u=C128(sum>>128);return carry||u>=n?u-n:u;}
 C128 prod(C128 a,C128 b)const{
#if defined(__SIZEOF_INT128__)
  // Two-word CIOS reduction: eight native 64x64 products, with explicit carries.
  // The registered LLVM toolchains support this on Windows, Linux and ARM64.
  using D=unsigned __int128;U av[2]={U(a),U(a>>64)},bv[2]={U(b),U(b>>64)},nv[2]={U(n),U(n>>64)},t[5]={};
  for(unsigned i=0;i<2;i++){U carry=0;for(unsigned j=0;j<2;j++){D x=D(av[i])*bv[j]+t[i+j]+carry;t[i+j]=U(x);carry=U(x>>64);}t[i+2]=carry;}
  for(unsigned i=0;i<2;i++){U m=t[i]*U(neg_inv),carry=0;for(unsigned j=0;j<2;j++){D x=D(m)*nv[j]+t[i+j]+carry;t[i+j]=U(x);carry=U(x>>64);}
   for(unsigned j=i+2;carry&&j<5;j++){D x=D(t[j])+carry;t[j]=U(x);carry=U(x>>64);}}
  C128 r=(C128(t[3])<<64)|t[2];return t[4]||r>=n?r-n:r;
#else
  return reduce(C256(a)*b);
#endif
 }
 C128 enc(C128 a)const{return prod(a%n,r2);}
 C128 dec(C128 a)const{return prod(a,1);}
 C128 plus(C128 a,C128 b)const{C128 r=a+b;return r<a||r>=n?r-n:r;}
 C128 minus(C128 a,C128 b)const{return a>=b?a-b:n-(b-a);}
 C128 pow(C128 a,C128 e)const{C128 r=one;while(e){if(e&1)r=prod(r,a);e>>=1;if(e)a=prod(a,a);}return r;}
};
inline bool probable_prime128(const Mont128& m){
 if(m.n<=UINT64_MAX)return prime(m.n.convert_to<U>());
 C128 d=m.n-1;unsigned s=0;while(!(d&1)){d>>=1;++s;}
 // A probable-prime result only rejects an oversized residual. Published
 // factors always fit uint64 and pass deterministic primality verification.
 for(U a:{2,3,5,7,11,13,17,19,23,29,31,37}){
  C128 x=m.pow(m.enc(a),d);if(x==m.one||x==m.n-m.one)continue;
  bool passed=false;for(unsigned j=1;j<s;j++){x=m.prod(x,x);if(x==m.n-m.one){passed=true;break;}}
  if(!passed)return false;
 }
 return true;
}
inline C128 brent128(const Mont128& m,U seed,U budget){
 C128 c=m.enc(seed+1),y=m.enc(seed+2),x=y,ys=y,q=m.one,g=1;U r=1,used=0;
 while(g==1&&used<budget){x=y;for(U i=0;i<r&&used<budget;i++,used++)y=m.plus(m.prod(y,y),c);
  for(U k=0;k<r&&g==1&&used<budget;){ys=y;U count=std::min<U>(64,r-k);q=m.one;
   for(U i=0;i<count&&used<budget;i++,used++){y=m.plus(m.prod(y,y),c);q=m.prod(q,x>y?x-y:y-x);}
   g=cgcd(q,m.n);k+=count;
  }r*=2;
 }
 if(g==m.n){for(unsigned i=0;i<64;i++){ys=m.plus(m.prod(ys,ys),c);g=cgcd(x>ys?x-ys:ys-x,m.n);if(g!=1)break;}}
 return g>1&&g<m.n?g:C128(0);
}
struct CXZ{C128 x,z;};
inline CXZ cdbl(CXZ p,C128 a,const Mont128& m){C128 u=m.plus(p.x,p.z),v=m.minus(p.x,p.z);u=m.prod(u,u);v=m.prod(v,v);C128 d=m.minus(u,v);return {m.prod(u,v),m.prod(d,m.plus(v,m.prod(a,d)))};}
inline CXZ cadd(CXZ p,CXZ q,CXZ d,const Mont128& m){C128 a=m.prod(m.plus(p.x,p.z),m.minus(q.x,q.z)),b=m.prod(m.minus(p.x,p.z),m.plus(q.x,q.z)),s=m.plus(a,b),t=m.minus(a,b);return {m.prod(d.z,m.prod(s,s)),m.prod(d.x,m.prod(t,t))};}
inline CXZ cladder(CXZ p,U k,C128 a,const Mont128& m){CXZ x=p,y=cdbl(p,a,m);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){CXZ z=cadd(x,y,p,m);if(k&(U(1)<<bit)){x=z;y=cdbl(y,a,m);}else{y=z;x=cdbl(x,a,m);}}return x;}
inline C128 cinv(C128 a,C128 n,C128& g){C128 r=n,t=a%n,x=0,y=1;while(t){C128 q=r/t,z=r%t;r=t;t=z;C128 product=C128(C256(q)*y%n);C128 next=x>=product?x-product:n-(product-x);x=y;y=next;}g=r;return x;}
inline const std::vector<U>& curve_powers(V B){
 thread_local V saved=0;thread_local std::vector<U> values;
 if(saved!=B){values.clear();for(U p=2;p<=B;p++)if(prime(p)){U k=p;while(k<=B/p)k*=p;values.push_back(k);}saved=B;}
 return values;
}
inline C128 ecm128(const Mont128& m,U sigma,V B,V B2=0){
 C128 s=m.enc(sigma),u=m.minus(m.prod(s,s),m.enc(5)),v=m.prod(m.enc(4),s);
 CXZ p{m.prod(m.prod(u,u),u),m.prod(m.prod(v,v),v)};
 C128 t=m.minus(v,u),num=m.prod(m.prod(m.prod(t,t),t),m.plus(m.prod(m.enc(3),u),v)),den=m.prod(m.enc(16),m.prod(p.x,v)),g;
 C128 inverse=cinv(m.dec(den),m.n,g);if(g>1)return g<m.n?g:C128(0);
 C128 a=m.prod(num,m.enc(inverse));for(U k:curve_powers(B))p=cladder(p,k,a,m);
 g=cgcd(p.z,m.n);if(g>1)return g<m.n?g:C128(0);
 for(U q=U(B)+1;q<=B2;q++)if(prime(q)){CXZ x=cladder(p,q,a,m);g=cgcd(x.z,m.n);if(g>1&&g<m.n)return g;}
 return 0;
}
inline C128 factor128(C128 n,U seed,const Options& o){
 if(!(n&1))return 2;Mont128 m(n);if(probable_prime128(m))return 0;
 C256 capacity=o.lp;unsigned needed=1;while(capacity<n&&needed<=o.k){capacity*=o.lp;++needed;}
 if(needed>o.k)return 0;
 for(V j=0;j<o.curves;j++){C128 d=ecm128(m,6+seed%100000+17*U(j),o.ecm_b1,o.ecm_b2);if(d)return d;}
 unsigned bits=boost::multiprecision::msb(n)+1,small_bits=(bits+needed-1)/needed;
 U budget=std::min<U>(o.rho,U(8)<<((small_bits+1)/2));
 for(V j=0;j<4;j++){C128 d=brent128(m,seed+2*U(j),budget);if(d)return d;}
 return 0;
}
}
