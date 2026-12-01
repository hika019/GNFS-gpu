#include "src/core.hpp"
#include "src/limbs.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <iostream>
#include <cassert>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
static Big read(const V* p,V n){Big x=0;while(n){x<<=32;x+=p[--n];}return x;}
static void write(V* p,V n,Big x){for(V i=0;i<n;i++){p[i]=(x&UINT32_MAX).convert_to<V>();x>>=32;}assert(x==0);}
static Big absb(Big x){return x<0?-x:x;}
int main(){std::mt19937_64 rng(28);
 for(int i=0;i<10000;i++){
   V n=1+rng()%64;std::vector<V>a(n),b(n);for(auto& x:a)x=V(rng());for(auto& x:b)x=V(rng());Big A=read(a.data(),n),B=read(b.data(),n),M=Big(1)<<(32*n);U m=i%2?rng():V(rng());
   auto c=a;bool ov=wmul(c.data(),m,n);assert(read(c.data(),n)==(A*m)%M);assert(ov==(A*m>=M));
   c=a;ov=wadd(c.data(),b.data(),n);assert(read(c.data(),n)==(A+B)%M);assert(ov==(A+B>=M));
   c=a;wsub(c.data(),b.data(),n);assert(read(c.data(),n)==(A-B+M)%M);
   V p=2+V(rng()%(UINT32_MAX-1));c=a;assert(wrem(c.data(),p,n)==(A%p).convert_to<V>());wdiv(c.data(),p,n);assert(read(c.data(),n)==A/p);
   U q=2+(rng()&U(INT64_MAX-2));if(i%5==0)q=INT64_MAX;c=a;
   assert(wrem64(c.data(),q,n)==(A%q).convert_to<U>());wdiv64(c.data(),q,n);assert(read(c.data(),n)==A/q);
 }
 for(int i=0;i<2500;i++){
   V d=1+rng()%13,n=40;I a=I(rng()%1000000)-500000,b=I(rng()%1000000)-500000;if(i%5==0){a=INT64_MIN;b=INT64_MAX;n=64;}
   std::vector<V> co((d+1)*n),sg(d+1),out(n),neg(n),tmp(n);std::vector<Big> cs(d+1);for(V j=0;j<=d;j++){Big x=0;for(V k=0;k<1+V(i%5);k++){x<<=64;x+=rng();}sg[j]=rng()%2;write(co.data()+j*n,n,x);cs[j]=sg[j]?-x:x;}
   Big ref=cs.back(),bp=1;for(V j=d;j--;){bp*=b;ref=ref*a+cs[j]*bp;}
   assert(wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,n,a,b));assert(read(out.data(),n)==absb(ref));
 }
 std::cout<<"10000 wide arithmetic + 2500 signed homogeneous norm tests OK\n";
}
