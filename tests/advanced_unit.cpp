#include "src/core.hpp"
#include "src/filter.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <random>
#include <cassert>
#include <iostream>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
struct R {std::vector<std::string> odd;};
static unsigned rank64(const std::vector<U>& a){U p[64]{};unsigned r=0;for(U x:a){for(unsigned j=0;j<64&&x;j++)if(x&(U(1)<<j)){if(!p[j]){p[j]=x;++r;break;}x^=p[j];}}return r;}
int main(){std::mt19937_64 rng(29);
 // Device compression preserves the congruence, not the unused original r.
 // Exercise both charts, prime powers, exceptional determinants and translations
 // against the original root equation rather than against another packed row.
 static_assert(sizeof(Entry)==32&&sizeof(DeviceEntry)==16&&sizeof(ExceptionEntry)==28);
 unsigned normal_entries=0,exception_entries=0;
 for(V m:{2u,4u,8u,9u,25u,49u,257u,65537u,4294967295u})for(V chart=0;chart<2;chart++)for(V trial=0;trial<100;trial++){
  V p=m==4||m==8?2:m==9||m==4294967295u?3:m==25?5:m==49?7:m;
  FBRoot z{p,m,V(rng()%m),chart};Tile t{I(rng()%31)-15,I(rng()%31)-15,I(rng()%31)-15,I(rng()%31)-15,I(rng()%61)-30,I(rng()%61)-30,15,11};
  bool ok=true;Entry original=make_entry(z,t,ok);assert(ok);ExceptionEntry exception(original);DeviceEntry packed(original,&exception);Entry e=packed.get(t);Entry fallback=DeviceEntry(z,original.weight).get(t);
  assert(e.p==original.p&&e.mod==original.mod&&e.weight==original.weight);
  (e.divisor==1&&e.step==e.mod?normal_entries:exception_entries)++;
  for(V pos=0;pos<t.w*t.h;pos++){auto c=point(t,pos);bool expected=chart?mod(c.b,m)==mul(z.r,mod(c.a,m),m):mod(c.a,m)==mul(z.r,mod(c.b,m),m);assert(hit(e,t,pos)==expected);assert(hit(original,t,pos)==expected);assert(hit(fallback,t,pos)==expected);}
 }
 assert(normal_entries&&exception_entries);
 for(int i=0;i<50000;i++){U a=rng(),b=rng(),n=rng()|1;if(n==1)n=3;if(i%17==0)n=UINT64_MAX;if(i%19==0)n=3;Big prod=Big(a)*b;assert(high_mul(a,b)==(prod>>64).convert_to<U>());Mont64 m(n);assert(m.dec(m.enc(a))==a%n);assert(m.dec(m.prod(m.enc(a),m.enc(b)))==(prod%n).convert_to<U>());assert(m.dec(m.pow(m.enc(a),V(b)))==powmod(a%n,V(b),n));}
 std::cout<<"50000 Montgomery/high-half differential tests OK\n";
 for(int i=0;i<50000;i++){V m=2+V(rng()%(UINT32_MAX-1)),w=1+V(rng()%std::min<V>(m-1,500)),h=1+V(rng()%300);SparseRows s{m,rng()%m,rng()%m,w,h};std::vector<V> ref;for(V y=0;y<h;y++)if((s.a*y+s.b)%m<w)ref.push_back(y);assert(sparse_prefix(s,h)==ref.size());V lo=0;for(U k=0;k<ref.size();k++){V y=sparse_select(s,k,lo);assert(y==ref[k]);lo=y+1;}V n=V(rng()%h);U sum=0;for(V j=0;j<n;j++)sum+=(s.a*j+s.b)/m;assert(floor_sum(n,m,s.a,s.b)==sum);}
 // Full pullback equivalence, including negative origins and sparse prime sizes.
 for(int i=0;i<10000;i++){V m=257+V(rng()%100000),w=1+V(rng()%32),h=64+V(rng()%128);Tile t{1,0,0,1,I(rng()%10000)-5000,I(rng()%10000)-5000,w,h};Entry e{m,m,0,1,m,V(rng()%m),1,V(rng()%m)};if(w>=m)continue;auto s=sparse_rows(e,t);std::vector<V> ref;for(V y=0;y<h;y++)if(row(e,t,y).count)ref.push_back(y);assert(sparse_prefix(s,h)==ref.size());for(U k=0;k<ref.size();k++)assert(sparse_select(s,k,0)==ref[k]);}
 std::cout<<"50000 sparse floor-sum + 10000 lattice pullback tests OK\n";
 // Franke-Kleinjung strip enumeration equals the row-by-row pullback.
 for(int i=0;i<20000;i++){V w=1+V(rng()%(i%3?64:2048)),m=w+V(rng()%(i%5?200000:4*w+1)),h=1+V(rng()%400);I lo=-I(rng()%w),j0=I(rng()%5);
  Tile t{1,0,0,1,lo,j0,w,h};Entry e{m,m,0,1,m,V(rng()%m),1,V(i%11?rng()%m:0)};if(i%13==0)e.slope=0;assert(fk_ok(e,t));
  std::vector<V> ref,got;for(V y=0;y<h;y++){Row r=row(e,t,y);for(V k=0;k<r.count;k++)ref.push_back(y*w+r.first+k*r.step);}
  FK f=fk_reduce(I(m),I(mul(e.slope,e.rowcoef,m)),I(w));assert(f.a0<=0&&f.a0>-I(w)||f.b0==0);assert(f.b0>=0&&f.b0<I(w)||f.a0==0);assert(f.a1>=0&&f.b1>=0);
  I x=-t.lo,y=-t.j0;while(y<0)fk_next(f,w,x,y);while(y<I(h)){assert(x>=0&&x<I(w));got.push_back(V(y)*w+V(x));fk_next(f,w,x,y);}
  assert(got==ref);}
 std::cout<<"20000 Franke-Kleinjung strip enumeration tests OK\n";
 bool stage2=false;for(U a:{101ULL,103ULL,107ULL,109ULL,113ULL,127ULL})for(U b:{131ULL,137ULL,139ULL,149ULL,151ULL})for(U sigma=6;sigma<40&&!stage2;sigma++){U n=a*b;if(!ecm(n,sigma,5)){U d=ecm(n,sigma,5,50);if(d>1&&d<n){assert(n%d==0);stage2=true;}}}assert(stage2);std::cout<<"ECM stage-2 continuation test OK\n";
 // Issue #5 (PERF-05): precomputed-schedule ecm_sched must match ecm() bit-for-bit.
 {auto make_sched=[](V b1,V b2){std::pair<std::vector<U>,std::vector<U>> sc;
   for(U p=2;p<=std::max(b1,b2);p++)if(prime(p)){if(p<=b1){U k=p;while(k<=b1/p)k*=p;sc.first.push_back(k);}else if(p<=b2)sc.second.push_back(p);}
   return sc;};
  for(auto [b1,b2]:std::vector<std::pair<V,V>>{{0,0},{1,0},{5,0},{5,50},{20,80}}){
   auto [p1,p2]=make_sched(b1,b2);
   for(U n:{91ULL,8051ULL,10403ULL,13231ULL,151*127ULL})for(U sigma:{6ULL,23ULL,40ULL}){
    U ref=ecm(n,sigma,b1,b2);
    U got=ecm_sched(n,sigma,p1.empty()?nullptr:p1.data(),V(p1.size()),p2.empty()?nullptr:p2.data(),V(p2.size()));
    assert(got==ref);
   }}
  std::cout<<"ECM precomputed-schedule equivalence test OK\n";}
 for(int t=0;t<1000;t++){unsigned n=1+rng()%64,c=1+rng()%64;std::vector<R> rs(n);std::vector<U> mat(n);for(unsigned i=0;i<n;i++)for(unsigned j=0;j<c;j++)if(rng()%7==0){rs[i].odd.push_back(std::to_string(j));mat[i]|=U(1)<<j;}auto deps=dependencies(rs,0,false);assert(deps.size()==n-rank64(mat));std::vector<U> dv;for(auto& ids:deps){U x=0,v=0;for(auto i:ids){assert(i<n);x^=mat[i];v^=U(1)<<i;}assert(x==0&&v);dv.push_back(v);}assert(rank64(dv)==deps.size());}
 std::cout<<"1000 sparse filtering / dependency rank and reconstruction tests OK\n";
}
