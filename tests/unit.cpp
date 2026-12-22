#include "../src/verify_helpers.hpp"
#include "../src/core.hpp"
#include "../src/verify_pool.hpp"
#include "../src/cofactor128.hpp"
#include "../src/word128.hpp"
#include <atomic>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <boost/multiprecision/cpp_int.hpp>
#include <iostream>
#include <random>
using namespace gnfs;
int main(){
 assert(tile_q(Tile{4000000001LL,4000000000LL,4000000000LL,3999999999LL,0,1,1,1})==1);
 {
  Options capped;assert(capped.mfb0==128&&capped.mfb1==128);capped.lp=U(1)<<25;
  Options automatic=capped;automatic.mfb0=automatic.mfb1=0;
  assert(cofactor_margin(capped)==cofactor_margin(automatic));
  Side impossible{};impossible.rem=U(1)<<51;classify(impossible,capped);assert(impossible.status==2);
 }
 std::mt19937_64 rng(42);
 for(int i=0;i<10000;i++){
  C128 mask=C128(0)-1,n=((C128(rng())<<64)|rng())&mask;n|=1;if(n<3)n=3;
  Mont128 m(n);C128 a=((C128(rng())<<64)|rng())%n,b=((C128(rng())<<64)|rng())%n;
  boost::multiprecision::cpp_int expected=(boost::multiprecision::cpp_int(a)*b)%n;
  assert(m.dec(m.prod(m.enc(a),m.enc(b)))==expected.convert_to<C128>());
  assert(m.prod(a,b)==m.reduce(C256(a)*b));
  assert(m.dec(m.enc(a))==a);C128 g,iv=cinv(a,n,g);assert(g==cgcd(a,n));
  if(g==1)assert(C128(C256(a)*iv%n)==1);
 }
 for(C128 n:{C128(0)-1,(C128(1)<<127)+1,(C128(1)<<127)-1,(C128(1)<<120)-1,(C128(1)<<119)+1,(C128(1)<<64)+1,C128(3)}){
  Mont128 m(n);C128 x=n-1;assert(m.prod(x,x)==m.reduce(C256(x)*x));assert(m.dec(m.prod(m.enc(x),m.enc(x)))==1);
 }
 {
  C128 p=2147483647,q=34359865769,n=p*q;Options o;o.lp=U(1)<<40;o.rho=1<<20;o.curves=4;o.ecm_b1=100;
  C128 d=factor128(n,1,o);assert(d>1&&d<n&&n%d==0);
  C128 prime89=(C128(1)<<89)-1;assert(probable_prime128(Mont128(prime89)));
  assert(!probable_prime128(Mont128(prime89*3)));
  bool failed=false;try{Mont128 bad(C128(1)<<127);}catch(const std::invalid_argument&){failed=true;}assert(failed);
 }
 for(int i=0;i<10000;i++){I a=I(rng());U n=rng()|1;boost::multiprecision::cpp_int expected=boost::multiprecision::cpp_int(a)%n;if(expected<0)expected+=n;assert(mod(a,n)==expected.convert_to<U>());}
 for(int i=0;i<10000;i++){U n=rng()|1;if(n==1)n=3;U a=rng()%n,b=rng()%n;assert(mul(a,b,n)==((boost::multiprecision::cpp_int(a)*b)%n).convert_to<U>());U g;U x=inv(a,n,g);assert(g==gcd(a,n));if(g==1)assert(mul(a,x,n)==1);}
 Poly f{{8,12,2,1},21};
 for(Tile t: {Tile{1,0,0,1,-32,1,64,13},Tile{2,0,1,1,-32,-3,64,13},Tile{5,2,0,1,-31,0,63,17}}){for(int s=0;s<2;s++)for(auto e:entries(f,t,s,40,1024))for(V i=0;i<t.w*t.h;i++){auto c=point(t,i);assert(hit(e,t,i)==(mod(c.a-I(e.r)*c.b,e.mod)==0));}}
 // Segmenting a row loses or duplicates no hit, at every boundary and step.
 for(V step:{1u,2u,3u,7u,64u,1000u})for(V first=0;first<70;first+=3)for(V w:{1u,63u,64u,65u,200u}){if(first>=w)continue;Row r{first,step,1+(w-1-first)/step};for(V seg:{1u,2u,7u,16u,64u,256u}){V seen=0;for(V x0=0;x0<w;x0+=seg){V x1=x0+seg<w?x0+seg:w;Row q=row_segment(r,x0,x1);for(V x=x0;x<x1;x++){bool want=x>=first&&(x-first)%step==0,got=q.count&&x-x0>=q.first&&(x-x0-q.first)%q.step==0&&(x-x0-q.first)/q.step<q.count;assert(want==got);}assert(!q.count||q.first+(q.count-1)*q.step<x1-x0);seen+=q.count;}assert(seen==r.count);}}
 Side s{};s.n=s.rem=2520;strip(s,2);strip(s,3);strip(s,5);assert(s.rem==7&&s.small==6);Options o;o.lp=100;classify(s,o);assert(s.status==1&&s.size==7);U n=1;for(V i=0;i<s.size;i++)n*=s.factors[i];assert(n==2520);
 for(U v:{91ULL,10403ULL,8051ULL,1022117ULL}){U d=0;for(U seed=1;seed<100&&!d;seed++)d=rho(v,seed,1000);assert(d>1&&d<v&&v%d==0);d=0;for(U seed=6;seed<100&&!d;seed++)d=ecm(v,seed,100);assert(d>1&&d<v&&v%d==0);}
 assert(prime(18446744073709551557ULL));assert(!prime(341550071728321ULL));assert(!prime(3825123056546413051ULL));
 // Reuse, shrink/grow, exception propagation and recovery of persistent workers.
 VerifyPool pool;
 for(size_t n:{size_t(0),size_t(1),size_t(300),size_t(70),size_t(2000),size_t(300)}){
  std::vector<unsigned> counts(n);pool.run(n,[&](size_t i){counts[i]++;});
  for(auto count:counts)assert(count==1);
 }
 bool caught=false;
 try{pool.run(300,[](size_t i){if(i==123)throw std::runtime_error("worker failure");});}
 catch(const std::runtime_error&){caught=true;}assert(caught);
 std::atomic<size_t> done{0};pool.run(300,[&](size_t){++done;});assert(done==300);
 // Issue #9 (PERF-09): bounded thread-local lattice cache + __int128/Big inverse mapping tests.
 {auto dummy_lat=[](U p,U rt,V w,V h,I j0,int skew){(void)w;(void)h;(void)j0;(void)skew;return Tile{I(p),I(rt),0,1,0,1,w,h};};
  U h0=dedup_cache_stats().hits.load(),m0=dedup_cache_stats().misses.load();
  Tile t1=cached_lattice(101,37,64,32,0,dummy_lat,4);
  Tile t2=cached_lattice(101,37,64,32,0,dummy_lat,4);
  assert(t1.a0==t2.a0&&t1.a1==t2.a1&&t1.b0==t2.b0&&t1.b1==t2.b1);
  assert(dedup_cache_stats().misses.load()==m0+1);
  assert(dedup_cache_stats().hits.load()==h0+1);
  // Exact membership: fast __int128 path vs known lattice points & extreme Big fallback.
  Tile u{101,3,0,1,-32,1,64,32};
  // i = -5, j = 7 => a = 101*(-5) + 3*7 = -484, b = 7 (inside [-32,32) x [1,32])
  assert(lattice_contains_point(u,-484,7,64,32,1));
  // i = 40 (outside [-32,32))
  assert(!lattice_contains_point(u,101*40+3*7,7,64,32,1));
  // Big fallback path (|v| >= 2^62)
  Tile bigu{I(1)<<62,1,0,1,-32,1,64,32};
  assert(lattice_contains_point(bigu,(I(1)<<62)+3,3,64,32,1));
  assert(!lattice_contains_point(bigu,(I(1)<<62)+3,33,64,32,1));}
 std::cout<<"unit tests OK\n";
}
