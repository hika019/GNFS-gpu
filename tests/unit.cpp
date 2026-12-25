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
  // Issue #11: Side-specific calibrated cofactor margin must not inflate the stricter side.
  Options asym{};asym.k=2;asym.lpb0=24;asym.lpb1=28;asym.mfb0=48;asym.mfb1=56;asym.slack=16;
  auto b0=side_margin_breakdown(asym,0),b1=side_margin_breakdown(asym,1);
  assert(b0.quantization_margin==32&&b0.fp_error_margin==16&&b0.uncounted_power_margin==80&&b0.slack==16);
  assert(b0.total()==side_cofactor_margin(asym,0)&&b1.total()==side_cofactor_margin(asym,1));
  assert(b0.total()<b1.total());
  assert(cofactor_margin(asym)==b1.total());
  // Exact ceiling of 64*ln(2)*mfb must be strictly <= 45*mfb for large mfb and >= floor(64*ln(2)*mfb).
  assert(mfb_weight_upper(56)>=U(64.0*std::log(2.0)*56.0)&&mfb_weight_upper(56)<=45ULL*56ULL);
  assert(mfb_weight_upper(112)>=U(64.0*std::log(2.0)*112.0)&&mfb_weight_upper(112)<45ULL*112ULL);
  // Tight mfb cap on side 0 only reduces side 0 margin, leaving side 1 untouched.
  Options tight0=asym;tight0.mfb0=36;
  assert(side_cofactor_margin(tight0,0)<side_cofactor_margin(asym,0));
  assert(side_cofactor_margin(tight0,1)==side_cofactor_margin(asym,1));
  // Issue #91: 32-bit fast fk_reduce matches 64-bit Euclidean reference and basis invariant at normal and boundary moduli.
  auto fk_reduce_ref64=[](I m,I R,I w){
   I a0=-m,a1=0,b0=R,b1=1;
   while(true){
    if(b0<w){if(b0>0){I k=(1-w-a0+b0-1)/b0;a0+=k*b0;a1+=k*b1;}break;}
    I k=(-a0)/b0;a0+=k*b0;a1+=k*b1;
    if(a0>-w){if(a0<0){I d=-a0,k2=(b0-w+d)/d;b0+=k2*a0;b1+=k2*a1;}break;}
    k=b0/(-a0);b0+=k*a0;b1+=k*a1;
   }
   return FK{a0,a1,b0,b1};
  };
  for(I m:{I(4099),I(262147),I(1000003),I(1073741823),I(1073741824),I(2147483647),I(3000000019LL)}){
   for(I w:{I(256),I(4096),I(8192)}){
    if(m<w)continue;
    for(I R:{I(0),I(1),I(w-1),I(w),I(m-1),I(m/3+7),I((m*7)/11)}){
     FK f=fk_reduce(m,R,w),ref=fk_reduce_ref64(m,R,w);
     assert(f.a0==ref.a0&&f.a1==ref.a1&&f.b0==ref.b0&&f.b1==ref.b1);
     if(f.a0<0&&f.b0>0){assert(-w<f.a0&&f.b0<w&&f.b0-f.a0>=w);}
     else{assert(f.a0<=0&&f.b0>=0&&f.b0-f.a0>=w);}
     assert(f.a1>=0&&f.b1>=0);
     assert(f.b0*f.a1-f.a0*f.b1==m);
     assert((f.a0-R*f.a1)%m==0&&(f.b0-R*f.b1)%m==0);
    }
   }
  }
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
 // Issue #5 (PERF-05): Stage-2 BSGS (D=60) + batched product GCD + localization fallback (64-bit & 128-bit).
 {
  auto make_sched=[](V b1,V b2){
   std::pair<std::vector<U>,std::vector<U>> sc;
   for(U p=2;p<=std::max(b1,b2);p++)if(prime(p)){
    if(p<=b1){U k=p;while(k<=b1/p)k*=p;sc.first.push_back(k);}
    else if(p<=b2)sc.second.push_back(p);
   }
   return sc;
  };
  // 1) 64-bit Stage-2 BSGS with primes <= 29 and > 29, plus ecm() == ecm_sched() equivalence.
  for(auto [b1,b2]:std::vector<std::pair<V,V>>{{5,50},{50,500},{100,2000}}){
   auto [p1,p2]=make_sched(b1,b2);
   for(U n:{91ULL,8051ULL,10403ULL,1000003ULL*1000033ULL}){
    for(U sigma:{6ULL,23ULL,40ULL}){
     U ref=ecm(n,sigma,b1,b2);
     U got=ecm_sched(n,sigma,p1.empty()?nullptr:p1.data(),V(p1.size()),p2.empty()?nullptr:p2.data(),V(p2.size()));
     assert(got==ref);
     if(got)assert(got>1&&got<n&&n%got==0);
    }
   }
  }
  // Verify Stage 2 actually finds factors missed by Stage 1 at both (50,500) and (100,2000).
  for(auto [b1,b2]:std::vector<std::pair<V,V>>{{50,500},{100,2000}}){
   auto [p1,p2]=make_sched(b1,b2);
   bool found=false;
   for(U a=10007;a<12000&&!found;a+=2){
    if(!prime(a))continue;
    U n=a*1000003ULL;
    for(U sigma=6;sigma<40&&!found;sigma++){
     if(ecm_sched(n,sigma,p1.data(),V(p1.size()),nullptr,0)!=0)continue;
     U d=ecm_sched(n,sigma,p1.data(),V(p1.size()),p2.data(),V(p2.size()));
     if(d>1&&d<n){assert(n%d==0);found=true;}
    }
   }
   assert(found);
  }
  // 2) 64-bit batch-GCD g == n localization fallback: two distinct primes both hit in the SAME <64-prime batch.
  {
   auto [p1,p2]=make_sched(50,300); // 47 primes in (50,300] -> single batch of <64 primes
   assert(p2.size()>0&&p2.size()<64);
   U qa=0,qb=0,qsig=0;
   for(U sigma=6;sigma<60&&!qb;sigma++){
    qa=qb=0;
    for(U p=1009;p<5000&&!qb;p+=2){
     if(!prime(p))continue;
     U test_n=p*1000000007ULL;
     if(ecm_sched(test_n,sigma,p1.data(),V(p1.size()),nullptr,0)!=0)continue;
     U d=ecm_sched(test_n,sigma,p1.data(),V(p1.size()),p2.data(),V(p2.size()));
     if(d==p){
      if(!qa)qa=p;
      else if(p!=qa){
       // Verify distinct Stage-2 primes split qa*p via localization fallback.
       U f=ecm_sched(qa*p,sigma,p1.data(),V(p1.size()),p2.data(),V(p2.size()));
       if(f==qa||f==p){qb=p;qsig=sigma;}
      }
     }
    }
   }
   assert(qa&&qb&&qsig);
   U d=ecm_sched(qa*qb,qsig,p1.data(),V(p1.size()),p2.data(),V(p2.size()));
   assert(d==qa||d==qb);
  }
  // 3) 128-bit wecm128 Stage-2 BSGS (B1=100, B2=1000) on 70..110-bit composites.
  {
   auto [p1,p2]=make_sched(100,1000);
   auto make_w128=[](boost::multiprecision::cpp_int v){
    return W128((v&((boost::multiprecision::cpp_int(1)<<64)-1)).convert_to<U>(),(v>>64).convert_to<U>());
   };
   // Use 55-bit, 75-bit, and 95-bit cofactors with ~16-bit primes -> 71-bit, 91-bit, and 111-bit composites.
   std::vector<boost::multiprecision::cpp_int> big_primes{
    (boost::multiprecision::cpp_int(1)<<55)+21,
    (boost::multiprecision::cpp_int(1)<<75)+31,
    (boost::multiprecision::cpp_int(1)<<95)+73
   };
   for(auto& bp:big_primes){
    while(!wprime128(WMont128(make_w128(bp))))bp+=2;
    bool found=false;
    for(U sp=65537;sp<70000&&!found;sp+=2){
     if(!prime(sp))continue;
     W128 nw=make_w128(bp*sp);
     assert(nw.hi!=0);
     WMont128 m(nw);
     for(U sigma=6;sigma<40&&!found;sigma++){
      if(wecm128(m,sigma,p1.data(),V(p1.size()),nullptr,0)!=W128())continue;
      W128 d=wecm128(m,sigma,p1.data(),V(p1.size()),p2.data(),V(p2.size()));
      if(d>W128(1)&&d<nw){
       W128 rem;wdiv128(nw,d,rem);assert(rem==W128());
       found=true;
      }
     }
    }
    assert(found);
   }
   // 4) 128-bit wecm128 batch-GCD g == n localization fallback (single <64-prime batch (100,450]).
   auto [p1b,p2b]=make_sched(100,450);
   assert(p2b.size()>0&&p2b.size()<64);
   U wa=0,wb=0,wsig=0;
   for(U sigma=6;sigma<60&&!wb;sigma++){
    wa=wb=0;
    for(U p=2003;p<8000&&!wb;p+=2){
     if(!prime(p))continue;
     WMont128 mt(W128(p*1000000007ULL));
     if(wecm128(mt,sigma,p1b.data(),V(p1b.size()),nullptr,0)!=W128())continue;
     W128 d=wecm128(mt,sigma,p1b.data(),V(p1b.size()),p2b.data(),V(p2b.size()));
     if(d==W128(p)){
      if(!wa)wa=p;
      else if(p!=wa){
       W128 f=wecm128(WMont128(W128(wa*p)),sigma,p1b.data(),V(p1b.size()),p2b.data(),V(p2b.size()));
       if(f==W128(wa)||f==W128(p)){wb=p;wsig=sigma;}
      }
     }
    }
   }
   assert(wa&&wb&&wsig);
   W128 fd=wecm128(WMont128(W128(wa*wb)),wsig,p1b.data(),V(p1b.size()),p2b.data(),V(p2b.size()));
   assert(fd==W128(wa)||fd==W128(wb));
  }
  // Issue #94 sentinel tests: fk_floor_div_fast, fk_jump_to exact parity with naive fk_next,
  // and fk_is_short short-vector straggler classification.
  {
   for(I m:{I(262147),I(1000003),I(5999993),I(1073741789)}){
    for(I q=-2000;q<=2000;q+=397){
     for(I r:{I(0),I(1),m/2,m-1}){
      I num=q*m+r;
      assert(fk_floor_div_fast(num,m)==q);
      assert(fk_floor_div(num,m)==q);
     }
    }
   }
   auto check_jump=[](I m,I R,V w,I lo,I j0,V y_lo){
    Tile t{1,0,0,1,lo,j0,w,4096};
    FK f=fk_reduce(m,R,I(w));
    I rx=-t.lo,ry=-t.j0;
    while(ry<I(y_lo))fk_next(f,I(w),rx,ry);
    I jx=0,jy=0;
    fk_jump_to(f,m,t,I(y_lo),jx,jy);
    assert(jx==rx&&jy==ry);
   };
   const V ws[]={128,4096,8192,16384};
   const I ms[]={262147,524287,1000003,3141593,5999993};
   for(V w:ws){
    for(I m:ms){
     for(I R:{I(1),I(2),I(w-1),I(w+1),I(m/3),I(m/2+7),I(m-1),I(m-3)}){
      for(I lo:{I(0),-I(w/2),-I(w)+1}){
       for(I j0:{I(0),I(1),I(2049),I(6145)}){
        for(V y_lo:{V(0),V(1),V(1024),V(3072)}){
         check_jump(m,R,w,lo,j0,y_lo);
        }
       }
      }
     }
    }
   }
   // Degenerate bases & short-vector predicate checks.
   assert(fk_is_short(FK{0,1,1,1},8192,1024,48));
   assert(fk_is_short(FK{-1,1,0,1},8192,1024,48));
   assert(fk_is_short(FK{-3,2,4000,200},8192,1024,48));   // short (-3,2) -> >48 diagonal hits
   assert(!fk_is_short(FK{-3000,150,5500,250},8192,1024,48)); // normal well-reduced basis
  }
 }
 std::cout<<"unit tests OK\n";
}
