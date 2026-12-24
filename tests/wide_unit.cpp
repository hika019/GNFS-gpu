#include "src/core.hpp"
#include "src/limbs.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <utility>
#include <vector>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
static Big read(const V* p,V n){Big x=0;while(n){x<<=32;x+=p[--n];}return x;}
static void write(V* p,V n,Big x){for(V i=0;i<n;i++){p[i]=(x&UINT32_MAX).convert_to<V>();x>>=32;}assert(x==0);}
static Big absb(Big x){return x<0?-x:x;}
static Big ref_norm(const std::vector<Big>& cs,I a,I b){
 Big ref=cs.back(),bp=1;
 for(size_t j=cs.size()-1;j--;){bp*=b;ref=ref*a+cs[j]*bp;}
 return absb(ref);
}
static void check_wnorm(const std::vector<Big>& cs,V L,I a,I b){
 V d=V(cs.size()-1);
 std::vector<V> co((d+1)*L,0),sg(d+1,0),out(L,0xdeadbeefu),neg(L,0xdeadbeefu),tmp(L,0xdeadbeefu);
 for(V j=0;j<=d;j++){sg[j]=cs[j]<0?1u:0u;write(co.data()+U(j)*L,L,absb(cs[j]));}
 assert(wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,a,b));
 assert(read(out.data(),L)==ref_norm(cs,a,b));
}
static void test_signed_helpers(){
 // Direct unit tests of wadd_signed and wmul_pow
 {
  V a[2]={5,0},b[2]={3,0};bool sa=false;
  assert(wadd_signed(a,sa,b,false,2)&&!sa&&read(a,2)==8);
  b[0]=8;b[1]=0;
  assert(wadd_signed(a,sa,b,true,2)&&!sa&&read(a,2)==0); // exact cancellation -> +0
  b[0]=11;b[1]=0;
  assert(wadd_signed(a,sa,b,true,2)&&sa&&read(a,2)==11); // 0 + (-11) = -11
  b[0]=4;b[1]=0;
  assert(wadd_signed(a,sa,b,false,2)&&sa&&read(a,2)==7); // -11 + 4 = -7
  b[0]=20;b[1]=0;
  assert(wadd_signed(a,sa,b,false,2)&&!sa&&read(a,2)==13); // -7 + 20 = +13
  // Overflow when same sign
  a[0]=UINT32_MAX;a[1]=UINT32_MAX;sa=true;
  b[0]=1;b[1]=0;
  assert(!wadd_signed(a,sa,b,true,2));
  // No overflow when opposite signs at max value
  a[0]=UINT32_MAX;a[1]=UINT32_MAX;sa=true;
  b[0]=UINT32_MAX;b[1]=UINT32_MAX;
  assert(wadd_signed(a,sa,b,false,2)&&!sa&&read(a,2)==0);
 }
 {
  V a[2]={7,0};
  assert(wmul_pow(a,0,0,2)&&read(a,2)==7);
  assert(wmul_pow(a,1,10,2)&&read(a,2)==7);
  assert(wmul_pow(a,3,4,2)&&read(a,2)==7*81);
  assert(wmul_pow(a,0,3,2)&&read(a,2)==0);
  assert(wmul_pow(a,UINT64_MAX,100,2)&&read(a,2)==0); // zero stays zero without overflow
  a[0]=1;a[1]=0;
  assert(!wmul_pow(a,U(1)<<33,2,2)); // 2^66 overflows 2 limbs
 }
}
static void test_wnorm_degrees_and_edges(std::mt19937_64& rng){
 const std::pair<I,I> coords[]={
  {0,0},{0,1},{0,-1},{1,0},{-1,0},
  {0,7},{0,-7},{7,0},{-7,0},
  {1,1},{1,-1},{-1,1},{-1,-1},
  {3,5},{-3,5},{3,-5},{-3,-5},
  {1000003,-999983},{-999983,-1000003},
  {0,INT64_MIN},{INT64_MIN,0},{INT64_MIN,INT64_MIN},
  {INT64_MIN,INT64_MAX},{INT64_MAX,INT64_MIN},
  {(I(1)<<40)+7,-(I(1)<<40)-9}
 };
 for(V d=0;d<=10;d++){
  for(auto [a,b]:coords){
   V L=64;
   // All-zero coefficients
   check_wnorm(std::vector<Big>(d+1,0),L,a,b);
   // Single non-zero term at 0, middle, d
   for(V idx:std::vector<V>{0,d/2,d}){
    std::vector<Big> cs(d+1,0);
    cs[idx]=(idx&1)?Big(-123456789):Big(123456789);
    check_wnorm(cs,L,a,b);
   }
   // Dense signed multi-limb coefficients
   std::vector<Big> cs(d+1);
   for(V j=0;j<=d;j++){
    Big x=0;
    for(V k=0;k<3;k++){x<<=64;x+=rng();}
    cs[j]=(rng()&1)?-x:x;
   }
   check_wnorm(cs,L,a,b);
  }
 }
}
static void test_wnorm_cancellation(std::mt19937_64& rng){
 // Exact cancellation to 0 via (q*a - p*b)^d scaled by a multi-limb integer
 const std::pair<I,I> pairs[]={{1,1},{-1,1},{1,-1},{-1,-1},{3,5},{-7,11},{13,-17},{-19,-23},{(I(1)<<30)+3,-(I(1)<<30)-5}};
 for(V d=1;d<=8;d++){
  // Binomial coefficients C(d, k)
  std::vector<Big> binom(d+1,0);binom[0]=1;
  for(V i=1;i<=d;i++)for(V j=i;j>=1;j--)binom[j]+=binom[j-1];
  for(auto [p,q]:pairs){
   Big scale=(Big(rng())<<64)|Big(rng());
   if(scale==0)scale=1;
   std::vector<Big> cs(d+1);
   for(V i=0;i<=d;i++){
    Big term=scale*binom[i];
    for(V k=0;k<i;k++)term*=q;
    for(V k=i;k<d;k++)term*=(-p);
    cs[i]=term;
   }
   check_wnorm(cs,64,p,q);
   assert(ref_norm(cs,p,q)==0);
   check_wnorm(cs,64,-p,-q);
   assert(ref_norm(cs,-p,-q)==0);
   // Perturb one term so cancellation leaves an exact small non-zero residual
   cs[0]+=1;
   check_wnorm(cs,64,p,q);
   cs[0]-=1;cs[d]-=1;
   check_wnorm(cs,64,p,q);
  }
 }
 // Subtree-level exact cancellation for d=2..8:
 // Make adjacent pair (c_{lo}*b + c_{lo+1}*a) == 0 inside left or right subtrees.
 for(V d=2;d<=8;d++){
  I a=-13,b=17;
  for(V pair_lo=0;pair_lo<d;pair_lo++){
   std::vector<Big> cs(d+1,0);
   for(V j=0;j<=d;j++)cs[j]=(j&1?-Big(1):Big(1))*(Big(1000)+j*37);
   // Force cs[pair_lo]*b + cs[pair_lo+1]*a == 0
   Big s=(Big(rng())<<32)|Big(1);
   cs[pair_lo]=s*a;
   cs[pair_lo+1]=-s*b;
   check_wnorm(cs,40,a,b);
  }
  // Force entire polynomial to cancel across the top-level split (a2 = -1, b2 = 3)
  std::vector<Big> cs(d+1,0);
  V mid=d/2;
  I a2=-1,b2=3;
  Big left_val=0;
  for(V j=0;j<=mid;j++){
   cs[j]=(j&1?-Big(1):Big(1))*Big(10+j);
   Big t=cs[j];for(V k=0;k<j;k++)t*=a2;for(V k=j;k<d;k++)t*=b2;
   left_val+=t;
  }
  Big ad=1;for(V k=0;k<d;k++)ad*=a2;
  cs[d]=-left_val/ad;
  check_wnorm(cs,32,a2,b2);
  assert(ref_norm(cs,a2,b2)==0);
 }
}
static void test_wnorm_max_limbs(std::mt19937_64& rng){
 // Exercise L = 64 (2048-bit) with large multi-limb coefficients across d = 0..8
 for(V d=0;d<=8;d++){
  for(int trial=0;trial<10;trial++){
   I a=(trial==0)?INT64_MIN:(trial==1?INT64_MAX:I(rng()));
   I b=(trial==0)?INT64_MAX:(trial==1?INT64_MIN:I(rng()));
   // Max bits of |a|^i |b|^(d-i) is 63*d <= 504; choose ~1400-bit coefficients so sum < 2^2048
   std::vector<Big> cs(d+1);
   for(V j=0;j<=d;j++){
    Big x=0;
    for(V k=0;k<22;k++){x<<=64;x+=rng();}
    cs[j]=(rng()&1)?-x:x;
   }
   check_wnorm(cs,64,a,b);
  }
 }
}
static void test_wnorm_overflow_and_zero_immunity(){
 // 1. Tight fit vs exact overflow across d = 1..8
 for(V d=1;d<=8;d++){
  V L=2; // 64-bit capacity: max representable is 2^64 - 1
  Big M=Big(1)<<(32*L);
  // Overflow during wmul_pow on surviving term when a == 0 or b == 0
  {
   std::vector<V> co((d+1)*L,0),sg(d+1,0),out(L),neg(L),tmp(L);
   write(co.data(),L,M-1);
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,0,2));
   std::fill(co.begin(),co.end(),0);
   write(co.data()+U(d)*L,L,M-1);
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,2,0));
  }
  // Overflow during general evaluation (a = 2, b = 3, huge coefficients)
  {
   std::vector<V> co((d+1)*L,0),sg(d+1,0),out(L),neg(L),tmp(L);
   for(V j=0;j<=d;j++)write(co.data()+U(j)*L,L,Big(1)<<62);
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,2,3));
  }
  // Overflow specifically during top-level/loop subtree scaling (mb^w or ma^lo) for d >= 4
  if(d>=4){
   std::vector<V> co((d+1)*L,0),sg(d+1,0),out(L),neg(L),tmp(L);
   write(co.data(),L,Big(1)<<50); // fits in leaf & initial subtree, overflows when scaled by b^d
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,2,16));
   std::fill(co.begin(),co.end(),0);
   write(co.data()+U(d)*L,L,Big(1)<<50); // fits in block, overflows when scaled by a^lo
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,16,2));
  }
  // Overflow in wadd_signed (same sign sum >= 2^64, individual terms < 2^64)
  {
   std::vector<V> co((d+1)*L,0),sg(d+1,0),out(L),neg(L),tmp(L);
   write(co.data(),L,(Big(1)<<63));
   write(co.data()+U(d)*L,L,(Big(1)<<63));
   assert(!wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,L,1,1));
  }
  // Tight fit: same-sign sum == 2^64 - 1 succeeds
  {
   std::vector<Big> cs(d+1,0);
   cs[0]=Big(1)<<63;
   cs[d]=(Big(1)<<63)-1;
   check_wnorm(cs,L,1,1);
  }
  // Spurious overflow immunity when a == 0: huge non-surviving c_1..c_d MUST NOT overflow!
  {
   std::vector<Big> cs(d+1,M-1);
   cs[0]=-5; // only c_0 * b^d survives
   check_wnorm(cs,L,0,-3);
  }
  // Spurious overflow immunity when b == 0: huge non-surviving c_0..c_{d-1} MUST NOT overflow!
  {
   std::vector<Big> cs(d+1,M-1);
   cs[d]=5; // only c_d * a^d survives
   check_wnorm(cs,L,-3,0);
  }
  // a == 0, b == 0 with huge coefficients: norm == 0 for d >= 1, no overflow!
  {
   std::vector<Big> cs(d+1,M-1);
   check_wnorm(cs,L,0,0);
   assert(ref_norm(cs,0,0)==0);
  }
 }
 // d == 0 with max L=2 value and a == 0, b == 0
 {
  V L=2;Big M=Big(1)<<(32*L);
  check_wnorm({-(M-1)},L,0,0);
  check_wnorm({M-1},L,INT64_MIN,INT64_MIN);
 }
}
template<V CAP>
static void check_wnorm_cap_case(const std::vector<Big>& cs,V L,I a,I b){
 V d=V(cs.size()-1);
 std::vector<V> co((d+1)*L,0),sg(d+1,0),out_ref(L,0xdeadbeefu),neg_ref(L,0xdeadbeefu),tmp_ref(L,0xdeadbeefu);
 for(V j=0;j<=d;j++){sg[j]=cs[j]<0?1u:0u;write(co.data()+U(j)*L,L,absb(cs[j]));}
 bool ok_ref=wnorm(out_ref.data(),neg_ref.data(),tmp_ref.data(),co.data(),sg.data(),d,L,a,b);
 V out_c[CAP],neg_c[CAP],tmp_c[CAP];
 for(V i=0;i<CAP;i++){out_c[i]=0xdeadbeefu;neg_c[i]=0xdeadbeefu;tmp_c[i]=0xdeadbeefu;}
 bool ok_c=wnorm_cap<CAP>(out_c,neg_c,tmp_c,co.data(),sg.data(),d,L,a,b);
 assert(ok_c==ok_ref);
 if(ok_ref){
  for(V i=0;i<L;i++)assert(out_c[i]==out_ref[i]);
  for(V i=L;i<CAP;i++)assert(out_c[i]==0u);
  assert(read(out_c,L)==ref_norm(cs,a,b));
  assert(wzero_c<CAP>(out_c)==wzero(out_ref.data(),L));
  assert(wfloorbits_c<CAP>(out_c)==wfloorbits(out_ref.data(),L));
 }
}
template<V CAP>
static void test_wnorm_cap_for(std::mt19937_64& rng){
 // Reject out-of-range L
 {
  V co[CAP]={},sg[1]={0},out[CAP],neg[CAP],tmp[CAP];
  assert(!wnorm_cap<CAP>(out,neg,tmp,co,sg,0,0,1,1));
  assert(!wnorm_cap<CAP>(out,neg,tmp,co,sg,0,CAP+1,1,1));
 }
 // Direct overflow parity of wadd_c and wmul_c for EVERY L in 1..CAP
 for(V L=1;L<=CAP;L++){
  Big M=Big(1)<<(32*L);
  // wadd_c exact fit vs +1 overflow
  {
   V a[CAP]={},b[CAP]={};
   write(a,L,M-2);write(b,L,1);
   assert(!wadd_c<CAP>(a,b,L)&&read(a,L)==M-1);
   for(V i=L;i<CAP;i++)assert(a[i]==0u);
   assert(wadd_c<CAP>(a,b,L));
  }
  // wmul_c 32-bit and 64-bit multipliers (including carries into limb L and limb L+1)
  for(U mult:{U(2),U(UINT32_MAX),U(1)<<32,U(1)<<33,(U(1)<<63)|1,UINT64_MAX}){
   std::vector<V> ref(L,0);
   V a[CAP]={};
   Big val=M-1;
   write(ref.data(),L,val);write(a,L,val);
   assert(wmul_c<CAP>(a,mult,L)==wmul(ref.data(),mult,L));
   // High bit set in limb L-1
   val=Big(1)<<(32*L-1);
   wz_c<CAP>(a);write(ref.data(),L,val);write(a,L,val);
   assert(wmul_c<CAP>(a,mult,L)==wmul(ref.data(),mult,L));
   // Exact fit value: (M - 1) / mult
   val=(M-1)/Big(mult);
   wz_c<CAP>(a);write(ref.data(),L,val);write(a,L,val);
   bool ov_ref=wmul(ref.data(),mult,L);
   bool ov_c=wmul_c<CAP>(a,mult,L);
   assert(!ov_ref&&!ov_c);
   for(V i=0;i<L;i++)assert(a[i]==ref[i]);
   for(V i=L;i<CAP;i++)assert(a[i]==0u);
   // +1 causes overflow iff (val+1)*mult >= M
   Big val1=val+1;
   if(val1<M){
    wz_c<CAP>(a);write(ref.data(),L,val1);write(a,L,val1);
    assert(wmul_c<CAP>(a,mult,L)==wmul(ref.data(),mult,L));
   }
  }
  // wnorm_cap exact fit vs overflow across degrees 1..5 at this L
  for(V d=1;d<=5;d++){
   // Tight same-sign fit == M-1 vs overflow == M
   std::vector<Big> fit(d+1,0),ov(d+1,0);
   fit[0]=Big(1)<<(32*L-1);fit[d]=(Big(1)<<(32*L-1))-1;
   ov[0]=Big(1)<<(32*L-1);ov[d]=Big(1)<<(32*L-1);
   check_wnorm_cap_case<CAP>(fit,L,1,1);
   check_wnorm_cap_case<CAP>(ov,L,1,1);
   // Scaling overflow at (a=2, b=3), (a=0, b=2), (a=2, b=0)
   std::vector<Big> big_cs(d+1,M-1);
   check_wnorm_cap_case<CAP>(big_cs,L,0,2);
   check_wnorm_cap_case<CAP>(big_cs,L,2,0);
   check_wnorm_cap_case<CAP>(big_cs,L,2,3);
   // Zero immunity
   check_wnorm_cap_case<CAP>(big_cs,L,0,0);
   // Exact cancellation to zero with (a=1, b=1)
   std::vector<Big> cancel(d+1,0);
   cancel[0]=Big(1)<<(32*L-1);cancel[d]=-(Big(1)<<(32*L-1));
   check_wnorm_cap_case<CAP>(cancel,L,1,1);
   // Random polynomials & coordinates
   for(int trial=0;trial<12;trial++){
    I a=I(rng()%2000)-1000,b=I(rng()%2000)-1000;
    if(trial==0){a=0;b=-7;}else if(trial==1){a=-7;b=0;}
    else if(trial==2&&L>=4){a=INT64_MIN;b=INT64_MAX;}
    std::vector<Big> cs(d+1);
    V c_limbs=std::max<V>(1,L>2?L-2:1);
    for(V j=0;j<=d;j++){
     Big x=0;
     for(V k=0;k<c_limbs;k++){x<<=32;x+=V(rng());}
     if(trial%3==0)x%=M; // sometimes huge to trigger overflow parity
     else x>>=(d>1?d*4:2);
     cs[j]=(rng()&1)?-x:x;
    }
    check_wnorm_cap_case<CAP>(cs,L,a,b);
   }
  }
 }
 // Exact binomial cancellation to 0 for degrees 1..6
 for(V d=1;d<=6;d++){
  std::vector<Big> binom(d+1,0);binom[0]=1;
  for(V i=1;i<=d;i++)for(V j=i;j>=1;j--)binom[j]+=binom[j-1];
  I p=3,q=-5;
  std::vector<Big> cs(d+1);
  for(V i=0;i<=d;i++){
   Big term=binom[i];
   for(V k=0;k<i;k++)term*=q;
   for(V k=i;k<d;k++)term*=(-p);
   cs[i]=term;
  }
  check_wnorm_cap_case<CAP>(cs,CAP,p,q);
  assert(ref_norm(cs,p,q)==0);
 }
}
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
   V d=rng()%14,n=40;I a=I(rng()%1000000)-500000,b=I(rng()%1000000)-500000;if(i%5==0){a=INT64_MIN;b=INT64_MAX;n=64;}
   std::vector<V> co((d+1)*n),sg(d+1),out(n),neg(n),tmp(n);std::vector<Big> cs(d+1);for(V j=0;j<=d;j++){Big x=0;for(V k=0;k<1+V(i%5);k++){x<<=64;x+=rng();}sg[j]=rng()%2;write(co.data()+j*n,n,x);cs[j]=sg[j]?-x:x;}
   Big ref=ref_norm(cs,a,b);
   assert(wnorm(out.data(),neg.data(),tmp.data(),co.data(),sg.data(),d,n,a,b));assert(read(out.data(),n)==ref);
 }
 test_signed_helpers();
 test_wnorm_degrees_and_edges(rng);
 test_wnorm_cancellation(rng);
 test_wnorm_max_limbs(rng);
 test_wnorm_overflow_and_zero_immunity();
 test_wnorm_cap_for<4>(rng);
 test_wnorm_cap_for<8>(rng);
 test_wnorm_cap_for<16>(rng);
 std::cout<<"10000 wide arithmetic + 2500 random + sentinel/cancellation/overflow/max-limb/wnorm_cap<4,8,16> norm tests OK\n";
}
