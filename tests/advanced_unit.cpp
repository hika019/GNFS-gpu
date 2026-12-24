#include "src/core.hpp"
#include "src/fb_cache.hpp"
#include "src/filter.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <cassert>
#include <iostream>
#include <sstream>
#include <unordered_set>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
struct R {std::vector<std::string> odd;};
struct RKey {std::vector<FactorKey> odd;};
static unsigned rank64(const std::vector<U>& a){U p[64]{};unsigned r=0;for(U x:a){for(unsigned j=0;j<64&&x;j++)if(x&(U(1)<<j)){if(!p[j]){p[j]=x;++r;break;}x^=p[j];}}return r;}
static size_t floor_log2_sz(size_t n){size_t k=0;while(n>1){n>>=1;++k;}return k;}
struct TrackedVal{
 static inline size_t live=0;
 static inline size_t peak=0;
 U val=1;
 static void reset(){live=0;peak=0;}
 static void bump(){++live;if(live>peak)peak=live;}
 TrackedVal():val(1){bump();}
 explicit TrackedVal(U v):val(v){bump();}
 TrackedVal(const TrackedVal& o):val(o.val){bump();}
 TrackedVal(TrackedVal&& o)noexcept:val(o.val){o.val=0;bump();}
 TrackedVal& operator=(const TrackedVal& o)=default;
 TrackedVal& operator=(TrackedVal&& o)noexcept{val=o.val;o.val=0;return *this;}
 ~TrackedVal(){--live;}
};
template<class T,class Mul>static T ref_balanced_product(std::vector<T> a,T identity,Mul mul){if(a.empty())return identity;while(a.size()>1){size_t j=0;for(size_t i=0;i+1<a.size();i+=2,j++){T x=mul(a[i],a[i+1]);a[j]=std::move(x);}if(a.size()&1){if(j!=a.size()-1)a[j]=std::move(a.back());j++;}a.resize(j);}return std::move(a.front());}
static void test_fb_cache(){
 // RFC 6234 SHA-256 test vectors.
 assert(hex_digest(sha256_bytes("",0))=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
 assert(hex_digest(sha256_bytes("abc",3))=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
 const std::string vec56="abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
 assert(hex_digest(sha256_bytes(vec56.data(),vec56.size()))=="248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

 namespace fs=std::filesystem;
 auto ns=std::chrono::steady_clock::now().time_since_epoch().count();
 fs::path dir=fs::temp_directory_path()/("gnfs_fb_cache_unit_"+std::to_string(ns));
 struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} cleanup{dir};

 std::array<std::vector<FBRoot>,2> expected;
 for(V i=0;i<100;i++)expected[0].push_back(FBRoot{2+i*2+1,2+i*2+1,(i*7)%(2+i*2+1),i%11==0?1u:0u});
 for(V i=0;i<150;i++){V p=3+i*2;V m=(i%5==0)?p*p:p;expected[1].push_back(FBRoot{p,m,(i*13+1)%m,i%17==0?1u:0u});}

 const V B=1000,powerlimit=4096;
 const std::vector<std::string> coeffs{"-5","3","-1","5"};
 const auto key=fb_cache_key(3,"-13","2",coeffs,B,powerlimit);

 // Missing cache returns Miss and empty output.
 std::array<std::vector<FBRoot>,2> loaded;
 assert(load_fb_cache(dir,key,B,powerlimit,loaded)==FbCacheStatus::Miss);
 assert(loaded[0].empty()&&loaded[1].empty());

 // Roundtrip save + load produces bit-identical roots and exact FNV-1a hashes.
 assert(save_fb_cache(dir,key,B,powerlimit,expected));
 assert(load_fb_cache(dir,key,B,powerlimit,loaded)==FbCacheStatus::Hit);
 assert(loaded[0].size()==expected[0].size()&&loaded[1].size()==expected[1].size());
 for(int s=0;s<2;s++){
  assert(fb_roots_hash(loaded[s])==fb_roots_hash(expected[s]));
  for(size_t i=0;i<expected[s].size();i++){
   assert(loaded[s][i].p==expected[s][i].p&&loaded[s][i].mod==expected[s][i].mod&&
          loaded[s][i].r==expected[s][i].r&&loaded[s][i].projective==expected[s][i].projective);
  }
 }

 const fs::path cache_file=fb_cache_path(dir,key);
 std::string orig_bytes;
 {std::ifstream in(cache_file,std::ios::binary);orig_bytes.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());}
 assert(orig_bytes.size()==fb_cache_detail::kHeaderBytes+(expected[0].size()+expected[1].size())*16);

 auto expect_corrupt=[&](const std::string& bad){
  {std::ofstream out(cache_file,std::ios::binary|std::ios::trunc);out.write(bad.data(),static_cast<std::streamsize>(bad.size()));}
  loaded[0]={FBRoot{2,2,0,0}};loaded[1]={FBRoot{3,3,1,0}};
  assert(load_fb_cache(dir,key,B,powerlimit,loaded)==FbCacheStatus::Corrupt);
  assert(loaded[0].empty()&&loaded[1].empty());
 };

 // (a) flipped byte in payload
 {std::string bad=orig_bytes;bad.back()^=char(0x01);expect_corrupt(bad);}
 // (b) flipped byte in header (hash field and key field)
 {std::string bad=orig_bytes;bad[72]^=char(0x01);expect_corrupt(bad);}
 {std::string bad=orig_bytes;bad[20]^=char(0x80);expect_corrupt(bad);}
 // (c) truncated file (payload truncated & header truncated)
 {expect_corrupt(orig_bytes.substr(0,orig_bytes.size()-1));}
 {expect_corrupt(orig_bytes.substr(0,64));}
 // (d) trailing garbage byte
 {expect_corrupt(orig_bytes+std::string(1,'\x42'));}
 // (e) wrong magic
 {std::string bad=orig_bytes;bad[0]='X';expect_corrupt(bad);}
 // (f) wrong format version
 {std::string bad=orig_bytes;bad[8]=char(2);expect_corrupt(bad);}

 // Re-saving over corrupt cache restores clean Hit.
 assert(save_fb_cache(dir,key,B,powerlimit,expected));
 assert(load_fb_cache(dir,key,B,powerlimit,loaded)==FbCacheStatus::Hit);

 // Config mismatch detection: B, powerlimit, polynomial coefficient, g0/g1, degree.
 const auto key_b=fb_cache_key(3,"-13","2",coeffs,B+1,powerlimit);
 const auto key_pw=fb_cache_key(3,"-13","2",coeffs,B,powerlimit*2);
 const auto key_poly=fb_cache_key(3,"-13","2",{"-5","3","-1","7"},B,powerlimit);
 const auto key_g0=fb_cache_key(3,"-14","2",coeffs,B,powerlimit);
 const auto key_deg=fb_cache_key(4,"-13","2",{"-5","3","-1","5","1"},B,powerlimit);
 assert(key_b!=key&&key_pw!=key&&key_poly!=key&&key_g0!=key&&key_deg!=key);
 assert(load_fb_cache(dir,key_b,B+1,powerlimit,loaded)==FbCacheStatus::Miss);
 assert(load_fb_cache(dir,key_pw,B,powerlimit*2,loaded)==FbCacheStatus::Miss);
 assert(load_fb_cache(dir,key_poly,B,powerlimit,loaded)==FbCacheStatus::Miss);
 // Even if queried with the old key file, mismatched B or powerlimit fails header validation.
 assert(load_fb_cache(dir,key,B+1,powerlimit,loaded)==FbCacheStatus::Corrupt);
 assert(load_fb_cache(dir,key,B,powerlimit*2,loaded)==FbCacheStatus::Corrupt);
 std::cout<<"Factor-base cache roundtrip, corruption, and config mismatch tests OK\n";
}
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
 // Issue #22 (MEM-10): FactorKey uniqueness, ordering, hashing, checkpoint round-trip, and typed dependencies().
 {
  std::vector<FactorKey> keys{
   FactorKey{2,0,0},FactorKey{3,0,0},FactorKey{UINT64_MAX,0,0},
   FactorKey{2,0,1},FactorKey{2,1,1},FactorKey{1000000007ULL,123456789ULL,1},FactorKey{UINT64_MAX,UINT64_MAX-1,1},
   FactorKey{0,0,2},FactorKey{1,0,2},
   FactorKey{0,0,3},FactorKey{15,0,3},
   FactorKey{0,0,4}
  };
  std::unordered_set<FactorKey,FactorKeyHash> kset;
  for(const auto& k:keys){
   assert(kset.insert(k).second);
   std::ostringstream os;os<<k;
   FactorKey parsed{};
   assert(parse_factor_key(os.str(),parsed)&&parsed==k);
  }
  assert(kset.size()==keys.size());
  for(size_t i=0;i<keys.size();i++)for(size_t j=i+1;j<keys.size();j++){
   assert(keys[i]!=keys[j]);
   assert(keys[i]<keys[j]&&!(keys[j]<keys[i]));
  }
  FactorKey bad{};
  for(const char* s:{"","1:2","1:2:3:4","256:1:0","1:abc:0","1:18446744073709551616:0",":1:0","0::0","0:1:"}){
   assert(!parse_factor_key(s,bad));
  }
  for(int t=0;t<1000;t++){
   unsigned n=1+rng()%64,c=1+rng()%64;
   std::vector<FactorKey> col_keys(c);
   for(unsigned j=0;j<c;j++){
    uint8_t kind=uint8_t(j%5);
    U p=kind==0?(U(j)+2):kind==1?((U(1)<<33)+j*2+1):U(j);
    U root=kind==1?(U(j)*1315423911ULL):0;
    col_keys[j]=FactorKey{p,root,kind};
   }
   std::vector<RKey> rs(n);std::vector<U> mat(n);
   for(unsigned i=0;i<n;i++)for(unsigned j=0;j<c;j++)if(rng()%7==0){rs[i].odd.push_back(col_keys[j]);mat[i]|=U(1)<<j;}
   auto deps=dependencies(rs,0,false);
   assert(deps.size()==n-rank64(mat));
   std::vector<U> dv;
   for(auto& ids:deps){
    assert(std::is_sorted(ids.begin(),ids.end())&&std::adjacent_find(ids.begin(),ids.end())==ids.end());
    U x=0,v=0;
    for(auto i:ids){assert(i<n);x^=mat[i];v^=U(1)<<i;}
    assert(x==0&&v);
    dv.push_back(v);
   }
   assert(rank64(dv)==deps.size());
  }
  // Larger sparse matrix exercising dense columns (>64), singleton cascades, degree-2 chains, and multi-dependency DAG expansion.
  {
   const size_t nrows=360,ncols=260;
   std::vector<RKey> rs(nrows);
   // Dense columns (kind=3, 0..7): ~50% density (~180 rows each > kSmallDeg=64).
   for(size_t i=0;i<nrows;i++){
    for(size_t c=0;c<8;c++)if(rng()%2==0)rs[i].odd.push_back(FactorKey{U(c),0,3});
    // Sparse random columns (kind=1, 8..180)
    for(size_t k=0;k<4;k++){size_t c=8+rng()%172;rs[i].odd.push_back(FactorKey{U(c),U(c)*7+3,1});}
   }
   // Singleton cascade rows (rows 0..19 get unique singleton columns 200..219)
   for(size_t i=0;i<20;i++)rs[i].odd.push_back(FactorKey{U(200+i),0,0});
   // Degree-2 merge chain across rows 20..59 using columns 220..258
   for(size_t k=0;k<39;k++){
    FactorKey ck{U(220+k),U(k),1};
    rs[20+k].odd.push_back(ck);
    rs[21+k].odd.push_back(ck);
   }
   // Canonicalize each row (sorted unique mod 2)
   for(auto& r:rs){
    std::sort(r.odd.begin(),r.odd.end());
    size_t out=0;for(size_t a=0;a<r.odd.size();){size_t b=a+1;while(b<r.odd.size()&&r.odd[b]==r.odd[a])++b;if((b-a)&1)r.odd[out++]=r.odd[a];a=b;}
    r.odd.resize(out);
   }
   auto deps=dependencies(rs,0,false);
   assert(deps.size()>=nrows-ncols);
   for(const auto& ids:deps){
    assert(!ids.empty()&&std::is_sorted(ids.begin(),ids.end())&&std::adjacent_find(ids.begin(),ids.end())==ids.end());
    std::unordered_set<FactorKey,FactorKeyHash> parity;
    for(size_t idx:ids){
     assert(idx<nrows);
     for(const auto& k:rs[idx].odd){auto [it,ins]=parity.insert(k);if(!ins)parity.erase(it);}
    }
    assert(parity.empty());
   }
   // Verify dependencies are linearly independent over GF(2) (full nullspace dimension).
   std::vector<std::vector<size_t>> piv(nrows);
   size_t dep_rank=0;
   for(auto d:deps){
    while(!d.empty()){
     auto& p=piv[d.front()];
     if(p.empty()){p=std::move(d);++dep_rank;break;}
     d=sx(d,p);
    }
   }
   assert(dep_rank==deps.size());
  }
  std::cout<<"1000 FactorKey sparse filtering + large matrix DAG expansion tests OK\n";
 }
 // Issue #22 (MEM-10): CarryProduct exact equivalence (Big, non-commutative 2x2 matrix, polynomial) and O(log r) peak live objects.
 {
  using Mat2=std::array<Big,4>;
  auto mat_mul=[](const Mat2& a,const Mat2& b)->Mat2{
   return {a[0]*b[0]+a[1]*b[2],a[0]*b[1]+a[1]*b[3],a[2]*b[0]+a[3]*b[2],a[2]*b[1]+a[3]*b[3]};
  };
  const Mat2 mat_id{1,0,0,1};
  using Poly3=std::array<Big,3>; // mod x^3 - 2
  auto poly_mul=[](const Poly3& a,const Poly3& b)->Poly3{
   Big c0=a[0]*b[0],c1=a[0]*b[1]+a[1]*b[0],c2=a[0]*b[2]+a[1]*b[1]+a[2]*b[0],c3=a[1]*b[2]+a[2]*b[1],c4=a[2]*b[2];
   return {c0+2*c3,c1+2*c4,c2};
  };
  const Poly3 poly_id{1,0,0};
  auto big_mul=[](const Big& a,const Big& b)->Big{return a*b;};
  for(size_t r:{size_t(0),size_t(1),size_t(2),size_t(3),size_t(7),size_t(8),size_t(9),size_t(15),size_t(16),size_t(17),size_t(100)}){
   std::vector<Big> bs;std::vector<Mat2> ms;std::vector<Poly3> ps;
   Big naive_big=1;Mat2 naive_mat=mat_id;Poly3 naive_poly=poly_id;
   CarryProduct<Big,decltype(big_mul)> cp_big(big_mul);
   CarryProduct<Mat2,decltype(mat_mul)> cp_mat(mat_mul);
   CarryProduct<Poly3,decltype(poly_mul)> cp_poly(poly_mul);
   for(size_t i=0;i<r;i++){
    Big bv=Big(int64_t(rng()%200001)-100000);if(bv==0)bv=7;
    bs.push_back(bv);naive_big*=bv;cp_big.push(bv);
    Mat2 mv{Big(int(rng()%11)-5),Big(int(rng()%11)-5),Big(int(rng()%11)-5),Big(int(rng()%11)-5)};
    ms.push_back(mv);naive_mat=mat_mul(naive_mat,mv);cp_mat.push(mv);
    Poly3 pv{Big(int(rng()%19)-9),Big(int(rng()%19)-9),Big(int(rng()%19)-9)};
    ps.push_back(pv);naive_poly=poly_mul(naive_poly,pv);cp_poly.push(pv);
    assert(cp_big.live_slots()<=floor_log2_sz(i+1)+1);
    assert(cp_mat.live_slots()<=floor_log2_sz(i+1)+1);
    assert(cp_poly.live_slots()<=floor_log2_sz(i+1)+1);
   }
   Big got_big=cp_big.finish_or([](){return Big(1);});
   Mat2 got_mat=cp_mat.finish_or([&](){return mat_id;});
   Poly3 got_poly=cp_poly.finish_or([&](){return poly_id;});
   assert(got_big==naive_big&&got_big==ref_balanced_product(bs,Big(1),big_mul));
   assert(got_mat==naive_mat&&got_mat==ref_balanced_product(ms,mat_id,mat_mul));
   assert(got_poly==naive_poly&&got_poly==ref_balanced_product(ps,poly_id,poly_mul));
   // Peak live object bound test: <= floor(log2(r)) + 2 for r >= 1.
   TrackedVal::reset();
   U expected_mod=1;
   {
    auto tv_mul=[](const TrackedVal& a,const TrackedVal& b){return TrackedVal((a.val*b.val)%1000000007ULL);};
    CarryProduct<TrackedVal,decltype(tv_mul)> cp_tv(tv_mul);
    for(size_t i=0;i<r;i++){
     U v=1+rng()%1000000006ULL;
     expected_mod=(expected_mod*v)%1000000007ULL;
     cp_tv.push(TrackedVal(v));
     assert(cp_tv.live_slots()<=floor_log2_sz(i+1)+1);
    }
    TrackedVal res=cp_tv.finish_or([](){return TrackedVal(1);});
    assert(res.val==expected_mod);
   }
   assert(TrackedVal::live==0);
   size_t max_peak=r==0?1:(floor_log2_sz(r)+2);
   assert(TrackedVal::peak<=max_peak);
  }
  std::cout<<"CarryProduct equivalence (Big/Mat2/Poly3) + O(log r) peak-live tests OK\n";
 }
 test_fb_cache();
}
