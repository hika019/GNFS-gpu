#include "../src/core.hpp"
#include "../src/verify_pool.hpp"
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
 std::mt19937_64 rng(42);
 for(int i=0;i<10000;i++){I a=I(rng());U n=rng()|1;boost::multiprecision::cpp_int expected=boost::multiprecision::cpp_int(a)%n;if(expected<0)expected+=n;assert(mod(a,n)==expected.convert_to<U>());}
 for(int i=0;i<10000;i++){U n=rng()|1;if(n==1)n=3;U a=rng()%n,b=rng()%n;assert(mul(a,b,n)==((boost::multiprecision::cpp_int(a)*b)%n).convert_to<U>());U g;U x=inv(a,n,g);assert(g==gcd(a,n));if(g==1)assert(mul(a,x,n)==1);}
 Poly f{{8,12,2,1},21};
 for(Tile t: {Tile{1,0,0,1,-32,1,64,13},Tile{2,0,1,1,-32,-3,64,13},Tile{5,2,0,1,-31,0,63,17}}){for(int s=0;s<2;s++)for(auto e:entries(f,t,s,40,1024))for(V i=0;i<t.w*t.h;i++){auto c=point(t,i);assert(hit(e,t,i)==(mod(c.a-I(e.r)*c.b,e.mod)==0));}}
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
 std::cout<<"unit tests OK\n";
}
