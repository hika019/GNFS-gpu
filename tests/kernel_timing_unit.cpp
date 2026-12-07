#include "src/kernel_timing.hpp"
#include "src/dispatch_policy.hpp"
#include <cassert>
#include <iostream>
#include <random>
struct FakeEvents {
 struct E{double time=0;bool ready=false;};double clock=0;unsigned creates=0,destroys=0,reads=0;std::vector<E*> issued;
 void* event_create(){++creates;return new E;}
 void event_destroy(void* p){++destroys;delete static_cast<E*>(p);}
 void event_record(void* p){auto e=static_cast<E*>(p);e->time=clock;e->ready=false;issued.push_back(e);}
 double event_elapsed(void* a,void* b){++reads;auto x=static_cast<E*>(a),y=static_cast<E*>(b);assert(x->ready&&y->ready);return y->time-x->time;}
 void existing_algorithm_wait(){for(auto e:issued)e->ready=true;issued.clear();}
};
int main(){
 assert(gnfs::DispatchPolicy::select("auto",true).bounded);
 assert(!gnfs::DispatchPolicy::select("auto",false).bounded);
 assert(gnfs::DispatchPolicy::select("bounded",false).point_limit()==1u<<25);
 assert(!gnfs::DispatchPolicy::select("throughput",true).bounded);
 auto bounded=gnfs::DispatchPolicy::select("bounded",false);bounded.set_point_limit("1048576");assert(bounded.point_limit()==1u<<20);
 for(const auto& value:{"0","33554433","oops","1x"}){bool rejected=false;try{bounded.set_point_limit(value);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
 bool invalid=false;try{gnfs::DispatchPolicy::select("typo",true);}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
 FakeEvents a;
 {gnfs::KernelTiming<FakeEvents> t(a,1,2);
  auto x=t.begin("sieve","walk");a.clock+=2;t.end(x);
  auto y=t.begin("cofactor","ecm");a.clock+=5;t.end(y);
  assert(a.reads==0&&t.pending_count()==2);
  auto z=t.begin("sieve","walk");assert(z==decltype(t)::none&&t.stats["sieve/walk"].dropped==1);
  assert(a.creates==4);a.existing_algorithm_wait();t.drain();assert(a.reads==2);
  assert(t.stats["sieve/walk"].total_ms==2&&t.stats["cofactor/ecm"].total_ms==5);
  for(int i=0;i<1000;++i){x=t.begin("sieve","walk");a.clock+=.5;t.end(x);a.existing_algorithm_wait();t.drain();}
  assert(a.creates==4&&t.pending_count()==0);x=t.begin("setup","failed");t.cancel(x);assert(t.stats["setup/failed"].dropped==1);a.existing_algorithm_wait();
 }
 assert(a.creates==a.destroys);
 {gnfs::KernelTiming<FakeEvents> t(a,1);
  auto x=t.begin("cofactor","slow");a.clock+=1001;t.end(x);a.existing_algorithm_wait();
  bool exceeded=false;try{t.drain(1000);}catch(const std::runtime_error& e){exceeded=std::string(e.what()).find("cofactor/slow")!=std::string::npos;}
  assert(exceeded&&t.pending_count()==0&&t.stats["cofactor/slow"].max_ms==1001);
  x=t.begin("sieve","short");a.clock+=1000;t.end(x);a.existing_algorithm_wait();t.drain(1000);
  assert(t.stats["sieve/short"].samples==1);
 }
 {gnfs::KernelTiming<FakeEvents> t(a,3);for(int i=0;i<10;++i){auto x=t.begin("resieve","scan");a.clock+=1;t.end(x);a.existing_algorithm_wait();t.drain();}
  assert(t.stats["resieve/scan"].launches==10&&t.stats["resieve/scan"].samples==4);}
 std::mt19937 rng(44);gnfs::KernelStats stats;std::vector<double> reference;
 for(int i=0;i<10000;++i){double ms=std::exp2(double(rng()%160)/8)/1000;stats.add(ms);reference.push_back(ms);}
 std::sort(reference.begin(),reference.end());for(double p:{.5,.95,.99}){auto exact=reference[size_t(std::ceil(p*reference.size()))-1];assert(stats.quantile(p)>=exact&&stats.quantile(p)<=exact*1.1+.001);}
 gnfs::KernelStats zero;zero.add(0);assert(zero.quantile(.99)==0);
 auto copy=stats;copy.merge(stats);assert(copy.samples==20000&&copy.total_ms==2*stats.total_ms&&copy.quantile(.99)==stats.quantile(.99));
 std::cout<<"bounded event reuse, no read before existing wait, sampling, cancel, histogram quantiles OK\n";
}
