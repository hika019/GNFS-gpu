#include "src/memory_pool.hpp"
#include <cassert>
#include <cstdint>
#include <set>
#include <thread>

struct Fake {
 using Ptr=size_t;using Stream=size_t;using Event=size_t;
 size_t next=0,events=0,bytes=0,peak=0;bool record_ok=true,oom=false;
 std::map<Ptr,size_t> blocks;std::set<Event> done;
 bool allocate(Ptr& p,size_t n){if(oom)return false;p=++next;blocks[p]=n;bytes+=n;peak=std::max(peak,bytes);return true;}
 void free(Ptr p){bytes-=blocks.at(p);blocks.erase(p);}
 Event create(){return ++events;}
 void destroy(Event){}
 bool record(Event e,Stream){done.erase(e);return record_ok;}
 bool complete(Event e){return done.count(e);}
 [[noreturn]] void exhausted(const char* s){throw std::runtime_error(s);}
};
int main(){
 using gnfs::memory_class;constexpr size_t mib=1024*1024;
 assert(memory_class(16*mib+4)==17*mib);assert(memory_class(256)==256);assert(memory_class(257)==512);
 bool overflow=false;try{memory_class(SIZE_MAX);}catch(const std::overflow_error&){overflow=true;}assert(overflow);
 Fake a;gnfs::BoundedPool<Fake> pool(a,2*mib,mib);
 auto p=pool.get(mib,1);pool.put(p);
 // Pending memory cannot cross streams or be freed to admit a new allocation.
 auto q=pool.get(mib,2);assert(p!=q);pool.put(q);
 bool exhausted=false;try{pool.get(mib,3);}catch(const std::runtime_error&){exhausted=true;}assert(exhausted&&a.bytes==2*mib);
 assert(pool.get(mib,1)==p);pool.put(p); // same-stream ordering is sufficient
 a.done.insert(1);assert(pool.get(mib,3)==p);pool.put(p);
 auto s=pool.snapshot();assert(s.cross_stream_hits==1&&s.reserved==s.live+s.cached&&s.requested==0);
 pool.completed(3);pool.completed(2);assert(pool.snapshot().cached<=mib);pool.trim();assert(a.bytes==0);
 // A failed record can never turn into reusable memory, even on its own stream.
 auto bad=pool.get(mib,1);a.record_ok=false;pool.put(bad);pool.completed(1);pool.trim();assert(a.bytes==mib);
 auto other=pool.get(mib,1);assert(other!=bad);pool.put(other);
 exhausted=false;try{pool.get(mib,1);}catch(const std::runtime_error&){exhausted=true;}assert(exhausted);
 // Concurrent admissions cannot exceed the actual rounded allocation budget.
 Fake concurrent;gnfs::BoundedPool<Fake> shared(concurrent,2*mib,0);
 auto work=[&](size_t stream){for(int i=0;i<100;i++){try{auto x=shared.get(mib,stream);shared.put(x,true);shared.completed(stream);}catch(const std::runtime_error&) {}}};
 std::thread x(work,1),y(work,2),z(work,3);x.join();y.join();z.join();shared.trim();assert(concurrent.peak<=2*mib&&concurrent.bytes==0);
 // Failed CUDA allocation must leave the accounting unchanged.
 Fake fail;fail.oom=true;gnfs::BoundedPool<Fake> failed(fail,mib,0);
 exhausted=false;try{failed.get(100,1);}catch(const std::runtime_error&){exhausted=true;}assert(exhausted&&failed.snapshot().reserved==0&&failed.snapshot().live==0);
 // Two-pass lookup: prefer same-stream or already-completed blocks with 0 event queries
 // even when pending cross-stream blocks of the same size appear earlier in the cache.
 {
  Fake tp;gnfs::BoundedPool<Fake> tp_pool(tp,8*mib,8*mib);
  auto b1=tp_pool.get(mib,1);
  auto b2=tp_pool.get(mib,2);
  auto b3=tp_pool.get(mib,3);
  tp_pool.put(b1);        // pending on stream 1 (index 0)
  tp_pool.put(b2);        // pending on stream 2 (index 1)
  tp_pool.put(b3,true);   // already completed on stream 3 (index 2)
  size_t q0=tp_pool.snapshot().event_queries;
  // Same-stream block (b2) appears after pending cross-stream b1 -> 0 event queries.
  auto h1=tp_pool.get(mib,2);
  assert(h1==b2&&tp_pool.snapshot().event_queries==q0&&tp_pool.snapshot().cross_stream_hits==0);
  tp_pool.put(h1);
  // Already-completed block (b3) appears after pending b1, b2 -> 0 event queries.
  auto h2=tp_pool.get(mib,4);
  assert(h2==b3&&tp_pool.snapshot().event_queries==q0&&tp_pool.snapshot().cross_stream_hits==1);
  tp_pool.put(h2); // now all three cached blocks are pending (streams 1, 2, 4)
  // Pass 2 fallback: polls pending cross-stream blocks when Pass 1 misses.
  tp.done.insert(1);
  auto h3=tp_pool.get(mib,5);
  assert(h3==b1&&tp_pool.snapshot().event_queries==q0+1&&tp_pool.snapshot().cross_stream_hits==2);
  tp_pool.put(h3,true);
  tp_pool.trim();
 }
 // Two-pass eviction: free already-completed blocks with 0 event queries before polling pending ones.
 {
  Fake ev;gnfs::BoundedPool<Fake> ev_pool(ev,4*mib,2*mib);
  auto e1=ev_pool.get(mib,1);
  auto e2=ev_pool.get(mib,2);
  auto e3=ev_pool.get(mib,3);
  ev_pool.put(e1);       // pending (index 0)
  ev_pool.put(e2);       // pending (index 1)
  ev_pool.put(e3,true);  // completed (index 2)
  size_t q0=ev_pool.snapshot().event_queries;
  // Cached is 3 MiB > 2 MiB limit; Pass 1 evicts e3 without querying e1 or e2.
  ev_pool.completed(99);
  auto st=ev_pool.snapshot();
  assert(st.event_queries==q0&&st.evictions==1&&st.cached==2*mib&&ev.bytes==2*mib);
  // Pass 2 eviction polls pending blocks when Pass 1 cannot reach target (0).
  ev.done.insert(1);
  ev_pool.trim();
  st=ev_pool.snapshot();
  assert(st.event_queries>q0&&st.evictions==2&&ev.bytes==mib);
 }
 // Legacy power-of-2 mode vs fine MiB size classes (16 MiB + 4 -> 32 MiB vs 17 MiB: 15 MiB saved).
 {
  using gnfs::legacy_memory_class;
  assert(legacy_memory_class(256)==256&&legacy_memory_class(257)==512);
  assert(legacy_memory_class(16*mib+4)==32*mib&&memory_class(16*mib+4)==17*mib);
  assert(legacy_memory_class(16*mib+4)-memory_class(16*mib+4)==15*mib);
  bool leg_ovf=false;try{legacy_memory_class(SIZE_MAX);}catch(const std::overflow_error&){leg_ovf=true;}assert(leg_ovf);
  gnfs::PoolPolicy legacy_policy;
  legacy_policy.pow2_classes=true;
  legacy_policy.allow_cross_stream=false;
  legacy_policy.trim_on_completed=false;
  legacy_policy.trim_on_get=false;
  Fake fl,fe;
  gnfs::BoundedPool<Fake> leg(fl,128*mib,128*mib,legacy_policy);
  gnfs::BoundedPool<Fake> evt(fe,128*mib,64*mib);
  auto lp1=leg.get(16*mib+4,1);leg.put(lp1,true);leg.completed(1);
  auto lp2=leg.get(16*mib+4,2);leg.put(lp2,true);
  auto ep1=evt.get(16*mib+4,1);evt.put(ep1,true);evt.completed(1);
  auto ep2=evt.get(16*mib+4,2);evt.put(ep2,true);
  auto ls=leg.snapshot(),es=evt.snapshot();
  assert(lp1!=lp2&&ls.cross_stream_hits==0&&ls.evictions==0&&ls.padding_peak==16*mib-4&&ls.reserved_peak==64*mib);
  assert(ep1==ep2&&es.cross_stream_hits==1&&es.padding_peak==mib-4&&es.reserved_peak==17*mib);
  assert(ls.padding_peak-es.padding_peak==15*mib);
  leg.trim();evt.trim();assert(fl.bytes==0&&fe.bytes==0);
 }
}
