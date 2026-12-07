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
}
