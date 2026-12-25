#pragma once
#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnfs {
// Small allocations retain power-of-two classes; above 1 MiB round to MiB.
inline size_t memory_class(size_t n) {
 constexpr size_t mib=1024*1024;
 if(n>std::numeric_limits<size_t>::max()-(mib-1))throw std::overflow_error("GPU allocation size overflow");
 if(n>mib)return (n+mib-1)/mib*mib;
 size_t b=256;while(b<n)b*=2;return b;
}
// Legacy power-of-two size classes (256, 512, ..., 2^k) for A/B comparison.
inline size_t legacy_memory_class(size_t n) {
 constexpr size_t hi=size_t(1)<<(std::numeric_limits<size_t>::digits-1);
 if(n>hi)throw std::overflow_error("GPU allocation size overflow");
 size_t b=256;while(b<n)b<<=1;return b;
}
struct PoolPolicy {
 bool pow2_classes=false;
 bool allow_cross_stream=true;
 bool trim_on_completed=true;
 bool trim_on_get=true;
};
struct PoolStats {
 size_t requested=0,requested_peak=0,padding_peak=0,live=0,live_peak=0,cached=0,reserved=0,reserved_peak=0;
 size_t allocs=0,hits=0,evictions=0,budget_retries=0,ooms=0,cross_stream_hits=0,event_queries=0;
};
// Backend events are recorded AFTER the last reader. Pending blocks may be
// recycled on their own stream, but cross-stream reuse/eviction requires query.
// No context synchronization, wait or allocation outside the pool mutex.
template<class Backend> class BoundedPool {
 using Ptr=typename Backend::Ptr;using Stream=typename Backend::Stream;using Event=typename Backend::Event;
 struct Block {Ptr ptr;size_t size,requested;Stream stream;Event event;bool pending=false,quarantined=false;std::string purpose;};
 Backend& api;size_t budget,cache_limit;PoolPolicy policy;std::mutex mutex;
 std::map<Ptr,Block> live;std::vector<Block> cached;PoolStats stats;
 using Key=std::pair<Stream,std::string>;std::map<Key,PoolStats> groups;
 PoolStats& group(const Block& b){return groups[{b.stream,b.purpose}];}
 static void add_live(PoolStats& s,size_t n,size_t size){s.requested+=n;s.live+=size;s.requested_peak=std::max(s.requested_peak,s.requested);s.live_peak=std::max(s.live_peak,s.live);s.padding_peak=std::max(s.padding_peak,s.live-s.requested);}
 bool ready(Block& b){if(b.quarantined)return false;if(!b.pending)return true;++stats.event_queries;if(!api.complete(b.event))return false;b.pending=false;return true;}
 void evict_block(typename std::vector<Block>::iterator i){
  api.free(i->ptr);api.destroy(i->event);
  auto& g=group(*i);g.cached-=i->size;g.reserved-=i->size;++g.evictions;
  stats.cached-=i->size;stats.reserved-=i->size;++stats.evictions;
 }
 void evict(size_t target){
  // Pass 1 (zero cuEventQuery): evict already-completed blocks first.
  for(auto i=cached.begin();i!=cached.end()&&stats.cached>target;){
   if(i->quarantined||i->pending){++i;continue;}
   evict_block(i);i=cached.erase(i);
  }
  // Pass 2 (only if still above target): poll pending non-quarantined blocks.
  for(auto i=cached.begin();i!=cached.end()&&stats.cached>target;){
   if(i->quarantined||!i->pending||!ready(*i)){++i;continue;}
   evict_block(i);i=cached.erase(i);
  }
 }
 void activate(Block b,size_t n,Stream stream,const std::string& purpose){b.requested=n;b.stream=stream;b.purpose=purpose;b.pending=false;live.emplace(b.ptr,b);
  auto& g=group(b);g.reserved+=b.size;g.reserved_peak=std::max(g.reserved_peak,g.reserved);++g.hits;add_live(g,n,b.size);add_live(stats,n,b.size);}
public:
 BoundedPool(Backend& a,size_t limit,size_t cache,PoolPolicy p={}):api(a),budget(limit),cache_limit(std::min(limit,cache)),policy(p){if(!limit)throw std::invalid_argument("GPU memory budget must be positive");}
 size_t round_size(size_t n)const{return policy.pow2_classes?legacy_memory_class(n):memory_class(n);}
 Ptr get(size_t n,Stream stream,bool shared=false,const std::string& purpose="test"){std::lock_guard<std::mutex> lock(mutex);size_t size=round_size(n);
  // Pass 1 (zero cuEventQuery): prefer same-stream or already-completed blocks.
  auto best=cached.end();
  for(auto i=cached.begin();i!=cached.end();++i){
   if(i->size!=size||i->quarantined)continue;
   if(!policy.allow_cross_stream&&i->stream!=stream)continue;
   if((!shared&&i->stream==stream)||!i->pending){
    if(i->stream==stream){best=i;break;}
    if(best==cached.end())best=i;
   }
  }
  // Pass 2 (only on Pass 1 miss): poll pending non-quarantined blocks.
  if(best==cached.end()){
   for(auto i=cached.begin();i!=cached.end();++i){
    if(i->size!=size||i->quarantined||!i->pending)continue;
    if(!policy.allow_cross_stream&&i->stream!=stream)continue;
    if(ready(*i)){best=i;break;}
   }
  }
  if(best!=cached.end()){
   Block b=*best;auto& old=group(b);old.cached-=size;old.reserved-=size;cached.erase(best);stats.cached-=size;++stats.hits;if(b.stream!=stream)++stats.cross_stream_hits;activate(b,n,stream,purpose);return b.ptr;
  }
  // The bound applies to actual rounded allocations, including resident tables,
  // all active streams and event-pending cached buffers. Admission is atomic.
  if(size>budget||stats.reserved>budget-size){++stats.budget_retries;evict(0);}
  if(size>budget||stats.reserved>budget-size)api.exhausted("GPU memory budget exhausted; reduce --gpu-inflight or increase --gpu-memory-budget-mib");
  if(policy.trim_on_get)evict(cache_limit);
  Ptr ptr{};if(!api.allocate(ptr,size)){++stats.ooms;evict(0);if(!api.allocate(ptr,size))api.exhausted("CUDA allocation exhausted");}
  Event event{};
  try{event=api.create();live.emplace(ptr,Block{ptr,size,n,stream,event,false,false,purpose});}catch(...){api.free(ptr);if(event)api.destroy(event);throw;}
  stats.reserved+=size;stats.reserved_peak=std::max(stats.reserved_peak,stats.reserved);++stats.allocs;
  auto& g=group(live.at(ptr));g.reserved+=size;g.reserved_peak=std::max(g.reserved_peak,g.reserved);++g.allocs;add_live(g,n,size);add_live(stats,n,size);return ptr;
 }
 // Destructor paths cannot throw. A failed event record quarantines the block;
 // it can never be reused or evicted, even by its original stream.
 void put(Ptr ptr,bool done=false) noexcept {std::lock_guard<std::mutex> lock(mutex);auto i=live.find(ptr);if(i==live.end())std::terminate();
  Block b=i->second;live.erase(i);auto& g=group(b);g.requested-=b.requested;g.live-=b.size;g.cached+=b.size;stats.requested-=b.requested;stats.live-=b.size;
  b.pending=!done;b.quarantined=!done&&!api.record(b.event,b.stream);stats.cached+=b.size;cached.push_back(b);
 }
 // Called only after successful stream synchronization, including unwind/split.
 void completed(Stream stream){std::lock_guard<std::mutex> lock(mutex);for(auto& b:cached)if(b.stream==stream&&!b.quarantined)b.pending=false;if(policy.trim_on_completed)evict(cache_limit);}
 void trim(){std::lock_guard<std::mutex> lock(mutex);evict(0);}
 PoolStats snapshot(){std::lock_guard<std::mutex> lock(mutex);return stats;}
 std::map<Key,PoolStats> breakdown(){std::lock_guard<std::mutex> lock(mutex);return groups;}
 size_t limit()const{return budget;}
 size_t cache_cap()const{return cache_limit;}
};
}
