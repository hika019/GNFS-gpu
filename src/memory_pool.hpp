#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
// Issue #25: O(1) size-class cache buckets and zero-allocation const char* purposes.
template<class Backend> class BoundedPool {
 using Ptr=typename Backend::Ptr;using Stream=typename Backend::Stream;using Event=typename Backend::Event;
 struct Block {Ptr ptr;size_t size,requested;Stream stream;Event event;bool pending=false,quarantined=false;const char* purpose="test";};
 struct GroupKey {
  Stream stream;const char* purpose;
  bool operator==(const GroupKey& o)const{return stream==o.stream&&(purpose==o.purpose||std::strcmp(purpose,o.purpose)==0);}
 };
 struct GroupKeyHash {
  size_t operator()(const GroupKey& k)const{
   size_t h=std::hash<Stream>{}(k.stream)^14695981039346656037ULL;
   for(const char* p=k.purpose;*p;++p){h^=static_cast<unsigned char>(*p);h*=1099511628211ULL;}
   return h;
  }
 };
 Backend& api;size_t budget,cache_limit;PoolPolicy policy;std::mutex mutex;
 std::unordered_map<Ptr,Block> live;
 std::unordered_map<size_t,std::vector<Block>> cached_by_size;
 PoolStats stats;
 std::unordered_map<GroupKey,PoolStats,GroupKeyHash> groups;
 using Key=std::pair<Stream,std::string>;
 PoolStats& group(Stream s,const char* purpose){return groups[GroupKey{s,purpose?purpose:"test"}];}
 PoolStats& group(const Block& b){return group(b.stream,b.purpose);}
 static void add_live(PoolStats& s,size_t n,size_t size){s.requested+=n;s.live+=size;s.requested_peak=std::max(s.requested_peak,s.requested);s.live_peak=std::max(s.live_peak,s.live);s.padding_peak=std::max(s.padding_peak,s.live-s.requested);}
 bool ready(Block& b){if(b.quarantined)return false;if(!b.pending)return true;++stats.event_queries;if(!api.complete(b.event))return false;b.pending=false;return true;}
 void evict_block(const Block& b){
  api.free(b.ptr);api.destroy(b.event);
  auto& g=group(b);g.cached-=b.size;g.reserved-=b.size;++g.evictions;
  stats.cached-=b.size;stats.reserved-=b.size;++stats.evictions;
 }
 void evict(size_t target){
  // Pass 1 (zero cuEventQuery): evict already-completed blocks first.
  for(auto it=cached_by_size.begin();it!=cached_by_size.end()&&stats.cached>target;){
   auto& v=it->second;
   for(size_t i=0;i<v.size()&&stats.cached>target;){
    if(v[i].quarantined||v[i].pending){++i;continue;}
    evict_block(v[i]);v[i]=v.back();v.pop_back();
   }
   if(v.empty())it=cached_by_size.erase(it);else ++it;
  }
  // Pass 2 (only if still above target): poll pending non-quarantined blocks.
  for(auto it=cached_by_size.begin();it!=cached_by_size.end()&&stats.cached>target;){
   auto& v=it->second;
   for(size_t i=0;i<v.size()&&stats.cached>target;){
    if(v[i].quarantined||!v[i].pending||!ready(v[i])){++i;continue;}
    evict_block(v[i]);v[i]=v.back();v.pop_back();
   }
   if(v.empty())it=cached_by_size.erase(it);else ++it;
  }
 }
 void activate(Block b,size_t n,Stream stream,const char* purpose){b.requested=n;b.stream=stream;b.purpose=purpose?purpose:"test";b.pending=false;live.emplace(b.ptr,b);
  auto& g=group(b);g.reserved+=b.size;g.reserved_peak=std::max(g.reserved_peak,g.reserved);++g.hits;add_live(g,n,b.size);add_live(stats,n,b.size);}
public:
 BoundedPool(Backend& a,size_t limit,size_t cache,PoolPolicy p={}):api(a),budget(limit),cache_limit(std::min(limit,cache)),policy(p){if(!limit)throw std::invalid_argument("GPU memory budget must be positive");}
 size_t round_size(size_t n)const{return policy.pow2_classes?legacy_memory_class(n):memory_class(n);}
 Ptr get(size_t n,Stream stream,bool shared=false,const char* purpose="test"){std::lock_guard<std::mutex> lock(mutex);size_t size=round_size(n);const char* tag=purpose?purpose:"test";
  auto cit=cached_by_size.find(size);
  if(cit!=cached_by_size.end()&&!cit->second.empty()){
   auto& v=cit->second;
   // Pass 1 (zero cuEventQuery): prefer same-stream or already-completed blocks.
   size_t best=v.size();
   for(size_t i=0;i<v.size();++i){
    if(v[i].quarantined)continue;
    if(!policy.allow_cross_stream&&v[i].stream!=stream)continue;
    if((!shared&&v[i].stream==stream)||!v[i].pending){
     if(v[i].stream==stream){best=i;break;}
     if(best==v.size())best=i;
    }
   }
   // Pass 2 (only on Pass 1 miss): poll pending non-quarantined blocks.
   if(best==v.size()){
    for(size_t i=0;i<v.size();++i){
     if(v[i].quarantined||!v[i].pending)continue;
     if(!policy.allow_cross_stream&&v[i].stream!=stream)continue;
     if(ready(v[i])){best=i;break;}
    }
   }
   if(best!=v.size()){
    Block b=v[best];auto& old=group(b);old.cached-=size;old.reserved-=size;
    v[best]=v.back();v.pop_back();
    if(v.empty())cached_by_size.erase(cit);
    stats.cached-=size;++stats.hits;if(b.stream!=stream)++stats.cross_stream_hits;
    activate(b,n,stream,tag);return b.ptr;
   }
  }
  // The bound applies to actual rounded allocations, including resident tables,
  // all active streams and event-pending cached buffers. Admission is atomic.
  if(size>budget||stats.reserved>budget-size){++stats.budget_retries;evict(0);}
  if(size>budget||stats.reserved>budget-size)api.exhausted("GPU memory budget exhausted; reduce --gpu-inflight or increase --gpu-memory-budget-mib");
  if(policy.trim_on_get)evict(cache_limit);
  Ptr ptr{};if(!api.allocate(ptr,size)){++stats.ooms;evict(0);if(!api.allocate(ptr,size))api.exhausted("CUDA allocation exhausted");}
  Event event{};
  try{event=api.create();live.emplace(ptr,Block{ptr,size,n,stream,event,false,false,tag});}catch(...){api.free(ptr);if(event)api.destroy(event);throw;}
  stats.reserved+=size;stats.reserved_peak=std::max(stats.reserved_peak,stats.reserved);++stats.allocs;
  auto& g=group(stream,tag);g.reserved+=size;g.reserved_peak=std::max(g.reserved_peak,g.reserved);++g.allocs;add_live(g,n,size);add_live(stats,n,size);return ptr;
 }
 // Destructor paths cannot throw. A failed event record quarantines the block;
 // it can never be reused or evicted, even by its original stream.
 void put(Ptr ptr,bool done=false) noexcept {std::lock_guard<std::mutex> lock(mutex);auto i=live.find(ptr);if(i==live.end())std::terminate();
  Block b=i->second;live.erase(i);auto& g=group(b);g.requested-=b.requested;g.live-=b.size;g.cached+=b.size;stats.requested-=b.requested;stats.live-=b.size;
  b.pending=!done;b.quarantined=!done&&!api.record(b.event,b.stream);stats.cached+=b.size;cached_by_size[b.size].push_back(b);
 }
 // Called only after successful stream synchronization, including unwind/split.
 void completed(Stream stream){std::lock_guard<std::mutex> lock(mutex);for(auto& kv:cached_by_size)for(auto& b:kv.second)if(b.stream==stream&&!b.quarantined)b.pending=false;if(policy.trim_on_completed)evict(cache_limit);}
 void trim(){std::lock_guard<std::mutex> lock(mutex);evict(0);}
 PoolStats snapshot(){std::lock_guard<std::mutex> lock(mutex);return stats;}
 std::map<Key,PoolStats> breakdown(){
  std::lock_guard<std::mutex> lock(mutex);
  std::map<Key,PoolStats> out;
  for(const auto& kv:groups)out.emplace(Key{kv.first.stream,std::string(kv.first.purpose)},kv.second);
  return out;
 }
 size_t limit()const{return budget;}
 size_t cache_cap()const{return cache_limit;}
};
}
