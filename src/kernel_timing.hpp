#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <stdexcept>
#include <vector>

namespace gnfs {
// Bounded logarithmic histogram, eight bins per octave in microseconds.
// Quantiles are conservative bin upper bounds, capped by the observed maximum.
struct KernelStats {
 uint64_t launches=0,samples=0,dropped=0;double total_ms=0,min_ms=std::numeric_limits<double>::infinity(),max_ms=0;
 std::array<uint64_t,256> histogram{};
 void add(double ms){++samples;total_ms+=ms;min_ms=std::min(min_ms,ms);max_ms=std::max(max_ms,ms);
  size_t bin=size_t(std::max(0.0,std::floor(8*std::log2(1+ms*1000))));++histogram[std::min(bin,histogram.size()-1)];}
 void merge(const KernelStats& x){launches+=x.launches;samples+=x.samples;dropped+=x.dropped;total_ms+=x.total_ms;
  min_ms=std::min(min_ms,x.min_ms);max_ms=std::max(max_ms,x.max_ms);for(size_t i=0;i<histogram.size();++i)histogram[i]+=x.histogram[i];}
 double quantile(double p)const{if(!samples)return 0;uint64_t goal=uint64_t(std::ceil(p*samples)),n=0;
  for(size_t i=0;i<histogram.size();++i)if((n+=histogram[i])>=goal)return std::min(max_ms,(std::exp2(double(i+1)/8)-1)/1000);return max_ms;}
};

// One instance per leased stream. Events supplies create/record/elapsed/destroy;
// deliberately no synchronization API. drain() is called ONLY after a wait that
// the algorithm already needed. Reuse and fixed capacity bound event memory.
template<class Events> class KernelTiming {
 struct Slot{void* first=nullptr;void* last=nullptr;KernelStats* stats=nullptr;};
 Events& api;unsigned period;size_t capacity;std::vector<Slot> slots;std::vector<size_t> free,pending;
public:
 std::map<std::string,KernelStats> stats;
 static constexpr size_t none=std::numeric_limits<size_t>::max();
 KernelTiming(Events& a,unsigned every,size_t cap=256):api(a),period(every),capacity(cap){if(!period||!capacity)throw std::invalid_argument("event sample period and capacity must be positive");}
 ~KernelTiming(){for(auto& x:slots){api.event_destroy(x.first);api.event_destroy(x.last);}}
 KernelTiming(const KernelTiming&)=delete;
 size_t begin(const char* stage,const char* kernel){auto& s=stats[std::string(stage)+"/"+kernel];
  if((s.launches++%period)!=0)return none;
  if(free.empty()){if(slots.size()>=capacity){++s.dropped;return none;}Slot x;x.first=api.event_create();
   try{x.last=api.event_create();slots.push_back(x);}catch(...){api.event_destroy(x.first);if(x.last)api.event_destroy(x.last);throw;}
   free.push_back(slots.size()-1);}
  auto i=free.back();free.pop_back();slots[i].stats=&s;
  try{api.event_record(slots[i].first);}catch(...){free.push_back(i);throw;}return i;}
 void end(size_t i){if(i==none)return;api.event_record(slots[i].last);pending.push_back(i);}
 void cancel(size_t i){if(i!=none){++slots[i].stats->dropped;free.push_back(i);}}
 void drain(double limit_ms=0){bool exceeded=false;std::string kernel;
  for(auto i:pending){auto& x=slots[i];double ms=api.event_elapsed(x.first,x.last);x.stats->add(ms);free.push_back(i);
   if(limit_ms&&ms>limit_ms){exceeded=true;for(auto& kv:stats)if(&kv.second==x.stats)kernel=kv.first;}}
  pending.clear();
  if(exceeded)throw std::runtime_error("GPU dispatch exceeded observed time budget: "+kernel+"; restart from committed relation shards");
 }
 size_t pending_count()const{return pending.size();}
 size_t event_pairs()const{return slots.size();}
};
}
