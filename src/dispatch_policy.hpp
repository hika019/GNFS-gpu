#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
namespace gnfs {
struct DispatchPolicy {
 bool bounded=false;uint64_t max_points=uint64_t(1)<<25;
 static DispatchPolicy select(const std::string& profile,bool watchdog){
  if(profile=="auto")return {watchdog};
  if(profile=="bounded")return {true};
  if(profile=="throughput")return {false};
  throw std::invalid_argument("--gpu-dispatch-profile must be auto, bounded or throughput");
 }
 void set_point_limit(const std::string& value){
  if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("GNFS_DISPATCH_MAX_POINTS must be an integer in 1..33554432");
  auto n=std::stoull(value);if(!n||n>(uint64_t(1)<<25))throw std::invalid_argument("GNFS_DISPATCH_MAX_POINTS must be in 1..33554432");max_points=n;
 }
 uint64_t point_limit()const{return bounded?max_points:UINT64_MAX;}
 // Work caps reduce exposure; elapsed time is a post-completion observation,
 // never a preemption mechanism or a guarantee against the OS watchdog.
 double observed_limit_ms()const{return bounded?1000.0:0.0;}
};
}
