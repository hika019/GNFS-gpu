#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
namespace gnfs {
struct DispatchPolicy {
 bool bounded=false;
 static DispatchPolicy select(const std::string& profile,bool watchdog){
  if(profile=="auto")return {watchdog};
  if(profile=="bounded")return {true};
  if(profile=="throughput")return {false};
  throw std::invalid_argument("--gpu-dispatch-profile must be auto, bounded or throughput");
 }
 uint64_t point_limit()const{return bounded?uint64_t(1)<<20:UINT64_MAX;}
 // Work caps reduce exposure; elapsed time is a post-completion observation,
 // never a preemption mechanism or a guarantee against the OS watchdog.
 double observed_limit_ms()const{return bounded?1000.0:0.0;}
};
}
