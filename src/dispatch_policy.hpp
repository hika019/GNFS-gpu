#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace gnfs {
struct DispatchPolicy {
 bool bounded=false;uint64_t max_points=uint64_t(1)<<25;
 // Bounded-mode GPU cofactoring caps (Issue #76 / #46): keep individual launches
 // small for WDDM TDR safety and bound per-tile wall-clock spend; any
 // remaining unresolved candidates are handed off to CPU (never dropped).
 uint64_t cof_max_jobs=4096;
 uint64_t wide_cof_max_jobs=256;
 double cof_time_budget_ms=250.0;
 uint64_t cof_max_chunks=64;
 uint64_t wide_cof_max_curves=4;          // max 128-bit ECM curves per single bounded launch slice
 uint64_t wide_cof_brent_steps=65536;     // max 128-bit Brent steps per single bounded launch slice
 uint64_t cof_brent_steps=131072;         // max 64-bit Brent steps cap for bounded launch slice
 uint64_t fk_max_tasks=uint64_t(1)<<20;   // max FK/bucket_walk tasks per single bounded launch
 static DispatchPolicy select(const std::string& profile,bool watchdog){
  if(profile=="auto")return {watchdog};
  if(profile=="bounded")return {true};
  if(profile=="throughput")return {false};
  throw std::invalid_argument("--gpu-dispatch-profile must be auto, bounded or throughput");
 }
 void set_point_limit(const std::string& value){
  max_points=parse_uint_range(value,1,uint64_t(1)<<25,"GNFS_DISPATCH_MAX_POINTS");
 }
 void set_cof_max_jobs(const std::string& value){
  cof_max_jobs=parse_uint_range(value,1,65536,"GNFS_DISPATCH_COF_MAX_JOBS");
 }
 void set_wide_cof_max_jobs(const std::string& value){
  wide_cof_max_jobs=parse_uint_range(value,1,65536,"GNFS_DISPATCH_WIDE_COF_MAX_JOBS");
 }
 void set_cof_max_chunks(const std::string& value){
  cof_max_chunks=parse_uint_range(value,0,1024,"GNFS_DISPATCH_COF_MAX_CHUNKS");
 }
 void set_wide_cof_max_curves(const std::string& value){
  wide_cof_max_curves=parse_uint_range(value,1,1024,"GNFS_DISPATCH_WIDE_CURVES");
 }
 void set_wide_cof_brent_steps(const std::string& value){
  wide_cof_brent_steps=parse_uint_range(value,1024,16777216,"GNFS_DISPATCH_WIDE_BRENT_STEPS");
 }
 void set_cof_brent_steps(const std::string& value){
  cof_brent_steps=parse_uint_range(value,1024,16777216,"GNFS_DISPATCH_COF_BRENT_STEPS");
 }
 void set_fk_max_tasks(const std::string& value){
  fk_max_tasks=parse_uint_range(value,1024,16777216,"GNFS_DISPATCH_FK_MAX_TASKS");
 }
 void set_cof_time_budget_ms(const std::string& value){
  if(value.empty())throw std::invalid_argument("GNFS_DISPATCH_COF_BUDGET_MS must be a finite number in 0..10000");
  size_t pos=0;double ms=0.0;
  try{ms=std::stod(value,&pos);}catch(...){throw std::invalid_argument("GNFS_DISPATCH_COF_BUDGET_MS must be a finite number in 0..10000");}
  if(pos!=value.size()||!std::isfinite(ms)||ms<0.0||ms>10000.0)throw std::invalid_argument("GNFS_DISPATCH_COF_BUDGET_MS must be in 0..10000");
  cof_time_budget_ms=ms;
 }
 uint64_t point_limit()const{return bounded?max_points:UINT64_MAX;}
 bool gpu_cofactor_enabled()const{return !bounded||(cof_max_chunks>0&&cof_time_budget_ms>0.0);}
 uint64_t cof_chunk_size(uint64_t remaining,bool wide=false)const{
  if(!bounded)return remaining;
  uint64_t cap=wide?wide_cof_max_jobs:cof_max_jobs;
  return std::min<uint64_t>(remaining,cap);
 }
 uint64_t wide_curves_per_slice(uint64_t remaining_curves)const{
  if(!bounded)return remaining_curves;
  return std::min<uint64_t>(remaining_curves,wide_cof_max_curves);
 }
 uint64_t wide_brent_steps_per_slice(uint64_t remaining_steps)const{
  if(!bounded)return remaining_steps;
  return std::min<uint64_t>(remaining_steps,wide_cof_brent_steps);
 }
 uint64_t fk_task_chunk_size(uint64_t remaining_tasks)const{
  if(!bounded)return remaining_tasks;
  return std::min<uint64_t>(remaining_tasks,fk_max_tasks);
 }
 bool can_launch_cof_chunk(double elapsed_ms,uint64_t chunks_launched)const{
  if(!bounded)return true;
  return chunks_launched<cof_max_chunks&&elapsed_ms<cof_time_budget_ms;
 }
 // Work caps reduce exposure; elapsed time is a post-completion observation,
 // never a preemption mechanism or a guarantee against the OS watchdog.
 double observed_limit_ms()const{return bounded?1000.0:0.0;}
private:
 static uint64_t parse_uint_range(const std::string& value,uint64_t lo,uint64_t hi,const char* name){
  if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos)
   throw std::invalid_argument(std::string(name)+" must be an integer in "+std::to_string(lo)+".."+std::to_string(hi));
  uint64_t n=0;
  try{n=std::stoull(value);}catch(...){throw std::invalid_argument(std::string(name)+" must be in "+std::to_string(lo)+".."+std::to_string(hi));}
  if(n<lo||n>hi)throw std::invalid_argument(std::string(name)+" must be in "+std::to_string(lo)+".."+std::to_string(hi));
  return n;
 }
};
}
