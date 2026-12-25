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
 // Issue #76: bounded cofactor dispatch policy defaults, validation, and chunking.
 {
  auto p=gnfs::DispatchPolicy::select("bounded",false);
  assert(p.gpu_cofactor_enabled());
  assert(p.cof_max_jobs==4096&&p.wide_cof_max_jobs==256);
  assert(p.cof_time_budget_ms==250.0&&p.cof_max_chunks==64);
  assert(p.cof_chunk_size(5000,false)==4096);
  assert(p.cof_chunk_size(50,false)==50);
  assert(p.cof_chunk_size(500,true)==256);
  assert(p.cof_chunk_size(20,true)==20);
  assert(p.can_launch_cof_chunk(0.0,0));
  assert(p.can_launch_cof_chunk(249.9,63));
  assert(!p.can_launch_cof_chunk(250.0,0));
  assert(!p.can_launch_cof_chunk(0.0,64));
  p.set_cof_max_jobs("256");assert(p.cof_max_jobs==256);
  p.set_wide_cof_max_jobs("32");assert(p.wide_cof_max_jobs==32);
  p.set_cof_time_budget_ms("100.5");assert(p.cof_time_budget_ms==100.5);
  p.set_cof_max_chunks("10");assert(p.cof_max_chunks==10);
  // Zero budget or zero chunks cleanly disables bounded GPU cofactoring (CPU fallback).
  auto optout=p;optout.set_cof_time_budget_ms("0");assert(!optout.gpu_cofactor_enabled());
  optout=p;optout.set_cof_max_chunks("0");assert(!optout.gpu_cofactor_enabled());
  // Throughput mode ignores bounded caps.
  auto tp=gnfs::DispatchPolicy::select("throughput",false);
  assert(tp.gpu_cofactor_enabled());
  assert(tp.cof_chunk_size(1000000,false)==1000000);
  assert(tp.cof_chunk_size(1000000,true)==1000000);
  assert(tp.can_launch_cof_chunk(1e9,1000000));
  // Invalid parameter values are rejected.
  for(const auto& bad:{"","0","65537","-1","abc"}){
   bool threw=false;try{p.set_cof_max_jobs(bad);}catch(const std::invalid_argument&){threw=true;}assert(threw);
   threw=false;try{p.set_wide_cof_max_jobs(bad);}catch(const std::invalid_argument&){threw=true;}assert(threw);
  }
  for(const auto& bad:{"","1025","-1","1x"}){
   bool threw=false;try{p.set_cof_max_chunks(bad);}catch(const std::invalid_argument&){threw=true;}assert(threw);
  }
  for(const auto& bad:{"","-0.1","10000.1","nan","inf","12ms"}){
   bool threw=false;try{p.set_cof_time_budget_ms(bad);}catch(const std::invalid_argument&){threw=true;}assert(threw);
  }
 }
 // Issue #6 + #76: simulate two-phase 64-bit short-circuit and bounded CPU remainder handoff.
 {
  constexpr uint32_t CPU=UINT32_MAX,REJ=UINT32_MAX-1,PEND=UINT32_MAX-2,WPEND=UINT32_MAX-3;
  auto cof_select_side=[&](const std::vector<uint32_t>& st,uint32_t side){
   std::vector<uint32_t> out;
   for(uint32_t k=0;k<st.size()/2;++k){
    uint32_t i=2*k+side;
    if(st[i]==PEND&&st[i^1]!=REJ)out.push_back(i);
   }
   return out;
  };
  auto cof_pending_cpu=[&](std::vector<uint32_t>& st){
   for(auto& x:st)if(x==PEND||x==WPEND)x=CPU;
  };
  auto cof_finish=[&](std::vector<uint32_t>& st){
   for(auto& x:st)if(x==PEND)x=REJ;
  };
  // Candidate 0: both pending, side 0 rejects -> side 1 MUST be skipped.
  // Candidate 1: both pending, side 0 accepts -> side 1 runs and accepts (relation!).
  // Candidate 2: both pending, side 0 CPU fallback -> side 1 runs and accepts (not skipped!).
  // Candidate 3: side 0 pending, side 1 wide pending -> side 0 runs and accepts.
  // Candidate 4: side 0 already rejected, side 1 pending -> neither runs.
  std::vector<uint32_t> initial={PEND,PEND, PEND,PEND, PEND,PEND, PEND,WPEND, REJ,PEND};
  std::vector<uint32_t> outcome={REJ,1,     2,1,       CPU,1,     2,WPEND,     REJ,1};
  // Throughput two-phase (#6):
  {
   auto st=initial;uint32_t launched=0;
   for(uint32_t side=0;side<2;++side){
    auto list=cof_select_side(st,side);
    for(uint32_t i:list){st[i]=outcome[i];++launched;}
   }
   cof_finish(st);
   assert(launched==6); // side 0: cand 0,1,2,3 (4 jobs); side 1: cand 1,2 (2 jobs; cand 0 & 4 skipped)
   assert(st[0]==REJ&&st[1]==REJ);   // cand 0 skipped side 1 and finished as reject
   assert(st[2]==2&&st[3]==1);       // cand 1 accepted both sides
   assert(st[4]==CPU&&st[5]==1);     // cand 2 did NOT skip side 1 when side 0 fell back to CPU
   assert(st[6]==2&&st[7]==WPEND);   // cand 3 wide side preserved
   assert(st[8]==REJ&&st[9]==REJ);   // cand 4 never ran
  }
  // Bounded chunked cutoff (#76): test every chunk limit from 0..4 and verify
  // NO unlaunched pending side is ever rejected (all become CPU fallback).
  for(uint64_t max_chunks=0;max_chunks<=4;++max_chunks){
   auto p=gnfs::DispatchPolicy::select("bounded",false);
   p.set_cof_max_jobs("2");
   p.set_cof_max_chunks(std::to_string(max_chunks));
   p.set_cof_time_budget_ms("1000");
   auto st=initial;uint64_t chunks=0;
   if(p.gpu_cofactor_enabled()){
    for(uint32_t side=0;side<2;++side){
     if(!p.can_launch_cof_chunk(0.0,chunks))break;
     auto list=cof_select_side(st,side);
     for(size_t off=0;off<list.size();){
      if(!p.can_launch_cof_chunk(0.0,chunks))break;
      size_t n=size_t(p.cof_chunk_size(list.size()-off,false));
      for(size_t j=0;j<n;++j)st[list[off+j]]=outcome[list[off+j]];
      ++chunks;off+=n;
     }
    }
   }
   cof_pending_cpu(st);
   for(auto x:st)assert(x!=PEND&&x!=WPEND);
   // Every candidate whose true outcome is valid (not REJ on either side) MUST be kept (not REJ).
   assert(st[2]!=REJ&&st[3]!=REJ); // cand 1
   assert(st[4]!=REJ&&st[5]!=REJ); // cand 2
   assert(st[6]!=REJ&&st[7]!=REJ); // cand 3
   assert(chunks<=max_chunks);
  }
 }
 // Issue #46 (ARCH-22): WDDM bounded slice/chunk controls & multi-slice 128-bit cofactor simulation.
 {
  auto p=gnfs::DispatchPolicy::select("bounded",false);
  assert(p.wide_cof_max_curves==4);
  assert(p.wide_cof_brent_steps==65536);
  assert(p.cof_brent_steps==131072);
  assert(p.fk_max_tasks==(uint64_t(1)<<20));

  // Query helpers in bounded mode.
  assert(p.wide_curves_per_slice(16)==4);
  assert(p.wide_curves_per_slice(4)==4);
  assert(p.wide_curves_per_slice(2)==2);
  assert(p.wide_curves_per_slice(0)==0);
  assert(p.wide_brent_steps_per_slice(200000)==65536);
  assert(p.wide_brent_steps_per_slice(65536)==65536);
  assert(p.wide_brent_steps_per_slice(1000)==1000);
  assert(p.wide_brent_steps_per_slice(0)==0);
  assert(p.fk_task_chunk_size(uint64_t(1)<<22)==(uint64_t(1)<<20));
  assert(p.fk_task_chunk_size(512)==512);
  assert(p.fk_task_chunk_size(0)==0);

  // Setters with valid boundary and interior values.
  p.set_wide_cof_max_curves("1");assert(p.wide_cof_max_curves==1&&p.wide_curves_per_slice(10)==1);
  p.set_wide_cof_max_curves("1024");assert(p.wide_cof_max_curves==1024&&p.wide_curves_per_slice(2000)==1024);
  p.set_wide_cof_max_curves("3");assert(p.wide_cof_max_curves==3&&p.wide_curves_per_slice(8)==3);
  p.set_wide_cof_brent_steps("1024");assert(p.wide_cof_brent_steps==1024&&p.wide_brent_steps_per_slice(5000)==1024);
  p.set_wide_cof_brent_steps("16777216");assert(p.wide_cof_brent_steps==16777216);
  p.set_wide_cof_brent_steps("32768");assert(p.wide_cof_brent_steps==32768&&p.wide_brent_steps_per_slice(100000)==32768);
  p.set_cof_brent_steps("1024");assert(p.cof_brent_steps==1024);
  p.set_cof_brent_steps("16777216");assert(p.cof_brent_steps==16777216);
  p.set_cof_brent_steps("65536");assert(p.cof_brent_steps==65536);
  p.set_fk_max_tasks("1024");assert(p.fk_max_tasks==1024&&p.fk_task_chunk_size(5000)==1024);
  p.set_fk_max_tasks("16777216");assert(p.fk_max_tasks==16777216);
  p.set_fk_max_tasks("4096");assert(p.fk_max_tasks==4096&&p.fk_task_chunk_size(10000)==4096);

  // Throughput mode ignores all bounded caps.
  auto tp=gnfs::DispatchPolicy::select("throughput",true);
  assert(!tp.bounded);
  assert(tp.wide_curves_per_slice(5000)==5000);
  assert(tp.wide_brent_steps_per_slice(50000000)==50000000);
  assert(tp.fk_task_chunk_size(50000000)==50000000);

  // Invalid range rejections for every new setter (including env name in diagnostic).
  auto expect_invalid=[](auto fn,const char* env_name){
   bool threw=false;
   try{fn();}catch(const std::invalid_argument& e){
    threw=std::string(e.what()).find(env_name)!=std::string::npos;
   }
   assert(threw);
  };
  for(const auto& bad:{"","0","1025","-1","4x","99999999999999999999999999"}){
   expect_invalid([&]{p.set_wide_cof_max_curves(bad);},"GNFS_DISPATCH_WIDE_CURVES");
  }
  for(const auto& bad:{"","0","1023","16777217","-1","abc","99999999999999999999999999"}){
   expect_invalid([&]{p.set_wide_cof_brent_steps(bad);},"GNFS_DISPATCH_WIDE_BRENT_STEPS");
   expect_invalid([&]{p.set_cof_brent_steps(bad);},"GNFS_DISPATCH_COF_BRENT_STEPS");
   expect_invalid([&]{p.set_fk_max_tasks(bad);},"GNFS_DISPATCH_FK_MAX_TASKS");
  }

  // Multi-slice checkpointed 128-bit cofactoring simulation.
  // Each job runs Brent slices (wide_brent_steps_per_slice) then ECM curve slices
  // (wide_curves_per_slice). If budget/chunks exhaust mid-slice, unresolved WPEND jobs
  // MUST hand off safely to CPU (never false-rejected).
  enum State : uint32_t { DONE=1, REJ=UINT32_MAX-1, CPU=UINT32_MAX, WPEND=UINT32_MAX-3 };
  struct WideJobSpec {
   bool needs_cpu_immediately;
   uint64_t brent_split_at; // UINT64_MAX if Brent does not split
   uint64_t ecm_split_at;   // UINT64_MAX if ECM does not split (true reject)
   State expected_full;
  };
  const uint64_t kTotalBrent=262144;
  const uint64_t kTotalCurves=12;
  const std::vector<WideJobSpec> specs={
   {false, 40000,      UINT64_MAX, DONE}, // splits in Brent slice 1
   {false, 190000,     UINT64_MAX, DONE}, // splits in Brent slice 3
   {false, UINT64_MAX, 5,          DONE}, // splits in ECM slice 2
   {false, UINT64_MAX, UINT64_MAX, REJ }, // true reject only after all Brent + ECM slices finish
   {false, UINT64_MAX, 11,         DONE}, // splits on final ECM curve
   {true,  UINT64_MAX, UINT64_MAX, CPU }, // >128-bit or unrepresentable -> immediate CPU fallback
  };
  auto run_wide_sim=[&](const gnfs::DispatchPolicy& pol,double ms_per_slice,
                        uint64_t& chunks_used,uint64_t& brent_slices,uint64_t& ecm_slices){
   std::vector<uint32_t> state(specs.size(),WPEND);
   std::vector<uint64_t> brent_done(specs.size(),0);
   std::vector<uint64_t> curves_done(specs.size(),0);
   chunks_used=0;brent_slices=0;ecm_slices=0;
   double elapsed_ms=0.0;
   if(pol.gpu_cofactor_enabled()){
    // Phase 1: checkpointed 128-bit Brent slices.
    uint64_t brent_rem=kTotalBrent;
    while(brent_rem>0&&pol.can_launch_cof_chunk(elapsed_ms,chunks_used)){
     bool any_pending=false;
     for(size_t i=0;i<specs.size();++i)if(state[i]==WPEND)any_pending=true;
     if(!any_pending)break;
     uint64_t step=pol.wide_brent_steps_per_slice(brent_rem);
     for(size_t i=0;i<specs.size();++i){
      if(state[i]!=WPEND)continue;
      if(specs[i].needs_cpu_immediately){state[i]=CPU;continue;}
      brent_done[i]+=step;
      if(specs[i].brent_split_at<=brent_done[i])state[i]=DONE;
     }
     brent_rem-=step;
     ++chunks_used;++brent_slices;elapsed_ms+=ms_per_slice;
    }
    // Phase 2: checkpointed 128-bit ECM curve slices.
    uint64_t curves_rem=kTotalCurves;
    while(curves_rem>0&&pol.can_launch_cof_chunk(elapsed_ms,chunks_used)){
     bool any_pending=false;
     for(size_t i=0;i<specs.size();++i)if(state[i]==WPEND)any_pending=true;
     if(!any_pending)break;
     uint64_t batch=pol.wide_curves_per_slice(curves_rem);
     for(size_t i=0;i<specs.size();++i){
      if(state[i]!=WPEND)continue;
      if(specs[i].needs_cpu_immediately){state[i]=CPU;continue;}
      curves_done[i]+=batch;
      if(specs[i].ecm_split_at<curves_done[i])state[i]=DONE;
      else if(curves_done[i]>=kTotalCurves)state[i]=REJ;
     }
     curves_rem-=batch;
     ++chunks_used;++ecm_slices;elapsed_ms+=ms_per_slice;
    }
   }
   // Finalize: any remaining WPEND jobs hand off to CPU (NEVER rejected).
   for(auto& s:state)if(s==WPEND)s=CPU;
   return state;
  };

  // Case A: Sufficient budget completes all 4 Brent slices + 3 ECM slices with exact outcomes.
  {
   auto pol=gnfs::DispatchPolicy::select("bounded",false);
   pol.set_wide_cof_brent_steps("65536");
   pol.set_wide_cof_max_curves("4");
   pol.set_cof_max_chunks("32");
   pol.set_cof_time_budget_ms("250");
   uint64_t chunks=0,bs=0,es=0;
   auto st=run_wide_sim(pol,10.0,chunks,bs,es);
   assert(bs==4&&es==3&&chunks==7);
   for(size_t i=0;i<specs.size();++i)assert(st[i]==specs[i].expected_full);
  }
  // Case B: Chunk-cap cutoff at every boundary 0..7 produces ZERO false rejections.
  for(uint64_t cap=0;cap<=7;++cap){
   auto pol=gnfs::DispatchPolicy::select("bounded",false);
   pol.set_wide_cof_brent_steps("65536");
   pol.set_wide_cof_max_curves("4");
   pol.set_cof_max_chunks(std::to_string(cap));
   pol.set_cof_time_budget_ms("1000");
   uint64_t chunks=0,bs=0,es=0;
   auto st=run_wide_sim(pol,1.0,chunks,bs,es);
   assert(chunks==cap);
   for(size_t i=0;i<specs.size();++i){
    assert(st[i]!=WPEND);
    if(specs[i].expected_full!=REJ)assert(st[i]!=REJ); // zero false rejections!
   }
   if(cap<7)assert(st[3]==CPU); // unfinished reject job safely falls back to CPU
   else assert(st[3]==REJ);
  }
  // Case C: Time-budget cutoff mid-slice hands off remaining WPEND jobs to CPU safely.
  {
   auto pol=gnfs::DispatchPolicy::select("bounded",false);
   pol.set_wide_cof_brent_steps("65536");
   pol.set_wide_cof_max_curves("4");
   pol.set_cof_max_chunks("64");
   pol.set_cof_time_budget_ms("25.0");
   uint64_t chunks=0,bs=0,es=0;
   auto st=run_wide_sim(pol,10.0,chunks,bs,es);
   assert(chunks==3&&bs==3&&es==0); // launches at 0, 10, 20 ms; stops at 30 >= 25 ms
   assert(st[0]==DONE&&st[1]==DONE);
   assert(st[2]==CPU&&st[3]==CPU&&st[4]==CPU&&st[5]==CPU);
  }
 }
 std::cout<<"bounded cofactor policy, WDDM slice controls and two-phase short-circuit OK\n";
}
