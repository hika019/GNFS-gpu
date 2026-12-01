#pragma once
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gnfs {
// One synchronous batch at a time. Reuse workers (and their prime caches)
// across tiles; the caller retains ownership of all batch data until run returns.
class VerifyPool {
 std::mutex mutex_;
 std::condition_variable ready_, done_;
 std::vector<std::thread> workers_;
 std::function<void(size_t)> task_;
 std::exception_ptr error_;
 size_t generation_=0, active_=0, remaining_=0, count_=0;
 bool stop_=false;
 void worker(size_t id){
  size_t seen=0;
  std::unique_lock<std::mutex> lock(mutex_);
  for(;;){
   ready_.wait(lock,[&]{return stop_||(generation_!=seen&&id<active_);});
   if(stop_)return;
   seen=generation_;auto count=count_, step=active_;
   lock.unlock();std::exception_ptr error;
   try{for(size_t x=id;x<count;x+=step)task_(x);}catch(...){error=std::current_exception();}
   lock.lock();if(error&&!error_)error_=error;
   if(!--remaining_)done_.notify_one();
  }
 }
public:
 VerifyPool()=default;
 VerifyPool(const VerifyPool&)=delete;
 ~VerifyPool(){
  {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}ready_.notify_all();
  for(auto& t:workers_)t.join();
 }
 template<class Task>void run(size_t count,Task task,size_t per_worker=64){
  if(!count)return;
  size_t active=std::min<size_t>(std::max(1u,std::thread::hardware_concurrency()),(count-1)/std::max<size_t>(1,per_worker)+1);
  if(active==1){for(size_t x=0;x<count;x++)task(x);return;}
  std::unique_lock<std::mutex> lock(mutex_);
  // Grow only as needed. New workers cannot see task_ until the lock is released.
  while(workers_.size()<active){size_t id=workers_.size();workers_.emplace_back([this,id]{worker(id);});}
  task_=std::move(task);count_=count;active_=remaining_=active;error_=nullptr;++generation_;
  ready_.notify_all();done_.wait(lock,[&]{return remaining_==0;});
  task_={};if(error_)std::rethrow_exception(error_);
 }
};
}
