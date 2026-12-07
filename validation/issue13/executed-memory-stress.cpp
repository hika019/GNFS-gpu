#include "src/wide.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
int gnfs_collect_main(int,char**);
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static void environment(const char* key,const char* value){
#ifdef _WIN32
 if(_putenv_s(key,value))throw std::runtime_error("cannot configure stress environment");
#else
 if(setenv(key,value,1))throw std::runtime_error("cannot configure stress environment");
#endif
}
int main(int argc,char** argv){try{
 if(argc!=5)throw std::runtime_error("usage: memory_stress ROOT SECONDS INFLIGHT POLY");
 fs::path root=fs::canonical(argv[1]),poly=fs::canonical(argv[4]);
 unsigned seconds=std::stoul(argv[2]),inflight=std::stoul(argv[3]);if(!seconds||!inflight)throw std::runtime_error("positive duration/inflight required");
 std::map<unsigned,std::vector<std::string>> reference;
 const std::string N="114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541";
 auto started=Clock::now();unsigned iteration=0;
 while(std::chrono::duration<double>(Clock::now()-started).count()<seconds){
  unsigned shape=iteration%2;bool fallback=(iteration/2)%2;
  auto folder=root/"current";if(!fs::create_directory(folder))throw std::runtime_error("stress current directory already exists");
  environment("GNFS_FUSED_SIEVE","1");
  environment("GNFS_FUSED_BUCKET_CAP",fallback?"1":"");environment("GNFS_FUSED_SPILL_CAP",fallback?"1":"");environment("GNFS_FUSED_LIST_CAP",fallback?"1":"");
  std::vector<std::string> command={"memory_stress",N,"--poly-file",poly.string(),"--B","6000000","--lp","268435456","--k","2",
   "--width",shape?"8192":"16384","--height","8192","--q-min","1000000","--q-max","1003000","--q-tiles","8",
   "--tiles","128","--log-every","128","--gpu-inflight",std::to_string(inflight),"--gpu-dispatch-profile","throughput","--sieve-only","--relation-dir",folder.string()};
  std::vector<char*> args;for(auto& x:command)args.push_back(x.data());
  auto before=Clock::now();int result=gnfs_collect_main(int(args.size()),args.data());if(result)throw std::runtime_error("collector failed: "+std::to_string(result));
  std::vector<std::string> rows;unsigned shards=0;
  for(auto& entry:fs::directory_iterator(folder))if(entry.path().extension()==".rels"){
   ++shards;std::ifstream input(entry.path());std::string line;while(std::getline(input,line))if(!line.empty()&&line[0]!='#')rows.push_back(line);
  }
  if(shards!=128||rows.empty())throw std::runtime_error("missing stress certificates");
  std::sort(rows.begin(),rows.end());auto found=reference.find(shape);
  if(found==reference.end()){
   if(fallback)throw std::runtime_error("reference must precede forced fallback");reference[shape]=rows;
   std::ofstream output(root/("reference-"+std::to_string(shape)+".txt"));for(auto& row:rows)output<<row<<'\n';
  }else if(found->second!=rows)throw std::runtime_error("stress certificate mismatch: shape="+std::to_string(shape)+" fallback="+std::to_string(fallback));
  auto m=gnfs::gpu_memory_stats();
  std::cout<<"stress_sample iteration="<<iteration<<" shape="<<shape<<" fallback="<<fallback<<" inflight="<<inflight<<" elapsed_seconds="<<std::chrono::duration<double>(Clock::now()-started).count()
   <<" batch_seconds="<<std::chrono::duration<double>(Clock::now()-before).count()<<" reports="<<rows.size()<<" reserved="<<m.reserved<<" reserved_peak="<<m.reserved_peak<<" requested="<<m.requested_live<<" live_rounded="<<m.bucket_live<<" free_cached="<<m.cached_free<<" allocs="<<m.allocs<<" hits="<<m.cache_hits<<" evictions="<<m.trims<<" certificates_match=1\n"<<std::flush;
  // Only remove this harness's newly-created direct child after resolving it.
  if(fs::canonical(folder).parent_path()!=root)throw std::runtime_error("unsafe stress cleanup target");fs::remove_all(folder);
  ++iteration;
 }
 if(iteration<4)throw std::runtime_error("duration too short to exercise both shapes and fallback states");
 std::cout<<"stress_complete iterations="<<iteration<<" elapsed_seconds="<<std::chrono::duration<double>(Clock::now()-started).count()<<" certificates_match=1\n"<<std::flush;
 return 0;
}catch(const std::exception& e){std::cerr<<"stress_error: "<<e.what()<<'\n';return 2;}}
