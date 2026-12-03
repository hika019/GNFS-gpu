#include "src/core.hpp"
#include "src/driver.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
using namespace gnfs;

struct Buffer {
 Driver& d; CUdeviceptr p=0;
 Buffer(Driver& driver,size_t bytes):d(driver){d.check(d.cuMemAlloc_v2(&p,std::max<size_t>(4,bytes)),"bitmap allocation");}
 ~Buffer(){d.cuMemFree_v2(p);}
 void put(const void* data,size_t bytes,size_t offset=0){d.check(d.cuMemcpyHtoD_v2(p+offset,data,bytes),"bitmap upload");}
 void get(void* data,size_t bytes,size_t offset=0){d.check(d.cuMemcpyDtoH_v2(data,p+offset,bytes),"bitmap download");}
};
static V pop(V x){V n=0;while(x){x&=x-1;++n;}return n;}
static void check_case(Driver& d,V n,int pattern){
 V nw=V((U(n)+31)/32);bool large=n==UINT32_MAX;
 V word=pattern==0?0:pattern==1?UINT32_MAX:0xaaaaaaaa;
 Buffer bits(d,U(nw)*4),rank(d,(U(nw)+2)*4),count(d,12);
 std::vector<V> host;
 if(large){
  d.check(d.cuMemsetD8_v2(bits.p,pattern==1?255:pattern==0?0:170,U(nw)*4),"fill max bitmap");
 }else{
  std::mt19937 rng(137);
  host.resize(nw);for(auto& x:host)x=pattern==2?rng():word;
  if(nw)bits.put(host.data(),host.size()*4);
 }
 if(nw&&(n&31)){V tail=(large?word:host.back())&((V(1)<<(n&31))-1);bits.put(&tail,4,U(nw-1)*4);if(!large)host.back()=tail;}
 const V canary=0x1234abcd;rank.put(&canary,4);rank.put(&canary,4,(U(nw)+1)*4);
 V counts[3]={canary,canary,canary};count.put(counts,12);
 gpu_bitmap_rank(bits.p,rank.p+4,count.p+4,nw);
 d.check(d.cuCtxSynchronize(),"rank completion");
 count.get(counts,12);assert(counts[0]==canary&&counts[2]==canary);
 V guard=0;rank.get(&guard,4);assert(guard==canary);rank.get(&guard,4,(U(nw)+1)*4);assert(guard==canary);
 std::vector<V> prefix(nw&&!large?nw:0);U total=0;
 if(large)total=U(pop(word))*(nw-1)+pop(word&0x7fffffff);
 else for(V w=0;w<nw;w++){prefix[w]=V(total);total+=pop(host[w]);}
 assert(counts[1]==total);
 if(!n){std::cout<<"empty bitmap count and guards OK\n";return;}
 std::vector<V> positions;
 if(!large){positions.resize(n);for(V i=0;i<n;i++)positions[i]=i;}
 else{
  for(U i=0;i<n;i+=U(n)/257+1)positions.push_back(V(i));
  for(U x:{U(1),U(32),U(128),U(4096),U(524288),U(n)})for(I k:{I(-1),I(0),I(1)})if(I(x)+k>=0&&U(I(x)+k)<n)positions.push_back(V(I(x)+k));
 }
 V probes=V(positions.size());std::vector<V> got_rank(probes),present(probes);std::vector<Candidate> coords(probes);
 Buffer ps(d,U(probes)*4),rs(d,U(probes)*4),hs(d,U(probes)*4),cs(d,U(probes)*sizeof(Candidate));ps.put(positions.data(),U(probes)*4);
 Tile tile{};tile.a0=2;tile.a1=-1;tile.b0=-3;tile.b1=2;tile.lo=-31;tile.j0=-17;tile.w=large?65535:17;tile.h=large?65537:V((U(n)+16)/17);
 d.launch("bitmap_rank_probe",(probes+127)/128,128,probes,tile,ps.p,bits.p,rank.p+4,rs.p,hs.p,cs.p);
 d.check(d.cuCtxSynchronize(),"bitmap probes");rs.get(got_rank.data(),U(probes)*4);hs.get(present.data(),U(probes)*4);cs.get(coords.data(),U(probes)*sizeof(Candidate));
 for(V k=0;k<probes;k++){
  V pos=positions[k],w=pos/32,b=pos%32,bits_word=large?word:host[w];
  U before=large?U(pop(word))*w:prefix[w];
  assert(got_rank[k]==before+pop(bits_word&((V(1)<<b)-1)));
  assert(present[k]==((bits_word>>b)&1));
  I i=I(pos%tile.w)+tile.lo,j=I(pos/tile.w)+tile.j0;
  assert(coords[k].pos==pos&&coords[k].a==tile.a0*i+tile.a1*j&&coords[k].b==tile.b0*i+tile.b1*j);
 }
 if(!large){
  std::vector<V> expected;for(V i=0;i<n;i++)if((host[i/32]>>(i%32))&1)expected.push_back(i);
  Buffer list(d,std::max<U>(1,total)*4);std::vector<V> actual(expected.size());
  d.launch("bits_list",(nw+127)/128,128,nw,bits.p,rank.p+4,list.p);d.check(d.cuCtxSynchronize(),"candidate order");
  if(total)list.get(actual.data(),total*4);assert(actual==expected);
 }
 std::cout<<"points="<<n<<" pattern="<<pattern<<" selected="<<total<<" rank, point, order and guards OK\n";
}
int main(){try{
 Driver d;
 // The diagnostic must report the first differing word, and retain its sentinel
 // when all words match (including an empty comparison).
 {V a[3]={1,2,3},b[3]={1,7,8};Buffer x(d,12),y(d,12),first(d,4);x.put(a,12);y.put(b,12);
  for(V n:{0u,3u}){V mismatch=UINT32_MAX;first.put(&mismatch,4);d.launch("bitmap_compare",1,128,n,x.p,y.p,first.p);d.check(d.cuCtxSynchronize(),"bitmap mismatch probe");first.get(&mismatch,4);assert(mismatch==(n?1u:UINT32_MAX));}
  y.put(a,12);V mismatch=UINT32_MAX;first.put(&mismatch,4);d.launch("bitmap_compare",1,128,V(3),x.p,y.p,first.p);d.check(d.cuCtxSynchronize(),"matching bitmap probe");first.get(&mismatch,4);assert(mismatch==UINT32_MAX);
 }
 for(V n:{0u,1u,31u,32u,33u,4063u,4096u,4097u,524287u,524288u,524289u,UINT32_MAX})
  for(int pattern=0;pattern<3;pattern++)check_case(d,n,pattern);
 std::cout<<"bitmap scan boundaries through maximum logical tile OK\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
