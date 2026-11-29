#pragma once
#include "core.hpp"
#include <algorithm>
#include <numeric>
#include <set>
#include <unordered_map>
#include <string>
#include <iostream>
#include <iterator>
namespace gnfs {
using Ids=std::vector<size_t>;
template<class T>static std::vector<T> sx(const std::vector<T>& a,const std::vector<T>& b){std::vector<T> c;std::set_symmetric_difference(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(c));return c;}
// Each history node is an XOR of two earlier nodes.  Expanding in reverse
// topological order cancels duplicate subexpressions before visiting leaves.
struct History{size_t leaves;std::vector<std::pair<size_t,size_t>> nodes;explicit History(size_t n):leaves(n){}size_t merge(size_t a,size_t b){nodes.emplace_back(a,b);return leaves+nodes.size()-1;}Ids expand(size_t h)const{std::set<size_t,std::greater<size_t>> pending{h};Ids result;auto toggle=[&](size_t k){if(!pending.erase(k))pending.insert(k);};while(!pending.empty()){size_t k=*pending.begin();pending.erase(pending.begin());if(k<leaves)result.push_back(k);else{auto x=nodes.at(k-leaves);toggle(x.first);toggle(x.second);}}std::reverse(result.begin(),result.end());return result;}};
template<class Relation>static std::vector<Ids> dependencies(const std::vector<Relation>& rs,U limit,bool verbose=true){
 std::unordered_map<std::string,size_t> col;std::vector<Ids> rows(rs.size());std::vector<std::set<size_t>> incident;for(size_t i=0;i<rs.size();i++)for(auto& k:rs[i].odd){auto [it,newcol]=col.emplace(k,col.size());if(newcol)incident.emplace_back();size_t c=it->second;rows[i].push_back(c);incident[c].insert(i);}for(auto& row:rows)std::sort(row.begin(),row.end());
 std::vector<size_t> queue;for(size_t c=0;c<incident.size();c++)if(incident[c].size()<=2&&incident[c].size()>0)queue.push_back(c);std::vector<bool> live(rs.size(),true);std::vector<size_t> hist(rs.size());std::iota(hist.begin(),hist.end(),0);History history(rs.size());size_t singles=0,merges=0;
 auto remove=[&](size_t i){live[i]=false;for(size_t k:rows[i]){auto& v=incident[k];v.erase(i);if(v.size()==1||v.size()==2)queue.push_back(k);}};
 auto insert=[&](size_t i){live[i]=true;for(size_t k:rows[i]){auto& v=incident[k];v.insert(i);if(v.size()==1||v.size()==2)queue.push_back(k);}};
 for(size_t at=0;at<queue.size();at++){auto& v=incident[queue[at]];if(v.size()==1){size_t i=*v.begin();remove(i);++singles;}else if(v.size()==2){size_t i=*v.begin(),j=*v.rbegin();auto r=sx(rows[i],rows[j]);size_t h=history.merge(hist[i],hist[j]);remove(i);remove(j);rows[i]=std::move(r);rows[j].clear();hist[i]=h;insert(i);++merges;}}
 // The structured elimination has preserved the kernel. Solve the reduced
 // matrix by sparse Gaussian elimination, storing histories as a DAG.
 std::vector<std::pair<Ids,size_t>> piv(col.size());std::vector<Ids> deps;size_t rank=0;
 for(size_t i=0;i<rs.size();i++)if(live[i]){auto row=std::move(rows[i]);size_t comb=hist[i];bool inserted=false;while(!row.empty()){auto& p=piv[row.front()];if(p.first.empty()){p={std::move(row),comb};inserted=true;rank++;break;}row=sx(row,p.first);comb=history.merge(comb,p.second);}if(!inserted){auto d=history.expand(comb);if(!d.empty())deps.push_back(std::move(d));if(limit&&deps.size()>=limit)break;}}
 if(verbose)std::cerr<<"filter: "<<std::count(live.begin(),live.end(),true)<<" rows, singleton_removed="<<singles<<" degree2_merged="<<merges<<" reduced_rank="<<rank<<" dependencies="<<deps.size()<<"\n";return deps;
}
}
