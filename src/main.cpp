#include "wide.hpp"
#include "limbs.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <random>
#include <sstream>
#include <numeric>
using namespace gnfs;
using Big=boost::multiprecision::cpp_int;
using P=std::vector<Big>;
using F=std::vector<U>;
static Big ab(Big x){return x<0?-x:x;}
static Big bm(Big x,const Big& n){x%=n;if(x<0)x+=n;return x;}
static Big bgcd(Big a,Big b){a=ab(a);b=ab(b);while(b!=0){Big t=a%b;a=b;b=t;}return a;}
static U bits(const Big& x){return x==0?0:U(boost::multiprecision::msb(ab(x)))+1;}
static Big power(Big a,U e){Big r=1;while(e){if(e&1)r*=a;e>>=1;if(e)a*=a;}return r;}
static Big iroot(const Big& n,V d){if(n<=1)return n;if(d==2)return boost::multiprecision::sqrt(n);Big x=Big(1)<<((bits(n)+d-1)/d);for(;;){Big y=((d-1)*x+n/power(x,d-1))/d;if(y>=x)return x;x=std::move(y);}}
struct Polynomial{P c;Big m;V degree()const{return V(c.size()-1);}};
static U modb(const Big& a,U p){return bm(a,Big(p)).convert_to<U>();}
static U eval(const Polynomial& f,U r,U p){U x=0;for(size_t i=f.c.size();i--;)x=add(mul(x,r,p),modb(f.c[i],p),p);return x;}
static U deriv(const Polynomial& f,U r,U p){U x=0;for(size_t i=f.c.size();i-->1;)x=add(mul(x,r,p),mul(i%p,modb(f.c[i],p),p),p);return x;}
static void trim(F& a){while(!a.empty()&&!a.back())a.pop_back();}
static F fsub(F a,const F& b,U p){a.resize(std::max(a.size(),b.size()));for(size_t i=0;i<b.size();i++)a[i]=sub(a[i],b[i],p);trim(a);return a;}
static F frem(F a,const F& b,U p){if(b.empty())throw std::logic_error("zero polynomial divisor");U g=0,iv=inv(b.back(),p,g);if(g!=1)throw std::logic_error("nonfield modulus");trim(a);while(a.size()>=b.size()){size_t k=a.size()-b.size();U x=mul(a.back(),iv,p);for(size_t j=0;j<b.size();j++)a[k+j]=sub(a[k+j],mul(x,b[j],p),p);trim(a);}return a;}
static F fquot(F a,const F& b,U p){F q(a.size()-b.size()+1);U g=0,iv=inv(b.back(),p,g);while(a.size()>=b.size()){size_t k=a.size()-b.size();U x=mul(a.back(),iv,p);q[k]=x;for(size_t j=0;j<b.size();j++)a[k+j]=sub(a[k+j],mul(x,b[j],p),p);trim(a);}if(!a.empty())throw std::logic_error("nonexact polynomial quotient");trim(q);return q;}
static F fgcd(F a,F b,U p){while(!b.empty()){F c=frem(a,b,p);a=std::move(b);b=std::move(c);}if(!a.empty()){U g=0,iv=inv(a.back(),p,g);for(auto& x:a)x=mul(x,iv,p);}return a;}
static F fmul(const F& a,const F& b,const F& f,U p){if(a.empty()||b.empty())return {};F c(a.size()+b.size()-1);for(size_t i=0;i<a.size();i++)for(size_t j=0;j<b.size();j++)c[i+j]=add(c[i+j],mul(a[i],b[j],p),p);return frem(c,f,p);}
static F fpow(F a,U e,const F& f,U p){F r{1};a=frem(a,f,p);while(e){if(e&1)r=fmul(r,a,f,p);e>>=1;if(e)a=fmul(a,a,f,p);}return r;}
static F reduced(const Polynomial& f,U p){F a;for(auto& x:f.c)a.push_back(modb(x,p));return a;}
static bool inert(const Polynomial& f,V p){F a=reduced(f,p),x{0,1},h=x;V d=f.degree();for(V i=1;i<=d;i++){h=fpow(h,p,a,p);if(i<=d/2&&fgcd(a,fsub(h,x,p),p).size()>1)return false;}return h==x;}
static void split_roots(F a,U p,std::vector<V>& out,std::mt19937_64& rng){if(a.size()<2)return;if(a.size()==2){U g=0,iv=inv(a[1],p,g);out.push_back(V(mul(sub(0,a[0],p),iv,p)));return;}for(;;){F z(a.size()-1);for(auto& v:z)v=rng()%p;F h=fgcd(a,fsub(fpow(z,(p-1)/2,a,p),F{1},p),p);if(h.size()>1&&h.size()<a.size()){split_roots(h,p,out,rng);split_roots(fquot(a,h,p),p,out,rng);return;}}}
static std::vector<V> roots(const Polynomial& f,V p){std::vector<V> out;if(p<64){for(V r=0;r<p;r++)if(!eval(f,r,p))out.push_back(r);}else{F a=reduced(f,p),x{0,1};F h=fgcd(a,fsub(fpow(x,p,a,p),x,p),p);std::mt19937_64 rng(p);split_roots(h,p,out,rng);}std::sort(out.begin(),out.end());return out;}
static Polynomial choose(const Big& N,V d,U attempts,U witness_budget){Big m=iroot(N,d);for(U i=0;i<attempts&&m>=2;i++,--m){Big x=N;Polynomial f;f.m=m;for(V j=0;j<d;j++){f.c.push_back(x%m);x/=m;}if(x!=1||f.c[0]==0)continue;f.c.push_back(1);U tried=0;for(U p=3;p<=UINT32_MAX&&tried<witness_budget;p+=2)if(p%4==3&&prime(p)){++tried;if(inert(f,V(p)))return f;}}throw std::runtime_error("polynomial selection budget exhausted; change --degree/--poly-attempts/--poly-primes");}
static Big homogeneous(const P& c,I a,I b){Big v=c.back(),bp=1;for(size_t i=c.size()-1;i--;){bp*=b;v=v*a+c[i]*bp;}return v;}
static Big norm(const Polynomial& f,Candidate c,int side){return side?homogeneous(f.c,c.a,c.b):Big(c.a)-f.m*c.b;}
static P pmul(const P& a,const P& b,const Polynomial& f,const Big& n=0){size_t d=f.degree();P t(2*d-1);for(size_t i=0;i<d;i++)for(size_t j=0;j<d;j++)t[i+j]+=a[i]*b[j];for(size_t k=t.size();k-->d;)for(size_t j=0;j<d;j++)t[k-d+j]-=t[k]*f.c[j];t.resize(d);if(n!=0)for(auto& x:t)x=bm(x,n);return t;}
static P one(V d){P r(d);r[0]=1;return r;}
static P ppow(P a,Big e,const Polynomial& f,const Big& n){P r=one(f.degree());while(e>0){if((e&1)!=0)r=pmul(r,a,f,n);e>>=1;if(e!=0)a=pmul(a,a,f,n);}return r;}
static Big peval(const P& a,const Big& m,const Big& n){Big x=0;for(size_t i=a.size();i--;)x=bm(x*m+a[i],n);return x;}
static bool square_root(const P& A,const Polynomial& f,U budget,P& out){V d=f.degree();Big R=1;for(auto& x:f.c)R=std::max(R,Big(1+ab(x)));Big M=Big(d)*d*R*power(R,d-1);Big amax=0;for(auto& x:A)amax=std::max(amax,ab(x));if(amax==0){out=A;return true;}
 // Root bound + Lagrange interpolation. |1/f'(alpha)| <= M^(d-1) by nonzero integral discriminant.
 Big bound=Big(d)*iroot(Big(d)*amax*power(R,d-1),2)+d;bound*=power(1+R,d-1)*power(M,d-1);
 U tried=0;for(U p=3;p<=UINT32_MAX&&tried<budget;p+=2)if(p%4==3&&prime(p)){++tried;if(!inert(f,V(p)))continue;Big Q=power(Big(p),d);P a=A;for(auto& x:a)x=bm(x,p);if(a==P(d))continue;P root=ppow(a,(Q+1)/4,f,p);if(pmul(root,root,f,p)!=a)return false;P y=ppow(root,Q-2,f,p);Big modulus=p;for(;;){P z=pmul(A,y,f,modulus);for(auto& x:z)if(x>modulus/2)x-=modulus;if(pmul(z,z,f)==A){out=std::move(z);return true;}if(modulus>2*bound)return false;Big next=modulus*modulus;P v=pmul(A,pmul(y,y,f,next),f,next);for(auto& x:v)x=-x;v[0]+=3;y=pmul(y,v,f,next);for(auto& x:y)x=bm(x*((next+1)/2),next);modulus=std::move(next);}}return false;}
struct Root{V p,mod,r;};
static void lifts(std::vector<Root>& out,const Polynomial& f,int side,V p,V maxpower){std::vector<V> rr=side?roots(f,p):std::vector<V>{V(modb(f.m,p))};U m=p;while(!rr.empty()){for(V r:rr)out.push_back({p,V(m),r});if(m>maxpower/p)break;U next=m*p;std::vector<V> newr;for(U r:rr){if(!side){newr.push_back(V(modb(f.m,next)));continue;}U g=0,d=deriv(f,r,p),v=eval(f,r,next)/m;if(d){U iv=inv(d,p,g);newr.push_back(V(r+m*mul(sub(0,v,p),iv,p)));}else if(!v){for(U k=0;k<p;k++)newr.push_back(V(r+m*k));}}rr=std::move(newr);m=next;}}
static std::array<std::vector<Root>,2> factorbase(const Polynomial& f,V B,V maxpower){
 std::array<std::vector<Root>,2> r;V root=V(std::sqrt(double(B)));while(U(root+1)*(root+1)<=B)root++;while(U(root)*root>B)root--;
 std::vector<V> small;std::vector<bool> composite(size_t(root)+1);for(V p=2;p<=root;p++)if(!composite[p]){small.push_back(p);for(U m=U(p)*p;m<=root;m+=p)composite[size_t(m)]=true;}
 constexpr U segment=1<<18;for(U lo=2;lo<=B;lo+=segment){U hi=std::min<U>(U(B)+1,lo+segment);std::vector<bool> marked(size_t(hi-lo));for(V p:small){if(U(p)*p>=hi)break;U begin=std::max<U>(U(p)*p,((lo+p-1)/p)*p);for(U m=begin;m<hi;m+=p)marked[size_t(m-lo)]=true;}for(U p=lo;p<hi;p++)if(!marked[size_t(p-lo)]){lifts(r[0],f,0,V(p),maxpower);lifts(r[1],f,1,V(p),maxpower);}}
 return r;
}
static std::vector<Entry> entries(const std::vector<Root>& rs,Tile t){std::vector<Entry> es;es.reserve(rs.size());for(auto z:rs){U m=z.mod,r=z.r,A=sub(mod(t.a0,m),mul(r,mod(t.b0,m),m),m),C=sub(mod(t.a1,m),mul(r,mod(t.b1,m),m),m),d=gcd(A,m),step=m/d,g=0,sl=step==1?0:sub(0,inv(A/d,step,g),step);if(step>1&&g!=1)throw std::logic_error("inverse");es.push_back({z.p,z.mod,z.r,weight(z.p),V(step),V(sl),V(d),V(C)});}return es;}
static Tile lattice(V q,V r,V w,V h,I j0){Tile t{1,0,0,1,-I(w/2),j0,w,h};if(q){I a=q,b=0,c=r,d=1;for(;;){Big x=Big(a)*a+Big(b)*b,y=Big(c)*c+Big(d)*d;if(x>y){std::swap(a,c);std::swap(b,d);std::swap(x,y);}Big z=Big(a)*c+Big(b)*d;if(2*ab(z)<=x)break;Big rounded=z; if(z>=0)rounded+=x/2;else rounded-=x/2;I mu=(rounded/x).convert_to<I>();if(!mu)break;c-=mu*a;d-=mu*b;}t.a0=a;t.b0=b;t.a1=c;t.b1=d;} // check all corner coordinates and intermediate products
 for(I i:{t.lo,t.lo+I(w)-1})for(I j:{j0,j0+I(h)-1})for(auto uv:{std::pair<I,I>{t.a0,t.a1},{t.b0,t.b1}}){Big x=Big(uv.first)*i,y=Big(uv.second)*j,z=x+y;if(x<INT64_MIN||x>INT64_MAX||y<INT64_MIN||y>INT64_MAX||z<INT64_MIN||z>INT64_MAX)throw std::runtime_error("tile coordinate exceeds signed 64-bit representation");}return t;}
static std::vector<V> limbs(Big x,V L){x=ab(x);std::vector<V> a(L);for(auto& v:a){v=(x&UINT32_MAX).convert_to<V>();x>>=32;}if(x!=0)throw std::logic_error("limb conversion overflow");return a;}
static Big fromlimbs(const V* a,V L){Big x=0;for(V i=L;i--;){x<<=32;x+=a[i];}return x;}
struct Layout{WideSpec spec;std::vector<V> co,sg,bound;};
static Layout layout(const Polynomial& f,Tile t,const Big& bound){Big M=1;for(V pos:{V(0),t.w-1,(t.h-1)*t.w,t.w*t.h-1}){auto c=point(t,pos);M=std::max(M,Big(mag(c.a)));M=std::max(M,Big(mag(c.b)));}Big sum=0;for(auto& x:f.c)sum+=ab(x);Big normbound=std::max(Big(sum*power(M,f.degree())),Big((1+ab(f.m))*M));U L=(std::max(bits(normbound),bits(bound))+31)/32;if(L>UINT32_MAX/2)throw std::runtime_error("limb index representation exhausted");Layout l{{V(L),f.degree()},{},{},{}};P co{-f.m,1};co.insert(co.end(),f.c.begin(),f.c.end());for(auto& x:co){auto a=limbs(x,V(L));l.co.insert(l.co.end(),a.begin(),a.end());l.sg.push_back(x<0);}l.bound=limbs(bound,V(L));return l;}
// Independently enumerate the congruence rows, indexing only selected candidates.
using HitLists=std::array<std::vector<std::vector<V>>,2>;
static HitLists collect_hits(Tile t,const std::array<std::vector<Entry>,2>& es,const std::vector<Candidate>& cs){
 HitLists hits;std::vector<V> rank(size_t(t.w)*t.h,UINT32_MAX);for(size_t i=0;i<cs.size();i++){if(cs[i].pos>=rank.size()||rank[cs[i].pos]!=UINT32_MAX)throw std::logic_error("invalid candidate rank");rank[cs[i].pos]=V(i);}
 for(int side=0;side<2;side++){hits[side].resize(cs.size());for(auto e:es[side])for(V y=0;y<t.h;y++){auto r=row(e,t,y);for(V k=0;k<r.count;k++){V j=rank[y*t.w+r.first+k*r.step];if(j!=UINT32_MAX)hits[side][j].push_back(e.p);}}}return hits;
}
static WideBatch cpu_wide(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,const Layout& l){
 WideBatch out;out.points=U(t.w)*t.h;V L=l.spec.limbs;
 std::array<std::vector<U>,2> score{std::vector<U>(out.points),std::vector<U>(out.points)};
 for(int s=0;s<2;s++)for(auto e:es[s])for(V y=0;y<t.h;y++){auto r=row(e,t,y);for(V k=0;k<r.count;k++)score[s][y*t.w+r.first+k*r.step]+=e.weight;}
 std::vector<Candidate> cs;std::vector<V> norms,n(2*L),neg(L),tmp(L);U margin=U(o.k)*weight(o.lp)+o.slack+128;
 for(V i=0;i<out.points;i++){auto c=point(t,i);if(c.b<=0||gcd(mag(c.a),mag(c.b))!=1)continue;
 if(!wnorm(n.data(),neg.data(),tmp.data(),l.co.data(),l.sg.data(),1,L,c.a,c.b))throw std::logic_error("CPU limb overflow");
 if(wzero(n.data(),L)||(!o.all&&score[0][i]+margin<44*wfloorbits(n.data(),L)))continue;
 if(!wnorm(n.data()+L,neg.data(),tmp.data(),l.co.data()+2*L,l.sg.data()+2,l.spec.degree,L,c.a,c.b))throw std::logic_error("CPU limb overflow");
 if(wzero(n.data()+L,L)||(!o.all&&score[1][i]+margin<44*wfloorbits(n.data()+L,L)))continue;
 cs.push_back(c);norms.insert(norms.end(),n.begin(),n.end());}
 auto hits=collect_hits(t,es,cs);
 for(size_t i=0;i<cs.size();i++){V* r=norms.data()+i*2*L;for(int s=0;s<2;s++)for(V p:hits[s][i])while(!wrem(r+s*L,p,L))wdiv(r+s*L,p,L);
 if(wcmp(r,l.bound.data(),L)>0||wcmp(r+L,l.bound.data(),L)>0){out.rejected++;continue;}out.candidates.push_back(cs[i]);out.residuals.insert(out.residuals.end(),r,r+2*L);}
 return out;
}
static bool split(Big n,Options o,U seed,std::vector<V>& out){std::vector<Big> todo{n};while(!todo.empty()){Big x=todo.back();todo.pop_back();if(x==1)continue;if(x<=o.lp&&prime(x.convert_to<U>())){if(out.size()>=o.k)return false;out.push_back(x.convert_to<V>());continue;}if(out.size()+todo.size()+2>o.k)return false;Big d=0;if(x<=UINT64_MAX){U u=x.convert_to<U>();if(prime(u))return false;for(V i=0;i<4&&!d;i++)d=rho(u,seed+2*i,o.rho);for(V i=0;i<o.curves&&!d;i++)d=ecm(u,6+seed%100000+17*U(i),o.ecm_b1);}else{if(x%2==0)d=2;for(V j=0;j<4&&!d;j++){Big a=2,b=2,c=Big(seed)+2*j+1;for(V i=0;i<o.rho;i++){a=bm(a*a+c,x);b=bm(b*b+c,x);b=bm(b*b+c,x);Big g=bgcd(a-b,x);if(g>1){if(g<x)d=g;break;}}}}if(d<=1||d>=x||x%d!=0)return false;todo.push_back(d);todo.push_back(x/d);}return true;}
struct Rel{Candidate c;std::vector<std::string> odd;Big rat;};
static std::string key(int side,U p,U r=0){return std::to_string(side)+":"+std::to_string(p)+":"+std::to_string(r);}
static bool verify(const Polynomial& f,Tile t,const HitLists& hits,size_t ci,const std::vector<std::pair<V,V>>& chars,Options o,Candidate c,const V* res,V L,Rel& rel,const WideBatch& batch){if(c.b<=0||gcd(mag(c.a),mag(c.b))!=1||c.pos>=U(t.w)*t.h)return false;auto expected=point(t,c.pos);if(expected.a!=c.a||expected.b!=c.b)throw std::logic_error("candidate coordinate mismatch");rel.c=c;std::set<std::string> odd;auto toggle=[&](std::string k){if(!odd.erase(k))odd.insert(k);};for(int s=0;s<2;s++){Big n=norm(f,c,s);if(!s)rel.rat=n;if(n<0)toggle(key(2,s));n=ab(n);if(n==0)return false;std::vector<V> factors;for(V p:hits[s][ci])while(n%p==0){factors.push_back(p);n/=p;}if(n!=fromlimbs(res+s*L,L))throw std::logic_error("GPU/CPU residual certificate mismatch");std::vector<V> extra;size_t side=ci*2+s;
 if(!batch.factor_status.empty()&&batch.factor_status[side]!=UINT32_MAX){V count=batch.factor_status[side];if(count>batch.factor_stride||count>o.k)throw std::logic_error("GPU cofactor count mismatch");Big product=1;for(V j=0;j<count;j++){V p=batch.factors[side*batch.factor_stride+j];if(p>o.lp||!prime(p))throw std::logic_error("invalid GPU cofactor certificate");product*=p;extra.push_back(p);}if(product!=n)throw std::logic_error("GPU cofactor product mismatch");}
 else if(!split(n,o,U(c.pos)+31*s+1,extra))return false;factors.insert(factors.end(),extra.begin(),extra.end());Big prod=1;for(V p:factors){if(!prime(p))return false;prod*=p;U root=0;if(s){U g=0,iv=inv(mod(c.b,p),p,g);if(g!=1)return false;root=mul(mod(c.a,p),iv,p);if(eval(f,root,p)||!deriv(f,root,p))return false;}toggle(key(s,p,root));}if(prod!=ab(norm(f,c,s)))return false;}for(size_t i=0;i<chars.size();i++){auto [p,r]=chars[i];U a=sub(mod(c.a,p),mul(r,mod(c.b,p),p),p);if(!a)return false;if(powmod(a,(p-1)/2,p)==p-1)toggle(key(3,i));}rel.odd.assign(odd.begin(),odd.end());return true;}
static std::vector<std::pair<V,V>> characters(const Polynomial& f,V lp,V count){std::vector<std::pair<V,V>> v;for(U p=U(lp)+1;p<=UINT32_MAX&&v.size()<count;p++)if(prime(p))for(V r:roots(f,V(p)))if(deriv(f,r,p)&&v.size()<count)v.emplace_back(V(p),r);if(v.size()!=count)throw std::runtime_error("character prime representation exhausted");return v;}
using Ids=std::vector<size_t>;
template<class T>static std::vector<T> sx(const std::vector<T>& a,const std::vector<T>& b){std::vector<T> c;std::set_symmetric_difference(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(c));return c;}
static std::vector<Ids> dependencies(const std::vector<Rel>& rs,U limit){
 std::map<std::string,size_t> col;std::vector<Ids> rows(rs.size()),incident;for(size_t i=0;i<rs.size();i++)for(auto& k:rs[i].odd){auto [it,newcol]=col.emplace(k,col.size());if(newcol)incident.emplace_back();size_t c=it->second;rows[i].push_back(c);incident[c].push_back(i);}for(auto& row:rows)std::sort(row.begin(),row.end());
 std::vector<size_t> deg;std::vector<size_t> queue;for(size_t c=0;c<incident.size();c++){deg.push_back(incident[c].size());if(deg.back()==1)queue.push_back(c);}
 std::vector<bool> live(rs.size(),true);for(size_t at=0;at<queue.size();at++){size_t c=queue[at];if(deg[c]!=1)continue;for(size_t i:incident[c])if(live[i]){live[i]=false;for(size_t k:rows[i])if(--deg[k]==1)queue.push_back(k);break;}}
 std::vector<std::pair<Ids,Ids>> piv(col.size());std::vector<Ids> deps;size_t rank=0;
 for(size_t i=0;i<rs.size();i++)if(live[i]){auto row=std::move(rows[i]);Ids comb{i};bool inserted=false;while(!row.empty()){auto& p=piv[row.front()];if(p.first.empty()){p={std::move(row),std::move(comb)};inserted=true;rank++;break;}row=sx(row,p.first);comb=sx(comb,p.second);}if(!inserted){deps.push_back(std::move(comb));if(limit&&deps.size()>=limit)break;}}
 std::cerr<<"filter: "<<std::count(live.begin(),live.end(),true)<<" rows, rank="<<rank<<" dependencies="<<deps.size()<<"\n";return deps;
}
template<class T,class Mul>static T balanced_product(std::vector<T> a,T identity,Mul mul){if(a.empty())return identity;while(a.size()>1){size_t j=0;for(size_t i=0;i+1<a.size();i+=2,j++){T x=mul(a[i],a[i+1]);a[j]=std::move(x);}if(a.size()&1){if(j!=a.size()-1)a[j]=std::move(a.back());j++;}a.resize(j);}return std::move(a.front());}
static Big try_dep(const std::vector<Rel>& rs,const Ids& ids,const Polynomial& f,const Big& N,U budget){V d=f.degree();P der(d);std::vector<Big> ratf;std::vector<P> alg;ratf.reserve(ids.size());alg.reserve(ids.size());std::set<std::string> parity;for(size_t i:ids){auto& r=rs[i];ratf.push_back(r.rat);P p(d);p[0]=r.c.a;p[1]=-Big(r.c.b);alg.push_back(std::move(p));for(const auto& k:r.odd)if(!parity.erase(k))parity.insert(k);}if(!parity.empty())return 0;Big rat=balanced_product(std::move(ratf),Big(1),[](const Big& a,const Big& b)->Big{return a*b;});if(rat<=0)return 0;Big y=iroot(rat,2);if(y*y!=rat)return 0;P A=balanced_product(std::move(alg),one(d),[&](const P& a,const P& b){return pmul(a,b,f);});for(V i=1;i<=d;i++)der[i-1]=Big(i)*f.c[i];A=pmul(A,pmul(der,der,f),f);P z;if(!square_root(A,f,budget,z))return 0;Big X=peval(z,f.m,N),Y=bm(y*peval(der,f.m,N),N);if(bm(X*X-Y*Y,N)!=0)throw std::logic_error("square root mismatch");Big g=bgcd(X-Y,N);if(g>1&&g<N)return g;g=bgcd(X+Y,N);return g>1&&g<N?g:Big(0);}
// Append-only local journal. One complete newline-terminated record per tile;
// an interrupted final record is discarded on resume. No claim of fsync/power-loss durability.
struct Journal {
 std::filesystem::path path;std::string header;U next=0;std::vector<Rel> rs;std::ofstream out;
 Journal(std::string name,std::string fingerprint,const Polynomial& f):path(name),header(std::move(fingerprint)){
  if(name.empty())return;
  if(std::filesystem::exists(path)&&std::filesystem::file_size(path)>0){std::ifstream in(path,std::ios::binary);std::string line;if(!std::getline(in,line)||line!=header||in.eof())throw std::runtime_error("checkpoint settings mismatch or incomplete header");auto good=in.tellg();while(std::getline(in,line)){if(in.eof())break;std::istringstream rec(line);U index,count;if(!(rec>>index>>count)||index!=next)throw std::runtime_error("checkpoint record index mismatch");for(U i=0;i<count;i++){Rel r;size_t n;if(!(rec>>r.c.a>>r.c.b>>n))throw std::runtime_error("bad checkpoint relation");r.c.pos=0;r.rat=norm(f,r.c,0);for(size_t j=0;j<n;j++){std::string k;if(!(rec>>k))throw std::runtime_error("bad checkpoint parity");r.odd.push_back(k);}if(!std::is_sorted(r.odd.begin(),r.odd.end())||std::adjacent_find(r.odd.begin(),r.odd.end())!=r.odd.end())throw std::runtime_error("bad checkpoint parity ordering");rs.push_back(std::move(r));}std::string extra;if(rec>>extra)throw std::runtime_error("bad checkpoint record trailing content");next++;good=in.tellg();}in.close();std::filesystem::resize_file(path,static_cast<uintmax_t>(good));}
  else{std::ofstream init(path,std::ios::binary|std::ios::trunc);init<<header<<'\n';if(!init)throw std::runtime_error("checkpoint header write failed");}
  out.open(path,std::ios::binary|std::ios::app);if(!out)throw std::runtime_error("checkpoint open failed");
 }
 void commit(U i,size_t first){if(path.empty())return;if(i!=next)throw std::logic_error("checkpoint order");out<<i<<' '<<rs.size()-first;for(size_t j=first;j<rs.size();j++){auto& r=rs[j];out<<' '<<r.c.a<<' '<<r.c.b<<' '<<r.odd.size();for(auto& k:r.odd)out<<' '<<k;}out<<'\n';out.flush();if(!out)throw std::runtime_error("checkpoint write failed");next++;}
};
static void help(){std::cerr<<"usage: gnfs N [--cpu] [--plan] [--degree odd] [--B n] [--lp n] [--k n] [--width n] [--height n] [--tiles n (0=unlimited)] [--q n | --q-min n --q-max n] [--q-tiles n] [--checkpoint file] [--la-every n] [--dependencies n (0=all)] [--poly c0,c1,...,c(d-1),m] [--audit] [--all]\n";}
static U argnum(const std::string& s){size_t at=0;if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("expected unsigned integer: "+s);U x=std::stoull(s,&at);if(at!=s.size())throw std::runtime_error("invalid integer");return x;}
static V vnum(U x){if(x>UINT32_MAX)throw std::runtime_error("option exceeds 32-bit index/prime representation");return V(x);}
int main(int argc,char** argv){try{
 if(argc<2||std::string(argv[1])=="--help"){help();return argc<2?2:0;}
 std::string decimal=argv[1];if(decimal.empty()||decimal.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("N must be a positive decimal integer");Big N=0;for(char c:decimal)N=N*10+(c-'0');if(N<4)throw std::runtime_error("N must be >=4");
 U nb=bits(N);V degree=nb<=120?3:nb<=200?5:nb<=500?5:nb<=1000?7:9;
 // Heuristic starting values, not an NFS parameter optimization or a completion estimate.
 V B=nb<=120?100:nb<=200?2000:nb<=500?50000:200000, w=nb<=120?256:1024,h=nb<=120?32:128,powerlimit=4096,q=0,qmin=0,qmax=0,qtiles=1,nchars=16;
 Options o;o.batch=4096;o.lp=nb<=120?1000:V(U(B)*20);U tiles=nb<=120?12:100,attempts=2000,witness=64,dependencies_limit=64,la_every=1;bool cpu=false,plan=false,lp_set=false,power_set=false,la_set=false;std::string poly,checkpoint;
 for(int i=2;i<argc;i++){std::string a=argv[i];if(a=="--cpu")cpu=true;else if(a=="--all")o.all=true;else if(a=="--audit")o.audit=true;else if(a=="--plan")plan=true;else{if(++i==argc)throw std::runtime_error("missing option value: "+a);std::string value=argv[i];if(a=="--poly"){poly=value;continue;}if(a=="--checkpoint"){checkpoint=value;continue;}U x=argnum(value);if(a=="--tiles")tiles=x;else if(a=="--poly-attempts")attempts=x;else if(a=="--poly-primes")witness=x;else if(a=="--dependencies")dependencies_limit=x;else if(a=="--la-every"){la_every=x;la_set=true;}else{V v=vnum(x);if(a=="--degree")degree=v;else if(a=="--B")B=v;else if(a=="--power"){powerlimit=v;power_set=true;}else if(a=="--lp"){o.lp=v;lp_set=true;}else if(a=="--k")o.k=v;else if(a=="--width")w=v;else if(a=="--height")h=v;else if(a=="--q")q=v;else if(a=="--q-min")qmin=v;else if(a=="--q-max")qmax=v;else if(a=="--q-tiles")qtiles=v;else if(a=="--chars")nchars=v;else if(a=="--small")o.small=v;else if(a=="--batch")o.batch=v;else if(a=="--slack")o.slack=v;else if(a=="--rho")o.rho=v;else if(a=="--curves")o.curves=v;else if(a=="--ecm-b1")o.ecm_b1=v;else throw std::runtime_error("unknown option: "+a);}}}
 if(!lp_set)o.lp=std::max(o.lp,B);if(!power_set)powerlimit=std::max(powerlimit,B);if(!la_set&&nb>120)la_every=16;
 if(B<2||o.lp<B||!w||!h||U(w)*h>=U(INT_MAX)/2||!o.batch||!qtiles||!attempts||!witness||(q&&(qmin||qmax))||((qmin||qmax)&&(!qmin||qmin>qmax))||degree<3||!(degree&1))throw std::runtime_error("invalid settings; odd degree >=3, tile points < INT_MAX/2 (scan representation), lp>=B, valid q range required");
 if(N%2==0){std::cout<<"factor 2 "<<N/2<<"\n";return 0;}Big sq=iroot(N,2);if(sq*sq==N){std::cout<<"factor "<<sq<<' '<<sq<<'\n';return 0;}
 Polynomial f;if(poly.empty())f=choose(N,degree,attempts,witness);else{std::replace(poly.begin(),poly.end(),',',' ');std::istringstream in(poly);P a;Big x;while(in>>x)a.push_back(x);if(!in.eof()||a.size()<4)throw std::runtime_error("invalid --poly");f.m=a.back();a.back()=1;f.c=std::move(a);if(f.m<2||f.degree()<3||!(f.degree()&1)||homogeneous(f.c,1,1)==0)throw std::runtime_error("invalid polynomial");Big v=0;for(size_t i=f.c.size();i--;)v=v*f.m+f.c[i];if(v!=N)throw std::runtime_error("f(m)!=N");U tried=0;bool ok=false;for(U p=3;p<=UINT32_MAX&&tried<witness;p+=2)if(p%4==3&&prime(p)){tried++;if(inert(f,V(p))){ok=true;break;}}if(!ok)throw std::runtime_error("no inert prime witness within --poly-primes");}
 std::ostringstream desc;desc<<"degree="<<f.degree()<<" m="<<f.m<<" coefficients=";for(auto& x:f.c)desc<<x<<',';
 std::cerr<<"N_bits="<<nb<<" "<<desc.str()<<" backend="<<(cpu?"CPU":"CUDA")<<"\n";
 std::cerr<<"B="<<B<<" lp="<<o.lp<<" k="<<o.k<<" width="<<w<<" height="<<h<<" tiles="<<tiles<<" q="<<q<<" q-range="<<qmin<<":"<<qmax<<"\n";
 if(plan){auto l=layout(f,lattice(0,0,w,h,1),power(Big(o.lp),o.k));std::cout<<"plan N_bits="<<nb<<" degree="<<f.degree()<<" limbs="<<l.spec.limbs<<" norm_capacity_bits="<<U(l.spec.limbs)*32<<"\n";return 0;}
#ifdef CPU_ONLY
 if(!cpu)throw std::runtime_error("CPU-only binary: explicitly use --cpu");
#endif
 auto fb=factorbase(f,B,powerlimit);auto chars=characters(f,o.lp,nchars);Big bound=power(Big(o.lp),o.k);
 std::ostringstream fingerprint;fingerprint<<"GNFS028 "<<N<<' '<<desc.str()<<' '<<B<<' '<<o.lp<<' '<<o.k<<' '<<w<<' '<<h<<' '<<powerlimit<<' '<<q<<' '<<qmin<<' '<<qmax<<' '<<qtiles<<' '<<nchars<<' '<<o.slack<<' '<<o.all<<' '<<o.rho<<' '<<o.curves<<' '<<o.ecm_b1;
 Journal j(checkpoint,fingerprint.str(),f);auto& rs=j.rs;std::set<std::pair<I,I>> seen;for(auto& r:rs)seen.emplace(r.c.a,r.c.b);if(j.next)std::cerr<<"resume next tile="<<j.next<<" relations="<<rs.size()<<"\n";
 auto start=std::chrono::steady_clock::now();std::mt19937_64 rng(17);size_t last_la=0;auto solve=[&](){if(rs.empty()||rs.size()==last_la)return false;last_la=rs.size();auto deps=dependencies(rs,dependencies_limit);for(auto& d:deps){Big g=try_dep(rs,d,f,N,witness);if(g>1&&g<N&&N%g==0){std::cout<<"factor "<<g<<' '<<N/g<<'\n';return true;}}for(int i=0;i<16&&!deps.empty();i++){Ids d=deps.front();for(size_t k=1;k<deps.size();k++)if(rng()&1)d=sx(d,deps[k]);Big g=try_dep(rs,d,f,N,witness);if(g>1&&g<N&&N%g==0){std::cout<<"factor "<<g<<' '<<N/g<<'\n';return true;}}return false;};
 U index=0;bool solved=false,stop=false;auto job=[&](V qq,V root,U rowidx,const std::vector<Root>& algebraic){if(tiles&&index>=tiles){stop=true;return;}U k=index++;if(k<j.next)return;if(rowidx>U(INT64_MAX-1-h)/h)throw std::runtime_error("lattice row index exceeds int64");Tile t=lattice(qq,root,w,h,I(rowidx*h+1));std::array<std::vector<Entry>,2> es{entries(fb[0],t),entries(algebraic,t)};auto l=layout(f,t,bound);auto tile_start=std::chrono::steady_clock::now();WideBatch b;if(cpu)b=cpu_wide(t,es,o,l);
#ifndef CPU_ONLY
 else b=gpu_wide_batch(t,es,o,l.spec,l.co,l.sg,l.bound);
#endif
 auto sieve_end=std::chrono::steady_clock::now();if(o.audit&&!cpu){auto ref=cpu_wide(t,es,o,l);if(ref.candidates.size()!=b.candidates.size()||ref.residuals!=b.residuals||ref.rejected!=b.rejected)throw std::logic_error("wide GPU audit residual mismatch");for(size_t i=0;i<b.candidates.size();i++)if(b.candidates[i].pos!=ref.candidates[i].pos||b.candidates[i].a!=ref.candidates[i].a||b.candidates[i].b!=ref.candidates[i].b)throw std::logic_error("wide GPU audit position mismatch");}
 if(b.residuals.size()!=b.candidates.size()*size_t(2)*l.spec.limbs||(!b.factor_status.empty()&&(b.factor_status.size()!=b.candidates.size()*2||b.factors.size()!=b.factor_status.size()*b.factor_stride)))throw std::logic_error("GPU/CPU result layout mismatch");auto hits=collect_hits(t,es,b.candidates);size_t first=rs.size();for(size_t i=0;i<b.candidates.size();i++){Rel r;if(verify(f,t,hits,i,chars,o,b.candidates[i],b.residuals.data()+i*2*l.spec.limbs,l.spec.limbs,r,b)&&seen.emplace(r.c.a,r.c.b).second)rs.push_back(std::move(r));}
 size_t gpu_sides=0;for(V status:b.factor_status)if(status!=UINT32_MAX)gpu_sides++;j.commit(k,first);std::cerr<<"tile="<<k<<" q="<<qq<<":"<<root<<" limbs="<<l.spec.limbs<<" points="<<b.points<<" residual_candidates="<<b.candidates.size()<<" rejected="<<b.rejected<<" gpu_cofactor_sides="<<gpu_sides<<" cpu_cofactor_sides="<<b.candidates.size()*2-gpu_sides<<" verified="<<rs.size()-first<<" total="<<rs.size()<<" backend_seconds="<<std::chrono::duration<double>(sieve_end-tile_start).count()<<" audit_verify_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-sieve_end).count()<<"\n";
 if(la_every&&index%la_every==0&&rs.size()>=30&&solve())solved=stop=true;};
 if(qmin){for(U p=qmin;p<=qmax&&!stop;p++)if(prime(p)){auto r=roots(f,V(p));auto algebraic=fb[1];if(p>B)lifts(algebraic,f,1,V(p),powerlimit);for(U rowidx=0;rowidx<qtiles&&!stop;rowidx++)for(V root:r){if(stop)break;if(deriv(f,root,p))job(V(p),root,rowidx,algebraic);}}}
 else{if(q&&!prime(q))throw std::runtime_error("q must be prime");auto r=q?roots(f,q):std::vector<V>{0};if(q)r.erase(std::remove_if(r.begin(),r.end(),[&](V x){return !deriv(f,x,q);}),r.end());if(r.empty())throw std::runtime_error("q has no unramified root");auto algebraic=fb[1];if(q>B)lifts(algebraic,f,1,q,powerlimit);for(U rowidx=0;!stop;rowidx++){for(V root:r){if(stop)break;job(q,root,rowidx,algebraic);}if(rowidx==UINT64_MAX)throw std::runtime_error("row index exhausted");}}
 if(!solved)solved=solve();std::cerr<<"seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";if(solved)return 0;std::cerr<<"no nontrivial factor within search budget\n";return 1;
 }catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<'\n';return 2;}}
