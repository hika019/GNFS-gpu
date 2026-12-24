#include "wide.hpp"
#include "limbs.hpp"
#include "filter.hpp"
#include "verify_pool.hpp"
#include "verify_helpers.hpp"
#include "cofactor128.hpp"
#include "log.hpp"
#include "shard_writer.hpp"
#include "tile_reorder.hpp"
#include "fb_cache.hpp"
#include <unordered_set>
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
#include <cmath>
#include <limits>
#include <cctype>
#include <unordered_map>
#include <future>
#include <deque>
#include <memory>
#include <thread>
#include <atomic>
#include <boost/multiprecision/miller_rabin.hpp>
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
struct Polynomial{P c;Big m,g0=0,g1=1;int skew_exp=0;V degree()const{return V(c.size()-1);}};
static Big binv(Big a,const Big& n){a=bm(a,n);Big r=n,t=a,x=0,y=1;while(t!=0){Big q=r/t,z=r%t;r=t;t=z;z=x-q*y;x=y;y=z;}if(r!=1)throw std::runtime_error("noninvertible polynomial coefficient modulo N");return bm(x,n);}
// beta = c_d * alpha. H(beta)=c_d^(d-1) f(beta/c_d) is monic integral.
static Polynomial integral_model(const Polynomial& f){Polynomial h=f;Big c=f.c.back();h.m=f.m*c;h.c.back()=1;Big scale=1;for(size_t i=f.degree();i--;){h.c[i]*=scale;scale*=c;}return h;}
static bool witness_ok(const Polynomial& f,U budget);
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
static bool inert(const Polynomial& f,V p){if(modb(f.c.back(),p)==0)return false;F a=reduced(f,p),x{0,1},h=x;V d=f.degree();for(V i=1;i<=d;i++){h=fpow(h,p,a,p);if(i<=d/2&&fgcd(a,fsub(h,x,p),p).size()>1)return false;}return h==x;}
static void split_roots(F a,U p,F& out,std::mt19937_64& rng){if(a.size()<2)return;if(a.size()==2){U g=0,iv=inv(a[1],p,g);out.push_back(mul(sub(0,a[0],p),iv,p));return;}for(;;){F z(a.size()-1);for(auto& v:z)v=rng()%p;F h=fgcd(a,fsub(fpow(z,(p-1)/2,a,p),F{1},p),p);if(h.size()>1&&h.size()<a.size()){split_roots(h,p,out,rng);split_roots(fquot(a,h,p),p,out,rng);return;}}}
static F roots(const Polynomial& f,U p){F out;if(p<64){for(U r=0;r<p;r++)if(!eval(f,r,p))out.push_back(r);}else{F a=reduced(f,p),x{0,1};trim(a);if(a.size()<2)return out;F h=fgcd(a,fsub(fpow(x,p,a,p),x,p),p);std::mt19937_64 rng(p);split_roots(h,p,out,rng);}std::sort(out.begin(),out.end());return out;}
static bool witness_ok(const Polynomial& f,U budget){auto h=integral_model(f);U tried=0;for(U p=3;p<=UINT32_MAX&&tried<budget;p+=2)if(prime(p)){++tried;if(inert(h,V(p)))return true;}return false;}
static double log2abs(const Big& x){if(x==0)return -1e100;Big a=ab(x);U b=bits(a);U shift=b>53?b-53:0;return std::log2((a>>shift).convert_to<double>())+double(shift);}
// Size + truncated affine root-property estimate. This is not Murphy E.
static double poly_quality(Polynomial& f){double best=1e100;int best_exp=0;const double d=f.degree();
 // Convex piecewise linear size estimate over fixed-area skewed rectangles.
 std::vector<double> coeff;for(auto& x:f.c)coeff.push_back(log2abs(x));double l0=log2abs(f.g0),l1=log2abs(f.g1);
 auto score=[&](int e){double a=-1e100;for(size_t i=0;i<coeff.size();i++)a=std::max(a,coeff[i]+(double(i)-d/2)*e);return a+std::max(l0-e/2.0,l1+e/2.0);};
 int lo=-int(std::min<U>(bits(ab(f.g0))+bits(ab(f.g1))+bits(ab(f.c.back()))+64,1000000)),hi=-lo;
 for(auto& x:f.c){int t=int(std::min<U>(bits(x)+64,1000000));lo=std::min(lo,-t);hi=std::max(hi,t);}while(lo<hi){int m=lo+(hi-lo)/2;if(score(m)<=score(m+1))hi=m;else lo=m+1;}best_exp=lo;best=score(lo);f.skew_exp=best_exp;
 for(V p=2;p<=97;p++)if(prime(p)&&modb(f.c.back(),p)){double r=double(roots(f,p).size());best+=(1.0/(p-1)-r*p/(double(p)*p-1))*std::log2(double(p));}return best;
}
static Polynomial choose(const Big& N,V d,U attempts,U witness_budget,U keep){Big m=iroot(N,d);Polynomial best;double score=1e100;U accepted=0;bool large=bits(N)>120;for(U i=0;i<attempts&&m>=2;i++,--m){Big x=N;Polynomial f;f.m=m;f.g0=-m;for(V j=0;j<d;j++){Big c=x%m;x/=m;if(large&&c>m/2){c-=m;++x;}f.c.push_back(c);}if(x<=0||(!large&&x!=1)||f.c[0]==0)continue;f.c.push_back(x);if(!witness_ok(f,witness_budget))continue;if(!large)return f;double q=poly_quality(f);if(q<score){score=q;best=f;}if(++accepted>=keep)break;}if(accepted){std::cerr<<log_stamp()<<"polyselect candidates="<<accepted<<" size_alpha_score="<<score<<" skew_log2="<<best.skew_exp<<"\n";return best;}throw std::runtime_error("polynomial selection budget exhausted; change --degree/--poly-attempts/--poly-primes or import a polynomial");}
// Read the classic CADO polynomial interchange format, with arbitrary precision coefficients.
static Polynomial read_polyfile(const std::string& path,const Big& N,U witness,bool raw){std::ifstream in(path);if(!in)throw std::runtime_error("cannot open polynomial file");std::map<size_t,Big> c;Polynomial f;bool y0=false,y1=false,skew=false;std::string line;while(std::getline(in,line)){auto comment=line.find('#');if(comment!=std::string::npos)line.resize(comment);auto at=line.find(':');if(at==std::string::npos)continue;auto key=line.substr(0,at);key.erase(std::remove_if(key.begin(),key.end(),[](unsigned char x){return std::isspace(x);}),key.end());std::istringstream val(line.substr(at+1));if(key=="skew"){double x;if(!(val>>x)||!std::isfinite(x)||x<=0)throw std::runtime_error("invalid polynomial skew");f.skew_exp=int(std::round(std::log2(x)));skew=true;continue;}bool coef=key.size()>1&&key[0]=='c'&&key.find_first_not_of("0123456789",1)==std::string::npos;if(!coef&&key!="n"&&key!="Y0"&&key!="Y1"&&key!="m")continue;Big x;if(!(val>>x))throw std::runtime_error("invalid polynomial value: "+key);std::string extra;if(val>>extra)throw std::runtime_error("trailing polynomial value: "+key);if(key=="n"&&x!=N)throw std::runtime_error("polynomial N mismatch");if(key=="Y0"){f.g0=x;y0=true;}else if(key=="Y1"){f.g1=x;y1=true;}else if(coef)c.emplace(std::stoull(key.substr(1)),x);}
 if(!y0||!y1||f.g1==0||bgcd(f.g0,f.g1)!=1||c.empty()||c.rbegin()->first<3)throw std::runtime_error("expected primitive Y0/Y1 and degree >=3 c0...cd");if(f.g1<0){f.g1=-f.g1;f.g0=-f.g0;}f.c.resize(c.rbegin()->first+1);for(auto& kv:c)f.c[kv.first]=kv.second;if(f.c.back()==0)throw std::runtime_error("zero leading coefficient");if(f.c.back()<0)for(auto& x:f.c)x=-x;Big content=0;for(auto& x:f.c)content=bgcd(content,x);if(content!=1)throw std::runtime_error("nonprimitive algebraic polynomial");f.m=bm(-f.g0*binv(f.g1,N),N);Big v=0;for(size_t i=f.c.size();i--;)v=bm(v*f.m+f.c[i],N);if(v!=0)throw std::runtime_error("polynomial pair has no specified common root modulo N");if(bgcd(f.c.back(),N)!=1)throw std::runtime_error("leading coefficient is not coprime to N");if(!raw&&!witness_ok(f,witness))throw std::runtime_error("no inert prime witness for integral model within budget");if(!skew)poly_quality(f);return f;}
static Big homogeneous(const P& c,I a,I b){Big v=c.back(),bp=1;for(size_t i=c.size()-1;i--;){bp*=b;v=v*a+c[i]*bp;}return v;}
static Big norm(const Polynomial& f,Candidate c,int side){return side?homogeneous(f.c,c.a,c.b):f.g1*c.a+f.g0*c.b;}
static P pmul(const P& a,const P& b,const Polynomial& f,const Big& n=0){size_t d=f.degree();P t(2*d-1);for(size_t i=0;i<d;i++)for(size_t j=0;j<d;j++)t[i+j]+=a[i]*b[j];for(size_t k=t.size();k-->d;)for(size_t j=0;j<d;j++)t[k-d+j]-=t[k]*f.c[j];t.resize(d);if(n!=0)for(auto& x:t)x=bm(x,n);return t;}
static P one(V d){P r(d);r[0]=1;return r;}
static P ppow(P a,Big e,const Polynomial& f,const Big& n){P r=one(f.degree());while(e>0){if((e&1)!=0)r=pmul(r,a,f,n);e>>=1;if(e!=0)a=pmul(a,a,f,n);}return r;}
static Big peval(const P& a,const Big& m,const Big& n){Big x=0;for(size_t i=a.size();i--;)x=bm(x*m+a[i],n);return x;}
static bool field_sqrt(const P& a,const Polynomial& f,V p,const Big& Q,P& root){V d=f.degree();P unit=one(d);Big q=Q-1;if(ppow(a,q/2,f,p)!=unit)return false;U s=0;while((q&1)==0){q>>=1;++s;}if(s==1){root=ppow(a,(Q+1)/4,f,p);return true;}std::mt19937_64 rng(U(p)*d+17);P z(d);for(;;){for(auto& x:z)x=rng()%p;if(z!=P(d)&&ppow(z,(Q-1)/2,f,p)!=unit)break;}P c=ppow(z,q,f,p),t=ppow(a,q,f,p);root=ppow(a,(q+1)/2,f,p);while(t!=unit){U i=0;P v=t;for(;i<s&&v!=unit;++i)v=pmul(v,v,f,p);if(i>=s||i==0)return false;P b=c;for(U k=0;k<s-i-1;k++)b=pmul(b,b,f,p);root=pmul(root,b,f,p);c=pmul(b,b,f,p);t=pmul(t,c,f,p);s=i;}return true;}
static bool square_root(const P& A,const Polynomial& f,U budget,P& out){V d=f.degree();Big R=1;for(auto& x:f.c)R=std::max(R,Big(1+ab(x)));Big M=Big(d)*d*R*power(R,d-1);Big amax=0;for(auto& x:A)amax=std::max(amax,ab(x));if(amax==0){out=A;return true;}
 // Root bound + Lagrange interpolation. |1/f'(alpha)| <= M^(d-1) by nonzero integral discriminant.
 Big bound=Big(d)*iroot(Big(d)*amax*power(R,d-1),2)+d;bound*=power(1+R,d-1)*power(M,d-1);
 U tried=0;for(U p=3;p<=UINT32_MAX&&tried<budget;p+=2)if(prime(p)){++tried;if(!inert(f,V(p)))continue;Big Q=power(Big(p),d);P a=A;for(auto& x:a)x=bm(x,p);if(a==P(d))continue;P root;if(!field_sqrt(a,f,V(p),Q,root)||pmul(root,root,f,p)!=a)return false;P y=ppow(root,Q-2,f,p);Big modulus=p;for(;;){P z=pmul(A,y,f,modulus);for(auto& x:z)if(x>modulus/2)x-=modulus;if(pmul(z,z,f)==A){out=std::move(z);return true;}if(modulus>2*bound)return false;Big next=modulus*modulus;P v=pmul(A,pmul(y,y,f,next),f,next);for(auto& x:v)x=-x;v[0]+=3;y=pmul(y,v,f,next);for(auto& x:y)x=bm(x*((next+1)/2),next);modulus=std::move(next);}}return false;}
using Root=FBRoot; // {p, prime-power modulus, root, projective}
// FNV-1a of p,mod,r,projective as four little-endian uint32 fields, in root order.
static U fb_hash(const std::vector<Root>& rs){return fb_roots_hash(rs);}
static void by_modulus(std::vector<Root>& v){std::stable_sort(v.begin(),v.end(),[](const Root& a,const Root& b){return a.mod<b.mod;});}
static void algebraic_lifts(std::vector<Root>& out,const Polynomial& f,V p,V maxpower,bool proj){Polynomial f2=f;if(proj)std::reverse(f2.c.begin(),f2.c.end());F rr=proj?F{0}:roots(f2,p);U m=p;while(!rr.empty()){for(V r:rr)out.push_back({p,V(m),V(r),proj});if(m>maxpower/p)break;U next=m*p;F newr;for(U r:rr){U g=0,d=deriv(f2,r,p),v=eval(f2,r,next)/m;if(d){U iv=inv(d,p,g);newr.push_back(V(r+m*mul(sub(0,v,p),iv,p)));}else if(!v){for(U k=0;k<p;k++)newr.push_back(V(r+m*k));}}rr=std::move(newr);m=next;}}
static void lifts(std::vector<Root>& out,const Polynomial& f,int side,V p,V maxpower){if(side){algebraic_lifts(out,f,p,maxpower,false);if(modb(f.c.back(),p)==0)algebraic_lifts(out,f,p,maxpower,true);return;}bool proj=modb(f.g1,p)==0;U m=p;for(;;){U g=0,iv=inv(modb(proj?f.g0:f.g1,m),m,g);if(g!=1)throw std::logic_error("rational root inverse");out.push_back({p,V(m),V(mul(sub(0,modb(proj?f.g1:f.g0,m),m),iv,m)),proj});if(m>maxpower/p)break;m*=p;}}
static std::array<std::vector<Root>,2> factorbase(const Polynomial& f,V B,V maxpower){
 std::array<std::vector<Root>,2> r;V root=V(std::sqrt(double(B)));while(U(root+1)*(root+1)<=B)root++;while(U(root)*root>B)root--;
 std::vector<V> small;std::vector<bool> composite(size_t(root)+1);for(V p=2;p<=root;p++)if(!composite[p]){small.push_back(p);for(U m=U(p)*p;m<=root;m+=p)composite[size_t(m)]=true;}
 // Independent segments retain prime order when joined. Root finding dominates
 // setup for large B; keep small inputs on the calling thread.
 constexpr U segment=1<<18;size_t ns=size_t((U(B)-2)/segment+1);
 std::vector<std::array<std::vector<Root>,2>> parts(ns);
 unsigned nt=unsigned(std::min<size_t>(std::max(1u,std::thread::hardware_concurrency()),ns));
 std::vector<std::exception_ptr> errors(nt);
 auto work=[&](unsigned id){try{for(size_t k=id;k<ns;k+=nt){U lo=2+U(k)*segment,hi=std::min<U>(U(B)+1,lo+segment);auto& part=parts[k];std::vector<bool> marked(size_t(hi-lo));for(V p:small){if(U(p)*p>=hi)break;U begin=std::max<U>(U(p)*p,((lo+p-1)/p)*p);for(U m=begin;m<hi;m+=p)marked[size_t(m-lo)]=true;}for(U p=lo;p<hi;p++)if(!marked[size_t(p-lo)]){lifts(part[0],f,0,V(p),maxpower);lifts(part[1],f,1,V(p),maxpower);}}}catch(...){errors[id]=std::current_exception();}};
 if(nt==1)work(0);else{std::vector<std::thread> threads;for(unsigned id=0;id<nt;id++)threads.emplace_back(work,id);for(auto& thread:threads)thread.join();}
 for(auto& error:errors)if(error)std::rethrow_exception(error);
 // Preserve the concatenation exactly; release every segment capacity before either stable_sort.
 for(int side=0;side<2;side++){size_t count=0;for(auto& part:parts)count+=part[side].size();r[side].reserve(count);for(auto& part:parts){r[side].insert(r[side].end(),part[side].begin(),part[side].end());std::vector<Root>().swap(part[side]);}}
 by_modulus(r[0]);by_modulus(r[1]);return r;
}
static std::vector<Entry> entries(const std::vector<Root>& rs,Tile t,const std::vector<Root>& extra={}){std::vector<Entry> es;es.reserve(rs.size()+extra.size());for(auto range:{&rs,&extra})for(auto z:*range){bool ok=true;es.push_back(make_entry(z,t,ok));if(!ok)throw std::logic_error("inverse");}return es;}
static Tile lattice(U q,U r,V w,V h,I j0,int skew=0){Tile t{1,0,0,1,-I(w/2),j0,w,h};if(q){I a=q,b=0,c=r,d=1;Big wa=1,wb=1;if(skew>=0)wb<<=2*skew;else wa<<=-2*skew;for(;;){Big x=wa*a*a+wb*b*b,y=wa*c*c+wb*d*d;if(x>y){std::swap(a,c);std::swap(b,d);std::swap(x,y);}Big z=wa*a*c+wb*b*d;if(2*ab(z)<=x)break;Big rounded=z; if(z>=0)rounded+=x/2;else rounded-=x/2;I mu=(rounded/x).convert_to<I>();if(!mu)break;Big cc=Big(c)-Big(mu)*a,dd=Big(d)-Big(mu)*b;if(cc<INT64_MIN||cc>INT64_MAX||dd<INT64_MIN||dd>INT64_MAX)throw std::runtime_error("skew lattice basis coordinate overflow");c=cc.convert_to<I>();d=dd.convert_to<I>();}t.a0=a;t.b0=b;t.a1=c;t.b1=d;} // check all corner coordinates and intermediate products
 for(I i:{t.lo,t.lo+I(w)-1})for(I j:{j0,j0+I(h)-1})for(auto uv:{std::pair<I,I>{t.a0,t.a1},{t.b0,t.b1}}){Big x=Big(uv.first)*i,y=Big(uv.second)*j,z=x+y;if(x<INT64_MIN||x>INT64_MAX||y<INT64_MIN||y>INT64_MAX||z<INT64_MIN||z>INT64_MAX)throw std::runtime_error("tile coordinate exceeds signed 64-bit representation");}return t;}
static std::vector<V> limbs(Big x,V L){x=ab(x);std::vector<V> a(L);for(auto& v:a){v=(x&UINT32_MAX).convert_to<V>();x>>=32;}if(x!=0)throw std::logic_error("limb conversion overflow");return a;}
static Big fromlimbs(const V* a,V L){Big x=0;for(V i=L;i--;){x<<=32;x+=a[i];}return x;}
static Big side_bound(Options,int);
struct Layout{WideSpec spec;std::vector<V> co,sg,bound;};
static Layout layout(const Polynomial& f,Tile t,Options o){Big b0=side_bound(o,0),b1=side_bound(o,1);Big M=1;for(V pos:{V(0),t.w-1,(t.h-1)*t.w,t.w*t.h-1}){auto c=point(t,pos);M=std::max(M,Big(mag(c.a)));M=std::max(M,Big(mag(c.b)));}Big sum=0;for(auto& x:f.c)sum+=ab(x);Big normbound0=(ab(f.g1)+ab(f.g0))*M;Big normbound1=sum*power(M,f.degree());U L0=std::max<U>(1,(std::max(bits(normbound0),bits(b0))+31)/32);U L1=std::max<U>(1,(std::max(bits(normbound1),bits(b1))+31)/32);if(L0>UINT32_MAX/2||L1>UINT32_MAX/2)throw std::runtime_error("limb index representation exhausted");Layout l{{V(L1),f.degree(),V(L0)},{},{},{}};for(const Big* x:{&f.g0,&f.g1}){auto a=limbs(*x,V(L0));l.co.insert(l.co.end(),a.begin(),a.end());l.sg.push_back(*x<0);}for(const auto& x:f.c){auto a=limbs(x,V(L1));l.co.insert(l.co.end(),a.begin(),a.end());l.sg.push_back(x<0);}l.bound=limbs(b0,V(L0));auto b=limbs(b1,V(L1));l.bound.insert(l.bound.end(),b.begin(),b.end());return l;}
// Independently enumerate the congruence rows; selected candidates are in pos order.
using HitLists=std::array<std::vector<std::vector<V>>,2>;
static constexpr V cpu_reference_points=1u<<18;
static HitLists collect_hits(Tile t,const std::array<std::vector<Entry>,2>& es,const std::vector<Candidate>& cs){
 HitLists hits;if(cs.empty())return hits;U points=U(t.w)*t.h;
 for(size_t i=0;i<cs.size();i++)if(cs[i].pos>=points||(i&&cs[i-1].pos>=cs[i].pos))throw std::logic_error("invalid candidate rank");
 for(auto& side:hits)side.resize(cs.size());
 std::vector<V> rank(size_t(std::min<U>(points,cpu_reference_points)),UINT32_MAX);size_t next=0;
 for(U begin=0;begin<points;begin+=rank.size()){
  U end=std::min<U>(points,begin+rank.size());std::fill(rank.begin(),rank.end(),UINT32_MAX);
  size_t first=next;while(next<cs.size()&&cs[next].pos<end){rank[cs[next].pos-begin]=V(next);++next;}if(first==next)continue;
  for(int side=0;side<2;side++)for(auto e:es[side])for(U y=begin/t.w;y<=(end-1)/t.w;y++){
   auto r=row(e,t,V(y));U base=y*t.w+r.first;if(!r.count)continue;
   U k=base<begin?(begin-base+r.step-1)/r.step:0;
   for(;k<r.count&&base+k*r.step<end;k++){V j=rank[size_t(base+k*r.step-begin)];if(j!=UINT32_MAX)hits[side][j].push_back(e.p);}
  }
 }return hits;
}
static WideBatch cpu_wide_chunk(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,const Layout& l){
 WideBatch out;out.points=U(t.w)*t.h;V L0=spec_limbs(l.spec,0),L1=spec_limbs(l.spec,1),R=L0+L1,Lm=std::max(L0,L1);
 std::array<std::vector<U>,2> score{std::vector<U>(out.points),std::vector<U>(out.points)};
 for(int s=0;s<2;s++)for(auto e:es[s])for(V y=0;y<t.h;y++){auto r=row(e,t,y);for(V k=0;k<r.count;k++)score[s][y*t.w+r.first+k*r.step]+=e.weight;}
 std::vector<Candidate> cs;std::vector<V> norms,n(R),neg(Lm),tmp(Lm);U margin=cofactor_margin(o);
 for(V i=0;i<out.points;i++){auto c=point(t,i);if(c.b==0||gcd(mag(c.a),mag(c.b))!=1)continue;
 if(!wnorm(n.data(),neg.data(),tmp.data(),l.co.data(),l.sg.data(),1,L0,c.a,c.b))throw std::logic_error("CPU limb overflow");
 if(wzero(n.data(),L0)||(!o.all&&score[0][i]+margin<44*wfloorbits(n.data(),L0)))continue;
 if(!wnorm(n.data()+L0,neg.data(),tmp.data(),l.co.data()+U(2)*L0,l.sg.data()+2,l.spec.degree,L1,c.a,c.b))throw std::logic_error("CPU limb overflow");
 if(wzero(n.data()+L0,L1)||(!o.all&&U(score[1][i])+margin+(tile_q(t)>UINT32_MAX?weight(tile_q(t)):0)<44*wfloorbits(n.data()+L0,L1)))continue;
 cs.push_back(c);norms.insert(norms.end(),n.begin(),n.end());}
 auto hits=collect_hits(t,es,cs);
 for(size_t i=0;i<cs.size();i++){V* r=norms.data()+i*size_t(R);
 for(V p:hits[0][i])while(!wrem(r,p,L0))wdiv(r,p,L0);
 for(V p:hits[1][i])while(!wrem(r+L0,p,L1))wdiv(r+L0,p,L1);
 if(tile_q(t)>UINT32_MAX)while(!wrem64(r+L0,tile_q(t),L1))wdiv64(r+L0,tile_q(t),L1);
 if(wcmp(r,l.bound.data(),L0)>0||wcmp(r+L0,l.bound.data()+L0,L1)>0){out.rejected++;continue;}out.candidates.push_back(cs[i]);out.residuals.insert(out.residuals.end(),r,r+R);}
 out.res_limbs={L0,L1};out.filtered_candidates=out.candidates.size();return out;
}
// Bound temporary scores, norms and hit lists independently of logical tile size.
// Only the returned candidates/residuals grow with the selected output. Preserve
// original positions, so downstream finite-budget seeds and shard order are unchanged.
static WideBatch cpu_wide(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,const Layout& l){
 WideBatch out;out.points=U(t.w)*t.h;out.res_limbs={spec_limbs(l.spec,0),spec_limbs(l.spec,1)};
 if(out.points<=cpu_reference_points)return cpu_wide_chunk(t,es,o,l);
 auto visit=[&](auto&& self,Tile part,V offset)->void{
  if(U(part.w)*part.h>cpu_reference_points){Tile left=part,right=part;V delta;
   if(part.h>1){left.h=part.h/2;right.h-=left.h;right.j0+=left.h;delta=left.h*part.w;}
   else{left.w=part.w/2;right.w-=left.w;right.lo+=left.w;delta=left.w;}
   self(self,left,offset);self(self,right,offset+delta);return;
  }
  auto chunk=cpu_wide_chunk(part,es,o,l);out.rejected+=chunk.rejected;
  for(auto c:chunk.candidates){c.pos+=offset;out.candidates.push_back(c);}
  out.residuals.insert(out.residuals.end(),chunk.residuals.begin(),chunk.residuals.end());
 };
 visit(visit,t,0);out.filtered_candidates=out.candidates.size();return out;
}
// Audit scratch is bounded by points, including CPU scores, norms, hit lists and
// ranks. Compare each reference chunk directly with the GPU CSR; do not expand
// both sides' certificates into tile-sized nested vectors. Entries depend only
// on the lattice basis, so row() also works on translated subtiles.
static void audit_wide(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,const Layout& l,const WideBatch& b){
 V limit=1u<<18;
 if(auto raw=std::getenv("GNFS_CANDIDATE_CHUNK")){std::string s(raw);if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("GNFS_CANDIDATE_CHUNK must be a positive 32-bit integer");U n=std::stoull(s);if(!n||n>UINT32_MAX)throw std::runtime_error("GNFS_CANDIDATE_CHUNK must be a positive 32-bit integer");limit=V(std::min<U>(limit,n));}
 size_t next=0;U rejected=0,chunks=0,peak=0;
 auto visit=[&](auto&& self,Tile part,V offset)->void{
  U points=U(part.w)*part.h;
  if(points>limit){Tile left=part,right=part;V delta;
   if(part.h>1){left.h=part.h/2;right.h-=left.h;right.j0+=left.h;delta=left.h*part.w;}
   else{left.w=part.w/2;right.w-=left.w;right.lo+=left.w;delta=left.w;}
   self(self,left,offset);self(self,right,offset+delta);return;
  }
  auto ref=cpu_wide(part,es,o,l);rejected+=ref.rejected;++chunks;peak=std::max(peak,points);
  auto hits=b.has_hits?collect_hits(part,es,ref.candidates):HitLists{};
  for(size_t i=0;i<ref.candidates.size();i++,next++){
   if(next>=b.candidates.size())throw std::logic_error("wide GPU audit candidate mismatch");
   const auto& a=ref.candidates[i];const auto& c=b.candidates[next];
   if(c.pos!=a.pos+offset||c.a!=a.a||c.b!=a.b)throw std::logic_error("wide GPU audit position mismatch");
   const V R0=spec_limbs(l.spec,0),R1=spec_limbs(l.spec,1),L0=b.res_limbs[0],L1=b.res_limbs[1],R=L0+L1;
   const V* ref_r=ref.residuals.data()+i*size_t(R0+R1);const V* gpu_r=b.residuals.data()+next*size_t(R);
   auto side_match=[&](const V* rref,V Rs,const V* rgpu,V Ls){if(Ls>Rs||!std::equal(rref,rref+Ls,rgpu))return false;for(V j=Ls;j<Rs;j++)if(rref[j])return false;return true;};
   if(!side_match(ref_r,R0,gpu_r,L0)||!side_match(ref_r+R0,R1,gpu_r+L0,L1))throw std::logic_error("wide GPU audit residual mismatch");
   if(b.has_hits)for(int side=0;side<2;side++){
    auto& off=b.hit_offsets[side];auto& ps=b.hit_primes[side];
    std::vector<V> actual(ps.begin()+size_t(off[next]),ps.begin()+size_t(off[next+1]));auto& expected=hits[side][i];
    auto distinct=[](std::vector<V>& v){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());};distinct(actual);distinct(expected);
    if(actual!=expected)throw std::logic_error("GPU/CPU hit certificate mismatch");
   }
  }
 };
 visit(visit,t,0);
 if(next!=b.candidates.size()||rejected!=b.rejected)throw std::logic_error("wide GPU audit residual mismatch");
 std::cerr<<log_stamp()<<"audit_reference chunks="<<chunks<<" points_peak="<<peak<<" point_limit="<<limit<<"\n";
}
static bool split(Big n,Options o,U seed,std::vector<U>& out){
 std::vector<Big> todo{n};while(!todo.empty()){
  Big x=todo.back();todo.pop_back();if(x==1)continue;
  if(x<=UINT64_MAX&&prime(x.convert_to<U>())){if(x>o.lp||out.size()>=o.k)return false;out.push_back(x.convert_to<U>());continue;}
  if(out.size()+todo.size()+2>o.k)return false;Big d=0;
  if(x<=UINT64_MAX){U u=x.convert_to<U>();for(V i=0;i<4&&!d;i++)d=brent(u,seed+2*i,o.rho);for(V i=0;i<o.curves&&!d;i++)d=ecm(u,6+seed%100000+17*U(i),o.ecm_b1,o.ecm_b2);}
  else if(bits(x)<=128)d=factor128(x.convert_to<C128>(),seed,o);
  else throw std::runtime_error("residual exceeds native 128-bit cofactor capacity; set --mfb0/--mfb1 <=128");
  if(d<=1||d>=x||x%d!=0)return false;todo.push_back(d);todo.push_back(x/d);
 }return true;
}
static Big side_bound(Options o,int side){V b=side?o.mfb1:o.mfb0;Big bound=power(Big(side_options(o,side).lp),o.k);if(b)bound=std::min(bound,Big((Big(1)<<b)-1));return bound;}
static Big cofactor_bound(Options o){return std::max(side_bound(o,0),side_bound(o,1));}

struct Rel{Candidate c;std::vector<FactorKey> odd;Big rat;std::array<std::vector<U>,2> factors;};
static FactorKey key(int side,U p,U r=0){return FactorKey{p,r,static_cast<uint8_t>(side)};}
// Cache only successful, exact primality checks. Bound memory per persistent worker.
static bool certificate_prime(U p){
 thread_local std::unordered_set<U> primes;
 if(primes.count(p)){prime_cache_stats().hits.fetch_add(1,std::memory_order_relaxed);return true;}
 prime_cache_stats().misses.fetch_add(1,std::memory_order_relaxed);
 if(!prime(p))return false;
 if(primes.size()<65536)primes.insert(p);
 return true;
}
static void check_hit_layout(const WideBatch& b){
 for(int side=0;side<2;side++){
  const auto& off=b.hit_offsets[side];const auto& ps=b.hit_primes[side];
  if(off.size()!=b.candidates.size()+1||off.front()!=0||off.back()!=ps.size()||!std::is_sorted(off.begin(),off.end()))
   throw std::logic_error("GPU hit CSR layout mismatch");
 }
}
static bool verify(const Polynomial& f,Tile t,const HitLists& hits,size_t ci,const std::vector<std::pair<V,V>>& chars,Options o,Candidate c,const V* res,Rel& rel,const WideBatch& batch,bool raw=false){if(!batch.factor_status.empty()&&(batch.factor_status[2*ci]==COF_STATUS_ARITH_ERROR||batch.factor_status[2*ci+1]==COF_STATUS_ARITH_ERROR))throw std::logic_error("GPU cofactor arithmetic error");if(!o.audit&&!batch.factor_status.empty()&&(batch.factor_status[2*ci]==COF_STATUS_REJECT||batch.factor_status[2*ci+1]==COF_STATUS_REJECT))return false;if(c.b==0||gcd(mag(c.a),mag(c.b))!=1||c.pos>=U(t.w)*t.h)return false;auto expected=point(t,c.pos);if(expected.a!=c.a||expected.b!=c.b)throw std::logic_error("candidate coordinate mismatch");// (a,b) and (-a,-b) are one relation: normalize to b>0 instead of discarding half the lattice
 if(c.b<0){if(c.a==INT64_MIN)return false;c.a=-c.a;c.b=-c.b;}if(!raw&&f.c.back()!=1&&(bgcd(Big(c.b),f.c.back())!=1||bgcd(norm(f,c,1),f.c.back())!=1))return false;rel.c=c;std::vector<FactorKey> odd;odd.reserve(32);auto toggle=[&](FactorKey k){odd.push_back(k);};if(!raw&&(f.c.back()!=1||f.g1!=1))toggle(key(4,0));for(int s=0;s<2;s++){Options so=side_options(o,s);Big n=norm(f,c,s);if(!s&&!raw)rel.rat=n;if(!raw&&n<0)toggle(key(2,s));n=ab(n);if(n==0)return false;std::vector<U> factors;auto strip=[&](U p){if(p<2)throw std::logic_error("invalid hit prime");while(n%p==0){factors.push_back(p);n/=p;}};if(batch.has_hits){const auto& off=batch.hit_offsets[s];const auto& ps=batch.hit_primes[s];for(U j=off[ci];j<off[ci+1];j++)strip(ps[j]);}else for(V p:hits[s][ci])strip(p);if(s==1&&tile_q(t)>UINT32_MAX)strip(tile_q(t));V Ls=batch.res_limbs[s];const V* rptr=res+(s?batch.res_limbs[0]:0);if(n!=fromlimbs(rptr,Ls))throw std::logic_error("GPU/CPU residual certificate mismatch");if(n>side_bound(o,s))return false;std::vector<U> extra;size_t side=ci*2+s;
 if(!batch.factor_status.empty()&&batch.factor_status[side]==COF_STATUS_REJECT){if(o.audit&&split(n,so,U(c.pos)+31*s+1,extra))throw std::logic_error("GPU rejected a CPU-splittable cofactor");return false;}if(!batch.factor_status.empty()&&batch.factor_status[side]!=COF_STATUS_FALLBACK){V count=batch.factor_status[side];if(count>batch.factor_stride||count>so.k)throw std::logic_error("GPU cofactor count mismatch");Big product=1;for(V j=0;j<count;j++){U p=batch.factor_at(side*batch.factor_stride+j);if(p>so.lp||p<2)throw std::logic_error("invalid GPU cofactor certificate");product*=p;extra.push_back(p);}if(product!=n)throw std::logic_error("GPU cofactor product mismatch");}
 else{if(!split(n,so,U(c.pos)+31*s+1,extra))return false;Big product=1;for(U p:extra){if(p>so.lp||p<2)return false;product*=p;}if(product!=n)return false;}factors.insert(factors.end(),extra.begin(),extra.end());std::sort(factors.begin(),factors.end());for(size_t fi=0;fi<factors.size();){U p=factors[fi];size_t fj=fi+1;while(fj<factors.size()&&factors[fj]==p)++fj;size_t exp=fj-fi;if(!certificate_prime(p))return false;if(!raw){U root=0;if(s){U g=0,iv=inv(mod(c.b,p),p,g);if(g!=1)return false;root=mul(mod(c.a,p),iv,p);if(eval(f,root,p)||!deriv(f,root,p))return false;}if(exp&1)toggle(key(s,p,root));}fi=fj;}if(raw){rel.factors[s]=std::move(factors);}}if(raw)return true;for(size_t i=0;i<chars.size();i++){auto [p,r]=chars[i];U a=sub(mod(c.a,p),mul(r,mod(c.b,p),p),p);if(!a)return false;if(powmod(a,(p-1)/2,p)==p-1)toggle(key(3,i));}std::sort(odd.begin(),odd.end());{size_t out=0;for(size_t i=0;i<odd.size();){size_t j=i+1;while(j<odd.size()&&odd[j]==odd[i])++j;if((j-i)&1)odd[out++]=odd[i];i=j;}odd.resize(out);}rel.odd=std::move(odd);return true;}
static std::vector<std::pair<V,V>> characters(const Polynomial& f,U lp,V count){std::vector<std::pair<V,V>> v;for(U p=(lp>UINT32_MAX?(U(1)<<30):lp)+1;p<=UINT32_MAX&&v.size()<count;p++)if(prime(p)&&modb(f.c.back(),p))for(V r:roots(f,p))if(deriv(f,r,p)&&v.size()<count)v.emplace_back(V(p),r);if(v.size()!=count)throw std::runtime_error("character prime representation exhausted");return v;}
static Big try_dep(const std::vector<Rel>& rs,const Ids& ids,const Polynomial& f,const Big& N,U budget){{std::unordered_set<FactorKey,FactorKeyHash> parity;for(size_t i:ids)for(const auto& k:rs[i].odd){auto [it,inserted]=parity.insert(k);if(!inserted)parity.erase(it);}if(!parity.empty())return 0;}auto h=integral_model(f);V d=h.degree();P der(d);Big y;{auto rat_mul=[](const Big& a,const Big& b)->Big{return a*b;};CarryProduct<Big,decltype(rat_mul)> rat_prod(rat_mul);for(size_t i:ids)rat_prod.push(rs[i].rat);Big rat=rat_prod.finish_or([](){return Big(1);});if(rat<=0)return 0;y=iroot(rat,2);if(y*y!=rat)return 0;}P A;{auto alg_mul=[&](const P& a,const P& b){return pmul(a,b,h);};CarryProduct<P,decltype(alg_mul)> alg_prod(alg_mul);for(size_t i:ids){const auto& r=rs[i];P p(d);p[0]=f.c.back()*r.c.a;p[1]=-Big(r.c.b);alg_prod.push(std::move(p));}A=alg_prod.finish_or([d](){return one(d);});}for(V i=1;i<=d;i++)der[i-1]=Big(i)*h.c[i];A=pmul(A,pmul(der,der,h),h);P z;if(!square_root(A,h,budget,z))return 0;Big X=peval(z,h.m,N),Y=bm(y*peval(der,h.m,N),N);if(f.c.back()!=1||f.g1!=1){if(ids.size()%2)return 0;Big scale=bm(f.c.back()*binv(f.g1,N),N),r=1;U k=ids.size()/2;while(k){if(k&1)r=bm(r*scale,N);k>>=1;if(k)scale=bm(scale*scale,N);}Y=bm(Y*r,N);}if(bm(X*X-Y*Y,N)!=0)throw std::logic_error("square root mismatch");Big g=bgcd(X-Y,N);if(g>1&&g<N)return g;g=bgcd(X+Y,N);return g>1&&g<N?g:Big(0);}
// Independent exact reference for auditing the sieve (--exact-audit). Every tile
// point is classified from its Boost norm by trial division with *all* primes
// <= B (not the factor-base roots or prime-power lifts), the special-q, and a
// cofactor split with an unbounded budget, so a miss here is a true sieve loss.
static bool exact_cofactor(Big r,const Options& o,U seed,V& count){
 std::mt19937 gen{unsigned(seed)};std::vector<Big> todo{r};
 while(!todo.empty()){Big x=todo.back();todo.pop_back();if(x==1)continue;
  bool isprime=x<=UINT64_MAX?prime(x.convert_to<U>()):boost::multiprecision::miller_rabin_test(x,32,gen);
  if(isprime){if(x>o.lp||++count>o.k)return false;continue;}
  if(count+todo.size()+2>o.k)return false;Big d=0;
  if(x<=UINT64_MAX){U u=x.convert_to<U>();for(U s=seed|1;!d;s+=2)d=brent(u,s,U(1)<<40);}
  else for(U c=seed|1;!d;c++){Big a=2,b=2;for(;;){a=bm(a*a+c,x);b=bm(b*b+c,x);b=bm(b*b+c,x);Big g=bgcd(a-b,x);if(g>1){if(g<x)d=g;break;}}}
  todo.push_back(d);todo.push_back(x/d);}
 return true;}
static std::vector<V> exact_relations(const Polynomial& f,Tile t,U q,const std::vector<V>& primes,const Options& o){
 V n=t.w*t.h;size_t words=(size_t(n)+63)/64;std::vector<U> good(words);unsigned T=unsigned(std::min<size_t>(words,std::max(1u,std::thread::hardware_concurrency())));
 // A word belongs to one worker, so independent point decisions need no atomics.
 auto work=[&](unsigned id){for(size_t word=id;word<words;word+=T)for(U bit=0;bit<64&&U(word)*64+bit<n;bit++){V i=V(U(word)*64+bit);auto c=point(t,i);if(c.b==0||gcd(mag(c.a),mag(c.b))!=1)continue;bool ok=true;
  for(int s=0;s<2&&ok;s++){Big x=ab(norm(f,c,s));if(x==0){ok=false;break;}V L=std::max<V>(1,V((bits(x)+31)/32));auto a=limbs(x,L);
   auto strip=[&](V p){while(wrem(a.data(),p,L)==0)wdiv(a.data(),p,L);};for(V p:primes)strip(p);if(s==1&&q>1){while(!wrem64(a.data(),q,L))wdiv64(a.data(),q,L);}
   Big r=fromlimbs(a.data(),L);V count=0;if(r>side_bound(o,s)||!exact_cofactor(r,side_options(o,s),U(i)*2+s+1,count))ok=false;}
  if(ok)good[word]|=U(1)<<bit;}};
 std::vector<std::thread> pool;for(unsigned id=0;id<T;id++)pool.emplace_back(work,id);for(auto& th:pool)th.join();
 std::vector<V> out;for(V i=0;i<n;i++)if((good[i/64]>>(i%64))&1)out.push_back(i);return out;}
// Append-only local journal. One complete newline-terminated record per tile;
// an interrupted final record is discarded on resume. No claim of fsync/power-loss durability.
struct Journal {
 std::filesystem::path path;std::string header;U next=0;std::vector<Rel> rs;std::ofstream out;
 Journal(std::string name,std::string fingerprint,const Polynomial& f):path(name),header(std::move(fingerprint)){
  if(name.empty())return;
  if(std::filesystem::exists(path)&&std::filesystem::file_size(path)>0){std::ifstream in(path,std::ios::binary);std::string line;if(!std::getline(in,line)||line!=header||in.eof())throw std::runtime_error("checkpoint settings mismatch or incomplete header");auto good=in.tellg();while(std::getline(in,line)){if(in.eof())break;std::istringstream rec(line);U index,count;if(!(rec>>index>>count)||index!=next)throw std::runtime_error("checkpoint record index mismatch");for(U i=0;i<count;i++){Rel r;size_t n;if(!(rec>>r.c.a>>r.c.b>>n))throw std::runtime_error("bad checkpoint relation");r.c.pos=0;r.rat=norm(f,r.c,0);for(size_t j=0;j<n;j++){std::string tok;FactorKey k;if(!(rec>>tok)||!parse_factor_key(tok,k))throw std::runtime_error("bad checkpoint parity");r.odd.push_back(k);}if(!std::is_sorted(r.odd.begin(),r.odd.end())||std::adjacent_find(r.odd.begin(),r.odd.end())!=r.odd.end())throw std::runtime_error("bad checkpoint parity ordering");rs.push_back(std::move(r));}std::string extra;if(rec>>extra)throw std::runtime_error("bad checkpoint record trailing content");next++;good=in.tellg();}in.close();std::filesystem::resize_file(path,static_cast<uintmax_t>(good));}
  else{std::ofstream init(path,std::ios::binary|std::ios::trunc);init<<header<<'\n';if(!init)throw std::runtime_error("checkpoint header write failed");}
  out.open(path,std::ios::binary|std::ios::app);if(!out)throw std::runtime_error("checkpoint open failed");
 }
 void commit(U i,size_t first){if(path.empty())return;if(i!=next)throw std::logic_error("checkpoint order");out<<i<<' '<<rs.size()-first;for(size_t j=first;j<rs.size();j++){auto& r=rs[j];out<<' '<<r.c.a<<' '<<r.c.b<<' '<<r.odd.size();for(auto& k:r.odd)out<<' '<<k;}out<<'\n';out.flush();if(!out)throw std::runtime_error("checkpoint write failed");next++;}
};
struct ShardWriter{
 AsyncShardWriter writer;
 explicit ShardWriter(const std::string& name,const std::string& fingerprint,bool geometric,bool async_mode=true):writer(name,fingerprint,geometric,async_mode){}
 std::filesystem::path path(U i)const{return writer.path(i);}
 bool done(U i)const{return writer.done(i);}
 void commit(U i,U q,U r,Tile t,const std::vector<Rel>& rels,double secs){
  if(!writer.enabled())return;
  std::vector<ShardRelation> out;out.reserve(rels.size());
  for(const auto& rel:rels){out.push_back(ShardRelation{rel.c.a,rel.c.b,rel.factors});}
  writer.commit(i,q,r,t,std::move(out),secs);
 }
 void flush(){writer.flush();}
 U written_shards()const{return writer.written_shards();}
 U written_relations()const{return writer.written_relations();}
 size_t queue_peak()const{return writer.queue_peak();}
 double writer_seconds()const{return writer.writer_seconds();}
};
static void write_polyfile(const std::string& path,const Polynomial& f,const Big& N){if(path.empty())return;std::ofstream out(path);out<<"n: "<<N<<"\nY0: "<<f.g0<<"\nY1: "<<f.g1<<"\nskew: "<<std::ldexp(1.0,f.skew_exp)<<'\n';for(size_t i=0;i<f.c.size();i++)out<<'c'<<i<<": "<<f.c[i]<<'\n';out.close();if(!out)throw std::runtime_error("cannot export polynomial");}
static void help(){std::cerr<<log_stamp()<<"usage: gnfs N [--cpu] [--plan] [--degree d] [--B n] [--lp n] [--k n] [--width n] [--height n] [--tiles n (0=unlimited)] [--relations-target n (new raw reports, 0=unlimited)] [--log-every n (default=10, 0=no progress)] [--gpu-dispatch-profile auto|bounded|throughput] [--gpu-memory-budget-mib n] [--gpu-inflight n (tiles in flight on the GPU, default=6)] [--q n | --q-min n --q-max n] [--q-tiles n] [--checkpoint file] [--fb-cache dir|off] [--la-every n] [--dependencies n (0=all)] [--poly c0,c1,...,c(d-1),m | --poly-file cado.poly] [--poly-keep n] [--audit] [--all] [--auto-q] [--relation-dir directory (implies --sieve-only)] [--exact-audit] [--write-poly file]\n";}
static U argnum(const std::string& s){size_t at=0;if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("expected unsigned integer: "+s);U x=std::stoull(s,&at);if(at!=s.size())throw std::runtime_error("invalid integer");return x;}
static V vnum(U x){if(x>UINT32_MAX)throw std::runtime_error("option exceeds 32-bit index/prime representation");return V(x);}
int main(int argc,char** argv){try{auto setup_start=std::chrono::steady_clock::now();
 if(argc<2||std::string(argv[1])=="--help"){help();return argc<2?2:0;}
 std::string decimal=argv[1];if(decimal.empty()||decimal.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("N must be a positive decimal integer");Big N=0;for(char c:decimal)N=N*10+(c-'0');if(N<4)throw std::runtime_error("N must be >=4");
 U nb=bits(N);V degree=nb<=120?3:nb<=200?5:nb<=500?5:nb<=1000?6:8;
 // Heuristic starting values, not an NFS parameter optimization or a completion estimate.
 V B=nb<=120?100:nb<=200?2000:nb<=500?50000:200000, w=nb<=120?256:1024,h=nb<=120?32:128,powerlimit=4096,qtiles=1,nchars=16;U q=0,qmin=0,qmax=0;
 Options o;o.batch=4096;o.lp=nb<=120?1000:V(U(B)*20);
 // Above 200 bits: lim/lpb/I/qmin follow the CADO-NFS parameter files by decimal size
 // (lim0, lpb0, I = log2 sieve width, qmin), except the measured c130 q start.
 // These need a good polynomial (--poly-file).
 V table_qmin=0;if(nb>200){struct Row{size_t digits;V lim,lpb,I,qmin;};static const Row rows[]={{70,300000,20,11,30000},{80,300000,21,11,70000},{90,400000,23,11,200000},{100,650000,25,11,180000},{110,1300000,26,12,240000},{120,2500000,27,12,600000},{130,6000000,28,13,25000},{140,11000000,30,13,2400000},{150,28000000,31,14,3000000},{SIZE_MAX,38000000,31,14,10000000}};
  size_t digits=decimal.size();for(auto& r:rows)if(digits<=r.digits){B=r.lim;o.lp=r.lpb>=32?UINT32_MAX:V(1u<<r.lpb);w=V(1)<<r.I;h=V(1)<<(r.I-1);table_qmin=r.qmin;break;}}if(decimal.size()>150){o.lp=U(1)<<39;o.k=4;o.lpb0=38;o.lpb1=39;o.curves=8;o.ecm_b1=2000;}U relation_limit=0,tiles=nb<=120?12:100,attempts=2000,witness=64,poly_keep=16,dependencies_limit=64,la_every=1,log_every=10,gpu_inflight=6,gpu_memory_mib=0;bool settings=false,exact_audit=false,rho_set=false,cpu=false,plan=false,lp_set=false,lpb0_set=false,lpb1_set=false,power_set=false,la_set=false,sieve_only=false,auto_q=false,B_set=false,q_set=false,fb_cache_set=false;std::string poly,polyfile,checkpoint,relationdir,writepoly,fb_cache_opt,gpu_dispatch_profile="auto";
 for(int i=2;i<argc;i++){std::string a=argv[i];if(a=="--cpu")cpu=true;else if(a=="--all")o.all=true;else if(a=="--audit")o.audit=true;else if(a=="--exact-audit")exact_audit=true;else if(a=="--plan")plan=true;else if(a=="--settings")settings=true;else if(a=="--sieve-only")sieve_only=true;else if(a=="--auto-q")auto_q=true;else{if(++i==argc)throw std::runtime_error("missing option value: "+a);std::string value=argv[i];if(a=="--gpu-dispatch-profile"){if(value!="auto"&&value!="bounded"&&value!="throughput")throw std::runtime_error("--gpu-dispatch-profile must be auto, bounded or throughput");gpu_dispatch_profile=value;continue;}if(a=="--poly"){poly=value;continue;}if(a=="--poly-file"){polyfile=value;continue;}if(a=="--relation-dir"){relationdir=value;continue;}if(a=="--write-poly"){writepoly=value;continue;}if(a=="--checkpoint"){checkpoint=value;continue;}if(a=="--fb-cache"){fb_cache_opt=value;fb_cache_set=true;continue;}U x=argnum(value);if(a=="--tiles")tiles=x;else if(a=="--relations-target")relation_limit=x;else if(a=="--log-every")log_every=x;else if(a=="--lp"){o.lp=x;lp_set=true;}else if(a=="--q"){q=x;q_set=true;}else if(a=="--q-min"){qmin=x;q_set=true;}else if(a=="--q-max"){qmax=x;q_set=true;}else if(a=="--gpu-memory-budget-mib"){if(!x||x>UINT64_MAX/(1024*1024))throw std::runtime_error("--gpu-memory-budget-mib is out of range");gpu_memory_mib=x;}else if(a=="--gpu-inflight"){if(!x)throw std::runtime_error("--gpu-inflight must be positive");gpu_inflight=x;}else if(a=="--poly-attempts")attempts=x;else if(a=="--poly-primes")witness=x;else if(a=="--poly-keep")poly_keep=x;else if(a=="--dependencies")dependencies_limit=x;else if(a=="--la-every"){la_every=x;la_set=true;}else{V v=vnum(x);if(a=="--degree")degree=v;else if(a=="--B"){B=v;B_set=true;}else if(a=="--power"){powerlimit=v;power_set=true;}else if(a=="--k")o.k=v;else if(a=="--lpb0"){o.lpb0=v;lpb0_set=true;}else if(a=="--lpb1"){o.lpb1=v;lpb1_set=true;}else if(a=="--mfb0")o.mfb0=v;else if(a=="--mfb1")o.mfb1=v;else if(a=="--width")w=v;else if(a=="--height")h=v;else if(a=="--q-tiles")qtiles=v;else if(a=="--chars")nchars=v;else if(a=="--small")o.small=v;else if(a=="--batch")o.batch=v;else if(a=="--slack")o.slack=v;else if(a=="--rho"){o.rho=v;rho_set=true;}else if(a=="--curves")o.curves=v;else if(a=="--ecm-b1")o.ecm_b1=v;else if(a=="--ecm-b2")o.ecm_b2=v;else throw std::runtime_error("unknown option: "+a);}}}
 if(q>INT64_MAX||qmin>INT64_MAX||qmax>INT64_MAX)throw std::runtime_error("special-q must be <= INT64_MAX (64-bit lattice coordinates)");
 if(o.lpb0>63||o.lpb1>63||o.mfb0>128||o.mfb1>128)throw std::runtime_error("lpb must be <=63 and mfb <=128");
 if(lp_set){if(!lpb0_set)o.lpb0=0;if(!lpb1_set)o.lpb1=0;}
 if(o.lpb0&&o.lpb1)o.lp=U(1)<<std::max(o.lpb0,o.lpb1);else{if(o.lpb0)o.lp=std::max(o.lp,U(1)<<o.lpb0);if(o.lpb1)o.lp=std::max(o.lp,U(1)<<o.lpb1);}
 if(!lp_set)o.lp=std::max<U>(o.lp,B);if(!rho_set)o.rho=V(std::min(double(1<<24),std::max(1000.0,8*std::sqrt(double(o.lp)))));if(auto_q||(!q_set&&!B_set&&nb>120)){if(q_set)throw std::runtime_error("--auto-q conflicts with explicit q settings");qmin=table_qmin&&!B_set?table_qmin:std::max<V>(2,B/2);qmax=std::min<U>(o.lp,INT64_MAX);}if(!relationdir.empty())sieve_only=true;if(sieve_only&&relationdir.empty())throw std::runtime_error("--sieve-only needs --relation-dir <directory> (where relation files are written)");if(relation_limit&&!sieve_only)throw std::runtime_error("--relations-target requires --sieve-only or --relation-dir");if(sieve_only&&!checkpoint.empty())throw std::runtime_error("--sieve-only uses --relation-dir for resume; remove --checkpoint");if(!power_set)powerlimit=std::max(powerlimit,B);if(!la_set&&nb>120)la_every=16;
 if(B<2||o.k>MAXF||side_options(o,0).lp<B||side_options(o,1).lp<B||o.lp<B||!w||!h||U(w)*h>=U(INT_MAX)/2||!o.batch||!qtiles||!attempts||!witness||(q&&(qmin||qmax))||((qmin||qmax)&&(!qmin||qmin>qmax))||degree<3||!poly_keep||(!poly.empty()&&!polyfile.empty()))throw std::runtime_error("invalid settings; degree >=3, tile points < INT_MAX/2 (scan representation), lp>=B, valid q range required");
 if(cofactor_bound(o)>((Big(1)<<128)-1))throw std::runtime_error("cofactor capacity is 128 bits; set --mfb0/--mfb1 <=128");
 if(settings){std::cout<<"{\"degree\":"<<degree<<",\"B\":"<<B<<",\"lp\":"<<o.lp<<",\"k\":"<<o.k<<",\"width\":"<<w<<",\"height\":"<<h<<",\"q\":"<<q<<",\"q_min\":"<<qmin<<",\"q_max\":"<<qmax<<",\"lpb0\":"<<o.lpb0<<",\"lpb1\":"<<o.lpb1<<",\"mfb0\":"<<o.mfb0<<",\"mfb1\":"<<o.mfb1<<"}\n";return 0;}
 if(N%2==0){std::cout<<"factor 2 "<<N/2<<"\n";return 0;}Big sq=iroot(N,2);if(sq*sq==N){std::cout<<"factor "<<sq<<' '<<sq<<'\n';return 0;}
 Polynomial f;if(!polyfile.empty())f=read_polyfile(polyfile,N,witness,sieve_only);else if(poly.empty())f=choose(N,degree,attempts,witness,poly_keep);else{std::replace(poly.begin(),poly.end(),',',' ');std::istringstream in(poly);P a;Big x;while(in>>x)a.push_back(x);if(!in.eof()||a.size()<4)throw std::runtime_error("invalid --poly");f.m=a.back();f.g0=-f.m;a.back()=1;f.c=std::move(a);if(f.m<2||f.degree()<3||homogeneous(f.c,1,1)==0)throw std::runtime_error("invalid polynomial");Big v=0;for(size_t i=f.c.size();i--;)v=v*f.m+f.c[i];if(v!=N)throw std::runtime_error("f(m)!=N");if(!witness_ok(f,witness))throw std::runtime_error("no inert prime witness within --poly-primes");}
 if(polyfile.empty()&&poly.empty()&&nb>300)std::cerr<<log_stamp()<<"warning: the internal base-m polynomial is far from CADO-NFS polyselect quality (RSA-129: ~170x fewer relations per special-q); use --poly-file\n";
 std::ostringstream desc;desc<<"degree="<<f.degree()<<" m="<<f.m<<" Y0="<<f.g0<<" Y1="<<f.g1<<" skew_log2="<<f.skew_exp<<" coefficients=";for(auto& x:f.c)desc<<x<<',';
 std::cerr<<log_stamp()<<"N_bits="<<nb<<" "<<desc.str()<<" backend="<<(cpu?"CPU":"CUDA")<<"\n";
 std::cerr<<log_stamp()<<"B="<<B<<" lp="<<o.lp<<" k="<<o.k<<" width="<<w<<" height="<<h<<" tiles="<<tiles<<" q="<<q<<" q-range="<<qmin<<":"<<qmax<<" lpb="<<o.lpb0<<":"<<o.lpb1<<" mfb="<<o.mfb0<<":"<<o.mfb1<<"\n";
 write_polyfile(writepoly,f,N);if(plan){auto l=layout(f,lattice(0,0,w,h,1),o);std::cout<<"plan N_bits="<<nb<<" degree="<<f.degree()<<" limbs="<<l.spec.limbs<<" norm_capacity_bits="<<U(l.spec.limbs)*32<<"\n";return 0;}
#ifdef CPU_ONLY
 if(!cpu)throw std::runtime_error("CPU-only binary: explicitly use --cpu");
#endif
 auto is_cache_off=[](const std::string& v){std::string lo;lo.reserve(v.size());for(unsigned char ch:v)lo.push_back(char(std::tolower(ch)));return lo.empty()||lo=="0"||lo=="off"||lo=="none";};
 std::filesystem::path fb_cache_dir;
 if(fb_cache_set){if(!is_cache_off(fb_cache_opt))fb_cache_dir=fb_cache_opt;}
 else if(const char* env_fb=std::getenv("GNFS_FB_CACHE")){std::string ev(env_fb);if(!is_cache_off(ev))fb_cache_dir=ev;}
 else if(!relationdir.empty()){fb_cache_dir=std::filesystem::path(relationdir)/".fb-cache";}
 std::array<std::vector<Root>,2> fb;FbCacheStatus fb_status=FbCacheStatus::Disabled;
 auto fb_start=std::chrono::steady_clock::now();
 if(!fb_cache_dir.empty()){
  std::vector<std::string> coeff_strs;coeff_strs.reserve(f.c.size());for(const auto& x:f.c)coeff_strs.push_back(x.str());
  auto fb_key=fb_cache_key(f.degree(),f.g0.str(),f.g1.str(),coeff_strs,B,powerlimit);
  fb_status=load_fb_cache(fb_cache_dir,fb_key,B,powerlimit,fb);
  if(fb_status!=FbCacheStatus::Hit){fb=factorbase(f,B,powerlimit);save_fb_cache(fb_cache_dir,fb_key,B,powerlimit,fb);}
 }else{fb=factorbase(f,B,powerlimit);}
 double fb_setup_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-fb_start).count();
 auto chars=sieve_only?std::vector<std::pair<V,V>>{}:characters(f,o.lp,nchars);Big bound=cofactor_bound(o);
 std::cerr<<log_stamp()<<"factor base: rational="<<fb[0].size()<<" algebraic="<<fb[1].size()<<" fb_cache="<<fb_cache_status_name(fb_status)<<" fb_setup_seconds="<<fb_setup_seconds<<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-setup_start).count()<<" fb_hash0="<<std::hex<<fb_hash(fb[0])<<" fb_hash1="<<fb_hash(fb[1])<<std::dec<<" cofactor rho_budget="<<o.rho<<" ecm_curves="<<o.curves<<" B1="<<o.ecm_b1<<"\n";
 std::ostringstream fingerprint;fingerprint<<((o.lpb0||o.lpb1||o.mfb0||o.mfb1)?"GNFS031 ":"GNFS029 ")<<N<<' '<<desc.str()<<' '<<B<<' '<<o.lp<<' '<<o.k<<' '<<w<<' '<<h<<' '<<powerlimit<<' '<<q<<' '<<qmin<<' '<<qmax<<' '<<qtiles<<' '<<nchars<<' '<<o.slack<<' '<<o.all<<' '<<o.rho<<' '<<o.curves<<' '<<o.ecm_b1<<' '<<o.ecm_b2;if(o.lpb0||o.lpb1||o.mfb0||o.mfb1)fingerprint<<' '<<o.lpb0<<' '<<o.lpb1<<' '<<o.mfb0<<' '<<o.mfb1;
 // Exact by default: every verified relation is written; downstream filters dedup by (a,b).
 const char* geo=std::getenv("GNFS_GEOMETRIC_DEDUP");const bool dedup=sieve_only&&qmin&&geo&&std::string(geo)=="1";
 ShardWriter shards(relationdir,fingerprint.str(),dedup);Journal j(checkpoint,fingerprint.str(),f);auto& rs=j.rs;std::set<std::pair<I,I>> seen;for(auto& r:rs)seen.emplace(r.c.a,r.c.b);if(j.next)std::cerr<<log_stamp()<<"resume next tile="<<j.next<<" relations="<<rs.size()<<"\n";
 auto start=std::chrono::steady_clock::now();std::mt19937_64 rng(17);size_t last_la=0,la_next=30;auto solve=[&](){if(rs.empty()||rs.size()==last_la)return false;last_la=rs.size();auto deps=dependencies(rs,dependencies_limit);for(auto& d:deps){Big g=try_dep(rs,d,f,N,witness);if(g>1&&g<N&&N%g==0){std::cout<<"factor "<<g<<' '<<N/g<<'\n';return true;}}for(int i=0;i<16&&!deps.empty();i++){Ids d=deps.front();for(size_t k=1;k<deps.size();k++)if(rng()&1)d=sx(d,deps[k]);Big g=try_dep(rs,d,f,N,witness);if(g>1&&g<N&&N%g==0){std::cout<<"factor "<<g<<' '<<N/g<<'\n';return true;}}return false;};
 std::vector<V> trial_primes;if(exact_audit)for(V p=2;p<=B;p++)if(prime(p))trial_primes.push_back(p);
 U audit_exact=0,audit_gpu=0,audit_both=0,audit_sieve_miss=0,audit_cofactor_miss=0;
 const bool host_entries=cpu||o.audit;using EntrySet=std::array<std::vector<Entry>,2>;
 // Up to `depth` tiles in flight on the GPU, each on its own CUDA stream. Completed
 // GPU tiles enter CPU verification in completion order (no head-of-line blocking),
 // while shard/journal commits are strictly drained in submission/tile-ID order via
 // TileReorderBuffer. Shard formatting and disk I/O run asynchronously on ShardWriter's
 // background thread. Profiling runs one tile at a time.
 // --gpu-inflight (default 6). On RTX 4090 / 20 threads the throughput levels off from
 // 3; the default leaves headroom for faster GPUs. Each RSA-129-size tile (8192x4096)
 // in flight holds about 0.4 GB of device memory.
 struct Work{U k=0,seq=0,q=0,root=0;Tile t{};Layout l;std::shared_ptr<const EntrySet> es;std::array<std::vector<Root>,2> extra;double backend=0;WideBatch b;std::exception_ptr error;};
 struct VerifiedTile{U k=0,q=0,root=0;Tile t{};Layout l;WideBatch b;double backend=0,host=0;std::vector<Rel> accepted;U filtered=0,gpu_sides=0,gpu_rejects=0,verified_count=0;HitLists audit_hits;};
#ifndef CPU_ONLY
 if(!cpu){configure_gpu_memory(gpu_memory_mib*1024*1024);configure_gpu_dispatch(gpu_dispatch_profile);}
 auto merge_wide_batch=[&](WideBatch& dst,const WideBatch& src,V pos_offset){
  if(dst.points==0){
   dst.res_limbs=src.res_limbs;dst.has_hits=src.has_hits;
   dst.factor_stride=src.factor_stride;dst.factors_are_32=src.factors_are_32;
   if(src.has_hits){dst.hit_offsets[0]={0};dst.hit_offsets[1]={0};}
  }else{
   if(dst.res_limbs!=src.res_limbs)throw std::logic_error("stripe residual width mismatch");
   if(dst.has_hits!=src.has_hits)throw std::logic_error("stripe hit certificate layout mismatch");
   if(dst.factor_status.empty()!=src.factor_status.empty())throw std::logic_error("stripe cofactor status layout mismatch");
   if(!dst.factor_status.empty()&&dst.factor_stride!=src.factor_stride)throw std::logic_error("stripe cofactor stride mismatch");
  }
  dst.points+=src.points;dst.rejected+=src.rejected;dst.filtered_candidates+=src.filtered_candidates;
  dst.gpu_cofactor_sides+=src.gpu_cofactor_sides;dst.gpu_rejected_sides+=src.gpu_rejected_sides;
  for(auto c:src.candidates){c.pos+=pos_offset;dst.candidates.push_back(c);}
  dst.residuals.insert(dst.residuals.end(),src.residuals.begin(),src.residuals.end());
  if(!src.factor_status.empty()){
   dst.factor_status.insert(dst.factor_status.end(),src.factor_status.begin(),src.factor_status.end());
   if(dst.factors_are_32&&src.factors_are_32){
    dst.factors32.insert(dst.factors32.end(),src.factors32.begin(),src.factors32.end());
   }else{
    if(dst.factors_are_32){
     dst.factors.reserve(dst.factors32.size()+src.factor_count());
     for(V x:dst.factors32)dst.factors.push_back(U(x));
     dst.factors32.clear();dst.factors_are_32=false;
    }
    for(size_t i=0;i<src.factor_count();i++)dst.factors.push_back(src.factor_at(i));
   }
  }
  if(src.has_hits){
   for(int s=0;s<2;s++){
    U base=dst.hit_offsets[s].back();
    for(size_t i=1;i<src.hit_offsets[s].size();i++)dst.hit_offsets[s].push_back(base+src.hit_offsets[s][i]);
    dst.hit_primes[s].insert(dst.hit_primes[s].end(),src.hit_primes[s].begin(),src.hit_primes[s].end());
   }
  }
 };
#endif
 [[maybe_unused]] const size_t depth=std::getenv("GNFS_PROFILE")?1:size_t(gpu_inflight);
 const size_t gpu_budget_bytes=gpu_memory_mib*1024*1024;
 // Cache holds only the current q's roots; after clear, only live Work objects retain old-q entries (bounded by depth plus the finishing Work).
 U index=0,commit_seq=0,exported=0,proactive_splits=0;size_t active_gpu=0;bool solved=false,stop=false;U cached_q=0;std::map<U,std::shared_ptr<const EntrySet>> cached_entries;
 VerifyPool verification;
 CompletionQueue<std::unique_ptr<Work>> completed;
 TileReorderBuffer<VerifiedTile> reorder(0);
 std::unique_ptr<DispatchPool> dispatch_pool;
#ifndef CPU_ONLY
 if(!cpu)dispatch_pool=std::make_unique<DispatchPool>(depth);
#endif
 double gpu_seconds=0,host_seconds=0,progress_seconds=0,verify_seconds=0,commit_seconds=0,queue_wait_seconds=0;U progress_lines=0;
 struct Progress{U count=0,first=0,last=0,points=0,candidates=0,rejected=0,gpu_sides=0,gpu_rejects=0,cpu_sides=0,verified=0,q=0,root=0;V limbs=0;double backend=0,host=0;} progress;
 auto emit_progress=[&](){if(!progress.count)return;auto began=std::chrono::steady_clock::now();
  // cerr is unit-buffered: format the complete record before the single write,
  // instead of flushing after every field. q/limbs describe the final tile;
  // counters and durations cover all batch_tiles actually processed.
  std::ostringstream line;line<<log_stamp()<<"tile="<<progress.last<<" first_tile="<<progress.first<<" batch_tiles="<<progress.count<<" q="<<progress.q<<":"<<progress.root<<" limbs="<<progress.limbs<<" points="<<progress.points<<" residual_candidates="<<progress.candidates<<" rejected="<<progress.rejected<<" gpu_cofactor_sides="<<progress.gpu_sides<<" gpu_rejected_sides="<<progress.gpu_rejects<<" cpu_cofactor_sides="<<progress.cpu_sides<<" verified="<<progress.verified<<" total="<<(sieve_only?exported:rs.size())<<" backend_seconds="<<progress.backend<<" audit_verify_seconds="<<progress.host<<" rels_per_sec="<<double(sieve_only?exported:rs.size())/std::max(1e-9,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count())<<"\n";
  std::cerr<<line.str();progress_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();++progress_lines;progress=Progress{};};
 // Diagnostic only (GNFS_GEOMETRIC_DEDUP=1), lossy: drop a relation found at q when a smaller
 // special-q p in [qmin,q) geometrically covers it: (1) p divides the algebraic norm with an
 // unramified affine root a/b mod p, (2) (a,b) or (-a,-b) lies in p's sieved region, and
 // (3) with p as special-q the large primes (> B, p excluded) are at most k and all <= side 1 lp.
 // It ignores mfb1, the approximate score gate and finite-budget
 // cofactorization at p, and assumes ascending special-q order, so p may not have written it.
 std::atomic<U> duplicates{0};
 auto duplicate=[&](const Rel& r,U q){if(!dedup)return false;const auto& fa=r.factors[1];
  const U lp1=side_options(o,1).lp;
  // Pre-aggregate large primes (> B) once per relation (Issue #9 / PERF-09).
  V total_large=0,over_lp1=0;
  for(U z:fa)if(z>B){++total_large;if(z>lp1)++over_lp1;}
  for(size_t x=0;x<fa.size();x++){U p=fa[x];if((x&&fa[x-1]==p)||p==q||p<qmin||p>=q)continue;
   V rem_large=total_large;V rem_over=over_lp1;
   if(p>B){for(size_t k=x;k<fa.size()&&fa[k]==p;++k){--rem_large;if(p>lp1)--rem_over;}}
   if(rem_over>0||rem_large>o.k)continue;
   U g=0,bi=inv(mod(r.c.b,p),p,g);if(g!=1)continue;U rt=mul(mod(r.c.a,p),bi,p);if(!deriv(f,rt,p))continue;
   Tile u=cached_lattice(p,rt,w,h,f.skew_exp,lattice);
   if(lattice_contains_point(u,r.c.a,r.c.b,w,h,qtiles))return true;}
  return false;};
 auto verify_work=[&](Work& wk)->VerifiedTile{
  auto host_start=std::chrono::steady_clock::now();
  auto& b=wk.b;const Tile& t=wk.t;const Layout& l=wk.l;U qq=wk.q;gpu_seconds+=wk.backend;
  if(b.res_limbs[0]<1||b.res_limbs[1]<1||b.res_limbs[0]>spec_limbs(l.spec,0)||b.res_limbs[1]>spec_limbs(l.spec,1))throw std::logic_error("GPU/CPU residual width mismatch");
  const size_t res_stride=size_t(b.res_limbs[0])+b.res_limbs[1];
  if(b.residuals.size()!=b.candidates.size()*res_stride||(!b.factor_status.empty()&&(b.factor_status.size()!=b.candidates.size()*2||b.factor_count()!=b.factor_status.size()*b.factor_stride)))throw std::logic_error("GPU/CPU result layout mismatch");if(b.has_hits)check_hit_layout(b);
  for(V status:b.factor_status){if(status==COF_STATUS_ARITH_ERROR)throw std::logic_error("GPU cofactor arithmetic error");if(status==COF_STATUS_PENDING||status==COF_STATUS_WIDE_PENDING)throw std::logic_error("unresolved GPU cofactor status");}
  if(o.audit&&!cpu)audit_wide(t,*wk.es,o,l,b);
  auto hits=b.has_hits?HitLists{}:collect_hits(t,*wk.es,b.candidates);
  // A GPU definitive cofactor reject needs no host work (audit mode re-checks it inside verify).
  std::vector<size_t> todo;todo.reserve(b.candidates.size());for(size_t i=0;i<b.candidates.size();i++){bool rejected=!b.factor_status.empty()&&(b.factor_status[2*i]==COF_STATUS_REJECT||b.factor_status[2*i+1]==COF_STATUS_REJECT);if(!rejected||o.audit)todo.push_back(i);}
  // Exact Boost verification of the survivors, split across host threads; results are merged in candidate order.
  std::vector<Rel> found(todo.size());std::vector<char> ok(todo.size());
  auto verify_start=std::chrono::steady_clock::now();verification.run(todo.size(),[&](size_t x){size_t i=todo[x];ok[x]=verify(f,t,hits,i,chars,o,b.candidates[i],b.residuals.data()+i*res_stride,found[x],b,sieve_only);if(ok[x]&&sieve_only&&duplicate(found[x],qq)){ok[x]=0;duplicates++;}},bound>UINT64_MAX?1:64);verify_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-verify_start).count();
  VerifiedTile vt;vt.k=wk.k;vt.q=wk.q;vt.root=wk.root;vt.t=t;vt.l=l;vt.backend=wk.backend;
  vt.filtered=cpu?U(b.candidates.size()):b.filtered_candidates;
  vt.gpu_sides=cpu?U(0):b.gpu_cofactor_sides;
  vt.gpu_rejects=cpu?U(0):b.gpu_rejected_sides;
  vt.accepted.reserve(todo.size());
  for(size_t x=0;x<todo.size();x++)if(ok[x])vt.accepted.push_back(std::move(found[x]));
  vt.verified_count=U(vt.accepted.size());
  if(exact_audit){vt.audit_hits=std::move(hits);vt.b=std::move(b);}
  else{vt.b.points=b.points;vt.b.rejected=b.rejected;}
  vt.host=std::chrono::duration<double>(std::chrono::steady_clock::now()-host_start).count();
  return vt;
 };
 auto commit_tile=[&](VerifiedTile&& vt){
  auto commit_start=std::chrono::steady_clock::now();
  U k=vt.k,qq=vt.q,root=vt.root;size_t first=rs.size();U added=0;
  if(sieve_only){
   shards.commit(k,qq,root,vt.t,vt.accepted,vt.backend);
   added=vt.accepted.size();exported+=added;
   if(relation_limit&&exported>=relation_limit)stop=true;
  }else{
   for(auto& r:vt.accepted)if(seen.emplace(r.c.a,r.c.b).second)rs.push_back(std::move(r));
   added=rs.size()-first;
  }
  if(exact_audit){
   auto& b=vt.b;const size_t res_stride=size_t(b.res_limbs[0])+b.res_limbs[1];
   std::set<V> found,sieved;for(size_t i=0;i<b.candidates.size();i++){sieved.insert(b.candidates[i].pos);Rel r;if(verify(f,vt.t,vt.audit_hits,i,chars,o,b.candidates[i],b.residuals.data()+i*res_stride,r,b,true))found.insert(b.candidates[i].pos);}
   auto ex=exact_relations(f,vt.t,qq,trial_primes,o);U both=0,sieve_miss=0,cof_miss=0;for(V pos:ex){if(found.count(pos))both++;else if(sieved.count(pos))cof_miss++;else sieve_miss++;}
   audit_exact+=ex.size();audit_gpu+=found.size();audit_both+=both;audit_sieve_miss+=sieve_miss;audit_cofactor_miss+=cof_miss;
   std::cerr<<log_stamp()<<"exact_audit tile="<<k<<" exact="<<ex.size()<<" backend="<<found.size()<<" both="<<both<<" missed_by_sieve="<<sieve_miss<<" missed_by_cofactor="<<cof_miss<<" backend_only="<<found.size()-both<<"\n";if(found.size()!=both)throw std::logic_error("backend reported a relation outside the exact reference set");
  }
  j.commit(k,first);
  double csec=std::chrono::duration<double>(std::chrono::steady_clock::now()-commit_start).count();
  commit_seconds+=csec;host_seconds+=vt.host+csec;
  if(log_every){if(!progress.count)progress.first=k;++progress.count;progress.last=k;progress.q=qq;progress.root=root;progress.limbs=vt.l.spec.limbs;progress.points+=vt.b.points;progress.candidates+=vt.filtered;progress.rejected+=vt.b.rejected;progress.gpu_sides+=vt.gpu_sides;progress.gpu_rejects+=vt.gpu_rejects;progress.cpu_sides+=vt.filtered*2-vt.gpu_sides;progress.verified+=added;progress.backend+=vt.backend;progress.host+=vt.host+csec;if(progress.count>=log_every)emit_progress();}
  if(!sieve_only&&la_every&&(k+1)%la_every==0&&rs.size()>=std::max<size_t>(30,la_next)){la_next=nb>120?rs.size()+rs.size()/10:0;if(solve())solved=stop=true;}
 };
 auto drain_completed=[&](Work& wk){
  if(wk.error)std::rethrow_exception(wk.error);
  auto vt=verify_work(wk);
  reorder.push(wk.seq,std::move(vt));
  reorder.drain_ready([&](U,VerifiedTile&& ready){if(!solved)commit_tile(std::move(ready));});
 };
 auto wait_one=[&]()->std::unique_ptr<Work>{
  auto wait=std::chrono::steady_clock::now();
  auto done=completed.pop();
  queue_wait_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-wait).count();
  --active_gpu;
  return done;
 };
 auto entry_identity=std::make_shared<const FactorBaseIdentity>();[[maybe_unused]] const bool reuse_entries=depth>1&&(!qmin||qtiles>1);
 auto job=[&](U qq,U root,U rowidx,const std::vector<Root>& extra){if(tiles&&index>=tiles){stop=true;return;}U k=index++;if(k<j.next||shards.done(k))return;if(rowidx>U(INT64_MAX-1-h)/h)throw std::runtime_error("lattice row index exceeds int64");
 auto wk=std::make_unique<Work>();wk->k=k;wk->seq=commit_seq++;wk->q=qq;wk->root=root;wk->t=lattice(qq,root,w,h,I(rowidx*h+1),f.skew_exp);wk->l=layout(f,wk->t,o);wk->extra[1]=extra;
 if(host_entries){if(cached_q!=qq){cached_entries.clear();cached_q=qq;}auto it=cached_entries.find(root);if(it==cached_entries.end())it=cached_entries.emplace(root,std::make_shared<const EntrySet>(EntrySet{entries(fb[0],wk->t),entries(fb[1],wk->t,extra)})).first;wk->es=it->second;}
 if(cpu){auto s=std::chrono::steady_clock::now();wk->b=cpu_wide(wk->t,*wk->es,o,wk->l);wk->backend=std::chrono::duration<double>(std::chrono::steady_clock::now()-s).count();drain_completed(*wk);return;}
#ifndef CPU_ONLY
 // At most `depth` GPU jobs in flight: once full, accept whichever tile finishes
 // GPU work first (no head-of-line blocking), immediately launch this tile to keep
 // the GPU busy, then verify the completed tile and drain ready commits in order.
 std::unique_ptr<Work> done;if(active_gpu>=depth){done=wait_one();}
 const V stripes=recommended_stripe_count(wk->t,fb[0].size()+fb[1].size()+wk->extra[1].size(),std::max(spec_limbs(wk->l.spec,0),spec_limbs(wk->l.spec,1)),gpu_budget_bytes,depth);
 if(stripes>1)++proactive_splits;
 Work* p=wk.get();wk.release();const bool keep_rejected=o.audit||exact_audit;
 ++active_gpu;
 dispatch_pool->submit([p,stripes,&fb,o,entry_identity,reuse_entries,keep_rejected,&completed,&merge_wide_batch]{
  std::unique_ptr<Work> owned(p);
  try{
   auto s=std::chrono::steady_clock::now();
   if(stripes<=1){
    owned->b=gpu_wide_batch(owned->t,{&fb[0],&fb[1]},owned->extra,o,owned->l.spec,owned->l.co,owned->l.sg,owned->l.bound,entry_identity,reuse_entries,keep_rejected);
   }else{
    auto parts=split_tile_stripes(owned->t,stripes);
    V pos_offset=0;
    WideBatch merged;
    for(const auto& part:parts){
     auto sub=gpu_wide_batch(part,{&fb[0],&fb[1]},owned->extra,o,owned->l.spec,owned->l.co,owned->l.sg,owned->l.bound,entry_identity,reuse_entries,keep_rejected);
     merge_wide_batch(merged,sub,pos_offset);
     pos_offset+=V(U(part.w)*part.h);
    }
    owned->b=std::move(merged);
   }
   owned->backend=std::chrono::duration<double>(std::chrono::steady_clock::now()-s).count();
  }catch(...){owned->error=std::current_exception();}
  completed.push(std::move(owned));
 });
 if(done)drain_completed(*done);
#endif
 };
 const std::vector<Root> none;
 if(qmin){for(U p=qmin;p<=qmax&&!stop;p++)if(prime(p)){auto r=roots(f,p);std::vector<Root> extra;if(p>B&&p<=UINT32_MAX){lifts(extra,f,1,V(p),powerlimit);by_modulus(extra);}for(U rowidx=0;rowidx<qtiles&&!stop;rowidx++)for(U root:r){if(stop)break;if(deriv(f,root,p))job(p,root,rowidx,p>B?extra:none);}}}
 else{if(q&&!prime(q))throw std::runtime_error("q must be prime");auto r=q?roots(f,q):F{0};if(q)r.erase(std::remove_if(r.begin(),r.end(),[&](U x){return !deriv(f,x,q);}),r.end());if(r.empty())throw std::runtime_error("q has no unramified root");std::vector<Root> extra;if(q>B&&q<=UINT32_MAX){lifts(extra,f,1,V(q),powerlimit);by_modulus(extra);}for(U rowidx=0;!stop;rowidx++){for(U root:r){if(stop)break;job(q,root,rowidx,q>B?extra:none);}if(rowidx==UINT64_MAX)throw std::runtime_error("row index exhausted");}}
 std::exception_ptr pending_error;
 while(active_gpu>0){auto wk=wait_one();if(!solved&&!pending_error){try{drain_completed(*wk);}catch(...){pending_error=std::current_exception();}}}
 if(pending_error)std::rethrow_exception(pending_error);
 // Drain all async shard writes and propagate any background I/O errors before reporting completion.
 {auto flush_start=std::chrono::steady_clock::now();shards.flush();commit_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-flush_start).count();}
 if(exact_audit)std::cerr<<log_stamp()<<"exact_audit total exact="<<audit_exact<<" backend="<<audit_gpu<<" both="<<audit_both<<" missed_by_sieve="<<audit_sieve_miss<<" missed_by_cofactor="<<audit_cofactor_miss<<" recall="<<(audit_exact?double(audit_both)/double(audit_exact):1.0)<<"\n";
 emit_progress();
 std::cerr<<log_stamp()<<"time backend_seconds="<<gpu_seconds<<" host_seconds="<<host_seconds<<" wall_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" progress_log_seconds="<<progress_seconds<<" progress_lines="<<progress_lines<<" verify_seconds="<<verify_seconds<<" commit_seconds="<<commit_seconds<<" queue_wait_seconds="<<queue_wait_seconds<<" host_other_seconds="<<std::max(0.0,host_seconds-verify_seconds-commit_seconds)<<" async_writer_seconds="<<shards.writer_seconds()<<" async_writer_queue_peak="<<shards.queue_peak()<<" out_of_order_completions="<<reorder.out_of_order_count()<<" reorder_queue_peak="<<reorder.peak_pending()<<" proactive_splits="<<proactive_splits<<"\n";
 {auto& pcs=prime_cache_stats();auto& dcs=dedup_cache_stats();U ph=pcs.hits.load(),pm=pcs.misses.load(),dh=dcs.hits.load(),dm=dcs.misses.load();
  std::cerr<<log_stamp()<<"verify_cache prime_hits="<<ph<<" prime_misses="<<pm<<" prime_hit_rate="<<(ph+pm?double(ph)/double(ph+pm):0.0)<<" dedup_hits="<<dh<<" dedup_misses="<<dm<<" dedup_hit_rate="<<(dh+dm?double(dh)/double(dh+dm):0.0)<<"\n";}
#ifndef CPU_ONLY
 if(!cpu){auto m=gpu_memory_stats();std::cerr<<log_stamp()<<"gpu_memory requested_peak="<<m.requested_peak<<" reserved_peak="<<m.reserved_peak<<" live_bucket_peak="<<m.bucket_peak<<" allocs="<<m.allocs<<" cache_hits="<<m.cache_hits<<" trims="<<m.trims<<" h2d_bytes="<<m.h2d_bytes<<" d2h_bytes="<<m.d2h_bytes<<"\n";}
#endif
 if(sieve_only){std::cerr<<log_stamp()<<"sieve-only: new relations="<<exported<<" duplicates_skipped="<<duplicates.load()<<" dedup="<<(dedup?"geometric":"exact")<<" factorization=not_attempted\n";return 0;}if(!solved)solved=solve();std::cerr<<log_stamp()<<"seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";if(solved)return 0;std::cerr<<log_stamp()<<"no nontrivial factor within search budget\n";return 1;
 }catch(const std::exception& e){std::cerr<<log_stamp()<<"error: "<<e.what()<<'\n';return 2;}}
