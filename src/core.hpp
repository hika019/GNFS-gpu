#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <stdexcept>
#include <cmath>
#include <climits>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
namespace gnfs {
using U=uint64_t; using I=int64_t; using V=uint32_t;
constexpr int MAXF=64;
struct Poly { I c[4]; I m; }; // monic cubic, f(m)=N
struct Tile { I a0,a1,b0,b1,lo,j0; V w,h; };
struct Entry { V p,mod,r,weight,step,slope,divisor,rowcoef; }; // affine pullback; step=m/gcd(A,m)
struct Row { V first,step,count; };
struct Candidate { V pos; I a,b; };
struct Side { U n,rem; U factors[MAXF]; V size,small,status; }; // 0 pending, 1 done, 2 reject, 3 unresolved, 4 overflow
struct Result { Candidate c; Side s[2]; };
struct Options { V small=32, batch=128, slack=0, lp=1000, k=2, rho=1000, curves=4, ecm_b1=100; bool all=false, audit=false; };
HD inline U gcd(U a,U b){while(b){U t=a%b;a=b;b=t;}return a;}
HD inline U mag(I a){return a<0?U(-(a+1))+1:U(a);}
HD inline U mod(I a,U n){I r=a%I(n);return r<0?U(r+I(n)):U(r);}
HD inline U add(U a,U b,U n){return a>=n-b?a-(n-b):a+b;}
HD inline U sub(U a,U b,U n){return a>=b?a-b:n-(b-a);}
HD inline U mul(U a,U b,U n){if(n<=UINT32_MAX)return a*b%n; U r=0;while(b){if(b&1)r=add(r,a,n);b>>=1;if(b)a=add(a,a,n);}return r;}
HD inline U powmod(U a,U e,U n){U r=1%n;a%=n;while(e){if(e&1)r=mul(r,a,n);e>>=1;if(e)a=mul(a,a,n);}return r;}
HD inline bool prime(U n){if(n<2)return false; const U small[]={2,3,5,7,11,13,17,19,23,29,31,37};for(U p:small){if(n==p)return true;if(n%p==0)return false;} U d=n-1;int s=0;while(!(d&1)){d>>=1;++s;}const U bs[]={2,325,9375,28178,450775,9780504,1795265022};for(U b:bs){if(b%n==0)continue;U x=powmod(b,d,n);if(x==1||x==n-1)continue;bool ok=false;for(int j=1;j<s;j++){x=mul(x,x,n);if(x==n-1){ok=true;break;}}if(!ok)return false;}return true;}
HD inline U inv(U a,U n,U &g){U r=n,t=a%n,x=0,y=1;while(t){U q=r/t,z=r%t;r=t;t=z;U v=sub(x,mul(q%n,y,n),n);x=y;y=v;}g=r;return x;}
HD inline Candidate point(Tile t,V pos){I i=t.lo+pos%t.w,j=t.j0+pos/t.w;return {pos,t.a0*i+t.a1*j,t.b0*i+t.b1*j};}
HD inline Row row(Entry e,Tile t,V y){U j=mod(t.j0+y,e.mod);U bj=U(e.rowcoef)*j%e.mod;if(bj%e.divisor)return {0,1,0};U p=e.step;U r=p==1?0:sub(mul(e.slope,bj/e.divisor,p),mod(t.lo,p),p);return {V(r),V(p),r>=t.w?0:V(1+(t.w-1-r)/p)};}
HD inline bool hit(Entry e,Tile t,V pos){Row r=row(e,t,pos/t.w);V x=pos%t.w;return r.count&&x>=r.first&&(x-r.first)%r.step==0;}
HD inline bool times(I a,I b,I &r){U x=mag(a),y=mag(b);if(y&&x>U(INT64_MAX)/y)return false;r=a*b;return true;}
HD inline bool plus(I a,I b,I &r){if((b>0&&a>INT64_MAX-b)||(b<0&&a<INT64_MIN-b))return false;r=a+b;return true;}
HD inline bool norm(Poly f,Candidate c,int side,I &n){I a=c.a,b=c.b,v,tmp,bp=1;if(!side){return times(f.m,b,tmp)&&plus(a,-tmp,n);}v=f.c[3];for(int k=2;k>=0;--k){if(!times(bp,b,bp)||!times(v,a,v)||!times(f.c[k],bp,tmp)||!plus(v,tmp,v))return false;}n=v;return true;}
HD inline V weight(U p){return V(64.0*log(double(p))+0.5);}
HD inline bool keep(Poly f,Tile t,V pos,V s0,V s1,Options o){Candidate c=point(t,pos);if(c.b<=0||gcd(mag(c.a),mag(c.b))!=1)return false;I a,b;if(!norm(f,c,0,a)||!norm(f,c,1,b))return true; if(!a||!b)return false;if(o.all)return true;double margin=64.0*o.k*log(double(o.lp))+o.slack+64;return double(s0)+margin>=64.0*log(double(mag(a)))&&double(s1)+margin>=64.0*log(double(mag(b)));}
HD inline void init(Side &s,Poly f,Candidate c,int side){s.n=s.rem=0;s.size=s.small=0;s.status=0;I n;if(!norm(f,c,side,n)){s.status=4;return;}s.n=s.rem=mag(n);if(!s.n)s.status=2;}
HD inline void strip(Side &s,U p){if(s.status||p<2)return;while(s.rem%p==0){if(s.size==MAXF){s.status=3;return;}s.factors[s.size++]=p;s.rem/=p;}s.small=s.size;}
HD inline bool append(Side &s,U p,Options o){if(p>o.lp||s.size-s.small>=o.k){s.status=2;return false;}if(s.size==MAXF){s.status=3;return false;}s.factors[s.size++]=p;return true;}
HD inline void classify(Side &s,Options o){if(s.status)return;if(s.rem==1){s.status=1;return;}U bound=1;for(V i=0;i<o.k;i++){if(bound>UINT64_MAX/o.lp){bound=UINT64_MAX;break;}bound*=o.lp;}if(s.rem>bound){s.status=2;return;}if(prime(s.rem)){if(append(s,s.rem,o))s.status=1;}}
HD inline U rho(U n,U seed,V budget){if(!(n&1))return 2;U c=seed%(n-1)+1,x=2%n,y=x;for(V i=0;i<budget;i++){x=add(mul(x,x,n),c,n);y=add(mul(y,y,n),c,n);y=add(mul(y,y,n),c,n);U g=gcd(x>y?x-y:y-x,n);if(g>1)return g<n?g:0;}return 0;}
struct XZ{U x,z;};
HD inline XZ dbl(XZ p,U a24,U n){U u=add(p.x,p.z,n),v=sub(p.x,p.z,n);u=mul(u,u,n);v=mul(v,v,n);U d=sub(u,v,n);return {mul(u,v,n),mul(d,add(v,mul(a24,d,n),n),n)};}
HD inline XZ diffadd(XZ p,XZ q,XZ d,U n){U a=mul(add(p.x,p.z,n),sub(q.x,q.z,n),n),b=mul(sub(p.x,p.z,n),add(q.x,q.z,n),n);U s=add(a,b,n),t=sub(a,b,n);return {mul(d.z,mul(s,s,n),n),mul(d.x,mul(t,t,n),n)};}
HD inline XZ ladder(XZ p,U k,U a24,U n){if(k==1)return p;XZ a=p,b=dbl(p,a24,n);int bit=63;while(bit>0&&!(k&(U(1)<<bit)))--bit;for(--bit;bit>=0;--bit){XZ c=diffadd(a,b,p,n);if(k&(U(1)<<bit)){a=c;b=dbl(b,a24,n);}else{b=c;a=dbl(a,a24,n);}}return a;}
HD inline U ecm(U n,U sigma,V B){if(!(n&1))return 2;U s=sigma%n,u=sub(mul(s,s,n),5%n,n),v=mul(4%n,s,n);XZ p{mul(mul(u,u,n),u,n),mul(mul(v,v,n),v,n)};U t=sub(v,u,n),num=mul(mul(mul(t,t,n),t,n),add(mul(3%n,u,n),v,n),n),den=mul(16%n,mul(p.x,v,n),n),g;U di=inv(den,n,g);if(g>1)return g<n?g:0;U a24=mul(num,di,n);for(U q=2;q<=B;q++)if(prime(q)){U power=q;while(power<=B/q)power*=q;p=ladder(p,power,a24,n);g=gcd(p.z,n);if(g>1)return g<n?g:0;}return 0;}
HD inline void split_stage(Side &s,Options o,bool use_ecm,U seed){if(s.status)return;U stack[MAXF],out[MAXF];int top=1,count=0;stack[0]=s.rem;while(top){U n=stack[--top];if(n==1)continue;if(prime(n)){if(n>o.lp||s.size-s.small+count>=o.k){s.status=2;return;}out[count++]=n;continue;}U d=0;for(V j=0;j<(use_ecm?o.curves:4)&&!d;j++)d=use_ecm?ecm(n,6+seed%100000+17*j,o.ecm_b1):rho(n,seed+2*j,o.rho);if(d<=1||d>=n||n%d){if(use_ecm)s.status=3;return;}if(top+2>MAXF){s.status=3;return;}stack[top++]=d;stack[top++]=n/d;}for(int i=0;i<count;i++)if(!append(s,out[i],o))return;s.status=1;}
struct Batch {std::vector<Result> results; U candidates=0,points=0,unresolved=0,overflow=0;};
std::vector<Entry> entries(Poly f,Tile t,int side,V B,V power);
Batch cpu_batch(Poly f,Tile t,const std::array<std::vector<Entry>,2>& es,Options o);
#ifndef CPU_ONLY
Batch gpu_batch(Poly f,Tile t,const std::array<std::vector<Entry>,2>& es,Options o);
#endif
}
