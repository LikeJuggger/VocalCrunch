#include "../../Source/Engine.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include <cstring>
#include <xmmintrin.h>
std::vector<float> loadRaw(const char*p,long&n){FILE*f=fopen(p,"rb");fseek(f,0,SEEK_END);n=ftell(f)/8;fseek(f,0,SEEK_SET);std::vector<float>d(n*2);fread(d.data(),4,n*2,f);fclose(f);return d;}
void save(const char*p,const std::vector<float>&L,const std::vector<float>&R,long off){FILE*o=fopen(p,"wb");for(size_t i=off;i<L.size();++i){fwrite(&L[i],4,1,o);fwrite(&R[i],4,1,o);}fclose(o);}
// resample naive (linear) for sr tests
int main(int argc,char**argv){ if(getenv("FTZ")) _mm_setcsr(_mm_getcsr()|0x8040);
 const char*mode=argv[1];
 long n; auto d=loadRaw("/tmp/in.raw",n);
 if(!strcmp(mode,"sweep")){ // ramp knobs, block 512; arg2: which (main/iph/both), arg3 out
   VocalCrunchEngine e; e.prepare(44100,512); int lat=e.latency(); long tot=n+lat;
   std::vector<float>L(tot,0),R(tot,0); for(long i=0;i<n;++i){L[i]=d[2*i];R[i]=d[2*i+1];}
   int which=atoi(argv[2]); int bs=atoi(argv[4]);
   for(long i=0;i<tot;i+=bs){int m=std::min<long>(bs,tot-i); double t=(double)i/tot; float k=(float)(0.5-0.5*std::cos(t*2*M_PI*6)); // 6 cycles 0..1
     if(which&1) e.setMain(k); else e.setMain(0.5f); if(which&2) e.setIPhone(k); else e.setIPhone(0);
     if(which&4) e.setBypass(((i/bs)/40)%2);
     e.process(&L[i],&R[i],m);} save(argv[3],L,R,lat); return 0;}
 if(!strcmp(mode,"blocks")){ // compare block sizes vs 512 reference, also maxBlock smaller than host
   float mk=atof(argv[2]), ik=atof(argv[3]);
   auto run=[&](int prepMax,int bs,bool vary,bool mono){VocalCrunchEngine e; e.prepare(44100,prepMax); e.setMain(mk); e.setIPhone(ik); int lat=e.latency(); long tot=n+lat;
     std::vector<float>L(tot,0),R(tot,0); for(long i=0;i<n;++i){L[i]=d[2*i];R[i]=mono?d[2*i]:d[2*i+1];}
     std::mt19937 rg(1); long i=0; while(i<tot){int m=vary? 1+rg()%bs : bs; m=std::min<long>(m,tot-i); e.process(&L[i],mono?nullptr:&R[i],m); i+=m;}
     L.erase(L.begin(),L.begin()+lat); return L;};
   auto ref=run(512,512,false,false);
   int cfg[][3]={{512,1,0},{512,7,0},{512,333,0},{4096,4096,0},{64,4096,0},{64,1000,0},{512,4096,1},{512,513,0}};
   for(auto&c:cfg){auto o=run(c[0],c[1],c[2],false); double mx=0,rms=0; for(long i=0;i<n;++i){double df=o[i]-ref[i];mx=std::max(mx,std::abs(df));rms+=df*df;} printf("prep%d bs%d vary%d: maxdiff %.2e rmsdiff %.1f dB\n",c[0],c[1],c[2],mx,10*log10(rms/n+1e-30));}
   // mono: compare L of mono run with stereo run fed L=R
   {auto o=run(512,512,false,true); VocalCrunchEngine e; (void)e; printf("mono ok, peak %.3f\n",*std::max_element(o.begin(),o.end()));}
   return 0;}
 if(!strcmp(mode,"stress")){
   VocalCrunchEngine e; e.prepare(44100,512); e.setMain(1); e.setIPhone(1); int lat=e.latency();
   std::vector<float>L(512),R(512); std::mt19937 rg(2); std::uniform_real_distribution<float>u(-1,1);
   auto blk=[&](int kind){ for(int i=0;i<512;++i){float v=0; if(kind==1)v=u(rg); if(kind==2)v=u(rg)*8; L[i]=v;R[i]=kind==3?NAN:v;} if(kind==4){L[100]=INFINITY;R[200]=-INFINITY;} e.process(L.data(),R.data(),512);
     float pk=0;bool fin=true; int den=0; for(int i=0;i<512;++i){fin&=std::isfinite(L[i])&&std::isfinite(R[i]); pk=std::max(pk,std::abs(L[i])); if(L[i]!=0&&std::abs(L[i])<1.2e-38f)den++;} return std::make_tuple(pk,fin,den);};
   // full scale noise 5 s
   float mpk=0; bool af=true; for(int b=0;b<430;++b){auto[p,f,dn]=blk(1);mpk=std::max(mpk,p);af&=f;} printf("FS noise: peak %.3f finite %d\n",mpk,af);
   mpk=0; for(int b=0;b<430;++b){auto[p,f,dn]=blk(2);mpk=std::max(mpk,p);af&=f;} printf("+18dB noise: peak %.3f finite %d\n",mpk,af);
   for(int b=0;b<5;++b){auto[p,f,dn]=blk(3);af&=f;} for(int b=0;b<5;++b){auto[p,f,dn]=blk(4);af&=f;} printf("NaN/inf inj: finite %d\n",af);
   // after NaN: does it recover with noise
   mpk=0; for(int b=0;b<200;++b){auto[p,f,dn]=blk(1);mpk=std::max(mpk,p);} printf("post-NaN noise peak %.3f\n",mpk);
   // long silence: 60 s, count denormals & time
   auto t0=std::chrono::steady_clock::now(); int den=0; for(int b=0;b<5200;++b){auto[p,f,dn]=blk(0);den+=dn;} double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/(5200*512.0);
   printf("60s silence (no FTZ): denormal outputs %d, %.0f ns/sample\n",den,ns);
   return 0;}
 if(!strcmp(mode,"sr")){ // render at given sr from resampled input file /tmp/in_SR.raw
   int sr=atoi(argv[2]); long m; auto x=loadRaw(argv[3],m); VocalCrunchEngine e; e.prepare(sr,512); e.setMain(atof(argv[5])); e.setIPhone(atof(argv[6])); int lat=e.latency(); long tot=m+lat;
   std::vector<float>L(tot,0),R(tot,0); for(long i=0;i<m;++i){L[i]=x[2*i];R[i]=x[2*i+1];}
   auto t0=std::chrono::steady_clock::now();
   for(long i=0;i<tot;i+=512) e.process(&L[i],&R[i],std::min<long>(512,tot-i));
   double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/tot;
   fprintf(stderr,"sr %d lat %d (%.1f ms) %.0f ns/sample\n",sr,lat,1000.0*lat/sr,ns); save(argv[4],L,R,lat); return 0;}
 if(!strcmp(mode,"meters")){ VocalCrunchEngine e; e.prepare(44100,512); e.setMain(atof(argv[2])); e.setIPhone(atof(argv[3])); int lat=e.latency(); long tot=n+lat;
   std::vector<float>L(tot,0),R(tot,0); for(long i=0;i<n;++i){L[i]=d[2*i];R[i]=d[2*i+1];}
   double sR=0,sC=0,mnR=0,mxR=0,mnC=0,sS=0,mxS=0; int k=0; for(long i=0;i<tot;i+=512){e.process(&L[i],&R[i],std::min<long>(512,tot-i)); if(e.meterIn>0.03){sR+=e.meterRider;sC+=e.meterComp;sS+=e.meterStab;mxS=std::max<double>(mxS,e.meterStab);mnR=std::min<double>(mnR,e.meterRider);mxR=std::max<double>(mxR,e.meterRider);mnC=std::min<double>(mnC,e.meterComp);++k;}}
   printf("main %.2f iph %.2f: rider avg %.2f [%.1f..%.1f] dB, comp avg %.2f min %.1f dB, stab avg %.1f max %.1f\n",atof(argv[2]),atof(argv[3]),sR/k,mnR,mxR,sC/k,mnC,sS/k,mxS); return 0;}
}
