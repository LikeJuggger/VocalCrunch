// render: float32 interleaved stereo raw -> raw, latency-compensated.
// usage: render in.raw out.raw knob [block] [mode]   mode: 0 normal, 1 inject inf/NaN at 5 s, 2 knob sweep 0->1
#include "../../Source/IPhoneCharacter.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <limits>
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage\n");return 1;}
    FILE*f=fopen(argv[1],"rb"); if(!f) return 1; fseek(f,0,SEEK_END); long n=ftell(f)/8; fseek(f,0,SEEK_SET);
    std::vector<float> d(n*2); if(fread(d.data(),4,n*2,f)!=(size_t)n*2) return 1; fclose(f);
    float knob=(float)atof(argv[3]); int bs=argc>4?atoi(argv[4]):512; int mode=argc>5?atoi(argv[5]):0; int dbg=argc>6?atoi(argv[6]):0;
    static iphone::IPhoneCharacter p; p.prepare(44100.0,bs); p.setAmount(knob); p.debugMask=dbg;
    int lat=p.latency(); long tot=n+lat;
    std::vector<float> L(tot,0),R(tot,0);
    for(long i=0;i<n;++i){L[i]=d[2*i];R[i]=d[2*i+1];}
    if(mode==1){ long s=5*44100; L[s]=std::numeric_limits<float>::infinity(); R[s+3]=std::numeric_limits<float>::quiet_NaN(); L[s+10]=-std::numeric_limits<float>::infinity(); }
    double grSum=0; long grN=0; double grS=0, grMax=0; long grSN=0;
    auto t0=std::chrono::high_resolution_clock::now();
    for(long i=0;i<tot;i+=bs){ int m=(int)std::min<long>(bs,tot-i);
        if(mode==2) p.setAmount((float)i/tot);
        double e=0; long j0=i-lat; for(int j=0;j<m;++j){ long q=j0+j; if(q>=0&&q<n) e+=d[2*q]*d[2*q]; } e/=m;
        p.process(&L[i],&R[i],m); grSum+=p.meterCompGrDb(); ++grN;
        if(e>1e-3*1e-0 && i>3*44100){ grS+=p.meterCompGrDb(); ++grSN; grMax=std::max(grMax,(double)p.meterCompGrDb()); } }
    auto t1=std::chrono::high_resolution_clock::now();
    double ns=std::chrono::duration<double,std::nano>(t1-t0).count()/tot;
    long nonfinite=0; for(long i=0;i<tot;++i) if(!std::isfinite(L[i])||!std::isfinite(R[i])) ++nonfinite;
    FILE*o=fopen(argv[2],"wb");
    for(long i=lat;i<tot;++i){ fwrite(&L[i],4,1,o); fwrite(&R[i],4,1,o);} fclose(o);
    fprintf(stderr,"sungGR avg=%.2f max=%.2f | ",grSN?grS/grSN:0.0,grMax); fprintf(stderr,"latency=%d ns/sample(stereo)=%.1f avgCompGR=%.2f dB autoLevel=%.2f dB nonfinite=%ld\n",lat,ns,grSum/grN,p.meterAutoLevelDb(),nonfinite);
}
