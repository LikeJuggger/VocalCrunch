// pathtest: run one SpectralPath alone. usage: pathtest in.raw out.raw N alpha betaDb envDb ltDb smooth jitter hfzero
#include "../../Source/IPhoneCharacter.h"
#include <cstdio>
#include <cstdlib>
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); fseek(f,0,SEEK_END); long n=ftell(f)/8; fseek(f,0,SEEK_SET);
 std::vector<float> d(n*2); if(fread(d.data(),4,n*2,f)){} fclose(f);
 int N=atoi(v[3]); iphone::detail::SpectralPath p; p.prepare(44100,N); iphone::detail::DenoiseParams q;
 q.alpha=atof(v[4]); q.betaPow=iphone::detail::dbToLin(atof(v[5])); q.envRelPow=iphone::detail::dbToPow(atof(v[6])); q.ltRelPow=iphone::detail::dbToPow(atof(v[7]));
 q.smooth=atof(v[8]); q.jitterAmt=atof(v[9]); q.hfZero=atof(v[10]);
 std::vector<float> o((n+N)*2,0.f);
 for(long i=0;i<n+N;++i){ float a=i<n?d[2*i]:0, b=i<n?d[2*i+1]:0, x,y; p.tick(a,b,x,y,q); o[2*i]=x;o[2*i+1]=y;}
 FILE*g=fopen(v[2],"wb"); fwrite(o.data()+2*N,4,n*2,g); fclose(g); }
