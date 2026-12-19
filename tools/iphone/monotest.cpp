#include "../../Source/IPhoneCharacter.h"
#include <cstdio>
#include <cmath>
int main(){ for(double sr: {44100.0,48000.0,96000.0}){ iphone::IPhoneCharacter p; p.prepare(sr,1000); p.setAmount(0.7f);
  std::vector<float> L(1000); double acc=0; bool ok=true; unsigned r=1;
  for(int b=0;b<(int)(sr*4/1000);++b){ int n=1+ (r=r*1664525u+1013904223u)%1000; for(int i=0;i<n;++i) L[i]=0.3f*std::sin(0.05*(b*1000+i))*(1+0.5*std::sin(i*0.001));
    p.process(L.data(),nullptr,n); for(int i=0;i<n;++i){ ok&=std::isfinite(L[i]); acc+=L[i]*L[i]; } }
  printf("sr=%.0f mono random-blocks latency=%d finite=%d energy=%.1f\n",sr,p.latency(),ok,acc); } }
