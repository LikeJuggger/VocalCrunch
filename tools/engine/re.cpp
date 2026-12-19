#include "../../Source/Engine.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
// re in.raw out.raw main iphone [bypass]
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); fseek(f,0,SEEK_END); long n=ftell(f)/8; fseek(f,0,SEEK_SET);
 std::vector<float> d(n*2); if(fread(d.data(),4,n*2,f)){} fclose(f);
 VocalCrunchEngine e; e.prepare(44100,512); e.setMain(atof(v[3])); e.setIPhone(atof(v[4])); if(c>5) e.setBypass(atoi(v[5]));
 int lat=e.latency(); long tot=n+lat; std::vector<float> L(tot,0),R(tot,0);
 for(long i=0;i<n;++i){L[i]=d[2*i];R[i]=d[2*i+1];}
 auto t0=std::chrono::steady_clock::now();
 for(long i=0;i<tot;i+=512){int m=std::min<long>(512,tot-i); e.process(&L[i],&R[i],m);}
 double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/tot;
 FILE*o=fopen(v[2],"wb"); for(long i=lat;i<tot;++i){fwrite(&L[i],4,1,o);fwrite(&R[i],4,1,o);} fclose(o);
 fprintf(stderr,"lat=%d %.0f ns/sample\n",lat,ns);}
