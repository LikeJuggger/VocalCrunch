#include "../../Source/CharacterChain.h"
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <chrono>
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); fseek(f,0,SEEK_END); long n=ftell(f)/8; fseek(f,0,SEEK_SET);
 std::vector<float> d(n*2); if(fread(d.data(),4,n*2,f)){} fclose(f);
 std::vector<float> L(n),R(n),DL(n),DR(n); for(long i=0;i<n;++i){L[i]=DL[i]=d[2*i];R[i]=DR[i]=d[2*i+1];}
 vc2::CharacterChain ch; ch.prepare(44100); ch.setAmount(atof(v[3]));
 auto t0=std::chrono::steady_clock::now();
 for(long i=0;i<n;i+=256){int m=std::min<long>(256,n-i); ch.process(&DL[i],&DR[i],&L[i],&R[i],m);}
 double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t0).count()/n;
 FILE*o=fopen(v[2],"wb"); for(long i=0;i<n;++i){fwrite(&L[i],4,1,o);fwrite(&R[i],4,1,o);} fclose(o);
 fprintf(stderr,"%.0f ns/sample\n",ns);}
