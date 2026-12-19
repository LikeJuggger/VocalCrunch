// CharacterChain.h — main-knob "character" stage (v0.2)
// Gentle leveling + light opto-style compression (max ~3-4 dB GR) + harmonic exciters
// (harmonics-only, no linear EQ boost / no phase-cancelling parallel paths) + air + de-esser.
// No latency. amount 0 => output == input.
#pragma once
#include <cmath>
#include <algorithm>

namespace vc2 {

static inline float dbToLin (float db) { return std::exp (db * 0.11512925f); }
static inline float linToDb (float l)  { return 8.6858896f * std::log (std::max (l, 1e-9f)); }
static inline float coefT (float tau, float rate) { return std::exp (-1.0f / std::max (1e-6f, tau * rate)); }

struct BQ {
    float b0=1,b1=0,b2=0,a1=0,a2=0, z1[2]{}, z2[2]{};
    void reset(){ z1[0]=z1[1]=z2[0]=z2[1]=0; }
    void set(double B0,double B1,double B2,double A0,double A1,double A2){ b0=float(B0/A0);b1=float(B1/A0);b2=float(B2/A0);a1=float(A1/A0);a2=float(A2/A0); }
    void hp(double sr,double f,double q=0.707){ f=std::min(f,sr*0.45); double w=2*M_PI*f/sr,c=std::cos(w),a=std::sin(w)/(2*q); set((1+c)/2,-(1+c),(1+c)/2,1+a,-2*c,1-a); }
    void lp(double sr,double f,double q=0.707){ f=std::min(f,sr*0.45); double w=2*M_PI*f/sr,c=std::cos(w),a=std::sin(w)/(2*q); set((1-c)/2,1-c,(1-c)/2,1+a,-2*c,1-a); }
    void bp(double sr,double f,double q){ f=std::min(f,sr*0.45); double w=2*M_PI*f/sr,c=std::cos(w),a=std::sin(w)/(2*q); set(a,0,-a,1+a,-2*c,1-a); }
    void hs(double sr,double f,double g,double S=0.8){ f=std::min(f,sr*0.42); double A=std::pow(10.0,g/40),w=2*M_PI*f/sr,c=std::cos(w),s=std::sin(w);
        double a=s/2*std::sqrt((A+1/A)*(1/S-1)+2),sa=2*std::sqrt(A)*a;
        set(A*((A+1)+(A-1)*c+sa),-2*A*((A-1)+(A+1)*c),A*((A+1)+(A-1)*c-sa),(A+1)-(A-1)*c+sa,2*((A-1)-(A+1)*c),(A+1)-(A-1)*c-sa); }
    inline float p(float x,int ch){ float y=b0*x+z1[ch]; z1[ch]=b1*x-a1*y+z2[ch]; z2[ch]=b2*x-a2*y; return y; }
};

class CharacterChain {
public:
    void prepare (double sampleRate) {
        sr=(float)sampleRate;
        hpf.hp(sr,80,0.6); hpf.reset(); detLP.lp(sr,3500,0.7); detLP.reset();
        exBand.bp(sr,3000,0.7); exBand.reset();          // presence harmonics source
        exHP.hp(sr,2500,0.7); exHP.reset();              // keep only upper products
        crispSrc.bp(sr,4500,0.9); crispSrc.reset();      // "aural exciter": 3-6k -> harmonics above 7k
        crispHP.hp(sr,7000,0.7); crispHP.reset();
        warmBand.bp(sr,400,0.8); warmBand.reset();       // low-mid body (even harmonics)
        warmHP.hp(sr,700,0.7); warmHP.reset();
        air.hs(sr,12000,0); air.reset(); lastAir=-99;
        essHP.hp(sr,5500,0.7); essHP.reset();
        // level stuff
        detCoef=coefT(0.015f,sr); tgtFast=coefT(0.4f,sr); tgtSlow=coefT(5.0f,sr); riderSm=coefT(0.06f,sr);
        compAtk=coefT(0.015f,sr); compRel=coefT(0.15f,sr);
        essAtk=coefT(0.001f,sr); essRel=coefT(0.06f,sr); essRelDb=coefT(0.04f,sr); essGainDb=0; essShelfDb=0; essShelf.hs(sr,6500,0); essShelf.reset();
        agC=coefT(6.0f,sr); agS=coefT(1.5f,sr);
        warmSamples=0; pow_=0; target=0; haveTarget=false; riderG=1; compEnv=0; eH=eF=0; agIn=agOut=0; agG=1;
        knobSm=knob; kC=coefT(0.03f,sr);
        meterRider=meterComp=0; paramCounter=0; singRun=0; lastAir=-99; updateParams();
    }
    void setAmount(float k){ knob=std::clamp(k,0.f,1.f); }
    float meterRider=0, meterComp=0;
private:
    void updateParams(){
        const float k=knobSm;
        aHP=std::min(1.f,k*4); aRide=0.55f*std::pow(k,0.8f); const float aComp=std::pow(k,1.1f);
        aEx=0.85f*std::pow(k,1.1f); aCrisp=1.2f*std::pow(k,1.1f); aWarm=0.25f*k; aEss=std::pow(k,0.8f);
        const float airDb=4.0f*std::pow(k,1.2f);
        if (std::abs(airDb-lastAir)>0.02f){ air.hs(sr,12000,airDb); lastAir=airDb; }
        const float ratio=1.0f+1.6f*aComp; slope=1.0f/ratio-1.0f;
        exDrive=dbToLin(4+8*k); crDrive=dbToLin(4+10*k); wDrive=dbToLin(2+5*k);
    }
    float aHP=0,aRide=0,aEx=0,aCrisp=0,aWarm=0,aEss=0,slope=0,exDrive=1,crDrive=1,wDrive=1; int paramCounter=0, singRun=0; float essGainDb=0, essShelfDb=0, essRelDb=0.99f;
public:

    // det: pre-latency signal for lookahead detection (may equal x). x: audio to process (in place)
    void process (const float* detL, const float* detR, float* L, float* R, int n) {
        float rSum=0,cSum=0;
        for (int i=0;i<n;++i){
            knobSm = kC*knobSm + (1-kC)*knob;
            if (((paramCounter++) & 31) == 0) updateParams();
            const float k=knobSm;
            float dl=detL[i], dr=detR?detR[i]:detL[i];
            float l=L[i], r=R?R[i]:L[i];
            if (!std::isfinite(l)) l=0; if (!std::isfinite(r)) r=0;
            // 1. HPF (blended in so k=0 is a true null)
            float hl=hpf.p(l,0), hr=hpf.p(r,1);
            l += aHP*(hl-l); r += aHP*(hr-r);
            // 2. rider (lookahead: detector on det signal)
            const float tDb = haveTarget ? linToDb(std::sqrt(target)) : -20.0f;
            const float lvlNorm = dbToLin(-tDb-12.0f); // normalise program to ~-12 dBFS for shapers
            const float ldl=detLP.p(dl,0), ldr=detLP.p(dr,1); // rider ignores sibilance
            float p=0.5f*(ldl*ldl+ldr*ldr);
            pow_ = detCoef*pow_ + (1-detCoef)*p;
            float lv=linToDb(std::sqrt(pow_+1e-12f));
            float wantDb=0;
            if (!haveTarget){ if (lv>-45){ if(++warmSamples>(int)(0.3f*sr)){ target=pow_; haveTarget=true; } } }
            else {
                bool singing = lv>-45 && lv>tDb-14;
                if (singing){
                    float c = warmSamples<(int)(2.5f*sr)? tgtFast : tgtSlow; ++warmSamples;
                    target = c*target+(1-c)*pow_;
                    singRun = std::min(singRun+1, 1<<30);
                    wantDb = std::clamp((tDb-lv)*aRide, -5.f, 4.f);
                    if (singRun < (int)(0.08f*sr)) wantDb = std::min(wantDb, 0.f); // no boost at phrase onsets
                } else { wantDb = 0.0f; singRun = 0; } // relax to unity in gaps
            }
            riderG = riderSm*riderG + (1-riderSm)*dbToLin(wantDb);
            l*=riderG; r*=riderG; rSum+=linToDb(riderG);
            // 3. light opto-ish compressor (RMS-ish detector, slow)
            float pk=std::max(std::abs(l),std::abs(r));
            float over = linToDb(pk) - (tDb+3.0f);
            float gr = over>3 ? slope*over : (over>-3 ? slope*(over+3)*(over+3)/12.0f : 0.0f);
            float c = gr<compEnv? compAtk:compRel; compEnv = c*compEnv+(1-c)*gr;
            float cg=dbToLin(compEnv); l*=cg; r*=cg; cSum+=compEnv;
            // 4. exciters: harmonics only (shape(x)-x), so no linear boost / phase issues
            // bounded harmonic generator: full-wave (even, 2nd-dominant) + cubic (odd); HPF removes DC/fundamental region
            auto hg=[](float v,float d){ float t=std::tanh(v*d); return 0.6f*std::abs(t) + 0.4f*t*t*t; };
            float b0=exBand.p(l,0)*lvlNorm, b1=exBand.p(r,1)*lvlNorm;
            float e0=exHP.p(hg(b0,exDrive),0)/lvlNorm, e1=exHP.p(hg(b1,exDrive),1)/lvlNorm;
            float s0=crispSrc.p(l,0)*lvlNorm, s1=crispSrc.p(r,1)*lvlNorm;
            float c0=crispHP.p(hg(s0,crDrive),0)/lvlNorm, c1=crispHP.p(hg(s1,crDrive),1)/lvlNorm;
            float w0=warmBand.p(l,0)*lvlNorm, w1=warmBand.p(r,1)*lvlNorm;
            float v0=warmHP.p(hg(w0,wDrive),0)/lvlNorm, v1=warmHP.p(hg(w1,wDrive),1)/lvlNorm;
            const float sibDuck = std::clamp(1.0f - 3.0f*(eH/(eF+1e-9f) - 0.5f), 0.0f, 1.0f);
            l += sibDuck*(aEx*e0*1.0f + aCrisp*c0*0.8f) + aWarm*v0*0.5f;
            r += sibDuck*(aEx*e1*1.0f + aCrisp*c1*0.8f) + aWarm*v1*0.5f;
            // 5. air
            l=air.p(l,0); r=air.p(r,1);
            // 6. de-esser: detector = HP band vs full; reduction applied by a dynamic high-shelf (no phase leak)
            float h0=essHP.p(l,0), h1=essHP.p(r,1);
            float ed=std::max(std::abs(h0),std::abs(h1)), fd=std::max(std::abs(l),std::abs(r));
            eH = (ed>eH?essAtk:essRel)*eH + (1-(ed>eH?essAtk:essRel))*ed;
            eF = (fd>eF?essAtk:essRel)*eF + (1-(fd>eF?essAtk:essRel))*fd;
            float rt=eH/(eF+1e-9f), th=0.3f;
            float gDb = rt>th? 1.2f*linToDb(th/rt) : 0.0f; gDb = std::max(-14.0f, gDb*aEss);
            essGainDb = gDb < essGainDb ? gDb : essRelDb*essGainDb + (1-essRelDb)*gDb;
            if ((paramCounter & 15) == 0 && std::abs(essGainDb-essShelfDb)>0.1f){ essShelf.hs(sr,6500,essGainDb,0.9); essShelfDb=essGainDb; }
            l=essShelf.p(l,0); r=essShelf.p(r,1);
            // 7. slow gated auto-gain vs det (input) loudness; relaxes in gaps
            float pin=0.5f*(dl*dl+dr*dr), pout=0.5f*(l*l+r*r);
            if (haveTarget && lv>tDb-14){ agIn=agC*agIn+(1-agC)*pin; agOut=agC*agOut+(1-agC)*pout; }
            float want = (agOut>1e-10f)? std::clamp(std::sqrt(agIn/agOut),0.5f,2.0f):1.0f;
            want = 1.0f + std::min(1.0f,k*3)*(want-1.0f);
            agG = agS*agG+(1-agS)*want;
            l*=agG; r*=agG;
            L[i]=l; if(R) R[i]=r;
        }
        meterRider=rSum/n; meterComp=cSum/n;
        // denormal / NaN guard
        if (!std::isfinite(compEnv)||!std::isfinite(agG)||!std::isfinite(riderG)) prepare(sr);
    }
private:
    float sr=44100, knob=0, knobSm=0, kC=0.99f;
    BQ essShelf, detLP, hpf, exBand, exHP, crispSrc, crispHP, warmBand, warmHP, air, essHP; float lastAir=-99;
    float detCoef=0,tgtFast=0,tgtSlow=0,riderSm=0,compAtk=0,compRel=0,essAtk=0,essRel=0,agC=0,agS=0;
    int warmSamples=0; float pow_=0,target=0; bool haveTarget=false; float riderG=1, compEnv=0, eH=0,eF=0, agIn=0,agOut=0,agG=1;
};
} // namespace vc2
