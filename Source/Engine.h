// Engine.h — VocalCrunch v0.2 signal flow
// in -> TimbreStabilizer (latency N1) -> CharacterChain (lookahead detector = undelayed input)
//    -> IPhoneCharacter (latency N2, own knob) -> A/B crossfade vs dry (delayed N1+N2) -> safety limiter
#pragma once
#include "TimbreStabilizer.h"
#include "CharacterChain.h"
#include "IPhoneCharacter.h"
#include <vector>
#if defined(__SSE__) || defined(_M_X64)
 #include <xmmintrin.h>
 #include <pmmintrin.h>
#endif

class VocalCrunchEngine {
public:
    void prepare (double sampleRate, int maxBlock) {
        sr = (float) sampleRate; maxB = std::max (1, maxBlock);
        stab.prepare (sampleRate, maxB);
        chr.prepare (sampleRate);
        iph.prepare (sampleRate, maxB);
        lat = stab.latency() + iph.latency();
        for (int c = 0; c < 2; ++c) { dry[c].assign (lat + 1, 0.0f); det[c].assign (maxB, 0.0f); }
        dPos = 0; abMix = bypass ? 0.0f : 1.0f; abStep = 1.0f / (0.015f * sr);
        limEnv = 1.0f; limRel = std::exp (-1.0f / (0.08f * sr));
    }
    int latency() const { return lat; }
    void setMain (float k)   { mainK = k; }
    void setIPhone (float k) { iphK = k; }
    void setBypass (bool b)  { bypass = b; }

    float meterIn = 0, meterOut = 0, meterStab = 0, meterRider = 0, meterComp = 0;

    void process (float* L, float* R, int n) {
       #if defined(__SSE__) || defined(_M_X64)
        const unsigned int oldCsr = _mm_getcsr();
        _mm_setcsr (oldCsr | 0x8040); // FTZ + DAZ
       #endif
        int off = 0;
        while (off < n) {
            const int m = std::min (maxB, n - off);
            block (L + off, R ? R + off : nullptr, m);
            off += m;
        }
       #if defined(__SSE__) || defined(_M_X64)
        _mm_setcsr (oldCsr);
       #endif
    }
private:
    void block (float* L, float* R, int n) {
        float pin = 0, pout = 0;
        for (int i = 0; i < n; ++i) {
            float l = std::isfinite (L[i]) ? std::clamp (L[i], -8.0f, 8.0f) : 0.0f;
            float r = R ? (std::isfinite (R[i]) ? std::clamp (R[i], -8.0f, 8.0f) : 0.0f) : l;
            L[i] = l; if (R) R[i] = r;
            det[0][i] = l; det[1][i] = r;
            pin = std::max (pin, std::max (std::abs (l), std::abs (r)));
        }
        stab.setAmount (std::pow (mainK, 0.8f));
        chr.setAmount (mainK);
        iph.setAmount (iphK);
        stab.process (L, R, n);
        chr.process (det[0].data(), R ? det[1].data() : nullptr, L, R, n);
        iph.process (L, R, n);
        const float target = bypass ? 0.0f : 1.0f;
        for (int i = 0; i < n; ++i) {
            // latency-matched dry (input sample stored in det)
            float dl = dry[0][dPos], dr = dry[1][dPos];
            dry[0][dPos] = det[0][i]; dry[1][dPos] = det[1][i];
            dPos = (dPos + 1) % lat;
            if (abMix < target) abMix = std::min (target, abMix + abStep);
            else if (abMix > target) abMix = std::max (target, abMix - abStep);
            float l = dl + abMix * (L[i] - dl);
            float r = dr + abMix * ((R ? R[i] : L[i]) - dr);
            float pk = std::max (std::abs (l), std::abs (r)), ceil = 0.944f;
            float want = pk > ceil ? ceil / pk : 1.0f;
            limEnv = want < limEnv ? want : limRel * limEnv + (1 - limRel) * want;
            l *= limEnv; r *= limEnv;
            if (!std::isfinite (l) || !std::isfinite (r)) { l = r = 0; }
            L[i] = l; if (R) R[i] = r;
            pout = std::max (pout, std::max (std::abs (l), std::abs (r)));
        }
        if (!std::isfinite (limEnv)) limEnv = 1.0f;
        meterIn = std::max (pin, meterIn * 0.85f);
        meterOut = std::max (pout, meterOut * 0.85f);
        meterStab = stab.meterCorrectionDb();
        meterRider = chr.meterRider; meterComp = chr.meterComp;
    }
    float sr = 44100, mainK = 0.5f, iphK = 0.0f; bool bypass = false; int maxB = 512, lat = 1;
    vcts::TimbreStabilizer stab; vc2::CharacterChain chr; iphone::IPhoneCharacter iph;
    std::vector<float> dry[2], det[2]; int dPos = 0;
    float abMix = 1, abStep = 0.001f, limEnv = 1, limRel = 0.999f;
};
