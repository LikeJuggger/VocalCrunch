// IPhoneCharacter.h — "iPhone voice" character module (header-only, C++17, no JUCE).
//
// Engineered reconstruction of the processed-phone-voice sound (voice-processing denoiser
// artefacts + leveler + voice EQ + AAC-ish top end). NOT a telephone band-pass: full low end kept.
//
// Chain (wet):  HPF 70->110 Hz
//            -> synthetic denoiser: two STFT paths (1024 "polished" / 256 "lofi", sqrt-Hann WOLA,
//               75% overlap) crossfaded by knob; min-statistics floor + artificial floors so it
//               also bites on clean studio vocals; lofi path adds per-bin jitter, no smoothing,
//               HF bin zeroing (codec smear) -> musical noise / metallic watery tails
//            -> gated AGC leveler -> soft-knee compressor (2.5:1 -> 6:1)
//            -> voice EQ (300 Hz cut, 3 kHz presence, 8 kHz shelf) -> harmonic-only saturation
//            -> lowpass 18k -> 13k -> slow gated auto-level (loudness = input) -> limiter -1 dBFS
// Knob 0 => output == input delayed by latency() (exact null).
//
// API: prepare(sr, maxBlock); setAmount(0..1); process(L, R|nullptr, n); latency().
// Real-time safe: all memory allocated in prepare().
#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
  #include <xmmintrin.h>
  #define IPH_HAS_SSE 1
#endif

namespace iphone {

namespace detail {

constexpr double kPi = 3.14159265358979323846;

inline float dbToLin (float db)  { return std::pow (10.0f, db * 0.05f); }
inline float dbToPow (float db)  { return std::pow (10.0f, db * 0.1f); }
inline float clamp01 (float x)   { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
inline float smooth01 (float x)  { x = clamp01 (x); return x * x * (3.f - 2.f * x); }
inline float coefT (double tauSec, double rate) { return (float) std::exp (-1.0 / std::max (1e-9, tauSec * rate)); }

// accurate-enough log2 / exp2 (<0.001 dB error)
inline float log2Acc (float x) {                       // better accuracy (~2e-5)
    union { float f; uint32_t i; } u { x };
    int e = (int) ((u.i >> 23) & 255) - 127;
    u.i = (u.i & 0x007FFFFF) | 0x3F800000;
    float m = u.f;                                       // [1,2)
    float t = (m - 1.f) / (m + 1.f), t2 = t * t;         // log2(m) = 2/ln2 * atanh(t)
    float p = t * (2.8853900817779268f + t2 * (0.9617966939259756f + t2 * (0.5770780163555854f + t2 * 0.4121985831111324f)));
    return (float) e + p;
}
inline float exp2Acc (float x) {
    x = std::max (-126.f, std::min (126.f, x));
    float fi = std::floor (x), f = x - fi;
    // 2^f, f in [0,1)
    float p = 1.f + f * (0.6931471806f + f * (0.2402265070f + f * (0.0555041087f + f * (0.0096181291f + f * 0.0013333558f))));
    union { uint32_t i; float f; } u { (uint32_t) ((int) fi + 127) << 23 };
    return u.f * p;
}
constexpr float kDbPerLog2Pow = 3.0102999566f;   // 10*log10(2): power(log2) -> dB
inline float powToDb (float p) { return kDbPerLog2Pow * log2Acc (p + 1e-24f); }
inline float dbToLinF (float db) { return exp2Acc (db * 0.16609640474f); }   // db/20*log2(10)

inline float softClip (float x) {                       // tanh-like, odd, |x|<=3 → [-1,1]
    x = std::max (-3.f, std::min (3.f, x));
    float x2 = x * x;
    return x * (27.f + x2) / (27.f + 9.f * x2);
}

// ---------- biquad, stereo state, TDF-II ----------
struct Biquad {
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    float z1[2] {}, z2[2] {};
    void reset() { z1[0] = z1[1] = z2[0] = z2[1] = 0; }
    void set (double B0, double B1, double B2, double A0, double A1, double A2) {
        b0 = (float) (B0 / A0); b1 = (float) (B1 / A0); b2 = (float) (B2 / A0);
        a1 = (float) (A1 / A0); a2 = (float) (A2 / A0);
    }
    void highpass (double sr, double f, double q) {
        double w = 2 * kPi * f / sr, c = std::cos (w), a = std::sin (w) / (2 * q);
        set ((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + a, -2 * c, 1 - a);
    }
    void lowpass (double sr, double f, double q) {
        f = std::min (f, sr * 0.49);
        double w = 2 * kPi * f / sr, c = std::cos (w), a = std::sin (w) / (2 * q);
        set ((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + a, -2 * c, 1 - a);
    }
    void peak (double sr, double f, double q, double db) {
        double A = std::pow (10.0, db / 40), w = 2 * kPi * f / sr, c = std::cos (w), a = std::sin (w) / (2 * q);
        set (1 + a * A, -2 * c, 1 - a * A, 1 + a / A, -2 * c, 1 - a / A);
    }
    void highShelf (double sr, double f, double db, double S = 0.9) {
        double A = std::pow (10.0, db / 40), w = 2 * kPi * f / sr, c = std::cos (w), s = std::sin (w);
        double a = s / 2 * std::sqrt ((A + 1 / A) * (1 / S - 1) + 2), sa = 2 * std::sqrt (A) * a;
        set (A * ((A + 1) + (A - 1) * c + sa), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sa),
             (A + 1) - (A - 1) * c + sa, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sa);
    }
    inline float tick (float x, int ch) {
        float y = b0 * x + z1[ch];
        z1[ch] = b1 * x - a1 * y + z2[ch];
        z2[ch] = b2 * x - a2 * y;
        return y;
    }
};

// ---------- radix-2 complex FFT on split re/im arrays (first two stages fused, per-stage twiddles) ----------
class FFT {
public:
    void init (int n) {
        N = n; logN = 0; while ((1 << logN) < n) ++logN;
        rev.resize (n);
        for (int i = 0; i < n; ++i) { int r = 0; for (int b = 0; b < logN; ++b) if (i & (1 << b)) r |= 1 << (logN - 1 - b); rev[i] = r; }
        twR.assign (n, 0.f); twI.assign (n, 0.f); twIinv.assign (n, 0.f);   // stage len L stored at offset L/2 .. L-1
        for (int len = 8; len <= n; len <<= 1)
            for (int j = 0; j < len / 2; ++j) {
                twR[len / 2 + j] = (float) std::cos (2 * kPi * j / len);
                twI[len / 2 + j] = (float) -std::sin (2 * kPi * j / len);
                twIinv[len / 2 + j] = -twI[len / 2 + j];
            }
    }
    // forward (e^{-i}) or unnormalised inverse
    void run (float* re, float* im, bool inverse) const {
        for (int i = 0; i < N; ++i) { int r = rev[i]; if (i < r) { std::swap (re[i], re[r]); std::swap (im[i], im[r]); } }
        // fused stages len=2 and len=4 (radix-4 butterfly, no multiplies)
        const float s = inverse ? -1.f : 1.f;
        for (int i = 0; i < N; i += 4) {
            const float a0r = re[i] + re[i + 1], a0i = im[i] + im[i + 1];
            const float a1r = re[i] - re[i + 1], a1i = im[i] - im[i + 1];
            const float b0r = re[i + 2] + re[i + 3], b0i = im[i + 2] + im[i + 3];
            const float b1r = re[i + 2] - re[i + 3], b1i = im[i + 2] - im[i + 3];
            // twiddle for j=1 at len 4: -i (forward) / +i (inverse): (x+iy)*(-i*s) = s*y - i*s*x
            const float t1r = s * b1i, t1i = -s * b1r;
            re[i] = a0r + b0r;     im[i] = a0i + b0i;
            re[i + 2] = a0r - b0r; im[i + 2] = a0i - b0i;
            re[i + 1] = a1r + t1r; im[i + 1] = a1i + t1i;
            re[i + 3] = a1r - t1r; im[i + 3] = a1i - t1i;
        }
        for (int len = 8; len <= N; len <<= 1) {
            const int half = len >> 1;
            const float* __restrict wr = twR.data() + half;
            const float* __restrict wi = (inverse ? twIinv.data() : twI.data()) + half;
            for (int i = 0; i < N; i += len) {
                float* __restrict ar = re + i; float* __restrict ai = im + i;
                float* __restrict br = ar + half; float* __restrict bi = ai + half;
                for (int j = 0; j < half; ++j) {
                    const float c = wr[j], d = wi[j];
                    const float tr = br[j] * c - bi[j] * d, ti = br[j] * d + bi[j] * c;
                    br[j] = ar[j] - tr; bi[j] = ai[j] - ti; ar[j] += tr; ai[j] += ti;
                }
            }
        }
    }
    int N = 0, logN = 0;
private:
    std::vector<float> twR, twI, twIinv; std::vector<int> rev;
};

// ---------- STFT spectral "denoiser" path (stereo-linked gains) ----------
struct DenoiseParams {
    float alpha = 1.f;        // over-subtraction
    float betaPow = 0.0158f;  // gain floor (linear amplitude)
    float envRelPow = 0.04f;  // artificial floor: local spectral envelope - X dB (power ratio)
    float ltRelPow = 1e-4f;   // artificial floor: long-term spectrum - Y dB (power ratio)
    float smooth = 1.f;       // 1 = time+freq smoothing of gains, 0 = raw
    float jitterAmt = 0.f;    // 0..1 scales +-jitter dB table
    float hfZero = 0.f;       // 0..1 probability-ish strength of zeroing quiet bins above 8 kHz
    float peakRel = 3.f;      // a local peak this far above the envelope (power) counts as a partial
    float peakGain = 1.f;     // minimum gain on protected partial bins
};

class SpectralPath {
public:
    void prepare (double sr, int n) {
        fs = sr; N = n; hop = n / 4; bins = n / 2 + 1;
        fft.init (N);
        win.assign (N, 0.f);
        for (int i = 0; i < N; ++i) win[i] = (float) std::sqrt (0.5 - 0.5 * std::cos (2 * kPi * i / N)); // periodic sqrt-Hann
        double s = 0; for (int i = 0; i < N; ++i) s += win[i] * win[i];
        winPowSum = (float) s;
        inL.assign (N, 0.f); inR.assign (N, 0.f); outL.assign (N, 0.f); outR.assign (N, 0.f);
        re.assign (N, 0.f); im.assign (N, 0.f);
        P.assign (bins, 0.f); S.assign (bins, 0.f); minCur.assign (bins, 1e30f); minAll.assign (bins, 1e30f);
        LT.assign (bins, 0.f); gPrev.assign (bins, 1.f); g.assign (bins, 1.f); g2.assign (bins, 1.f);
        prefix.assign (bins + 1, 0.0);
        const double frameRate = sr / hop;
        subLen = std::max (1, (int) std::lround (0.18 * frameRate));          // 8 x 0.18 s ≈ 1.4 s window
        subMins.assign ((size_t) kU * bins, 1e30f);
        aS   = coefT (0.012, frameRate);
        aLT  = coefT (2.5, frameRate);
        aLTtot = coefT (3.0, frameRate);
        gAtt = coefT (0.005, frameRate);
        gRel = coefT (0.080, frameRate);
        envW = std::max (1, (int) std::lround (170.0 / (sr / N)));          // ±170 Hz box
        lowProtBin0 = (int) (110.0 / (sr / N)); lowProtBin1 = std::max (lowProtBin0 + 1, (int) (300.0 / (sr / N)));
        hfBin = std::min (bins, (int) (8000.0 / (sr / N)));
        // jitter table: +-1 dB uniform, amplitude factors (scaled by jitterAmt at use time in log domain)
        for (int i = 0; i < kJ; ++i) { rng = rng * 1664525u + 1013904223u; jitDb[i] = ((rng >> 8) * (1.f / 16777216.f)) * 2.f - 1.f; }
        reset();
    }
    void reset() {
        std::fill (inL.begin(), inL.end(), 0.f); std::fill (inR.begin(), inR.end(), 0.f);
        std::fill (outL.begin(), outL.end(), 0.f); std::fill (outR.begin(), outR.end(), 0.f);
        std::fill (S.begin(), S.end(), 0.f); std::fill (minCur.begin(), minCur.end(), 1e30f);
        std::fill (minAll.begin(), minAll.end(), 1e30f); std::fill (subMins.begin(), subMins.end(), 1e30f);
        std::fill (LT.begin(), LT.end(), 0.f); std::fill (gPrev.begin(), gPrev.end(), 1.f);
        cnt = 0; subCnt = 0; subIdx = 0; ltTot = 0.f; activeFrames = 0;
    }
    // push one stereo sample, returns processed sample delayed by N
    inline void tick (float xl, float xr, float& yl, float& yr, const DenoiseParams& p) {
        const int pos = N - hop + cnt;
        inL[pos] = xl; inR[pos] = xr;
        yl = outL[cnt]; yr = outR[cnt];
        if (++cnt == hop) { frame (p); cnt = 0; }
    }
    int latency() const { return N; }

private:
    static constexpr int kU = 8, kJ = 4096;

    void frame (const DenoiseParams& p) {
        // window + pack L (re) / R (im)
        double e = 0;
        for (int i = 0; i < N; ++i) {
            const float w = win[i];
            re[i] = inL[i] * w; im[i] = inR[i] * w;
            e += (double) re[i] * re[i] + (double) im[i] * im[i];
        }
        const float msq = (float) (0.5 * e / winPowSum);                       // frame mean square
        fft.run (re.data(), im.data(), false);

        // per-bin stereo power, P[k] = 0.5(|Z_k|^2 + |Z_{N-k}|^2) / 2  (scale irrelevant)
        float tot = 0.f;
        for (int k = 0; k < bins; ++k) {
            const int m = (N - k) & (N - 1);
            const float pk = 0.25f * (re[k] * re[k] + im[k] * im[k] + re[m] * re[m] + im[m] * im[m]) + 1e-20f;
            P[k] = pk; tot += pk;
        }
        // activity (relative to long-term frame level, absolute -60 dBFS gate)
        const bool active = msq > 1e-6f && msq > ltTot * 0.01f;
        if (active) {
            ++activeFrames;
            const float a = activeFrames < 60 ? 0.85f : aLTtot;
            ltTot = a * ltTot + (1.f - a) * msq;
        }
        // minimum statistics + time-smoothed power S; local envelope = box mean of S over ±170 Hz
        // (time-smoothed reference => noise-like bins fluctuate across the gate => musical noise)
        // noise tracker runs ONLY on frames >20 dB below the running loud level (frozen while voice is active)
        const bool quiet = msq <= ltTot * 0.01f || msq < 1e-7f;
        const bool endSub = quiet && (++subCnt >= subLen);
        prefix[0] = 0.0;
        for (int k = 0; k < bins; ++k) {
            const float s = aS * S[k] + (1.f - aS) * P[k];
            S[k] = s; prefix[k + 1] = prefix[k] + s;
            if (quiet && s < minCur[k]) minCur[k] = s;
            if (active) {
                const float a = activeFrames < 60 ? 0.8f : aLT;
                LT[k] = a * LT[k] + (1.f - a) * P[k];
            }
        }
        if (endSub) {
            float* slot = &subMins[(size_t) subIdx * bins];
            std::memcpy (slot, minCur.data(), sizeof (float) * bins);
            subIdx = (subIdx + 1) % kU; subCnt = 0;
            for (int k = 0; k < bins; ++k) {
                float mn = subMins[k];
                for (int u = 1; u < kU; ++u) mn = std::min (mn, subMins[(size_t) u * bins + k]);
                minAll[k] = mn; minCur[k] = S[k];
            }
        }

        // gains
        const float jScale = p.jitterAmt * 3.0f;                                // up to ±3 dB
        const float jitLog2 = jScale * 0.16609640474f;                         // dB -> log2 amplitude
        for (int k = 0; k < bins; ++k) {
            const int lo = std::max (0, k - envW), hi = std::min (bins, k + envW + 1);
            const float env = (float) ((prefix[hi] - prefix[lo]) / (double) (hi - lo));
            float envW8 = 1.f;
            if (k < lowProtBin1) envW8 = k <= lowProtBin0 ? 0.f : (float) (k - lowProtBin0) / (float) (lowProtBin1 - lowProtBin0);
            const float mn = std::min (minAll[k], minCur[k]);
            const float nMin = mn > 1e29f ? 0.f : 2.0f * mn;                     // unknown floor -> 0
            float nEst = std::max (nMin, env * p.envRelPow * envW8);
            nEst = std::max (nEst, LT[k] * p.ltRelPow);
            const float r = nEst / P[k];
            float gk = 1.f - p.alpha * r;                                    // power-domain law: sharp knee, bins near the envelope stay ~intact
            if (k >= hfBin && p.hfZero > 0.f && r * (1.f + 3.f * p.hfZero) > 0.25f) gk = 0.f;   // codec-ish HF bin dropout
            g[k] = gk < p.betaPow ? p.betaPow : gk;
        }
        // partial protection: bins in the main lobe of a local spectral peak that stands above the
        // local envelope are never cut (artefacts stay between partials / in tails / HF noise)
        for (int k = 1; k < bins - 1; ++k) {
            const int lo = std::max (0, k - 2), hi = std::min (bins - 1, k + 2);
            float mx = P[lo]; int mi = lo;
            for (int j = lo + 1; j <= hi; ++j) if (P[j] > mx) { mx = P[j]; mi = j; }
            const int elo = std::max (0, mi - envW), ehi = std::min (bins, mi + envW + 1);
            const float envPk = (float) ((prefix[ehi] - prefix[elo]) / (double) (ehi - elo));
            if (mx > p.peakRel * envPk && mx > LT[mi] * p.ltRelPow * 30.f && P[k] > 0.2f * mx)
                g[k] = std::max (g[k], p.peakGain);
        }
        if (p.smooth > 0.f) {
            // 3-bin smoothing then attack/release in time
            g2[0] = g[0]; g2[bins - 1] = g[bins - 1];
            for (int k = 1; k < bins - 1; ++k) g2[k] = 0.25f * g[k - 1] + 0.5f * g[k] + 0.25f * g[k + 1];
            const float sm = p.smooth;
            for (int k = 0; k < bins; ++k) {
                const float tgt = g[k] + sm * (g2[k] - g[k]);
                const float a = (tgt > gPrev[k] ? gAtt : gRel);
                const float aa = 1.f - sm * (1.f - a);
                const float v = aa * gPrev[k] + (1.f - aa) * tgt;
                gPrev[k] = v; g[k] = v;
            }
        } else {
            for (int k = 0; k < bins; ++k) gPrev[k] = g[k];
        }
        if (jScale > 0.f) {
            for (int k = 1; k < bins; ++k) {
                rng = rng * 1664525u + 1013904223u;
                const float jf = exp2Acc (jitDb[(rng >> 20) & (kJ - 1)] * jitLog2);
                g[k] = std::min (1.f, g[k] * jf);
            }
        }
        // apply (real symmetric gains keep L/R separable)
        const float norm = 1.f / (float) N * 0.5f;                               // FFT 1/N, Hann^2 @75% OLA sums to 2
        for (int k = 0; k < bins; ++k) {
            const float gk = g[k] * norm;
            re[k] *= gk; im[k] *= gk;
            const int m = (N - k) & (N - 1);
            if (m != k && k != 0) { re[m] *= gk; im[m] *= gk; }
        }
        fft.run (re.data(), im.data(), true);

        // shift output accumulators, overlap-add
        std::memmove (outL.data(), outL.data() + hop, sizeof (float) * (N - hop));
        std::memmove (outR.data(), outR.data() + hop, sizeof (float) * (N - hop));
        std::fill (outL.begin() + (N - hop), outL.end(), 0.f);
        std::fill (outR.begin() + (N - hop), outR.end(), 0.f);
        for (int i = 0; i < N; ++i) { const float w = win[i]; outL[i] += re[i] * w; outR[i] += im[i] * w; }
        std::memmove (inL.data(), inL.data() + hop, sizeof (float) * (N - hop));
        std::memmove (inR.data(), inR.data() + hop, sizeof (float) * (N - hop));
    }

    double fs = 44100; int N = 1024, hop = 256, bins = 513, cnt = 0;
    FFT fft;
    std::vector<float> win, inL, inR, outL, outR, re, im, P, S, minCur, minAll, subMins, LT, gPrev, g, g2;
    std::vector<double> prefix;
    float winPowSum = 1, aS = 0.5f, aLT = 0.99f, aLTtot = 0.99f, gAtt = 0.3f, gRel = 0.9f, ltTot = 0.f;
    int subLen = 30, subCnt = 0, subIdx = 0, envW = 4, lowProtBin0 = 7, lowProtBin1 = 15, hfBin = 186;
    long activeFrames = 0;
    uint32_t rng = 0x1234567u;
    float jitDb[kJ] {};
};

// gated long-term mean-square tracker with fast initial convergence
struct GatedPow {
    float v = 0.f, a = 0.9999f, aFast = 0.999f, aUp = 0.999f; long n = 0, nFast = 1; bool fastUp = false;
    void setup (double tauSec, double fastTau, double rate, double fastDur) {
        a = coefT (tauSec, rate); aFast = coefT (fastTau, rate); aUp = coefT (0.01, rate); nFast = (long) (fastDur * rate);
    }
    void reset() { v = 0.f; n = 0; }
    inline void push (float x) {                       // running mean at start, then exponential
        float c = n < nFast ? aFast : a;
        const float cm = 1.f - 1.f / (float) (n + 1);
        if (cm < c) c = cm;
        if (fastUp && x > 4.f * v && c > aUp) c = aUp;  // material >6 dB louder than the estimate: re-learn fast
        ++n; v = c * v + (1.f - c) * x;
    }
};

} // namespace detail

// =====================================================================================
class IPhoneCharacter {
public:
    void prepare (double sampleRate, int maxBlock) {
        using namespace detail;
        sr = sampleRate > 1000 ? sampleRate : 44100.0; (void) maxBlock;
        const int f = sr >= 176000 ? 4 : (sr >= 88000 ? 2 : 1);
        bigN = 1024 * f; smallN = 256 * f;
        big.prepare (sr, bigN); small.prepare (sr, smallN);
        lat = bigN;
        dryL.assign (lat + 1, 0.f); dryR.assign (lat + 1, 0.f);
        alignN = bigN - smallN;
        alnL.assign (std::max (1, alignN), 0.f); alnR.assign (std::max (1, alignN), 0.f);

        kSmoothA = coefT (0.03, sr);
        // detectors
        agcAtt = coefT (0.010, sr);
        const double cr = sr / kSub;
        gainSmA = coefT (0.040, cr);
        compDetA = coefT (0.005, sr); compPkRel = coefT (0.020, sr);
        compAtt = coefT (0.003, cr); compRel = coefT (0.050, cr); mkA = coefT (1.5, cr); mkUpA = coefT (0.08, cr);
        limRel = coefT (0.060, sr);
        inEnvA = coefT (0.050, sr); deA = coefT (0.004, sr); deRel = coefT (0.060, sr); dryAtt = coefT (0.003, sr);
        agcLT.setup (3.0, 0.3, sr, 1.5); dryLT.setup (3.0, 0.3, sr, 1.5); warmLen = (long) (0.4 * sr);
        agcLT.fastUp = compLT.fastUp = satLT.fastUp = dryLT.fastUp = true;
        compLT.setup (3.0, 0.3, sr, 1.5);
        satLT.setup (2.0, 0.3, sr, 1.5);
        alIn.setup (6.0, 0.6, sr, 2.0); alOut.setup (6.0, 0.6, sr, 2.0);
        alGainA = coefT (0.25, cr); alGainFastA = coefT (0.03, cr);
        // K-weighting approximation for the auto-level meters
        kwIn[0].highShelf (sr, 1500.0, 4.0, 1.0); kwIn[1].highpass (sr, 38.0, 0.5); kwOut[0] = kwIn[0]; kwOut[1] = kwIn[1];
        kCur = kTarget; updateParams (true);
        reset();
    }

    void reset() {
        std::fill (dryL.begin(), dryL.end(), 0.f); std::fill (dryR.begin(), dryR.end(), 0.f);
        dryPos = 0;
        resetWet();
    }

    void resetWet() {
        big.reset(); small.reset();
        std::fill (alnL.begin(), alnL.end(), 0.f); std::fill (alnR.begin(), alnR.end(), 0.f);
        alnPos = 0; dryEnv = 0.f;
        for (auto* b : { &hpf, &eq300, &eq3k, &eq8k, &lp1, &lp2, &deHp, &deSh }) b->reset();
        deSh.highShelf (sr, 5000.0, 0.0, 0.9); deShDb = 0.f;
        deH = deF = deG = 0.f;
        for (auto& b : kwIn) b.reset();
        for (auto& b : kwOut) b.reset();
        agcEnv = 0.f; dryLT.reset(); warmN = 0; warm = 0.f; agcGainDb = 0.f; agcGainLin = 1.f; agcLT.reset(); compLT.reset(); satLT.reset();
        compDet = 0.f; compPk = 0.f; compGrDb = 0.f; compMk = 0.f; limGain = 1.f; inEnv = 0.f;
        alIn.reset(); alOut.reset(); alGain = 1.f; alTarget = 1.f; alStep = 0.f;
        agcG = 1.f; agcStep = 0.f; compG = 1.f; compStep = 0.f; subCnt = 0; satK1 = 1.f; satK2 = 1.f;
    }

    void setAmount (float k) { if (std::isfinite (k)) kTarget = detail::clamp01 (k); }
    int latency() const { return lat; }

    void process (float* L, float* R, int n) {
        using namespace detail;
        if (L == nullptr || n <= 0) return;
#ifdef IPH_HAS_SSE
        const unsigned csr = _mm_getcsr(); _mm_setcsr (csr | 0x8040);          // FTZ | DAZ
#endif
        const bool stereo = (R != nullptr);
        int i = 0;
        while (i < n) {
            const int blk = std::min (kCtl, n - i);
            // knob smoothing at control rate (per sample-equivalent coefficient)
            for (int j = 0; j < blk; ++j) kCur = kSmoothA * kCur + (1.f - kSmoothA) * kTarget;
            if (std::fabs (kCur - kTarget) < 1e-5f) kCur = kTarget;
            updateParams (false);
            for (int j = 0; j < blk; ++j) {
                const int s = i + j;
                float xl = L[s], xr = stereo ? R[s] : xl;
                if (! std::isfinite (xl)) xl = 0.f;
                if (! std::isfinite (xr)) xr = 0.f;
                // dry delay
                const float dl = dryL[dryPos], dr = dryR[dryPos];
                dryL[dryPos] = xl; dryR[dryPos] = xr;
                if (++dryPos > lat - 1) dryPos = 0;     // ring of length lat

                float yl = dl, yr = dr;
                if (keepWarm) {
                    if (! wetRunning) { resetWet(); wetRunning = true; }
                    float wl, wr;
                    processWet (std::max (-8.f, std::min (8.f, xl)), std::max (-8.f, std::min (8.f, xr)), dl, dr, wl, wr);
                    yl = dl + wetMix * (wl - dl); yr = dr + wetMix * (wr - dr);
                }
                else wetRunning = false;
                L[s] = yl; if (stereo) R[s] = yr;
            }
            i += blk;
        }
        // NaN / inf watchdog
        bool bad = ! std::isfinite (agcEnv + compDet + compGrDb + limGain + alGain + alIn.v + alOut.v + agcLT.v);
        if (! bad) for (int s = 0; s < n; s += 7) if (! std::isfinite (L[s]) || (stereo && ! std::isfinite (R[s]))) { bad = true; break; }
        if (bad) {
            reset();
            std::memset (L, 0, sizeof (float) * n); if (stereo) std::memset (R, 0, sizeof (float) * n);
        }
#ifdef IPH_HAS_SSE
        _mm_setcsr (csr);
#endif
    }

    // meters (read-only, for UI / tests)
    int debugMask = 0;   // test only: bit0 = bypass denoiser (delay only)
    float meterCompGrDb() const { return compGrDb; }
    float meterAgcDb() const { return agcGainDb; }
    float meterAutoLevelDb() const { return 20.f * std::log10 (std::max (alGain, 1e-6f)); }

private:
    static constexpr int kCtl = 32, kSub = 16;

    void updateParams (bool force) {
        using namespace detail;
        if (! force && kCur == kApplied) return;
        kApplied = kCur;
        const float k = kCur;
        wetMix = smooth01 (k / 0.08f);
        keepWarm = k > 0.f;
        const float e = smooth01 (k / 0.3f);                    // "amount" ramp for EQ/sat
        const float depth = std::min (1.f, k / 0.25f);
        blend = smooth01 ((k - 0.35f) / 0.5f);                 // polished -> lofi
        // polished (1024)
        pPol.alpha = (1.0f + 0.5f * k) * depth;
        pPol.betaPow = dbToLin (-8.f - 4.f * k);              // never deeper than -12 dB
        pPol.peakRel = 2.5f; pPol.peakGain = 1.f;
        pPol.envRelPow = dbToPow (-(17.f - 4.f * k));
        pPol.ltRelPow = dbToPow (-(42.f - 12.f * k));
        pPol.smooth = 1.f; pPol.jitterAmt = 0.f; pPol.hfZero = 0.f;
        // lofi (256)
        const float u = blend;
        pLo.alpha = 2.5f + 0.5f * u;
        pLo.betaPow = dbToLin (-30.f - 8.f * u);
        pLo.envRelPow = dbToPow (-(16.f - 6.f * u));
        pLo.ltRelPow = dbToPow (-(35.f - 5.f * u));
        pLo.smooth = 0.f; pLo.jitterAmt = 0.5f + 0.5f * u; pLo.hfZero = u;
        pLo.peakRel = 1.4f; pLo.peakGain = 0.89f;
        // filters
        hpf.highpass (sr, 70.0 + 40.0 * k, 0.707);
        eq300.peak (sr, 300.0, 1.0, -(2.0 + 2.0 * k) * e);
        eq3k.peak (sr, 3000.0, 0.8, (1.5 + 2.0 * k) * e);
        eq8k.highShelf (sr, 8000.0, 0.0, 0.9);                   // shelf removed (too bright for phone)
        deHp.highpass (sr, 5000.0, 0.707); deAmt = 0.85f * e; deThr = 0.15f;
        const double lpf = 15000.0 - 5000.0 * k;                 // AAC-ish band limit, 15k -> 10k
        lp1.lowpass (sr, lpf, 0.54); lp2.lowpass (sr, lpf, 1.31);   // 4th-order Butterworth
        // dynamics
        agcStrength = 0.55f * k;
        agcRel = coefT (0.300 - 0.220 * k, sr);
        agcMaxBoost = 3.f * k; agcMaxCut = 9.f * k; agcQuietCut = 4.f * k;
        compRatio = 2.5f + 3.5f * k;
        compThrOff = 6.f - 9.f * k;         // dB relative to long-term RMS of comp input
        compAmt = e;
        satDriveDb = 6.f * k; satMix = (0.35f + 0.65f * k) * e;
    }

    void controlUpdate() {
        using namespace detail;
        const float invSub = 1.f / (float) kSub;
        warm = detail::smooth01 ((float) warmN / (float) warmLen);     // dynamics fade in over first 0.4 s of signal
        // AGC
        {
            const float envDb = powToDb (agcEnv), ltDb = powToDb (agcLT.v);
            float tgt = agcStrength * (ltDb - envDb);
            tgt = std::max (std::min (tgt, agcMaxBoost), -agcMaxCut);
            // gate driven by the DRY envelope: below LT-22 dB fully closed, open from LT-12 dB.
            // Closed = gentle cut that offsets the compressor make-up, so breaths/pauses are not lifted.
            const float dDb = powToDb (dryEnv), dLt = powToDb (dryLT.v);
            const float open = clamp01 ((dDb - (dLt - 22.f)) * (1.f / 10.f));
            tgt = open * open * tgt - (1.f - open) * agcQuietCut;              // closed gate: gentle cut (offsets EQ lift on breaths)
            tgt *= warm;
            agcGainDb = gainSmA * agcGainDb + (1.f - gainSmA) * tgt;
            agcStep = (dbToLinF (agcGainDb) - agcG) * invSub;
        }
        // compressor
        {
            const float lvl = powToDb (std::max (compDet, 0.25f * compPk));   // crest ~6 dB above RMS counts
            const float thr = powToDb (compLT.v) + compThrOff;
            const float over = lvl - thr, knee = 6.f, slope = 1.f - 1.f / compRatio;
            float gr = 0.f;
            if (over > knee * 0.5f) gr = slope * over;
            else if (over > -knee * 0.5f) { const float t = over + knee * 0.5f; gr = slope * t * t / (2.f * knee); }
            gr *= compAmt * warm;
            const float c = gr > compGrDb ? compAtt : compRel;
            compGrDb = c * compGrDb + (1.f - c) * gr;
            // compressor auto make-up = gated average GR (learns fast upward) -> no level dip at first notes
            if (dryEnv > dryLT.v * 0.1f) { const float cm = compGrDb > compMk + 2.f ? mkUpA : mkA; compMk = cm * compMk + (1.f - cm) * compGrDb; }
            const float mkFade = clamp01 ((over + 10.f) * (1.f / 8.f));   // no make-up for material far below threshold (breaths, tails)
            compStep = (dbToLinF (compMk * mkFade - compGrDb) - compG) * invSub;
        }
        // saturation reference (~peak level of the signal reaching the saturator)
        {
            const float ref = 2.8f * std::sqrt (satLT.v + 1e-12f);
            const float d = dbToLinF (satDriveDb);
            satK1 = d / ref; satK2 = ref / d;
        }
        // de-esser shelf (-12 dB * deG at 5 kHz)
        {
            const float db = -12.f * deG;
            if (std::fabs (db - deShDb) > 0.1f) { deShDb = db; deSh.highShelf (sr, 5000.0, db, 0.9); }
        }
        // auto level
        {
            float tg = alGain;
            if (alOut.v > 1e-12f && alIn.v > 1e-12f) tg = std::sqrt (alIn.v / alOut.v);
            tg = std::max (0.125f, std::min (8.f, tg));                    // +-18 dB
            const float ca = warmN < warmLen ? alGainFastA : alGainA;    // fast lock-in during warm-up
            const float nt = ca * alTarget + (1.f - ca) * tg;
            alTarget = nt;
            alStep = (alTarget - alGain) * invSub;
        }
    }

    inline void processWet (float xl, float xr, float dl, float dr, float& outl, float& outr) {
        using namespace detail;

        // 1. HPF
        float a = hpf.tick (xl, 0), b = hpf.tick (xr, 1);
        // 2. denoiser paths
        float pl, pr, ql, qr;
        big.tick (a, b, pl, pr, pPol);
        small.tick (a, b, ql, qr, pLo);
        if (alignN > 0) {
            const float tl = alnL[alnPos], tr = alnR[alnPos];
            alnL[alnPos] = ql; alnR[alnPos] = qr;
            if (++alnPos >= alignN) alnPos = 0;
            ql = tl; qr = tr;
        }
        a = pl + blend * (ql - pl); b = pr + blend * (qr - pr);
        if (debugMask & 1) { a = dl; b = dr; }

        // activity of the (delayed) dry signal, for gated long-term meters
        const float pdry = 0.5f * (dl * dl + dr * dr);
        { const float c = pdry > dryEnv ? dryAtt : inEnvA; dryEnv = c * dryEnv + (1.f - c) * pdry; }   // 3 ms / 50 ms
        const bool active = dryEnv > 1e-6f && dryEnv > dryLT.v * 0.03f;
        if (active) dryLT.push (dryEnv);
        if (warmN < warmLen && dryEnv > 1e-4f) ++warmN;     // warm-up counts only real signal (> -40 dBFS)

        // ---- control-rate update (every kSub samples): AGC, compressor, auto-level targets ----
        if (--subCnt <= 0) { subCnt = kSub; controlUpdate(); }
        // 3. AGC / leveler (detector per sample, gain ramped)
        {
            const float p = 0.5f * (a * a + b * b);
            const float c = p > agcEnv ? agcAtt : agcRel;
            agcEnv = c * agcEnv + (1.f - c) * p;
            if (active) agcLT.push (agcEnv);
            agcG += agcStep;
            a *= agcG; b *= agcG;
        }
        // 4. compressor (RMS detector 5 ms, soft knee 6 dB, gain ramped)
        {
            const float p = 0.5f * (a * a + b * b);
            compDet = compDetA * compDet + (1.f - compDetA) * p;
            const float pk = std::max (a * a, b * b);              // transient catcher (instant attack, ~20 ms release)
            compPk = pk > compPk ? pk : compPk * compPkRel;
            if (active) compLT.push (compDet);
            compG += compStep;
            a *= compG; b *= compG;
        }
        // 5. voice EQ
        a = eq8k.tick (eq3k.tick (eq300.tick (a, 0), 0), 0);
        b = eq8k.tick (eq3k.tick (eq300.tick (b, 1), 1), 1);
        // 6. harmonic-only saturation, level-normalised: y = x + mix*(shape(x*d)/d - x)
        {
            if (active) satLT.push (0.5f * (a * a + b * b));
            const float sa = satK2 * softClip (a * satK1), sb = satK2 * softClip (b * satK1);
            a += satMix * (sa - a); b += satMix * (sb - b);
        }
        // 6b. de-esser: split-band, subtract part of the >5 kHz band when it dominates (sibilants)
        {
            const float hl = deHp.tick (a, 0), hr = deHp.tick (b, 1);
            const float ph = 0.5f * (hl * hl + hr * hr), pf = 0.5f * (a * a + b * b);
            deH = deA * deH + (1.f - deA) * ph; deF = deA * deF + (1.f - deA) * pf;
            const float ratio = deH / (deF + 1e-12f);
            const float tg = deAmt * clamp01 ((ratio - deThr) * 4.f);
            deG = tg > deG ? tg : deRel * deG + (1.f - deRel) * tg;
            a = deSh.tick (a, 0); b = deSh.tick (b, 1);     // dynamic high shelf, coefficients updated at control rate
        }
        // 7. AAC-ish lowpass (4th order)
        a = lp2.tick (lp1.tick (a, 0), 0);
        b = lp2.tick (lp1.tick (b, 1), 1);
        // 8. slow gated auto level (shelf-weighted power ratio in/out), then limiter
        {
            if (active) {
                const float il = kwIn[1].tick (kwIn[0].tick (dl, 0), 0), ir = kwIn[1].tick (kwIn[0].tick (dr, 1), 1);
                const float ol = kwOut[1].tick (kwOut[0].tick (a, 0), 0), orr = kwOut[1].tick (kwOut[0].tick (b, 1), 1);
                alIn.push (0.5f * (il * il + ir * ir));
                alOut.push (0.5f * (ol * ol + orr * orr));
            }
            alGain += alStep;
            a *= alGain; b *= alGain;
        }
        {
            const float ceil = 0.891250938f;                       // -1 dBFS
            const float pk = std::max (std::fabs (a), std::fabs (b));
            const float tgt = pk > ceil ? ceil / pk : 1.f;
            limGain = tgt < limGain ? tgt : limRel * limGain + (1.f - limRel) * tgt;
            a *= limGain; b *= limGain;
            a = std::max (-ceil, std::min (ceil, a)); b = std::max (-ceil, std::min (ceil, b));
        }
        outl = a; outr = b;
    }

    double sr = 44100;
    int bigN = 1024, smallN = 256, lat = 1024, alignN = 768, dryPos = 0, alnPos = 0;
    detail::SpectralPath big, small;
    detail::DenoiseParams pPol, pLo;
    std::vector<float> dryL, dryR, alnL, alnR;
    detail::Biquad deHp, deSh, hpf, eq300, eq3k, eq8k, lp1, lp2, kwIn[2], kwOut[2];
    detail::GatedPow agcLT, compLT, satLT, alIn, alOut;
    float kTarget = 0.f, kCur = 0.f, kApplied = -1.f, kSmoothA = 0.999f, wetMix = 0.f, blend = 0.f;
    bool keepWarm = false, wetRunning = false;
    float agcEnv = 0, agcAtt = 0.99f, agcRel = 0.999f, agcGainDb = 0, agcGainLin = 1, gainSmA = 0.999f;
    float agcStrength = 0, agcMaxBoost = 0, agcMaxCut = 0, agcQuietCut = 0, warm = 0;
    detail::GatedPow dryLT; long warmN = 0, warmLen = 1;
    float compMk = 0, mkA = 0.99f, mkUpA = 0.9f, compDet = 0, compPk = 0, compPkRel = 0.999f, compDetA = 0.99f, compAtt = 0.9f, compRel = 0.99f, compGrDb = 0, compRatio = 2.5f, compThrOff = 6.f, compAmt = 0.f;
    float satDriveDb = 0, satMix = 0, deShDb = 0, deH = 0, deF = 0, deG = 0, deA = 0.9f, deRel = 0.99f, deAmt = 0, deThr = 0.3f;
    float limGain = 1, limRel = 0.999f, inEnv = 0, inEnvA = 0.999f, dryEnv = 0, dryAtt = 0.9f;
    float alGain = 1, alGainA = 0.9999f, alGainFastA = 0.99f, alTarget = 1, alStep = 0;
    float agcG = 1, agcStep = 0, compG = 1, compStep = 0, satK1 = 1, satK2 = 1;
    int subCnt = 0;
};

} // namespace iphone
