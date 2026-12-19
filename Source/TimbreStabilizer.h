// TimbreStabilizer.h — real-time vocal timbre stabilizer (header-only, C++17, no JUCE).
//
// Keeps the broad spectral envelope / tonal tilt of a vocal consistent over time
// (pitch-dependent colour, off-axis HF loss, proximity bass) by slowly steering the
// singer's short-term broad shape (~300 ms) toward their own long-term average shape
// (~8 s), plus a gentle downward-only resonance tamer (1–8 kHz): harmonic-peak
// envelope (max filter ~f0 wide) vs its 1-octave mean, cut above +6 dB, ratio 0.5, max -6 dB.
//
// STFT: N = pow2 nearest sr*0.023 (1024 @44.1/48k), hop N/4, sqrt-Hann analysis+synthesis (WOLA).
// Latency: exactly N samples. Gains are real & symmetric -> zero-phase, identical on L/R.
// Analysis: MPM pitch (McLeod & Wyvill) on decimated mid, True Envelope (Röbel/Rodet)
// on pooled mid spectrum, ERB band reduction. All own code (no third-party sources).
//
// Real-time safe: all memory allocated in prepare(); process() does no allocation/locks.
#pragma once
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <array>
#if defined(__SSE__) || defined(_M_X64) || defined(_M_IX86)
  #include <xmmintrin.h>
  #define VCTS_HAS_SSE 1
#endif

namespace vcts {

// ------------------------------------------------------------------ fast math
static inline float fastLog2 (float x) noexcept {           // x > 0, ~1e-4 abs error
    union { float f; uint32_t i; } u { x };
    float e = (float) (int) ((u.i >> 23) & 255) - 128.0f;
    u.i = (u.i & 0x007FFFFF) | 0x3F800000;                    // mantissa in [1,2)
    float m = u.f;
    // minimax-ish polynomial for log2(m)+1 on [1,2)
    float p = -0.34484843f * m;
    p = (p + 2.02466578f) * m - 0.67487759f;
    return p + e;
}
static inline float fastExp2 (float x) noexcept {           // ~2e-4 rel error
    if (x == 0.0f) return 1.0f;
    x = std::min (std::max (x, -60.0f), 60.0f);
    float fi = std::floor (x), f = x - fi;
    float p = 1.0f + f * (0.69583356f + f * (0.22606716f + f * 0.07944023f));
    union { float f; uint32_t i; } u;
    u.i = (uint32_t) ((int) fi + 127) << 23;
    return u.f * p;
}

// ------------------------------------------------------------------ radix-2 complex FFT (split re/im)
class CFFT {
public:
    void prepare (int n) {
        N = n; rev.assign (n, 0); twr.assign (n, 0); twi.assign (n, 0);
        int bits = 0; while ((1 << bits) < n) ++bits;
        for (int i = 0; i < n; ++i) { int r = 0; for (int b = 0; b < bits; ++b) if (i & (1 << b)) r |= 1 << (bits - 1 - b); rev[i] = r; }
        // per-stage contiguous twiddles: stage with half-size h stored at [h, 2h)
        for (int h = 1; h < n; h <<= 1)
            for (int j = 0; j < h; ++j) { double a = -M_PI * j / h; twr[h + j] = (float) std::cos (a); twi[h + j] = (float) std::sin (a); }
    }
    // forward: e^{-i}, inverse: e^{+i}; unscaled
    void run (float* __restrict re, float* __restrict im, bool inverse) const noexcept {
        if (inverse) std::swap (re, im);           // inverse via swap trick: IFFT(x) = swap(FFT(swap(x)))
        for (int i = 0; i < N; ++i) { int r = rev[i]; if (i < r) { std::swap (re[i], re[r]); std::swap (im[i], im[r]); } }
        for (int i = 0; i < N; i += 2) {
            float ar = re[i], ai = im[i], br = re[i+1], bi = im[i+1];
            re[i] = ar + br; im[i] = ai + bi; re[i+1] = ar - br; im[i+1] = ai - bi;
        }
        for (int half = 2; half < N; half <<= 1) {
            const float* __restrict wr = twr.data() + half; const float* __restrict wi = twi.data() + half;
#if VCTS_HAS_SSE
            if (half >= 4) {
                for (int i = 0; i < N; i += 2 * half) {
                    float* r0 = re + i; float* i0 = im + i; float* r1 = r0 + half; float* i1 = i0 + half;
                    for (int j = 0; j < half; j += 4) {
                        const __m128 Wr = _mm_loadu_ps (wr + j), Wi = _mm_loadu_ps (wi + j);
                        const __m128 R1 = _mm_loadu_ps (r1 + j), I1 = _mm_loadu_ps (i1 + j);
                        const __m128 tr = _mm_sub_ps (_mm_mul_ps (R1, Wr), _mm_mul_ps (I1, Wi));
                        const __m128 ti = _mm_add_ps (_mm_mul_ps (R1, Wi), _mm_mul_ps (I1, Wr));
                        const __m128 a = _mm_loadu_ps (r0 + j), b = _mm_loadu_ps (i0 + j);
                        _mm_storeu_ps (r1 + j, _mm_sub_ps (a, tr)); _mm_storeu_ps (i1 + j, _mm_sub_ps (b, ti));
                        _mm_storeu_ps (r0 + j, _mm_add_ps (a, tr)); _mm_storeu_ps (i0 + j, _mm_add_ps (b, ti));
                    }
                }
                continue;
            }
#endif
            for (int i = 0; i < N; i += 2 * half) {
                float* __restrict r0 = re + i; float* __restrict i0 = im + i; float* __restrict r1 = r0 + half; float* __restrict i1 = i0 + half;
                for (int j = 0; j < half; ++j) {
                    const float tr = r1[j] * wr[j] - i1[j] * wi[j];
                    const float ti = r1[j] * wi[j] + i1[j] * wr[j];
                    const float a = r0[j], b = i0[j];
                    r1[j] = a - tr; i1[j] = b - ti;
                    r0[j] = a + tr; i0[j] = b + ti;
                }
            }
        }
    }
    int size() const { return N; }
private:
    int N = 0; std::vector<float> twr, twi; std::vector<int> rev;
};

// real FFT of length n via complex n/2. Output bins 0..n/2 (re,im).
class RFFT {
public:
    void prepare (int n) {
        N = n; c.prepare (n / 2); zr.assign (n / 2, 0); zi.assign (n / 2, 0);
        wr.assign (n / 2 + 1, 0); wi.assign (n / 2 + 1, 0);
        for (int k = 0; k <= n / 2; ++k) { double a = -2.0 * M_PI * k / n; wr[k] = (float) std::cos (a); wi[k] = (float) std::sin (a); }
    }
    void forward (const float* x, float* Xr, float* Xi) noexcept {
        const int H = N / 2;
        for (int n = 0; n < H; ++n) { zr[n] = x[2*n]; zi[n] = x[2*n+1]; }
        c.run (zr.data(), zi.data(), false);
        for (int k = 0; k <= H; ++k) {
            const int a = k % H, b = (H - k) % H;
            const float Zr = zr[a], Zi = zi[a], Cr = zr[b], Ci = -zi[b];       // conj(Z[H-k])
            const float Er = 0.5f * (Zr + Cr), Ei = 0.5f * (Zi + Ci);
            const float Or = 0.5f * (Zi - Ci), Oi = -0.5f * (Zr - Cr);         // -i/2 (Z - C)
            Xr[k] = Er + (Or * wr[k] - Oi * wi[k]);
            Xi[k] = Ei + (Or * wi[k] + Oi * wr[k]);
        }
    }
    // inverse from bins 0..n/2 -> x[n] (scaled by 1/n so forward+inverse = identity)
    void inverse (const float* Xr, const float* Xi, float* x) noexcept {
        const int H = N / 2;
        for (int k = 0; k < H; ++k) {
            const float Ar = Xr[k], Ai = Xi[k], Br = Xr[H - k], Bi = -Xi[H - k];   // conj(X[H-k])
            const float Er = Ar + Br, Ei = Ai + Bi;
            const float Dr = Ar - Br, Di = Ai - Bi;
            // O = D * conj(W^k)  (W^k = wr - i*|wi|) -> multiply by e^{+i2pik/N}
            const float Or = Dr * wr[k] + Di * wi[k];
            const float Oi = Di * wr[k] - Dr * wi[k];
            zr[k] = Er - Oi; zi[k] = Ei + Or;                                    // E + i*O
        }
        c.run (zr.data(), zi.data(), true);
        const float s = 1.0f / (float) N;
        for (int n = 0; n < H; ++n) { x[2*n] = zr[n] * s; x[2*n+1] = zi[n] * s; }
    }
private:
    int N = 0; CFFT c; std::vector<float> zr, zi, wr, wi;
};

// ------------------------------------------------------------------ TimbreStabilizer
class TimbreStabilizer {
public:
    static constexpr int kBands = 40;

    // ---- tunables (public for tools / future UI) ----
    struct Params {
        float tauFast    = 0.30f;   // s, short-term shape (S_fast) below ~2 kHz (vowel region)
        float tauFastHF  = 0.08f;   // s, short-term shape above ~4 kHz (mic-angle HF drift)
        float tauLong    = 1.5f;    // s, running shape S (meter / diagnostics)
        float tauTarget  = 8.0f;    // s, target shape T (singer's average)
        float maxCutDb   = 6.0f;
        float maxBoostDb = 4.0f;
        float smoothSigmaBands = 3.0f;  // gaussian smoothing of correction across bands
        float levelGateDb = -45.0f;     // learn only above this (dBFS frame RMS)
        float levelWindowDb = 15.0f;    // ... and within this of running loud level
        float activeGateDb = -55.0f;    // gains active only above this
        float activeWindowDb = 35.0f;
        float slewDbPerFrame = 1.5f;
        // resonance tamer
        float resThreshDb = 6.0f;   // harmonic-peak envelope above 1-oct broad ref
        float resRatio    = 0.5f;   // fraction of excess removed
        float resMaxCutDb = 6.0f;
        float resAttack   = 0.025f, resRelease = 0.150f;
        float reacqGap    = 0.20f;  // s without learnable frames -> re-acquire
        float reacqWeight = 10.0f;  // old-state weight (frames) at re-acquire
        float resRefOct   = 1.0f;   // width (octaves) of the tamer broad reference
        float resAmount   = 1.0f;   // scale of tamer vs broad correction
        float broadAmount = 1.0f;
    } P;

    // --------------------------------------------------------------- prepare
    void prepare (double sampleRate, int /*maxBlock*/) {
        sr = sampleRate > 1000.0 ? sampleRate : 44100.0;
        // power of two nearest (in log) to 23 ms: 1024 @ 44.1/48k, 2048 @ 88.2/96k
        N = 1 << (int) std::lround (std::log2 (sr * 0.023));
        if (N < 256) N = 256;
        hop = N / 4; nb = N / 2 + 1;
        M = N / 2; mb = M / 2 + 1;                       // pooled spectrum for True Envelope
        W = N / 2;                                       // MPM window (decimated by 2)

        fft.prepare (N); teFFT.prepare (M); mpmFFT.prepare (2 * W);

        win.assign (N, 0);
        for (int i = 0; i < N; ++i) win[i] = (float) std::sqrt (0.5 - 0.5 * std::cos (2.0 * M_PI * i / N));
        // WOLA normalisation: sum(hann) over 75% overlap = 2  -> 0.5
        olaScale = 0.5f;

        inL.assign (N, 0); inR.assign (N, 0);
        acc.assign (2 * N, 0); outReady.assign (2 * hop, 0);
        fr.assign (N, 0); fi.assign (N, 0); tdL.assign (N, 0); tdR.assign (N, 0);

        logX.assign (mb, 0); A.assign (mb, 0); V.assign (mb, 0);
        teSeq.assign (M, 0); teR.assign (mb, 0); teI.assign (mb, 0); cep.assign (M, 0);
        mpmX.assign (2 * W, 0); mpmR.assign (W + 1, 0); mpmI.assign (W + 1, 0); nsdf.assign (2 * W, 0);

        gainDb.assign (nb, 0); gainPrev.assign (nb, 0); gainLin.assign (nb, 1);
        resCut.assign (mb, 0); resTmp.assign (mb, 0); vDb.assign (mb, 0); eDb.assign (mb, 0); prefix.assign (mb + 1, 0);
        refLo.assign (mb, 0); refHi.assign (mb, 0);
        binFade.assign (nb, 0); binResW.assign (mb, 0);
        binBandIdx.assign (nb, 0); binBandFrac.assign (nb, 0);

        // ---- ERB bands ----
        auto erb  = [] (double f) { return 21.4 * std::log10 (1.0 + 0.00437 * f); };
        auto ierb = [] (double e) { return (std::pow (10.0, e / 21.4) - 1.0) / 0.00437; };
        const double e0 = erb (80.0), e1 = erb (std::min (14000.0, sr * 0.45));
        for (int b = 0; b < kBands; ++b) bandHz[b] = (float) ierb (e0 + (e1 - e0) * b / (kBands - 1));
        // triangular weights on pooled bins (pooled bin j <-> freq j*sr/M)
        bandW.clear(); bandW.reserve ((size_t) mb * 3); bandStart.fill (0); bandCount.fill (0);
        for (int b = 0; b < kBands; ++b) {
            const double fc = bandHz[b];
            const double fl = b > 0 ? bandHz[b-1] : fc * 0.8, fh = b < kBands - 1 ? bandHz[b+1] : fc * 1.2;
            bandStart[b] = (int) bandW.size(); int cnt = 0;
            for (int j = 0; j < mb; ++j) {
                const double f = j * sr / M; double w = 0;
                if (f > fl && f <= fc) w = (f - fl) / (fc - fl);
                else if (f > fc && f < fh) w = (fh - f) / (fh - fc);
                if (w > 0) { bandW.push_back ({ j, (float) w }); ++cnt; }
            }
            bandCount[b] = cnt;
            bandFracBin[b] = (float) (fc * M / sr);      // fallback: linear interp
        }
        double ws = 0;
        for (int b = 0; b < kBands; ++b) { levelW[b] = (bandHz[b] >= 200 && bandHz[b] <= 4000) ? 1.0f : 0.0f; ws += levelW[b]; }
        for (int b = 0; b < kBands; ++b) levelW[b] /= (float) ws;
        // band smoothing kernel
        for (int b = 0; b < kBands; ++b) {
            double s = 0;
            for (int c = 0; c < kBands; ++c) { double d = (b - c) / std::max (0.3, (double) P.smoothSigmaBands); kern[b][c] = (float) std::exp (-0.5 * d * d); s += kern[b][c]; }
            for (int c = 0; c < kBands; ++c) kern[b][c] /= (float) s;
        }
        // per-bin band interpolation + fade (100 Hz – 12 kHz)
        for (int k = 0; k < nb; ++k) {
            const double f = k * sr / N, e = erb (f);
            double pos = (e - e0) / (e1 - e0) * (kBands - 1);
            pos = std::min (std::max (pos, 0.0), (double) (kBands - 1) - 1e-6);
            binBandIdx[k] = (int) pos; binBandFrac[k] = (float) (pos - (int) pos);
            binFade[k] = (float) (smoothStep (f, 60, 110) * (1.0 - smoothStep (f, 11000, 14000)));
        }
        // tamer: weight 1–8 kHz, reference window 2/3 octave
        for (int j = 0; j < mb; ++j) {
            const double f = j * sr / M;
            binResW[j] = (float) (smoothStep (f, 800, 1100) * (1.0 - smoothStep (f, 8000, 10000)));
            const double lo = f / std::pow (2.0, P.resRefOct * 0.5), hi = f * std::pow (2.0, P.resRefOct * 0.5);
            refLo[j] = std::max (0, (int) std::floor (lo * M / sr));
            refHi[j] = std::min (mb - 1, std::max (refLo[j] + 1, (int) std::ceil (hi * M / sr)));
        }

        const double fs = hop / sr;
        aFast   = (float) (1.0 - std::exp (-fs / P.tauFast));
        for (int b = 0; b < kBands; ++b) {
            const double t = smoothStep (bandHz[b], 2000, 4500);
            aFastB[b] = (float) (1.0 - std::exp (-fs / (P.tauFast * (1 - t) + P.tauFastHF * t)));
        }
        aLong   = (float) (1.0 - std::exp (-fs / P.tauLong));
        aTarget = (float) (1.0 - std::exp (-fs / P.tauTarget));
        aAmount = (float) (1.0 - std::exp (-fs / 0.05));
        aResAtt = (float) (1.0 - std::exp (-fs / P.resAttack));
        aResRel = (float) (1.0 - std::exp (-fs / P.resRelease));
        aGateUp = (float) (1.0 - std::exp (-fs / 0.015));
        aGateDn = (float) (1.0 - std::exp (-fs / 0.10));
        loudDecayPerFrame = (float) (3.0 * fs);
        reacqGapFrames = (int) std::lround (P.reacqGap / fs);          // 3 dB/s
        orderMin = std::max (8, (int) std::lround (20.0 * sr / 44100.0));
        orderMax = std::min (M / 2 - 2, (int) std::lround (60.0 * sr / 44100.0));
        orderUnvoiced = std::min (orderMax, (int) std::lround (40.0 * sr / 44100.0));
        reset();
    }

    void reset() {
        std::fill (inL.begin(), inL.end(), 0.0f); std::fill (inR.begin(), inR.end(), 0.0f);
        std::fill (acc.begin(), acc.end(), 0.0f); std::fill (outReady.begin(), outReady.end(), 0.0f);
        std::fill (gainDb.begin(), gainDb.end(), 0.0f); std::fill (gainPrev.begin(), gainPrev.end(), 0.0f);
        std::fill (resCut.begin(), resCut.end(), 0.0f);
        for (int b = 0; b < kBands; ++b) { Sfast[b] = Slong[b] = T[b] = D[b] = 0; }
        nLearn = 0; gapFrames = 0; acqCount = 1000000; inPos = 0; outPos = 0; hopCount = 0;
        voiced = false; f0Hist[0] = f0Hist[1] = f0Hist[2] = 0; f0 = 0; clarity = 0;
        loudDb = -100; gate = 0; amountSm = amountTarget.load(); meter.store (0);
        hasExternalTarget = false;
    }

    void setAmount (float a) noexcept { amountTarget.store (std::min (1.0f, std::max (0.0f, std::isfinite (a) ? a : 0.0f))); }
    int latency() const noexcept { return N; }
    float meterCorrectionDb() const noexcept { return meter.load (std::memory_order_relaxed); }

    // future reference-matching: target shape in dB (level-free) for the kBands ERB bands
    void setTargetShape (const float* bands, int n) noexcept {
        if (bands == nullptr || n <= 0) { hasExternalTarget = false; return; }
        for (int b = 0; b < kBands; ++b) {
            const float v = bands[std::min (n - 1, b * n / kBands)];
            extT[b] = std::isfinite (v) ? v : 0.0f;
        }
        hasExternalTarget = true;
    }
    int numBands() const noexcept { return kBands; }
    float bandFrequency (int b) const noexcept { return bandHz[std::min (std::max (b, 0), kBands - 1)]; }

    // diagnostics
    float lastF0() const { return f0; }
    float lastClarity() const { return clarity; }
    bool  lastVoiced() const { return voiced; }
    const float* correctionBands() const { return D; }
    const float* gainsDb() const { return gainDb.data(); }
    int fftSize() const { return N; }

    // --------------------------------------------------------------- process
    void process (float* L, float* R, int n) noexcept {
        if (N == 0 || L == nullptr) return;
#if VCTS_HAS_SSE
        const unsigned int csr = _mm_getcsr();
        _mm_setcsr (csr | 0x8040);                        // FTZ + DAZ
#endif
        const bool stereo = (R != nullptr);
        for (int i = 0; i < n; ++i) {
            float xl = L[i], xr = stereo ? R[i] : 0.0f;
            if (! std::isfinite (xl)) { xl = 0.0f; badInput = true; }
            if (! std::isfinite (xr)) { xr = 0.0f; badInput = true; }
            xl = std::min (std::max (xl, -64.0f), 64.0f);
            xr = std::min (std::max (xr, -64.0f), 64.0f);
            inL[inPos] = xl; inR[inPos] = xr;
            if (++inPos == N) inPos = 0;
            L[i] = outReady[outPos]; if (stereo) R[i] = outReady[hop + outPos];
            if (++outPos == hop) outPos = 0;
            if (++hopCount == hop) { hopCount = 0; processFrame(); }
        }
#if VCTS_HAS_SSE
        _mm_setcsr (csr);
#endif
    }

private:
    struct BW { int bin; float w; };
    static double smoothStep (double x, double a, double b) { if (x <= a) return 0; if (x >= b) return 1; double t = (x - a) / (b - a); return t * t * (3 - 2 * t); }

    void processFrame() noexcept {
        // ---- gather frame (oldest -> newest), windowed, pack L + iR ----
        for (int k = 0, p = inPos; k < N; ++k) {
            const float w = win[k];
            tdL[k] = inL[p]; tdR[k] = inR[p];
            fr[k] = inL[p] * w; fi[k] = inR[p] * w;
            if (++p == N) p = 0;
        }
        fft.run (fr.data(), fi.data(), false);

        // ---- mid power spectrum: X_mid = (XL+XR)/2 ; XL=(Z[k]+conj Z[N-k])/2, XR=(Z[k]-conj Z[N-k])/(2i)
        // => X_mid[k] = 0.5*( (Zr+Zr')/2 + (Zi+Zi')/2 , (Zi-Zi')/2 - (Zr-Zr')/2 )  with ' = N-k
        double frameE = 0;
        auto midPow = [&] (int k) -> float {
            const int k2 = (N - k) & (N - 1);
            const float ar = fr[k], ai = fi[k], br = fr[k2], bi = fi[k2];
            const float xlr = 0.5f * (ar + br), xli = 0.5f * (ai - bi);
            const float xrr = 0.5f * (ai + bi), xri = -0.5f * (ar - br);
            const float mr = 0.5f * (xlr + xrr), mi = 0.5f * (xli + xri);
            return mr * mr + mi * mi;
        };
        // pooled bin j covers full bins 2j-1..2j+1 (max)
        for (int k = 0; k < nb; ++k) { tmpPow(k) = midPow (k); frameE += (k == 0 || k == nb - 1 ? 1.0 : 2.0) * tmpPow(k); }
        const float eps = 1e-12f;
        for (int j = 0; j < mb; ++j) {
            const int c = 2 * j;
            float m = tmpPow(c);
            if (c > 0) m = std::max (m, tmpPow(c - 1));
            if (c + 1 < nb) m = std::max (m, tmpPow(c + 1));
            logX[j] = 0.5f * kLn2 * fastLog2 (m + eps);   // natural log amplitude
        }
        // frame RMS (window power-normalised): sum|X|^2 / (N * sum w^2) ; sum w^2 = N/2
        const double rms2 = frameE / ((double) N * (double) N * 0.5);
        const float frameDb = (float) (10.0 * std::log10 (rms2 + 1e-20));

        if (! std::isfinite (frameDb) || badInput) {
            badInput = false;
            if (! std::isfinite (frameDb)) { softReset(); emitBypassFrame(); return; }
        }

        // ---- pitch (MPM) ----
        runMPM();

        // ---- True Envelope ----
        int order;
        if (voiced && f0 > 0) order = (int) std::lround (0.4 * sr / f0);
        else order = orderUnvoiced;
        order = std::min (std::max (order, orderMin), orderMax);
        trueEnvelope (order);

        // envelope in dB at pooled bins
        for (int j = 0; j < mb; ++j) vDb[j] = kLnToDb * V[j];

        // ---- band shape ----
        float bandDb[kBands];
        for (int b = 0; b < kBands; ++b) {
            if (bandCount[b] > 0) {
                double s = 0, ws = 0;
                for (int q = 0; q < bandCount[b]; ++q) { const BW& e = bandW[bandStart[b] + q]; s += e.w * vDb[e.bin]; ws += e.w; }
                bandDb[b] = (float) (s / ws);
            } else {
                const float fb = bandFracBin[b]; const int j = std::min ((int) fb, mb - 2); const float t = fb - j;
                bandDb[b] = vDb[j] + t * (vDb[j + 1] - vDb[j]);
            }
        }
        float mean = 0; for (int b = 0; b < kBands; ++b) mean += levelW[b] * bandDb[b];
        float shape[kBands]; for (int b = 0; b < kBands; ++b) shape[b] = bandDb[b] - mean;

        // ---- level gates ----
        const bool learn = voiced && frameDb > P.levelGateDb && frameDb > loudDb - P.levelWindowDb;
        if (voiced && frameDb > P.levelGateDb) loudDb = std::max (frameDb, loudDb - loudDecayPerFrame);
        else loudDb -= loudDecayPerFrame * 0.5f;
        const bool active = frameDb > P.activeGateDb && frameDb > loudDb - P.activeWindowDb;
        gate += (active ? aGateUp : aGateDn) * ((active ? 1.0f : 0.0f) - gate);

        if (! learn && gapFrames < (1 << 30)) ++gapFrames;
        if (learn) {
            if (gapFrames > reacqGapFrames) acqCount = 0;     // new phrase: re-acquire short-term shape quickly
            gapFrames = 0;
            ++nLearn;
            const float inv = 1.0f / (float) nLearn;
            const float afMin = std::max (inv, 1.0f / (float) (acqCount + P.reacqWeight));
            if (acqCount < 1000000) ++acqCount;
            const float al = std::max (aLong, inv), at = std::max (aTarget, inv);
            for (int b = 0; b < kBands; ++b) {
                Sfast[b] += std::max (aFastB[b], afMin) * (shape[b] - Sfast[b]);
                Slong[b] += al * (shape[b] - Slong[b]);
                T[b]     += at * (shape[b] - T[b]);
            }
        }
        const float learnSec = (float) (nLearn * hop / sr);
        const float warm = (float) std::min (1.0, std::max (0.0, (learnSec - 0.5) / 1.5));

        // ---- amount ----
        const float aT = amountTarget.load (std::memory_order_relaxed);
        amountSm += aAmount * (aT - amountSm);
        if (std::fabs (aT - amountSm) < 1e-4f) amountSm = aT;
        const float amt = amountSm;

        // ---- broad correction D ----
        {
            float raw[kBands];
            const float* tgt = hasExternalTarget ? extT : T;
            for (int b = 0; b < kBands; ++b) raw[b] = tgt[b] - Sfast[b];
            // remove mean over 200–8k so correction is level-neutral
            float m = 0; for (int b = 0; b < kBands; ++b) m += levelW[b] * raw[b];
            for (int b = 0; b < kBands; ++b) raw[b] -= m;
            for (int b = 0; b < kBands; ++b) {
                float s = 0; for (int c = 0; c < kBands; ++c) s += kern[b][c] * raw[c];
                D[b] = std::min (std::max (s, -P.maxCutDb), P.maxBoostDb);
            }
        }
        const float broadScale = amt * warm * gate * P.broadAmount;

        // ---- resonance tamer: harmonic-peak envelope (max filter ~f0 wide) vs 2/3-oct broad reference ----
        {
            const bool tamerOn = voiced && active;
            if (tamerOn) {
                const int h = std::max (1, std::min (6, (int) std::lround (0.5 * f0 * M / sr)));
                for (int j = 0; j < mb; ++j) {
                    float m = logX[j];
                    for (int d = 1; d <= h; ++d) { if (j - d >= 0) m = std::max (m, logX[j - d]); if (j + d < mb) m = std::max (m, logX[j + d]); }
                    resTmp[j] = m;
                }
                for (int j = 0; j < mb; ++j) {
                    const float a = resTmp[std::max (0, j - 1)], b = resTmp[j], c = resTmp[std::min (mb - 1, j + 1)];
                    eDb[j] = kLnToDb * (0.25f * a + 0.5f * b + 0.25f * c);
                }
            }
            prefix[0] = 0; for (int j = 0; j < mb; ++j) prefix[j + 1] = prefix[j] + (tamerOn ? eDb[j] : 0.0f);
            for (int j = 0; j < mb; ++j) {
                float target = 0;
                if (tamerOn && binResW[j] > 0) {
                    const int lo = refLo[j], hi = refHi[j];
                    const float ref = (float) ((prefix[hi + 1] - prefix[lo]) / (hi - lo + 1));
                    const float ex = eDb[j] - ref - P.resThreshDb;
                    if (ex > 0) target = -std::min (ex * P.resRatio, P.resMaxCutDb) * binResW[j];
                }
                const float a = target < resCut[j] ? aResAtt : aResRel;
                resCut[j] += a * (target - resCut[j]);
            }
            // light smoothing across bins (5-tap)
            for (int j = 0; j < mb; ++j) {
                float s = 0, w = 0;
                for (int d = -2; d <= 2; ++d) { const int q = j + d; if (q < 0 || q >= mb) continue; const float ww = 3.0f - (float) std::abs (d); s += ww * resCut[q]; w += ww; }
                resTmp[j] = s / w;
            }
        }
        const float resScale = amt * P.resAmount;

        // ---- per-bin gains ----
        bool unity = true; double meterAcc = 0; int meterN = 0;
        for (int k = 0; k < nb; ++k) {
            const int bi = binBandIdx[k]; const float t = binBandFrac[k];
            const float d = (D[bi] + t * (D[bi + 1] - D[bi])) * binFade[k] * broadScale;
            // pooled res cut interp (pooled j = k/2)
            const int j = k >> 1; const float rc = (k & 1) && j + 1 < mb ? 0.5f * (resTmp[j] + resTmp[j + 1]) : resTmp[j];
            float g = d + rc * resScale;
            if (std::fabs (g) < 1e-4f) g = 0.0f;
            const float prev = gainPrev[k];
            g = std::min (std::max (g, prev - P.slewDbPerFrame), prev + P.slewDbPerFrame);
            if (! std::isfinite (g)) g = 0.0f;
            gainPrev[k] = g; gainDb[k] = g;
            if (g != 0.0f) unity = false;
            gainLin[k] = fastExp2 (g * kDbToLog2);
            if (binFade[k] > 0) { meterAcc += std::fabs (g); ++meterN; }
        }
        meter.store (meterN ? (float) (meterAcc / meterN) : 0.0f, std::memory_order_relaxed);

        if (unity) { emitBypassFrame(); return; }

        // ---- apply real symmetric gains to packed spectrum, inverse ----
        fr[0] *= gainLin[0]; fi[0] *= gainLin[0];
        for (int k = 1; k < nb; ++k) {
            const float g = gainLin[k];
            fr[k] *= g; fi[k] *= g;
            if (k != N / 2) { fr[N - k] *= g; fi[N - k] *= g; }
        }
        fft.run (fr.data(), fi.data(), true);
        const float s = olaScale / (float) N;
        for (int k = 0; k < N; ++k) {
            const float w = win[k] * s;
            acc[k]     += fr[k] * w;
            acc[N + k] += fi[k] * w;
        }
        shiftOut();
    }

    void emitBypassFrame() noexcept {
        for (int k = 0; k < N; ++k) {
            const float w2 = win[k] * win[k] * olaScale;
            acc[k] += tdL[k] * w2; acc[N + k] += tdR[k] * w2;
        }
        shiftOut();
    }
    void shiftOut() noexcept {
        for (int k = 0; k < hop; ++k) { outReady[k] = acc[k]; outReady[hop + k] = acc[N + k]; }
        std::memmove (acc.data(), acc.data() + hop, sizeof (float) * (size_t) (N - hop));
        std::memmove (acc.data() + N, acc.data() + N + hop, sizeof (float) * (size_t) (N - hop));
        std::fill (acc.begin() + (N - hop), acc.begin() + N, 0.0f);
        std::fill (acc.begin() + (2 * N - hop), acc.end(), 0.0f);
        // sanity
        for (int k = 0; k < 2 * hop; ++k) if (! std::isfinite (outReady[k])) { std::fill (outReady.begin(), outReady.end(), 0.0f); softReset(); break; }
    }
    void softReset() noexcept {
        std::fill (acc.begin(), acc.end(), 0.0f);
        std::fill (inL.begin(), inL.end(), 0.0f); std::fill (inR.begin(), inR.end(), 0.0f);
        std::fill (gainPrev.begin(), gainPrev.end(), 0.0f); std::fill (resCut.begin(), resCut.end(), 0.0f);
        for (int b = 0; b < kBands; ++b) if (! std::isfinite (Sfast[b]) || ! std::isfinite (T[b]) || ! std::isfinite (Slong[b])) { for (int c = 0; c < kBands; ++c) Sfast[c] = Slong[c] = T[c] = 0; nLearn = 0; break; }
        loudDb = std::isfinite (loudDb) ? loudDb : -100.0f; gate = 0;
    }

    // ---------------- MPM pitch on decimated mid ----------------
    void runMPM() noexcept {
        // mid, decimated by 2 with [1 2 1]/4 lowpass, last 2W full-rate samples = whole frame
        double e = 0;
        for (int n = 0; n < W; ++n) {
            const int k = 2 * n;
            const float a = 0.5f * (tdL[k] + tdR[k]);
            const float b = k + 1 < N ? 0.5f * (tdL[k + 1] + tdR[k + 1]) : a;
            const float c = k > 0 ? 0.5f * (tdL[k - 1] + tdR[k - 1]) : a;
            const float x = 0.25f * c + 0.5f * a + 0.25f * b;
            mpmX[n] = x; e += (double) x * x;
        }
        if (e < 1e-9) { setUnvoiced(); return; }
        for (int n = W; n < 2 * W; ++n) mpmX[n] = 0;
        // keep a copy of x for m' (use nsdf buffer upper half)
        float* xs = nsdf.data() + W;
        std::memcpy (xs, mpmX.data(), sizeof (float) * (size_t) W);
        mpmFFT.forward (mpmX.data(), mpmR.data(), mpmI.data());
        for (int k = 0; k <= W; ++k) { mpmR[k] = mpmR[k] * mpmR[k] + mpmI[k] * mpmI[k]; mpmI[k] = 0; }
        mpmFFT.inverse (mpmR.data(), mpmI.data(), mpmX.data());      // mpmX[tau] = r(tau)
        const double dsr = sr * 0.5;
        const int tMin = std::max (2, (int) (dsr / 1100.0)), tMax = std::min (W - 8, (int) (dsr / 65.0));
        double m = 2.0 * e;
        for (int t = 0; t < tMin; ++t) { m -= (double) xs[t] * xs[t] + (double) xs[W - 1 - t] * xs[W - 1 - t]; }
        // nsdf for tau in [tMin, tMax]
        float* ns = nsdf.data();
        for (int t = tMin; t <= tMax; ++t) {
            ns[t] = m > 1e-12 ? (float) (2.0 * mpmX[t] / m) : 0.0f;
            m -= (double) xs[t] * xs[t] + (double) xs[W - 1 - t] * xs[W - 1 - t];
        }
        // key maxima between positive-going zero crossings
        int nKeys = 0; int keyT[64]; float keyV[64];
        int t = tMin;
        while (t <= tMax && ns[t] > 0) ++t;               // skip initial positive lobe
        while (t <= tMax && nKeys < 64) {
            while (t <= tMax && ns[t] <= 0) ++t;
            if (t > tMax) break;
            int bt = t; float bv = ns[t];
            while (t <= tMax && ns[t] > 0) { if (ns[t] > bv) { bv = ns[t]; bt = t; } ++t; }
            if (t > tMax && bt >= tMax - 1) break;        // incomplete lobe at edge
            keyT[nKeys] = bt; keyV[nKeys] = bv; ++nKeys;
        }
        if (nKeys == 0) { setUnvoiced(); return; }
        float nmax = 0; for (int i = 0; i < nKeys; ++i) nmax = std::max (nmax, keyV[i]);
        const float thr = 0.9f * nmax;
        int sel = 0; for (int i = 0; i < nKeys; ++i) if (keyV[i] >= thr) { sel = i; break; }
        const int bt = keyT[sel];
        float delta = 0, pv = keyV[sel];
        if (bt > tMin && bt < tMax) {
            const float a = ns[bt - 1], b = ns[bt], c = ns[bt + 1], den = a - 2 * b + c;
            if (std::fabs (den) > 1e-9f) { delta = 0.5f * (a - c) / den; delta = std::min (std::max (delta, -0.5f), 0.5f); pv = b - 0.25f * (a - c) * delta; }
        }
        clarity = pv;
        const float f = (float) (dsr / (bt + delta));
        const bool v = voiced ? (clarity > 0.7f) : (clarity > 0.8f);
        if (! v) { setUnvoiced(); return; }
        voiced = true;
        f0Hist[0] = f0Hist[1]; f0Hist[1] = f0Hist[2]; f0Hist[2] = f;
        float a = f0Hist[0] > 0 ? f0Hist[0] : f, b = f0Hist[1] > 0 ? f0Hist[1] : f, c = f;
        f0 = std::max (std::min (a, b), std::min (std::max (a, b), c));   // median of 3
    }
    void setUnvoiced() noexcept { voiced = false; f0Hist[0] = f0Hist[1] = f0Hist[2] = 0; }

    // ---------------- True Envelope (iterative cepstral smoothing) ----------------
    void cepSmooth (const float* in, float* out, int order) noexcept {
        // even extension of mb bins to length M, real FFT -> cepstrum (real, even)
        for (int j = 0; j < mb; ++j) teSeq[j] = in[j];
        for (int j = mb; j < M; ++j) teSeq[j] = in[M - j];
        teFFT.forward (teSeq.data(), teR.data(), teI.data());
        // lifter: keep 0..order with short taper, scale 1/M
        const float s = 1.0f / (float) M;
        const int taper = std::max (2, order / 8);
        for (int q = 0; q < mb; ++q) {
            float w;
            if (q <= order - taper) w = 1.0f;
            else if (q <= order) w = 0.5f + 0.5f * std::cos ((float) M_PI * (q - (order - taper)) / (float) taper);
            else w = 0.0f;
            teR[q] *= w * s; teI[q] = 0.0f;
        }
        // cepstrum is real-even: spectrum = forward FFT of the even liftered sequence
        for (int q = 0; q < mb; ++q) teSeq[q] = teR[q];
        for (int q = mb; q < M; ++q) teSeq[q] = teR[M - q];
        teFFT.forward (teSeq.data(), teR.data(), teI.data());
        for (int j = 0; j < mb; ++j) out[j] = teR[j];
    }
    void trueEnvelope (int order) noexcept {
        const float thrLn = 2.0f / kLnToDb;           // 2 dB in ln-amplitude
        for (int j = 0; j < mb; ++j) A[j] = logX[j];
        cepSmooth (A.data(), V.data(), order);
        for (int it = 0; it < kTeIter; ++it) {
            float maxRes = 0;
            for (int j = 0; j < mb; ++j) {
                const float r = logX[j] - V[j];
                maxRes = std::max (maxRes, r);
                // accelerated update (overshoot positive residual)
                A[j] = r > 0 ? V[j] + 1.5f * r : V[j];
            }
            if (maxRes < thrLn) break;
            cepSmooth (A.data(), V.data(), order);
            lastIter = it + 1;
        }
    }

    float& tmpPow (int k) noexcept { return gainLin[k]; }       // scratch reuse before gains

    static constexpr float kLn2 = 0.69314718f;
    static constexpr float kLnToDb = 8.6858896f;               // 20/ln10
    static constexpr float kDbToLog2 = 0.16609640f;            // log2(10)/20
    static constexpr int kTeIter = 6;

    double sr = 44100; int N = 0, hop = 0, nb = 0, M = 0, mb = 0, W = 0;
    CFFT fft; RFFT teFFT, mpmFFT;
    std::vector<float> win, inL, inR, acc, outReady, fr, fi, tdL, tdR;
    std::vector<float> logX, A, V, teSeq, teR, teI, cep, mpmX, mpmR, mpmI, nsdf;
    std::vector<float> gainDb, gainPrev, gainLin, resCut, resTmp, vDb, eDb, binFade, binResW, binBandFrac;
    std::vector<double> prefix;
    std::vector<int> refLo, refHi, binBandIdx;
    std::vector<BW> bandW;
    std::array<int, kBands> bandStart {}, bandCount {};
    float bandHz[kBands] {}, bandFracBin[kBands] {}, levelW[kBands] {}, kern[kBands][kBands] {};
    float aFastB[kBands] {};
    float Sfast[kBands] {}, Slong[kBands] {}, T[kBands] {}, D[kBands] {}, extT[kBands] {};
    bool hasExternalTarget = false;
    int inPos = 0, outPos = 0, hopCount = 0; long nLearn = 0; int gapFrames = 0, acqCount = 1000000, reacqGapFrames = 34;
    float olaScale = 0.5f;
    float aFast = 0, aLong = 0, aTarget = 0, aAmount = 0, aResAtt = 0, aResRel = 0, aGateUp = 0, aGateDn = 0, loudDecayPerFrame = 0;
    int orderMin = 20, orderMax = 60, orderUnvoiced = 40;
public:
    int lastIter = 0;
private:
    bool voiced = false, badInput = false; float f0Hist[3] {}, f0 = 0, clarity = 0;
    float loudDb = -100, gate = 0, amountSm = 0;
    std::atomic<float> amountTarget { 1.0f }, meter { 0.0f };
};

} // namespace vcts
