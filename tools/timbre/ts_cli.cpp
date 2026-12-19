// CLI for TimbreStabilizer tests.
//  ts_cli render in.raw out.raw amount [diag.txt]   (float32 interleaved stereo; output latency-compensated)
//  ts_cli selftest                                   (impulse/latency, null, NaN, bench)
#include "../../Source/TimbreStabilizer.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <random>
#include <string>
using namespace vcts;
static void applyEnv (TimbreStabilizer& ts) {
    const char* e = getenv ("TS_PARAMS"); if (!e) return;
    std::string s (e); size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find (',', p); if (c == std::string::npos) c = s.size();
        std::string kv = s.substr (p, c - p); size_t q = kv.find ('=');
        if (q != std::string::npos) {
            std::string k = kv.substr (0, q); float v = (float) atof (kv.c_str() + q + 1); auto& P = ts.P;
#define X(name) if (k == #name) P.name = v;
            X(tauFast) X(tauFastHF) X(tauLong) X(tauTarget) X(maxCutDb) X(maxBoostDb) X(smoothSigmaBands) X(levelGateDb) X(levelWindowDb)
            X(activeGateDb) X(activeWindowDb) X(slewDbPerFrame) X(resThreshDb) X(resRatio) X(resMaxCutDb) X(resAttack) X(resRelease) X(resAmount) X(broadAmount) X(reacqGap) X(reacqWeight) X(resRefOct)
#undef X
        }
        p = c + 1;
    }
}

static std::vector<float> readRaw (const char* p) {
    FILE* f = fopen (p, "rb"); if (!f) { perror (p); exit (1); }
    fseek (f, 0, SEEK_END); long n = ftell (f); fseek (f, 0, SEEK_SET);
    std::vector<float> v (n / 4); fread (v.data(), 4, v.size(), f); fclose (f); return v;
}
static void writeRaw (const char* p, const std::vector<float>& v) { FILE* f = fopen (p, "wb"); fwrite (v.data(), 4, v.size(), f); fclose (f); }

// process interleaved stereo with random block sizes; returns latency-compensated output
static std::vector<float> run (TimbreStabilizer& ts, const std::vector<float>& in, float amount, FILE* diag = nullptr, bool mono = false) {
    const int lat = ts.latency();
    const size_t frames = in.size() / 2, total = frames + lat;
    std::vector<float> L (total, 0), R (total, 0);
    for (size_t i = 0; i < frames; ++i) { L[i] = in[2*i]; R[i] = in[2*i+1]; }
    ts.setAmount (amount);
    std::mt19937 rng (1); size_t pos = 0; int lastFrame = -1;
    while (pos < total) {
        int n = 1 + (int) (rng() % 700); n = (int) std::min<size_t> (n, total - pos);
        ts.process (L.data() + pos, mono ? nullptr : R.data() + pos, n);
        pos += n;
        if (diag) {
            int fr = (int) (pos / (ts.fftSize() / 4));
            if (fr != lastFrame) { lastFrame = fr;
                fprintf (diag, "%zu %d %.2f %.3f %.3f", pos, ts.lastVoiced() ? 1 : 0, ts.lastF0(), ts.lastClarity(), ts.meterCorrectionDb());
                for (int b = 0; b < TimbreStabilizer::kBands; ++b) fprintf (diag, " %.2f", ts.correctionBands()[b]);
                float gmax = 0, gmin = 0; for (int k = 0; k <= ts.fftSize() / 2; ++k) { gmax = std::max (gmax, ts.gainsDb()[k]); gmin = std::min (gmin, ts.gainsDb()[k]); }
                fprintf (diag, " %.2f %.2f\n", gmin, gmax); }
        }
    }
    std::vector<float> out (frames * 2);
    for (size_t i = 0; i < frames; ++i) { out[2*i] = L[i + lat]; out[2*i+1] = mono ? L[i + lat] : R[i + lat]; }
    return out;
}

int main (int argc, char** argv) {
    if (argc >= 5 && std::string (argv[1]) == "render") {
        auto in = readRaw (argv[2]);
        TimbreStabilizer ts; applyEnv (ts); ts.prepare (44100, 1024);
        FILE* d = argc >= 6 ? fopen (argv[5], "w") : nullptr;
        auto out = run (ts, in, (float) atof (argv[4]), d);
        if (d) fclose (d);
        writeRaw (argv[3], out); return 0;
    }
    if (argc >= 2 && std::string (argv[1]) == "selftest") {
        const char* vox = argc >= 3 ? argv[2] : "/tmp/in.raw";
        TimbreStabilizer ts; ts.prepare (44100, 1024);
        printf ("N/latency = %d\n", ts.latency());
        // (a) impulse
        { const int len = 8192; std::vector<float> L (len, 0), R (len, 0); L[100] = 1; R[300] = 0.5f;
          ts.reset(); ts.setAmount (0); ts.process (L.data(), R.data(), len);
          int pl = 0, pr = 0; for (int i = 0; i < len; ++i) { if (std::fabs (L[i]) > std::fabs (L[pl])) pl = i; if (std::fabs (R[i]) > std::fabs (R[pr])) pr = i; }
          printf ("impulse amount0: L peak @%d (expect %d) val %.7f | R peak @%d (expect %d) val %.7f\n", pl, 100 + ts.latency(), L[pl], pr, 300 + ts.latency(), R[pr]);
          ts.reset(); std::vector<float> L2 (len, 0), R2 (len, 0); L2[5000] = 1; R2[5000] = 1; ts.setAmount (1); ts.process (L2.data(), R2.data(), len);
          int p = 0; for (int i = 0; i < len; ++i) if (std::fabs (L2[i]) > std::fabs (L2[p])) p = i;
          printf ("impulse amount1 (cold): peak @%d val %.5f\n", p, L2[p]); }
        auto in = readRaw (vox);
        // null test
        { ts.reset(); auto out = run (ts, in, 0.0f); double mx = 0, ref = 0;
          for (size_t i = 0; i < in.size(); ++i) { mx = std::max (mx, (double) std::fabs (out[i] - in[i])); ref = std::max (ref, (double) std::fabs (in[i])); }
          printf ("null amount0: max|diff| = %.3g (%.1f dB re peak)\n", mx, 20 * std::log10 (mx / ref + 1e-30)); }
        // mono path
        { ts.reset(); std::vector<float> mono (in.size()); for (size_t i = 0; i < in.size() / 2; ++i) mono[2*i] = mono[2*i+1] = 0.5f * (in[2*i] + in[2*i+1]);
          auto out = run (ts, mono, 1.0f, nullptr, true); bool ok = true; for (float v : out) if (!std::isfinite (v)) ok = false; printf ("mono amount1 finite: %s\n", ok ? "yes" : "NO"); }
        // NaN / inf injection
        { ts.reset(); auto bad = in; size_t m = bad.size() / 2;
          for (int k = 0; k < 50; ++k) bad[(m / 3 + k * 7) * 2] = NAN;
          for (int k = 0; k < 50; ++k) bad[(m / 2 + k * 11) * 2 + 1] = INFINITY;
          bad[(2 * m / 3) * 2] = -INFINITY; bad[(2 * m / 3 + 5) * 2] = 1e30f;
          auto out = run (ts, bad, 1.0f); size_t nf = 0; for (float v : out) if (!std::isfinite (v)) ++nf;
          double tail = 0; for (size_t i = out.size() - 44100 * 2; i < out.size(); ++i) tail += out[i] * out[i];
          printf ("NaN/inf injection: non-finite outputs = %zu, tail energy %.3g (recovered: %s)\n", nf, tail, std::isfinite (tail) ? "yes" : "no"); }
        // bench
        { ts.reset(); const size_t frames = in.size() / 2; std::vector<float> L (frames), R (frames);
          for (size_t i = 0; i < frames; ++i) { L[i] = in[2*i]; R[i] = in[2*i+1]; }
          ts.setAmount (1); double best = 1e9;
          for (int rep = 0; rep < 5; ++rep) {
              auto t0 = std::chrono::high_resolution_clock::now();
              for (size_t p = 0; p < frames; p += 512) ts.process (L.data() + p, R.data() + p, (int) std::min<size_t> (512, frames - p));
              auto t1 = std::chrono::high_resolution_clock::now();
              best = std::min (best, std::chrono::duration<double, std::nano> (t1 - t0).count() / frames);
          }
          printf ("CPU stereo amount1: %.1f ns/sample (realtime factor %.0fx)\n", best, 1e9 / 44100 / best);
          ts.setAmount (0); ts.reset(); double b0 = 1e9;
          for (int rep = 0; rep < 3; ++rep) { auto t0 = std::chrono::high_resolution_clock::now();
              for (size_t p = 0; p < frames; p += 512) ts.process (L.data() + p, R.data() + p, (int) std::min<size_t> (512, frames - p));
              auto t1 = std::chrono::high_resolution_clock::now(); b0 = std::min (b0, std::chrono::duration<double, std::nano> (t1 - t0).count() / frames); }
          printf ("CPU stereo amount0: %.1f ns/sample\n", b0); }
        return 0;
    }
    fprintf (stderr, "usage: ts_cli render in.raw out.raw amount [diag]\n       ts_cli selftest [vox.raw]\n"); return 1;
}
