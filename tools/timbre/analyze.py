#!/usr/bin/env python3
"""Measurements for TimbreStabilizer. usage: analyze.py [amount] [--wav]"""
import numpy as np, soundfile as sf, subprocess, sys, os
from scipy.signal import lfilter
D = os.path.dirname(os.path.abspath(__file__)); CLI = os.path.join(D, 'ts_cli'); SR = 44100
AMT = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else 1.0
TMP = '/tmp/ts_work'; os.makedirs(TMP, exist_ok=True)

def render(x, amt, tag):
    i, o, d = f'{TMP}/{tag}_in.raw', f'{TMP}/{tag}_out.raw', f'{TMP}/{tag}_diag.txt'
    x.astype(np.float32).tofile(i)
    subprocess.run([CLI, 'render', i, o, str(amt), d], check=True)
    return np.fromfile(o, np.float32).reshape(-1, 2), np.loadtxt(d)

def shelf(fs, f0, g, high):
    A = 10 ** (g / 40); w = 2 * np.pi * f0 / fs; c, s = np.cos(w), np.sin(w); a = s / 2 * np.sqrt(2); sa = 2 * np.sqrt(A) * a
    if high:
        b = [A*((A+1)+(A-1)*c+sa), -2*A*((A-1)+(A+1)*c), A*((A+1)+(A-1)*c-sa)]; aa = [(A+1)-(A-1)*c+sa, 2*((A-1)-(A+1)*c), (A+1)-(A-1)*c-sa]
    else:
        b = [A*((A+1)-(A-1)*c+sa), 2*A*((A-1)-(A+1)*c), A*((A+1)-(A-1)*c-sa)]; aa = [(A+1)+(A-1)*c+sa, -2*((A-1)+(A+1)*c), (A+1)+(A-1)*c-sa]
    return np.array(b) / aa[0], np.array(aa) / aa[0]

def moving_mic(x):
    """time-varying high shelf 6k ±6 dB (2.5 s cycle) + low shelf 150 Hz ±4 dB (3.3 s cycle)"""
    y = np.zeros_like(x); blk = 64; zh = np.zeros((2, 2)); zl = np.zeros((2, 2))
    for s in range(0, len(x), blk):
        t = s / SR; gh = 6 * np.sin(2*np.pi*t/2.5); gl = 4 * np.sin(2*np.pi*t/3.3 + 1.0)
        bh, ah = shelf(SR, 6000, gh, True); bl, al = shelf(SR, 150, gl, False)
        for ch in range(2):
            seg, zh[ch] = lfilter(bh, ah, x[s:s+blk, ch], zi=zh[ch])
            y[s:s+blk, ch], zl[ch] = lfilter(bl, al, seg, zi=zl[ch])
    return y

NF, HOP = 2048, 512
def stft_pow(x):
    m = x.mean(1); w = np.hanning(NF); n = (len(m) - NF) // HOP
    fr = np.stack([m[i*HOP:i*HOP+NF] * w for i in range(n)])
    return np.abs(np.fft.rfft(fr, axis=1)) ** 2
freqs = np.fft.rfftfreq(NF, 1 / SR)
EDGES = [100, 300, 800, 2000, 4000, 8000, 12000]
def bands(P):
    return np.stack([10*np.log10(P[:, (freqs >= a) & (freqs < b)].sum(1) + 1e-12) for a, b in zip(EDGES[:-1], EDGES[1:])], 1)
def tilt(P):
    # slope dB/oct of 1/3-oct band levels 150 Hz–10 kHz
    c = 150 * 2 ** (np.arange(0, 19) / 3); lv = []
    for f in c:
        sel = (freqs >= f / 2**(1/6)) & (freqs < f * 2**(1/6)); lv.append(10*np.log10(P[:, sel].mean(1) + 1e-14))
    lv = np.stack(lv, 1); X = np.log2(c); X = X - X.mean()
    return (lv - lv.mean(1, keepdims=True)) @ X / (X @ X)
def centroid(P):
    sel = (freqs >= 200) & (freqs <= 4000); return (P[:, sel] * freqs[sel]).sum(1) / (P[:, sel].sum(1) + 1e-12)
def smooth(v, n):
    k = np.ones(n) / n; return np.apply_along_axis(lambda a: np.convolve(a, k, 'same'), 0, v)

dry = np.fromfile('/tmp/in.raw', np.float32).reshape(-1, 2).astype(np.float64)
wet, diag = render(dry, AMT, 'vox')
Pd, Pw = stft_pow(dry), stft_pow(wet)
lev = 10*np.log10(Pd.sum(1) / (NF * (np.hanning(NF)**2).sum()) * 2 + 1e-20)
# voiced map from diag (frame end position pos ~ input sample pos-N; center ≈ pos - 1024 - 512)
vpos = diag[:, 0] - 1024 - 512; vflag = diag[:, 1]
centers = np.arange(len(Pd)) * HOP + NF / 2
vf = np.interp(centers, vpos, vflag) > 0.5
loud = lev > np.percentile(lev, 95) - 20
sel = vf & loud
sel[:int(3 * SR / HOP)] = False                  # skip warm-up
print(f'amount={AMT}  voiced-loud frames used: {sel.sum()} / {len(sel)}')

def report_var(name, Pd, Pw, sel):
    bd, bw = bands(Pd), bands(Pw)
    bd -= bd.mean(1, keepdims=True); bw -= bw.mean(1, keepdims=True)
    td, tw = tilt(Pd), tilt(Pw)
    # slow component (~0.5 s) and fast residual
    sd, sw = smooth(bd, 43), smooth(bw, 43); tsd, tsw = smooth(td, 43), smooth(tw, 43)
    print(f'[{name}] band rel-level std over time (dB), bands {EDGES}')
    print('   dry raw :', np.round(bd[sel].std(0), 2), ' slow(0.5s):', np.round(sd[sel].std(0), 2))
    print('   wet raw :', np.round(bw[sel].std(0), 2), ' slow(0.5s):', np.round(sw[sel].std(0), 2))
    # long-scale colour drift: average over voiced frames in 1.5 s windows
    def slowavg(v, n=129):
        m = sel.astype(float)[:, None]; num = smooth(v * m, n); den = smooth(m, n); ok = den[:, 0] > 0.3
        return (num / np.maximum(den, 1e-9))[ok & sel]
    print('   drift(1.5s) dry:', np.round(slowavg(bd).std(0), 2), ' wet:', np.round(slowavg(bw).std(0), 2),
          f' tilt dry {slowavg(td[:,None]).std():.2f} wet {slowavg(tw[:,None]).std():.2f}')
    print(f'   tilt dB/oct std: dry raw {td[sel].std():.2f} slow {tsd[sel].std():.2f} | wet raw {tw[sel].std():.2f} slow {tsw[sel].std():.2f}')
    return bd, bw

bd, bw = report_var('vocal', Pd, Pw, sel)
# formant movement preservation: short-term centroid fluctuation (frame minus 300 ms avg), within 50–150 ms deltas
cd, cw = centroid(Pd), centroid(Pw)
hd, hw = cd - smooth(cd[:, None], 26)[:, 0], cw - smooth(cw[:, None], 26)[:, 0]
s2 = sel & np.roll(sel, 2) & np.roll(sel, 6)
for lag in (2, 4, 6):   # 23,46,70 ms -> use 4 (~46ms), 6 (~70ms)... and 12 (~140ms)
    pass
for lag in (5, 13):     # ~58 ms, ~151 ms
    dd = (cd - np.roll(cd, lag))[s2]; dw = (cw - np.roll(cw, lag))[s2]
    print(f'centroid change over {lag*HOP/SR*1000:.0f} ms: std dry {dd.std():.1f} Hz, wet {dw.std():.1f} Hz (ratio {dw.std()/dd.std():.3f}), corr {np.corrcoef(dd, dw)[0,1]:.3f}')
fb = (bd - smooth(bd, 26)); fw = (bw - smooth(bw, 26))
print('fast band fluctuation (<300ms) std ratio wet/dry per band:', np.round(fw[sel].std(0) / fb[sel].std(0), 3))
# applied gain smoothness: G per 1/3 oct from wet/dry ratio
c = 150 * 2 ** (np.arange(0, 19) / 3); G = []
for f in c:
    s = (freqs >= f / 2**(1/6)) & (freqs < f * 2**(1/6)); G.append(10*np.log10((Pw[:, s].sum(1) + 1e-14) / (Pd[:, s].sum(1) + 1e-14)))
G = np.stack(G, 1); dG = np.diff(G, axis=0)[sel[1:] & sel[:-1]]
print(f'applied gain (1/3 oct): mean {G[sel].mean():+.2f} dB, abs mean {np.abs(G[sel]).mean():.2f}, max abs {np.abs(G[sel]).max():.2f}; frame-to-frame (11.6ms) diff std {dG.std():.3f} dB, p99 {np.percentile(np.abs(dG),99):.3f}')
print('   mean gain per 1/3 oct:', np.round(G[sel].mean(0), 2))
# pauses
q = lev < np.percentile(lev, 95) - 45
pq = q & np.roll(q, 3) & np.roll(q, -3)
if pq.sum() > 10:
    rd = 10*np.log10(Pd[pq].sum() + 1e-20); rw = 10*np.log10(Pw[pq].sum() + 1e-20)
    print(f'pause frames {pq.sum()} (dry level {lev[pq].mean():.1f} dBFS): wet-dry pause energy {rw - rd:+.2f} dB')

# synthetic moving-mic test
mv = moving_mic(dry)
wm, _ = render(mv, AMT, 'mv')
Pm, Pwm = stft_pow(mv), stft_pow(wm)
B = lambda P: bands(P)
inj = B(Pm) - B(Pd); res = B(Pwm) - B(Pw); res2 = B(Pwm) - B(Pd)
sm = sel.copy(); sm[:int(4 * SR / HOP)] = False
print('[moving mic] injected drift std per band (dB):        ', np.round(inj[sm].std(0), 2))
print('             residual (wet_moved - wet_dry) std:     ', np.round(res[sm].std(0), 2))
print('             residual (wet_moved - dry) std:         ', np.round(res2[sm].std(0), 2))
hi = 4; print(f'   4-8k band drift removed: {100*(1 - res[sm][:,hi].std()/inj[sm][:,hi].std()):.0f}% (vs wet_dry), {100*(1 - res2[sm][:,hi].std()/inj[sm][:,hi].std()):.0f}% (vs dry); 100-300: {100*(1 - res[sm][:,0].std()/inj[sm][:,0].std()):.0f}%')
# per 1/3-oct regression of residual on injected drift (fraction of drift remaining)
def third(P, f): s_ = (freqs >= f / 2**(1/6)) & (freqs < f * 2**(1/6)); return 10*np.log10(P[:, s_].sum(1) + 1e-14)
out = []
for f in (125, 160, 200, 3150, 5000, 6300, 8000, 10000):
    inj_f = third(Pm, f) - third(Pd, f); res_f = third(Pwm, f) - third(Pw, f)
    out.append(f'{f}Hz inj {inj_f[sm].std():.1f}dB remain {100*np.polyfit(inj_f[sm], res_f[sm], 1)[0]:.0f}%')
print('   per-band drift remaining (regression):', '; '.join(out))
for t0 in (4, 12):
    m2 = sm.copy(); m2[:int(t0 * SR / HOP)] = False
    print(f'   t>{t0}s: 4-8k remaining {100*np.polyfit(inj[m2][:,4], res[m2][:,4], 1)[0]:.0f}%, 8-12k {100*np.polyfit(inj[m2][:,5], res[m2][:,5], 1)[0]:.0f}%')
# (d) noise floor in pauses: add steady noise at about -62 dBFS RMS (pinkish)
rng = np.random.default_rng(0); nz = rng.standard_normal(dry.shape); nz = lfilter([0.05, 0.05], [1, -0.9], nz, axis=0)
nz *= 10 ** (-62 / 20) / nz.std(); xn = dry + nz
wn, _ = render(xn, AMT, 'noise'); Pn, Pwn = stft_pow(xn), stft_pow(wn)
levn = 10*np.log10(Pd.sum(1) + 1e-20); qq = levn < np.percentile(levn, 95) - 50   # pauses = where the clean vocal is silent
qq = qq & np.roll(qq, 4) & np.roll(qq, -4); qq[:int(3*SR/HOP)] = False
def rmsdb(v): return 10*np.log10(np.mean(v**2) + 1e-30)
print(f'(d) noise-floor pauses ({qq.sum()} frames): dry {10*np.log10(Pn[qq].sum()):.2f}, wet {10*np.log10(Pwn[qq].sum()):.2f} -> wet-dry {10*np.log10(Pwn[qq].sum()/Pn[qq].sum()):+.2f} dB;'
      f' HF>4k pause wet-dry {10*np.log10(Pwn[qq][:, freqs>4000].sum()/Pn[qq][:, freqs>4000].sum()):+.2f} dB')
# resonance tamer: static +8 dB, Q=6 peak at 2.5 kHz
def peak(fs, f0, g, Q):
    A = 10**(g/40); w = 2*np.pi*f0/fs; al = np.sin(w)/(2*Q); c = np.cos(w)
    b = np.array([1+al*A, -2*c, 1-al*A]); a = np.array([1+al/A, -2*c, 1-al/A]); return b/a[0], a/a[0]
b_, a_ = peak(SR, 2500, 8, 6); xr = lfilter(b_, a_, dry, axis=0)
wr, _ = render(xr, AMT, 'res'); Pr, Pwr = stft_pow(xr), stft_pow(wr)
g = lambda f: 10*np.log10(Pwr[sel][:, (freqs>f/1.06)&(freqs<f*1.06)].sum()/Pr[sel][:, (freqs>f/1.06)&(freqs<f*1.06)].sum())
print(f'(tamer) +8dB Q6 @2.5k: applied gain 1.6k {g(1600):+.2f}, 2.2k {g(2200):+.2f}, 2.5k {g(2500):+.2f}, 2.8k {g(2800):+.2f}, 4k {g(4000):+.2f} dB')
if '--wav' in sys.argv:
    sf.write(f'{TMP}/moved_dry.wav', mv, SR, subtype='PCM_24'); sf.write(f'{TMP}/moved_wet.wav', wm, SR, subtype='PCM_24')
