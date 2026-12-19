import numpy as np, sys
from scipy.signal import lfilter, stft
sr=44100
def load(p): return np.fromfile(p,dtype=np.float32).reshape(-1,2).astype(np.float64)
def kw(x):
    # BS.1770 K-weighting @44.1k (approx via RBJ like formulas)
    import math
    def shelf(f,g,q):
        A=10**(g/40); w=2*math.pi*f/sr; c=math.cos(w); s=math.sin(w); a=s/(2*q)
        b=[A*((A+1)+(A-1)*c+2*math.sqrt(A)*a), -2*A*((A-1)+(A+1)*c), A*((A+1)+(A-1)*c-2*math.sqrt(A)*a)]
        aa=[(A+1)-(A-1)*c+2*math.sqrt(A)*a, 2*((A-1)-(A+1)*c), (A+1)-(A-1)*c-2*math.sqrt(A)*a]
        return b,aa
    def hp(f,q):
        w=2*math.pi*f/sr; c=math.cos(w); a=math.sin(w)/(2*q)
        return [(1+c)/2,-(1+c),(1+c)/2],[1+a,-2*c,1-a]
    b,a=shelf(1681.97,4.0,0.7071); y=lfilter(b,a,x,axis=0)
    b,a=hp(38.13,0.5003); return lfilter(b,a,y,axis=0)
def lufs(x):
    y=kw(x); blk=int(0.4*sr); hop=int(0.1*sr); ls=[]
    for i in range(0,len(y)-blk,hop):
        ms=np.mean(np.sum(y[i:i+blk]**2,axis=1)); ls.append(-0.691+10*np.log10(ms+1e-20))
    ls=np.array(ls); g=ls[ls>-70]; rel=10*np.log10(np.mean(10**(g/10)))-10
    g=g[g>rel]; return 10*np.log10(np.mean(10**(g/10)))
def rms300(x):
    m=np.mean(x**2,axis=1); n=int(0.3*sr); h=int(0.05*sr)
    return np.array([10*np.log10(np.mean(m[i:i+n])+1e-20) for i in range(0,len(m)-n,h)])
dry=load('/tmp/in.raw')
rd=rms300(dry); sung=rd>np.max(rd)-25; pause=rd<np.max(rd)-40
def flux(x):
    f,t,Z=stft(x.mean(1),sr,nperseg=1024,noverlap=768); M=20*np.log10(np.abs(Z)+1e-9)
    band=(f>2000)&(f<8000); A=M[band]; act=np.max(M,axis=0)>np.max(M)-45
    d=np.diff(A,axis=1)[:,act[1:]]
    return np.mean(np.abs(d))
def crest(x):
    x=x[3*sr:]
    return 20*np.log10(np.max(np.abs(x))/np.sqrt(np.mean(x**2)))
print("file           LUFS   dLU   range5-95 sung  pauseRise  flux2-8k(dB)  crest  peak")
L0=lufs(dry)
for p in ['/tmp/in.raw']+sys.argv[1:]:
    x=load(p); n=min(len(x),len(dry)); x=x[:n]
    r=rms300(x); m=min(len(r),len(rd)); r=r[:m]
    s=sung[:m]; q=pause[:m]
    rng=np.percentile(r[s],95)-np.percentile(r[s],5)
    pr=np.median(r[q]-np.median(r[s]))-np.median(rd[:m][q]-np.median(rd[:m][s])) if q.any() else float('nan')
    print(f"{p[-14:]:14s} {lufs(x):6.2f} {lufs(x)-L0:+5.2f}  {rng:6.2f}     {pr:+6.2f}     {flux(x):6.2f}      {crest(x):5.2f} {20*np.log10(np.max(np.abs(x))):6.2f}")
