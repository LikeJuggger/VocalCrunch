import numpy as np,sys
from scipy.signal import stft
sr=44100
L=lambda p: np.fromfile(p,np.float32).reshape(-1,2).astype(float)
d=L('/tmp/in.raw')
bands=[(60,150),(150,400),(400,1000),(1000,2500),(2500,5000),(5000,9000),(9000,14000),(14000,20000)]
print('bands:',bands)
for p in sys.argv[1:]:
    x=L(p)[:len(d)]
    r=[]
    for n in (256,1024):
        f,t,Z=stft(x.mean(1),sr,nperseg=n,noverlap=3*n//4); f,t,Z0=stft(d.mean(1),sr,nperseg=n,noverlap=3*n//4)
        M=20*np.log10(np.abs(Z)+1e-9); M0=20*np.log10(np.abs(Z0)+1e-9); act=np.max(M0,0)>np.max(M0)-40
        band=(f>2000)&(f<8000); dd=np.diff(M[band],axis=1)[:,act[1:]&act[:-1]]; dd0=np.diff(M0[band],axis=1)[:,act[1:]&act[:-1]]
        r.append(f"N{n} flux {np.mean(np.abs(dd)):.2f} (dry {np.mean(np.abs(dd0)):.2f}) var {np.var(dd):.0f} (dry {np.var(dd0):.0f})")
    S=np.abs(Z)**2; S0=np.abs(Z0)**2; tot=10*np.log10(S.sum()/S0.sum())
    e=[10*np.log10(S[(f>=a)&(f<b)].sum()/S0[(f>=a)&(f<b)].sum())-tot for a,b in bands]
    print(p[-10:],' | '.join(r)); print('   band dB rel:',' '.join(f"{v:+.1f}" for v in e))
