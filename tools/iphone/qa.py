import numpy as np, subprocess, sys
sr=44100; DBG=sys.argv[1] if len(sys.argv)>1 else '0'
def load(p): return np.fromfile(p,np.float32).reshape(-1,2).astype(np.float64)
def run(inp,k,out='/tmp/qa.raw'):
    subprocess.run(['./render',inp,out,str(k),'512','0',DBG],check=True,capture_output=True); return load(out)
def fdb(x,n):
    m=np.mean(x**2,axis=1); c=len(m)//n; return 10*np.log10(m[:c*n].reshape(c,n).mean(1)+1e-20)
t=np.arange(6*sr)/sr; s=(10**(-15/20)*np.sqrt(2)*np.sin(2*np.pi*220*t)).astype(np.float32)  # -15 dBFS RMS
np.stack([s,s],1).astype(np.float32).tofile('/tmp/sine.raw')
dry=load('/tmp/in.raw'); fd=fdb(dry,4410); f20=fdb(dry,882)
def band(x,a,b,n=882):
    X=np.abs(np.fft.rfft(x.mean(1)[:len(x)//n*n].reshape(-1,n)*np.hanning(n),axis=1))**2; f=np.fft.rfftfreq(n,1/sr)
    return X[:,(f>=a)&(f<b)].sum(1), X.sum(1)
for k in [0.5,1.0]:
    o=run('/tmp/sine.raw',k); sl=10*np.log10(np.mean(o[-2*sr:]**2)); 
    o=run('/tmp/in.raw',k); fo=fdb(o,4410); d=fo-fd
    sung=fd>fd.max()-15; quiet=(fd>-55)&(fd<-35)&(fd<fd.max()-20)
    med=np.median(d[sung])
    # HF rel at loudness-matched: band 12-20k diff minus total diff
    e1,_=band(o,12000,20000); e0,_=band(dry[:len(o)],12000,20000)
    hf=10*np.log10(e1.sum()/e0.sum())-10*np.log10(np.mean(o**2)/np.mean(dry**2))
    s1,t1=band(o,5000,10000); s0,t0=band(dry[:len(o)],5000,10000); act=f20>f20.max()-30
    sib=(np.percentile(s1[act]/t1[act],99), np.percentile(s0[act]/t0[act],99))
    st=10*np.log10(np.mean(o[:int(.2*sr)]**2)/np.mean(dry[:int(.2*sr)]**2)+1e-20)
    print(f"k={k}: sine {sl:+.1f}dB(in -15) | sung100ms: med {med:+.1f} p1 {np.percentile(d[sung],1):+.1f} (rel {np.percentile(d[sung],1)-med:+.1f}) | quiet: med {np.median(d[quiet])-med:+.1f} max {np.max(d[quiet])-med:+.1f} (rel to sung) | HF12-20k {hf:+.1f} | sib99 {sib[0]:.3f} vs dry {sib[1]:.3f} | first200ms {st:+.1f}")
# sibilance in dB: p99 / p95 of 5-10 kHz band level on 20 ms frames (outputs are loudness-matched)
for k in [0.5,1.0]:
    o=run('/tmp/in.raw',k)
    s1,_=band(o,5000,10000); s0,_=band(dry[:len(o)],5000,10000)
    print(f"k={k}: sib 5-10k band p99 {10*np.log10(np.percentile(s1,99)/np.percentile(s0,99)):+.1f} dB, p95 {10*np.log10(np.percentile(s1,95)/np.percentile(s0,95)):+.1f} dB vs input")
