import numpy as np,subprocess
L=lambda p: np.fromfile(p,np.float32).reshape(-1,2).astype(float)
d=L('/tmp/in.raw')
for k in ['0.5','1']:
    subprocess.run(['./render','/tmp/in.raw','/tmp/q.raw',k],capture_output=True); o=L('/tmp/q.raw'); n=2205
    f=lambda x: 10*np.log10(np.mean(x[:30*n]**2,1).reshape(30,n).mean(1)+1e-20)
    fd=f(d); fo=f(o); print(k,'0-1.5s 50ms out-in dB (dry>-40):',' '.join(f"{a-b:+.0f}" if b>-40 else '.' for a,b in zip(fo,fd)))
