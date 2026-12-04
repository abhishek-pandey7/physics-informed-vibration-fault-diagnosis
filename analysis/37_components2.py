import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'src')
from genmodel import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); df,V=components('train'); z=np.load('cache/fit_train.npz'); f=df.rpm.values/60*(1+z['r'])
H=np.where((y==1)&(P[:,1]>.95))[0][:3000]
R=z['res'][H].astype(np.float32); w=np.hanning(2048); S=np.abs(np.fft.rfft(R*w,axis=1))**2; S/=np.median(S[:,120:400],1,keepdims=True)
# (1) fixed-frequency lines (Hz domain): median over healthy rows of the noise-normalised residual spectrum
med=np.median(S,0); top=np.argsort(-med[3:1020])[:12]+3; print('largest median residual bins (Hz: level, 1.0=noise):',{int(k):round(float(med[k]),2) for k in sorted(top)})
# (2) order domain on a fine grid: median residual level at orders 0.1..16 (removes integer/half orders that were fitted)
od=np.arange(.1,16,.05); Fq=np.round(od[None]*f[H][:,None]).astype(int); ok=Fq<1024; L=np.take_along_axis(S,np.clip(Fq,0,1024),1); L[~ok]=np.nan
mo=np.nanmedian(L,0); idx=np.argsort(-mo)[:10]; print('largest median residual levels by order:',{round(float(od[i]),2):round(float(mo[i]),2) for i in sorted(idx)})
# (3) tone second harmonic: for pumps/fans/conveyors with a detected tone at order k, residual+fitted amplitude at 2k vs noise
K=20; from feats import ORD; A=z['coef']; amp=np.hypot(A[:,:K],A[:,K:2*K]); oi={o:i for i,o in enumerate(ORD)}
sig=np.exp(V['n'])*np.where(df.sensor_mount=='motor_base',1.5,1.)*np.sqrt(2/N)
for T,ks in (('pump',(5,6,7)),('conveyor_motor',(4,5,6)),('fan',(4,5,6,7))):
    for k in ks:
        g=(y==1)&(P[:,1]>.95)&(V['ty']==T)&V['t_ok']
        tone_here=g&(amp[:,oi[k]]>np.max(np.stack([amp[:,oi[o]] for o in ks if o!=k]),0))
        if 2*k in oi and tone_here.sum()>50:
            z2=amp[tone_here,oi[2*k]]/sig[tone_here]; zr=amp[g&~tone_here,oi[2*k]]/sig[g&~tone_here]
            print(f'{T} tone at {k}X: amplitude at {2*k}X in noise units: median {np.median(z2):.2f} (machines with tone elsewhere {np.median(zr):.2f}), n={tone_here.sum()}')
