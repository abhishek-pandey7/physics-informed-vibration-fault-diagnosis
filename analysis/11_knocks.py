import sys, numpy as np, pandas as pd, torch
sys.path.insert(0,sys.argv[2]); from physfit import *
D,OUT=sys.argv[1],sys.argv[3]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P2.npy'); br=pd.read_csv(f'{D}/bearings.csv').set_index('bearing_model')
z=np.load(f'{OUT}/fit_train.npz'); Rn=z['res'].astype(np.float32); f1=df.rpm.values/60*(1+z['r']); c=z['c']
tt=np.arange(N)/2048-.5; lab=df.label.values
b=(lab=='bearing_fault'); good=b&(P[:,0]>.95)
fs=np.fft.rfftfreq(N,1/2048)
S=np.abs(np.fft.rfft(Rn,axis=1))**2
# which fault type: order-tracked envelope peak (squared envelope of 450-1000 band)
H=np.zeros((len(Rn),N),np.complex64); F=np.fft.fft(Rn,axis=1); H[:,430:1010]=2*F[:,430:1010]; e2=np.abs(np.fft.ifft(H,axis=1))**2
e2/=e2.mean(1,keepdims=True)
th=f1[:,None]*(tt+.5*c[:,None]*tt**2)
B=br.loc[df.bearing_model].values
def eo(o): return np.abs((e2*np.exp(-2j*np.pi*o[:,None]*th)).mean(1))*2
h={q:[eo(k*o) for k in (1,2,3,4,5)] for q,o in {'o':B[:,0],'i':B[:,1],'b':2*B[:,2]}.items()}
sc=np.stack([np.sqrt(sum(v**2 for v in h[q])) for q in 'oib'],1); typ=sc.argmax(1)
print('fault type split among confident bearing faults (o,i,b):',np.bincount(typ[good],minlength=3)/good.sum())
srt=np.sort(sc,1); print('best/2nd type score ratio pctl',np.percentile((srt[:,2]/srt[:,1])[good],[5,25,50,75]).round(2))
for q in range(3):
    m=good&(typ==q); print('oib'[q],'mean envelope harmonic strengths k=1..5',[round(float(np.mean(h['oib'[q]][k][m])),3) for k in range(5)])
print('healthy chance level: score by type', np.percentile(sc[(lab=='healthy')&(P[:,1]>.95)].max(1),[50,95,99]).round(3),' bearing (conf):',np.percentile(sc[good].max(1),[1,5,25,50]).round(3))
hard=b&(P[:,0]<.5); print('bearing rows predicted otherwise',hard.sum(),'score pctl',np.percentile(sc[hard].max(1),[5,25,50,75,95]).round(3))
# resonance peak freq: smooth spectrum 
ker=np.hanning(41);ker/=ker.sum(); SS=np.array([np.convolve(s,ker,'same') for s in S[good]]); fr=fs[300+SS[:,300:1010].argmax(1)]; print('resonance Hz pctl',np.percentile(fr,[1,5,25,50,75,95,99]))
# half-power width
wdt=[]
for s,f in zip(SS,fr):
    k=int(f); fl=np.median(s[150:350]); half=fl+(s[k]-fl)/2; l=k
    while l>0 and s[l]>half: l-=1
    r=k
    while r<1023 and s[r]>half: r+=1
    wdt.append(r-l)
print('half-power width Hz',np.percentile(wdt,[10,25,50,75,90]))
# plot waveforms: 4 strong
fig,ax=plt.subplots(6,2,figsize=(22,18))
idx=np.where(good)[0]; kur=((Rn[idx]/Rn[idx].std(1,keepdims=True))**4).mean(1); idx=idx[np.argsort(-kur)][[5,60,300,600,1200,2000]]
for a,i in zip(ax,idx):
    a[0].plot(Rn[i][:700],lw=.8); o=[B[i,0],B[i,1],2*B[i,2]][typ[i]]; per=2048/(o*f1[i]); a[0].set_title(f'{df.id[i]} type={"oib"[typ[i]]} period={per:.1f} samples')
    od=np.arange(.1,20,.01); E=np.abs(np.exp(-2j*np.pi*np.outer(od,th[i]))@(e2[i]-1))/N*2; a[1].plot(od,E,lw=.8)
    for k in range(1,4): a[1].axvline(k*o,color='r',ls=':')
plt.tight_layout(); plt.savefig(f'{OUT}/knocks.png',dpi=45)
