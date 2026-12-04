import sys, numpy as np, pandas as pd
from scipy import stats
D=sys.argv[1]; OUT=sys.argv[2]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X=np.load(f'{D}/train_vibration.npy').astype(np.float32); Xt=np.load(f'{D}/test_vibration.npy').astype(np.float32)
tr=pd.read_csv(f'{D}/train_machines.csv', keep_default_na=False); te=pd.read_csv(f'{D}/test_machines.csv', keep_default_na=False)
w=np.hanning(2048); 
def amp(A): return np.abs(np.fft.rfft((A-A.mean(1,keepdims=True))*w,axis=1))*2/w.sum()
S=amp(X); St=amp(Xt)
# shift tests on log band energies
print('signal shift (KS) tr vs te:')
for a,b in [(1,10),(10,20),(20,60),(60,150),(150,400),(400,700),(700,1024)]:
    p=np.log((S[:,a:b]**2).sum(1)+1e-12); q=np.log((St[:,a:b]**2).sum(1)+1e-12)
    print(a,b,round(p.mean(),3),round(q.mean(),3),round(p.std(),3),round(q.std(),3),'p=%.4f'%stats.ks_2samp(p,q).pvalue)
# raw-Hz median spectra per class
labs=sorted(tr.label.unique())
fig,ax=plt.subplots(2,1,figsize=(18,12))
for l in labs: ax[0].semilogy(np.median(S[(tr.label==l).values],0),lw=.8,label=l)
ax[0].legend(); ax[0].set_title('median amp spectrum vs Hz'); ax[0].set_xticks(range(0,1025,50))
# order spectra
orders=np.arange(0.1,14,0.02); 
def order(S,rpm):
    f1=rpm/60; out=np.zeros((len(S),len(orders)),np.float32)
    for i in range(len(S)): out[i]=np.interp(orders*f1[i],np.arange(1025),S[i],right=np.nan)
    return out
O=order(S,tr.rpm.values.astype(float))
for l in labs: ax[1].semilogy(orders,np.nanmean(O[(tr.label==l).values],0),lw=.9,label=l)
ax[1].legend(); ax[1].set_xticks(np.arange(0,14.1,.5)); ax[1].grid(alpha=.3); ax[1].set_title('mean amp vs order')
plt.tight_layout(); plt.savefig(f'{OUT}/classes.png',dpi=60); plt.close()
fig,ax=plt.subplots(4,1,figsize=(18,18))
for a,ty in zip(ax,['pump','fan','compressor','conveyor_motor']):
    for l in labs: a.semilogy(orders,np.nanmean(O[((tr.label==l)&(tr.machine_type==ty)).values],0),lw=.9,label=l)
    a.set_title(ty); a.set_xticks(np.arange(0,14.1,.5)); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig(f'{OUT}/types.png',dpi=55)
