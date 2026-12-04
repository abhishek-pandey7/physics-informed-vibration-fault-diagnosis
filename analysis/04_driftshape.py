import sys, numpy as np, pandas as pd
D=sys.argv[1]; OUT=sys.argv[2]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X=np.load(f'{D}/train_vibration.npy').astype(np.float32); tr=pd.read_csv(f'{D}/train_machines.csv'); N=2048
f0=tr.rpm.values/60
# fast speeds (>52Hz) & strong 1X -> finest phase resolution, FFT-domain analytic bandpass +-12Hz
std=X.std(1)
idx=np.where((tr.label=='imbalance')&(f0>53)&(std>np.quantile(std[tr.label=='imbalance'],.5)))[0][:400]
F=np.fft.fft(X[idx],axis=1); fr=np.fft.fftfreq(N,1/2048)
t=np.arange(N)/2048
IF=[]
for j,i in enumerate(idx):
    m=np.exp(-.5*((fr-f0[i])/5.0)**2)
    z=np.fft.ifft(F[j]*m)*np.exp(-2j*np.pi*f0[i]*t)
    ph=np.unwrap(np.angle(z)); IF.append(np.gradient(ph,t)/2/np.pi/f0[i]*100)
IF=np.array(IF)[:,200:-200]
IFd=IF-IF.mean(1,keepdims=True)
print('within-record speed dev % std',np.percentile(IFd.std(1),[5,25,50,75,95]).round(3))
# PCA of the instantaneous frequency shapes
U,s,Vt=np.linalg.svd(IFd,full_matrices=False); print('PCA var explained',(s**2/(s**2).sum())[:8].round(3))
fig,ax=plt.subplots(2,3,figsize=(16,8)); 
for k in range(3): ax[0,k].plot(t[200:-200],Vt[k]); ax[0,k].set_title(f'PC{k+1}')
ax[1,0].plot(t[200:-200],IF[:12].T,lw=.8); ax[1,0].set_title('inst speed err % (12 records)')
ax[1,1].hist(IF.mean(1),50); ax[1,1].set_title('mean speed err %')
p=np.abs(np.fft.rfft(IFd*np.hanning(IFd.shape[1]),axis=1)).mean(0); ax[1,2].semilogy(np.arange(len(p))*2048/IFd.shape[1],p); ax[1,2].set_xlim(0,12); ax[1,2].set_title('spectrum of speed modulation')
plt.tight_layout(); plt.savefig(f'{OUT}/drift.png',dpi=60)
print('mean err std %',IF.mean(1).std())
