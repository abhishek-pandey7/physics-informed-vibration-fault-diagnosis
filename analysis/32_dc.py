import sys; sys.path.insert(0,'src')
from genmodel import *
from sklearn.metrics import roc_auc_score
_,y=load_y(); P=np.load('cache/oof_final.npy'); q=P.argmax(1); df,V=components('train')
z=np.load('cache/fit_train.npz'); dc=z['coef'][:,-1]; a1=np.exp(V['l1']); m=np.where(df.sensor_mount=='motor_base',1.5,1.); sig=np.exp(V['n'])*m
H=(y==1)&(P[:,1]>.9); I=(y==2)&(P[:,2]>.9)
r=dc/a1; print('healthy DC/1X pct 0.5/5/25/50/75/95/99.5:',np.quantile(r[H],[.005,.05,.25,.5,.75,.95,.995]).round(4))
print('DC measurement noise / 1X (sigma/sqrt(N)) median: %.4f'%np.median((sig/np.sqrt(N)/a1)[H]))
print('imbalance DC/1X pct:',np.quantile(r[I],[.005,.05,.25,.5,.75,.95,.995]).round(4))
print('corr(|DC|/1X, noise/1X) healthy: %.3f'%np.corrcoef(np.abs(r[H]),(sig/a1)[H])[0,1])
# bearing: DC in units of its own measurement noise
zdc=dc/(sig/np.sqrt(N)); fb=(y==0)&(q==1); hh=(y==1)&(q==1)
print('DC z-score: healthy pct 1/50/99',np.quantile(zdc[H],[.01,.5,.99]).round(2),'| clear bearing median %.1f'%np.median(zdc[(y==0)&(P[:,0]>.95)]),'| missed bearing values:',np.sort(zdc[fb]).round(1)[:20])
yy=np.r_[np.zeros(hh.sum()),np.ones(fb.sum())]; print('AUC missed-bearing vs healthy-predicted healthy: -DC z %.3f'%roc_auc_score(yy,-np.r_[zdc[hh],zdc[fb]]))
mi=(y==2)&(q==1); fa=(y==1)&(q==2); print('|DC|/1X: imbalance called healthy median %.4f | healthy called imbalance %.4f | healthy %.4f | imbalance %.4f'%(np.median(np.abs(r[mi])),np.median(np.abs(r[fa])),np.median(np.abs(r[H])),np.median(np.abs(r[I]))))
