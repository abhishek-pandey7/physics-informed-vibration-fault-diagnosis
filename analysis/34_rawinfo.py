import sys; sys.path.insert(0,'src')
from common import *
from sklearn.metrics import roc_auc_score
df,y=load_y(); z=np.load('cache/fit_train.npz'); f=df.rpm.values/60*(1+z['r'])
pair=np.where((y==1)|(y==2))[0]; yp=(y[pair]==2).astype(int)
R=z['res'][pair].astype(np.float32); w=np.hanning(2048); S=np.abs(np.fft.rfft(R*w,axis=1))**2
fl=np.median(S[:,120:400],1,keepdims=True); S=S/fl                                  # residual PSD in noise units
# (a) whole residual spectrum, 1-Hz bins up to 1024 Hz, grouped into 8-Hz bands
A=np.log(S[:,:1024].reshape(len(pair),128,8).mean(2))
# (b) residual around 1X in the order domain: bins at 1X +-0..12 Hz (the 1X line itself was removed by the fit)
k1=np.round(f[pair]).astype(int); off=np.arange(-12,13); B=np.log(np.take_along_axis(S,np.clip(k1[:,None]+off[None],0,1024),1)+1e-3)
C=pd.read_parquet('cache/feat_train.parquet')[['ty','mb','load_pct','rpm']].iloc[pair].values
for nm,X in (('whole residual spectrum (128 bands)',A),('residual within +-12 Hz of 1X',B),('both + type/mount/load/rpm',np.hstack([A,B,C]))):
    p=np.zeros(len(pair))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,yp):
        p[b]=lgb.LGBMClassifier(n_estimators=300,learning_rate=.03,num_leaves=15,min_child_samples=50,colsample_bytree=.5,verbose=-1,n_jobs=6).fit(X[a],yp[a]).predict_proba(X[b])[:,1]
    print(f'healthy vs imbalance from {nm}: AUC {roc_auc_score(yp,p):.4f}  (0.5 = no information)',flush=True)
