import sys; sys.path.insert(0,'src')
from common import *
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
df,y=load_y(); P=np.load('cache/oof_final.npy'); q0=P.argmax(1); f0,eps,n0=clean_f1(y,q0)
print(f'REF argmax: clean F1 {f0:.4f} real errors {n0:.0f}')
# 3) narrow-band impulsiveness for faint bearing faults: spectral kurtosis (kurtogram idea) and narrow resonance bump
z=np.load('cache/fit_train.npz'); R=z['res'].astype(np.float32)
hard=(y==0)&(P[:,0]<.9)&(P[:,3]<.5); hl=(y==1)&(P[:,0]<.9); rows=np.where(hard|hl)[0]; yy=hard[rows]
feat={}
for nps in (32,64,128):
    f,_,Z=signal.stft(R[rows],fs=2048,nperseg=nps,noverlap=nps//2,axis=-1); a=np.abs(Z)**2; sk=(a**2).mean(-1)/(a.mean(-1)**2)-2; band=(f>=440)&(f<=1000)
    feat[f'SK max, {nps}-sample window']=sk[:,band].max(1)
fs,S=signal.welch(R[rows],fs=2048,nperseg=256,axis=-1); base_=np.median(S[:,(fs>=120)&(fs<=400)],1,keepdims=True); band=(fs>=440)&(fs<=1000)
feat['narrow resonance bump (8 Hz bins)']=(S[:,band]/base_).max(1)
Pr=np.log((P[rows,0]+1e-5)/(P[rows,1]+1e-5))
def errs(X): p=cross_val_predict(LogisticRegression(C=1,max_iter=500),X,yy,cv=StratifiedKFold(10,shuffle=True,random_state=1),method='predict_proba')[:,1]; return int(((p>.5)!=yy).sum())
print(f'faint bearing rows {yy.sum()} vs {(~yy).sum()} healthy-looking | current model alone: AUC {roc_auc_score(yy,Pr):.3f}, errors {errs(Pr[:,None])}')
for k,v in feat.items(): print(f'  {k}: AUC alone {roc_auc_score(yy,v):.3f}; current model + it: errors {errs(np.c_[Pr,np.log(v+2 if k.startswith('SK') else v)])}')
