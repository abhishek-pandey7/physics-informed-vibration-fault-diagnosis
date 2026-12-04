import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from gencache import folds
df,y=load_y(); Z0=pd.read_parquet('cache/feat_train.parquet'); Kn=pd.read_parquet('cache/knock_train.parquet'); Z=pd.concat([Z0,Kn],axis=1); P=np.zeros((len(y),5)); fs=[]
for s in (0,1,2):
    p5=np.zeros((len(y),5))
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1); p5[b]=default_fit(X.iloc[a],y[a],s).predict_proba(X.iloc[b])
    fs.append(f1_score(y,p5.argmax(1),average='macro')); P+=p5/3; print(s,fs[-1],flush=True)
np.save('cache/oof_gk.npy',P); q=P.argmax(1); print('gen+knock',np.round(fs,5),'bagged %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum()); paired(y,np.load('cache/oof_gen.npy'),P,'vs gen'); paired(y,np.load('cache/oof_baseline.npy'),P,'vs baseline'); print(confusion_matrix(y,q))
