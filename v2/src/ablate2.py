import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
df,y=load_y(); Z=base('train'); ref=np.load('cache/oof_final.npy'); report(y,ref,'REF (submission 02)'); P=np.zeros((len(y),5))
for s in (0,1,2):
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet'),pd.read_parquet(f'cache/mis_{s}_{f}.parquet')],axis=1)
        for m in ('lgb7','et'): P[b]+=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],s)[0]/6
report(y,P,'plus misalignment likelihood'); paired(y,ref,P,'vs REF'); print(confusion_matrix(y,P.argmax(1))); np.save('cache/ab_mis.npy',P)
