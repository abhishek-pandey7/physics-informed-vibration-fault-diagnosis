import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
df,y=load_y(); Z0=base('train',kn=False); ZK=base('train'); Z2=pd.concat([ZK,pd.read_parquet('cache/knock2_train.parquet')],axis=1)
MS=('lgb7','et'); ref=(np.load('cache/b_lgb7.npy')+np.load('cache/b_et.npy'))/2; report(y,ref,'REF gen+knock')
def run(Z,tag,clean=False):
    P=np.zeros((len(y),5)); nrm=0
    for s in (0,1,2):
        for f,(a,b) in enumerate(folds(y,s)):
            X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1); keep=a
            if clean:                                               # inner out-of-fold on the TRAINING rows only
                ip=np.zeros((len(a),5))
                for u,v in StratifiedKFold(4,shuffle=True,random_state=9).split(a,y[a]): ip[v]=m_lgb(X.iloc[a[u]],y[a[u]],[X.iloc[a[v]]],s)[0]
                bad=ip[np.arange(len(a)),y[a]]<.03; keep=a[~bad]; nrm+=bad.sum()
            for m in MS: P[b]+=MODELS[m](X.iloc[keep],y[keep],[X.iloc[b]],s)[0]/6
    report(y,P,tag+(f' (removed {nrm/15:.0f}/fold)' if clean else '')); paired(y,ref,P,'vs REF'); np.save('cache/ab_'+tag.replace(' ','_')+'.npy',P)
run(Z0,'no knock'); run(ZK,'cleaned labels',True); run(Z2,'plus knock2')
