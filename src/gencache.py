"""Fold-safe generative features: densities fitted on each fold's training rows only. Also an all-train version for test."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *
def folds(y,s): return list(StratifiedKFold(5,shuffle=True,random_state=s).split(y,y))
if __name__=='__main__':
    df,V=components('train'); _,Vt=components('test'); _,y=load_y(); Z=pd.read_parquet('cache/feat_train.parquet'); T=pd.read_parquet('cache/feat_test.parquet')
    for s in (0,1,2):
        for f,(a,b) in enumerate(folds(y,s)):
            tr=np.zeros(len(y),bool); tr[a]=True; M=fit(V,y,tr); ps=em_sev(loglik(M,V)[tr&(y==2)]); gen_feats(M,ps,V,Z).astype('float32').to_parquet(f'cache/gen_{s}_{f}.parquet')
        print(s,flush=True)
    tr=np.ones(len(y),bool); M=fit(V,y,tr); ps=em_sev(loglik(M,V)[y==2]); gen_feats(M,ps,V,Z).to_parquet('cache/gen_full_train.parquet'); gen_feats(M,ps,Vt,T).to_parquet('cache/gen_full_test.parquet')
