"""v2: recompute harmonic/hum amplitudes with colliding hum lines merged; reuse speed fit, residual and knock features."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from physfit import *; from feats import features, ORD; from ratiofeats import ratio_feats
for nm in ('train','test'):
    z=np.load(f'../cache/fit_{nm}.npz'); X=torch.tensor(np.load(f'data/{nm}_vibration.npy').astype(np.float32),device=dev); df=pd.read_csv(f'data/{nm}_machines.csv')
    f0=torch.tensor(df.rpm.values/60,device=dev,dtype=torch.float32); r=torch.tensor(z['r'],device=dev); c=torch.tensor(z['c'],device=dev); A=[]
    for s in range(0,len(X),256):
        j=slice(s,s+256); A.append(lsq(X[j],basis(f0[j],r[j],c[j],ORD)))
    A=torch.cat(A).cpu().numpy(); np.savez(f'cache/fit_{nm}.npz',r=z['r'],c=z['c'],coef=A,res=z['res'])
    K=len(ORD); merged=(np.abs(A[:,2*K:2*K+4]).sum(1)==0).mean(); 
    F,_=features('data','cache',nm); G=ratio_feats('cache',nm,df,F); old=pd.read_parquet(f'cache/feat_{nm}.parquet'); C=old[[k for k in old if k.startswith('comb')]]
    Z=pd.concat([F,G,C],axis=1)[old.columns]; Z.to_parquet(f'cache/feat_{nm}.parquet')
    d=(np.abs(Z.values-old.values)>1e-4).any(1); print(nm,'rows with both hum lines dropped %.3f, rows whose features changed %.3f'%(merged,d.mean()),flush=True)
