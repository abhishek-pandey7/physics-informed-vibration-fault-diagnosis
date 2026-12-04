"""Raw signals -> cached features. Usage: python src/build.py [data_dir] [cache_dir]"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from physfit import *
from feats import features, ORD
from ratiofeats import ratio_feats
from comb import comb_feats
D=sys.argv[1] if len(sys.argv)>1 else 'data'; OUT=sys.argv[2] if len(sys.argv)>2 else 'cache'
for nm in ('train','test'):
    X=torch.tensor(np.load(f'{D}/{nm}_vibration.npy').astype(np.float32),device=dev); df=pd.read_csv(f'{D}/{nm}_machines.csv')
    f0=torch.tensor(df.rpm.values/60,device=dev,dtype=torch.float32); r,c=fit_speed(X,f0); A=[];RES=[]
    for s in range(0,len(X),256):
        j=slice(s,s+256); B=basis(f0[j],r[j],c[j],ORD); co=lsq(X[j],B); A.append(co); RES.append(X[j]-(co[:,None]@B)[:,0])
    np.savez(f'{OUT}/fit_{nm}.npz',r=r.cpu().numpy(),c=c.cpu().numpy(),coef=torch.cat(A).cpu().numpy(),res=torch.cat(RES).half().cpu().numpy())
    F,_=features(D,OUT,nm); G=ratio_feats(OUT,nm,df,F); C=comb_feats(D,OUT,nm)
    Z=pd.concat([F,G,C],axis=1); assert np.isfinite(Z.values).all(), Z.columns[~np.isfinite(Z.values).all(0)]
    Z.to_parquet(f'{OUT}/feat_{nm}.parquet'); print(nm,Z.shape,flush=True)
