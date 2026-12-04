"""MiniRocket probe: random-convolution features on (a) the raw waveform and (b) the signal resampled to 64 samples per shaft
revolution (first 11 revolutions). Each series z-normalised. Transforms are label-free."""
import os, sys, time, gc, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from aeon.transformations.collection.convolution_based import MiniRocket
def order_resample(X,f1,c,revs=11,spr=64):
    t=np.arange(2048)/2048-.5; out=np.zeros((len(X),revs*spr),np.float32)
    for i in range(len(X)):
        th=f1[i]*(t+.5*c[i]*t**2); th=th-th[0]; g=np.arange(revs*spr)/spr; out[i]=np.interp(g,th,X[i])
    return out
def zn(X): X=X-X.mean(1,keepdims=True); return (X/(X.std(1,keepdims=True)+1e-9)).astype(np.float32)
if __name__=='__main__':
    for nm in ('train','test'):
        X=np.load(f'data/{nm}_vibration.npy').astype(np.float32); df=pd.read_csv(f'data/{nm}_machines.csv'); z=np.load(f'cache/fit_{nm}.npz')
        O=zn(order_resample(X,df.rpm.values/60*(1+z['r']),z['c'])); R=zn(X); del X; gc.collect()
        for tag,A in (('raw',R),('ord',O)):
            T=time.time()
            if nm=='train': mr=MiniRocket(n_kernels=4032,n_jobs=6,random_state=0).fit(A[np.random.default_rng(0).choice(len(A),4000,replace=False),None,:]); globals()['MR_'+tag]=mr
            F=np.asarray(globals()['MR_'+tag].transform(A[:,None,:]),dtype=np.float16); np.save(f'cache/rocket_{tag}_{nm}.npy',F); print(nm,tag,F.shape,f'{time.time()-T:.0f}s',flush=True); del F; gc.collect()
