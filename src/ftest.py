"""Quick feature test: lgb7+et, seed-0 folds, vs the same models without the new block. Usage: ftest.py block1[,block2] [seeds]"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
df,y=load_y(); Z=base('train'); add=pd.concat([pd.read_parquet(f'cache/{b}_train.parquet') for b in sys.argv[1].split(',')],axis=1); Z=pd.concat([Z,add],axis=1)
seeds=[int(s) for s in (sys.argv[2] if len(sys.argv)>2 else '0').split(',')]
P=np.zeros((len(y),5))
for s in seeds:
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1)
        for m in ('lgb7','et'): P[b]+=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],s)[0]/(2*len(seeds))
ref=(np.load('cache/scr_lgb7.npy')+np.load('cache/scr_et.npy'))/2 if seeds==[0] else np.load('cache/oof_final.npy')
report(y,ref,'REF'); report(y,P,'+'+sys.argv[1]); paired(y,ref,P,'vs REF'); print(confusion_matrix(y,P.argmax(1))); np.save(f"cache/ft_{sys.argv[1].replace(',','_')}_{'_'.join(map(str,seeds))}.npy",P)
