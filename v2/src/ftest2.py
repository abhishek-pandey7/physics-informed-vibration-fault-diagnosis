"""Like ftest.py but for fold-specific blocks (cache/{block}_{seed}_{fold}.parquet). Usage: ftest2.py block [seeds] [static_block]"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
df,y=load_y(); Z=base('train'); blk=sys.argv[1]; seeds=[int(s) for s in (sys.argv[2] if len(sys.argv)>2 else '0').split(',')]
if len(sys.argv)>3: Z=pd.concat([Z]+[pd.read_parquet(f'cache/{b}_train.parquet') for b in sys.argv[3].split(',')],axis=1)
P=np.zeros((len(y),5))
for s in seeds:
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')]+[pd.read_parquet(f'cache/{bb}_{s}_{f}.parquet') for bb in blk.split(',')],axis=1)
        for m in ('lgb7','et'): P[b]+=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],s)[0]/(2*len(seeds))
ref=(np.load('cache/scr_lgb7.npy')+np.load('cache/scr_et.npy'))/2 if seeds==[0] else np.load('cache/oof_final.npy')
tag='+'+blk+('+'+sys.argv[3] if len(sys.argv)>3 else '')
report(y,ref,'REF'); report(y,P,tag); paired(y,ref,P,'vs REF'); print(confusion_matrix(y,P.argmax(1))); np.save(f"cache/ft2_{tag[1:].replace(',','_').replace('+','_')}_{'_'.join(map(str,seeds))}.npy",P)
