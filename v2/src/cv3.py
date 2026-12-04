"""3-seed CV of lgb7+et with optional extra blocks; compares with submission 02 (../cache/oof_final.npy).
Usage: cv3.py TAG [static_blocks] [fold_blocks]   (blocks read from ./cache, fold blocks from ../cache if not local)"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
tag=sys.argv[1]; st=[b for b in (sys.argv[2] if len(sys.argv)>2 else '').split(',') if b]; fb=[b for b in (sys.argv[3] if len(sys.argv)>3 else '').split(',') if b]
IN_V2=os.path.basename(os.getcwd())=='v2'
def rd(p): return pd.read_parquet(p if os.path.exists(p) else '../'+p)
from sklearn.ensemble import ExtraTreesClassifier
def m_et_lean(X,y,Xs,s): m=ExtraTreesClassifier(500,min_samples_leaf=3,max_features=.3,n_jobs=6,random_state=s).fit(X,y); return [m.predict_proba(q) for q in Xs]
MODELS['et']=m_et_lean
df,y=load_y(); Z=pd.concat([base('train')]+[rd(f'cache/{b}_train.parquet') for b in st],axis=1); P=np.zeros((len(y),5))
for s in (0,1,2):
    ck=f'cache/cv3_{tag}_seed{s}.npy'
    if os.path.exists(ck): P+=np.load(ck); print('seed',s,'loaded from checkpoint',flush=True); continue
    Ps=np.zeros((len(y),5))
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')]+[rd(f'cache/{bb}_{s}_{f}.parquet') for bb in fb],axis=1)
        for m in ('lgb7','et'): Ps[b]+=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],s)[0]/6
        del X
    np.save(ck,Ps); P+=Ps; print('seed',s,'done',flush=True)
ref=np.load(('../' if IN_V2 else '')+'cache/oof_final.npy'); report(y,ref,'02'); report(y,P,tag); paired(y,ref,P,tag+' vs 02'); print(confusion_matrix(y,P.argmax(1))); np.save(f'cache/cv3_{tag}.npy',P)
