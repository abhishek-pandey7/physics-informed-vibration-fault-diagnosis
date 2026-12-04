"""3-seed confirmation of ExtraTrees settings, blended with 02's lgb7 (3-seed OOF), vs 02."""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *; from sklearn.ensemble import ExtraTreesClassifier
df,y=load_y(); Z=base('train'); L=np.load('cache/b_lgb7.npy'); ref=np.load('cache/oof_final.npy')
CFG={'leaf1':dict(min_samples_leaf=1,max_features=.3),'leaf1_mf5':dict(min_samples_leaf=1,max_features=.5),'leaf2_mf4':dict(min_samples_leaf=2,max_features=.4)}
for tag in sys.argv[1].split(','):
    T=time.time(); P=np.zeros((len(y),5))
    for s in (0,1,2):
        ck=f'cache/et3_{tag}_s{s}.npy'
        if os.path.exists(ck): P+=np.load(ck)/3; continue
        Ps=np.zeros((len(y),5))
        for f,(a,b) in enumerate(folds(y,s)):
            X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1)
            Ps[b]=ExtraTreesClassifier(500,n_jobs=6,random_state=s,**CFG[tag]).fit(X.iloc[a],y[a]).predict_proba(X.iloc[b]); del X
        np.save(ck,Ps); P+=Ps/3
    B=(L+P)/2; np.save(f'cache/et3_{tag}.npy',P); report(y,ref,'02'); report(y,B,f'lgb7 + ET {CFG[tag]} ({time.time()-T:.0f}s)'); paired(y,ref,B,'vs 02'); print(confusion_matrix(y,B.argmax(1)),flush=True)
