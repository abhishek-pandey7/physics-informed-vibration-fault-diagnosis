import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
D,OUT=sys.argv[1],sys.argv[2]
df=pd.read_csv(f'{D}/train_machines.csv'); F=pd.read_pickle(f'{OUT}/F.pkl'); G=pd.read_pickle(f'{OUT}/G.pkl'); C=pd.read_pickle(f'{OUT}/C.pkl')
C=C[[c for c in C if c.startswith('comb')]]
L=sorted(df.label.unique()); y=df.label.map({l:i for i,l in enumerate(L)}).values
sets={'base':F,'base+ratios':pd.concat([F,G],axis=1),'base+ratios+comb':pd.concat([F,G,C],axis=1)}
PP={}
for nm,Z in sets.items():
    fs=[];P=np.zeros((len(y),5))
    for s in range(3):
        p=np.zeros((len(y),5))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Z,y):
            m=lgb.LGBMClassifier(n_estimators=350,learning_rate=.04,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.25,reg_lambda=5,n_jobs=8,verbose=-1,random_state=s)
            m.fit(Z.iloc[a],y[a]); p[b]=m.predict_proba(Z.iloc[b])
        fs.append(f1_score(y,p.argmax(1),average='macro')); P+=p/3
    q=P.argmax(1); PP[nm]=P; print(nm,'per-seed F1',np.round(fs,5),'bagged F1 %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum(),flush=True)
P=PP['base+ratios+comb']; np.save(f'{OUT}/P3.npy',P); q=P.argmax(1); print(L);print(confusion_matrix(y,q))
# Noise-corrected estimate: simulate "true" labels: a row is label-noise if model is >99% sure of another class
for th in (.9,.95,.98,.99):
    c=(q!=y)&(P.max(1)>th); yy=np.where(c,q,y); print('threshold',th,'presumed mislabels',c.sum(),'(%.2f%%)'%(100*c.mean()),'F1 after removing them %.5f'%f1_score(yy,q,average='macro'))
c=(q!=y)&(P.max(1)>.95); print(pd.crosstab(df.label[c],pd.Series([L[k] for k in q[c]],index=df.index[c],name='model')))
# expected F1 on clean labels from calibrated probs (Bayes-self-consistent)
print('mean max prob (expected accuracy if calibrated) %.5f'%P.max(1).mean())
