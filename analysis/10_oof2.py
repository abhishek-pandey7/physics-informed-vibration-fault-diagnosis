import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,sys.argv[2]); from ratiofeats import *
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
D,OUT=sys.argv[1],sys.argv[3]
df=pd.read_csv(f'{D}/train_machines.csv'); F=pd.read_pickle(f'{OUT}/F.pkl'); G=ratio_feats(OUT,'train',df,F); G.to_pickle(f'{OUT}/G.pkl')
dt=pd.read_csv(f'{D}/test_machines.csv'); Ft=pd.read_pickle(f'{OUT}/Ft.pkl'); ratio_feats(OUT,'test',dt,Ft).to_pickle(f'{OUT}/Gt.pkl')
L=sorted(df.label.unique()); y=df.label.map({l:i for i,l in enumerate(L)}).values
for nm,Z in [('base',F),('base+ratios',pd.concat([F,G],axis=1))]:
    P=np.zeros((len(y),5))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(Z,y):
        m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.04,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.3,reg_lambda=5,n_jobs=8,verbose=-1)
        m.fit(Z.iloc[a],y[a]); P[b]=m.predict_proba(Z.iloc[b])
    p=P.argmax(1); c=P.max(1); wr=p!=y
    print(nm,'OOF F1 %.5f'%f1_score(y,p,average='macro'),'errors',wr.sum(),'confident(>.95) disagreements',(wr&(c>.95)).sum()); print(confusion_matrix(y,p))
np.save(f'{OUT}/P2.npy',P)
