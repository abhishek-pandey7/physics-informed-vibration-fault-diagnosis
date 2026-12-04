import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,sys.argv[2]); from feats import *
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
D,OUT=sys.argv[1],sys.argv[3]
F,df=features(D,OUT,'train'); Ft,_=features(D,OUT,'test'); F.to_pickle(f'{OUT}/F.pkl'); Ft.to_pickle(f'{OUT}/Ft.pkl')
L=sorted(df.label.unique()); y=df.label.map({l:i for i,l in enumerate(L)}).values
P=np.zeros((len(y),5))
for s in range(1):
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(F,y):
        m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.04,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.3,reg_lambda=5,n_jobs=8,verbose=-1)
        m.fit(F.iloc[a],y[a]); P[b]+=m.predict_proba(F.iloc[b])
p=P.argmax(1); print('OOF macroF1 vs noisy labels %.5f acc %.5f'%(f1_score(y,p,average='macro'),(p==y).mean()))
print(L); print(confusion_matrix(y,p)); np.save(f'{OUT}/P.npy',P)
conf=P[np.arange(len(y)),p]; wr=p!=y
print('errors',wr.sum(),' model conf>0.95 & disagree (likely label noise):',(wr&(conf>.95)).sum(),' >0.8:',(wr&(conf>.8)).sum())
c=(wr&(conf>.95)); print(pd.crosstab(df.label[c],pd.Series([L[k] for k in p[c]],index=df.index[c],name='model says')))
print('soft errors (conf<.8)'); c=(wr&(conf<.8)); print(pd.crosstab(df.label[c],pd.Series([L[k] for k in p[c]],index=df.index[c],name='model says')))
