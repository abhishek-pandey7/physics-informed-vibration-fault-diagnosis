import sys; sys.path.insert(0,'src')
from common import *
from sklearn.metrics import roc_auc_score
df,y=load_y(); Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1)
uses1x={'la1','rat12','rat13','pc2','ps2','pc3','ps3','lev1','n_1','nall_1','h100_1','h50_1','hi_wo_top_1','half_1','s_hi','s_lo','e1_1x','e2_1x'}
cols=[c for c in Z if c not in uses1x and not (c.startswith('r') and c.endswith('_1') and c!='rpm')]
print(len(cols),'features without 1X')
pair=np.where((y==1)|(y==2))[0]; yp=(y[pair]==2).astype(int); X=Z[cols].iloc[pair]
p=np.zeros(len(pair))
for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X,yp):
    p[b]=lgb.LGBMClassifier(n_estimators=400,learning_rate=.03,num_leaves=15,min_child_samples=50,colsample_bytree=.5,verbose=-1,n_jobs=8).fit(X.iloc[a],yp[a]).predict_proba(X.iloc[b])[:,1]
print('healthy vs imbalance AUC WITHOUT any 1X information: %.4f'%roc_auc_score(yp,p))
m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.03,num_leaves=15,min_child_samples=50,colsample_bytree=.5,verbose=-1,n_jobs=8,importance_type='gain').fit(X,yp)
imp=pd.Series(m.feature_importances_,cols).sort_values(ascending=False); print(imp.head(12).round(0).to_dict())
for c in imp.index[:8]: print(f'  {c}: AUC alone {roc_auc_score(yp,X[c]):.4f}; healthy median {X[c][yp==0].median():.4f} imbalance median {X[c][yp==1].median():.4f}')
