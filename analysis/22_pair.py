import sys; sys.path.insert(0,'src')
from genmodel import *
df,V=components('train'); _,y=load_y(); P=np.load('cache/oof_final.npy'); Z=pd.read_parquet('cache/feat_train.parquet'); K=pd.read_parquet('cache/knock_train.parquet')
pair=np.where((y==1)|(y==2))[0]; yp=(y[pair]==2).astype(int)
H=(y==1)&(P[:,1]>.9); R=pd.DataFrame({k:(V[k]-V['l1'])[H] for k in ('n','a2','a3','t','h100')}); R=R[(V['t_ok'][H])&(V['h100_ok'][H])]
print('correlation of healthy log-ratios (should be ~0 if independent):'); print(R.corr().round(3))
comp=pd.DataFrame({k:V[k] for k in ('l1','n','a2','a3','t','h50','h100','base')}); comp['ty']=Z.ty; comp['mb']=Z.mb; comp['t_ok']=V['t_ok']*1; comp['h50_ok']=V['h50_ok']*1; comp['h100_ok']=V['h100_ok']*1; comp['f']=Z['f']
for k in ('n','a2','a3','t','h50','h100'): comp['r_'+k]=comp[k]-comp.l1
full=pd.concat([Z,K],axis=1)
def pair_err(X,tag):
    p=np.zeros(len(pair))
    for s in (0,1):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(X.iloc[pair],yp):
            m=lgb.LGBMClassifier(n_estimators=600,learning_rate=.03,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.5,reg_lambda=5,verbose=-1,n_jobs=4,random_state=s).fit(X.iloc[pair[a]],yp[a]); p[b]+=m.predict_proba(X.iloc[pair[b]])[:,1]/2
    e=((p>.5)!=yp).sum(); print(f'{tag}: pair errors {e} (incl. ~50 label-noise rows)',flush=True); return p
p1=pair_err(comp,'components only (1X, noise, 2X, 3X, tone, hum, type, load, mount)')
p2=pair_err(full,'all features')
fp=P[pair]; print('final 5-class model on these rows: pair errors',((fp[:,2]>fp[:,1])!=yp).sum())
m=lgb.LGBMClassifier(n_estimators=600,learning_rate=.03,num_leaves=15,min_child_samples=40,colsample_bytree=.5,verbose=-1,n_jobs=4,importance_type='gain').fit(full.iloc[pair],yp)
print('top features (all-feature pair model):',pd.Series(m.feature_importances_,full.columns).sort_values(ascending=False).head(15).round(0).to_dict())
