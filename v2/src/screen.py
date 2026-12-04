"""One-seed screen of stronger/different learners on the same features and folds as submission 02."""
import os, sys, time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
from catboost import CatBoostClassifier; import xgboost as xgb
def m_cat(X,y,Xs,s,**kw): m=CatBoostClassifier(**{**dict(iterations=2500,learning_rate=.05,depth=6,l2_leaf_reg=5,loss_function='MultiClass',task_type='GPU',random_seed=s,verbose=0),**kw}).fit(X,y); return [m.predict_proba(q) for q in Xs]
def m_xgb(X,y,Xs,s,**kw): m=xgb.XGBClassifier(**{**dict(n_estimators=900,learning_rate=.03,max_depth=5,min_child_weight=4,subsample=.8,colsample_bytree=.3,reg_lambda=5,tree_method='hist',device='cuda',random_state=s),**kw}).fit(X,y); return [m.predict_proba(q) for q in Xs]
def m_lgbslow(X,y,Xs,s): m=lgb.LGBMClassifier(**{**PARAMS,'num_leaves':7,'min_child_samples':100,'n_estimators':1400,'learning_rate':.015,'colsample_bytree':.2},random_state=s).fit(X,y); return [m.predict_proba(q) for q in Xs]
MODELS.update(cat=m_cat,xgb=m_xgb,lgbslow=m_lgbslow)
if __name__=='__main__':
    df,y=load_y(); Z=base('train'); names=sys.argv[1].split(','); R={m:np.zeros((len(y),5)) for m in names}; T={m:0. for m in names}
    for f,(a,b) in enumerate(folds(y,0)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_0_{f}.parquet')],axis=1)
        for m in names: t=time.time(); R[m][b]=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],0)[0]; T[m]+=time.time()-t
    for m in names: np.save(f'cache/scr_{m}.npy',R[m]); report(y,R[m],f'{m} ({T[m]:.0f}s)')
    if 'lgb7' in R and 'et' in R:
        ref=(R['lgb7']+R['et'])/2; report(y,ref,'REF lgb7+et (seed 0)')
        for m in names:
            if m in('lgb7','et'): continue
            for wts,tag in (((1,1,1),'equal 3-way'),((1,1,2),'3-way, double weight')):
                P=(wts[0]*R['lgb7']+wts[1]*R['et']+wts[2]*R[m])/sum(wts); report(y,P,f'  lgb7+et+{m} {tag}'); paired(y,ref,P,'vs REF')
