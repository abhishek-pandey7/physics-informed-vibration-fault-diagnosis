"""Equal-weight blend: big LGBM, small LGBM, ExtraTrees, noise-aware MLP. 3 seeds x 5 folds, fold-safe features."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mlp import *; from sklearn.ensemble import ExtraTreesClassifier; import time
PC=lambda c:c.startswith(('pc','ps')) or c in('rpm','power_kw','age_years','la11','la12','la13','la14','r11_1','r12_1','r13_1','r14_1')
def m_lgb(X,y,Xs,s): m=lgb.LGBMClassifier(**{**PARAMS,'num_leaves':7,'min_child_samples':100,'n_estimators':450,'colsample_bytree':.2},random_state=s).fit(X,y); return [m.predict_proba(q) for q in Xs]
def m_big(X,y,Xs,s): m=default_fit(X,y,s); return [m.predict_proba(q) for q in Xs]
def m_et(X,y,Xs,s): m=ExtraTreesClassifier(500,min_samples_leaf=3,max_features=.3,n_jobs=12,random_state=s).fit(X,y); return [m.predict_proba(q) for q in Xs]
def m_mlp(X,y,Xs,s,k=3):
    c=[v for v in X if not PC(v)]; A,ref=prep(X[c]); B=[prep(q[c],ref)[0] for q in Xs]
    out=[train_net(A,y,B,s*100+i,epochs=12,bs=1024,lr=3e-3,wd=.3) for i in range(k)]; return [sum(o[j] for o in out)/k for j in range(len(Xs))]
MODELS={'lgb7':m_lgb,'et':m_et,'mlp':m_mlp,'lgb15':m_big}
def base(nm,kn=True): 
    Z=pd.read_parquet(f'cache/feat_{nm}.parquet'); return pd.concat([Z,pd.read_parquet(f'cache/knock_{nm}.parquet')],axis=1) if kn else Z
def oof(y,Z,models,seeds=(0,1,2)):
    R={m:np.zeros((len(y),5)) for m in models}
    for s in seeds:
        for f,(a,b) in enumerate(folds(y,s)):
            X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1)
            for m in models: R[m][b]+=MODELS[m](X.iloc[a],y[a],[X.iloc[b]],s)[0]/len(seeds)
    return R
def report(y,P,tag):
    q=P.argmax(1); f,e,n=clean_f1(y,q); print(f'{tag}: noisy F1 {f1_score(y,q,average="macro"):.5f} errors {(q!=y).sum()} clean {f:.4f} (real errors {n:.0f})',flush=True)
if __name__=='__main__':
    df,y=load_y(); Z=base('train'); T=time.time(); R=oof(y,Z,['lgb7','et','mlp']); print('sec',round(time.time()-T)); R['lgb15']=np.load('cache/oof_gk.npy')
    for m in R: np.save(f'cache/b_{m}.npy',R[m]); report(y,R[m],m)
    report(y,(R['lgb7']+R['et'])/2,'lgb7+et'); E=sum(R.values())/4; report(y,E,'ALL equal'); E3=(R['lgb7']+R['et']+R['lgb15'])/3; report(y,E3,'trees only'); np.save('cache/oof_blend.npy',E)
    for k in ('baseline','gen','gk'): paired(y,np.load(f'cache/oof_{k}.npy'),E,'ALL vs '+k)
    print(confusion_matrix(y,E.argmax(1)))
