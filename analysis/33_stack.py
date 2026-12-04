import sys; sys.path.insert(0,'src')
from common import *
from sklearn.linear_model import LogisticRegression
def report(y,P,tag):
    q=P.argmax(1); f,_,n=clean_f1(y,q); print(f"{tag}: noisy F1 {f1_score(y,q,average='macro'):.5f} errors {(q!=y).sum()} clean {f:.4f} (real errors {n:.0f})",flush=True)
df,y=load_y(); ref=np.load('cache/oof_final.npy')
src={'lgb7':'cache/b_lgb7.npy','et':'cache/b_et.npy','mlp':'cache/b_mlp.npy','lgb15_gk':'cache/oof_gk.npy','lgb15_gen':'cache/oof_gen.npy','base':'cache/oof_baseline.npy',
     'specCNN':'cache/oof_spec.npy','allin':'v2/cache/cv3_allin.npy','noknock':'cache/ab_no_knock.npy','cleaned':'cache/ab_cleaned_labels.npy','knock2':'cache/ab_plus_knock2.npy','mis':'cache/ab_mis.npy'}
O={k:np.load(v) for k,v in src.items()}; print('base models:',{k:int((v.argmax(1)!=y).sum()) for k,v in O.items()})
Z=pd.read_parquet('cache/feat_train.parquet')
def meta_X(keys,extra=False):
    X=np.hstack([np.log(np.clip(O[k],1e-6,1)) for k in keys])
    if extra: X=np.hstack([X,np.eye(4)[Z.ty.values],Z[['mb']].values])
    return X
def nested(keys,C=1.0,extra=False,reps=2):
    X=meta_X(keys,extra); P=np.zeros((len(y),5))
    for r in range(reps):
        for a,b in StratifiedKFold(5,shuffle=True,random_state=100+r).split(X,y):
            mu,sd=X[a].mean(0),X[a].std(0)+1e-9; m=LogisticRegression(C=C,max_iter=500,solver='newton-cg').fit((X[a]-mu)/sd,y[a]); P[b]+=m.predict_proba((X[b]-mu)/sd)/reps; continue; P[b]+=m.predict_proba(X[b])/reps
    return P
report(y,ref,'REF 02')
for keys,C in ((['lgb7','et','mlp','lgb15_gk','lgb15_gen','base','specCNN','allin','noknock','knock2'],1),(['lgb7','et','mlp','lgb15_gk','specCNN','allin'],1),(['lgb7','et','specCNN'],1),(['lgb7','et','mlp','specCNN'],1)):
    P=nested(keys,C); report(y,P,f'stack LR C={C} on {keys}'); paired(y,ref,P,'vs 02')
