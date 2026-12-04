import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, confusion_matrix
from scipy.stats import binomtest
LABELS=['bearing_fault','healthy','imbalance','looseness','misalignment']
PARAMS=dict(n_estimators=350,learning_rate=.04,num_leaves=15,min_child_samples=40,subsample=.8,subsample_freq=1,colsample_bytree=.25,reg_lambda=5,n_jobs=8,verbose=-1,deterministic=True,force_row_wise=True)
def load_y(D='data'):
    df=pd.read_csv(f'{D}/train_machines.csv'); return df, df.label.map({l:i for i,l in enumerate(LABELS)}).values
def cv(Z,y,seeds=(0,1,2),fit=None,tag=''):
    """Out-of-fold probabilities (seed average). fit(Ztr,ytr,seed)->model with predict_proba; or None for default LGBM."""
    P=np.zeros((len(y),5)); fs=[]
    for s in seeds:
        p=np.zeros((len(y),5))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Z,y):
            m=(fit or default_fit)(Z.iloc[a],y[a],s); p[b]=m.predict_proba(Z.iloc[b])
        fs.append(f1_score(y,p.argmax(1),average='macro')); P+=p/len(seeds)
    q=P.argmax(1); print(f'{tag}: per-seed {np.round(fs,5)} bagged F1 {f1_score(y,q,average="macro"):.5f} errors {(q!=y).sum()}',flush=True); return P
def default_fit(Z,y,s): return lgb.LGBMClassifier(**PARAMS,random_state=s).fit(Z,y)
def paired(y,Pa,Pb,tag=''):
    a,b=Pa.argmax(1),Pb.argmax(1); g=int(((a!=y)&(b==y)).sum()); l=int(((a==y)&(b!=y)).sum())
    print(f'  paired {tag}: fixed {g} broke {l} p={binomtest(g,max(g+l,1)).pvalue:.3g}',flush=True)
def write_sub(P,path,D='data'):
    t=pd.read_csv(f'{D}/test_machines.csv'); s=pd.read_csv(f'{D}/sample_submission.csv'); o=pd.DataFrame({'id':t.id,'label':[LABELS[k] for k in P.argmax(1)]})
    assert len(o)==10000 and (o.id==s.id).all() and o.id.is_unique and set(o.label)<=set(LABELS); o.to_csv(path,index=False); print('wrote',path,o.label.value_counts(normalize=True).round(4).to_dict())
RING=['healthy','imbalance','misalignment','looseness','bearing_fault']
def noise_matrix(eps):
    T=np.eye(5)*(1-eps)
    for i,l in enumerate(RING):
        for d in (-1,1): T[LABELS.index(l),LABELS.index(RING[(i+d)%5])]+=eps/2
    return T                                                   # T[true,observed]
def clean_f1(y,q,eps=None):
    """Macro-F1 expected on clean labels: un-mix the ring noise from the confusion matrix. Returns (f1, eps, clean error count)."""
    C=confusion_matrix(y,q,labels=range(5)).astype(float); n=C.sum(1)
    if eps is None:                                            # calibrate on the 3 fault-fault edges, where real confusion is ~0
        k=lambda l:LABELS.index(l); ed=[('imbalance','misalignment'),('misalignment','looseness'),('looseness','bearing_fault')]
        eps=2*sum(C[k(a),k(b)]+C[k(b),k(a)] for a,b in ed)/sum(n[k(a)]+n[k(b)] for a,b in ed)
    D=np.linalg.solve(noise_matrix(eps).T,C); tp=np.diag(D); f=(2*tp/(D.sum(0)+D.sum(1))).mean(); return f,eps,D.sum()-tp.sum()
