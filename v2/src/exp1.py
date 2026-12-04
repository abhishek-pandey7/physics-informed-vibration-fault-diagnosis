import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *
df,V=components('train'); _,y=load_y(); Z=pd.read_parquet('cache/feat_train.parquet'); P0=np.load('cache/oof_baseline.npy')
P=np.zeros((len(y),5)); fs=[]
for s in (0,1,2):
    p5=np.zeros((len(y),5))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(Z,y):
        tr=np.zeros(len(y),bool); tr[a]=True; M=fit(V,y,tr); L=loglik(M,V); ps=em_sev(L[tr&(y==2)]); X=pd.concat([Z,gen_feats(M,ps,V,Z)],axis=1)
        p5[b]=default_fit(X.iloc[a],y[a],s).predict_proba(X.iloc[b])
    fs.append(f1_score(y,p5.argmax(1),average='macro')); P+=p5/3; print(s,fs[-1],flush=True)
q=P.argmax(1); print('gen feats',np.round(fs,5),'bagged %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum()); paired(y,P0,P,'vs baseline'); print(confusion_matrix(y,q)); np.save('cache/oof_gen.npy',P)
