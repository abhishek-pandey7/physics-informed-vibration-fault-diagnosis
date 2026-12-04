import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mlp; from mlp import *; import time
df,y=load_y(); Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1)
G=np.load('cache/oof_gen.npy')
def run(tag,drop=None,**kw):
    T=time.time(); p=np.zeros((len(y),5)); s=0
    for f,(a,b) in enumerate(folds(y,s)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_{s}_{f}.parquet')],axis=1)
        if drop: X=X[[c for c in X if not drop(c)]]
        A,ref=prep(X.iloc[a]); B,_=prep(X.iloc[b],ref); p[b]=train_net(A,y[a],[B],0,**kw)[0]
    q=p.argmax(1); bl=(.6*np.log(G+1e-6)+.4*np.log(p+1e-6)); print(tag,'F1 %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum(),'| blend with gen-LGBM (3-seed) errors',(bl.argmax(1)!=y).sum(),'sec',round(time.time()-T),flush=True)
pc=lambda c:c.startswith(('pc','ps')) or c in('rpm','power_kw','age_years','la11','la12','la13','la14','r11_1','r12_1','r13_1','r14_1')
run('bs1024 ep25 lr3e-3 wd.1',epochs=25,bs=1024,lr=3e-3,wd=.1)
run('same, wd.5',epochs=25,bs=1024,lr=3e-3,wd=.5)
run('ep12',epochs=12,bs=1024,lr=3e-3,wd=.1)
run('drop phase/meta',drop=pc,epochs=12,bs=1024,lr=3e-3,wd=.1)
