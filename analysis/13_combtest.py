import sys, numpy as np, pandas as pd
sys.path.insert(0,sys.argv[2]); from comb import *
from sklearn.metrics import roc_auc_score
D,OUT=sys.argv[1],sys.argv[3]
C=comb_feats(D,OUT,'train'); C.to_pickle(f'{OUT}/C.pkl'); comb_feats(D,OUT,'test').to_pickle(f'{OUT}/Ct.pkl')
df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P2.npy'); F=pd.read_pickle(f'{OUT}/F.pkl'); lab=df.label.values
h=(lab=='healthy')&(P[:,1]>.5); hard=(lab=='bearing_fault')&(P[:,1]>.5); easy=(lab=='bearing_fault')&(P[:,0]>.95)
print('n healthy',h.sum(),'hard bearing',hard.sum(),'easy',easy.sum())
for k in ['comb_best','senv_best']:
    print(k,'healthy pct',np.percentile(C[k][h],[50,95,99]).round(2),'hard',np.percentile(C[k][hard],[5,25,50,75,95]).round(2),'easy',np.percentile(C[k][easy],[1,5,50]).round(2),'AUC hard vs healthy %.3f'%roc_auc_score(np.r_[np.zeros(h.sum()),np.ones(hard.sum())],np.r_[C[k][h],C[k][hard]]))
for k in ['e1_best','e2_best','kurt','temperature_c','floor']:
    print(k,'AUC hard vs healthy %.3f'%roc_auc_score(np.r_[np.zeros(h.sum()),np.ones(hard.sum())],np.r_[F[k][h],F[k][hard]]))
print('temperature: healthy %.2f  hard bearing %.2f  easy bearing %.2f'%(F.temperature_c[h].mean(),F.temperature_c[hard].mean(),F.temperature_c[easy].mean()))
print('mount motor_base share: healthy %.2f hard %.2f easy %.2f'%(F.mb[h].mean(),F.mb[hard].mean(),F.mb[easy].mean()))
