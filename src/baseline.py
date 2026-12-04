import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
df,y=load_y(); Z=pd.read_parquet('cache/feat_train.parquet'); T=pd.read_parquet('cache/feat_test.parquet')
P=cv(Z,y,tag='baseline'); np.save('cache/oof_baseline.npy',P); print(LABELS); print(confusion_matrix(y,P.argmax(1)))
Q=sum(default_fit(Z,y,s).predict_proba(T) for s in range(5))/5; np.save('cache/test_baseline.npy',Q); write_sub(Q,'submissions/01_baseline.csv')
print('train class shares',pd.Series(y).map(dict(enumerate(LABELS))).value_counts(normalize=True).round(4).to_dict())
