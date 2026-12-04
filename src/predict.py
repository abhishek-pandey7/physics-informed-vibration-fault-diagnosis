"""Train on all rows, predict test. Usage: python -I src/predict.py submissions/NAME.csv"""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *
def final(Z,T,y,models=('lgb7','et'),seeds=range(5)):
    X=pd.concat([Z,pd.read_parquet('cache/gen_full_train.parquet')],axis=1); Q=pd.concat([T,pd.read_parquet('cache/gen_full_test.parquet')],axis=1)[X.columns]
    return sum(MODELS[m](X,y,[Q],s)[0] for m in models for s in seeds)/(len(models)*len(list(seeds)))
if __name__=='__main__':
    df,y=load_y(); P=final(base('train'),base('test'),y); np.save('cache/test_'+os.path.basename(sys.argv[1])[:-4]+'.npy',P); write_sub(P,sys.argv[1])
    if not os.path.exists('submissions/01_baseline.csv'): sys.exit()
    b=pd.read_csv('submissions/01_baseline.csv'); o=pd.read_csv(sys.argv[1]); d=o.label!=b.label; print('rows changed vs 01_baseline:',d.sum()); print(pd.crosstab(b.label[d],o.label[d]))
