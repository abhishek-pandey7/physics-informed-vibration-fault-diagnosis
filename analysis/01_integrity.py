import sys, numpy as np, pandas as pd
D=sys.argv[1]
X=np.load(f'{D}/train_vibration.npy'); Xt=np.load(f'{D}/test_vibration.npy')
tr=pd.read_csv(f'{D}/train_machines.csv', keep_default_na=False); te=pd.read_csv(f'{D}/test_machines.csv', keep_default_na=False)
print(X.shape,X.dtype,Xt.shape,Xt.dtype)
print('nonfinite',(~np.isfinite(X)).sum(),(~np.isfinite(Xt)).sum())
print('dup ids',tr.id.duplicated().sum(),te.id.duplicated().sum(),'overlap',len(set(tr.id)&set(te.id)))
import hashlib
h=[hashlib.md5(r.tobytes()).digest() for r in X]; ht=[hashlib.md5(r.tobytes()).digest() for r in Xt]
print('dup signals tr',len(h)-len(set(h)),'te',len(ht)-len(set(ht)),'cross',len(set(h)&set(ht)))
print(tr.label.value_counts(normalize=True))
print(tr.isna().sum().sum(), (tr=='').sum().sum(), (te=='').sum().sum())
for c in ['rpm','load_pct','power_kw','age_years','temperature_c']:
    a=pd.to_numeric(tr[c]);b=pd.to_numeric(te[c])
    from scipy.stats import ks_2samp
    print(c,a.describe().round(2).tolist(),b.describe().round(2).tolist(),'KS p=%.3f'%ks_2samp(a,b).pvalue)
for c in ['machine_type','bearing_model','sensor_mount','power_kw']:
    print(pd.concat([tr[c].value_counts(normalize=True).rename('tr'),te[c].value_counts(normalize=True).rename('te')],axis=1).round(3))
    print(pd.crosstab(tr[c],tr.label,normalize='index').round(3))
for c in ['rpm','load_pct','age_years','temperature_c']:
    tr[c]=pd.to_numeric(tr[c]); print(tr.groupby('label')[c].describe().round(2))
F=X.astype(np.float32);Ft=Xt.astype(np.float32)
print('clipping/saturation: max abs',np.abs(F).max(),np.abs(Ft).max())
for nm,A in [('tr',F),('te',Ft)]:
    print(nm,'mean',np.percentile(A.mean(1),[0,1,50,99,100]).round(4),'std',np.percentile(A.std(1),[0,1,50,99,100]).round(4))
    # repeated-value segments: flat/dead sensors
    d=(np.diff(A,axis=1)==0).mean(1); print(nm,'frac zero diff',np.percentile(d,[50,99,100]).round(4))
