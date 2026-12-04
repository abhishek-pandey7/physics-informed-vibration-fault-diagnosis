import sys; sys.path.insert(0,'src')
from common import *
import torch
df,y=load_y(); te=pd.read_csv('data/test_machines.csv')
# 1) same physical machine in train and test? (exact metadata match)
key=['machine_type','rpm','load_pct','power_kw','bearing_model','sensor_mount','age_years','temperature_c']
m=te.merge(df[key+['label']],on=key,how='inner'); print('test rows whose full metadata matches a train row:',len(m))
for sub in (['machine_type','power_kw','bearing_model','sensor_mount','age_years'],['age_years','temperature_c'],['rpm','age_years','bearing_model']):
    k=df.groupby(sub).label.agg(['size','nunique']); dup=k[k['size']>1]; print(f' train groups sharing {sub}: {len(dup)} groups, {dup["size"].sum()} rows, groups with a single label {np.mean(dup["nunique"]==1):.3f}')
# 2) shared noise realisations: correlation of residual noise between records
dev='cuda'; Rtr=torch.tensor(np.load('cache/fit_train.npz')['res'].astype(np.float32),device=dev); Rte=torch.tensor(np.load('cache/fit_test.npz')['res'].astype(np.float32),device=dev)
nz=lambda R:(R-R.mean(1,keepdim=True))/R.norm(dim=1,keepdim=True)
Rtr=nz(Rtr); Rte=nz(Rte); best=[]; bt=[]
for i in range(0,10000,1000): C=Rte[i:i+1000]@Rtr.T; v,j=C.max(1); best.append(v.cpu()); bt.append(j.cpu())
best=torch.cat(best).numpy(); print('max |corr| of each test residual with any train residual: pct 50/99/max',np.percentile(best,[50,99,100]).round(3),'(independent noise ~0.09)')
w=[]
for i in range(0,20000,1000): C=Rtr[i:i+1000]@Rtr.T; C[torch.arange(len(C)),torch.arange(i,i+len(C))]=-1; w.append(C.max(1).values.cpu())
w=torch.cat(w).numpy(); print('max corr within train: pct 50/99/max',np.percentile(w,[50,99,100]).round(3))
# 3) record mean: physics or extra information?
z=np.load('cache/fit_train.npz'); A=z['coef']; dc=A[:,-1]; a1=np.exp(pd.read_parquet('cache/feat_train.parquet').la1.values)
from sklearn.metrics import mutual_info_score
for nm,v in (('fitted DC offset',dc),('DC / 1X',dc/a1),('|DC| / 1X',np.abs(dc)/a1)):
    print(f'{nm}: MI with label {mutual_info_score(pd.qcut(v,20,labels=False,duplicates="drop"),y):.4f};',' per-class median',{LABELS[l][:5]:round(float(np.median(v[y==l])),5) for l in range(5)})
