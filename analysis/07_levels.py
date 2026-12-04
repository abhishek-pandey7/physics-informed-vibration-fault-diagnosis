import sys, numpy as np, pandas as pd
D,OUT=sys.argv[1],sys.argv[2]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=pd.read_pickle(f'{OUT}/F.pkl'); df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P.npy')
h=(df.label=='healthy')&(P[:,1]>.5)
y=F['la1'][h]
print('healthy log1X std total',y.std().round(4))
from sklearn.linear_model import LinearRegression
def r2(cols,yy=None,extra=None):
    Xx=pd.get_dummies(pd.concat([df.loc[h,['machine_type','sensor_mount','bearing_model']]],axis=1),drop_first=True).astype(float)
    Xx=Xx[[c for c in Xx if any(c.startswith(q) for q in cols if q in('machine_type','sensor_mount','bearing_model'))]].copy()
    for c in cols:
        if c in ('machine_type','sensor_mount','bearing_model'): continue
        Xx[c]=F.loc[h,c] if c in F else np.nan
    yy=F['la1'][h] if yy is None else yy
    m=LinearRegression().fit(Xx,yy); rs=yy-m.predict(Xx); return rs.std(),m,rs,Xx
F['logrpm']=np.log(F.rpm); F['logload']=np.log(F.load_pct); F['logage']=np.log(F.age_years+.1); F['logkw']=np.log(F.power_kw); F['lag']=F['la2']
base=['machine_type']
print('resid std: type',r2(base)[0].round(4))
for add in [['load_pct'],['logload'],['sensor_mount'],['logrpm'],['logkw'],['age_years'],['temperature_c'],['bearing_model'],['h50'],['h100'],['la2'],['la3'],['floor'],['load_pct','sensor_mount'],['load_pct','sensor_mount','logrpm'],['load_pct','sensor_mount','la2'],['load_pct','sensor_mount','la2','la3','floor','h50','h100','age_years','logkw','temperature_c','bearing_model','logrpm']]:
    s,m,rs,Xx=r2(base+add); print(add,round(s,4))
s,m,rs,Xx=r2(['machine_type','load_pct']); print('coefs',dict(zip(Xx.columns,m.coef_.round(4))),m.intercept_)
from scipy import stats
print('resid skew/kurt (normal=0,0):',stats.skew(rs).round(3),stats.kurtosis(rs).round(3))
# correlation matrix of residuals after type/load adj for healthy harmonic amplitudes
Z=pd.DataFrame({k:r2(['machine_type','load_pct','sensor_mount'],F.loc[h,k])[2] for k in ['la1','la2','la3','floor','h50','h100']})
print(Z.corr().round(3)); print(Z.std().round(3))
# per-type means/stds by mount, and 2X/3X to 1X ratio spread
g=F[h].assign(t=df.machine_type[h],m=df.sensor_mount[h]); g['r12']=g.la2-g.la1; g['r13']=g.la3-g.la1
print(g.groupby(['t','m'])[['la1','la2','la3','floor','h50','h100','r12','r13']].agg(['mean','std']).round(3).to_string())
