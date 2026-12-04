import sys, numpy as np, pandas as pd
D,OUT=sys.argv[1],sys.argv[2]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=pd.read_pickle(f'{OUT}/F.pkl'); df=pd.read_csv(f'{D}/train_machines.csv'); P=np.load(f'{OUT}/P.npy')
h=((df.label=='healthy')&(P[:,1]>.5)).values
hi=np.exp(F[[f'la{o}' for o in [4,5,6,7,8,9,10,11,12]]].values); F['tone']=np.log(hi.max(1)); tone_o=np.array([4,5,6,7,8,9,10,11,12])[hi.argmax(1)]
F['lf']=F.floor/2-np.log(1024)+.2   # log amp noise
H=F[h]; dh=df[h]
print('strongest tone order by type (healthy)'); print(pd.crosstab(dh.machine_type,tone_o[h]).to_string())
print('second strongest / strongest: median', np.median(np.sort(hi[h],1)[:,-2]/np.sort(hi[h],1)[:,-1]).round(3))
X0=pd.get_dummies(dh[['machine_type','sensor_mount']],drop_first=True).astype(float).assign(load=dh.load_pct)
from sklearn.linear_model import LinearRegression
def res(y,XX): m=LinearRegression().fit(XX,y); return y-m.predict(XX)
Z=pd.DataFrame({k:res(H[k],X0) for k in ['la1','la2','la3','tone','lf','h50','h100']})
print(Z.corr().round(3)); print('std',Z.std().round(3).to_dict())
# load coefficient for each component (shared multiplicative load factor?)
for k in ['la1','la2','tone','lf','h50']:
    m=LinearRegression().fit(X0,H[k]); print(k,'load coef',round(m.coef_[-1],5),'mount',round(m.coef_[-2],3))
# distribution of residual noise floor and tone vs la1
print('raw: lf vs la1 slope (TLS-ish)',np.polyfit(Z.lf,Z.la1,1).round(3),np.polyfit(Z.la1,Z.lf,1).round(3))
fig,ax=plt.subplots(2,4,figsize=(20,10)); ax=ax.ravel()
for a,(x,y) in zip(ax,[('lf','la1'),('la2','la1'),('tone','la1'),('h50','h100'),('la3','la1'),('lf','la2'),('tone','lf'),('h50','la1')]):
    a.scatter(Z[x],Z[y],s=2,alpha=.4,c=(dh.machine_type=='compressor')); a.set_xlabel(x);a.set_ylabel(y)
plt.tight_layout(); plt.savefig(f'{OUT}/gain.png',dpi=55)
# flexible lower bound: how well can healthy 1X be predicted?
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict
cols=['la2','la3','tone','lf','h50','h100','load_pct','power_kw','age_years','temperature_c','rpm','mb','ty','bm']+[f'b{a}' for a in (5,150,400,550,700,850)]+[f'la{o}' for o in (.5,1.5,2.5,4,5,6,7,8,9,10,11,12)]
pr=cross_val_predict(lgb.LGBMRegressor(n_estimators=500,learning_rate=.03,num_leaves=15,verbose=-1,n_jobs=8),H[cols],H.la1,cv=5)
print('GBM resid std of healthy log1X',(H.la1-pr).std().round(4))
Xl=pd.concat([X0,H[['la2','la3','tone','lf','h50','h100','logkw'] if 'logkw' in H else ['la2','la3','tone','lf','h50','h100']]],axis=1)
print('linear resid (with tone)',res(H.la1,Xl).std().round(4))
