import sys; sys.path.insert(0,'src')
from common import *
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
df,y=load_y(); P=np.load('cache/oof_final.npy'); q=P.argmax(1); f,eps,n=clean_f1(y,q)
C=confusion_matrix(y,q).astype(float); D=np.linalg.solve(noise_matrix(eps).T,C); np.fill_diagonal(D,0)
print('estimated REAL errors (true row -> predicted col), label noise removed:'); print(pd.DataFrame(D.round(0),LABELS,LABELS).astype(int))
Z=pd.read_parquet('cache/feat_train.parquet'); z=np.load('cache/fit_train.npz')
# 1) temperature: how predictable is it for non-bearing machines?
nb=(y!=0)&(P[:,0]<.5); meta=pd.get_dummies(df[['machine_type','sensor_mount','bearing_model']]).astype(float).assign(load=df.load_pct,kw=np.log(df.power_kw),age=df.age_years,rpm=df.rpm,f=Z['f'])
import lightgbm as lgb
pr=cross_val_predict(lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=15,verbose=-1,n_jobs=8),meta[nb],df.temperature_c[nb],cv=5)
print('temperature sd for non-bearing machines: raw %.2f, after predicting from metadata %.2f'%(df.temperature_c[nb].std(),(df.temperature_c[nb]-pr).std()))
m=lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=15,verbose=-1,n_jobs=8,importance_type='gain').fit(meta[nb],df.temperature_c[nb]); print(' what predicts it:',pd.Series(m.feature_importances_,meta.columns).sort_values(ascending=False).head(5).round(0).to_dict())
# 2) phase relation of 1X and 2X (2*phi1 - phi2): structured for healthy?
for l in (1,2,4):
    g=(y==l)&(P[:,l]>.9); ang=np.arctan2(Z.ps2[g],Z.pc2[g]); R=np.abs(np.mean(np.exp(1j*ang))); print(f'{LABELS[l]}: 2X-vs-1X phase concentration {R:.3f} (0 = random)')
# 3) wide-band energy excess in the knock band (mean power, not median)
R_=z['res'].astype(np.float32); S=np.abs(np.fft.rfft(R_*np.hanning(2048),axis=1))**2
ex=np.log(S[:,450:1000].mean(1))-np.log(np.median(S[:,120:400],1)/np.log(2))
hard=(y==0)&(P[:,0]<.9)&(P[:,3]<.5); hl=(y==1)&(P[:,0]<.9); yy=np.r_[np.zeros(hl.sum()),np.ones(hard.sum())]
print('knock-band energy excess: AUC faint bearing vs healthy-looking %.3f'%roc_auc_score(yy,np.r_[ex[hl],ex[hard]]))
tres=df.temperature_c.values; print('temperature alone: AUC faint bearing vs healthy-looking %.3f'%roc_auc_score(yy,np.r_[tres[hl],tres[hard]]))
np.save('cache/knockband_excess.npy',ex)
# where do errors concentrate?
w=q!=y
for c,v in (('mount',df.sensor_mount),('type',df.machine_type),('rpm band',pd.cut(df.rpm,[0,1000,1400,1600,2000,2900,3100,4000]))):
    print(c,pd.Series(w).groupby(v.values,observed=True).mean().round(4).to_dict())
