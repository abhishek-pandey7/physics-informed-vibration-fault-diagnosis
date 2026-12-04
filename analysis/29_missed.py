import sys; sys.path.insert(0,'src')
from bounds import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); q=P.argmax(1); df,V=components('train'); V['nm']='train'; V=prep(V,df)
K=pd.read_parquet('cache/knock_train.parquet'); Z=pd.read_parquet('cache/feat_train.parquet'); B=pd.read_parquet('cache/bounds_train.parquet')
H=(y==1)&(q==1)&(P[:,1]>.9)
# bearing faults called healthy: where do their detector scores sit relative to healthy machines?
mb=(y==0)&(q==1)
for c in ('mk1_best','comb_best','e1_best','kurt'):
    src=K if c in K else Z; h=src[c][H]; v=src[c][mb]
    print(f'{c}: missed bearing faults above healthy 99th pct: {np.mean(v>np.quantile(h,.99)):.2f}, above 95th: {np.mean(v>np.quantile(h,.95)):.2f}, median percentile within healthy: {np.mean(h.values[:,None]<v.values[None],0).mean()*100:.0f}')
print('missed bearing: motor_base share %.2f (all bearing %.2f); temperature %.1f (healthy %.1f)'%((df.sensor_mount[mb]=='motor_base').mean(),(df.sensor_mount[y==0]=='motor_base').mean(),df.temperature_c[mb].mean(),df.temperature_c[H].mean()))
# misalignment called healthy
mm=(y==4)&(q==1); f=V['f']; col=(np.min([np.abs(k*f-h) for k in (2,3) for h in (50,100)],0)<1.0)
print('\nmisalignment called healthy:',mm.sum(),'| compressor share %.2f (all misalignment %.2f) | 2X/3X on a hum line %.2f (all %.2f)'%((V['ty'][mm]=='compressor').mean(),(V['ty'][y==4]=='compressor').mean(),col[mm].mean(),col[y==4].mean()))
r2=np.exp(V['a2']-V['l1']); print(' 2X/1X of missed: ',np.round(np.sort(r2[mm]),2)); print(' healthy 2X/1X 99th pct: %.3f'%np.quantile(r2[H&V['ok2']],.99))
print(' bd_e2 (2X above the most a healthy machine allows) of missed:',np.round(np.sort(B.bd_e2[mm].values),2))
