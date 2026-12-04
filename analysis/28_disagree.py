import sys; sys.path.insert(0,'src')
from bounds import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); df,V=components('train'); V['nm']='train'; V=prep(V,df)
llr=np.load('cache/exact_llr_robust_oof0.npy'); pair=np.where((y==1)|(y==2))[0]; yy=(y[pair]==2)
pr=np.log((y==2).sum()/(y==1).sum()); ex=(llr[pair]+pr>0); gb=P[pair,2]>P[pair,1]
gw=(gb==yy)&(ex!=yy); ew=(ex==yy)&(gb!=yy); print('GBM right & exact wrong:',gw.sum(),' exact right & GBM wrong:',ew.sum())
f=V['f'][pair]; d50=np.min([np.abs(k*f-50) for k in (1,2,3,4)],0); d1=np.abs(f-50); d2=np.abs(2*f-100)
desc=pd.DataFrame({'1X within 1Hz of 50':d1<1,'2X within 1Hz of 100':d2<1,'any harmonic within 1Hz of hum':(d50<1)|(np.min([np.abs(k*f-100) for k in (1,2,3,4)],0)<1),
  'tone detected':V['t_ok'][pair],'hum100 detected':V['h100_ok'][pair],'compressor':V['ty'][pair]=='compressor','motor_base':df.sensor_mount.values[pair]=='motor_base','true imbalance':yy})
out=pd.DataFrame({'GBM right, exact wrong':desc[gw].mean(),'exact right, GBM wrong':desc[ew].mean(),'all pair rows':desc.mean()}).round(3); print(out)
print('rows within 1 Hz of a hum line make up %.1f%% of the pair but %.1f%% of GBM-right/exact-wrong rows'%(100*desc.iloc[:,2].mean(),100*desc[gw].iloc[:,2].mean()))
