"""DC offset of the vibration (fitted constant). Pure noise for healthy machines; bearing knocks push it negative."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *
for nm in ('train','test'):
    df,V=components(nm); dc=np.load(f'cache/fit_{nm}.npz')['coef'][:,-1]; m=np.where(df.sensor_mount=='motor_base',1.5,1.); sig=np.exp(V['n'])*m
    pd.DataFrame({'dc_z':dc/(sig/np.sqrt(N)),'dc_1':dc/np.exp(V['l1'])}).astype('float32').to_parquet(f'cache/dc_{nm}.parquet'); print(nm,'ok')
