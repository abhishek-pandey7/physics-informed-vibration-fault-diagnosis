"""Hard bounds on the hidden level G. For healthy machines each component is 1X times a uniform draw with fixed edges
(measured: KS distance 0.03-0.05), so every detected component bounds log G from both sides. Measurement noise is
allowed for with a +-2.5 sigma slack on each amplitude."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from genmodel import *
SL=2.5
def edges(V,y,P):
    H=(y==1)&(P[:,1]>.9); f=V['f']; far=lambda o:np.min([np.abs(o*f-h) for h in (50,100)],0)>1.0
    q=lambda r,m:np.quantile(r[m],[.002,.998])
    E={'n':q(np.exp(V['n']-V['l1']),H),'a2':q(np.exp(V['a2']-V['l1']),H&V['ok2']),'a3':q(np.exp(V['a3']-V['l1']),H&V['ok3']),
       't':q(np.exp(V['t']-V['l1']),H&V['t_ok']),'h100':q(np.exp(V['h100']-V['l1']),H&V['h100_ok']),'h50':q(np.exp(V['h50']-V['l1']),H&V['h50_ok'])}
    T={T_:(np.median((V['l1']-V['base'])[H&(V['ty']==T_)]),(V['l1']-V['base'])[H&(V['ty']==T_)].std()) for T_ in TONE}
    return E,T
def prep(V,df):
    f=df.rpm.values/60*(1+np.load(f"cache/fit_{V['nm']}.npz")['r']); V['f']=f
    far=lambda o:np.min([np.abs(o*f-h) for h in (50,100)],0)>1.0
    V['ok2']=(V['ty']!='compressor')&far(2); V['ok3']=np.isin(V['ty'],['fan','pump'])&far(3)
    m=np.where(df.sensor_mount=='motor_base',1.5,1.); V['sc']=np.exp(V['n'])*m*np.sqrt(2/N)       # sd of one quadrature amplitude
    return V
def bound_feats(V,E,T):
    sc=V['sc']; n=len(sc); ups={};los={}
    lin=lambda k:np.exp(V[k])
    def amp_b(k,ok,lo,hi,upper=True):
        a=lin(k); amin=np.maximum(a-SL*sc,1e-6); amax=a+SL*sc
        los[k]=np.where(ok,np.log(amin/hi),-np.inf)
        if upper and lo>1e-3: ups[k]=np.where(ok,np.log(amax/lo),np.inf)
    los['n']=V['n']-np.log(E['n'][1]*1.05); ups['n']=V['n']-np.log(E['n'][0]*.95)
    amp_b('a2',V['ok2'],*E['a2']); amp_b('a3',V['ok3'],*E['a3'],upper=False); amp_b('t',V['t_ok'],*E['t'])
    amp_b('h100',V['h100_ok'],*E['h100']); amp_b('h50',V['h50_ok'],*E['h50'],upper=False)
    def UL(ex=()):
        return np.min([v for k,v in ups.items() if k not in ex],0),np.max([v for k,v in los.items() if k not in ex],0)
    U,L=UL(); mu=np.array([T[t][0] for t in V['ty']]); sd=np.array([T[t][1] for t in V['ty']]); z=lambda g:(g-V['base']-mu)/sd
    F={'bd_up':V['l1']-U,'bd_lo':V['l1']-L,'bd_w':U-L,'bd_z1':z(V['l1']),'bd_zU':z(U),'bd_zL':z(L),'bd_conflict':L-U}
    U2,L2=UL(('a2',)); F['bd_e2']=np.log(lin('a2')+1e-6)-(U2+np.log(E['a2'][1]))           # 2X above the most a healthy machine allows
    F['bd_e2_lo']=np.log(lin('a2')+1e-6)-(L2+np.log(E['a2'][1]))
    U3,L3=UL(('a3',)); F['bd_e3']=np.log(lin('a3')+1e-6)-(U3+np.log(E['a3'][1]))
    F['bd_e1_lo']=V['l1']-L                                                                    # 1X vs the least G could be
    for k in ('n','a2','t','h100'):                                                            # 1X vs bound with one component left out (robustness)
        Uk,_=UL((k,)); F[f'bd_up_no_{k}']=V['l1']-Uk
    F=pd.DataFrame(F).replace([np.inf,-np.inf],np.nan).clip(-20,20)
    return F.fillna(-20).astype('float32')
def build():
    _,y=load_y(); P=np.load('cache/oof_final.npy'); out={}
    for nm in ('train','test'):
        df,V=components(nm); V['nm']=nm; out[nm]=prep(V,df)
    E,T=edges(out['train'],y,P); print('healthy edges (ratio to 1X):',{k:np.round(v,4).tolist() for k,v in E.items()})
    for nm in ('train','test'): bound_feats(out[nm],E,T).to_parquet(f'cache/bounds_{nm}.parquet')
if __name__=='__main__': build()
