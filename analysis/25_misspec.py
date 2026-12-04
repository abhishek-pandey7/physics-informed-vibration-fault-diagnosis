import sys; sys.path.insert(0,'src')
from bounds import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); df,V=components('train'); V['nm']='train'; V=prep(V,df); H=(y==1)&(P[:,1]>.9)
r=lambda k:V[k]-V['l1']
b=H&V['h50_ok']&V['h100_ok']; print('hum: corr(log h50/1X, log h100/1X) = %.3f ; corr(log h50/h100, log h100/1X) = %.3f'%(np.corrcoef(r('h50')[b],r('h100')[b])[0,1],np.corrcoef((V['h50']-V['h100'])[b],r('h100')[b])[0,1]))
print('  h50/h100 quantiles',np.quantile(np.exp(V['h50']-V['h100'])[b],[.01,.05,.5,.95,.99]).round(3))
print('  hum presence: h100 detected %.3f, h50 detected %.3f, both %.3f, h50 without h100 %.3f'%(V['h100_ok'][H].mean(),V['h50_ok'][H].mean(),(V['h100_ok']&V['h50_ok'])[H].mean(),(V['h50_ok']&~V['h100_ok'])[H].mean()))
def edge_by(name,k,ok,cov,bins):
    g=pd.Series(pd.cut(cov,bins)); out={}
    for lev in g.cat.categories:
        m=H&ok&(g==lev).values
        if m.sum()>80: out[str(lev)]=np.round(np.quantile(np.exp(r(k)[m]),[.01,.5,.99]),3).tolist()
    print(f'{name} 1%/50%/99% by bin:',out)
rpm=df.rpm.values; load=df.load_pct.values
for k,ok in (('n',np.ones(len(y),bool)),('a2',V['ok2']),('t',V['t_ok']),('h100',V['h100_ok'])):
    edge_by(f'{k}/1X vs rpm',k,ok,rpm,[600,1200,1800,2400,3000,3700]); edge_by(f'{k}/1X vs load',k,ok,load,[19,40,60,80,101])
edge_by('n/1X vs power_kw','n',np.ones(len(y),bool),df.power_kw.values,[0,4,10,20,40,80])
edge_by('t/1X vs type','t',V['t_ok'],pd.Series(df.machine_type).map({'compressor':0,'conveyor_motor':1,'fan':2,'pump':3}).values,[-1,0,1,2,3])
lb=V['l1']-V['base']
for nm,cov,bins in (('rpm',rpm,[600,1200,1800,2400,3000,3700]),('power',df.power_kw.values,[0,4,10,20,40,80]),('age',df.age_years.values,[-1,2,4,7,40])):
    g=pd.Series(pd.cut(cov,bins)); print(f'1X level (log, minus type/load) by {nm}:',{str(l):round(float(np.median((lb-np.array([0]))[H&(g==l).values&(V['ty']=="pump")])),3) for l in g.cat.categories})
