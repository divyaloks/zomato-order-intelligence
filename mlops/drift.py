"""Reference-vs-current drift checks for numeric and weather inputs."""
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
CATEGORIES=['clear','rain','heavy_rain','missing']
def _psi(expected, actual, eps=1e-4):
    e=np.asarray(expected,dtype=float); a=np.asarray(actual,dtype=float)
    e=e/e.sum(); a=a/a.sum()
    e=np.where(e==0,eps,e); a=np.where(a==0,eps,a)
    return float(np.sum((a-e)*np.log(a/e)))
def numeric_drift(ref, cur, feature):
    x=pd.to_numeric(ref[feature],errors='coerce').dropna().to_numpy(); y=pd.to_numeric(cur[feature],errors='coerce').dropna().to_numpy()
    if len(x)==0 or len(y)==0: return {'feature':feature,'bins':0,'ks_stat':None,'ks_p':None,'psi':None,'status':'insufficient data'}
    edges=np.unique(np.quantile(x,np.linspace(0,1,11)))
    if len(edges)<2: edges=np.array([x.min()-1e-9,x.max()+1e-9])
    else: edges[0]-=1e-9; edges[-1]+=1e-9
    eh,_=np.histogram(x,bins=edges); ah,_=np.histogram(y,bins=edges)
    psi=_psi(eh,ah); ks=ks_2samp(x,y)
    return {'feature':feature,'bins':len(edges)-1,'ks_stat':float(ks.statistic),'ks_p':float(ks.pvalue),'psi':psi,
            'status':'significant drift' if psi>0.2 else ('monitor' if psi>=0.1 else 'no drift')}
def weather_drift(ref,cur):
    a=ref.weather.fillna('missing').astype(str).value_counts().reindex(CATEGORIES,fill_value=0).to_numpy()
    b=cur.weather.fillna('missing').astype(str).value_counts().reindex(CATEGORIES,fill_value=0).to_numpy()
    p=_psi(a,b)
    return {'feature':'weather','categories':4,'psi':p,'status':'significant drift' if p>0.2 else ('monitor' if p>=0.1 else 'no drift')}
def shifted_test(test):
    out=test.copy(); out['distance_km']=pd.to_numeric(out.distance_km,errors='coerce')+4
    n=int(round(len(out)*0.25)); existing=int((out.weather=='heavy_rain').sum()); change=max(0,n-existing)
    candidates=out.index[out.weather!='heavy_rain'].to_numpy()
    rng=np.random.default_rng(42); chosen=rng.choice(candidates,size=min(change,len(candidates)),replace=False)
    out.loc[chosen,'weather']='heavy_rain'
    return out
