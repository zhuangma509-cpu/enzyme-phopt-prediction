"""Post-lock analysis. Only uses pairs.csv and its digest, never source data or fitted models."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

D=Path(__file__).resolve().parent
SEED=42
B=2000
def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])
def rho(x,y):
    return corr(rankdata(x,method='average'),rankdata(y,method='average'))
def metrics(y,p):
    e=p-y
    a=np.abs(e)
    sst=((y-y.mean())**2).sum()
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(a.mean()),
                R2=float(1-(e**2).sum()/sst) if np.ptp(y)>0 else None,
                Pearson=corr(y,p),Spearman=rho(y,p),
                hit05=float((a<=0.5).mean()),hit10=float((a<=1).mean()))
def bootstrap(y,p):
    rng=np.random.default_rng(SEED)
    rows=[]
    for _ in range(B):
        i=rng.integers(len(y),size=len(y))
        rows.append(metrics(y[i],p[i]))
    return pd.DataFrame(rows,dtype=float)
def groups(data):
    data=data.copy()
    data['pH']=pd.Categorical(np.select([data.pHopt<5,data.pHopt>9],['<5','>9'],default='5–9'),
                               categories=['<5','5–9','>9'],ordered=True)
    data['EC']=pd.Categorical(data.EC.astype(str).fillna('other'),categories=list('1234567')+['other'])
    bounds={}
    for field in ('length','jaccard'):
        bins,edges=pd.qcut(data[field],4,labels=['Q1','Q2','Q3','Q4'],retbins=True)
        data[field+'_bin']=bins
        bounds[field]=edges.tolist()
    data['dev_match']=data.train_match|data.validation_match
    rows=[]
    for kind in ['pH','EC','length_bin','jaccard_bin','train_match','validation_match','dev_match','has_X']:
        assert data[kind].notna().all()
        for k,g in data.groupby(kind,observed=False,sort=True):
            e=g.error
            rows.append(dict(kind=kind,group=str(k),n=len(g),small=len(g)<30,MAE=e.abs().mean(),
                             RMSE=np.sqrt((e**2).mean()),bias=e.mean(),mean_true=g.pHopt.mean(),
                             mean_pred=g.prediction.mean(),median_abs=e.abs().median(),
                             over=(e>0).mean(),under=(e<0).mean(),length_mean=g.length.mean(),
                             jaccard_mean=g.jaccard.mean(),extreme=(g.pH!='5–9').sum(),SSE=(e**2).sum()))
    frame=pd.DataFrame(rows)
    assert (frame.groupby('kind').n.sum()==len(data)).all()
    return frame,bounds
def analyze(data,dest):
    y,p=data.pHopt.to_numpy(float),data.prediction.to_numpy(float)
    assert np.isfinite(y).all() and np.isfinite(p).all() and data.row_id.is_unique
    np.testing.assert_array_equal(p-y,data.error)
    np.testing.assert_array_equal(abs(p-y),data.abs_error)
    estimates=metrics(y,p)
    boot=bootstrap(y,p)
    intervals=[]
    for key,point in estimates.items():
        samples=boot[key].dropna()
        lo,hi=np.quantile(samples,[.025,.975],method='linear') if len(samples) else (None,None)
        intervals.append(dict(metric=key,estimate=point,low=lo,high=hi,n_valid=len(samples)))
    pd.DataFrame(intervals).to_csv(dest/'metrics.csv',index=False)
    boot.to_csv(dest/'bootstrap.csv',index=False)
    frame,bounds=groups(data)
    frame.to_csv(dest/'groups.csv',index=False)
    top=data.sort_values(['abs_error','row_id'],ascending=[False,True]).head(10)
    top.to_csv(dest/'worst10.csv',index=False)
    assoc={}
    for a,b in [('length','abs_error'),('jaccard','abs_error'),('length','jaccard'),
                ('length','error'),('jaccard','error'),('pHopt','error')]:
        x,z=data[a].to_numpy(),data[b].to_numpy()
        assoc[a+'__'+b]=dict(Pearson=corr(x,z),Spearman=rho(x,z))
    e=p-y
    extreme=(y<5)|(y>9)
    sse=float((e**2).sum())
    summary=dict(n=len(y),metrics=estimates,ci=intervals,seed=SEED,bootstrap=B,quartile_edges=bounds,
                 correlations=assoc,small_n_below=30,bias=float(e.mean()),
                 hit05_count=int((abs(e)<=.5).sum()),hit10_count=int((abs(e)<=1).sum()),
                 extreme_n=int(extreme.sum()),extreme_sse_fraction=float((e[extreme]**2).sum()/sse) if sse else None,
                 worst10_extreme=int((~top.pHopt.between(5,9)).sum()),
                 worst10_sse_fraction=float((top.error**2).sum()/sse) if sse else None,
                 distribution=data[['pHopt','prediction','error','abs_error','length','jaccard']].describe().to_dict())
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary
if __name__=='__main__':
    pair_file=D/'pairs.csv'
    receipt=json.loads((D/'receipt.json').read_text())
    assert hashlib.sha256(pair_file.read_bytes()).hexdigest()==receipt['pairs_sha256']
    frame=pd.read_csv(pair_file,dtype={'EC':str},float_precision='round_trip')
    assert len(frame)==receipt['n']==1971
    print(analyze(frame,D)['ci'])
