"""Standalone read-only audit of saved formal evaluation artifacts."""
from pathlib import Path
import hashlib,json,collections
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
if not __debug__: raise RuntimeError
base=Path(__file__).resolve().parents[1]
E=base/'evaluation'; M=base/'models'
def js(f,d=E): return json.loads((d/(f+'.json')).read_text())
def read(f,d=E): return pd.read_csv(d/(f+'.csv'),float_precision='round_trip')
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b): np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)
L=js('lock',M)
a,b,c,s=map(js,['started','opening','receipt','summary'])
assert L['timestamp_utc']<a['utc']<b['utc']<c['utc']
assert L['winner']==a['winner']==c['winner']=='M7' and L['selected']==js('M7',M)['best']
assert digest(M/'lock.json')==a['lock_sha256']==b['lock_sha256']==c['lock_sha256']
assert digest(E/'pairs.csv')==c['pairs_sha256']
assert digest(E/'predictions.csv')==b['predictions_sha256']==c['predictions_sha256']
assert c['source_sha256']==L['source_sha256']==js('audit',M)['sha256']==js('rules',M)['source_sha256']
for root,items in [(M,L['files']),(E,a['scripts'])]:
    for f,h in items.items(): assert digest(root/f)==h,f
assert digest(E/'similarity.csv')==js('similarity')['similarity_sha256']
print('M7 lock files',len(L['files']),'scripts',len(a['scripts']),'hash chain OK')
m=read('metadata',M)
assert m.row_id.tolist()==list(range(9855)) and m.Split.value_counts().to_dict()==dict(Training=7124,Validation=760,Testing=1971)
t=m[m.Split=='Testing'].reset_index(drop=True)
d=read('pairs'); p=read('predictions'); sim=read('similarity')
assert len(d)==s['n']==c['n']==1971 and list(p)==['row_id','prediction']
for x in [t.drop(columns=['Sequence','Split']),p,sim]: pd.testing.assert_frame_equal(x,d[x.columns],check_exact=True)
tr=m[m.Split=='Training']; va=m[m.Split=='Validation']
seq=t.Sequence
for k,v in dict(length=seq.str.len(),EC=t['EC Number'].str.strip().str[0].astype(int),train_match=seq.isin(tr.Sequence),validation_match=seq.isin(va.Sequence),has_X=seq.str.contains('X'),test_duplicate=seq.duplicated(False)).items():
    np.testing.assert_array_equal(d[k],v)
print('1971 ordered ids, predictions and metadata OK')
def grams(q): return {g for g in zip(q,q[1:],q[2:]) if 'X' not in g}
inv=collections.defaultdict(list)
lens=[]
for j,q in enumerate(tr.Sequence):
    gs=grams(q); lens.append(len(gs))
    for g in gs: inv[g].append(j)
inv={g:np.asarray(ids) for g,ids in inv.items()}
lens=np.array(lens)
for q,r in zip(seq,sim.itertuples()):
    gs=grams(q)
    hits=np.bincount(np.concatenate([inv[g] for g in gs if g in inv]),minlength=len(tr))
    denom=lens+len(gs)-hits
    score=hits/denom; idx=score.argmax()
    assert tuple(r)[2:]==(tr.index[idx],len(gs),lens[idx],hits[idx],denom[idx],score[idx],(score==score[idx]).sum())
print('Jaccard full search OK',len(tr)*len(t))
y=d.pHopt.to_numpy(); z=p.prediction.to_numpy(); e=z-y; u=abs(e)
assert np.isfinite(e).all()
close(d.error,e);close(d.abs_error,u)
def scores(x,h):
    return [root_mean_squared_error(x,h),mean_absolute_error(x,h),r2_score(x,h),pearsonr(x,h).statistic,spearmanr(x,h).statistic,np.mean(abs(x-h)<=.5),np.mean(abs(x-h)<=1)]
names='RMSE MAE R2 Pearson Spearman hit05 hit10'.split()
vals=scores(y,z)
close(vals,[s['metrics'][k] for k in names])
assert s['seed']==42 and s['bootstrap']==2000
draws=np.random.default_rng(42).choice(len(y),(2000,len(y)),replace=True)
results=np.array([scores(y[i],z[i]) for i in draws])
stored=read('bootstrap')[names].to_numpy()
close(results,stored)
ci=np.percentile(results,[2.5,97.5],axis=0)
for df in [read('metrics'),pd.DataFrame(s['ci'])]:
    assert list(df.metric)==names and df.n_valid.eq(2000).all()
    close(df.estimate,vals);close(df[['low','high']].values,ci.T)
print('bootstrap 2000 max diff',abs(results-stored).max())
for name,v,(lo,hi) in zip(names,vals,ci.T): print(name,round(v,9),round(lo,9),round(hi,9))
assert sum(u<=.5)==s['hit05_count']==1149 and sum(u<=1)==s['hit10_count']==1605
ext=(y<5)|(y>9)
close(e.mean(),s['bias'])
assert sum(ext)==s['extreme_n']==119
ix=np.lexsort((d.row_id,-u))[:10]
pd.testing.assert_frame_equal(d.iloc[ix].reset_index(drop=True),read('worst10'),check_exact=True)
assert sum(ext[ix])==s['worst10_extreme']==10
for sel,k in [(ext,'extreme'),(ix,'worst10')]:close(sum(e[sel]**2)/sum(e**2),s[k+'_sse_fraction'])
for key,v in s['correlations'].items():
    x,h=(d[f] for f in key.split('__'))
    close([pearsonr(x,h).statistic,spearmanr(x,h).statistic],[v['Pearson'],v['Spearman']])
for col,info in s['distribution'].items():close(d[col].describe().loc[list(info)].values,list(info.values()))
keys=dict(pH=np.where(y<5,'<5',np.where(y>9,'>9','5–9')),EC=d.EC.astype(str),dev_match=d.train_match|d.validation_match)
for col in ['has_X','train_match','validation_match']:keys[col]=d[col]
for col in ['length','jaccard']:
    edges=np.percentile(d[col],[0,25,50,75,100])
    close(edges,s['quartile_edges'][col])
    keys[col+'_bin']=np.array(list('1234'))[np.searchsorted(edges[1:-1],d[col])]
    keys[col+'_bin']=['Q'+k for k in keys[col+'_bin']]
g=read('groups')
assert len(g)==27 and not g.duplicated(['kind','group']).any()
assert g.groupby('kind').n.sum().to_dict()==dict.fromkeys(keys,1971)
for r in g.itertuples():
    i=np.asarray(keys[r.kind]).astype(str)==r.group
    assert i.sum()==r.n and (r.n<30)==r.small and sum(ext[i])==r.extreme
    close((e[i]**2).sum(),r.SSE)
    if not r.n:
        assert (r.kind,r.group)==('EC','other') and np.isnan(tuple(r)[5:15]).all()
        continue
    close([u[i].mean(),np.sqrt((e[i]**2).mean()),e[i].mean(),y[i].mean(),z[i].mean(),np.median(u[i]),(e[i]>0).mean(),(e[i]<0).mean(),d.length[i].mean(),d.jaccard[i].mean()],tuple(r)[5:15])
    if r.kind=='pH':print(r.group,r.n,r.bias,'over',sum(e[i]>0),'under',sum(e[i]<0))
print('27 groups, correlations, distributions, top10 OK',d.row_id.iloc[ix].tolist())
print('PASS. Cannot independently verify original labels, execution count, or model output provenance from saved artifacts alone.')
