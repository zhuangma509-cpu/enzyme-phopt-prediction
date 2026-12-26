"""Tuning on validation only. One reusable estimator per model; preserve each trial's validation predictions."""
import time,itertools,json,sys,joblib
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import pearsonr,spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
from prepare import D,GROUPS,RULES,write,np,pd,sha

def metrics(y,p):
    err=p-y
    constant=np.ptp(p)==0
    return dict(RMSE=np.sqrt(np.mean(err**2)),MAE=np.mean(abs(err)),
                R2=1-np.sum(err**2)/np.sum((y-y.mean())**2),
                Pearson=None if constant else pearsonr(y,p).statistic,
                Spearman=None if constant else spearmanr(y,p).statistic,
                hit05=np.mean(abs(err)<=.5),hit10=np.mean(abs(err)<=1))

def features(m,idx):
    x=np.load(D/'traditional.npy',mmap_mode='r')
    if m in ['M0','M1']:
        # DummyRegressor ignores its input.
        i=sum(GROUPS.values(),[]).index('pI')
        return x[idx,i:i+1]
    if m=='M2':return x[idx,:37]
    if m in ['M3','M4','M5']:return x[idx]
    e=np.load(D.parent/'esm/features.npy',mmap_mode='r')
    assert len(e)==len(x) and e.shape[1] in [640,480] and e.dtype==np.float32
    return np.hstack([e[idx],x[idx]]) if m=='M8' else e[idx].astype(float)

def grid(m):
    if m=='M0':return [{}]
    axes=RULES.get(m,{'alpha':RULES['alpha']})
    return [dict(zip(axes,v)) for v in itertools.product(*axes.values())]

def fit(m,a,b,y,z,params,seed=42):
    t=time.monotonic()
    info={}
    if m=='M0': est=DummyRegressor()
    elif m=='M4': est=ExtraTreesRegressor(**params,random_state=seed,n_jobs=12)
    elif m=='M5':
        est=CatBoostRegressor(**params,loss_function='RMSE',eval_metric='RMSE',
                use_best_model=True,random_seed=seed,thread_count=12,allow_writing_files=False,verbose=False)
    elif m=='M7':
        scale=StandardScaler().fit(a)
        v=scale.transform(a)
        gamma=params['gamma_factor']/(v.shape[1]*v.var())
        est=make_pipeline(scale,SVR(kernel='rbf',C=params['C'],epsilon=params['epsilon'],gamma=gamma,cache_size=512))
        info['gamma']=gamma
    else:est=make_pipeline(StandardScaler(),Ridge(**params,solver='cholesky'))
    if m=='M5':
        est.fit(a,y,eval_set=(b,z))
        info.update(trees=est.tree_count_,iterations_run=len(est.get_evals_result()['validation']['RMSE']))
    elif m=='M7':
        est[-1].fit(v,y)
        info['support_vectors']=len(est[-1].support_)
    else:est.fit(a,y)
    p=est.predict(b)
    if m=='M4':est.set_params(n_jobs=1)
    row=dict(model=m,params=params,seed=seed,info=info,seconds=time.monotonic()-t,**metrics(z,p))
    print(m,params,seed,info,row['RMSE'],round(row['seconds'],2),flush=True)
    return row,p,est

def key(r):
    return r['RMSE'],r['MAE']

def choose(rows):
    threshold=min(r['RMSE'] for r in rows)
    tier={m:i for i,t in enumerate(RULES['tiers']) for m in t}
    return min((r for r in rows if r['RMSE']-threshold<.005),key=lambda r:(tier[r['model']],r['MAE'],*key(r),r['model']))

def tune(m):
    if m in ['M6','M7','M8']:
        metadata=json.loads((D.parent/'esm/metadata.json').read_text())
        assert metadata['sequence_sha256']==json.loads((D/'audit.json').read_text())['sequence_sha256']
        assert metadata['features_sha256']==sha(D.parent/'esm/features.npy')
    labels=pd.read_csv(D/'dev_labels.csv',index_col='row_id')
    tr,va=[labels.loc[labels.Split==name,'pHopt'] for name in ['Training','Validation']]
    a,b=features(m,tr.index.values),features(m,va.index.values)
    rows=[]
    predictions=pd.DataFrame(index=va.index)
    best=None
    def trial(params):return fit(m,a,b,tr.values,va.values,params)
    with ThreadPoolExecutor(max_workers=4) as pool:
        search=pool.map(trial,grid(m)) if m=='M7' else map(trial,grid(m))
        for i,(row,p,est) in enumerate(search):
            rows.append(row)
            predictions[f'trial{i}']=p
            if best is None or key(row)<key(best):
                best=row
                predictions[m]=p
                joblib.dump(est,D/f'{m}.joblib',compress=1)
    if m in ['M4','M5']:
        for seed in (43,44):
            row,p,_=fit(m,a,b,tr.values,va.values,best['params'],seed)
            predictions[f'seed{seed}']=p
            rows.append(row)
    predictions.to_csv(D/f'{m}_pred.csv')
    write(f'{m}.json',dict(best=best,trials=rows))

if __name__=='__main__':
    assert not (D/'lock.json').exists()
    with threadpool_limits(limits=3,user_api='blas'):
        for m in sys.argv[1:]:
            tune(m)
