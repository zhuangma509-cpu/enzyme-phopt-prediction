"""Run grouped permutation, lock all decisions and reload winner with no label access."""
from datetime import datetime,timezone
import os
from fit import *
def read(name):
    return json.loads((D/name).read_text())
def summarize(models):
    return [read(f'M{i}.json')['best'] for i in models]
def explain():
    rows=summarize(range(3,6))
    chosen=choose(rows)
    m=chosen['model']
    va=pd.read_csv(D/'dev_labels.csv',index_col='row_id').query('Split=="Validation"')
    x=features(m,va.index.values)
    y=va.pHopt.values
    model=joblib.load(D/f'{m}.joblib')
    rng=np.random.default_rng(42)
    idx=np.stack([rng.permutation(len(y)) for _ in range(30)])
    names=sum(GROUPS.values(),[])
    groups={**GROUPS,'AAC+ionization':GROUPS['AAC']+GROUPS['ionization']}
    table=[]
    details={}
    for name,cols in groups.items():
        ix=[names.index(i) for i in cols]
        inputs=np.tile(x,(len(idx),1))
        inputs[:,ix]=x[idx.ravel()][:,ix]
        p=model.predict(inputs).reshape(len(idx),-1)
        delta=np.sqrt(((p-y)**2).mean(axis=1))-chosen['RMSE']
        table.append(dict(model=m,group=name,n_features=len(ix),increase=delta.mean(),sd=delta.std(ddof=1)))
        details[name]=delta
    pd.DataFrame(details).to_csv(D/'perm_repeats.csv',index=False)
    pd.DataFrame(table).to_csv(D/'permutation.csv',index=False)
    stability=[]
    for name in ('M4','M5'):
        result=read(name+'.json')
        stability.extend([result['best'],*result['trials'][-2:]])
    pd.DataFrame(stability).to_csv(D/'stability.csv',index=False)
    print(pd.DataFrame(table),pd.DataFrame(stability)[['model','seed','RMSE']],sep='\n')

def blend(v,params):
    w=params['w']
    return w*v[params['traditional']]+(1-w)*v[params['esm']]

def lock():
    rows=summarize(range(9))
    labels=pd.read_csv(D/'dev_labels.csv',index_col='row_id',float_precision='round_trip')
    va=labels[labels.Split.eq('Validation')][['pHopt']].copy()
    for i,r in enumerate(rows):
        m=r['model']
        assert m==f'M{i}'
        pred=pd.read_csv(D/f'{m}_pred.csv',index_col='row_id',float_precision='round_trip')
        assert pred.index.equals(va.index)
        va[m]=pred[m]
        fresh=joblib.load(D/f'{m}.joblib').predict(features(m,va.index.values))
        np.testing.assert_allclose(fresh,va[m],atol=1e-10,rtol=0)
    left=choose(rows[:6])['model']
    right=choose(rows[6:8])['model']
    best_single=choose(rows)['model']
    raw_single=min(rows,key=key)['model']
    mix=[]
    mix_pred=pd.DataFrame(index=va.index)
    for j in range(11):
        params=dict(traditional=left,esm=right,w=j/10)
        p=blend(va,params)
        mix.append(dict(model='M9',params=params,**metrics(va.pHopt.values,p.values)))
        mix_pred[f'trial{j}']=p
    best=min(mix,key=key)
    write('M9.json',dict(best=best,trials=mix))
    va['M9']=mix_pred['M9']=blend(va,best['params'])
    mix_pred.to_csv(D/'M9_pred.csv')
    va.to_csv(D/'validation.csv')
    rows.append(best)
    pd.DataFrame(rows).to_csv(D/'scores.csv',index=False)
    champion=choose(rows)
    score={r['model']:r['RMSE'] for r in rows}
    ablations=[]
    for a,b in [(0,1),(1,2),(2,3),(3,4),(3,5),(3,6),(6,7),(6,8),(int(best_single[1]),9)]:
        ablations.append(dict(before=f'M{a}',after=f'M{b}',reduction=score[f'M{a}']-score[f'M{b}']))
    if best_single!=raw_single:
        ablations.append(dict(before=raw_single,after='M9',reduction=score[raw_single]-score['M9']))
    pd.DataFrame(ablations).to_csv(D/'ablation.csv',index=False)
    files=['rules.json','groups.json','metadata.csv','traditional.npy','../esm/features.npy','../esm/metadata.json',
           'prepare.py','fit.py','experiment.py','audit.json','scores.csv','validation.csv',
           'ablation.csv','permutation.csv','stability.csv','dev_labels.csv','train.csv']
    files+=[f'M{i}.joblib' for i in range(9)]+[f'M{i}.json' for i in range(10)]
    record=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                winner=champion['model'],selected=champion,minimum=min(rows,key=key)['model'],
                single=best_single,minimum_single=raw_single,ensemble=best['params'],
                within_margin=[r['model'] for r in rows if r['RMSE']-min(score.values())<.005],
                source_sha256=RULES['source_sha256'],files={f:sha(D/f) for f in files})
    write('pending.json',record)
    os.replace(D/'pending.json',D/'lock.json')
    print(record['selected'])

def predict_locked(split='Testing'):
    """Load the locked estimator only. No labels, source CSV access, tuning, or writes."""
    if split not in ['Validation','Testing']:raise ValueError(split)
    record=read('lock.json')
    winner=record['winner']
    params=record['ensemble']
    needed=[params['traditional'],params['esm']] if winner=='M9' else [winner]
    for f in ['rules.json','metadata.csv','traditional.npy','../esm/features.npy','prepare.py','fit.py','experiment.py']+[m+'.joblib' for m in needed]:
        if sha(D/f)!=record['files'][f]:raise ValueError('Changed since lock: '+f)
    meta=pd.read_csv(D/'metadata.csv',usecols=['Split','row_id'])
    ids=meta.loc[meta.Split.eq(split),'row_id'].values
    assert len(ids)=={'Validation':760,'Testing':1971}[split]
    data={m:joblib.load(D/f'{m}.joblib').predict(features(m,ids)) for m in needed}
    pred=blend(data,params) if winner=='M9' else data[winner]
    assert np.isfinite(pred).all()
    return pd.DataFrame(dict(row_id=ids,prediction=pred))
def check():
    record=read('lock.json')
    assert all(sha(D/f)==v for f,v in record['files'].items())
    pred=predict_locked('Validation')
    previous=pd.read_csv(D/'validation.csv')
    np.testing.assert_array_equal(pred.row_id,previous.row_id)
    np.testing.assert_allclose(pred.prediction,previous[record['winner']],atol=1e-10,rtol=0)
    print('PASS',record['winner'],len(pred),'max difference',max(abs(pred.prediction-previous[record['winner']])))
if __name__=='__main__':
    action=sys.argv[1]
    if action!='check' and (D/'lock.json').exists():raise RuntimeError('Already locked')
    with threadpool_limits(limits=3,user_api='blas'):
        {'explain':explain,'lock':lock,'check':check}[action]()
