"""Read only lock inputs, evaluate models on Validation exclusively. Use -B."""
from check import *
import itertools,sys
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
e=d.parent/'esm'
meta=read('../esm/metadata.json')
assert meta['features_sha256']==sha(e/'features.npy') and meta['sequence_sha256']==a['sequence_sha256']
assert sha(e/'extract.py')==meta['script_sha256']
assert sha(e/(meta['model']+'.pt'))==meta['weight_sha256']
z=np.load(e/'features.npy')
assert z.shape==(9855,640) and z.dtype==np.float32 and np.isfinite(z).all() and np.all(np.linalg.norm(z,axis=1)>0)
codes,seq=pd.factorize(m.Sequence,sort=False)
cache=np.load(next(e.glob('unique-*.npy')))
assert len(seq)==len(cache)==9774
np.testing.assert_array_equal(cache[codes],z)
print('ESM full index, weights, extractor and matrix checks passed.',meta['features_sha256'])
if not (d/'lock.json').exists():sys.exit('Awaiting lock')
lock=read('lock.json');h=sha(d/'lock.json')
sys.path.insert(0,str(d.parent/'evaluation'))
from evaluate_once import verify_lock,augment
assert lock==verify_lock(h)
assert all(sha(d/f)==v0 for f,v0 in lock['files'].items())
sim=read('../evaluation/similarity.json')
assert sim['similarity_sha256']==sha(d/'../evaluation/similarity.csv') and sim['metadata_sha256']==sha(d/'metadata.csv')
assert augment(m,csv('../evaluation/similarity.csv')).index.equals(te.index)
print('Lock entry compatible',len(lock['files']),h)
val=csv('validation.csv')
assert val.pHopt.equals(v) and val.index.equals(va.index)
scores=pd.read_csv(d/'scores.csv',index_col='model')
tier=[0,1,2,3,4,4,5,7,6,8]
def name(i):return f'M{i}'
def select(ids):
 subset=scores.loc[list(map(name,ids))]
 return min([j for j in ids if subset.loc[name(j),'RMSE']-subset.RMSE.min()<.005],key=lambda j:(tier[j],subset.loc[name(j),'MAE'],subset.loc[name(j),'RMSE'],j))
left,right=name(select(range(6))),name(select(range(6,8)))
preds={}
for i in range(10):
 k=name(i)
 assert read(k+'.json')['best']['RMSE']==scores.loc[k,'RMSE']
 if i<6:continue
 obj=read(k+'.json')
 pre=csv(k+'_pred.csv')
 assert pre.index.equals(va.index)
 if i==9:grid=[dict(traditional=left,esm=right,w=j/10) for j in range(11)]
 elif i==7:grid=[dict(C=c,epsilon=eps,gamma_factor=g) for c,eps,g in itertools.product([1,10,100],[.05,.1],[1,.1])]
 else:grid=[dict(alpha=u) for u in [.1,1,10,100,1000,10000]]
 assert grid==[r['params'] for r in obj['trials']]
 checks=[]
 for j,r in enumerate(obj['trials']):
  p=pre[f'trial{j}']
  if i==9:
   w=j/10
   np.testing.assert_array_equal(p,w*val[left]+(1-w)*val[right])
  else:assert r['seed']==42
  err=(p-v).abs()
  stat=dict(RMSE=np.sqrt((err**2).mean()),MAE=err.mean(),R2=1-err.pow(2).sum()/((v-v.mean())**2).sum(),Pearson=p.corr(v),Spearman=p.rank().corr(v.rank()),hit05=(err<=.5).mean(),hit10=(err<=1).mean())
  for key,s in stat.items():np.testing.assert_allclose(s,r[key],rtol=0,atol=1e-12)
  checks.append((stat['RMSE'],stat['MAE'],j))
 j=min(checks)[2]
 assert obj['best']==obj['trials'][j] and pre[k].equals(pre[f'trial{j}']) and val[k].equals(pre[k])
 print(k,len(grid),grid[j],min(checks)[:2])
for i in sorted(set([6,7,8,select(range(6))])):
 k=name(i)
 mat=z.astype(float) if i in [6,7] else np.column_stack((z,x)) if i==8 else x
 est=joblib.load(d/(k+'.joblib'))
 if i in [6,7,8]:
  assert est[0].n_samples_seen_==7124
  np.testing.assert_allclose(est[0].mean_,mat[tr.index].mean(0),atol=1e-12)
  np.testing.assert_allclose(est[0].var_,mat[tr.index].var(0),atol=1e-12)
  if i==7:
   for r in read('M7.json')['trials']:np.testing.assert_allclose(r['info']['gamma'],r['params']['gamma_factor']/640,rtol=1e-12)
 preds[k]=est.predict(mat[va.index])
 np.testing.assert_allclose(preds[k],val[k],atol=1e-10,rtol=0)
w=lock['ensemble']['w']
preds['M9']=w*preds[left]+(1-w)*preds[right]
np.testing.assert_allclose(preds['M9'],val.M9,atol=1e-10,rtol=0)
win=name(select(range(10)))
assert win==lock['winner'] and name(select(range(9)))==lock['single']
assert scores.RMSE.idxmin()==lock['minimum'] and scores.RMSE.iloc[:9].idxmin()==lock['minimum_single']
assert lock['within_margin']==scores.index[scores.RMSE-scores.RMSE.min()<.005].tolist()
ab=pd.read_csv(d/'ablation.csv')
pairs=[(0,1),(1,2),(2,3),(3,4),(3,5),(3,6),(6,7),(6,8),(select(range(9)),9)]
if lock['single']!=lock['minimum_single']:pairs.append((int(lock['minimum_single'][1:]),9))
assert len(ab)==len(pairs)
for row,(i,j) in zip(ab.itertuples(),pairs):
 assert (row.before,row.after)==(name(i),name(j))
 np.testing.assert_allclose(row.reduction,scores.RMSE[row.before]-scores.RMSE[row.after],atol=1e-12)
print(ab.to_string(index=False))
assert sha(d/'lock.json')==h
print('Validated',win,'within margin',lock['within_margin'],'max difference',np.max(np.abs(preds[win]-val[win])))
print('Started markers', [s for s in ['started.json','opening.json','predictions.csv','pairs.csv','receipt.json'] if (d.parent/'evaluation'/s).exists()])
