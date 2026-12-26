"""Read only metadata, dev labels and validation stage artifacts. No prediction or model fitting."""
import ast,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd,joblib
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParamData import DIWV
out=Path(__file__).resolve().parent
d=out.parent/'models'
def read(name):return json.loads((d/name).read_text())
def csv(name):return pd.read_csv(d/name,index_col='row_id')
m=csv('metadata.csv')
y=csv('dev_labels.csv')
a=read('audit.json')
assert 'pHopt' not in m and list(m.index)==list(range(9855))
assert m[m.Split!='Testing'].Split.equals(y.Split)
assert hashlib.sha256('\n'.join(m.Sequence).encode()).hexdigest()==a['sequence_sha256']
tr,va,te=[m[m.Split==s].Sequence for s in ['Training','Validation','Testing']]
assert [len(tr),len(va),len(te)]==[7124,760,1971]
assert not set(tr)&set(va)
assert [te.isin(s).sum() for s in [tr,va]]==[20,4]
t=y.loc[tr.index,'pHopt']
assert t.equals(csv('train.csv').pHopt)
assert [t.lt(5).sum(),t.between(5,9).sum(),t.gt(9).sum()]==a['train_bins']
g=t.groupby(tr)
assert (g.nunique()>1).sum()==25 and g.size()[g.nunique()>1].sum()==52
assert tr.nunique()==7073 and tr.str.contains('X').sum()==40
print('Counts,unique,max length,windowed',[(len(s),s.nunique(),int(s.str.len().max()),int((s.str.len()>1022).sum())) for s in [tr,va,te]])
print('Train', t.mean(),t.std(),a['train_bins'],'exact matches tr-va/tr-te/va-te 0/20/4')
x=np.load(d/'traditional.npy')
cols=sum(read('groups.json').values(),[])
assert x.shape==(9855,437) and np.isfinite(x).all()
assert cols[:37]==list(csv('train.csv').columns[2:]) and len(set(cols))==437
np.testing.assert_allclose(x[tr.index,:37],csv('train.csv').iloc[:,2:])
rng=np.random.default_rng(42)
inds=list(rng.choice(y.index,100,replace=False))+list(tr[tr.str.contains('X')].index)
for i in inds:
 s=m.Sequence[i];c=s.replace('X','');n=len(c);p=ProteinAnalysis(c)
 pairs=Counter(a+b for a,b in zip(s,s[1:]) if 'X' not in (a,b))
 f=dict(length=len(s),mw=p.molecular_weight(),x_fraction=s.count('X')/len(s),pI=p.isoelectric_point(),
 acid_minus_base=sum((u in 'DE')-(u in 'KRH') for u in c)/n,gravy=p.gravy(),aromaticity=p.aromaticity(),
 instability=10*sum(DIWV[a][b]*k for (a,b),k in pairs.items())/n)
 for key,aa in zip(['helix','turn','sheet'],['EMALK','NPGSD','VIYFWLT']):f[key]=sum(u in aa for u in c)/n
 for ph in [4,7,10]:
  k='charge'+str(ph);f[k]=p.charge_at_pH(ph);f[k+'_norm']=f[k]/n
 for aa in 'ACDEFGHIKLMNPQRSTVWY':
  f['aac_'+aa]=c.count(aa)/n
  for bb in 'ACDEFGHIKLMNPQRSTVWY':f['dpc_'+aa+bb]=pairs[aa+bb]/pairs.total()
 np.testing.assert_allclose(x[i],[f[k] for k in cols],rtol=1e-11,atol=1e-11)
print('Independent checks 437 features',len(set(inds)),'dev rows including 40 X training')
src=ast.parse((d.parent/'esm/extract.py').read_text())
ns=dict(np=np,MAX_LEN=1022,STEP=894)
exec(compile(ast.Module([f for f in src.body if isinstance(f,ast.FunctionDef) and f.name=='windows'],[]),'windows','exec'),ns)
for L in set(m.Sequence.str.len())|{1,1022,1023,1916,1917,5000}:
 accum=np.zeros(L)
 for chunk,w in ns['windows'](np.arange(L)):
  assert len(chunk)<=1022
  accum[chunk]+=w
 np.testing.assert_allclose(accum,1/L)
print('Window mass 1/L PASS')
v=y.loc[va.index,'pHopt']
for i in range(6):
 name='M'+str(i);r=read(name+'.json');pr=csv(name+'_pred.csv')
 assert pr.index.equals(v.index)
 candidates=[]
 for j,row in enumerate(r['trials']):
  seed=row['seed'];k='trial'+str(j) if seed==42 else 'seed'+str(seed);p=pr[k];err=abs(p-v)
  scores=dict(RMSE=(err.pow(2).mean())**.5,MAE=err.mean(),R2=1-err.pow(2).sum()/((v-v.mean())**2).sum(),hit05=(err<=.5).mean(),hit10=(err<=1).mean())
  if i:scores.update(Pearson=p.corr(v),Spearman=p.rank().corr(v.rank()))
  else:assert row['Pearson']==row['Spearman']==None and np.allclose(p,t.mean())
  for key,val in scores.items():np.testing.assert_allclose(val,row[key],rtol=0,atol=1e-12)
  if seed==42:candidates.append((scores['RMSE'],scores['MAE'],j))
 _,_,idx=min(candidates)
 assert r['trials'][idx]==r['best'] and pr[name].equals(pr['trial'+str(idx)])
 if i in [1,2,3]:
  sc=joblib.load(d/(name+'.joblib'))[0]
  assert sc.n_samples_seen_==7124
  np.testing.assert_allclose(sc.mean_,x[tr.index,4:5].mean(0) if i==1 else x[tr.index,:sc.n_features_in_].mean(0),atol=1e-12)
 print(name,len(candidates),'seed42 candidates, RMSE',r['best']['RMSE'])
print('No started marker',not (d.parent/'evaluation/started.json').exists())
