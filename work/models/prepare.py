"""Read no Testing labels. row_id is zero-based input order excluding the header."""
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.SeqUtils.ProtParamData import DIWV
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent
SOURCE=Path.home()/'下载/pHopt_data.csv'
RULES=json.loads((D/'rules.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    (D/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
AA='ACDEFGHIKLMNPQRSTVWY'
LUT=np.full(256,20)
LUT[np.frombuffer(AA.encode(),dtype='u1')]=np.arange(20)
WEIGHTS=np.array([DIWV[x][y] for x in AA for y in AA])
GROUPS={'basic':['length','mw','x_fraction'],'ionization':['acid_minus_base','pI']+[f'charge{p}{s}' for p in [4,7,10] for s in ['', '_norm']],
        'other':['gravy','aromaticity','instability','helix','turn','sheet'],
        'AAC':['aac_'+a for a in AA], 'DPC':['dpc_'+a+b for a in AA for b in AA]}
def encode(seq):
    residues=LUT[np.frombuffer(seq.encode(),dtype='u1')]
    clean=seq.replace('X','')
    n=len(clean)
    aac=np.bincount(residues,minlength=21)[:20]/n
    ok=(residues[:-1]<20)&(residues[1:]<20)
    pairs=np.bincount((20*residues[:-1]+residues[1:])[ok],minlength=400)
    prot=ProteinAnalysis(clean)
    vals=[len(seq),prot.molecular_weight(),seq.count('X')/len(seq),
          (sum(clean.count(a) for a in 'DE')-sum(clean.count(a) for a in 'KRH'))/n, prot.isoelectric_point()]
    for ph in [4,7,10]:
        q=prot.charge_at_pH(ph)
        vals.extend([q,q/n])
    vals.extend([prot.gravy(),prot.aromaticity(),10*(pairs@WEIGHTS)/n,*prot.secondary_structure_fraction()])
    return np.concatenate([vals,aac,pairs/max(1,pairs.sum())])
def prepare():
    if (D/'lock.json').exists():raise RuntimeError('Already locked')
    start=time.monotonic()
    assert sha(SOURCE)==RULES['source_sha256']
    split=pd.read_csv(SOURCE,usecols=['Split']).Split
    sizes=split.value_counts().to_dict()
    assert sizes==dict(Training=7124,Validation=760,Testing=1971)
    data=pd.read_csv(SOURCE,usecols=['Sequence','EC Number','Accession','Organism'])
    assert set(''.join(data.Sequence))==set(AA+'X') and not data.isna().any().any()
    test=split.eq('Testing')
    # One physical line per record, parser skiprows uses 0 for the header.
    assert len(SOURCE.read_bytes().splitlines())==len(split)+1
    labels=pd.read_csv(SOURCE,skiprows=(split.index[test]+1).tolist(),usecols=['Split','pHopt'])
    labels.index=split.index[~test]
    assert labels.Split.equals(split[~test]) and np.isfinite(labels.pHopt).all()
    data['Split']=split
    data.index.name='row_id'
    data.to_csv(D/'metadata.csv')
    feat=pd.DataFrame(np.stack([encode(s) for s in data.Sequence]),columns=sum(GROUPS.values(),[]))
    assert np.isfinite(feat.values).all()
    for group in ['AAC','DPC']:
        np.testing.assert_allclose(feat[GROUPS[group]].sum(axis=1),1)
    np.save(D/'traditional.npy',feat.values)
    write('groups.json',GROUPS)
    tr=data[split.eq('Training')].copy()
    va=data[split.eq('Validation')].copy()
    tr['pHopt']=labels.pHopt
    tr['EC']=tr['EC Number'].str[0]
    extra=feat.loc[tr.index,GROUPS['basic']+GROUPS['ionization']+GROUPS['other']+GROUPS['AAC']]
    train=pd.concat([tr[['EC','pHopt']],extra],axis=1)
    train.index.name='row_id'
    train.to_csv(D/'train.csv')
    labels.to_csv(D/'dev_labels.csv',index_label='row_id')
    g=tr.groupby('Sequence').pHopt.agg(['size','nunique','min','max'])
    y=train.pHopt
    stats={'sizes':sizes,'sha256':sha(SOURCE),'md5':hashlib.md5(SOURCE.read_bytes()).hexdigest(),
           'sequence_sha256':hashlib.sha256('\n'.join(data.Sequence).encode()).hexdigest(),
           'n_unique':tr.Sequence.nunique(),'train_validation_overlap':len(set(tr.Sequence)&set(va.Sequence)),
           'containing_X':(train.x_fraction>0).sum(),'duplicate_groups':(g['size']>1).sum(),
           'duplicate_rows':g.loc[g['size']>1,'size'].sum(),
           'conflicting_groups':(g['nunique']>1).sum(),'conflicting_rows':g.loc[g['nunique']>1,'size'].sum(),
           'max_label_span':(g['max']-g['min']).max(),
           'train_ph':y.describe().to_dict(),'train_length':train.length.describe().to_dict(),
           'train_bins':[(y<5).sum(),y.between(5,9).sum(),(y>9).sum()],
           'pi_pearson':train.pI.corr(y),'pi_spearman':spearmanr(train.pI,y).statistic,
           'train_ec':train.groupby('EC').pHopt.describe().to_dict('index'),
           'shape':feat.shape,'seconds':time.monotonic()-start}
    assert stats['train_validation_overlap']==0
    write('audit.json',stats)
    print((D/'audit.json').read_text())
if __name__=='__main__':
    prepare()
