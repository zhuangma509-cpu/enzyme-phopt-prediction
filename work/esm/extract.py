"""Extract frozen ESM-2 features locally. Run from project root, no labels required."""
import argparse, hashlib, json, time, sys, os, warnings
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch, esm

HERE = Path(__file__).resolve().parent
NAME = 'esm2_t30_150M_UR50D'
WEIGHT = HERE / (NAME + '.pt')
URL = 'https://dl.fbaipublicfiles.com/fair-esm/models/' + WEIGHT.name
MAX_LEN, STEP = 1022, 894
DIM, LAYER = 640, 30
def digest(b):
    return hashlib.sha256(b).hexdigest()

def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, array):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def windows(s):
    """Each residue contributes 1/L after averaging its window representations."""
    segments=[]
    cover=np.zeros(len(s), dtype=int)
    for a in range(0,len(s),STEP):
        end=min(a+MAX_LEN,len(s))
        segments.append((a,end))
        cover[a:end]+=1
        if end==len(s): break
    for a,b in segments:
        yield s[a:b], 1.0/(len(s)*cover[a:b])

def batches(order, seqs, tokens):
    batch=[]
    for i in order:
        if batch and ((len(seqs[i])+2)*(len(batch)+1)>tokens or len(batch)>=64):
            yield batch
            batch=[]
        batch.append(i)
    if batch: yield batch

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',type=Path,default=Path.home()/'下载/pHopt_data.csv')
    parser.add_argument('--tokens',type=int,default=4096)
    args=parser.parse_args()
    start=time.monotonic()
    torch.set_num_threads(3)
    assert torch.cuda.is_available(), 'Run in GPU-enabled environment'
    device=torch.cuda.get_device_properties(0)
    # Explicit projection by column name excludes all labels and metadata.
    seqs=pd.read_csv(args.csv,usecols=['Sequence'],keep_default_na=False)['Sequence'].tolist()
    assert seqs and all(s and set(s)<=set('ACDEFGHIKLMNPQRSTVWYX') for s in seqs)
    unique=list(dict.fromkeys(seqs))
    seq_hash=digest('\n'.join(seqs).encode('utf-8'))
    assert WEIGHT.stat().st_size==592774773
    sha=checksum(WEIGHT)
    pinned=HERE/'weights.sha256'
    if pinned.exists(): assert sha==pinned.read_text().split()[0]
    with torch.serialization.safe_globals([argparse.Namespace]):
        state=torch.load(WEIGHT,map_location='cpu',weights_only=True)
    # The optional contact regression head is unused by representation extraction.
    model,alphabet=esm.pretrained.load_model_and_alphabet_core(NAME,state)
    del state
    model.requires_grad_(False).eval().cuda()
    assert model.num_layers==LAYER and model.embed_dim==DIM
    converter=alphabet.get_batch_converter()
    print(device.name,sha,'rows',len(seqs),'unique',len(unique),'maxlen',max(map(len,seqs)),flush=True)
    settings=dict(model=NAME,weight_sha256=sha,layer=LAYER,torch=torch.__version__,
        fair_esm=version('fair-esm'),precision='CUDA autocast fp16, float32 pooling',
        max_window=MAX_LEN,window_stride=STEP,sequence_sha256=seq_hash,tokens=args.tokens)
    tag=digest(json.dumps(settings,sort_keys=True).encode())[:16]
    cache=HERE/f'unique-{tag}.npy'
    out=np.load(cache,allow_pickle=False) if cache.exists() else np.full((len(unique),DIM),np.nan,np.float32)
    assert out.shape==(len(unique),DIM) and out.dtype==np.float32
    todo=sorted(np.where(~np.isfinite(out).all(axis=1))[0].tolist(),key=lambda i:len(unique[i]))
    chunks=[b for b in batches([i for i in todo if len(unique[i])<=MAX_LEN],unique,args.tokens)]
    chunks.extend([[i] for i in todo if len(unique[i])>MAX_LEN])
    n_oom=0
    def embed(strings,amp=True,weights=None):
        _,_,tok=converter([(str(j),s) for j,s in enumerate(strings)])
        lens=torch.tensor(list(map(len,strings)))
        assert torch.equal((tok!=alphabet.padding_idx).sum(1),lens+2)
        with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
            z=model(tok.cuda(),repr_layers=[LAYER],return_contacts=False)['representations'][LAYER]
        residues=z[:,1:-1].float()
        if weights is not None:
            v=(residues[0]*torch.as_tensor(weights,device='cuda',dtype=torch.float32)[:,None]).sum(0)
        else:
            lens=lens.cuda()
            mask=torch.arange(residues.shape[1],device='cuda')[None,:]<lens[:,None]
            v=(residues*mask.unsqueeze(-1)).sum(1)/lens[:,None]
        v=v.cpu().numpy()
        if not np.isfinite(v).all(): raise FloatingPointError('Non-finite ESM representation')
        return v
    def process(batch):
        nonlocal n_oom
        try:
            if len(unique[batch[0]])>MAX_LEN:
                assert len(batch)==1
                out[batch[0]]=sum(embed([s],weights=w) for s,w in windows(unique[batch[0]]))
            else:
                out[batch]=embed([unique[i] for i in batch])
            return
        except torch.cuda.OutOfMemoryError:
            if len(batch)==1: raise
            n_oom+=1
        torch.cuda.empty_cache()
        mid=len(batch)//2
        process(batch[:mid])
        process(batch[mid:])
    # Compare pooled mixed precision embeddings to independently run FP32 singletons.
    ordered=sorted(unique,key=len)
    check=[ordered[0],next(s for s in ordered if 'X' in s),ordered[len(ordered)//2],ordered[-1][:MAX_LEN]]
    refs=np.stack([embed([s],amp=False)[0] for s in check])
    amped=np.concatenate([embed(check[:2]),embed(check[2:])])
    cosines=np.sum(refs*amped,axis=1)/(np.linalg.norm(refs,axis=1)*np.linalg.norm(amped,axis=1))
    print('fp32 vs AMP cosine',cosines,flush=True)
    assert np.min(cosines)>0.999
    done=len(unique)-len(todo)
    t0=time.monotonic()
    for idx,b in enumerate(chunks,1):
        process(b)
        done+=len(b)
        if idx==1 or idx%40==0 or idx==len(chunks):
            save(cache,out)
            print(f'batches {idx}/{len(chunks)}, unique {done}/{len(unique)}, {time.monotonic()-t0:.1f}s, peak {torch.cuda.max_memory_allocated()/2**20:.1f} MiB',flush=True)
    assert np.isfinite(out).all() and (np.linalg.norm(out,axis=1)>0).all()
    lookup={s:i for i,s in enumerate(unique)}
    features=out[[lookup[s] for s in seqs]]
    dest=HERE/'features.npy'
    save(dest,features)
    saved=np.load(dest,allow_pickle=False)
    assert all(np.array_equal(saved[i],out[lookup[s]]) for i,s in enumerate(seqs))
    assert saved.shape==(len(seqs),DIM) and saved.dtype==np.float32
    info=dict(**settings,source_url=URL,shape=list(features.shape),dtype=str(features.dtype),
        hash_recipe="sha256('\\n'.join(Sequence).encode('utf-8')), no trailing newline",
        features_sha256=checksum(dest),device=device.name,cuda=torch.version.cuda,
        total_memory_mib=device.total_memory/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        unique_sequences=len(unique),max_length=max(map(len,seqs)),min_length=min(map(len,seqs)),
        n_windowed_unique=sum(len(s)>MAX_LEN for s in unique),n_X_rows=sum('X' in s for s in seqs),
        frozen=True,pooling='Mean of residue positions including X, excluding BOS/EOS/PAD. Overlaps averaged at each position before pooling.',
        batch_strategy='Ascending length, padded token budget including BOS/EOS, cap 64 sequences, halve upon OOM',
        num_oom_splits=n_oom,resumed_unique=len(unique)-len(todo),wall_seconds=time.monotonic()-start,
        extraction_seconds=time.monotonic()-t0,check_lengths=list(map(len,check)),
        fp32_vs_amp_cosines=cosines.tolist(),max_abs_diff=float(np.max(np.abs(refs-amped))),
        python=sys.version,script_sha256=checksum(Path(__file__)))
    (HERE/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    print('Saved',dest,info['shape'],info['wall_seconds'],flush=True)

if __name__=='__main__': main()
