"""One full pass over 10,000 distinct QuickDraw training sketches per class."""
from pathlib import Path
import argparse, hashlib, json, math, time
import numpy as np
import torch
from train import CATS,CNN,SEED,splits,eval_model

root=Path('scale10k')
out=root/'result'
N_PER=10000
BASE_STEPS=4*math.ceil(105000/128)

def digest(img): return hashlib.blake2b(img.tobytes(),digest_size=16).digest()
def as_uint8(t): return (t[:,0].numpy()*255).round().astype(np.uint8)
def assemble(ds):
    path=root/'training-ink.npy'
    path.parent.mkdir(exist_ok=True)
    prevx,prevy=ds['quick']['train']
    old=as_uint8(prevx)
    oldy=prevy.numpy()
    assert len(old)==105000
    reserved={}
    for domain in ds:
        for spl,(x,y) in ds[domain].items():
            if domain=='quick' and spl=='train': continue
            reserved[domain+'/'+spl]=as_uint8(x)
    protected=set(digest(a) for r in reserved.values() for a in r)
    seen=set(digest(a) for a in old)
    assert len(seen)==len(old) and not seen.intersection(protected)
    seen.update(protected)
    arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(CATS)*N_PER,28,28))
    audit=[]
    for j,c in enumerate(CATS):
        originals=old[oldy==j]
        start=j*N_PER
        arr[start:start+len(originals)]=originals
        new=np.load(root/f'ink/{j:03}.npy',mmap_mode='r')
        written=len(originals); repeated=0; blanks=0
        for a in new:
            if a.max()<=24: blanks+=1;continue
            h=digest(a)
            if h in seen: repeated+=1;continue
            seen.add(h)
            arr[start+written]=a
            written+=1
            if written==N_PER:break
        if written!=N_PER: raise RuntimeError((c,written,repeated,blanks))
        audit.append(dict(category=c,old=len(originals),new=written-len(originals),
                          duplicates_skipped=repeated,blanks_skipped=blanks,train=written))
        if (j+1)%25==0: print('assembled classes',j+1,flush=True)
    arr.flush()
    return arr, audit, {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in reserved.items() if not k.endswith('/train')}

def macro(t):
    c=np.asarray(t['confusion'])
    d=2*c.diagonal(); n=c.sum(0)+c.sum(1)
    return float(np.divide(d,n,out=np.zeros_like(d,dtype=float),where=n>0).mean())

def evaluate(net,ds,split):
    out={}
    for key,d in ds.items():
        v=eval_model(net,d[split]); v['macro_f1']=macro(v)
        out[key]=v
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads)
    ds=splits()
    st=time.monotonic()
    large,audit,holdout_hashes=assemble(ds)
    print('prepared training set',len(large),'seconds',round(time.monotonic()-st,1),flush=True)
    xt,yt=ds['tu']['train']
    torch.manual_seed(SEED);gen=torch.Generator().manual_seed(SEED)
    net=CNN().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    ids=torch.randperm(len(large),generator=gen).numpy()
    out.mkdir(exist_ok=True)
    stages={}
    st=time.monotonic()
    processed=0
    for step,start in enumerate(range(0,len(ids),103),1):
        q=ids[start:start+103]
        processed+=len(q)
        nq=len(q); nt=25 if nq>=100 else round(nq*25/103)
        tx=torch.randint(len(yt),size=(nt,),generator=gen)
        qx=torch.tensor(large[q])[:,None].float().mul_(1./255)
        x=torch.cat((qx,xt[tx])).contiguous(memory_format=torch.channels_last)
        y=torch.cat((torch.from_numpy(q//N_PER),yt[tx]))
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(net(x),y)
        loss.backward()
        opt.step()
        if step%2000==0:
            print('step',step,'loss',round(loss.item(),4),'seconds',round(time.monotonic()-st,1),flush=True)
        if step in (BASE_STEPS, math.ceil(len(ids)/103)):
            stage='matched_steps' if step==BASE_STEPS else 'full_pass'
            val=evaluate(net,ds,'val')
            checkpoints={'steps':step,'quick_draw_exposures':processed,
                         'validation':{s:{k:z for k,z in d.items() if k!='confusion'} for s,d in val.items()}}
            checkpoints['test']=evaluate(net,ds,'test')
            checkpoints['seconds_since_training_start']=round(time.monotonic()-st,2)
            stages[stage]=checkpoints
            torch.save(net.state_dict(),out/f'{stage}.pt')
            net.train()
            print(stage,'step',step,'val',{k:round(v['accuracy'],5) for k,v in val.items()},flush=True)
    artifact=torch.jit.script(net.eval().to(memory_format=torch.contiguous_format))
    artifact.save(str(out/'full_pass.torchscript'))
    report={'categories':CATS,'quick_draw_train_per_class':N_PER,'audit':audit,
            'holdout_tensor_payload_sha256':holdout_hashes, 'validation_test_unchanged':True,
            'stages':stages,'baseline_metrics_file':'out/metrics.json'}
    (out/'metrics-10k.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
