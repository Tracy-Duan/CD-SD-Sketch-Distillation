import argparse,json,hashlib,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from prepare import CATS, DATA

SEED=6302
class CNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Linear(64,len(CATS)))

def splits():
    result={}
    seen=set()
    for src in ('quick','tu'):
        if not all((DATA/f'{src}-{name}.npy').exists() for name in CATS):
            if src=='quick': raise FileNotFoundError('Prepare Quick Draw data first.')
            continue
        groups={s:([],[]) for s in ('train','val','test')}
        for j,name in enumerate(CATS):
            a=np.load(DATA/f'{src}-{name}.npy')
            ids=np.random.default_rng(SEED+j).permutation(len(a))
            aa=[]
            for i in ids:
                p=a[i]
                h=hashlib.blake2b(p.tobytes(),digest_size=16).digest()
                if h not in seen and p.max()>24:
                    seen.add(h)
                    aa.append(p)
            n=len(aa);k=int(.15*n)
            if k<2: raise ValueError((src,name,n))
            for s,data in zip(('train','val','test'),(aa[:-2*k],aa[-2*k:-k],aa[-k:])):
                groups[s][0].extend(data);groups[s][1].extend([j]*len(data))
        result[src]={s:(torch.tensor(np.asarray(x))[:,None].float()/255,torch.tensor(y)) for s,(x,y) in groups.items()}
    return result

@torch.inference_mode()
def eval_model(net,d):
    net.eval()
    x,y=d
    z=torch.cat([net(t) for t in x.split(256)])
    p=z.argmax(-1)
    cm=torch.bincount(y*len(CATS)+p,minlength=len(CATS)**2).reshape(len(CATS),-1)
    return dict(n=len(y), accuracy=(p==y).float().mean().item(),
                top3=(z.topk(3).indices==y[:,None]).any(1).float().mean().item(),
                confusion=cm.tolist())

def train(name,ds,epochs):
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=CNN()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    x,y=ds['quick']['train']
    xt,yt=ds['tu']['train'] if name=='mixed' else (None,None)
    trace=[]
    bsz=128
    for epoch in range(epochs):
        net.train()
        loss_sum=0.
        ids=torch.randperm(len(y),generator=gen)
        for q in ids.split(bsz):
            a,b=x[q],y[q]
            if xt is not None:
                m=len(q)//5
                t=torch.randint(len(yt),size=(m,),generator=gen)
                a,b=torch.cat([a[:len(q)-m],xt[t]]),torch.cat([b[:len(q)-m],yt[t]])
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(a),b)
            loss.backward(); opt.step();loss_sum+=loss.item()*len(q)
        scores={src:round(eval_model(net,d['val'])['accuracy'],5) for src,d in ds.items()}
        print(name,epoch+1,round(loss_sum/len(y),4),scores,flush=True)
        trace.append(dict(epoch=epoch+1,validation=scores,loss=loss_sum/len(y)))
    Path('out').mkdir(exist_ok=True)
    torch.save(net.state_dict(),f'out/{name}.pt')
    scripted=torch.jit.script(net.eval())
    scripted.save(f'out/{name}.torchscript')
    test={src:eval_model(net,d['test']) for src,d in ds.items()}
    return dict(epochs=trace,test=test)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--skip-baseline',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(4)
    ds=splits()
    assert len(ds)==2, 'both data sources are required'
    print({src:{split:len(y) for split,(_,y) in d.items()} for src,d in ds.items()},flush=True)
    report=dict(categories=CATS,seed=SEED,splits={src:{s:len(y) for s,(_,y) in d.items()} for src,d in ds.items()},models={})
    path=Path('out/metrics.json')
    if not args.skip_baseline:
        report['models']['quick_only']=train('quick_only',ds,args.epochs)
        path.write_text(json.dumps(report,indent=2))
    elif path.exists():
        old=json.loads(path.read_text())
        net=CNN()
        net.load_state_dict(torch.load('out/quick_only.pt',weights_only=True,map_location='cpu'))
        report['models']['quick_only']=old['models']['quick_only']
        report['models']['quick_only']['test']={src:eval_model(net,d['test']) for src,d in ds.items()}
    if 'tu' in ds:
        report['models']['mixed']=train('mixed',ds,args.epochs)
    path.write_text(json.dumps(report,indent=2))
    print({k:{s:round(v['accuracy'],4) for s,v in d['test'].items()} for k,d in report['models'].items()},flush=True)
