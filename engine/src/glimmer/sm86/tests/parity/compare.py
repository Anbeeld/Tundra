"""Full-vocabulary FP64 KL and NLL on precisely aligned teacher-forced logits."""
from pathlib import Path
import numpy as np
import argparse, hashlib, json

V=202048
def scores(path,n):
    assert path.stat().st_size==n*V*4,path
    return np.memmap(path,dtype='<f4',mode='r',shape=(n,V))

def logprob(z):
    x=z.astype(np.float64)
    assert np.isfinite(x).all()
    x-=x.max(-1,keepdims=True)
    return x-np.log(np.exp(x).sum(-1,keepdims=True))

def stats(x):
    return dict(n=len(x),kl=x[:,0].mean(),p95=np.quantile(x[:,0],.95),
                max=x[:,0].max(),dnll=(x[:,2]-x[:,1]).mean(),
                ref_nll=x[:,1].mean(),nll=x[:,2].mean(),top1=x[:,3].mean(),
                teacher_agree=x[:,4].mean(),ref_agree=x[:,5].mean(),
                max_dlogit=x[:,6].max(),mean_abs_dlogit=x[:,7].mean())

def run(args,tag):
    accum=[]
    for case in json.loads((args.inputs/'inputs.json').read_text()):
        name,p,n=case['name'],case['p'],case['n']
        path=args.inputs/(name+'.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256']
        y=np.asarray(json.loads(path.read_text())[p:])
        assert len(y)==n
        ref=scores(args.data/(name+'.'+args.ref+'.f32'),n)
        pred=scores(args.data/(name+'.'+tag+'.f32'),n)
        res=[]
        for j in range(0,n,16):
            h=slice(j,j+16)
            a,b=logprob(ref[h]),logprob(pred[h])
            row=np.arange(len(a))
            r,s=a.argmax(1),b.argmax(1)
            delta=np.abs(ref[h].astype(np.float64)-pred[h])
            kl=(np.exp(a)*(a-b)).sum(1)
            assert np.isfinite(kl).all() and np.min(kl)>-1e-11
            res.append(np.stack([kl,-a[row,y[h]],-b[row,y[h]],r==s,s==y[h],r==y[h],delta.max(1),delta.mean(1)],1))
        arr=np.concatenate(res)
        accum.append(arr)
        np.save(args.inputs/f'{name}.{args.ref}.{tag}.metrics.npy',arr)
        print(json.dumps(dict(ref=args.ref,model=tag,prompt=name,**stats(arr))),flush=True)
    print(json.dumps(dict(ref=args.ref,model=tag,prompt='all',**stats(np.concatenate(accum)))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('modes',nargs='+')
    p.add_argument('--ref',default='meta')
    args=p.parse_args()
    for tag in args.modes:run(args,tag)
