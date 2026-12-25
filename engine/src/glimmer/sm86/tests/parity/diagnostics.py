"""First greedy fork on a common teacher prefix and paired uncertainty diagnostics."""
import json
from pathlib import Path
import sys
import numpy as np
from compare import scores

def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.startswith('{')]

def lcp(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))

def margins(path,ref,data):
    cases=json.loads((path/'inputs.json').read_text())
    old=read(path/'vanilla.out')
    new=read(path/'final.out')
    iso=read(path/'single.out')
    assert len(old)==len(new)==len(iso)==12
    for a,b,c in zip(old,new,iso):
        assert b['ids']==c['ids']
        assert b['precision']==a['precision'] and b['prompt']==a['prompt']
        case=next(z for z in cases if z['name']+'.json'==a['prompt'])
        teacher=json.loads((path/a['prompt']).read_text())[case['p']:]
        i=lcp(a['ids'],b['ids'])
        if i>=min(len(a['ids']),len(b['ids'])) or i>=len(teacher) or a['ids'][:i]!=teacher[:i]:
            continue
        x,y=a['ids'][i],b['ids'][i]
        def get(root,mode):
            raw=scores(root/(case['name']+'.'+mode+'.f32'),case['n'])[i]
            return [int(raw.argmax()),float(raw[x]),float(raw[y])]
        m=a['precision']
        left,right=get(ref,m),get(data,m)
        # Forward one token at a time or pad future slots with teacher input.
        # Causal logits must pick the same argmax on this shared prefix.
        assert (left[0],right[0])==(x,y),(case,m,left,right,x,y)
        print(json.dumps(dict(prompt=case['name'],mode=m,index=i,original=x,fixed=y,
                              old_scores=left,new_scores=right,meta=get(ref,'meta'),llama=get(ref,'llama'))))

def paired(path):
    cases=json.loads((path/'inputs.json').read_text())
    rng=np.random.default_rng(365)
    for candidate,base in [('mix','a8'),('mix4a2bf16','a8'),('mix4a2bf16','mix4a2fp32'),('a16','a8')]:
        def read_metric(case,mode):
            x=np.load(path/(case['name']+'.meta.'+mode+'.metrics.npy'))
            assert x.shape==(case['n'],8)
            return x[:,[0,2,3]]
        numerator=np.zeros((10000,3))
        observed=[]
        # Independently sample circular 64-token blocks within each response.
        # Three fixed prompts cannot estimate population-level noninferiority.
        for case in cases:
            d=read_metric(case,candidate)-read_metric(case,base)
            observed.append(d)
            n=len(d)
            cumulative=np.cumsum(np.vstack([np.zeros((1,3)),d,d[:64]]),axis=0)
            for i in range(0,n,64):
                lo=rng.integers(0,n,size=len(numerator))
                numerator+=cumulative[lo+min(n-i,64)]-cumulative[lo]
        seq=np.vstack(observed)
        q=np.quantile(numerator/len(seq),[.025,.975],axis=0).T
        print(json.dumps(dict(model=candidate,base=base,n=len(seq),order=['dKL','dNLL','dTop1'],
                              delta=seq.mean(axis=0).tolist(),percentile95=q.tolist())))

if __name__=='__main__':
    path,data=map(Path,sys.argv[1:])
    margins(path,data,data/'fixed')
    paired(path/'fixed')
