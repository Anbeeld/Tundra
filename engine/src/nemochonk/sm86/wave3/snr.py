"""CPU weight-only probes. No assumption about token-level KL."""
import sys, json, collections
from pathlib import Path
import numpy as np

def group(name, shape):
    if name == 'output.weight':
        return 'Head'
    if not name.startswith('layers.') or len(shape) != 2 or shape[1] % 256 or not name.endswith('.weight'):
        return
    if '.shared_experts.' in name:
        return 'Shared'
    if '.ffn.ffn.' in name:
        return 'FFN'
    if '.routed_expert_' in name:
        return 'Latent'
    if '.attention.' in name:
        return 'GDP' if name.split('.')[1] in gdp else 'DSA'

def residual(x, bits):
    if bits == 4:
        y = x.reshape(-1,64).copy()
        for i in [1,2,4,8,16,32]:
            l,r = y.reshape(-1,2,i).transpose(1,0,2)
            l[:],r[:] = l+r,l-r
        y *= .125
        s = np.abs(y).max(1,keepdims=True)/7.5
        d = s.reshape(-1,4).max(1,keepdims=True).astype('f2').astype('f')
        s = (np.rint(s.reshape(-1,4)*255/np.maximum(d,1e-20)).clip(0,255)*d/255).reshape(-1,1)
        q = np.rint(y/np.maximum(s,1e-20)+7.5).clip(0,15)-7.5
    elif bits == 6:
        y = x.reshape(-1,16)
        s = np.abs(y).max(1,keepdims=True)/31
        d = (s.reshape(-1,16).max(1,keepdims=True)/127).astype('f2').astype('f')
        s = (np.rint(s.reshape(-1,16)/np.maximum(d,1e-20)).clip(0,127)*d).reshape(-1,1)
        q = np.rint(y/np.maximum(s,1e-20)).clip(-32,31)
    else:
        y = x.reshape(-1,32)
        s = (np.abs(y).max(1,keepdims=True)/127).astype('f2').astype('f')
        q = np.rint(y/np.maximum(s,1e-20)).clip(-127,127)
    return np.sum((y-q*s)**2,dtype='d')

files = {}
for p in sorted(Path(sys.argv[1]).glob('*.safetensors')):
    with open(p,'rb') as f:
        meta = json.loads(f.read(int.from_bytes(f.read(8),'little')))
        for k,v in meta.items():
            if 'shape' in v:
                files[k] = p, f.tell()+v['data_offsets'][0],v['shape'],v['dtype']
gdp = {k.split('.')[1] for k in files if k.endswith('attention.k_conv1d.weight') and k.startswith('layers.')}
agg = collections.defaultdict(lambda:np.zeros(8))
print('name group rows weights signal err8 err6 err4')
for k,(p,off,shape,dtype) in sorted(files.items()):
    g = group(k,shape)
    if not g:
        continue
    assert dtype=='BF16'
    n,m = shape
    rows = np.linspace(0,n-1,min(n,512 if g=='Head' else 64),dtype=int)
    x = (np.memmap(p,dtype='<u2',mode='r',offset=off,shape=(n,m))[rows].astype('<u4')<<16).view('f')
    a = np.array([np.sum(x*x,dtype='d')]+[residual(x,b) for b in [8,6,4]])
    print(k,g,len(rows),n*m,*a)
    agg[g] += np.r_[1,n*m,n*m*(33 if g in ['Shared','DSA','FFN'] and k[:-7]+'.qscale_weight' in files else
                              64 if g=='DSA' else 34)/32, len(rows), a*n/len(rows)]
print('group matrices weights wave1_bytes sampled_rows SNR8 SNR6 SNR4')
for g,a in agg.items():
    print(g,*a[:4].astype(int),*(10*np.log10(a[4]/a[5:])))
