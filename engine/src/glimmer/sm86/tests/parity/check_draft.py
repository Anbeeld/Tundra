"""Full five-layer dense BF16 replay from the five target taps in a GLIMMER_AUDIT trace."""
from pathlib import Path
import argparse
import json
import sys
import torch as t
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reference'))
from oracle import Source,H,I,V,bf16_weights,conv,selector

@t.inference_mode()
def run(args):
    t.set_num_threads(8)
    prompt=json.loads(args.prompt.read_text())
    p=len(prompt)
    def read(dtype,*shape):
        n=1
        for d in shape:n*=d
        data=bytearray(f.read(n*dtype.itemsize))
        assert len(data)==n*dtype.itemsize
        return t.frombuffer(data,dtype=dtype).reshape(*shape)
    def b(*shape):return read(t.bfloat16,*shape)
    with open(args.trace,'rb') as f:
        taps=b((p+15)//16,5,16,H).transpose(1,2).reshape(-1,5*H)[:p]
        cache=b(5,2,2048,8,128)
        packed=b(16,5*H)
        ctx=b(16,H)
        residual,norm=b(16,H),b(16,H)
        prepared,branch,delta=b(16,H),b(16,H),b(16,1664)
        q,k,v,att=b(16,4096),b(16,1024),b(16,1024),b(16,4096)
        gate,up,projected=b(16,I),b(16,I),b(15,256)
        candidate=read(t.int32,15,16,2)
        lattice=read(t.float32,15,16,16)
        chosen,verified=read(t.int32,16),read(t.int32,16)
        assert not f.read(1)
    rem=(p-1)%16+1
    assert t.equal(packed[:rem],taps[-rem:]) and not packed[rem:].count_nonzero()
    src=Source(args.root/'packed-int4-assistant')
    tgt=Source(args.root/'packed-int4')
    def linear(x,w):
        return F.linear(x.float(),bf16_weights(*src.packed(w)).float()).bfloat16()
    def rms(x,w):
        return F.rms_norm(x.float(),(x.size(-1),),src[w+'.weight'].float(),eps=1e-5).bfloat16()
    def rope(x,w,pos):
        x=rms(x.reshape(len(x),-1,128),w)
        a,b=x.float().chunk(2,-1)
        theta=pos.float()[:,None,None]*(500000.**(-t.arange(64).float()/64))
        cs,sn=theta.cos(),theta.sin()
        return t.cat((a*cs-b*sn,b*cs+a*sn),-1).bfloat16()
    def compare(name,a,b):
        assert a.shape==b.shape
        x,y=a.flatten().float(),b.flatten().float()
        cos=float(F.cosine_similarity(x.double(),y.double(),dim=0))
        print(name,'cosine',round(cos,8),'same',round(float((x==y).float().mean()),6),
              'rel_l2',round(float((x-y).norm()/x.norm()),6),flush=True)
        assert cos>.97
    start=max(0,p-2048)
    context_pos=t.arange(start,p)
    noise_pos=t.arange(p,p+16)
    hidden=rms(linear(taps[start:],'fc'),'hidden_norm')
    compare('context',hidden[-rem:],ctx[:rem])
    ids=t.full((16,),201818,dtype=t.long)
    ids[0]=chosen[0]
    x=bf16_weights(*tgt.packed('model.language_model.embed_tokens',ids))
    if args.tok_norm:x=F.rms_norm(x.float(),(H,),eps=1e-5).bfloat16()
    mask=t.arange(start,p+16)[None,:]>noise_pos[:,None]-2048
    assert mask[:,-16:].all()
    for i in range(5):
        pre=f'layers.{i}.'
        sa=pre+'self_attn.'
        kc=rope(linear(hidden,sa+'k_proj'),sa+'k_norm',context_pos)
        vc=linear(hidden,sa+'v_proj').view(-1,8,128)
        compare(f'K{i}',kc,cache[i,0,context_pos%2048])
        compare(f'V{i}',vc,cache[i,1,context_pos%2048])
        y=rms(x,pre+'input_layernorm')
        _,z,_=conv(src,pre+'attention_conv',y,y)
        q0=rope(linear(z,sa+'q_proj'),sa+'q_norm',noise_pos)
        k0=rope(linear(z,sa+'k_proj'),sa+'k_norm',noise_pos)
        v0=linear(z,sa+'v_proj').view(-1,8,128)
        keys=t.cat([kc,k0]).repeat_interleave(4,1)
        values=t.cat([vc,v0]).repeat_interleave(4,1)
        scores=t.einsum('thd,shd->hts',q0.float(),keys.float())*(128**-.5)
        prob=scores.masked_fill(~mask,-t.inf).softmax(-1)
        a=t.einsum('hts,shd->thd',prob,values.float()).reshape(16,-1).bfloat16()
        if i==4:compare('attention4',a,att)
        x=x+conv(src,pre+'attention_conv',y,linear(a,sa+'o_proj'))[2]
        y=rms(x,pre+'post_attention_layernorm')
        _,z,_=conv(src,pre+'mlp_conv',y,y)
        a=F.silu(linear(z,pre+'mlp.gate_proj'))*linear(z,pre+'mlp.up_proj')
        x=x+conv(src,pre+'mlp_conv',y,linear(a,pre+'mlp.down_proj'))[2]
    compare('draft residual',x,residual)
    z=rms(x,'norm')
    compare('draft final',z,norm)
    unary=t.cat([F.linear(z[1:].float(),bf16_weights(*tgt.packed('lm_head',slice(j,j+2048))).float())
                 for j in range(0,V,2048)],1).bfloat16().float()
    top=unary.argsort(dim=-1,descending=True,stable=True)[:,:16]
    ref_scores,ref_ids=selector(src,top,unary.gather(1,top),z[1:],int(ids[0]))
    gpu_ids=candidate[...,1].long()
    gpu_logits=candidate[...,0].contiguous().view(t.float32)
    ref_lattice,path=selector(src,gpu_ids,gpu_logits,norm[1:],int(ids[0]))
    compare('selector',ref_lattice,lattice)
    # torch.argmax picks the first tied candidate. The CUDA implementation
    # resolves exact ties by the smallest vocabulary ID. Replay both rules.
    last=0
    for i in range(15):
        row=ref_lattice[i,last]
        ties=(row==row.max()).nonzero().flatten()
        if len(ties)>1:print('exact tie',i,'candidate IDs',gpu_ids[i,ties].tolist())
        last=int(ties[gpu_ids[i,ties].argmin()])
        assert int(gpu_ids[i,last])==int(chosen[i+1])
    print('first-index tie policy',int((path==chosen[1:]).sum()),'/15')
    assert t.equal(ref_ids,chosen[1:]),"independent dense draft mismatch"
    print('unary top-16 overlap',int((top[:,:,None]==gpu_ids[:,None,:]).any(2).sum()),'/240',
          'draft ID match',int((ref_ids==chosen[1:]).sum()),'/15','selector on same hidden/candidates (minimum ID) 15/15')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('root','prompt','trace'):ap.add_argument(key,type=Path)
    ap.add_argument('--tok-norm',action='store_true')
    run(ap.parse_args())
