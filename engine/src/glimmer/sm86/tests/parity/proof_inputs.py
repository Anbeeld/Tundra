"""Prepare independently rounded dense operands and actual CPU GEMM results for the BF16 proof."""
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file,save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reference'))
from oracle import Source
from meta.linear import Packed,quantize_per_token_int8,_packed_linear

@torch.inference_mode()
def main(model,fixtures,out):
    torch.set_num_threads(6)
    src=Source(model/'packed-int4')
    for i in [0,3]:
        x=load_file(fixtures/f'layer{i}_bf16_qad.safetensors')
        raw=x['ffn_input']
        codes,scale=quantize_per_token_int8(raw)
        # INT8 storage collapses IEEE -0 to +0. Assert this does not
        # change any CPU linear or activation output, including its bits.
        values={'x':(codes.to(torch.int8)*scale).bfloat16()}
        assert torch.equal(values['x'],(codes*scale).bfloat16())
        for tag in ['gate','up']:
            p=Packed(src.packed(f'model.language_model.layers.{i}.mlp.{tag}_proj'))
            values[tag]=_packed_linear(raw,p)
            values[tag+'_w']=p._rows(slice(None))
            dense=torch.nn.functional.linear(values['x'],values[tag+'_w'])
            assert torch.equal(dense.view(torch.int16),values[tag].view(torch.int16))
        assert torch.equal(torch.nn.functional.silu(values['gate'])*values['up'],x['swiglu'])
        save_file(values,out/f'proof{i}.safetensors')
        print('CPU dense == CPU packed, CPU SwiGLU == Block A',i)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
