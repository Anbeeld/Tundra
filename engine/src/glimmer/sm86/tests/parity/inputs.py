"""Fixed teacher continuations reconstructed from Phase 1 (without sampling)."""
import argparse, hashlib, json
from pathlib import Path
from tokenizers import Tokenizer

def main():
    p=argparse.ArgumentParser()
    for name in ('tokens','phase1','phase2','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--llama-eot', action='store_true', help='llama.cpp counts EOS for stop completions')
    a=p.parse_args()
    tok=Tokenizer.from_file(str(a.tokens))
    rows=json.loads(a.phase1.read_text())['runs']
    frame=json.loads((a.phase2/'runner-production.out').read_text().splitlines()[0])['ids']
    start,sep=frame.index(200023),frame.index(tok.token_to_id('<|eom|>'))
    assert start==2 and frame[sep+5]==200023
    data=[]
    for name in ('P1_code','P2_reason','P3_longctx'):
        prompt=json.loads((a.phase2/(name+'.json')).read_text())
        row=rows[name]
        assert len(prompt)==row['usage']['prompt_tokens']
        r,c=[tok.encode(row[k],add_special_tokens=False).ids for k in ['reasoning','content']]
        continuation=frame[:start+1]+r+frame[sep:sep+6]+c
        if a.llama_eot and row['finish_reason']=='stop':
            continuation.append(tok.token_to_id('<|eot|>'))
        # Native Muse counts the nine framing tokens and omits EOS from usage.
        print(name,len(prompt),len(continuation),row['usage']['completion_tokens'])
        assert len(continuation)==row['usage']['completion_tokens']
        ids=prompt+continuation
        path=a.out/(name+'.json')
        path.write_text(json.dumps(ids))
        data.append(dict(name=name,p=len(prompt),n=len(continuation),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (a.out/'inputs.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    main()
