"""Compare generated ID arrays and inspect final answers. No inference or network."""
from pathlib import Path
import argparse
import json
import re


def prefix(a, b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))


def read(file):
    for line in file.read_text().splitlines():
        if not line.startswith('{'):
            continue
        x = json.loads(line)
        assert x["rounds"] >= 0 and x["seconds"] >= 0
        assert bool(x["rounds"]) == (len(x["ids"]) > 1)
        assert abs(x["tok_s"]*x["seconds"] - len(x["ids"])+1) < 0.1
        assert abs(x["tau"]*x["rounds"] - len(x["ids"])+1) < 0.1
        yield x


def inspect(t, x):
    s = t.decode(x['ids'],skip_special_tokens=False)
    final = s.rsplit('<|message|>',1)[-1] if s.count('<|message|>')>=2 else ''
    final = final.split('<|eot|>')[0].split('<|end_of_text|>')[0].strip()
    x['eos'] = x['ids'][-1] in (200001,200008)
    if x['prompt'].startswith('P1'):
        markers = ['SpscRingBuffer','try_push','try_pop','push_batch','pop_batch','alignas(64)','main(','PASS']
        x['code_markers'] = [w for w in markers if w not in final]
        x['closed'] = final.endswith('```')
    if x['prompt'].startswith('P2'):
        a = [1,3]
        for n in range(2,21):
            a.append(4*a[-1]-3*a[-2]+2**n)
        expected = sum(a[:11])+a[20]%1000
        x['answer'] = bool(re.search(r'ANSWER:\s*'+str(expected)+r'\s*$',final))
    if x['prompt'].startswith('P3'):
        markers = ['1485','COBALT-FINCH','0x7F4C2A91','V-19','15','14.7']
        x['missing'] = [w for w in markers if w not in final]
    return final


def main():
    from tokenizers import Tokenizer
    cli = argparse.ArgumentParser()
    cli.add_argument('tokenizer',type=Path)
    cli.add_argument('logs',type=Path,nargs='+')
    cli.add_argument('--save',type=Path)
    cli.add_argument('--require-identical', action='store_true',
                     help='Fail if any output differs from the first ID array for its prompt name.')
    args = cli.parse_args()
    t = Tokenizer.from_file(str(args.tokenizer))
    refs = {}
    mismatches = 0
    for file in args.logs:
        for i,x in enumerate(read(file)):
            final = inspect(t,x)
            ids = x.pop("ids")
            x.update(log=file.name,index=i,count=len(ids))
            ref = refs.setdefault(x["prompt"],ids)
            x.update(lcp=prefix(ref,ids),equal=(ids==ref))
            mismatches += int(not x['equal'])
            if args.save is not None and x['prompt'].startswith('P') and final:
                args.save.mkdir(exist_ok=True)
                (args.save/(file.stem+f'-{i}.txt')).write_text(final)
            print(json.dumps(x))
    if not refs:
        raise SystemExit('no runner records')
    if args.require_identical and mismatches:
        raise SystemExit(f'{mismatches} output sequences differ')


if __name__=='__main__':
    main()
