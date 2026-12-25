"""Audit the Wave 3 matrix on saved JSONL. No GPU or model weights needed.

The plan has 6 prompts, 2 modes on 1 GPU and 3 on each of TP2, TP4 and
hybrid. Two extended P1 cases precede the paired 4-GPU rows. Durations
are per rank on the critical path. Roofline ratios refer to decode.
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from audit import read, prefix

PROMPTS = ['P1_code','P2_reason','P3_longctx','p512','p2048','p8192']
TOPOLOGIES = ['1','2','4','hybrid']
H, HEAD = 6656, 693428736
VERIFY = {'1':12977828864,'2':6490305536,'4':3270079488,
          'hybrid':3270079488+52*H*3*1024*132//256}
DRAFT, SHARDABLE, SECOND_KV = 1543502336, 1203671040, 35143680
BW = 888.2e6  # B/ms
STAGES = ('draft', 'verify', 'attn', 'comm', 'head', 'commit')


def physics(row):
    """Phase 1B optimistic stages, fixed 8K context. No launch latency."""
    t, dp = row['tp'], row['draft_tp']
    p = 4 if t == 'hybrid' else int(t)
    pa = 2 if t == 'hybrid' else p
    d = DRAFT - SHARDABLE + (SHARDABLE + SECOND_KV) / dp
    # Head weights are read twice, with a disjoint vocabulary on each rank.
    weights = d + VERIFY[t] + 2*HEAD/p
    attention = (max(115867648 / min(2,pa) / BW, 48855252992 / pa / 71e9)
                 + max(41943040 / dp / BW, 2684354560 / dp / 71e9))
    # Best-case reduce-scatter + all-gather traffic lower bound at 12 GB/s.
    # The realized 4-GPU butterfly has two full messages per rank instead.
    coefficient = lambda n: 2*(n-1)/n
    wire = {'fp32':4,'bf16':2}[row['wire']]
    payload = 16*H*wire*(52*(coefficient(pa)+coefficient(p))+10*coefficient(dp))
    stages = weights/BW + attention + payload/12e6
    return dict(bytes_rank=int(weights), bw_pct=100*weights/BW/row['ms'],
                ideal_ms=stages, ideal_pct=100*stages/row['ms'],
                ideal_tps=1000*row['tau']/stages)


def records(root, file):
    for i, x in enumerate(read(root / (file+'.out'))):
        x['source'] = file
        x['index'] = i
        x['case'] = Path(x['prompt']).stem
        x['count'] = len(x['ids'])
        x['eos'] = x['ids'][-1] in (200001,200008)
        x['sha_ids'] = hashlib.sha256(json.dumps(x['ids'],separators=(',',':')).encode()).hexdigest()
        x['pp_tps'] = x['n']/x['pp_s']
        x['ttft'] = x['pp_s'] + x['setup_s']
        x['warm'] = x['pp_s'] + x['seconds']
        assert abs(x['ttft'] + x['seconds'] - x['wall_s']) < .001
        assert abs(x['ms'] * x['rounds']/1000 - x['seconds']) < .001
        assert 1 <= x['tau'] <= 16
        if x['mode']=='graph':
            x.update(physics(x))
        yield x


def key(x):
    return x['tp'], x['precision'], x['wire'], x['case']


def write_table(path, rows):
    first = next(iter(rows))
    fields = [f for f in first if f != 'ids']
    with path.open('w') as f:
        csvfile = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        csvfile.writeheader()
        csvfile.writerows(rows)


def compare(a,b):
    return dict(first=a['source'],i=a['index'],second=b['source'],j=b['index'],
                case=a['case'],tp=b['tp'],mode=b['precision'],wire=b['wire'],
                n1=a['count'],n2=b['count'],common=prefix(a['ids'],b['ids']),
                same=a['ids']==b['ids'],ms1=a['ms'],ms2=b['ms'],gain_ms=a['ms']-b['ms'])


def stages(path):
    data = []
    for line in path.read_text().splitlines():
        if line.startswith('case '):
            _,tp,_,mode,wire,*_ = line.split()
            data.append(dict(tp=tp,mode=mode,wire=wire,values=[]))
        if line.startswith('stages '):
            values = dict(t.split('=') for t in line.split()[1:])
            data[-1]['values'].append({k:float(values.get(k,0)) for k in STAGES})
    for d in data:
        rows=d.pop('values')
        assert rows
        d['rounds']=len(rows)
        d.update({k:statistics.mean(r[k] for r in rows) for k in STAGES})
    return data


def run(root):
    primary = list(records(root,'full'))
    paired = list(records(root,'paired'))
    code = [r for r in paired if r['index'] in (0,19)]
    paired = [r for r in paired if r['index'] not in (0,19)]
    serial = list(records(root,'serial'))
    assert len(primary)==66 and len(paired)==54 and len(serial)==12
    assert {x['tp'] for x in code}=={'4','hybrid'} and all(x['case']=='P1_code' for x in code)
    expected = {(t,m,w,c) for t in TOPOLOGIES for c in PROMPTS
                for m,w in [('a8','fp32'),('mix','fp32'),('mix','bf16')]
                if t!='1' or w=='fp32'}
    refs = {key(x):x for x in primary}
    assert set(refs)==expected
    assert {key(x) for x in paired}=={k for k in expected if k[0]!='1'}
    assert all(x['draft_tp']==1 and x['mode']=='graph' for x in primary)
    assert all(x['draft_tp']==2 and x['mode']=='graph' for x in paired)
    assert {key(x) for x in serial}=={k for k in expected if k[0]=='1'}
    assert all(x['mode']=='serial' and x['tau']==1 for x in serial)
    write_table(root/'matrix.csv',primary+paired)
    write_table(root/'extended.csv',code)
    write_table(root/'serial.csv',serial)
    checks=[compare(refs[key(x)],x) for x in serial+paired]
    checks.extend(compare(refs['1','a8','fp32',x['case']],x)
                  for x in primary if x['precision']=='a8' and x['tp']!='1')
    write_table(root/'ids.csv',checks)
    for x in code:
        limited=refs[key(x)]
        assert x['ids'][:limited['count']]==limited['ids']
    for tag in ('profile','profile2'):
        if (root/(tag+'.err')).exists():
            write_table(root/(tag+'.csv'),stages(root/(tag+'.err')))
    mismatches=[c for c in checks if not c['same']]
    print('comparisons',len(checks),'mismatches',len(mismatches))
    for row in mismatches:
        print(row)
    if mismatches:
        raise SystemExit(1)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
