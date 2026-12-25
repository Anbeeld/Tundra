"""Generate exact chat prompts and separate, explicitly padded benchmark inputs."""
from pathlib import Path
import os, sys, json, hashlib
from transformers import AutoTokenizer

p, m, f = map(Path, sys.argv[1:4])
tok = AutoTokenizer.from_pretrained(m / 'packed-int4', local_files_only=True)
for path, length in zip(sorted((p/'prompts').glob('P*.txt')), (512, 2048, 8192)):
    effort='high' if path.stem.startswith('P2') else 'low'
    msgs=[dict(role='user', content=path.read_text())]
    ids=tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                reasoning_effort=effort, current_date=os.getenv('CHAT_DATE','2026-12-18'),
                                return_dict=False)
    print(path.stem, len(ids), ids[:5], ids[-5:], hashlib.sha256(bytes(path.read_bytes())).hexdigest())
    (f/(path.stem+'.json')).write_text(json.dumps(ids))
    # Keep the user question and the generation suffix in the long case.
    pad=tok.encode(' ',add_special_tokens=False)[0]
    cut=len(ids)-length
    synthetic=ids[:149]+ids[149+cut:] if cut>0 else ids[:149]+[pad]*(-cut)+ids[149:]
    assert len(synthetic)==length
    (f/('p'+str(length)+'.txt')).write_text(' '.join(map(str,synthetic)))
