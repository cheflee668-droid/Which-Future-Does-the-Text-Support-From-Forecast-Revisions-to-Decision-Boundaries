"""Frozen reader on two true issue times in both orders and on redacted current reports."""
from pathlib import Path
import argparse
import hashlib
import re
import time
import json

import numpy as np

import visibility
from issues import CUTOFF, SITES


def qualitative(text):
    # Keep e.g. "Much colder" from "Much colder with lows around 10".
    text = re.sub(r'\s+with (?=(?:highs?|lows?)\b)', '. ', text, flags=re.I)
    text = re.sub(r'\b(?:near steady temperatures?|temperatures?|highs?|lows?|'
                  r'wind chill(?: values?)?|heat index(?: values?)?)\b[^.]*\.\s*', '', text, flags=re.I)
    return ' '.join(text.split())


def news(pair, order):
    ordered = [pair['earlier'], pair['current']]
    if order == 'new_first':
        ordered.reverse()
    return '\n'.join('Sent at '+r['sent'].replace('T', ' ')+' UTC. '+r['text'] for r in ordered)


def jobs():
    issues = visibility.read('issues.json')
    for st in SITES:
        for key, opts in visibility.questions(st, True):
            _, _, date, condition, period = key.split('/')
            if date <= CUTOFF or condition != 'current':
                continue
            pair = issues[st+'/'+date]
            text = pair['current']['text']
            assert all(p.count(text) == 1 for p in opts)
            for mode in ('old_first', 'new_first', 'qualitative'):
                if mode == 'qualitative':
                    report = qualitative(text)
                    assert not re.search(r'\b(?:highs?|lows?|temperatures?|chill|heat index|zero)\b', report, re.I)
                else:
                    report = 'Use the most recent issue for both periods.\n'+news(pair, mode)
                yield '/'.join([st,date,mode,period]), [p.replace(text,report) for p in opts]


def run(folder):
    data = dict(jobs())
    assert len(data) == 112*3*2
    assert all(len(p) == 5 for p in data.values())
    if folder is None:
        print('PASS 112 cases, 3 conditions, 2 periods and 5 rotations, no outcome access')
        return
    assert not Path('language.npz').exists() and not Path('language.json').exists()
    name = 'Qwen/Qwen2.5-7B-Instruct'
    revision = visibility.verify(folder, name)
    print(name, revision, flush=True)
    import torch
    import transformers
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(folder), local_files_only=True, use_safetensors=True, dtype=torch.bfloat16).eval().cuda()
    tok = transformers.AutoTokenizer.from_pretrained(str(folder),local_files_only=True,padding_side='right')
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    files = ['models.json','visibility.py','issues.py','issues.json','language.md','language_infer.py']
    files.extend(st+s for st in SITES for s in ('_inputs.json','_sun.npz'))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.time()
    parts=[]
    tokens=0
    with torch.inference_mode():
        ids = [tok.encode(k,add_special_tokens=False) for k in 'ABCDE']
        assert all(len(x)==1 for x in ids)
        W = model.get_output_embeddings().weight[[x[0] for x in ids]]
        prompts = [tok.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,
                                          tokenize=False) for g in data.values() for q in g]
        for i in range(0,len(prompts),8):
            x=tok(prompts[i:i+8],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
            last=x.attention_mask.sum(1)-1
            state=model.model(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
            h=state[torch.arange(len(last),device='cuda'),last]
            parts.append(torch.nn.functional.linear(h,W).float().cpu().numpy())
            tokens+=int(x.attention_mask.sum())
            if len(parts)%40==0:
                print(len(parts),round(time.time()-start,2),flush=True)
    torch.cuda.synchronize()
    logits=np.concatenate(parts).reshape(-1,5,5)
    assert np.isfinite(logits).all()
    with open('language.npz','xb') as f:
        np.savez_compressed(f, keys=np.asarray(list(data)), logits=logits)
    record=dict(name=name,revision=revision,parameters=sum(p.numel() for p in model.parameters()),
                torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                files={k:visibility.sha(k) for k in files},hash_prompts=hashlib.sha256('\n'.join(prompts).encode()).hexdigest(),
                batch=8, seed=17, prompts=len(prompts),tokens=tokens, calls=len(parts),seconds=time.time()-start,
                peak=torch.cuda.max_memory_allocated(),output=visibility.sha('language.npz'))
    with Path('language.json').open('x',encoding='utf8') as out:
        json.dump(record,out,indent=2)
        out.write('\n')
    print('PASS',record['calls'],tokens,record['seconds'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',type=Path,help='Use a local frozen checkpoint. Omit for CPU input checks.')
    run(ap.parse_args().model)
