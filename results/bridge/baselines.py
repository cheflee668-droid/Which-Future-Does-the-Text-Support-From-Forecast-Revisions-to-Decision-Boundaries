"""Two matched WIT mechanisms with a fixed historical reader. No targets are loaded."""
import sys, time, re, json, os,hashlib
from pathlib import Path
import numpy as np
from infer_periods import read,verify,sha
def fmt(x):return ', '.join(f'{v:.3f}' for v in x)
def jobs():
    pairs=read('wit_inputs.json')
    with np.load('options.npz') as z:keys,hist,paths=[z[v] for v in ('keys','history','paths')]
    assert hist.shape==(114,24) and paths.shape==(3,114,25,20)
    for run in paths:
        for k,x,draw in zip(keys,hist,run,strict=True):
            bg,event=pairs[k]
            assert hashlib.sha256((bg+'\n'+event).encode()).hexdigest()==k
            context=(f'{bg}\nObserved in order: {fmt(x)}.\nMean {x.mean():.3f}, SD {x.std():.3f}, range {x.min():.3f} to {x.max():.3f}.\nEvent: {event}\n')
            intro="Estimate the next 20 values. Treat the event as true. The strong time-series baseline captures history but does not know the event. "
            if mode=='rank':
                cand=draw.reshape(5,5,20).mean(1)
                for i in range(5):
                    options='\n'.join(f'{a}. {fmt(y)}' for a,y in zip('ABCDE',np.roll(cand,-i,axis=0)))
                    yield intro+context+'Which complete forecast best matches both history and the event? Answer only with a letter.\n'+options
            else:
                yield (intro+"Explain your adjustment briefly in <think> tags, then output only the 20 adjusted numbers in <forecast> tags. "
                      "For example, for a two-step baseline of 10, 11 with a one-unit drop at the second step: <think>The event affects only step two.</think> <forecast>10, 10</forecast>\n"
                      +context+f'Baseline: {fmt(draw.mean(0))}.\nRevise this baseline using the event. Preserve it where the event does not justify a change. Return exactly 20 numerical values.')
def parse(s):
    m=re.search(r'<forecast>\s*(.*?)\s*</forecast>',s,re.I|re.S)
    if m:
        v=[float(x) for x in re.findall(r'[-+]?(?:\d*\.?\d+)(?:[Ee][+-]?\d+)?',m[1])]
        if len(v)==20 and np.isfinite(v).all():return v
    return [np.nan]*20
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':
        for mode in ('rank','edit'):assert len(list(jobs()))==342*(5 if mode=='rank' else 1)
        assert parse('<forecast>'+fmt(np.arange(20))+'</forecast>')==list(range(20))
        print('PASS');sys.exit()
    assert mode in ('rank','edit')
    folder=Path(sys.argv[2]);name='Qwen/Qwen2.5-7B-Instruct'
    rev=verify(folder,name)
    import torch,transformers
    torch.manual_seed(17);torch.set_num_threads(1)
    rank=mode=='rank';batch=6 if rank else 12
    model=transformers.AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,use_safetensors=True,dtype=torch.bfloat16).eval().cuda()
    tok=transformers.AutoTokenizer.from_pretrained(str(folder),local_files_only=True,padding_side='right' if rank else 'left')
    if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
    prompts=[tok.apply_chat_template([dict(role='user',content=p)],add_generation_prompt=True,tokenize=False) for p in jobs()]
    ids=[tok.encode(k,add_special_tokens=False) for k in 'ABCDE']
    assert all(len(x)==1 for x in ids)
    weight=model.get_output_embeddings().weight[[x[0] for x in ids]]
    parts=[];tokens=gen=calls=0;torch.cuda.reset_peak_memory_stats();t=time.time()
    with torch.inference_mode():
        for i in range(0,len(prompts),batch):
            x=tok(prompts[i:i+batch],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
            if rank:
                last=x.attention_mask.sum(1)-1
                state=model.model(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
                h=state[torch.arange(len(last),device='cuda'),last]
                parts.append(torch.nn.functional.linear(h,weight).float().cpu().numpy())
            else:
                ans=model.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,max_new_tokens=384,do_sample=False,pad_token_id=tok.pad_token_id)[:,x.input_ids.shape[1]:]
                gen+=int((ans!=tok.pad_token_id).sum())
                parts.append(np.asarray([parse(s) for s in tok.batch_decode(ans,skip_special_tokens=True)]))
            tokens+=int(x.attention_mask.sum());calls+=1
            if calls%(40 if rank else 3)==0:print(mode,calls,round(time.time()-t,1),flush=True)
    data=np.concatenate(parts).reshape((3,114,5,5) if rank else (3,114,20))
    with open(mode+'.npz','xb') as f:np.savez_compressed(f,data=data)
    record=dict(name=name,revision=rev,parameters=sum(p.numel() for p in model.parameters()),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),files={x:sha(x) for x in ['baselines.py','comparators.md','options.npz','wit_inputs.json','models.json','infer_periods.py']},batch=batch,tokens=tokens,generated=gen,prompts=len(prompts),calls=calls,seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),output=sha(mode+'.npz'))
    Path(mode+'.json').write_text(json.dumps(record,indent=2)+'\n')
    print('PASS',record['seconds'],np.isnan(data).sum(),flush=True)

