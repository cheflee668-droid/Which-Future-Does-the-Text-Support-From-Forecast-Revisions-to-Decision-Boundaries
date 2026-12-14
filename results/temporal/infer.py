"""Offline evaluation inputs only. Run one model family per compatible environment."""
import json, hashlib, argparse, time
from pathlib import Path
import numpy as np

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda:fp.read(2**22),b''): h.update(block)
    return h.hexdigest()
def verify(folder,name):
    spec=read("models.json")[name]
    for k,d in spec['files'].items():
        p=folder/k
        if len(d)==64:
            got=sha(p)
        else:
            v=p.read_bytes()
            got=hashlib.sha1(b"blob "+str(len(v)).encode()+b'\0'+v).hexdigest()
        if got!=d:raise ValueError(f"Snapshot mismatch: {k} {got}")
    return spec['revision']
LEVELS=("clearly higher (major impact)", "higher (ordinary or small impact)",
          "unaffected (irrelevant or no net effect)", "lower (ordinary or small impact)",
          "clearly lower (major impact)")
def questions(background,scenario,period):
    prefix=("Consider this conditional forecasting problem. Use the supplied domain information. "
            "Treat the event as true. Judge its net effect on the target over the "+period+", "
            "compared with the same world without the event. Ignore unrelated trends. Reserve major "
            "impact for unusually large or severe shocks.\n\n"+background+"\n\nEvent: "+scenario+
            "\n\nRelative to the baseline, the target will most likely be:\n")
    for shift in range(5):
        options=[f"{letter}. {LEVELS[(j+shift)%5]}" for j,letter in enumerate('ABCDE')]
        yield prefix+"\n".join(options)+"\nRespond with one letter only."

def inputs():
    jobs={}
    wit=read('wit_inputs.json')
    assert len(wit)==220 and list(wit)==sorted(wit)
    for key,(bg,r) in wit.items():
        jobs['wit/'+key]=list(questions(bg,r,"coming month"))
    weather=read('weather_inputs.json')
    for j,row in enumerate(weather):
        x=np.array(row['history'])
        assert x.shape==(168,) and np.isfinite(x).all() and set(row)=={'history','text','id'}
        h=x[-24:]*9/5+32
        default=("The target is hourly station temperature in degrees Celsius. "
                 f"The last observation is {x[-1]:.2f} degrees Celsius. Judge how the report changes the baseline forecast. "
                 "The forecast bulletin uses degrees Fahrenheit.")
        context=("The target is hourly station temperature in degrees Fahrenheit. "
                 f"The last observation is {h[-1]:.2f} degrees Fahrenheit. "
                 f"Over the past 24 hours the low was {h.min():.2f} and the high was {h.max():.2f} degrees Fahrenheit. "
                 "Judge how the report changes the baseline forecast relative to repeating the past 24 hours.")
        for key,text,bg in [('weather',row['text'],default),('range',row['text'],context)]:
            jobs[key+'/'+row['id']]=list(questions(bg,text,"next 24 hours"))
        if j:
            for key,bg in [('stale',default),('range_stale',context)]:
                jobs[key+'/'+row['id']]=list(questions(bg,weather[j-1]['text'],"next 24 hours"))
    assert len(jobs)==220+4*len(weather)-2 and all(len(set(x))==5 for x in jobs.values())
    return jobs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('smoke','qwen','sun'))
    parser.add_argument('--model',type=Path)
    parser.add_argument('--trust-sundial-code',action='store_true')
    args=parser.parse_args()
    jobs=inputs()
    print("Input check",len(jobs),len(jobs)*5,flush=True)
    if args.task=='smoke':return
    lm=args.task=='qwen'
    path=Path(args.task+'.npz')
    if path.exists():raise FileExistsError(path)
    if not lm and not args.trust_sundial_code:
        raise ValueError("Review local code and specify --trust-sundial-code")
    name='Qwen/Qwen2.5-7B-Instruct' if lm else 'thuml/sundial-base-128m'
    revision=verify(args.model,name)
    print('verified checkpoint',name,revision,flush=True)
    import torch,transformers
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(17)
    options=dict(local_files_only=True,use_safetensors=True)
    if lm:options['dtype']=torch.bfloat16
    else:options['trust_remote_code']=True
    model=AutoModelForCausalLM.from_pretrained(str(args.model),**options).eval().cuda()
    meta=dict(model=name,revision=revision,torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),files={f:sha(f) for f in ('infer.py','protocol.md','wit_inputs.json','weather_inputs.json','models.json')})
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0=time.perf_counter()
    info={}
    calls=tokens=0
    with torch.inference_mode():
        if lm:
            tokenizer=transformers.AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,padding_side="right")
            if tokenizer.pad_token_id is None:tokenizer.pad_token_id=tokenizer.eos_token_id
            ids=[tokenizer.encode(k,add_special_tokens=False) for k in 'ABCDE']
            assert all(len(x)==1 for x in ids)
            weight=model.get_output_embeddings().weight[[x[0] for x in ids]]
            prompts=[tokenizer.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,tokenize=False) for qs in jobs.values() for q in qs]
            parts=[]
            batch=8
            for i in range(0,len(prompts),batch):
                x=tokenizer(prompts[i:i+batch],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                last=x.attention_mask.sum(1)-1
                state=model.model(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
                h=state[torch.arange(len(last),device='cuda'),last]
                parts.append(torch.nn.functional.linear(h,weight).float().cpu().numpy())
                tokens+=int(x.attention_mask.sum())
                calls+=1
                if calls%40==0:print('batch',calls,'elapsed',round(time.perf_counter()-t0,1),flush=True)
            info.update(keys=np.array(list(jobs)),logits=np.concatenate(parts).reshape(-1,5,5))
            assert np.isfinite(info['logits']).all()
            meta.update(batch=batch,prompt_hash=hashlib.sha256('\n'.join(prompts).encode()).hexdigest(),letters=ids,seed=17,tokens=tokens,prompts=len(prompts))
        else:
            weather=read('weather_inputs.json')
            x=np.array([v['history'] for v in weather])
            info['dates']=np.array([v['id'] for v in weather])
            batch=16
            for seed in (17,29,43):
                torch.manual_seed(seed)
                parts=[]
                for i in range(0,len(x),batch):
                    past=torch.as_tensor(x[i:i+batch],device='cuda',dtype=torch.float32)
                    y=model.generate(past,max_new_tokens=24,num_samples=25)[:,:,:24]
                    parts.append(y.float().cpu().numpy())
                    calls+=1
                full=np.concatenate(parts)
                assert full.shape==(len(x),25,24) and np.isfinite(full).all()
                info[str(seed)]=full
            meta.update(batch=batch,seeds=[17,29,43],samples=25,context=168,horizon=24)
    torch.cuda.synchronize()
    meta.update(seconds=time.perf_counter()-t0,calls=calls,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    with path.open('xb') as f:np.savez_compressed(f,**info)
    meta['prediction_sha256']=sha(path)
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('DONE',name,calls,meta['seconds'],meta['peak_mib'],flush=True)

if __name__=='__main__':main()

