"""Two-period weather study. No target or calibration outcome is read here."""
from pathlib import Path
import json,hashlib,argparse,time,os
import numpy as np
def sha(file):
    with Path(file).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def verify(folder,name):
    spec=read("models.json")[name]
    for k,d in spec['files'].items():
        p=folder/k
        if len(d)==64:got=sha(p)
        else:
            v=p.read_bytes()
            got=hashlib.sha1(b"blob "+str(len(v)).encode()+b'\0'+v).hexdigest()
        if got!=d:raise ValueError(f"Snapshot mismatch: {k} {got}")
    return spec['revision']
def weather(st):
    a=read(st+'_inputs.json')
    assert all(set(r)=={'history','id','text'} and len(r['history'])==168 for r in a)
    return a
LEVELS=("clearly higher (major impact)", "higher (ordinary or small impact)",
          "unaffected (irrelevant or no net effect)", "lower (ordinary or small impact)",
          "clearly lower (major impact)")
def prompts(background,scenario,period):
    prefix=("Consider this conditional forecasting problem. Use the supplied domain information. "
            "Treat the event as true. Judge its net effect on the target over the "+period+", "
            "compared with the same world without the event. Ignore unrelated trends. Reserve major "
            "impact for unusually large or severe shocks.\n\n"+background+"\n\nEvent: "+scenario+
            "\n\nRelative to the baseline, the target will most likely be:\n")
    for shift in range(5):
        options=[f"{letter}. {LEVELS[(j+shift)%5]}" for j,letter in enumerate('ABCDE')]
        yield prefix+"\n".join(options)+"\nRespond with one letter only."


def questions(st):
    for row in weather(st):
        x=row['history']
        default=("The target is hourly station temperature in degrees Celsius. "
                 f"The last observation is {x[-1]:.2f} degrees Celsius. Judge how the report changes the baseline forecast. "
                 "The forecast bulletin uses degrees Fahrenheit.")
        yield 'weather/'+row['id'],list(prompts(default,row['text'],'next 24 hours'))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['smoke','lm']);ap.add_argument('model',type=Path,nargs='?')
    args=ap.parse_args()
    if args.task=='smoke':
        assert len(weather('alo'))==52 and len(list(questions('alo')))==52
        print('PASS input-only smoke');return
    lm=args.task=='lm';tag='alo_scalar' if lm else 'alo_sun'
    name='Qwen/Qwen2.5-7B-Instruct' if lm else 'thuml/sundial-base-128m'
    rev=verify(args.model,name);print(name,rev,flush=True)
    import torch,transformers
    torch.set_num_threads(1);torch.manual_seed(17)
    options=dict(local_files_only=True,use_safetensors=True)
    if lm:options['dtype']=torch.bfloat16
    else:options['trust_remote_code']=True
    model=transformers.AutoModelForCausalLM.from_pretrained(str(args.model),**options).eval().cuda()
    inputs=['protocol.md','models.json','scalar.py','alo_inputs.json']
    if lm:inputs+=[]
    record=dict(name=name,revision=rev,parameters=sum(p.numel() for p in model.parameters()),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),files={x:sha(x) for x in inputs})
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize(); t=time.time();arrays={};calls=0
    with torch.inference_mode():
        if lm:
            tok=transformers.AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,padding_side='right')
            if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
            ids=[tok.encode(k,add_special_tokens=False) for k in 'ABCDE']
            assert all(len(x)==1 for x in ids)
            W=model.get_output_embeddings().weight[[x[0] for x in ids]]
            jobs=dict(list(questions('alo')))
            prompts=[tok.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,tokenize=False) for g in jobs.values() for q in g]
            parts=[];tokens=0
            for i in range(0,len(prompts),8):
                x=tok(prompts[i:i+8],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                last=x.attention_mask.sum(1)-1
                state=model.model(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
                h=state[torch.arange(len(last),device='cuda'),last]
                parts.append(torch.nn.functional.linear(h,W).float().cpu().numpy())
                tokens+=int(x.attention_mask.sum());calls+=1
                if calls%80==0:print(calls,round(time.time()-t,1),flush=True)
            arrays.update(keys=np.array(list(jobs)),logits=np.concatenate(parts).reshape(-1,5,5))
            assert np.isfinite(arrays['logits']).all()
            record.update(prompts=len(prompts),tokens=tokens,hash_prompts=hashlib.sha256('\n'.join(prompts).encode()).hexdigest(),batch=8,seed=17)
        else:
            cases=weather('alo');history=np.array([x['history'] for x in cases])
            arrays['dates']=np.array([x['id'] for x in cases])
            for seed in (17,29,43):
                torch.manual_seed(seed);parts=[]
                for i in range(0,len(history),16):
                    x=torch.as_tensor(history[i:i+16],device='cuda',dtype=torch.float32)
                    y=model.generate(x,max_new_tokens=24,num_samples=25)[:,:,:24]
                    parts.append(y.float().cpu().numpy());calls+=1
                arrays[str(seed)]=np.concatenate(parts)
                assert arrays[str(seed)].shape==(len(history),25,24) and np.isfinite(arrays[str(seed)]).all()
            record.update(seeds=[17,29,43],batch=16,paths=25)
    torch.cuda.synchronize()
    record.update(calls=calls,seconds=time.time()-t,peak=torch.cuda.max_memory_allocated())
    with open(tag+'.npz','xb') as f:np.savez_compressed(f,**arrays)
    record.update(output=sha(tag+'.npz'))
    Path(tag+'.json').write_text(json.dumps(record,indent=2)+'\n')
    print('PASS',calls,record['seconds'],flush=True)
if __name__=='__main__':main()

