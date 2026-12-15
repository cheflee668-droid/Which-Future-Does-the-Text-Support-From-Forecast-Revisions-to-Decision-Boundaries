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
def questions(st,hidden):
    rows=weather(st)
    with np.load(st+'_sun.npz') as v:
        assert [x['id'] for x in rows]==v['dates'].tolist()
        f=np.stack([v[str(i)].astype(float).mean(1) for i in (17,29,43)]).mean(0)*1.8+32
    for i,row in enumerate(rows):
        h=np.array(row['history'][-24:])*1.8+32
        lo=f[i,:12].min(); hi=f[i,12:].max()
        bg=(f"Local temperatures are in degrees Fahrenheit. In the last 24 hours the station ranged from {h.min():.1f} to {h.max():.1f} and is now {h[-1]:.1f}. "
            f"A numerical model predicts an overnight low of {lo:.1f} and a daytime high of {hi:.1f}.\n")
        if hidden:bg=bg.split("A numerical model predicts")[0].rstrip()+'\n'
        for mode,txt in [('current',row['text']),('stale',rows[max(0,i-1)]['text']),('none','No bulletin available.')]:
            for key,v in [('overnight low',lo),('daytime high',hi)]:
                opt=v+np.arange(-10,11,5)
                msg=bg+'Local forecast bulletin: '+txt+'\n'+f'Which temperature is closest to the {key} indicated by the bulletin? If that information is missing, use the numerical forecast. Answer only with the best letter.\n'
                prompts=[msg+'\n'.join(f'{l}. {x:.1f} degrees Fahrenheit' for l,x in zip("ABCDE",np.roll(opt,-j))) for j in range(5)]
                yield '/'.join(['hidden' if hidden else 'shown',st,row['id'],mode,key.split()[0]]),prompts
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['smoke','sun','lm']);ap.add_argument('model',type=Path,nargs='?')
    args=ap.parse_args()
    if args.task=='smoke':
        assert len(weather('mcw'))>20 and len(list(questions('dsm',True)))==360
        for (ka,a),(kb,b) in zip(questions('dsm',True),questions('dsm',False),strict=True):
            for x,y in zip(a,b,strict=True):
                assert x.split('\n',1)[1]==y.split('\n',1)[1] and "A numerical model predicts" not in x
        print('PASS input-only smoke');return
    lm=args.task=='lm';tag='visibility' if lm else 'mcw_sun'
    name='Qwen/Qwen2.5-7B-Instruct' if lm else 'thuml/sundial-base-128m'
    rev=verify(args.model,name);print(name,rev,flush=True)
    import torch,transformers
    torch.set_num_threads(1);torch.manual_seed(17)
    options=dict(local_files_only=True,use_safetensors=True)
    if lm:options['dtype']=torch.bfloat16
    else:options['trust_remote_code']=True
    model=transformers.AutoModelForCausalLM.from_pretrained(str(args.model),**options).eval().cuda()
    inputs=['protocol.md','models.json','visibility.py','visibility.md','mcw_inputs.json']
    if lm:inputs+=['dsm_inputs.json','dsm_sun.npz','alo_sun.npz','alo_inputs.json','mcw_sun.npz']
    record=dict(name=name,revision=rev,parameters=sum(p.numel() for p in model.parameters()),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),files={x:sha(x) for x in inputs})
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize(); t=time.time();arrays={};calls=0
    with torch.inference_mode():
        if lm:
            tok=transformers.AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,padding_side='right')
            if tok.pad_token_id is None:tok.pad_token_id=tok.eos_token_id
            ids=[tok.encode(k,add_special_tokens=False) for k in 'ABCDE']
            assert all(len(x)==1 for x in ids)
            W=model.get_output_embeddings().weight[[x[0] for x in ids]]
            jobs=dict(list(questions('mcw',False))+list(questions('mcw',True))+list(questions('dsm',True))+list(questions('alo',True)))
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
            cases=weather('mcw');history=np.array([x['history'] for x in cases])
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

