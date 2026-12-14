"""Offline holdout inference. No observed targets required."""
from pathlib import Path
import json,hashlib,argparse,time,numpy as np
from generator import questions,_quantiles_to_coherent_paths
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fp:
        for k in iter(lambda:fp.read(4*1024*1024),b''):h.update(k)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def run():
    cli=argparse.ArgumentParser()
    cli.add_argument('family',choices=['2B','9B','bolt','smoke'])
    cli.add_argument('--cache',type=Path)
    a=cli.parse_args()
    name=a.family
    for k,h in read('manifest.json').items():
        if k not in ('sealed.npz','panel.py'):assert sha(k)==h
    if name in ['bolt','smoke']:
        x=np.load('histories.npy')
        assert x.shape==(2048,168) and np.isfinite(x).all()
    if name!='bolt':
        qs=[q for t in read('texts.json') for q in questions(t)]
        assert len(qs)==8192
    if name=='smoke':
        print('PASS verified 2048 histories, 8192 prompts, input and model metadata',flush=True)
        return
    path=Path(name+'.npz')
    assert not path.exists()
    data=read('models.json')[name]
    model=a.cache/data['model']
    for k,h in data['checkpoint'].items():assert sha(model/k)==h,k
    import torch, transformers
    torch.set_num_threads(1);torch.manual_seed(17)
    print('hashes verified',name,flush=True)
    fp=dict(family=name,model=data['model'],manifest=sha('manifest.json'),seed=17,gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__)
    if name=='bolt':
        from chronos import ChronosBoltPipeline
        m=ChronosBoltPipeline.from_pretrained(str(model),device_map='cuda',torch_dtype=torch.bfloat16)
        params=sum(p.numel() for p in m.model.parameters())
    else:
        tok=transformers.AutoTokenizer.from_pretrained(str(model),padding_side='right',local_files_only=True)
        m=transformers.AutoModelForImageTextToText.from_pretrained(str(model),dtype=torch.bfloat16,local_files_only=True).eval()
        params=sum(p.numel() for p in m.parameters())
        assert params==data['params']
        body=m.model.language_model.cuda()
        head=m.get_output_embeddings().cuda()
        letters=[tok.encode(t,add_special_tokens=False) for t in 'AB']
        assert all(len(s)==1 for s in letters)
        weight=head.weight[[v[0] for v in letters]]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0=time.perf_counter()
    calls=0;tokens=0;out={}
    with torch.inference_mode():
        if name=='bolt':
            vals=[]
            for i,row in enumerate(x):
                ctx=torch.tensor(row,dtype=torch.float32)[None,:]
                q=m.predict(ctx,prediction_length=24,limit_prediction_length=False)
                vals.append(_quantiles_to_coherent_paths(q[0,:,:24].detach().cpu().float().numpy(),np.asarray(m.quantiles),25))
                calls+=1
                if calls%512==0:print('pairs',calls,flush=True)
            out['paths']=np.array(vals)
            fp.update(batch=1,count=len(x))
        else:
            msgs=[tok.apply_chat_template([dict(role='user',content=q)],add_generation_prompt=True,tokenize=False,enable_thinking=False) for q in qs]
            b=data['batch']
            old=dict(np.load('old_heads.npz'))
            v=[];z=[]
            for i in range(0,len(msgs),b):
                x=tok(msgs[i:i+b],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                last=x.attention_mask.sum(1)-1
                h=body(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
                h=h[torch.arange(len(last),device='cuda'),last]
                v.append(torch.nn.functional.linear(h,weight).float().cpu().numpy())
                z.append((h[::2].float()-h[1::2].float()).cpu().numpy())
                calls+=1
                tokens+=int((last+1).sum())
                if calls%128==0:print('batch',calls,round(time.perf_counter()-t0,2),flush=True)
            out['logits']=np.concatenate(v).reshape(-1,2,2)
            feat=np.concatenate(z).astype(float)
            for k in ['ce','boundary']:out[k]=feat@old[name+k]
            fp.update(batch=b,count=len(msgs),prompt_digest=hashlib.sha256('\n'.join(msgs).encode()).hexdigest())
    torch.cuda.synchronize()
    fp.update(seconds=time.perf_counter()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,parameters=params,calls=calls,tokens=tokens)
    assert all(np.isfinite(arr).all() for arr in out.values())
    with path.open('xb') as f:np.savez_compressed(f,**out)
    fp['hash']=sha(path)
    with path.with_suffix('.json').open('x') as f:json.dump(fp,f,indent=2)
    print('DONE',name,fp['seconds'],calls,tokens,fp['peak_mib'],flush=True)
if __name__=='__main__':run()

