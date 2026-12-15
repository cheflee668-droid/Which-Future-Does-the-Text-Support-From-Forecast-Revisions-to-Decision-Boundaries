"""Match the three original adapters. Optional. Run with the DecisionJev training code on PYTHONPATH."""
from pathlib import Path
import json,sys,time,hashlib,argparse
import numpy as np
from types import SimpleNamespace
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('project',type=Path)
    a.add_argument('archive',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('--smoke',action='store_true')
    v=a.parse_args()
    raw=v.project/'artifacts/operative/raw'
    paths=[raw/'test.jsonl',v.project/'artifacts/review2/rewrites.jsonl',raw/'dispatch.jsonl']
    from scripts.run_arr_record_baselines import input_records,readout,FactorialReader,PREFIX
    import torch,transformers
    torch.set_num_threads(1)
    panels=['test','rewrite','dispatch']
    data={};source={}
    for k,f in zip(panels,paths):
        x=rows(f)
        ids=[r['id'] for r in x]
        assert len(set(ids))==len(ids)==(256 if k=='dispatch' else 640)
        source[k]=sha(f)
        labels=[SimpleNamespace(context_text=r['context_text']) for r in x]
        opts=input_records(labels)
        data[k]=ids,labels,opts
    assert data['test'][0]==data['rewrite'][0] and data['test'][2]==data['rewrite'][2]
    print('Inputs verified',source,flush=True)
    if v.smoke:return
    allv={};receipts={}
    for seed in (17,29,43):
        ck=v.archive/('checkpoints/sft-'+str(seed))
        orig=v.archive/('results/fresh/sft-'+str(seed))
        meta=load(orig/'provenance.json')
        assert meta['prompt']==PREFIX and meta['base']==v.base.name
        assert all(sha(ck/f)==h for f,h in meta['adapter_sha256'].items())
        assert sha(orig/'predictions.npz')==sha(raw/f'sft-s{seed}.npz')
        torch.manual_seed(seed)
        model=FactorialReader(str(v.base),'cuda:0',training=False)
        model.tok.padding_side='right'
        model.load_factorial(ck)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        out=dict(adapter=meta['adapter_sha256']['lora/adapter_model.safetensors'],parameters=sum(p.numel() for p in model.parameters()))
        with torch.inference_mode():
            for k,(ids,labels,opts) in data.items():
                t=time.time();parts=[];tokens=0
                for i in range(0,len(ids),24):
                    logits,n=readout(model,labels[i:i+24],opts[i:i+24])
                    parts.append(logits.cpu().numpy())
                    tokens+=n
                logits=np.concatenate(parts)
                assert np.isfinite(logits).all()
                if k in ('test','dispatch'):
                    prior=orig if k=='test' else v.archive/('results/dispatch/sft-'+str(seed))
                    gold=load(prior/'records.json')
                    saved=np.asarray([gold[i]['probabilities'] for i in ids])
                    changes=int(np.sum(logits.argmax(1)!=saved.argmax(1)))
                    print(k,'archived disagreement',changes,flush=True)
                    assert changes==0,changes
                allv[k+'-ids']=np.asarray(ids);allv[k+'-'+str(seed)]=logits
                out[k]=dict(seconds=time.time()-t,tokens=int(tokens),prompts=len(ids),batches=len(parts))
                print(seed,k,out[k],flush=True)
        out['peak']=torch.cuda.max_memory_allocated()
        receipts[seed]=out
        del model
        torch.cuda.empty_cache()
    with open('selector.npz','xb') as f:np.savez_compressed(f,**allv)
    meta=dict(inputs=source,source=sha(Path(__file__)),protocol=sha(Path('protocol.md')),base=v.base.name,prompt=PREFIX,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              runs=receipts,output=sha(Path('selector.npz')))
    Path('selector.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()

