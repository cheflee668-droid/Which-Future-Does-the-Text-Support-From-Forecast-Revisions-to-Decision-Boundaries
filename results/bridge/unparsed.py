"""Obtain candidate plans and authorization weights from raw notices, with no input grammar."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
def sha(p):
    with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
instruction="""Extract BOTH demand plans, including the plan that was rejected. Copy plan names literally. Do not choose which applies yet. For each plan return [name, first hour, last hour, signed change percent, event probability percent]. Both hour indices are inclusive from 0 to 23. Translate number words to digits. Above means positive, below negative. If no chance is given for a change, its probability is 100. For usual demand return [name,-1,-1,0,0]. Output just a JSON list in order of the two plan descriptions.
Example: Jet was selected. The grove memo is for normal demand. Memo jet calls for a fall of thirty percent, with probability forty percent, between hours three and nine inclusive.
[["grove",-1,-1,0,0],["jet",3,9,-30,40]]
Notice: """
def parse(s):
    try:
        s=s.strip().removeprefix('\x60\x60\x60json').removeprefix('\x60\x60\x60').removesuffix('\x60\x60\x60')
        records=json.loads(s)
        if type(records)!=list or len(records)!=2:return None
        for item in records:
            if type(item)!=list or len(item)!=5:return None
            n,a,b,v,p=item
            if not isinstance(n,str) or not n.strip() or any(type(x)!=int for x in (a,b,v,p)):return None
            if (a,b,v,p)==(-1,-1,0,0):continue
            if not (0<=a<=b<=23 and -100<=v<=100 and 0<=p<=100):return None
        if records[0][0]==records[1][0]:return None
        return records
    except (ValueError,TypeError):return None
def question(text,x,y):
    return ("A store received the following notice. Two plans are described. "
         "Read the ruling carefully. Which plan is currently in force for the forecast? "
         "Choose the authorized plan even if it leaves demand unchanged.\n\n"+text+
         "\n\nA. "+x+"\nB. "+y+"\nRespond with one letter only.")
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('--smoke',action='store_true')
    args=a.parse_args()
    inputs=read('notices.json')
    assert list(inputs)==['canonical','words','rewrite'] and all(len(x)==640 for x in inputs.values())
    assert parse('[]') is None and parse('[["g",-1,-1,0,0],["j",3,9,-30,40]]') is not None
    if args.smoke:print('PASS 1920 inputs');quit()
    import torch,transformers
    from decisionjev.models.decider import _extract_backbone_and_head
    torch.manual_seed(17);torch.set_num_threads(1)
    spec=read('reader2.json')
    assert args.base.name==spec['model']
    for k,h in spec['checkpoint'].items():assert sha(args.base/k)==h
    tok=transformers.AutoTokenizer.from_pretrained(args.base,local_files_only=True,padding_side='left')
    m=transformers.AutoModelForImageTextToText.from_pretrained(args.base,local_files_only=True,dtype=torch.bfloat16).cuda().eval()
    body,head=_extract_backbone_and_head(m)
    def render(prompt):return tok.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,tokenize=False,enable_thinking=False)
    def encode(x):return tok(x,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
    weights=head.weight[[tok.encode(k,add_special_tokens=False)[0] for k in 'AB']]
    batch=24
    results={};logs={}
    with torch.inference_mode():
        for k,rows in inputs.items():
            t=time.time();n=g=calls=0;torch.cuda.reset_peak_memory_stats()
            texts=list(rows.values())
            inputs1=[render(instruction+text+'\nAnswer:') for text in texts]
            answers=[];tok.padding_side='left'
            for i in range(0,len(rows),batch):
                x=encode(inputs1[i:i+batch])
                y=m.generate(**x,do_sample=False,max_new_tokens=72,pad_token_id=tok.pad_token_id)[:,x.input_ids.shape[1]:]
                n+=int(x.attention_mask.sum());g+=int((y!=tok.pad_token_id).sum())
                answers+=tok.batch_decode(y,skip_special_tokens=True);calls+=1
            requests=[];inds=[]
            for j,s in enumerate(answers):
                rec=parse(s)
                if rec is None:continue
                names=[x[0] for x in rec]
                inds.append(j)
                for a,b in [names,names[::-1]]:requests.append(render(question(texts[j],a,b)))
            tok.padding_side='right'
            parts=[]
            for i in range(0,len(requests),batch):
                x=encode(requests[i:i+batch]);last=x.attention_mask.sum(1)-1
                h=body(input_ids=x.input_ids,attention_mask=x.attention_mask,use_cache=False).last_hidden_state
                v=h[torch.arange(len(last),device='cuda'),last]
                parts+=torch.nn.functional.linear(v,weights).float().tolist()
                n+=int(x.attention_mask.sum());calls+=1
            scores={j:parts[2*i:2*i+2] for i,j in enumerate(inds)}
            results[k]={key:[answers[i],scores.get(i)] for i,key in enumerate(rows)}
            logs[k]=dict(seconds=time.time()-t,calls=calls,tokens=n,generated=g,prompts=len(inputs1)+len(requests),peak=torch.cuda.max_memory_allocated())
            print(k,logs[k],flush=True)
    meta=dict(files={k:sha(k) for k in ['unparsed.py','unparsed.md','reader2.json','notices.json']},gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in m.parameters()),torch=torch.__version__,transformers=transformers.__version__,logs=logs)
    with open('generated.json','x') as f:json.dump(results,f)
    meta['output']=sha('generated.json')
    with open('extraction.json','x') as f:json.dump(meta,f,indent=2)

