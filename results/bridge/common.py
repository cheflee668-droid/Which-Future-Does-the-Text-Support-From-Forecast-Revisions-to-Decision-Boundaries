from pathlib import Path
import json,hashlib
import numpy as np
here=Path(__file__).resolve().parent
paper=here.parent
def read(file):return json.loads((here/file).read_text('utf8'))
def load(file):
    with np.load(here/file,allow_pickle=False) as d:return dict(d)
def sha(file):return hashlib.sha256((here/file).read_bytes()).hexdigest()
def receipt(tag,ext='.npz'):
    m=read(tag+'.json')
    assert sha(tag+ext)==m['output'],tag
    for k,v in m.get('files',{}).items():
        if k=='options.npz' and not (here/k).exists():assert v==read('wit_sources.json')['options_sha256']
        elif k=='wit_inputs.json':assert v==read('../temporal/qwen.json')['files'][k]
        else:assert sha(k)==v,k
    if 'revision' in m:assert read('models.json')[m['name']]['revision']==m['revision']
    return m
def soft(v):
    u=np.asarray(v,float);z=np.stack([np.roll(u[...,j,:],j,-1) for j in range(u.shape[-1])]).mean(0)
    w=np.exp(z-z.max(-1,keepdims=True));return w/w.sum(-1,keepdims=True)
def test(d,block=False):
    d=np.array(d,float)
    assert d.ndim==1
    n=len(d)
    def boot(g):
        rng=np.random.default_rng(823617)
        x=rng.integers(n,size=(20000,(n+g-1)//g))
        i=((x[:,:,None]+np.arange(g))%n).reshape(len(x),-1)[:,:n]
        return np.quantile(d[i].mean(1),[.025,.975]).tolist()
    a=d[abs(d)>1e-9];m=len(a);obs=abs(a.sum())
    if m<=20:
        z=np.zeros(1)
        for v in a:z=np.r_[z-v,z+v]
        p=float((abs(z)>=obs-1e-9).mean())
    else:
        rng=np.random.default_rng(823617)
        count=1
        for i in range(0,99999,500):
            x=2*rng.integers(2,size=(min(500,99999-i),m))-1
            count+=int((abs(x@a)>=obs-1e-9).sum())
        p=count/100000
    return dict(delta=float(d.mean()),lohi=boot(1),up=int((a>0).sum()),down=int((a<0).sum()),ties=n-m,p=p,**(dict(block=boot(4)) if block else {}))
def holm(group):
    high=0.
    for n,v in enumerate(sorted(group,key=lambda x:x['p'])):
        high=max(high,min(1.,(len(group)-n)*v['p']))
        v['holm']=high
def writecheck(name,obj,preds,write):
    path=here/(name+'.json')
    if write:
        path.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n',encoding='utf8',newline='\n')
        np.savez_compressed(here/(name+'.npz'),**preds)
    old=read(name+'.json')
    def check(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for k,v in a.items():check(v,b[k])
        elif isinstance(a,list):
            for x,y in zip(a,b,strict=True):check(x,y)
        elif isinstance(a,(float,int,np.generic)):np.testing.assert_allclose(a,b,atol=2e-8,rtol=1.e-8)
        else:assert a==b
    check(obj,old)
    z=load(name+'.npz');assert z.keys()==preds.keys()
    for k,x in preds.items():
        if np.asarray(x).dtype.kind in 'SU':np.testing.assert_array_equal(z[k],x)
        else:np.testing.assert_allclose(z[k],x,atol=1.e-7,rtol=1.e-8)
    print('PASS',name,len(preds),'arrays')
