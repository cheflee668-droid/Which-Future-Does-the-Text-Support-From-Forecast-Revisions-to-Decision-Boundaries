"""Matched finite-action refit. Reads only training and validation inputs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'policy'))
from orders import costs, grid
readers=('2B','9B')
anchors=('bolt','sun')
rules={'half':.5,'full':1.}
lams=(.1,.01,.001,.0001,.00001)
def load(path, keys=None):
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k] for k in (d.files if keys is None else keys)}
def inp(split, keys=None):
    return load(here.parent/'policy'/(split+'.npz'),keys)
def file_hash(f):
    return hashlib.sha256((here/f).read_bytes()).hexdigest()
def save(name,obj):
    with (here/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')
def read(name):return json.loads((here/name).read_text(encoding='utf8'))
def seal(files):
    return {k:file_hash(k) for k in files}
def validate_seal(name):
    locked=read(name)
    assert locked==seal(locked),name
def switches(L):
    # Find the lower envelope of the affine costs in the weight on plan 1.
    intercept=L[1]
    slope=L[0]-intercept
    i,j=np.triu_indices(len(slope),1)
    delta=slope[i]-slope[j]
    t=np.divide(intercept[j]-intercept[i],delta,out=np.zeros_like(delta),where=abs(delta)>1.e-12)
    cuts=np.unique(np.r_[0.,t[(t>0)&(t<1)],1.])
    q=(intercept+((cuts[:-1]+cuts[1:])/2)[:,None]*slope).argmin(1)
    for k in np.flatnonzero(q[1:]!=q[:-1]):
        a,b=q[k:k+2]
        tau=cuts[k+1]
        assert slope[a]>slope[b] and abs(intercept[a]-intercept[b]+tau*(slope[a]-slope[b]))<1.e-7
        yield tau,a,b
def design(raw,prob,truth,fraction):
    assert np.all(truth[::2]+truth[1::2]==1)
    assert np.all((prob>=0)&(prob<=1)) and raw.shape==(len(prob),3,len(grid))
    endpoints=raw[:,:1,:]+fraction*prob[:,:,None]*(raw[:,1:,:]-raw[:,:1,:])
    L=np.repeat(endpoints,2,axis=0)
    e=endpoints.argmin(2)
    eligible=e[:,0]!=e[:,1]
    ix=[]; b=[]; gap=[]
    for i,pair in enumerate(endpoints):
        edges=list(switches(pair))
        assert bool(edges)==eligible[i]  # no isolated endpoint ties in these panels
        for tau,left,right in edges:
            for j in (2*i,2*i+1):
                ix.append(j)
                b.append(np.log(tau/(1-tau)))
                gap.append(abs(pair[truth[j],left]-pair[truth[j],right]))
    gap=np.asarray(gap)
    auth=L[np.arange(len(L)),truth]
    np.testing.assert_allclose(np.bincount(ix,weights=gap,minlength=len(truth)),
        auth[np.arange(len(L)),L[np.arange(len(L)),1-truth].argmin(1)]-auth.min(1),atol=1e-7)
    return dict(L=L,truth=truth,y=1.-2*truth,auth=auth,eligible=eligible,
                idx=np.array(ix,dtype=int),b=np.asarray(b),raw=gap,w=gap/gap.sum() if len(gap) else gap)
def cases(split):
    # For fitting no observed demand or previously trained logits are used.
    d=inp(split,['cand','prob','truth','2Braw','9Braw'])
    src=load(here/(split+'.npz'))
    x={r:src[r].astype(float) for r in readers}
    off={r:d[r+'raw'] for r in readers}
    assert len(set(src['id']))==len(d['truth'])
    raw={'bolt':costs(d['cand']).mean(2),'sun':src['sun']}
    ds={(a,r):design(raw[a],d['prob'],d['truth'],frac) for a in anchors for r,frac in rules.items()}
    return x,off,ds,src['id']
def orders(d,logits):
    L=d['L']
    q=(L[:,1]+expit(logits)[:,None]*(L[:,0]-L[:,1])).argmin(1)
    e=d['auth'][np.arange(len(L)),q]-d['auth'].min(1)
    i=d['idx']
    margin=d['y'][i]*(logits[i]-d['b'])
    if np.all(abs(margin)>1.e-8):
        np.testing.assert_allclose(e,np.bincount(i,weights=d['raw']*(margin<0),minlength=len(L)),atol=1.e-7)
    assert np.all(e[~np.repeat(d['eligible'],2)]<1.e-8)
    return q,e
def path(d,X,offset,eta,smoke):
    n,h=X.shape
    ids=np.r_[np.arange(n),d['idx']]
    w=np.r_[np.full(n,1/n),eta*d['w']]
    y=d['y'][ids]
    M=X[ids]*y[:,None]
    a=(offset[ids]-np.r_[np.zeros(n),d['b']])*y
    v=np.zeros(h)
    for lam in lams:
        def objective(v):
            t=-(a+M@v)
            p=expit(t)
            return np.logaddexp(0,t)@w+0.5*lam*(v@v),p,lam*v-M.T@(w*p)
        if smoke:
            u=np.random.default_rng(31).normal(size=h)/np.sqrt(h)
            eps=1.e-5
            fd=(objective(v+eps*u)[0]-objective(v-eps*u)[0])/(2*eps)
            np.testing.assert_allclose(fd,objective(v)[2]@u,atol=2.e-8)
        for _ in range(100):
            value,p,g=objective(v)
            if np.linalg.norm(g)<1.e-11:break
            H=(M.T*(w*p*(1-p)))@M
            H.flat[::h+1]+=lam
            step=cho_solve(cho_factor(H,check_finite=False),g,check_finite=False)
            t=1.
            while objective(v-t*step)[0]>value-1.e-4*t*(g@step)+2.e-14:
                t/=2
                assert t>1.e-10
            v-=t*step
        assert np.linalg.norm(g)<1.e-9
        yield lam,v.copy(),float(np.linalg.norm(g))
        if smoke:return
def run(mode):
    start=time.perf_counter()
    smoke=mode=='smoke'
    x,off,t,ti=cases('train')
    z,vo,d,di=cases('dev')
    assert len(ti)==960 and len(di)==192 and not set(ti)&set(di)
    assert (len(t['bolt','half']['idx']),len(d['bolt','half']['idx']))==(158,28)
    record={};heads={}
    for reader in readers:
        rms=np.sqrt((x[reader]**2).sum()/len(ti))
        X=x[reader]/rms
        heads[reader+'-rms']=rms
        e,u=np.linalg.eigh(X@X.T)
        keep=e>1.e-12
        proj=X.T@(u[:,keep]/np.sqrt(e[keep]))
        rep=X@proj
        if smoke:rep=rep[:,:40];proj=proj[:,:40]
        for (a,rule),tr in t.items():
            dev=d[a,rule]
            for eta,kind in enumerate(('ce','switch')):
                name='-'.join([reader,a,rule,kind])
                candidates=[]; rows=[]
                for lam,v,gn in path(tr,rep,off[reader],eta,smoke):
                    theta=proj@v
                    logits=vo[reader]+(z[reader]/rms)@theta
                    _,ex=orders(dev,logits)
                    ce=float(np.logaddexp(0,-dev['y']*logits).mean())
                    frac=float(ex.sum()/dev['raw'].sum())
                    rows.append(dict(lam=lam,gradient=gn,logloss=ce,fraction=frac,value=ce+frac))
                    candidates.append(theta)
                j=int(np.argmin([r['value'] for r in rows]))
                record[name]=dict(grid=rows,pick=j,lam=rows[j]['lam'],train_edges=len(tr['idx']),dev_edges=len(dev['idx']),
                    train_eligible=int(tr['eligible'].sum()),dev_eligible=int(dev['eligible'].sum()))
                heads[name]=candidates[j]
                if not smoke:
                    print(name,len(tr['idx']),len(dev['idx']),rows[j]['lam'],round(rows[j]['value'],6),flush=True)
    if mode=='fit':
        with (here/'heads.npz').open('xb') as f: np.savez_compressed(f,**heads)
        save('validation.json',record)
        save('lock.json',seal(['protocol.md','extract.py','fit.py','../policy/orders.py','../policy/train.npz','../policy/dev.npz',
             'train.npz','dev.npz','heads.npz','validation.json']))
    elif mode=='verify':
        validate_seal('lock.json')
        ref=load(here/'heads.npz')
        for k in heads: np.testing.assert_allclose(ref[k],heads[k],rtol=1.e-5,atol=2.e-5)
        old=read('validation.json')
        for name,r in record.items():
            for k in r:
                if k!='grid':assert r[k]==old[name][k]
            for v,prev in zip(r['grid'],old[name]['grid'],strict=True):
                for k in ('logloss','value','fraction','lam'):np.testing.assert_allclose(v[k],prev[k],atol=2.e-8)
    print('PASS',mode,'max gradient',max(x['gradient'] for r in record.values() for x in r['grid']),
          'seconds',round(time.perf_counter()-start,3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['smoke','fit','verify'])
    run(p.parse_args().mode)

