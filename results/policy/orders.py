"""Fit one cost-sensitive decision at each adjacent pair of quantities."""
from pathlib import Path
import numpy as np, json, hashlib, argparse
root=Path(__file__).resolve().parent
grid=np.array([0.,400,800,1000,1200,1400,1600,1800,2000,2200])
gap=np.diff(grid)
def sha(p):
    return hashlib.sha256((root/p).read_bytes()).hexdigest()
def read(k):
    return json.loads((root/k).read_text(encoding='utf8'))
def load(k):
    with np.load(root/(k+'.npz'),allow_pickle=False) as z:return dict(z)
def save(k,obj):
    with (root/k).open('x',encoding='utf8',newline='\n') as fp:fp.write(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def costs(x):
    out=[]
    for d in np.array_split(x.reshape(-1,24),max(1,x.size//24//1024)):
        v=np.broadcast_to(grid*.25,(len(d),10)).copy()
        stock=np.full_like(v,300.)
        for t,y in enumerate(d.T):
            if t==2:stock=np.minimum(2500,stock+grid)
            stock-=np.maximum(y,0)[:,None]
            v+=1.5*np.maximum(-stock,0)
            stock=np.maximum(0,stock)
            v+=.08*stock
        out.append(v)
    return np.vstack(out).reshape(*x.shape[:-1],10)
def components(cand,prob):
    assert cand.shape[1:]==(3,25,24) and prob.shape==(len(cand),2)
    assert np.all(cand>=0) and (prob>=0).all() and (prob<=1).all()
    mu=cand.mean(axis=2)
    return dict(raw=costs(cand).mean(2),point=costs(mu),mu=mu,prob=prob)
def mix(d,logodds):
    u=np.exp(-np.logaddexp(0.,-logodds))
    mass=np.c_[u,1-u]*np.repeat(d['prob'],2,0)
    w=np.c_[1-mass.sum(1),mass].reshape(-1,2,3)
    def avg(key):
        return np.einsum('ijk,ikl->ijl',w,d[key]).reshape(len(u),-1)
    full,point,p=avg('raw'),avg('point'),avg('mu')
    half=(np.repeat(d['raw'][:,0],2,0)+full)*.5
    mid=(grid[:-1]+grid[1:])*.5
    dist=(p.sum(1)[:,None]-300-mid)/200
    level=np.log(p.mean(1)[:,None]/75)*np.ones_like(dist)
    f=np.stack([np.ones_like(dist),-np.diff(full)/gap,-np.diff(point)/gap,np.clip(dist,-2,2),level],axis=-1)
    assert np.diff(f[:,:,1:4],axis=1).max()<1.e-8
    return f,dict(half=half.argmin(1),full=full.argmin(1),point=point.argmin(1))
def policy(x,v):
    m=x@v
    assert np.diff(m,axis=1).max()<1e-7
    return (m>0).sum(1)
def regret(obs,q):
    return obs[np.arange(len(q)),q]-obs.min(1)
def fit(x,y,weighted,lam):
    from scipy.optimize import minimize
    diff=-np.diff(y).ravel()
    w=abs(diff) if weighted else (diff!=0).astype(float)
    w=w/w.sum()
    design=x.reshape(-1,5)*np.sign(diff)[:,None]
    def obj(v):
        t=-design@v
        return w@np.logaddexp(0.,t)+.5*lam*(v@v), -design.T@(w*np.exp(-np.logaddexp(0.,-t)))+lam*v
    res=minimize(obj,np.zeros(5),method='L-BFGS-B',jac=True,bounds=[(None,None)]+[(0,None)]*3+[(None,None)],
                 options={'gtol':1e-10,'ftol':1e-15,'maxiter':2000})
    assert res.success, res.message
    return res.x
def train(write=False):
    t,d=load('train'),load('dev')
    A,B=[components(z['cand'],z['prob']) for z in [t,d]]
    yt,yd=[costs(z['y']) for z in [t,d]]
    assert len(yt)==960 and len(yd)==192
    fitted={}
    for label in ['9B','2B','equal']:
        X,Z=[mix(terms,z[label+'raw'] if label!='equal' else np.zeros(len(z['y'])))[0] for terms,z in [(A,t),(B,d)]]
        for weight in ([True] if label=='equal' else [False,True]):
            name=label+('-weighted' if weight else '-unit')
            trial=[]
            for lam in [1.e-3,1.e-4,1.e-5,1.e-6]:
                v=fit(X,yt,weight,lam)
                q=policy(Z,v)
                diff=-np.diff(yd)
                wrong=((np.arange(9)[None,:]<q[:,None])!=(diff>0))
                np.testing.assert_allclose((abs(diff)*wrong).sum(1),regret(yd,q),atol=1e-8)
                trial.append(dict(lam=lam,regret=float(regret(yd,q).mean()),theta=v.tolist()))
            best=int(np.argmin([v['regret'] for v in trial]))
            fitted[name]=dict(path=trial,pick=best,v=trial[best]['theta'])
            print(name,trial[best]['lam'],trial[best]['regret'])
    if write:
        save('fit.json',fitted)
        save('lock.json',{k:sha(k) for k in ('protocol.md','orders.py','train.npz','dev.npz','fit.json')})
    else:
        saved=read('fit.json')
        for k,z in fitted.items():
            assert saved[k]['pick']==z['pick']
            for a,b in zip(z['path'],saved[k]['path'],strict=True):
                np.testing.assert_allclose(a['theta'],b['theta'],atol=3e-5)
                np.testing.assert_allclose(a['regret'],b['regret'],atol=1e-9)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    train(cli.parse_args().write)

