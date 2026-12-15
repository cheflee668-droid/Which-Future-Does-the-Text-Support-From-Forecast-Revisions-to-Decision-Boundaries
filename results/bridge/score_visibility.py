"""Score time-aligned forecasts. Fit one scalar on DSM only. Run from any directory."""
from common import *
import sys,re
from statistics import NormalDist
def temp(text,key):
    # Transparent comparator for English low/high ranges. Missing values leave that knot at baseline.
    m=re.search(r'\b'+key+r's?\s+(?:in the |of )?(?:(lower|low|mid|middle|upper|around|near)\s*[- ]?\s*)?(minus |negative )?(\d+)(s|\b)',text.lower())
    if not m:return None
    return (-1 if m[2] else 1)*(int(m[3])+({'lower':2,'low':2,'upper':8}.get(m[1],5) if m[4]=='s' else 0))
def loadindex(y):return abs(y-18).mean(-1)
def nearest(v):return np.ceil(v-.5).astype(int)
def measure(f,y,candidates,w,alpha):
    # One row per date and one trajectory per alternative and baseline seed.
    avg=np.einsum('sijt,ij->sit',candidates,w)
    pred=f+alpha*(avg-f)
    req=loadindex(y)
    idx=loadindex(f)*(1-alpha)+alpha*np.einsum('sij,ij->si',loadindex(candidates),w)
    q=nearest(idx)
    cost=(q-req)**2-(nearest(req)-req)**2
    assert cost.min()>-1.e-8 and q.min()>=0
    return dict(mse=((pred-y)**2).mean(-1),mae=abs(pred-y).mean(-1),regret=cost,pred=pred,q=q)
def run(st,fit,pr,day,scores):
    dsm=st=='dsm'
    cases=read('../temporal/observations.json' if dsm else st+'_ledger.json')['cases']
    inp=read(st+'_inputs.json')
    dates=[r['date'] for r in cases]
    assert len(set(dates))==len(inp)==len(cases)
    for i,(x,y) in enumerate(zip(cases,inp)):
        assert x['date']==y['id']
        assert x['last']<x['origin']<x['first'] and max(x['sent'],x['issue'],x['zone_issue'])<x['origin']
        assert x['start']>read('models.json')['thuml/sundial-base-128m']['public'][:10]
        assert not i or cases[i-1]['end']<x['start']
        assert hashlib.sha256(y['text'].encode()).hexdigest()==x['text_sha256']
        assert hashlib.sha256(json.dumps(y['history']).encode()).hexdigest()==x['history_sha256']
    use=np.array(dates)>day
    assert np.array_equal(use,np.arange(60)>=20) if dsm else (not use[0])
    assert cases[np.flatnonzero(use)[0]]['start']>read('../temporal/observations.json')['cases'][19]['end']
    y=np.array([x['target'] for x in cases])
    sun=load(st+'_sun.npz')
    np.testing.assert_array_equal(sun['dates'],dates)
    f=np.stack([sun[str(i)].astype(float).mean(1) for i in (17,29,43)])
    if dsm:assert sha('dsm_sun.npz')==sha('../temporal/sun.npz')
    results=dict(n=int(use.sum()),first=dates[np.flatnonzero(use)[0]],last=dates[-1])
    t=np.arange(1,25);h=np.array([a['history'] for a in inp])
    data={'baseline':(f[:,:,None],np.ones((len(inp),1)))}
    hl=np.interp(t,[0,12,21],[0,1,0]);hh=np.interp(t,[0,12,21],[0,0,1])
    v=np.arange(-10,11,5)/1.8
    offs=(v[:,None,None]*hl+v[None,:,None]*hh).reshape(25,24)
    paths=f[:,:,None,:]+offs
    for mode in ['current','stale','none','hidden','old','blind']:
        condition={'hidden':'current','old':'stale','blind':'none'}
        prefix='hidden/' if mode in condition else 'shown/'
        xmode=condition.get(mode,mode)
        p,q=[np.stack([scores[prefix+'/'.join([st,d,xmode,lab])] for d in dates]) for lab in ['overnight','daytime']]
        weights=(p[:,:,None]*q[:,None,:]).reshape(-1,25)
        data[mode]=(paths,weights)
        results['center-'+mode]=int(np.sum(np.stack([p,q])[:,use].argmax(-1)==2))
        results['center-all-'+mode]=int(np.sum(np.stack([p,q]).argmax(-1)==2))
    low=f.mean(0)[:,:12].min(1);high=f.mean(0)[:,12:].max(1)
    vals=np.array([[temp(x['text'],key) for key in ['low','high']] for x in inp],float)
    results['readable']=int(np.isfinite(vals).all(1)[use].sum())
    lo,hi=np.nan_to_num((vals-32)/1.8-np.stack([low,high],1),nan=0).T
    parser=f+lo[:,None]*hl+hi[:,None]*hh
    data['rule']=(parser[:,:,None],np.ones((len(inp),1)))
    outputs={}
    for name,(paths,w) in data.items():
        np.testing.assert_allclose(w.sum(1),1)
        r=np.einsum('sijt,ij->sit',paths,w)-f
        if dsm and name in ('current','hidden','rule'):
            x=r[:,:20]
            fit[name]=float(np.clip(((y[:20]-f[:,:20])*x).sum()/(x*x).sum(),0.,1.))
        for mode in ['raw','cal']:
            if name=='baseline' and mode=='cal':continue
            alpha=1. if mode=='raw' else fit[{'stale':'current','none':'current','old':'hidden','blind':'hidden'}.get(name,name)]
            m=measure(f,y,paths,w,alpha)
            key=name if mode=='raw' else name+'_cal'
            outputs[key]=m
            for a,b in m.items():pr[st+'-'+key+'-'+a]=b
            row=results[key]={}
            for metric in ['mse','mae','regret']:
                x=m[metric][:,use].mean(1);row[metric]=[float(x.mean()),float(x.std(ddof=1))]
            row['changes']=(m['q'][:,use]!=outputs['baseline']['q'][:,use]).sum(1).tolist()
            print(st,key,' '.join(f"{row[x][0]:.3f}" for x in ['mse','mae','regret']),row['changes'])
    group=[]
    for ref in ('current_cal','baseline','old_cal','rule_cal'):
        for metric in ('mse','regret'):
            d=(outputs['hidden_cal'][metric]-outputs[ref][metric]).mean(0)[use]
            res=test(d,block=True);group.append(res)
            results[ref+'-'+metric]=res
    holm(group)
    print('fit',fit,'dates',results['n'],results['first'],'p',[(round(b['delta'],3),round(b['holm'],5),np.round(b['block'],3).tolist()) for b in group])
    pr[st+'-dates']=np.array(dates)
    pr[st+'-observed']=y
    return results
if __name__=='__main__':
    for label in ('mcw_sun','visibility'):receipt(label)
    scores={}
    for tag,pre in [('periods','shown/'),('visibility','')]:
        b=load(tag+'.npz')
        scores.update({pre+k:v for k,v in zip(b['keys'],soft(b['logits']),strict=True)})
    day=read('../temporal/observations.json')['cases'][19]['date']
    fit={};pr={}
    obj={st:run(st,fit,pr,day,scores) for st in ('dsm','alo','mcw')}
    obj.update(fit=fit)
    for x in ('dsm','alo'):
        ref=read('weather_results.json')[x]
        for k in ['current','current_cal','rule','rule_cal','baseline','stale_cal','none_cal']:
            for metric in ('mse','regret'):
                np.testing.assert_allclose(obj[x][k][metric],ref[k][metric],atol=1.e-8)
    writecheck('visibility_results',obj,pr,'--write' in sys.argv)
