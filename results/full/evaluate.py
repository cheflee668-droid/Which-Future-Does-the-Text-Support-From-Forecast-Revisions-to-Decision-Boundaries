"""Evaluate the locked heads. Save all per-notice predictions and pair comparisons."""
from fit import (load, inp, validate_seal, seal, here, save, read, cases, orders,
                 costs, readers, rules, anchors, grid, np, argparse, time, expit)

def compare(x):
    # Input is one difference per pair. Retain zero differences in all averages.
    rng=np.random.default_rng(823617)
    means=np.concatenate([x[rng.integers(len(x),size=(500,len(x)))].mean(1) for _ in range(40)])
    a=x[x!=0]
    v=abs(a.sum())
    if len(a)<=20:
        s=np.array([0.])
        for z in a:s=np.r_[s-z,s+z]
        p=(abs(s)>=v-1.e-10).mean()
    else:
        rng=np.random.default_rng(823617)
        hits=1
        for start in range(0,99999,500):
            s=rng.integers(2,size=(min(500,99999-start),len(a)))*2-1
            hits+=np.count_nonzero(abs(s@a)>=v-1.e-10)
        p=hits/100000
    lo,hi=np.quantile(means,[.025,.975])
    return dict(delta=float(x.mean()),lo=float(lo),hi=float(hi),p=float(p),nonzero=len(a))
def holm(family):
    prev=0.
    for i,rec in enumerate(sorted(family,key=lambda v:v['p'])):
        prev=max(prev,min(1.,(len(family)-i)*rec['p']))
        rec['holm']=prev
def avg(x):return x.reshape(-1,2).mean(1)
def num(mask):return int(np.count_nonzero(mask))
def mean(x):return float(np.mean(x))
def measure(d,s,R):
    q,e=orders(d,s)
    i=np.arange(len(q))
    correct=s*d['y']>0
    both=correct.reshape(-1,2).all(1)
    diff=q[::2]!=q[1::2]
    assert not np.any(diff&~d['eligible'])
    regret=R[i,q]
    swap=avg(R[i,q[i^1]]-regret)
    arrays=dict(logits=s,q=q,order=grid[q],regret=regret,excess=e,both=both,swap=swap)
    stats=dict(both=num(both),distinct=num(diff),swap=mean(swap),swap_up=num(swap>1.e-9),swap_down=num(swap< -1.e-9),
               regret=mean(regret),excess=mean(e),miss=num(e>1.e-8),
               opt_eligible=2*num(d['eligible'])-num(e>1.e-8))
    return arrays,stats
def compare_scores(m1,m0):
    return dict(changed=num(m1['q']!=m0['q']),fix=num((m0['excess']>1.e-8)&(m1['excess']<=1.e-8)),
                break_opt=num((m0['excess']<=1.e-8)&(m1['excess']>1.e-8)),
                **{k:compare(avg(m1[k]-m0[k])) for k in ('regret','excess')})
def close(a,b):
    if isinstance(b,dict):
        assert set(a)==set(b)
        for k in b:close(a[k],b[k])
    elif isinstance(b,np.ndarray) and b.dtype.kind in 'USbiu':
        np.testing.assert_array_equal(a,b)
    else:np.testing.assert_allclose(a,b,rtol=1.e-7,atol=2.e-8)
def run(write):
    start=time.perf_counter()
    validate_seal('lock.json')
    heads=load(here/'heads.npz')
    old=load(here.parent/'statistics.npz')
    ref=read('../policy/results.json')['means']
    stats={}; pred={}; data={}; families={}
    def register(group,d,x):
        families.setdefault(group,[]).append(d[x])
    for panel in ('test','rewrite','dispatch'):
        split='test' if panel=='rewrite' else panel
        if split==panel:
            x,off,ds,ids=cases(panel)
            y=inp(panel,['y'])['y']
            C=costs(y)
            R=C-C.min(axis=1,keepdims=True)
            for a in anchors:
                pre=panel+'-'+a+'-'
                np.testing.assert_allclose(ds[a,'half']['L'],old[pre+'L'],atol=1.e-8)
                np.testing.assert_allclose(ds[a,'full']['L'],2*old[pre+'L']-old[pre+'base'][:,None,:],atol=1.e-8)
                np.testing.assert_allclose(R,old[pre+'regret'],atol=1.e-8)
                np.testing.assert_array_equal(ds[a,'full']['truth'],old[pre+'truth'])
        else:
            src=load(here/'rewrite.npz')
            np.testing.assert_array_equal(ids,src['id'])
            x={r:src[r].astype(float) for r in readers}
            off={r:inp('rewrite',[r+'raw'])[r+'raw'] for r in readers}
            close(inp('test',['cand','prob','truth','y']),inp('rewrite',['cand','prob','truth','y']))
        pred[panel+'-id']=ids
        for (a,rule),d in ds.items():
            key='-'.join([panel,a,rule])
            eligible=d['eligible']
            counts=dict(pairs=len(eligible),eligible=num(eligible),switches=len(d['idx']))
            counts['equal']=mean(measure(d,np.zeros(len(ids)),R)[0]['regret'])
            counts['gold']=mean(measure(d,1000*d['y'],R)[0]['regret'])
            pred[key+'-eligible']=eligible
            pred[key+'-endpoints']=grid[d['L'][::2].argmin(2)]
            pred[key+'-truth']=d['truth']
            stats[key]=counts
            for r in readers:
                label=key+'-'+r
                H=x[r]/heads[r+'-rms']
                sc={'frozen':off[r]}
                for kind in ('ce','switch'):
                    sc[kind]=off[r]+H@heads['-'.join([r,a,rule,kind])]
                    if rule=='full':
                        sc['old-'+kind]=off[r]+H@heads['-'.join([r,a,'half',kind])]
                data[label]={}
                rec=counts[r]={}
                for kind,s in sc.items():
                    arrays,summary=measure(d,s,R)
                    data[label][kind]=arrays
                    rec[kind]=summary
                    pred.update({label+'-'+kind+'-'+k:v for k,v in arrays.items()})
                    if a=='bolt' and kind=='frozen':
                        np.testing.assert_allclose(summary['regret'],ref[panel][r+'-'+rule],atol=1.e-8)
                    if a=='bolt' and rule=='half':
                        prev={'frozen':'raw','ce':'ce','switch':'boundary'}[kind]
                        np.testing.assert_allclose(expit(s),expit(inp(panel,[r+prev])[r+prev]),atol=1.e-6)
                c=rec['contrast']=compare_scores(data[label]['switch'],data[label]['ce'])
                for metric in ('regret','excess'):
                    register((a,rule,metric,'rewrite' if panel=='rewrite' else 'originals'),c,metric)
                if rule=='full':
                    rec['fixed_heads']=compare_scores(data[label]['old-switch'],data[label]['old-ce'])
                if panel=='rewrite':
                    orig=data['test-'+a+'-'+rule+'-'+r]['frozen']
                    rev=data[label]['frozen']
                    lost=orig['both']&~rev['both']
                    changed=(rev['q']!=orig['q']).reshape(-1,2).any(1)
                    assert not np.any(changed&~eligible)
                    delta=avg(rev['regret']-orig['regret'])
                    pred[label+'-lost']=lost
                    pred[label+'-changed']=changed
                    rec['transition']=tr=dict(lost=num(lost),gained=num(~orig['both']&rev['both']),
                        unchanged=num(lost&~changed),ineligible=num(lost&~eligible),active_unchanged=num(lost&eligible&~changed),
                        affected=num(lost&changed),any_change=num(changed),rewrite_cost=compare(delta))
                    assert tr['ineligible']+tr['active_unchanged']==tr['unchanged']
                    register((a,'rewrite_cost'),tr,'rewrite_cost')
    for a in anchors:
        for r in readers:
            def frozen(p,rule):return data['-'.join([p,a,rule,r])]['frozen']
            def dr(p):return avg(frozen(p,'full')['regret']-frozen(p,'half')['regret'])
            k='rewrite-'+a+'-full'
            tr=stats[k][r]['transition']
            tr.update(original_cost=compare(dr('test')),interaction=compare(dr('rewrite')-dr('test')))
            for field in ('interaction','original_cost'):register((a,field),tr,field)
            np.testing.assert_array_equal(pred[k+'-'+r+'-lost'],pred['rewrite-'+a+'-half-'+r+'-lost'])
    for v in families.values():holm(v)
    tr=stats['rewrite-bolt-half']['9B']['transition']
    assert (tr['lost'],tr['unchanged'],tr['ineligible'],tr['any_change'])==(95,85,78,19)
    assert stats['test-bolt-half']['9B']['contrast']['changed']==1
    assert stats['test-bolt-half']['2B']['contrast']['changed']==2
    assert stats['test-bolt-half']['eligible']==64
    for key,b in stats.items():
        print(key,b['eligible'],'eligible',b['switches'],'switches')
        for r in readers:
            u=b[r]
            con=u['contrast']
            print(r,'distinct, swap up/down',*[u['frozen'][k] for k in ('distinct','swap_up','swap_down')],
                  'CE minima, switch changes',u['ce']['opt_eligible'],con['changed'],'dE/dR, adjusted p',
                  *[round(con[m][k],5) for m in ('excess','regret') for k in ('delta','holm')])
            if 'transition' in u:print('rewrites',*[u['transition'][k] for k in ('lost','unchanged','ineligible','any_change')])
    base=['lock.json','evaluate.py','../statistics.npz','../policy/results.json']
    for panel in ['test','rewrite','dispatch']:base.extend([panel+'.npz','../policy/'+panel+'.npz'])
    if write:
        with (here/'predictions.npz').open('xb') as f:np.savez_compressed(f,**pred)
        save('results.json',stats)
        save('evaluation.json',seal(base+['predictions.npz','results.json']))
    validate_seal('evaluation.json')
    close(stats,read('results.json'))
    close(pred,load(here/'predictions.npz'))
    print('PASS paired outcomes, thresholds, archive checks and predictions. Seconds',round(time.perf_counter()-start,3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    run(p.parse_args().write)

