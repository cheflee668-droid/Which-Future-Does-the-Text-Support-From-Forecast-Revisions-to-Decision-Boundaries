"""Check the inventory sensitivity analysis from archived scores. Requires only NumPy."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
here=Path(__file__).resolve().parent
paper=here.parent
def read(k):return json.loads((here/k).read_text(encoding='utf8'))
def data(k):
    with np.load(k,allow_pickle=False) as z:return dict(z)
def pm(n):return '$%+.3f$'%n if abs(n)>=.0005 else '$0.000$'
def pval(p):return '$<0.001$' if p<.001 else ('$%.4f$'%p if .03<=p<=.07 else '$%.3f$'%p)
def interval(d):return '$[%+.3f,%+.3f]$'%(d['lo'],d['hi'])
def row(t):return ' & '.join(map(str,t))+r' \\'
def fmt(x):return '$%.3f$'%x
def model(size):return r'\readerid{Qwen3.5-'+size+'}'
def name(a):return 'Bolt' if a=='bolt' else 'Sundial'
def sigmoid(z):return np.exp(-np.logaddexp(0.,-z))
def avg(x):return x.reshape(-1,2).mean(1)
def check_files():
    for path in ['lock.json','evaluation.json']:
        for filename,h in read(path).items():
            assert hashlib.sha256((here/filename).read_bytes()).hexdigest()==h,filename
def run(write=False):
    check_files()
    j=read('results.json');p=data(here/'predictions.npz');val=read('validation.json')
    s=data(paper/'statistics.npz')
    rules=('half','full');readers=('2B','9B');anchors=('bolt','sun')
    out={}; tables={}
    for panel in ('test','rewrite','dispatch'):
        split='test' if panel=='rewrite' else panel
        for a in anchors:
            base=split+'-'+a+'-'
            H=s[base+'L'];B=s[base+'base']
            R=s[base+'regret'];truth=s[base+'truth']
            idx=np.arange(len(truth))
            for rule in rules:
                L=H if rule=='half' else 2*H-B[:,None,:]
                k=panel+'-'+a+'-'+rule
                auth=L[idx,truth]
                eligible=L[::2,0].argmin(1)!=L[::2,1].argmin(1)
                np.testing.assert_array_equal(eligible,p[k+'-eligible'])
                np.testing.assert_array_equal(s['grid'][L[::2].argmin(2)],p[k+'-endpoints'])
                assert eligible.sum()==j[k]['eligible']
                def measures(u):
                    q=(L[:,0]*u[:,None]+L[:,1]*(1-u[:,None])).argmin(1)
                    correct=np.where(truth==0,u>.5,u<.5)
                    both=correct.reshape(-1,2).all(1)
                    regret=R[idx,q]
                    swap=avg(R[idx,q[idx^1]]-regret)
                    excess=auth[idx,q]-auth.min(1)
                    acc=np.where(u==.5,.5,correct)
                    return dict(both=both,regret=regret,swap=swap,excess=excess,acc=acc,q=q)
                for r in readers:
                    for head in ('frozen','ce','switch')+(('old-ce','old-switch') if rule=='full' else ()):
                        label=k+'-'+r+'-'+head
                        u=sigmoid(p[label+'-logits'])
                        if head=='frozen':
                            np.testing.assert_allclose(u,s[('rewrite-' if panel=='rewrite' else base)+r+'-raw'],atol=1e-7)
                        m=measures(u)
                        for metric in ('q','excess','regret','swap','both'):
                            np.testing.assert_allclose(m[metric],p[label+'-'+metric],atol=1e-8)
                        for metric in ('regret','excess','swap'):
                            np.testing.assert_allclose(m[metric].mean(),j[k][r][head][metric],atol=1e-8)
                        out[label]=m
                    n=j[k][r]['contrast']['changed']
                    assert n==np.sum(out[k+'-'+r+'-ce']['q']!=out[k+'-'+r+'-switch']['q'])
                if k=='rewrite-bolt-full':
                    labels=['First record','Nearest cue','Clause overlap']
                    values=[measures(s['rewrite-'+v]) for v in ('blind','lexical','overlap')]
                    for r in readers:
                        labels.extend(model(r)+', '+xx for xx in ['frozen','classification','with switches'])
                        values.extend(out[k+'-'+r+'-'+h] for h in ('frozen','ce','switch'))
                    labels.append('Known grammar');values.append(measures(s['rewrite-grammar']))
                    rows=[]
                    for i,(label,v) in enumerate(zip(labels,values)):
                        if i in (3,6,9):rows.append(r'\midrule')
                        vals=[v['acc'].mean(),v['both'].mean()]+[v['both'][s['family']==f].mean() for f in ('Authority','Revision','Reference','Scope')]
                        rows.append(row([label]+['$%.1f$'%(100*f) for f in vals]+[fmt(v['excess'].mean()),'$%.2f$'%v['regret'].mean(),'$%.2f$'%v['swap'].mean()]))
                    tables['full_language']=rows
                if panel!='rewrite':
                    d=j[k]
                    numeric=R[idx,B.argmin(1)].mean()
                    eq=measures(np.full(len(idx),.5))['regret'].mean()
                    gold=measures(1.-truth)['regret'].mean()
                    np.testing.assert_allclose([eq,gold],[d['equal'],d['gold']])
                    reg=[d[r]['frozen']['regret'] for r in readers]
                    tables.setdefault('both_orders',[]).append(row([('Inventory' if panel=='test' else 'Dispatch'),name(a),rule.title(),
                        f"{d['eligible']}/{d['pairs']}",*['%.2f'%x for x in (numeric,eq,gold,*reg)],pm(reg[1]-eq)]))
    # Additional descriptive counts in Sections 5.3 and I. No subgroup hypothesis tests.
    h0=p['test-bolt-half-eligible']
    h1=p['test-bolt-full-eligible']
    assert ((h0&h1).sum(),(~h0&h1).sum(),(h0&~h1).sum())==(44,87,20)
    for r,expected in [('2B',(4,1)),('9B',(0,2))]:
        e=[out['test-bolt-full-'+r+'-'+k]['excess']>1.e-8 for k in ('ce','switch')]
        assert ((e[0]&~e[1]).sum(),(~e[0]&e[1]).sum())==expected
    trans=[];refits=[];inter=[];validation=[]
    for a in anchors:
        if trans:trans.append(r'\midrule');inter.append(r'\midrule');refits.append(r'\midrule')
        for r in readers:
            for rule in rules:
                base=a+'-'+rule
                b='test-'+base+'-'+r+'-frozen'
                w='rewrite-'+base+'-'+r+'-frozen'
                x,y=out[b],out[w]
                lost=x['both']&~y['both']
                el=p['test-'+base+'-eligible']
                changed=(y['q']!=x['q']).reshape(-1,2).any(1)
                t=j['rewrite-'+base][r]['transition']
                numbers=[lost.sum(),(lost&~el).sum(),(lost&el&~changed).sum(),(lost&changed).sum(),changed.sum()]
                assert numbers==[t[n] for n in ('lost','ineligible','active_unchanged','affected','any_change')]
                moved=lost&changed
                rises=[int((avg(y[metric]-x[metric])[moved]>1.e-8).sum()) for metric in ('excess','regret')]
                if base=='bolt-full' and r=='9B':assert [int(moved.sum()),*rises]==[25,24,21]
                print('Frozen',a,r,rule,'new failures changing orders, higher excess, higher regret:',int(moved.sum()),*rises)
                d=t['rewrite_cost']
                np.testing.assert_allclose(d['delta'],(y['regret']-x['regret']).mean())
                trans.append(row([name(a),r,rule.title(),el.sum(),*numbers,fmt(x['regret'].mean()),fmt(y['regret'].mean()),
                                  pm(d['delta']),interval(d),pval(d['holm'])]))
                if rule=='full':
                    o=t['original_cost'];m=t['interaction']
                    delta_h=j['rewrite-'+a+'-half'][r]['transition']['rewrite_cost']['delta']
                    np.testing.assert_allclose(m['delta'],d['delta']-delta_h)
                    inter.append(row([name(a),model(r),pm(o['delta']),interval(o),pval(o['holm']),pm(m['delta']),interval(m),pval(m['holm'])]))
        for rule in rules:
            b=[val['-'.join((r,a,rule,h))] for r in readers for h in ('ce','switch')]
            rec=b[0]
            validation.append(row([name(a),rule.title(),rec['train_eligible'],rec['dev_eligible'],rec['train_edges'],rec['dev_edges'],
                            *['$10^{%d}$'%int(round(np.log10(t['lam']))) for t in b]]))
        for panel,tag in [('test','Original'),('rewrite','Rewrite'),('dispatch','Dispatch')]:
            for r in readers:
                H=j[panel+'-'+a+'-half']; F=j[panel+'-'+a+'-full']
                h=H[r]['contrast'];f=F[r]['contrast'];x=F[r]['fixed_heads']
                d=f['regret'];e=f['excess']
                refits.append(row([name(a),tag,r,'%d/%d'%(F[r]['ce']['opt_eligible'],2*F['eligible']),
                        h['changed'],x['changed'],f['changed'],pm(e['delta']),interval(e),pval(e['holm']),
                        pm(d['delta']),interval(d),pval(d['holm'])]))
    tables.update(full_transition=trans,full_interaction=inter,full_refits=refits,full_validation=validation)
    for namekey,rows in tables.items():
        path=paper/'tables'/(namekey+'.tex')
        if write:path.write_text('\n'.join(rows)+'\n',encoding='utf8',newline='\n')
        assert rows==path.read_text(encoding='utf8').splitlines(),namekey
    # Independent calculation of the Full threshold in Figure 2.
    with np.load(here/'train.npz') as f:i=int(np.flatnonzero(f['id']=='rv2_train_0128_b')[0])
    with np.load(paper/'policy/train.npz') as f:
        cand=f['cand'][i//2];prob=f['prob'][i//2]
        def cost(m):
            q=s['grid']
            stock=np.zeros((len(m),len(q)))+300.
            v=.25*q.copy()
            for hour,y in enumerate(m.T):
                if hour==2:stock+=q
                stock-=y[:,None]
                v+=np.maximum(-stock,0).mean(0)*1.50
                stock=np.maximum(stock,0)
                v+=stock.mean(0)*.08
            return v
        C=np.array([cost(x) for x in cand])
        L=(C[:1]+prob[:,None]*(C[1:]-C[:1]))[::-1]
    hi,lo=L.argmin(1)
    assert (s['grid'][hi],s['grid'][lo])==(1200,1000)
    g=L[:,hi]-L[:,lo]
    tau=g[1]/(g[1]-g[0])
    at=tau*L[0]+(1-tau)*L[1]
    np.testing.assert_allclose(at[[hi,lo]],at.min(),atol=1e-8)
    marks=(paper/'figures/refined_marks.tex').read_text(encoding='utf8')
    for key,n in [('FullSwitchU',8),('FullSwitchLabel',4)]:
        assert '\\def\\'+key+'{'+format(tau,'.'+str(n)+'f')+'}' in marks
    print('PASS Full/Half. All orders and metrics, six generated tables, Full example',round(tau,8))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    run(p.parse_args().write)

