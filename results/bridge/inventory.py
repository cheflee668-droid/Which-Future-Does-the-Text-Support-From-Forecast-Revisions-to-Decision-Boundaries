"""Stated-probability comparisons. A row here is a complete pair, averaged over its two notices."""
from common import *
import sys
from unparsed import parse
sys.path.insert(0,str(paper/'policy'))
from orders import costs,grid
def avg(x):return x.reshape(-1,2).mean(1)
def run():
    sel=receipt('selector')
    assert sel['source']==sha('selector.py') and sel['protocol']==sha('protocol.md')
    S=load('selector.npz');R=load('../statistics.npz');archive=load('../full/predictions.npz')
    res={};pred={}
    for a in ['bolt','sun']:
        group=[]
        for panel in ['test','rewrite','dispatch']:
            src='test' if panel=='rewrite' else panel
            np.testing.assert_array_equal(S[panel+'-ids'],archive[panel+'-id'])
            key=panel+'-'+a;pre=src+'-'+a+'-'
            half,base,reg,y=[R[pre+v] for v in ['L','base','regret','truth']]
            k=key+'-full-'
            full=2*half-base[:,None,:];idx=np.arange(len(y))
            methods={'equal':np.full(len(y),.5),'gold':1.-y}
            for r in ['2B','9B']:
                for h in ['frozen','ce','switch']:
                    tag=r+'-'+h
                    methods[tag]=np.exp(-np.logaddexp(0.,-archive[k+tag+'-logits']))
            for seed in [17,29,43]:
                methods['LoRA'+str(seed)]=1.-S[panel+'-'+str(seed)].argmax(-1)
            opt=full[idx,y].argmin(1)
            eligible=opt[::2]!=opt[1::2]
            obj=res[key]=dict(eligible=int(eligible.sum()))
            data={}
            for name,u in methods.items():
                def order(L):return (u[:,None]*L[:,0]+(1.-u[:,None])*L[:,1]).argmin(1)
                q=order(full);loss=avg(reg[idx,q])
                ex=avg(full[idx,y,q]-full[idx,y,opt])
                hit=(u!=.5)&((u<.5)==y)
                if name.endswith(('frozen','ce','switch')):
                    np.testing.assert_array_equal(q,archive[k+name+'-q'])
                if name.startswith('LoRA') and key=='test-bolt':
                    jj=[17,29,43].index(int(name[-2:]))
                    np.testing.assert_allclose([100*hit.mean(),reg[idx,order(half)].mean()],R['selector-runs'][jj,[0,5]],atol=1e-7)
                obj[name]=dict(regret=float(loss.mean()),excess=float(ex.mean()),both=float(hit.reshape(-1,2).all(1).mean()),plan=float(hit.mean()))
                pred[key+'-'+name+'-q']=q;pred[key+'-'+name+'-loss']=loss;data[name]=(q,loss)
            obj['LoRA']={metric:float(np.mean([obj['LoRA'+str(seed)][metric] for seed in (17,29,43)])) for metric in obj['gold']}
            print(key,[(n,round(obj[n]['regret'],3)) for n in ['equal','gold','LoRA','2B-frozen','9B-frozen','2B-ce','9B-ce']], 'LoRA plan/joint',round(obj['LoRA']['plan'],4),round(obj['LoRA']['both'],4))
            for name,b in [('gold','equal'),('9B-frozen','equal'),('9B-frozen','gold')]:
                q,x=data[name];qb,xb=data[b]
                different=(q!=qb).reshape(-1,2).any(1)
                r=test(x-xb)
                r['changed']=int(different.sum())
                r['larger']=int(np.sum(q>qb));r['smaller']=int(np.sum(q<qb))
                diff=reg[idx,q]-reg[idx,qb]
                r['up_part']=float(np.where(q>qb,diff,0.).mean())
                r['down_part']=float(np.where(q<qb,diff,0.).mean())
                assert not np.any(different&~eligible)
                obj[name+'-vs-'+b]=r
                if b=='equal' and panel!='rewrite':group.append(r)
            out=np.mean([data['LoRA'+str(seed)][1] for seed in (17,29,43)],axis=0)
            for n in ['2B-frozen','9B-frozen']:obj[n+'-vs-LoRA']=test(data[n][1]-out)
        holm(group)
        group2=[res[t+'-'+a][n+'-vs-LoRA'] for t in ['test','rewrite','dispatch'] for n in ['2B-frozen','9B-frozen']]
        holm(group2)
        print('dispatch signed costs',*[res['dispatch-'+a][n] for n in ['gold-vs-equal','9B-frozen-vs-equal','9B-frozen-vs-gold']])
    return res,pred
def extraction():
    generated=read('generated.json')
    m=read('extraction.json')
    assert m['output']==sha('generated.json') and all(v==sha(k) for k,v in m['files'].items())
    ledger=read('plans.json');G=ledger['gold']
    d=load('../policy/test.npz');ids=load('../full/test.npz')['id']
    B=np.repeat(d['cand'][:,0],2,0)
    c=costs(B).mean(1)
    realized=costs(d['y']);reg=realized-realized.min(1,keepdims=True)
    np.testing.assert_allclose(reg,load('../statistics.npz')['test-bolt-regret'])
    def field(r):
        return [r['name'],r['start'] if r['end']>=0 else -1,r['end'],round(r['magnitude']*100),round(r['probability']*100)]
    res={};pred={}
    for mode in ['canonical','words','rewrite','single-canonical','single-words']:
        single=mode.startswith('single')
        n=len(ids)
        w=np.zeros((n,2))
        paths=np.stack([B,B],axis=1)
        ok=[];hit=[];joint=[];mix=np.zeros_like(w)
        for i,k in enumerate(ids):
            truth,records=G[k]
            ref=[field(r) for r in records]
            assert ref[d['truth'][i]][0]==truth
            if single:
                val=ledger['baseline'][mode[7:]]['extracted'][k]['selected']
                pair=[field(val)] if val else None
                p=np.array([1.])
            else:
                text,v=generated[mode][k];pair=parse(text)
                p=soft(v) if v else None
            ok.append(bool(pair))
            if not pair:
                hit.append(False);joint.append(False);continue
            hit.append(bool(pair[np.argmax(p)][0]==truth and (len(p)==1 or p[0]!=p[1])))
            joint.append(pair[0]==ref[d['truth'][i]] if single else sorted(ref)==sorted(pair))
            for j,(_,a,b,delta,prob) in enumerate(pair):
                if b>=0:paths[i,j,:,a:b+1]*=1+delta/100.
                w[i,j]=prob/100.
            mix[i,:len(p)]=p
        pp=costs(paths).mean(2)
        row=dict(valid=int(sum(ok)),fields=int(sum(joint)),auth=int(sum(hit)),both=int(np.array(hit).reshape(-1,2).all(1).sum()))
        for name,r in [('weighted',w*mix),('equal',w/2)]:
            if name=='equal' and single:continue
            cost=c+np.einsum('ij,ijq->iq',r,pp-c[:,None])
            q=cost.argmin(1)
            err=reg[np.arange(n),q]
            row[name]=float(err.mean());pred[mode+'-'+name+'-q']=q
            pred[mode+'-'+name+'-regret']=err
        print(mode,row)
        res[mode]=row
    return res,pred
if __name__=='__main__':
    result,preds=run()
    if '--selector-only' not in sys.argv:
        raw,arr=extraction()
        result['unparsed']=raw;preds.update(arr)
        writecheck('inventory_results',result,preds,'--write' in sys.argv)

