"""Recompute Table 4B with Full and reproduce the archived Half rows first."""
from pathlib import Path
import numpy as np, argparse
here=Path(__file__).resolve().parent
paper=here.parent
def run(write=False):
    d=np.load(here/'ablation.npz')
    t=np.load(paper/'policy/test.npz')
    z=np.load(paper/'statistics.npz')
    mu0,mu1,mu2=t['cand'].mean(2).transpose(1,0,2)
    scale=d['sd'][:,None]; dif=(d['oracle'][::2]-d['oracle'][1::2])/scale
    mask=d['contrast']!=0
    cols=[]
    for r in ['2B','9B']:
        logits=d[r]
        both=(logits[:,0]+logits[:,1,::-1])*.5
        np.testing.assert_allclose(both[:,0]-both[:,1],t[r+'raw'])
        for f in (.5,1.):
            L=z['test-bolt-base'][:,None,:]+2*f*(z['test-bolt-L']-z['test-bolt-base'][:,None,:])
            stats=[]
            for i,p in enumerate([both,logits[:,0],both]):
                x=np.exp(p-p.max(axis=1,keepdims=True))
                if i==2:x=(x==x.max(1,keepdims=True)).astype(float)
                w=x/x.sum(1,keepdims=True)
                mass=w*f*np.repeat(t['prob'],2,0)
                mu=np.repeat(mu0,2,0)
                for j,v in enumerate([mu1,mu2]):
                    mu+=mass[:,j,None]*np.repeat(v-mu0,2,0)
                delta=(mu[::2]-mu[1::2])/scale
                score=(delta*d['contrast']).sum(1)
                direction=100*np.where(abs(score)<1e-7,.5,score>0).mean()
                contrast=((abs(delta-f*dif)*mask).sum(1)/mask.sum(1)).mean()
                q=(L*w[:,:,None]).sum(1).argmin(1)
                regret=z['test-bolt-regret'][np.arange(len(q)),q].mean()
                stats.append([direction,contrast,regret])
            if f==.5:np.testing.assert_allclose(stats,z['plan-ablation-'+r],atol=1e-8)
            else:cols.append(np.array(stats))
    out=[]
    for i,(name,v) in enumerate(zip([r'\textbf{Full model}','Single order','Hard choice'],np.hstack(cols))):
        line=[name]
        for j,y in enumerate(v):
            a=cols[j//3][:,j%3]
            best=y==(max(a) if j%3==0 else min(a))
            word=['%.1f','%.3f','%.2f'][j%3]%y
            line.append(('$\\mathbf{'+word+'}$') if best else '$'+word+'$')
        out.append(' & '.join(line)+r' \\')
    f=paper/'tables/full_ablation.tex'
    if write:f.write_text('\n'.join(out)+'\n',encoding='utf8',newline='\n')
    assert f.read_text(encoding='utf8').splitlines()==out
    print('PASS Full ablations and all archived Half endpoints.')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--write',action='store_true')
    run(a.parse_args().write)

