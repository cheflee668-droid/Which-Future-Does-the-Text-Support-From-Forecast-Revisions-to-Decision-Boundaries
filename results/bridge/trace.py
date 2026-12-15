"""Descriptive follow-up after the visibility comparisons. No further fitting or selection."""
from common import *
from score_visibility import measure, loadindex, nearest
import sys
def trace():
    z=load('visibility_results.npz')
    choices=load('diagnostics.npz')
    results={};output={}
    for st in ['dsm','alo','mcw']:
        k=st+'-'
        group=z[k+'dates']>'2025-11-28'
        y=z[k+'observed'][group]
        f=z[k+'baseline-pred'][:,group]
        t=np.arange(1,25)
        night=np.interp(t,[0,12,21],[0,1,0]);day=np.interp(t,[0,12,21],[0,0,1])
        v=np.arange(-10,11,5)/1.8
        shifts=(v[:,None,None]*night+v[None,:,None]*day).reshape(25,24)
        paths=f[:,:,None,:]+shifts
        # Use the same underlying candidate grid, before display rounding to one decimal.
        # A missing temperature always maps to zero offset. The comparison is uncalibrated throughout.
        close=choices[k+'nearest'].copy()
        close[close==-1]=2
        grid=np.eye(25)[5*close[:,0]+close[:,1]]
        g=measure(f,y,paths,grid,1.)
        for name,a in g.items():output[k+'grid-'+name]=a
        changed=(choices[k+'shown']!=choices[k+'hidden']).any(axis=-1)
        a=z[k+'current-q'][:,group]
        b=z[k+'hidden-q'][:,group]
        better=z[k+'hidden-regret'][:,group]-z[k+'current-regret'][:,group]
        # Reconstruct the two policies from the cost crossings along their convex combination.
        qa=loadindex(paths)
        qmin=nearest(qa.min(-1));qmax=nearest(qa.max(-1))
        scores={}
        for tag,pre in [('periods','shown/'),('visibility','')]:
            raw=load(tag+'.npz')
            scores.update({pre+n:w for n,w in zip(raw['keys'],soft(raw['logits']),strict=True)})
        def expectation(name):
            w=np.array([[scores[f'{name}/{st}/{date}/current/{q}'] for q in ['overnight','daytime']] for date in z[k+'dates'][group]])
            return np.einsum('sij,ij->si',qa,(w[:,0,:,None]*w[:,1,None,:]).reshape(-1,25))
        left=expectation('shown');right=expectation('hidden')
        np.testing.assert_array_equal(nearest(left),a)
        np.testing.assert_array_equal(nearest(right),b)
        crossing=np.arange(0,100)+.5
        count=((np.minimum(left,right)[:,:,None]<=crossing)&(np.maximum(left,right)[:,:,None]>crossing)).sum(-1)
        np.testing.assert_array_equal(count,abs(b-a))
        actual=loadindex(y)
        diff=(b-a)*(a+b-2*actual)
        np.testing.assert_allclose(diff,better,atol=1e-8)
        assert (qmin<=a).all() and (a<=qmax).all() and (qmin<=b).all() and (b<=qmax).all()
        # The default forecast uses seed-specific numerical paths. Count all date-seed cases but
        # keep the date as the unit for inference in the primary study.
        for name,val in dict(dates=z[k+'dates'][group],choice=changed,left=left,right=right,
                             thresholds=count,delta=diff,feasible=qmin!=qmax).items():
            output[k+name]=val
        r=results[st]=dict(dates=len(y),top_changed=int(changed.sum()),trials=a.size,
          action_dates=int((count>0).any(0).sum()),all_seeds=int((count>0).all(0).sum()),
          read_only_dates=int((changed & (count.sum(0)==0)).sum()),
          better_dates=int((diff.mean(0)<-1e-8).sum()),worse_dates=int((diff.mean(0)>1e-8).sum()),
          possible=int((qmin!=qmax).sum()),action=int((a!=b).sum()),
          both=int(((a!=b)&changed).sum()),only_read=int(((a==b)&changed).sum()),
          only_action=int(((a!=b)&~changed).sum()),benefit=int((diff<-1e-8).sum()),
          loss=int((diff>1e-8).sum()),tie=int(((abs(diff)<1.e-8)&(a!=b)).sum()),
          grid_mse=float(g['mse'].mean()),grid_regret=float(g['regret'].mean()))
        print(st,r)
    writecheck('trace',results,output,'--write' in sys.argv)
if __name__=='__main__':trace()

