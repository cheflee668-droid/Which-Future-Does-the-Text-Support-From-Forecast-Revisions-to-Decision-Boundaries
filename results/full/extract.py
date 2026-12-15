"""Export authenticated frozen feature differences and sampled cost components.
Optional, from the original project root. Replaying the released bundle requires no archive.
"""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
from scripts import review_policy as src
from scripts.refined_fit import features,align,read,sha
here=Path(__file__).resolve().parent
def export(split,write):
    base='test' if split=='rewrite' else split
    rows=src.dataset(base)
    ids=[r['id'] for r in rows]
    arrays={}
    with np.load(here.parent/'policy'/(split+'.npz'),allow_pickle=False) as d:
        assert len(ids)==len(d['truth'])
        assert np.array_equal(d['truth'],[src.choices(r['context_text']).index(r['extra']['oracle_operative_record']) for r in rows])
        arrays['id']=np.array(ids)
        for reader in ['2B','9B']:
            if split=='rewrite':
                path=src.V/f'features-{reader}-rewrites.npz'
                meta=read(src.V/f'features-{reader}.json')
                assert meta['splits']['rewrites']['file']==sha(path)
                assert meta['checkpoint']==read(src.F/f'features-{reader}.json')['checkpoint']
                assert meta['splits']['rewrites']['manifest']==sha(src.V/'rewrites.jsonl')
                with np.load(path) as q:
                    assert q['ids'].tolist()==ids
                    x=q['x']
                    l=align(q['logits'])
                    offset=l[:,0]-l[:,1]
            else:
                x,offset=features(reader,split)
            np.testing.assert_allclose(offset,d[reader+'raw'],atol=1e-10)
            assert (x.astype('f')==x).all()
            arrays[reader]=x.astype('f')
            archive=Path('paper/acl2027/refit')/(split+'.npz')
            if reader=='9B' and archive.exists():
                with np.load(archive) as ref:
                    np.testing.assert_array_equal(ref['X'],x)
                    np.testing.assert_array_equal(ref['offset'],offset)
        if split!='rewrite':
            for source in ('bolt','sun'):
                paths=src.samples(split,source)[::2]
                x,scale=src.revisions(rows[::2],paths)
                np.testing.assert_array_equal(2*scale,d['prob'])
                if source=='bolt':
                    np.testing.assert_array_equal(x.reshape(d['cand'].shape),d['cand'])
                else:
                    arrays['sun']=src.cost(x.reshape(-1,24)).reshape(len(paths),3,25,10).mean(2)
    dest=here/(split+'.npz')
    if write:
        with dest.open('xb') as h:np.savez_compressed(h,**arrays)
    with np.load(dest,allow_pickle=False) as f:
        for k,val in arrays.items():np.testing.assert_array_equal(f[k],val)
    print(split,arrays['2B'].shape,arrays['9B'].shape,len(set(ids)),hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['train','evaluate'])
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    start=time.perf_counter()
    if args.phase=='evaluate':assert (here/'lock.json').is_file()
    for split in (['train','dev'] if args.phase=='train' else ['test','rewrite','dispatch']):
        export(split,args.write)
    print('Verified inputs in',round(time.perf_counter()-start,3),'s')

