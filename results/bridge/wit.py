"""Numerical comparison for the earlier reader, plus an aggregation control."""
from common import *
import argparse


def benchmark_data(folder, draws, output=None):
    from decisionjev.wit import benchmark, text_key

    dataset, _ = benchmark(folder, paper.parent)
    cases = [
        item
        for domain in ("energy", "economy", "politics")
        for item in dataset["cases"][domain]["factual"]
    ]
    requests = [dataset["requests"][c["scenario"]] for c in cases]
    np.testing.assert_array_equal([text_key(r) for r in requests], draws["keys"])
    if output is not None:
        # Recreate the model input only. Never include observed futures here.
        history = np.array([r["history"] for r in requests])
        assert history.shape == (114, 24)
        with output.open("xb") as stream:
            np.savez_compressed(stream, keys=draws["keys"], history=history, paths=draws["paths"])
    return np.array([c["observed_future"] for c in cases], dtype=float)


def run(args):
    receipt('edit');receipt('rank')
    f=load('draws.npz');z=load('../statistics.npz')
    d=load('../temporal/numeric.npz');x=f['paths']
    y=benchmark_data(args.wit, f, args.options) if args.wit else None
    if y is None:
        print('Using archived window errors. Supply --wit PATH to score the forecasts against targets.')
        archived=load('wit_results.npz')
    base=x.mean(2);edit=load('edit.npz')['data']
    bad=~np.isfinite(edit).all(2)
    edit[bad]=base[bad]
    rank=soft(load('rank.npz')['data']).argmax(-1)
    ranked=np.take_along_axis(x.reshape(3,114,5,5,20).mean(3),rank[:,:,None,None],axis=2).squeeze(2)
    np.testing.assert_array_equal(f['keys'],d['factual_keys'])
    dc=f['doublecast']
    errors={};obj={'bad':bad.reshape(3,3,38).sum(2).tolist()}
    for key,p in [('mean',dc.mean(2)),('median',np.median(dc,axis=2)),('base',base),('rank',ranked),('edit',edit),('reader',None)]:
        if p is None:e=d['wit_reader']
        elif y is None:e=archived[key]
        else:
            t=p-y;e=np.stack([(t*t).mean(-1),abs(t).mean(-1)],axis=-1)
        errors[key]=e
        stat=e.reshape(3,3,38,2).mean(2).reshape(3,6)
        obj[key]=stat.tolist()
        if key in ('base','mean'):np.testing.assert_allclose(stat,z['runs-'+('sundial' if key=='base' else 'doublecast')],atol=1e-8)
        print(key,stat.mean(0).round(4),stat.std(0,ddof=1).round(4))
    # Use sign flips of overlap-group totals, with equal weight per window.
    for ctrl in ('edit','rank'):
        group=[]
        for i,domain in enumerate(['energy','economy','politics']):
            ix=d['domains']==domain
            loss=(errors['reader']-errors[ctrl])[:,ix,0].mean(0)
            grp=d[domain+'-groups'];ids=np.unique(grp)
            v=np.array([loss[grp==k].sum() for k in ids])
            comp=test(v)
            sel=np.random.default_rng(823617).integers(len(ids),size=(20000,len(ids)))
            sims=v[sel].sum(1)/np.array([(grp==k).sum() for k in ids])[sel].sum(1)
            comp.update(delta=float(loss.mean()),lohi=np.quantile(sims,[.025,.975]).tolist())
            group.append(comp)
        holm(group);obj[ctrl+'-tests']=group
        print(ctrl,'corrected',[(round(t['delta'],3),round(t['holm'],4)) for t in group])
    print('fallback',obj['bad'])
    writecheck('wit_results',obj,dict(**errors,chosen=rank,invalid=bad), args.write)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wit", type=Path, help="Pinned WhatIfTSF checkout for target-level scoring")
    parser.add_argument("--options", type=Path, help="New input NPZ for the rank/edit model runs")
    parser.add_argument("--write", action="store_true", help="Regenerate control scores from targets")
    args = parser.parse_args()
    if (args.options or args.write) and not args.wit:
        parser.error("--options and --write require --wit")
    run(args)
