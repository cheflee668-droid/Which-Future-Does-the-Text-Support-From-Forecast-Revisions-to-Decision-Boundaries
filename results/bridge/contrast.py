"""Compare invariance of the top answer and the decision, and price a lost distinction."""
from collections import Counter
import argparse
import re

import numpy as np

from common import holm, read, load, test, writecheck
from language_score import BASIS, LEVELS, NAMES, read_scores
from score_visibility import loadindex, nearest


def run(write=False):
    data = load("language_results.npz")
    scores = read_scores("language")
    results, saved = {}, {}
    choices = np.array([[[scores[k+"/"+mode+"/"+p].argmax() for p in NAMES] for k in data["keys"]]
                        for mode in ("old_first", "new_first")])
    different = (choices[0] != choices[1]).any(1)
    saved.update(keys=data['keys'], choices=choices, different=different)
    for scale in ("", "raw_"):
        changes = data[scale+"old_first-q"] != data[scale+"new_first-q"]
        saved[scale+"changed_by_seed"] = changes
        results[scale+"reversal"] = dict(
            per_seed=changes.sum(1).tolist(), stable_answer=changes[:,~different].sum(1).tolist(),
            cases=[[int(((different==i) & (changes.any(0)==j)).sum()) for j in [False, True]]
                   for i in [False, True]])
    print("Reversing display order", results)
    # First date with an unchanged pair of answers and at least one changed plan.
    candidates = np.flatnonzero(~different & saved["changed_by_seed"].any(0))
    i = min(candidates, key=lambda i: (data["keys"][i][-10:], data["keys"][i][:3]))
    j = np.flatnonzero(saved["changed_by_seed"][:, i])[0]
    f = data["baseline-pred"][:, i]
    offsets = np.stack(np.meshgrid(LEVELS, LEVELS, indexing="ij"), -1).reshape(25, 2) / 1.8
    points = f[j] + offsets @ BASIS
    alpha = read("visibility_results.json")["fit"]["hidden"]
    center = np.array([f.mean(0)[:12].min(), f.mean(0)[12:].max()])*1.8+32
    case = dict(key=str(data["keys"][i]), seed=[17, 29, 43][j],
                answers=(center+LEVELS[choices[0, i]]).tolist())
    for mode in ("old_first", "new_first"):
        a,b = [scores[case["key"]+"/"+mode+"/"+period] for period in NAMES]
        index = (1-alpha)*loadindex(f[j])+alpha*np.outer(a,b).ravel() @ loadindex(points)
        assert nearest(index)==data[mode+"-q"][j,i]
        case[mode]=float(index)
    print('First unchanged-answer reversal',case)
    results["example"] = case

    z = load("../statistics.npz")
    pred = load("../full/predictions.npz")
    notices = read('notices.json')
    def tokens(x):
        return Counter(re.findall(r'\w+|[^\w\s]', x))
    tests = {}
    for panel,source in [('test','canonical'),('rewrite','rewrite')]:
        ids = pred[panel+'-id']
        assert len(set(ids)) == len(ids) == 640
        messages = [notices[source][i] for i in ids]
        assert all(a != b and tokens(a)==tokens(b) for a,b in zip(messages[::2],messages[1::2],strict=True))
        for anchor in ('bolt','sun'):
            key = panel+'-'+anchor
            ref = 'test-'+anchor
            L = 2*z[ref+'-L']-z[ref+'-base'][:,None,:]
            np.testing.assert_array_equal(L[::2],L[1::2])
            assert (z[ref+'-truth'][::2]!=z[ref+'-truth'][1::2]).all()
            np.testing.assert_array_equal(pred[key+'-full-truth'], z[ref+'-truth'])
            # Every common order has this average excess over the two authorizations.
            costs = (L[::2]-L[::2].min(-1,keepdims=True)).mean(1)
            lower = costs.min(1)
            eq = L[::2].mean(1).argmin(1)
            np.testing.assert_allclose(lower, costs[np.arange(320),eq],atol=1.e-8)
            np.testing.assert_allclose(lower.mean(),read('inventory_results.json')[key]['equal']['excess'])
            saved[ref+'-common_excess'] = lower
            for reader in ('2B','9B'):
                name = key+'-full-'+reader+'-frozen'
                errors = pred[name+'-excess'].reshape(-1,2).mean(1)
                saved[name+'-excess'] = errors
                delta = test(errors-lower)
                delta.update(common=float(lower.mean()),reader=float(errors.mean()),
                             reduction=float(1-errors.mean()/lower.mean()))
                tests[key+'-'+reader] = delta
    holm(list(tests.values()))
    results['paired_excess']=tests
    for k,v in tests.items():
        print(k,np.round([v['common'],v['reader'],100*v['reduction'],*v['lohi'],v['holm']],5))
    writecheck('contrast_results',results,saved,write)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    run(ap.parse_args().write)
