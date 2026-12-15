"""Diagnostic trial. Compare covered and uncovered periods, two issue orders and redaction."""
import argparse
import re

import numpy as np

from common import read, load, receipt, test, holm, soft, writecheck
from issues import CUTOFF, SITES
from score_visibility import measure, temp
from language_infer import qualitative

NAMES = ('overnight', 'daytime')
METRICS = ('mse', 'regret')
LEVELS = np.arange(-10, 11, 5)
HOURS = np.arange(1, 25)
BASIS = np.array([np.interp(HOURS, [0, 12, 21], u) for u in ([0, 1, 0], [0, 0, 1])])
CUES = r'\b(?:chance|possible|possibly|likely|if|unless|except|otherwise|could|may)\b'


def extract(text):
    return [temp(text, key) for key in ('low', 'high')]


def extended(text):
    """Read the relevant period, including steady temperatures and intervals across zero."""
    periods = re.split(r'\.[A-Z ]+\.{3}', text)[1:]
    assert len(periods) == 2
    out = []
    for key, part in zip(('low', 'high'), periods, strict=True):
        phrase = re.search(r'\b(?:'+key+r's?|near steady temperatures?)\s+([^.]+)', part.lower())
        if not phrase:
            out.append(None)
            continue
        value = phrase[1].replace('zero', '0')
        if re.search(r'\d+s\b', value):
            out.append(temp(key+' '+value, key))
        else:
            vals = [(-1 if sign == 'below' else 1)*int(n)
                    for n, sign in re.findall(r'(\d+)(?: (below|above)(?: 0)?)?', value)]
            out.append(float(np.mean(vals)) if vals else None)
    return out


def matched_test(delta, dates):
    """One sign per date. Use the same sampled dates for the numerator and denominator."""
    unique, ids, n = np.unique(dates, return_inverse=True, return_counts=True)
    sums = np.bincount(ids, weights=delta)
    out = test(sums)
    j = np.random.default_rng(823617).integers(len(unique), size=(20000, len(unique)))
    boots = sums[j].sum(1)/n[j].sum(1)
    out.update(delta=float(delta.mean()), lohi=np.quantile(boots, [.025, .975]).tolist(),
               n_dates=len(unique), n_cases=len(delta))
    return out


def read_scores(file):
    data = load(file+'.npz')
    return dict(zip(data['keys'], soft(data['logits']), strict=True))


def run(write=False):
    receipt('language')
    receipt('visibility')
    issues = read('issues.json')
    archive = load('visibility_results.npz')
    fit = read('visibility_results.json')['fit']
    ar, ah = fit['rule'], fit['hidden']
    assert 0 < ah <= ar <= 1
    keys, observed, base, reports = [], [], [], []
    for st in SITES:
        dates = archive[st+'-dates']
        ledger = read('../temporal/observations.json' if st == 'dsm' else st+'_ledger.json')['cases']
        for i in np.flatnonzero(dates > CUTOFF):
            key = st+'/'+dates[i]
            pair, facts = issues[key], ledger[i]
            assert pair['current']['sent'] == facts['sent'] and dates[i] == facts['date']
            assert pair['current']['text'] == read(st+'_inputs.json')[i]['text']
            for field in ('sent', 'issue', 'zone_issue'):
                assert pair['earlier'][field] < pair['current'][field] < facts['origin'] < facts['first']
                assert pair['earlier'][field][:10] == pair['current'][field][:10]
            assert extract(qualitative(pair['current']['text'])) == [None, None]
            keys.append(key)
            reports.append(pair)
            observed.append(facts['target'])
            base.append(archive[st+'-baseline-pred'][:, i])
    assert len(keys) == len(issues) == 112
    n = len(keys)
    dates = np.array([k.split('/')[1] for k in keys])
    f, y = np.stack(base, 1), np.array(observed)
    center = np.stack([f.mean(0)[:, :12].min(1), f.mean(0)[:, 12:].max(1)], 1)
    current = [r['current']['text'] for r in reports]
    previous = [r['earlier']['text'] for r in reports]
    vals = np.array([extract(t) for t in current], float)
    old = np.array([extract(t) for t in previous], float)
    enhanced = np.array([extended(t) for t in current], float)
    found = np.isfinite(vals)
    covered = found.all(1)
    conditional = np.array([bool(re.search(CUES, t, re.I)) for t in current])
    first = {m: np.array([extract(a+' '+b) for a,b in zip(x,z,strict=True)], float)
             for m,x,z in [('old_first',previous,current),('new_first',current,previous)]}
    archive_scores = read_scores('visibility')
    new_scores = read_scores('language')
    def get(key):
        is_old = key in ('current','none')
        bank = archive_scores if is_old else new_scores
        prefix = 'hidden/' if is_old else ''
        return np.asarray([[bank[prefix+k+'/'+key+'/'+p] for p in NAMES] for k in keys])
    readers = {m:get(m) for m in ['current','none','old_first','new_first','qualitative']}
    assert len(new_scores) == 6*n
    def shifts(values):
        return np.nan_to_num((values-32)/1.8-center, nan=0.)
    def closest(values):
        return abs(shifts(values)[:,:,None]*1.8-LEVELS).argmin(-1)
    def score(pair, prob, scale):
        paths = f[:,:,None,:]+(pair @ BASIS)[None,:,:,:]
        return measure(f, y, paths, prob, scale)
    def rule(numbers, grid=False):
        delta = LEVELS[closest(numbers)]/1.8 if grid else shifts(numbers)
        return score(delta[:,None,:], np.ones((n,1)), 1. if grid else ar)
    def joint(weights):
        return (weights[:,0,:,None]*weights[:,1,None,:]).reshape(n,25)
    grid = np.broadcast_to(np.stack(np.meshgrid(LEVELS,LEVELS,indexing='ij'),-1).reshape(1,25,2)/1.8,(n,25,2))
    out = {'baseline':rule(np.full_like(vals, np.nan)), 'rule':rule(vals), 'extended':rule(enhanced),
           'grid_rule':rule(vals,True), 'grid_extended':rule(enhanced,True)}
    for name in first:
        out['first_'+name] = rule(first[name])
    for name,w in readers.items():
        out[name] = score(grid,joint(w),ah)
        out['raw_'+name] = score(grid,joint(w),1.)

    # One shared uniform calibration draw per path. Both adjustments hold below ah,
    # only the rule applies from ah to ar, and neither applies above ar.
    fixed = shifts(vals)[:,None,:]
    filled = fixed + grid*(~found)[:,None,:]
    components = np.concatenate([filled,fixed,np.zeros_like(fixed)],1)
    probs = np.column_stack([ah*joint(readers['current']),np.full(n,ar-ah),np.full(n,1-ar)])
    np.testing.assert_allclose(probs.sum(1),1.)
    out['fill'] = score(components,probs,1.)
    out['grid_fill'] = score(np.where(found[:,None,:],LEVELS[closest(vals)][:,None,:]/1.8,grid),
                             joint(readers['current']),1.)
    for metric in ('mse','regret','pred','q'):
        np.testing.assert_allclose(out['fill'][metric][:,covered],out['rule'][metric][:,covered],atol=1e-8)
        for name, ref in [('baseline','baseline'),('rule','rule_cal'),('current','hidden_cal'),
                          ('none','blind_cal'),('raw_current','hidden')]:
            saved = np.concatenate([archive[st+'-'+ref+'-'+metric][:,archive[st+'-dates']>CUTOFF]
                                    for st in SITES],axis=1)
            np.testing.assert_allclose(out[name][metric], saved,atol=1e-7)
    near, before = closest(vals), closest(old)
    conflict = found & np.isfinite(old) & (near!=before)
    valid = found & np.isfinite(old) & (vals != old)
    results = dict(n=n, periods=int(found.size), missed=int((~found).sum()),
                   steady=sum('near steady temperature' in x.lower() for x in current),
                   extended_missing=int(np.isnan(enhanced).sum()), changed_values=int(valid.sum()),
                   distinct_choices=int(conflict.sum()), conflict_cases=int(conflict.any(1).sum()),
                   conflict_dates=len(set(dates[conflict.any(1)])), recognition={})
    for name in ['current','old_first','new_first']:
        picked = readers[name].argmax(-1)
        results['recognition'][name] = dict(latest=int((picked==near)[conflict].sum()),
                                             prior=int((picked==before)[conflict].sum()))
    print('Coverage and issue recognition',results)
    preds=dict(keys=np.array(keys),current_temp=vals,earlier_temp=old,extended_temp=enhanced,
               conflict=conflict,conditional=conditional,covered=covered)
    for name,u in out.items():
        for m in ('mse','regret','pred','q'):
            preds[name+'-'+m]=u[m]
    loss = {k: np.stack([v[m].mean(0) for m in METRICS],1) for k,v in out.items()}
    loss['both'] = (loss['old_first']+loss['new_first'])/2
    loss['first'] = (loss['first_old_first']+loss['first_new_first'])/2
    masks = dict(all=np.ones(n,bool), covered=covered, missing=~covered, conditional=conditional,
                 conflicting=conflict.any(1), revised=valid.any(1))
    results['strata']={}
    for name,mask in masks.items():
        means={k:v[mask].mean(0).tolist() for k,v in loss.items()}
        results['strata'][name]=dict(n=int(mask.sum()),dates=len(set(dates[mask])),means=means)
        print(name,mask.sum(),len(set(dates[mask])),
              {k:np.round(means[k],3).tolist() for k in ['baseline','rule','extended','fill','current',
                                                       'both','first','qualitative','none']})
    # Same texts, different display order. Count each bulletin once.
    results['display'] = dict(choice=int(np.any(readers['old_first'].argmax(-1)!=readers['new_first'].argmax(-1),1).sum()),
                              plan=int((out['old_first']['q']!=out['new_first']['q']).any(0).sum()))
    contrasts = {}
    for subset,a,refs in [('missing','fill',('rule','extended')), ('all','both',('first','rule')),
                          ('all','qualitative',('baseline','none'))]:
        mask=masks[subset]
        for b in refs:
            for j,m in enumerate(METRICS):
                diff=(loss[a]-loss[b])[mask,j]
                contrasts[a+'-'+b+'-'+m]=matched_test(diff,dates[mask])
    holm(list(contrasts.values()))
    for k,v in contrasts.items():
        print(k,np.round([v['delta'],*v['lohi'],v['p'],v['holm']],5))
    results['tests']=contrasts
    writecheck('language_results',results,preds,write)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    run(ap.parse_args().write)
