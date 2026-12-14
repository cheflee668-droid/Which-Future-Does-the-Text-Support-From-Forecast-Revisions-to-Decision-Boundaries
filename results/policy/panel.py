from orders import root,save,read,sha
from generator import _sample_base_process,describe,event_effect_multiplier,cases,questions
import json,numpy as np,itertools,re,hashlib
from collections import Counter
from pathlib import Path
kinds=('cancellation','timing','magnitude','probability')
names=(('willow','aspen'),('otter','falcon'),('brass','pewter'),('plum','apricot'),('meadow','harbor'),('sunset','eclipse'),('marble','granite'),('raven','heron'))
frames=(
    "We have permission to implement {yes}. No such permission was given for {no}.",
    "On the final register, {no} appears in the archive column and {yes} in the column for active plans.",
    "For this order, follow {yes}. The figures in {no} are for comparison only.",
    "The first draft called for {no}. The signed replacement requires {yes}.",
    "The warehouse received two letters. It must act on {yes} and file {no} without taking action.",
    "A proposal to use {no} fell through. The team adopted {yes} instead.",
    "The only plan cleared for this forecast was {yes}. The committee returned {no} for revision.",
    "The planner once favored {no}, but the current instruction is to proceed with {yes}."
)
def generate():
    rng=np.random.default_rng(904127)
    plan=list(itertools.product(range(4),range(8),range(8),range(2),range(2),range(2)))
    rng.shuffle(plan)
    hist=[]; texts=[]; ys=[]; truth=[]; desc=[];meta=[]
    for k,f,n,o,arm,position in plan:
        x,y,_=_sample_base_process(rng,168,24,'test')
        specs=cases(kinds[k],rng)
        a=names[n]
        docs=' '.join(describe(a[j],specs[j]) for j in [o,1-o])
        hist.append(x)
        desc.append([[r.start_h,r.end_h,r.signed_mag,r.probability] for r in [specs[o],specs[1-o]]])
        meta.append([k,f,n,o,arm,position])
        for i in [arm,1-arm]:
            decision=frames[f].format(yes=a[i],no=a[1-i])
            text=docs+' '+decision if position else decision+' '+docs
            texts.append(text)
            assert len(list(questions(text)))==2
            truth.append(int(i!=o))
            ys.append(np.maximum(2.,y*event_effect_multiplier(specs[i],24)))
        assert Counter(texts[-2].split())!=Counter() and Counter(re.findall(r'\w+',texts[-1]))==Counter(re.findall(r'\w+',texts[-2]))
    return dict(history=np.array(hist),text=texts,y=np.array(ys),truth=np.array(truth),records=np.array(desc),factors=np.array(meta))
def check_project(p):
    from scripts import review_policy as d
    existing=set();aliases=set();forms=set()
    for split in ['train','dev','test','dispatch']:
        for r in d.dataset(split):
            existing.add(np.array(r['history'],'<f8').tobytes())
            aliases.add(r['extra']['oracle_operative_record'])
            a,b=d.choices(r['context_text'])
            forms.add(re.sub(r'\b(?:'+a+'|'+b+r')\b','@',r['extra']['disposition']))
    keys={x.astype('<f8').tobytes() for x in p['history']}
    assert len(keys)==2048 and not existing&keys
    assert not aliases&set(sum(names,())) and not forms&{v.replace('{yes}','@').replace('{no}','@') for v in frames}
    from scripts.single_reader import questions as original
    for i,t in enumerate(p['text']):
        assert list(questions(t))==list(original(t))
        for r,s in zip(d.records(t),p['records'][i//2],strict=True):
            assert r.probability==s[3]
            if r.probability:np.testing.assert_allclose([r.start,r.end,r.magnitude],s[:3])
    print('PASS 2048 unique histories, 16 new aliases, 8 new rulings, 8192 original-format prompts and parsed fields')
if __name__=='__main__':
    for k,h in read('lock.json').items():assert sha(k)==h
    p=generate()
    check_project(p)
    save('texts.json',p.pop('text'))
    with (root/'histories.npy').open('xb') as fp:np.save(fp,p.pop('history'))
    with (root/'sealed.npz').open('xb') as fp:np.savez_compressed(fp,**p)
    save('manifest.json',{k:sha(k) for k in ['sealed.npz','histories.npy','texts.json','panel.py','generator.py','lock.json','models.json','old_heads.npz','predict.py']})

