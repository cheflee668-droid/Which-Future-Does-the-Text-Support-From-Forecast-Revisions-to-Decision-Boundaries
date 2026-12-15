"""Generate and check the two panels of the bulletin comparison."""
import argparse
from common import read, paper


def pvalue(v):
    return r'$<0.001$' if v < .001 else (f'{v:.4f}' if .03 <= v < .09 else f'{v:.3f}')


def render():
    d = read('language_results.json')
    a,b = [],[]
    def row(cells):
        return ' & '.join(map(str,cells))+r' \\'
    for k,title in [('all','All reports'),('covered','Both extracted'),('missing','At least one miss'),
                    ('conditional','Uncertainty cue'),('revised','Revised value'),('missing','Miss, fixed grid')]:
        item = d['strata'][k]
        methods = ['baseline','rule','extended','fill','current']
        if title == 'Miss, fixed grid':
            methods = ['baseline','grid_rule','grid_extended','grid_fill','raw_current']
            a.append(r'\midrule')
        cells=[title,item['n'],item['dates']]
        for m in methods:
            cells.extend(f'{v:.2f}' for v in item['means'][m])
        a.append(row(cells))
    for name,ref,k in [('Fill','Phrase','fill-rule'),('Fill','Extended','fill-extended'),
                       ('Both issues','First match','both-first'),('Both issues','Latest issue','both-rule'),
                       ('Redacted','Numerical','qualitative-baseline'),('Redacted','No report','qualitative-none')]:
        cells=[name,ref]
        for metric in ('mse','regret'):
            t=d['tests'][k+'-'+metric]
            lo,hi=t['lohi']
            cells.extend([f"$ {t['delta']:+.2f} $",f'$[{lo:+.2f},{hi:+.2f}]$',pvalue(t['holm'])])
        b.append(row(cells))
    return {'coverage':a,'issue_tests':b}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    for name,lines in render().items():
        path=paper/'tables'/(name+'.tex')
        if args.write:
            path.write_text('\n'.join(lines)+'\n', encoding='utf8', newline='\n')
        assert path.read_text('utf8').splitlines()==lines
    print("PASS coverage, matched grid and all twelve date-level comparisons")
