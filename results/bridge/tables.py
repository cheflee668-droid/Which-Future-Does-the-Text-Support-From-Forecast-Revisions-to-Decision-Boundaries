"""All new comparison tables are generated from per-case scores and frozen probes."""
from common import *
import sys
def save(file,s):
    t=paper/'tables'/(file+'.tex')
    if '--write' in sys.argv:t.write_text(s.strip()+'\n',encoding='utf8',newline='\n')
    assert t.read_text(encoding='utf8').strip()==s.strip(),file
def row(data):return ' & '.join(map(str,data))+r' \\'
def num(x,d=3):return f'{x:.{d}f}'
def p(x):return r'$<0.001$' if x<.001 else num(x,4 if .01<x<.1 else 3)
def pm(x,d=2):return '$'+num(x[0],d)+r'\,{\scriptscriptstyle\pm}\,'+num(x[1],d)+'$'
def ci(x):return '$['+num(x[0])+','+num(x[1])+']$'
def table(name,shape,body,cap,label,pad=1.5):
    save(name,r"""\begin{table*}[!t]
\centering\footnotesize
\setlength{\tabcolsep}{"""+str(pad)+r"""pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}"""+shape+r"""@{}}
\toprule
""" +'\n'.join(body)+r"""
\bottomrule
\end{tabular*}
\caption{"""+cap+r"""}
\label{tab:"""+label+r"""}
\end{table*}""")
def inventory():
    inv=read('inventory_results.json')
    a=[r'& & & & & \multicolumn{2}{c}{SWiFT} & \multicolumn{2}{c}{Classification} & \multicolumn{2}{c}{With switches} \\',r'\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',row(['Paths','Notices','Equal','Gold','LoRA','2B','9B','2B','9B','2B','9B']),r'\midrule']
    b=[row(['Paths','Panel','Contrast',r'$\Delta$ regret',r'95\% interval',r'Lower','Higher','Tied',r'Holm $p$']),r'\midrule']
    for src,name in [('bolt','Bolt'),('sun','Sundial')]:
        if src=='sun':a.append(r'\midrule')
        for panel,lab in [('test','Original'),('rewrite','Rewritten'),('dispatch','Dispatch')]:
            k=panel+'-'+src;d=inv[k]
            keys=['equal','gold','LoRA']+[r+'-'+z for z in ['frozen','ce','switch'] for r in ['2B','9B']]
            a.append(row([name,lab,*[num(d[j]['regret'],2) for j in keys]]))
            for c,tag in [('gold-vs-equal','Gold vs. Equal'),('9B-frozen-vs-equal','9B vs. Equal'),('2B-frozen-vs-LoRA','2B vs. LoRA'),('9B-frozen-vs-LoRA','9B vs. LoRA')]:
                v=d[c]
                if 'holm' not in v:continue
                b.append(row([name,lab,tag,num(v['delta']),ci(v['lohi']),v['down'],v['up'],v['ties'],p(v['holm'])]))
    table('inventory_main','llrrrrrrrrr',a,r'\textbf{How much is the ruling worth?} Mean realized regret with stated event probabilities. Equal mixes the two plans uniformly. Gold knows the ruling. LoRA averages three supervised hard selectors. SWiFT and both probes use \readerid{Qwen3.5-2B} or \readerid{Qwen3.5-9B}. Each row uses identical candidate paths across methods.','matched')
    table('details_main','lllrrrrrr',b,r'Paired regret comparisons with stated probabilities. Differences subtract the second policy from the first. Lower, Higher and Tied count pairs after averaging over notices and LoRA seeds. Sizes denote frozen Qwen3.5 readers.','details')
    a=[row(['Rendering','Extraction','Valid','Exact','Name','Both','Equal','Regret']),r'\midrule']
    for name,label in [('canonical','Original'),('words','Number words'),('rewrite','Rewritten ruling')]:
        for pre,kind in [('','Two plans'),('single-','One plan')]:
            if pre+name not in inv['unparsed']:continue
            v=inv['unparsed'][pre+name]
            a.append(row([label,kind,v['valid'],v['fields'],v['auth'],v['both'],num(v['equal']) if 'equal' in v else r'\textit{n/a}',num(v['weighted'])]))
    table('raw_main','llrrrrrr',a,r'\textbf{Reading without a record parser.} \readerid{Qwen3.5-2B} with Bolt. Of 640 notices we count valid outputs, exact recovery of every requested record and correct plan names. Both counts solved pairs out of 320. Equal mixes both generated candidates and requires two records. Regret includes every failure.','raw')
def wit():
    d=read('wit_results.json')
    a=[]
    for k,lab in [('median',r'DoubleCast, median'),('rank',r'Rank paths (7B)'),('edit',r'Direct revision (7B)'),('reader',r'SWiFT (\readerid{Qwen2.5-7B})')]:
        x=np.array(d[k])
        a.append(row([lab]+['$'+num(v)+r'$\kern.5pt{\scriptsize$\pm'+num(sd)+'$}' for v,sd in zip(x.mean(0),x.std(0,ddof=1))]))
    save('additional_wit','\n'.join(a))
    b=[row(['Earlier reader','Energy','Economy','Politics','Energy','Economy','Politics']),r'\midrule']
    for k,lab in [('edit','Direct revision'),('rank','Trajectory ranking')]:
        v=d[k+'-tests'];b.append(row([lab,*[num(x['delta']) for x in v],*[p(x['holm']) for x in v]]))
    table('early_main','lrrrrrr',b,r'SWiFT minus each local comparator using \readerid{Qwen2.5-7B}-Instruct. The first three columns give paired MSE differences. The remaining three give overlap-group sign-flip \(p\)-values adjusted over domains for each comparison.','early')
def wx():
    v=read('visibility_results.json');first=read('weather_results.json');sites=['dsm','alo','mcw']
    names=['Des Moines','Waterloo','Mason City']
    a=[row(['']+[r'\multicolumn{2}{c}{'+label+' ('+str(v[k]['n'])+')}' for label,k in zip(names,sites)]),r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',row(['Input']+['MSE','Regret']*3),r'\midrule']
    for mode,lab in [('baseline','Numerical only'),('current_cal','Forecast named'),('hidden_cal','Forecast unnamed'),('old_cal','Earlier bulletin'),('blind_cal','No bulletin'),('rule_cal','Phrase rule')]:
        a.append(row([lab]+[pm(v[k][mode][m]) for k in sites for m in ('mse','regret')]))
    table('weather_main','lrrrrrr',a,r'\textbf{From the same bulletins to forecasts and decisions.} Means \(\pm\) SD over three numerical seeds. Counts give later dates per station. The SWiFT prompts differ only in whether we identify the baseline. Earlier and No bulletin use the unnamed prompt. The phrase rule reads explicit temperature ranges. Regret uses the daily planning proxy.','weatherbridge',1.0)
    b=[row(['Site','Comparison',r'$\Delta$ MSE',r'95\% interval',r'$p$',r'$\Delta$ regret',r'95\% interval',r'$p$']),r'\midrule']
    c=[row(['Site','Condition','Raw MSE','Fitted MSE','Raw regret','Fitted regret','Center','Changes']),r'\midrule']
    for site,label in zip(sites,names):
        if site!='dsm':b.append(r'\midrule');c.append(r'\midrule')
        d=v[site]
        for ref,tag in [('current_cal','Named'),('baseline','Numerical'),('old_cal','Earlier'),('rule_cal','Phrase rule')]:
            r=[label,tag]
            for metric in ('mse','regret'):
                x=d[ref+'-'+metric];r.extend([num(x['delta']),ci(x['lohi']),p(x['holm'])])
            b.append(row(r))
        for kind,tag in [('current','Named'),('hidden','Unnamed'),('old','Earlier'),('blind','No bulletin'),('rule','Phrase rule')]:
            c.append(row([label,tag]+[num(d[kind+mode][m][0]) for m in ('mse','regret') for mode in ('','_cal')]+[str(d['center-'+kind])+'/'+str(2*d['n']) if kind!='rule' else r'\textit{n/a}',num(np.mean(d[kind+'_cal']['changes']),1)]))
    table('weather_inference','llrrrrrr',b,r'\textbf{Weather comparisons.} Unnamed minus each comparison on common dates. Intervals resample dates, keeping all three seeds together. Holm adjustment covers all eight tests per station. Only the Mason City site was reserved for this visibility test.','weatherinf')
    table('weather_controls','llrrrrrr',c,r'\textbf{Does the wording matter before calibration?} Raw uses the entire revision. Fitted uses the Des Moines coefficient. Center counts questions on which the baseline option scores highest, including one low and one high per date. Changes counts decisions that differ from the numerical baseline after calibration, averaged over seeds.','weathercont')
if __name__=='__main__':
    inventory();wit()
    if '--first' not in sys.argv:wx()
    print('PASS bridge tables')

