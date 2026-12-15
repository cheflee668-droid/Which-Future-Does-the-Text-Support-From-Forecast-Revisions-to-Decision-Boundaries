"""Additional behavioral checks. Phrase agreement is a proxy, not a human label."""
from common import *
from weather import temp
import sys
def main():
    outputs={};data={};scores={}
    for tag,pre in [('periods','shown/'),('visibility','')]:
        b=load(tag+'.npz')
        scores.update({pre+k:v for k,v in zip(b['keys'],soft(b['logits']),strict=True)})
    ref=read('visibility_results.json');weather=load('visibility_results.npz')
    for st in ['dsm','alo','mcw']:
        d=read(st+'_inputs.json');idx=np.where(weather[st+'-dates']>'2025-11-28')[0]
        x=weather[st+'-baseline-pred'][:,idx].mean(0)
        initial=np.column_stack([x[:,:12].min(1),x[:,12:].max(1)])*1.8+32
        values=np.array([[temp(d[i]['text'],key) for key in ['low','high']] for i in idx],float)
        choices=initial[:,:,None]+np.arange(-10,11,5)
        nearest=abs(choices-values[:,:,None]).argmin(-1)
        available=np.isfinite(values)
        challenging=(nearest!=2)&available
        k=st+'-'
        r=outputs[st]=dict(dates=len(idx),available=int(available.sum()),disagree=int(challenging.sum()))
        for pre in ['shown','hidden']:
            pred=np.array([[scores[pre+'/'+st+'/'+d[i]['id']+'/current/'+target] for target in ('overnight','daytime')] for i in idx])
            picks=pred.argmax(-1)
            assert (picks==2).sum()==ref[st]['center-'+('current' if pre=='shown' else 'hidden')]
            r[pre]=dict(center=int((picks==2).sum()),match=int(((picks==nearest)&available).sum()),onconflict=int(((picks==nearest)&challenging).sum()))
            data[k+pre]=picks
        data[k+'nearest']=np.where(available,nearest,-1)
        delta=((data[k+'hidden']==2)*1.-(data[k+'shown']==2)).mean(1)
        r['center-test']=test(delta)
        print(st,r)
    holm([o['center-test'] for o in outputs.values()])
    writecheck('diagnostics',outputs,data,'--write' in sys.argv)
    def bar(condition,X,Y,n,den,col):
        v=n/den
        return f'\\fill[{col},rounded corners=.6pt] ({X},{Y}) rectangle ({X+v*44:.2f},{Y+5});\\node[anchor=west] at ({X+v*44+1:.2f},{Y+2.2}) {{{n}/{den}}};'
    rows=[]
    for i,(st,name) in enumerate(zip(outputs,['Des Moines','Waterloo','Mason City'])):
        d=outputs[st];y=22*i+30
        rows.append(r'\node[anchor=east] at (48,'+str(y+7)+') {'+name+'};')
        for j,(v,col) in enumerate([('shown','ink'),('hidden','sea')]):
            rows+=[bar(v,53,y+j*8,d[v]['center'],d['dates']*2,col),bar(v,137,y+j*8,d[v]['onconflict'],d['disagree'],col)]
    src=r"""\begin{figure}[t]
\centering
\begin{tikzpicture}[x=1pt,y=-1pt,font=\footnotesize\fontfamily{qhv}\selectfont,inner sep=1pt]
\fill[ink] (42,0) rectangle (50,5);
\node[anchor=west] at (53,2.5) {Forecast named};
\fill[sea] (121,0) rectangle (129,5);
\node[anchor=west] at (132,2.5) {Unnamed};
\node[font=\footnotesize\bfseries] at (87,17) {Picks forecast};
\node[font=\footnotesize\bfseries] at (168,17) {Follows phrase};
\draw[black!30] (0,24)--(213,24);
"""+'\n'.join(rows)+r"""
\end{tikzpicture}
\caption{\textbf{Which number does the reader select?} Left counts the highest-scoring option on all low and high questions. Right counts agreement with explicit temperature phrases when the phrase rule and the numerical forecast favor different options.}
\label{fig:choice}
\end{figure}"""
    path=paper/'figures/choices.tex'
    if '--write' in sys.argv:path.write_text(src+'\n',encoding='utf8',newline='\n')
    assert path.read_text('utf8').strip()==src.strip()
if __name__=='__main__':main()

