"""Build a portable arena report from paired game logs with an interactive replay."""
import argparse, collections, html, json, math
from pathlib import Path
import numpy as np
from board import Board,uci

def delta(p):
    if p<=0:return '−∞'
    if p>=1:return '+∞'
    return f'{400*math.log10(p/(1-p)):+.0f}'

def summary(directories):
    rows=[];games=[];settings=[]
    for directory in directories:
        cfg=json.loads((directory/'config.json').read_text())
        settings.append((cfg['base'],cfg['inc'],cfg['limit']))
        for left,right in cfg['matches']:
            paired=collections.defaultdict(list)
            for file in sorted(directory.glob('game-*.json')):
                r=json.loads(file.read_text())
                if {r['red'],r['black']}!={left,right}:continue
                pts={'1-0':1.,'0-1':0.,'1/2-1/2':.5}[r['result']]
                paired[r['fen']].append((r,pts if r['red']==left else 1-pts))
            scores=[];points=[];reasons=collections.Counter()
            for fen,pair in paired.items():
                if len(pair)!=2 or pair[0][0]['red']==pair[1][0]['red']:continue
                scores.append((pair[0][1]+pair[1][1])/2)
                for r,v in pair:
                    points.append(v);games.append(r);reasons[r['reason']]+=1
            if not scores:continue
            n=len(scores);p=float(np.mean(scores))
            margin=math.sqrt(math.log(40)/(2*n))
            rows.append(dict(left=left,right=right,pairs=n,p=p,elo=delta(p),
                             lower=delta(p-margin),upper=delta(p+margin),reason=dict(reasons),
                             w=points.count(1),d=points.count(.5),l=points.count(0)))
    if len(set(settings))!=1:raise ValueError('Select runs with matching clocks and ply cap')
    return rows,games,settings[0]

def make(dirs,path):
    rows,games,(base,inc,cap)=summary(dirs)
    if not rows:raise ValueError('No completed pairs')
    template=Path(__file__).with_name('ladder_report_template.html').read_text(encoding='utf8')
    data=dict(rows=rows,games=games,base=base,inc=inc,cap=cap)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(template.replace('/*RECORDS*/',json.dumps(data,ensure_ascii=True).replace('<','\\u003c')),encoding='utf8')
    path.with_suffix('.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    for r in rows:
        print(r['left'],r['right'],r['w'],r['d'],r['l'],r['elo'],r['reason'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dirs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=Path('ladder_results/index.html'));a=p.parse_args()
    make(a.dirs,a.out)
