"""Paired UCI tournament against external Fairy-Stockfish and other lab builds."""
import argparse, collections, hashlib, html, itertools, json, math, os, platform
from concurrent.futures import ThreadPoolExecutor
import queue, random, subprocess, sys, threading, time, urllib.request
import re
from pathlib import Path
from board import Board,uci
from dataset import load
from ladder_uci import convert
from teacher import ROOT,ENGINE,digest

HASH={'Linux':'41b8b4d539adfd9924929ee4a948d1a37dd1e9beaa535a811cb5e7fee9e4cb99','Windows':'2fe12ff0fcad0295482cab7660e1fcc24259cebc4ef164839fb16c9f9cabfc99'}

def fairy_binary(custom):
    if custom: return Path(custom).resolve(strict=True)
    system=platform.system()
    if system not in HASH or platform.machine().lower() not in ('x86_64','amd64'): raise ValueError('Supply --fairy PATH to a largeboard build for your CPU.')
    name='fairy-stockfish-largeboard_x86-64'+('.exe' if system=='Windows' else '')
    path=ROOT/'tools'/'fairy14'/name
    if path.is_file() and digest(path)==HASH[system]: return path
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.download')
    urllib.request.urlretrieve('https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/fairy_sf_14/'+name,tmp)
    if digest(tmp)!=HASH[system]: raise ValueError('Invalid Fairy binary digest')
    tmp.chmod(0o755);tmp.replace(path);return path

class Engine:
    def __init__(self,cmd,skill=None):
        self.proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,text=True,bufsize=1)
        self.lines=queue.Queue()
        def read():
            for s in self.proc.stdout: self.lines.put(s.strip())
            self.lines.put(None)
        threading.Thread(target=read,daemon=True).start()
        try:
            self.send('uci'); options=self.wait('uciok',25)
            if not any('name UCI_Variant ' in s and 'var xiangqi' in s for s in options): raise ValueError('No xiangqi UCI variant')
            self.send('setoption name UCI_Variant value xiangqi')
            if skill is not None:
                for key,val in [('Threads',1),('Hash',16),('Use NNUE','false'),('Skill Level',skill)]:
                    if not any('option name '+key+' type ' in s for s in options): raise ValueError('Unsupported option '+key)
                    self.send(f'setoption name {key} value {val}')
            self.ready()
        except BaseException: self.close();raise
    def send(self,s):
        self.proc.stdin.write(s+'\n');self.proc.stdin.flush()
    def wait(self,prefix,seconds):
        until=time.monotonic()+seconds;lines=collections.deque(maxlen=512)
        while True:
            try: line=self.lines.get(timeout=max(.00001,until-time.monotonic()))
            except queue.Empty: raise TimeoutError(prefix)
            if line is None: raise RuntimeError('Engine exited: '+str(list(lines)[-3:]))
            lines.append(line)
            if line.split(' ',1)[0]==prefix: return list(lines)
            if time.monotonic()>until: raise TimeoutError(prefix)
    def ready(self):
        self.send('isready');self.wait('readyok',30)
    def close(self):
        if self.proc.poll() is None:
            try: self.send('quit'); self.proc.wait(2)
            except (OSError,subprocess.TimeoutExpired): self.proc.kill();self.proc.wait()

def game(commands,fen,red,black,initial,inc,limit):
    engines={}; b=Board(fen); moves=[]; traces=[]; clocks={1:initial,-1:initial}
    try:
        for side,name in [(1,red),(-1,black)]:
            cmd,skill=commands[name];e=Engine(cmd,skill);engines[side]=e
            e.send('ucinewgame');e.ready()
        while True:
            legal={uci(m):m for m in b.legal()}
            if not legal: reason='no_legal_moves';winner=-b.side;break
            if b.draw() or len(moves)>=limit: reason='repetition' if b.count[b.key]>=3 else 'move_limit';winner=0;break
            side=b.side;e=engines[side]
            pos='position fen '+fen
            if moves: pos+=' moves '+' '.join(convert(m,1) for m in moves)
            e.send(pos);e.ready()
            start=time.perf_counter()
            e.send(f'go wtime {int(clocks[1]*1000)} btime {int(clocks[-1]*1000)} winc {int(inc*1000)} binc {int(inc*1000)}')
            try: lines=e.wait('bestmove',clocks[side]);reply=lines[-1].split()[1]
            except TimeoutError:
                traces.append(dict(side=side,elapsed=time.perf_counter()-start,timeout=True,clock_before=clocks[side]))
                clocks[side]=0;reason='time';winner=-side;break
            elapsed=time.perf_counter()-start;before=clocks[side];clocks[side]-=elapsed
            info={}
            for line in lines:
                for key in ('depth','nodes','time'):
                    m=re.search(r'\b'+key+r' (\d+)',line)
                    if m:info[key]=int(m[1])
            traces.append(dict(side=side,elapsed=elapsed,clock_before=before,clock_after=clocks[side],**info))
            if clocks[side]<0: reason='time';winner=-side;break
            move=convert(reply,-1)
            if move not in legal: raise RuntimeError(f'Illegal move {reply}: {b.fen()} (game discarded; check coordinate convention)')
            clocks[side]+=inc;b.push(legal[move]);moves.append(move)
    finally:
        for e in engines.values(): e.close()
    return dict(red=red,black=black,result={1:'1-0',0:'1/2-1/2',-1:'0-1'}[winner],reason=reason,fen=fen,moves=moves,clocks=clocks,traces=traces)

def elo(p):
    if p<=0:return '−∞'
    if p>=1:return '+∞'
    return f'{400*math.log10(p/(1-p)):+.0f}'

def report(out,rows,matches):
    body=['<meta charset=utf-8><title>XiangqiLab · Elo</title><h1>Paired opening matches</h1><p>Score and relative Elo use completed pairs only. Conservative 95% score bounds use independent opening pairs (Hoeffding).</p><table cellpadding=8><tr><th>Players</th><th>Pairs</th><th>W/D/L</th><th>Score</th><th>ΔElo</th><th>95% bounds</th></tr>']
    for left,right in matches:
        pts=[]; wdl=[0,0,0]
        groups=collections.defaultdict(list)
        for r in rows:
            if {r['red'],r['black']}=={left,right}: groups[r['fen']].append(r)
        for pair in groups.values():
            if len(pair)!=2: continue
            for r in pair:
                v={'1-0':1,'0-1':0,'1/2-1/2':.5}[r['result']]
                v=v if r['red']==left else 1-v
                wdl[{1:0,.5:1,0:2}[v]]+=1;pts.append(v)
        if pts:
            n=len(pts)//2; p=sum(pts)/len(pts);margin=math.sqrt(math.log(40)/(2*n))
            vals=[left+' vs '+right,n,'/'.join(map(str,wdl)),f'{100*p:.1f}%',elo(p),elo(p-margin)+' … '+elo(p+margin)]
            body.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in vals)+'</tr>')
    body.append('</table>');tmp=out/'report.tmp';tmp.write_text(''.join(body),encoding='utf8')
    # Windows indexers/previews may briefly hold the HTML open. Saved games must
    # survive this reporting-only failure; retry the atomic replacement.
    for attempt in range(40):
        try:
            tmp.replace(out/'report.html');break
        except PermissionError:
            if attempt==39:
                print('Report HTML busy; completed game JSON files are saved.',flush=True)
                break
            time.sleep(.05)

def main():
    p=argparse.ArgumentParser();p.add_argument('--bots',nargs='+',default=['B','E'])
    p.add_argument('--skills',type=int,nargs='*',default=[-15,-5,5])
    p.add_argument('--fairy');p.add_argument('--pairs',type=int,default=50);p.add_argument('--seed',type=int,default=541)
    p.add_argument('--base',type=float,default=10);p.add_argument('--inc',type=float,default=.1)
    p.add_argument('--jobs',type=int,default=1,help='Concurrent paired matches; Linux pins each pair to one core')
    p.add_argument('--limit',type=int,default=160);p.add_argument('--weights',type=Path,default=ROOT/'runs/main')
    p.add_argument('--out',type=Path,default=ROOT/'runs/elo-ladder')
    p.add_argument('--openings',type=Path,help='Independent opening manifest, JSON with openings list')
    p.add_argument('--matchups',nargs='+',help='Explicit LEFT:RIGHT matchups')
    p.add_argument('--student',type=Path,default=ROOT/'research/eval32/selected/student32.bin')
    a=p.parse_args()
    if not (1<=a.pairs and a.base>0 and a.inc>=0 and 1<=a.limit<=240 and all(-20<=s<=20 for s in a.skills)):p.error('Invalid tournament limits')
    cmd={}; ids={}
    for name in a.bots:
        if name not in ('B','E','N','N-scale','N+32','NE','NL','NLE','F','FE','FT','FTE','C1','C2','C1L','C2L','C1LE','C2LE','C1LF','C2LF','C1LFE','C2LFE'):p.error('Unknown bot '+name)
        variant=name[:2] if name.startswith('C') else 'B'
        args=[sys.executable,str(ENGINE/'ladder_uci.py'),'--variant',variant,'--weights',str(a.weights.resolve())]
        if name.endswith('E'):args.append('--eval');ids['eval']=digest(ENGINE/'ladder_weights.json')
        if name.startswith('N'):args.append('--native')
        if name in ('N-scale','N+32'):
            args.extend(['--static-eval',name,'--student',str(a.student.resolve())])
            ids['native32']=digest(ENGINE/'native'/('windows-x64-tree32.dll' if os.name=='nt' else 'linux-x64-tree32.so'))
        if name=='N+32':ids['student32']=digest(a.student)
        if name in ('NL','NLE'):args.append('--table');ids['table']=digest(ENGINE/'ladder_table.npy')
        if 'F' in name:args.append('--fast')
        if 'T' in name:args.append('--tt')
        if 'L' in name:args.append('--lazy')
        if variant!='B': ids[variant]=digest(a.weights/(variant+'.npy'))
        cmd[name]=(args,None)
    if a.skills:
        engine=fairy_binary(a.fairy);ids['Fairy']=digest(engine)
        for skill in a.skills: cmd['Fairy'+str(skill)]=([str(engine)],skill)
    matches=[(x,y) for x,y in itertools.combinations(cmd,2) if x in a.bots]
    if a.matchups:
        matches=[]
        for item in a.matchups:
            parts=item.split(':')
            if len(parts)!=2 or parts[0]==parts[1] or any(v not in cmd for v in parts):p.error('Invalid matchup '+item)
            pair=tuple(parts)
            if set(pair) in [set(m) for m in matches]:p.error('Duplicate matchup '+item)
            matches.append(pair)
    if not matches:p.error('Need at least one matchup')
    # One held-out opening per distinct game; the same openings for every matchup.
    games=collections.defaultdict(list)
    for r in load(ROOT/'data/positions.jsonl.gz'):
        if r['split']=='test' and r['phase']=='opening': games[r['game']].append(r['fen'])
    rng=random.Random(a.seed); ids_game=sorted(games);rng.shuffle(ids_game)
    if not a.openings and a.pairs>len(ids_game):p.error(f'Corpus contains {len(ids_game)} independent test games')
    openings=[rng.choice(games[g]) for g in ids_game[:min(a.pairs,len(ids_game))]]
    if a.openings:
        manifest=json.loads(a.openings.read_text(encoding='utf8'))
        entries=manifest['openings']
        if a.pairs>len(entries):p.error('Not enough manifest openings')
        entries=entries[:a.pairs]
        if len({r['group'] for r in entries})!=len(entries):p.error('Opening groups must be distinct')
        openings=[r['fen'] for r in entries]
        if len(set(openings))!=len(openings) or any(len(Board(f).legal())<2 for f in openings):p.error('Duplicate or terminal openings')
        ids['opening_manifest']=digest(a.openings)
    ids['native_baseline']=digest(ENGINE/'native'/('windows-x64-tree.dll' if os.name=='nt' else 'linux-x64-tree.so'))
    cfg=dict(matches=matches,seed=a.seed,openings=openings,base=a.base,inc=a.inc,limit=a.limit,artifacts=ids,
             sources={s:digest(ENGINE/s) for s in ('ladder_match.py','ladder_uci.py','ladder_eval.py','ladder_tree.py','native/tree.c','ladder_fast.py','native/movegen.c','ladder_tt.py','board.py','search.py','model.py')},
             platform=platform.platform(),python=sys.version,jobs=a.jobs)
    if any(n in a.bots for n in ('N-scale','N+32')):
        cfg['sources'].update({s:digest(ENGINE/s) for s in ('ladder_tree32.py','native/tree_eval32.c','native/eval32.h')})
    if a.openings:cfg['opening_manifest']=manifest
    a.out.mkdir(parents=True,exist_ok=True); config=a.out/'config.json'
    spec=json.dumps(cfg,indent=2,sort_keys=True)
    if config.exists() and config.read_text()!=spec: p.error('Configuration changed. Choose a fresh --out.')
    config.write_text(spec)
    tasks=[(fen,left,right) for fen in openings for left,right in matches];rng.shuffle(tasks)
    if not 1<=a.jobs<=len(getattr(os,'sched_getaffinity',lambda x:range(os.cpu_count() or 1))(0)):
        p.error('Invalid number of jobs')
    lanes=queue.Queue()
    cpus=sorted(getattr(os,'sched_getaffinity',lambda x:range(os.cpu_count() or 1))(0))
    for core in cpus[:a.jobs]: lanes.put(core)
    rows=[]; total=2*len(tasks); lock=threading.Lock()
    def pair(item):
        i,(fen,left,right)=item
        core=lanes.get()
        try:
            prefix=['taskset','-c',str(core)] if platform.system()=='Linux' and a.jobs>1 else []
            commands={name:(prefix+command,skill) for name,(command,skill) in cmd.items()}
            for side,(red,black) in enumerate([(left,right),(right,left)]):
                path=a.out/f'game-{2*i+side+1:04d}.json'
                if path.exists(): r=json.loads(path.read_text())
                else:
                    r=game(commands,fen,red,black,a.base,a.inc,a.limit)
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path)
                with lock:
                    rows.append(r);report(a.out,rows,matches)
                    print(f"{len(rows)}/{total} {red} vs {black}: {r['result']} ({r['reason']}, {len(r['moves'])} plies)",flush=True)
        finally: lanes.put(core)
    with ThreadPoolExecutor(a.jobs) as pool:
        for _ in pool.map(pair,enumerate(tasks)): pass

if __name__=='__main__':main()
