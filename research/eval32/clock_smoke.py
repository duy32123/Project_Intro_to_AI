"""Real UCI timing/stop and forced flag-fall smoke checks, not arena evidence."""
import json
import sys
import time
from common import *
from board import START,uci


def slow_stub():
    for line in sys.stdin:
        cmd=line.strip().split()
        if not cmd:continue
        if cmd[0]=='uci':print('id name slow-clock-stub\noption name UCI_Variant type combo default xiangqi var xiangqi\nuciok',flush=True)
        elif cmd[0]=='isready':print('readyok',flush=True)
        elif cmd[0]=='go':time.sleep(1);print('bestmove a1a2',flush=True)
        elif cmd[0]=='quit':return


def main():
    from ladder_match import Engine,game
    from ladder_uci import convert
    legal={convert(uci(m),1) for m in Board().legal()}
    commands={}
    outcomes=[]
    for mode in ('N','N-scale','N+32'):
        cmd=[sys.executable,str(ROOT/'engine/ladder_uci.py'),'--native','--static-eval',mode]
        commands[mode]=(cmd,None)
        e=Engine(cmd)
        try:
            e.send('ucinewgame');e.ready();e.send('position startpos')
            for command in ('go depth 2','go movetime 80','go wtime 500 btime 500 winc 100 binc 100','go infinite'):
                start=time.perf_counter();e.send(command)
                if command=='go infinite':time.sleep(.03);e.send('stop')
                lines=e.wait('bestmove',5)
                assert lines[-1].split()[1] in legal,(mode,command,lines)
                outcomes.append(dict(mode=mode,command=command,elapsed=time.perf_counter()-start,info=lines))
        finally:e.close()
    clock_game=game(commands,START,'N','N-scale',1,.1,8)
    assert clock_game['reason']=='move_limit'
    # Record-side checks: increments are added only after a legal, timely move.
    clocks={1:1.,-1:1.}
    for t in clock_game['traces']:
        assert abs(t['clock_before']-clocks[t['side']])<1e-9
        clocks[t['side']]-=t['elapsed'];clocks[t['side']]+=.1
    assert all(abs(clock_game['clocks'][s]-clocks[s])<1e-9 for s in clocks)
    commands['slow']=([sys.executable,str(Path(__file__).resolve()),'--slow-stub'],None)
    flags=[]
    for red,black in [('slow','N'),('N','slow')]:
        result=game(commands,START,red,black,.2,0,8)
        assert result['reason']=='time'
        assert result['result']==('0-1' if red=='slow' else '1-0')
        flags.append(result)
    dump(OUT/'clock_smoke.json',dict(passed=True,uci=outcomes,clock_game=clock_game,forced_time_losses=flags,
              platform=__import__('platform').platform(),increment_rule='only after timely legal move',
              network_sha256=digest(ROOT/'research/eval32/selected/student32.bin'),
              sources={name:digest(ROOT/name) for name in ('engine/ladder_uci.py','engine/ladder_match.py','engine/ladder_tree32.py')}))
    print('PASS: UCI depth/movetime/clocks/stop, wall-clock ledger, forced flag-fall both colours',flush=True)

if __name__=='__main__':
    slow_stub() if '--slow-stub' in sys.argv else main()
