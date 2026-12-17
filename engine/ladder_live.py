"""A local live board: human vs XiangqiLab, or XiangqiLab vs Fairy-Stockfish."""
import argparse, json, sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from board import Board, START, uci
from ladder_match import Engine, fairy_binary
from ladder_uci import convert
from teacher import ROOT, ENGINE

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bot',choices=['X','B','E','N','N-scale','N+32','NE','NL','NLE','F','FE','FT','FTE','C1L','C2L','C1LE','C2LE','C1LF','C2LF','C1LFE','C2LFE'],default='E')
    p.add_argument('--student',type=Path,default=ROOT/'research/eval32/selected/student32.bin')
    p.add_argument('--fairy');p.add_argument('--skill',type=int,default=-5,choices=range(-20,21),metavar='-20..20')
    p.add_argument('--weights',type=Path,default=ROOT/'runs/main')
    p.add_argument('--ms',type=int,default=500);p.add_argument('--port',type=int,default=8766)
    p.add_argument('--fen',default=START)
    p.add_argument('--xflags',type=int,default=9496,help='--bot X: xtree flags (9496 = null+LMR+TM+RFP+LMP, the strongest)')
    p.add_argument('--xnet',type=Path,default=ROOT/'research/team_jobs/results/big/x128b1_l50.bin',help='--bot X: XNET net')
    p.add_argument('--xdll',type=Path,default=ROOT/'engine/native/local/xtree-x128b1.dll',help='--bot X: xtree DLL (run.py setup)')
    p.add_argument('--open',action='store_true',help='Open the local board in a browser')
    a=p.parse_args()
    if a.ms<10: p.error('movetime must be >=10 ms')
    variant=a.bot[:2] if a.bot.startswith('C') else 'B'
    cmd=[sys.executable,str(ENGINE/'ladder_uci.py'),'--variant',variant,'--weights',str(a.weights.resolve())]
    if a.bot.endswith('E'): cmd.append('--eval')
    if a.bot.startswith('N'): cmd.append('--native')
    if a.bot in ('N-scale','N+32'):cmd.extend(['--static-eval',a.bot,'--student',str(a.student.resolve())])
    if a.bot in ('NL','NLE'):cmd.append('--table')
    if 'F' in a.bot: cmd.append('--fast')
    if 'T' in a.bot: cmd.append('--tt')
    if 'L' in a.bot: cmd.append('--lazy')
    if a.bot=='X':   # strongest bot: XNET x128b1_l50 + xtree search (research/search/xuci.py)
        cmd=[sys.executable,'-B',str(ROOT/'research/search/xuci.py'),'--flags',str(a.xflags),'--student',str(a.xnet.resolve())]
        if a.xdll.exists(): cmd+=['--dll',str(a.xdll.resolve())]
    lab=Engine(cmd);fairy=None
    board=Board(a.fen);history=[];mode='watch'
    def reset(next_mode):
        nonlocal board,history,mode
        if next_mode not in ('watch','play','playb'): raise ValueError('Unknown mode')
        mode=next_mode;board=Board(a.fen);history=[]
        for e in (lab,fairy):
            if e: e.send('ucinewgame');e.ready()
    def state():
        legal={uci(m):m for m in board.legal()}
        end='' if legal else ('Đen thắng' if board.side==1 else 'Đỏ thắng')
        if not end and board.draw(): end='Hòa'
        return dict(cells=board.a,side=board.side,legal=list(legal) if not end else [],end=end,
                    mode=mode,history=history,bot=a.bot,skill=a.skill,ms=a.ms)
    def play(req):
        nonlocal fairy
        action=req.get('action')
        if action=='reset': reset(req['mode']);return state()
        st=state()
        if action=='state' or st['end']: return st
        if req['ply']!=len(history): raise ValueError('Lượt đã thay đổi; tải lại bàn.')
        human=-1 if mode=='playb' else 1   # play: human Red; playb: human Black (the bot moves first)
        if action=='human' and mode!='watch' and board.side==human: move=req['move']
        elif action=='step' and (mode=='watch' or board.side==-human):
            if mode=='watch' and board.side==-1:
                if not fairy: fairy=Engine([str(fairy_binary(a.fairy))],a.skill)
                e=fairy
            else: e=lab
            e.send('position fen '+a.fen+(' moves '+' '.join(convert(m,1) for m in history) if history else ''))
            e.ready();e.send('go movetime '+str(a.ms))
            move=convert(e.wait('bestmove',a.ms/1000+10)[-1].split()[1],-1)
        else: raise ValueError('Sai bên đi')
        options={uci(m):m for m in board.legal()}
        if move not in options: raise ValueError('Illegal engine move '+move)
        board.push(options[move]);history.append(move)
        return state()
    class Handler(BaseHTTPRequestHandler):
        def write(self,code,data,kind):
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path=='/': self.write(200,(ENGINE/'ladder_board.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/assets/xiangqi-pieces.woff':
                self.write(200,(ENGINE/'assets/xiangqi-pieces.woff').read_bytes(),'font/woff')
            else: self.send_error(404)
        def do_POST(self):
            if self.path!='/api': return self.send_error(404)
            try:
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=2048: raise ValueError('Invalid request')
                response=play(json.loads(self.rfile.read(n)))
                self.write(200,json.dumps(response).encode(),'application/json')
            except Exception as exc: self.write(400,json.dumps(dict(error=str(exc))).encode(),'application/json')
    print(f'Mở http://127.0.0.1:{a.port}',flush=True)
    server=HTTPServer(('127.0.0.1',a.port),Handler)
    if a.open:
        import webbrowser
        webbrowser.open(f'http://127.0.0.1:{a.port}')
    try: server.serve_forever()
    finally:
        lab.close()
        if fairy: fairy.close()

if __name__=='__main__':main()
