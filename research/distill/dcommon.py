"""Shared helpers for the ranking-distillation experiment. Never modifies eval32 or demo artifacts."""
import concurrent.futures
import json
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'eval32'))
from common import ROOT, OUT as EVAL32, digest, dump, canonical  # noqa: E402
from board import Board, uci  # noqa: E402
from teacher import UCI  # noqa: E402

OUT = HERE / 'results'
DIAG = ROOT / 'research/eval32/diagnosis_n32'
V1_BLOB = ROOT / 'research/eval32/selected/student32.bin'


def log(message):
    OUT.mkdir(parents=True, exist_ok=True)
    print(message, flush=True)
    with (OUT / 'progress.log').open('a', encoding='utf8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + str(message) + '\n')


def teacher_identity():
    meta = json.loads((EVAL32 / 'labels/holdout/metadata.json').read_text())
    engine, net = Path(meta['engine_path']), Path(meta['nnue_path'])
    assert digest(engine) == meta['engine_sha256'] and digest(net) == meta['nnue_sha256']
    return dict(engine_path=str(engine), nnue_path=str(net), engine_sha256=meta['engine_sha256'],
                nnue_sha256=meta['nnue_sha256'], depth=8, threads=1, hash_MB=16, multipv=1,
                perspective='score_stm is for side to move in the labelled FEN',
                reset='ucinewgame + isready before every position', version=meta['engine_uci_ids'])


def label_fens(fens, db_path, workers, progress_every=1000):
    """Pikafish depth-8 exact score for each FEN, cached in SQLite (resume-safe)."""
    identity = teacher_identity()
    meta = Path(db_path).with_suffix('.teacher.json')
    if meta.exists():
        assert json.loads(meta.read_text()) == identity, 'Teacher changed; use a fresh database'
    else:
        dump(meta, identity)
    local = threading.local(); engines = []; lock = threading.Lock(); stopping = threading.Event()

    def one(fen):
        for attempt in range(3):
            if stopping.is_set():
                raise concurrent.futures.CancelledError()
            try:
                if not getattr(local, 'engine', None):
                    local.engine = UCI(Path(identity['engine_path']), Path(identity['nnue_path']))
                    for c in ('setoption name Hash value 16', 'setoption name MultiPV value 1'):
                        local.engine.send(c)
                    local.engine.send('isready'); local.engine.wait('readyok')
                    with lock:
                        engines.append(local.engine)
                e = local.engine
                e.send('ucinewgame'); e.send('isready'); e.wait('readyok')
                e.send('position fen ' + fen); e.send('go depth 8'); last = None
                while True:
                    line = e.lines.get(timeout=180)
                    if line is None:
                        raise RuntimeError('Teacher exited')
                    if line.startswith('bestmove '):
                        best = line.split()[1]; break
                    m = re.search(r'\bdepth (\d+).*?\bscore (cp|mate) (-?\d+)', line)
                    if m and 'lowerbound' not in line and 'upperbound' not in line:
                        last = (int(m[1]), m[2], int(m[3]))
                if last is None:
                    raise ValueError('Missing exact score')
                if last[1] == 'cp' and last[0] != 8:
                    raise ValueError(('Wrong CP depth', fen, last))
                return dict(fen=fen, depth=last[0], kind=last[1], score_stm=last[2], bestmove=best)
            except Exception:
                if getattr(local, 'engine', None):
                    local.engine.close(); local.engine = None
                if attempt == 2:
                    raise

    start = time.perf_counter()
    try:
        with sqlite3.connect(db_path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS labels(fen TEXT PRIMARY KEY,payload TEXT NOT NULL)')
            known = {r[0] for r in db.execute('SELECT fen FROM labels')}
            todo = [f for f in dict.fromkeys(fens) if f not in known]
            log(f'{Path(db_path).name}: {len(set(fens))} unique FEN, {len(todo)} uncached, {workers} workers')
            pool = concurrent.futures.ThreadPoolExecutor(workers); futures = []
            try:
                futures = [pool.submit(one, f) for f in todo]
                for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                    v = fut.result()
                    with db:
                        db.execute('INSERT INTO labels VALUES (?,?)', (v['fen'], json.dumps(v)))
                    if i % progress_every == 0:
                        rate = i / (time.perf_counter() - start)
                        log(f'  labelled {i}/{len(todo)} ({rate:.1f}/s, ETA {(len(todo)-i)/rate/60:.1f} min)')
            except BaseException:
                stopping.set()
                for f in futures:
                    f.cancel()
                for e in engines:
                    e.close()
                pool.shutdown(wait=True, cancel_futures=True); raise
            else:
                pool.shutdown(wait=True)
            labels = {r[0]: json.loads(r[1]) for r in db.execute('SELECT fen,payload FROM labels')}
    finally:
        for e in engines:
            e.close()
    elapsed = time.perf_counter() - start
    return labels, dict(new=len(todo), seconds=elapsed, per_second=len(todo) / elapsed if todo else None)


def forbidden_canonicals():
    """Every geometry that must never be a training/validation parent or a new opening."""
    keys = {}
    def add(name, fens):
        keys[name] = {canonical(f) for f in fens}
    add('holdout_parents', [r['fen'] for r in json.loads((EVAL32 / 'holdout_manifest.json').read_text())])
    add('diagnosis_parents', [json.loads(s)['fen'] for s in (DIAG / 'parents.jsonl').read_text(encoding='utf8').splitlines()])
    add('eval32_openings', [r['fen'] for r in json.loads((EVAL32 / 'new_openings.json').read_text())['openings']])
    return keys
