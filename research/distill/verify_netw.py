"""Width-32 Python QSearch must equal native diagnose.dll on validation parents; blob bytes equal eval32 format.
python -B research/distill/verify_netw.py"""
import json, time
from dcommon import OUT, V1_BLOB, Board, uci, dump, log
from native_eval import Evaluator
from netw import Net, QSearch, load


def main(limit=40):
    raw = V1_BLOB.read_bytes(); assert raw[:8] == b'XQLAB032'; load(raw)
    native = Evaluator(raw); py = QSearch(Net(raw))
    val = [r for r in json.loads((OUT / 'pairs_dataset.json').read_text(encoding='utf8')) if r['split'] == 'val'][:limit]
    checks = 0; tn = tp = 0.
    for r in val:
        b = Board(r['fen']); legal = {uci(m): m for m in b.legal()}
        for c in r['children']:
            m = legal[c['move']]; q = b.push(m)
            t0 = time.perf_counter(); a = native.child(b); t1 = time.perf_counter(); p = py.child(b); t2 = time.perf_counter()
            tn += t1 - t0; tp += t2 - t1
            assert tuple(a) == tuple(p), (r['id'], c['move'], a, p)
            b.pop(m, q); checks += 1
    dump(OUT / 'verify_netw.json', dict(passed=True, parents=len(val), checks=checks, native_seconds=tn, python_seconds=tp))
    log(f'verify_netw passed: {checks} children on {len(val)} parents; native {tn:.2f}s python {tp:.2f}s')


if __name__ == '__main__':
    main()
