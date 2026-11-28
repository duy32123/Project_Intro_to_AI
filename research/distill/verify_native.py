"""Make V2 (lambda 0.25) blob and check native_eval against stored diagnosis predictions.
python -B research/distill/verify_native.py
"""
import json
import struct
import numpy as np
from dcommon import OUT, DIAG, V1_BLOB, Board, uci, digest, dump, log
from native_eval import Evaluator
from train import quant_predict, inputs
from common import scale_score


def make_v2():
    raw = bytearray(V1_BLOB.read_bytes()); scale = struct.unpack_from('<f', raw, 40424)[0]
    struct.pack_into('<f', raw, 40424, scale * 0.25)
    assert struct.unpack_from('<f', raw, 40424)[0] == np.float32(scale) * np.float32(.25)   # exact power-of-two
    dest = OUT / 'selected/lambda0.25.bin'; dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(bytes(raw))
    dump(dest.with_suffix('.json'), dict(source=str(V1_BLOB), source_sha256=digest(V1_BLOB), scale_multiplier=.25,
                                         network_sha256=digest(dest)))
    return bytes(raw)


def main():
    v2 = make_v2()
    evals = {'N': Evaluator(), 'N+32': Evaluator(V1_BLOB.read_bytes()), 'lambda0.25': Evaluator(v2)}
    scores = json.loads((DIAG / 'scores.json').read_text())['parents'][:12]
    checks = 0
    for r in scores:
        b = Board(r['fen']); legal = {uci(m): m for m in b.legal()}
        for c in r['children']:
            m = legal[c['move']]; q = b.push(m)
            for name, e in evals.items():
                got = list(e.child(b)); want = c['predictions'][name]
                assert got == want, (r['id'], c['move'], name, got, want)
                checks += 1
            # Python quantized inference must equal native static for the blobs.
            for name, blob in (('N+32', V1_BLOB.read_bytes()), ('lambda0.25', v2)):
                red = int(quant_predict(blob, inputs([dict(fen=b.fen())]), [scale_score(b.score)])[0])
                assert -b.side * red == c['predictions'][name][0], (name, red)
            b.pop(m, q)
    dump(OUT / 'verify_native.json', dict(passed=True, parents=len(scores), checks=checks,
         rules=['native_eval static/q == stored diagnosis predictions for N, N+32, lambda0.25',
                'python quant_predict == native static for N+32 and lambda0.25 blobs',
                'lambda0.25 blob = V1 with float32 scale * 0.25 (exact)']))
    log(f'verify_native passed: {checks} child checks on {len(scores)} parents')


if __name__ == '__main__':
    main()
