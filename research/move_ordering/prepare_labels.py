"""Prepare a portable, self-describing label pack using the official engine."""

import argparse, gzip, json, random, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'engine'))   # engine modules live in engine/
from teacher import ROOT, REV, resolve_engine, digest, label_rows
from dataset import load


def prepare(positions, output, path, depth, workers, ntrain, nval):
    rows = load(positions)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    random.Random(42).shuffle(train)
    random.Random(43).shuffle(val)
    # Interleave validation and training so partial exports cover both splits.
    train, val = train[:ntrain], val[:nval]
    ordered = sorted(
        [(i / max(1, len(train)), r) for i, r in enumerate(train)]
        + [(i / max(1, len(val)), r) for i, r in enumerate(val)],
        key=lambda item: item[0],
    )
    net = path.parent / "pikafish.nnue"
    meta = dict(
        teacher="Pikafish",
        source_revision=REV,
        data_sha256=digest(positions),
        executable_sha256=digest(path),
        nnue_sha256=digest(net),
        depth=depth,
        threads=1,
    )
    cache = output.with_suffix(".sqlite")
    with sqlite3.connect(cache) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS labels (fen TEXT PRIMARY KEY,move TEXT NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS metadata(value TEXT NOT NULL)")
        stored = db.execute("SELECT value FROM metadata").fetchone()
        if stored and json.loads(stored[0]) != meta:
            raise ValueError("Different teacher or corpus: use another output")
        if not stored:
            with db:
                db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
        label_rows([r for _, r in ordered], db, "pikafish", depth, workers, path, net)
        export(db, output, meta)


def export(db, output, meta):
    tmp = output.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf8") as f:
        f.write(json.dumps(meta) + "\n")
        for fen, move in db.execute("SELECT fen,move FROM labels ORDER BY fen"):
            f.write(json.dumps([fen, move]) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--engine")
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--val-size", type=int, default=1000)
    p.add_argument("--out", type=Path, default=ROOT / "data/teacher.jsonl.gz")
    a = p.parse_args()
    prepare(
        ROOT / "data/positions.jsonl.gz",
        a.out,
        resolve_engine(a.engine),
        a.depth,
        a.workers,
        a.train_size,
        a.val_size,
    )
