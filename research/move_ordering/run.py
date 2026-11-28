"""Single entry point for training, fixed-depth benchmarks, arena and UI."""

import argparse, csv, hashlib, json, os, platform, random, sqlite3, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'engine'))   # engine modules live in engine/
from board import Board, uci
from dataset import load, stratified
from model import candidates, gradient, train_ranker
from search import Search
from teacher import ROOT, digest, resolve_engine, label_rows


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def save_weights(path, w):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, w)
    tmp.replace(path)


def batches(rows, labels):
    data = []
    for row in rows:
        b = Board(row["fen"])
        moves = [m for m in b.legal() if not b.a[m[1]]]
        names = [uci(m) for m in moves]
        target = labels[row["fen"]]
        if target in names and len(names) > 1:
            data.append((candidates(b, moves), names.index(target)))
    return data


class Bandit:
    """One sampled first quiet move. Update after the search, with frozen policy."""

    def __init__(self, rng):
        self.rng = rng
        self.delta = {}
        self.n = self.wins = 0

    def observe(self, rows, probs, chosen, reward):
        coeff = -probs.copy()
        coeff[chosen] += 1
        for k, v in gradient(rows, coeff * (reward - 0.25)).items():
            self.delta[k] = self.delta.get(k, 0) + v
        self.n += 1
        self.wins += int(reward)


def reinforce(w, rows, rounds, depth, seed, out):
    w = w.copy()
    rng = np.random.default_rng(seed)
    stats = []
    for i in range(rounds):
        total = success = 0
        for j in rng.permutation(len(rows)):
            agent = Bandit(rng)
            Search("C2", w, agent).run(Board(rows[j]["fen"]), depth)
            if agent.n:
                for k, g in agent.delta.items():
                    w[k] += 0.08 * g / agent.n
            total += agent.n
            success += agent.wins
        if not total:
            raise RuntimeError(
                "No eligible bandit actions; increase positions or depth >=3."
            )
        stats.append(dict(round=i + 1, actions=total, immediate_cutoffs=success))
        save_weights(out / f"bandit_round_{i + 1}.npy", w)
        dump(out / "bandit.json", stats)
    return w


def models(out):
    found = {"A": None, "B": None}
    for v in ("C1", "C2"):
        if (out / (v + ".npy")).exists():
            found[v] = np.load(out / (v + ".npy"))
    return found


def benchmark(out, rows, variants, depth, repeats):
    if repeats < 1 or depth < 1:
        raise ValueError("depth and repeats must be positive")
    records = []
    rng = random.Random(3160)
    for i, row in enumerate(rows):
        expected = None
        for rep in range(repeats):
            order = list(variants)
            rng.shuffle(order)
            for name in order:
                result = Search(name, variants[name]).run(Board(row["fen"]), depth)
                if expected is None:
                    expected = result["score"]
                if result["score"] != expected:
                    raise AssertionError((row, name, expected, result))
                records.append(
                    dict(
                        fen=row["fen"],
                        phase=row["phase"],
                        game=row["game"],
                        variant=name,
                        repetition=rep,
                        **result,
                    )
                )
        if (i + 1) % 10 == 0:
            print("Benchmark", i + 1, "/", len(rows), flush=True)
    dump(
        out / "benchmark_config.json",
        dict(
            depth=depth,
            repeats=repeats,
            variants=list(variants),
            positions=len(rows),
            platform=platform.platform(),
            python=sys.version,
        ),
    )
    dump(out / "benchmark.json", records)
    with (out / "benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for name in variants:
        take = [r for r in records if r["variant"] == name]
        cuts = sum(r["cuts"] for r in take)
        summary[name] = dict(
            nodes=sum(r["nodes"] for r in take) / repeats,
            seconds=sum(r["seconds"] for r in take) / repeats,
            first_cut=sum(r["first_cut"] * r["cuts"] for r in take) / max(1, cuts),
            mean_cut_rank=sum(r["mean_cut_rank"] * r["cuts"] for r in take)
            / max(1, cuts),
        )
    dump(out / "summary.json", summary)
    with (out / "report.html").open("w", encoding="utf8") as f:
        f.write(
            "<meta charset=utf-8><title>Alpha–beta benchmark</title><h1>Fixed-depth benchmark</h1>"
        )
        f.write(
            f"<p>{len(rows)} positions · depth {depth} · {repeats} repeat(s). Root scores matched.</p>"
        )
        for metric in ("nodes", "seconds", "first_cut", "mean_cut_rank"):
            f.write("<h2>" + metric + "</h2>")
            for name, r in summary.items():
                peak = max(1e-9, max(x[metric] for x in summary.values()))
                f.write(
                    f'<p>{name} <meter min="0" max="{peak}" value="{r[metric]}"></meter> {r[metric]:.4f}</p>'
                )
    print(json.dumps(summary, indent=2))


def arena(out, rows, variants, n, seconds):
    opponent = "C2" if "C2" in variants else "C1" if "C1" in variants else "A"
    matches = []
    for row in rows[:n]:
        for red, black in [("B", opponent), (opponent, "B")]:
            b = Board(row["fen"])
            line = []
            while not b.draw():
                moves = {uci(m): m for m in b.legal()}
                if not moves:
                    break
                name = red if b.side == 1 else black
                result = Search(name, variants[name]).run(b, 24, seconds)
                line.append(result["move"])
                b.push(moves[result["move"]])
            winner = "draw" if b.draw() else black if b.side == 1 else red
            matches.append(
                dict(fen=row["fen"], red=red, black=black, winner=winner, moves=line)
            )
            dump(out / "arena.json", matches)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "smoke", "bench", "arena", "ui"])
    p.add_argument(
        "--relabel",
        action="store_true",
        help="Use a live Pikafish teacher instead of bundled labels",
    )
    p.add_argument("--engine")
    p.add_argument("--net")
    p.add_argument("--out", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "data/positions.jsonl.gz")
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--val-size", type=int, default=1000)
    p.add_argument("--teacher-depth", type=int, default=12)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--test-size", type=int, default=50)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--bandit-size", type=int, default=32)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--auto-depth",
        action="store_true",
        help="Calibrate on 3 validation boards, cap 120s per A search",
    )
    p.add_argument("--seconds", type=float, default=2)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    smoke = args.command == "smoke"
    out = (args.out or ROOT / ("runs/smoke" if smoke else "runs/main")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "ui":
        from ui import serve

        return serve(out, args.port)
    rows = load(args.data)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    exam = stratified(
        [r for r in rows if r["split"] == "test"], 4 if smoke else args.test_size
    )
    if not exam or args.depth < 1 or args.repeats < 1:
        p.error("Need test positions, depth and repetitions >=1")
    if args.auto_depth and not smoke:
        pilot = stratified(val, 3)
        chosen = 1
        for depth in range(2, min(args.depth, 6) + 1):
            # Fixed-depth play with a deadline must retain benchmark leaf semantics.
            times = []
            for sample in pilot:
                engine = Search("A")
                engine.deadline = time.monotonic() + 120
                result = engine.run(Board(sample["fen"]), depth)
                times.append(result["seconds"] if result["depth"] == depth else 121)
            if max(times) > 120:
                break
            chosen = depth
        args.depth = chosen
        print("Calibrated fixed depth:", chosen)
    if args.command == "arena":
        return arena(out, exam, models(out), args.pairs, args.seconds)
    if args.command == "bench":
        return benchmark(out, exam, models(out), args.depth, args.repeats)
    if smoke:
        args.train_size, args.val_size, args.epochs, args.rounds, args.bandit_size = (
            120,
            40,
            2,
            1,
            3,
        )
    if (
        min(
            args.train_size,
            args.val_size,
            args.epochs,
            args.workers,
            args.teacher_depth,
        )
        < 1
        or args.rounds < 0
    ):
        p.error("Invalid training size or budget")
    random.Random(42).shuffle(train)
    random.Random(43).shuffle(val)
    train = train[: args.train_size]
    val = val[: args.val_size]
    packaged = not (smoke or args.relabel or args.engine or args.net)
    pack = ROOT / "data/teacher.jsonl.gz"
    data_hash = digest(args.data)
    path = net = None
    if packaged:
        import gzip

        with gzip.open(pack, "rt", encoding="utf8") as f:
            meta = json.loads(next(f))
            if meta["data_sha256"] != data_hash or meta["depth"] != args.teacher_depth:
                p.error(
                    "Label pack does not match corpus or teacher depth. Use --relabel."
                )
            labels = dict(json.loads(line) for line in f)
        if any(r["fen"] not in labels for r in train + val):
            p.error("Requested positions exceed bundled labels; use --relabel.")
        print(
            f"Loaded {len(labels):,} Pikafish labels · depth {meta['depth']}",
            flush=True,
        )
    else:
        path = None if smoke else resolve_engine(args.engine)
        net = (
            Path(args.net).resolve()
            if args.net
            else path.parent / "pikafish.nnue"
            if path
            else None
        )
        if args.net and not net.exists():
            raise FileNotFoundError(net)
        if net and not net.exists():
            net = None
        meta = dict(
            data_sha256=data_hash,
            teacher="local-smoke" if smoke else "Pikafish",
            executable_sha256=digest(path) if path else None,
            nnue_sha256=digest(net) if net else None,
            depth=1 if smoke else args.teacher_depth,
        )
        cache = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[
            :20
        ]
        with sqlite3.connect(out / f"labels-{cache}.sqlite") as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS labels (fen TEXT PRIMARY KEY,move TEXT NOT NULL)"
            )
            label_rows(
                train + val,
                db,
                "smoke" if smoke else "pikafish",
                meta["depth"],
                1 if smoke else args.workers,
                path,
                net,
            )
            labels = dict(db.execute("SELECT fen,move FROM labels"))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    dump(
        out / "run.json",
        dict(
            source=meta,
            parameters=config,
            python=sys.version,
            platform=platform.platform(),
            train_count=len(train),
            val_count=len(val),
            test_count=len(exam),
        ),
    )
    print("Extracting features for quiet expert moves…", flush=True)
    trainset = batches(train, labels)
    valset = batches(val, labels)
    print(
        "Eligible samples:",
        len(trainset),
        "train,",
        len(valset),
        "validation",
        flush=True,
    )
    w, stats = train_ranker(trainset, valset, args.epochs, 42)
    save_weights(out / "C1.npy", w)
    stats.update(eligible_train=len(trainset), eligible_validation=len(valset))
    dump(out / "validation.json", stats)
    variants = {"A": None, "B": None, "C1": w}
    if args.rounds:
        second = reinforce(w, train[: args.bandit_size], args.rounds, 3, 3160, out)
        save_weights(out / "C2.npy", second)
        variants["C2"] = second
    elif (out / "C2.npy").exists():
        (out / "C2.npy").unlink()
    benchmark(out, exam, variants, 2 if smoke else args.depth, args.repeats)


if __name__ == "__main__":
    main()
