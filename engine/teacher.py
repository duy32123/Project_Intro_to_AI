"""Persistent UCI workers. Each worker owns a single-thread engine process."""

import hashlib, os, queue, shutil, subprocess, threading, time
from pathlib import Path
from board import Board, uci
from search import Search

REV = "0e96399168614a9b871ef236f9fe113fb33f0f6f"
ENGINE = Path(__file__).resolve().parent   # engine/: code, weights, native/
ROOT = ENGINE.parent                       # repository root: data/, runs/, research/, tools/


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_engine(custom):
    if custom:
        path = Path(custom).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    directory = ROOT / "tools" / REV
    exe = directory / "src" / "pikafish"
    if exe.is_file():
        return exe
    for tool in ("git", "make", "g++"):
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}. Use Linux/WSL or --engine PATH.")
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    subprocess.run(
        [
            "git",
            "fetch",
            "--depth=1",
            "https://github.com/official-pikafish/Pikafish.git",
            REV,
        ],
        cwd=directory,
        check=True,
    )
    subprocess.run(
        ["git", "checkout", "--detach", "FETCH_HEAD"], cwd=directory, check=True
    )
    subprocess.run(
        ["make", "-j" + str(min(4, os.cpu_count() or 1)), "build", "ARCH=native"],
        cwd=directory / "src",
        check=True,
    )
    if not exe.exists():
        raise RuntimeError("Build finished without src/pikafish. Use --engine.")
    return exe


class UCI:
    def __init__(self, path, net):
        self.p = subprocess.Popen(
            [str(path)],
            cwd=path.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self.lines = queue.Queue()

        def reader():
            try:
                for line in self.p.stdout:
                    self.lines.put(line.strip())
            finally:
                self.lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        try:
            self.send("uci")
            self.wait("uciok")
            self.send("setoption name Threads value 1")
            if net:
                self.send("setoption name EvalFile value " + str(net))
            self.send("isready")
            self.wait("readyok")
        except BaseException:
            self.close()
            raise

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, prefix):
        until = time.monotonic() + 180
        recent = []
        while time.monotonic() < until:
            try:
                line = self.lines.get(timeout=max(0.05, until - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError("Pikafish exited: " + " | ".join(recent[-5:]))
            if line.split(" ", 1)[0] == prefix:
                return line
            recent = (recent + [line])[-5:]
        raise TimeoutError("Timeout waiting for " + prefix + " " + str(recent))

    def best(self, fen, depth):
        self.send("ucinewgame")
        self.send("isready")
        self.wait("readyok")
        self.send("position fen " + fen)
        self.send("go depth " + str(depth))
        return self.wait("bestmove").split()[1]

    def close(self):
        if self.p.poll() is None:
            try:
                self.send("quit")
                self.p.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()


def label_rows(rows, db, kind, depth, workers, path, net):
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()
    engines = []

    def one(row):
        b = Board(row["fen"])
        if kind == "smoke":
            best = Search().run(b, 1)["move"]
        else:
            if not hasattr(local, "engine"):
                local.engine = UCI(path, net)
                engines.append(local.engine)
            best = local.engine.best(row["fen"], depth)
        if best not in {uci(m) for m in b.legal()}:
            raise ValueError(f"Illegal label {best} on {row}")
        return row["fen"], best

    done = set(r[0] for r in db.execute("SELECT fen FROM labels"))
    remaining = [r for r in rows if r["fen"] not in done]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, item in enumerate(pool.map(one, remaining), 1):
                with db:
                    db.execute("INSERT INTO labels VALUES (?,?)", item)
                if i % 100 == 0:
                    print(
                        f"Labels {i}/{len(remaining)} (cached {len(done)})", flush=True
                    )
    finally:
        for engine in engines:
            engine.close()
