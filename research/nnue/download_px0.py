"""Download px0 data.bin (Kaggle dataset pikacat/px0data, 11.1 GB, ODbL: attribute, do not redistribute) with resume.
Kaggle answers an anonymous GET with a redirect to a signed storage URL; every retry asks Kaggle again, so an expired
signed URL is not a problem. A partial file is continued with an HTTP Range request.
python -B research/nnue/download_px0.py [--out research/nnue/data/px0/data.bin]
"""
import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = 'https://www.kaggle.com/api/v1/datasets/download/pikacat/px0data/data.bin'
EXPECTED_BYTES = 11_115_786_240


def download(out, retries=50):
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = out.stat().st_size if out.exists() else 0
        if have == EXPECTED_BYTES: print(f'{out}: complete ({have} bytes)'); return out
        if have > EXPECTED_BYTES: sys.exit(f'{out} is larger than expected ({have} > {EXPECTED_BYTES}); delete it and retry')
        req = urllib.request.Request(URL, headers={'User-Agent': 'xiangqi-class-project/1.0', 'Range': f'bytes={have}-'})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206: sys.exit(f'server ignored the Range request (HTTP {r.status}); delete {out} and retry')
                t0 = time.time(); got = 0; last = t0
                with open(out, 'ab') as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk: break
                        f.write(chunk); got += len(chunk)
                        if time.time() - last > 15:
                            done = have + got; last = time.time()
                            print(f'  {done / 1e9:.2f}/{EXPECTED_BYTES / 1e9:.2f} GB  {got / 1e6 / (last - t0):.1f} MB/s', flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f'attempt {attempt}: {e}; retrying in 10 s', flush=True); time.sleep(10)
    sys.exit('download did not finish; run the same command again to resume')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, default=HERE / 'data/px0/data.bin')
    download(p.parse_args().out)


if __name__ == '__main__':
    main()
