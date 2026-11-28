#!/bin/sh
cd "$(dirname "$0")/../.."
export XTREE_DLL=engine/native/windows-x64-xtree-dev.dll
C=research/distill/results/selected/cellC.bin
M="python -B research/search/xmatch.py --nodes 50000 --pairs 100 --jobs 6"
$M --cand N1b=7 --base N=0 --openings A --out runs/search-n1b-nodes50k-A
$M --cand N1b=7 --base N1a=1 --openings A --out runs/search-n1b-vs-n1a-nodes50k-A
$M --cand N1b+C=7:$C --base N+C=0:$C --openings A --out runs/search-n1b-C-nodes50k-A
$M --cand N1b=7 --base N=0 --openings B --out runs/search-n1b-nodes50k-B
$M --cand N1b+C=7:$C --base N+C=0:$C --openings B --out runs/search-n1b-C-nodes50k-B
echo N1B_MATCHES_DONE
