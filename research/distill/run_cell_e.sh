#!/bin/sh
# Cell E pipeline (option b, ~1M rows). Resume-safe: generated sources are kept, labels are cached in SQLite.
set -e
cd "$(dirname "$0")/../.."
D=research/distill/data_expand2.py
for s in selfplay_policy selfplay_random bot_games legacy_arena; do
  [ -f research/distill/results/expanded2_candidates_$s.jsonl ] || python -B $D gen --source $s --procs 10
done
python -B $D label --sources selfplay_policy selfplay_random bot_games legacy_arena --workers 12
python -B $D finalize --workers 12
[ -f research/distill/results/width_E_prepared.pt ] || python -B research/distill/train_width.py --prepare E
for seed in 3160 3161 3162; do
  python -B research/distill/train_width.py --cell E --seeds $seed > research/distill/results/logs/trainE_$seed.log 2>&1 &
done
wait
python -B research/distill/train_width.py --select
echo CELL_E_DONE
