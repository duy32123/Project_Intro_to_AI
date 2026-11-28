#!/bin/sh
# Final uniform evaluation for the report (one machine, one session). Resume-safe: arenas skip saved games.
cd "$(dirname "$0")/../.."
S=research/distill/results/selected; L=research/distill/results/logs
BOTS="A=$S/cellA.bin B=$S/cellB.bin C=$S/cellC.bin D=$S/cellD_v2.bin E=$S/cellE_v2.bin"
python -B research/distill/final_holdout.py > $L/final_holdout.log 2>&1 &
python -B research/distill/arena.py --depth 5 --jobs 8 --openings A --out runs/final-depth5 --bots $BOTS > $L/final_depth5.log 2>&1
wait
echo DEPTH5_DONE
python -B research/distill/arena.py --base 10 --inc 0.1 --jobs 6 --openings B --out runs/final-clock-j6 --bots $BOTS > $L/final_clock.log 2>&1
echo CLOCK_DONE
python -B engine/ladder_match.py --bots N NE N+32 --student $S/cellE_v2.bin --skills -5 5 --openings research/distill/results/openings_B.json \
  --pairs 100 --base 10 --inc 0.1 --jobs 6 --out runs/final-ladder-j6 \
  --matchups NE:N N:Fairy-5 N:Fairy5 N+32:Fairy-5 N+32:Fairy5 > $L/final_ladder.log 2>&1
echo FINAL_DONE
