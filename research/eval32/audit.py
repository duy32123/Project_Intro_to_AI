"""Reproduce the pilot and reconstruct legacy arena without opening test scores."""
import collections
import gzip
import json
from pathlib import Path
import numpy as np
from common import *
from ladder_eval import design
from board import uci


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=old_samples()
    train=[r for r in rows if r['split']=='train']
    val=[r for r in rows if r['split']=='val']
    network=load_network(PILOT/'student32.bin')
    pst=json.loads((ROOT/'engine/ladder_weights.json').read_text())['delta']
    scales={'handwritten':1.0,'fixed_0.625':.625,
            'calibrated_train_only':calibration([r['score'] for r in train],[r['cp_red'] for r in train])}
    predictions={name:[r['score']*scale for r in val] for name,scale in scales.items()}
    predictions['N-scale_integer']=[scale_score(r['score']) for r in val]
    predictions['E']=[r['score']+design(Board(r['fen']))@np.array(pst) for r in val]
    predictions['pilot_float_residual']=[r['score']+residual(accumulators(Board(r['fen']),network),network,False) for r in val]
    predictions['pilot_deployed_rounding']=[r['score']+residual(accumulators(Board(r['fen']),network),network) for r in val]
    scores={name:metrics(p,[r['cp_red'] for r in val],[r['group'] for r in val],bootstrap=1000)
            for name,p in predictions.items()}
    writeup=dict(network_bytes=(PILOT/'student32.bin').stat().st_size,
                 network_sha256=digest(PILOT/'student32.bin'),scales=scales,
                 train_n=len(train),validation_n=len(val),
                 validation=scores,scaling_fraction_of_E_mae_gain=(scores['handwritten']['mae']-scores['fixed_0.625']['mae'])/(scores['handwritten']['mae']-scores['E']['mae']),
                 interpretation='Fraction of validation MAE reduction reproduced by rescaling; not fraction of useless Elo signal',
                 convention='Source teacher CP is side-to-move; target cp_red=board.side*teacher_cp. Native returns side*red_eval.')
    dump(OUT/'pilot_reproduction.json',writeup)
    text=(ROOT/'research/eval32/XiangqiLab_500_van.html').read_text(encoding='utf8')
    arena,_=json.JSONDecoder().raw_decode(text[text.index('const run=')+len('const run='):])
    with gzip.open(ROOT/'data/positions.jsonl.gz','rt',encoding='utf8') as f:
        corpus=list(map(json.loads,f))
    source={r['fen']:r for r in corpus}
    canon={r['split']:set() for r in corpus}
    for r in corpus:canon[r['split']].add(canonical(r['fen']))
    positions={};failures=[];starts=collections.Counter();all_keys=set();total=0
    for game_id,g in enumerate(arena['games']):
        origin=source.get(g['fen'])
        if origin is None:raise ValueError('Arena opening not in corpus')
        group='source-'+str(origin['game'])
        starts[origin['split']]+=1
        b=Board(g['fen'])
        for ply,move in enumerate(g['moves']):
            key=canonical(b.fen());all_keys.add(key)
            fen=b.fen()
            if fen not in positions: positions[fen]=dict(fen=fen,group=group,source_game=origin['game'],arena_games=[],canonical=key)
            item=positions[fen]
            item['arena_games'].append(game_id)
            # Source game is the outer grouping; union is needed if transpositions
            # connect source groups. Emit links for the augmented split builder.
            if item['group']!=group:item.setdefault('linked_groups',[]).append(group)
            legal={uci(m):m for m in b.legal()}
            if move not in legal:
                failures.append(dict(game=game_id,ply=ply,move=move,fen=fen));break
            b.push(legal[move]);total+=1
    exported=list(positions.values())
    dump(OUT/'arena_positions.json',exported)
    stats=dict(games=len(arena['games']),recorded_plies=sum(len(g['moves']) for g in arena['games']),
               valid_pre_move_positions=total,unique_fens=len(positions),unique_canonical=len(all_keys),
               opening_fens=len({g['fen'] for g in arena['games']}),
               source_groups=len({r['group'] for r in exported}),opening_source_splits=dict(starts),
               illegal_sequences=failures,canonical_overlap={sp:len(all_keys & keys) for sp,keys in canon.items()},
               old_test_not_clean_for_augmented_training=True,
               missing_probes=not (ROOT/'research/probes').exists(),
               note='Counts are positions BEFORE recorded moves; final endpoints not labelled as move samples. Group all matchups and colours sharing source game; union groups sharing canonical transpositions.')
    dump(OUT/'arena_audit.json',stats)
    print(json.dumps(writeup,ensure_ascii=True,indent=2),flush=True)
    print(json.dumps(stats,ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__': main()
