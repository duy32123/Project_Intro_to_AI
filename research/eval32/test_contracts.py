"""Small tests for data leakage rules, integer inference and paired statistics."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from common import *
from report import arena_summary,relative_elo
from board import START


class Contracts(unittest.TestCase):
    def test_rounding_signed_ties(self):
        np.testing.assert_array_equal(signed_round([-2.5,-1.5,-.5,0,.5,1.5,2.5]),[-3,-2,-1,0,1,2,3])
        self.assertEqual(scale_score(3),1)
        self.assertEqual(scale_score(-3),-1)
        self.assertNotEqual(scale_score(3)+scale_score(3),scale_score(6))

    def test_colour_and_file_canonicalization(self):
        b=Board();b.push(b.legal()[0]);b.push(b.legal()[3]);fen=b.fen()
        colour=Board(fen)
        colour.a=[-b.a[(9-s//9)*9+s%9] for s in range(90)];colour.side=-b.side
        mirror=Board(fen);mirror.a=[b.a[s//9*9+8-s%9] for s in range(90)]
        self.assertEqual(canonical(fen),canonical(colour.fen()))
        self.assertEqual(canonical(fen),canonical(mirror.fen()))

    def test_score_perspective_and_residual_symmetry(self):
        net=load_network(PILOT/'student32.bin')
        b=Board();b.push(b.legal()[0]);b.push(b.legal()[3])
        flipped=Board(b.fen());flipped.side=-b.side
        self.assertEqual(evaluate(b,'N+32',net),evaluate(flipped,'N+32',net))
        self.assertEqual(residual(accumulators(b,net),net),-residual(accumulators(b,net)[::-1],net))

    def test_native_exact_half_residual_rounding(self):
        import ctypes as ct
        import ladder_tree32 as native
        from board import PST
        net=native.Network();net.embedding[45*32]=4;net.head[0]=1;net.scale=1
        b=Board();b.push((54,45))  # asymmetric pawn at a4 gives residual +12.5
        flipped=Board(b.fen());flipped.a=[-b.a[(9-s//9)*9+s%9] for s in range(90)];flipped.side=-b.side
        boards=[b,Board(flipped.fen())]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'half.bin';path.write_bytes(b'XQLAB032'+bytes(net))
            python_net=load_network(path);native.configure('N+32',path)
            lib=native.tree_lib();I=ct.c_int;ptr=ct.POINTER
            lib.eval32_trace.argtypes=[ptr(ct.c_int8),I,I,ptr(I),ptr(native.Network),ptr(I),I,ptr(I)]
            pst=(I*1350)(*[PST.get((p,s),0) for p in range(-7,8) for s in range(90)])
            for board,expected in zip(boards,[13,-13]):
                self.assertEqual(residual(accumulators(board,python_net),python_net),expected)
                out=(I*66)()
                self.assertEqual(lib.eval32_trace((ct.c_int8*90)(*board.a),board.side,board.score,pst,ct.byref(native.network),(I*0)(),0,out),0)
                self.assertEqual(out[65],board.side*(scale_score(board.score)+expected))

    def test_bad_blob_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad.bin';path.write_bytes(b'XQLAB032')
            with self.assertRaises(ValueError):load_network(path)

    def test_pair_summary_ignores_partial_pair_and_reports_flag_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            dump(p/'config.json',dict(matches=[['N','N+32']],openings=[START,'other']))
            for i,(red,black,result,reason,fen) in enumerate([
                ('N','N+32','1-0','time',START),('N+32','N','1/2-1/2','move_limit',START),
                ('N','N+32','0-1','no_legal_moves','other')]):
                dump(p/f'game-{i+1:04d}.json',dict(red=red,black=black,result=result,reason=reason,fen=fen))
            summary=arena_summary(p);h=summary['matchups'][0]
            self.assertEqual(h['pairs'],1);self.assertEqual(h['wdl'],[1,1,0]);self.assertEqual(h['score'],.75)
            self.assertEqual(h['time_losses'],{'N':0,'N+32':1})
            self.assertEqual(h['conclusion'],'chưa phân biệt được')
            self.assertEqual(h['score_interval_95'],[0,1])

    def test_elo_limits_and_symmetry(self):
        self.assertEqual(relative_elo(0),'-∞');self.assertEqual(relative_elo(1),'+∞')
        self.assertAlmostEqual(float(relative_elo(.75)),-float(relative_elo(.25)))

    def test_saved_manifests_have_disjoint_sources_and_geometry(self):
        arena=json.loads((OUT/'arena_manifest.json').read_text())
        fresh=json.loads((OUT/'new_openings.json').read_text())['openings']
        holdout=json.loads((OUT/'holdout_manifest.json').read_text())
        train={r['group'] for r in arena if r['split']=='train'}
        val={r['group'] for r in arena if r['split']=='val'}
        self.assertFalse(train&val)
        self.assertEqual(len(fresh),50);self.assertEqual(len({r['group'] for r in fresh}),50)
        self.assertFalse({r['group'] for r in fresh}&{r['group'] for r in holdout})
        self.assertFalse({r['canonical'] for r in fresh}&{r['canonical'] for r in arena+holdout})


if __name__=='__main__':unittest.main(verbosity=2)
