"""
ha1_size_swap.py -- development look for the goal the owner set on 23 Dec 2026 (an update that is accurate in the hand
AND in the robot commands): does a stored update become accurate on people it never saw if it keeps the ORIGINAL
tracker's hand size?  No training and no new forward pass: the hand of a stored version (RA16 / RA18 rows) is rebuilt
from that version's joint rotations and the ORIGINAL's shape numbers on the same frame (MANO forward with the trackers'
own joint order and fingertip points).

Check: the rebuild of every version from its OWN rotations and shape must equal its stored joints (wrist-relative).
Measures against the labelled hand, per test set and version, stored and rebuilt:
  pa_mm      the usual hand error (after the best turn, shift and re-size), mm;
  palm_mm    all 21 points after the palm line-up the grasp test uses (wrist on the true wrist, palm turned onto the
             true palm, NO re-size), mm;   tips2_mm  thumb tip and index tip under the same line-up;
  size       summed bone length over the true hand's (median);   pinch_mm  thumb-to-index width minus the true one (median).
Writes the hand measures to runs/ha1/dev/size_swap_hand__<tracker>.json once, and for the robot solver's dry-run mode
<rows-dir>/<cell>__<tracker>29.npz (rows-dir outside the project).  external/rt_env, python -I -B, from HANDPOSE_ROOT.
DEVELOPMENT on people already seen by earlier tests: for choosing a design, not evidence for the paper.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import gs1_common as G1
import ra16_common as C16
import ra16_eval_common as E16
import ra18_common as C18

ROOT = E16.ROOT if hasattr(E16, 'ROOT') else os.environ['HANDPOSE_ROOT']
OUT = f'{ROOT}/runs/ha1/dev'
CELLS = ('hocap_fresh', 'hocap_test', 'dexycb_test6', 'arctic_fresh5')
TIP_VERTS = [744, 320, 443, 554, 671]
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
PALM = [0, 5, 9, 13, 17]
SOLVE = {'hamer': ('std', 'ours', 'blend0.4'), 'wilor': ('std', 'ours')}
SOLVE_SEEDS = 2


class Mano:
    """Batched MANO joints (wrist-relative, mm) from rotation matrices and shape numbers; the trackers' wrapper: 16 joints from
    the shaped rest mesh, 5 fingertip points taken from the posed mesh, OpenPose order."""

    def __init__(self):
        m = G1.Mano()
        self.par = m.PAR
        self.j0 = m.JR @ m.VT
        self.jb = np.einsum('jv,vcb->jcb', m.JR, m.SD)
        self.vt, self.sd, self.pd, self.w = m.VT[TIP_VERTS], m.SD[TIP_VERTS], m.PD[TIP_VERTS], m.W[TIP_VERTS]

    def joints(self, R, betas):
        R, betas = R.astype(np.float64), betas.astype(np.float64)
        n = len(R)
        J = self.j0[None] + np.einsum('jcb,nb->njc', self.jb, betas)
        G = np.zeros((n, 16, 4, 4))
        G[:, :, 3, 3] = 1.0
        for i in range(16):
            T = np.zeros((n, 4, 4))
            T[:, 3, 3] = 1.0
            T[:, :3, :3] = R[:, i]
            T[:, :3, 3] = J[:, i] - (J[:, self.par[i]] if i else 0.0)
            G[:, i] = T if i == 0 else G[:, self.par[i]] @ T
        Jt = G[:, :, :3, 3].copy()
        A = G.copy()
        A[:, :, :3, 3] -= np.einsum('nkij,nkj->nki', G[:, :, :3, :3], J)
        feat = (R[:, 1:] - np.eye(3)).reshape(n, -1)
        vp = self.vt[None] + np.einsum('vcb,nb->nvc', self.sd, betas) + np.einsum('vcp,np->nvc', self.pd, feat)
        Tv = np.einsum('vk,nkij->nvij', self.w, A)
        tips = np.einsum('nvij,nvj->nvi', Tv[:, :, :3, :3], vp) + Tv[:, :, :3, 3]
        out = np.concatenate([Jt, tips], 1)[:, ORDER]
        return (out - out[:, :1]) * 1000.0


def pa(X, Y):
    """Per-frame error after the best turn, shift and re-size of X onto Y (mean over the 21 points)."""
    Xc, Yc = X - X.mean(1, keepdims=True), Y - Y.mean(1, keepdims=True)
    H = np.einsum('nki,nkj->nij', Xc, Yc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('nij,njk->nik', Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.ones((len(X), 3))
    D[:, 2] = d
    Rm = np.einsum('nji,nj,nkj->nik', Vt, D, U)
    s = (S * D).sum(1) / (Xc ** 2).sum((1, 2))
    Z = s[:, None, None] * np.einsum('nij,nkj->nki', Rm, Xc)
    return np.linalg.norm(Z - Yc, axis=-1).mean(1)


def palm(X, Y):
    """Per-frame distances (n, 21) after the palm line-up: wrist on the true wrist, palm turned onto the true palm, no re-size."""
    A, B = X - X[:, :1], Y - Y[:, :1]
    H = np.einsum('nki,nkj->nij', A[:, PALM], B[:, PALM])
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum('nij,njk->nik', Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.ones((len(X), 3))
    D[:, 2] = d
    Rm = np.einsum('nji,nj,nkj->nik', Vt, D, U)
    return np.linalg.norm(np.einsum('nij,nkj->nki', Rm, A) - B, axis=-1)


def size(J):
    return sum(np.linalg.norm(J[:, a] - J[:, b], axis=-1) for a, b in BONES)


def measures(J, G):
    d = palm(J, G)
    return {'pa_mm': float(pa(J, G).mean()), 'palm_mm': float(d.mean()), 'tips2_mm': float(d[:, [4, 8]].mean()),
            'size': float(np.median(size(J) / size(G))),
            'pinch_mm': float(np.median(np.linalg.norm(J[:, 8] - J[:, 4], axis=-1) - np.linalg.norm(G[:, 8] - G[:, 4], axis=-1)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', required=True, choices=('hamer', 'wilor'))
    ap.add_argument('--rows-dir', required=True)
    a = ap.parse_args()
    rows_dir = os.path.abspath(a.rows_dir)
    assert not rows_dir.startswith(os.path.abspath(ROOT) + os.sep), 'the rebuilt rows go outside the project'
    out = f'{OUT}/size_swap_hand__{a.tracker}.json'
    assert not os.path.exists(out), 'output exists: never rewritten'
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(rows_dir, exist_ok=True)
    t0 = time.time()
    mano = Mano()
    A = C18.arms(a.tracker)
    arms = ['std', 'ours'] + C18.blend_arms()
    res = {'item': 'development look: stored updates rebuilt with the original tracker\'s hand size', 'tracker': a.tracker,
           'note': 'people already seen by earlier tests; for choosing a design, not evidence', 'cells': {}, 'checks': {}}
    for cell in CELLS:
        z16 = np.load(E16.rows_path(cell, a.tracker), allow_pickle=False)
        z18 = np.load(C18.rows_path(cell, a.tracker), allow_pickle=False)
        h16, h18 = [str(h) for h in z16['heads']], [str(h) for h in z18['heads']]
        assert np.array_equal(z16['ids'], z18['ids']) and h16[0] == 'f0' and h18[0] == 'f0'
        G = z16['J_gt'].astype(np.float64)
        ok = np.isfinite(G).all((1, 2))
        R0, B0, J0 = z16['ROT'][0], z16['BETAS'][0], z16['J'][0].astype(np.float64)

        def get(h):
            z, i = (z16, h16.index(h)) if h in h16 else (z18, h18.index(h))
            return z['J'][i].astype(np.float64), z['ROT'][i], z['BETAS'][i]

        own = mano.joints(R0, B0)
        worst = float(np.abs(own - (J0 - J0[:, :1])).max())
        cellres = {'frames': int(ok.sum()), 'original': measures(J0[ok], G[ok]), 'arms': {}}
        solve_heads, solve_J, solve_R = ['f0'], [z16['J'][0]], [R0]
        for arm in arms:
            per = {'stored': [], 'original_size': []}
            for k, h in enumerate(A[arm]):
                J, R, B = get(h)
                worst = max(worst, float(np.abs(mano.joints(R, B) - (J - J[:, :1])).max()))
                Js = J[:, :1] + mano.joints(R, B0)
                per['stored'].append(measures(J[ok], G[ok]))
                per['original_size'].append(measures(Js[ok], G[ok]))
                if arm in SOLVE[a.tracker] and k < SOLVE_SEEDS:
                    solve_heads.append(f'size:{h}')
                    solve_J.append(Js.astype(np.float32))
                    solve_R.append(R)
            cellres['arms'][arm] = {kind: {m: float(np.mean([p[m] for p in v])) for m in v[0]} for kind, v in per.items()}
        res['cells'][cell] = cellres
        res['checks'][cell] = {'rebuild_of_every_version_from_its_own_shape_max_abs_mm': worst}
        assert worst < 0.05, ('the rebuild does not reproduce the stored joints', cell, worst)
        with open(f'{rows_dir}/{cell}__{a.tracker}29.npz', 'xb') as f:
            np.savez(f, heads=np.array(solve_heads), ids=z16['ids'], J=np.stack(solve_J), ROT=np.stack(solve_R), J_gt=z16['J_gt'], ROT_gt=z16['ROT_gt'])
        print(time.strftime('%H:%M:%S'), cell, 'rebuild check', worst, 'mm', flush=True)
    res.update(seconds=round(time.time() - t0, 1), written_kst=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(out, 'x') as f:
        json.dump(res, f, indent=1)
    os.chmod(out, 0o444)
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
