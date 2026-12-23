"""
ha1_robot_error.py -- development reading for the goal the owner set on 23 Dec 2026: robot error of rebuilt hands
(ha1_size_swap.py, ha1_size_sources.py) against the TRUE hand's commands, beside the original and the stored updates.

Reads <rows-dir>/<cell>__<tracker><tag>__robot.npz (solved by ra29_robot.py --dev on the rebuilt rows; its last row is
the true hand's commands) and the stored commands of the same test set (RA16 / RA18 robot rows).
Robot error = the scorers' formula (ra9_score.x_cell, 'err'): per robot the mean over joints of |q - q_true| in degrees,
mean over the three robots, then mean over the frames where every row used is finite.  Both modes:
  pos  commands from fingertip positions (depends on hand size);   rot  commands from joint rotations (does not).
Controls: the fresh solve of the original and of the true hand must repeat the stored commands.
Beside each mean: the difference to the original with a 95% interval (people drawn with replacement, then videos within
each drawn person, 2000 draws) and the per-person differences.
Writes runs/ha1/dev/<name>__<tracker>.json once.  external/rt_env, python -I -B, from HANDPOSE_ROOT (source env.sh).
DEVELOPMENT on people already seen by earlier tests: for choosing a design, not evidence for the paper.
"""
import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ra16_common as C16
import ra16_eval_common as E16
import ra18_common as C18

ROOT = C16.ROOT
OUT = f'{ROOT}/runs/ha1/dev'
CELLS = ('hocap_test', 'hocap_fresh', 'dexycb_test6', 'arctic_fresh5')
MODES = ('pos', 'rot')
BOOT, SEED = 2000, 20261223


ARM_NAME = {'std': 'routine', 'ours': 'ours'}
ARM_OF = {}


def arm_of(head):
    """('kind', 'arm') of a rebuilt head '<kind>:<stored head>', or of a stored head (kind 'stored'); arms from RA18's list."""
    kind, rest = ('stored', head)
    for k in ('size', 'pavg', 'meas'):
        if head.startswith(k + ':'):
            kind, rest = k, head[len(k) + 1:]
    if rest == 'f0':
        return kind, 'original'
    return kind, ARM_OF[rest]


def stored_name(head):
    for k in ('size', 'pavg', 'meas'):
        if head.startswith(k + ':'):
            return head[len(k) + 1:]
    return head


def boot_diff(d, person, video, rng):
    """Mean of the per-frame difference d, with a people-then-videos interval."""
    people = sorted(set(person))
    vids = {p: sorted(set(video[person == p])) for p in people}
    sums = {(p, v): (float(d[(person == p) & (video == v)].sum()), int(((person == p) & (video == v)).sum())) for p in people for v in vids[p]}
    out = np.empty(BOOT)
    for b in range(BOOT):
        s = n = 0.0
        for p in rng.choice(people, len(people)):
            for v in rng.choice(vids[p], len(vids[p])):
                a, k = sums[(p, v)]
                s += a
                n += k
        out[b] = s / n
    lo, hi = np.percentile(out, [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', required=True, choices=('hamer', 'wilor'))
    ap.add_argument('--rows-dir', required=True)
    ap.add_argument('--tag', default='29')
    ap.add_argument('--name', default='size_swap_robot')
    ap.add_argument('--cells', default=','.join(CELLS))
    ap.add_argument('--look', action='store_true', help='print a short table and write nothing')
    a = ap.parse_args()
    out = f'{OUT}/{a.name}__{a.tracker}.json'
    assert a.look or not os.path.exists(out), 'output exists: never rewritten'
    rows_dir = os.path.abspath(a.rows_dir)
    rng = np.random.default_rng(SEED)
    for arm, hs in C18.arms(a.tracker).items():
        for h in hs:
            ARM_OF[h] = ARM_NAME.get(arm, arm)
    res = {'item': 'development reading: robot error against the true hand\'s commands, rebuilt hands beside the stored versions',
           'tracker': a.tracker, 'note': 'people already seen by earlier tests; for choosing a design, not evidence',
           'robot_error': 'deg; mean over joints, the three robots and frames', 'interval': 'people then videos, 2000 draws', 'cells': {}, 'checks': {}}
    for cell in a.cells.split(','):
        dev = np.load(f'{rows_dir}/{cell}__{a.tracker}{a.tag}__robot.npz', allow_pickle=False)
        dvr = np.load(f'{rows_dir}/{cell}__{a.tracker}{a.tag}.npz', allow_pickle=False)
        s16 = np.load(E16.robot_path(cell, a.tracker), allow_pickle=False)
        r16 = np.load(E16.rows_path(cell, a.tracker), allow_pickle=False)
        s18 = np.load(C18.rows_path(cell, a.tracker)[:-4] + '__robot.npz', allow_pickle=False)
        r18 = np.load(C18.rows_path(cell, a.tracker), allow_pickle=False)
        assert np.array_equal(dvr['ids'], r16['ids']) and np.array_equal(dvr['ids'], r18['ids']), 'frames differ'
        hd = [str(h) for h in dev['heads']]
        h16, h18 = [str(h) for h in s16['heads']], [str(h) for h in s18['heads']]
        assert hd[0] == 'f0' and hd[-1] == 'ground_truth' and h16[-1] == 'ground_truth' and h16[0] == 'f0'
        robots = sorted(k[len('q_pos__'):] for k in dev.files if k.startswith('q_pos__'))
        assert len(robots) == 3, robots
        rebuilt = hd[1:-1]
        stored = sorted({stored_name(h) for h in rebuilt} - {'f0'})

        def srow(h, key):
            return s16[key][h16.index(h)] if h in h16 else s18[key][h18.index(h)]

        fin = np.ones(dev['q_pos__' + robots[0]].shape[1], bool)
        ctl = {'original_max_abs_deg': 0.0, 'true_hand_max_abs_deg': 0.0}
        for m in MODES:
            for rb in robots:
                key = f'q_{m}__{rb}'
                fin &= np.isfinite(dev[key]).all(-1).all(0)
                for h in stored:
                    fin &= np.isfinite(srow(h, key)).all(-1)
        for m in MODES:
            for rb in robots:
                key = f'q_{m}__{rb}'
                ctl['original_max_abs_deg'] = max(ctl['original_max_abs_deg'], float(np.abs(np.degrees(dev[key][0][fin]) - np.degrees(s16[key][0][fin])).max()))
                ctl['true_hand_max_abs_deg'] = max(ctl['true_hand_max_abs_deg'], float(np.abs(np.degrees(dev[key][-1][fin]) - np.degrees(s16[key][-1][fin])).max()))
        lab = np.load(E16.labels_path(cell), allow_pickle=False)
        person = np.asarray(lab['subject']).astype(str)[dvr['ids']][fin]
        video = np.asarray(lab['cluster']).astype(str)[dvr['ids']][fin]
        cellres = {'frames': int(fin.sum()), 'people': sorted(set(person)), 'videos': len(set(zip(person, video)))}
        for m in MODES:
            err = {}
            for rb in robots:
                key = f'q_{m}__{rb}'
                qt = np.degrees(dev[key][-1][fin].astype(np.float64))
                for h in ['f0'] + rebuilt:
                    q = np.degrees(dev[key][hd.index(h)][fin].astype(np.float64))
                    err[h] = err.get(h, 0.0) + np.abs(q - qt).mean(-1) / 3
                for h in stored:
                    q = np.degrees(srow(h, key)[fin].astype(np.float64))
                    err['stored:' + h] = err.get('stored:' + h, 0.0) + np.abs(q - qt).mean(-1) / 3
            groups = {}
            for h in rebuilt:
                groups.setdefault('%s %s' % arm_of(h), []).append(err[h])
            for h in stored:
                groups.setdefault('stored %s' % arm_of(h)[1], []).append(err['stored:' + h])
            e0 = err['f0']
            block = {'original': {'robot_error': float(e0.mean()), 'per_person': {p: float(e0[person == p].mean()) for p in sorted(set(person))}}}
            for g in sorted(groups):
                e = np.mean(groups[g], axis=0)
                block[g] = {'robot_error': float(e.mean()), 'versions': len(groups[g]), 'minus_original': boot_diff(e - e0, person, video, rng),
                            'per_person_minus_original': {p: float((e - e0)[person == p].mean()) for p in sorted(set(person))},
                            'share_of_frames_closer_than_original': float((e < e0).mean())}
            cellres[m] = block
        res['cells'][cell] = cellres
        res['checks'][cell] = ctl
        print(time.strftime('%H:%M:%S'), cell, ctl, flush=True)
    for cell, cr in res['cells'].items():
        for m in MODES:
            print(cell, m, 'original %.2f' % cr[m]['original']['robot_error'], '|', ' | '.join('%s %.2f (%+.2f, %+.2f to %+.2f)' % ((g, v['robot_error']) + tuple(v['minus_original'])) for g, v in cr[m].items() if g != 'original'), flush=True)
    if a.look:
        return
    res['written_kst'] = time.strftime('%Y-%m-%d %H:%M:%S')
    os.makedirs(OUT, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(res, f, indent=1)
    os.chmod(out, 0o444)
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
