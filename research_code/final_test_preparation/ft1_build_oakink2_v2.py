"""
ft1_build_oakink2_v2.py -- FT1, CPU, hamer_venv (python -I -B): the second build of the OakInk2 test folder,
oakink2_new9_v2.  It replaces oakink2_new9 (first build, 23 Dec 2026 14:40), which had no hidden-hand rule: 54 frames
drawn at random from it showed the right hand completely hidden behind an object in roughly 7 or 8 of them.
Images and labels only: no tracker runs here and no result is read.

What changes against the first build: one more eligibility rule.  A camera frame is eligible only if its visible share
is at least MIN_VISIBLE.  The visible share is the measure of ft1_visible_oakink2.py: the share of the right hand's 778
labelled surface points that the camera can see past OakInk2's labelled objects and the labelled left hand.
MIN_VISIBLE was fixed in a dated note (docs/method_paper/designs/HA1_dev_notes_2026-12-23.md, section added 14:54) while
the measure was still running on the 18 recordings: no count of it had been read and no tracker had run on any OakInk2
image.  The aim of the low bar is to drop frames with next to no picture of the hand, not ordinary grasp occlusion.
The visible share is stored for every frame, so the final-test rules can declare beforehand a reading split at SPLIT_AT.
Everything else is the first build's: the same 18 recordings, the same other eligibility rules, the same draw rule and
seed, the same crop, label fields and checks.  The first builder ft1_build_oakink2.py is imported as a library and is
pinned by this build's plan.  If a person has fewer than FRAMES_PER_PERSON eligible frames, all are taken.
Not caught by the rule (stated in build.json): the person's own arms and body, and things OakInk2 does not track.
Check sheets (looked at by eye): frames drawn at random per person, not evenly from the sorted list (that showed mostly
the starts and ends of recordings in the first build), each with its camera and visible share; a second pair of sheets
shows drawn frames whose visible share is below SPLIT_AT.  Each sheet exists plain and with the labelled joints drawn.

Stages
  trial   --trial-dir <new folder outside the project>: the build code on the first TRIAL_PEOPLE people only, written to
          that folder, to test the code before the real build.  Needs no plan and writes nothing in the project.
  plan    writes outputs/ft1_oakink2_plan_v2.json once: pins the scripts, the visibility files and the rule.
  build   writes runs/ft1/data/oakink2_new9_v2/{rgb/<i:06d>.jpg, frames.txt, labels.npz, check_sheet*.png, build.json}
          once.
Nothing about a person's hand size is printed or recorded here.
No comment follows code on the same line.
"""
import argparse
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C
import ft1_build_oakink2 as B1
import ra1_common as C1

CELL2 = 'oakink2_new9_v2'
PLAN2 = f'{C.ROOT}/outputs/ft1_oakink2_plan_v2.json'
VIS = f'{C.SRC}/visible'
SUMMARY = f'{C.SRC}/oakink2_visible.json'
MIN_VISIBLE = 0.25
SPLIT_AT = 0.5
MIN_PER_PERSON = 500
SHEET_SEED = C.SEED + 1
SHEET_PER_PERSON = 12
LOW_PER_PERSON = 6
TRIAL_PEOPLE = 2
PINNED = ('ft1_common.py', 'ft1_build_oakink2.py', 'ft1_visible_oakink2.py', 'ft1_build_oakink2_v2.py', 'ha1_size_swap.py',
          'gs1_common.py', 'ra1_common.py')
CAM_SHORT = {'allocentric_top': 'top', 'allocentric_left': 'left', 'allocentric_right': 'right', 'egocentric': 'head'}
NOT_CAUGHT = ('the person\'s own arms and body (OakInk2 gives body pose numbers, but the body model file they need is '
              'licence-gated and not on this server) and things OakInk2 does not track (tripods, blocks on the table)')
RULE_TEXT = (f'a camera frame is eligible only if its visible share is at least {MIN_VISIBLE}; visible share = the share of the right '
             'hand\'s 778 labelled surface points that fall inside the image with no labelled object or labelled left-hand surface '
             'more than 0.01 m in front of them (ft1_visible_oakink2.py); the hand hiding its own fingers does not count as hidden')


def load_visible_summary():
    assert os.path.exists(SUMMARY), 'the visibility summary is missing: run ft1_visible_oakink2.py --stage run first'
    assert C.is_readonly(SUMMARY), 'the visibility summary is writable'
    return C.sha256_file(SUMMARY), json.load(open(SUMMARY))


def load_visible(seq, fid, files_sha):
    p = f'{VIS}/{seq}.npz'
    assert C.is_readonly(p), ('a visibility file is writable', seq)
    assert C.sha256_file(p) == files_sha[seq], ('a visibility file differs from the summary', seq)
    with np.load(p) as z:
        assert np.array_equal(z['fid'], fid), ('a visibility file lists other frames than the label file', seq)
        return {cam: np.asarray(z[f'share__{cam}'], np.float64) for cam in C.CAMS}


def check_plan2():
    assert os.path.exists(PLAN2), 'the plan of the second build is missing'
    assert C.is_readonly(PLAN2), 'the plan of the second build is writable'
    plan = json.load(open(PLAN2))
    assert sorted(plan['scripts']) == sorted(PINNED), 'the plan pins another list of scripts'
    for n, s in plan['scripts'].items():
        assert C.sha256_file(f'{C.SCRIPTS}/{n}') == s, ('a pinned script changed after the plan', n)
    assert plan['constants']['min_visible'] == MIN_VISIBLE and plan['cell'] == CELL2, 'the plan states another rule'
    return C.sha256_file(PLAN2), plan


def candidates2(L, idx, share):
    """The first build's candidates, in its order, that also pass the hidden-hand rule."""
    cand, missing = B1.candidates(L, idx)
    kept, hidden = [], {cam: 0 for cam in C.CAMS}
    for x in cand:
        v = float(share[x[2]][x[3]])
        assert np.isfinite(v), ('an eligible camera frame has no visibility value', x[0], x[2], x[3])
        if v >= MIN_VISIBLE:
            kept.append(x + (v,))
        else:
            hidden[x[2]] += 1
    return kept, missing, hidden, len(cand)


def stage_plan():
    assert not os.path.exists(PLAN2), 'the plan of the second build exists: never rewritten'
    sel_sha, sel = C.load_selection()
    assert C.is_readonly(B1.CHOSEN), 'the record of chosen recordings is writable'
    vis_sha, vis = load_visible_summary()
    chosen = json.load(open(B1.CHOSEN))['chosen']
    seqs = sorted(s for p in chosen for s in chosen[p])
    assert sorted(vis['files_sha256']) == seqs, 'the visibility summary covers other recordings than the chosen ones'
    for n in PINNED:
        assert not n.startswith('ft1_') or C.is_readonly(f'{C.SCRIPTS}/{n}'), ('a script to be pinned is writable', n)
    assert vis['script_sha256'] == C.sha256_file(f'{C.SCRIPTS}/ft1_visible_oakink2.py'), 'the visibility script changed after its run'
    first_plan_sha = C.sha256_file(C.PLAN)
    rec = {'item': 'FT1', 'what': 'plan of the second build of the OakInk2 test folder: images and labels only, no tracker',
           'cell': CELL2, 'replaces': {'cell': C.CELL, 'plan_sha256': first_plan_sha,
                                       'why': 'the first build had no hidden-hand rule; 54 frames drawn at random from it showed the right hand completely hidden behind an object in roughly 7 or 8 of them'},
           'selection_sha256': sel_sha, 'chosen_sha256': C.sha256_file(B1.CHOSEN), 'visible_summary_sha256': vis_sha,
           'visible_files_sha256': vis['files_sha256'],
           'scripts': {n: C.sha256_file(f'{C.SCRIPTS}/{n}') for n in PINNED},
           'constants': {'seed': C.SEED, 'frames_per_person': C.FRAMES_PER_PERSON, 'min_side_px': B1.MIN_SIDE_PX, 'min_visible': MIN_VISIBLE,
                         'split_at': SPLIT_AT, 'visible_margin_m': vis['margin_m'], 'min_per_person': MIN_PER_PERSON, 'image': [C.W, C.H],
                         'cameras': list(C.CAMS), 'crop_pad': C1.CROP_PAD, 'crop_size': C1.CROP_SIZE, 'tol_mm': B1.TOL_MM,
                         'sheet_seed': SHEET_SEED, 'sheet_per_person': SHEET_PER_PERSON, 'low_sheet_per_person': LOW_PER_PERSON},
           'rules': {
               'true_hand': 'as the first build: the trackers own hand arithmetic on the labelled rotations and shape numbers of OakInk2; world position = wrist-relative joints + labelled wrist position',
               'eligible': 'the first build rules (a frame of frame_id_list with a finite right-hand label, all 21 joints in front of the camera and inside the image, a crop square of at least min_side_px, its image present in the video file) and the hidden-hand rule',
               'hidden_hand': RULE_TEXT,
               'when_fixed': 'min_visible was fixed in a dated note (HA1_dev_notes_2026-12-23.md, section added 14:54 on 23 Dec 2026) while the measure was still running on the 18 recordings; the only values seen before were those on three trial sheets of 18 frames each; no tracker had run on any OakInk2 image',
               'not_caught': NOT_CAUGHT,
               'recordings': 'the 18 recordings chosen for the first build are kept as they are, whatever their count under the new rule',
               'draw': 'as the first build: per person, candidates sorted by (recording, camera serial, frame); one RandomState(seed) walked through the people in sorted order; choice(n, min(n, frames_per_person), replace=False), sorted',
               'crop': 'ra1_common.crop_gt on the 21 projected joints, JPEG quality 95, as every other test folder',
               'stored': 'the label fields of the first build and visible_share per frame, for a reading split at split_at that the final-test rules declare beforehand',
               'checks': 'as the first build; the check sheets show frames drawn at random per person with a separate seed, and drawn frames with a visible share below split_at; they are looked at by eye and the leftover hidden hands are counted'},
           'read_before_this_plan': 'the label files of the 18 chosen recordings; the images of the first build (its check sheet and 54 random frames, which showed the flaw); three trial sheets of the visibility measure; the counts of the visibility measure on the 18 recordings; the check sheets of a trial of this build code on the first two people (36 frames); no tracker was run on any OakInk2 image and no hand size of a person was printed',
           'not_done_here': 'no tracker version is run and no result is read; the rules and predictions of the final test are written and approved by the owner first',
           'facts_the_rules_must_state': list(sel['facts_the_rules_must_state']) + [
               'hands are small in the three fixed cameras (crop squares near 110 to 140 px) and large in the head camera (near 300 px)',
               'frames in which less than a quarter of the hand surface is in view past the labelled objects and the left hand are left out; arms, body and untracked things can still hide the hand',
               'in frames with a low visible share, nearly all from the left-side camera, the object or the left hand is in front of the right hand, and the left hand can be the more prominent hand in the crop',
               'many frames show an open hand that holds nothing: resting flat on the table between actions, or held out in the air at the start and end of a recording',
               'some objects are see-through (glass); the visible share counts a hand behind them as hidden'],
           'written': C.now_stamps()}
    C.write_json_once(PLAN2, rec)
    C.log('plan written', PLAN2, C.sha256_file(PLAN2)[:16])
    return 0


def tile(rgb_dir, i, uv, box, text, with_joints):
    from PIL import Image, ImageDraw
    im = Image.open(f'{rgb_dir}/{i:06d}.jpg').convert('RGB')
    if with_joints:
        im = B1.draw_skeleton(im, uv, box)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 92, 13], fill=(0, 0, 0))
    dr.text((3, 1), text, fill=(255, 255, 0))
    return im


def sheets(d, rgb_dir, people, subj, cams, share, uv, boxes, trial):
    from PIL import Image
    rs = np.random.RandomState(SHEET_SEED)
    shown = {}
    for name, per, mask in (('check_sheet', SHEET_PER_PERSON, np.ones(len(subj), bool)), ('check_sheet_low_visible', LOW_PER_PERSON, share < SPLIT_AT)):
        rows = []
        for p in people:
            mine = np.flatnonzero((subj == p) & mask)
            rows.append(np.sort(rs.choice(mine, min(len(mine), per), replace=False)) if len(mine) else mine)
        shown[name] = [int(i) for r in rows for i in r]
        for suffix, with_joints in (('', True), ('_plain', False)):
            sheet = Image.new('RGB', (per * 224, len(people) * 224), (255, 255, 255))
            for y, r in enumerate(rows):
                for x, i in enumerate(r):
                    sheet.paste(tile(rgb_dir, int(i), uv[i], boxes[i, :3], f'{CAM_SHORT[str(cams[i])]} {share[i]:.2f}', with_joints), (x * 224, y * 224))
            out = f'{d}/{name}{suffix}.png' if trial else C.allowed_write(f'{d}/{name}{suffix}.png')
            assert not os.path.exists(out), ('output exists: never rewritten', out)
            sheet.save(out)
            os.chmod(out, 0o444)
    return shown


def stage_build(trial_dir=None):
    t0 = time.time()
    trial = trial_dir is not None
    sel_sha, sel = C.load_selection()
    assert C.is_readonly(B1.CHOSEN), 'the record of chosen recordings is writable'
    chosen_sha, chosen = C.sha256_file(B1.CHOSEN), json.load(open(B1.CHOSEN))['chosen']
    vis_sha, vis = load_visible_summary()
    if trial:
        d = os.path.abspath(trial_dir)
        assert not d.startswith(os.path.dirname(C.ROOT) + os.sep), 'the trial folder must be outside the project'
        assert not os.path.exists(d), 'the trial folder exists: give a new one'
        plan_sha, plan = None, {'replaces': 'trial of the build code', 'facts_the_rules_must_state': []}
        people = sel['people'][:TRIAL_PEOPLE]
    else:
        d = f'{C.DATA}/{CELL2}'
        assert not os.path.exists(d), 'output exists: never rewritten'
        plan_sha, plan = check_plan2()
        assert plan['selection_sha256'] == sel_sha and plan['chosen_sha256'] == chosen_sha, 'the plan names another selection'
        assert plan['visible_summary_sha256'] == vis_sha and plan['visible_files_sha256'] == vis['files_sha256'], 'the plan names other visibility files'
        people = sel['people']
    known = {e['seq']: e for p in people for e in sel['first'][p]}
    rs = np.random.RandomState(C.SEED)
    rows, per_rec, checks, eligible, eligible_first, removed = [], {}, {}, {}, {}, {}
    for p in people:
        cand = []
        eligible_first[p], removed[p] = 0, {cam: 0 for cam in C.CAMS}
        for seq in sorted(chosen[p]):
            path = C.raw_path('data', seq)
            assert os.path.getsize(path) == known[seq]['video']['bytes'], ('a video file has another size than the public list', seq)
            L = B1.read_labels(seq)
            ch = B1.label_checks(L)
            B1.assert_checks(ch, seq)
            checks[seq] = ch
            idx = B1.tar_index(seq)
            share = load_visible(seq, L['fid'], vis['files_sha256'])
            c, missing, hidden, n_first = candidates2(L, idx, share)
            per_rec[seq] = {'person': p, 'eligible_camera_frames': len(c), 'eligible_by_the_first_build_rules': n_first,
                            'removed_by_the_hidden_hand_rule': hidden, 'label_eligible_without_image': missing,
                            'per_camera': {cam: L['cams'][cam]['counts'] for cam in C.CAMS}}
            eligible_first[p] += n_first
            for cam in C.CAMS:
                removed[p][cam] += hidden[cam]
            cand += [(x, L) for x in c]
        eligible[p] = len(cand)
        assert eligible[p] >= MIN_PER_PERSON, ('a person has too few eligible frames under the hidden-hand rule', p, eligible[p])
        pick = np.sort(rs.choice(len(cand), min(len(cand), C.FRAMES_PER_PERSON), replace=False))
        for i in pick:
            (seq, s, cam, k, (off, size), v), L = cand[i]
            cc = L['cams'][cam]
            Rc = L['R'][k].copy()
            Rc[0] = cc['E'][k][:3, :3] @ L['R'][k][0]
            rows.append({'person': p, 'seq': seq, 'serial': s, 'cam': cam, 'frame': int(L['fid'][k]), 'off': off, 'size': size,
                         'jc': cc['jc'][k], 'uv': cc['uv'][k], 'rot': Rc, 'betas': L['betas'][k], 'share': v})
        C.log(p, 'eligible by the first rules', eligible_first[p], 'after the hidden-hand rule', eligible[p], 'drawn', len(pick), f'{time.time() - t0:.0f}s')
    N = len(rows)
    J = np.stack([r['jc'] for r in rows])
    uv = np.stack([r['uv'] for r in rows])
    rot = np.stack([r['rot'] for r in rows])
    betas = np.stack([r['betas'] for r in rows])
    share = np.array([r['share'] for r in rows], np.float64)
    j3 = B1.hand()[0].joints(rot, betas)
    d_final = float(np.abs(j3 - (J - J[:, :1]) * 1000.0).max())
    assert d_final <= B1.TOL_MM, ('the stored rotations and shape numbers do not rebuild the stored joints', d_final)
    assert ((uv[..., 0] >= 0) & (uv[..., 0] < C.W) & (uv[..., 1] >= 0) & (uv[..., 1] < C.H)).all() and (J[..., 2] > 0).all(), 'a drawn frame is not eligible'
    assert (share >= MIN_VISIBLE).all() and (share <= 1.0).all(), 'a drawn frame breaks the hidden-hand rule'
    keys = [(r['seq'], r['serial'], r['frame']) for r in rows]
    assert len(set(keys)) == N, 'a camera frame was drawn twice'
    rgb_dir = f'{d}/rgb'
    os.makedirs(rgb_dir if trial else C.allowed_write(rgb_dir), exist_ok=True)
    jobs = [(i, C.raw_path('data', r['seq']), r['off'], r['size'], uv[i], rgb_dir) for i, r in enumerate(rows)]
    with mp.Pool(B1.WORKERS) as pool:
        boxes = np.array(pool.map(B1._crop, jobs, chunksize=32), np.float64)
    assert float(boxes[:, 2].min()) >= B1.MIN_SIDE_PX - 1e-6, 'a crop square is smaller than the rule allows'
    subj = np.array([r['person'] for r in rows])
    seqs = np.array([r['seq'] for r in rows])
    short = np.array([r['seq'].split('++seq__')[1][:10] for r in rows])
    cams = np.array([r['cam'] for r in rows])
    labels = {'joints3d_mm': j3.astype(np.float32), 'rotations': rot.astype(np.float32), 'betas': betas.astype(np.float32),
              'subject': subj, 'sequence': seqs, 'serial': np.array([r['serial'] for r in rows]), 'camera': cams,
              'frame': np.array([r['frame'] for r in rows], np.int32), 'cluster': np.array([f'{a_}/{b_}' for a_, b_ in zip(subj, short)]),
              'joints_cam_m': J.astype(np.float32), 'j2_full_image': uv.astype(np.float32), 'crop_lts': boxes[:, :3].astype(np.float32),
              'outside': boxes[:, 3].astype(np.float32), 'visible_share': share.astype(np.float32)}
    assert all(np.isfinite(v).all() for v in labels.values() if v.dtype.kind == 'f'), 'a label array holds a value that is not finite'
    if trial:
        np.savez(f'{d}/labels.npz', **labels)
    else:
        C.save_npz_once(f'{d}/labels.npz', **labels)
    with open(f'{d}/frames.txt' if trial else C.allowed_write(f'{d}/frames.txt'), 'x') as f:
        f.write(''.join(f"{r['seq']}/{r['serial']}/{r['frame']:06d}\n" for r in rows))
    os.chmod(f'{d}/frames.txt', 0o444)
    shown = sheets(d, rgb_dir, people, subj, cams, share, uv, boxes, trial)
    per_cluster = {}
    for c in labels['cluster']:
        per_cluster[str(c)] = per_cluster.get(str(c), 0) + 1
    rec = {'cell': CELL2, 'item': 'FT1', 'replaces': plan['replaces'], 'plan_sha256': plan_sha, 'selection_sha256': sel_sha, 'chosen_sha256': chosen_sha,
           'visible_summary_sha256': vis_sha, 'frames': N, 'people': people,
           'eligible_by_the_first_build_rules_per_person': eligible_first, 'removed_by_the_hidden_hand_rule_per_person': removed,
           'eligible_per_person': eligible, 'frames_per_person': {p: int((subj == p).sum()) for p in people},
           'frames_per_cluster': per_cluster, 'frames_per_camera': {c: int((cams == c).sum()) for c in C.CAMS}, 'recordings': per_rec,
           'seed': C.SEED, 'per_person': C.FRAMES_PER_PERSON, 'min_side_px': B1.MIN_SIDE_PX,
           'hidden_hand_rule': RULE_TEXT, 'min_visible': MIN_VISIBLE, 'not_caught_by_the_rule': NOT_CAUGHT,
           'visible_share_of_drawn_frames': {
               'p5_p25_p50': [float(x) for x in np.percentile(share, [5, 25, 50])], 'below_split': int((share < SPLIT_AT).sum()), 'split_at': SPLIT_AT,
               'below_split_per_camera': {c: int(((cams == c) & (share < SPLIT_AT)).sum()) for c in C.CAMS},
               'below_split_per_person': {p: int(((subj == p) & (share < SPLIT_AT)).sum()) for p in people}},
           'check_sheets': {'seed': SHEET_SEED, 'frames_shown': shown,
                            'note': 'one row per person in the order of people; each sheet exists with the labelled joints drawn and plain'},
           'checks': {'per_recording': checks, 'stored_rotations_rebuild_stored_joints_max_mm': d_final, 'tol_mm': B1.TOL_MM},
           'crop': {'pad': C1.CROP_PAD, 'size': C1.CROP_SIZE, 'side_px_p5_p50_p95': [float(x) for x in np.percentile(boxes[:, 2], [5, 50, 95])],
                    'outside_share_max': float(boxes[:, 3].max()), 'outside_share_mean': float(boxes[:, 3].mean())},
           'sources': {s: {'video': known[s]['video'], 'labels': known[s]['labels']} for p in people for s in sorted(chosen[p])},
           'labels_sha256': C.sha256_file(f'{d}/labels.npz'), 'frames_sha256': C.sha256_file(f'{d}/frames.txt'), 'licence': C.LICENCE,
           'facts_the_rules_must_state': plan['facts_the_rules_must_state'], 'hand_model_sha256': B1.hand()[1].sha256,
           'script_sha256': C.sha256_file(os.path.realpath(__file__)), 'seconds': round(time.time() - t0, 1), 'written': C.now_stamps()}
    if trial:
        txt = json.dumps(rec, indent=1, default=C.json_default)
        C.assert_clean_words(json.loads(txt))
        with open(f'{d}/build.json', 'x') as f:
            f.write(txt)
    else:
        C.write_json_once(f'{d}/build.json', rec)
    C.log('TRIAL of' if trial else 'built', CELL2, N, 'frames ->', d, f"{rec['seconds']}s")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('trial', 'plan', 'build'))
    ap.add_argument('--trial-dir', default=None)
    a = ap.parse_args()
    if a.stage == 'plan':
        return stage_plan()
    if a.stage == 'trial':
        assert a.trial_dir, 'the trial stage needs --trial-dir'
        return stage_build(a.trial_dir)
    return stage_build()


if __name__ == '__main__':
    sys.exit(main())
