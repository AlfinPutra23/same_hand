"""
ft1_build_oakink2.py -- FT1, CPU, hamer_venv (python -I -B): the OakInk2 test folder oakink2_new9 (nine people, a second
group not used to develop the same-hand update).  Images and labels only: no tracker runs here and no result is read.

Stages
  labels   reads the fetched label files of the first LOOKAHEAD recordings per person (selection order), counts the eligible
           right-hand camera frames and writes runs/ft1/src/oakink2_chosen.json once: per person the first PER_PERSON usable
           recordings (usable: the four cameras and at least MIN_ELIGIBLE eligible camera frames).
  dry      one chosen recording whose video file is already fetched: reads its file index, takes a few eligible frames and
           writes a trial check sheet to --trial-dir (outside the project).  Writes nothing in the project.
  build    after the plan (outputs/ft1_oakink2_plan.json) and all chosen video files: draws FRAMES_PER_PERSON frames per
           person, cuts the crops and writes runs/ft1/data/oakink2_new9/{rgb/<i:06d>.jpg, frames.txt, labels.npz,
           check_sheet.png, build.json} once.

Labels (OakInk2's own, opened with the restricted reader of ft1_common): per frame the right hand's 16 joint rotations as
quaternions (real part first; the root, then MANO's 15 finger joints; absolute rotations, a flat hand is the identity), 10
shape numbers and the wrist position in the world frame; per camera and frame the world-to-camera matrix and the intrinsics.
True hand: the trackers' own hand arithmetic (ha1_size_swap.Mano: 16 joints from the shaped rest hand, 5 fingertip points
of the posed surface as HaMeR's wrapper takes them, OpenPose order) on those rotations and shape numbers; world position =
wrist-relative joints + the wrist position (OakInk2's toolkit centres the hand on the wrist, then adds the position; the
October reader bp_oakink2_build.py used the same reading and its projections were checked then).
Eligible camera frame (as the ARCTIC folders; OakInk2 has no hand masks, so there is NO hidden-hand rule): a frame of
frame_id_list with a finite right-hand label, all 21 joints in front of the camera and inside the 848 x 480 image, a crop
square of at least MIN_SIDE_PX pixels (at most a 3.5-fold enlargement to 224 px), and its image present in the video file.
Draw: per person, candidates sorted by (recording, camera serial, frame); one RandomState(SEED) walked through the people
in sorted order; choice(n, min(n, FRAMES_PER_PERSON), replace=False), sorted.
Crop: ra1_common.crop_gt on the 21 projected joints (square around the joints, pad 1.8, zeros outside, BILINEAR to
224 px), JPEG quality 95, as every other test folder.
Label fields as the HO-Cap folders: joints3d_mm (camera frame, wrist-relative, mm), rotations (16, 3, 3) = [camera
rotation x root rotation, 15 finger rotations], betas, subject, sequence, serial, camera, frame, cluster =
person/recording, joints_cam_m, j2_full_image, crop_lts, outside.
Checks before anything is written: two hand arithmetics agree (ha1_size_swap.Mano against the October reader's full-surface
arithmetic); the camera-frame rotations rebuild the camera-frame joints; every rotation is a proper rotation; the draw rule
re-run reproduces the selection record.  The check sheet (projected joints drawn on the crops) is looked at by eye.
Nothing about a person's hand size is printed or recorded here.
No comment follows code on the same line.
"""
import argparse
import io
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C
import ra1_common as C1
import gs1_common as G1
import ha1_size_swap as S

CHOSEN = f'{C.SRC}/oakink2_chosen.json'
MIN_SIDE_PX = 64.0
TIPS_MANOTORCH = [745, 317, 444, 556, 673]
TOL_MM = 0.001
CHECK_STEP = 20
WORKERS = 6
_HAND = {}


def hand():
    if 'm' not in _HAND:
        _HAND['m'] = S.Mano()
        _HAND['g'] = G1.Mano()
    return _HAND['m'], _HAND['g']


def _np(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _get(d, fid):
    return d[fid] if fid in d else d[str(fid)]


def quat_to_R(q):
    """(..., 4) quaternions, real part first -> (..., 3, 3); normalised as manotorch does."""
    q = np.asarray(q, np.float64)
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / (q * q).sum(-1)
    R = np.stack([1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                  two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                  two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)], -1)
    return R.reshape(q.shape[:-1] + (3, 3))


def full_surface(R16, betas):
    """The October reader's arithmetic (bp_oakink2_build.mano_fk_R): posed 16 joints and the whole posed surface, metres."""
    g = hand()[1]
    n = len(R16)
    V = g.VT[None] + np.einsum('vci,ni->nvc', g.SD, betas)
    J = np.einsum('jv,nvc->njc', g.JR, V)
    V = V + np.einsum('vck,nk->nvc', g.PD, (R16[:, 1:] - np.eye(3)[None, None]).reshape(n, 135))
    Gl = np.zeros((n, 16, 4, 4))
    for j in range(16):
        T = np.zeros((n, 4, 4))
        T[:, 3, 3] = 1.0
        T[:, :3, :3] = R16[:, j]
        p = g.PAR[j]
        T[:, :3, 3] = J[:, j] if p < 0 else (J[:, j] - J[:, p])
        Gl[:, j] = T if p < 0 else Gl[:, p] @ T
    posed = Gl[:, :, :3, 3].copy()
    Jh = np.concatenate([J, np.zeros((n, 16, 1))], -1)[..., None]
    G = Gl.copy()
    G[..., :, 3:4] = G[..., :, 3:4] - Gl @ Jh
    Tv = np.einsum('vj,njab->nvab', g.W, G)
    Vh = np.concatenate([V, np.ones((n, 778, 1))], -1)
    Vp = np.einsum('nvab,nvb->nva', Tv, Vh)[..., :3]
    return posed, Vp


def read_labels(seq):
    a = C.restricted_load(C.raw_path('anno_preview', seq))
    assert tuple(a['cam_selection']) == C.CAMS, ('cameras differ', a['cam_selection'])
    serial_of = {str(v): str(k) for k, v in a['cam_def'].items()}
    assert sorted(serial_of) == sorted(C.CAMS), ('camera names differ', serial_of)
    fl = [int(f) for f in a['frame_id_list']]
    assert len(set(fl)) == len(fl) and fl == sorted(fl), 'frame_id_list is not sorted and unique'
    F = len(fl)
    Q, B, T = np.full((F, 16, 4), np.nan), np.full((F, 10), np.nan), np.full((F, 3), np.nan)
    rm = a['raw_mano']
    for k, fid in enumerate(fl):
        try:
            e = _get(rm, fid)
        except KeyError:
            continue
        if not all(e.get(n) is not None for n in ('rh__pose_coeffs', 'rh__betas', 'rh__tsl')):
            continue
        Q[k], B[k], T[k] = _np(e['rh__pose_coeffs']).reshape(16, 4), _np(e['rh__betas']).reshape(10), _np(e['rh__tsl']).reshape(3)
    good = np.isfinite(Q).all((1, 2)) & np.isfinite(B).all(1) & np.isfinite(T).all(1) & ((Q * Q).sum(-1) > 1e-12).all(1)
    R = np.full((F, 16, 3, 3), np.nan)
    R[good] = quat_to_R(Q[good])
    jrel = np.full((F, 21, 3), np.nan)
    jrel[good] = hand()[0].joints(R[good], B[good])
    out = {'seq': seq, 'fid': np.array(fl, np.int64), 'R': R, 'betas': B, 'tsl': T, 'good': good, 'jrel_mm': jrel,
           'serial': serial_of, 'quat_norm': np.sqrt((Q[good] * Q[good]).sum(-1)), 'cams': {}}
    for cam in C.CAMS:
        K = np.stack([np.asarray(_get(a['cam_intr'][cam], f), np.float64) for f in fl])
        E = np.stack([np.asarray(_get(a['cam_extr'][cam], f), np.float64) for f in fl])
        assert K.shape == (F, 3, 3) and E.shape == (F, 4, 4), (cam, K.shape, E.shape)
        jw = jrel / 1000.0 + T[:, None]
        jc = np.einsum('fij,fkj->fki', E[:, :3, :3], jw) + E[:, None, :3, 3]
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = np.stack([K[:, None, 0, 0] * jc[..., 0] / jc[..., 2] + K[:, None, 0, 2],
                           K[:, None, 1, 1] * jc[..., 1] / jc[..., 2] + K[:, None, 1, 2]], -1)
        front = good & np.nan_to_num(jc[..., 2], nan=-1.0).min(1).__gt__(0)
        u, v = np.nan_to_num(uv[..., 0], nan=-1.0), np.nan_to_num(uv[..., 1], nan=-1.0)
        inside = front & ((u >= 0) & (u < C.W) & (v >= 0) & (v < C.H)).all(1)
        side = np.maximum(np.maximum(u.max(1) - u.min(1), v.max(1) - v.min(1)) * C1.CROP_PAD, 1.0)
        ok = inside & (side >= MIN_SIDE_PX)
        out['cams'][cam] = {'K': K, 'E': E, 'jc': jc, 'uv': uv, 'side': side, 'ok': ok,
                            'counts': {'frames': F, 'no_label': int((~good).sum()), 'behind_camera': int((good & ~front).sum()),
                                       'outside_image': int((front & ~inside).sum()), 'too_small': int((inside & ~ok).sum()),
                                       'eligible': int(ok.sum())}}
    return out


def label_checks(L):
    """Convention checks on a sub-sample of the labelled frames of one recording; no person-level number."""
    idx = np.flatnonzero(L['good'])[::CHECK_STEP]
    R, B = L['R'][idx], L['betas'][idx]
    posed, Vp = full_surface(R, B)
    alt = np.concatenate([posed, Vp[:, S.TIP_VERTS]], 1)[:, S.ORDER]
    alt = (alt - alt[:, :1]) * 1000.0
    d_arith = float(np.abs(alt - L['jrel_mm'][idx]).max())
    tips_other = Vp[:, TIPS_MANOTORCH] - posed[:, :1]
    tips_ours = Vp[:, S.TIP_VERTS] - posed[:, :1]
    d_tipdef = np.linalg.norm(tips_other - tips_ours, axis=-1).mean(0) * 1000.0
    cam = C.CAMS[0]
    Rc = R.copy()
    Rc[:, 0] = np.einsum('fij,fjk->fik', L['cams'][cam]['E'][idx][:, :3, :3], R[:, 0])
    jc = L['cams'][cam]['jc'][idx]
    d_cam = float(np.abs(hand()[0].joints(Rc, B) - (jc - jc[:, :1]) * 1000.0).max())
    Rg = L['R'][L['good']]
    d_orth = float(np.abs(np.einsum('nkij,nklj->nkil', Rg, Rg) - np.eye(3)).max())
    det = np.linalg.det(Rg)
    Bg = L['betas'][L['good']]
    return {'checked_frames': int(len(idx)), 'two_arithmetics_max_mm': d_arith, 'camera_rotation_rebuild_max_mm': d_cam,
            'rotation_orthogonality_max': d_orth, 'rotation_det_range': [float(det.min()), float(det.max())],
            'quaternion_norm_range': [float(L['quat_norm'].min()), float(L['quat_norm'].max())],
            'shape_numbers_change_within_recording_max': float(np.abs(Bg - Bg[:1]).max()),
            'tip_point_definition_distance_mm': {'thumb_index_middle_ring_pinky': [float(x) for x in d_tipdef],
                                                 'note': 'OakInk2 toolkit tip points against the trackers tip points on the same hand'}}


def assert_checks(ch, seq):
    assert ch['two_arithmetics_max_mm'] <= TOL_MM, ('the two hand arithmetics differ', seq, ch['two_arithmetics_max_mm'])
    assert ch['camera_rotation_rebuild_max_mm'] <= TOL_MM, ('camera-frame rotations do not rebuild the joints', seq, ch['camera_rotation_rebuild_max_mm'])
    assert ch['rotation_orthogonality_max'] <= 1e-9, ('a rotation is not orthogonal', seq, ch['rotation_orthogonality_max'])
    assert abs(ch['rotation_det_range'][0] - 1.0) <= 1e-9 and abs(ch['rotation_det_range'][1] - 1.0) <= 1e-9, ('a rotation is a reflection', seq)


def side_summary(L):
    out = {}
    for cam in C.CAMS:
        c = L['cams'][cam]
        s = c['side'][c['ok']]
        out[cam] = [float(x) for x in np.percentile(s, [5, 50, 95])] if len(s) else None
    return out


def stage_labels():
    assert not os.path.exists(CHOSEN), 'the record of chosen recordings exists: never rewritten'
    sel_sha, sel = C.load_selection()
    lists = {k: json.load(open(f"{C.ROOT}/{v['path']}")) for k, v in sel['file_lists'].items()}
    people, order, _ = C.draw(lists['data'], lists['anno_preview'])
    assert people == sel['people'] and {p: [e['seq'] for e in order[p]] for p in people} == sel['order'], 'the draw rule no longer reproduces the selection'
    chosen, looked = {}, {}
    for p in people:
        chosen[p], looked[p] = [], []
        for e in sel['first'][p]:
            if len(chosen[p]) == C.PER_PERSON:
                break
            L = read_labels(e['seq'])
            ch = label_checks(L)
            assert_checks(ch, e['seq'])
            n = int(sum(L['cams'][c]['counts']['eligible'] for c in C.CAMS))
            usable = n >= C.MIN_ELIGIBLE
            looked[p].append({'seq': e['seq'], 'eligible_camera_frames': n, 'usable': bool(usable),
                              'per_camera': {c: L['cams'][c]['counts'] for c in C.CAMS},
                              'crop_side_px_p5_p50_p95_of_eligible': side_summary(L), 'checks': ch})
            if usable:
                chosen[p].append(e['seq'])
            C.log(p, e['seq'][-31:], 'frames', len(L['fid']), 'eligible', n, 'usable' if usable else 'NOT usable',
                  {c: L['cams'][c]['counts']['eligible'] for c in C.CAMS})
        assert len(chosen[p]) == C.PER_PERSON, ('fewer usable recordings than needed among the fetched label files', p, len(chosen[p]))
    rec = {'item': 'FT1', 'what': 'OakInk2 recordings chosen for the test folder oakink2_new9, from label files alone',
           'selection_sha256': sel_sha, 'rule': f'per person the first {C.PER_PERSON} recordings of the selection order that have the four cameras and at least {C.MIN_ELIGIBLE} eligible camera frames',
           'eligible': f'finite right-hand label, 21 joints in front of the camera and inside {C.W} x {C.H}, crop square of at least {MIN_SIDE_PX} px; no hidden-hand rule (no hand masks in OakInk2)',
           'chosen': chosen, 'looked_at': looked,
           'video_bytes': int(sum(e['video']['bytes'] for p in people for e in sel['first'][p] if e['seq'] in chosen[p])),
           'nothing_read': 'label files only; no video file was opened and no tracker was run before this record was written',
           'script_sha256': {n: C.sha256_file(f'{C.SCRIPTS}/{n}') for n in ('ft1_common.py', 'ft1_build_oakink2.py', 'ha1_size_swap.py', 'gs1_common.py', 'ra1_common.py')},
           'hand_model_sha256': hand()[1].sha256, 'written': C.now_stamps()}
    C.write_json_once(CHOSEN, rec)
    C.log('chosen', {p: [s[-31:-20] for s in chosen[p]] for p in people}, 'videos', round(rec['video_bytes'] / 1e9, 1), 'GB')
    return 0


def tar_index(seq):
    import tarfile
    idx = {}
    with tarfile.open(C.raw_path('data', seq), 'r:') as tf:
        for m in tf:
            if m.isfile():
                idx[m.name] = (int(m.offset_data), int(m.size))
    return idx


def candidates(L, idx):
    """Eligible camera frames whose image is in the video file, sorted by (camera serial, frame)."""
    seq, out, missing = L['seq'], [], 0
    for cam in sorted(C.CAMS, key=lambda c: L['serial'][c]):
        s = L['serial'][cam]
        for k in np.flatnonzero(L['cams'][cam]['ok']):
            name = f"{seq}/{s}/{int(L['fid'][k]):06d}.png"
            if name in idx:
                out.append((seq, s, cam, int(k), idx[name]))
            else:
                missing += 1
    return out, missing


def _crop(job):
    from PIL import Image
    i, path, off, size, uv, rgb_dir = job
    with open(path, 'rb') as f:
        f.seek(off)
        raw = f.read(size)
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    assert im.size == (C.W, C.H), ('an image is not 848 x 480', path, off, im.size)
    crop, (l, t, side, outside) = C1.crop_gt(im, uv)
    if rgb_dir is None:
        return l, t, side, outside, crop
    crop.save(f'{rgb_dir}/{i:06d}.jpg', quality=95)
    return l, t, side, outside


def draw_skeleton(im, uv, box):
    from PIL import ImageDraw
    l, t, side = box
    p = (uv - np.array([l, t])) * 224.0 / side
    dr = ImageDraw.Draw(im)
    for b0, b1 in S.BONES:
        dr.line([tuple(p[b0]), tuple(p[b1])], fill=(40, 200, 80), width=2)
    for q in p:
        dr.ellipse([q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2], fill=(230, 60, 40))
    return im


def stage_dry(trial_dir, seq):
    from PIL import Image
    a = os.path.abspath(trial_dir)
    assert not a.startswith(C.ROOT + os.sep) and not a.startswith(os.path.dirname(C.ROOT) + os.sep), 'the trial folder must be outside the project'
    chosen = json.load(open(CHOSEN))['chosen']
    seqs = [s for p in sorted(chosen) for s in chosen[p] if os.path.exists(C.raw_path('data', s))]
    assert seqs, 'no chosen video file is fetched yet'
    seq = seq or seqs[0]
    t0 = time.time()
    idx = tar_index(seq)
    names = sorted(idx)
    C.log('video file', seq[-31:], 'members', len(names), f'index {time.time() - t0:.1f}s', 'e.g.', [n[-28:] for n in names[:2]])
    L = read_labels(seq)
    cand, missing = candidates(L, idx)
    C.log('eligible camera frames', len(cand), 'label-eligible without an image', missing, 'per camera', {c: sum(1 for x in cand if x[2] == c) for c in C.CAMS})
    tiles = []
    for cam in C.CAMS:
        mine = [x for x in cand if x[2] == cam]
        for j in np.linspace(0, len(mine) - 1, 6).round().astype(int) if mine else []:
            _, s, _, k, (off, size) = mine[j]
            uv = L['cams'][cam]['uv'][k]
            l, t, side, outside, crop = _crop((0, C.raw_path('data', seq), off, size, uv, None))
            tiles.append(draw_skeleton(crop, uv, (l, t, side)))
    sheet = Image.new('RGB', (6 * 224, 4 * 224), (255, 255, 255))
    for n, im in enumerate(tiles):
        sheet.paste(im, ((n % 6) * 224, (n // 6) * 224))
    os.makedirs(a, exist_ok=True)
    out = f'{a}/dry_sheet_{seq[-31:-20]}.png'
    sheet.save(out)
    C.log('trial check sheet (rows: top, left, right, egocentric camera) ->', out)
    return 0


def stage_build():
    from PIL import Image
    t0 = time.time()
    d = f'{C.DATA}/{C.CELL}'
    assert not os.path.exists(f'{d}/build.json'), 'output exists: never rewritten'
    plan_sha, plan = C.check_plan()
    sel_sha, sel = C.load_selection()
    assert C.is_readonly(CHOSEN), 'the record of chosen recordings is writable'
    chosen_sha, chosen = C.sha256_file(CHOSEN), json.load(open(CHOSEN))['chosen']
    assert plan['selection_sha256'] == sel_sha and plan['chosen_sha256'] == chosen_sha, 'the plan names another selection'
    people = sel['people']
    known = {e['seq']: e for p in people for e in sel['first'][p]}
    rs = np.random.RandomState(C.SEED)
    rows, per_rec, checks, eligible = [], {}, {}, {}
    for p in people:
        cand = []
        for seq in sorted(chosen[p]):
            path = C.raw_path('data', seq)
            assert os.path.getsize(path) == known[seq]['video']['bytes'], ('a video file has another size than the public list', seq)
            L = read_labels(seq)
            ch = label_checks(L)
            assert_checks(ch, seq)
            checks[seq] = ch
            idx = tar_index(seq)
            c, missing = candidates(L, idx)
            per_rec[seq] = {'person': p, 'eligible_camera_frames': len(c), 'label_eligible_without_image': missing,
                            'per_camera': {cam: L['cams'][cam]['counts'] for cam in C.CAMS}}
            cand += [(x, L) for x in c]
        eligible[p] = len(cand)
        pick = np.sort(rs.choice(len(cand), min(len(cand), C.FRAMES_PER_PERSON), replace=False))
        for i in pick:
            (seq, s, cam, k, (off, size)), L = cand[i]
            cc = L['cams'][cam]
            Rc = L['R'][k].copy()
            Rc[0] = cc['E'][k][:3, :3] @ L['R'][k][0]
            rows.append({'person': p, 'seq': seq, 'serial': s, 'cam': cam, 'frame': int(L['fid'][k]), 'off': off, 'size': size,
                         'jc': cc['jc'][k], 'uv': cc['uv'][k], 'rot': Rc, 'betas': L['betas'][k]})
        C.log(p, 'eligible', eligible[p], 'drawn', len(pick), f'{time.time() - t0:.0f}s')
    N = len(rows)
    J = np.stack([r['jc'] for r in rows])
    uv = np.stack([r['uv'] for r in rows])
    rot = np.stack([r['rot'] for r in rows])
    betas = np.stack([r['betas'] for r in rows])
    j3 = hand()[0].joints(rot, betas)
    d_final = float(np.abs(j3 - (J - J[:, :1]) * 1000.0).max())
    assert d_final <= TOL_MM, ('the stored rotations and shape numbers do not rebuild the stored joints', d_final)
    assert ((uv[..., 0] >= 0) & (uv[..., 0] < C.W) & (uv[..., 1] >= 0) & (uv[..., 1] < C.H)).all() and (J[..., 2] > 0).all(), 'a drawn frame is not eligible'
    rgb_dir = f'{d}/rgb'
    os.makedirs(C.allowed_write(rgb_dir), exist_ok=True)
    jobs = [(i, C.raw_path('data', r['seq']), r['off'], r['size'], uv[i], rgb_dir) for i, r in enumerate(rows)]
    with mp.Pool(WORKERS) as pool:
        boxes = np.array(pool.map(_crop, jobs, chunksize=32), np.float64)
    assert float(boxes[:, 2].min()) >= MIN_SIDE_PX - 1e-6, 'a crop square is smaller than the rule allows'
    subj = np.array([r['person'] for r in rows])
    seqs = np.array([r['seq'] for r in rows])
    short = np.array([r['seq'].split('++seq__')[1][:10] for r in rows])
    labels = {'joints3d_mm': j3.astype(np.float32), 'rotations': rot.astype(np.float32), 'betas': betas.astype(np.float32),
              'subject': subj, 'sequence': seqs, 'serial': np.array([r['serial'] for r in rows]), 'camera': np.array([r['cam'] for r in rows]),
              'frame': np.array([r['frame'] for r in rows], np.int32), 'cluster': np.array([f'{a_}/{b_}' for a_, b_ in zip(subj, short)]),
              'joints_cam_m': J.astype(np.float32), 'j2_full_image': uv.astype(np.float32), 'crop_lts': boxes[:, :3].astype(np.float32),
              'outside': boxes[:, 3].astype(np.float32)}
    C.save_npz_once(f'{d}/labels.npz', **labels)
    with open(C.allowed_write(f'{d}/frames.txt'), 'x') as f:
        f.write(''.join(f"{r['seq']}/{r['serial']}/{r['frame']:06d}\n" for r in rows))
    os.chmod(f'{d}/frames.txt', 0o444)
    show = np.concatenate([np.flatnonzero(subj == p)[np.linspace(0, (subj == p).sum() - 1, 4).round().astype(int)] for p in people])
    sheet = Image.new('RGB', (len(people) * 224, 4 * 224), (255, 255, 255))
    for n, i in enumerate(show):
        im = draw_skeleton(Image.open(f'{rgb_dir}/{i:06d}.jpg').convert('RGB'), uv[i], boxes[i, :3])
        sheet.paste(im, ((n // 4) * 224, (n % 4) * 224))
    sheet.save(C.allowed_write(f'{d}/check_sheet.png'))
    per_cluster = {}
    for c in labels['cluster']:
        per_cluster[str(c)] = per_cluster.get(str(c), 0) + 1
    cams = labels['camera']
    rec = {'cell': C.CELL, 'item': 'FT1', 'plan_sha256': plan_sha, 'selection_sha256': sel_sha, 'chosen_sha256': chosen_sha, 'frames': N,
           'people': people, 'eligible_per_person': eligible, 'frames_per_person': {p: int((subj == p).sum()) for p in people},
           'frames_per_cluster': per_cluster, 'frames_per_camera': {c: int((cams == c).sum()) for c in C.CAMS}, 'recordings': per_rec,
           'seed': C.SEED, 'per_person': C.FRAMES_PER_PERSON, 'min_side_px': MIN_SIDE_PX, 'hidden_hand_rule': 'none: OakInk2 has no hand masks',
           'checks': {'per_recording': checks, 'stored_rotations_rebuild_stored_joints_max_mm': d_final, 'tol_mm': TOL_MM},
           'crop': {'pad': C1.CROP_PAD, 'size': C1.CROP_SIZE, 'side_px_p5_p50_p95': [float(x) for x in np.percentile(boxes[:, 2], [5, 50, 95])],
                    'outside_share_max': float(boxes[:, 3].max()), 'outside_share_mean': float(boxes[:, 3].mean())},
           'sources': {s: {'video': known[s]['video'], 'labels': known[s]['labels']} for p in people for s in sorted(chosen[p])},
           'labels_sha256': C.sha256_file(f'{d}/labels.npz'), 'frames_sha256': C.sha256_file(f'{d}/frames.txt'), 'licence': C.LICENCE,
           'facts_the_rules_must_state': sel['facts_the_rules_must_state'], 'hand_model_sha256': hand()[1].sha256,
           'script_sha256': C.sha256_file(os.path.realpath(__file__)), 'seconds': round(time.time() - t0, 1), 'written': C.now_stamps()}
    C.write_json_once(f'{d}/build.json', rec)
    C.log(C.CELL, N, 'frames ->', d, f"{rec['seconds']}s")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('labels', 'dry', 'build'))
    ap.add_argument('--trial-dir', default=None)
    ap.add_argument('--seq', default=None)
    a = ap.parse_args()
    if a.stage == 'labels':
        return stage_labels()
    if a.stage == 'dry':
        assert a.trial_dir, 'the dry stage needs --trial-dir'
        return stage_dry(a.trial_dir, a.seq)
    return stage_build()


if __name__ == '__main__':
    sys.exit(main())
