"""
ft1_contact_oakink2.py -- FT1, CPU, hamer_venv (python -I -B): for every frame of the test folder oakink2_new9_v2, how far
the right hand's labelled surface is from the nearest labelled object surface, from OakInk2's labels alone.
Why: of 108 frames drawn at random from the folder (its check sheet), about four in ten show an open hand that holds
nothing (resting on the table, or held out in the air).  This distance lets the final-test rules declare beforehand a
reading on the frames in which the hand touches an object.
Measure: the 778 labelled surface points of the right hand (world frame) are taken into each object's own frame with that
object's labelled pose; for each point the distance to the nearest of the object's vertices and of SAMPLES points spread
evenly over its surface is taken (so a distance is over-stated by at most about a millimetre).
  object_distance_m = the smallest such distance over the 778 points and the objects of the recording;
  near_points_5mm, near_points_10mm = how many of the 778 points lie within 5 mm and 10 mm of an object.
Touching (fixed here, before any count was read): object_distance_m <= TOUCH_M.  The table and things OakInk2 does not
track are not objects here: a hand resting on the table does not touch anything by this measure.
The measure depends on the recording and the frame only, not on the camera.
Stages
  trial   --trial-dir <new folder outside the project>: one recording, a few numbers and a picture sheet of frames marked
          touching and not touching, to check by eye.  Writes nothing in the project.
  run     writes runs/ft1/src/oakink2_new9_v2_contact.npz (row i belongs to rgb/<i:06d>.jpg of the folder) and
          runs/ft1/src/oakink2_new9_v2_contact.json once.
Object shape files and label files are downloaded data: they are parsed as data, nothing in them is run.
No tracker runs here.  Nothing about a person's hand size is printed or recorded.
No comment follows code on the same line.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C
import ft1_visible_oakink2 as V
import ft1_build_oakink2_v2 as B2

CELL_DIR = f'{C.DATA}/{B2.CELL2}'
OUT_NPZ = f'{C.SRC}/{B2.CELL2}_contact.npz'
OUT_JSON = f'{C.SRC}/{B2.CELL2}_contact.json'
SAMPLES = 200000
TOUCH_M = 0.005
NEAR = (0.005, 0.010)
FAR_M = 0.03
SAMPLE_SEED = C.SEED + 2
SHEET_SEED = C.SEED + 3


def surface_points(v, f, rs):
    """The vertices and SAMPLES points spread over the surface in proportion to area."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert np.isfinite(area).all() and area.sum() > 0, 'an object shape has no surface'
    pick = rs.choice(len(f), SAMPLES, p=area / area.sum())
    s, r2 = np.sqrt(rs.rand(SAMPLES)), rs.rand(SAMPLES)
    pts = (1 - s)[:, None] * a[pick] + (s * (1 - r2))[:, None] * b[pick] + (s * r2)[:, None] * c[pick]
    return np.concatenate([v, pts]), float(area.sum())


def recording(seq, frames, rs):
    """object_distance_m and near-point counts for the given frame ids of one recording."""
    from scipy.spatial import cKDTree
    L, Vr, _, _, objs, poses, _ = V.read_scene(seq)
    pos = {int(f): k for k, f in enumerate(L['fid'])}
    trees, areas = {}, []
    for oid in sorted(objs):
        pts, area = surface_points(objs[oid][0], objs[oid][1], rs)
        trees[oid] = cKDTree(pts)
        areas.append(area)
    out, no_pose = {}, 0
    for fid in frames:
        k = pos[int(fid)]
        assert np.isfinite(Vr[k]).all(), ('a frame of the folder has no right-hand surface', seq, fid)
        best = np.full(778, np.inf)
        for oid in sorted(objs):
            P = poses[oid][k]
            if not np.isfinite(P).all():
                no_pose += 1
                continue
            local = (Vr[k] - P[:3, 3]) @ P[:3, :3]
            best = np.minimum(best, trees[oid].query(local)[0])
        assert np.isfinite(best).all(), ('no object has a pose in a frame of the folder', seq, fid)
        out[int(fid)] = (float(best.min()), int((best <= NEAR[0]).sum()), int((best <= NEAR[1]).sum()))
    return out, {'objects': len(objs), 'object_poses_missing': int(no_pose), 'largest_object_surface_m2': round(max(areas), 4)}


def folder():
    assert C.is_readonly(f'{CELL_DIR}/build.json') and C.is_readonly(f'{CELL_DIR}/labels.npz'), 'the folder is not finished'
    with np.load(f'{CELL_DIR}/labels.npz') as z:
        return {k: z[k] for k in ('subject', 'sequence', 'camera', 'frame', 'visible_share', 'j2_full_image', 'crop_lts')}


def measure(lab, seqs):
    rs = np.random.RandomState(SAMPLE_SEED)
    N = len(lab['frame'])
    dist, n5, n10 = np.full(N, np.nan, np.float32), np.full(N, -1, np.int32), np.full(N, -1, np.int32)
    info = {}
    t0 = time.time()
    for seq in seqs:
        rows = np.flatnonzero(lab['sequence'] == seq)
        got, info[seq] = recording(seq, sorted({int(f) for f in lab['frame'][rows]}), rs)
        for i in rows:
            dist[i], n5[i], n10[i] = got[int(lab['frame'][i])]
        C.log(seq[-31:], 'frames of the folder', len(rows), 'touching', int((dist[rows] <= TOUCH_M).sum()), f'{time.time() - t0:.0f}s')
    return dist, n5, n10, info


def sheet(lab, dist, rows_a, rows_b, out):
    from PIL import Image
    tiles = []
    for i in list(rows_a) + list(rows_b):
        text = f"{B2.CAM_SHORT[str(lab['camera'][i])]} {dist[i] * 1000.0:.0f} mm"
        tiles.append(B2.tile(f'{CELL_DIR}/rgb', int(i), lab['j2_full_image'][i], lab['crop_lts'][i], text, False))
    cols = 9
    im = Image.new('RGB', (cols * 224, -(-len(tiles) // cols) * 224), (255, 255, 255))
    for n, t in enumerate(tiles):
        im.paste(t, ((n % cols) * 224, (n // cols) * 224))
    im.save(out)


def stage_trial(trial_dir):
    a = os.path.abspath(trial_dir)
    assert not a.startswith(os.path.dirname(C.ROOT) + os.sep), 'the trial folder must be outside the project'
    assert not os.path.exists(a), 'the trial folder exists: give a new one'
    lab = folder()
    seq = sorted(set(lab['sequence'].tolist()))[0]
    dist, n5, n10, info = measure(lab, [seq])
    rows = np.flatnonzero(lab['sequence'] == seq)
    d = dist[rows]
    C.log('trial', seq[-31:], info[seq], 'frames', len(rows), 'touching', int((d <= TOUCH_M).sum()), 'within 10 mm', int((d <= NEAR[1]).sum()),
          'beyond 30 mm', int((d > FAR_M).sum()), 'distance mm p5 p50 p95', [round(float(x) * 1000.0, 1) for x in np.percentile(d, [5, 50, 95])])
    rs = np.random.RandomState(SHEET_SEED)
    touch, far = rows[d <= TOUCH_M], rows[d > FAR_M]
    os.makedirs(a)
    sheet(lab, dist, np.sort(rs.choice(touch, min(len(touch), 18), replace=False)), np.sort(rs.choice(far, min(len(far), 18), replace=False)), f'{a}/contact_trial.png')
    C.log('trial sheet (first rows: touching; last rows: more than 30 mm away) ->', f'{a}/contact_trial.png')
    return 0


def stage_run():
    assert not os.path.exists(OUT_JSON) and not os.path.exists(OUT_NPZ), 'the contact record exists: never rewritten'
    t0 = time.time()
    lab = folder()
    build = json.load(open(f'{CELL_DIR}/build.json'))
    seqs = sorted(set(lab['sequence'].tolist()))
    dist, n5, n10, info = measure(lab, seqs)
    assert np.isfinite(dist).all() and (n5 >= 0).all() and (n10 >= n5).all(), 'a frame has no contact value'
    touch = dist <= TOUCH_M
    people = build['people']
    subj, cam, vis = lab['subject'], lab['camera'], lab['visible_share']
    C.save_npz_once(OUT_NPZ, object_distance_m=dist, near_points_5mm=n5.astype(np.int16), near_points_10mm=n10.astype(np.int16), touching=touch)
    short = {seq: seq.split('++seq__')[1][:10] for seq in seqs}
    rec = {'item': 'FT1', 'what': 'distance between the right hand surface and the nearest labelled object surface, for every frame of the test folder',
           'cell': B2.CELL2, 'labels_sha256': build['labels_sha256'], 'rows': 'row i belongs to rgb/<i:06d>.jpg of the folder',
           'rule': f'touching = the nearest labelled object surface is within {TOUCH_M} m of the labelled right-hand surface (778 points; object surface as its vertices and {SAMPLES} evenly spread points, so a distance is over-stated by about a millimetre at most)',
           'not_objects': 'the table and things OakInk2 does not track; a hand resting on the table touches nothing by this measure',
           'touch_m': TOUCH_M, 'frames': int(len(dist)), 'touching': int(touch.sum()),
           'within_10_mm': int((dist <= NEAR[1]).sum()), 'beyond_30_mm': int((dist > FAR_M).sum()),
           'touching_per_person': {p: int((touch & (subj == p)).sum()) for p in people},
           'touching_per_camera': {c: int((touch & (cam == c)).sum()) for c in C.CAMS},
           'touching_per_recording': {f"{info_p}/{short[seq]}": int((touch & (lab['sequence'] == seq)).sum()) for seq in seqs for info_p in [str(subj[lab['sequence'] == seq][0])]},
           'touching_and_at_least_half_in_view': int((touch & (vis >= B2.SPLIT_AT)).sum()),
           'not_touching_and_at_least_half_in_view': int((~touch & (vis >= B2.SPLIT_AT)).sum()),
           'distance_mm_p5_p25_p50_p75_p95': [round(float(x) * 1000.0, 2) for x in np.percentile(dist, [5, 25, 50, 75, 95])],
           'per_recording': {short[seq]: info[seq] for seq in seqs},
           'file_sha256': C.sha256_file(OUT_NPZ), 'script_sha256': C.sha256_file(os.path.realpath(__file__)),
           'seconds': round(time.time() - t0, 1), 'written': C.now_stamps()}
    C.write_json_once(OUT_JSON, rec)
    C.log('contact record written', OUT_JSON, 'touching', rec['touching'], 'of', rec['frames'], f"{rec['seconds']}s")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('trial', 'run'))
    ap.add_argument('--trial-dir', default=None)
    a = ap.parse_args()
    if a.stage == 'trial':
        assert a.trial_dir, 'the trial stage needs --trial-dir'
        return stage_trial(a.trial_dir)
    return stage_run()


if __name__ == '__main__':
    sys.exit(main())
