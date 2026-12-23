"""
ft1_visible_oakink2.py -- FT1, hamer_venv with EGL (python -I -B): how much of the right hand each camera can see, from
OakInk2's own 3D data.  OakInk2 has no hand masks, and the first build (oakink2_new9, 23 Dec 14:40) showed frames in which an
object hides the whole hand; this script supplies the hidden-hand measure for the second build.
For every label-eligible camera frame of the chosen recordings: the labelled objects (OakInk2's aligned object shapes at
their labelled poses) and the labelled left hand are drawn into a depth image with the camera's own intrinsics; a point of
the right hand's labelled surface (778 points) counts as seen when it projects inside the image and no object or left-hand
surface lies more than MARGIN_M in front of it.  visible_share = seen points / 778.
Not modelled: the person's arms and body, and things in the room that OakInk2 does not track (tripods, the table).
The left hand is the mirror image of the right-hand model (rotations mirrored, same shape numbers); it is an occluder only.
Stages
  trial   --seq <recording> --trial-dir <folder outside the project>: overlay pictures of a few frames (objects and left
          hand tinted red; right-hand points green when seen, magenta when hidden), to check by eye.
  run     writes runs/ft1/src/visible/<recording>.npz once per chosen recording (frame ids and visible_share per camera)
          and runs/ft1/src/oakink2_visible.json once; everything is computed first and written at the end.
Object shape files and label files are downloaded data: they are parsed as data, nothing in them is run.
No tracker runs here.  No comment follows code on the same line.
"""
import argparse
import io
import json
import os
import pickle
import sys
import tarfile
import time

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('EGL_DEVICE_ID', '0')

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C
import ft1_build_oakink2 as B1
import gs1_common as G1

VIS = f'{C.SRC}/visible'
SUMMARY = f'{C.SRC}/oakink2_visible.json'
OBJ_DIR = f'{C.RAW}/objects'
OBJ_TARS = {'object_repair.tar': 'object_repair/align_ds', 'object_raw.tar': 'object_raw/align_ds'}
MARGIN_M = 0.01
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
_S = {}


def faces():
    if 'f' not in _S:
        _S['f'] = np.asarray(pickle.load(open(G1.MANO_PKL, 'rb'), encoding='latin1')['f'], np.int64)
    return _S['f']


def object_index():
    if 'idx' not in _S:
        idx = {}
        for tar, prefix in OBJ_TARS.items():
            with tarfile.open(f'{OBJ_DIR}/{tar}', 'r:') as tf:
                for m in tf:
                    if m.isfile() and m.name.startswith(prefix + '/'):
                        parts = m.name[len(prefix) + 1:].split('/')
                        ext = parts[-1].rsplit('.', 1)[-1].lower()
                        if len(parts) == 2 and ext in ('obj', 'ply'):
                            idx.setdefault(parts[0], []).append((tar, m.name, ext, int(m.offset_data), int(m.size)))
        _S['idx'] = idx
    return _S['idx']


def load_object(obj_id):
    """Vertices (metres) and faces of one object shape; the repaired shape first, else the raw scan."""
    import trimesh
    cands = sorted(object_index().get(obj_id, []), key=lambda e: (list(OBJ_TARS).index(e[0]), e[2] != 'obj', e[1]))
    assert cands, ('no shape file for an object', obj_id)
    tar, name, ext, off, size = cands[0]
    with open(f'{OBJ_DIR}/{tar}', 'rb') as f:
        f.seek(off)
        raw = f.read(size)
    kw = {'skip_materials': True} if ext == 'obj' else {}
    m = trimesh.load(io.BytesIO(raw), file_type=ext, force='mesh', process=False, **kw)
    v, fc = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    assert v.ndim == 2 and v.shape[1] == 3 and len(fc) > 0 and np.isfinite(v).all(), ('an object shape is not a mesh', obj_id, v.shape, fc.shape)
    return v, fc, f'{tar}:{name}'


def left_surface(Q, Bt, T):
    """World surface of the labelled left hand: the right-hand model mirrored in x."""
    q = np.array(Q, np.float64)
    q[..., 2] *= -1.0
    q[..., 3] *= -1.0
    posed, Vp = B1.full_surface(B1.quat_to_R(q), Bt)
    V = Vp - posed[:, :1]
    V[..., 0] *= -1.0
    return V + T[:, None]


def read_scene(seq):
    """Right-hand surface, left-hand surface and object poses of one recording, per frame of frame_id_list."""
    a = C.restricted_load(C.raw_path('anno_preview', seq))
    L = B1.read_labels(seq)
    fl = [int(f) for f in L['fid']]
    F = len(fl)
    good = L['good']
    Vr = np.full((F, 778, 3), np.nan)
    posed, Vp = B1.full_surface(L['R'][good], L['betas'][good])
    Vr[good] = Vp - posed[:, :1] + L['tsl'][good][:, None]
    Ql, Bl, Tl = np.full((F, 16, 4), np.nan), np.full((F, 10), np.nan), np.full((F, 3), np.nan)
    for k, fid in enumerate(fl):
        try:
            e = B1._get(a['raw_mano'], fid)
        except KeyError:
            continue
        if all(e.get(n) is not None for n in ('lh__pose_coeffs', 'lh__betas', 'lh__tsl')):
            Ql[k], Bl[k], Tl[k] = B1._np(e['lh__pose_coeffs']).reshape(16, 4), B1._np(e['lh__betas']).reshape(10), B1._np(e['lh__tsl']).reshape(3)
    lgood = np.isfinite(Ql).all((1, 2)) & np.isfinite(Bl).all(1) & np.isfinite(Tl).all(1) & ((Ql * Ql).sum(-1) > 1e-12).all(1)
    Vl = np.full((F, 778, 3), np.nan)
    if lgood.any():
        Vl[lgood] = left_surface(Ql[lgood], Bl[lgood], Tl[lgood])
    objs, poses, src = {}, {}, {}
    for oid in [str(o) for o in a['obj_list']]:
        v, fc, where = load_object(oid)
        objs[oid], src[oid] = (v, fc), where
        P = np.full((F, 4, 4), np.nan)
        tr = a['obj_transf'][oid]
        for k, fid in enumerate(fl):
            try:
                P[k] = np.asarray(B1._get(tr, fid), np.float64)
            except KeyError:
                pass
        poses[oid] = P
    return L, Vr, Vl, lgood, objs, poses, src


class Drawer:
    def __init__(self):
        import pyrender
        self.pr = pyrender
        self.ren = pyrender.OffscreenRenderer(C.W, C.H)
        self.mat = pyrender.MetallicRoughnessMaterial(doubleSided=True)

    def start(self, objs):
        pr = self.pr
        import trimesh
        self.scene = pr.Scene(bg_color=[0, 0, 0, 0])
        self.cam = pr.IntrinsicsCamera(fx=500.0, fy=500.0, cx=C.W / 2, cy=C.H / 2, znear=0.03, zfar=20.0)
        self.cam_node = self.scene.add(self.cam, pose=np.eye(4))
        self.nodes = {}
        for oid, (v, fc) in objs.items():
            mesh = pr.Mesh.from_trimesh(trimesh.Trimesh(v, fc, process=False), material=self.mat, smooth=False)
            self.nodes[oid] = self.scene.add(mesh, pose=np.eye(4))
        self.hidden_pose = np.eye(4)
        self.hidden_pose[:3, 3] = 1000.0
        self.left = None

    def frame(self, poses_k, left_verts):
        import trimesh
        for oid, node in self.nodes.items():
            P = poses_k[oid]
            self.scene.set_pose(node, P if np.isfinite(P).all() else self.hidden_pose)
        if self.left is not None:
            self.scene.remove_node(self.left)
            self.left = None
        if left_verts is not None:
            mesh = self.pr.Mesh.from_trimesh(trimesh.Trimesh(left_verts, faces(), process=False), material=self.mat, smooth=False)
            self.left = self.scene.add(mesh, pose=np.eye(4))

    def depth(self, K, E):
        self.cam.fx, self.cam.fy, self.cam.cx, self.cam.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        self.scene.set_pose(self.cam_node, np.linalg.inv(E) @ FLIP)
        return self.ren.render(self.scene, flags=self.pr.RenderFlags.DEPTH_ONLY)


def seen_points(Vw, K, E, depth):
    pc = Vw @ E[:3, :3].T + E[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * pc[:, 0] / z + K[0, 2]
        v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    inside = (z > 0) & (u >= 0) & (u < C.W) & (v >= 0) & (v < C.H)
    ui, vi = np.clip(np.floor(u), 0, C.W - 1).astype(int), np.clip(np.floor(v), 0, C.H - 1).astype(int)
    d = depth[vi, ui]
    hidden = (d > 0) & (d < z - MARGIN_M)
    return inside & ~hidden, np.stack([u, v], 1)


def recording(seq, drawer, only=None):
    L, Vr, Vl, lgood, objs, poses, src = read_scene(seq)
    drawer.start(objs)
    F = len(L['fid'])
    share = {cam: np.full(F, np.nan, np.float32) for cam in C.CAMS}
    need = np.zeros(F, bool)
    for cam in C.CAMS:
        need |= L['cams'][cam]['ok']
    kept = {}
    frames = np.flatnonzero(need) if only is None else sorted({k for _, k in only})
    missing_pose = 0
    for k in frames:
        pk = {oid: poses[oid][k] for oid in objs}
        missing_pose += sum(1 for P in pk.values() if not np.isfinite(P).all())
        drawer.frame(pk, Vl[k] if lgood[k] else None)
        for cam in C.CAMS:
            cc = L['cams'][cam]
            if not cc['ok'][k] or (only is not None and (cam, k) not in only):
                continue
            d = drawer.depth(cc['K'][k], cc['E'][k])
            seen, uv = seen_points(Vr[k], cc['K'][k], cc['E'][k], d)
            share[cam][k] = seen.mean()
            if only is not None:
                kept[(cam, k)] = (d, seen, uv)
    info = {'objects': len(src), 'objects_from_repaired_shapes': sum(1 for w in src.values() if w.startswith('object_repair')),
            'frames': int(F), 'frames_drawn': int(len(frames)), 'object_poses_missing': int(missing_pose),
            'left_hand_frames': int(lgood.sum()), 'frames_drawn_without_left_hand': int(sum(1 for k in frames if not lgood[k]))}
    return L, share, info, kept


def stage_trial(seq, trial_dir):
    from PIL import Image, ImageDraw
    a = os.path.abspath(trial_dir)
    assert not a.startswith(os.path.dirname(C.ROOT) + os.sep), 'the trial folder must be outside the project'
    L = B1.read_labels(seq)
    only = set()
    for cam in C.CAMS:
        ok = np.flatnonzero(L['cams'][cam]['ok'])
        for k in ok[np.linspace(0, len(ok) - 1, 6).round().astype(int)] if len(ok) else []:
            only.add((cam, int(k)))
    L, share, info, kept = recording(seq, Drawer(), only)
    idx = B1.tar_index(seq)
    C.log('trial', seq[-31:], info)
    tiles = []
    for cam in C.CAMS:
        for (c, k) in sorted(x for x in kept if x[0] == cam):
            d, seen, uv = kept[(c, k)]
            name = f"{seq}/{L['serial'][cam]}/{int(L['fid'][k]):06d}.png"
            off, size = idx[name]
            with open(C.raw_path('data', seq), 'rb') as f:
                f.seek(off)
                im = Image.open(io.BytesIO(f.read(size))).convert('RGB')
            arr = np.asarray(im, np.float32)
            m = d > 0
            arr[m] = 0.6 * arr[m] + 0.4 * np.array([255.0, 40.0, 40.0])
            im = Image.fromarray(arr.astype(np.uint8))
            dr = ImageDraw.Draw(im)
            for (x, y), s in zip(uv, seen):
                dr.point([(x, y)], fill=(60, 255, 60) if s else (255, 0, 255))
            j = L['cams'][cam]['uv'][k]
            cx, cy = (j[:, 0].min() + j[:, 0].max()) / 2, (j[:, 1].min() + j[:, 1].max()) / 2
            side = max(j[:, 0].max() - j[:, 0].min(), j[:, 1].max() - j[:, 1].min()) * 3.0
            tile = im.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))).resize((336, 336), Image.BILINEAR)
            ImageDraw.Draw(tile).text((5, 5), f'{cam[-5:]} seen {share[cam][k]:.2f}', fill=(255, 255, 0))
            tiles.append(tile)
    sheet = Image.new('RGB', (6 * 336, 4 * 336), (255, 255, 255))
    for n, t in enumerate(tiles):
        sheet.paste(t, ((n % 6) * 336, (n // 6) * 336))
    os.makedirs(a, exist_ok=True)
    out = f"{a}/visible_trial_{seq.split('++seq__')[1][:10]}.png"
    sheet.save(out)
    C.log('trial sheet ->', out)
    return 0


def stage_run():
    assert not os.path.exists(SUMMARY), 'the visibility summary exists: never rewritten'
    chosen = json.load(open(B1.CHOSEN))['chosen']
    drawer = Drawer()
    t0 = time.time()
    rec, outs = {}, {}
    for p in sorted(chosen):
        for seq in sorted(chosen[p]):
            assert not os.path.exists(f'{VIS}/{seq}.npz'), ('a visibility file exists: never rewritten', seq)
    for p in sorted(chosen):
        for seq in sorted(chosen[p]):
            L, share, info, _ = recording(seq, drawer)
            out = {'fid': L['fid'].astype(np.int64)}
            per_cam = {}
            for cam in C.CAMS:
                out[f'share__{cam}'] = share[cam]
                s = share[cam][L['cams'][cam]['ok']]
                assert np.isfinite(s).all(), ('a label-eligible camera frame has no visibility value', seq, cam)
                per_cam[cam] = {'label_eligible': int(len(s)), 'seen_at_least_0.25': int((s >= 0.25).sum()), 'seen_at_least_0.50': int((s >= 0.5).sum()),
                                'seen_at_least_0.75': int((s >= 0.75).sum()), 'median_share': float(np.median(s)) if len(s) else None}
            outs[seq] = out
            rec[seq] = {'person': p, 'per_camera': per_cam, **info}
            C.log(p, seq[-31:], {cam[-5:]: (v['label_eligible'], v['seen_at_least_0.25']) for cam, v in per_cam.items()}, f'{time.time() - t0:.0f}s')
    for seq in sorted(outs):
        C.save_npz_once(f'{VIS}/{seq}.npz', **outs[seq])
    files = {seq: C.sha256_file(f'{VIS}/{seq}.npz') for seq in sorted(outs)}
    summary = {'item': 'FT1', 'what': 'share of the right hand surface each camera can see, from the object shapes and the left hand of OakInk2',
               'files_sha256': files,
               'rule': f'a surface point is seen when it projects inside the image and no object or left-hand surface lies more than {MARGIN_M} m in front of it; visible_share = seen points / 778',
               'not_modelled': 'arms and body of the person; untracked things in the room',
               'margin_m': MARGIN_M, 'recordings': rec,
               'object_files': {t: {'bytes': os.path.getsize(f'{OBJ_DIR}/{t}'), 'sha256': C.sha256_file(f'{OBJ_DIR}/{t}')} for t in OBJ_TARS},
               'script_sha256': C.sha256_file(os.path.realpath(__file__)), 'seconds': round(time.time() - t0, 1), 'written': C.now_stamps()}
    C.write_json_once(SUMMARY, summary)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('trial', 'run'))
    ap.add_argument('--seq', default=None)
    ap.add_argument('--trial-dir', default=None)
    a = ap.parse_args()
    if a.stage == 'trial':
        assert a.seq and a.trial_dir, 'the trial stage needs --seq and --trial-dir'
        return stage_trial(a.seq, a.trial_dir)
    return stage_run()


if __name__ == '__main__':
    sys.exit(main())
