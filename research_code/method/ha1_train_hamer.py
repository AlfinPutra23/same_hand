"""
ha1_train_hamer.py -- HA1, the same-hand update, HaMeR (GPU, hamer_venv, run with python -I).  Written by ha1_make_train.py from
ra15_train.py, the stored updates' recipe, with only the changes listed there: the trained head's rotations are put on the
ORIGINAL head's shape numbers before every position and robot loss, and update-data rows are compared with the labelled pose on
that same hand (ha1_terms.py).  Arms std (the routine update) and ours (+ 0.15 x keep-what-was-right), seeds 42-45; each run is
the twin of a stored version (same recipe, seed and data order).
Use of a trained head: joint rotations from it, shape numbers from the original head.
Usage: hamer_venv/bin/python -I -B scripts/ha1_train_hamer.py --arm ours --seed 42 [--workers 2] [--steps-cap N --smoke]
Writes runs/ha1/train/hamer_same_<arm>_s<seed>/{hamer_head_ema.ckpt, log.json} once (runs/ha1/dev/train for trial runs).
No comment follows code on the same line.
"""
import os
import sys
import argparse
import copy
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ha1_common as C
import ha1_terms as H
import ra3_common as C3
import ra3_train as T3
import ra7_train as T7
import ra1_common as C1
import ra1_model as M
import ra1_train as T1


def save_head(path, sd, meta):
    import torch
    cp = C.allowed_write(path)
    with open(cp, 'xb') as f:
        torch.save({'state_dict': {f'mano_head.{k}': v.detach().cpu() for k, v in sd.items()}, **meta}, f)
    os.chmod(cp, 0o444)
    return cp


class Items15(T3.Items3):
    def __getitem__(self, k):
        import cv2
        import torch
        src, i = int(self.items[k, 0]), int(self.items[k, 1])
        path = (f'{self.hog_dir}/train/rgb/{i:06d}.jpg', f'{C1.FH}/training/rgb/{i:08d}.jpg', f'{self.pool_dir}/rgb/{i:06d}.jpg',
                f'{self.anchor_dir}/rgb/{i:06d}.jpg')[src]
        img = cv2.imread(path)
        assert img is not None, ('unreadable image', path)
        if src == 0:
            j3, rot = torch.from_numpy(self.j3[i]), torch.from_numpy(self.rot[i])
        else:
            j3, rot = torch.full((21, 3), float('nan')), torch.full((16, 3, 3), float('nan'))
        return M.preprocess_imnet(img), src, j3, rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=C.ARMS)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--steps-cap', type=int, default=0)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    assert a.smoke or a.steps_cap == 0, 'a steps cap is for smoke runs only'
    tag = C.tag_of('hamer', a.arm, a.seed)
    out = f'{C.HA1}/{"dev/train" if a.smoke else "train"}/{tag}'
    for n in ('hamer_head_ep1.ckpt', 'hamer_head_ep2.ckpt', 'hamer_head_ema.ckpt', 'log.json'):
        assert not os.path.exists(f'{out}/{n}'), ('output exists: never rewritten', n)
    plan_sha = None
    if not a.smoke:
        plan_sha, plan = C.check_plan()
        assert ['hamer', a.arm, a.seed] in plan['training']['runs'], ('not a planned run', a.arm, a.seed)
    lam = C.LAM_ROBOT['hamer']
    lam_pc = C.LAM_PC[a.arm]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device('cuda')
    t0 = time.time()
    hog_dir, prep, pool = f'{C1.DATA}/hog', C1.DATA, f'{C1.DATA}/ih_pool'
    hog = np.load(f'{hog_dir}/train/labels.npz', allow_pickle=False)
    n_hog = len(hog['rotations'])
    n_pool = len(np.load(f'{pool}/labels.npz', allow_pickle=False)['capture'])
    n_anchor = len(np.load(f'{T3.ANCHORS}/labels.npz', allow_pickle=False)['name'])
    assert n_anchor == C3.N_ANCHOR_HO, ('unexpected anchor count', n_anchor)
    fh_items = C1.fh_anchor_items()
    model, _ = M.load_base(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.mano_head.parameters():
        p.requires_grad_(True)
    teacher = copy.deepcopy(model.mano_head).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model.backbone.eval()
    model.mano_head.train()
    axes = torch.from_numpy(np.load(f'{prep}/bone_axes.npy')).to(dev)
    O = torch.from_numpy(np.load(f'{prep}/O_init.npy')).float().to(dev)
    layer = M.robot_layer(dev)
    robots = {r: layer[r] for r in C3.ROBOTS_LOSS}
    modes = {'pos', 'rot'}
    opt = torch.optim.AdamW([p for p in model.mano_head.parameters()], lr=T1.LR, weight_decay=T1.WD)
    rs, rs_ih, rs_ho = np.random.RandomState(a.seed), np.random.RandomState(1000 * a.seed + 16), np.random.RandomState(2000 * a.seed + 16)
    os.makedirs(C.allowed_write(out), exist_ok=True)
    curve, step = [], 0
    keys = ('loss', 'pos', 'rot', 'twist', 'robot', 'pc', 'pc_outside', 'pc_excess_deg', 'pc_rot_outside', 'pc_rot_excess_deg', 'own_size', 'label_size', 'same_fit_mm')
    lab_size, same_fit, same_check = 0.0, 0.0, None
    run = {k: 0.0 for k in keys}
    run['n'] = 0
    ema, ema_steps, ema_start_step = None, 0, None
    counts = None
    first_check = None
    meta = {'arm': a.arm, 'lam': lam, 'lam_pc': lam_pc, 'seed': a.seed, 'pipeline': 'imnet input, backbone eval', 'same_hand': True}
    for ep in range(1, T1.EPOCHS + 1):
        items = T3.epoch_items3(n_hog, n_pool, fh_items, n_anchor, rs, rs_ih, rs_ho)
        counts = {int(k): int(v) for k, v in zip(*np.unique(items[:, 0], return_counts=True))}
        dl = torch.utils.data.DataLoader(Items15(items, hog, hog_dir, pool, T3.ANCHORS), batch_size=T1.BATCH, shuffle=False, num_workers=a.workers,
                                         drop_last=False, pin_memory=True, persistent_workers=False)
        for x, src, j_gt, r_gt in dl:
            x, src, j_gt, r_gt = x.to(dev, non_blocking=True), src.to(dev), j_gt.to(dev), r_gt.to(dev)
            assert not model.backbone.training, 'the backbone must stay in eval mode'
            with torch.no_grad():
                cf = M.tokens(model, x)
            if first_check is None:
                with torch.no_grad():
                    model.mano_head.eval()
                    j0, R0, _, _ = M.head_forward(model.mano_head, model.mano, cf)
                    model.mano_head.train()
                    jt0, Rt0, _, _ = M.head_forward(teacher, model.mano, cf)
                    cf2 = M.tokens(model, x)
                first_check = {'student_eval_vs_teacher_joint_mm': float((j0 - jt0).abs().max()), 'student_eval_vs_teacher_rot': float((R0 - Rt0).abs().max()),
                               'tokens_repeat_max_abs': float((cf2 - cf).abs().max()), 'input_mean': float(x.mean()), 'input_std': float(x.std())}
                assert first_check['student_eval_vs_teacher_joint_mm'] <= 1e-4 and first_check['student_eval_vs_teacher_rot'] <= 1e-6, ('the trained head does not start at the teacher', first_check)
                assert first_check['tokens_repeat_max_abs'] <= 1e-4, ('backbone tokens are not repeatable: is drop path on?', first_check)
                C.log(tag, 'first-batch check', first_check)
            j_own, Rs, _, _ = M.head_forward(model.mano_head, model.mano, cf)
            with torch.no_grad():
                jt, Rt, bt, _ = M.head_forward(teacher, model.mano, cf)
            tgt, slot = src == 0, src > 0
            js = H.joints_on(model.mano, Rs, bt)
            with torch.no_grad():
                j_same, same_chk = H.same_hand_rows(model.mano, r_gt, j_gt, bt, tgt)
                own_size = float((H.size(j_own) / H.size(jt)).mean())
                if same_chk['rows']:
                    lab_size, same_fit = same_chk['label_over_original_size'], same_chk['fit_nontip_mm']
            if step == 0:
                with torch.no_grad():
                    same_check = {'joints_on_repeats_original_mm': float((H.joints_on(model.mano, Rt, bt) - jt).abs().max()), **same_chk}
                assert same_check['joints_on_repeats_original_mm'] <= 1e-3, ('joints_on does not repeat the forward pass', same_check)
                assert same_chk['rows'] == 0 or same_chk['fit_nontip_mm'] <= 6.0, ('the same-hand target does not repeat the label', same_check)
                C.log(tag, 'same-hand check', same_check)
            R_used = torch.cat([Rs[:, :1], torch.where(tgt[:, None, None, None], M.adapt_right(Rs[:, 1:], O), Rs[:, 1:])], 1)
            xyz_t = torch.where(slot[:, None, None], jt, j_same)
            rot_t = torch.where(slot[:, None, None, None], Rt, r_gt)
            assert bool(torch.isfinite(xyz_t).all()) and bool(torch.isfinite(rot_t).all()), 'a non-finite target'
            l_pos = F.l1_loss(js, xyz_t)
            l_rot = M.geodesic_loss(R_used, rot_t)
            loss = l_pos + M.ROT_LOSS_WEIGHT * l_rot
            tw = M.twist_angle(Rt[:, 1:16].double(), Rs[:, 1:16].double(), axes)
            l_tw = (tw * tw).mean().float()
            loss = loss + T1.TWIST_LAMBDA * l_tw
            l_rb = torch.zeros((), device=dev)
            if bool(slot.any()):
                l_rb = T1.robot_term(robots, modes, js[slot], Rs[slot], jt[slot], Rt[slot]).float()
                loss = loss + lam * l_rb
            l_pc, pc_out, pc_ex, pc_out_r, pc_ex_r = torch.zeros((), device=dev), 0.0, 0.0, 0.0, 0.0
            if lam_pc > 0 and bool(tgt.any()):
                assert bool(torch.isfinite(j_gt[tgt]).all()), 'a HOGraspNet row without joints'
                assert bool(torch.isfinite(r_gt[tgt]).all()), 'a HOGraspNet row without rotations'
                Rg = M.adapt_right(r_gt[tgt][:, 1:16], O.transpose(-1, -2))
                l_pc, pc_out, pc_ex, pc_out_r, pc_ex_r = T7.pc_term_both(robots, js[tgt], jt[tgt], j_same[tgt], Rs[tgt][:, 1:16], Rt[tgt][:, 1:16], Rg)
                l_pc = l_pc.float()
                loss = loss + lam_pc * l_pc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.mano_head.parameters(), T1.CLIP)
            opt.step()
            step += 1
            if ep >= C3.EMA_START_EPOCH:
                with torch.no_grad():
                    sd = model.mano_head.state_dict()
                    if ema is None:
                        ema = {k: v.detach().clone() for k, v in sd.items()}
                        ema_start_step = step
                    else:
                        for k, v in sd.items():
                            if v.is_floating_point():
                                ema[k].mul_(C3.EMA_DECAY).add_(v.detach(), alpha=1.0 - C3.EMA_DECAY)
                            else:
                                ema[k].copy_(v)
                    ema_steps += 1
            for k, v in (('loss', loss), ('pos', l_pos), ('rot', l_rot), ('twist', l_tw), ('robot', l_rb), ('pc', l_pc),
                         ('pc_outside', pc_out), ('pc_excess_deg', pc_ex), ('pc_rot_outside', pc_out_r), ('pc_rot_excess_deg', pc_ex_r), ('own_size', own_size), ('label_size', lab_size), ('same_fit_mm', same_fit)):
                run[k] += float(v)
            run['n'] += 1
            if step % 500 == 0 or (a.smoke and step % 10 == 0):
                curve.append({'step': step, 'epoch': ep, **{k: run[k] / run['n'] for k in keys}})
                C.log(tag, curve[-1])
                run = {k: 0.0 for k in keys}
                run['n'] = 0
            if a.steps_cap and step >= a.steps_cap * ep:
                break
    assert ema is not None, 'no EMA steps'
    save_head(f'{out}/hamer_head_ema.ckpt', ema, {**meta, 'epoch': T1.EPOCHS, 'step': step, 'kind': 'ema', 'ema_decay': C3.EMA_DECAY,
                                                    'ema_start_step': ema_start_step, 'ema_steps': ema_steps})
    rec = {'tag': tag, 'arm': a.arm, 'tracker': 'hamer', 'twin': C.twin_of('hamer', a.arm, a.seed), 'same_hand': H.DESCRIPTION, 'same_hand_check': same_check,
           'use': 'joint rotations from this head, shape numbers from the original head', 'lam': lam, 'lam_pc': lam_pc, 'seed': a.seed,
           'robots_in_loss': list(C3.ROBOTS_LOSS), 'robot_term_modes': sorted(modes), 'pc_term_modes': ['pos', 'rot'] if lam_pc > 0 else None,
           'pipeline': {'input': 'ImageNet mean / std (ra1_model.preprocess_imnet) on every row', 'backbone': 'frozen, eval mode (no drop path)',
                        'head': 'train mode while training', 'teacher': 'the frozen original head, eval mode, on the same tokens'},
           'first_batch_check': first_check, 'steps': step, 'steps_cap': a.steps_cap, 'smoke': a.smoke,
           'recipe': {'base': 'ra15_train.py (the stored update) with the same-hand change of ha1_terms.py', 'shares': {'ih': C3.SHARE_IH, 'fh': C3.SHARE_FH, 'ho3d': C3.SHARE_HO},
                      'last_epoch_source_counts': counts, 'twist_lambda': T1.TWIST_LAMBDA, 'O_init': True, 'lr': T1.LR, 'weight_decay': T1.WD,
                      'clip': T1.CLIP, 'batch': T1.BATCH, 'epochs': T1.EPOCHS, 'beta_robot_deg': T1.BETA_ROBOT_DEG},
           'ema': {'decay': C3.EMA_DECAY, 'start_epoch': C3.EMA_START_EPOCH, 'start_step': ema_start_step, 'steps': ema_steps},
           'n_hog_train': int(n_hog), 'n_ih_pool': int(n_pool), 'n_ho3d_anchor': int(n_anchor), 'curve': curve, 'plan_sha256': plan_sha,
           'workers': a.workers,
           'inputs_sha256': {k: C.sha256_file(p) for k, p in (('hog_labels', f'{hog_dir}/train/labels.npz'), ('ih_pool_labels', f'{pool}/labels.npz'),
                                                              ('ho3d_anchor_labels', f'{T3.ANCHORS}/labels.npz'), ('ho3d_anchor_build', f'{T3.ANCHORS}/build.json'),
                                                              ('bone_axes', f'{prep}/bone_axes.npy'), ('O_init', f'{prep}/O_init.npy')) if os.path.exists(p)},
           'ckpt_sha256': {n: C.sha256_file(f'{out}/hamer_head_{n}.ckpt') for n in ('ep1', 'ep2', 'ema') if os.path.exists(f'{out}/hamer_head_{n}.ckpt')},
           'script_sha256': C.sha256_file(os.path.realpath(__file__)), 'ha1_terms_sha256': C.sha256_file(f'{C.SCRIPTS}/ha1_terms.py'),
           'ra15_train_sha256': C.sha256_file(f'{C.SCRIPTS}/ra15_train.py'), 'ra7_train_sha256': C.sha256_file(f'{C.SCRIPTS}/ra7_train.py'),
           'ra3_train_sha256': C.sha256_file(f'{C.SCRIPTS}/ra3_train.py'), 'ra1_model_sha256': C.sha256_file(f'{C.SCRIPTS}/ra1_model.py'),
           'sg1_torch_sha256': C.sha256_file(f'{C.SCRIPTS}/sg1_torch.py'), 'ra1_train_sha256': C.sha256_file(f'{C.SCRIPTS}/ra1_train.py'),
           'torch': torch.__version__, 'device': torch.cuda.get_device_name(0), 'seconds': round(time.time() - t0, 1), 'written': C.now_stamps()}
    C.write_json_once(f'{out}/log.json', rec)
    C.log('done', tag, 'steps', step, f"{rec['seconds']}s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
