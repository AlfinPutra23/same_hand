"""
ha1_terms.py -- HA1, the same-hand update: the only new arithmetic of the HA1 training scripts (torch; hamer_venv).

Why.  Every earlier update compared the tracker's hand with the update data's labelled joints as they are.  Those labels come
from other people (hands about 5 % smaller on average) and mark the fingertips at other points of the finger (the last bone
about 9 % shorter than the tracker's fingertip points give; checked on the labels on 23 Dec 2026).  The only way a head can
answer is through its shape numbers, so the update shrank the whole hand, on every person -- and a robot that follows fingertip
positions then gets other commands.  A tracker cannot see a new person's hand size in one photo anyway.

What.  Position and robot losses compare THE SAME HAND IN TWO POSES:
  joints_on        the trained head's joint rotations on the ORIGINAL head's shape numbers for that image;
  same_hand_rows   for an update-data row, the labelled finger pose (the stored label rotations, which are already in the
                   trackers' convention: rebuilt joints agree with the labelled ones to 0.75 mm after one re-size) on those
                   same shape numbers, turned as the labelled hand is (best turn of the five palm points onto the labelled
                   ones; the label files carry no wrist turn of their own).
So nothing in the loss can be lowered by changing the hand's size or by moving the fingertip points, only by a better pose.
No comment follows code on the same line.
"""
PALM = (0, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)
NONTIP = tuple(i for i in range(21) if i not in TIPS)
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))
NONTIP_BONES = tuple(b for b in BONES if b[1] not in TIPS)
DESCRIPTION = ('position and robot losses on the trained rotations put on the original head\'s shape numbers; update-data targets = '
               'the label rotations on those shape numbers, turned by the best palm turn onto the labelled joints')


def joints_on(mano, R, betas):
    """Wrist-relative joints (mm, the trackers' 21 points) of rotations R (B, 16, 3, 3) on shape numbers betas (B, 10): the
    last step of ra1_model.head_forward and of rw1_model.forward_parts with other shape numbers."""
    b = R.shape[0]
    mo = mano(global_orient=R[:, :1].float(), hand_pose=R[:, 1:].float(), betas=betas.float(), pose2rot=False)
    j = mo.joints.reshape(b, -1, 3) * 1000.0
    return j - j[:, 0:1]


def size(J, bones=BONES):
    """Summed bone length per row."""
    return sum((J[:, a] - J[:, b]).norm(dim=-1) for a, b in bones)


def palm_turn(A, B):
    """Per row the rotation Q (n, 3, 3) that best turns the palm points of A onto those of B (both wrist-relative)."""
    import torch
    idx = list(PALM)
    Hm = torch.einsum('nki,nkj->nij', A[:, idx].double(), B[:, idx].double())
    U, _, Vh = torch.linalg.svd(Hm)
    V = Vh.transpose(-1, -2)
    d = torch.sign(torch.det(V @ U.transpose(-1, -2)))
    D = torch.ones(A.shape[0], 3, dtype=torch.float64, device=A.device)
    D[:, 2] = d
    return (V * D[:, None, :]) @ U.transpose(-1, -2)


def same_hand_rows(mano, r_gt, j_gt, betas, rows):
    """For the rows marked in `rows` (update-data rows): the labelled finger pose on the hand with shape numbers `betas`, turned
    as the labelled hand is; NaN on the other rows.  Also a check record: how well that hand, re-sized by one number, repeats
    the label's own joints without the fingertips, and the labelled hand's size over this hand's."""
    import torch
    out = torch.full_like(j_gt, float('nan'))
    chk = {'rows': int(rows.sum()), 'fit_nontip_mm': None, 'label_over_original_size': None, 'fingertip_gap_mm': None}
    if chk['rows']:
        n = chk['rows']
        eye = torch.eye(3, device=r_gt.device, dtype=r_gt.dtype).expand(n, 1, 3, 3)
        J = joints_on(mano, torch.cat([eye, r_gt[rows][:, 1:16]], 1), betas[rows])
        Q = palm_turn(J, j_gt[rows])
        T = torch.einsum('nij,nkj->nki', Q, J.double()).float()
        out[rows] = T
        sc = size(j_gt[rows], NONTIP_BONES) / size(T, NONTIP_BONES)
        d = (T * sc[:, None, None] - j_gt[rows]).norm(dim=-1)
        chk.update(fit_nontip_mm=float(d[:, list(NONTIP)].mean()), label_over_original_size=float(sc.mean()),
                   fingertip_gap_mm=float(d[:, list(TIPS)].mean()))
    return out, chk
