#!/usr/bin/env python3
"""
same_hand_update.py -- update a hand tracker's finger pose, keep the hand's size.

The setting.  A hand tracker (HaMeR, WiLoR) turns one photo into a 3D hand: 16 joint rotations (the pose) and a few
shape numbers (the hand's size and proportions).  A robot hand then follows that 3D hand.

The problem.  When such a tracker is updated (fine-tuned) on new data, its usual accuracy score improves, yet the robot
commands can get worse.  The update also learns the hand sizes of its training people and then draws everybody's hand
smaller.  The usual score (PA-MPJPE) re-sizes every hand before it measures, so it cannot see this; a robot whose
fingers follow the fingertip positions can.

The method (the "same-hand" or pose-only update).
  At use time   hand = FK(joint rotations of the UPDATED tracker, shape numbers of the ORIGINAL tracker)
                (or the shape measured once for this operator).
  In training   the position loss compares the same hand in two poses,
                    | FK(R_trained, shape_original) - turn(FK(R_label, shape_original)) |,
                so it can only be lowered by a better pose, never by changing the hand's size.

What is in this file.
  1. the method's arithmetic (pose_only_update, same_hand_target, same_hand_loss);
  2. the measures the project reports (usual_error, unscaled_error, hand_size) and two small stand-ins for the two
     ways of turning a hand into robot commands (joint-angle mode and fingertip mode);
  3. a synthetic demo and self-checks that run with numpy alone.

The demo uses a toy hand (a kinematic tree with two shape numbers), not the licensed MANO model, and a toy robot
finger, not a real retargeter.  Its numbers illustrate the mechanism; they are not project results.  The research code
(MANO, HaMeR and WiLoR heads, dex-retargeting to the Allegro, LEAP and Shadow hands, tests with predictions written
beforehand) is described in the README.

Run:   python same_hand_update.py            the demo table
       python same_hand_update.py --check    the self-checks

Credit: written with Claude Code (Anthropic's AI coding assistant), which is credited as co-author of this repository's
commits; see the README.
"""
from __future__ import annotations

import argparse

import numpy as np

# The 21 hand points, in the order the trackers use: the wrist, then thumb, index, middle, ring and pinky, each as
# three joints followed by its fingertip.  PARENT[i] is the point that point i hangs from.
PARENT = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)
BONES = tuple((PARENT[i], i) for i in range(1, 21))
PALM = (0, 5, 9, 13, 17)
KNUCKLES = (1, 5, 9, 13, 17)
TIPS = (4, 8, 12, 16, 20)
# A pose is 16 rotations: the wrist, then the three joints of each finger.  ROTATION_AT[point] is its index.
ROTATION_AT = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6, 9: 7, 10: 8, 11: 9, 13: 10, 14: 11, 15: 12, 17: 13, 18: 14, 19: 15}


# ----------------------------------------------------------------------------------------------------------------------
# A toy hand: the same structure as MANO (rest shape from shape numbers, then joint rotations), small enough to read.
# ----------------------------------------------------------------------------------------------------------------------
def _rest_offsets() -> np.ndarray:
    """Offset of every point from its parent for the mean hand, in mm (x to the thumb side, y along the fingers)."""
    rest = np.zeros((21, 3))
    rest[list(KNUCKLES)] = [[30, 25, 8], [24, 92, 0], [3, 96, 0], [-16, 89, 0], [-33, 77, 0]]
    rest[2:5] = np.outer([38, 30, 26], [0.64, 0.77, 0.0])
    for knuckle, lengths in ((5, (42, 25, 22)), (9, (46, 28, 23)), (13, (42, 27, 23)), (17, (32, 20, 20))):
        rest[knuckle + 1:knuckle + 4] = np.outer(lengths, [0.0, 1.0, 0.0])
    return rest


class ToyHand:
    """joints(rotations, shape) -> 21 points with the wrist at the origin, in mm.

    shape[:, 0] is the overall size (+1 makes the hand 5 % bigger); shape[:, 1] is the finger length relative to
    the palm (+1 makes the fingers 4 % longer).  MANO has ten such numbers; two are enough to show the mechanism.
    """
    SIZE_STEP = 0.05
    FINGER_STEP = 0.04
    REST = _rest_offsets()
    FINGER_BONE = np.array([i != 0 and i not in KNUCKLES for i in range(21)])

    def rest(self, shape: np.ndarray) -> np.ndarray:
        rest = self.REST[None] * (1.0 + self.SIZE_STEP * shape[:, 0])[:, None, None]
        rest[:, self.FINGER_BONE] *= (1.0 + self.FINGER_STEP * shape[:, 1])[:, None, None]
        return rest

    def joints(self, rotations: np.ndarray, shape: np.ndarray) -> np.ndarray:
        """Forward kinematics.  rotations (n, 16, 3, 3), shape (n, 2) -> points (n, 21, 3)."""
        rest = self.rest(shape)
        turn = np.empty((len(rotations), 21, 3, 3))
        points = np.zeros((len(rotations), 21, 3))
        turn[:, 0] = rotations[:, 0]
        for i in range(1, 21):
            parent = PARENT[i]
            points[:, i] = points[:, parent] + np.einsum('nij,nj->ni', turn[:, parent], rest[:, i])
            if i in ROTATION_AT:
                turn[:, i] = turn[:, parent] @ rotations[:, ROTATION_AT[i]]
        return points


# ----------------------------------------------------------------------------------------------------------------------
# The method
# ----------------------------------------------------------------------------------------------------------------------
def pose_only_update(hand, rotations_update: np.ndarray, shape_original: np.ndarray) -> np.ndarray:
    """At use time: the finger pose of the updated tracker on the hand size of the original tracker.

    Both heads share one frozen image backbone in the project, so the original's shape costs one extra small head
    pass per frame.  Pass a shape measured once for the operator in place of shape_original to use a measured size.
    """
    return hand.joints(rotations_update, shape_original)


def best_turn(a: np.ndarray, b: np.ndarray, points=PALM) -> np.ndarray:
    """Per row, the rotation (n, 3, 3) that best turns the chosen points of a onto those of b (no shift, no re-size)."""
    idx = list(points)
    h = np.einsum('nki,nkj->nij', a[:, idx], b[:, idx])
    u, _, vt = np.linalg.svd(h)
    v = vt.transpose(0, 2, 1)
    flip = np.ones((len(a), 3))
    flip[:, 2] = np.sign(np.linalg.det(v @ u.transpose(0, 2, 1)))
    return (v * flip[:, None, :]) @ u.transpose(0, 2, 1)


def same_hand_target(hand, rotations_label: np.ndarray, shape_original: np.ndarray, joints_label: np.ndarray) -> np.ndarray:
    """Training target for one labelled frame: the labelled finger pose on the ORIGINAL tracker's hand.

    The labelled joints (which belong to another person, with another hand size) are used only to turn the hand the
    right way.  Their size never enters the target.
    """
    finger_pose = rotations_label.copy()
    finger_pose[:, 0] = np.eye(3)
    joints = hand.joints(finger_pose, shape_original)
    turn = best_turn(joints, joints_label - joints_label[:, :1])
    return np.einsum('nij,nkj->nki', turn, joints)


def same_hand_loss(hand, rotations_trained: np.ndarray, shape_original: np.ndarray, target: np.ndarray) -> float:
    """Position loss between two poses of the same hand (mean absolute difference, mm)."""
    return float(np.abs(hand.joints(rotations_trained, shape_original) - target).mean())


# ----------------------------------------------------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------------------------------------------------
def usual_error(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The usual hand error (PA-MPJPE): mean distance after the best turn, shift AND RE-SIZE of x onto y, per frame."""
    xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(np.einsum('nki,nkj->nij', xc, yc))
    v = vt.transpose(0, 2, 1)
    flip = np.ones((len(x), 3))
    flip[:, 2] = np.sign(np.linalg.det(v @ u.transpose(0, 2, 1)))
    turn = (v * flip[:, None, :]) @ u.transpose(0, 2, 1)
    scale = (s * flip).sum(1) / (xc ** 2).sum((1, 2))
    moved = scale[:, None, None] * np.einsum('nij,nkj->nki', turn, xc)
    return np.linalg.norm(moved - yc, axis=-1).mean(1)


def unscaled_error(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean distance with the wrists together and the palm turned onto the true palm, WITHOUT re-sizing, per frame."""
    a, b = x - x[:, :1], y - y[:, :1]
    turn = best_turn(a, b)
    return np.linalg.norm(np.einsum('nij,nkj->nki', turn, a) - b, axis=-1).mean(1)


def hand_size(joints: np.ndarray) -> np.ndarray:
    """Summed length of the 20 bones, per frame."""
    return sum(np.linalg.norm(joints[:, child] - joints[:, parent], axis=-1) for parent, child in BONES)


# ----------------------------------------------------------------------------------------------------------------------
# Two ways to turn a hand into robot commands (small stand-ins for a real retargeter)
# ----------------------------------------------------------------------------------------------------------------------
def joint_angle_commands(rotations: np.ndarray) -> np.ndarray:
    """Joint-angle mode: each robot joint takes the bend of one finger joint (degrees).  Hand size plays no part."""
    trace = np.trace(rotations[:, 1:], axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


class ToyRobotFinger:
    """Fingertip mode: a three-link robot finger curls until its tip is as far from its base as the human fingertip
    is from its knuckle, times a fixed scale (real retargeters also use one fixed scale per robot, not per person)."""
    LINKS = (50.0, 30.0, 25.0)

    def __init__(self, hand: ToyHand):
        curl = np.radians(np.linspace(0.0, 100.0, 401))
        l1, l2, l3 = self.LINKS
        reach = np.abs(l1 + l2 * np.exp(1j * curl) + l3 * np.exp(2j * curl))
        assert (np.diff(reach) < 0).all(), 'the reach must fall as the finger curls'
        self._reach, self._curl_deg = reach[::-1], np.degrees(curl)[::-1]
        mean_hand = hand.joints(np.tile(np.eye(3), (1, 16, 1, 1)), np.zeros((1, 2)))[0]
        self._scale = sum(self.LINKS) / np.linalg.norm(mean_hand[list(TIPS)] - mean_hand[list(KNUCKLES)], axis=-1)

    def commands(self, joints: np.ndarray) -> np.ndarray:
        """Curl of the five robot fingers (degrees) for hands given as points (n, 21, 3)."""
        human_reach = np.linalg.norm(joints[:, list(TIPS)] - joints[:, list(KNUCKLES)], axis=-1)
        return np.interp(human_reach * self._scale, self._reach, self._curl_deg)


# ----------------------------------------------------------------------------------------------------------------------
# Synthetic demo
# ----------------------------------------------------------------------------------------------------------------------
def rotation(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) about unit axes (..., 3) by angles in radians (...)."""
    x, y, z = np.moveaxis(axis, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(axis.shape[:-1] + (3, 3))
    s, c = np.sin(angle)[..., None, None], np.cos(angle)[..., None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def random_rotation(rng: np.random.Generator, shape: tuple, spread_deg: float) -> np.ndarray:
    """Small random rotations: random axis, angle drawn from a normal with the given spread in degrees."""
    axis = rng.normal(size=shape + (3,))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    return rotation(axis, np.radians(rng.normal(0.0, spread_deg, size=shape)))


def make_people(rng: np.random.Generator, people: int, frames: int):
    """True hands: each person has an own hand size; every frame is a hand at work (fingers bent 15 to 80 degrees)."""
    n = people * frames
    shape = np.repeat(rng.normal(size=(people, 2)), frames, axis=0)
    rotations = np.empty((n, 16, 3, 3))
    rotations[:, 0] = random_rotation(rng, (n,), 60.0)
    bend_axis = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (n, 15, 3))
    rotations[:, 1:] = rotation(bend_axis, -np.radians(rng.uniform(15.0, 80.0, size=(n, 15)))) @ random_rotation(rng, (n, 15), 4.0)
    return rotations, shape


def demo(seed: int = 0, people: int = 240, frames: int = 20) -> dict:
    """Four tracker versions on synthetic people.  Assumptions, chosen to mirror what the project measured:
    the original tracker cannot see hand size in one photo (it gives everyone nearly the mean hand); the routine
    update has a better pose (about 14 % on the usual score) but draws every hand 7 % smaller (the project's
    measured median is 0.927).  Many people are drawn so that the group's average hand is the average hand; with a
    handful of small-handed people a shrunken hand can come out closer by luck, which is why the project counts
    people and not only frames."""
    rng = np.random.default_rng(seed)
    hand = ToyHand()
    robot = ToyRobotFinger(hand)
    n = people * frames
    rot_true, shape_true = make_people(rng, people, frames)
    true = hand.joints(rot_true, shape_true)

    def noisy(spread_deg):
        return rot_true @ random_rotation(rng, (n, 16), spread_deg)

    rot_original, rot_update = noisy(10.0), noisy(8.6)
    shape_original = rng.normal(0.0, 0.2, size=(n, 2))
    shrink = (0.927 - 1.0) / ToyHand.SIZE_STEP
    shape_update = np.array([shrink, 0.0]) + rng.normal(0.0, 0.2, size=(n, 2))
    versions = {
        'original tracker': (rot_original, hand.joints(rot_original, shape_original)),
        'routine update': (rot_update, hand.joints(rot_update, shape_update)),
        'pose-only update (ours)': (rot_update, pose_only_update(hand, rot_update, shape_original)),
        'ours + size measured once': (rot_update, pose_only_update(hand, rot_update, shape_true)),
    }
    table = {}
    for name, (rot, joints) in versions.items():
        table[name] = {
            'usual_mm': float(usual_error(joints, true).mean()),
            'unscaled_mm': float(unscaled_error(joints, true).mean()),
            'size_ratio': float(np.median(hand_size(joints) / hand_size(true))),
            'fingertip_deg': float(np.abs(robot.commands(joints) - robot.commands(true)).mean()),
            'joint_angle_deg': float(np.abs(joint_angle_commands(rot) - joint_angle_commands(rot_true)).mean()),
        }
    return table


def print_table(table: dict) -> None:
    print('SYNTHETIC DEMO (toy hand, toy robot finger): an illustration of the mechanism, not project results\n')
    head = ('tracker version', 'usual score', 'no re-sizing', 'hand size', 'robot error', 'robot error')
    sub = ('', '(PA, mm)', '(mm)', '(over true)', 'fingertip mode', 'joint-angle mode')
    print('{:28s}{:>13s}{:>14s}{:>13s}{:>16s}{:>18s}'.format(*head))
    print('{:28s}{:>13s}{:>14s}{:>13s}{:>16s}{:>18s}'.format(*sub))
    for name, row in table.items():
        print('{:28s}{:13.2f}{:14.2f}{:13.3f}{:15.2f}°{:17.2f}°'.format(
            name, row['usual_mm'], row['unscaled_mm'], row['size_ratio'], row['fingertip_deg'], row['joint_angle_deg']))
    base, routine, ours, measured = (table[name] for name in table)

    def change(key, row):
        d = (row[key] - base[key]) / base[key] * 100.0
        return f'{abs(d):.0f} % {"lower" if d < 0 else "higher"}'

    print('\nAgainst the original tracker (errors: lower is better):')
    print(f"  usual score         routine update {change('usual_mm', routine)}: the score re-sizes each hand, so it cannot see the shrink")
    print(f"  robot, fingertip    routine update {change('fingertip_deg', routine)};  pose-only update {change('fingertip_deg', ours)};"
          f"  with the size measured once {change('fingertip_deg', measured)}")
    print(f"  robot, joint-angle  all three updated versions {change('joint_angle_deg', ours)}: this mode never sees hand size")


# ----------------------------------------------------------------------------------------------------------------------
# Self-checks
# ----------------------------------------------------------------------------------------------------------------------
def self_check() -> None:
    rng = np.random.default_rng(1)
    hand = ToyHand()
    rot, shape = make_people(rng, people=4, frames=50)
    joints = hand.joints(rot, shape)
    flat = np.tile(np.eye(3), (len(rot), 16, 1, 1))

    assert np.allclose(hand_size(joints), hand_size(hand.joints(flat, shape))), 'a pose must not change bone lengths'
    assert np.allclose(joints[:, 0], 0.0), 'the wrist is the origin'

    small = 0.9 * joints
    assert usual_error(small, joints).max() < 1e-9, 'the usual score cannot see a hand that is 10 % too small'
    assert unscaled_error(small, joints).min() > 1.0, 'the measure without re-sizing can'

    robot = ToyRobotFinger(hand)
    assert np.abs(robot.commands(small) - robot.commands(joints)).mean() > 1.0, 'fingertip mode depends on hand size'

    shape_original = np.zeros_like(shape)
    target = same_hand_target(hand, rot, shape_original, joints)
    for factor in (0.8, 1.25):
        resized_label = factor * joints
        assert np.allclose(same_hand_target(hand, rot, shape_original, resized_label), target), \
            'the training target must not change when the labelled hand is re-sized'
    same_size = hand.joints(rot, np.stack([shape[:, 0], np.zeros(len(shape))], 1))
    target = same_hand_target(hand, rot, shape_original, same_size)
    assert same_hand_loss(hand, rot, shape_original, target) < 1e-9, 'the right pose has zero loss at any hand size'
    worse = rot @ random_rotation(rng, rot.shape[:2], 8.0)
    assert same_hand_loss(hand, worse, shape_original, target) > 0.5, 'a wrong pose has a loss'

    for seed in (1, 2, 3):
        base, routine, ours, measured = demo(seed=seed).values()
        assert routine['usual_mm'] < base['usual_mm'], 'the routine update wins on the usual score'
        assert routine['fingertip_deg'] > base['fingertip_deg'], 'and loses on the robot in fingertip mode'
        assert ours['fingertip_deg'] < min(base['fingertip_deg'], routine['fingertip_deg']), 'keeping the size turns that around'
        assert measured['fingertip_deg'] < ours['fingertip_deg'], 'a measured size helps more'
        assert abs(ours['joint_angle_deg'] - routine['joint_angle_deg']) < 1e-9, 'joint-angle mode never sees hand size'
    print('all self-checks passed')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--check', action='store_true', help='run the self-checks instead of the demo')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.check:
        self_check()
    else:
        print_table(demo(seed=args.seed))


if __name__ == '__main__':
    main()
