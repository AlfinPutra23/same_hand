"""
ft1_plan.py -- FT1, CPU: writes outputs/ft1_oakink2_plan.json once, before the OakInk2 test folder is built.  It pins the
scripts that build the folder (their SHA-256), the selection record and the record of chosen recordings, and states the
rules of the build in words.  ft1_common.check_plan refuses a build if a pinned script changed afterwards.
Usage: hamer_venv/bin/python -I -B scripts/ft1_plan.py
No tracker runs here.
No comment follows code on the same line.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C
import ft1_build_oakink2 as B
import ra1_common as C1

PINNED = ('ft1_common.py', 'ft1_build_oakink2.py', 'ha1_size_swap.py', 'gs1_common.py', 'ra1_common.py')


def main():
    assert not os.path.exists(C.PLAN), 'the plan exists: never rewritten'
    sel_sha, sel = C.load_selection()
    assert C.is_readonly(B.CHOSEN), 'the record of chosen recordings is writable'
    rec = {'item': 'FT1', 'what': 'plan of the OakInk2 test folder oakink2_new9: images and labels only, no tracker',
           'cell': C.CELL, 'selection_sha256': sel_sha, 'chosen_sha256': C.sha256_file(B.CHOSEN),
           'scripts': {n: C.sha256_file(f'{C.SCRIPTS}/{n}') for n in PINNED},
           'constants': {'seed': C.SEED, 'frames_per_person': C.FRAMES_PER_PERSON, 'min_side_px': B.MIN_SIDE_PX, 'cap_bytes': C.CAP_BYTES,
                         'recordings_per_person': C.PER_PERSON, 'min_eligible': C.MIN_ELIGIBLE, 'image': [C.W, C.H], 'cameras': list(C.CAMS),
                         'crop_pad': C1.CROP_PAD, 'crop_size': C1.CROP_SIZE, 'tol_mm': B.TOL_MM},
           'rules': {
               'true_hand': 'the trackers own hand arithmetic (16 joints from the shaped rest hand, 5 fingertip points of the posed surface as HaMeR takes them, OpenPose order) on the labelled rotations and shape numbers of OakInk2; world position = wrist-relative joints + labelled wrist position',
               'eligible': 'a frame of frame_id_list with a finite right-hand label, all 21 joints in front of the camera and inside the image, a crop square of at least min_side_px, and its image present in the video file; no hidden-hand rule because OakInk2 has no hand masks',
               'draw': 'per person, candidates sorted by (recording, camera serial, frame); one RandomState(seed) walked through the people in sorted order; choice(n, min(n, frames_per_person), replace=False), sorted',
               'crop': 'ra1_common.crop_gt on the 21 projected joints, JPEG quality 95, as every other test folder',
               'checks': 'two hand arithmetics agree within tol_mm; camera-frame rotations rebuild camera-frame joints within tol_mm; proper rotations; the draw rule reproduces the selection; the check sheet is looked at by eye'},
           'read_before_this_plan': 'the label files of the 18 chosen recordings (convention checks and frame counts) and the images of one recording in a dry run of the crop code; no tracker was run on any OakInk2 image and no hand size of a person was printed',
           'not_done_here': 'no tracker version is run and no result is read; the rules and predictions of the final test are written and approved by the owner first',
           'facts_the_rules_must_state': sel['facts_the_rules_must_state'] + ['hands are small in the three fixed cameras (crop squares near 110 to 140 px) and large in the head camera (near 300 px)'],
           'written': C.now_stamps()}
    C.write_json_once(C.PLAN, rec)
    C.log('plan written', C.PLAN, C.sha256_file(C.PLAN)[:16])
    return 0


if __name__ == '__main__':
    sys.exit(main())
