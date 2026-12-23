# Research code: reading copies

These files are copied from the project as they were on 23 December 2026. They are here to be read. They import
other project modules (`ra1_common`, `ra1_model`, `ra9_score` and others) and read data, model weights and records
that are not in this repository, so they do not run alone.

One line was changed for this copy: the default of `RAW` in `final_test_preparation/ft1_common.py`, a path on the
project's server, is now a placeholder.

File names keep the project's short prefixes: `ha1` is the study of the same-hand update, `ft1` is the
preparation of its final test, and `ra…` in comments names earlier studies. "The owner" in the comments is the
person who runs the project and approves each test.

## method/

| File | What it does |
|---|---|
| `ha1_terms.py` | The training arithmetic of the method (torch): joints of given rotations on given shape numbers, the best palm turn, and the training target "the labelled finger pose on the original's hand" |
| `ha1_size_swap.py` | The at-use form: a stored update's rotations on the original's shape numbers, with a numpy MANO forward pass, and the measures (re-sized error, error without re-sizing, hand size, pinch width) |
| `ha1_train_hamer.py` | The training script of the same-hand update for a HaMeR head on a frozen image backbone |
| `ha1_robot_error.py` | Robot error of the rebuilt hands against the true hand's commands, with intervals over people and videos |

## final_test_preparation/

The final test uses people who were not used to develop the method. These scripts only prepare its pictures and
labels. No tracker runs in them and no result is read.

| File | What it does |
|---|---|
| `ft1_common.py` | Paths, write-once guards, the recording draw, and a restricted reader for the dataset's label files |
| `ft1_select_oakink2.py` | Fixes which recordings are used from the public file lists, before any recording is read |
| `ft1_fetch_oakink2.py` | Downloads the chosen files and checks each against the public size and SHA-256 |
| `ft1_build_oakink2.py` | First build of the test folder: eligible camera frames, hand crops, labels, check sheets |
| `ft1_plan.py` | Pins the build scripts by checksum and states the build rules before the build |
| `ft1_visible_oakink2.py` | Hidden-hand measure: draws the labelled objects and the other hand into a depth image and counts how many of the hand's 778 surface points the camera can see |
| `ft1_build_oakink2_v2.py` | Second build, with the hidden-hand rule added (fixed before its counts were known) |
| `ft1_contact_oakink2.py` | Distance from the hand's surface to the nearest object surface, to mark the frames in which the hand touches an object |
