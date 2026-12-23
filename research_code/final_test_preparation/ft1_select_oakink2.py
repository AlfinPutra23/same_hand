"""
ft1_select_oakink2.py -- FT1, CPU: fixes which OakInk2 recordings are used, from the public file lists alone, before any file
of a recording is read.  Keeps a copy of the two lists (the "data" and "anno_preview" folders of Hugging Face
kelvin34501/OakInk-v2, fetched without an account) in runs/ft1/src and writes outputs/ft1_oakink2_selection.json once.
Usage: hamer_venv/bin/python -I -B scripts/ft1_select_oakink2.py --tree-data <json> --tree-anno <json>
The draw rule is ft1_common.draw.  No tracker runs here.
No comment follows code on the same line.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree-data', required=True)
    ap.add_argument('--tree-anno', required=True)
    a = ap.parse_args()
    assert not os.path.exists(C.SELECTION), 'the selection exists: never rewritten'
    kept = {}
    for key, src in (('data', a.tree_data), ('anno_preview', a.tree_anno)):
        dst = C.allowed_write(f'{C.SRC}/oakink2_file_list_{key}.json')
        assert not os.path.exists(dst), ('a kept file list exists', dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)
        kept[key] = dst
    tree_data = json.load(open(kept['data']))
    tree_anno = json.load(open(kept['anno_preview']))
    people, order, counts = C.draw(tree_data, tree_anno)
    first = {p: order[p][:C.LOOKAHEAD] for p in people}
    rec = {'item': 'FT1', 'what': 'OakInk2 recordings for a second group of people not used to develop the same-hand update',
           'source': f'https://huggingface.co/datasets/{C.REPO}', 'licence': C.LICENCE,
           'rule': ('per person, the recordings whose video file is at most cap_bytes and that have a label file, sorted by name, '
                    'permuted by one RandomState(seed) walked through the people in sorted order; the first per_person usable '
                    'recordings in that order are used; lookahead recordings per person have their label files fetched first'),
           'seed': C.SEED, 'cap_bytes': C.CAP_BYTES, 'per_person': C.PER_PERSON, 'lookahead': C.LOOKAHEAD,
           'frames_per_person': C.FRAMES_PER_PERSON, 'min_eligible': C.MIN_ELIGIBLE, 'people': people, 'counts': counts,
           'first': first, 'order': {p: [e['seq'] for e in order[p]] for p in people},
           'first_video_bytes': int(sum(e['video']['bytes'] for p in people for e in order[p][:C.PER_PERSON])),
           'first_label_bytes': int(sum(e['labels']['bytes'] for p in people for e in first[p])),
           'file_lists': {k: {'path': os.path.relpath(v, C.ROOT), 'sha256': C.sha256_file(v)} for k, v in kept.items()},
           'facts_the_rules_must_state': [
               'the project used OakInk2 in October and November 2026 for another question; those records are on the owner workstation',
               'its rotation labels follow another convention than HaMeR; position-based measures do not depend on it'],
           'nothing_read': 'no recording file was opened and no tracker was run before this record was written',
           'script_sha256': {n: C.sha256_file(f'{C.SCRIPTS}/{n}') for n in ('ft1_common.py', 'ft1_select_oakink2.py')},
           'written': C.now_stamps()}
    C.write_json_once(C.SELECTION, rec)
    C.log('people', people)
    for p in people:
        C.log(p, counts[p], [(e['seq'][-31:], round(e['video']['bytes'] / 1e9, 2)) for e in first[p]])
    C.log('first two videos per person', round(rec['first_video_bytes'] / 1e9, 1), 'GB; first label files', round(rec['first_label_bytes'] / 1e9, 2), 'GB')
    return 0


if __name__ == '__main__':
    sys.exit(main())
