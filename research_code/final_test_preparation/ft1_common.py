"""
ft1_common.py -- FT1, the final test of the same-hand update on people not used to develop it (owner's "sure" of 23 Dec 2026
to a second group of new people).  Paths, write guards, the OakInk2 recording draw and a restricted reader for its label
files.  Pure Python + numpy (torch only inside the label reader, when a label file holds torch tensors).

FT1 scripts of this stage only PREPARE test folders (images and labels).  No tracker runs and no result is read here: the
rules and predictions of the final test are written and approved by the owner first.

OakInk2 (Zhan et al., CVPR 2024; Hugging Face kelvin34501/OakInk-v2, not gated; CC BY-SA 4.0): nine people; neither tracker
was trained on it (it is in neither WiLoR's 14 training sets nor HaMeR's 10).  Two facts the test rules must state:
  1. this project used OakInk2 in October and November 2026 for another question (rotation offsets; heads trained on it);
     those records and that copy are on the owner's workstation, not on this server;
  2. its rotation labels follow another convention than HaMeR's (docs/method_paper/DECISION_MEMO_2026-10-29.md), so
     joint-angle readings on it carry a convention difference; position-based measures do not.
Recording draw (fixed before any file of a recording was read): per person, the recordings whose video file is at most
CAP_BYTES, sorted by name, permuted by one RandomState(SEED) walked through the people in sorted order; the first
PER_PERSON usable recordings in that order are used (usable: ft1_build_oakink2.py).  The cap keeps the download small; it
was set from the public file list alone.
Raw downloads go to the local scratch disk (RAW), never to the shared project disk; only crops and labels are kept.
Everything written by FT1 goes to runs/ft1/* and outputs/ft1_*; every other folder is read only.
No comment follows code on the same line.
"""
import io
import json
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ra1_common as C1

ROOT = C1.ROOT
SCRIPTS = C1.SCRIPTS
FT1 = f'{ROOT}/runs/ft1'
DATA = f'{FT1}/data'
SRC = f'{FT1}/src'
LOGS = f'{FT1}/logs'
WRITABLE = ('data', 'src', 'logs')
SELECTION = f'{ROOT}/outputs/ft1_oakink2_selection.json'
PLAN = f'{ROOT}/outputs/ft1_oakink2_plan.json'
RAW = os.environ.get('FT1_OAKINK2_RAW', '/path/to/local/scratch/oakink2_raw')

REPO = 'kelvin34501/OakInk-v2'
URL = f'https://huggingface.co/datasets/{REPO}/resolve/main'
LICENCE = 'OakInk2 CC BY-SA 4.0'
CELL = 'oakink2_new9'
SEED = 20261223
CAP_BYTES = 3_000_000_000
PER_PERSON = 2
LOOKAHEAD = 3
FRAMES_PER_PERSON = 2000
MIN_ELIGIBLE = 1000
W, H = 848, 480
CAMS = ('allocentric_top', 'allocentric_left', 'allocentric_right', 'egocentric')

sha256_file = C1.sha256_file
now_stamps = C1.now_stamps
log = C1.log
is_readonly = C1.is_readonly
assert_clean_words = C1.assert_clean_words
json_default = C1.json_default


def person_of(name):
    m = re.search(r'__([AO]\d{3})\+\+', name)
    assert m, ('no person code in the recording name', name)
    return m.group(1)


def seq_of(path):
    return os.path.basename(path).rsplit('.', 1)[0]


def _files(tree):
    out = {}
    for r in tree:
        if r.get('type') != 'file':
            continue
        lfs = r.get('lfs') or {}
        assert lfs.get('oid') and lfs.get('size'), ('a listed file has no checksum', r.get('path'))
        out[seq_of(r['path'])] = {'path': r['path'], 'bytes': int(lfs['size']), 'sha256': str(lfs['oid'])}
    return out


def draw(tree_data, tree_anno):
    """The recording order per person, from the two public file lists alone."""
    tars, annos = _files(tree_data), _files(tree_anno)
    people = sorted({person_of(s) for s in tars})
    rs = np.random.RandomState(SEED)
    order, counts = {}, {}
    for p in people:
        mine = sorted(s for s in tars if person_of(s) == p)
        cand = [s for s in mine if tars[s]['bytes'] <= CAP_BYTES and s in annos]
        counts[p] = {'recordings': len(mine), 'at_most_cap_with_labels': len(cand)}
        perm = rs.permutation(len(cand))
        order[p] = [{'seq': cand[i], 'video': tars[cand[i]], 'labels': annos[cand[i]]} for i in perm]
    return people, order, counts


def allowed_write(p):
    a = os.path.abspath(p)
    in_runs = any(a.startswith(f'{FT1}/{d}' + os.sep) or a == f'{FT1}/{d}' for d in WRITABLE)
    in_out = os.path.dirname(a) == f'{ROOT}/outputs' and os.path.basename(a).startswith('ft1_')
    assert in_runs or in_out, ('write outside runs/ft1/* and outputs/ft1_*', a)
    return a


def write_json_once(p, obj, readonly=True):
    a = allowed_write(p)
    txt = json.dumps(obj, indent=1, default=json_default)
    assert_clean_words(json.loads(txt))
    os.makedirs(os.path.dirname(a), exist_ok=True)
    with open(a, 'x') as f:
        f.write(txt)
    if readonly:
        os.chmod(a, 0o444)
    return a


def save_npz_once(p, **arrays):
    a = allowed_write(p)
    assert not os.path.exists(a), ('output exists: never rewritten', a)
    os.makedirs(os.path.dirname(a), exist_ok=True)
    tmp = a + '.part.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, a)
    os.chmod(a, 0o444)
    return a


def load_selection():
    assert os.path.exists(SELECTION), 'the OakInk2 selection record is missing'
    assert is_readonly(SELECTION), 'the OakInk2 selection record is writable'
    return sha256_file(SELECTION), json.load(open(SELECTION))


def check_plan():
    assert os.path.exists(PLAN), 'the FT1 OakInk2 plan is missing'
    assert is_readonly(PLAN), 'the FT1 OakInk2 plan is writable'
    plan = json.load(open(PLAN))
    for n, s in plan['scripts'].items():
        assert sha256_file(f'{SCRIPTS}/{n}') == s, ('a pinned script changed after the plan', n)
    return sha256_file(PLAN), plan


def raw_path(kind, seq):
    assert kind in ('anno_preview', 'data'), kind
    return f"{RAW}/{kind}/{seq}.{'pkl' if kind == 'anno_preview' else 'tar'}"


def _safe_storage(b):
    import torch
    return torch.load(io.BytesIO(b), weights_only=True)


ALLOWED = {
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('collections', 'OrderedDict'), ('builtins', 'set'), ('builtins', 'frozenset'), ('builtins', 'slice'),
    ('torch._utils', '_rebuild_tensor_v2'),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('torch.storage', '_load_from_bytes'):
            return _safe_storage
        if (module, name) in ALLOWED:
            if module.startswith('torch'):
                import torch
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refused: {module}.{name}')


def restricted_load(path):
    """Rebuilds plain containers, numpy arrays and torch tensors only, so no code in a downloaded label file can run."""
    with open(path, 'rb') as f:
        return _Restricted(f).load()


def scan_globals(path):
    """The (module, name) pairs a pickle file asks for, read from its opcodes without running anything."""
    import pickletools
    found, recent, memo, top_is_text = {}, [], {}, False
    with open(path, 'rb') as f:
        for op, arg, _ in pickletools.genops(f):
            n = op.name
            if n == 'MEMOIZE':
                memo[len(memo)] = recent[-1] if top_is_text else None
                continue
            if n in ('BINPUT', 'LONG_BINPUT', 'PUT'):
                memo[arg] = recent[-1] if top_is_text else None
                continue
            if n == 'GLOBAL':
                mod, name = arg.split(' ', 1)
                found[(mod, name)] = found.get((mod, name), 0) + 1
                top_is_text = False
            elif n == 'STACK_GLOBAL':
                key = tuple(recent[-2:])
                found[key] = found.get(key, 0) + 1
                top_is_text = False
            elif n in ('SHORT_BINUNICODE', 'BINUNICODE', 'BINUNICODE8', 'UNICODE', 'SHORT_BINSTRING', 'BINSTRING', 'STRING'):
                recent = (recent + [arg])[-2:]
                top_is_text = True
            elif n in ('BINGET', 'LONG_BINGET', 'GET'):
                got = memo.get(arg)
                recent = (recent + [got])[-2:]
                top_is_text = isinstance(got, str)
            else:
                top_is_text = False
    return found
