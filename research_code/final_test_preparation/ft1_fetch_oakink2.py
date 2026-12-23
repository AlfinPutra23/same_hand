"""
ft1_fetch_oakink2.py -- FT1, CPU, network: fetches OakInk2 files named by the selection record from Hugging Face
(kelvin34501/OakInk-v2, public, no account and no token sent) to the local scratch disk (ft1_common.RAW), and checks every
file against the size and SHA-256 of the public file list.  A file is kept under its final name only after both match.
Usage: hamer_venv/bin/python -I -B scripts/ft1_fetch_oakink2.py --kind anno_preview            (label files, lookahead per person)
       hamer_venv/bin/python -I -B scripts/ft1_fetch_oakink2.py --kind data --chosen <json>    (video files of the chosen recordings)
Downloaded files are data only: nothing in them is run, and they sit in a folder that holds no script.
No comment follows code on the same line.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import ft1_common as C


def sha256_big(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def fetch(job):
    kind, seq, meta = job
    dst = C.raw_path(kind, seq)
    if os.path.exists(dst):
        return seq, 'kept', 0.0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + '.part'
    url = f"{C.URL}/{urllib.parse.quote(meta['path'], safe='/')}"
    t0 = time.time()
    for attempt in range(1, 6):
        if os.path.exists(part) and os.path.getsize(part) == meta['bytes']:
            break
        r = subprocess.run(['curl', '-sL', '--fail', '--retry', '3', '--connect-timeout', '30', '-A', 'curl', '-C', '-', '-o', part, url])
        size = os.path.getsize(part) if os.path.exists(part) else 0
        if size == meta['bytes']:
            break
        C.log('retry', attempt, seq[-31:], 'curl exit', r.returncode, 'bytes', size, 'of', meta['bytes'])
        if size > meta['bytes']:
            os.remove(part)
        time.sleep(5 * attempt)
    else:
        return seq, 'failed', time.time() - t0
    got = sha256_big(part)
    if got != meta['sha256']:
        os.rename(part, part + '.badsum')
        return seq, 'checksum differs', time.time() - t0
    os.rename(part, dst)
    os.chmod(dst, 0o444)
    return seq, 'ok', time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=('anno_preview', 'data'))
    ap.add_argument('--chosen', default=None)
    ap.add_argument('--at-once', type=int, default=3)
    a = ap.parse_args()
    _, sel = C.load_selection()
    jobs = []
    if a.kind == 'anno_preview':
        for p in sel['people']:
            for e in sel['first'][p]:
                jobs.append((a.kind, e['seq'], e['labels']))
    else:
        assert a.chosen, 'the video fetch needs the record of the chosen recordings'
        chosen = json.load(open(a.chosen))
        known = {e['seq']: e for p in sel['people'] for e in sel['first'][p]}
        for p in sel['people']:
            for s in chosen['chosen'][p]:
                jobs.append((a.kind, s, known[s]['video']))
    total = sum(j[2]['bytes'] for j in jobs)
    C.log(a.kind, len(jobs), 'files', round(total / 1e9, 2), 'GB ->', C.RAW)
    t0 = time.time()
    bad = 0
    with ThreadPoolExecutor(a.at_once) as pool:
        for seq, status, sec in pool.map(fetch, jobs):
            C.log(status, seq[-31:], f'{sec:.0f}s')
            bad += status not in ('ok', 'kept')
    C.log('done', a.kind, 'files', len(jobs), 'not fetched', bad, f'{time.time() - t0:.0f}s')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
