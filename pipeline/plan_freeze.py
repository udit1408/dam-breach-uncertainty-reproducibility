"""Freeze of the plan files the paper ensembles read (docs/EXPERIMENT_DESIGN.md, preflight gate). The programme updates plans in place (four changed on
3-4 Dec 2026), so the ensemble records SHA-256 of every file in each scenario folder it uses and refuses to run on a changed one.
Usage: plan_freeze.py write DAM [DAM ...]   (writes docs/PLAN_FREEZE.json, one current copy)  |  from ensemble_v2: check(dam, scenario_dir)."""
import sys, json, hashlib, datetime
from pathlib import Path
import os
ROOT = Path(os.environ.get('DAMASTRA_HDF_ROOT', '/Users/mirlab/final_100_dam_hdfs'))   # the same root case.py uses (lock A10)
F = Path(__file__).resolve().parent.parent / 'docs' / 'PLAN_FREEZE.json'
SCENS = ('S_EG_00_REF__S01-FW-REF', 'S_EG_00__S02-FW-PIP', 'S_EG_01__S03-DF-REF', 'S_EG_03__S05-DF-PIP')


def digest(d):
    out = {}
    for p in sorted(Path(d).rglob('*')):
        if p.is_file() and not p.name.startswith('._'):
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
            out[str(p.relative_to(ROOT))] = h.hexdigest()
    return out


def check(dir_):
    """Raise if any file of this scenario folder differs from the freeze (or the folder is not frozen)."""
    fz = json.loads(F.read_text())['files']; d = Path(dir_); rel = str(d.relative_to(ROOT))
    want = {k: v for k, v in fz.items() if k.startswith(rel + '/')}
    if not want: raise SystemExit('plan folder %s is not in docs/PLAN_FREEZE.json' % rel)
    have = digest(d)
    bad = sorted(set(want) ^ set(have)) + sorted(k for k in want if k in have and want[k] != have[k])
    if bad: raise SystemExit('plan files changed since the freeze (%d): %s' % (len(bad), ', '.join(bad[:5])))


if __name__ == '__main__' and sys.argv[1:2] == ['write']:
    sys.path.insert(0, str(Path(__file__).parent)); from case import DAMS
    files = json.loads(F.read_text())['files'] if F.exists() else {}
    for dam in sys.argv[2:]:
        name = DAMS.get(dam, dam)
        for s in SCENS:
            if (ROOT / name / s).is_dir(): files.update(digest(ROOT / name / s))
        sh = ROOT / name / '_shared'
        if sh.is_dir(): files.update(digest(sh))
    F.write_text(json.dumps(dict(written=datetime.datetime.now().isoformat(timespec='seconds'), files=files), indent=1, sort_keys=True)); print('frozen', len(files), 'files ->', F)
