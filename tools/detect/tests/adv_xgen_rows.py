#!/usr/bin/env python3
"""Another detector generation's audit verdicts in a crop build.

The dog-bin build joins ONE detect store (the ledgers are pinned to gen 1),
and until 2026-12-02 the gate audit of every other generation was left out:
the 1,059 gen-2 verdicts -- nine in ten of them "not a dog", the goats, cows
and cats the gen-2 gate lets through -- trained nothing. They are read now as
XGEN rows, keyed 'g<gen>d<n>' (crop_sources.xgen_key), and that key is the
whole defence: gen-2's d3 on a frame is NOT gen-1's d3 on it, so an xgen row
must never be one box with anything by key, only by box overlap.

  X1  the key and the crop name: an xgen uid parses, and is not a 'd' key
  X2  dedup: an xgen row is not joined to the same-numbered gen-1 box; it IS
      joined to the gen-1 box it overlaps (same label keeps one, two labels
      drop both), by the DETECTOR's box (pool_box), not a redraw
  X3  vetoes: another generation's veto is renamed (xgen_vetoes) and drops a
      row only where the boxes overlap -- never by an equal 'd<n>'
  X4  the one-generation assertions (apply_box_vetoes, check_rows) still
      stop two generations of plain 'd' keys, and let xgen rows through
  X5  the frozen leak test set is held out whatever --test-set says
  X6  the evaluator's statistics against hand-worked values
  X7  the collected manifest is not refused for a gen-1 double-boxed pair
      the dedup joins (the first dog-bin build since that assertion was
      written, 2026-12-02, died on 4 such pairs before any dedup ran)

Synthetic rows in a temp directory. Each check returns a list of failures;
the MUTANTS section puts each old behaviour back and requires its check to
FAIL.

Run: python tools/detect/tests/adv_xgen_rows.py   (mp14 env)
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))

import build_dataset as bd                    # noqa: E402
import crop_sources as cs                     # noqa: E402
import eval_crop_testset as ev                # noqa: E402
import rebuild_crop_dataset as rcd            # noqa: E402

TMP = tempfile.mkdtemp(prefix='adv_xgen_rows_')
IID = '100000000001'
BOX = (100, 100, 300, 300)
FAR = (600, 600, 800, 800)
NEAR = (110, 110, 310, 310)          # IoU 0.82 with BOX
_SEED = [5000]


def _img(path, seed):
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, size=(40, 48, 3), dtype=np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(a).save(path, 'JPEG', quality=95)
    return path


def row(det='d0', label='dog', box=BOX, gen=1, source='gate_audit',
        iid=IID, pool_box='same', framing='audit_full', seq='S1'):
    _SEED[0] += 1
    uid = cs.uid_for(source, iid, det)
    path = _img(os.path.join(TMP, 'crops', '%d' % _SEED[0], uid), _SEED[0])
    sha, dh, wh = cs.describe(path)
    r = {'uid': uid, 'path': path, 'label': label, 'family': 'dogbin',
         'source': source, 'image_id': iid, 'det_key': det, 'sequence': seq,
         'seq_status': 'manifest', 'box': list(box) if box else None,
         'frame': None, 'framing': framing, 'crop_wh': wh, 'sha256': sha,
         'dhash': dh, 'band': None, 'p_model': None, 'aimed': False,
         'split': 'train',
         'provenance': {'ledger': 'verdicts.jsonl', 'key_or_task_id': iid,
                        'by': 't', 'ts': 0, 'gen': gen}}
    if pool_box == 'same':
        pool_box = box
    if pool_box:
        r['pool_box'] = list(pool_box)
    return r


def xrow(n=0, label='not_dog', box=BOX, gen=2, **kw):
    return row(det=cs.xgen_key(gen, n), label=label, box=box, gen=gen, **kw)


def _uids(rows):
    return sorted(r['uid'] for r in rows)


# --------------------------------------------------------------- X1 the key
def check_key():
    bad = []
    k = cs.xgen_key(2, 7)
    if k != 'g2d7':
        bad.append('xgen_key(2, 7) is %r' % (k,))
    if k.startswith('d'):
        bad.append('an xgen key reads as a plain detector key')
    uid = cs.uid_for('gate_audit', IID, k)
    if cs.parse_name(uid) != (IID, k):
        bad.append('%s parses to %r' % (uid, cs.parse_name(uid)))
    if not cs.joined_by_overlap({'source': 'gate_audit', 'det_key': k}):
        bad.append('an xgen row is not joined by overlap')
    if cs.joined_by_overlap({'source': 'gate_audit', 'det_key': 'd7'}):
        bad.append('a plain detector row is joined by overlap')
    if not cs.joined_by_overlap({'source': 'ls_box', 'det_key': 'b0'}):
        bad.append('a drawn box is no longer joined by overlap')
    for junk in ('g2', 'gd3', 'g2d', 'xg2d3', 'g2d3x'):
        if cs.XGEN_KEY_RE.match(junk):
            bad.append('%r passes for an xgen key' % (junk,))
        if cs.parse_name('ga_%s_%s.jpg' % (IID, junk)) is not None:
            bad.append('ga_..._%s.jpg parses as a crop name' % (junk,))
    return bad


# ------------------------------------------------------------- X2 the dedup
def check_dedup_not_by_number(dedup=None):
    """gen-1 d0 (a dog, at BOX) and gen-2 d0 (not a dog, at FAR): two boxes."""
    dedup = dedup or rcd.dedup_rows
    a, b = row('d0', 'dog', BOX), xrow(0, 'not_dog', FAR)
    kept, _, conf, _, _ = dedup([a, b], 0)
    if _uids(kept) != _uids([a, b]):
        return ['same number, boxes apart: kept %s, conflicts %s'
                % (_uids(kept), [c.get('kind') for c in conf])]
    return []


def check_dedup_by_overlap(dedup=None):
    dedup = dedup or rcd.dedup_rows
    bad = []
    # gen-1 d0 and gen-2 d5 on one animal, two verdicts: neither trains
    a, b = row('d0', 'dog', BOX), xrow(5, 'not_dog', NEAR)
    kept, _, conf, _, _ = dedup([a, b], 0)
    if kept:
        bad.append('one box under both labels: kept %s' % (_uids(kept),))
    if not conf:
        bad.append('one box under both labels: no conflict recorded')
    # ...and agreeing: one example, not two
    a, b = row('d0', 'not_dog', BOX), xrow(5, 'not_dog', NEAR)
    kept, _, _, _, _ = dedup([a, b], 0)
    if len(kept) != 1:
        bad.append('one box, one label, two generations: kept %d rows'
                   % (len(kept),))
    # two xgen rows of two generations on one box, no gen-1 row at all
    a, b = xrow(1, 'not_dog', BOX, gen=2), xrow(4, 'not_dog', NEAR, gen=3)
    kept, _, _, _, _ = dedup([a, b], 0)
    if len(kept) != 1:
        bad.append('gen-2 and gen-3 rows of one box: kept %d' % (len(kept),))
    return bad


def check_dedup_pool_box(dedup=None):
    """An xgen row whose reviewer redrew the box wide: it is joined by the
    detector's box (pool_box), which still overlaps gen-1 d0."""
    dedup = dedup or rcd.dedup_rows
    wide = (0, 0, 700, 700)                       # IoU 0.08 with BOX
    a = row('d0', 'dog', BOX)
    b = xrow(5, 'not_dog', wide, pool_box=NEAR, framing='audit_edited')
    kept, _, conf, _, _ = dedup([a, b], 0)
    if kept or not conf:
        return ['a redrawn xgen row is joined by its redraw: kept %s'
                % (_uids(kept),)]
    return []


# ------------------------------------------------------------ X3 the vetoes
def _veto(det, box, gen=2, label='not_dog'):
    return {'image_id': IID, 'det_key': det, 'box': list(box), 'gen': gen,
            'uid': 'veto_%s' % (det,), 'label': label, 'source': 'leash_audit',
            'by': 't', 'ts': 0}


def check_xgen_vetoes(rename=None):
    rename = rename or cs.xgen_vetoes
    bad = []
    # gen-2 says ITS d0 (at FAR) is no dog; gen-1's d0 (at BOX) is a dog
    r = row('d0', 'dog', BOX)
    v = rename([_veto('d0', FAR)])
    if any(str(x.get('det_key') or '').startswith('d') for x in v):
        bad.append('a renamed veto still carries a plain d key: %s'
                   % ([x.get('det_key') for x in v],))
    keep, conf = cs.apply_box_vetoes([r], v, {'dog'}, 'cross_family')
    if not keep or conf:
        bad.append("gen-2's d0 veto dropped gen-1's d0, boxes apart")
    # the same veto over the row's box does drop it
    v = rename([_veto('d9', NEAR)])
    keep, conf = cs.apply_box_vetoes([r], v, {'dog'}, 'cross_family')
    if keep or not conf:
        bad.append('an overlapping veto of another generation dropped '
                   'nothing')
    # a veto with no generation on record: by its box only
    v = rename([dict(_veto('d0', FAR), gen=None)])
    keep, _ = cs.apply_box_vetoes([r], v, {'dog'}, 'cross_family')
    if not keep:
        bad.append('a veto with no generation matched by its d key')
    # drawn-box vetoes pass through untouched
    v = rename([dict(_veto('b0', FAR), gen=None)])
    if v[0]['det_key'] != 'b0':
        bad.append('a drawn veto was renamed to %r' % (v[0]['det_key'],))
    return bad


# ------------------------------------------------- X4 one generation, still
def check_generation_guards():
    bad = []
    r1, r2 = row('d0', 'dog', BOX, gen=1), row('d1', 'dog', FAR, gen=2)
    try:
        cs.apply_box_vetoes([r1, r2], [], {'dog'}, 'cross_family')
        bad.append('apply_box_vetoes took plain d rows of two generations')
    except (SystemExit, ValueError, RuntimeError):
        pass
    try:
        cs.apply_box_vetoes([r1, xrow(1, 'not_dog', FAR)], [], {'dog'},
                            'cross_family')
    except (SystemExit, ValueError, RuntimeError) as e:
        bad.append('apply_box_vetoes refused an xgen row: %s' % (e,))
    two = [f for f in rcd.check_rows([r1, r2])
           if 'detector generations' in str(f)]
    if not two:
        bad.append('check_rows passed plain d rows of two generations')
    one = [f for f in rcd.check_rows([r1, xrow(1, 'not_dog', FAR)])
           if 'detector generations' in str(f)]
    if one:
        bad.append('check_rows counted an xgen row as a second generation')
    return bad


# ------------------------------------------- X7 the manifest, before dedup
def check_precheck(pre=None):
    """One object the gen-1 store boxed twice (d0 and d1): the dedup's to
    join, so the collected manifest is not refused for it -- and the plan
    still is, if the dedup did not."""
    pre = pre or rcd.manifest_precheck
    bad = []
    a, b = row('d0', 'not_dog', BOX), row('d1', 'not_dog', NEAR)
    got = pre([a, b])
    if got:
        bad.append('a double-boxed pair fails the manifest: %s'
                   % (str(got[0])[:80],))
    if not [f for f in rcd.check_rows([a, b]) if 'two det keys' in str(f)]:
        bad.append('check_rows no longer fails a plan holding both')
    kept, _, _, _, _ = rcd.dedup_rows([a, b], 0)
    if len(kept) != 1:
        bad.append('the dedup kept %d of the pair' % (len(kept),))
    # what the dedup does NOT resolve still stops the manifest
    c = row('d0', 'dog', BOX, gen=1)
    c['provenance'] = dict(c['provenance'], ledger=None)
    if not pre([c]):
        bad.append('a row with no provenance ledger passes the manifest')
    return bad


# -------------------------------------------------------- X5 the leak test
def check_leak_reserve():
    # the reserve files stood in for: family_reserves refuses a missing one
    rdir = os.path.join(TMP, 'reserves')
    os.makedirs(rdir, exist_ok=True)
    return _patched(bd, 'D', lambda n: os.path.join(rdir, n), _leak_reserve)


def _leak_reserve():
    bad = []
    names = bd.FAMILIES['dogbin']['reserves']
    if len(names) < 3 or 'leak' not in names[2]:
        return ['dogbin reserves are %r: no frozen leak test set' % (names,)]
    for p in [bd.D(n) for n in names] + [os.path.join(TMP, 'other_test.json'),
                                         os.path.join(TMP, 'more.json')]:
        with open(p, 'w') as fh:
            fh.write('{"keys": [], "sequences": []}')
    leak = os.path.abspath(bd.D(names[2]))
    for kw in ({}, {'test_set': os.path.join(TMP, 'other_test.json')},
               {'extra': [os.path.join(TMP, 'more.json')]}):
        got = [os.path.abspath(p) for p in bd.family_reserves('dogbin', **kw)]
        if leak not in got:
            bad.append('family_reserves(%s) does not hold out %s'
                       % (kw, names[2]))
        if os.path.abspath(bd.D(names[0])) not in got:
            bad.append('family_reserves(%s) lost the acceptance set' % (kw,))
    got = bd.family_reserves('dogbin',
                             test_set=os.path.join(TMP, 'other_test.json'))
    if os.path.abspath(bd.D(names[1])) in [os.path.abspath(p) for p in got]:
        bad.append('--test-set did not replace the default test set')
    return bad


# ------------------------------------------------------- X6 the statistics
def check_stats():
    bad = []
    lo, hi = ev.wilson(8, 10)
    if abs(lo - 0.4902) > 5e-4 or abs(hi - 0.9433) > 5e-4:
        bad.append('wilson(8, 10) = (%.4f, %.4f), not (0.4902, 0.9433)'
                   % (lo, hi))
    # 2 positives, 2 negatives, one pair tied: AUC = (3 + 0.5) / 4
    auc = ev.rank_auc([1, 1, 0, 0], [0.9, 0.4, 0.4, 0.1])
    if abs(auc - 0.875) > 1e-9:
        bad.append('rank_auc with one tie = %r, not 0.875' % (auc,))
    # 6 discordant pairs, 5 one way: exact two-sided p = 2 * 7/64
    a = [True] * 5 + [False] * 1 + [True] * 4
    b = [False] * 5 + [True] * 1 + [True] * 4
    got = ev.mcnemar_exact(a, b)
    p = got['p'] if isinstance(got, dict) else got[-1]
    if abs(p - 0.21875) > 1e-9:
        bad.append('mcnemar_exact(5 vs 1) p = %r, not 0.21875' % (p,))
    return bad


# ------------------------------------------------------------------ mutants
def _patched(obj, name, value, fn):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        return fn()
    finally:
        setattr(obj, name, old)


def _as_plain_d(rows, *a, **k):
    """The old join: another generation's box under its bare number."""
    out = []
    for r in rows:
        m = cs.XGEN_KEY_RE.match(str(r.get('det_key') or ''))
        out.append(dict(r, det_key='d' + m.group(2)) if m else r)
    return rcd.dedup_rows(out, *a, **k)


def _own_box_only(rows, *a, **k):
    return rcd.dedup_rows([{k2: v for k2, v in r.items() if k2 != 'pool_box'}
                           if cs.XGEN_KEY_RE.match(str(r.get('det_key')
                                                       or '')) else r
                           for r in rows], *a, **k)


MUTANTS = [
    ('X2 an xgen row keyed by its bare number',
     lambda: check_dedup_not_by_number(_as_plain_d)),
    ('X2 xgen rows joined to nothing',
     lambda: _patched(rcd, 'joined_by_overlap',
                      lambda r: r.get('source') in rcd.DRAWN_SOURCES,
                      check_dedup_by_overlap)),
    ('X2 an xgen row joined by its redraw',
     lambda: check_dedup_pool_box(_own_box_only)),
    ('X3 other-generation vetoes not renamed',
     lambda: check_xgen_vetoes(lambda v: list(v))),
    ('X7 the manifest refused for what the dedup resolves',
     lambda: check_precheck(lambda rows: [
         f for f in rcd.check_rows([dict(r, split='train') for r in rows],
                                   (), None, None, allow_noseq=True)
         if 'appear more than once' not in f and 'no sequence' not in f])),
    ('X5 --test-set replaces every test set',
     lambda: _patched(bd, 'FAMILIES', dict(bd.FAMILIES, dogbin=dict(
         bd.FAMILIES['dogbin'],
         reserves=bd.FAMILIES['dogbin']['reserves'][:2])),
         check_leak_reserve)),
]


def main():
    checks = [check_key, check_dedup_not_by_number, check_dedup_by_overlap,
              check_dedup_pool_box, check_xgen_vetoes,
              check_generation_guards, check_precheck, check_leak_reserve,
              check_stats]
    bad = []
    try:
        for fn in checks:
            try:
                got = fn()
            except (Exception, SystemExit) as e:   # noqa: BLE001 - report
                got = ['threw %s: %s' % (type(e).__name__, e)]
            for b in got:
                bad.append('%s: %s' % (fn.__name__, b))
            print(('FAIL ' if got else 'ok   ') + fn.__name__)
        for name, fn in MUTANTS:
            try:
                got = fn()
            except (Exception, SystemExit) as e:        # noqa: BLE001
                # a refusal counts: the one-generation guard stops unrenamed
                # vetoes before any of them can match
                got = ['threw %s' % (type(e).__name__,)]
            if not got:
                bad.append('MUTANT %s: the check still passes with the old '
                           'behaviour put back -- it proves nothing' % (name,))
            print(('ok   ' if got else 'FAIL ') + 'mutant ' + name)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    for b in bad:
        print('FAIL ' + b)
    if bad:
        return 1
    print('xgen rows: another generation\'s verdicts join by box overlap '
          'only, and the leak test stays held out (%d checks, %d mutants)'
          % (len(checks), len(MUTANTS)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
