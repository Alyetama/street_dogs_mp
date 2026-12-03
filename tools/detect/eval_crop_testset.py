#!/usr/bin/env python3
"""Score a crop model on a frozen test set, and compare two such scores.

    <vit_python>    tools/detect/eval_crop_testset.py score \\
        --test-set data/dogbin_test_v1.json --vit-model <model dir> --out A.json
    <dogbin_python> tools/detect/eval_crop_testset.py score \\
        --test-set data/dogbin_test_v1.json --weights <run>/weights/best.pt \\
        --out B.json
    python tools/detect/eval_crop_testset.py compare A.json B.json

WHY TWO STEPS. The two kinds of model live in two interpreters: a YOLO
classifier needs ultralytics, a fine-tuned DINOv3 ViT (leash_vit.py) needs
torch + transformers, and no env here has both. So each model is scored where
it runs and leaves a report with EVERY item's p; `compare` needs neither.

A test set is a file reserve_test_set.py wrote: audit verdicts held out by
key, image_id and sequence, of one family (dogbin / leash) and one detector
generation. Each model is handed what production hands it for that box:

  --weights    the audit's full/ crop file -- the detector box cut by
               gate_store.cut_crops, sha256-checked against the frozen value
               -- predicted at the checkpoint's own train imgsz
               (gate_store.model_imgsz). eval_leash.py's --test-set protocol.
  --vit-model  the box re-cut from its FRAME in the model's own framing
               (gate_store.vit_cut_one: the wider crop a ViT model is trained
               on is not in full/), scored through leash_vit.Forward at the
               model's eval batch, after the model's parity check passes.
               The box is the generation's own pool row for the key.

Both are P(positive) -- dog, or leashed -- and the label is the item's human
verdict. A missing crop, a changed sha256, a key with no pool row or a frame
that cannot be read stops the run: a test set that silently shrinks is not
the one the last number was measured on.

`score` prints and records, at threshold 0.5: positive recall, negative
recall (for the gate: dogs kept, not-dogs rejected), balanced accuracy and
ROC AUC where both classes are present, each recall with a Wilson interval,
and the same per band of the detector box's short side. `compare` joins two reports of ONE
test set on their keys and gives the exact McNemar test on per-item
correctness and a paired bootstrap 95% interval on the difference in balanced
accuracy (or, for a one-class set such as the gate's leak test, in that
class's recall).
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

THRESHOLD = 0.5
CLASSES = {'dogbin': ('dog', 'not_dog'), 'leash': ('leashed', 'unleashed')}
SIZE_BANDS = ((0, 32), (32, 64), (64, 96), (96, 128), (128, 192),
              (192, 10 ** 9))
BOOT_REPS = 2000
BOOT_SEED = 20261202


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rank_auc(y, s):
    """ROC AUC by the rank-sum, ties at half; None with one class."""
    pos = [v for v, t in zip(s, y) if t]
    neg = [v for v, t in zip(s, y) if not t]
    if not pos or not neg:
        return None
    order = sorted(range(len(s)), key=lambda i: s[i])
    rank = [0.0] * len(s)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and s[order[j + 1]] == s[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = (i + j) / 2 + 1
        i = j + 1
    r = sum(rank[i] for i in range(len(s)) if y[i])
    return (r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(y, p, t=THRESHOLD):
    n_pos, n_neg = sum(y), len(y) - sum(y)
    tp = sum(1 for v, a in zip(p, y) if a and v >= t)
    tn = sum(1 for v, a in zip(p, y) if not a and v < t)
    out = {'n': len(y), 'n_pos': n_pos, 'n_neg': n_neg}
    if n_pos:
        out['recall_pos'] = tp / n_pos
        out['recall_pos_ci95'] = list(wilson(tp, n_pos))
    if n_neg:
        out['recall_neg'] = tn / n_neg
        out['recall_neg_ci95'] = list(wilson(tn, n_neg))
    if n_pos and n_neg:
        out['balanced_accuracy'] = (tp / n_pos + tn / n_neg) / 2
        out['roc_auc'] = rank_auc(y, p)
    return out


def headline(y, p, idx=None, t=THRESHOLD):
    """The one number a set is compared on: balanced accuracy when it holds
    both classes, else the recall of the class it does hold."""
    idx = range(len(y)) if idx is None else idx
    yy, pp = [y[i] for i in idx], [p[i] for i in idx]
    m = metrics(yy, pp, t)
    for k in ('balanced_accuracy', 'recall_pos', 'recall_neg'):
        if k in m:
            return m[k]
    return None


def mcnemar_exact(ok_a, ok_b):
    """(only a right, only b right, two-sided exact p)."""
    b = sum(1 for x, z in zip(ok_a, ok_b) if x and not z)
    c = sum(1 for x, z in zip(ok_a, ok_b) if z and not x)
    n = b + c
    if not n:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def bootstrap_diff(y, pa, pb, reps=BOOT_REPS, seed=BOOT_SEED):
    """95% interval of headline(a) - headline(b), items resampled in pairs."""
    rng = random.Random(seed)
    n = len(y)
    out = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        a, b = headline(y, pa, idx), headline(y, pb, idx)
        if a is not None and b is not None:
            out.append(a - b)
    out.sort()
    if not out:
        return None
    return [out[int(0.025 * (len(out) - 1))], out[int(0.975 * (len(out) - 1))]]


# ── the test set ────────────────────────────────────────────────────────────
def load_test_set(path):
    with open(path) as fh:
        doc = json.load(fh)
    fam = doc.get('family')
    if fam not in CLASSES:
        raise SystemExit('%s: family %r is not one of %s'
                         % (path, fam, sorted(CLASSES)))
    pos, neg = CLASSES[fam]
    items, bad = [], []
    for it in doc.get('items') or ():
        iid, _, di = str(it.get('key')).partition('#')
        if not iid.isdigit() or not di.isdigit() or \
                it.get('label') not in (pos, neg):
            bad.append(it.get('key'))
            continue
        items.append(dict(it, image_id=iid, det_idx=int(di)))
    if bad or not items:
        raise SystemExit('%s: %d item(s) with a bad key or label (e.g. %s)'
                         % (path, len(bad), bad[:3]))
    return doc, fam, items


def audit_paths(doc):
    import fn_audit as fa
    gen = int(doc.get('gen') or 1)
    return fa.paths(doc.get('stage') or fa.DEFAULT_STAGE, gen=gen), gen


def pool_boxes(pool_path, items):
    """{(image_id, det_idx): (x1, y1, x2, y2, cell, drive)} off the audit
    pool, with pyarrow -- the ViT interpreter has no duckdb."""
    import pyarrow.dataset as ds
    import pyarrow as pa
    want = {(it['image_id'], it['det_idx']) for it in items}
    ids = pa.array(sorted({i for i, _ in want}))
    tbl = ds.dataset(pool_path).to_table(
        columns=['image_id', 'det_idx', 'x1', 'y1', 'x2', 'y2', 'cell',
                 'drive'],
        filter=ds.field('image_id').isin(ids)).to_pydict()
    out = {}
    for i in range(len(tbl['image_id'])):
        k = (str(tbl['image_id'][i]), int(tbl['det_idx'][i]))
        if k in want:
            out[k] = (tbl['x1'][i], tbl['y1'][i], tbl['x2'][i], tbl['y2'][i],
                      tbl['cell'][i], tbl['drive'][i])
    return out


def locate(doc, items, need_file, need_frame):
    """Give every item its box, its full/ crop and its frame; stop on any
    that is missing or is not the frozen file."""
    import crop_sources as cs
    P, gen = audit_paths(doc)
    pool = pool_boxes(P['pool'], items)
    roots = cs.drive_roots() if need_frame else {}
    bad = []
    for it in items:
        row = pool.get((it['image_id'], it['det_idx']))
        if row is None:
            bad.append('%s: no pool row' % it['key'])
            continue
        it['box'] = [float(v) for v in row[:4]]
        it['short_side'] = min(row[2] - row[0], row[3] - row[1])
        if need_file:
            f = os.path.join(P['full'], '%s_%d.jpg' % (it['image_id'],
                                                       it['det_idx']))
            if not os.path.isfile(f):
                bad.append('%s: no full/ crop' % it['key'])
            elif it.get('sha256') and sha256(f) != it['sha256']:
                bad.append('%s: full/ crop is not the frozen file'
                           % it['key'])
            it['file'] = f
        if need_frame:
            fp = cs.frame_path(roots, row[4], row[5], it['image_id'])
            if not fp or not os.path.isfile(fp):
                bad.append('%s: frame not on disk (%s)' % (it['key'], fp))
            it['frame'] = fp
    if bad:
        raise SystemExit('%d test item(s) cannot be scored as frozen (e.g. '
                         '%s) -- nothing was scored'
                         % (len(bad), '; '.join(bad[:3])))
    return gen


# ── the two kinds of model ──────────────────────────────────────────────────
def score_vit(model_dir, fam, items, device, workers=4):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    import leash_vit as lv
    import gate_store as gs
    cfg = lv.read_config(model_dir)
    if lv.family_of(cfg) != fam:
        raise SystemExit('%s is a %s model; the test set is %s'
                         % (model_dir, lv.family_of(cfg), fam))
    vspec = lv.spec(model_dir)
    net, cfg, dev = lv.load(model_dir, device)
    fwd = lv.Forward(net, cfg, dev)
    gap, n_par = lv.parity_check(
        fwd, lambda f, b: gs.vit_cut_one(vspec, f, b), model_dir)
    print('parity: %d training crops re-cut from their frames match the '
          'fit-time p to %.1e' % (n_par, gap), flush=True)

    def cut(it):
        return gs.vit_cut_one(vspec, it['frame'], it['box'])
    with ThreadPoolExecutor(max(1, workers)) as ex:
        arrs = list(ex.map(cut, items))
    none = [it['key'] for it, a in zip(items, arrs) if a is None]
    if none:
        raise SystemExit('%d box(es) the store would not cut (e.g. %s)'
                         % (len(none), none[:3]))
    p = np.concatenate([fwd(arrs[i:i + fwd.batch]).cpu().numpy()
                        for i in range(0, len(arrs), fwd.batch)])
    return [float(v) for v in p], {
        'kind': 'vit', 'model_dir': os.path.abspath(model_dir),
        'name': os.path.basename(os.path.normpath(model_dir)),
        'framing': vspec['framing'], 'res': vspec['res'],
        'state_sha256': cfg.get('state_sha256'),
        'input': 'box re-cut from the frame, gate_store.vit_cut_one'}


def score_yolo(weights, fam, items, device, batch):
    from ultralytics import YOLO
    import gate_store as gs
    model = YOLO(weights)
    pos = CLASSES[fam][0]
    idx = [i for i, n in model.names.items() if str(n).lower() == pos]
    if not idx:
        raise SystemExit('%s: no "%s" class in %s' % (weights, pos,
                                                       model.names))
    imgsz = gs.model_imgsz(model)
    p = []
    paths = [it['file'] for it in items]
    for i in range(0, len(paths), batch):
        for r in model.predict(paths[i:i + batch], imgsz=imgsz,
                               verbose=False, device=device):
            p.append(float(r.probs.data[idx[0]]))
    return p, {'kind': 'yolo', 'weights': os.path.abspath(weights),
               'name': os.path.basename(os.path.dirname(os.path.dirname(
                   os.path.abspath(weights)))),
               'imgsz': int(imgsz), 'weights_sha256': sha256(weights),
               'input': 'the frozen full/ crop file, as it is'}


# ── reports ─────────────────────────────────────────────────────────────────
def size_band(v):
    for lo, hi in SIZE_BANDS:
        if lo < v <= hi or (lo == 0 and v <= hi):
            return '<=%d' % hi if lo == 0 else (
                '>%d' % lo if hi > 10 ** 8 else '%d-%d' % (lo, hi))
    return '?'


def build_report(path, doc, fam, gen, items, p, model):
    pos, neg = CLASSES[fam]
    y = [1 if it['label'] == pos else 0 for it in items]
    slices = {}
    for it, yy, pp in zip(items, y, p):
        slices.setdefault(size_band(it['short_side']), ([], []))
        slices[size_band(it['short_side'])][0].append(yy)
        slices[size_band(it['short_side'])][1].append(pp)
    return {
        'test_set': os.path.basename(path),
        'test_set_sha256': sha256(path), 'family': fam, 'gen': gen,
        'positive': pos, 'negative': neg, 'threshold': THRESHOLD,
        'model': model, 'overall': metrics(y, p),
        'by_short_side': {k: metrics(*v) for k, v in sorted(
            slices.items(), key=lambda kv: [b for b, _ in enumerate(
                SIZE_BANDS) if size_band(SIZE_BANDS[b][1] if SIZE_BANDS[b][1]
                                         < 10 ** 8 else 10 ** 6) == kv[0]])},
        'items': [{'key': it['key'], 'label': it['label'],
                   'p': round(pp, 6), 'short_side': round(it['short_side'], 1)}
                  for it, pp in zip(items, p)]}


def _pct(m, k):
    if k not in m:
        return '     -'
    ci = m.get(k + '_ci95')
    return '%.4f' % m[k] + (' [%.3f, %.3f]' % tuple(ci) if ci else '')


def print_report(rep):
    pos, neg = rep['positive'], rep['negative']
    o = rep['overall']
    print('\n%s on %s (%s, gen %s): %d %s / %d %s, t=%.1f'
          % (rep['model']['name'], rep['test_set'], rep['family'],
             rep['gen'], o['n_pos'], pos, o['n_neg'], neg, rep['threshold']))
    print('  %-22s %s' % ('recall ' + pos, _pct(o, 'recall_pos')))
    print('  %-22s %s' % ('recall ' + neg, _pct(o, 'recall_neg')))
    if 'balanced_accuracy' in o:
        print('  %-22s %.4f' % ('balanced accuracy', o['balanced_accuracy']))
        print('  %-22s %.4f' % ('ROC AUC', o['roc_auc']))
    print('  by box short side (px):    n   %s  recall   %s  recall'
          % (pos, neg))
    for k, m in rep['by_short_side'].items():
        print('    %-8s %5d   %5d  %6s   %5d  %6s'
              % (k, m['n'], m['n_pos'],
                 '%.3f' % m['recall_pos'] if 'recall_pos' in m else '-',
                 m['n_neg'],
                 '%.3f' % m['recall_neg'] if 'recall_neg' in m else '-'))


def score(a):
    if bool(a.vit_model) == bool(a.weights):
        raise SystemExit('score: exactly one of --vit-model and --weights')
    doc, fam, items = load_test_set(a.test_set)
    gen = locate(doc, items, need_file=bool(a.weights),
                 need_frame=bool(a.vit_model))
    if a.vit_model:
        p, model = score_vit(a.vit_model, fam, items, a.device, a.workers)
    else:
        p, model = score_yolo(a.weights, fam, items, a.device, a.batch)
    rep = build_report(a.test_set, doc, fam, gen, items, p, model)
    print_report(rep)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w') as fh:
            json.dump(rep, fh, indent=1)
        print('-> %s' % a.out)
    return 0


def compare(a):
    reps = []
    for path in (a.a, a.b):
        with open(path) as fh:
            reps.append(json.load(fh))
    ra, rb = reps
    if ra['test_set_sha256'] != rb['test_set_sha256']:
        raise SystemExit('the two reports are of different test sets (%s, '
                         '%s)' % (ra['test_set'], rb['test_set']))
    pb = {it['key']: it['p'] for it in rb['items']}
    if {it['key'] for it in ra['items']} != set(pb):
        raise SystemExit('the two reports do not score the same keys')
    pos = ra['positive']
    y = [1 if it['label'] == pos else 0 for it in ra['items']]
    xa = [it['p'] for it in ra['items']]
    xb = [pb[it['key']] for it in ra['items']]
    t = ra['threshold']
    ok_a = [(v >= t) == bool(yy) for v, yy in zip(xa, y)]
    ok_b = [(v >= t) == bool(yy) for v, yy in zip(xb, y)]
    only_a, only_b, pval = mcnemar_exact(ok_a, ok_b)
    ha, hb = headline(y, xa), headline(y, xb)
    what = ('balanced accuracy' if 0 < sum(y) < len(y) else
            'recall of the one class held')
    ci = bootstrap_diff(y, xa, xb)
    na, nb = ra['model']['name'], rb['model']['name']
    out = {'test_set': ra['test_set'], 'a': na, 'b': nb, 'n': len(y),
           'headline': what, 'a_value': ha, 'b_value': hb,
           'diff': ha - hb, 'diff_ci95': ci, 'only_a_right': only_a,
           'only_b_right': only_b, 'mcnemar_p': pval}
    print('\n%s, %d items: A = %s, B = %s' % (ra['test_set'], len(y), na, nb))
    for nm, r in (('A', ra), ('B', rb)):
        o = r['overall']
        print('  %s  %s %s   %s %s%s'
              % (nm, 'recall ' + r['positive'], _pct(o, 'recall_pos'),
                 'recall ' + r['negative'], _pct(o, 'recall_neg'),
                 '   BA %.4f AUC %.4f' % (o['balanced_accuracy'],
                                          o['roc_auc'])
                 if 'balanced_accuracy' in o else ''))
    print('  %s: A %.4f vs B %.4f, difference %+.4f, paired bootstrap 95%% '
          '[%+.4f, %+.4f]' % (what, ha, hb, ha - hb, ci[0], ci[1]))
    print('  McNemar exact: %d item(s) only A gets right, %d only B; p = %.4g'
          % (only_a, only_b, pval))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(out, fh, indent=1)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--test-set', required=True)
    s.add_argument('--vit-model', metavar='DIR')
    s.add_argument('--weights', metavar='PT')
    s.add_argument('--device', default=None,
                   help='default: cuda for --vit-model, 0 for --weights')
    s.add_argument('--batch', type=int, default=16)
    s.add_argument('--workers', type=int, default=4)
    s.add_argument('--out', help='the report, with every item\'s p')
    s.set_defaults(fn=score)
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    c.add_argument('--out')
    c.set_defaults(fn=compare)
    a = ap.parse_args(argv)
    if a.cmd == 'score' and a.device is None:
        a.device = 'cuda' if a.vit_model else '0'
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
