"""Score detector weights on the frozen detector tests, at the resolutions a
sweep could run at.

    python /opt/dogdet/score.py score --weights W.pt --out report.json \
        [--tests DIR] [--modes full1280,full1920,full2560,tiles1280]
    python /opt/dogdet/score.py compare A.json B.json [--mode full1280]

--tests is a directory holding tests.json and images/<image_id>.jpg; left
out, TESTS_URI (a tar of that directory) is fetched and unpacked.

MODES. fullN runs the whole frame with its long side at N, which is what the
sweep does today at 1280. tilesN cuts the frame into N-pixel squares at the
file's own resolution (20% overlap), adds the full1280 pass, and merges.
Every mode ends with the same class-agnostic NMS at IoU 0.7, the rule the
dog count applies.

WHAT IS MEASURED, per test set:
  dogs       the share of boxes a person called a dog that the model draws
             (IoU >= 0.5; "tolerant" also takes one box inside the other, a
             dog with and without its leash), by size as the 1280 sweep sees
             it and by panorama or not
  false      on whole-frame-labelled sets only: boxes on no labelled dog,
             per frame
  rejected   the share of boxes a person called NOT a dog that the model
             still draws
all at confidence 0.05 (what the store keeps) and 0.25 (what is counted
today), with 95% intervals from resampling uploader-days.

The report keeps every item's raw matches, so `compare` can test two models
on the same frames, paired.
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CONF_MIN = 0.05
NMS_IOU = 0.7
MATCH_IOU = 0.5
CONTAIN = 0.8
CONTAIN_IOU = 0.2
OVERLAP = 0.2
THRESHOLDS = (0.05, 0.25)
BANDS = ((0, 16), (16, 32), (32, 64), (64, 1e9))


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def tolerant(a, b):
    i = inter(a, b)
    if i <= 0:
        return False
    u = area(a) + area(b) - i
    if u > 0 and i / u >= MATCH_IOU:
        return True
    # ... or one inside the other, as long as they are of a size: a dog
    # with and without its leash, not a dog and a box round the whole street
    small = min(area(a), area(b))
    return (small > 0 and i / small >= CONTAIN
            and u > 0 and i / u >= CONTAIN_IOU)


def tile_origins(size, tile, overlap=OVERLAP):
    """Left edges of tiles covering [0, size): evenly spread, each
    overlapping the next by at least `overlap` of a tile."""
    if size <= tile:
        return [0]
    step = tile * (1.0 - overlap)
    n = int(-(-(size - tile) // step)) + 1
    return [int(round(i * (size - tile) / (n - 1))) for i in range(n)]


def nms(boxes, confs, thr=NMS_IOU):
    import torch
    import torchvision
    if not len(boxes):
        return boxes, confs
    keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float32),
                               torch.tensor(confs, dtype=torch.float32),
                               thr).tolist()
    return [boxes[i] for i in keep], [confs[i] for i in keep]


class Runner:
    def __init__(self, weights, device=None, batch=8):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = device
        self.batch = batch

    def _predict(self, src, imgsz):
        out = []
        res = self.model.predict(src, imgsz=imgsz, conf=CONF_MIN,
                                 iou=NMS_IOU, max_det=300, half=True,
                                 verbose=False, device=self.device)
        for r in res:
            out.append((r.boxes.xyxy.cpu().tolist(),
                        r.boxes.conf.cpu().tolist()))
        return out

    def full(self, img, imgsz):
        b, c = self._predict(img, imgsz)[0]
        return nms(b, c)

    def tiles(self, img, tile):
        h, w = img.shape[:2]
        boxes, confs = self._predict(img, 1280)[0]
        boxes, confs = list(boxes), list(confs)
        crops, offs = [], []
        for y in tile_origins(h, tile):
            for x in tile_origins(w, tile):
                crops.append(img[y:y + tile, x:x + tile])
                offs.append((x, y))
        for i in range(0, len(crops), self.batch):
            got = self._predict(crops[i:i + self.batch], tile)
            for (b, c), (ox, oy) in zip(got, offs[i:i + self.batch]):
                boxes += [[p[0] + ox, p[1] + oy, p[2] + ox, p[3] + oy]
                          for p in b]
                confs += c
        return nms(boxes, confs)

    def run(self, img, mode):
        if mode.startswith('full'):
            return self.full(img, int(mode[4:]))
        if mode.startswith('tiles'):
            return self.tiles(img, int(mode[5:]))
        raise SystemExit('unknown mode %r' % (mode,))


def judge(item, boxes, confs):
    """What the predictions did on one test frame: for each labelled box the
    best confidence of a prediction on it (0 when none), and the
    confidences of predictions on no labelled dog."""
    targets = []
    for t in item['boxes']:
        strict = [c for b, c in zip(boxes, confs)
                  if iou(b, t['box']) >= MATCH_IOU]
        tol = [c for b, c in zip(boxes, confs) if tolerant(b, t['box'])]
        targets.append({'role': t['role'], 'px1280': t['px1280'],
                        'hit': max(strict) if strict else 0.0,
                        'hit_tol': max(tol) if tol else 0.0})
    dogs = [t['box'] for t in item['boxes'] if t['role'] == 'dog']
    false = [c for b, c in zip(boxes, confs)
             if not any(tolerant(b, d) for d in dogs)]
    return {'image_id': item['image_id'], 'set': item['set'],
            'group': item['group'] or item['image_id'],
            'pano': item['pano'], 'complete': item['complete'],
            'note': item.get('note'), 'targets': targets,
            'false': false if item['complete'] else None}


def _ratio(rows, num, den):
    n = sum(num(r) for r in rows)
    d = sum(den(r) for r in rows)
    return (n / d if d else None), n, d


def _boot(groups, num, den, n=1000, seed=0):
    rng = random.Random(seed)
    keys = sorted(groups)
    if len(keys) < 2:
        return None
    vals = []
    for _ in range(n):
        pick = [groups[rng.choice(keys)] for _ in keys]
        rows = [r for g in pick for r in g]
        v = _ratio(rows, num, den)[0]
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def metric(rows, num, den):
    v, n, d = _ratio(rows, num, den)
    groups = {}
    for r in rows:
        groups.setdefault(r['group'], []).append(r)
    return {'value': v, 'n': n, 'of': d, 'ci95': _boot(groups, num, den)}


def summarise(rows):
    out = {}
    for name in sorted({r['set'] for r in rows}):
        sub = [r for r in rows if r['set'] == name]
        s = {'frames': len(sub)}
        for t in THRESHOLDS:
            k = 'conf%.2f' % t

            def hits(r, key='hit', role='dog', f=lambda x: True):
                return sum(1 for x in r['targets']
                           if x['role'] == role and f(x) and x[key] >= t)

            def count(r, role='dog', f=lambda x: True):
                return sum(1 for x in r['targets']
                           if x['role'] == role and f(x))
            d = {}
            if any(count(r) for r in sub):
                d['dogs_found'] = metric(sub, hits, count)
                d['dogs_found_tolerant'] = metric(
                    sub, lambda r: hits(r, 'hit_tol'), count)
                for lo, hi in BANDS:
                    f = (lambda x, lo=lo, hi=hi: lo <= x['px1280'] < hi)
                    d['dogs_found_tolerant_%g-%gpx' % (lo, min(hi, 999))] = \
                        metric(sub, lambda r, f=f: hits(r, 'hit_tol', f=f),
                               lambda r, f=f: count(r, f=f))
                for tag, want in (('pano', True), ('flat', False)):
                    ss = [r for r in sub if r['pano'] == want]
                    d['dogs_found_tolerant_%s' % tag] = metric(
                        ss, lambda r: hits(r, 'hit_tol'), count)
            if any(count(r, 'rejected') for r in sub):
                d['rejected_still_drawn'] = metric(
                    sub, lambda r: hits(r, 'hit', 'rejected'),
                    lambda r: count(r, 'rejected'))
                for note in sorted({r['note'] for r in sub if r['note']}):
                    ss = [r for r in sub if r['note'] == note]
                    d['rejected_still_drawn_%s' % note] = metric(
                        ss, lambda r: hits(r, 'hit', 'rejected'),
                        lambda r: count(r, 'rejected'))
            comp = [r for r in sub if r['complete']]
            if comp:
                d['false_boxes_per_frame'] = metric(
                    comp, lambda r: sum(1 for c in r['false'] if c >= t),
                    lambda r: 1)
            s[k] = d
        out[name] = s
    return out


def get_tests(a):
    if a.tests:
        return a.tests
    import train as tr
    uri = os.environ.get('TESTS_URI')
    if not uri:
        raise SystemExit('give --tests DIR or set TESTS_URI')
    name = os.path.basename(uri)
    name = name[:-4] if name.endswith('.tar') else name
    root = os.path.join(tr.WORK, 'tests')
    if not os.path.exists(os.path.join(root, name, 'tests.json')):
        tar = os.path.join(root, '_download', os.path.basename(uri))
        tr.fetch(uri, tar)
        want = tar + '.sha256'
        if tr.fetch(uri + '.sha256', want, quiet_missing=True):
            if tr.sha256(tar) != open(want).read().split()[0]:
                raise SystemExit('sha256 mismatch for %s' % (tar,))
        import subprocess
        subprocess.run(['tar', '-xf', tar, '-C', root, '--no-same-owner',
                        '--no-same-permissions'], check=True)
        import shutil
        shutil.rmtree(os.path.dirname(tar))
    return os.path.join(root, name)


def score(a):
    import cv2
    tests = get_tests(a)
    with open(os.path.join(tests, 'tests.json')) as f:
        doc = json.load(f)
    items = doc['items']
    if a.limit:
        items = items[:a.limit]
    runner = Runner(a.weights, device=a.device, batch=a.batch)
    modes = a.modes.split(',')
    raw = {m: [] for m in modes}
    secs = {m: 0.0 for m in modes}
    missing = 0
    for n, it in enumerate(items):
        img = cv2.imread(os.path.join(tests, 'images',
                                      it['image_id'] + '.jpg'))
        if img is None:
            missing += 1
            continue
        for m in modes:
            t0 = time.time()
            boxes, confs = runner.run(img, m)
            secs[m] += time.time() - t0
            raw[m].append(judge(it, boxes, confs))
        if (n + 1) % 200 == 0:
            print('[score] %d/%d frames' % (n + 1, len(items)), flush=True)
    if missing:
        print('[score] %d test frames could not be read' % missing,
              flush=True)
    report = {'tests': doc['name'], 'weights': os.path.basename(a.weights),
              'weights_sha256': _sha(a.weights), 'frames': len(items),
              'unreadable': missing,
              'rules': {'conf_min': CONF_MIN, 'nms_iou': NMS_IOU,
                        'match_iou': MATCH_IOU, 'contain': CONTAIN, 'contain_iou': CONTAIN_IOU,
                        'tile_overlap': OVERLAP},
              'seconds_per_frame': {m: secs[m] / max(1, len(raw[m]))
                                    for m in modes},
              'modes': {m: {'summary': summarise(raw[m]), 'items': raw[m]}
                        for m in modes}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(report, f)
    show(report)
    dest = os.environ.get('OUTPUT_URI')
    if dest and a.upload:
        import subprocess
        subprocess.run(['rclone', 'copyto', a.out, dest.rstrip('/')
                        + '/scores/' + os.path.basename(a.out), '-q'])
    return 0


def _sha(path):
    import hashlib
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def _fmt(m):
    if not m or m['value'] is None:
        return '      -'
    ci = m.get('ci95')
    return '%.3f %s (%d/%d)' % (
        m['value'], '[%.3f, %.3f]' % tuple(ci) if ci else '', m['n'],
        m['of'])


def show(report):
    print('%s on %s' % (report['weights'], report['tests']))
    for mode, body in report['modes'].items():
        print('\n== %s  (%.2f s/frame here)' % (
            mode, report['seconds_per_frame'][mode]))
        for name, s in body['summary'].items():
            print('  %s  (%d frames)' % (name, s['frames']))
            for t in THRESHOLDS:
                for k, m in s['conf%.2f' % t].items():
                    print('    conf>=%.2f  %-34s %s' % (t, k, _fmt(m)))


def compare(a):
    with open(a.a) as f:
        ra = json.load(f)
    with open(a.b) as f:
        rb = json.load(f)
    ma = ra['modes'][a.mode]['items']
    mb = rb['modes'][a.mode_b or a.mode]['items']
    ib = {(r['set'], r['image_id']): r for r in mb}
    pairs = [(r, ib[(r['set'], r['image_id'])]) for r in ma
             if (r['set'], r['image_id']) in ib]
    print('A %s [%s]  vs  B %s [%s]: %d shared frames' % (
        ra['weights'], a.mode, rb['weights'], a.mode_b or a.mode,
        len(pairs)))
    rng = random.Random(0)
    for name in sorted({r['set'] for r, _ in pairs}):
        sub = [(x, y) for x, y in pairs if x['set'] == name]
        groups = {}
        for x, y in sub:
            groups.setdefault(x['group'], []).append((x, y))
        keys = sorted(groups)
        for t in THRESHOLDS:
            for label, role, key in (('dogs found (tolerant)', 'dog',
                                      'hit_tol'),
                                     ('rejected still drawn', 'rejected',
                                      'hit')):
                def rate(rows, side):
                    n = d = 0
                    for pr in rows:
                        for x in pr[side]['targets']:
                            if x['role'] == role:
                                d += 1
                                n += x[key] >= t
                    return n, d
                na, d = rate(sub, 0)
                nb, _ = rate(sub, 1)
                if not d:
                    continue
                only_a = only_b = 0
                for x, y in sub:
                    for u, v in zip(x['targets'], y['targets']):
                        if u['role'] != role:
                            continue
                        ha, hb = u[key] >= t, v[key] >= t
                        only_a += ha and not hb
                        only_b += hb and not ha
                diffs = []
                for _ in range(1000):
                    rows = [p for k in (rng.choice(keys) for _ in keys)
                            for p in groups[k]]
                    xa, dd = rate(rows, 0)
                    xb, _ = rate(rows, 1)
                    if dd:
                        diffs.append((xb - xa) / dd)
                diffs.sort()
                print('  %-11s conf>=%.2f %-22s A %.3f  B %.3f  B-A %+.3f '
                      '[%+.3f, %+.3f]  only A %d, only B %d' % (
                          name, t, label, na / d, nb / d, (nb - na) / d,
                          diffs[int(0.025 * len(diffs))],
                          diffs[int(0.975 * len(diffs)) - 1], only_a,
                          only_b))
            comp = [(x, y) for x, y in sub if x['complete']]
            if comp:
                fa = sum(sum(1 for c in x['false'] if c >= t)
                         for x, _ in comp) / len(comp)
                fb = sum(sum(1 for c in y['false'] if c >= t)
                         for _, y in comp) / len(comp)
                print('  %-11s conf>=%.2f %-22s A %.3f  B %.3f' % (
                    name, t, 'false boxes per frame', fa, fb))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--weights', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--tests', default=None)
    s.add_argument('--modes',
                   default='full1280,full1920,full2560,tiles1280')
    s.add_argument('--device', default=None)
    s.add_argument('--batch', type=int, default=8)
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--upload', action='store_true',
                   help='copy the report to OUTPUT_URI/scores/')
    c = sub.add_parser('compare')
    c.add_argument('a')
    c.add_argument('b')
    c.add_argument('--mode', default='full1280')
    c.add_argument('--mode-b', default=None,
                   help="B's mode when it differs (a model at another "
                        'resolution)')
    a = ap.parse_args(argv)
    return {'score': score, 'compare': compare}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
