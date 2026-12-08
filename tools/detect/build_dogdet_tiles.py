#!/usr/bin/env python3
"""Build the detector's native-resolution tile dataset and its frozen tests.

    python tools/detect/build_dogdet_tiles.py facts --stage DIR
    python tools/detect/build_dogdet_tiles.py tests --stage DIR
    python tools/detect/build_dogdet_tiles.py plan  --stage DIR
    python tools/detect/build_dogdet_tiles.py cut   --stage DIR --out DIR

WHY. Measured on dogdet_20261104_77b733 (2026-12-08): the frames are about
4,000 px wide and the detector trains and sweeps at 1280, so the median dog
is 90 px in the file and 31 px in front of the model; 85% of the training
frames carry one box the previous detector had already found; and about
15,800 frames on which a person said "not a dog" of a detector box never
reach the detector, because a frame is only taken whole and a frame with a
second, unjudged box cannot be.

A TILE IS TAKEN WHEN EVERYTHING IN IT IS KNOWN. A tile is a square cut from
the frame at the file's own resolution. Every detector box of either
generation that falls in it must be one of:

  * a box a person called a dog          -> a label
  * a box a person called not a dog      -> background, on purpose
  * a box no person judged, that the second-generation detector's gate
    (the DINOv3 gate, its score read from its side store) puts under
    DOUBT_P -- left as background

and a tile that would hold any other unjudged box is moved, shrunk, or not
cut. A model's opinion is never a label here: it only decides which tiles
are left out. A verdict made on one generation's box carries to the other
generation's box of the same thing by overlap, never by det_idx.

THE SPLIT IS BY GROUP: a Mapillary sequence, and with it everything the same
uploader captured on the same day, since one drive is often cut into several
sequences. Groups of the frozen test sets are kept out of train and val
entirely.

Nothing here writes a human ledger. Outputs go to --stage and --out only.
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
for _p in (os.path.join(REPO, 'tools'), os.path.join(REPO, 'tools', 'detect'),
           os.path.join(REPO, 'tools', 'dashboard')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TILE = 1280          # the square cut, in the file's own pixels
SHRINK = (1280, 960, 640)   # sizes tried, largest first
MATCH_IOU = 0.5      # two boxes are one thing (the ledgers' own rule)
CONTAIN = 0.8        # ... or one lies this much inside the other,
CONTAIN_IOU = 0.2    # while still overlapping this much
DISPUTE_P = 0.5      # a "not a dog" click on a box the gate scores at or
                     # over this is a disagreement, and so a doubt
DOUBT_P = 0.2        # an unjudged gen-2 box the gate scores at or over this
DOUBT_CONF1 = 0.25   # an unjudged gen-1 box no gen-2 box covers, at this conf
KEEP_VISIBLE = 0.6   # a dog box cut by the tile edge is a label from here
DROP_VISIBLE = 0.1   # ... and ignorable under here; between is a bad cut
FULL_LONG = 1920     # long side of the downscaled whole-frame view
SEED = 0


# ── geometry ────────────────────────────────────────────────────────────────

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


def same_thing(a, b):
    """One object under two boxes: overlap, or one inside the other (a dog
    boxed with and without its leash, a duplicate at a different scale)."""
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


def visible(box, tile):
    a = area(box)
    return inter(box, tile) / a if a > 0 else 0.0


def clip(box, tile):
    return (max(box[0], tile[0]), max(box[1], tile[1]),
            min(box[2], tile[2]), min(box[3], tile[3]))


def tile_ok(tile, dogs, doubts):
    """A tile is usable when no doubt box touches it and no dog is cut in
    two by its edge. Returns the dog boxes that are labels in it, or None."""
    for d in doubts:
        if inter(d, tile) > 0:
            return None
    labels = []
    for d in dogs:
        v = visible(d, tile)
        if v >= KEEP_VISIBLE:
            labels.append(clip(d, tile))
        elif v > DROP_VISIBLE:
            return None
    return labels


def place(target, w, h, dogs, doubts, rng, size=TILE, tries=24):
    """A tile of `size` holding all of `target`, or None.

    The first try centres the target; the rest move it about the tile, so a
    labelled object is not always in the middle of what the model sees."""
    sw, sh = min(size, w), min(size, h)
    tw, th = target[2] - target[0], target[3] - target[1]
    if tw > sw or th > sh:
        return None
    lo_x, hi_x = max(0.0, target[2] - sw), min(target[0], w - sw)
    lo_y, hi_y = max(0.0, target[3] - sh), min(target[1], h - sh)
    if lo_x > hi_x or lo_y > hi_y:
        return None
    for k in range(tries):
        if k == 0:
            x = min(max((target[0] + target[2]) / 2 - sw / 2, lo_x), hi_x)
            y = min(max((target[1] + target[3]) / 2 - sh / 2, lo_y), hi_y)
        else:
            x, y = rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)
        x, y = float(int(x)), float(int(y))
        tile = (x, y, x + sw, y + sh)
        if visible(target, tile) < 0.999:
            continue
        labels = tile_ok(tile, dogs, doubts)
        if labels is not None:
            return tile, labels
    return None


def nms(boxes, key=None):
    """Greedy: keep a box unless it is the same thing as one already kept.
    `boxes` in preference order."""
    kept = []
    for b in boxes:
        bb = key(b) if key else b
        if not any(same_thing(bb, key(k) if key else k) for k in kept):
            kept.append(b)
    return kept


# ── what is known about a frame ─────────────────────────────────────────────

def resolve(frame):
    """Sort a frame's boxes into dogs, not-dogs and doubts.

    frame: {'labels': [box] | None        whole-frame human boxes, if any
            'drawn': bool                 ... drawn by hand, not clicked
            'complete': bool              a person vouched for the silence
            'g1': [(det_idx, conf, box)], 'g2': [(det_idx, conf, box, p)],
            'verdicts': [(gen, det_idx, 'dog'|'not_dog', box|None)]}
    Returns {'dogs', 'notdogs', 'doubts', 'conflict', 'disputed'}.

    A click on a crop is wrong often enough to matter (a walked dog called
    "not a dog", a goat called "dog"). Where the gate disagrees with a
    click -- "not a dog" at DISPUTE_P or over, "dog" under DOUBT_P -- the
    box is a doubt: no tile holds it, as a label or as background. A box a
    person drew by hand stands whatever the gate says.
    """
    g1 = {d[0]: d for d in frame.get('g1') or []}
    g2 = {d[0]: d for d in frame.get('g2') or []}
    judged = []          # (box, verdict)
    for gen, di, verdict, box in frame.get('verdicts') or []:
        if box is None:
            src = (g1 if gen == 1 else g2).get(di)
            box = src[2] if src else None
        if box is not None and verdict in ('dog', 'not_dog'):
            judged.append((tuple(box), verdict))
    labels = [tuple(b) for b in (frame.get('labels') or [])]
    dogs = list(labels) + [b for b, v in judged if v == 'dog']
    notdogs = [b for b, v in judged if v == 'not_dog']
    # a person's "not a dog" on a box that is also a labelled dog is a
    # disagreement between people: the frame is not used
    conflict = any(same_thing(n, d) for n in notdogs for d in dogs)

    def gate_p(box):
        ps = [d[3] for d in g2.values()
              if d[3] is not None and same_thing(box, tuple(d[2]))]
        return max(ps) if ps else None

    clicked = [b for b, v in judged if v == 'dog']
    if not frame.get('drawn'):
        clicked = labels + clicked
    drawn = labels if frame.get('drawn') else []
    doubts = []
    for b in list(notdogs):
        p = gate_p(b)
        if p is not None and p >= DISPUTE_P:
            notdogs.remove(b)
            doubts.append(b)
    keep = list(drawn)
    for b in clicked:
        p = gate_p(b)
        if p is not None and p < DOUBT_P \
                and not any(same_thing(b, d) for d in drawn):
            doubts.append(b)
        else:
            keep.append(b)
    disputed = len(doubts)
    dogs = nms(keep)
    settled = dogs + notdogs + doubts       # a click or a drawing covers it
    covered2 = []
    for di, conf, box, p in g2.values():
        box = tuple(box)
        covered2.append(box)
        if any(same_thing(box, d) for d in settled):
            continue
        if p is None or p >= DOUBT_P:
            doubts.append(box)
    for di, conf, box in g1.values():
        box = tuple(box)
        if any(same_thing(box, d) for d in settled):
            continue
        if any(same_thing(box, c) for c in covered2):
            continue          # gen 2 saw it too, and its gate score decided
        if conf >= DOUBT_CONF1:
            doubts.append(box)
    return {'dogs': dogs, 'notdogs': notdogs, 'doubts': doubts,
            'conflict': conflict, 'disputed': disputed}


def plan_frame(iid, frame, known, rng):
    """The views cut from one frame: [{'kind', 'tile', 'labels', 'why'}].

    kind 'tile'  a native-resolution square round a judged box
         'full'  the whole frame, downscaled -- only when nothing in it is
                 in doubt and a person (or a single-detection confirmation)
                 vouches for the rest
    """
    w, h = frame['w'], frame['h']
    dogs, notdogs, doubts = known['dogs'], known['notdogs'], known['doubts']
    out = []
    if known['conflict']:
        return out
    whole = (0.0, 0.0, float(w), float(h))
    if frame.get('complete') and not doubts:
        out.append({'kind': 'full', 'tile': whole, 'labels': list(dogs),
                    'why': 'complete'})
    if max(w, h) <= TILE:
        # the frame is no bigger than a tile: the full view is the tile
        if not out and not doubts and (dogs or notdogs):
            out.append({'kind': 'full', 'tile': whole, 'labels': list(dogs),
                        'why': 'small_frame'})
        return out
    done = []            # tiles already cut, so one tile serves its boxes
    for kind, boxes in (('dog', dogs), ('notdog', notdogs)):
        for b in boxes:
            if any(visible(b, t) >= 0.999 for t in done):
                continue
            got = None
            for size in SHRINK:
                got = place(b, w, h, dogs, doubts, rng, size=size)
                if got:
                    break
            if not got:
                continue
            tile, labels = got
            done.append(tile)
            out.append({'kind': 'tile', 'tile': tile, 'labels': labels,
                        'why': kind})
    return out


def yolo_lines(labels, tile):
    tw, th = tile[2] - tile[0], tile[3] - tile[1]
    out = []
    for b in labels:
        x1, y1, x2, y2 = (b[0] - tile[0], b[1] - tile[1],
                          b[2] - tile[0], b[3] - tile[1])
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(tw, x2), min(th, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append('0 %.6f %.6f %.6f %.6f\n' % (
            (x1 + x2) / 2 / tw, (y1 + y2) / 2 / th,
            (x2 - x1) / tw, (y2 - y1) / th))
    return ''.join(out)


# ── facts: everything the ledgers and stores say, one row per frame ─────────

def _roots():
    import dashboard as dash
    return dash._grid_roots()


def training_root():
    got = os.environ.get('TRAINING_ROOT')
    if got:
        return got
    import dashboard as dash
    return dash.training_root()


def _read_jsonl(path):
    out = []
    try:
        fh = open(path)
    except OSError:
        return out
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def group_of(seq, creator, captured_at):
    """The unit a split moves whole: the uploader's day, else the sequence."""
    day = None
    if captured_at not in (None, ''):
        s = str(captured_at)
        try:
            ms = float(s)
            import datetime
            day = datetime.datetime.fromtimestamp(
                ms / 1000.0, datetime.timezone.utc).strftime('%Y-%m-%d')
        except ValueError:
            day = s[:10]
    if creator and day:
        return 'c:%s|%s' % (creator, day)
    return 's:%s' % (seq,) if seq else None


def facts(a):
    import duckdb
    import fn_audit as fa
    import frame_labels
    import store
    import photo_moves
    os.makedirs(a.stage, exist_ok=True)
    ds = a.dataset
    frames = collections.defaultdict(dict)

    # the dataset the promoted detector trained on: its frames and labels
    for split in ('train', 'val'):
        for f in os.listdir(os.path.join(ds, 'labels', split)):
            if not f.endswith('.txt'):
                continue
            iid = f[:-4]
            rows = [l.split() for l in open(os.path.join(ds, 'labels', split,
                                                         f)) if l.strip()]
            frames[iid]['ds'] = {'split': split,
                                 'norm': [[float(v) for v in r[1:5]]
                                          for r in rows]}
    with open(os.path.join(ds, 'split_manifest.json')) as fh:
        man = json.load(fh)
    added = set(man.get('added_ids') or [])
    framed_in = set(man.get('added_frame_label_ids') or [])
    holdout = set(man.get('holdout') or [])
    negs = set()
    try:
        with open(os.path.join(ds, 'negatives_manifest.json')) as fh:
            nm = json.load(fh)
        negs = {str(i) for i in (nm.get('added_image_ids') or [])}
    except OSError:
        pass
    for iid, fr in frames.items():
        fr['ds']['origin'] = ('addition' if iid in added else
                              'frame_label' if iid in framed_in else
                              'negative' if iid in negs else 'base')
        fr['ds']['holdout'] = iid in holdout

    # human verdicts on detector boxes, per generation
    verdicts = collections.defaultdict(list)
    for gen in (1, 2):
        try:
            rows = fa.read_verdicts(stage='gate', gen=gen)
        except Exception as e:            # noqa: BLE001 - said, not hidden
            print('gen-%d gate verdicts unreadable: %s' % (gen, e),
                  flush=True)
            rows = []
        n = collections.Counter()
        for v in rows:
            verdict = fa.verdict_of(v.get('verdict'), 'gate')
            if verdict not in ('dog', 'not_dog'):
                continue
            iid, _, di = str(v['key']).partition('#')
            verdicts[iid].append([gen, int(di or 0), verdict,
                                  v.get('box'), v.get('by')])
            n[verdict] += 1
        print('gen-%d gate audit: %s' % (gen, dict(n)), flush=True)
    # the review page's flags: image-level, gen 1, one crop named by its conf
    flags = collections.defaultdict(list)
    for path, verdict in (('hard_positives', 'dog'),
                          ('hard_negatives', 'not_dog')):
        for r in _read_jsonl(os.path.join(REPO, 'data', path,
                                          'labels.jsonl')):
            if fa.gen_of(r.get(fa.GEN_FIELD)) != 1:
                continue
            flags[str(r['image_id'])].append((verdict, r.get('conf'),
                                              r.get('by')))
    framed = frame_labels.read()
    tests = frame_labels.test_sets()

    ids = sorted(set(frames) | set(verdicts) | set(flags) | set(framed))
    print('%d frames with a label or a verdict' % len(ids), flush=True)

    con = duckdb.connect()
    con.execute("SET memory_limit='%s'" % a.memory)
    con.execute('PRAGMA threads=4')
    con.execute('CREATE TEMP TABLE want(image_id VARCHAR)')
    con.executemany('INSERT INTO want VALUES (?)', [(i,) for i in ids])
    roots = _roots()
    stores = {1: a.gen1, 2: a.gen2}
    meta = {}
    boxes = {1: collections.defaultdict(list), 2: collections.defaultdict(list)}
    for gen in (2, 1):                # gen 2 first: its drive is the newer
        img = store._sql_src(store._store_globs(stores[gen], 'img'))
        det = store._sql_src(store._store_globs(stores[gen], 'det'))
        for iid, w, h, cell, drive in con.execute(f"""
                SELECT CAST(i.image_id AS VARCHAR), any_value(i.orig_w),
                       any_value(i.orig_h), any_value(i.cell),
                       any_value(i.drive)
                FROM {img} i SEMI JOIN want t
                  ON t.image_id = CAST(i.image_id AS VARCHAR)
                GROUP BY 1""").fetchall():
            meta.setdefault(iid, (int(w or 0), int(h or 0), cell, drive))
        for iid, di, conf, x1, y1, x2, y2 in con.execute(f"""
                SELECT CAST(d.image_id AS VARCHAR), d.det_idx,
                       any_value(d.conf), any_value(d.x1), any_value(d.y1),
                       any_value(d.x2), any_value(d.y2)
                FROM {det} d SEMI JOIN want t
                  ON t.image_id = CAST(d.image_id AS VARCHAR)
                GROUP BY 1, 2""").fetchall():
            boxes[gen][iid].append([int(di), float(conf), [float(x1),
                                    float(y1), float(x2), float(y2)]])
        print('gen-%d store: %d frames, %d boxes' % (
            gen, len(boxes[gen]), sum(len(v) for v in boxes[gen].values())),
            flush=True)
    # the DINOv3 gate's score of every gen-2 box (model output: used only to
    # leave tiles out)
    pdog = {}
    shards = sorted(glob.glob(os.path.join(a.gate, 'gate-*.parquet')))
    if not shards:
        raise SystemExit('%s holds no gate shards' % (a.gate,))
    for iid, di, p in con.execute(f"""
            SELECT CAST(g.image_id AS VARCHAR), g.det_idx, any_value(g.p_dog)
            FROM read_parquet({shards!r}) g SEMI JOIN want t
              ON t.image_id = CAST(g.image_id AS VARCHAR)
            GROUP BY 1, 2""").fetchall():
        pdog[(iid, int(di))] = float(p) if p is not None else None
    print('gate scores for %d gen-2 boxes' % len(pdog), flush=True)
    for iid, rows in boxes[2].items():
        for r in rows:
            r.append(pdog.get((iid, r[0])))

    # sequence, uploader and day, off the harvest manifests
    mans = []
    for root in roots.values():
        mans += glob.glob(os.path.join(root, '*', 'all_data_*.parquet'))
    seqs = {}
    for iid, seq, creator, cap, pano in con.execute(f"""
            SELECT CAST(m.image_id AS VARCHAR), min(CAST(m."sequence" AS VARCHAR)),
                   min(CAST(m.creator AS VARCHAR)),
                   min(CAST(m.captured_at AS VARCHAR)), bool_or(m.is_pano)
            FROM read_parquet({mans!r}, union_by_name=true) m
            SEMI JOIN want n ON n.image_id = CAST(m.image_id AS VARCHAR)
            GROUP BY 1""").fetchall():
        seqs[iid] = (seq, creator, cap, bool(pano))
    print('manifest rows for %d frames' % len(seqs), flush=True)

    out = {}
    n_nometa = n_nofile = n_orig = 0
    for iid in ids:
        m = meta.get(iid)
        fr = frames.get(iid, {})
        copy = None
        if 'ds' in fr:
            copy = os.path.join(ds, 'images', fr['ds']['split'], iid + '.jpg')
        orig = None
        if m and m[0] and m[1]:
            w, h, cell, drive = m
            root = photo_moves.root_for(roots, drive, cell) or ''
            orig = os.path.join(root, cell, 'ground_animal_images',
                                iid + '.jpg')
        elif iid in framed and framed[iid].get('w'):
            w, h = int(framed[iid]['w']), int(framed[iid]['h'])
        else:
            n_nometa += 1
            continue
        # The promoted set's hand-labelled frames are 1280-px Label Studio
        # copies; its other frames are the harvest's own files. A copy that
        # is not the size the sweep read is a downscale: the original is
        # used instead (the labels are fractions of the frame), and a frame
        # whose original is gone is left out rather than cut from a copy
        # whose detector boxes would land in the wrong place.
        src = copy
        if copy is not None and fr['ds']['origin'] == 'base':
            if frame_labels.image_size(copy) != (w, h):
                src = orig
                n_orig += 1
        if src is None:
            src = orig
        if not src or not os.path.exists(src):
            n_nofile += 1
            continue
        seq, creator, cap, pano = seqs.get(iid, (None, None, None, False))
        rec = {'w': w, 'h': h, 'src': src, 'seq': seq,
               'group': group_of(seq, creator, cap),
               'pano': pano or (w >= 1.9 * h),
               'g1': boxes[1].get(iid, []), 'g2': boxes[2].get(iid, []),
               'verdicts': verdicts.get(iid, []), 'ds': fr.get('ds'),
               'frame_label': None, 'test_batch': iid in tests['ids']}
        # a review-page flag names its crop by conf: it is that gen-1 box
        for verdict, conf, by in flags.get(iid, []):
            near = [d for d in rec['g1']
                    if conf is not None and abs(d[1] - float(conf)) < 0.0051]
            if len(near) == 1:
                rec['verdicts'].append([1, near[0][0], verdict, None, by])
            elif len(rec['g1']) == 1:
                rec['verdicts'].append([1, rec['g1'][0][0], verdict, None,
                                        by])
        if iid in framed:
            fl = framed[iid]
            text = frame_labels.yolo(fl)
            if text is not None:
                rec['frame_label'] = {
                    'boxes': [[float(v) for v in b]
                              for b in (fl.get('boxes') or [])],
                    'w': fl.get('w'), 'h': fl.get('h'),
                    'batch': fl.get('batch'), 'by': fl.get('by')}
        out[iid] = rec
    print('%d frames kept; %d with no size on record, %d with no file; %d '
          'hand-labelled frames read from the original, not the dataset\'s '
          'downscaled copy' % (len(out), n_nometa, n_nofile, n_orig),
          flush=True)
    doc = {'dataset': os.path.basename(ds.rstrip('/')),
           'test_batches': tests['batches'],
           'test_seqs': sorted(tests['seqs']),
           'params': {'gen1': os.path.basename(a.gen1.rstrip('/')),
                      'gen2': os.path.basename(a.gen2.rstrip('/')),
                      'gate': os.path.relpath(a.gate, REPO)},
           'frames': out}
    path = os.path.join(a.stage, 'facts.json')
    with open(path + '.tmp', 'w') as fh:
        json.dump(doc, fh)
    os.replace(path + '.tmp', path)
    print('wrote %s' % path, flush=True)
    return 0


# ── shared by tests / plan / cut ────────────────────────────────────────────

def load_facts(stage):
    with open(os.path.join(stage, 'facts.json')) as fh:
        return json.load(fh)


def corrections():
    """{(gen, image_id, det_idx): box} -- hand-drawn geometry for a detector
    box, last write wins. A leash-audit redraw is framed with the leash and
    is never a detector box."""
    import fn_audit as fa
    out = {}
    for d in _read_jsonl(os.path.join(REPO, 'data', 'box_corrections',
                                      'boxes.jsonl')):
        if d.get('crop') == 'audit:leash':
            continue
        gen = fa.gen_of(d.get(fa.GEN_FIELD))
        if gen not in (1, 2):
            continue
        try:
            out[(gen, str(d['image_id']), int(d.get('det_idx') or 0))] = [
                float(d['x1']), float(d['y1']), float(d['x2']),
                float(d['y2'])]
        except (KeyError, TypeError, ValueError):
            continue
    return out


def frame_input(iid, fr, fixes):
    """A facts row as resolve() takes it, or None when its labels cannot be
    placed on the file (a frame label drawn on another size)."""
    w, h = fr['w'], fr['h']
    labels, drawn = None, False
    fl = fr.get('frame_label')
    if fl:
        try:
            if int(fl['w']) != w or int(fl['h']) != h:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        labels = [b for b in fl['boxes']]
        drawn = True
    elif fr.get('ds'):
        drawn = fr['ds'].get('origin') == 'base'
        labels = [[(cx - bw / 2) * w, (cy - bh / 2) * h,
                   (cx + bw / 2) * w, (cy + bh / 2) * h]
                  for cx, cy, bw, bh in fr['ds']['norm']]
    verdicts = []
    for gen, di, verdict, box, _by in fr.get('verdicts') or []:
        box = fixes.get((gen, iid, di)) or box
        verdicts.append((gen, di, verdict, box))
    return {'w': w, 'h': h, 'labels': labels, 'drawn': drawn,
            'complete': True,
            'g1': [tuple(d) for d in fr['g1']],
            'g2': [tuple(d) for d in fr['g2']], 'verdicts': verdicts}


def size1280(box, w, h):
    """The box's short side as the 1280 sweep sees it."""
    s = 1280.0 / max(w, h, 1)
    return min(box[2] - box[0], box[3] - box[1]) * min(1.0, s)


BANDS = ((0, 16), (16, 32), (32, 64), (64, 1e9))


def band_of(px):
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= px < hi:
            return i
    return len(BANDS) - 1


def frame_rng(iid):
    return random.Random(int(hashlib.sha256(
        ('%d:%s' % (SEED, iid)).encode()).hexdigest()[:12], 16))


# ── tests: frozen before anything is trained ────────────────────────────────

TESTS = os.path.join(REPO, 'data', 'dogdet_tests_v1.json')


def tests(a):
    doc = load_facts(a.stage)
    fr = doc['frames']
    if os.path.exists(a.out) and not a.force:
        raise SystemExit('%s exists: a test set is cut once. --force only '
                         'if nothing has been scored on it.' % (a.out,))
    fixes = corrections()
    rng = random.Random(a.seed)
    ds_groups = {f['group'] for f in fr.values()
                 if f.get('ds') and f['group']}
    ds_seqs = {f['seq'] for f in fr.values() if f.get('ds') and f['seq']}
    items = []
    used = set()

    def add(name, iid, boxes, complete, note=None):
        f = fr[iid]
        used.add(iid)
        items.append({'set': name, 'image_id': iid, 'w': f['w'], 'h': f['h'],
                      'seq': f['seq'], 'group': f['group'],
                      'pano': bool(f['pano']), 'complete': complete,
                      'boxes': boxes, 'note': note})

    # 1. the clean holdout: hand-labelled whole frames no detector of this
    #    line trained on
    with open(a.holdout) as fh:
        hold = [str(i) for i in json.load(fh)]
    n_hold = 0
    for iid in hold:
        f = fr.get(iid)
        if not f or not f.get('ds'):
            continue
        inp = frame_input(iid, dict(f, frame_label=None), fixes)
        add('holdout', iid, [{'box': b, 'role': 'dog',
                              'px1280': size1280(b, f['w'], f['h'])}
                             for b in inp['labels']], True)
        n_hold += 1
    # 2. the small-dog batch: whole frames the first detector drew nothing on
    n_small = 0
    for iid, f in sorted(fr.items()):
        if f.get('test_batch') and f.get('frame_label') and iid not in used:
            inp = frame_input(iid, f, fixes)
            if inp is None:
                continue
            add('small_dogs', iid, [{'box': b, 'role': 'dog',
                                     'px1280': size1280(b, f['w'], f['h'])}
                                    for b in inp['labels']], True)
            n_small += 1
    # 3. confirmed dogs: one frame per uploader-day the promoted detector's
    #    training set holds nothing of
    def fresh(f):
        return (not f.get('ds') and not f.get('frame_label')
                and not f.get('test_batch') and f['group']
                and f['group'] not in ds_groups and f['seq'] not in ds_seqs)
    by_group = collections.defaultdict(list)
    for iid, f in fr.items():
        if iid in used or not fresh(f):
            continue
        inp = frame_input(iid, f, fixes)
        known = resolve(inp)
        if known['conflict']:
            continue
        if known['dogs']:
            by_group[f['group']].append(('dog', iid, known))
        elif known['notdogs']:
            by_group[f['group']].append(('notdog', iid, known))
    groups = sorted(by_group)
    rng.shuffle(groups)
    want_dog = dict(zip(range(len(BANDS)), a.dog_quota))
    got_dog = collections.Counter()
    n_rej1 = 0
    taken_groups = set()
    for g in groups:
        rows = by_group[g]
        rng.shuffle(rows)
        dogs = [r for r in rows if r[0] == 'dog']
        if dogs:
            _, iid, known = dogs[0]
            f = fr[iid]
            b = band_of(min(size1280(d, f['w'], f['h'])
                            for d in known['dogs']))
            if got_dog[b] < want_dog[b]:
                got_dog[b] += 1
                taken_groups.add(g)
                add('confirmed_dogs', iid,
                    [{'box': list(d), 'role': 'dog',
                      'px1280': size1280(d, f['w'], f['h'])}
                     for d in known['dogs']]
                    + [{'box': list(d), 'role': 'rejected',
                        'px1280': size1280(d, f['w'], f['h'])}
                       for d in known['notdogs']], False)
                continue
        nots = [r for r in rows if r[0] == 'notdog']
        if nots and n_rej1 < a.rejected_gen1:
            _, iid, known = nots[0]
            f = fr[iid]
            n_rej1 += 1
            taken_groups.add(g)
            add('rejected', iid,
                [{'box': list(d), 'role': 'rejected',
                  'px1280': size1280(d, f['w'], f['h'])}
                 for d in known['notdogs']], False, note='gen1')
    # 4. the gate's gen-2 leak test, as frames: boxes the CURRENT detector
    #    drew and a person rejected
    with open(a.leak) as fh:
        leak = json.load(fh)
    n_leak = n_disputed = 0
    for it in leak['items']:
        iid, _, di = it['key'].partition('#')
        f = fr.get(iid)
        if not f or iid in used:
            continue
        g2 = {d[0]: d for d in f['g2']}
        box = fixes.get((2, iid, int(di))) or (g2.get(int(di)) or
                                                [None, None, None])[2]
        if box is None:
            continue
        p = (g2.get(int(di)) or [None] * 4)[3]
        if p is not None and (p >= DISPUTE_P if it['label'] == 'not_dog'
                              else p < DOUBT_P):
            n_disputed += 1       # the gate disagrees with the click
            continue
        role = 'rejected' if it['label'] == 'not_dog' else 'dog'
        add('rejected', iid, [{'box': list(box), 'role': role,
                               'px1280': size1280(box, f['w'], f['h'])}],
            False, note='gen2_leak')
        n_leak += 1

    groups_out = sorted({i['group'] for i in items if i['group']})
    seqs_out = sorted({i['seq'] for i in items if i['seq']}
                      | set(doc['test_seqs']) | set(leak['sequences']))
    out = {
        'name': 'dogdet_tests_v1', 'seed': a.seed,
        'facts_dataset': doc['dataset'],
        'purpose': 'frozen detector tests; nothing in these groups or '
                   'sequences is trained or validated on',
        'disputed': 'a clicked verdict the gate disagrees with ("not a dog" '
                    'at p >= %g, "dog" at p < %g) is in no set: it is neither '
                    'a dog to find nor a rejected box. Hand-drawn boxes '
                    'stand.' % (DISPUTE_P, DOUBT_P),
        'sets': {
            'holdout': 'whole frames, hand-labelled; promoted-line '
                       'detectors never trained on them. Recall and false '
                       'boxes per frame.',
            'small_dogs': 'whole frames picked where the FIRST detector drew '
                          'nothing: only measures how many of its misses a '
                          'model finds. Recall and false boxes per frame.',
            'confirmed_dogs': 'one frame per uploader-day outside the '
                              'promoted training set, with boxes a person '
                              'called a dog. Recall only: the rest of the '
                              'frame is unlabelled. Biased to dogs an older '
                              'detector found.',
            'rejected': 'boxes a person called not a dog. The share a model '
                        'still draws. gen2_leak rows are the CURRENT '
                        "detector's own errors (it scores 100% by "
                        'construction); gen1 rows are the first '
                        "detector's.",
        },
        'counts': {'holdout': n_hold, 'small_dogs': n_small,
                   'confirmed_dogs': sum(got_dog.values()),
                   'confirmed_dogs_by_band': {
                       '%g-%g' % BANDS[b]: got_dog[b]
                       for b in range(len(BANDS))},
                   'rejected_gen1': n_rej1, 'rejected_gen2_leak': n_leak,
                   'gen2_leak_left_out_disputed': n_disputed},
        'groups': groups_out, 'sequences': seqs_out, 'items': items,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + '.tmp', 'w') as fh:
        json.dump(out, fh)
    os.replace(a.out + '.tmp', a.out)
    print(json.dumps(out['counts'], indent=1))
    print('%d groups, %d sequences reserved -> %s' % (
        len(groups_out), len(seqs_out), a.out))
    return 0


# ── plan: the split and every view ──────────────────────────────────────────

def plan(a):
    doc = load_facts(a.stage)
    fr = doc['frames']
    with open(a.tests) as fh:
        tdoc = json.load(fh)
    t_ids = {i['image_id'] for i in tdoc['items']}
    t_groups, t_seqs = set(tdoc['groups']), set(tdoc['sequences'])
    fixes = corrections()
    rng = random.Random(a.seed)
    why_out = collections.Counter()

    usable = {}
    for iid, f in fr.items():
        if iid in t_ids or f.get('test_batch'):
            why_out['test_frame'] += 1
        elif f['group'] in t_groups or f['seq'] in t_seqs:
            why_out['test_group'] += 1
        else:
            if not f['group']:
                # no sequence on record: a group of its own, pinned to train
                # (it cannot prove it is unrelated to a val frame)
                f['group'] = 'x:%s' % iid
                why_out['no_sequence_pinned_to_train'] += 1
            usable[iid] = f
    # val: the groups of the promoted set's val frames, then whole groups
    # promoted until val is big enough to rank models on
    by_group = collections.defaultdict(list)
    for iid, f in usable.items():
        by_group[f['group']].append(iid)
    val_groups = {f['group'] for f in usable.values()
                  if f.get('ds') and f['ds']['split'] == 'val'}
    n_val = sum(len(by_group[g]) for g in val_groups)
    cands = sorted(g for g in by_group if g not in val_groups
                   and not g.startswith('x:')
                   and len(by_group[g]) <= a.val_group_max)
    rng.shuffle(cands)
    for g in cands:
        if n_val >= a.val_frames:
            break
        val_groups.add(g)
        n_val += len(by_group[g])

    views = []
    stats = collections.Counter()
    for iid in sorted(usable):
        f = usable[iid]
        inp = frame_input(iid, f, fixes)
        if inp is None:
            why_out['label_size_mismatch'] += 1
            continue
        known = resolve(inp)
        if known['conflict']:
            why_out['people_disagree'] += 1
            continue
        if known['disputed']:
            stats['frames_with_a_disputed_click'] += 1
            stats['disputed_clicks'] += known['disputed']
        got = plan_frame(iid, inp, known, frame_rng(iid))
        if not got:
            why_out['nothing_cuttable' if (known['dogs'] or known['notdogs'])
                    else 'nothing_judged'] += 1
            continue
        split = 'val' if f['group'] in val_groups else 'train'
        g2_judged = any(v[0] == 2 for v in f.get('verdicts') or [])
        for k, v in enumerate(got):
            tile = [int(round(x)) for x in v['tile']]
            name = ('%s_f' % iid if v['kind'] == 'full' else
                    '%s_t%d_%d_%d' % (iid, tile[0], tile[1],
                                      tile[2] - tile[0]))
            views.append({'name': name, 'image_id': iid, 'split': split,
                          'kind': v['kind'], 'why': v['why'], 'tile': tile,
                          'labels': [[round(x, 2) for x in b]
                                     for b in v['labels']],
                          'group': f['group'], 'src': f['src'],
                          'w': f['w'], 'h': f['h'], 'pano': bool(f['pano']),
                          'gen2_verdict': g2_judged,
                          'in_promoted_set': bool(f.get('ds'))})
            stats['%s/%s/%s' % (split, v['kind'],
                                'dog' if v['labels'] else 'bg')] += 1
    out = {'tests': tdoc['name'], 'seed': a.seed,
           'params': {'TILE': TILE, 'SHRINK': SHRINK, 'DOUBT_P': DOUBT_P,
                      'DISPUTE_P': DISPUTE_P,
                      'DOUBT_CONF1': DOUBT_CONF1,
                      'KEEP_VISIBLE': KEEP_VISIBLE, 'FULL_LONG': FULL_LONG},
           'frames_in': len(fr), 'frames_usable': len(usable),
           'frames_with_a_view': len({v['image_id'] for v in views}),
           'left_out': dict(why_out), 'views_by': dict(stats),
           'val_groups': len(val_groups), 'views': views}
    with open(os.path.join(a.stage, 'plan.json.tmp'), 'w') as fh:
        json.dump(out, fh)
    os.replace(os.path.join(a.stage, 'plan.json.tmp'),
               os.path.join(a.stage, 'plan.json'))
    print(json.dumps({k: v for k, v in out.items() if k != 'views'},
                     indent=1))
    return 0


# ── cut: write the tiles ────────────────────────────────────────────────────

def _cut_frame(job):
    out, rows = job
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    done = []
    src = rows[0]['src']

    def paths(r):
        return (os.path.join(out, 'images', r['split'], r['name'] + '.jpg'),
                os.path.join(out, 'labels', r['split'], r['name'] + '.txt'))

    def label(r):
        with open(paths(r)[1], 'w') as fh:
            fh.write(yolo_lines(r['labels'], r['tile']))

    # a name is the file and the cut, so a picture already there is the
    # same picture: a second run only cuts what is missing
    if all(os.path.exists(paths(r)[0]) for r in rows):
        for r in rows:
            label(r)
        return [(r['name'], None) for r in rows]
    try:
        im = Image.open(src)
        im.load()
    except Exception as e:                # noqa: BLE001 - counted, not lost
        return [(r['name'], 'unreadable: %s' % type(e).__name__)
                for r in rows]
    if im.size != (rows[0]['w'], rows[0]['h']):
        return [(r['name'], 'size_changed') for r in rows]
    if im.mode != 'RGB':
        im = im.convert('RGB')
    for r in rows:
        x1, y1, x2, y2 = r['tile']
        di = paths(r)[0]
        label(r)
        if os.path.exists(di):
            done.append((r['name'], None))
            continue
        if r['kind'] == 'full':
            w, h = im.size
            s = min(1.0, FULL_LONG / float(max(w, h)))
            view = im if s >= 1.0 else im.resize(
                (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                Image.LANCZOS)
        else:
            view = im.crop((x1, y1, x2, y2))
        view.save(di + '.part', 'JPEG', quality=93)
        os.replace(di + '.part', di)
        done.append((r['name'], None))
    return done


def cut(a):
    import multiprocessing as mp
    with open(os.path.join(a.stage, 'plan.json')) as fh:
        pl = json.load(fh)
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    by_frame = collections.defaultdict(list)
    for v in pl['views']:
        by_frame[v['image_id']].append(v)
    jobs = [(a.out, rows) for _, rows in sorted(by_frame.items())]
    bad = {}
    n = 0
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(_cut_frame, jobs, chunksize=8):
            for name, err in res:
                n += 1
                if err:
                    bad[name] = err
            if n % 5000 < len(res):
                print('PROGRESS %d/%d views' % (n, len(pl['views'])),
                      flush=True)
    views = [v for v in pl['views'] if v['name'] not in bad]
    # what an earlier plan cut and this one does not
    want = {(v['split'], v['name']) for v in views}
    stale = 0
    for kind, ext in (('images', '.jpg'), ('labels', '.txt')):
        for split in ('train', 'val'):
            d = os.path.join(a.out, kind, split)
            for fn in os.listdir(d):
                if (split, fn[:-len(ext)]) not in want or not fn.endswith(ext):
                    os.remove(os.path.join(d, fn))
                    stale += kind == 'images'
    for fn in os.listdir(os.path.join(a.out, 'labels')):
        if fn.endswith('.cache'):
            os.remove(os.path.join(a.out, 'labels', fn))
    print('%d views written, %d failed %s, %d stale removed' % (
        len(views), len(bad),
        dict(collections.Counter(bad.values())), stale), flush=True)
    write_lists(a.out, views, a.bg_frac, a.bg_per_group, a.seed)
    with open(os.path.join(a.out, 'views.jsonl'), 'w') as fh:
        for v in views:
            fh.write(json.dumps({k: v[k] for k in v if k != 'src'}) + '\n')
    man = {k: v for k, v in pl.items() if k != 'views'}
    man['written'] = len(views)
    man['failed'] = dict(collections.Counter(bad.values()))
    with open(os.path.join(a.out, 'tiles_manifest.json'), 'w') as fh:
        json.dump(man, fh, indent=1)
    return 0


def pick_backgrounds(views, n_dog, frac, per_group, seed):
    """The background views a training list takes: the newest detector's
    rejected boxes first, tiles before whole frames, at most `per_group` a
    group, until they are `frac` of the list."""
    rng = random.Random(seed)
    bgs = [v for v in views if not v['labels']]
    rng.shuffle(bgs)
    bgs.sort(key=lambda v: (not v['gen2_verdict'], v['kind'] != 'tile'))
    want = int(round(frac / (1.0 - frac) * n_dog)) if frac < 1 else len(bgs)
    took, per = [], collections.Counter()
    for v in bgs:
        if len(took) >= want:
            break
        if per[v['group']] >= per_group:
            continue
        per[v['group']] += 1
        took.append(v)
    return took


def write_lists(out, views, bg_frac, bg_per_group, seed):
    """The lists an arm trains on. Every list is a subset of the same files,
    so arms differ by a text file and nothing else."""
    def rel(v):
        return './images/%s/%s.jpg' % (v['split'], v['name'])
    tr = [v for v in views if v['split'] == 'train']
    va = [v for v in views if v['split'] == 'val']
    lists = {}
    for tag, keep in (('', lambda v: True),
                      ('_tiles', lambda v: v['kind'] == 'tile'),
                      ('_full', lambda v: v['kind'] == 'full')):
        sub = [v for v in tr if keep(v)]
        dogs = [v for v in sub if v['labels']]
        bgs = pick_backgrounds(sub, len(dogs), bg_frac, bg_per_group, seed)
        lists['train%s' % tag] = dogs + bgs
    lists['train_allbg'] = tr
    lists['val'] = va
    for name, rows in lists.items():
        with open(os.path.join(out, name + '.txt'), 'w') as fh:
            for v in sorted(rows, key=lambda v: v['name']):
                fh.write(rel(v) + '\n')
        print('%-14s %6d views (%d background)' % (
            name, len(rows), sum(1 for v in rows if not v['labels'])),
            flush=True)
        if name != 'val':
            with open(os.path.join(out, 'dataset_%s.yaml' % name), 'w') as fh:
                fh.write('train: %s.txt\nval: val.txt\n\nnames:\n  0: target\n'
                         % name)
    with open(os.path.join(out, 'dataset.yaml'), 'w') as fh:
        fh.write('train: train.txt\nval: val.txt\n\nnames:\n  0: target\n')


def pack_tests(a):
    """The test frames as a directory a scorer can be handed: tests.json and
    images/<image_id>.jpg, the files as they are on disk (no re-encode)."""
    import shutil
    doc = load_facts(a.stage)
    with open(a.tests) as fh:
        tdoc = json.load(fh)
    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    n = 0
    for it in tdoc['items']:
        src = doc['frames'][it['image_id']]['src']
        dst = os.path.join(a.out, 'images', it['image_id'] + '.jpg')
        if not os.path.exists(dst):
            shutil.copyfile(src, dst + '.part')
            os.replace(dst + '.part', dst)
        n += 1
    want = {it['image_id'] + '.jpg' for it in tdoc['items']}
    for fn in os.listdir(os.path.join(a.out, 'images')):
        if fn not in want:            # of an earlier cut of the tests
            os.remove(os.path.join(a.out, 'images', fn))
    with open(os.path.join(a.out, 'tests.json'), 'w') as fh:
        json.dump(tdoc, fh)
    print('%d test frames -> %s' % (n, a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('facts')
    f.add_argument('--stage', required=True)
    f.add_argument('--dataset', required=True,
                   help='the detector dataset the promoted model trained on')
    f.add_argument('--gen1', required=True, help='the gen-1 detector store')
    f.add_argument('--gen2', required=True, help='the gen-2 detector store')
    f.add_argument('--gate', required=True,
                   help="the DINOv3 gate's shards over the gen-2 store")
    f.add_argument('--memory', default='8GB')
    t = sub.add_parser('tests')
    t.add_argument('--stage', required=True)
    t.add_argument('--out', default=TESTS)
    t.add_argument('--holdout', required=True,
                   help='JSON list of the clean holdout image ids')
    t.add_argument('--leak', default=os.path.join(
        REPO, 'data', 'dogbin_leak_test_gen2.json'))
    t.add_argument('--dog-quota', type=int, nargs=4,
                   default=(150, 350, 300, 200),
                   help='confirmed-dog frames per size band '
                        '(<16, 16-32, 32-64, 64+ px at the 1280 sweep)')
    t.add_argument('--rejected-gen1', type=int, default=300)
    t.add_argument('--seed', type=int, default=20261208)
    t.add_argument('--force', action='store_true')
    p = sub.add_parser('plan')
    p.add_argument('--stage', required=True)
    p.add_argument('--tests', default=TESTS)
    p.add_argument('--val-frames', type=int, default=1500)
    p.add_argument('--val-group-max', type=int, default=30)
    p.add_argument('--seed', type=int, default=SEED)
    c = sub.add_parser('cut')
    c.add_argument('--stage', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--workers', type=int, default=6)
    c.add_argument('--bg-frac', type=float, default=0.25,
                   help='background share of the default training lists')
    c.add_argument('--bg-per-group', type=int, default=3)
    c.add_argument('--seed', type=int, default=SEED)
    k = sub.add_parser('pack-tests')
    k.add_argument('--stage', required=True)
    k.add_argument('--tests', default=TESTS)
    k.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return {'facts': facts, 'tests': tests, 'plan': plan, 'cut': cut,
            'pack-tests': pack_tests}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
