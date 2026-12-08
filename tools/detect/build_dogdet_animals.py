#!/usr/bin/env python3
"""Add another project's "this is some other animal" labels to the detector's
tile dataset as background, and hold some of them out as a test.

    python tools/detect/build_dogdet_animals.py build \\
        --labels OTHER_ANIMALS/labels.sqlite --stage STAGE --base TILE_SET \\
        --gen1 STORE --gen2 STORE --gate SHARDS \\
        --out ADDON_DIR --tests-out TEST_DIR

WHY. A second review project labels livestock and monkeys on boxes of the
same first-generation detector, on the same frames. Measured 2026-12-08: the
current detector redraws about one in nine of those animals at conf 0.25.
Each such label is a person saying "not a dog" of a detector box, which is
exactly what the tile build turns into a background tile.

NOT A CLASS. The detector stays one-class. An animal is never a label: its
tile is cut with no dog in it (or with the dogs the dog project already
knows there). Only one animal of a herd is labelled, so its neighbours are
unjudged boxes, and the tile rule decides as it does everywhere else: a tile
holding a box in doubt is moved, shrunk or not cut.

WHAT A LABEL MEANS HERE
  cow, goat, ..., other_animal, cat, not_animal   -> "not a dog": background
  dog, unsure, anything not in the vocabulary     -> a doubt: no tile holds it

THE ADD-ON TOUCHES NOTHING THAT EXISTS. Tiles are written to --out under the
tile set's own layout, with new lists (`train_tiles_animals`, `train_animals`)
that are the base lists plus the new tiles; unpacked over the tile set they
add files and replace none. Val is not changed, so a run with the add-on is
ranked on the same val as one without. Frames of a test group or sequence, of
a val group, or already in the tile set are left out.

THE TEST is whole groups the tile set has never seen, taken before any tile
is planned: `other_animals`, scored as "rejected boxes still drawn".
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import build_dogdet_tiles as bt  # noqa: E402

# the other project's vocabulary (its contract.py), sorted by what it means
# for a dog detector. A value not listed is treated as a doubt.
NOT_DOG = frozenset((
    'cow', 'water_buffalo', 'goat', 'sheep', 'pig', 'horse', 'donkey',
    'camel', 'chicken', 'vervet', 'macaque', 'baboon', 'langur',
    'other_monkey', 'other_animal', 'cat', 'not_animal'))
NOTE = {'cow': 'cow', 'water_buffalo': 'cow', 'goat': 'goat',
        'sheep': 'sheep', 'horse': 'horse', 'donkey': 'horse'}
PER_GROUP = 3        # background tiles one uploader-day may add
TEST_NAME = 'dogdet_tests_oa_v1'


def role_of(label):
    return 'not_dog' if label in NOT_DOG else 'doubt'


def note_of(label):
    return NOTE.get(label, 'not_animal' if label == 'not_animal' else 'other')


def frame_known(frame, rows, base_input=None):
    """What is known about one frame once the other project's labels are
    added. rows: [{'det_idx', 'label', 'box'}]. Returns (resolve input,
    known) -- `known` as bt.resolve gives it, with the doubt labels added."""
    inp = dict(base_input) if base_input else {
        'w': frame['w'], 'h': frame['h'], 'labels': None, 'drawn': False,
        'g1': [tuple(d) for d in frame['g1']],
        'g2': [tuple(d) for d in frame['g2']], 'verdicts': []}
    inp['complete'] = False        # nobody vouched for the rest of the frame
    verdicts = list(inp.get('verdicts') or [])
    doubt = []
    for r in rows:
        if role_of(r['label']) == 'not_dog':
            verdicts.append((1, r['det_idx'], 'not_dog', r['box']))
        else:
            doubt.append(tuple(r['box']))
    inp['verdicts'] = verdicts
    known = bt.resolve(inp)
    # a box somebody here called a dog, or could not name, is in no tile
    known['notdogs'] = [b for b in known['notdogs']
                        if not any(bt.same_thing(b, d) for d in doubt)]
    known['doubts'] = list(known['doubts']) + doubt
    return inp, known


def sort_frames(frames, t_ids, t_groups, t_seqs, val_groups, base_ids):
    """{image_id: why it is left out, or None}."""
    out = {}
    for iid, f in frames.items():
        if iid in t_ids or f['group'] in t_groups or f['seq'] in t_seqs:
            out[iid] = 'test_group'
        elif f['group'] in val_groups:
            out[iid] = 'val_group'
        elif iid in base_ids:
            out[iid] = 'already_in_tile_set'
        else:
            out[iid] = None
    return out


def pick_test_groups(frames, usable, base_groups, base_seqs, n_boxes, seed):
    """Whole groups, none of them known to the tile set, until they hold
    `n_boxes` animals a test can use. frames[iid]['targets'] are those.

    A group is the uploader's day, and one drive can run past midnight: a
    group sharing a sequence with the tile set is known to it too."""
    by_group = collections.defaultdict(int)
    known = set()
    for iid in usable:
        f = frames[iid]
        if f['group'] in base_groups or f['seq'] in base_seqs:
            known.add(f['group'])
        by_group[f['group']] += len(f['targets'])
    groups = sorted(g for g in by_group if g not in known and by_group[g])
    random.Random(seed).shuffle(groups)
    took, n = set(), 0
    for g in groups:
        if n >= n_boxes:
            break
        took.add(g)
        n += by_group[g]
    return took


def choose(views, per_group, seed):
    """At most `per_group` tiles a group, the ones the current detector
    still draws first."""
    def order(v):
        h = hashlib.sha256(('%d:%s' % (seed, v['name'])).encode())
        return (not v['hard'], h.hexdigest())
    took, per = [], collections.Counter()
    for v in sorted(views, key=order):
        if per[v['group']] >= per_group:
            continue
        per[v['group']] += 1
        took.append(v)
    return took


def write_lists(base, out, views):
    """Base lists plus the new tiles. Returns {list name: n}."""
    add = ['./images/train/%s.jpg' % v['name'] for v in views]
    n = {}
    for tag in ('train_tiles', 'train'):
        with open(os.path.join(base, tag + '.txt')) as fh:
            lines = [l.strip() for l in fh if l.strip()]
        clash = set(lines) & set(add)
        if clash:
            raise SystemExit('%d new tiles are already in %s.txt'
                             % (len(clash), tag))
        name = tag + '_animals'
        with open(os.path.join(out, name + '.txt'), 'w') as fh:
            for l in sorted(lines + add):
                fh.write(l + '\n')
        with open(os.path.join(out, 'dataset_%s.yaml' % name), 'w') as fh:
            fh.write('train: %s.txt\nval: val.txt\n\nnames:\n  0: target\n'
                     % name)
        n[name] = len(lines) + len(add)
    return n


# ── reading the other project and the stores ───────────────────────────────

def read_labels(path):
    """Human labels joined to their boxes, read-only (the file is live)."""
    import sqlite3
    con = sqlite3.connect('file:%s?mode=ro' % path, uri=True)
    out = collections.defaultdict(list)
    n = collections.Counter()
    for (iid, di, seq, label, src, x1, y1, x2, y2, w, h, path_, crop,
         pano) in con.execute(
            "SELECT l.image_id, l.det_idx, l.seq, l.label, l.label_source, "
            "t.x1, t.y1, t.x2, t.y2, t.width, t.height, t.frame_path, "
            "l.crop_box, t.is_pano FROM labels l JOIN tasks t USING (cand_id) "
            "WHERE t.task_type = 'crop_label'"):
        if src != 'human':
            n['not_human'] += 1
            continue
        box = [x1, y1, x2, y2]
        if crop:                      # the reviewer redrew the rectangle
            try:
                c = json.loads(crop)
                box = [float(c['x1']), float(c['y1']), float(c['x2']),
                       float(c['y2'])]
            except (ValueError, KeyError, TypeError):
                pass
        if None in box or box[2] <= box[0] or box[3] <= box[1]:
            n['no_box'] += 1
            continue
        out[str(iid)].append({'det_idx': int(di), 'label': label,
                              'box': [float(v) for v in box], 'seq': seq,
                              'w': w, 'h': h, 'src': path_,
                              'pano': bool(pano)})
        n[role_of(label)] += 1
    con.close()
    return out, dict(n)


def read_stores(ids, a):
    """{image_id: {'w','h','g1','g2','seq','creator','cap','pano'}} off the
    detector stores, the gate's side store and the harvest manifests."""
    import duckdb
    import glob
    import store
    con = duckdb.connect()
    con.execute("SET memory_limit='%s'" % a.memory)
    con.execute('PRAGMA threads=4')
    con.execute('CREATE TEMP TABLE want(image_id VARCHAR)')
    con.executemany('INSERT INTO want VALUES (?)', [(i,) for i in ids])
    out = collections.defaultdict(lambda: {'g1': [], 'g2': []})
    for gen, root in ((2, a.gen2), (1, a.gen1)):
        img = store._sql_src(store._store_globs(root, 'img'))
        det = store._sql_src(store._store_globs(root, 'det'))
        for iid, w, h in con.execute(f"""
                SELECT CAST(i.image_id AS VARCHAR), any_value(i.orig_w),
                       any_value(i.orig_h)
                FROM {img} i SEMI JOIN want t
                  ON t.image_id = CAST(i.image_id AS VARCHAR)
                GROUP BY 1""").fetchall():
            out[iid].setdefault('w', int(w or 0))
            out[iid].setdefault('h', int(h or 0))
            out[iid]['swept%d' % gen] = True
        for iid, di, conf, x1, y1, x2, y2 in con.execute(f"""
                SELECT CAST(d.image_id AS VARCHAR), d.det_idx,
                       any_value(d.conf), any_value(d.x1), any_value(d.y1),
                       any_value(d.x2), any_value(d.y2)
                FROM {det} d SEMI JOIN want t
                  ON t.image_id = CAST(d.image_id AS VARCHAR)
                GROUP BY 1, 2""").fetchall():
            out[iid]['g%d' % gen].append(
                [int(di), float(conf),
                 [float(x1), float(y1), float(x2), float(y2)]])
    shards = sorted(glob.glob(os.path.join(a.gate, 'gate-*.parquet')))
    if not shards:
        raise SystemExit('%s holds no gate shards' % (a.gate,))
    pdog = {}
    for iid, di, p in con.execute(f"""
            SELECT CAST(g.image_id AS VARCHAR), g.det_idx, any_value(g.p_dog)
            FROM read_parquet({shards!r}) g SEMI JOIN want t
              ON t.image_id = CAST(g.image_id AS VARCHAR)
            GROUP BY 1, 2""").fetchall():
        pdog[(iid, int(di))] = float(p) if p is not None else None
    for iid, rec in out.items():
        for r in rec['g2']:
            r.append(pdog.get((iid, r[0])))
    mans = []
    for root in bt._roots().values():
        mans += glob.glob(os.path.join(root, '*', 'all_data_*.parquet'))
    for iid, seq, creator, cap in con.execute(f"""
            SELECT CAST(m.image_id AS VARCHAR),
                   min(CAST(m."sequence" AS VARCHAR)),
                   min(CAST(m.creator AS VARCHAR)),
                   min(CAST(m.captured_at AS VARCHAR))
            FROM read_parquet({mans!r}, union_by_name=true) m
            SEMI JOIN want n ON n.image_id = CAST(m.image_id AS VARCHAR)
            GROUP BY 1""").fetchall():
        out[iid].update(seq=seq, creator=creator, cap=cap)
    return out


def build(a):
    import multiprocessing as mp
    import shutil
    labels, n_labels = read_labels(a.labels)
    print('labels read: %s on %d frames' % (n_labels, len(labels)),
          flush=True)
    doc = bt.load_facts(a.stage)
    with open(a.tests) as fh:
        tdoc = json.load(fh)
    t_ids = {i['image_id'] for i in tdoc['items']} | {
        i for i, f in doc['frames'].items() if f.get('test_batch')}
    t_groups, t_seqs = set(tdoc['groups']), set(tdoc['sequences'])
    base_ids, base_groups, val_groups = set(), set(), set()
    base_seqs = set()
    with open(os.path.join(a.base, 'views.jsonl')) as fh:
        for line in fh:
            v = json.loads(line)
            base_ids.add(v['image_id'])
            base_seqs.add((doc['frames'].get(v['image_id']) or {}).get('seq'))
            base_groups.add(v['group'])
            if v['split'] == 'val':
                val_groups.add(v['group'])
    base_seqs.discard(None)
    fixes = bt.corrections()

    st = read_stores(sorted(labels), a)
    why_out = collections.Counter()
    frames = {}
    for iid, rows in labels.items():
        s = st.get(iid)
        r0 = rows[0]
        if not s or not s.get('swept2') or not s.get('w'):
            why_out['not_swept_by_the_current_detector'] += 1
            continue
        if (s['w'], s['h']) != (r0['w'], r0['h']):
            why_out['size_differs_between_projects'] += 1
            continue
        if not r0['src'] or not os.path.exists(r0['src']):
            why_out['no_file'] += 1
            continue
        seq = s.get('seq') or r0['seq']
        f = {'w': s['w'], 'h': s['h'], 'src': r0['src'], 'seq': seq,
             'group': bt.group_of(seq, s.get('creator'), s.get('cap'))
             or 's:%s' % (seq,),
             'pano': r0['pano'] or s['w'] >= 1.9 * s['h'],
             'g1': s['g1'], 'g2': s['g2'], 'rows': rows}
        base_in = None
        if iid in doc['frames']:       # the dog project knows this frame too
            base_in = bt.frame_input(iid, doc['frames'][iid], fixes)
            if base_in is None:
                why_out['label_size_mismatch'] += 1
                continue
        f['inp'], f['known'] = frame_known(f, rows, base_in)
        # an animal a test can ask about: called not-a-dog, and not disputed
        f['targets'] = [r for r in rows if role_of(r['label']) == 'not_dog'
                        and any(bt.same_thing(tuple(r['box']), b)
                                for b in f['known']['notdogs'])]
        frames[iid] = f
    sorted_ = sort_frames(frames, t_ids, t_groups, t_seqs, val_groups,
                          base_ids)
    for iid, why in sorted_.items():
        if why:
            why_out[why] += 1
    usable = [iid for iid in sorted(frames) if sorted_[iid] is None]

    test_groups = pick_test_groups(frames, usable, base_groups, base_seqs,
                                   a.test_boxes, a.seed)
    test_seqs = {frames[i]['seq'] for i in usable
                 if frames[i]['group'] in test_groups}
    items = []
    for iid in usable:
        f = frames[iid]
        if f['group'] not in test_groups or not f['targets']:
            continue
        items.append({
            'set': 'other_animals', 'image_id': iid, 'w': f['w'], 'h': f['h'],
            'seq': f['seq'], 'group': f['group'], 'pano': bool(f['pano']),
            'complete': False,
            'boxes': [{'box': r['box'], 'role': 'rejected',
                       'px1280': bt.size1280(r['box'], f['w'], f['h']),
                       'label': r['label']} for r in f['targets']],
            'note': note_of(f['targets'][0]['label'])})
    n_test = sum(len(i['boxes']) for i in items)

    views = []
    for iid in usable:
        f = frames[iid]
        if f['group'] in test_groups or f['seq'] in test_seqs:
            why_out['held_out_for_the_test'] += 1
            continue
        if f['known']['conflict']:
            why_out['people_disagree'] += 1
            continue
        got = bt.plan_frame(iid, f['inp'], f['known'], bt.frame_rng(iid))
        if not got:
            why_out['nothing_cuttable'] += 1
            continue
        for v in got:
            tile = [int(round(x)) for x in v['tile']]
            inside = [r for r in f['targets']
                      if bt.visible(tuple(r['box']), tile) >= 0.999]
            if not inside and not v['labels']:
                continue               # a tile round nothing of this project
            hard = any(d[1] >= 0.05 and bt.same_thing(tuple(d[2]),
                                                      tuple(r['box']))
                       for r in inside for d in f['g2'])
            views.append({
                'name': ('%s_f' % iid if v['kind'] == 'full' else
                         '%s_t%d_%d_%d' % (iid, tile[0], tile[1],
                                           tile[2] - tile[0])),
                'image_id': iid, 'split': 'train', 'kind': v['kind'],
                'why': v['why'], 'tile': tile,
                'labels': [[round(x, 2) for x in b] for b in v['labels']],
                'group': f['group'], 'src': f['src'], 'w': f['w'],
                'h': f['h'], 'pano': bool(f['pano']), 'gen2_verdict': False,
                'in_promoted_set': False, 'source': 'other_animals',
                'animals': sorted({r['label'] for r in inside}),
                'hard': bool(hard)})
    planned = len(views)
    views = choose(views, a.per_group, a.seed)

    for sub in ('images/train', 'labels/train'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    by_frame = collections.defaultdict(list)
    for v in views:
        by_frame[v['image_id']].append(v)
    bad = {}
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(
                bt._cut_frame, [(a.out, rows) for _, rows
                                in sorted(by_frame.items())], chunksize=8):
            for name, err in res:
                if err:
                    bad[name] = err
    views = [v for v in views if v['name'] not in bad]
    want = {v['name'] for v in views}
    for kind, ext in (('images', '.jpg'), ('labels', '.txt')):
        d = os.path.join(a.out, kind, 'train')
        for fn in os.listdir(d):       # of an earlier, different cut
            if fn[:-len(ext)] not in want or not fn.endswith(ext):
                os.remove(os.path.join(d, fn))
    lists = write_lists(a.base, a.out, views)
    with open(os.path.join(a.out, 'animals_views.jsonl'), 'w') as fh:
        for v in views:
            fh.write(json.dumps({k: v[k] for k in v if k != 'src'}) + '\n')
    man = {'base': os.path.basename(a.base.rstrip('/')),
           'tests': [tdoc['name'], TEST_NAME], 'seed': a.seed,
           'labels_read': n_labels, 'frames_labelled': len(labels),
           'left_out': dict(why_out), 'tiles_planned': planned,
           'tiles_written': len(views),
           'tiles_failed': dict(collections.Counter(bad.values())),
           'tiles_with_a_dog_label': sum(1 for v in views if v['labels']),
           'tiles_the_current_detector_still_draws': sum(
               1 for v in views if v['hard']),
           'tiles_by_animal': dict(collections.Counter(
               a_ for v in views for a_ in v['animals'])),
           'per_group': a.per_group, 'lists': lists,
           'test_frames': len(items), 'test_boxes': n_test,
           'test_groups': len(test_groups)}
    with open(os.path.join(a.out, 'animals_manifest.json'), 'w') as fh:
        json.dump(man, fh, indent=1)

    if a.tests_out:
        os.makedirs(os.path.join(a.tests_out, 'images'), exist_ok=True)
        keep = {i['image_id'] + '.jpg' for i in items}
        for it in items:
            dst = os.path.join(a.tests_out, 'images', it['image_id'] + '.jpg')
            if not os.path.exists(dst):
                shutil.copyfile(frames[it['image_id']]['src'], dst + '.part')
                os.replace(dst + '.part', dst)
        for fn in os.listdir(os.path.join(a.tests_out, 'images')):
            if fn not in keep:
                os.remove(os.path.join(a.tests_out, 'images', fn))
        tout = {
            'name': TEST_NAME, 'seed': a.seed,
            'purpose': 'other animals a person named on a detector box; '
                       'nothing in these groups is trained or validated on',
            'sets': {'other_animals': 'whole groups the tile set never saw; '
                                      'each box is "rejected": drawing it is '
                                      'a false detection'},
            'counts': {'frames': len(items), 'boxes': n_test,
                       'by_note': dict(collections.Counter(
                           i['note'] for i in items))},
            'groups': sorted(test_groups),
            'sequences': sorted(s_ for s_ in test_seqs if s_),
            'items': items}
        with open(os.path.join(a.tests_out, 'tests.json'), 'w') as fh:
            json.dump(tout, fh)
    print(json.dumps(man, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--labels', required=True,
                   help="the other project's labels.sqlite")
    b.add_argument('--stage', required=True,
                   help="the tile build's stage directory (facts.json)")
    b.add_argument('--base', required=True, help='the tile set to add to')
    b.add_argument('--tests', default=bt.TESTS)
    b.add_argument('--gen1', required=True)
    b.add_argument('--gen2', required=True)
    b.add_argument('--gate', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--tests-out')
    b.add_argument('--test-boxes', type=int, default=300)
    b.add_argument('--per-group', type=int, default=PER_GROUP)
    b.add_argument('--workers', type=int, default=6)
    b.add_argument('--memory', default='8GB')
    b.add_argument('--seed', type=int, default=20261208)
    a = ap.parse_args(argv)
    if os.path.abspath(a.out) == os.path.abspath(a.base):
        raise SystemExit('--out must not be the tile set itself')
    return {'build': build}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
