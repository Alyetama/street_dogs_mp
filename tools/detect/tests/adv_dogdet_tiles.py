#!/usr/bin/env python3
"""The tile build takes a tile only when everything in it is known.

    python tools/detect/tests/adv_dogdet_tiles.py

What would go wrong quietly, and so is pinned here:

  T1  two boxes of one object are one object: by overlap, and by one lying
      inside the other (a dog boxed with and without its leash)
  T2  a tile touching a box in doubt is not cut; a dog cut in two by the
      tile edge is not cut; a dog mostly inside is a clipped label
  T3  a placed tile holds its target whole, lies inside the frame, and
      avoids every doubt box -- or is not placed at all
  T4  a verdict carries to the other generation's box by overlap; an
      unjudged box the gate scores as a likely dog is a doubt, one it scores
      low is background; people disagreeing drops the frame
  T5  a frame with a doubt gets no whole-frame view; labels are written in
      the tile's own coordinates
  T6  no group is on both sides of the split, and nothing of a test group
      or sequence is planned at all
  T7  a background list stays under its share and its per-group cap
  T8  a click the gate disagrees with is a doubt, not a label and not a
      background: a "not a dog" on a box the gate calls a dog, a "dog" on one
      it does not. A box drawn by hand stands

Each check has a mutant that must fail it.
"""
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_dogdet_tiles as bt  # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    if not ok:
        FAILS.append('%s %s' % (name, detail))


def t1():
    a = (100, 100, 200, 200)
    check('T1 overlap', bt.same_thing(a, (110, 110, 210, 210)))
    check('T1 apart', not bt.same_thing(a, (300, 300, 400, 400)))
    # a dog-only box inside a dog-with-leash box: IoU 0.25, contained
    check('T1 contained', bt.same_thing(a, (0, 0, 200, 200)))
    check('T1 touching', not bt.same_thing(a, (200, 100, 300, 200)))
    # ... but a box round the whole street is not the dog inside it
    check('T1 swallowed', not bt.same_thing(a, (0, 0, 400, 400)))


def t2():
    tile = (0, 0, 1280, 1280)
    dog = (100, 100, 200, 200)
    check('T2 clean', bt.tile_ok(tile, [dog], []) == [dog])
    check('T2 doubt', bt.tile_ok(tile, [dog], [(1270, 0, 1400, 50)]) is None)
    check('T2 cut dog', bt.tile_ok(tile, [(1240, 0, 1340, 100)], []) is None)
    got = bt.tile_ok(tile, [(1200, 0, 1300, 100)], [])
    check('T2 clipped', got == [(1200, 0, 1280, 100)], repr(got))
    check('T2 sliver', bt.tile_ok(tile, [(1275, 0, 1375, 100)], []) == [])


def t3():
    rng = random.Random(1)
    w, h = 4000, 3000
    for _ in range(300):
        x, y = rng.uniform(0, w - 150), rng.uniform(0, h - 150)
        target = (x, y, x + rng.uniform(10, 150), y + rng.uniform(10, 150))
        doubts = []
        for _ in range(rng.randint(0, 3)):
            dx, dy = rng.uniform(0, w - 80), rng.uniform(0, h - 80)
            d = (dx, dy, dx + 80, dy + 80)
            if bt.inter(d, target) == 0:
                doubts.append(d)
        got = bt.place(target, w, h, [target], doubts, rng)
        if got is None:
            continue
        tile, labels = got
        check('T3 inside frame', tile[0] >= 0 and tile[1] >= 0
              and tile[2] <= w and tile[3] <= h, repr(tile))
        check('T3 holds target', bt.visible(target, tile) > 0.999)
        check('T3 avoids doubts',
              all(bt.inter(d, tile) == 0 for d in doubts))
        check('T3 size', tile[2] - tile[0] == bt.TILE
              and tile[3] - tile[1] == bt.TILE)
    # a doubt box on top of the target's only room: nothing to place
    target = (600, 600, 700, 700)
    check('T3 impossible', bt.place(
        target, 1400, 1400, [target], [(705, 600, 760, 700)], rng) is None)
    # a frame smaller than a tile is its own tile
    got = bt.place((10, 10, 50, 50), 800, 600, [(10, 10, 50, 50)], [], rng)
    check('T3 small frame', got and got[0] == (0.0, 0.0, 800.0, 600.0),
          repr(got))


def t4():
    base = {'labels': None, 'complete': True}
    # a gen-1 "not a dog" covers the gen-2 box of the same thing
    k = bt.resolve(dict(base, g1=[(0, 0.6, (100, 100, 200, 200))],
                        g2=[(3, 0.7, (105, 102, 204, 198), 0.3)],
                        verdicts=[(1, 0, 'not_dog', None)]))
    check('T4 carried', not k['doubts'] and len(k['notdogs']) == 1, repr(k))
    # det_idx is not what carries it: gen-2 det 0 elsewhere stays a doubt
    k = bt.resolve(dict(base, g1=[(0, 0.6, (100, 100, 200, 200))],
                        g2=[(0, 0.7, (900, 900, 990, 990), 0.99)],
                        verdicts=[(1, 0, 'not_dog', None)]))
    check('T4 not by number', len(k['doubts']) == 1, repr(k))
    k = bt.resolve(dict(base, g1=[], verdicts=[],
                        g2=[(0, 0.7, (0, 0, 50, 50), 0.19),
                            (1, 0.7, (500, 500, 550, 550), 0.2),
                            (2, 0.7, (800, 800, 850, 850), None)]))
    check('T4 gate decides', k['doubts'] == [(500, 500, 550, 550),
                                             (800, 800, 850, 850)], repr(k))
    k = bt.resolve(dict(base, g2=[], verdicts=[],
                        g1=[(0, 0.24, (0, 0, 50, 50)),
                            (1, 0.25, (500, 500, 550, 550))]))
    check('T4 gen-1 alone', k['doubts'] == [(500, 500, 550, 550)], repr(k))
    k = bt.resolve(dict(base, verdicts=[],
                        g1=[(0, 0.9, (500, 500, 550, 550))],
                        g2=[(0, 0.9, (502, 501, 551, 549), 0.05)]))
    check('T4 gen-2 covers gen-1', not k['doubts'], repr(k))
    k = bt.resolve(dict(base, labels=[(100, 100, 200, 200)], g2=[],
                        g1=[(0, 0.6, (102, 101, 199, 202))],
                        verdicts=[(1, 0, 'not_dog', None)]))
    check('T4 conflict', k['conflict'])
    k = bt.resolve(dict(base, labels=[(100, 100, 200, 200)], g2=[],
                        g1=[(0, 0.6, (102, 101, 199, 202))],
                        verdicts=[(1, 0, 'dog', None)]))
    check('T4 one dog once', len(k['dogs']) == 1 and not k['conflict'])


def t5():
    rng = random.Random(0)
    fr = {'w': 4000, 'h': 3000, 'complete': True}
    dog = (2000.0, 1500.0, 2100.0, 1600.0)
    known = {'dogs': [dog], 'notdogs': [], 'doubts': [], 'conflict': False}
    views = bt.plan_frame('1', fr, known, rng)
    check('T5 full + tile', sorted(v['kind'] for v in views)
          == ['full', 'tile'], repr([v['kind'] for v in views]))
    known['doubts'] = [(100.0, 100.0, 160.0, 160.0)]
    views = bt.plan_frame('1', fr, known, rng)
    check('T5 no full with a doubt', [v['kind'] for v in views] == ['tile'])
    tile = views[0]['tile']
    text = bt.yolo_lines(views[0]['labels'], tile)
    cls, cx, cy, bw, bh = text.split()
    check('T5 label in tile coords',
          abs(float(cx) * bt.TILE + tile[0] - 2050) < 0.01
          and abs(float(bw) * bt.TILE - 100) < 0.01, text)
    known['conflict'] = True
    check('T5 conflict', bt.plan_frame('1', fr, known, rng) == [])


def _facts(n=120):
    rng = random.Random(3)
    frames = {}
    for i in range(n):
        g = 'c:u%d|2020-01-0%d' % (i % 20, 1 + i % 3)
        frames[str(i)] = {
            'w': 4000, 'h': 3000, 'src': '/nowhere/%d.jpg' % i,
            'seq': 'seq%d' % (i % 40), 'group': g, 'pano': False,
            'g1': [[0, 0.8, [1000.0, 1000.0, 1100.0, 1100.0]]], 'g2': [],
            'verdicts': [[1, 0, 'dog' if rng.random() < 0.7 else 'not_dog',
                          None, 'x']],
            'ds': None, 'frame_label': None, 'test_batch': False}
    return {'dataset': 'd', 'test_seqs': [], 'frames': frames}


def t6():
    with tempfile.TemporaryDirectory() as d:
        doc = _facts()
        with open(os.path.join(d, 'facts.json'), 'w') as fh:
            json.dump(doc, fh)
        tests = {'name': 't', 'items': [{'image_id': '0'}],
                 'groups': [doc['frames']['0']['group']],
                 'sequences': ['seq7']}
        tp = os.path.join(d, 'tests.json')
        with open(tp, 'w') as fh:
            json.dump(tests, fh)
        bt.corrections = lambda: {}
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            bt.main(['plan', '--stage', d, '--tests', tp,
                     '--val-frames', '20'])
        with open(os.path.join(d, 'plan.json')) as fh:
            pl = json.load(fh)
    side = {}
    for v in pl['views']:
        side.setdefault(v['group'], set()).add(v['split'])
    check('T6 views', len(pl['views']) > 50, str(len(pl['views'])))
    check('T6 one side per group', all(len(s) == 1 for s in side.values()))
    check('T6 both splits', {'train', 'val'} == set().union(*side.values()))
    check('T6 test group out', tests['groups'][0] not in side)
    seqs = {doc['frames'][v['image_id']]['seq'] for v in pl['views']}
    check('T6 test sequence out', 'seq7' not in seqs)


def t7():
    views = []
    for i in range(400):
        views.append({'name': 'b%d' % i, 'labels': [], 'kind': 'tile',
                      'group': 'g%d' % (i % 50), 'gen2_verdict': i % 5 == 0})
    took = bt.pick_backgrounds(views, 300, 0.25, 3, 0)
    check('T7 share', len(took) == 100, str(len(took)))
    per = {}
    for v in took:
        per[v['group']] = per.get(v['group'], 0) + 1
    check('T7 per group', max(per.values()) <= 3)
    n2 = sum(1 for v in took if v['gen2_verdict'])
    # 80 such views sit in 10 groups: the cap of 3 lets 30 through, and
    # all 30 come before any older one
    check('T7 newest errors first', n2 == 30, str(n2))


def t8():
    base = {'labels': None, 'complete': True, 'g1': []}
    box = (100, 100, 200, 200)
    g2 = lambda p: [(0, 0.8, (103, 101, 202, 199), p)]    # noqa: E731
    # the walked dog somebody clicked away
    k = bt.resolve(dict(base, g2=g2(0.96),
                        verdicts=[(2, 0, 'not_dog', box)]))
    check('T8 not-dog disputed', not k['notdogs'] and k['doubts'] == [box]
          and k['disputed'] == 1, repr(k))
    k = bt.resolve(dict(base, g2=g2(0.49),
                        verdicts=[(2, 0, 'not_dog', box)]))
    check('T8 not-dog stands', k['notdogs'] == [box] and not k['doubts'],
          repr(k))
    # the goat somebody clicked as a dog
    k = bt.resolve(dict(base, g2=g2(0.02), verdicts=[(2, 0, 'dog', box)]))
    check('T8 dog disputed', not k['dogs'] and k['doubts'] == [box], repr(k))
    k = bt.resolve(dict(base, g2=g2(0.2), verdicts=[(2, 0, 'dog', box)]))
    check('T8 dog stands', k['dogs'] == [box] and not k['doubts'], repr(k))
    # a clicked label of the training set is a click
    k = bt.resolve(dict(base, labels=[box], g2=g2(0.02), verdicts=[]))
    check('T8 clicked label disputed', not k['dogs'] and k['doubts'] == [box],
          repr(k))
    # ... a drawn one is not, and a click on it does not unseat it
    k = bt.resolve(dict(base, labels=[box], drawn=True, g2=g2(0.02),
                        verdicts=[(2, 0, 'dog', None)]))
    check('T8 drawn stands', k['dogs'] == [box] and not k['doubts'], repr(k))
    # no gen-2 box, so no gate score: the click is all there is
    k = bt.resolve(dict(base, g2=[], verdicts=[(1, 5, 'not_dog', box)]))
    check('T8 unscored stands', k['notdogs'] == [box] and not k['doubts'],
          repr(k))
    # a disputed box keeps the whole-frame view from being cut
    fr = dict(base, w=4000, h=3000, g2=g2(0.96),
              verdicts=[(2, 0, 'not_dog', box)])
    got = bt.plan_frame('x', fr, bt.resolve(fr), random.Random(0))
    check('T8 no view', got == [], repr(got))


CHECKS = (t1, t2, t3, t4, t5, t6, t7, t8)


def run():
    del FAILS[:]
    for c in CHECKS:
        c()
    return list(FAILS)


def mutants():
    """Each breaks one rule; the checks must notice."""
    out = []

    def with_patch(name, patch, undo):
        patch()
        try:
            try:
                fails = run()
            except (Exception, SystemExit) as e:   # noqa: BLE001
                fails = ['raised %s' % type(e).__name__]
        finally:
            undo()
        out.append((name, bool(fails)))

    keep = {}

    def swap(attr, new):
        def patch():
            keep[attr] = getattr(bt, attr)
            setattr(bt, attr, new)

        def undo():
            setattr(bt, attr, keep[attr])
        return patch, undo

    with_patch('doubts ignored by tile_ok', *swap(
        'tile_ok', lambda tile, dogs, doubts: [
            bt.clip(d, tile) for d in dogs
            if bt.visible(d, tile) >= bt.KEEP_VISIBLE]))
    with_patch('containment not a match', *swap('CONTAIN', 2.0))
    with_patch('every unjudged box trusted', *swap('DOUBT_P', 2.0))
    with_patch('cut dogs kept', *swap('DROP_VISIBLE', 1.0))
    with_patch('gen-1 doubts dropped', *swap('DOUBT_CONF1', 2.0))
    with_patch('a not-dog click always believed', *swap('DISPUTE_P', 2.0))
    real = bt.resolve
    with_patch('a drawn box doubted like a click', *swap(
        'resolve', lambda fr: real(dict(fr, drawn=False))))
    with_patch('no per-group cap', *swap(
        'pick_backgrounds',
        lambda views, n, frac, per, seed: [v for v in views
                                           if not v['labels']][:100]))
    return out


def main():
    fails = run()
    for f in fails:
        print('FAIL', f)
    ms = mutants()
    alive = [n for n, caught in ms if not caught]
    for n in alive:
        print('MUTANT SURVIVED', n)
    again = run()          # the patches are undone: the checks pass again
    if fails or alive or again:
        return 1
    print('adv_dogdet_tiles: %d checks pass, %d mutants caught'
          % (len(CHECKS), len(ms)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
