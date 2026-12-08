#!/usr/bin/env python3
"""Another project's animal labels become background, never a class and
never a leak.

    python tools/detect/tests/adv_dogdet_animals.py

What would go wrong quietly, and so is pinned here:

  A1  an animal label is "not a dog"; `dog`, `unsure` and any word outside
      the vocabulary are doubts
  A2  the tile round a labelled animal carries no label; a box somebody here
      called a dog or could not name is in no tile at all, even when the
      same box also carries an animal label
  A3  an unjudged neighbour the gate thinks is a dog keeps its tile from
      being cut round it, exactly as in the dog project
  A4  a frame of a test group or sequence, of a val group, or already in the
      tile set is left out
  A5  the test is whole groups the tile set never saw -- by group and by
      sequence -- and it stops once it has enough animals
  A6  a group adds at most its cap, the tiles the detector still draws first
  A7  the new lists are the old lists plus the new tiles; the old lists and
      val are not written

Each check has a mutant that must fail it.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_dogdet_animals as ba  # noqa: E402
import build_dogdet_tiles as bt  # noqa: E402

FAILS = []
COW = [2000.0, 1000.0, 2200.0, 1150.0]


def check(name, ok, detail=''):
    if not ok:
        FAILS.append('%s %s' % (name, detail))


def frame(g1=None, g2=None):
    return {'w': 5000, 'h': 2500, 'g1': g1 or [[0, 0.6, COW]],
            'g2': g2 or []}


def a1():
    for word in ('cow', 'goat', 'other_animal', 'cat', 'not_animal',
                 'langur'):
        check('A1 %s' % word, ba.role_of(word) == 'not_dog')
    for word in ('dog', 'unsure', 'puppy', '', None):
        check('A1 %r is a doubt' % (word,), ba.role_of(word) == 'doubt')


def a2():
    rows = [{'det_idx': 0, 'label': 'cow', 'box': COW}]
    inp, known = ba.frame_known(frame(), rows)
    check('A2 animal is a not-dog', known['notdogs'] == [tuple(COW)])
    check('A2 no dog', known['dogs'] == [] and not known['doubts'])
    views = bt.plan_frame('x', inp, known, bt.frame_rng('x'))
    check('A2 one background tile',
          len(views) == 1 and views[0]['labels'] == []
          and views[0]['kind'] == 'tile', views)
    check('A2 nobody vouched for the frame',
          all(v['kind'] != 'full' for v in views))
    # called a dog here: no tile may show it as background
    for word in ('dog', 'unsure'):
        inp, known = ba.frame_known(
            frame(), [{'det_idx': 0, 'label': word, 'box': COW}])
        check('A2 %s is a doubt' % word, tuple(COW) in known['doubts']
              and not known['notdogs'])
        check('A2 %s gets no tile' % word,
              bt.plan_frame('x', inp, known, bt.frame_rng('x')) == [])
    # two people, one box: "cow" and "dog" -- the doubt wins
    inp, known = ba.frame_known(frame(), [
        {'det_idx': 0, 'label': 'cow', 'box': COW},
        {'det_idx': 0, 'label': 'dog', 'box': COW}])
    check('A2 a dog label beats an animal label',
          not known['notdogs'] and tuple(COW) in known['doubts'])
    check('A2 ... and nothing is cut',
          bt.plan_frame('x', inp, known, bt.frame_rng('x')) == [])


def a3():
    near = [2260.0, 1000.0, 2400.0, 1120.0]      # beside the cow
    rows = [{'det_idx': 0, 'label': 'cow', 'box': COW}]
    # the gate calls the neighbour a likely dog: a doubt, and no tile of any
    # size can hold the cow without touching it? it can: the tile moves
    f = frame(g1=[[0, 0.6, COW]], g2=[[5, 0.7, near, 0.9]])
    inp, known = ba.frame_known(f, rows)
    check('A3 neighbour in doubt', tuple(near) in known['doubts'])
    for v in bt.plan_frame('x', inp, known, bt.frame_rng('x')):
        check('A3 tile avoids the doubt', bt.inter(near, v['tile']) == 0, v)
    # the neighbour overlaps the cow: nothing can be cut
    over = [2100.0, 1050.0, 2330.0, 1200.0]
    f = frame(g1=[[0, 0.6, COW]], g2=[[5, 0.7, over, 0.9]])
    inp, known = ba.frame_known(f, rows)
    check('A3 overlapping doubt: no tile',
          bt.plan_frame('x', inp, known, bt.frame_rng('x')) == [])
    # the gate scores the neighbour low: plain background, tile is cut
    f = frame(g1=[[0, 0.6, COW]], g2=[[5, 0.7, over, 0.05]])
    inp, known = ba.frame_known(f, rows)
    check('A3 low gate score is background',
          len(bt.plan_frame('x', inp, known, bt.frame_rng('x'))) == 1)
    # the gate calls the labelled cow itself a dog: disputed, not background
    f = frame(g1=[[0, 0.6, COW]], g2=[[5, 0.7, COW, 0.9]])
    inp, known = ba.frame_known(f, rows)
    check('A3 a disputed animal is no background',
          not known['notdogs'] and tuple(COW) in known['doubts'])


def a4():
    fr = {'t1': {'group': 'gT', 'seq': 's1'}, 't2': {'group': 'g2', 'seq': 'sT'},
          't3': {'group': 'g3', 'seq': 's3'}, 'v': {'group': 'gV', 'seq': 's4'},
          'b': {'group': 'g5', 'seq': 's5'}, 'ok': {'group': 'g6', 'seq': 's6'}}
    got = ba.sort_frames(fr, {'t3'}, {'gT'}, {'sT'}, {'gV'}, {'b'})
    check('A4 test group', got['t1'] == 'test_group')
    check('A4 test sequence', got['t2'] == 'test_group')
    check('A4 test frame', got['t3'] == 'test_group')
    check('A4 val group', got['v'] == 'val_group')
    check('A4 already there', got['b'] == 'already_in_tile_set')
    check('A4 the rest is usable', got['ok'] is None)


def a5():
    fr = {}
    for g in range(40):
        for k in range(2):
            fr['%d_%d' % (g, k)] = {'group': 'g%d' % g, 'seq': 'q%d' % g,
                                    'targets': [1, 2]}
    fr['0_0']['seq'] = 'shared'          # a drive the tile set also holds
    fr['39_0']['targets'] = fr['39_1']['targets'] = []   # nothing to ask
    took = ba.pick_test_groups(fr, sorted(fr), {'g1', 'g2'}, {'shared'},
                               30, 7)
    check('A5 no group of the tile set', not took & {'g1', 'g2'}, took)
    check('A5 no group sharing a sequence with it', 'g0' not in took)
    check('A5 no empty group', 'g39' not in took)
    n = sum(len(f['targets']) for f in fr.values() if f['group'] in took)
    check('A5 enough, and no more than a group over', 30 <= n < 30 + 4, n)
    check('A5 same seed, same test',
          took == ba.pick_test_groups(fr, sorted(fr), {'g1', 'g2'},
                                      {'shared'}, 30, 7))


def a6():
    views = [{'name': 'v%d' % i, 'group': 'g%d' % (i % 3), 'hard': i >= 24}
             for i in range(30)]
    took = ba.choose(views, 3, 0)
    per = {}
    for v in took:
        per[v['group']] = per.get(v['group'], 0) + 1
    check('A6 cap', max(per.values()) == 3 and len(took) == 9, per)
    # 6 hard tiles over 3 groups, 2 each: every one of them is taken
    check('A6 the hard ones first',
          sum(1 for v in took if v['hard']) == 6, took)


def a7():
    with tempfile.TemporaryDirectory() as d:
        base, out = os.path.join(d, 'base'), os.path.join(d, 'out')
        os.makedirs(base)
        os.makedirs(out)
        old = {'train_tiles': ['./images/train/a_t0_0_1280.jpg'],
               'train': ['./images/train/a_t0_0_1280.jpg',
                         './images/train/a_f.jpg']}
        for name, lines in old.items():
            with open(os.path.join(base, name + '.txt'), 'w') as fh:
                fh.write('\n'.join(lines) + '\n')
        n = ba.write_lists(base, out, [{'name': 'z_t5_5_1280'}])
        check('A7 counts', n == {'train_tiles_animals': 2,
                                 'train_animals': 3}, n)
        for name, lines in old.items():
            got = open(os.path.join(out, name + '_animals.txt')).read().split()
            check('A7 %s = old + new' % name,
                  got == sorted(lines + ['./images/train/z_t5_5_1280.jpg']))
            check('A7 %s untouched' % name, open(os.path.join(
                base, name + '.txt')).read().split() == lines)
            y = open(os.path.join(out, 'dataset_%s_animals.yaml' % name)).read()
            check('A7 yaml keeps val', 'val: val.txt' in y
                  and 'train: %s_animals.txt' % name in y)
        check('A7 nothing else written', sorted(os.listdir(out)) == sorted(
            ['train_animals.txt', 'train_tiles_animals.txt',
             'dataset_train_animals.yaml',
             'dataset_train_tiles_animals.yaml']), os.listdir(out))
        try:
            ba.write_lists(base, out, [{'name': 'a_f'}])
            check('A7 a tile already listed is refused', False)
        except SystemExit:
            pass


CHECKS = (a1, a2, a3, a4, a5, a6, a7)


def run():
    del FAILS[:]
    for c in CHECKS:
        c()
    return list(FAILS)


def mutants():
    out = []

    def with_patch(name, mod, attr, new):
        keep = getattr(mod, attr)
        setattr(mod, attr, new)
        try:
            try:
                fails = run()
            except (Exception, SystemExit) as e:   # noqa: BLE001
                fails = ['raised %s' % type(e).__name__]
        finally:
            setattr(mod, attr, keep)
        out.append((name, bool(fails)))

    with_patch('every label is an animal', ba, 'role_of',
               lambda label: 'not_dog')
    with_patch('"dog" trusted as background', ba, 'NOT_DOG',
               ba.NOT_DOG | {'dog'})
    real = ba.frame_known

    def forgets_doubts(frame, rows, base_input=None):
        inp, known = real(frame, [r for r in rows
                                  if ba.role_of(r['label']) == 'not_dog'],
                          base_input)
        return inp, known
    with_patch('a dog label on an animal box dropped', ba, 'frame_known',
               forgets_doubts)
    with_patch('unjudged neighbours trusted', bt, 'DOUBT_P', 2.0)
    with_patch('a disputed animal kept', bt, 'DISPUTE_P', 2.0)
    with_patch('val groups trained on', ba, 'sort_frames',
               lambda fr, ti, tg, ts, vg, bi: {
                   i: ('test_group' if (i in ti or f['group'] in tg
                                        or f['seq'] in ts) else
                       'already_in_tile_set' if i in bi else None)
                   for i, f in fr.items()})
    with_patch('test sequences ignored', ba, 'sort_frames',
               lambda fr, ti, tg, ts, vg, bi: {
                   i: ('test_group' if (i in ti or f['group'] in tg) else
                       'val_group' if f['group'] in vg else
                       'already_in_tile_set' if i in bi else None)
                   for i, f in fr.items()})
    realp = ba.pick_test_groups
    with_patch('test drawn from known groups', ba, 'pick_test_groups',
               lambda fr, us, bg, bs, n, seed: realp(fr, us, set(), set(),
                                                     n, seed))
    with_patch('no per-group cap', ba, 'choose',
               lambda views, per, seed: list(views))
    with_patch('easy tiles first', ba, 'choose',
               lambda views, per, seed: [v for v in views
                                         if not v['hard']][:9])
    realw = ba.write_lists

    def only_new(base, out, views):
        n = realw(base, out, views)
        for name in n:
            with open(os.path.join(out, name + '.txt'), 'w') as fh:
                fh.write(''.join('./images/train/%s.jpg\n' % v['name']
                                 for v in views))
        return n
    with_patch('old list dropped', ba, 'write_lists', only_new)
    return out


def main():
    fails = run()
    for f in fails:
        print('FAIL', f)
    ms = mutants()
    alive = [n for n, caught in ms if not caught]
    for n in alive:
        print('MUTANT SURVIVED', n)
    again = run()
    if fails or alive or again:
        return 1
    print('adv_dogdet_animals: %d checks pass, %d mutants caught'
          % (len(CHECKS), len(ms)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
