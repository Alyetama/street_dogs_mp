#!/usr/bin/env python3
"""Composing a training set out of every annotation on record.

This does not run the real builders -- they read six drives and take minutes,
and a check that needs the corpus mounted is a check nobody runs. What it does
test is everything AROUND them, which is where the composer's own mistakes
live: which stores it reads, what it writes down about them, what it refuses,
and whether the numbers it reports are the numbers on disk.

Three things here have already been wrong once.

THE CLASS DIRECTORIES WERE READ AS FILES. A store laid out one directory per
class also holds a README and a manifest, and sorted() puts 'README.md' before
'dog' because capitals sort first -- so a check on the FIRST entry decided the
store was flat, and 344 crops were reported as 4.

LINES WERE COUNTED IN A DATABASE. leash.db is SQLite; counting newlines in it
produces a number that looks like a verdict count and is not one.

A BUILDER WAS HANDED A FLAG IT DOES NOT TAKE, and the one that cuts the crops
was run without --execute, which makes it print what it WOULD cut and write
nothing -- a build that then succeeds against an empty directory and produces
a dataset with none of the new annotations in it.

Run: python tools/detect/tests/adv_build_dataset.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DETECT = os.path.join(REPO, 'tools', 'detect')
sys.path.insert(0, DETECT)


def store_checks(bad, bd):
    """What a store looks like, including the two shapes it comes in."""
    tmp = tempfile.mkdtemp(prefix='adv_bd_store_')
    try:
        # a per-class store, with the README that broke the first version
        crops = os.path.join(tmp, 'finds')
        for klass, n in (('dog', 3), ('not_dog', 2)):
            os.makedirs(os.path.join(crops, klass))
            for i in range(n):
                open(os.path.join(crops, klass, '%s_%d.jpg' % (klass, i)),
                     'w').close()
        open(os.path.join(crops, 'README.md'), 'w').write('hi')
        ledger = os.path.join(tmp, 'verdicts.jsonl')
        with open(ledger, 'w') as fh:
            fh.write('{"a":1}\n\n{"a":2}\n')
        bd.STORES['_probe'] = {'ledger': ledger, 'crops': crops,
                               'for': ('dogbin',)}
        got = bd.store_state('_probe')
        if not isinstance(got['files'], dict):
            bad.append('a store laid out one directory per class read as a '
                       'flat list -- the README sorts before the classes')
        elif sorted(got['files']) != ['dog', 'not_dog']:
            bad.append('the classes found were %r' % (sorted(got['files']),))
        elif len(got['files']['dog']) != 3:
            bad.append('the crops in a class were miscounted: %r'
                       % (got['files'],))
        if got['lines'] != 2:
            bad.append('blank lines are counted as verdicts: %r'
                       % (got['lines'],))
        # THE DIGEST IS THE POINT. A ledger that changed since a build must
        # not produce the digest that build recorded.
        first = got['sha256']
        if not first:
            bad.append('a store has no digest, so "rebuilt from the same '
                       'annotations" cannot be checked against anything')
        with open(ledger, 'a') as fh:
            fh.write('{"a":3}\n')
        if bd.store_state('_probe')['sha256'] == first:
            bad.append('adding a verdict did not change the digest')

        # a flat store, and a store that is not there at all
        flat = os.path.join(tmp, 'flat')
        os.makedirs(flat)
        open(os.path.join(flat, 'a.jpg'), 'w').close()
        bd.STORES['_probe'] = {'ledger': os.path.join(tmp, 'nope.jsonl'),
                               'crops': flat, 'for': ('dogbin',)}
        got = bd.store_state('_probe')
        if got['files'] != ['a.jpg']:
            bad.append('a flat store read as %r' % (got['files'],))
        if got['sha256'] is not None or got['lines'] is not None:
            bad.append('a ledger that does not exist reported a digest')
        # a database is not a text file
        db = os.path.join(tmp, 'leash.db')
        open(db, 'wb').write(b'SQLite format 3\x00\n\n\n')
        bd.STORES['_probe'] = {'ledger': db, 'crops': None,
                               'for': ('dogbin',)}
        if bd.store_state('_probe')['lines'] is not None:
            bad.append('newlines in a SQLite file are reported as verdicts')
    finally:
        bd.STORES.pop('_probe', None)
        shutil.rmtree(tmp, ignore_errors=True)


def name_checks(bad, bd):
    """Every build is a new directory, and the name says which."""
    seen = {bd.new_name('dogbin') for _ in range(200)}
    if len(seen) != 200:
        bad.append('two builds in the same second collided: %d of 200 names'
                   % (len(seen),))
    one = bd.new_name('leash')
    if not one.startswith('leash_') or len(one.split('_')) != 3:
        bad.append('a dataset name does not carry the family, the day and an '
                   'id: %r' % (one,))
    if not one.split('_')[-1].isalnum():
        bad.append('the id is not something a directory can be called: %r'
                   % (one,))


def measure_checks(bad, bd):
    """The reported size is the size on disk, in the shape the model reads."""
    tmp = tempfile.mkdtemp(prefix='adv_bd_measure_')
    try:
        # a classify set
        for split, per in (('train', {'dog': 4, 'not_dog': 3}),
                           ('val', {'dog': 2, 'not_dog': 1})):
            for klass, n in per.items():
                d = os.path.join(tmp, split, klass)
                os.makedirs(d)
                for i in range(n):
                    open(os.path.join(d, '%d.jpg' % i), 'w').close()
        files, got = bd.inventory(tmp, 'dogbin')
        if got['total'] != 10:
            bad.append('a 10-image classify set measured %r' % (got['total'],))
        if got['splits']['train']['classes'] != {'dog': 4, 'not_dog': 3}:
            bad.append('the train split measured %r'
                       % (got['splits']['train'],))
        if got['classes'] != {'dog': 6, 'not_dog': 4}:
            bad.append('the per-class totals across splits are %r'
                       % (got['classes'],))
        if len(files['train']['dog']) != 4:
            bad.append('the file list does not hold every image: %r'
                       % (files['train']['dog'],))
        # EVERY listed image carries a digest. Two builds are the same
        # dataset when their file lists match, and a list of names without
        # digests cannot tell a re-cut crop from the same one.
        for row in files['train']['dog']:
            if not row.get('sha256') or not row.get('name'):
                bad.append('a listed crop has no digest or no name: %r'
                           % (row,))
                break
        if abs(got['splits']['val']['share'] - 0.3) > 0.001:
            bad.append('the val share reads %r, not 0.3'
                       % (got['splits']['val']['share'],))
        # a detect set, where an EMPTY label file is a background
        det = tempfile.mkdtemp(prefix='adv_bd_det_')
        for split, n, bg in (('train', 5, 2), ('val', 3, 0)):
            os.makedirs(os.path.join(det, 'images', split))
            os.makedirs(os.path.join(det, 'labels', split))
            for i in range(n):
                open(os.path.join(det, 'images', split, '%d.jpg' % i),
                     'w').close()
                with open(os.path.join(det, 'labels', split, '%d.txt' % i),
                          'w') as fh:
                    if i >= bg:
                        fh.write('0 0.5 0.5 0.1 0.1\n')
        dfiles, got = bd.inventory(det, 'dogdet')
        if got['total'] != 8:
            bad.append('an 8-image detect set measured %r' % (got['total'],))
        if got['splits']['train']['classes'].get('background') != 2:
            bad.append('backgrounds are not counted as the empty label files '
                       'they are: %r' % (got['splits']['train'],))
        rows = dfiles['train']['images']
        if len(rows) != 5 or any(r.get('boxes') is None for r in rows):
            bad.append('the detector listing does not say how many boxes '
                       'each frame carries: %r' % (rows[:2],))
        shutil.rmtree(det, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def remove_checks(bad, bd):
    """Deleting a dataset: gigabytes, one button, no undo."""
    tmp = tempfile.mkdtemp(prefix='adv_bd_rm_')
    old_env = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        def make(name, bundle=True):
            d = os.path.join(tmp, name)
            for split in ('train', 'val'):
                os.makedirs(os.path.join(d, 'images', split))
                open(os.path.join(d, 'images', split, 'a.jpg'), 'w').write('x')
            open(os.path.join(d, 'dataset.yaml'), 'w').close()
            if bundle:
                os.makedirs(os.path.join(d, 'bundle'))
                with open(os.path.join(d, 'bundle', 'manifest.json'),
                          'w') as fh:
                    json.dump({'family': 'dogdet', 'kind': 'detect',
                               'built_at': 1, 'counts': {'total': 2}}, fh)
            return d

        make('dogdet_20260820_bbbbbb')
        base = make(bd.FAMILIES['dogdet']['base'])
        busy = make('dogdet_20260820_cccccc')
        outside = os.path.join(tempfile.mkdtemp(prefix='adv_bd_rm_out_'),
                               'elsewhere')
        os.makedirs(outside)
        # a directory in the training root that is NOT a dataset: notes,
        # scratch, somebody's export. The catalogue does not list it, and
        # that is the only thing standing between it and rmtree.
        notes = os.path.join(tmp, 'scratch_notes')
        os.makedirs(notes)
        open(os.path.join(notes, 'keep.txt'), 'w').write('mine')
        # ...and a dataset that is a symlink onto another drive, which this
        # machine has six of: following it deletes the original
        real = make('dogdet_20260820_dddddd')
        moved = os.path.join(os.path.dirname(outside), 'real_dataset')
        shutil.move(real, moved)
        linked = os.path.join(tmp, 'dogdet_20260820_dddddd')
        os.symlink(moved, linked)

        # THE BASE IS NOT DELETABLE. Every build starts from it.
        got = bd.remove(bd.FAMILIES['dogdet']['base'])
        if got['ok'] or not os.path.isdir(base):
            bad.append('A BASE DATASET WAS DELETED -- every future build for '
                       'that model starts from it')
        # nor is one a running job is reading
        got = bd.remove('dogdet_20260820_cccccc',
                        in_use=('dogdet_20260820_cccccc',))
        if got['ok'] or not os.path.isdir(busy):
            bad.append('a dataset was deleted out from under a running job')
        # nor a path, a traversal, or a name nobody built
        for bogus in ('../' + os.path.basename(tmp), '/etc', '', '.',
                      'never_built_this', outside, 'scratch_notes'):
            got = bd.remove(bogus)
            if got['ok']:
                bad.append('deleting accepted %r' % (bogus,))
        if not os.path.isfile(os.path.join(notes, 'keep.txt')):
            bad.append('A DIRECTORY THAT IS NOT A DATASET WAS DELETED out of '
                       'the training root')
        got = bd.remove('dogdet_20260820_dddddd')
        if got['ok'] or not os.path.isdir(moved):
            bad.append('a symlinked dataset was followed and the original on '
                       'the other drive was deleted')
        # ...and a link pointing at something INSIDE the root passed every
        # other check here: the name checked is the link's, and the resolved
        # path is still under the training root. It deleted the base.
        inside = os.path.join(tmp, 'dogdet_20260821_111111')
        os.symlink(base, inside)
        got = bd.remove('dogdet_20260821_111111')
        keeper = os.path.join(base, 'images', 'train', 'a.jpg')
        if got['ok'] or not os.path.isfile(keeper):
            bad.append('A LINK TO THE BASE DATASET WAS FOLLOWED AND THE BASE '
                       'WAS DELETED: %r' % (got,))
        # a finished dataset with a damaged record is not an unfinished build:
        # one is gigabytes that were fine, the other is wreckage
        hurt = make('dogdet_20260821_222222', bundle=False)
        os.makedirs(os.path.join(hurt, 'bundle'))
        with open(os.path.join(hurt, 'bundle', 'manifest.json'), 'w') as fh:
            fh.write('{"family": "dogd')
        row = [r for r in bd.catalogue()
               if r['id'] == 'dogdet_20260821_222222'][0]
        if row.get('unfinished'):
            bad.append('a finished dataset whose manifest is damaged is '
                       'offered as an unfinished build, safe to delete')
        if not row.get('damaged'):
            bad.append('a damaged manifest is not reported as damaged, so '
                       'nothing tells anybody the record is unreadable')
        # A BUILD IN PROGRESS looks exactly like a dead one from outside:
        # both are a generated name with no bundle. Its staging directory is
        # the difference, and it exists only while the build is running.
        live = make('dogdet_20260820_eeeeee', bundle=False)
        os.makedirs(live + '.stage')
        got = bd.remove('dogdet_20260820_eeeeee')
        if got['ok'] or not os.path.isdir(live):
            bad.append('A DATASET WAS DELETED OUT FROM UNDER THE BUILD THAT '
                       'WAS WRITING IT')
        # ...and the real one goes, with what it freed reported
        got = bd.remove('dogdet_20260820_bbbbbb')
        if not got['ok']:
            bad.append('a real dataset could not be deleted: %r' % (got,))
        elif os.path.isdir(os.path.join(tmp, 'dogdet_20260820_bbbbbb')):
            bad.append('a dataset reported as deleted is still on disk')
        elif not got.get('freed'):
            bad.append('the deletion does not say how much it freed')
    except Exception as e:                # noqa: BLE001
        bad.append('the remove checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if old_env is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


def stop_checks(bad, bd):
    """A stopped build cleans up after itself.

    The page's stop button signals the whole process group, and the default
    action for a signal is to die where you stand: no unwinding, no finally,
    no cleanup. What is left is a multi-gigabyte staging copy and a half-built
    dataset directory. This drives the same signal at a process that has
    called the same setup, and checks the cleanup ran.
    """
    tmp = tempfile.mkdtemp(prefix='adv_bd_stop_')
    try:
        probe = os.path.join(tmp, 'probe.py')
        with open(probe, 'w') as fh:
            fh.write(
                'import os, signal, sys, time\n'
                'sys.path.insert(0, %r)\n'
                'import build_dataset as bd\n'
                'bd._dying_cleans_up(is_main=True)\n'
                'stage = %r\n'
                'os.makedirs(stage, exist_ok=True)\n'
                'try:\n'
                '    os.kill(os.getpid(), signal.SIGTERM)\n'
                '    time.sleep(5)\n'
                'finally:\n'
                '    import shutil; shutil.rmtree(stage, ignore_errors=True)\n'
                '    print("CLEANED")\n'
                % (DETECT, os.path.join(tmp, 'stage')))
        got = subprocess.run([sys.executable, probe], capture_output=True,
                             text=True, timeout=60)
        if 'CLEANED' not in (got.stdout or ''):
            bad.append('A STOPPED BUILD DIES WHERE IT STANDS -- its staging '
                       'copy and its half-built dataset stay on disk: %r %r'
                       % ((got.stdout or '')[-200:], (got.stderr or '')[-200:]))
        if os.path.isdir(os.path.join(tmp, 'stage')):
            bad.append('the staging directory survived the stop')
        # ...and importing this into the dashboard must not touch the
        # dashboard's own signal handlers
        import signal as _sig
        before = _sig.getsignal(_sig.SIGTERM)
        bd._dying_cleans_up()
        if _sig.getsignal(_sig.SIGTERM) is not before:
            bad.append('importing the builder rewired the signal handlers of '
                       'whatever is hosting it')
    except subprocess.TimeoutExpired:
        bad.append('the stop probe never returned, so the signal was ignored')
    except Exception as e:                # noqa: BLE001
        bad.append('the stop checks threw %s: %s' % (type(e).__name__, e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def wanted_checks(bad, bd):
    """Which drawn labels reach which model.

    One export, three readings. The leash model is asked leashed or unleashed
    ABOUT A DOG, so a goat somebody boxed as `other animal` is not a harder
    example for it -- it is not an example at all, and cutting one produces a
    crop of a goat filed under `leashed` or `unleashed`. The gate is asked dog
    or not, so the goat is exactly what it needs. The detector is asked where
    the dogs are, so the goat's box is dropped.
    """
    got = {f: bd.ls_wanted(f) for f in ('dogdet', 'dogbin', 'leash')}
    for name in bd.LS_NOT_DOG:
        if name in got['leash']:
            bad.append('THE LEASH MODEL TAKES %r -- it is asked leashed or '
                       'unleashed about a dog, so that crop would be filed as '
                       'one or the other' % (name,))
        if name in got['dogdet']:
            bad.append('the detector keeps %r boxes, so a one-class dog '
                       'detector is taught that a %s is a dog'
                       % (name, name))
        if got['dogbin'].get(name) != 'not_dog':
            bad.append('the gate does not read %r as not_dog: %r'
                       % (name, got['dogbin'].get(name)))
    for name in bd.LS_DOG:
        if got['leash'].get(name) != name.split()[0]:
            bad.append('%r does not become %r for the leash model: %r'
                       % (name, name.split()[0], got['leash'].get(name)))
        if got['dogbin'].get(name) != 'dog' or got['dogdet'].get(name) != 'dog':
            bad.append('%r is not a dog for the gate and the detector'
                       % (name,))
    # ...and the cutter must ask that question rather than keep its own copy
    tasks = [{'image': 'https://x/y/z.jpg', 'label': [
        {'x': 10, 'y': 10, 'width': 10, 'height': 10,
         'rectanglelabels': [name]}]}
        for name in list(bd.LS_DOG) + list(bd.LS_NOT_DOG)]
    kept = []
    real_frame = bd.ls_frame

    def fake_frame(task, index=None, s3=None, bucket=None):
        kept.append([r for b in (task.get(bd.LS_GROUP) or [])
                     for r in b.get('rectanglelabels') or []])
        return None                       # nothing to cut; we only want the ask

    tmp = tempfile.mkdtemp(prefix='adv_bd_want_')
    try:
        bd.ls_frame = fake_frame
        bd.ls_crops(tasks, bd.ls_wanted('leash'), os.path.join(tmp, 'out'))
        flat = [name for one in kept for name in one]
        for name in bd.LS_NOT_DOG:
            if name in flat:
                bad.append('the crop cutter reached for a %r frame while '
                           'cutting for the leash model' % (name,))
        if not any(n in flat for n in bd.LS_DOG):
            bad.append('the crop cutter skipped the dogs as well, so this '
                       'check proves nothing: %r' % (flat,))
    except Exception as e:                # noqa: BLE001
        bad.append('the wanted checks threw %s: %s' % (type(e).__name__, e))
    finally:
        bd.ls_frame = real_frame
        shutil.rmtree(tmp, ignore_errors=True)


def catalogue_checks(bad, bd):
    """Which datasets carry the hand-drawn boxes, and which quietly do not.

    Every build exports from Label Studio now, but the sets built before that
    are still on the selector and nothing about them says what is missing --
    and picking one trains the model on everything EXCEPT the boxes somebody
    drew by hand, which is a difference no number on the page would show.
    """
    tmp = tempfile.mkdtemp(prefix='adv_bd_cat_')
    old_env = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        for name, ls in (('dogdet_withls_x', 5649), ('dogdet_without_y', None)):
            d = os.path.join(tmp, name)
            for split in ('train', 'val'):
                os.makedirs(os.path.join(d, 'images', split))
            open(os.path.join(d, 'dataset.yaml'), 'w').close()
            os.makedirs(os.path.join(d, 'bundle'))
            man = {'family': 'dogdet', 'kind': 'detect', 'built_at': 1,
                   'built_at_iso': 'probe', 'built_by': 'guard',
                   'counts': {'total': 0}}
            if ls is not None:
                man['label_studio'] = {'file': 'bundle/x.json',
                                       'counts': {'tasks': ls}}
            with open(os.path.join(d, 'bundle', 'manifest.json'), 'w') as fh:
                json.dump(man, fh)
        # a build that was killed outright: a generated name, images on disk,
        # and no bundle, because the bundle is the last thing a build writes
        half = os.path.join(tmp, 'dogdet_20260820_aaaaaa')
        for split in ('train', 'val'):
            os.makedirs(os.path.join(half, 'images', split))
        open(os.path.join(half, 'dataset.yaml'), 'w').close()
        rows = {r['id']: r for r in bd.catalogue('dogdet')}
        killed = rows.get('dogdet_20260820_aaaaaa')
        if killed is None:
            bad.append('a half-built dataset vanishes from the catalogue '
                       'entirely, so the gigabytes it is using are invisible')
        elif not killed.get('unfinished'):
            bad.append('A HALF-BUILT DATASET IS OFFERED LIKE ANY OTHER -- '
                       'training on it trains on however much was copied '
                       'before the build was stopped')
        for real in ('dogdet_withls_x', 'dogdet_without_y'):
            if rows.get(real, {}).get('unfinished'):
                bad.append('%s is a finished dataset reported as unfinished'
                           % (real,))
        for name in ('dogdet_withls_x', 'dogdet_without_y'):
            if name not in rows:
                bad.append('the catalogue lost %s' % (name,))
                return
        if rows['dogdet_withls_x'].get('label_studio') != 5649:
            bad.append('a dataset built from the hand-drawn boxes does not '
                       'say how many: %r'
                       % (rows['dogdet_withls_x'].get('label_studio'),))
        if rows['dogdet_without_y'].get('label_studio'):
            bad.append('a dataset built WITHOUT the hand-drawn boxes claims '
                       'to have them: %r'
                       % (rows['dogdet_without_y'].get('label_studio'),))
    except Exception as e:                # noqa: BLE001
        bad.append('the catalogue checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if old_env is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


def refusal_checks(bad, bd):
    """What must never happen quietly."""
    tmp = tempfile.mkdtemp(prefix='adv_bd_refuse_')
    root = os.path.join(tmp, 'root')
    os.makedirs(os.path.join(root, 'dogbin_v5'))
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = root
    # THE BUILDERS ARE STUBBED HERE TOO. Every check below expects a refusal
    # before any of them runs -- so with the refusal removed, an unstubbed
    # check does not fail, it starts reading six drives and hangs. A mutation
    # that hangs proves nothing.
    real_run = bd.Runner.run
    bd.Runner.run = lambda self, name, argv, cwd=None, env=None: (
        _ for _ in ()).throw(AssertionError('a builder ran past a refusal'))
    try:
        for fam in ('nope', '', None, 'dogdet; rm -rf /'):
            try:
                bd.build(fam)
                bad.append('a build of family %r was attempted' % (fam,))
            except SystemExit:
                pass
        # NEVER BUILT OVER. A dataset is the evidence for whatever trained on
        # it, and a name that gets reused is a run whose evidence is gone.
        there = os.path.join(root, 'already_here')
        os.makedirs(there)
        try:
            bd.build('dogbin', out=there)
            bad.append('a build wrote into a directory that already exists')
        except SystemExit as e:
            if 'exists' not in str(e):
                bad.append('building over a directory failed for the wrong '
                           'reason: %s' % (e,))
        # a missing base is a sentence, not a traceback halfway through --
        # for the detector, which still derives from one
        try:
            bd.build('dogdet')
            bad.append('a build ran with no base dataset to derive from')
        except SystemExit as e:
            if 'base' not in str(e).lower():
                bad.append('a missing base said: %s' % (e,))
        # A CROP MODEL WITH NOTHING HELD OUT IS REFUSED. The leash build used
        # to exclude the DOGBIN acceptance set, so all 312 leash acceptance
        # images would have gone back into training without one error.
        real_d = bd.D
        bd.D = lambda *p: os.path.join(tmp, 'no_data', *p)
        try:
            bd.build('leash')
            bad.append('a crop build ran with its reserve files missing')
        except SystemExit as e:
            if 'reserve' not in str(e).lower():
                bad.append('missing reserves said: %s' % (e,))
        finally:
            bd.D = real_d
    except AssertionError as e:
        bad.append(str(e))
    finally:
        bd.Runner.run = real_run
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)

    # ...and no training root at all is a sentence naming the key to set
    keep = os.environ.pop('TRAINING_ROOT', None)
    cfg = os.path.join(REPO, 'tools', 'dashboard', 'dashboard.config.json')
    hidden = cfg + '.adv_hidden'
    moved = False
    try:
        if os.path.exists(cfg):
            os.rename(cfg, hidden)
            moved = True
        try:
            bd.training_root()
            bad.append('an unconfigured training root was guessed at')
        except SystemExit as e:
            if 'TRAINING_ROOT' not in str(e):
                bad.append('the unconfigured message names no key: %s' % (e,))
    finally:
        if moved:
            os.rename(hidden, cfg)
        if keep is not None:
            os.environ['TRAINING_ROOT'] = keep


def composition_checks(bad, bd):
    """WHAT gets run, in what order, with which flags.

    The builders are stubbed: this is about the composer's decisions, and the
    builders have their own guards. Every argv is captured and read back.
    """
    tmp = tempfile.mkdtemp(prefix='adv_bd_compose_')
    root = os.path.join(tmp, 'root')
    for base in ('dogdet_v2', 'dogbin_v5', 'leash_v2'):
        os.makedirs(os.path.join(root, base))
    old_env = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = root
    real_run = bd.Runner.run
    real_head = bd.git_head
    # the reserve files a crop build must be handed, stood in for
    reserves = {}
    for fam in ('dogbin', 'leash'):
        reserves[fam] = []
        for name in bd.FAMILIES[fam]['reserves']:
            got = os.path.join(tmp, name)
            with open(got, 'w') as fh:
                json.dump({'image_ids': ['1'], 'sequences': ['s']}, fh)
            reserves[fam].append(got)
    calls = []
    # A detector build spends twenty-five minutes fetching frames, and work
    # carries on in the repo while it does. This stands in for a commit landing
    # mid-build: the manifest has to name the code that STARTED the build, or
    # it names a commit that had nothing to do with this dataset.
    head_now = ['the-commit-the-build-started-from']

    def fake_run(self, name, argv, cwd=None, env=None):
        head_now[0] = 'a-commit-somebody-made-during-the-build'
        calls.append({'name': name, 'argv': argv, 'env': env or {},
                      'cwd': cwd})
        if name == 'label studio export':
            # stand in for the real script: write the file it would have
            import subprocess as _sp
            _sp.run(['/bin/bash', argv[1]], cwd=cwd, capture_output=True)
            self.steps.append({'name': name, 'argv': argv, 'exit_code': 0,
                               'seconds': 0.0})
            return 0
        if name == 'prepare_detection_yolo_dataset':
            # it names its output after the export file, in the cwd
            stem = os.path.splitext(os.path.basename(
                argv[argv.index('-f') + 1]))[0]
            for split in ('train', 'val'):
                os.makedirs(os.path.join(cwd, stem, 'images', split),
                            exist_ok=True)
                open(os.path.join(cwd, stem, 'images', split, 'a.jpg'),
                     'w').close()
            self.steps.append({'name': name, 'argv': argv, 'exit_code': 0,
                               'seconds': 0.0})
            return 0
        # leave behind whatever the real builder would have, so the composer's
        # own measuring and manifest work has something to read
        out = argv[argv.index('--out') + 1] if '--out' in argv else None
        if out:
            if name == 'build_dogdet_v3' or name == 'build_detector_negatives':
                for split in ('train', 'val'):
                    os.makedirs(os.path.join(out, 'images', split),
                                exist_ok=True)
                    os.makedirs(os.path.join(out, 'labels', split),
                                exist_ok=True)
                    open(os.path.join(out, 'images', split, 'a.jpg'),
                         'w').close()
                    open(os.path.join(out, 'labels', split, 'a.txt'),
                         'w').close()
                with open(os.path.join(out, 'manifest.json'), 'w') as fh:
                    json.dump({'holdout': ['x'], 'seed': 0}, fh)
            elif name == 'rebuild_crop_dataset':
                for split in ('train', 'val'):
                    for klass in ('a', 'b'):
                        os.makedirs(os.path.join(out, split, klass),
                                    exist_ok=True)
                        open(os.path.join(out, split, klass, '1.jpg'),
                             'w').close()
                with open(os.path.join(out, 'rebuild_manifest.json'),
                          'w') as fh:
                    json.dump({'kept': 7}, fh)
        self.steps.append({'name': name, 'argv': argv, 'exit_code': 0,
                           'seconds': 0.0})
        return 0

    # AN EXPORT SCRIPT THAT WORKS, so the chain under test is the whole one.
    # Without it ls_export finds nothing, the preparation step is skipped and
    # the ordering check grades a shorter chain than the real build runs.
    export = os.path.join(root, 'export_annotations.sh')
    with open(export, 'w') as fh:
        fh.write('#!/bin/bash\n'
                 # A LABEL NOBODY HAS TAUGHT THIS PROJECT ABOUT. Somebody
                 # adds a class in Label Studio and every build sees it the
                 # next time it exports.
                 'echo \'[{"image":"https://x/y/z.jpg","label":['
                 '{"x":10,"y":10,"width":10,"height":10,'
                 '"rectanglelabels":["unleashed dog"]},'
                 '{"x":20,"y":20,"width":10,"height":10,'
                 '"rectanglelabels":["horse"]}]}]\' > probe.json\n'
                 'echo probe.json\n')
    os.chmod(export, 0o755)
    try:
        bd.Runner.run = fake_run
        bd.git_head = lambda: {'commit': head_now[0], 'dirty': False}
        man = bd.build('dogdet', by='admin')
        got = (man.get('git') or {}).get('commit')
        if got != 'the-commit-the-build-started-from':
            bad.append('the manifest names %r as the code that built this '
                       'dataset -- read at the end, so a commit made while '
                       'the build ran renames what produced it' % (got,))
        names = [c['name'] for c in calls]
        # THE EXPORT IS FETCHED FIRST, AND PREPARED BEFORE ANYTHING ELSE
        if 'label studio export' not in names:
            bad.append('the build does not export the hand-drawn boxes: %r'
                       % (names,))
        # WHAT THE DETECTOR IS TOLD TO DROP. The preparer only takes a list
        # of classes to exclude, so a fixed pair meant a label added later
        # survived --single-class and became a dog: the detector taught that
        # a horse is one, and no count on the page would look any different.
        prep = [c for c in calls
                if c['name'] == 'prepare_detection_yolo_dataset']
        if prep:
            argv = prep[0]['argv']
            drop = (argv[argv.index('-e') + 1].split(',')
                    if '-e' in argv else [])
            if 'horse' not in drop:
                bad.append('a label this model never asked for (%r) is not '
                           'excluded, so --single-class turns it into a dog: '
                           'dropping %r' % ('horse', drop))
            for name in bd.LS_DOG:
                if name in drop:
                    bad.append('the detector drops %r, which is the only '
                               'thing it is being trained to find' % (name,))
        if 'prepare_detection_yolo_dataset' not in names:
            bad.append('the exported boxes are never prepared into a '
                       'detector set, so the detector is built from whatever '
                       'its base was cut from months ago: %r' % (names,))
        elif names.index('prepare_detection_yolo_dataset') > \
                names.index('build_dogdet_v3'):
            bad.append('the export is prepared AFTER the set is built from '
                       'it: %r' % (names,))
        else:
            prep = calls[names.index('prepare_detection_yolo_dataset')]
            argv = prep['argv']
            if '--single-class' not in argv:
                bad.append('the detector set is not built single-class -- it '
                           'finds dogs and nothing else')
            if '--background' not in argv:
                bad.append('the tasks marked background are dropped')
            # the exclusion is DERIVED: everything the export carried that
            # this model did not ask for, whatever it is called
            drop = set((argv[argv.index('-e') + 1].split(',')
                        if '-e' in argv else []))
            if 'horse' not in drop:
                bad.append('a label the detector never asked for survives '
                           'into its single class: dropping %r'
                           % (sorted(drop),))
            for name in bd.LS_DOG:
                if name in drop:
                    bad.append('the detector drops %r, the only thing it is '
                               'being trained to find' % (name,))
            if '--tracker-file' not in argv:
                bad.append('the split tracker is not passed, so train and '
                           'val move between rebuilds')
            if prep.get('cwd') != os.path.dirname(
                    calls[0].get('cwd') or '') and not str(
                    prep.get('cwd') or '').endswith('.stage'):
                bad.append('the preparation does not run in the staging '
                           'directory -- it names its output after the cwd '
                           'and writes dataset.yaml into it, so run anywhere '
                           'else it overwrites the one already there')
        names = [n for n in names
                 if n not in ('label studio export',
                              'prepare_detection_yolo_dataset')]
        if names != ['build_dogdet_v3', 'build_detector_negatives']:
            bad.append('the detector build ran %r -- the backgrounds pass '
                       'is what puts the false positives in, and it runs on '
                       'the OUTPUT of the first step' % (names,))
        else:
            # BY NAME, not by position. The export and the preparation run
            # first now, so calls[0] is no longer the first builder -- and
            # indexing by position quietly asked the export script for a
            # --out it does not have.
            def argv_of(want):
                for c in calls:
                    if c['name'] == want:
                        return c['argv']
                return []
            a1, a2 = argv_of('build_dogdet_v3'), \
                argv_of('build_detector_negatives')
            first_out = a1[a1.index('--out') + 1]
            second_src = a2[a2.index('--src') + 1]
            # ...and the set it builds from is the one prepared from the
            # export, not the base it would have used without one
            if '--src' not in a1 or '.stage' not in a1[a1.index('--src') + 1]:
                bad.append('build_dogdet_v3 was not pointed at the prepared '
                           'export: %r' % (a1,))
            if first_out != second_src:
                bad.append('the backgrounds pass does not read what the first '
                           'step wrote: %r vs %r' % (first_out, second_src))
            if '--execute' not in a2:
                bad.append('build_detector_negatives ran without --execute, '
                           'so it printed what it would add and added '
                           'nothing')
        if not man['id'].startswith('dogdet_'):
            bad.append('the manifest is not named for the family: %r'
                       % (man['id'],))
        for key in ('stores', 'steps', 'counts', 'git', 'base', 'built_by'):
            if key not in man:
                bad.append('the manifest records no %r' % (key,))
        if man['built_by'] != 'admin':
            bad.append('the manifest does not say who asked for it')
        if not man['stores']:
            bad.append('the manifest digests no annotation store, so what it '
                       'was built from cannot be checked later')
        for name, st in man['stores'].items():
            if st['sha256'] is None and st['lines'] is None:
                continue
            if st['sha256'] is None:
                bad.append('%s is recorded without a digest' % (name,))
        # THE BUILDERS' OWN RECORDS ARE KEPT, under whichever names they
        # use. The detector's first step writes its into the staging
        # directory that is about to be deleted, and its second uses a name
        # of its own -- so a list naming only the crop builder's file kept
        # nothing at all for the detector, silently.
        kept = man.get('builder_manifests', {})
        if not kept:
            bad.append('no builder record was kept -- they hold the holdout '
                       'ids, the sequences and which frames were moved')
        elif 'split_manifest.json' not in kept:
            bad.append('the split record was lost with the staging '
                       'directory: kept %r' % (sorted(kept),))
        # ── THE BUNDLE ──
        bundle = os.path.join(man['out'], 'bundle')
        for who in ('manifest.json', 'files.json', 'inputs.json',
                    'build_log.txt'):
            if not os.path.isfile(os.path.join(bundle, who)):
                bad.append('bundle/%s is not in the dataset' % (who,))
        with open(os.path.join(bundle, 'inputs.json')) as fh:
            got = json.load(fh)
        if not got.get('stores'):
            bad.append('bundle/inputs.json lists no store')
        with open(os.path.join(bundle, 'files.json')) as fh:
            listed = json.load(fh)['files']
        # EVERY image, by split, named. A count is not a manifest.
        named = sum(len(v) if isinstance(v, list)
                    else sum(len(x) for x in v.values())
                    for split in listed.values()
                    for v in [split.get('images', split)]
                    if True)
        flat = 0
        for split, per in listed.items():
            if 'images' in per:
                flat += len(per['images'])
            else:
                flat += sum(len(x) for x in per.values())
        if flat != man['counts']['total']:
            bad.append('the file list holds %d images and the counts say %d '
                       '-- one of them is wrong and neither says which'
                       % (flat, man['counts']['total']))
        for split, per in listed.items():
            for klass, rows in per.items():
                for row in rows:
                    if not row.get('sha256'):
                        bad.append('%s/%s/%s is listed without a digest, so '
                                   'two builds cannot be compared'
                                   % (split, klass, row.get('name')))
                        break
        # ...and the listing cannot drift from the manifest unnoticed
        if man.get('files_json', {}).get('sha256') != bd.sha256(
                os.path.join(bundle, 'files.json')):
            bad.append('the manifest does not carry the digest of the file '
                       'list, so the list can be edited without anything '
                       'noticing')
        for key in ('built_at_iso', 'timezone', 'command', 'versions'):
            if not man.get(key):
                bad.append('the manifest records no %r' % (key,))
        if man['command'].get('argv') is None:
            bad.append('the manifest does not record the command that ran')
        c = man['counts']
        if 'classes' not in c or 'splits' not in c or 'total' not in c:
            bad.append('the counts are not per class, per split and overall: '
                       '%r' % (sorted(c),))
        else:
            summed = sum(p['total'] for p in c['splits'].values())
            if summed != c['total']:
                bad.append('the splits add to %d and the total says %d'
                           % (summed, c['total']))
        # NOTHING IS LEFT BEHIND. The staging directory holds a whole second
        # copy of a detector set -- 1.7GB -- and leaving it doubles the disk
        # every build costs.
        if os.path.exists(man['out'] + '.stage'):
            bad.append('the staging directory was left behind')

        calls[:] = []
        real_d = bd.D
        bd.D = lambda *p: os.path.join(tmp, *p)
        # the store says which detector generation it is: a build digests the
        # audit ledgers of its own store's generation (build_dataset.stores_for)
        os.makedirs(os.path.join(tmp, 'gen1'), exist_ok=True)
        with open(os.path.join(tmp, 'gen1', 'status.json'), 'w') as fh:
            json.dump({'gen': 1}, fh)
        man = bd.build('dogbin', detect_root=os.path.join(tmp, 'gen1'))

        def argv_named(want):
            for c in calls:
                if c['name'] == want:
                    return c['argv']
            return []
        order = [c['name'] for c in calls]
        # THE CROPS ARE RE-CUT FROM THE LEDGERS, then split from a manifest:
        # no base copied by filename, no harvest staged by name.
        if 'harvest false_positive' in order or 'harvest true_positive' in \
                order:
            bad.append('the crop build still runs the old harvest staging: '
                       '%r' % (order,))
        cs = argv_named('crop_sources')
        argv = argv_named('rebuild_crop_dataset')
        if not cs:
            bad.append('a crop build never collected the human-labelled '
                       'crops: %r' % (order,))
        elif cs[cs.index('--family') + 1] != 'dogbin' or \
                '--detect-root' not in cs:
            bad.append('the collector was not told the family and the store '
                       'its ledgers belong to: %r' % (cs,))
        if not argv:
            bad.append('a crop build never ran the crop builder: %r'
                       % (order,))
        elif '--execute' not in argv:
            bad.append('rebuild_crop_dataset ran without --execute')
        else:
            if argv[argv.index('--pos-class') + 1] != 'dog' or \
                    argv[argv.index('--neg-class') + 1] != 'not_dog':
                bad.append('the dog-bin build names the wrong classes: %r'
                           % (argv,))
            if '--src' in argv:
                bad.append('the dog-bin build still copies a base dataset by '
                           'filename: %r' % (argv,))
            if '--manifest' not in argv or not argv[
                    argv.index('--manifest') + 1].endswith('crops.jsonl'):
                bad.append('the dog-bin split is not driven by the collected '
                           'manifest: %r' % (argv,))
            got = sorted(os.path.basename(argv[i + 1])
                         for i, x in enumerate(argv) if x == '--reserve')
            if got != sorted(bd.FAMILIES['dogbin']['reserves']):
                bad.append('the dog-bin build holds out %r' % (got,))
            if argv[argv.index('--max-per-sequence') + 1] != '3':
                bad.append('the dog-bin cap is not 3')
            if order.index('crop_sources') > order.index(
                    'rebuild_crop_dataset'):
                bad.append('the split ran before the crops were collected')
        if 'verify_dataset' not in order or order.index('verify_dataset') < \
                order.index('rebuild_crop_dataset'):
            bad.append('nothing re-verifies the written dataset from the '
                       'outside: %r' % (order,))
        # THE DUPLICATES dHASH CANNOT SEE. The composer must cluster first and
        # hand the file over, at the calibrated threshold rather than the
        # tool's default, in the interpreter that has torch.
        dd = argv_named('dedup_crops')
        if not dd:
            bad.append('a crop build never clusters near-duplicates, so a '
                       'dog seen twice from different distances can sit in '
                       'train AND val')
        else:
            if 'cluster' not in dd:
                bad.append('dedup_crops ran without its cluster verb: %r'
                           % (dd,))
            if '--threshold' not in dd or \
                    dd[dd.index('--threshold') + 1] != '0.93':
                bad.append('the cluster threshold is not the calibrated '
                           '0.93 the promoted datasets were built at')
            if dd[0] == sys.executable:
                bad.append('dedup_crops runs on the composer\'s own '
                           'interpreter, which has no torch -- it must use '
                           'crop_python')
            if not any(x.endswith(os.path.join('.stage', 'crops'))
                       for x in dd):
                bad.append('dedup_crops does not cluster the collected '
                           'crops: %r' % (dd,))
            if order.index('dedup_crops') > \
                    order.index('rebuild_crop_dataset'):
                bad.append('the clusters are computed AFTER the split used '
                           'them')
            if '--dup-clusters' not in argv:
                bad.append('the clusters are computed and then never handed '
                           'to the rebuilder')
        # ...and the escape hatch is recorded as a fact about the dataset
        calls[:] = []
        man2 = bd.build('dogbin', no_embed_dedup=True,
                        detect_root=os.path.join(tmp, 'gen1'))
        if argv_named('dedup_crops'):
            bad.append('--no-embed-dedup still ran the embedding pass')
        if man2.get('embed_dedup') != 'skipped':
            bad.append('a build without the embedding pass does not say so '
                       'in its manifest: %r' % (man2.get('embed_dedup'),))
        if man.get('embed_dedup') != 'clustered':
            bad.append('a build WITH the embedding pass does not record it: '
                       '%r' % (man.get('embed_dedup'),))
        if man.get('detect_root') != os.path.join(tmp, 'gen1'):
            bad.append('the manifest does not name the store the ledgers\' '
                       'boxes were matched against')
        for name in ('conflicts.json', 'size_report.json',
                     'base_reproduction.json'):
            if not os.path.isfile(os.path.join(man['out'], 'bundle', name)):
                bad.append('the crop bundle has no %s' % (name,))
        calls[:] = []
        man = bd.build('leash', detect_root=os.path.join(tmp, 'gen1'))
        argv = argv_named('rebuild_crop_dataset')
        # THE OPT-IN REBALANCE (per creator, per size band): off unless
        # asked, passed through when asked, and on the record either way
        if '--max-per-creator' in argv or '--balance-size-bands' in argv:
            bad.append('a plain leash build asked for a rebalance: %r'
                       % (argv,))
        if (man.get('rebalance') or {}).get('variant') != 'plain':
            bad.append('a plain leash build does not record its variant: %r'
                       % (man.get('rebalance'),))
        calls[:] = []
        man_rb = bd.build('leash', detect_root=os.path.join(tmp, 'gen1'),
                          max_per_creator=40, balance_size_bands=True)
        rb = argv_named('rebuild_crop_dataset')
        if '--max-per-creator' not in rb or \
                rb[rb.index('--max-per-creator') + 1] != '40' or \
                '--balance-size-bands' not in rb:
            bad.append('--max-per-creator 40 --balance-size-bands is not '
                       'handed to the rebuilder: %r' % (rb,))
        if (man_rb.get('rebalance') or {}) != {
                'variant': 'rebalanced', 'max_per_creator': 40,
                'balance_size_bands': True}:
            bad.append('a rebalanced build does not record what it asked '
                       'for: %r' % (man_rb.get('rebalance'),))
        if man_rb.get('id') == man.get('id'):
            bad.append('a plain and a rebalanced build share a name')
        try:
            bd.build('dogdet', max_per_creator=40)
            bad.append('a detector build accepted --max-per-creator')
        except SystemExit as e:
            if 'crop models' not in str(e):
                bad.append('the detector refusal says: %s' % (e,))
        bd.D = real_d
        if not argv:
            bad.append('the leash build never ran the crop builder')
            argv = ['--pos-class', '?', '--neg-class', '?',
                    '--max-per-sequence', '?']
        if argv[argv.index('--pos-class') + 1] != 'leashed' or \
                argv[argv.index('--neg-class') + 1] != 'unleashed':
            bad.append('the leash build names the wrong classes: %r' % (argv,))
        got = sorted(os.path.basename(argv[i + 1])
                     for i, x in enumerate(argv) if x == '--reserve')
        if got != ['leash_acceptance_set.json', 'leash_test_v1.json']:
            bad.append('the leash build holds out %r -- not the leash '
                       'acceptance and test sets' % (got,))
        if argv[argv.index('--max-per-sequence') + 1] != '5':
            bad.append('the leash cap is not leash_v2\'s 5')
    except Exception as e:                # noqa: BLE001 - report, not die
        bad.append('composition threw %s: %s' % (type(e).__name__, e))
    finally:
        bd.Runner.run = real_run
        bd.git_head = real_head
        if old_env is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


def harvest_checks(bad, bd):
    """The old staging is gone, and nothing reaches the cutter by filename.

    The crop builds used to run harvest_flagged.py once per review ledger and
    stage its output by NAME next to the audit exports and the leash calls --
    which is how one box arrived twice under two names, and how a crop with
    a name the splitter could not parse lost its sequence. crop_sources.py
    re-derives every crop from its ledger now; the harvester is kept for
    cutting by hand, and must cut the way production cuts.
    """
    if hasattr(bd, 'stage_extras'):
        bad.append('build_dataset still has stage_extras: crops staged by '
                   'filename are back')
    src = open(os.path.join(DETECT, 'harvest_flagged.py')).read()
    if 'gate_store.cut_crops' not in src:
        bad.append('harvest_flagged does not cut with gate_store.cut_crops')
    if 'cv2' in src:
        bad.append('harvest_flagged still decodes with cv2, not PIL as '
                   'production does')


def labelstudio_checks(bad, bd):
    """The hand-drawn boxes: read, cut, and kept.

    Two bugs here produced no error and no output -- which is the worst shape
    a bug can have in a build that takes four minutes.

    THE COORDINATES ARE PERCENTAGES OF THE IMAGE IN HAND. original_width is a
    note about the frame at annotation time; a frame found inside a built
    detector set has been resized to 1280, so scaling 4000-pixel coordinates
    onto it puts every box off the right edge. Clamped, that is a zero-width
    crop -- it cut nothing from every task whose frame was already here, and
    said so only by producing no files.

    AND THE FRAME HAS TO BE THE ORIGINAL. Cutting from the resized copy gives
    17x16 crops of a dog that was 79 pixels across, which is a classifier
    taught from thumbnails.
    """
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix='adv_bd_ls_')
    try:
        # a frame, and a task whose box covers a known quarter of it
        os.makedirs(os.path.join(tmp, 'frames'))
        big = os.path.join(tmp, 'frames', 'probe.jpg')
        Image.new('RGB', (4000, 3000), (20, 30, 40)).save(big)
        task = {'image': 'https://example.invalid/bucket/probe.jpg',
                'label': [{'x': 25.0, 'y': 25.0, 'width': 50.0,
                           'height': 50.0, 'original_width': 4000,
                           'original_height': 3000,
                           'rectanglelabels': ['unleashed dog']}]}
        if bd.box_width_of(task) != 4000:
            bad.append('the recorded frame width is not read off a box')
        if bd.box_width_of({'label': []}) is not None:
            bad.append('a task with no box reports a frame width')
        # cut against the ORIGINAL: half of 4000 is 2000
        real_index = bd.ls_index
        real_s3 = bd._s3
        bd.ls_index = lambda: {'probe.jpg': big}
        bd._s3 = lambda: (None, None)
        try:
            out = os.path.join(tmp, 'out')
            got, missing = bd.ls_crops([task], {'unleashed dog': 'unleashed'},
                                       out)
            if got.get('unleashed') != 1:
                bad.append('a plain box was not cut: %r (%d without a frame)'
                           % (got, missing))
            else:
                cut = os.listdir(os.path.join(out, 'unleashed'))
                im = Image.open(os.path.join(out, 'unleashed', cut[0]))
                if abs(im.width - 2000) > 4 or abs(im.height - 1500) > 4:
                    bad.append('a box covering half the frame cut to %dx%d, '
                               'not 2000x1500' % (im.width, im.height))
            # NOW THE RESIZED COPY. Same task, a frame at 1280: the box still
            # covers half of it, so the crop is half of 1280 -- not a clamp to
            # nothing, which is what reading original_width produced.
            small = os.path.join(tmp, 'frames', 'small.jpg')
            Image.new('RGB', (1280, 960), (20, 30, 40)).save(small)
            task2 = json.loads(json.dumps(task))
            task2['image'] = 'https://example.invalid/bucket/small.jpg'
            bd.ls_index = lambda: {'small.jpg': small}
            out2 = os.path.join(tmp, 'out2')
            got, _ = bd.ls_crops([task2], {'unleashed dog': 'unleashed'}, out2)
            if got.get('unleashed') != 1:
                bad.append('a box on a resized frame cut nothing -- the '
                           'coordinates were scaled against a size the image '
                           'does not have')
            else:
                cut = os.listdir(os.path.join(out2, 'unleashed'))
                im = Image.open(os.path.join(out2, 'unleashed', cut[0]))
                if abs(im.width - 640) > 4:
                    bad.append('a half-frame box on a 1280 frame cut to %dpx, '
                               'not 640' % (im.width,))
            # a box too small to be a crop is skipped, not saved as a sliver.
            # The index has to hold THIS task's frame, or the check passes
            # because nothing was cut for an unrelated reason.
            bd.ls_index = lambda: {'probe.jpg': big, 'small.jpg': small}
            tiny = json.loads(json.dumps(task))
            tiny['label'][0].update(width=0.05, height=0.05)
            out3 = os.path.join(tmp, 'out3')
            got, _ = bd.ls_crops([tiny], {'unleashed dog': 'unleashed'}, out3)
            if got.get('unleashed'):
                bad.append('a box a few pixels across was cut anyway')
        finally:
            bd.ls_index = real_index
            bd._s3 = real_s3
        # ── the export is read for what it holds ──
        export = os.path.join(tmp, 'export.json')
        with open(export, 'w') as fh:
            json.dump([task, {'image': 'x/y.jpg', 'background': True},
                       {'image': 'x/z.jpg',
                        'label': [{'x': 1, 'y': 1, 'width': 9, 'height': 9,
                                   'rectanglelabels': ['other animal']}]}], fh)
        tasks, counts = bd.ls_read(export)
        if counts['tasks'] != 3 or counts['boxes'] != 2:
            bad.append('the export was counted as %r' % (counts,))
        if counts['background'] != 1:
            bad.append('tasks marked background are not counted')
        if counts['classes'].get('other animal') != 1:
            bad.append('the classes in the export are not counted: %r'
                       % (counts['classes'],))
        for junk in (b'not json', b'{"not": "a list"}'):
            bad_path = os.path.join(tmp, 'junk.json')
            open(bad_path, 'wb').write(junk)
            try:
                bd.ls_read(bad_path)
                bad.append('an export of %r was read as one' % (junk[:20],))
            except SystemExit:
                pass
        # ── the vocabulary is the one the project uses ──
        if 'other animal' not in bd.LS_NOT_DOG:
            bad.append('other animal is not a dog-bin negative -- 1,707 boxes '
                       'a person drew round something that is not a dog')
        if set(bd.LS_DOG) != {'leashed dog', 'unleashed dog'}:
            bad.append('the dog classes are %r' % (bd.LS_DOG,))
    except Exception as e:                # noqa: BLE001
        bad.append('the label studio checks threw %s: %s'
                   % (type(e).__name__, e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def progress_checks(bad, bd):
    """A progress bar is one line repeated, and it must not become the log.

    tqdm redraws with a carriage return, but a subprocess pipe is not a
    terminal, so every redraw arrives as its own line. Fetching three thousand
    frames wrote three thousand near-identical lines into the log and buried
    everything the build actually said -- and the page, which shows the tail,
    showed nothing but the bar.
    """
    for line, want in (
            ('Fetching Images:  10%|#  | 322/3078 [01:48<41:02, 1.12it/s]',
             ('322', '3078')),
            ('Creating Labels: 100%|##| 5649/5649 [00:03<00:00, 1600it/s]',
             ('5649', '5649')),
            ('wrote 2630 train / 480 val', None),
            ('PROGRESS 1 4 something', None),
            ('resolved 2,644/2,644 jpgs directly from the store', None)):
        got = bd._PROGRESS_RE.search(line)
        if want is None:
            if got:
                bad.append('a plain line was swallowed as a progress bar: %r'
                           % (line,))
        elif not got:
            bad.append('a tqdm line was not recognised: %r' % (line,))
        elif got.groups() != want:
            bad.append('a tqdm line read as %r, want %r'
                       % (got.groups(), want))

    # ...and the collapsing happens, with the count republished as this
    # step's own progress so a twenty-five minute step does not sit at "1 of 4"
    tmp = tempfile.mkdtemp(prefix='adv_bd_prog_')
    try:
        log = os.path.join(tmp, 'log.txt')
        run = bd.Runner(log, 4)
        run.progress(1, 'fetching frames')
        script = ('import sys\n'
                  'for i in range(200):\n'
                  '    sys.stdout.write("Fetching Images: %d%%|#| %d/200 '
                  '[00:01<00:02, 2.0it/s]\\n" % (i//2, i))\n'
                  'sys.stdout.write("done for real\\n")\n')
        path = os.path.join(tmp, 'noisy.py')
        open(path, 'w').write(script)
        run.run('noisy', [sys.executable, path])
        run.close()
        text = open(log).read()
        bars = [ln for ln in text.splitlines() if 'Fetching Images' in ln]
        if len(bars) > 20:
            bad.append('%d progress lines reached the log out of 200 -- the '
                       'bar is the log again' % (len(bars),))
        if 'done for real' not in text:
            bad.append('a real line was dropped along with the bar')
        subs = [ln for ln in text.splitlines()
                if ln.startswith('PROGRESS 1 4 fetching frames ')]
        if len(subs) > 20:
            bad.append('%d republished progress lines out of 200 -- the bar '
                       'moved into the log under a new name' % (len(subs),))
        if not subs:
            bad.append('the count inside the bar is not republished, so a '
                       'long step reports nothing while it runs')
        elif '/200' not in subs[-1]:
            bad.append('the republished progress carries no count: %r'
                       % (subs[-1],))
    except Exception as e:                # noqa: BLE001
        bad.append('the progress checks threw %s: %s' % (type(e).__name__, e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cli_checks(bad):
    """The two read-only modes work against the real stores on this machine."""
    for args in (['--list'], ['--family', 'dogbin', '--dry-run']):
        got = subprocess.run([sys.executable,
                              os.path.join(DETECT, 'build_dataset.py')] + args,
                             capture_output=True, text=True, timeout=120)
        if got.returncode != 0:
            bad.append('build_dataset.py %s exited %d: %s'
                       % (' '.join(args), got.returncode,
                          got.stderr.strip()[-300:]))
        elif not got.stdout.strip():
            bad.append('build_dataset.py %s printed nothing'
                       % (' '.join(args),))
    # the dry-run says which variant it would build, and with what
    for extra, want in (([], 'rebalance: plain'),
                        (['--max-per-creator', '40', '--balance-size-bands'],
                         'rebalance: rebalanced (--max-per-creator 40 '
                         '--balance-size-bands)')):
        got = subprocess.run([sys.executable,
                              os.path.join(DETECT, 'build_dataset.py'),
                              '--family', 'leash', '--dry-run'] + extra,
                             capture_output=True, text=True, timeout=120)
        if want not in (got.stdout or ''):
            bad.append('--dry-run %s does not print %r: %r'
                       % (' '.join(extra), want, (got.stdout or '')[:300]))
    # --dry-run must not create anything
    got = subprocess.run([sys.executable,
                          os.path.join(DETECT, 'build_dataset.py'),
                          '--family', 'leash', '--dry-run'],
                         capture_output=True, text=True, timeout=120)
    for line in (got.stdout or '').splitlines():
        if line.startswith('would build '):
            made = line.split()[2]
            if os.path.exists(os.path.join(line.split()[-1], made)):
                bad.append('--dry-run created the dataset it described')


# ── the ViT leash framing (pad050) and the size reference ──────────────────
# The promoted leash model is a DINOv3 ViT trained on crops cut WIDER than
# production's: the box grown by half its long side, JPEG q95, from the
# full-resolution frame. A leash build now cuts them itself (pad050/), and an
# existing leash dataset can be given them (--add-framing). Synthetic frames
# here (random noise, so a crop one pixel off is a different crop); the real
# frames only in the last, optional check. Each check returns its failures;
# the MUTANTS put the wrong behaviour back and require a check to FAIL -- a
# check that passes either way proves nothing (adv_bundle_record's style).

def _mutated(fn, old, new):
    """fn re-compiled from its own source with `old` -> `new`, in a copy of
    its module's namespace (the real function is left alone)."""
    import inspect
    src = inspect.getsource(fn)
    if src.count(old) != 1:
        raise AssertionError('mutant anchor %r not found once in %s'
                             % (old, fn.__name__))
    ns = dict(fn.__globals__)
    exec(compile(src.replace(old, new), fn.__code__.co_filename, 'exec'), ns)
    return ns[fn.__name__]


def _mutant(bd, fn, old, new, check):
    def run():
        name = fn.__name__
        saved = getattr(bd, name)
        setattr(bd, name, _mutated(fn, old, new))
        try:
            return check(bd)
        finally:
            setattr(bd, name, saved)
    return run


def _quiet(fn, *a, **k):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# (uid, split, label, frame, box, image_id, sequence): one of them is a test
# row (never cut), two sit on a frame edge (clamped)
FX_ROWS = (
    ('la_100_d0.jpg', 'train', 'leashed', 0, (50.7, 40.2, 120.9, 100.5),
     '100', 'sA'),
    ('ls_101_b0.jpg', 'train', 'unleashed', 0, (5.0, 5.0, 60.3, 50.9),
     '101', 'sB'),
    ('la_102_d1.jpg', 'val', 'leashed', 1, (200.2, 100.0, 300.6, 220.4),
     '102', 'sC'),
    ('lc_103_d0.jpg', 'val', 'unleashed', 1, (10.0, 200.0, 80.0, 290.0),
     '103', 'sD'),
    ('la_104_d0.jpg', 'test', 'leashed', 2, (100.0, 100.0, 150.0, 160.0),
     '104', 'sE'),
)


def _fx_decode(path):
    from PIL import Image
    im = Image.open(path)
    im.load()
    return im.convert('RGB')


def _fixture(root, rows=FX_ROWS, wrong_framing=False, shift=False):
    """A finished leash dataset of synthetic frames: crops.jsonl, the
    production crops (gate_store.cut_crops, q95) at <split>/<label>/<uid>,
    reserves.json and a bundle. `wrong_framing` writes the production crops
    in another framing; `shift` cuts the first row's one pixel to the
    right."""
    import numpy as np
    from PIL import Image
    import gate_store
    ds = os.path.join(root, 'leash_20990101_abcdef')
    fr = os.path.join(root, 'frames')
    os.makedirs(os.path.join(ds, 'bundle'))
    os.makedirs(fr, exist_ok=True)
    rng = np.random.RandomState(0)
    frames = []
    for i in range(3):
        p = os.path.join(fr, 'f%d.jpg' % i)
        Image.fromarray(rng.randint(0, 255, (300, 400, 3), np.uint8)).save(
            p, 'JPEG', quality=95)
        frames.append(p)
    with open(os.path.join(ds, 'crops.jsonl'), 'w') as fh:
        for uid, split, label, f, box, iid, seq in rows:
            fh.write(json.dumps({
                'uid': uid, 'split': split, 'label': label, 'box': list(box),
                'image_id': iid, 'sequence': seq, 'group': seq,
                'family': 'leash', 'framing': 'cut_crops',
                'source': 'leash_audit',
                'frame': {'path': frames[f], 'w': 400, 'h': 300}}) + '\n')
            if split not in ('train', 'val'):
                continue
            im = _fx_decode(frames[f])
            b = list(box)
            if shift and uid == FX_ROWS[0][0]:
                # one crop, away from every edge: the same size, one pixel
                # to the right -- only the pixel comparison can see it
                b = [b[0] + 1, b[1], b[2] + 1, b[3]]
            if wrong_framing:
                x1, y1, x2, y2 = (int(v) for v in b)
                p = int(0.5 * max(x2 - x1, y2 - y1))
                crop = im.crop((max(0, x1 - p), max(0, y1 - p),
                                min(400, x2 + p), min(300, y2 + p)))
            else:
                crop = gate_store.cut_crops(im, [(0,) + tuple(b)])[0][1]
            d = os.path.join(ds, split, label)
            os.makedirs(d, exist_ok=True)
            crop.save(os.path.join(d, uid), 'JPEG', quality=95)
    with open(os.path.join(ds, 'reserves.json'), 'w') as fh:
        json.dump([{'image_ids': ['999'], 'sequences': ['sR']}], fh)
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'leash'}, fh)
    return ds, frames


def _want_pad050(frame, box):
    """The promoted model's crop of one box, computed here from the recipe
    (NOT through leash_vit.rect_pad): int() of the box, grown by
    int(0.5 x long side), clamped, JPEG q95 -> its bytes."""
    import io
    im = _fx_decode(frame)
    x1, y1, x2, y2 = (int(v) for v in box)
    p = int(0.5 * max(x2 - x1, y2 - y1))
    cr = im.crop((max(0, x1 - p), max(0, y1 - p), min(im.width, x2 + p),
                  min(im.height, y2 + p)))
    buf = io.BytesIO()
    cr.save(buf, 'JPEG', quality=95)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def check_pad050_cut(bd):
    """Every train/val row, cut in pad050 at q95, at the production crop's
    own relative path; no test row; the manifest says so."""
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_pad050_')
    try:
        ds, frames = _fixture(tmp)
        doc = _quiet(bd.add_framing, ds, 'pad050', workers=2)
        for uid, split, label, f, box, _i, _s in FX_ROWS:
            got = os.path.join(ds, 'pad050', split, label, uid)
            if split == 'test':
                if os.path.exists(got) or os.path.isdir(
                        os.path.join(ds, 'pad050', 'test')):
                    bad.append('a test row was cut into pad050/: %s' % (uid,))
                continue
            if not os.path.isfile(got):
                bad.append('no pad050 crop for %s/%s/%s' % (split, label, uid))
            elif bd.sha256(got) != _want_pad050(frames[f], box):
                bad.append('%s is not the box + int(0.5 x long side) at q95 '
                           'of its frame' % (uid,))
        if (doc.get('frac'), doc.get('jpeg_q')) != (0.5, 95):
            bad.append('the manifest records frac %r, q %r'
                       % (doc.get('frac'), doc.get('jpeg_q')))
        if doc.get('counts') != {'total': 4, 'splits': {
                'train': {'leashed': 1, 'unleashed': 1},
                'val': {'leashed': 1, 'unleashed': 1}}}:
            bad.append('the manifest counts %r' % (doc.get('counts'),))
        if (doc.get('rows') or {}).get('left_alone') != {'split:test': 1}:
            bad.append('the test row is not recorded as left alone: %r'
                       % ((doc.get('rows') or {}).get('left_alone'),))
        if doc.get('clamped') != 2:
            bad.append('%r crops clamped at the frame edge, want 2'
                       % (doc.get('clamped'),))
        par = doc.get('parity') or {}
        if not par.get('ok') or par.get('checked') != 4 or \
                par.get('sha_equal_q95') != 4:
            bad.append('the parity record is %r' % (par,))
        on_disk = bd._read_json(os.path.join(ds, 'pad050', 'manifest.json'))
        if len(on_disk.get('files') or ()) != 4 or not all(
                f.get('sha256') == bd.sha256(os.path.join(
                    ds, 'pad050', f['file'])) for f in on_disk['files']):
            bad.append('pad050/manifest.json does not list every crop with '
                       'its digest')
        if os.path.exists(os.path.join(ds, 'pad050.part')):
            bad.append('the .part directory was left behind')
    except SystemExit as e:
        bad.append('the cut refused: %s' % (e,))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_pad050_never_reserved(bd):
    """A train row naming a reserved image_id or sequence stops the cut, and
    nothing is written."""
    bad = []
    for which, row in (
            ('image_id', ('la_105_d0.jpg', 'train', 'leashed', 2,
                          (100.0, 100.0, 150.0, 160.0), '999', 'sF')),
            ('sequence', ('la_106_d0.jpg', 'train', 'leashed', 2,
                          (100.0, 100.0, 150.0, 160.0), '106', 'sR'))):
        tmp = tempfile.mkdtemp(prefix='adv_bd_pad050r_')
        try:
            ds, _f = _fixture(tmp, FX_ROWS + (row,))
            try:
                _quiet(bd.add_framing, ds, 'pad050', workers=2)
                bad.append('a train row with a reserved %s was cut' % (which,))
            except SystemExit as e:
                if 'reserved' not in str(e):
                    bad.append('the reserve refusal says: %s' % (e,))
            if os.path.exists(os.path.join(ds, 'pad050')):
                bad.append('a refused cut (reserved %s) left pad050/'
                           % (which,))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_pad050_reserves_on_record(bd):
    """What was held out has to be ON RECORD before anything is cut, and the
    family's frozen files are checked as well as the dataset's own list:
    no reserves.json refuses the cut (unless the rebuild recorded
    --no-reserve), and a row of the frozen test set is refused even when
    reserves.json does not list it."""
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_pad050o_')
    data = os.path.join(tmp, 'data')
    os.makedirs(data)
    # the family's frozen files, here rather than the repo's: an acceptance
    # set by image_id, a test set by image_id and sequence
    for name, doc in (('leash_acceptance_set.json', {'image_ids': ['777']}),
                      ('leash_test_v1.json', {'image_ids': ['778'],
                                              'sequences': ['sT']})):
        with open(os.path.join(data, name), 'w') as fh:
            json.dump(doc, fh)
    saved = bd.D
    bd.D = lambda *p: os.path.join(data, *p)
    try:
        # 1. no reserves.json: refused, nothing cut
        ds, _f = _fixture(os.path.join(tmp, 'a'))
        os.remove(os.path.join(ds, 'reserves.json'))
        try:
            _quiet(bd.add_framing, ds, 'pad050', workers=2)
            bad.append('a dataset with no reserves.json was cut')
        except SystemExit as e:
            if 'reserves.json' not in str(e):
                bad.append('no reserves.json refused as: %s' % (e,))
        if os.path.exists(os.path.join(ds, 'pad050')):
            bad.append('a refused cut (no reserves.json) left pad050/')
        # ...unless the rebuild recorded --no-reserve, and then it says so
        with open(os.path.join(ds, 'rebuild_manifest.json'), 'w') as fh:
            json.dump({'no_reserve': True}, fh)
        try:
            doc = _quiet(bd.add_framing, ds, 'pad050', workers=2)
            if 'no-reserve' not in str(doc.get('reserves')):
                bad.append('a --no-reserve cut does not say so: %r'
                           % (doc.get('reserves'),))
        except SystemExit as e:
            bad.append('a --no-reserve dataset was refused: %s' % (e,))
        # 2. a frozen test row reserves.json does not list: by image_id,
        # and by sequence
        for which, row in (
                ('image_id', ('la_107_d0.jpg', 'train', 'leashed', 2,
                              (100.0, 100.0, 150.0, 160.0), '778', 'sG')),
                ('sequence', ('la_108_d0.jpg', 'val', 'leashed', 2,
                              (100.0, 100.0, 150.0, 160.0), '108', 'sT'))):
            ds, _f = _fixture(os.path.join(tmp, 'b_' + which),
                              FX_ROWS + (row,))
            try:
                _quiet(bd.add_framing, ds, 'pad050', workers=2)
                bad.append('a row of the frozen test set (by %s) that '
                           'reserves.json does not list was cut' % (which,))
            except SystemExit as e:
                if 'reserved' not in str(e):
                    bad.append('the frozen-set refusal says: %s' % (e,))
        # and a clean dataset still cuts, recording where its reserves came
        # from
        ds, _f = _fixture(os.path.join(tmp, 'c'))
        try:
            doc = _quiet(bd.add_framing, ds, 'pad050', workers=2)
            if 'leash_test_v1.json' not in str(doc.get('reserves')):
                bad.append('the manifest does not record the frozen files '
                           'checked: %r' % (doc.get('reserves'),))
        except SystemExit as e:
            bad.append('a clean dataset was refused: %s' % (e,))
    finally:
        bd.D = saved
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_pad050_parity_bites(bd):
    """Production crops that crops.jsonl's frame + box do not reproduce --
    framed otherwise, or one pixel off at the same size -- fail the step."""
    bad = []
    for kind, kw in (('another framing', {'wrong_framing': True}),
                     ('a one-pixel shift', {'shift': True})):
        tmp = tempfile.mkdtemp(prefix='adv_bd_pad050p_')
        try:
            ds, _f = _fixture(tmp, **kw)
            try:
                _quiet(bd.add_framing, ds, 'pad050', workers=2)
                bad.append('production crops in %s passed the parity check'
                           % (kind,))
            except SystemExit as e:
                if 'parity' not in str(e):
                    bad.append('the parity failure says: %s' % (e,))
            if os.path.exists(os.path.join(ds, 'pad050')):
                bad.append('a failed parity check (%s) left pad050/' % (kind,))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_pad050_refusals(bd):
    """An existing pad050/ needs --force; a frame that is gone fails the cut
    unless allowed, and an allowed one is named in the manifest; the CLI
    takes a bare name under the training root."""
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_pad050x_')
    old_env = os.environ.get('TRAINING_ROOT')
    try:
        ds, frames = _fixture(tmp)
        _quiet(bd.add_framing, ds, 'pad050', workers=2)
        try:
            _quiet(bd.add_framing, ds, 'pad050', workers=2)
            bad.append('a second cut over an existing pad050/ was not refused')
        except SystemExit as e:
            if '--force' not in str(e):
                bad.append('the existing-pad050 refusal says: %s' % (e,))
        doc = _quiet(bd.add_framing, ds, 'pad050', workers=2, force=True)
        if doc.get('counts', {}).get('total') != 4:
            bad.append('--force did not cut again: %r' % (doc.get('counts'),))
        # frame 1 (both val rows) gone, as a drive that is not mounted: the
        # parity sample counts it unavailable (2 of 4, not over half), and
        # the cut must COUNT the two rows rather than leave them out quietly
        os.unlink(frames[1])
        try:
            _quiet(bd.add_framing, ds, 'pad050', workers=2, force=True)
            bad.append('rows with no frame were dropped from pad050/ without '
                       '--allow-missing-frames')
        except SystemExit as e:
            if '--allow-missing-frames' not in str(e):
                bad.append('the missing-frame refusal says: %s' % (e,))
        if bd._read_json(os.path.join(ds, 'pad050', 'manifest.json')).get(
                'counts', {}).get('total') != 4:
            bad.append('a refused --force cut damaged the pad050/ already '
                       'there')
        doc = _quiet(bd.add_framing, ds, 'pad050', workers=2, force=True,
                     allow_missing_frames=2)
        sk = doc.get('skipped') or []
        if doc.get('skipped_n') != 2 or \
                doc.get('skipped_reasons') != {'frame_missing': 2} or \
                sorted(s.get('uid') for s in sk) != ['la_102_d1.jpg',
                                                     'lc_103_d0.jpg']:
            bad.append('the allowed missing frames are not named: %r' % (sk,))
        # by name, under the training root
        os.environ['TRAINING_ROOT'] = tmp
        if bd.resolve_dataset(os.path.basename(ds)) != ds:
            bad.append('--dataset NAME does not resolve under the training '
                       'root: %r' % (bd.resolve_dataset(os.path.basename(ds)),))
        # a dataset that is not a leash one
        with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogbin'}, fh)
        try:
            _quiet(bd.add_framing, ds, 'pad050', force=True)
            bad.append('a dog-bin dataset was given leash pad050 crops')
        except SystemExit:
            pass
    except SystemExit as e:
        bad.append('refused unexpectedly: %s' % (e,))
    finally:
        if old_env is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_env
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_size_ref_default(bd):
    """With no --size-ref-root and no config key, the size report measures
    against the LIVE store (data/detect_root.txt), and says so."""
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_sizeref_')
    real_d, real_cfg = bd.D, bd._cfg
    try:
        live = os.path.join(tmp, 'detect_live')
        os.makedirs(live)
        with open(os.path.join(tmp, 'detect_root.txt'), 'w') as fh:
            fh.write(live + '\n')
        bd.D = lambda *p: os.path.join(tmp, *p)
        bd._cfg = lambda key: None
        got, why = bd.size_ref_choice(None, '/the/gen1/store')
        if got != live or 'live' not in why:
            bad.append('the default size reference is %r (%s), not the live '
                       'store' % (got, why))
        if bd.size_ref_choice('/given', '/g1')[0] != '/given':
            bad.append('--size-ref-root does not win')
        bd._cfg = lambda key: '/from/config' if key == 'size_ref_root' \
            else None
        if bd.size_ref_choice(None, '/g1')[0] != '/from/config':
            bad.append('the size_ref_root config key does not win over the '
                       'live store')
        bd._cfg = lambda key: None
        os.unlink(os.path.join(tmp, 'detect_root.txt'))
        got, why = bd.size_ref_choice(None, '/g1')
        if got != '/g1' or 'detect_root.txt' not in why:
            bad.append('with no live store the fallback is %r (%s)'
                       % (got, why))
    finally:
        bd.D, bd._cfg = real_d, real_cfg
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


def check_build_cuts_framing(bd):
    """Through build(): a leash build runs the pad050 step after the verify,
    on its own output, and records it; the size reference is the live store,
    recorded; a dog-bin build cuts no pad050."""
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_buildfr_')
    root = os.path.join(tmp, 'root')
    os.makedirs(os.path.join(root, 'leash_v2'))
    os.makedirs(os.path.join(root, 'dogbin_v5'))
    live = os.path.join(tmp, 'detect_live')
    os.makedirs(live)
    with open(os.path.join(tmp, 'detect_root.txt'), 'w') as fh:
        fh.write(live + '\n')
    for fam in ('dogbin', 'leash'):
        for name in bd.FAMILIES[fam]['reserves']:
            with open(os.path.join(tmp, name), 'w') as fh:
                json.dump({'image_ids': ['1'], 'sequences': ['s']}, fh)
    os.makedirs(os.path.join(tmp, 'gen1'))
    with open(os.path.join(tmp, 'gen1', 'status.json'), 'w') as fh:
        json.dump({'gen': 1}, fh)
    export = os.path.join(tmp, 'export.json')
    with open(export, 'w') as fh:
        json.dump([], fh)
    calls = []

    def fake_run(self, name, argv, cwd=None, env=None):
        calls.append((name, argv))
        if name == 'rebuild_crop_dataset':
            out = argv[argv.index('--out') + 1]
            for split in ('train', 'val'):
                os.makedirs(os.path.join(out, split, 'x'), exist_ok=True)
        if name == 'vit_framing':
            out = argv[argv.index('--dataset') + 1]
            os.makedirs(os.path.join(out, 'pad050'))
            with open(os.path.join(out, 'pad050', 'manifest.json'),
                      'w') as fh:
                json.dump({'frac': 0.5, 'jpeg_q': 95,
                           'counts': {'total': 3},
                           'parity': {'ok': True}}, fh)
        self.steps.append({'name': name, 'argv': argv, 'exit_code': 0,
                           'seconds': 0.0})
        return 0

    saved = (bd.Runner.run, bd.git_head, bd.D, bd._cfg,
             os.environ.get('TRAINING_ROOT'))
    try:
        bd.Runner.run = fake_run
        bd.git_head = lambda: {'commit': 'x', 'dirty': False}
        bd.D = lambda *p: os.path.join(tmp, *p)
        bd._cfg = lambda key: None
        os.environ['TRAINING_ROOT'] = root
        man = _quiet(bd.build, 'leash', detect_root=os.path.join(tmp, 'gen1'),
                     ls_export_path=export, workers=3, by='tester',
                     allow_missing_frames=2)
        names = [n for n, _a in calls]
        if 'vit_framing' not in names:
            bad.append('a leash build cuts no pad050: %r' % (names,))
        else:
            if names.index('vit_framing') < names.index('verify_dataset'):
                bad.append('pad050 is cut before the dataset is verified')
            argv = dict(calls)['vit_framing']
            want = ['--family', 'leash', '--add-framing', 'pad050',
                    '--dataset', man['out']]
            if argv[2:8] != want or not argv[1].endswith('build_dataset.py'):
                bad.append('the pad050 step ran %r' % (argv,))
            if argv[argv.index('--workers') + 1] != '3':
                bad.append('the pad050 step does not use the build\'s '
                           'workers: %r' % (argv,))
            # the build's missing-frame allowance reaches the cut: allowed
            # for the crops, a frame missing again must not fail pad050
            if '--allow-missing-frames' not in argv or argv[argv.index(
                    '--allow-missing-frames') + 1] != '2':
                bad.append('the pad050 step does not get the build\'s '
                           '--allow-missing-frames 2: %r' % (argv,))
        fr = ((man.get('framings') or {}).get('pad050') or {})
        if fr.get('sha256') != bd.sha256(os.path.join(
                man['out'], 'pad050', 'manifest.json')) or \
                fr.get('frac') != 0.5:
            bad.append('the bundle manifest does not record the pad050 step '
                       'with its manifest\'s digest: %r' % (fr,))
        if 'vit_framing' not in [s['name'] for s in man.get('steps') or []]:
            bad.append('the pad050 step is not in the manifest\'s steps')
        sr = dict(calls).get('size_reference') or []
        if '--detect-root' not in sr or \
                sr[sr.index('--detect-root') + 1] != live:
            bad.append('the size reference ran on %r, not the live store'
                       % (sr,))
        if (man.get('size_ref') or {}).get('root') != live:
            bad.append('the manifest does not record the size reference '
                       'store: %r' % (man.get('size_ref'),))
        calls[:] = []
        man = _quiet(bd.build, 'dogbin',
                     detect_root=os.path.join(tmp, 'gen1'),
                     ls_export_path=export)
        if 'vit_framing' in [n for n, _a in calls] or man.get('framings'):
            bad.append('a dog-bin build cut the leash ViT framing')
    except SystemExit as e:
        bad.append('the stubbed build refused: %s' % (e,))
    finally:
        (bd.Runner.run, bd.git_head, bd.D, bd._cfg) = saved[:4]
        if saved[4] is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = saved[4]
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


# the promoted model's dataset, and the pad050 crops it was trained on --
# names under the training root, not paths
PROMOTED_LEASH = 'leash_20261115_bbf19d'
PROMOTED_PAD050 = os.path.join('leash90', 'framings', 'pad050')


def check_pad050_real_frames(bd):
    """On a handful of the promoted dataset's own rows and real frames: the
    cut is byte-for-byte the pad050 crop the promoted ViT was trained on.
    Read only; SKIP when the training root or the drives are not here."""
    try:
        root = bd.training_root()
    except SystemExit:
        print('SKIP pad050 on real frames: no training root')
        return []
    ds = os.path.join(root, PROMOTED_LEASH)
    ref = os.path.join(root, PROMOTED_PAD050)
    if not (os.path.isfile(os.path.join(ds, 'crops.jsonl'))
            and os.path.isdir(ref)):
        print('SKIP pad050 on real frames: %s or %s not on the training root'
              % (PROMOTED_LEASH, PROMOTED_PAD050))
        return []
    rows = sorted(bd._read_jsonl(os.path.join(ds, 'crops.jsonl')),
                  key=lambda r: r['uid'])
    pick, tried = [], 0
    for r in rows[::97]:
        if len(pick) >= 4 or tried >= 16:
            break
        tried += 1
        if os.path.isfile(r['frame']['path']) and os.path.isfile(
                os.path.join(ref, r['split'], r['label'], r['uid'])):
            pick.append(r)
    if len(pick) < 2:
        print('SKIP pad050 on real frames: the frames\' drives are not '
              'mounted')
        return []
    bad = []
    tmp = tempfile.mkdtemp(prefix='adv_bd_pad050real_')
    try:
        out = os.path.join(tmp, PROMOTED_LEASH)
        os.makedirs(os.path.join(out, 'bundle'))
        with open(os.path.join(out, 'crops.jsonl'), 'w') as fh:
            for r in pick:
                fh.write(json.dumps(r) + '\n')
                d = os.path.join(out, r['split'], r['label'])
                os.makedirs(d, exist_ok=True)
                shutil.copy2(os.path.join(ds, r['split'], r['label'],
                                          r['uid']), d)
        shutil.copy2(os.path.join(ds, 'reserves.json'), out)
        with open(os.path.join(out, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'leash'}, fh)
        doc = _quiet(bd.add_framing, out, 'pad050', workers=2)
        for r in pick:
            rel = os.path.join(r['split'], r['label'], r['uid'])
            if bd.sha256(os.path.join(out, 'pad050', rel)) != bd.sha256(
                    os.path.join(ref, rel)):
                bad.append('%s differs from the crop the promoted ViT was '
                           'trained on' % (rel,))
        if (doc.get('parity') or {}).get('sha_equal_q95') != len(pick):
            bad.append('the real production crops did not re-cut byte for '
                       'byte: %r' % (doc.get('parity'),))
    except SystemExit as e:
        bad.append('the real-frame cut refused: %s' % (e,))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return bad


FRAMING_CHECKS = (check_pad050_cut, check_pad050_never_reserved,
                  check_pad050_reserves_on_record,
                  check_pad050_parity_bites, check_pad050_refusals,
                  check_size_ref_default, check_build_cuts_framing,
                  check_pad050_real_frames)


def framing_mutants(bd):
    return [
        ('pad100 instead of pad050',
         _mutant(bd, bd._framing_frame, 'lv.rect_pad(box, w, h, frac)',
                 'lv.rect_pad(box, w, h, 1.0)', check_pad050_cut)),
        ('JPEG q75 instead of q95',
         _mutant(bd, bd._framing_frame, "quality=q)", "quality=75)",
                 check_pad050_cut)),
        ('test rows are cut too',
         _mutant(bd, bd.framing_rows, 'if split not in FRAMING_SPLITS:',
                 'if False:', check_pad050_cut)),
        ('a reserved row is cut',
         _mutant(bd, bd.framing_rows, '    if leaked:\n', '    if False:\n',
                 check_pad050_never_reserved)),
        ('no reserves.json read as nothing reserved again',
         _mutant(bd, bd.framing_reserves,
                 '        if no_reserve:\n            return set(), set(), (',
                 '        if True:\n            return set(), set(), (',
                 check_pad050_reserves_on_record)),
        ('the frozen files not checked, reserves.json trusted',
         _mutant(bd, bd.framing_reserves,
                 "        for p in family_reserves('leash'):",
                 '        for p in ():', check_pad050_reserves_on_record)),
        ('C1 the build\'s --allow-missing-frames not passed to the cut',
         _mutant(bd, bd.build,
                 "'--workers', str(int(workers)),\n"
                 "                         '--allow-missing-frames',\n"
                 "                         str(int(allow_missing_frames))]",
                 "'--workers', str(int(workers))]",
                 check_build_cuts_framing)),
        ('the parity check always passes',
         _mutant(bd, bd.production_parity,
                 "res['ok'] = bool(res['size_within_tol'] and pixels_ok)",
                 "res['ok'] = True", check_pad050_parity_bites)),
        ('the parity check compares sizes only',
         _mutant(bd, bd.production_parity,
                 "pixels_ok = bool(sh) and res['mad0'] <= min(sh)",
                 'pixels_ok = True', check_pad050_parity_bites)),
        ('an existing pad050/ is cut over',
         _mutant(bd, bd.add_framing,
                 'if os.path.exists(dest) and not force:', 'if False:',
                 check_pad050_refusals)),
        ('missing frames are dropped silently',
         _mutant(bd, bd.add_framing,
                 'if len(skipped) > int(allow_missing_frames or 0):',
                 'if False:', check_pad050_refusals)),
        ('the size reference defaults to the ledgers\' store',
         _mutant(bd, bd.size_ref_choice, 'live, why = live_detect_root()',
                 "live, why = None, 'reverted'", check_size_ref_default)),
        ('the size reference defaults to the ledgers\' store, via build',
         _mutant(bd, bd.size_ref_choice, 'live, why = live_detect_root()',
                 "live, why = None, 'reverted'", check_build_cuts_framing)),
        ('a leash build does not cut pad050',
         _mutant(bd, bd.build,
                 "            if family == 'leash':\n"
                 "                # THE PROMOTED LEASH MODEL'S OWN PIXELS",
                 "            if False:\n"
                 "                # THE PROMOTED LEASH MODEL'S OWN PIXELS",
                 check_build_cuts_framing)),
    ]


def framing_checks(bad, bd):
    for fn in FRAMING_CHECKS:
        try:
            got = fn(bd)
        except Exception as e:            # noqa: BLE001 - report, not die
            got = ['threw %s: %s' % (type(e).__name__, e)]
        print(('ok   ' if not got else 'FAIL ') + fn.__name__ +
              ''.join('\n       ' + g for g in got))
        bad += ['%s: %s' % (fn.__name__, g) for g in got]
    for name, fn in framing_mutants(bd):
        try:
            got = fn()
        except Exception as e:            # noqa: BLE001
            got = ['threw %s: %s' % (type(e).__name__, e)]
        print(('ok   ' if got else 'FAIL ') + 'MUTANT ' + name +
              ('' if got else '  (the check still passes with the wrong '
               'behaviour put back -- it proves nothing)'))
        if not got:
            bad.append('MUTANT %s survived' % (name,))


def main():
    try:
        import build_dataset as bd
    except Exception as e:                # noqa: BLE001
        print('FAIL could not import build_dataset: %s: %s'
              % (type(e).__name__, e))
        return 1
    bad = []
    for fn, args in ((store_checks, (bd,)), (name_checks, (bd,)),
                     (measure_checks, (bd,)), (refusal_checks, (bd,)),
                     (composition_checks, (bd,)), (harvest_checks, (bd,)),
                     (labelstudio_checks, (bd,)),
                     (progress_checks, (bd,)),
                     (catalogue_checks, (bd,)),
                     (wanted_checks, (bd,)),
                     (stop_checks, (bd,)),
                     (remove_checks, (bd,)),
                     (framing_checks, (bd,)),
                     (cli_checks, ())):
        try:
            fn(bad, *args)
        except Exception as e:            # noqa: BLE001 - report, not die
            bad.append('%s threw %s: %s' % (fn.__name__, type(e).__name__, e))
    if bad:
        for b in bad:
            print('FAIL ' + b)
        return 1
    print('one command per model composes the builders in the right order '
          'with the flags that make them write, every store it read is '
          'digested into the dataset, and nothing is ever built over')
    return 0


if __name__ == '__main__':
    sys.exit(main())
