#!/usr/bin/env python3
"""Launching a training run: what it inherits, what it refuses, what it records.

Nothing here trains. A run is hours on a GPU somebody else may be using, and a
check that needs one is a check nobody runs -- so this drives everything up to
the moment ultralytics is handed the parameters, plus the record written
afterwards, which is where every mistake this file can make actually lives.

THE PARAMETERS ARE NOT A LIST IN THE SOURCE. They are read out of the
promoted run's args.yaml (the best-scoring run's when none is promoted), so
the next run starts from whatever the shipping model was launched with. A
hardcoded list would be right until somebody trains a better run and
silently wrong after that.

THE RECIPES OF THE PROMOTED MODELS (2026-11-22), each checked and then broken
on purpose in a copy of train_model.py (a mutant) that the check must catch:
  r1  the recipe is pinned to the promoted run, over a better-scoring one,
      and the form says which rule picked it
  r2  the detector starts from the promoted checkpoint, and falls back --
      saying so -- when it is not on this machine
  r3  the dog-bin gate still starts from its base network
  r4  pretrained=<path> is refused, pointing at the weights selector
  r5  the leash form is the ViT recipe out of the promoted model's
      summary.json, in the shape the page draws
  r6  the ViT recipe refuses what it cannot train (framing, stop_at, keys)
  r7  a ViT run is launched as vit_python train_leash_vit.py, its output
      streamed and its exit status returned, without LD_LIBRARY_PATH
  r8  a ViT run is never resumable; a YOLO leash run still is
  r9  --weights is refused for the ViT trainer
  r10 a leash dataset with no pad050/ crops is refused for the ViT trainer

THE KEYS ARE ULTRALYTICS' OWN. Checked against DEFAULT_CFG_DICT in the
installed version rather than against the documentation page, which describes
several versions at once: 8.4.115 has no `label_smoothing`, and a parameter
this refuses is better than a parameter ultralytics ignores -- an ignored one
is a run that quietly trained something else.

AND THE VALUES COME FROM A WEB FORM, so a key that decides where the run
writes or what it reads is refused by name, not coerced.

Run: python tools/detect/tests/adv_train_model.py
"""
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


def training_python():
    """The interpreter that has ultralytics. Without one, half of this file
    cannot run -- and says so rather than passing."""
    got = os.environ.get('DOGBIN_PYTHON')
    if got and os.path.exists(got):
        return got
    try:
        with open(os.path.join(REPO, 'tools', 'dashboard',
                               'dashboard.config.json')) as fh:
            cfg = json.load(fh)
        for key in ('dogbin_python', 'sweep_python', 'confusion_python'):
            got = cfg.get(key)
            if got and os.path.exists(got):
                return got
    except (OSError, ValueError):
        pass
    return None


def _run(py, args, timeout=180):
    return subprocess.run([py, os.path.join(DETECT, 'train_model.py')] + args,
                          capture_output=True, text=True, timeout=timeout)


def inherit_checks(bad, tm):
    """What a run starts from, and what it must never start from."""
    tmp = tempfile.mkdtemp(prefix='adv_tm_inherit_')
    root = os.path.join(tmp, 'root')
    proj = os.path.join(root, 'runs', 'detect', 'dogdetection')
    os.makedirs(os.path.join(proj, 'older'))
    os.makedirs(os.path.join(proj, 'newer'))
    os.makedirs(os.path.join(proj, 'newest_but_died'))
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = root
    try:
        with open(os.path.join(proj, 'older', 'args.yaml'), 'w') as fh:
            fh.write('epochs: 10\nimgsz: 320\n')
        with open(os.path.join(proj, 'newer', 'args.yaml'), 'w') as fh:
            fh.write('epochs: 500\nimgsz: 1280\noptimizer: SGD\nbatch: 2\n'
                     'single_cls: true\n'
                     # every one of these belongs to the RUN, not to how it
                     # trains: inherited, they point the next run at the last
                     # one's dataset and directory
                     'data: /somewhere/old/dataset.yaml\n'
                     'project: dogdetection\nname: older\n'
                     'save_dir: %s\nexist_ok: true\nresume: true\n' % (proj,))
        # BOTH OF THOSE ACTUALLY TRAINED. ultralytics writes args.yaml before
        # it does anything, so without this the fixture is two runs that never
        # started and the question being asked is not the real one.
        for name in ('older', 'newer'):
            with open(os.path.join(proj, name, 'results.csv'), 'w') as fh:
                fh.write('epoch,train/box_loss\n1,0.9\n')
        # ...and the NEWEST one died on its parameters, leaving a complete
        # args.yaml and nothing else. This is not hypothetical: a detector run
        # died on batch_size=2.0 and every run after it was offered that same
        # batch size as the parameters to start from.
        with open(os.path.join(proj, 'newest_but_died', 'args.yaml'),
                  'w') as fh:
            fh.write('epochs: 1\nimgsz: 64\nbatch: 2.0\n')
        os.utime(os.path.join(proj, 'older', 'args.yaml'), (1, 1))
        got, where, _ = tm.last_args('dogdet')
        if where and 'newest_but_died' in where:
            bad.append('THE PARAMETERS COME FROM A RUN THAT CRASHED before it '
                       'trained a single epoch -- the page calls these the '
                       'best parameters and hands over the ones that failed')
        # neither of these two wrote the column the task is judged on, so
        # there is nothing to rank them by and the newest is the fallback
        if not where or 'newer' not in where:
            bad.append('with no scores to compare, the parameters were '
                       'inherited from %r rather than the newest run'
                       % (where,))
        if got.get('epochs') != '500':
            bad.append('the newest run was not the one read: %r'
                       % (got.get('epochs'),))
        # THE SCORE DECIDES, NOT THE CLOCK. A hand-launched dog-bin run with
        # every augmentation turned off was the newest thing in its project,
        # so the next run through the page inherited the zeros, memorised the
        # training set and never beat its own first epoch. A recipe is worth
        # inheriting for what it SCORED.
        scored = os.path.join(root, 'runs', 'detect', 'dogdetection')
        for name, mAP, ep in (('good_but_older', '0.61', '300'),
                              ('newest_and_worse', '0.22', '7')):
            os.makedirs(os.path.join(scored, name), exist_ok=True)
            with open(os.path.join(scored, name, 'results.csv'), 'w') as fh:
                fh.write('epoch,metrics/mAP50-95(B)\n1,%s\n' % (mAP,))
            with open(os.path.join(scored, name, 'args.yaml'), 'w') as fh:
                fh.write('epochs: %s\n' % (ep,))
        os.utime(os.path.join(scored, 'good_but_older', 'args.yaml'), (1, 1))
        got, where, label = tm.last_args('dogdet')
        if not where or 'good_but_older' not in where:
            bad.append('the newest run scored 0.22 and the older one 0.61, '
                       'and the page hands over %r' % (where,))
        if got.get('epochs') != '300':
            bad.append('the best-scoring run was not the one read: %r'
                       % (got.get('epochs'),))
        if 'best' not in (label or ''):
            bad.append('the form would say these parameters came from %r, '
                       'which does not say which run' % (label,))
        # a project where NOTHING ever trained falls back to ultralytics'
        # own defaults rather than to the wreckage of the last attempt
        empty = os.path.join(root, 'runs', 'classify', 'dog-bin', 'died')
        os.makedirs(empty)
        with open(os.path.join(empty, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 1\nbatch: 2.0\n')
        got, where, _ = tm.last_args('dogbin')
        if where is not None or got:
            bad.append('a project whose only run crashed still hands over its '
                       'parameters: %r %r' % (where, got))
        # ...and a results.csv with a header and no epoch is not a run either
        head = os.path.join(root, 'runs', 'classify', 'leash_models', 'head')
        os.makedirs(head)
        with open(os.path.join(head, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 1\n')
        with open(os.path.join(head, 'results.csv'), 'w') as fh:
            fh.write('epoch,train/loss\n')
        got, where, _ = tm.last_args('leash')
        if where is not None:
            bad.append('a run whose results.csv holds only a header reads as '
                       'having trained: %r' % (where,))
    except Exception as e:                # noqa: BLE001
        bad.append('inheriting threw %s: %s' % (type(e).__name__, e))
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def dataset_checks(bad, tm):
    """Which dataset, and whether it is one this model can read at all."""
    tmp = tempfile.mkdtemp(prefix='adv_tm_data_')
    root = os.path.join(tmp, 'root')
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = root
    try:
        # a classify set, properly bundled
        crop = os.path.join(root, 'dogbin_x')
        os.makedirs(os.path.join(crop, 'train', 'dog'))
        os.makedirs(os.path.join(crop, 'bundle'))
        with open(os.path.join(crop, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogbin', 'counts': {'total': 4},
                       'built_at_iso': 'x'}, fh)
        got = tm.find_dataset('dogbin', 'dogbin_x')
        if got['data'] != crop:
            bad.append('a classify run is pointed at %r, not the directory'
                       % (got['data'],))
        if not got['manifest_sha256']:
            bad.append('the dataset manifest is not digested, so a run '
                       'cannot say which build it trained on')
        # A DETECTOR MUST NOT BE POINTED AT CROPS. It fails deep inside
        # ultralytics with a message about channels, hours later.
        try:
            tm.find_dataset('dogdet', 'dogbin_x')
            bad.append('a detector was pointed at a classification dataset')
        except SystemExit as e:
            # The message has to name the MISMATCH. A refusal that happens to
            # mention the dataset because its path is in the message is a
            # different check passing by accident -- a crop set also has no
            # dataset.yaml, so that guard catches this one and hides it.
            if 'was built for' not in str(e):
                bad.append('a detector on a crop dataset is refused for the '
                           'wrong reason (%s) -- the family check is not the '
                           'one doing it' % (e,))
        # a detect set without its yaml is not a detect set
        det = os.path.join(root, 'dogdet_x')
        os.makedirs(os.path.join(det, 'images', 'train'))
        try:
            tm.find_dataset('dogdet', 'dogdet_x')
            bad.append('a detector dataset with no dataset.yaml was accepted')
        except SystemExit:
            pass
        for missing in ('nope', '../../etc', ''):
            try:
                tm.find_dataset('dogbin', missing)
                bad.append('a dataset of %r resolved' % (missing,))
            except SystemExit:
                pass
        # a run is named for what it trained on, and two runs never collide
        one = tm.run_name('dogbin', 'dogbin_x')
        if 'dogbin_x' not in one:
            bad.append('a run is not named for its dataset: %r' % (one,))
    except Exception as e:                # noqa: BLE001
        bad.append('dataset resolution threw %s: %s' % (type(e).__name__, e))
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def batch_checks(bad, py):
    """batch is a COUNT or a FRACTION, and torch will not take a float count.

    ultralytics lists batch as a float so 0 < batch < 1 can mean "use that
    share of the card" and -1 can mean "work it out". Coerced as a plain
    float, inheriting `batch: 2` from a previous run gave 2.0 -- and every
    detector run then died at the first dataloader with "batch_size should be
    a positive integer value, but got 2.0". Found by accident, when a mutation
    test launched a real run; pinned here so it is not found that way twice.
    """
    probe = (
        'import json,sys; sys.path.insert(0, %r); import train_model as t\n'
        'tb=t._cfg_tables()\n'
        'print(json.dumps([[repr(t._coerce("batch",v,tb)),\n'
        '                   type(t._coerce("batch",v,tb)).__name__]\n'
        '                  for v in ["2","2.0",2,"16","auto","-1","0.7"]]))\n'
        % (DETECT,))
    out = subprocess.run([py, '-c', probe], capture_output=True, text=True,
                         timeout=180)
    try:
        got = json.loads((out.stdout or '').strip().splitlines()[-1])
    except (ValueError, IndexError):
        bad.append('could not coerce batch at all: %s'
                   % ((out.stderr or '').strip()[-200:],))
        return
    want = [('2', 'int'), ('2', 'int'), ('2', 'int'), ('16', 'int'),
            ('-1', 'int'), ('-1', 'int'), ('0.7', 'float')]
    for (gv, gt), (wv, wt) in zip(got, want):
        if gt != wt or gv != wv:
            bad.append('batch coerced to %s %s, want %s %s -- a float count '
                       'is rejected by torch at the first dataloader'
                       % (gv, gt, wv, wt))


def form_checks(bad, py):
    """--show-defaults is what the dashboard draws, so it has to be usable."""
    got = _run(py, ['--family', 'dogdet', '--show-defaults'])
    if got.returncode != 0:
        bad.append('--show-defaults exited %d: %s'
                   % (got.returncode, got.stderr.strip()[-300:]))
        return
    try:
        doc = json.loads(got.stdout)
    except ValueError:
        bad.append('--show-defaults did not print JSON: %r'
                   % (got.stdout[:200],))
        return
    if not doc.get('fields'):
        bad.append('the form has no fields')
        return
    keys = {f['key'] for f in doc['fields']}
    for need in ('epochs', 'batch', 'imgsz', 'lr0', 'optimizer', 'patience'):
        if need not in keys:
            bad.append('%s is not offered, and it is the one people change'
                       % (need,))
    for f in doc['fields']:
        for k in ('key', 'value', 'default', 'from', 'type', 'why'):
            if k not in f:
                bad.append('the %s field carries no %r' % (f.get('key'), k))
                break
        if f.get('type') not in ('bool', 'int', 'float', 'fraction', 'text'):
            bad.append('%s has no type the form can draw: %r'
                       % (f.get('key'), f.get('type')))
    if not doc.get('ultralytics'):
        bad.append('the form does not say which ultralytics it describes -- '
                   'the parameters differ between versions')
    # EVERY OFFERED KEY IS A REAL ONE. A field the form draws and ultralytics
    # refuses is a run that dies on submit.
    probe = ('import json,sys; sys.path.insert(0, %r); import train_model as t;'
             'd=t._cfg_tables()["defaults"];'
             'print(json.dumps([k for k,_ in t.EDITABLE if k not in d]))'
             % (DETECT,))
    out = subprocess.run([py, '-c', probe], capture_output=True, text=True,
                         timeout=180)
    try:
        missing = json.loads((out.stdout or '[]').strip().splitlines()[-1])
    except (ValueError, IndexError):
        missing = None
    if missing is None:
        bad.append('could not check the offered keys against ultralytics: %s'
                   % (out.stderr.strip()[-200:],))
    elif missing:
        bad.append('the form offers %r, which ultralytics %s does not have'
                   % (missing, doc.get('ultralytics')))
    # A CLASSIFIER ALWAYS STATES ITS SIZE. ClassificationTrainer substitutes
    # imgsz=224 whenever imgsz is absent from the overrides, and resolve()
    # drops any inherited value equal to an ultralytics default -- so
    # `imgsz: 640` in the promoted run's args.yaml (640 IS the default) was
    # dropped and the run silently trained at 224, three times, with the form
    # still showing 640.
    got = _run(py, ['--family', 'dogbin', '--show-defaults'])
    try:
        doc = json.loads(got.stdout)
    except ValueError:
        doc = {}
    shown = {f['key']: f for f in doc.get('fields', ())}
    if 'imgsz' in shown and int(float(shown['imgsz']['value'])) == 224:
        bad.append('the classifier form offers imgsz 224 -- both promoted '
                   'classifiers trained at 640')
    probe = ('import json,sys; sys.path.insert(0, %r); import train_model as t;'
             'p,w,_s,_b=t.resolve("dogbin"); print(json.dumps([p.get("imgsz"),'
             'w.get("imgsz")]))' % (DETECT,))
    out = subprocess.run([py, '-c', probe], capture_output=True, text=True,
                         timeout=180)
    try:
        size, whence = json.loads((out.stdout or '[]').strip().splitlines()[-1])
    except (ValueError, IndexError):
        size, whence = None, None
    if size is None:
        bad.append('a classifier run is launched with no imgsz, so '
                   'ultralytics will quietly train it at 224 -- whatever the '
                   'form said (%s)' % (out.stderr.strip()[-200:],))
    elif not whence:
        bad.append('imgsz reaches the run with no provenance, so the record '
                   'cannot say who chose the size')


def refusal_checks(bad, py, dataset):
    """What must never reach ultralytics."""
    base = ['--family', 'dogbin', '--dataset', dataset, '--dry-run']
    for setting, why in (
            ('label_smoothing=0.1', 'a key this version does not have'),
            ('nonsense=1', 'a key nothing has'),
            ('epochs=lots', 'a whole number that is not one'),
            ('lr0=abc', 'a number that is not one'),
            ('fliplr=5', 'a fraction outside 0..1'),
            ('data=/etc/passwd', 'the dataset, which the run decides'),
            ('project=/tmp/elsewhere', 'where the run writes'),
            ('save_dir=/tmp/elsewhere', 'where the run writes'),
            ('resume=true', 'whether it continues something else')):
        got = _run(py, base + ['--set', setting])
        if got.returncode == 0:
            bad.append('%s was accepted (%s)' % (setting, why))
        elif 'refused' not in (got.stderr or ''):
            bad.append('%s failed without saying why: %s'
                       % (setting, (got.stderr or '').strip()[-160:]))
    # ...and a refusal starts nothing
    got = _run(py, base + ['--set', 'nonsense=1'])
    if 'nothing was started' not in (got.stderr or ''):
        bad.append('a refused parameter does not say that nothing ran')
    # a good one resolves
    got = _run(py, base + ['--set', 'epochs=3', '--set', 'batch=8'])
    if got.returncode != 0:
        bad.append('a valid dry run failed: %s' % (got.stderr.strip()[-300:],))
    elif 'nothing was started' not in got.stdout:
        bad.append('--dry-run did not say it started nothing')
    for line in ('epochs', 'batch'):
        if line not in got.stdout:
            bad.append('--dry-run does not show %r, so nobody can check what '
                       'they are about to run' % (line,))


def unfinished_checks(bad, tm):
    """A build that was killed is not a dataset, wherever it is asked from.

    The page can grey it out, but the page is not the gate: the launcher takes
    a name over HTTP and has to refuse it itself. What is on disk is however
    many images had been copied when the build died -- a plausible-looking
    fraction of a dataset, with no bundle, which is the last thing a build
    writes.
    """
    tmp = tempfile.mkdtemp(prefix='adv_tm_unfin_')
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        half = os.path.join(tmp, 'dogdet_20260820_aaaaaa')
        for split in ('train', 'val'):
            os.makedirs(os.path.join(half, 'images', split))
        open(os.path.join(half, 'dataset.yaml'), 'w').close()
        try:
            tm.find_dataset('dogdet', 'dogdet_20260820_aaaaaa')
            bad.append('AN UNFINISHED BUILD WAS ACCEPTED FOR TRAINING -- '
                       'hours of GPU on whatever fraction of a dataset was '
                       'copied before the build was stopped')
        except SystemExit as e:
            if 'unfinished' not in str(e):
                bad.append('an unfinished build was refused for the wrong '
                           'reason: %s' % (e,))
        # ...and a dataset from before this tool existed still trains: it has
        # no bundle either, and it is not something this tool half-wrote
        legacy = os.path.join(tmp, 'dogdet_v3')
        for split in ('train', 'val'):
            os.makedirs(os.path.join(legacy, 'images', split))
        open(os.path.join(legacy, 'dataset.yaml'), 'w').close()
        try:
            tm.find_dataset('dogdet', 'dogdet_v3')
        except SystemExit as e:
            bad.append('a legacy dataset is refused as unfinished: %s' % (e,))
    except Exception as e:                # noqa: BLE001
        bad.append('the unfinished checks threw %s: %s'
                   % (type(e).__name__, e))
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def resume_checks(bad, tm, py):
    """Continuing a stopped run, and every way that must not be one."""
    tmp = tempfile.mkdtemp(prefix='adv_tm_res_')
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        proj = os.path.join(tmp, 'runs', 'detect', 'dogdetection')
        good = os.path.join(proj, 'stopped_halfway')
        os.makedirs(os.path.join(good, 'weights'))
        open(os.path.join(good, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(good, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\n')
        if not tm.resumable('dogdet', 'stopped_halfway'):
            bad.append('a run with weights/last.pt beside its args.yaml is '
                       'reported as unresumable -- half a day of GPU thrown '
                       'away')
        # A RUN THAT REACHED ITS LAST EPOCH HAS NOTHING TO CONTINUE either.
        # ultralytics asserts on it, but only after a minute of scanning the
        # dataset, and only after a job has been recorded for it.
        with open(os.path.join(good, 'results.csv'), 'w') as fh:
            fh.write('epoch,x\n' + ''.join('%d,0.1\n' % (i + 1)
                                           for i in range(100)))
        if tm.resumable('dogdet', 'stopped_halfway'):
            bad.append('a run that reached its last epoch is offered as '
                       'resumable')
        # ...and one that stopped early is
        with open(os.path.join(good, 'results.csv'), 'w') as fh:
            fh.write('epoch,x\n' + ''.join('%d,0.1\n' % (i + 1)
                                           for i in range(40)))
        if not tm.resumable('dogdet', 'stopped_halfway'):
            bad.append('a run that stopped at 40 of 100 epochs is not offered '
                       'as resumable')
        os.remove(os.path.join(good, 'results.csv'))
        # a run that never finished an epoch has nothing to continue from
        nothing = os.path.join(proj, 'died_at_once')
        os.makedirs(nothing)
        with open(os.path.join(nothing, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\n')
        if tm.resumable('dogdet', 'died_at_once'):
            bad.append('a run with no weights is offered as resumable')
        # a real run belonging to ANOTHER model, reachable only by walking
        # out of this family's project directory: resumed as a detector, a
        # classifier run is a different task on a different dataset shape
        other = os.path.join(tmp, 'runs', 'classify', 'dog-bin', 'someone_else')
        os.makedirs(os.path.join(other, 'weights'))
        open(os.path.join(other, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(other, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\n')
        for bogus in ('../../etc', '', None, 'never_ran',
                      os.path.join('..', '..', 'classify', 'dog-bin',
                                   'someone_else')):
            if tm.resumable('dogdet', bogus):
                bad.append('resuming accepted %r -- a run belonging to '
                           'another model, or no run at all' % (bogus,))
        try:
            tm.resume('dogdet', 'died_at_once')
            bad.append('a run with nothing to continue from was resumed')
        except SystemExit:
            pass
        # THE DATASET IT WILL READ HAS TO STILL BE THERE. ultralytics answers
        # a checkpoint whose dataset has gone by quietly substituting its own
        # default -- coco8.yaml for a detector, imagenet10 for a classifier --
        # so a resume after the dataset was deleted trains on somebody else's
        # toy data and writes the result over this run's weights.
        with open(os.path.join(good, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\ndata: %s\n'
                     % (os.path.join(tmp, 'gone', 'dataset.yaml'),))
        if tm.recorded_data(good) is None:
            bad.append('the dataset a run trained on is not readable from the '
                       'run, so a resume cannot pin it')
        try:
            tm.resume('dogdet', 'stopped_halfway')
            bad.append('A RESUME RAN WITH ITS DATASET MISSING -- ultralytics '
                       'substitutes its own default and the result lands on '
                       'top of this run')
        except SystemExit as e:
            if 'gone' not in str(e) and 'is gone' not in str(e):
                bad.append('a resume with a missing dataset failed for the '
                           'wrong reason: %s' % (e,))
        # A RESUME TAKES NOTHING. ultralytics continues from what the run
        # recorded, and epochs trained on two different settings would land
        # in one results.csv.
        for extra, why in ((['--set', 'epochs=5'], 'parameters'),
                           (['--weights', 'x.pt'], 'other weights'),
                           (['--dataset', 'other_v1'], 'another dataset')):
            got = subprocess.run(
                [py, os.path.join(DETECT, 'train_model.py'),
                 '--family', 'dogdet', '--resume', 'stopped_halfway'] + extra,
                capture_output=True, text=True, timeout=120,
                env=dict(os.environ, TRAINING_ROOT=tmp))
            # on the message, not the exit code: with the refusal gone this
            # still fails, just later and for an unrelated reason
            said = (got.stderr or '') + (got.stdout or '')
            if 'a resume takes no' not in said:
                bad.append('a resume accepted %s, so the epochs after the '
                           'interruption would train on different settings '
                           'than the ones before it: %r'
                           % (why, said[-160:]))
    except subprocess.TimeoutExpired:
        bad.append('the resume probe never returned')
    except Exception as e:                # noqa: BLE001
        bad.append('the resume checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def weights_record_checks(bad, tm):
    """A checkpoint identified by its content, not by what it was called."""
    tmp = tempfile.mkdtemp(prefix='adv_tm_w_')
    try:
        # a name that exists NOWHERE else: ultralytics resolves a bare name
        # against the working directory first, and the repo root really does
        # hold a yolo26x.pt, so using that name here would grade the wrong file
        real = os.path.join(tmp, 'adv_probe_checkpoint.pt')
        with open(real, 'wb') as fh:
            fh.write(b'not a checkpoint, but it is a file')
        got = tm.weights_record('adv_probe_checkpoint.pt', root=tmp)
        if got.get('path') != real:
            bad.append('a bare checkpoint name was not resolved against the '
                       'training root: %r' % (got,))
        if not got.get('sha256') or got.get('bytes') != 34:
            bad.append('the checkpoint was found but not digested: %r'
                       % (got,))
        by_path = tm.weights_record(real, root=tmp)
        if by_path.get('sha256') != got.get('sha256'):
            bad.append('the same checkpoint digests differently by path and '
                       'by name: %r %r' % (by_path, got))
        missing = tm.weights_record('nothing_like_this.pt', root=tmp)
        if missing.get('path') or missing.get('sha256'):
            bad.append('a checkpoint that is not there was reported as '
                       'found: %r' % (missing,))
        if missing.get('name') != 'nothing_like_this.pt':
            bad.append('an unresolvable checkpoint loses even its name')
    except Exception as e:                # noqa: BLE001
        bad.append('the weights checks threw %s: %s' % (type(e).__name__, e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def save_dir_checks(bad, py):
    """NOTHING may create the run directory before ultralytics does.

    ultralytics is handed exist_ok=False and increments the name when the
    directory is already there. A bundle copied in before the first epoch sent
    the entire run to `<name>-2` -- weights, results.csv, args.yaml -- while
    the record sat in `<name>`, and the page, which looks up the name the
    dashboard chose, showed a run with no score and nothing to resume while it
    was training normally.
    """
    tmp = tempfile.mkdtemp(prefix='adv_tm_dir_')
    root = os.path.join(tmp, 'root')
    ds = os.path.join(root, 'dogbin_probe')
    for split in ('train', 'val'):
        for klass in ('dog', 'not_dog'):
            os.makedirs(os.path.join(ds, split, klass))
    os.makedirs(os.path.join(ds, 'bundle'))
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogbin', 'counts': {'total': 0}}, fh)
    probe = (
        'import json,os,sys; sys.path.insert(0, %r)\n'
        'import train_model as t, ultralytics\n'
        'from ultralytics.utils.files import increment_path\n'
        'seen = {}\n'
        'class Boom:\n'
        '    def __init__(self, *a, **k):\n'
        '        pass\n'
        '    def train(self, **kw):\n'
        # exactly what ultralytics does with project/name/exist_ok
        '        p = str(increment_path(os.path.join(kw["project"], '
        'kw["name"]), exist_ok=kw["exist_ok"]))\n'
        '        seen["dir"] = os.path.basename(p)\n'
        '        os.makedirs(p, exist_ok=True)\n'
        '        raise RuntimeError("probe")\n'
        'ultralytics.YOLO = Boom\n'
        'try:\n'
        '    t.launch("dogbin", %r, overrides={"epochs": 1}, name="myrun",\n'
        '             weights="x.pt", by="guard")\n'
        'except BaseException:\n'
        '    pass\n'
        'print(json.dumps({"chose": seen.get("dir"), "dirs": sorted(\n'
        '    os.listdir(os.path.join(%r, "runs", "classify", "dog-bin")))}))\n'
        % (DETECT, ds, root))
    try:
        got = subprocess.run([py, '-c', probe], capture_output=True, text=True,
                             timeout=300, env=dict(os.environ,
                                                   TRAINING_ROOT=root))
        line = [x for x in (got.stdout or '').splitlines()
                if x.startswith('{')]
        if not line:
            bad.append('the run-directory probe said nothing: %r'
                       % ((got.stderr or '')[-300:],))
            return
        doc = json.loads(line[-1])
        if doc.get('chose') != 'myrun':
            bad.append('ULTRALYTICS PUT THE RUN IN %r, NOT THE DIRECTORY THE '
                       'DASHBOARD NAMED -- something created it first, so the '
                       'weights and the score land somewhere the page never '
                       'looks' % (doc.get('chose'),))
        if doc.get('dirs') != ['myrun']:
            bad.append('one run left %d directories behind: %r'
                       % (len(doc.get('dirs') or []), doc.get('dirs')))
    except subprocess.TimeoutExpired:
        bad.append('the run-directory probe never returned')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def git_stamp_checks(bad, py):
    """The bundle names the code that STARTED the run.

    Read at the end -- which is where the bundle is written -- this recorded
    whichever commit happened to be checked out hours later, so a run trained
    on Tuesday's code was filed under Thursday's. ultralytics' own YOLO is
    replaced here by one that makes a commit and then falls over, which is the
    whole event in one line. The attribute is patched rather than the module:
    the parameter schema is read out of ultralytics.cfg before a run starts,
    so a stand-in module kills the run before there is a bundle to grade.
    """
    tmp = tempfile.mkdtemp(prefix='adv_tm_git_')
    root = os.path.join(tmp, 'root')
    ds = os.path.join(root, 'dogbin_probe')
    for split in ('train', 'val'):
        for klass in ('dog', 'not_dog'):
            os.makedirs(os.path.join(ds, split, klass))
    os.makedirs(os.path.join(ds, 'bundle'))
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogbin', 'counts': {'total': 0},
                   'built_at_iso': 'probe'}, fh)
    probe = (
        'import json,sys; sys.path.insert(0, %r)\n'
        'import train_model as t\n'
        'import ultralytics\n'
        'holder = ["the-commit-the-run-started-from"]\n'
        't.bd.git_head = lambda: {"commit": holder[0], "dirty": False}\n'
        'class Boom:\n'
        '    def __init__(self, *a, **k):\n'
        '        holder[0] = "a-commit-made-while-it-trained"\n'
        '        raise RuntimeError("probe")\n'
        'ultralytics.YOLO = Boom\n'
        'try:\n'
        '    t.launch("dogbin", %r, overrides={"epochs": 1},\n'
        '             weights="/definitely/not/a/model.pt", by="guard")\n'
        'except BaseException as e:\n'
        '    print("THREW", type(e).__name__)\n'
        % (DETECT, ds))
    try:
        got = subprocess.run([py, '-c', probe], capture_output=True,
                             text=True, timeout=300,
                             env=dict(os.environ, TRAINING_ROOT=root))
        if 'THREW' not in (got.stdout or ''):
            bad.append('the git-stamp probe did not reach the bundle: %r %r'
                       % ((got.stdout or '')[-200:],
                          (got.stderr or '')[-300:]))
            return
        proj = os.path.join(root, 'runs', 'classify', 'dog-bin')
        made = sorted(os.listdir(proj)) if os.path.isdir(proj) else []
        if not made:
            bad.append('the git-stamp probe left no run directory')
            return
        with open(os.path.join(proj, made[0], 'bundle',
                               'manifest.json')) as fh:
            doc = json.load(fh)
        stamp = (doc.get('git') or {}).get('commit')
        if stamp != 'the-commit-the-run-started-from':
            bad.append('the run bundle names %r as the code that trained '
                       'these weights -- read when the run ended, so a commit '
                       'made meanwhile takes the credit' % (stamp,))
    except subprocess.TimeoutExpired:
        bad.append('the git-stamp probe never returned')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def bundle_checks(bad, py, _dataset):
    """The run's own record -- written even when the run falls over.

    A run that died after two hours is exactly the one somebody needs the
    parameters of, so the bundle is written from a finally block rather than
    after a success.

    IN A TEMPORARY TRAINING ROOT, and that is not tidiness. An earlier version
    ran against the real one and found the run it had just made by taking the
    newest directory by mtime -- so on any machine where the probe failed to
    create one, it would have deleted somebody's actual training run. A check
    that can destroy the thing it is checking is worse than no check.
    """
    tmp = tempfile.mkdtemp(prefix='adv_tm_bundle_')
    root = os.path.join(tmp, 'root')
    ds = os.path.join(root, 'dogbin_probe')
    for split in ('train', 'val'):
        for klass in ('dog', 'not_dog'):
            os.makedirs(os.path.join(ds, split, klass))
    os.makedirs(os.path.join(ds, 'bundle'))
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogbin', 'counts': {'total': 0},
                   'built_at_iso': 'probe'}, fh)
    # the rest of the dataset's record, which the run has to keep a copy of
    for name, doc in (('files.json', {'files': {'train': {'images': ['a']}}}),
                      ('inputs.json', {'stores': {'gate_audit': {}}}),
                      ('label_studio_export.json', [{'image': 'x'}])):
        with open(os.path.join(ds, 'bundle', name), 'w') as fh:
            json.dump(doc, fh)
    with open(os.path.join(ds, 'dataset.yaml'), 'w') as fh:
        fh.write('names:\n  0: dog\n')
    env = dict(os.environ, TRAINING_ROOT=root)
    probe = (
        'import json,sys; sys.path.insert(0, %r)\n'
        'import train_model as t\n'
        'try:\n'
        # weights that cannot load: YOLO() raises before a single epoch
        '    t.launch("dogbin", %r, overrides={"epochs": 1},\n'
        '             weights="/definitely/not/a/model.pt", by="guard")\n'
        'except BaseException as e:\n'
        '    print("THREW", type(e).__name__)\n'
        % (DETECT, ds))
    try:
        got = subprocess.run([py, '-c', probe], capture_output=True,
                             text=True, timeout=300, env=env)
        if 'THREW' not in (got.stdout or ''):
            bad.append('a run with impossible weights did not fail: %r %r'
                       % ((got.stdout or '')[-200:],
                          (got.stderr or '')[-200:]))
        proj = os.path.join(root, 'runs', 'classify', 'dog-bin')
        made = sorted(os.listdir(proj)) if os.path.isdir(proj) else []
        if not made:
            bad.append('no run directory was created, so nothing recorded '
                       'the attempt at all')
            return
        man = os.path.join(proj, made[0], 'bundle', 'manifest.json')
        if not os.path.isfile(man):
            bad.append('a run that failed left no bundle -- the parameters '
                       'of a run that died are the ones somebody needs')
            return
        with open(man) as fh:
            doc = json.load(fh)
        for key in ('params', 'params_from', 'dataset', 'command',
                    'versions', 'git', 'started_at_iso', 'weights', 'error'):
            if key not in doc:
                bad.append('the run bundle records no %r' % (key,))
        if not doc.get('error'):
            bad.append('a run that threw is recorded as having not')
        if (doc.get('dataset') or {}).get('id') != 'dogbin_probe':
            bad.append('the bundle does not say which dataset it trained on: '
                       '%r' % (doc.get('dataset'),))
        if not (doc.get('dataset') or {}).get('manifest_sha256'):
            bad.append('the bundle does not pin the dataset manifest, so '
                       'which build it used cannot be settled later')
        if not (doc.get('command') or {}).get('argv'):
            bad.append('the bundle does not record the command that ran')
        if doc.get('params', {}).get('epochs') != 1:
            bad.append('the bundle does not record the parameters actually '
                       'used: %r' % (doc.get('params'),))
        if not doc.get('versions', {}).get('ultralytics'):
            bad.append('the bundle does not say which ultralytics trained it')
        # THE DATASET IS DELETED ONE DAY. THE RUN IS THE RESULT.
        bundle = os.path.join(proj, made[0], 'bundle')
        kept = doc.get('dataset_record') or {}
        for name in ('dataset_manifest.json', 'dataset_files.json',
                     'dataset_inputs.json', 'dataset_label_studio_export.json',
                     'dataset.yaml'):
            if not os.path.isfile(os.path.join(bundle, name)):
                bad.append('the run keeps no copy of %s -- deleting the '
                           'dataset takes the answer to "which images" with '
                           'it, and the digest recorded here is then a hash '
                           'of a file nobody can produce' % (name,))
            elif name != 'dataset.yaml' and name not in kept:
                bad.append('%s was copied but not digested' % (name,))
        # ...and the checkpoint it started from is identified by content
        wr = doc.get('weights_record') or {}
        if 'name' not in wr:
            bad.append('the run does not record which checkpoint it started '
                       'from beyond a bare string')
        if wr.get('path') or wr.get('sha256'):
            bad.append('a checkpoint that does not exist was reported as '
                       'found: %r' % (wr,))
    except subprocess.TimeoutExpired:
        bad.append('the bundle probe never returned')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def promoted_fallback_checks(bad, tm):
    """A family with no run in its project directory inherits the PROMOTED
    recipe, not ultralytics' bare defaults.

    The promoted classifiers were trained by hand into top-level directories
    before the launcher existed, so a fresh family fell straight to 100
    epochs and no augmentation while the recipe that produced the shipping
    model sat readable in its run directory.
    """
    import tempfile
    tmp = tempfile.mkdtemp(prefix='adv_tm_promoted_')
    old_root = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        # the promoted run, where best_models.json says dogbin's weights live
        # -- read from the registry, not spelled here: the promoted run moves
        # every time a better one is promoted
        with open(os.path.join(REPO, 'data', 'best_models.json')) as fh:
            rel = json.load(fh)['projects']['dog-bin']['best']['weights']
        run = os.path.dirname(os.path.dirname(os.path.join(tmp, rel)))
        name = os.path.basename(run)
        os.makedirs(os.path.join(run, 'weights'))
        open(os.path.join(run, 'weights', 'best.pt'), 'w').close()
        with open(os.path.join(run, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/accuracy_top1\n1,0.9\n')
        with open(os.path.join(run, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 500\npatience: 100\nerasing: 0.4\n'
                     'data: /gone/dogbin_v5\nname: %s\n' % name)
        got, src, _ = tm.last_args('dogbin')
        if not src or name not in src:
            bad.append('an empty project directory fell back to %r, not the '
                       'promoted run' % (src,))
        elif got.get('epochs') != '500':
            bad.append('the promoted recipe came back wrong: %r'
                       % (got.get('epochs'),))
        # ...and a run in the project directory does not take the slot by
        # being newer: the promoted run reached 0.9, and a fresh run that
        # reached 0.5 is a worse recipe however recent it is.
        newer = os.path.join(tmp, 'runs', 'classify', 'dog-bin', 'dogbin_zz_newer')
        os.makedirs(os.path.join(newer, 'weights'))
        open(os.path.join(newer, 'weights', 'best.pt'), 'w').close()
        with open(os.path.join(newer, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/accuracy_top1\n1,0.5\n')
        with open(os.path.join(newer, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 42\nname: dogbin_zz_newer\n')
        got, src, _ = tm.last_args('dogbin')
        if not src or name not in src:
            bad.append('a newer run that scored 0.5 took the recipe from the '
                       'promoted run that scored 0.9: %r' % (src,))
        # NOR BY SCORING BETTER (2026-11-22: the recipe is pinned to the
        # promoted run). A higher number in a run's own results.csv is on its
        # own val set; the promoted model is a judgement in best_models.json,
        # and "train again" means train the way THAT was trained.
        with open(os.path.join(newer, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/accuracy_top1\n1,0.95\n')
        got, src, label = tm.last_args('dogbin')
        if not src or name not in src:
            bad.append('a run that out-scored the promoted model on its own '
                       'val set took the recipe from it: %r' % (src,))
        elif label != 'the promoted run':
            bad.append('the promoted recipe is labelled %r' % (label,))
    finally:
        if old_root is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_root
        shutil.rmtree(tmp, ignore_errors=True)


def comet_checks(bad, tm):
    """A run from the page reaches Comet, in the project everything tracks.

    The old runs logged because a person's shell had the key exported; the
    train page's job runner starts clean, comet_ml found no key, and the
    Comet callback declined SILENTLY -- a training that looked fine
    everywhere except the one place metrics are compared.
    """
    import tempfile
    tmp = tempfile.mkdtemp(prefix='adv_tm_comet_')
    fx = os.path.join(tmp, 'fixture.env')
    with open(fx, 'w') as fh:
        fh.write('# a comment\n'
                 'COMET_API_KEY="fixture-value"\n'
                 'COMET_WORKSPACE=fixture-ws\n'
                 'SECRET_ACCESS_KEY=must-not-load\n'
                 'BROKEN LINE\n')
    kept = {k: os.environ.pop(k, None)
            for k in ('COMET_API_KEY', 'COMET_WORKSPACE',
                      'SECRET_ACCESS_KEY')}
    try:
        got = tm.comet_env(fx)
        if sorted(got) != ['COMET_API_KEY', 'COMET_WORKSPACE']:
            bad.append('comet_env loaded %r -- only COMET_* variables '
                       'belong in the process, the same file holds S3 '
                       'credentials' % (got,))
        if os.environ.get('COMET_API_KEY') != 'fixture-value':
            bad.append('the key did not arrive, or kept its quotes: %r'
                       % (os.environ.get('COMET_API_KEY') is not None,))
        if os.environ.get('SECRET_ACCESS_KEY') == 'must-not-load':
            bad.append('comet_env leaked a NON-Comet secret into the '
                       'environment')
        os.environ['COMET_API_KEY'] = 'from-the-shell'
        again = tm.comet_env(fx)
        if os.environ['COMET_API_KEY'] != 'from-the-shell' \
                or 'COMET_API_KEY' in again:
            bad.append('comet_env overrides a key the shell exported')
        if tm.comet_env(os.path.join(tmp, 'nope.env')) != []:
            bad.append('a missing env file is not quietly empty')
    finally:
        for k, v in kept.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)

    # ...and launch actually calls it, before ultralytics loads. A helper
    # nobody calls is the bug wearing a fix's name.
    src = open(os.path.join(REPO, 'tools', 'detect',
                            'train_model.py')).read()
    body = src[src.index('def launch('):src.index('def main(')]
    if 'comet_env()' not in body:
        bad.append('launch() never loads the Comet key, so a run from the '
                   'page trains to completion with no experiment')
    elif body.index('comet_env()') > body.index('from ultralytics import'):
        bad.append('the key is loaded after ultralytics, whose Comet '
                   'callback reads the environment')

    # ONE SPELLING PER PROJECT. train_model alone said leash_models; the
    # promoted run, best_models.json and gate_store all say leash-models --
    # so a new leash run inherited from a three-class run and logged to a
    # Comet project nobody tracks.
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    import gate_store
    with open(os.path.join(REPO, 'data', 'best_models.json')) as fh:
        tracked = set(json.load(fh)['projects'])
    for family, stage in (('dogbin', 'gate'), ('leash', 'leash')):
        ours = tm.PROJECTS[family]['project']
        theirs = gate_store.STAGES[stage]['project']
        if ours != theirs:
            bad.append('%s is %r to the trainer and %r to the sweep '
                       '-- two projects for one model' % (family, ours,
                                                          theirs))
        if ours not in tracked:
            bad.append('the trainer sends %s runs to %r, a project '
                       'best_models.json does not track' % (family, ours))


# ── the recipes of the promoted models ─────────────────────────────────────
# Every check below runs inside a FIXTURE: a temporary training root and a
# temporary best_models.json (tm.REGISTRY), so what is graded is the rule,
# not whatever happens to be promoted today -- and nothing here can read,
# let alone write, a real run.

FX_RECIPE = {'framing': 'pad050', 'res': 224, 'unfreeze': 2, 'epochs': 9,
             'batch': 8, 'lr_head': 0.002, 'lr_backbone': 3e-05,
             'layer_decay': 0.7, 'wd': 0.04, 'warmup_epochs': 0.5,
             'clip': 2.0, 'head_dropout': 0.2, 'seed': 7, 'cpu_amp': False,
             'limit': 0}

FAKE_VIT_PY = ('#!/bin/sh\n'
               'echo "PROGRESS 1 2 fixture epoch"\n'
               'echo "ARGV $*"\n'
               'echo "LD=${LD_LIBRARY_PATH-unset}"\n'
               'exit 3\n')


class Fixture:
    """A training root and a registry, pointed at by one train_model module
    (the real one, or a mutant) for as long as the `with` lasts."""

    def __init__(self, tm):
        self.tm = tm
        self.tmp = tempfile.mkdtemp(prefix='adv_tm_recipe_')
        self.root = os.path.join(self.tmp, 'root')
        r = self.root
        det = os.path.join(r, 'runs', 'detect', 'dogdetection')
        # the promoted detector run, which scored WORSE on its own val set
        # than a later run did -- and is still the recipe
        self._run(det, 'promo_run', 'epochs: 25\nlr0: 0.002\nmodel: %s\n'
                  % os.path.join(r, 'elsewhere', 'weights', 'best.pt'),
                  'metrics/mAP50-95(B)', '0.40', mtime=1)
        self._run(det, 'better_run', 'epochs: 300\nlr0: 0.01\n',
                  'metrics/mAP50-95(B)', '0.60')
        self.promo_pt = os.path.join(r, 'promoted_detector.pt')
        with open(self.promo_pt, 'wb') as fh:
            fh.write(b'the promoted detector, in a fixture')
        gate = os.path.join(r, 'runs', 'classify', 'dog-bin')
        self._run(gate, 'gate_run', 'epochs: 500\nmodel: yolo26x-cls.pt\n',
                  'metrics/accuracy_top1', '0.9')
        os.makedirs(os.path.join(gate, 'gate_run', 'weights'))
        open(os.path.join(gate, 'gate_run', 'weights', 'best.pt'),
             'w').close()
        # the promoted ViT model's directory; args and recipe DISAGREE on
        # lr_head, and the recipe is the one that trained it
        self.vit = os.path.join(r, 'leash-models', 'fixture_vit')
        os.makedirs(self.vit)
        args = dict(FX_RECIPE, lr_head=0.5, stop_at=3, final=True,
                    device='cuda', workers=3)
        with open(os.path.join(self.vit, 'summary.json'), 'w') as fh:
            json.dump({'recipe': FX_RECIPE, 'args': args, 'stop_at': 3,
                       'model_id': 'facebook/dinov3-fixture',
                       'transformers': '0.fixture'}, fh)
        for name, pad in (('leash_fx', True), ('leash_nopad', False)):
            d = os.path.join(r, name)
            os.makedirs(os.path.join(d, 'train', 'leashed'))
            os.makedirs(os.path.join(d, 'bundle'))
            if pad:
                os.makedirs(os.path.join(d, 'pad050', 'train', 'leashed'))
            with open(os.path.join(d, 'bundle', 'manifest.json'), 'w') as fh:
                json.dump({'family': 'leash', 'counts': {'total': 0}}, fh)
        self.trainer = os.path.join(self.tmp, 'train_leash_vit.py')
        with open(self.trainer, 'w') as fh:
            fh.write('# the ViT trainer, as far as the launcher can tell\n')
        self.fakepy = os.path.join(self.tmp, 'fake_vit_python')
        with open(self.fakepy, 'w') as fh:
            fh.write(FAKE_VIT_PY)
        os.chmod(self.fakepy, 0o755)
        self.registry = os.path.join(self.tmp, 'best_models.json')
        self.write_registry()

    @staticmethod
    def _run(proj, name, args, col, value, mtime=None):
        run = os.path.join(proj, name)
        os.makedirs(run)
        with open(os.path.join(run, 'args.yaml'), 'w') as fh:
            fh.write(args)
        with open(os.path.join(run, 'results.csv'), 'w') as fh:
            fh.write('epoch,%s\n1,%s\n' % (col, value))
        if mtime:
            os.utime(os.path.join(run, 'args.yaml'), (mtime, mtime))

    def write_registry(self, det=None, gate=None, leash=None):
        doc = {'projects': {
            'dogdetection': {'best': det if det is not None else {
                'run': 'promo_run', 'weights': self.promo_pt}},
            # absolute, so a mutant -- whose REPO is a temp dir -- resolves
            # it exactly as the real module does
            'dog-bin': {'best': gate if gate is not None else {
                'run': 'gate_run',
                'weights': os.path.join(self.root, 'runs', 'classify',
                                        'dog-bin', 'gate_run', 'weights',
                                        'best.pt')}},
            'leash-models': {'best': leash if leash is not None else {
                'run': 'fixture_vit', 'trainer': 'vit',
                'vit_model': 'leash-models/fixture_vit',
                'dataset': 'leash_fx'}}}}
        with open(self.registry, 'w') as fh:
            json.dump(doc, fh)

    def env(self, **extra):
        return dict(os.environ, TRAINING_ROOT=self.root,
                    VIT_PYTHON=self.fakepy, **extra)

    def __enter__(self):
        self.saved = {k: os.environ.get(k)
                      for k in ('TRAINING_ROOT', 'VIT_PYTHON')}
        os.environ['TRAINING_ROOT'] = self.root
        os.environ['VIT_PYTHON'] = self.fakepy
        self.saved_mod = (self.tm.REGISTRY, self.tm.VIT_TRAINER)
        self.tm.REGISTRY, self.tm.VIT_TRAINER = self.registry, self.trainer
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tm.REGISTRY, self.tm.VIT_TRAINER = self.saved_mod
        shutil.rmtree(self.tmp, ignore_errors=True)
        return False

    def probe(self, py, body, **env):
        """Run `body` in `py` against THIS module's source (a mutant's, when
        the module is one), inside the fixture. The last JSON line wins."""
        code = ('import importlib.util, json, sys\n'
                'sys.path.insert(0, %r)\n'
                'spec = importlib.util.spec_from_file_location('
                '"train_model", %r)\n'
                't = importlib.util.module_from_spec(spec)\n'
                'sys.modules["train_model"] = t\n'
                'spec.loader.exec_module(t)\n'
                't.REGISTRY, t.VIT_TRAINER = %r, %r\n'
                % (DETECT, self.tm.__file__, self.registry, self.trainer)
                ) + body
        return subprocess.run([py, '-c', code], capture_output=True,
                              text=True, timeout=300, env=self.env(**env))


def _quiet():
    """An in-process dry run prints its plan; the checks read the return."""
    import contextlib
    import io
    return contextlib.redirect_stdout(io.StringIO())


def _last_json(out):
    for line in reversed((out.stdout or '').splitlines()):
        if line.startswith(('{', '[')):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def c_recipe_pin(tm, py):
    """r1 the promoted run's recipe, over a better-scoring run."""
    bad = []
    with Fixture(tm) as fx:
        got, src, label = tm.last_args('dogdet')
        if not src or 'promo_run' not in src:
            bad.append('the recipe came from %r, not the promoted run that '
                       'best_models.json names' % (src,))
        elif got.get('epochs') != '25':
            bad.append('the promoted recipe read back wrong: %r' % (got,))
        if tm.inherited_why(label, src) != 'promoted run':
            bad.append('the form would say the recipe came from %r'
                       % (tm.inherited_why(label, src),))
        # a registry naming a run that is not here: the best score decides,
        # and the form says that is what happened
        fx.write_registry(det={'run': 'not_on_this_machine',
                               'weights': 'data/engines/nowhere.pt'})
        got, src, label = tm.last_args('dogdet')
        if not src or 'better_run' not in src:
            bad.append('with no promoted run here the recipe came from %r, '
                       'not the best-scoring run' % (src,))
        if tm.inherited_why(label, src) != \
                'best-scoring run (no promoted run found)':
            bad.append('the fallback is labelled %r'
                       % (tm.inherited_why(label, src),))
        # ...and the form carries it (needs ultralytics, for the tables)
        if py:
            fx.write_registry()
            out = fx.probe(py, 'print(json.dumps(t.show_defaults("dogdet")))')
            doc = _last_json(out) or {}
            if doc.get('inherited_why') != 'promoted run' or \
                    'promo_run' not in str(doc.get('inherited_from')):
                bad.append('--show-defaults says %r / %r'
                           % (doc.get('inherited_from'),
                              doc.get('inherited_why') or
                              (out.stderr or '')[-200:]))
            shown = {f['key']: f['value'] for f in doc.get('fields', ())}
            if shown.get('epochs') != 25:
                bad.append('the form offers epochs %r, not the promoted '
                           "run's 25" % (shown.get('epochs'),))
    return bad


def c_detector_start(tm, py):
    """r2 the detector starts from the promoted checkpoint."""
    bad = []
    with Fixture(tm) as fx:
        path, why, kind = tm.start_weights('dogdet')
        if path != fx.promo_pt or kind != 'promoted':
            bad.append('the detector starts from %r (%s), not the promoted '
                       'checkpoint -- a fine-tune recipe on COCO weights'
                       % (path, kind))
        if py:
            out = fx.probe(py, 'print(json.dumps(t.show_defaults("dogdet")))')
            doc = _last_json(out) or {}
            if doc.get('weights') != fx.promo_pt:
                bad.append('--show-defaults reports %r as the start, so the '
                           "page's tooltip names a checkpoint the run will "
                           'not use (%s)' % (doc.get('weights'),
                                             (out.stderr or '')[-200:]))
        # the promoted .pt is not on this machine: the old start, said so
        fx.write_registry(det={'run': 'promo_run',
                               'weights': os.path.join(fx.root, 'gone.pt')})
        path, why, kind = tm.start_weights('dogdet')
        if path != 'yolo26x.pt' or 'not on this machine' not in why:
            bad.append('a missing promoted checkpoint gave %r (%r)'
                       % (path, why))
        # the registry's ENGINE is not a checkpoint to train from
        fx.write_registry(det={'run': 'promo_run',
                               'weights': fx.promo_pt[:-3] + '.engine'})
        if tm.start_weights('dogdet')[2] == 'promoted':
            bad.append('a non-.pt promoted file was taken as the start')
        bad += _relative_promoted_start(tm, fx)
        fx.write_registry()
        bad += _launch_start(tm, py, fx)
    return bad


def _relative_promoted_start(tm, fx):
    """The REAL registry entry is relative -- data/engines/<x>.pt, against
    the repo -- and the training root holding a file of the same name must
    not be what is used: resolved there, the real entry is "not on this
    machine" and the detector fine-tunes from COCO."""
    bad = []
    rel = os.path.join('data', 'engines', 'fx_dogdet.pt')
    want = os.path.join(fx.tmp, rel)
    for base, body in ((fx.tmp, b'the promoted detector, by the repo'),
                       (fx.root, b'a same-named file under the root')):
        os.makedirs(os.path.dirname(os.path.join(base, rel)), exist_ok=True)
        with open(os.path.join(base, rel), 'wb') as fh:
            fh.write(body)
    saved = tm.REPO
    tm.REPO = fx.tmp                      # read at call time
    try:
        fx.write_registry(det={'run': 'promo_run', 'weights': rel})
        path, _why, kind = tm.start_weights('dogdet')
        if path != want or kind != 'promoted':
            bad.append('the relative best.weights %s resolved to %r (%s), '
                       'not the repo\'s %s' % (rel, path, kind, want))
    finally:
        tm.REPO = saved
    return bad


def _launch_start(tm, py, fx):
    """What launch() hands YOLO(), not only what the form says: a dry run of
    a detector run with no weights picked plans the promoted checkpoint."""
    if not py:
        return []
    ds = os.path.join(fx.root, 'dogdet_fx')
    os.makedirs(os.path.join(ds, 'bundle'))
    with open(os.path.join(ds, 'dataset.yaml'), 'w') as fh:
        fh.write('path: .\ntrain: images/train\nval: images/val\n'
                 'names: {0: dog}\n')
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogdet', 'counts': {'total': 0}}, fh)
    out = fx.probe(py, 'import contextlib, io\n'
                       'with contextlib.redirect_stdout(io.StringIO()):\n'
                       '    got = t.launch("dogdet", "dogdet_fx", name="drun",'
                       ' dry_run=True)\n'
                       'print(json.dumps({"weights": got.get("weights")}))\n')
    got = (_last_json(out) or {}).get('weights')
    if got != fx.promo_pt:
        return ['a detector dry run plans weights %r, not the promoted '
                'checkpoint %s -- the form and the run disagree (%s)'
                % (got, fx.promo_pt, (out.stderr or '')[-200:])]
    return []


def c_gate_start(tm, py):
    """r3 the dog-bin gate keeps its base network."""
    bad = []
    with Fixture(tm):
        path, _why, kind = tm.start_weights('dogbin')
        if path != 'yolo26x-cls.pt' or kind == 'promoted':
            bad.append('the gate starts from %r (%s): 500 epochs at lr0 0.01 '
                       'on top of the promoted gate is not its recipe'
                       % (path, kind))
    return bad


def c_pretrained(tm, py):
    """r4 pretrained=<path> refused."""
    bad = []
    # ultralytics' shape, without ultralytics: pretrained is NOT a bool key
    tables = {'defaults': {'pretrained': True, 'epochs': 100, 'imgsz': 640},
              'bool': set(), 'int': {'epochs', 'imgsz'}, 'float': set(),
              'fraction': set()}
    with Fixture(tm):
        for ok, want in (('true', True), ('False', False), (True, True)):
            try:
                if tm._coerce('pretrained', ok, tables) is not want:
                    bad.append('pretrained=%r is not %r' % (ok, want))
            except ValueError as e:
                bad.append('pretrained=%r refused: %s' % (ok, e))
        _p, _w, _s, got = tm.resolve(
            'dogbin', {'pretrained': '/runs/x/weights/best.pt'}, tables)
        if not got:
            bad.append('pretrained=<a path> was accepted, and it trains from '
                       'RANDOM INIT (coerced to False)')
        elif 'weights' not in got[0]:
            bad.append('the refusal does not point at the weights selector: '
                       '%s' % (got[0],))
    return bad


def c_vit_form(tm, py):
    """r5 the leash form is the promoted ViT model's recipe."""
    bad = []
    with Fixture(tm) as fx:
        if tm.trainer_of('leash') != 'vit':
            bad.append('a promoted ViT leash model leaves the trainer at %r'
                       % (tm.trainer_of('leash'),))
        doc = tm.show_defaults('leash')
        if doc.get('trainer') != 'vit':
            bad.append('the leash form is not the ViT one: %r'
                       % (doc.get('trainer'),))
        if not str(doc.get('inherited_from')).startswith(fx.vit):
            bad.append('the recipe came from %r, not the promoted model'
                       % (doc.get('inherited_from'),))
        want = {k: FX_RECIPE[k] for k, _t, _w in tm.VIT_FIELDS
                if k in FX_RECIPE}
        want['stop_at'] = 3
        shown = {f.get('key'): f for f in doc.get('fields', ())}
        if set(shown) != set(want):
            bad.append('the form offers %r, the recipe is %r'
                       % (sorted(shown), sorted(want)))
        for k, v in want.items():
            if k in shown and shown[k].get('value') != v:
                bad.append('%s is %r on the form, %r in the promoted '
                           "model's recipe" % (k, shown[k].get('value'), v))
        for f in shown.values():
            for need in ('key', 'value', 'default', 'from', 'type', 'why'):
                if need not in f:
                    bad.append('the %s field has no %r' % (f.get('key'),
                                                           need))
            if f.get('type') not in ('bool', 'int', 'float', 'fraction',
                                     'text'):
                bad.append('%s has no type the page draws: %r'
                           % (f.get('key'), f.get('type')))
        if 'inherited_why' not in doc or 'weights' not in doc:
            bad.append('the ViT form lacks inherited_why / weights')
        # a promoted model the YOLO trainer made keeps the YOLO form
        fx.write_registry(leash={'run': 'x', 'weights': 'a/weights/best.pt'})
        if tm.trainer_of('leash') != 'yolo':
            bad.append('a YOLO-promoted leash model is trained by %r'
                       % (tm.trainer_of('leash'),))
    return bad


def c_vit_refusals(tm, py):
    """r6 what the ViT recipe cannot train is refused by name."""
    bad = []
    with Fixture(tm):
        for over, why in (({'framing': 'orig'}, 'a framing the dataset has '
                           'no crops for'),
                          ({'stop_at': 10}, 'stop_at past the schedule'),
                          ({'imgsz': 640}, 'a YOLO key'),
                          ({'epochs': 'lots'}, 'a number that is not one'),
                          ({'head_dropout': 1.5}, 'a fraction above 1')):
            _p, _w, _s, got = tm.resolve_vit(over)
            if not got:
                bad.append('%r was accepted (%s)' % (over, why))
        p, w, _s, got = tm.resolve_vit({'batch': '4', 'lr_head': '0.01'})
        if got or p.get('batch') != 4 or w.get('batch') != 'you':
            bad.append('a valid edit came back %r %r %r' % (got, p, w))
    return bad


def c_vit_launch(tm, py):
    """r7 the ViT run is vit_python train_leash_vit.py, streamed, rc kept."""
    bad = []
    with Fixture(tm) as fx:
        with _quiet():
            got = tm.launch('leash', 'leash_fx', overrides={'batch': 4},
                            name='vrun', by='guard', dry_run=True)
        argv = got.get('argv') or []
        if argv[:2] != [fx.fakepy, fx.trainer]:
            bad.append('the ViT run is launched as %r, not vit_python '
                       'train_leash_vit.py' % (argv[:2],))
        want_out = os.path.join(fx.root, 'runs', 'vit', 'leash-models',
                                'vrun')
        flags = dict(zip(argv[2::2], argv[3::2]))
        if flags.get('--out') != want_out:
            bad.append('the run is written to %r, not under runs/vit/'
                       % (flags.get('--out'),))
        if flags.get('--dataset') != os.path.join(fx.root, 'leash_fx'):
            bad.append('the trainer is pointed at %r' % (flags.get(
                '--dataset'),))
        try:
            sent = json.loads(flags.get('--params-json') or '')
        except ValueError:
            sent = {}
        if sent.get('batch') != 4 or sent.get('lr_head') != 0.002:
            bad.append('the trainer is handed %r, not the recipe with the '
                       'edit on top' % (sent,))
        if flags.get('--by') != 'guard':
            bad.append('the trainer is not told who started it')
        # the real thing, end to end, with a stand-in interpreter
        out = fx.probe(sys.executable,
                       'rc = t.main(["--family", "leash", "--dataset", '
                       '"leash_fx", "--name", "vlive", "--by", "guard"])\n'
                       'sys.exit(rc)\n', LD_LIBRARY_PATH='/fixture/lib')
        said = out.stdout or ''
        if out.returncode != 3:
            bad.append('the trainer exited 3 and the launcher exited %d -- '
                       'a failed run reads as a finished one (%s)'
                       % (out.returncode, (out.stderr or '')[-200:]))
        if 'PROGRESS 1 2 fixture epoch' not in said:
            bad.append("the trainer's PROGRESS lines never reached the "
                       "launcher's output, so the page draws no bar")
        if 'ARGV %s --dataset' % (fx.trainer,) not in said:
            bad.append('the stand-in interpreter was not run with the '
                       'trainer: %r' % (said[-300:],))
        if 'LD=unset' not in said:
            bad.append('LD_LIBRARY_PATH reached vit_python')
        # a vit_python that is not there: refused by name, nothing run.
        # ($VIT_PYTHON wins over the config, so this is the env's own way of
        # having none: unset, the real config's interpreter would answer.)
        env_py = os.environ['VIT_PYTHON']
        os.environ['VIT_PYTHON'] = os.path.join(fx.tmp, 'no_such_python')
        try:
            try:
                with _quiet():
                    tm.launch('leash', 'leash_fx', dry_run=True)
                bad.append('a ViT run was planned with no vit_python')
            except SystemExit as e:
                if 'vit_python' not in str(e):
                    bad.append('no vit_python refused as %s' % (e,))
        finally:
            os.environ['VIT_PYTHON'] = env_py
        # the launcher's OWN refusals, before a job's child would: a
        # dataset with no pad050 crops, and a run directory already there
        for name, args, want in (
                ('no pad050', ('leash', 'leash_nopad'), 'rebuild the dataset'),
                ('an existing run', ('leash', 'leash_fx'), 'already exists')):
            if name == 'an existing run':
                os.makedirs(os.path.join(fx.root, 'runs', 'vit',
                                         'leash-models', 'vthere'))
            try:
                with _quiet():
                    tm.launch(*args, name='vthere', dry_run=True)
                bad.append('a ViT launch onto %s was planned' % (name,))
            except SystemExit as e:
                if want not in str(e):
                    bad.append('a ViT launch onto %s refused as %s'
                               % (name, e))
        # vit_python from the dashboard config, as the live page has it: no
        # $VIT_PYTHON in that process at all
        cfg = tm.bd._cfg
        os.environ.pop('VIT_PYTHON', None)
        tm.bd._cfg = lambda key: fx.fakepy if key == 'vit_python' \
            else cfg(key)
        try:
            got = tm.vit_argv('/d', '/o', {})[0]
            if got != fx.fakepy:
                bad.append('vit_python from the config gave %r' % (got,))
        except SystemExit as e:
            bad.append('vit_python in the config is not read: %s' % (e,))
        finally:
            tm.bd._cfg = cfg
            os.environ['VIT_PYTHON'] = env_py
    return bad


def c_trainer_yolo(tm, py):
    """r11 a YOLO leash run stays possible from the CLI (--trainer yolo):
    its recipe from the YOLO project -- never a ViT run's args.yaml -- and
    no pad050 asked of its dataset."""
    bad = []
    with Fixture(tm) as fx:
        vrun = os.path.join(fx.root, 'runs', 'vit', 'leash-models', 'vrun')
        os.makedirs(vrun)
        with open(os.path.join(vrun, 'args.yaml'), 'w') as fh:
            fh.write('framing: "pad050"\nepochs: 12\nstop_at: 4\n'
                     'trainer: "vit"\n')
        with open(os.path.join(vrun, 'results.csv'), 'w') as fh:
            fh.write('epoch,train_loss,lr\n1,0.3,0.001\n')
        Fixture._run(os.path.join(fx.root, 'runs', 'classify',
                                  'leash-models'), 'yolo_leash',
                     'epochs: 77\nimgsz: 640\nmodel: yolo26x-cls.pt\n',
                     'metrics/accuracy_top1', '0.8')
        _got, src, _label = tm.last_args('leash')
        if 'yolo_leash' not in str(src):
            bad.append('a YOLO leash recipe came from %r, not the YOLO '
                       'project\'s best run' % (src,))
        if not py:
            return bad
        out = fx.probe(py, 't.main(["--family", "leash", "--trainer", '
                           '"yolo", "--show-defaults"])\n')
        doc = json.loads(out.stdout or '{}') if out.returncode == 0 else {}
        if doc.get('trainer') != 'yolo' or \
                'yolo_leash' not in str(doc.get('inherited_from')):
            bad.append('--trainer yolo --show-defaults drew %r from %r (%s)'
                       % (doc.get('trainer'), doc.get('inherited_from'),
                          (out.stderr or '')[-200:]))
        out = fx.probe(py, 'sys.exit(t.main(["--family", "leash", '
                           '"--trainer", "yolo", "--dataset", "leash_nopad",'
                           ' "--name", "yrun", "--dry-run"]))\n')
        if out.returncode != 0 or 'nothing was started' not in out.stdout:
            bad.append('a YOLO leash dry run on a dataset with no pad050 '
                       'was refused: rc %d %s'
                       % (out.returncode, (out.stderr or '')[-200:]))
    return bad


def c_registry_broken(tm, py):
    """r12 a best_models.json that will not parse stops everything; a
    missing one is "nothing promoted"."""
    bad = []
    with Fixture(tm) as fx:
        with open(fx.registry, 'w') as fh:
            fh.write('{"projects": {"leash-models": {"best": {"trainer": ')
        for what, fn in (('the leash trainer',
                          lambda: tm.trainer_of('leash')),
                         ('the detector start',
                          lambda: tm.start_weights('dogdet')),
                         ('the leash form', lambda: tm.show_defaults('leash'))):
            try:
                got = fn()
                bad.append('a truncated best_models.json gave %s as %r'
                           % (what, got if not isinstance(got, dict)
                              else got.get('trainer')))
            except SystemExit as e:
                if 'best_models.json' not in str(e):
                    bad.append('%s refused without naming the file: %s'
                               % (what, e))
        os.remove(fx.registry)
        try:
            if tm.trainer_of('leash') != 'yolo' or \
                    tm.start_weights('dogdet')[2] == 'promoted':
                bad.append('no best_models.json at all still promoted '
                           'something')
        except SystemExit as e:
            bad.append('a missing best_models.json is refused: %s' % (e,))
    return bad


def c_vit_resume(tm, py):
    """r8 a ViT run is never resumable."""
    bad = []
    with Fixture(tm) as fx:
        vrun = os.path.join(fx.root, 'runs', 'vit', 'leash-models', 'vrun')
        # dressed as a resumable YOLO run, which is exactly the trap
        os.makedirs(os.path.join(vrun, 'weights'))
        open(os.path.join(vrun, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(vrun, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 12\n')
        with open(os.path.join(vrun, 'results.csv'), 'w') as fh:
            fh.write('epoch,train_loss\n1,0.3\n')
        if tm.resumable('leash', 'vrun'):
            bad.append('a ViT run is offered as resumable')
        if 'cannot be resumed' not in (tm.resume_refusal('leash', 'vrun')
                                       or ''):
            bad.append('no reason is given for not resuming a ViT run: %r'
                       % (tm.resume_refusal('leash', 'vrun'),))
        try:
            tm.resume('leash', 'vrun')
            bad.append('a ViT run was resumed')
        except SystemExit as e:
            if 'ViT runs cannot be resumed' not in str(e):
                bad.append('a ViT resume refused for the wrong reason: %s'
                           % (e,))
        # a stopped YOLO leash run is still its own thing, and resumable
        yrun = os.path.join(fx.root, 'runs', 'classify', 'leash-models',
                            'yrun')
        os.makedirs(os.path.join(yrun, 'weights'))
        open(os.path.join(yrun, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(yrun, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\n')
        if not tm.resumable('leash', 'yrun'):
            bad.append('a stopped YOLO leash run is no longer resumable '
                       'once the page trains the ViT')
        if tm.run_dir('leash', 'vrun') != vrun or \
                tm.run_dir('leash', 'yrun') != yrun:
            bad.append('run_dir does not find both kinds of leash run')
    return bad


def c_vit_weights(tm, py):
    """r9 --weights refused for the ViT trainer."""
    bad = []
    with Fixture(tm):
        try:
            with _quiet():
                tm.launch('leash', 'leash_fx', weights='yolo26x-cls.pt',
                          dry_run=True)
            bad.append('the ViT trainer took --weights it cannot use')
        except SystemExit as e:
            if 'not taken by the ViT trainer' not in str(e):
                bad.append('--weights refused for the wrong reason: %s'
                           % (e,))
    return bad


def c_vit_dataset(tm, py):
    """r10 no pad050/ crops, no ViT run."""
    bad = []
    with Fixture(tm):
        try:
            tm.find_dataset('leash', 'leash_nopad')
            bad.append('a leash dataset with no pad050 crops was accepted '
                       'for the ViT trainer')
        except SystemExit as e:
            if 'rebuild the dataset: it has no pad050 crops' not in str(e):
                bad.append('a dataset with no pad050 crops was refused for '
                           'the wrong reason: %s' % (e,))
        try:
            tm.find_dataset('leash', 'leash_fx')
            tm.find_dataset('leash', 'leash_nopad', trainer='yolo')
        except SystemExit as e:
            bad.append('a usable dataset was refused: %s' % (e,))
    return bad


RECIPE_CHECKS = [
    ('r1 recipe pinned to the promoted run', c_recipe_pin),
    ('r2 detector starts from the promoted checkpoint', c_detector_start),
    ('r3 dog-bin keeps yolo26x-cls.pt', c_gate_start),
    ('r4 pretrained=<path> refused', c_pretrained),
    ('r5 leash form = the promoted ViT recipe', c_vit_form),
    ('r6 the ViT recipe refuses what it cannot train', c_vit_refusals),
    ('r7 ViT launch: vit_python + train_leash_vit.py, streamed, rc kept',
     c_vit_launch),
    ('r8 ViT runs are never resumed', c_vit_resume),
    ('r9 --weights refused for the ViT trainer', c_vit_weights),
    ('r10 no pad050 crops, no ViT run', c_vit_dataset),
    ('r11 a YOLO leash run from the CLI: --trainer yolo', c_trainer_yolo),
    ('r12 a broken best_models.json refused, a missing one is none',
     c_registry_broken),
]


class AnchorGone(Exception):
    pass


def _mutant_module(old, new, tmps):
    """A copy of train_model.py with one guard broken, loaded as a module.
    Mirrors tools/detect/ in a temp dir so its REPO is never the repo."""
    with open(os.path.join(DETECT, 'train_model.py')) as fh:
        src = fh.read()
    if src.count(old) != 1:
        raise AnchorGone('%r found %d times' % (old[:60], src.count(old)))
    base = tempfile.mkdtemp(prefix='adv_tm_mut_')
    tmps.append(base)
    d = os.path.join(base, 'tools', 'detect')
    os.makedirs(d)
    path = os.path.join(d, 'train_model.py')
    with open(path, 'w') as fh:
        fh.write(src.replace(old, new))
    import importlib.util
    before = list(sys.path)
    spec = importlib.util.spec_from_file_location('train_model_mutant', path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = before          # it put its own dir first
    return mod


RECIPE_MUTANTS = [
    ('the best score competing with the promoted run again',
     "    if promoted:\n        out = _read_args(promoted)\n        if out:\n"
     "            return out, promoted, 'the promoted run'\n", '',
     c_recipe_pin),
    ('the promoted run looked up by its weights only',
     "        tries.append(os.path.join(runs_root(family, 'yolo'), run))",
     '        pass', c_recipe_pin),
    ('the detector starting from yolo26x.pt again',
     "    if spec.get('start') == 'promoted':", '    if False:',
     c_detector_start),
    ("show_defaults reporting the family's base name as the start",
     "    model, model_from, kind = start_weights(family)\n"
     "    out = {'family': family, 'trainer': 'yolo',",
     "    model, model_from, kind = (_inherited_weights(family) or "
     "PROJECTS[family]['weights']), '', ''\n"
     "    out = {'family': family, 'trainer': 'yolo',",
     c_detector_start),
    ('the gate starting from the promoted gate',
     "    'dogbin': {'task': 'classify', 'project': 'dog-bin',\n"
     "               'weights': 'yolo26x-cls.pt'},",
     "    'dogbin': {'task': 'classify', 'project': 'dog-bin',\n"
     "               'weights': 'yolo26x-cls.pt', 'start': 'promoted'},",
     c_gate_start),
    ('pretrained coerced by its default type again',
     "    if key == 'pretrained':", '    if False:', c_pretrained),
    ('the ViT recipe read from args, not recipe',
     "    raw.update(summary.get('recipe') or {})\n", '', c_vit_form),
    ('show_defaults not dispatching to the ViT form',
     "    if _trainer(family, trainer) == 'vit':\n"
     "        return show_defaults_vit()",
     "    if False:\n        return show_defaults_vit()", c_vit_form),
    ('any framing accepted',
     "        if key == 'framing' and text != VIT_FRAMING:",
     '        if False:', c_vit_refusals),
    ('stop_at past the schedule accepted',
     "    if not bad and params['stop_at'] > params['epochs']:",
     '    if False:', c_vit_refusals),
    ('the ViT trainer run under this interpreter',
     '    return [vit_python(), VIT_TRAINER,',
     '    return [sys.executable, VIT_TRAINER,', c_vit_launch),
    ("the child's exit status dropped",
     "    return int((got or {}).get('rc') or 0)", '    return 0',
     c_vit_launch),
    ("the child's output captured instead of streamed",
     '    rc = subprocess.call(argv, env=env)',
     '    rc = subprocess.run(argv, env=env, capture_output=True).returncode',
     c_vit_launch),
    ('LD_LIBRARY_PATH passed to vit_python',
     "    env.pop('LD_LIBRARY_PATH', None)\n", '', c_vit_launch),
    ('resumable looking in the page trainer\'s root, as before',
     "    if is_vit_run(family, name):\n        return None\n"
     "    run = os.path.join(runs_root(family, 'yolo'), str(name))",
     '    run = os.path.join(runs_root(family), str(name))', c_vit_resume),
    ('resume() not asking resume_refusal',
     '    why = resume_refusal(family, name)\n    if why:\n'
     '        raise SystemExit(why)\n    last = resumable(family, name)',
     '    last = resumable(family, name)', c_vit_resume),
    ('--weights handed to the ViT trainer',
     "    if weights:\n        raise SystemExit('--weights is not taken",
     "    if False:\n        raise SystemExit('--weights is not taken",
     c_vit_weights),
    ('the pad050 requirement dropped',
     '            not os.path.isdir(os.path.join(path, VIT_FRAMING)):',
     '            False:', c_vit_dataset),
    # the reviews' mutants, each a route the checks above did not reach
    ('A9 a relative best.weights resolved against the training root',
     '            path = rel if os.path.isabs(rel) else os.path.join(REPO, rel)',
     '            path = rel if os.path.isabs(rel) else '
     'os.path.join(bd.training_root(), rel)', c_detector_start),
    ('A1 launch() starting from the old inherited/base weights',
     '        model, model_from, _src = start_weights(family)',
     "        model, model_from = (_inherited_weights(family) or "
     "spec['weights']), 'the old start'", c_detector_start),
    ('A4 launch_vit not asking for pad050',
     "    ds = find_dataset('leash', dataset, trainer='vit')",
     "    ds = find_dataset('leash', dataset, trainer='yolo')", c_vit_launch),
    ('A5 launch_vit onto an existing run directory',
     "    if os.path.exists(out):\n        raise SystemExit('%s already "
     "exists' % (out,))\n    argv = vit_argv",
     "    if False:\n        raise SystemExit('%s already exists' % (out,))"
     "\n    argv = vit_argv", c_vit_launch),
    ('A6 vit_python read from $VIT_PYTHON only',
     "    got = bd._cfg('vit_python')",
     "    got = os.environ.get('VIT_PYTHON')", c_vit_launch),
    ('A2 main() dropping --trainer on the way to launch',
     '                 name=a.name, by=a.by, dry_run=a.dry_run, '
     'trainer=trainer)',
     '                 name=a.name, by=a.by, dry_run=a.dry_run)',
     c_trainer_yolo),
    ('A3 --show-defaults ignoring --trainer',
     '        print(json.dumps(show_defaults(a.family, trainer), indent=1,',
     '        print(json.dumps(show_defaults(a.family), indent=1,',
     c_trainer_yolo),
    ('A7 a YOLO leash launch demanding pad050',
     "    ds = find_dataset(family, dataset, trainer='yolo')",
     '    ds = find_dataset(family, dataset)', c_trainer_yolo),
    ('A8 the recipe fallback walking the page trainer\'s root',
     "    root = runs_root(family, 'yolo')\n    task = PROJECTS[family]"
     "['task']",
     "    root = runs_root(family)\n    task = PROJECTS[family]['task']",
     c_trainer_yolo),
    ('a broken best_models.json read as nothing promoted again',
     "    except (OSError, ValueError) as e:\n        raise SystemExit("
     "'data/best_models.json cannot be read",
     "    except (OSError, ValueError) as e:\n        return {}\n"
     "        raise SystemExit('data/best_models.json cannot be read",
     c_registry_broken),
]


def recipe_checks(bad, tm, py):
    """Each RECIPE_CHECK on the real module, then each guard broken."""
    for name, fn in RECIPE_CHECKS:
        try:
            got = fn(tm, py)
        except BaseException as e:        # noqa: BLE001 - SystemExit too
            got = ['threw %s: %s' % (type(e).__name__, e)]
        for line in got:
            bad.append('%s: %s' % (name, line))
    tmps = []
    try:
        for name, old, new, fn in RECIPE_MUTANTS:
            try:
                mod = _mutant_module(old, new, tmps)
            except AnchorGone as e:
                bad.append('mutant %r: its source text is gone (%s) -- '
                           'update the mutant' % (name, e))
                continue
            try:
                got = fn(mod, py)
            except BaseException as e:    # noqa: BLE001
                got = ['threw %s' % (type(e).__name__,)]
            if not got:
                bad.append('mutant %r: the check still passes -- it proves '
                           'nothing' % (name,))
    finally:
        for d in tmps:
            shutil.rmtree(d, ignore_errors=True)
    return len(RECIPE_CHECKS), len(RECIPE_MUTANTS)


def main():
    bad = []
    try:
        import train_model as tm
    except Exception as e:                # noqa: BLE001
        print('FAIL could not import train_model: %s: %s'
              % (type(e).__name__, e))
        return 1
    for fn in (inherit_checks, dataset_checks, comet_checks,
               promoted_fallback_checks):
        try:
            fn(bad, tm)
        except Exception as e:            # noqa: BLE001
            bad.append('%s threw %s: %s' % (fn.__name__, type(e).__name__, e))
    py = training_python()
    try:
        counts = recipe_checks(bad, tm, py)
    except Exception as e:                # noqa: BLE001
        counts = (0, 0)
        bad.append('the recipe checks threw %s: %s' % (type(e).__name__, e))
    if not py:
        bad.append('no interpreter with ultralytics is configured, so the '
                   'parameter checks did not run at all — set dogbin_python '
                   'in the dashboard config')
    else:
        # a real built dataset to point at, or one made here
        dataset, made = _a_dataset(tm)
        try:
            for fn in (form_checks, batch_checks):
                fn(bad, py)
            unfinished_checks(bad, tm)
            weights_record_checks(bad, tm)
            resume_checks(bad, tm, py)
            for fn in (refusal_checks, bundle_checks):
                fn(bad, py, dataset)
            save_dir_checks(bad, py)
            git_stamp_checks(bad, py)
        except Exception as e:            # noqa: BLE001
            bad.append('a parameter check threw %s: %s'
                       % (type(e).__name__, e))
        finally:
            if made:
                shutil.rmtree(made, ignore_errors=True)
    if bad:
        for b in bad:
            print('FAIL ' + b)
        return 1
    print('a run starts from the promoted run in its project (the '
          'best-scoring one when none is promoted), the detector from the '
          'promoted checkpoint and the leash classifier from the promoted ViT '
          "model's own recipe, every parameter is checked before anything is "
          'launched, a classifier states its own image size, and the run '
          'records what it trained on and what with — even when it falls over '
          '(%d recipe checks, %d mutants caught)' % counts)
    return 0


def _a_dataset(tm):
    """A dogbin dataset to aim the checks at. Prefers a real built one, so
    the checks run against the shape the dashboard actually produces."""
    try:
        root = tm.bd.training_root()
        for name in sorted(os.listdir(root), reverse=True):
            path = os.path.join(root, name)
            man = os.path.join(path, 'bundle', 'manifest.json')
            if not os.path.isfile(man):
                continue
            with open(man) as fh:
                if json.load(fh).get('family') == 'dogbin':
                    return path, None
    except (OSError, ValueError, SystemExit):
        pass
    made = tempfile.mkdtemp(prefix='adv_tm_ds_')
    path = os.path.join(made, 'dogbin_probe')
    for split in ('train', 'val'):
        for klass in ('dog', 'not_dog'):
            os.makedirs(os.path.join(path, split, klass))
    os.makedirs(os.path.join(path, 'bundle'))
    with open(os.path.join(path, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogbin', 'counts': {'total': 0}}, fh)
    return path, made


if __name__ == '__main__':
    sys.exit(main())
