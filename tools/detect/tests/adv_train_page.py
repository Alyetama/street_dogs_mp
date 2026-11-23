#!/usr/bin/env python3
"""The training page: who may reach it, and what a button is allowed to start.

Every control on this page starts work on shared hardware -- minutes of six
drives, or hours of the one GPU -- so the interesting checks are not about
what it draws. They are about who can press it and what the press turns into.

ADMIN ONLY, AND ANSWERED AS A DEAD ADDRESS. A member gets the same empty 404
from /train and from every /api/train/* route that an address which does not
exist gets. A 403 would tell them the page is real and worth asking about
again, and the read-only routes matter as much as the buttons: the overview
names every dataset and every job on the machine.

THE ARGV IS BUILT FROM A LIST. The dataset name comes off a form and ends up
in a command line, so it is checked for being a name rather than a path -- and
the whole command is a list, never a string, so a semicolon is an argument.

WHAT IS DELIBERATELY *NOT* CHECKED HERE. The training parameters. They are
handed to train_model.py as JSON and validated there against ultralytics' own
table, in the environment that has ultralytics. A second list of valid keys in
the dashboard would drift from the first, and the drift would be silent.

Run: python tools/detect/tests/adv_train_page.py
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DASH = os.path.join(REPO, 'tools', 'dashboard')
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
sys.path.insert(0, DASH)


def load_dashboard():
    spec = importlib.util.spec_from_file_location(
        'dashboard', os.path.join(DASH, 'dashboard.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['dashboard'] = mod
    spec.loader.exec_module(mod)
    return mod


def page_checks(bad):
    """What the page module answers, without a server in the way."""
    import train_page as tp
    got = tp.overview()
    if [f['key'] for f in got.get('families', [])] != list(tp.ORDER):
        bad.append('the page does not offer the three models: %r'
                   % ([f['key'] for f in got.get('families', [])],))
    for fam in got['families']:
        for key in ('title', 'what', 'kind', 'base', 'stores'):
            if key not in fam:
                bad.append('%s carries no %r' % (fam.get('key'), key))
        if not fam['stores']:
            bad.append('%s says it reads no annotation store, so the build '
                       'button is a leap of faith' % (fam['key'],))
    # THE HAND-DRAWN BOXES ARE PART OF WHAT A BUILD READS. They are fetched
    # rather than sitting in data/, so they were missing from the line that
    # lists the inputs -- the only labels in this project somebody drew from
    # scratch, invisible next to four ledgers of corrections.
    for fam in got['families']:
        if 'label_studio' not in fam:
            bad.append('%s does not say anything about the Label Studio '
                       'export, so the hand-drawn boxes are invisible in the '
                       'list of what a build reads' % (fam.get('key'),))
    _labelstudio_checks(bad)
    if 'datasets' not in got or 'jobs' not in got or 'lanes' not in got:
        bad.append('the overview is missing a section: %r' % (sorted(got),))
    # NOTHING SECRET IN A JOB ROW. The record holds an argv and could hold an
    # environment; a page shows what it is given.
    blob = json.dumps(got)
    for leak in ('PASSWORD', 'COMET_API_KEY', 'session.key', 'pw_hash'):
        if leak in blob:
            bad.append('the overview carries %r' % (leak,))
    for row in got['jobs']:
        if 'env' in row:
            bad.append('a job row carries its environment')
    html = tp.page_html(account=('', ''))
    for need in ('id="models"', 'id="dataset"', 'id="params"', 'id="jobs"',
                 'id="build"', 'id="train"', '/api/train/overview'):
        if need not in html:
            bad.append('the page has no %r' % (need,))
    if '__ACCT' in html:
        bad.append('the identity strip was never substituted')
    _script_checks(bad, html)
    _overrides_checks(bad, html)
    _selector_checks(bad, html)


def _labelstudio_checks(bad):
    """How much of the export the page reports, in a training root we own.

    One Label Studio project feeds all three models, so a build of any of
    them says how big the last export was -- and the two models that have not
    been built since the export chain landed must not read as having no
    hand-drawn boxes at all, which is the opposite of the truth.
    """
    import train_page as tp
    tmp = tempfile.mkdtemp(prefix='adv_tp_ls_')
    old_root = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        for base in ('dogdet_v2', 'dogbin_v5', 'leash_v2'):
            os.makedirs(os.path.join(tmp, base))
        # A DATASET THAT PREDATES THE EXPORT, and nothing else. The page says
        # the export happens at build time and never invents a number from a
        # build that never had one.
        older = os.path.join(tmp, 'dogdet_v3')
        for split in ('train', 'val'):
            os.makedirs(os.path.join(older, 'images', split))
        open(os.path.join(older, 'dataset.yaml'), 'w').close()
        os.makedirs(os.path.join(older, 'bundle'))
        with open(os.path.join(older, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogdet', 'kind': 'detect', 'built_at': 1,
                       'built_at_iso': 'probe', 'counts': {'total': 1}}, fh)
        blank = {f['key']: f.get('label_studio')
                 for f in tp.overview()['families']}
        if any(blank.values()):
            bad.append('a training root with no builds still claims a Label '
                       'Studio count: %r' % (blank,))
        # one detector build, carrying an export of 5,649 frames
        made = os.path.join(tmp, 'dogdet_20260820_aaaaaa')
        for split in ('train', 'val'):
            os.makedirs(os.path.join(made, 'images', split))
        open(os.path.join(made, 'dataset.yaml'), 'w').close()
        os.makedirs(os.path.join(made, 'bundle'))
        with open(os.path.join(made, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogdet', 'kind': 'detect', 'built_at': 1,
                       'built_at_iso': 'probe', 'counts': {'total': 1},
                       'label_studio': {'counts': {
                           'tasks': 5649, 'boxes': 4322,
                           'classes': {'leashed dog': 1224,
                                       'unleashed dog': 1384,
                                       'other animal': 1707, 'cow': 7}}}}, fh)
        got = {f['key']: f.get('label_studio')
               for f in tp.overview()['families']}
        # EACH MODEL TAKES A DIFFERENT PART OF ONE EXPORT. Reporting the
        # export's own size against all three promised the leash model twice
        # the data it gets: it never sees the goats and cows.
        if (got.get('leash') or {}).get('takes') != 1224 + 1384:
            bad.append('the leash model is credited with %r of the export, '
                       'but it only takes the dogs (%d)'
                       % ((got.get('leash') or {}).get('takes'), 1224 + 1384))
        if (got.get('dogbin') or {}).get('takes') != 4322:
            bad.append('the gate is credited with %r, though every drawn box '
                       'is a dog or a not-dog for it'
                       % ((got.get('dogbin') or {}).get('takes'),))
        if (got.get('dogdet') or {}).get('takes') != 1224 + 1384:
            bad.append('the detector is credited with %r boxes, though the '
                       'non-dog ones are dropped'
                       % ((got.get('dogdet') or {}).get('takes'),))
        # AN EXPORT THIS MODEL TAKES NOTHING FROM IS NOT NO EXPORT. Somebody
        # adds a class in Label Studio, every model drops it, and reporting
        # that as 'fetched at build' -- the same words a training root with no
        # export shows -- is how nobody finds out.
        with open(os.path.join(made, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogdet', 'kind': 'detect', 'built_at': 1,
                       'built_at_iso': 'probe', 'counts': {'total': 1},
                       'label_studio': {'counts': {
                           'tasks': 12, 'boxes': 42,
                           'classes': {'horse': 40, 'tractor': 2}}}}, fh)
        none = {f['key']: f.get('label_studio')
                for f in tp.overview()['families']}
        for key, row in none.items():
            if row is None or row.get('takes') != 0:
                bad.append('%s reports %r for an export whose labels no model '
                           'takes -- it has to say none of it, not nothing '
                           'at all' % (key, row and row.get('takes')))
            elif row.get('skipped') != 42:
                bad.append('%s does not say how much of that export it '
                           'skipped: %r' % (key, row.get('skipped')))
        # A RECORD THAT IS NOT SHAPED LIKE A RECORD must not take the page
        # down: a bundle is a file on disk that somebody can edit, truncate or
        # write with an older tool, and /train reads every one of them.
        for junk in ('not a dict', ['a'], 42, None):
            with open(os.path.join(made, 'bundle', 'manifest.json'), 'w') as fh:
                json.dump({'family': 'dogdet', 'kind': 'detect',
                           'built_at': 1, 'counts': {'total': 1},
                           'label_studio': {'counts': {'tasks': 5,
                                                       'classes': junk}}}, fh)
            try:
                tp.overview()
            except Exception as e:          # noqa: BLE001
                bad.append('a bundle whose classes field is %r takes the '
                           'whole training page down: %s: %s'
                           % (junk, type(e).__name__, e))
        # ...and back to the real fixture for the rest of the checks
        with open(os.path.join(made, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'family': 'dogdet', 'kind': 'detect', 'built_at': 1,
                       'built_at_iso': 'probe', 'counts': {'total': 1},
                       'label_studio': {'counts': {
                           'tasks': 5649, 'boxes': 4322,
                           'classes': {'leashed dog': 1224,
                                       'unleashed dog': 1384,
                                       'other animal': 1707, 'cow': 7}}}}, fh)
        got = {f['key']: f.get('label_studio')
               for f in tp.overview()['families']}
        if (got.get('leash') or {}).get('skipped') != 1707 + 7:
            bad.append('nothing says how much of the export the leash model '
                       'has no use for: %r' % (got.get('leash'),))
        if (got.get('dogdet') or {}).get('tasks') != 5649:
            bad.append('the detector does not report the export its own last '
                       'build used: %r' % (got.get('dogdet'),))
        elif not got['dogdet'].get('mine'):
            bad.append('a build of this very model is reported as somebody '
                       "else's export")
        for other in ('dogbin', 'leash'):
            if (got.get(other) or {}).get('tasks') != 5649:
                bad.append('%s reports no hand-drawn boxes, though one Label '
                           'Studio project feeds all three models: %r'
                           % (other, got.get(other)))
            elif got[other].get('mine'):
                bad.append('%s claims the export as its own build' % (other,))
    except Exception as e:                # noqa: BLE001
        bad.append('the Label Studio checks threw %s: %s'
                   % (type(e).__name__, e))
    finally:
        if old_root is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_root
        shutil.rmtree(tmp, ignore_errors=True)


def _script_checks(bad, html):
    """The page's script parses.

    One syntax error anywhere in the block kills every handler on the page at
    once -- the model picker, the build button, the job panel -- and the page
    still renders, so it looks fine and does nothing. The trap this catches:
    the script is inside a NON-raw Python string, so a lone backslash escape
    written into a JS literal is eaten by Python and what ships is broken.
    """
    if shutil.which('node') is None:
        print('note: node is not on PATH, so the page script was not parsed')
        return
    script = html[html.rindex('<script>') + 8:html.rindex('</script>')]
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as fh:
        fh.write(script)
        path = fh.name
    try:
        got = subprocess.run(['node', '--check', path], capture_output=True,
                             text=True, timeout=60)
    finally:
        os.unlink(path)
    if got.returncode:
        bad.append('THE TRAINING PAGE SCRIPT DOES NOT PARSE -- every control '
                   'on it is dead while the page still draws: %s'
                   % ((got.stderr or '').strip()[:400],))


def _overrides_checks(bad, html):
    """What the parameter form actually sends.

    ultralytics settles a hundred keys and the form curates thirty-one, so
    the box for the rest is the only way to reach device, save_period, amp and
    the loss weights from this page -- and a box whose lines are dropped on
    the floor is worse than no box, because the run then trains with settings
    the person believes they set.
    """
    if shutil.which('node') is None:
        return
    script = html[html.rindex('<script>') + 8:html.rindex('</script>')]
    fns = []
    for name in ('harvest', 'overrides'):
        m = re.search(r'^function %s\(' % name, script, re.M)
        if not m:
            bad.append('%s() is not a top-level function of the page'
                       % (name,))
            return
        fns.append(script[m.start():script.index('\n}', m.start()) + 2])
    drive = r"""
'use strict';
var FIELDS = [{key: 'epochs', value: '100'}, {key: 'imgsz', value: '640'}];
var EDITS = {};                 // the page's own store of what was typed
var TRAINER = 'yolo';           // an ultralytics form: the cfg box counts
var TYPED = ['device=0', 'save_period=10', '', 'not a parameter line',
             'lr0: 0.002', '=orphan value'].join(String.fromCharCode(10));
global.document = {};
// one object per id, because the code under test assigns to what it gets back
var NODES = {
  params: {querySelector: function (sel) {
    if (sel.indexOf('epochs') >= 0) return {value: ' 50 '};   // changed
    if (sel.indexOf('imgsz') >= 0) return {value: '640'};     // left alone
    return null }},
  pextra: {get value() { return TYPED }},
};
function $(id) { return NODES[id] || null; }
__FN__
// TYPED VALUES SURVIVE THE FORM BEING REBUILT. The list is rebuilt whenever
// it is expanded, and rebuilding it from the inherited values alone threw the
// edit away -- silently, so the run started with the inherited number.
FIELDS = [{key: 'epochs', value: '100', from: 'the last run'},
          {key: 'imgsz', value: '640', from: 'the last run'}];
var TYPED_IN = {epochs: ' 50 ', imgsz: '640'};
NODES.params.querySelector = function (sel) {
  var k = /data-k="([^"]+)"/.exec(sel);
  return (k && k[1] in TYPED_IN) ? {value: TYPED_IN[k[1]]} : null;
};
harvest();                                   // what a repaint does first
TYPED_IN = {};                               // ...and the controls are gone
if (EDITS.epochs !== '50')
  console.log('FAIL a typed parameter did not survive the form being rebuilt: '
              + JSON.stringify(EDITS));
if ('imgsz' in EDITS)
  console.log('FAIL an untouched field was remembered as an edit');
EDITS = {};
NODES.params.querySelector = function (sel) {
  return sel.indexOf('epochs') >= 0 ? {value: ' 50 '}
       : sel.indexOf('imgsz') >= 0 ? {value: '640'} : null };
var got = overrides();
var bad = [];
function want(key, value) {
  if (got[key] !== value)
    bad.push(key + ' was sent as ' + JSON.stringify(got[key]) + ', want '
             + JSON.stringify(value));
}
want('epochs', '50');          // a curated field that was changed
want('device', '0');           // typed into the box
want('save_period', '10');
want('lr0', '0.002');          // colon reads the same as equals
if ('imgsz' in got) bad.push('an untouched field was sent as an override');
if ('not a parameter line' in got) bad.push('a line with no key became one');
if ('' in got) bad.push('a line starting with = became a nameless parameter');
if (bad.length) { bad.forEach(function (b) { console.log('FAIL ' + b) });
                  process.exit(1) }
console.log('ok');
""".replace('__FN__', '\n'.join(fns))
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, 'ov.js')
        with open(js, 'w', encoding='utf-8') as fh:
            fh.write(drive)
        got = subprocess.run(['node', js], capture_output=True, text=True)
    if got.returncode:
        for line in (got.stdout or '').splitlines():
            if line.startswith('FAIL '):
                bad.append('the parameter form: ' + line[5:])
        if not (got.stdout or '').strip():
            bad.append('the override probe died: %s'
                       % ((got.stderr or '').strip()[:300],))


def _selector_checks(bad, html):
    """What the dataset selector does to a choice somebody made.

    Nothing may be auto-selected onto an unfinished build -- step 4 would post
    a dataset that was never finished. But an explicit pick has to survive the
    poll: the page labels an unfinished build 'safe to delete', and snapping
    the selection away every few seconds put the delete button permanently out
    of reach of the only thing it is meant for.
    """
    if shutil.which('node') is None:
        return
    script = html[html.rindex('<script>') + 8:html.rindex('</script>')]
    drive = r"""
'use strict';
var SEEN = {};
function mkEl(id) { return SEEN[id] || (SEEN[id] = {value: '', textContent: '',
  innerHTML: '', disabled: false, options: [], selectedIndex: 0, hidden: false,
  className: '', title: '', addEventListener: function () {},
  querySelector: function () { return null },
  querySelectorAll: function () { return [] },
  getAttribute: function () { return null }, setAttribute: function () {} }); }
global.window = {confirm: function () { return true },
                 addEventListener: function () {},
                 location: {reload: function () {}}};
global.document = {getElementById: mkEl, addEventListener: function () {},
  createElement: function () { return {textContent: '',
    get innerHTML() { return String(this.textContent).replace(/&/g, '&amp;')
      .replace(/</g, '&lt;').replace(/>/g, '&gt;') }} },
  querySelector: function () { return mkEl('q') },
  querySelectorAll: function () { return [] }};
global.fetch = function () { return Promise.resolve({ok: true, status: 200,
  json: function () { return Promise.resolve({families: [{key: 'dogdet',
    title: 'D', what: '', kind: 'detect', base: 'b', stores: {}}],
    datasets: [], jobs: [], lanes: {}}) }}) };
global.setTimeout = function () { return 0 };
global.clearTimeout = function () {};
global.setInterval = function () { return 0 };
__SCRIPT__
var bad = [];
STATE = {datasets: [
  {id: 'good', family: 'dogdet', bundle: true, label_studio: 5,
   built_at_iso: '2026-08-20T10:00:00',
   counts: {total: 10, splits: {train: {total: 8, share: 0.8, classes: {d: 8}},
                                val: {total: 2, share: 0.2, classes: {d: 2}}}}},
  {id: 'half', family: 'dogdet', counts: null, bundle: false,
   unfinished: true}], jobs: [], lanes: {},
  families: [{key: 'dogdet', title: 'D'}]};
FAM = 'dogdet';
paintDatasets();
if (SEEN['dataset'].value !== 'good')
  bad.push('nothing usable was selected on the first paint: '
           + JSON.stringify(SEEN['dataset'].value));
SEEN['dataset'].value = 'half';           // the person picks it to delete it
paintDatasets();                          // ...and the next poll repaints
if (SEEN['dataset'].value !== 'half')
  bad.push('the poll snapped the selection off the unfinished build to '
           + JSON.stringify(SEEN['dataset'].value)
           + ', so the delete button can never reach it');
// an unfinished build must still never be the automatic choice
STATE.datasets = [{id: 'half', family: 'dogdet', counts: null, bundle: false,
                   unfinished: true}];
SEEN['dataset'].value = '';
paintDatasets();
if (SEEN['dataset'].value === 'half')
  bad.push('an unfinished build was selected automatically');
// resume is offered on a run that stopped, never on one that finished
function rowFor(state) {
  STATE.jobs = [{id: 'j', state: state, meta: {family: 'dogdet'}, argv: [],
                 run: {name: 'r', resumable: true, metrics: null, epochs: 3}}];
  paintJobs();
  return SEEN['jobs'].innerHTML || '';
}
if (rowFor('failed').indexOf('data-resume') < 0)
  bad.push('a run that fell over is not offered a resume');
if (rowFor('done').indexOf('data-resume') >= 0)
  bad.push('a run that finished cleanly is offered a resume -- ultralytics '
           + 'answers that with "nothing to resume" after a job is recorded');
if (bad.length) { bad.forEach(function (b) { console.log('FAIL ' + b) });
                  process.exit(1) }
console.log('ok');
""".replace('__SCRIPT__', script)
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, 'sel.js')
        with open(js, 'w', encoding='utf-8') as fh:
            fh.write(drive)
        got = subprocess.run(['node', js], capture_output=True, text=True,
                             timeout=90)
    if got.returncode:
        for line in (got.stdout or '').splitlines():
            if line.startswith('FAIL '):
                bad.append('the dataset selector: ' + line[5:])
        if not (got.stdout or '').strip():
            bad.append('the selector probe died: %s'
                       % ((got.stderr or '').strip()[:300],))


def outcome_checks(bad):
    """A finished run is reachable from the job that produced it.

    A training job that somebody waited hours for reported 'done, exit 0' and
    an argv line: the score was in ultralytics' last screenful of log and the
    weights were wherever the reader could work out they had gone. The run is
    named by the dashboard at submit time so the job knows from the start
    which directory it is producing.
    """
    import train_page as tp
    tmp = tempfile.mkdtemp(prefix='adv_tp_run_')
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        run = os.path.join(tmp, 'runs', 'detect', 'dogdetection',
                           'dogdet_20260820_b58be7_20260821-0100')
        os.makedirs(os.path.join(run, 'bundle'))
        os.makedirs(os.path.join(run, 'weights'))
        with open(os.path.join(run, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'metrics': {'metrics/mAP50-95(B)': 0.612},
                       'error': None}, fh)
        with open(os.path.join(run, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/mAP50-95(B)\n1,0.4\n2,0.61\n')
        open(os.path.join(run, 'weights', 'best.pt'), 'w').close()

        got = tp._run_state('dogdet', os.path.basename(run))
        if not got:
            bad.append('the run a job produced cannot be found from the job')
            return
        if (got.get('metrics') or {}).get('metrics/mAP50-95(B)') != 0.612:
            bad.append('the score is not reported: %r' % (got.get('metrics'),))
        if got.get('epochs') != 2:
            bad.append('how far the run got is not reported: %r'
                       % (got.get('epochs'),))
        if not (got.get('weights') or '').endswith('best.pt'):
            bad.append('the weights the run produced are not named: %r'
                       % (got.get('weights'),))
        # a run still going has no bundle metrics, and the last written epoch
        # is the only honest answer to how it is doing
        going = os.path.join(tmp, 'runs', 'detect', 'dogdetection', 'live')
        os.makedirs(going)
        with open(os.path.join(going, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/mAP50-95(B)\n1,0.22\n')
        live = tp._run_state('dogdet', 'live')
        if (live.get('metrics') or {}).get('metrics/mAP50-95(B)') != 0.22:
            bad.append('a run in progress reports nothing about itself: %r'
                       % (live,))
        # A SUCCESSFUL RESUME IS THE RUN'S LATEST WORD ABOUT ITSELF. The
        # first manifest still holds the error that interrupted it, and
        # reading only that reported a finished run as still broken.
        again = os.path.join(tmp, 'runs', 'detect', 'dogdetection', 'again')
        os.makedirs(os.path.join(again, 'bundle'))
        with open(os.path.join(again, 'bundle', 'manifest.json'), 'w') as fh:
            json.dump({'error': 'KeyboardInterrupt: stopped',
                       'metrics': None}, fh)
        with open(os.path.join(again, 'bundle', 'resume.json'), 'w') as fh:
            json.dump({'error': None,
                       'metrics': {'metrics/mAP50-95(B)': 0.71}}, fh)
        back = tp._run_state('dogdet', 'again')
        if back.get('error'):
            bad.append('a run that was resumed and finished still reports the '
                       'error that interrupted it: %r' % (back.get('error'),))
        if (back.get('metrics') or {}).get('metrics/mAP50-95(B)') != 0.71:
            bad.append('the score the resume produced is never read: %r'
                       % (back.get('metrics'),))
        if not back.get('resumed'):
            bad.append('nothing says the run was resumed')
        if tp._run_state('dogdet', 'never_existed') is not None:
            bad.append('a run directory that is not there reports as a run')
        if tp._run_state('dogdet', None) is not None:
            bad.append('a job with no run recorded invents one')
    except Exception as e:                # noqa: BLE001
        bad.append('the outcome checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def route_checks(bad, d):
    """Who may reach it, over real HTTP, as two real people."""
    import accounts as A
    import auth
    tmp = tempfile.mkdtemp(prefix='adv_tp_')
    srv = None
    try:
        got = auth.bootstrap(
            db_path=os.path.join(tmp, 'a.db'), key_path=os.path.join(tmp, 'k'),
            env={'DASHBOARD_USER': 'boss',
                 'DASHBOARD_PASSWORD': 'a-password-long-enough'})
        if not got.get('ok'):
            bad.append('the gate would not start: %r' % (got,))
            return
        p, key = d._accounts_db(), os.path.join(tmp, 'k')
        A.create_user('sam', 'another-good-password', path=p)

        def cookie(who):
            user = A.get_user(who, path=p)
            return {'Cookie': auth.COOKIE + '='
                    + auth.mint(user, key_path=key)[0]}

        class Quiet(d.BoardHandler):
            def log_message(self, *a):
                pass
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = 'http://127.0.0.1:%d' % srv.server_port

        def hit(path, who, body=None, timeout=120):
            req = urllib.request.Request(base + path, headers=cookie(who))
            if body is not None:
                req.data = json.dumps(body).encode()
                req.add_header('Content-Type', 'application/json')
            r = urllib.request.urlopen(req, timeout=timeout)
            return r.status, r.read()

        READS = ('/train', '/api/train/overview',
                 '/api/train/params?family=dogdet',
                 '/api/train/log?job=x')
        WRITES = (('/api/train/build', {'family': 'dogdet'}),
                  ('/api/train/start', {'family': 'dogdet',
                                        'dataset': 'dogdet_v3'}),
                  ('/api/train/cancel', {'job': 'x'}),
                  ('/api/train/forget', {'job': 'x'}),
                  ('/api/train/dataset-delete', {'dataset': 'x'}),
                  ('/api/train/resume', {'family': 'dogdet', 'run': 'x'}))
        # ── the admin ──
        st, body = hit('/train', 'boss')
        if st != 200 or b'id="models"' not in body:
            bad.append('an admin did not get the page: %s' % (st,))
        st, body = hit('/api/train/overview', 'boss')
        doc = json.loads(body)
        if 'families' not in doc:
            bad.append('the overview route answered %r' % (doc,))
        # ── THE MEMBER ──
        for path in READS:
            try:
                st, body = hit(path, 'sam')
                bad.append('a member read %s (%s)' % (path, st))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    bad.append('a member got %d from %s, not the same empty '
                               '404 a dead address gets' % (e.code, path))
        for path, payload in WRITES:
            try:
                st, body = hit(path, 'sam', body=payload)
                bad.append('A MEMBER STARTED WORK at %s (%s)' % (path, st))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    bad.append('a member got %d from %s, not 404'
                               % (e.code, path))
        # ── OPERATING THE MACHINE IS NOT ANNOTATING ──
        # These start, stop or reset something shared: a six-drive rescan, the
        # sweep, the guessers, the ledger of what everybody has been shown.
        # The dashboard is public now and its annotators are volunteers; one
        # of them pressing a button they were never meant to see costs the
        # operator a rescan of sixty-eight thousand files, or hands the whole
        # queue back to everyone. NOT probed as the admin, deliberately: that
        # would start the very work this is about.
        for path in sorted(d.BoardHandler.ADMIN_POST):
            try:
                st, body = hit(path, 'sam', body={})
                bad.append('A MEMBER REACHED %s (%s) -- it operates the '
                           'machine' % (path, st))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    bad.append('a member got %d from %s, not the same empty '
                               '404 a dead address gets' % (e.code, path))
        for want in ('/api/refresh', '/api/sweep', '/api/gate', '/api/triage'):
            if want not in d.BoardHandler.ADMIN_POST:
                bad.append('%s is not on the admin-only list, so any '
                           'annotator can call it' % (want,))
        # ...and the one route that carries both kinds of thing: marking what
        # YOU have seen is annotating, handing the queue back to everybody is
        # not, and they arrive on the same path.
        #
        # NOTE TO WHOEVER MUTATION-TESTS THIS LINE: the refusal is what keeps
        # the probe harmless. Break the check and this call reaches the real
        # seen ledger under data/, which it resets -- it leaves a .bak beside
        # it, and restoring that is on you.
        try:
            st, body = hit('/api/review/seen', 'sam', body={'reset': True})
            if json.loads(body).get('ok'):
                bad.append('A MEMBER RESET THE SHARED SEEN LEDGER, restoring '
                           'every judged crop into everybody else\'s queue')
        except urllib.error.HTTPError as e:
            if e.code != 403:
                bad.append('a member resetting the queue got %d, which is '
                           'neither a refusal nor a 404' % (e.code,))
        st, body = hit('/api/review/seen', 'sam', body={'names': []})
        if not json.loads(body).get('ok'):
            bad.append('a member can no longer mark what they have seen: %r'
                       % (body[:120],))

        # THE OPERATOR'S OWN READING IS NOT ANNOTATING EITHER. /datasets
        # walks the training tree: it names every root by absolute path --
        # the account and the drives -- and hands out every image in every
        # dataset on the box. An annotator does not need it to judge a crop.
        for path in sorted(d.BoardHandler.ADMIN_GET):
            probe = path + ('?key=x' if path.endswith(('tree', 'files',
                                                       'thumb')) else '')
            try:
                st, body = hit(probe, 'sam')
                bad.append('A MEMBER READ %s (%s)' % (path, st))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    bad.append('a member got %d from %s, not the same empty '
                               '404 a dead address gets' % (e.code, path))
        for want in ('/datasets', '/api/datasets'):
            if want not in d.BoardHandler.ADMIN_GET:
                bad.append('%s is not admin-only, so every annotator can '
                           'read the training tree' % (want,))

        # A GUARD ON A NAME NOTHING SERVES IS NOT A GUARD, and the loop above
        # cannot tell: a route that does not exist answers 404 for a member
        # too, so a misspelled entry passes the probe while the route it MEANT
        # to name stays open. Both halves are checked here, against the
        # source: every path the datasets dispatcher compares must be in the
        # set, and every entry in the set must be a path something compares.
        import inspect as _ins
        import re as _re
        served = set(_re.findall(r"path == '([^']+)'",
                                 _ins.getsource(d.BoardHandler._datasets_get)))
        for path in sorted(served - set(d.BoardHandler.ADMIN_GET)):
            bad.append('%s is served by the datasets page but is not in '
                       'ADMIN_GET, so any signed-in annotator can read it'
                       % (path,))
        whole = _ins.getsource(d)
        for path in sorted(d.BoardHandler.ADMIN_GET):
            if len(_re.findall(r"'%s'" % (_re.escape(path),), whole)) < 2:
                bad.append('ADMIN_GET names %s, which nothing in this file '
                           'ever compares a path against -- a guarded route '
                           'that does not exist, while the one it was meant '
                           'to name is open' % (path,))
        # ...and the link follows the gate. A route that 404s for members
        # with a header link every member can see is a gate undone in the
        # navigation.
        for who, want in (('boss', True), ('sam', False)):
            got = bool(d.render_datasets_nav(
                {'role': A.get_user(who, path=p)['role']}))
            if got != want:
                bad.append('the Datasets link is %s for %s'
                           % ('drawn' if got else 'not drawn', who))
        built = os.path.join(d.OUT, 'index.html')
        page = ''
        if os.path.exists(built):
            with open(built, encoding='utf-8', errors='replace') as fh:
                page = fh.read()
        if page and 'href="/datasets"' in page.split('<!--NAV-->')[0]:
            bad.append('the built page carries a static Datasets link outside '
                       'the role-gated navigation, so every member sees one '
                       'that 404s')
        # OPERATING BUTTONS FOLLOW THE OPERATING ROUTES. /api/refresh and
        # /api/sweep answer a member with a bare 404, so the buttons that
        # call them must not reach a member's copy of the page -- a control
        # that can only fail undoes the gate in the header.
        # the MARKUP, not the bare id: the page's own JS names these ids
        # in getElementById calls, member and admin alike
        st, body = hit('/', 'boss')
        for want in ('id="refreshBtn"', 'id="sweepBtn"'):
            if want not in body.decode('utf-8', 'replace'):
                bad.append('the admin lost the %s control' % (want,))
        st, body = hit('/', 'sam')
        text = body.decode('utf-8', 'replace')
        for got in ('id="refreshBtn"', 'id="sweepBtn"', 'id="gateBtn"'):
            if got in text:
                bad.append('a member\'s front page still draws %s, a button '
                           'that answers them 404' % (got,))

        # A REQUEST LINE THAT IS NOT A PATH. A NUL reaches open() as an
        # embedded null and raises out of the standard library's own static
        # handler, taking the connection down with a traceback instead of an
        # answer -- one request at a time, a way to fill the log.
        import socket as _sk
        tok2 = auth.mint(A.get_user('sam', path=p), key_path=key)[0]

        def raw(line):
            c = _sk.create_connection(('127.0.0.1', srv.server_port),
                                      timeout=20)
            try:
                c.sendall(line + b'\r\nHost: x\r\nCookie: '
                          + auth.COOKIE.encode() + b'=' + tok2.encode()
                          + b'\r\n\r\n')
                return c.recv(120).split(b'\r\n')[0].decode()
            except Exception as e:        # noqa: BLE001
                return 'closed (%s)' % (type(e).__name__,)
            finally:
                c.close()

        for line, what in ((b'GET /recent_crops/a\x00b.jpg HTTP/1.1', 'a NUL'),
                           (b'GET /recent_crops/a%00b.jpg HTTP/1.1',
                            'an encoded NUL'),
                           (b'POST /api/detect/flag\x00 HTTP/1.1',
                            'a NUL on a POST')):
            got = raw(line)
            if '400' not in got:
                bad.append('%s in the request line answered %r -- the '
                           'standard handler raises on it and takes the '
                           'connection down' % (what, got.strip()))
        # A READER WHO WALKS AWAY IS NOT AN ERROR. Nine routes in this class
        # write a body straight to the socket -- two picture servers, the
        # favicon, the boot page, the index -- and a client that goes away
        # mid-body raises out of whichever one it caught, a traceback per
        # dropped connection into a log a public address can fill at will.
        # Staged on the method, not over the loopback: the kernel takes a
        # whole page into its send buffer there and the write never fails,
        # so a socket test would pass with the guard gone.
        import http.server as _hs
        hung = object.__new__(d.BoardHandler)
        hung.close_connection = False
        _was = _hs.SimpleHTTPRequestHandler.handle_one_request

        def _gone(self):
            raise BrokenPipeError(32, 'Broken pipe')

        _hs.SimpleHTTPRequestHandler.handle_one_request = _gone
        try:
            d.BoardHandler.handle_one_request(hung)
        except (BrokenPipeError, ConnectionResetError) as e:
            bad.append('a client that hung up mid-reply raised %s out of the '
                       'handler -- one traceback per dropped connection'
                       % (type(e).__name__,))
        finally:
            _hs.SimpleHTTPRequestHandler.handle_one_request = _was
        if not hung.close_connection:
            bad.append('the connection was not marked closed after the '
                       'client hung up')

        # HEAD IS A VERB TOO, and the one nobody types was the one that
        # skipped the check: do_GET and do_POST both refused a NUL and
        # do_HEAD went straight into the standard library with it.
        for line, what in ((b'HEAD /recent_crops/a\x00b.jpg HTTP/1.1',
                            'a NUL on a HEAD'),
                           (b'HEAD /recent_crops/a%00b.jpg HTTP/1.1',
                            'an encoded NUL on a HEAD')):
            got = raw(line)
            if '400' not in got:
                bad.append('%s answered %r -- the standard handler raises on '
                           'it and takes the connection down'
                           % (what, got.strip()))
        if '200' not in raw(b'GET / HTTP/1.1'):
            bad.append('an ordinary request stopped working')

        # A JUDGEMENT IS A FEW HUNDRED BYTES. Every POST used to hand
        # Content-Length straight to json.loads, so anything holding a session
        # could claim a gigabyte and the server would try to hold all of it.
        # Refused on the header, before a byte of the body is read.
        import socket as _sock
        port = srv.server_port
        tok = auth.mint(A.get_user('sam', path=p), key_path=key)[0]

        def claim(path, length, body=b'{}'):
            c = _sock.create_connection(('127.0.0.1', port), timeout=20)
            try:
                c.sendall(('POST %s HTTP/1.1\r\nHost: x\r\nCookie: %s=%s\r\n'
                           'Content-Type: application/json\r\n'
                           'Content-Length: %d\r\n\r\n'
                           % (path, auth.COOKIE, tok, length)).encode() + body)
                return c.recv(120).split(b'\r\n')[0].decode()
            except Exception as e:            # noqa: BLE001
                return 'closed (%s)' % (type(e).__name__,)
            finally:
                c.close()

        # ONE REQUEST, ONE REPLY. _body() answers the refusal itself and
        # returns None to say so; a handler that reads that None as "not
        # mine" hands the request on to the NEXT one, which writes a second
        # status line down a socket already carrying a 400. Driven on the
        # method rather than over HTTP because this page is off by default
        # (LLM_PAGE), and a route that never dispatches proves nothing.
        fake = object.__new__(d.BoardHandler)
        fake.path = '/api/llm/run'
        fake._body = lambda cap=None: None
        fake._json = lambda *a, **k: None
        try:
            got = d.BoardHandler._llm_post(fake)
        except Exception as e:             # noqa: BLE001
            got = '%s: %s' % (type(e).__name__, e)
        if got is not True:
            bad.append('the llm route answered a refused body with %r, so '
                       'the dispatcher carries on to the next handler and '
                       'writes a second reply' % (got,))

        # `null` IS VALID JSON, and None is _body()'s "I already answered".
        # A body of null (or a list, or a bare number) parsed to None, every
        # route read that as "the reply is written, return", and the request
        # ended with no status line at all: a hung fetch and an empty curl.
        for body in (b'null', b'[]', b'3', b'"a string"'):
            got = claim('/api/detect/flag', len(body), body)
            if '400' not in got:
                bad.append('a body of %s answered %r rather than refusing it '
                           '-- the caller is left holding a request that was '
                           'never answered' % (body.decode(), got.strip()))

        for path in ('/api/detect/flag', '/api/review/box', '/api/audit/box',
                     '/api/review/seen'):
            got = claim(path, 2_000_000_000)
            if '413' not in got:
                bad.append('%s accepted a two-gigabyte body claim (%s) -- one '
                           'annotator can take the box down with it'
                           % (path, got.strip()))
        if '200' not in claim('/api/review/seen', 2):
            bad.append('an ordinary judgement no longer gets through')

        # ── signed out ──
        for path in READS:
            try:
                r = urllib.request.urlopen(base + path, timeout=60)
                if r.status == 200 and b'id="models"' in r.read():
                    bad.append('%s served the page with no cookie' % (path,))
            except urllib.error.HTTPError as e:
                if e.code not in (302, 401, 403, 404):
                    bad.append('an unauthenticated %s answered %d'
                               % (path, e.code))

        # ── FROM HERE ON, THE JOB RUNNER IS A STUB ──
        # Everything below presses a button, and a button starts minutes of
        # six drives or hours of the GPU. Left on the real runner these checks
        # do exactly that -- and under a mutation that opens the admin gate,
        # so does the member probe above: one run of this file launched a real
        # detector build and a real training run before anybody noticed. A
        # check that starts the work it is checking is not a check.
        real_jobs = dict(d._JOBS)
        submitted = []

        class FakeJobs:
            LANES = ('build', 'train')

            def submit(self, kind, argv, lane, label='', by='', meta=None,
                       **kw):
                submitted.append({'kind': kind, 'argv': argv, 'lane': lane,
                                  'meta': meta})
                return {'ok': True, 'job': {'id': 'stub'}, 'message': ''}

            def cancel(self, job_id, **kw):
                return {'ok': True, 'job': None, 'message': ''}

            def read(self, job_id, **kw):
                return None

            def tail(self, job_id, n=0):
                return ''

            def progress(self, job_id):
                return None

            def listing(self, **kw):
                return []

            def lane_holder(self, lane):
                return None

        d._JOBS.update(mod=FakeJobs(), tried=True)
        try:
            _button_checks(bad, hit, submitted)
            _nan_checks(bad, hit, FakeJobs)
        finally:
            d._JOBS.clear()
            d._JOBS.update(real_jobs)

    except Exception as e:                # noqa: BLE001 - report, not die
        bad.append('the route checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def _nan_checks(bad, hit, FakeJobs):
    """A metric that is not a number must not take the page down with it.

    ultralytics produces NaN -- a metric for a class with no instances in val
    is one -- and Python writes NaN and Infinity into JSON as bare words that
    no browser will parse. One of them anywhere in the payload and the page's
    poll dies on JSON.parse, which stops everything, not just that row.
    """
    tmp = tempfile.mkdtemp(prefix='adv_tp_nan_')
    old_root = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        run = os.path.join(tmp, 'runs', 'detect', 'dogdetection', 'nanrun')
        os.makedirs(os.path.join(run, 'bundle'))
        with open(os.path.join(run, 'bundle', 'manifest.json'), 'w') as fh:
            fh.write('{"metrics": {"metrics/mAP50-95(B)": NaN, '
                     '"fitness": Infinity}, "error": null}')

        # THE PAGE HAS ITS OWN HANDLE ON THE JOB RUNNER. Stubbing the
        # dashboard's does nothing for /api/train/overview, which asks
        # train_page, which asks the jobs module it imported itself.
        import train_page as tp
        real_jobs = tp.jobs

        class WithRun(object):
            LANES = ('build', 'train')

            def listing(self, **kw):
                return [{'id': '20260821-000000-train-aaaaaa', 'kind': 'train',
                         'lane': 'train', 'label': 'probe', 'by': 'guard',
                         'state': 'done', 'created_at': 1, 'started_at': 1,
                         'ended_at': 2, 'exit_code': 0, 'argv': [],
                         'meta': {'family': 'dogdet', 'run': 'nanrun'}}]

            def lane_holder(self, lane):
                return None

            def progress(self, job_id):
                return None

        tp.jobs = WithRun()
        try:
            st, body = hit('/api/train/overview', 'boss')
        finally:
            tp.jobs = real_jobs
        if b'nanrun' not in body:
            bad.append('the NaN probe never reached the payload, so it '
                       'proves nothing: %r' % (body[:200],))

        def strict(text):
            def boom(word):
                raise ValueError(word)
            return json.loads(text, parse_constant=boom)

        try:
            strict(body.decode())
        except ValueError as e:
            bad.append('THE OVERVIEW ANSWERED WITH %s, WHICH NO BROWSER WILL '
                       'PARSE -- one metric that is not a number and the whole '
                       'page stops updating' % (e,))
    except Exception as e:                # noqa: BLE001
        bad.append('the NaN checks threw %s: %s' % (type(e).__name__, e))
    finally:
        if old_root is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old_root
        shutil.rmtree(tmp, ignore_errors=True)


def _button_checks(bad, hit, submitted):
    """What a press turns into, against a job runner that starts nothing."""
    if True:
        for payload, why in (
                ({'family': 'nope'}, 'a model that does not exist'),
                ({'family': None}, 'no model at all'),
                ({}, 'an empty request')):
            st, body = hit('/api/train/build', 'boss', body=payload)
            if not json.loads(body).get('error'):
                bad.append('a build was accepted for %s' % (why,))
        for payload, why in (
                ({'family': 'dogdet', 'dataset': '../../etc'},
                 'a path instead of a dataset'),
                ({'family': 'dogdet', 'dataset': '/etc/passwd'},
                 'an absolute path'),
                ({'family': 'dogdet', 'dataset': ''}, 'no dataset'),
                ({'family': 'dogdet', 'dataset': 'x', 'params': 'nope'},
                 'parameters that are not an object')):
            st, body = hit('/api/train/start', 'boss', body=payload)
            if not json.loads(body).get('error'):
                bad.append('a training run was accepted with %s' % (why,))
        # THE SIZE SELECTOR'S VALUE BECOMES AN ARGUMENT. Its whole contract
        # is the shape of an ultralytics weights name; anything else -- a
        # path, somebody's best.pt, a flag -- is refused here rather than
        # handed to a command line.
        for w, why in (('../weights/best.pt', 'a path'),
                       ('yolo11m-cls.pt; rm -rf', 'a shell suffix'),
                       ('--resume', 'a flag'),
                       ('yolo11q-cls.pt', 'a size that does not exist')):
            st, body = hit('/api/train/start', 'boss',
                           body={'family': 'dogbin', 'dataset': 'x',
                                 'weights': w})
            err = json.loads(body).get('error') or ''
            if 'weights' not in err:
                bad.append('%s as starting weights was refused as %r rather '
                           'than as a bad weights name -- or not refused at '
                           'all' % (why, err[:60]))
        if submitted:
            bad.append('%d job(s) were submitted for requests that should '
                       'have been refused: %r'
                       % (len(submitted), [x['argv'][:3] for x in submitted]))
        # A RESUME LOCKS THE DATASET IT WILL READ, the same way a fresh run
        # does. Without it the delete button removes the dataset out from
        # under a live resume -- and ultralytics answers a missing dataset by
        # quietly substituting its own, so the run would carry on training on
        # coco8 and write that over these weights.
        tmp = tempfile.mkdtemp(prefix='adv_tp_res_')
        old_root = os.environ.get('TRAINING_ROOT')
        os.environ['TRAINING_ROOT'] = tmp
        try:
            run = os.path.join(tmp, 'runs', 'detect', 'dogdetection', 'halted')
            os.makedirs(os.path.join(run, 'weights'))
            open(os.path.join(run, 'weights', 'last.pt'), 'w').close()
            data = os.path.join(tmp, 'dogdet_20260821_aaaaaa', 'dataset.yaml')
            os.makedirs(os.path.dirname(data))
            open(data, 'w').close()
            with open(os.path.join(run, 'args.yaml'), 'w') as fh:
                fh.write('epochs: 100\ndata: %s\n' % (data,))
            was = len(submitted)
            st, body = hit('/api/train/resume', 'boss',
                           body={'family': 'dogdet', 'run': 'halted'})
            got = json.loads(body)
            if got.get('error') or len(submitted) != was + 1:
                bad.append('a run that can be continued was not resumed: %r'
                           % (got,))
            else:
                meta = submitted[-1].get('meta') or {}
                if meta.get('dataset') != 'dogdet_20260821_aaaaaa':
                    bad.append('A RESUMED RUN DOES NOT LOCK ITS DATASET (%r) '
                               '-- the delete button will take it out from '
                               'under the run' % (meta,))
            # ...and a chosen size reaches the launcher as --weights, on a
            # dataset that exists (the resume fixture's).
            ds_dir = os.path.join(tmp, 'dogdet_20260821_aaaaaa')
            os.makedirs(os.path.join(ds_dir, 'bundle'), exist_ok=True)
            with open(os.path.join(ds_dir, 'bundle',
                                   'manifest.json'), 'w') as fh:
                json.dump({'family': 'dogdet', 'kind': 'detect'}, fh)
            was = len(submitted)
            st, body = hit('/api/train/start', 'boss',
                           body={'family': 'dogdet',
                                 'dataset': 'dogdet_20260821_aaaaaa',
                                 'weights': 'yolo26m.pt'})
            got = json.loads(body)
            if got.get('error') or len(submitted) != was + 1:
                bad.append('a run with a chosen size was refused: %r' % (got,))
            else:
                argv = submitted[-1]['argv']
                if '--weights' not in argv or \
                        argv[argv.index('--weights') + 1] != 'yolo26m.pt':
                    bad.append('the chosen size never reached the launcher: '
                               '%r' % (argv,))
        finally:
            if old_root is None:
                os.environ.pop('TRAINING_ROOT', None)
            else:
                os.environ['TRAINING_ROOT'] = old_root
            shutil.rmtree(tmp, ignore_errors=True)
        # A RUN THAT CANNOT BE CONTINUED NEVER BECOMES A JOB. Left to the
        # launcher the answer is the same one second later, as a failed job
        # on the page that somebody has to read and then clear.
        before = len(submitted)
        st, body = hit('/api/train/resume',
                       'boss', body={'family': 'dogdet', 'run': 'no_such_run'})
        got = json.loads(body)
        if not got.get('error'):
            bad.append('a resume was accepted for a run that does not exist: '
                       '%r' % (got,))
        if len(submitted) != before:
            bad.append('a job was recorded for a run that cannot be resumed')
        # ...and a good one does submit, exactly once
        was = len(submitted)
        st, body = hit('/api/train/build', 'boss', body={'family': 'dogdet'})
        if json.loads(body).get('error') or len(submitted) != was + 1:
            bad.append('a valid build was not submitted: %r %r'
                       % (json.loads(body), submitted[was:]))
        elif submitted[-1]['kind'] != 'build':
            bad.append('the build button submitted a %r'
                       % (submitted[-1]['kind'],))


def argv_checks(bad, d):
    """The command a button submits is a list, and it is the one shown.

    In a temporary training root holding one real dogbin dataset: the start
    route resolves the dataset before it records a job, so a made-up name
    here would grade the refusal rather than the command.
    """
    made = []
    tmp = tempfile.mkdtemp(prefix='adv_tp_argv_')
    old_root = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    ds = os.path.join(tmp, 'dogbin_x')
    for split in ('train', 'val'):
        for klass in ('dog', 'not_dog'):
            os.makedirs(os.path.join(ds, split, klass))
    os.makedirs(os.path.join(ds, 'bundle'))
    with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
        json.dump({'family': 'dogbin', 'counts': {'total': 0}}, fh)

    class FakeJobs:
        LANES = ('build', 'train')

        def submit(self, kind, argv, lane, label='', by='', meta=None,
                   **kw):
            made.append({'kind': kind, 'argv': argv, 'lane': lane,
                         'label': label, 'by': by, 'meta': meta})
            return {'ok': True, 'job': {'id': 'probe'}, 'message': ''}

    j = FakeJobs()
    got = d._train_build(j, 'dogdet', 'boss')
    if not got.get('ok') or not made:
        bad.append('a build was not submitted: %r' % (got,))
    else:
        argv = made[0]['argv']
        if not isinstance(argv, list) or not all(isinstance(a, str)
                                                 for a in argv):
            bad.append('the build command is not a list of strings: %r'
                       % (argv,))
        if 'build_dataset.py' not in ' '.join(argv):
            bad.append('the build does not run the builder: %r' % (argv,))
        if '--family' not in argv or argv[argv.index('--family') + 1] != \
                'dogdet':
            bad.append('the build does not name the model: %r' % (argv,))
        if made[0]['lane'] != 'build':
            bad.append('a build is not in the build lane')
    made[:] = []
    got = d._train_start(j, {'family': 'dogbin', 'dataset': 'dogbin_x',
                             'params': {'epochs': '5; rm -rf /'}}, 'boss')
    if not got.get('ok') or not made:
        bad.append('a training run was not submitted: %r' % (got,))
    else:
        argv = made[0]['argv']
        if made[0]['lane'] != 'train':
            bad.append('a training run is not in the train lane, so two could '
                       'share the GPU')
        if 'train_model.py' not in ' '.join(argv):
            bad.append('the run does not launch the trainer: %r' % (argv,))
        # THE PARAMETERS TRAVEL AS ONE JSON ARGUMENT. Spliced in as separate
        # words they would be a place to put a space and then a flag.
        if '--params-json' not in argv:
            bad.append('the parameters are not passed as JSON: %r' % (argv,))
        else:
            blob = argv[argv.index('--params-json') + 1]
            if json.loads(blob) != {'epochs': '5; rm -rf /'}:
                bad.append('the parameters were rewritten on the way: %r'
                           % (blob,))
            if any(a.startswith('rm') for a in argv):
                bad.append('a parameter value became its own argument')
        if 'S' not in ''.join(argv[argv.index('--name') + 1:][:1]) and \
                len(argv[argv.index('--name') + 1].split('-')[-1]) != 6:
            bad.append('the run name is only minute-resolution, so two runs '
                       'on one dataset in the same minute collide: %r'
                       % (argv[argv.index('--name') + 1],))
        if not any('dogbin_x' == a for a in argv):
            bad.append('the run does not name the dataset: %r' % (argv,))
        # THE RUN IS NAMED HERE, NOT BY THE LAUNCHER. Left to the launcher the
        # only place the name ever appeared was a line in the log, so a job
        # that finished could not reach the run it had just produced.
        if '--name' not in argv:
            bad.append('the run is not named at submit time, so the job has '
                       'no way to reach what it produced: %r' % (argv,))
        else:
            name = argv[argv.index('--name') + 1]
            if not name.startswith('dogbin_x'):
                bad.append('the run name does not say what it trained on: %r'
                           % (name,))
            if made[0]['meta'].get('run') != name:
                bad.append('the job does not record the run it produced: %r'
                           % (made[0]['meta'],))
    if old_root is None:
        os.environ.pop('TRAINING_ROOT', None)
    else:
        os.environ['TRAINING_ROOT'] = old_root
    shutil.rmtree(tmp, ignore_errors=True)


# ── the recipes of the promoted models, as the form draws them ──────────────
# train_model --show-defaults says which trainer a family's form is for
# ("trainer": "vit" | "yolo") and why its recipe came from where it did
# ("inherited_why"). Everything below drives the page with FAKE answers in
# that shape: the page is graded on what it does with the contract, not on
# what today's training root happens to hold.

VIT_FORM = {
    'family': 'leash', 'trainer': 'vit', 'ultralytics': None,
    'inherited_from': 'leash-models/leash_dinov3_pad050_20261117/'
                      'summary.json',
    'inherited_why': 'promoted run', 'weights': None,
    'fields': [
        {'key': 'epochs', 'value': 12, 'default': 12, 'type': 'int',
         'from': 'the promoted run', 'why': 'schedule length'},
        {'key': 'stop_at', 'value': 4, 'default': 4, 'type': 'int',
         'from': 'the promoted run', 'why': 'stop after'},
        {'key': 'unfreeze', 'value': 4, 'default': 4, 'type': 'int',
         'from': 'the promoted run', 'why': 'trained blocks'},
        {'key': 'lr_head', 'value': 0.001, 'default': 0.001,
         'type': 'float', 'from': 'the promoted run', 'why': 'head lr'}]}
DET_FORM = {
    'family': 'dogdet', 'trainer': 'yolo', 'ultralytics': '8.4.115',
    'inherited_from': 'runs/detect/dogdetection/'
                      'dogdet_20261104_77b733_20261104-1708/args.yaml',
    'inherited_why': 'promoted run',
    'weights': 'data/engines/yolo26x_dogdet_20261104.pt',
    'weights_source': 'promoted',
    'weights_from': "the promoted model's checkpoint",
    'fields': [{'key': 'epochs', 'value': 25, 'default': 100, 'type': 'int',
                'from': 'the promoted run', 'why': 'passes'}]}
# the same detector form when the promoted checkpoint is not on the machine:
# the launcher falls back to the base weights and says so
DET_FALLBACK = dict(DET_FORM, weights='yolo26x.pt', weights_source='base',
                    weights_from='the promoted checkpoint data/engines/'
                                 'yolo26x_dogdet_20261104.pt is not on this '
                                 "machine, so the family's base weights")
BIN_FORM = {
    'family': 'dogbin', 'trainer': 'yolo', 'ultralytics': '8.4.115',
    'inherited_from': 'runs/classify/dog-bin/r/args.yaml',
    'inherited_why': 'best-scoring run (no promoted run found)',
    'weights': 'yolo26x-cls.pt',
    'fields': [{'key': 'epochs', 'value': 500, 'default': 100,
                'type': 'int', 'from': 'the best run so far',
                'why': 'passes'}]}
FAMS = [
    {'key': 'dogdet', 'title': 'Detector', 'what': '', 'kind': 'detect',
     'base': 'b', 'stores': {},
     'promoted': {'run': 'dogdet_20261104_77b733_20261104-1708',
                  'weights': 'data/engines/yolo26x_dogdet_20261104.pt',
                  'dataset': None}},
    {'key': 'dogbin', 'title': 'Gate', 'what': '', 'kind': 'classify',
     'base': 'b', 'stores': {},
     'promoted': {'run': 'r', 'dataset': 'dogbin_prom',
                  'weights': 'runs/classify/dog-bin/r/weights/best.pt'}},
    {'key': 'leash', 'title': 'Leash', 'what': '', 'kind': 'classify',
     'base': 'b', 'stores': {},
     'promoted': {'run': 'leash_dinov3_pad050_20261117',
                  'dataset': 'leash_prom', 'trainer': 'vit'}}]


def _ds(id_, family, iso):
    return {'id': id_, 'family': family, 'bundle': True, 'label_studio': 5,
            'built_at_iso': iso,
            'counts': {'total': 10, 'splits': {
                'train': {'total': 10, 'share': 1.0, 'classes': {'a': 10}}}}}


def _trainer_drive(html):
    """FAIL lines from driving the page's script against fake answers."""
    if shutil.which('node') is None:
        return []
    script = html[html.rindex('<script>') + 8:html.rindex('</script>')]
    drive = r"""
'use strict';
var SEEN = {};
function mkEl(id) { return SEEN[id] || (SEEN[id] = {value: '', textContent: '',
  innerHTML: '', disabled: false, options: [], selectedIndex: 0, hidden: false,
  className: '', title: '',
  addEventListener: function (ev, fn) { (this._h = this._h || {})[ev] = fn },
  querySelector: function () { return null },
  querySelectorAll: function () { return [] },
  getAttribute: function () { return null }, setAttribute: function () {} }); }
global.window = {confirm: function () { return true },
                 addEventListener: function () {},
                 location: {reload: function () {}}};
global.document = {getElementById: mkEl, addEventListener: function () {},
  createElement: function () { return {textContent: '',
    get innerHTML() { return String(this.textContent).replace(/&/g, '&amp;')
      .replace(/</g, '&lt;').replace(/>/g, '&gt;') }} },
  querySelector: function () { return mkEl('q') },
  querySelectorAll: function () { return [] }};
var FORMS = __FORMS__, FAMS = __FAMS__;
var ANSWER = null;                 // what the next fetch answers with
var POSTED = [], PARAMS_DOWN = false;
global.fetch = function (path, opt) {
  if (opt && opt.body) POSTED.push({path: path, body: JSON.parse(opt.body)});
  if (PARAMS_DOWN && (path || '').indexOf('/api/train/params') === 0)
    return Promise.resolve({ok: false, status: 500,
      json: function () { return Promise.resolve({error: 'down'}) }});
  var m = /family=([a-z]+)/.exec(path || '');
  var body = (path || '').indexOf('/api/train/params') === 0
    ? FORMS[m && m[1]] : {families: FAMS, datasets: [], jobs: [], lanes: {}};
  return Promise.resolve({ok: true, status: 200,
    json: function () { return Promise.resolve(body) }}) };
global.setTimeout = function () { return 0 };
global.clearTimeout = function () {};
global.setInterval = function () { return 0 };
__SCRIPT__
function settle() { return new Promise(function (r) { setImmediate(r) })
  .then(function () { return new Promise(function (r) { setImmediate(r) }) })
  .then(function () { return new Promise(function (r) { setImmediate(r) }) }) }
var bad = [];
STATE = {families: FAMS, datasets: [], jobs: [], lanes: {}};
function form(fam) { FAM = fam; SEEN['pextra'] = undefined; loadParams();
                     return settle() }
settle().then(function () {
  return form('leash');
}).then(function () {
  // A ViT FORM OFFERS NO YOLO SIZES. The leash model is a DINOv3 fine-tune;
  // a yolo26x-cls pill there hands the next run a different network, and
  // the launcher refuses --weights for the ViT trainer anyway.
  var w = SEEN['wsel'].innerHTML;
  if (w.indexOf('data-w') >= 0 || /yolo26/.test(w))
    bad.push('the ViT form still offers YOLO size pills: ' + w.slice(0, 160));
  if (w.indexOf('DINOv3 ViT-L/16 (fine-tune of the last 4 blocks)') < 0)
    bad.push('the ViT form does not name the DINOv3 starting point: '
             + w.slice(0, 160));
  if (WSEL !== '')
    bad.push('a ViT form would send starting weights '
             + JSON.stringify(WSEL));
  if (!SEEN['pextraw'].hidden)
    bad.push('the ultralytics cfg box is still offered on a ViT form');
  if ((SEEN['psub'].textContent || '').indexOf('promoted run') < 0)
    bad.push('the form does not say why its recipe came from where it did: '
             + JSON.stringify(SEEN['psub'].textContent));
  if (/ultralytics/.test(SEEN['psub'].textContent || ''))
    bad.push('a ViT form says it is an ultralytics recipe: '
             + JSON.stringify(SEEN['psub'].textContent));
  // ...and nothing typed into that box for a YOLO model rides along
  SEEN['pextra'] = {value: 'device=0'};
  SEEN['params'].querySelector = function () { return null };
  var over = overrides();
  if ('device' in over)
    bad.push('a ViT run would be sent the hidden ultralytics box: '
             + JSON.stringify(over));
  SEEN['pextra'] = undefined;
  // THE START REQUEST SAYS WHICH TRAINER ITS FORM WAS DRAWN FOR: the route
  // refuses a form drawn for another one (a tab open across the move)
  SEEN['dataset'].value = 'leash_prom';
  STATE.datasets = [];
  POSTED = [];
  SEEN['train']._h.click();
  var sent = POSTED.filter(function (p) {
    return p.path === '/api/train/start' })[0];
  if (!sent || sent.body.trainer !== 'vit')
    bad.push('the leash start does not say its form is the ViT one: '
             + JSON.stringify(sent && sent.body));
  return form('dogdet');
}).then(function () {
  // a form that fails to load keeps nothing of the last one: a size pill
  // picked on the detector, or its trainer, must not ride along with the
  // next model's Train click
  WSEL = 'yolo26x.pt';
  PARAMS_DOWN = true;
  return form('leash');
}).then(function () {
  PARAMS_DOWN = false;
  if (WSEL !== '' || TRAINER !== 'yolo' || PARAMS.trainer)
    bad.push('a failed form load kept the last form\'s state: WSEL '
             + JSON.stringify(WSEL) + ', TRAINER ' + TRAINER);
  return form('dogdet');
}).then(function () {
  // THE DETECTOR'S DEFAULT PILL NAMES THE REAL START: the promoted
  // checkpoint it fine-tunes from, not "whatever the recipe used:
  // yolo26x.pt".
  var w = SEEN['wsel'].innerHTML;
  if (w.indexOf('the promoted detector: data/engines/'
                + 'yolo26x_dogdet_20261104.pt') < 0)
    bad.push('the detector default pill does not name the promoted '
             + 'checkpoint: ' + w.slice(0, 200));
  if (w.indexOf('data-w="yolo26x.pt"') < 0)
    bad.push('the detector lost its size pills: ' + w.slice(0, 160));
  if (SEEN['pextraw'].hidden)
    bad.push('the ultralytics cfg box is hidden on a YOLO form');
  // ...and a fallback start is not dressed up as the promoted one
  FORMS.dogdet = FORMS.dogdet_fallback;
  return form('dogdet');
}).then(function () {
  var w = SEEN['wsel'].innerHTML;
  if (w.indexOf('promoted detector') >= 0 || w.indexOf('>promoted<') >= 0)
    bad.push('a detector that fell back to yolo26x.pt is labelled the '
             + 'promoted detector: ' + w.slice(0, 200));
  if (w.indexOf('is not on this machine') < 0)
    bad.push('the fallback start does not say why: ' + w.slice(0, 260));
  return form('dogbin');
}).then(function () {
  // a bare architecture name is not the promoted model, and is not called it
  var w = SEEN['wsel'].innerHTML;
  if (w.indexOf('promoted') >= 0)
    bad.push('the gate pill calls yolo26x-cls.pt the promoted model: '
             + w.slice(0, 200));
  if (w.indexOf('whatever the recipe used: yolo26x-cls.pt') < 0)
    bad.push('the gate pill does not say what it starts from: '
             + w.slice(0, 200));
  if ((SEEN['psub'].textContent || '').indexOf('best-scoring run') < 0)
    bad.push('the fallback source is not said: '
             + JSON.stringify(SEEN['psub'].textContent));
  // THE PROMOTED MODEL'S DATASET IS THE DEFAULT, marked, over a newer build
  FAM = 'leash';
  STATE.datasets = [_ds('leash_new', '2026-11-21T10:00:00'),
                    _ds('leash_prom', '2026-11-15T10:00:00')];
  SEEN['dataset'].value = '';
  paintDatasets();
  if (SEEN['dataset'].value !== 'leash_prom')
    bad.push('the dataset picker starts on ' + JSON.stringify(
      SEEN['dataset'].value) + ', not on the promoted model\'s dataset');
  if (SEEN['dataset'].innerHTML.indexOf(
        'leash_prom — 2026-11-15 10:00 · 10 images (promoted model\'s '
        + 'dataset)') < 0)
    bad.push('the promoted model\'s dataset is not marked as such: '
             + SEEN['dataset'].innerHTML.slice(0, 300));
  // ...and a family whose registry names none keeps the newest
  FAM = 'dogdet';
  STATE.datasets = [_ds('det_new', '2026-11-21T10:00:00'),
                    _ds('det_old', '2026-11-01T10:00:00')];
  STATE.datasets.forEach(function (d) { d.family = 'dogdet' });
  SEEN['dataset'].value = '';
  paintDatasets();
  if (SEEN['dataset'].value !== 'det_new')
    bad.push('with no promoted dataset the picker did not start on the '
             + 'newest: ' + JSON.stringify(SEEN['dataset'].value));
  // A ViT RUN IS NEVER OFFERED A RESUME, even one that stopped half way
  function rowFor(trainer) {
    STATE.jobs = [{id: 'j', state: 'failed', meta: {family: 'leash'},
                   argv: [], run: {name: 'r', resumable: true, epochs: 2,
                                   metrics: null, trainer: trainer}}];
    paintJobs();
    return SEEN['jobs'].innerHTML || '';
  }
  if (rowFor('vit').indexOf('data-resume') >= 0)
    bad.push('a ViT run is offered a resume');
  // a detector run with no size picked started from the promoted detector
  STATE.jobs = [{id: 'd', kind: 'train', state: 'running',
                 meta: {family: 'dogdet'}, argv: [],
                 run: {name: 'r', epochs: 1, metrics: null,
                       trainer: 'yolo'}}];
  paintJobs();
  if ((SEEN['live'].innerHTML || '').indexOf('promoted detector') < 0)
    bad.push('a detector run on the default start is chipped as '
             + 'inherited weights');
  if (rowFor('yolo').indexOf('data-resume') < 0)
    bad.push('a YOLO run that fell over lost its resume');
}).then(function () {
  if (bad.length) { bad.forEach(function (b) { console.log('FAIL ' + b) });
                    process.exit(1) }
  console.log('ok');
}).catch(function (e) { console.log('FAIL the drive threw ' + e); 
                        process.exit(1) });
function _ds(id, iso) {
  return {id: id, family: 'leash', bundle: true, label_studio: 5,
          built_at_iso: iso, counts: {total: 10, splits: {
            train: {total: 10, share: 1.0, classes: {a: 10}}}}};
}
""".replace('__SCRIPT__', script).replace(
        '__FORMS__', json.dumps({'leash': VIT_FORM, 'dogdet': DET_FORM,
                                 'dogdet_fallback': DET_FALLBACK,
                                 'dogbin': BIN_FORM})).replace(
        '__FAMS__', json.dumps(FAMS))
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, 'trainer.js')
        with open(js, 'w', encoding='utf-8') as fh:
            fh.write(drive)
        got = subprocess.run(['node', js], capture_output=True, text=True,
                             timeout=90)
    out = []
    for line in (got.stdout or '').splitlines():
        if line.startswith('FAIL '):
            out.append('the recipe form: ' + line[5:])
    if got.returncode and not out:
        out.append('the recipe-form probe died: %s'
                   % ((got.stderr or got.stdout or '').strip()[:300],))
    return out


def _with_root(fn):
    """Run fn(tmp) with TRAINING_ROOT pointed at a fresh temporary root."""
    tmp = tempfile.mkdtemp(prefix='adv_tp_vit_')
    old = os.environ.get('TRAINING_ROOT')
    os.environ['TRAINING_ROOT'] = tmp
    try:
        return fn(tmp)
    finally:
        if old is None:
            os.environ.pop('TRAINING_ROOT', None)
        else:
            os.environ['TRAINING_ROOT'] = old
        shutil.rmtree(tmp, ignore_errors=True)


def _vit_run(tmp, name='leash_x_20261122-1200'):
    """A ViT run directory shaped the way train_leash_vit.py leaves one."""
    run = os.path.join(tmp, 'runs', 'vit', 'leash-models', name)
    os.makedirs(os.path.join(run, 'bundle'))
    with open(os.path.join(run, 'args.yaml'), 'w') as fh:
        fh.write('framing: pad050\nepochs: 12\nstop_at: 4\nbatch: 16\n')
    with open(os.path.join(run, 'results.csv'), 'w') as fh:
        fh.write('epoch,train_loss,lr\n1,0.32,0.001\n2,0.18,0.00098\n')
    open(os.path.join(run, 'trainable.pt'), 'w').close()
    open(os.path.join(run, 'config.json'), 'w').close()
    return run


class _OldLauncher:
    """A train_model that knows nothing of the ViT trainer: runs_root() is
    the YOLO project, resumable() says yes to anything, and there is no
    resume_refusal(). The page must still find a ViT run and refuse it a
    resume on its own -- the guards below are graded against this, so they
    cannot pass on the strength of whatever the real launcher does."""
    PROJECTS = {'dogdet': {'task': 'detect', 'project': 'dogdetection'},
                'dogbin': {'task': 'classify', 'project': 'dog-bin'},
                'leash': {'task': 'classify', 'project': 'leash-models'}}

    def runs_root(self, family, trainer=None):
        import build_dataset as bd
        spec = self.PROJECTS[family]
        return os.path.join(bd.training_root(), 'runs', spec['task'],
                            spec['project'])

    def resumable(self, family, name):
        return '/somewhere/weights/last.pt'


def _vit_state_checks(tp, tm=None):
    """What the page reads off a ViT run: found, scored, never resumable."""
    if tm is None:
        return (_vit_state_checks(tp, 'real') +
                _vit_state_checks(tp, _OldLauncher()))
    saved = tp._tm
    if tm != 'real':
        tp._tm = lambda: tm
    try:
        return [('(against %s) ' % ('the launcher' if tm == 'real' else
                                    'a launcher with no ViT trainer')) + x
                for x in _with_root(_vit_state_body(tp))]
    finally:
        tp._tm = saved


def _vit_state_body(tp):
    def body(tmp):
        out = []
        run = _vit_run(tmp)
        # something called last.pt in it changes nothing: the ViT trainer
        # cannot continue a run, whatever a file name suggests
        os.makedirs(os.path.join(run, 'weights'))
        open(os.path.join(run, 'weights', 'last.pt'), 'w').close()
        got = tp._run_state('leash', os.path.basename(run))
        if not got:
            return ['a ViT run under runs/vit/leash-models is not found from '
                    'the job that produced it']
        if got.get('trainer') != 'vit':
            out.append('a ViT run is not reported as one: %r'
                       % (got.get('trainer'),))
        if not (got.get('weights') or '').endswith('trainable.pt'):
            out.append('a ViT run does not name the trainable.pt it saved: '
                       '%r' % (got.get('weights'),))
        # the schedule is 12 epochs long and the run stops at 4
        if got.get('total_epochs') != 4:
            out.append('a ViT run that stops at 4 epochs is drawn against '
                       '%r' % (got.get('total_epochs'),))
        if got.get('epochs') != 2:
            out.append('a ViT run does not say how far it got: %r'
                       % (got.get('epochs'),))
        if got.get('resumable'):
            out.append('a ViT run is reported resumable')
        why = tp.resume_refusal('leash', os.path.basename(run)) or ''
        if 'ViT' not in why or 'cannot be resumed' not in why:
            out.append('a ViT run is not refused a resume for what it is: '
                       '%r' % (why,))
        # ...and a YOLO run of the same family is not refused for it
        yolo = os.path.join(tmp, 'runs', 'classify', 'leash-models', 'yrun')
        os.makedirs(os.path.join(yolo, 'weights'))
        open(os.path.join(yolo, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(yolo, 'args.yaml'), 'w') as fh:
            fh.write('epochs: 100\n')
        if tp.resume_refusal('leash', 'yrun') is not None:
            out.append('a YOLO leash run is refused a resume as a ViT run')
        st = tp._run_state('leash', 'yrun')
        if not st or st.get('trainer') != 'yolo' or \
                not (st.get('weights') or '').endswith('last.pt'):
            out.append('a YOLO leash run is no longer found beside the ViT '
                       'root: %r' % (st,))
        return out
    return body


def _promoted_checks(tp):
    """Which dataset each family's promoted model was trained on."""
    tmp = tempfile.mkdtemp(prefix='adv_tp_best_')
    old = tp.BEST_MODELS
    try:
        tp.BEST_MODELS = os.path.join(tmp, 'best_models.json')
        with open(tp.BEST_MODELS, 'w') as fh:
            json.dump({'projects': {
                'dogdetection': {'best': {
                    'run': 'det_run', 'weights': 'data/engines/x.pt'}},
                'dog-bin': {'best': {'run': 'bin_run',
                                     'dataset': 'dogbin_prom'}},
                'leash-models': {'best': {'run': 'vit_run',
                                          'dataset': 'leash_prom',
                                          'trainer': 'vit'}}}}, fh)
        out = []
        got = {k: tp.promoted(k) for k in tp.ORDER}
        if (got['dogbin'] or {}).get('dataset') != 'dogbin_prom':
            out.append('the gate\'s promoted dataset is not read: %r'
                       % (got['dogbin'],))
        if (got['leash'] or {}).get('dataset') != 'leash_prom':
            out.append('the leash model\'s promoted dataset is not read: %r'
                       % (got['leash'],))
        if (got['dogdet'] or {}).get('dataset') is not None:
            out.append('a dataset was invented for the detector, whose entry '
                       'names none: %r' % (got['dogdet'],))
        if (got['dogdet'] or {}).get('weights') != 'data/engines/x.pt':
            out.append('the detector\'s promoted weights are not read, so '
                       'the pill cannot say it starts from them: %r'
                       % (got['dogdet'],))
        fams = {f['key']: f.get('promoted')
                for f in tp.overview()['families']}
        if (fams.get('leash') or {}).get('dataset') != 'leash_prom':
            out.append('the overview does not carry the promoted dataset: %r'
                       % (fams,))
        # a registry that is missing or unreadable is no promoted model, not
        # a page that will not draw
        for junk in ('{not json', json.dumps({'projects': []}),
                     json.dumps({'projects': {'dog-bin': {'best': None}}})):
            with open(tp.BEST_MODELS, 'w') as fh:
                fh.write(junk)
            try:
                if tp.promoted('dogbin') is not None:
                    out.append('a broken registry %r still names a promoted '
                               'model' % (junk[:30],))
            except Exception as e:          # noqa: BLE001
                out.append('a broken registry %r throws %s'
                           % (junk[:30], type(e).__name__))
        return out
    finally:
        tp.BEST_MODELS = old
        shutil.rmtree(tmp, ignore_errors=True)


def _resume_route_checks(tp, d):
    """The resume ROUTE refuses a ViT run before a job is recorded."""
    made = []

    class FakeJobs:
        LANES = ('build', 'train')

        def submit(self, kind, argv, lane, label='', by='', meta=None, **kw):
            made.append(argv)
            return {'ok': True, 'job': {'id': 'probe'}, 'message': ''}

    def body(tmp):
        run = _vit_run(tmp)
        # even a ViT run with something called last.pt in it: the trainer
        # cannot continue it, whatever a file name suggests
        os.makedirs(os.path.join(run, 'weights'))
        open(os.path.join(run, 'weights', 'last.pt'), 'w').close()
        saved = d._TRAIN.get('mod'), d._TRAIN.get('tried')
        d._TRAIN.update(mod=tp, tried=True)
        try:
            got = d._train_resume(FakeJobs(), {'family': 'leash',
                                               'run': os.path.basename(run)},
                                  'boss')
        finally:
            d._TRAIN.update(mod=saved[0], tried=saved[1])
        out = []
        err = got.get('error') or ''
        if 'ViT' not in err or 'cannot be resumed' not in err:
            out.append('the resume route did not refuse a ViT run as one: '
                       '%r' % (got,))
        if made:
            out.append('a job was recorded for a ViT resume: %r' % (made,))
        return out
    return _with_root(body)


def _resume_lock_checks(d, break_run_dir=False):
    """A YOLO leash run, resumed while the leash trainer is the ViT one,
    still locks the dataset it reads. runs_root('leash') is the ViT root
    then, and the route looked the run up there: no args.yaml, no dataset in
    the job's meta, and the delete button free to take the dataset out from
    under the resumed run. break_run_dir is the mutant: the launcher's
    run_dir() gone, which is exactly the old lookup."""
    import train_model as tm
    made = []

    class FakeJobs:
        LANES = ('build', 'train')

        def submit(self, kind, argv, lane, label='', by='', meta=None, **kw):
            made.append(dict(meta or {}))
            return {'ok': True, 'job': {'id': 'probe'}, 'message': ''}

    def body(tmp):
        if tm.trainer_of('leash') != 'vit':
            return ['the registry no longer names the ViT trainer for leash, '
                    'so this check tests nothing']
        name = 'leash_y_20261122-1200'
        run = os.path.join(tmp, 'runs', 'classify', 'leash-models', name)
        ds = os.path.join(tmp, 'leash_20261115_aaaaaa')
        os.makedirs(os.path.join(run, 'weights'))
        os.makedirs(ds)
        open(os.path.join(run, 'weights', 'last.pt'), 'w').close()
        with open(os.path.join(run, 'args.yaml'), 'w') as fh:
            fh.write('data: %s\nepochs: 3\n' % (ds,))
        with open(os.path.join(run, 'results.csv'), 'w') as fh:
            fh.write('epoch,metrics/accuracy_top1\n1,0.5\n')
        saved = getattr(tm, 'run_dir', None)
        if break_run_dir:
            del tm.run_dir
        try:
            got = d._train_resume(FakeJobs(), {'family': 'leash', 'run': name},
                                  'boss')
        finally:
            if break_run_dir:
                tm.run_dir = saved
        if not got.get('ok') or not made:
            return ['a stopped YOLO leash run was not resumed: %r' % (got,)]
        if made[0].get('dataset') != os.path.basename(ds):
            return ['a resumed YOLO leash run locks dataset %r, not %r: the '
                    'route looked for the run under the ViT root'
                    % (made[0].get('dataset'), os.path.basename(ds))]
        return []
    return _with_root(body)


def _start_trainer_checks(d, start=None):
    """The START route refuses, before a job is recorded, what the ViT
    launcher would refuse a second later: a form drawn for another trainer
    (a tab open from before the leash model's move, whose epochs=200 is a
    valid ViT key too), a size pill, a vit_python that is not there. A YOLO
    family's form from before the trainer field existed still starts.
    `start` is the route under test (a mutant's, or the dashboard's)."""
    import train_model as tm
    start = start or d._train_start
    made = []

    class FakeJobs:
        LANES = ('build', 'train')

        def submit(self, kind, argv, lane, label='', by='', meta=None, **kw):
            made.append(argv)
            return {'ok': True, 'job': {'id': 'probe'}, 'message': ''}

    def body(tmp):
        if tm.trainer_of('leash') != 'vit':
            return ['the registry no longer names the ViT trainer for leash, '
                    'so this check tests nothing']
        for name, fam, pad in (('leash_20261122_aaaaaa', 'leash', True),
                               ('dogbin_20261122_bbbbbb', 'dogbin', False)):
            ds = os.path.join(tmp, name)
            os.makedirs(os.path.join(ds, 'train', 'x'))
            os.makedirs(os.path.join(ds, 'bundle'))
            if pad:
                os.makedirs(os.path.join(ds, 'pad050'))
            with open(os.path.join(ds, 'bundle', 'manifest.json'), 'w') as fh:
                json.dump({'family': fam}, fh)
        out = []
        old_py = os.environ.get('VIT_PYTHON')
        os.environ['VIT_PYTHON'] = sys.executable
        try:
            leash = {'family': 'leash', 'dataset': 'leash_20261122_aaaaaa',
                     'params': {'epochs': '200'}}
            for what, extra, env_py, want in (
                    ('a form with no trainer (drawn before the move)', {},
                     None, 'out of date'),
                    ('a YOLO form for the ViT trainer', {'trainer': 'yolo'},
                     None, 'out of date'),
                    ('a size pill', {'trainer': 'vit',
                                     'weights': 'yolo26x-cls.pt'},
                     None, 'not taken by the ViT trainer'),
                    ('no vit_python', {'trainer': 'vit'},
                     os.path.join(tmp, 'no_such_python'), 'vit_python')):
                if env_py:
                    os.environ['VIT_PYTHON'] = env_py
                made[:] = []
                got = start(FakeJobs(), dict(leash, **extra), 'boss')
                os.environ['VIT_PYTHON'] = sys.executable
                if want not in (got.get('error') or '') or made:
                    out.append('the start route took %s: %r, %d job(s)'
                               % (what, got, len(made)))
            made[:] = []
            got = start(FakeJobs(), dict(leash, trainer='vit'), 'boss')
            if not got.get('ok') or len(made) != 1:
                out.append('a current ViT form was refused: %r' % (got,))
            made[:] = []
            got = start(FakeJobs(), {'family': 'dogbin',
                                     'dataset': 'dogbin_20261122_bbbbbb',
                                     'params': {}}, 'boss')
            if not got.get('ok') or len(made) != 1:
                out.append('a YOLO family\'s form with no trainer field was '
                           'refused: %r' % (got,))
        finally:
            if old_py is None:
                os.environ.pop('VIT_PYTHON', None)
            else:
                os.environ['VIT_PYTHON'] = old_py
        return out
    return _with_root(body)


def _broken_registry_checks(tp):
    """train_model refuses a best_models.json that will not parse with a
    SystemExit -- which `except Exception` does not catch, and the page's
    job rows ask it for the leash runs root. The page still finds the runs
    it can spell without it, and says nothing worse than that."""
    import train_model as tm

    def body(tmp):
        broken = os.path.join(tmp, 'best_models.json')
        with open(broken, 'w') as fh:
            fh.write('{"projects": ')
        saved = tm.REGISTRY
        tm.REGISTRY = broken
        try:
            got = tp._run_roots('leash')
        except BaseException as e:        # noqa: BLE001 - SystemExit too
            return ['a broken best_models.json took the page down with it: '
                    '%s: %s' % (type(e).__name__, e)]
        finally:
            tm.REGISTRY = saved
        if not got:
            return ['with a broken best_models.json the page finds no run '
                    'root at all']
        return []
    return _with_root(body)


def _mutant_fn(d, name, old, new):
    """One dashboard function re-compiled with `old` -> `new`, against a
    copy of the module's globals (the loaded module is left alone)."""
    import inspect
    fn = getattr(d, name)
    src = inspect.getsource(fn)
    if src.count(old) != 1:
        raise AssertionError('mutant anchor %r found %d times in %s -- '
                             'update the mutant' % (old[:60], src.count(old),
                                                    name))
    ns = dict(fn.__globals__)
    exec(compile(src.replace(old, new), fn.__code__.co_filename, 'exec'), ns)
    return ns[name]


# (what is broken, old, new) in dashboard._train_start
START_MUTANTS = [
    ('a form for another trainer accepted',
     "        if sent != trainer and (sent or trainer != 'yolo'):",
     '        if False:'),
    ('a size pill accepted for the ViT trainer',
     "            if size:\n                return {'error': '--weights is "
     "not taken",
     "            if False:\n                return {'error': '--weights is "
     "not taken"),
    ('vit_python not checked before a job is recorded',
     '            tm.vit_python()\n', '            pass\n'),
]


def _mutant_tp(old, new):
    """train_page with one guard broken, loaded from a temporary copy.

    The copy sits in a tools/dashboard/ of its own, so its REPO is a temp
    directory and nothing it could write lands in the repo.
    """
    import train_page as tp
    with open(tp.__file__) as fh:
        src = fh.read()
    if src.count(old) != 1:
        raise AssertionError('mutant anchor %r found %d times -- update the '
                             'mutant' % (old[:60], src.count(old)))
    top = tempfile.mkdtemp(prefix='adv_tp_mut_')
    try:
        d = os.path.join(top, 'tools', 'dashboard')
        os.makedirs(d)
        path = os.path.join(d, 'train_page.py')
        with open(path, 'w') as fh:
            fh.write(src.replace(old, new))
        spec = importlib.util.spec_from_file_location('train_page_mutant',
                                                      path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        # loaded is loaded: nothing in the module reads its own file again
        shutil.rmtree(top, ignore_errors=True)
    mod.BEST_MODELS = tp.BEST_MODELS
    return mod


# (what is broken, where: 'html' or 'py', old, new, which check bites)
PAGE_MUTANTS = [
    ('YOLO size pills drawn on a ViT form', 'html',
     "  if(TRAINER==='vit'){\n    $('wsel')", "  if(false){\n    $('wsel')",
     'drive'),
    ('the trainer ignored from show-defaults', 'html',
     "TRAINER=j.trainer==='vit'?'vit':'yolo';", "TRAINER='yolo';", 'drive'),
    ('the promoted-detector tooltip dropped', 'html',
     "var prom=src?src==='promoted':isPromotedStart(inherited);",
     'var prom=false;', 'drive'),
    ('a fallback start called the promoted one', 'html',
     "var prom=src?src==='promoted':isPromotedStart(inherited);",
     'var prom=true;', 'drive'),
    ('the gate matched as promoted on any name', 'html',
     "return String(w).split('/').pop()===String(p).split('/').pop();",
     'return true;', 'drive'),
    ('the promoted dataset not the default', 'html',
     '  rows.forEach(function(d){if(prom&&d.id===prom&&!d.unfinished)'
     'pick=d.id});\n', '', 'drive'),
    ('resume offered on a ViT run', 'html',
     "j.run.trainer!=='vit'&&", '', 'drive'),
    ('the ultralytics box sent to a ViT run', 'html',
     "  if(TRAINER==='vit')return out;\n", '', 'drive'),
    ('inherited_why never shown', 'html',
     "var why=j.inherited_why?' ('+j.inherited_why+')':'';", "var why='';",
     'drive'),
    ('the ViT runs root not searched', 'py',
     'for root in first + [yolo, vit]:',
     'for root in first + [yolo]:', 'state'),
    ('a ViT run reported resumable', 'py',
     "    if trainer == 'vit':\n        out['resumable'] = False",
     "    if False:\n        out['resumable'] = False", 'state'),
    ('a ViT run drawn against its 12-epoch schedule', 'py',
     'if stop_at and stop_at > 0:', 'if False:', 'state'),
    ('a ViT run\'s trainable.pt not named', 'py',
     "for cand in ((vit,) if trainer == 'vit' else (best, last)):",
     'for cand in (best, last):', 'state'),
    ('resume_refusal never refusing', 'py',
     "    if trainer != 'vit':\n        return None",
     "    if True:\n        return None", 'route'),
    ('the trainer not sent with a start', 'html',
     "params:over,trainer:TRAINER};", "params:over};", 'drive'),
    ('a failed form load keeps the last form', 'html',
     "    FIELDS=[]; PARAMS={}; TRAINER='yolo'; WSEL='';",
     '    FIELDS=[];', 'drive'),
    ('a default detector start chipped as inherited weights', 'html',
     "(m.family==='dogdet'\n                                   ?'promoted "
     "detector':'inherited weights')",
     "('inherited weights')", 'drive'),
    ('a SystemExit from train_model taking the page down', 'py',
     '        first = [tm.runs_root(family)]\n    except (Exception, '
     'SystemExit):',
     '        first = [tm.runs_root(family)]\n    except Exception:',
     'broken'),
    ('the promoted dataset not read', 'py',
     "out = {k: best.get(k) for k in ('run', 'dataset', 'weights',",
     "out = {k: best.get(k) for k in ('run', 'weights',", 'promoted'),
]


def recipe_checks(bad, d):
    """The page against the promoted recipes, and a mutant per guard."""
    import train_page as tp
    html = tp.page_html(account=('', ''))
    bad.extend(_trainer_drive(html))
    bad.extend(_vit_state_checks(tp))
    bad.extend(_promoted_checks(tp))
    bad.extend(_resume_route_checks(tp, d))
    bad.extend(_resume_lock_checks(d))
    bad.extend(_start_trainer_checks(d))
    bad.extend(_broken_registry_checks(tp))
    for what, old, new in START_MUTANTS:
        try:
            got = _start_trainer_checks(
                d, _mutant_fn(d, '_train_start', old, new))
        except AssertionError as e:
            bad.append('mutant "%s": %s' % (what, e))
            continue
        if not got:
            bad.append('mutant "%s": the check still passes -- it proves '
                       'nothing' % (what,))
    if not _resume_lock_checks(d, break_run_dir=True):
        bad.append('mutant "the resume route looks a YOLO leash run up under '
                   'the ViT root": the check still passes -- it proves '
                   'nothing')
    if shutil.which('node') is None:
        print('SKIP the page-script mutants: node is not on PATH')
    caught = 0
    for what, where, old, new, check in PAGE_MUTANTS:
        try:
            if where == 'html':
                if shutil.which('node') is None:
                    continue
                if html.count(old) != 1:
                    raise AssertionError('mutant anchor %r found %d times -- '
                                         'update the mutant'
                                         % (old[:60], html.count(old)))
                got = _trainer_drive(html.replace(old, new))
            else:
                mod = _mutant_tp(old, new)
                got = {'state': lambda: _vit_state_checks(mod),
                       'promoted': lambda: _promoted_checks(mod),
                       'route': lambda: _resume_route_checks(mod, d),
                       'broken': lambda: _broken_registry_checks(mod)}[check]()
        except AssertionError as e:
            bad.append('mutant "%s": %s' % (what, e))
            continue
        except Exception as e:            # noqa: BLE001
            got = ['threw %s' % (type(e).__name__,)]
        if not got:
            bad.append('mutant "%s": the check still passes -- it proves '
                       'nothing' % (what,))
        else:
            caught += 1
    print('%d of %d recipe-page mutants caught' % (caught, len(PAGE_MUTANTS)))


def main():
    bad = []
    try:
        d = load_dashboard()
    except Exception as e:                # noqa: BLE001
        print('FAIL could not load dashboard.py: %s: %s'
              % (type(e).__name__, e))
        return 1
    for fn, args in ((page_checks, ()), (outcome_checks, ()),
                     (route_checks, (d,)), (argv_checks, (d,)),
                     (recipe_checks, (d,))):
        try:
            fn(bad, *args)
        except Exception as e:            # noqa: BLE001
            bad.append('%s threw %s: %s' % (fn.__name__, type(e).__name__, e))
    if bad:
        for b in bad:
            print('FAIL ' + b)
        return 1
    print('the training page and every one of its routes answer a member '
          'with the same empty 404 a dead address gets, and a button turns '
          'into a list of arguments rather than a command line')
    return 0


if __name__ == '__main__':
    sys.exit(main())
