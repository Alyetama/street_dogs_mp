#!/usr/bin/env python3
"""The page that builds a dataset and trains a model on it.

Its own page rather than a card on the front one. This is three steps, a
parameter form and a live log; the front page is already seven sections tall,
and the run in progress is reported there by the training tracker either way,
so a card would have been the same thing twice with less room for it.

WHAT IT DOES NOT DO. It runs nothing itself. Every button submits a JOB --
tools/dashboard/jobs.py -- which is detached from this process, so the build
survives the tab being closed and the training survives the dashboard being
restarted. This page is a way to start those and a way to watch them, and if
it is closed the work carries on.

THE COMMANDS ARE SHOWN. Every action prints the argv it submitted into the
job's log, and the page shows it, because the answer to "what did that button
just do" should not be "read the source". Everything here can be run from a
terminal with the same arguments.
"""
import html
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))

import build_dataset as bd                                    # noqa: E402
import jobs                                                   # noqa: E402
import work_strip                                             # noqa: E402


def esc(v):
    return html.escape('' if v is None else str(v), quote=True)


# The service the dashboard runs as, and the only setting standing between
# `systemctl restart` and every job it has started.
UNIT = 'street-dogs-dashboard.service'
UNIT_FILE = os.path.join(REPO, 'tools', 'dashboard', UNIT)
_UNIT = {'at': 0.0, 'got': None}


def service_state(ttl=120.0):
    """Whether stopping the dashboard would take a job with it.

    THE REAL FIX IS ELSEWHERE. Jobs now start inside a transient scope of
    their own under the user manager (jobs.py), so the system unit's kill mode
    no longer decides whether a training survives a restart -- three of them
    died before that was true, at epochs 79, 80 and 12. What is left here is
    the case that scope cannot cover: a machine with no user manager to make
    one, where a job is a plain orphan in the dashboard's own control group
    and the kill mode is once again the only thing between it and
    `systemctl restart`.

    So this reports the INSTALLED unit's kill mode -- the repo's copy proves
    nothing about this machine -- and the page raises it only when a job that
    is actually running is not in a scope. None when there is no systemd unit
    to ask about: somebody running the dashboard from a terminal is not
    misconfigured.
    """
    now = time.time()
    if _UNIT['got'] is not None and now - _UNIT['at'] < ttl:
        return _UNIT['got']
    got = None
    try:
        out = subprocess.run(
            ['systemctl', 'show', '-p', 'KillMode', '-p', 'LoadState',
             '--value', UNIT], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            bits = [x.strip() for x in (out.stdout or '').splitlines()
                    if x.strip()]
            # `show` prints the properties in the order it knows them, not the
            # order asked; LoadState is the word that is not a kill mode.
            modes = {'control-group', 'process', 'mixed', 'none'}
            mode = next((b for b in bits if b in modes), None)
            loaded = next((b for b in bits if b not in modes), None)
            if mode and loaded == 'loaded':
                got = {'unit': UNIT, 'kill_mode': mode,
                       'ok': mode in ('process', 'mixed'),
                       'fix': 'sudo cp %s /etc/systemd/system/%s && '
                              'sudo systemctl daemon-reload'
                              % (os.path.relpath(UNIT_FILE, REPO), UNIT)}
    except (OSError, ValueError, subprocess.SubprocessError):
        got = None
    _UNIT.update(at=now, got=got)
    return got


# The three models, in the order the pipeline runs them: the detector finds
# boxes, the gate throws away what is not a dog, the leash model reads what is
# left. Presented that way because it is the order somebody retrains them in.
ORDER = ('dogdet', 'dogbin', 'leash')

# The registry of promoted models. Read here for one thing only: which
# dataset the promoted model of each family was trained on, so the dataset
# picker can start on it instead of on whatever was built last.
BEST_MODELS = os.path.join(REPO, 'data', 'best_models.json')

# The words a ViT run is refused a resume with, when train_model has none of
# its own to offer (its resume_refusal() is preferred: the launcher is the
# thing that cannot resume it, so its words are the ones to show).
VIT_NO_RESUME = ('ViT runs cannot be resumed -- start a new run. The ViT '
                 'trainer writes no per-epoch checkpoint to continue from.')


def _tm():
    """train_model, imported when first needed and never at page load: it is
    the launcher, and a page that cannot import it must still draw."""
    try:
        import train_model as tm
        return tm
    except Exception:                     # noqa: BLE001 - a page, not a tool
        return None


def promoted(family):
    """The promoted model's registry entry for this family, or None.

    THE DATASET PICKER STARTS ON THE PROMOTED MODEL'S DATASET. The newest
    build is the default only when the registry names none: a retrain of the
    promoted model is the common case, and starting it on a dataset built five
    minutes ago for some experiment is how a recipe gets replayed on the wrong
    data without anybody noticing. Only what the page draws is returned --
    never the whole entry, whose notes run to paragraphs.
    """
    tm = _tm()
    try:
        project = tm.PROJECTS[family]['project']
        with open(BEST_MODELS) as fh:
            best = json.load(fh)['projects'][project]['best']
    except (AttributeError, KeyError, TypeError, OSError, ValueError):
        return None
    if not isinstance(best, dict):
        return None
    out = {k: best.get(k) for k in ('run', 'dataset', 'weights', 'trainer',
                                    'vit_model')}
    for k, v in list(out.items()):
        if not isinstance(v, str) or not v:
            out[k] = None
    return out if any(out.values()) else None


def _run_roots(family):
    """Every directory a run of this family can live in, with its trainer.

    TWO TRAINERS, TWO ROOTS. A YOLO run lives where ultralytics puts it,
    runs/<task>/<project>/; the leash ViT trainer writes runs/vit/<project>/,
    because what it leaves behind is not an ultralytics run (no weights/, no
    last.pt) and nothing that walks the YOLO root should mistake it for one.
    A job only records the run's NAME, so the page looks in both. Both roots
    are spelled from the training root here as well as asked of train_model,
    so a launcher whose runs_root() answers with either one -- the leash
    family's follows its promoted trainer -- still leaves the other findable.
    """
    tm = _tm()
    if tm is None:
        return []
    out = []
    try:
        spec = tm.PROJECTS[family]
        base = os.path.join(bd.training_root(), 'runs')
        yolo = os.path.join(base, spec['task'], spec['project'])
        vit = os.path.join(base, 'vit', spec['project'])
    except Exception:                     # noqa: BLE001 - a page, not a tool
        return out
    # The launcher's own answer first, when it has one. SystemExit too:
    # train_model refuses a best_models.json that will not parse that way
    # (runs_root asks it which trainer leash has), and the page still finds
    # the runs in the two roots it can spell without it.
    try:
        first = [tm.runs_root(family)]
    except (Exception, SystemExit):       # noqa: BLE001 - a page, not a tool
        first = []
    for root in first + [yolo, vit]:
        if root and root not in [r for r, _ in out]:
            out.append((root, 'vit' if os.path.normpath(root) ==
                        os.path.normpath(vit) else 'yolo'))
    return out


def _find_run(family, name):
    """(path, trainer) of the run a job named, or (None, None)."""
    if not family or not name or os.sep in str(name) or \
            str(name).startswith('.'):
        return None, None
    for root, trainer in _run_roots(family):
        path = os.path.join(root, str(name))
        if os.path.isdir(path):
            return path, trainer
    return None, None


def resume_refusal(family, name):
    """Why this run cannot be resumed when the reason is its TRAINER, or None.

    Asked by the dashboard's resume route before anything else: the generic
    refusal there says the run "has no weights/last.pt", which is true of a
    ViT run and explains nothing -- it never writes one, by design. Decided
    by where the run is (the same lookup the job row uses, so the button and
    the route cannot disagree), and worded by the launcher's own
    resume_refusal() when it has one.
    """
    path, trainer = _find_run(family, name)
    if trainer != 'vit':
        return None
    msg = None
    try:
        msg = _tm().resume_refusal(family, name)
    except Exception:                     # noqa: BLE001 - an older launcher
        msg = None
    return msg if isinstance(msg, str) and msg else VIT_NO_RESUME


def overview(family=None):
    """Everything the page draws, in one answer.

    One request rather than four, because the four are read together and a
    page that assembles itself from four is a page with four ways to be half
    drawn.
    """
    fams = []
    for key in ORDER:
        spec = bd.FAMILIES[key]
        stores = {}
        for name, meta in bd.STORES.items():
            if key not in meta['for']:
                continue
            st = bd.store_state(name)
            stores[name] = {
                'lines': st['lines'],
                'files': (sum(len(x) for x in st['files'].values())
                          if isinstance(st['files'], dict)
                          else len(st['files'] or [])),
            }
        # THE HAND-DRAWN BOXES COUNT TOO. They are not a ledger in data/ --
        # every build fetches a fresh export from Label Studio and keeps it in
        # the bundle -- so the line above, which lists what a build reads,
        # was silently missing the only labels in this project a person drew
        # rather than corrected. How many came in last time is the honest
        # number to show before a build: the next export is fetched when the
        # button is pressed and will be that size or larger.
        # ONE PROJECT SERVES ALL THREE MODELS, so a build of any of them
        # says how big the last export was. Without the fallback the two
        # models that have not been built since the export chain landed
        # showed nothing at all, which reads as 'no hand-drawn boxes here'
        # -- the opposite of the truth.
        seen = None
        for rows in (bd.catalogue(key), bd.catalogue()):
            for row in rows:
                if row.get('label_studio'):
                    # WHAT THIS MODEL TAKES, not what the export holds. One
                    # export, three readings: the leash model is asked
                    # leashed or unleashed about a dog, so the goats and cows
                    # somebody boxed are not harder examples for it -- they
                    # are not examples at all, and counting them here would
                    # promise the build twice the data it will get.
                    per = row.get('label_studio_classes') or {}
                    if not isinstance(per, dict):
                        per = {}          # a hand-edited or truncated record
                    want = bd.ls_wanted(key)
                    mine = sum(v for k, v in per.items() if k in want)
                    seen = {'tasks': row['label_studio'], 'from': row['id'],
                            'at': row.get('built_at_iso'),
                            'mine': row.get('family') == key,
                            # a number, including zero: a model that takes
                            # nothing from an export it HAS read is not the
                            # same as a model with no export behind it, and
                            # both read as 'fetched at build' when this was
                            # None -- so a class added in Label Studio and
                            # dropped by every model looked like silence
                            'takes': mine,
                            'unit': 'boxes' if key == 'dogdet' else 'crops',
                            'skipped': sum(v for k, v in per.items()
                                           if k not in want) or None}
                    break
            if seen:
                break
        fams.append({'key': key, 'title': spec['title'], 'what': spec['what'],
                     'kind': spec['kind'], 'base': spec['base'],
                     'stores': stores, 'label_studio': seen,
                     'promoted': promoted(key)})
    return {
        'families': fams,
        'datasets': bd.catalogue(family),
        'jobs': [_job_row(j) for j in jobs.listing(limit=25)],
        'lanes': {lane: (lambda j: j and j['id'])(jobs.lane_holder(lane))
                  for lane in jobs.LANES},
        'service': service_state(),
    }


def _run_state(family, name):
    """What became of the run a job produced: the score, and the weights.

    Read from the run's own bundle, which is written even when the run falls
    over, with results.csv behind it for a run still going. Without this a
    training job that somebody waited hours for reported 'done, exit 0' and
    nothing else -- the score was in ultralytics' last screenful of log, and
    the weights were wherever the reader could work out they had gone.
    """
    if not family or not name:
        return None
    path, trainer = _find_run(family, name)
    if not path:
        return None
    out = {'name': str(name), 'path': path, 'metrics': None, 'error': None,
           'epochs': None, 'weights': None, 'resumed': False,
           'trainer': trainer}
    # The run's own record, and then whatever a resume wrote after it: the
    # first manifest still holds the error that interrupted the run, and a
    # resume that then succeeded left its outcome in resume.json. Reading only
    # the first one reported a finished run as still broken.
    for who in ('manifest.json', 'resume.json'):
        man = os.path.join(path, 'bundle', who)
        if not os.path.isfile(man):
            continue
        try:
            with open(man) as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        out['metrics'] = doc.get('metrics') or out['metrics']
        out['error'] = doc.get('error')
        if who == 'resume.json':
            out['resumed'] = True
    # The run's own epoch budget, off its args.yaml -- what turns "79
    # epochs so far" into a bar. Parsed flat, the way train_model reads it.
    # A ViT run's `epochs` is the length of its SCHEDULE, not of the run:
    # the recipe shapes a 12-epoch cosine and stops at `stop_at` (4), so a
    # bar against 12 would sit at a third when the run is finished.
    stop_at = None
    try:
        with open(os.path.join(path, 'args.yaml')) as fh:
            for line in fh:
                if line.startswith('epochs:'):
                    out['total_epochs'] = int(float(line.split(':', 1)[1]))
                elif line.startswith('stop_at:'):
                    stop_at = int(float(line.split(':', 1)[1]))
    except (OSError, ValueError):
        pass
    if stop_at and stop_at > 0:
        out['total_epochs'] = min(stop_at, out.get('total_epochs') or stop_at)
    csv = os.path.join(path, 'results.csv')
    if os.path.isfile(csv):
        try:
            with open(csv) as fh:
                head = fh.readline().strip().split(',')
                rows = [ln for ln in fh.read().splitlines() if ln.strip()]
            out['epochs'] = len(rows)
            if rows and not out['metrics']:
                # a run still going has no bundle metrics yet, and its last
                # written epoch is the only honest answer to "how is it doing"
                last = rows[-1].split(',')
                got = {}
                for key, value in zip(head, last):
                    try:
                        got[key.strip()] = float(value)
                    except ValueError:
                        pass
                out['metrics'] = got or None
        except OSError:
            pass
    # A ViT run is never offered a resume, whatever its directory holds: the
    # trainer cannot continue one, and the button would only buy a refusal.
    if trainer == 'vit':
        out['resumable'] = False
    else:
        try:
            out['resumable'] = bool(_tm().resumable(family, name))
        except Exception:                 # noqa: BLE001
            out['resumable'] = False
    best = os.path.join(path, 'weights', 'best.pt')
    last = os.path.join(path, 'weights', 'last.pt')
    # what the ViT trainer saves: the trained blocks and the head, which
    # leash_vit.load() puts back on the frozen DINOv3 base
    vit = os.path.join(path, 'trainable.pt')
    for cand in ((vit,) if trainer == 'vit' else (best, last)):
        if os.path.isfile(cand):
            out['weights'] = cand
            break
    return out


def _job_row(job):
    """One job as the page needs it -- never the environment, and never more
    of the record than a page has any use for."""
    return {'id': job.get('id'), 'kind': job.get('kind'),
            'lane': job.get('lane'), 'label': job.get('label'),
            'by': job.get('by'), 'state': job.get('state'),
            'created_at': job.get('created_at'),
            'started_at': job.get('started_at'),
            'ended_at': job.get('ended_at'),
            'exit_code': job.get('exit_code'),
            # Whether this run is in a control group of its own, and therefore
            # whether restarting the dashboard would take it with it. The page
            # says so on the running job, because the answer decides whether
            # somebody can safely restart the service while it runs.
            'detached': bool(job.get('detached')),
            'argv': job.get('argv'),
            'progress': jobs.progress(job.get('id') or ''),
            'run': _run_state((job.get('meta') or {}).get('family'),
                              (job.get('meta') or {}).get('run')),
            'meta': job.get('meta') or {}}


TRAIN_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Train &mdash; Street Dogs</title><style>
:root{--bg:#13151a;--panel:#1b2027;--panel2:#21262d;--bd:rgba(130,140,150,.13);
--tx:#eef1f4;--mut:#98a2ad;--dim:#69727d;--acc:#e8a645;--green:#43b581;
--red:#ef5350;
--num:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);-webkit-font-smoothing:antialiased;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  line-height:1.5;padding:0 22px 80px}
.wrap{max-width:1180px;margin:0 auto}
a{color:inherit}
header{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap;
  padding:22px 0 16px;border-bottom:1px solid var(--bd);margin-bottom:18px}
h1{font-size:20px;font-weight:660;letter-spacing:-.3px}
.sub{color:var(--dim);font-size:12.5px;margin-top:3px;max-width:64ch}
.hdrend{display:flex;align-items:center;gap:12px;margin-left:auto}
.back{font-size:12px;color:var(--mut);text-decoration:none;
  border:1px solid var(--bd);border-radius:8px;padding:6px 11px}
.back:hover{color:var(--tx);border-color:rgba(130,140,150,.3)}
__ACCTCSS__
/* ── the three models, as one control ──
   A segmented picker rather than a dropdown: there are exactly three, they
   never change, and which one you are working on decides everything else on
   the page -- so it is worth the width to have it always readable. */
.models{display:flex;gap:2px;padding:3px;border:1px solid var(--bd);
  border-radius:12px;margin-bottom:20px;flex-wrap:wrap}
.model{flex:1 1 200px;text-align:left;background:0;border:0;cursor:pointer;
  font-family:inherit;color:var(--dim);padding:10px 14px;border-radius:9px;
  transition:background .12s,color .12s}
.model b{display:block;font-size:13.5px;font-weight:640;color:var(--mut)}
.model span{font-size:11.5px}
.model:hover{background:rgba(130,140,150,.06)}
.model.on{background:rgba(232,166,69,.13)}
.model.on b{color:var(--acc)}
.model.on span{color:var(--mut)}
.model:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
/* ── steps ──
   Numbered because this IS a sequence: there is no dataset to choose before
   one is built, and nothing to train before one is chosen. */
.step{background:var(--panel);border:1px solid var(--bd);border-radius:13px;
  padding:16px 18px;margin-bottom:14px}
.shead{display:flex;align-items:baseline;gap:11px;margin-bottom:11px}
.snum{font-family:var(--num);font-size:11px;color:var(--dim);
  border:1px solid var(--bd);border-radius:6px;padding:1px 7px}
.stitle{font-size:13.5px;font-weight:620}
.ssub{color:var(--dim);font-size:12px;margin-left:auto;text-align:right}
.btn{background:var(--panel2);border:1px solid var(--bd);color:var(--mut);
  border-radius:9px;padding:8px 14px;font-size:12.5px;cursor:pointer;
  font-family:inherit}
.btn:hover:not(:disabled){color:var(--tx);border-color:rgba(130,140,150,.32)}
.btn:disabled{opacity:.45;cursor:default}
.btn.go{color:var(--acc);border-color:rgba(232,166,69,.4);font-weight:620}
.btn.go:hover:not(:disabled){background:rgba(232,166,69,.1)}
.btn.warn:hover:not(:disabled){color:var(--red);
  border-color:rgba(239,83,80,.4)}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
select,input{background:var(--panel2);border:1px solid var(--bd);
  color:var(--mut);border-radius:9px;padding:7px 9px;font-size:12.5px;
  font-family:inherit}
select:hover,input:hover{color:var(--tx)}
select:focus-visible,input:focus-visible{outline:2px solid var(--acc);
  outline-offset:1px}
.wide{width:100%;max-width:620px}
/* what a build would read, so the button is not a leap of faith */
.stores{display:flex;gap:8px 18px;flex-wrap:wrap;font-size:11.5px;
  color:var(--dim);margin-bottom:12px}
.stores b{color:var(--mut);font-family:var(--num);font-weight:620}
/* it comes off a server rather than out of data/, and the dotted rule under
   it is the only thing that says so */
.stores .fetched{border-bottom:1px dotted var(--bd);cursor:help}
/* ── the parameters ──
   Two columns of label and field, dense on purpose: thirty of them stacked
   one per row is a page nobody scrolls to the bottom of. Anything inherited
   from the last run is marked, because "why is this 1280" has an answer. */
.params{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
  gap:9px 16px;margin-bottom:14px}
/* A group header spans the grid. Only the expanded view draws them: six
   fields need no table of contents. */
.pgrp{grid-column:1/-1;font-size:10.5px;text-transform:uppercase;
  letter-spacing:.08em;color:var(--dim);margin:6px 0 -2px;
  border-bottom:1px solid var(--bd);padding-bottom:3px}
.pgrp:first-child{margin-top:0}
.p{display:flex;align-items:center;gap:8px;font-size:12px}
.p label{flex:1;color:var(--dim);white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis}
.p input,.p select{width:96px;flex:none;font-family:var(--num);
  font-size:12px;padding:5px 7px}
.p.inherited label{color:var(--mut)}
.p.inherited label::after{content:' \00b7';color:var(--acc)}
.p.changed input,.p.changed select{border-color:rgba(232,166,69,.5);
  color:var(--acc)}
.pmore{font-size:12px;color:var(--dim);background:0;border:0;cursor:pointer;
  font-family:inherit;padding:0}
.pmore:hover{color:var(--tx)}
.note{font-size:12px;color:var(--dim);margin-top:10px;max-width:76ch}
.note b{color:var(--mut);font-weight:600}
/* ── jobs ── */
.job{border:1px solid var(--bd);border-radius:11px;padding:11px 14px;
  margin-bottom:9px;background:var(--panel)}
.jtop{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.jlabel{font-weight:620;font-size:13px}
.jid{font-family:var(--num);font-size:11px;color:var(--dim)}
.tag{font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;
  border:1px solid var(--bd);border-radius:6px;padding:1px 6px;
  color:var(--dim)}
.tag.running{color:var(--acc);border-color:rgba(232,166,69,.4)}
.tag.done{color:var(--green);border-color:rgba(67,181,129,.35)}
.tag.failed,.tag.lost{color:var(--red);border-color:rgba(239,83,80,.35)}
.jspace{flex:1}
.bar{height:4px;border-radius:3px;background:rgba(130,140,150,.16);
  overflow:hidden;margin:9px 0 6px}
.bar i{display:block;height:100%;background:var(--acc);border-radius:3px;
  transition:width .3s ease}
/* THE BAR MEANS WHAT THE STATE MEANS. Left amber, a job that failed a quarter
   of the way through reads as one still working, and a finished one reads as
   one that stopped. Amber is only for work in progress. */
.job.done .bar i{background:var(--green)}
.job.failed .bar i,.job.lost .bar i,.job.cancelled .bar i{
  background:rgba(130,140,150,.3)}
.cmd{font-family:var(--num);font-size:11px;color:var(--dim);
  overflow-x:auto;white-space:pre;padding-bottom:2px}
/* pre, not pre-wrap: a progress line is ~100 columns of aligned figures,
   and wrapping it stacks the columns into hash. The box scrolls sideways
   for the rare longer line; the server has already collapsed the redraw
   storms, so a line here is what a terminal would have shown. */
.log{font-family:var(--num);font-size:11.5px;line-height:1.45;color:var(--mut);
  background:#0e1014;border:1px solid var(--bd);border-radius:8px;
  padding:10px 12px;margin-top:8px;max-height:300px;overflow:auto;
  white-space:pre}
.log[hidden]{display:none}
.empty{color:var(--dim);font-size:12.5px;padding:8px 0}
/* One line in the dataset's own description, not a banner: it is a fact
   about that dataset, and it belongs where the counts are. */
.warnnote{color:#e8a645}
option.dead{color:var(--dim)}
.pextra{margin-top:9px;font-size:12px;color:var(--dim)}
.pextra summary{cursor:pointer;padding:3px 0}
.pextra a{color:var(--mut)}
.pextra textarea{display:block;width:100%;margin-top:7px;padding:8px 10px;
  font-family:var(--num);font-size:12px;color:var(--tx);background:#0e1014;
  border:1px solid var(--bd);border-radius:8px;resize:vertical}
.msg{border-radius:10px;padding:9px 13px;font-size:12.5px;margin-bottom:12px}
.msg.bad{background:rgba(239,83,80,.1);border:1px solid rgba(239,83,80,.3);
  color:#ffb4b2}
.msg.warn{background:rgba(232,166,69,.10);
  border:1px solid rgba(232,166,69,.32);color:var(--acc)}
.msg.warn code{font-family:var(--num);font-size:11.5px;color:var(--tx);
  background:rgba(130,140,150,.14);border-radius:5px;padding:1px 5px}
.msg.ok{background:rgba(67,181,129,.1);border:1px solid rgba(67,181,129,.3);
  color:#9fe3c0}
.msg[hidden]{display:none}
/* ── the launch sequence: pick, tune, go — left to right on a wide screen,
   stacked on a phone. The three steps were a single column of full-width
   panels; reading them side by side is what makes the page a sequence
   rather than a form. */
.seq{display:grid;grid-template-columns:1fr;gap:14px;align-items:start}
@media(min-width:1180px){.seq{grid-template-columns:repeat(3,minmax(0,1fr))}}
/* natural heights, top-aligned: stretching all three to the tallest left
   the short ones mostly empty panel */
.seq .step{margin-bottom:0;box-sizing:border-box;min-width:0}
.seq .shead .ssub{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  min-width:0;flex:1}
.wrow{display:flex;flex-wrap:wrap;align-items:center;gap:5px;
  margin:-2px 0 11px}
/* ── the live run, as the page's hero ── */
.hero{background:var(--panel);border:1px solid rgba(232,166,69,.3);
  border-radius:14px;padding:16px 20px 14px;margin-bottom:16px;
  display:flex;flex-direction:column;gap:11px}
.hero .htop{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.hero .hlive{font-size:10.5px;text-transform:uppercase;letter-spacing:.09em;
  color:var(--acc);display:flex;align-items:center;gap:7px}
.hero .hlive::before{content:'';width:7px;height:7px;border-radius:50%;
  background:var(--acc)}
.hero .hname{font-family:var(--num);font-size:13px;color:var(--tx);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.hero .hmid{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.hero .hep{font-family:var(--num);font-size:32px;font-weight:650;
  letter-spacing:-.01em;color:var(--tx)}
.hero .hep small{font-size:18px;font-weight:500;color:var(--dim)}
.hero .hstat{font-family:var(--num);font-size:11.5px;color:var(--mut)}
.hero .hbar{height:9px;border-radius:5px;background:rgba(130,140,150,.12);
  overflow:hidden}
.hero .hbar i{display:block;height:100%;background:var(--acc);
  border-radius:5px;transition:width .5s ease}
.hero .hbtns{margin-left:auto;display:flex;gap:8px}
.hero .chip.warn{color:var(--acc);border-color:rgba(232,166,69,.4);
  background:rgba(232,166,69,.07)}
.hero .chip{font-size:10.5px;border:1px solid rgba(130,140,150,.2);
  border-radius:6px;padding:2px 8px;color:var(--mut);
  font-family:var(--num)}
.hero .chip.ok{color:var(--green);border-color:rgba(67,181,129,.3)}
/* ── where a value came from, as a dot the eye can sweep ── */
.p .dot{width:6px;height:6px;border-radius:50%;flex:none;
  background:var(--dim);opacity:.55}
.p.inherited .dot{background:var(--green);opacity:.9}
.p.changed .dot{background:var(--acc);opacity:1}
.plegend{display:flex;gap:14px;font-size:10px;color:var(--dim);
  margin:-4px 0 10px;align-items:center}
.plegend i{width:6px;height:6px;border-radius:50%;display:inline-block;
  margin-right:5px;vertical-align:1px}
/* ── the size pills: five widths of one architecture, one selected ── */
.wpills{display:flex;gap:5px;align-items:center;flex-wrap:wrap}
.wpills .wlab{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;
  color:var(--dim);margin-right:3px}
.wpills button{font-family:var(--num);font-size:11.5px;padding:4px 10px;
  border:1px solid rgba(130,140,150,.18);border-radius:8px;background:0;
  color:var(--dim);cursor:pointer}
.wpills button:hover{color:var(--tx);border-color:rgba(130,140,150,.35)}
.wpills button.on{color:var(--acc);border-color:rgba(232,166,69,.45);
  background:rgba(232,166,69,.06)}
/* a ViT run's one possible start, said rather than offered */
.wpills .wstart{font-family:var(--num);font-size:11.5px;color:var(--mut);
  cursor:help}
@media(prefers-reduced-motion:reduce){.bar i,.hero .hbar i{transition:none}}
</style></head><body><div class="wrap">
<header>
  <div><h1>Train</h1>
    <div class="sub">Build a dataset out of every annotation on record, then
      train on it. Both run detached &mdash; close this page and they carry
      on.</div></div>
  <div class="hdrend"><a class="back" href="/">&larr; dashboard</a>__ACCOUNT__</div>
</header>

<!-- A misconfiguration this page can see and the operator cannot: whether
     stopping the dashboard would stop the training too. Above the errors,
     because it is true before anything goes wrong. -->
<div class="msg warn" id="svc" hidden></div>
<div class="msg bad" id="err" hidden></div>
<div class="msg ok" id="say" hidden></div>

<div class="models" id="models" role="tablist"></div>

<!-- THE RUN THAT IS BURNING THE GPU RIGHT NOW, above everything: it is the
     only thing on this page that is moving, and the only question with a
     deadline. Empty and hidden when nothing trains. -->
<div id="live" hidden></div>

<div class="seq">
<div class="step">
  <div class="shead"><span class="snum">1</span>
    <span class="stitle">Build a dataset</span>
    <span class="ssub" id="basesub"></span></div>
  <div class="stores" id="stores"></div>
  <div class="row">
    <button class="btn go" id="build" type="button">Build dataset</button>
    <span class="ssub" id="buildsub"></span>
  </div>
  <div class="note">Every build starts from the base set and re-applies every
    annotation on record, so building twice from the same ledgers gives the
    same dataset. It lands in a new directory with its own
    <b>bundle/</b> &mdash; every image it used, with a digest, plus the
    ledgers it read and the command that ran.</div>
</div>

<div class="step">
  <div class="shead"><span class="snum">2</span>
    <span class="stitle">Choose one to train on</span>
    <span class="ssub" id="dssub"></span></div>
  <select class="wide" id="dataset"></select>
  <div class="note" id="dsnote"></div>
  <div class="row" style="margin-top:9px">
    <button class="btn warn" id="dsdel" type="button">Delete this dataset</button>
    <span class="ssub" id="dsdelsub"></span>
  </div>
</div>

<div class="step">
  <div class="shead"><span class="snum">3</span>
    <span class="stitle">Parameters</span>
    <span class="ssub" id="psub"></span></div>
  <!-- The one choice that is not an ultralytics cfg key: which architecture
       to start from. Sizes of the family's own base model, because a run's
       weights decide its speed and its ceiling, and "make the next one an m"
       should not require knowing the file naming scheme. "inherited" keeps
       whatever the recipe used -- for the detector that is the promoted
       checkpoint, and the pill says so. A ViT form has no sizes: the row
       names the DINOv3 base it always starts from instead. Its own row:
       sharing the header put the pills and a long "inherited from" name in
       one flex line, and the x pill rendered clipped off the panel's
       edge. -->
  <div class="wrow"><span class="wpills" id="wsel"></span></div>
  <div class="params" id="params"></div>
  <button class="pmore" id="pmore" type="button">show every parameter</button>
  <!-- ultralytics settles more keys than anyone wants as a form, and the
       curated list is the ones that get changed. The rest are reachable
       rather than absent: one per line, checked against ultralytics itself
       before the run starts, the same as every other parameter. -->
  <details class="pextra" id="pextraw"><summary>anything else from the
    ultralytics
    <a href="https://docs.ultralytics.com/usage/cfg/" target="_blank"
       rel="noopener">cfg docs</a></summary>
    <textarea id="pextra" rows="3" spellcheck="false"
      placeholder="one per line&#10;device=0&#10;save_period=10"></textarea>
  </details>
  <div class="row" style="margin-top:13px">
    <button class="btn go" id="train" type="button">Start training</button>
    <button class="btn" id="preset" type="button">reset to the inherited
      recipe</button>
    <span class="ssub" id="trainsub"></span>
  </div>
</div>
</div>

<div class="step">
  <div class="shead"><span class="snum">&#9679;</span>
    <span class="stitle">Work</span>
    <span class="ssub" id="jobsub"></span></div>
  <div id="jobs"><div class="empty">Nothing has been run yet.</div></div>
</div>
</div>

<script>
var FAM=null, STATE=null, FIELDS=[], OPEN={}, ALL=false, POLL=null;
/* What has been typed, kept apart from what was inherited. The form is
   rebuilt whenever the list is expanded, and rebuilding it from FIELDS
   alone threw away every edit made before the click -- silently, so the
   run then started with the inherited value instead of the typed one. */
var EDITS={};
function $(id){return document.getElementById(id)}
function esc(s){var d=document.createElement('div');
  d.textContent=(s==null?'':String(s));return d.innerHTML}
function n(v){return (v==null?'—':(+v).toLocaleString('en-US'))}
function say(el,text,ms){var e=$(el);e.textContent=text||'';e.hidden=!text;
  if(text&&ms)setTimeout(function(){e.hidden=true},ms)}
function when(iso){ return iso ? String(iso).replace('T',' ').slice(0,16) : '—' }
function ago(ts){
  if(!ts)return '';
  var s=Math.max(0,Math.floor(Date.now()/1000-ts));
  if(s<60)return s+'s'; if(s<3600)return Math.floor(s/60)+'m';
  if(s<86400)return Math.floor(s/3600)+'h'; return Math.floor(s/86400)+'d';
}
/* Every request goes through here so a failure is a sentence on the page
   rather than a promise nobody caught. */
function api(path,body){
  var opt={credentials:'same-origin'};
  if(body){opt.method='POST';opt.headers={'Content-Type':'application/json'};
           opt.body=JSON.stringify(body)}
  return fetch(path,opt).then(function(r){
    return r.json().catch(function(){throw new Error('the server did not answer with JSON')})
      .then(function(j){
        if(!r.ok||j.error)throw new Error(j.error||('the server answered '+r.status));
        return j})});
}
function fail(e){say('err',(e&&e.message)||String(e))}

/* ── the models ── */
function paintModels(){
  $('models').innerHTML=STATE.families.map(function(f){
    return '<button type="button" class="model'+(f.key===FAM?' on':'')+
      '" data-f="'+esc(f.key)+'" role="tab" aria-selected="'+(f.key===FAM)+'">'+
      '<b>'+esc(f.title)+'</b><span>'+esc(f.what)+'</span></button>';
  }).join('');
}
function famOf(){for(var i=0;i<STATE.families.length;i++)
  if(STATE.families[i].key===FAM)return STATE.families[i]; return null}

/* ── step 1 ── */
function paintBuild(){
  var f=famOf(); if(!f)return;
  $('basesub').textContent='derived from '+f.base;
  var st=f.stores, keys=Object.keys(st).sort();
  var chips=keys.map(function(k){
    var v=st[k];
    return '<span>'+esc(k.replace(/_/g,' '))+' <b>'+
      (v.lines!=null?n(v.lines)+' verdicts':n(v.files)+' crops')+'</b></span>';
  });
  /* the hand-drawn boxes, which are fetched rather than read off disk */
  var ls=f.label_studio;
  chips.push('<span class="fetched" title="'+
    (ls?'One Label Studio project feeds all three models and each takes a '+
        'different part of it'+
        (ls.skipped?' — '+n(ls.skipped)+' boxes in the last export carry '+
                     'labels this model has no use for':'')+
        '. Counted from the export of '+esc(ls.from)+', which held '+
        n(ls.tasks)+' frames, and a fresh export is taken when you press '+
        'Build. '+
        (ls.unit==='crops'
          ? 'Boxes offered, not crops cut: one whose frame cannot be '+
            'fetched is skipped.'
          : 'The next build sees at least this many.')
       :'Every build fetches the whole Label Studio project. Each model '+
        'takes the labels it can use.')+
    '">label studio <b>'+
    (ls&&ls.tasks!=null?n(ls.takes)+' '+esc(ls.unit):'fetched at build')+
    '</b></span>');
  $('stores').innerHTML=chips.join('');
  var busy=STATE.lanes.build;
  $('build').disabled=!!busy;
  $('buildsub').textContent=busy?'a build is already running':'';
}

/* ── step 2 ── */
/* The dataset the promoted model of this family was trained on, when the
   registry names one (data/best_models.json). */
function promotedDs(){var f=famOf();
  return (f&&f.promoted&&f.promoted.dataset)||''}
function paintDatasets(){
  var sel=$('dataset'), rows=STATE.datasets.filter(function(d){
    return d.family===FAM});
  var keep=sel.value, prom=promotedDs();
  sel.innerHTML=rows.length?rows.map(function(d){
    var c=d.counts, size=c?(n(c.total)+' images'):'no record';
    if(d.unfinished)
      return '<option value="'+esc(d.id)+'" class="dead">'+esc(d.id)+
        ' — unfinished build, safe to delete</option>';
    return '<option value="'+esc(d.id)+'">'+esc(d.id)+' — '+when(d.built_at_iso)+
      ' · '+esc(size)+(d.bundle?(d.label_studio?'':' · no hand-drawn boxes')
                              :' · built before bundles')+
      (d.id===prom?' (promoted model\'s dataset)':'')+'</option>';
  }).join(''):'<option value="">nothing built for this model yet</option>';
  if(keep&&rows.some(function(d){return d.id===keep}))sel.value=keep;
  /* Nothing is auto-selected onto an unfinished build -- step 4 would post a
     dataset that was never finished. But a pick the person made themselves
     stands, including an unfinished one they are about to delete: snapping it
     away on the next poll put the delete button out of reach of the only
     thing the page labels safe to delete. */
  /* THE PROMOTED MODEL'S DATASET IS THE DEFAULT, when the registry names one
     and it is still on disk: retraining the promoted model is the common
     case, and starting that on whatever was built last replays its recipe on
     somebody's experiment. The newest finished build otherwise, as before. */
  var pick=null; rows.forEach(function(d){if(!pick&&!d.unfinished)pick=d.id});
  rows.forEach(function(d){if(prom&&d.id===prom&&!d.unfinished)pick=d.id});
  if(!sel.value||!rows.some(function(d){return d.id===sel.value}))
    sel.value=(keep&&rows.some(function(d){return d.id===keep}))?keep:(pick||'');
  $('dssub').textContent=rows.length?(rows.length+' available'):'';
  paintDsNote();
}
function paintDsNote(){
  var id=$('dataset').value, d=null;
  STATE.datasets.forEach(function(x){if(x.id===id)d=x});
  if(!d){$('dsnote').textContent='';return}
  if(d.unfinished){
    $('dsnote').innerHTML='<span class="warnnote">An unfinished build: the '+
      'bundle is the last thing a build writes and this has none, so what is '+
      'here is however much was copied before the build stopped. It cannot '+
      'be trained on.</span>';
    return;
  }
  if(!d.counts){
    $('dsnote').innerHTML='Built before this page existed, so it carries no '+
      'bundle: it can be trained on, but there is no record of which '+
      'annotations went into it.'+
      (d.damaged?' Its bundle is there but unreadable.':'');
    return;
  }
  var c=d.counts, parts=[];
  Object.keys(c.splits).sort().forEach(function(s){
    var p=c.splits[s], per=Object.keys(p.classes).sort().map(function(k){
      return esc(k)+' '+n(p.classes[k])}).join(', ');
    parts.push('<b>'+esc(s)+'</b> '+n(p.total)+' ('+Math.round(p.share*100)+
      '%) — '+per);
  });
  var ls=d.label_studio
    ? n(d.label_studio)+' hand-drawn frames from Label&nbsp;Studio'
    : '<span class="warnnote">no Label&nbsp;Studio export — built before '+
      'every build made one, so the hand-drawn boxes are not in it</span>';
  $('dsnote').innerHTML=n(c.total)+' images · '+parts.join(' &nbsp;·&nbsp; ')+
    (d.built_by?' &nbsp;·&nbsp; built by '+esc(d.built_by):'')+
    '<br>'+ls;
}

/* ── step 3 ── */
var HEADLINE=['epochs','batch','imgsz','optimizer','patience','lr0'];
/* The expanded view in three named rows, in the order somebody tunes them:
   when to stop, what goes on the card, what jitters the pictures. */
var GROUPS=[
  ['schedule',['epochs','patience','optimizer','lr0','lrf','momentum',
               'weight_decay','warmup_epochs','cos_lr']],
  ['data & batch',['batch','imgsz','rect','cache','workers','seed',
                   'fraction','freeze','dropout','single_cls',
                   'close_mosaic']],
  ['augmentation',['hsv_h','hsv_s','hsv_v','degrees','translate','scale',
                   'fliplr','flipud','mosaic','mixup','erasing']]];
/* The ViT recipe's own fields, grouped the same way. Its keys are not
   ultralytics', so the groups above would have filed every one of them
   under "other". */
var VIT_GROUPS=[
  ['schedule',['epochs','stop_at','warmup_epochs','lr_head','lr_backbone',
               'layer_decay','wd','clip']],
  ['model',['unfreeze','head_dropout','res','framing']],
  ['data & batch',['batch','seed']]];
/* Which trainer the form is for, as train_model --show-defaults says: 'yolo'
   for an ultralytics run, 'vit' for the leash DINOv3 fine-tune. Everything
   YOLO-shaped on this step -- the size pills, the ultralytics cfg box, the
   word "ultralytics" in the legend -- is hidden for a ViT form, because the
   ViT trainer takes none of it. */
var TRAINER='yolo', PARAMS={};
/* Sizes of the family's own base architecture. The names are the whole
   contract -- the server refuses anything shaped differently. */
var WSEL='';                 /* '' = inherited; else a weights filename */
function sizeNames(){
  /* yolo26 for both tasks: the promoted classifier and the promoted leash
     model are both yolo26x-cls, so offering the 11 series here handed the
     next run a different network than the one that earned the slot. */
  return FAM==='dogdet'
    ? ['yolo26n.pt','yolo26s.pt','yolo26m.pt','yolo26l.pt','yolo26x.pt']
    : ['yolo26n-cls.pt','yolo26s-cls.pt','yolo26m-cls.pt','yolo26l-cls.pt',
       'yolo26x-cls.pt'];
}
/* The starting point a ViT fine-tune names instead of a size: it always
   starts from the DINOv3 base in the local model cache and trains the last
   `unfreeze` blocks, and the launcher refuses --weights for it. */
function vitStart(){
  var k=4; FIELDS.forEach(function(f){
    if(f.key==='unfreeze'&&+f.value>0)k=+f.value});
  return 'DINOv3 ViT-L/16 (fine-tune of the last '+k+' blocks)';
}
/* Whether the default start is the promoted model's own checkpoint (the
   detector fine-tunes from it) rather than a bare architecture name. */
function isPromotedStart(w){
  var f=famOf(), p=f&&f.promoted&&f.promoted.weights;
  if(!w||!p)return false;
  return String(w).split('/').pop()===String(p).split('/').pop();
}
function paintSizes(inherited){
  WSEL='';
  if(TRAINER==='vit'){
    $('wsel').innerHTML='<span class="wlab">starting point</span>'+
      '<span class="wstart" title="the frozen DINOv3 base from the local '+
      'model cache; a ViT run takes no starting-weights choice">'+
      esc(vitStart())+'</span>';
    return;
  }
  var short=String(inherited||'?').split('/').pop();
  /* THE TOOLTIP NAMES THE REAL START. The detector fine-tunes from the
     promoted checkpoint, and a tooltip saying "whatever the recipe used:
     yolo26x.pt" told the operator the run would start from COCO. The
     launcher says which kind of start it is (weights_source) and why
     (weights_from, which also carries "is not on this machine" when it fell
     back); a launcher that says neither is matched on the file name. */
  var src=PARAMS.weights_source, from=PARAMS.weights_from;
  var prom=src?src==='promoted':isPromotedStart(inherited);
  $('wsel').innerHTML='<span class="wlab">weights</span>'+
    '<button type="button" data-w="" class="on" title="'+
    (prom?'the promoted detector: '+esc(inherited)+' -- the run fine-tunes '+
          'from it'
         :'whatever the recipe used: '+esc(short)+
          (from?' -- '+esc(from):''))+'">'+
    (prom?'promoted':'inherited')+'</button>'+
    sizeNames().map(function(w){
      var sz=w.replace('-cls','').replace('.pt','').replace(/^yolo\d+/,'');
      return '<button type="button" data-w="'+w+'" title="'+w+'">'+sz+
        '</button>'}).join('');
}
function loadParams(){
  $('params').innerHTML='<span class="empty">reading what the last run used…</span>';
  api('/api/train/params?family='+encodeURIComponent(FAM)).then(function(j){
    FIELDS=j.fields||[]; OPEN={}; EDITS={};
    PARAMS=j; TRAINER=j.trainer==='vit'?'vit':'yolo';
    /* which engine, and why this run is the source: the promoted run, or
       the best-scoring one when no promoted run could be found */
    var eng=TRAINER==='vit'?'DINOv3 ViT recipe':'ultralytics '+j.ultralytics;
    var why=j.inherited_why?' ('+j.inherited_why+')':'';
    $('psub').textContent=j.inherited_from
      ? 'inherited from '+j.inherited_from.split('/').slice(-2)[0]+why+
        ' · '+eng
      : eng+' defaults';
    $('psub').title=$('psub').textContent;
    $('pextraw').hidden=TRAINER==='vit';
    paintSizes(j.weights);
    paintParams();
  }).catch(function(e){
    /* nothing of the previous model's form survives a failed load: its
       trainer, its recipe or a size pill picked on it would otherwise be
       sent with this model's Train click */
    FIELDS=[]; PARAMS={}; TRAINER='yolo'; WSEL='';
    $('params').innerHTML='<span class="empty">could not read the '+
      'parameters: '+esc(e.message)+'</span>';
  });
}
function harvest(){
  FIELDS.forEach(function(f){
    var el=$('params').querySelector('[data-k="'+f.key+'"]');
    if(!el)return;                       /* not on screen: leave the edit be */
    var v=el.value.trim();
    if(v===''||v===String(f.value))delete EDITS[f.key]; else EDITS[f.key]=v;
  });
}
function legend(){
  return '<span class="plegend" style="grid-column:1/-1">'+
    '<span><i style="background:var(--green)"></i>inherited recipe</span>'+
    '<span><i style="background:var(--acc)"></i>edited now</span>'+
    '<span><i style="background:var(--dim)"></i>'+
      (TRAINER==='vit'?'trainer default':'ultralytics default')+'</span>'+
    '</span>';
}
function fieldHtml(f){
  var inh=f.from!=='the ultralytics default';
  var edited=(f.key in EDITS);
  var shown=edited?EDITS[f.key]:f.value;
  var ctl;
  if(f.type==='bool'){
    ctl='<select data-k="'+esc(f.key)+'">'+
      ['true','false'].map(function(v){
        return '<option value="'+v+'"'+
          ((String(shown)==='true')===(v==='true')?' selected':'')+
          '>'+v+'</option>'}).join('')+'</select>';
  }else{
    /* inputmode, never type=number: the numeric keyboard without the
       spinner arrows that crowd a 96px field. The DEFAULT sits in the
       placeholder, so clearing a field shows what letting go returns to. */
    var mode=f.type==='int'?' inputmode="numeric"'
      :(f.type==='float'||f.type==='fraction')?' inputmode="decimal"':'';
    ctl='<input data-k="'+esc(f.key)+'" value="'+esc(shown)+'"'+mode+
      (f.default==null?'':' placeholder="'+esc(f.default)+'"')+'>';
  }
  return '<span class="p'+(inh?' inherited':'')+(edited?' changed':'')+
    '" title="'+esc(f.why)+' — '+esc(f.from)+
    ' (ultralytics default '+(f.default==null?'none':esc(f.default))+')">'+
    '<span class="dot"></span>'+
    '<label for="">'+esc(f.key)+'</label>'+ctl+'</span>';
}
function paintParams(){
  harvest();
  if(!ALL){
    var show=FIELDS.filter(function(f){
      return HEADLINE.indexOf(f.key)>=0||f.from!=='the ultralytics default'
        ||(f.key in EDITS)});
    $('params').innerHTML=legend()+show.map(fieldHtml).join('');
    $('pmore').textContent='show the other '+
      Math.max(0,FIELDS.length-show.length)+' common parameters';
    return;
  }
  var byKey={}; FIELDS.forEach(function(f){byKey[f.key]=f});
  var out=[], seen={};
  (TRAINER==='vit'?VIT_GROUPS:GROUPS).forEach(function(g){
    var fs=g[1].filter(function(k){return k in byKey});
    if(!fs.length)return;
    out.push('<span class="pgrp">'+esc(g[0])+'</span>');
    fs.forEach(function(k){seen[k]=1;out.push(fieldHtml(byKey[k]))});
  });
  var rest=FIELDS.filter(function(f){return !(f.key in seen)});
  if(rest.length){
    out.push('<span class="pgrp">other</span>');
    rest.forEach(function(f){out.push(fieldHtml(f))});
  }
  $('params').innerHTML=legend()+out.join('');
  $('pmore').textContent='show fewer';
}
function overrides(){
  harvest();
  var out={};
  Object.keys(EDITS).forEach(function(k){out[k]=EDITS[k]});
  /* a ViT form has no ultralytics box: what was typed there for a YOLO
     model must not ride along to a trainer that takes none of it */
  if(TRAINER==='vit')return out;
  /* the escape hatch, last so it wins: somebody who typed a key meant it.
     Nothing is validated here -- train_model checks every key against
     ultralytics' own table, in the environment that has ultralytics, and a
     key that is not real fails the run in a second saying which one. */
  ($('pextra').value||'').split('\n').forEach(function(line){
    var at=line.indexOf('='); if(at<1)at=line.indexOf(':');
    if(at<1)return;
    var k=line.slice(0,at).trim(), v=line.slice(at+1).trim();
    if(k&&v!=='')out[k]=v;
  });
  return out;
}

/* ── the work ── */
/* The headline number for each task. A detector is judged on mAP, a
   classifier on top-1, and reporting six ultralytics keys instead would be
   the same as reporting none. */
var SCORE={detect:['metrics/mAP50-95(B)','metrics/mAP50(B)'],
           classify:['metrics/accuracy_top1'],
           /* the ViT trainer reports balanced accuracy and AUC on val when
              it holds val out, and only its training loss on a final fit
              (train+val merged, the recipe) -- there is no val to score */
           vit:['val_ba','val_balanced_accuracy','balanced_accuracy','ba',
                'val_auc','auc','train_loss']};
function score(run,family){
  var m=run&&run.metrics; if(!m)return null;
  var keys=SCORE[run.trainer==='vit'?'vit'
                 :family==='dogdet'?'detect':'classify'];
  for(var i=0;i<keys.length;i++)
    if(typeof m[keys[i]]==='number')
      return keys[i].replace('metrics/','').replace('(B)','')+' '+
             m[keys[i]].toFixed(3);
  return null;
}
/* What became of the run: the thing somebody waited hours for. */
function outcome(j){
  var r=j.run; if(!r)return '';
  var fam=(j.meta||{}).family, bits=[];
  var s=score(r,fam); if(s)bits.push('<b>'+esc(s)+'</b>');
  if(r.epochs)bits.push(r.epochs+(j.state==='running'?' epochs so far'
                                                     :' epochs'));
  if(r.error)bits.push('<span class="warnnote">'+esc(r.error)+'</span>');
  if(!bits.length&&j.state!=='running')bits.push('no result recorded');
  return '<div class="jid">'+bits.join(' &nbsp;·&nbsp; ')+'</div>'+
    (r.weights?'<div class="cmd">'+esc(r.weights)+'</div>':'');
}
function heroHtml(j){
  var r=j.run||{}, m=j.meta||{};
  var done=r.epochs||0, total=r.total_epochs||0;
  var pct=total?Math.min(99,Math.floor(done*100/total)):null;
  var s=score(r,m.family);
  return '<div class="hero" data-j="'+esc(j.id)+'">'+
    '<div class="htop">'+
      '<span class="hlive">Training now</span>'+
      '<span class="hname">'+esc((m.run||j.label||'').split('/').pop())+
      '</span>'+
      '<span class="hbtns">'+
        '<button class="btn" data-log="'+esc(j.id)+'">'+
          (OPEN[j.id]?'hide log':'log')+'</button>'+
        '<button class="btn warn" data-stop="'+esc(j.id)+'">stop</button>'+
      '</span>'+
    '</div>'+
    '<div class="hmid">'+
      '<span class="hep">'+n(done)+(total?'<small> / '+n(total)+'</small>'
                                         :'')+'</span>'+
      '<span class="hstat">epochs</span>'+
      (s?'<span class="hstat">best so far <b>'+esc(s)+'</b></span>':'')+
      '<span class="hstat" style="margin-left:auto">'+
        ago(j.started_at)+' in'+(j.by?' · by '+esc(j.by):'')+'</span>'+
    '</div>'+
    (pct!=null?'<div class="hbar"><i style="width:'+pct+'%"></i></div>':'')+
    '<div class="htop">'+
      (m.dataset?'<span class="chip">'+esc(m.dataset)+'</span>':'')+
      /* no size picked is the family's default start, which for the
         detector is the promoted detector's own checkpoint */
      '<span class="chip">'+esc(r.trainer==='vit'?'DINOv3 ViT-L/16'
                                 :(m.weights||(m.family==='dogdet'
                                   ?'promoted detector':'inherited weights')))+
        '</span>'+
      /* the ViT trainer logs to its own log.txt and summary.json, not to
         Comet, and a chip saying otherwise sends somebody looking for it */
      (r.trainer==='vit'?''
        :'<span class="chip ok">Comet · '+esc(m.family||'')+'</span>')+
      /* The one fact about a live run that decides whether the operator can
         touch the service while it trains. */
      (j.detached
        ? '<span class="chip ok" title="This run is in a control group of '+
          'its own, under the user manager. Restarting, stopping or killing '+
          'the dashboard leaves it alone.">detached &middot; survives a '+
          'dashboard restart</span>'
        : '<span class="chip warn" title="This run is in the dashboard\'s '+
          'own control group, so stopping the dashboard stops it too.">tied '+
          'to the dashboard</span>')+
    '</div>'+
    '<div class="log" id="log-'+esc(j.id)+'"'+(OPEN[j.id]?'':' hidden')+
    '></div>'+
  '</div>';
}
function paintJobs(){
  var rows=STATE.jobs;
  $('jobsub').textContent=STATE.lanes.build||STATE.lanes.train
    ? 'something is running' : '';
  /* THE RUNNING TRAINING IS THE HERO, not a row: it is the only thing on
     this page that is moving, so it renders above the sequence, big, and
     leaves the list to history. Builds stay in the list -- they are minutes,
     not hours, and their progress bar already says everything. */
  var hero=null;
  rows.forEach(function(j){
    if(!hero&&j.state==='running'&&j.kind==='train')hero=j});
  if(hero){
    $('live').innerHTML=heroHtml(hero);
    $('live').hidden=false;
    if(OPEN[hero.id])pullLog(hero.id);
    rows=rows.filter(function(j){return j!==hero});
  }else{
    $('live').innerHTML=''; $('live').hidden=true;
  }
  if(!rows.length){$('jobs').innerHTML=
    '<div class="empty">Nothing has been run yet.</div>';return}
  $('jobs').innerHTML=rows.map(function(j){
    var p=j.progress, pct=p&&p.total?Math.round(p.done/p.total*100):null;
    var run=j.state==='running';
    return '<div class="job '+esc(j.state)+'" data-j="'+esc(j.id)+'">'+
      '<div class="jtop">'+
        '<span class="jlabel">'+esc(j.label||j.kind)+'</span>'+
        '<span class="tag '+esc(j.state)+'">'+esc(j.state)+'</span>'+
        (j.by?'<span class="jid">'+esc(j.by)+'</span>':'')+
        '<span class="jid">'+esc(j.id)+'</span>'+
        '<span class="jspace"></span>'+
        (j.exit_code!=null&&j.state!=='done'
          ? '<span class="jid">exit '+esc(j.exit_code)+'</span>':'')+
        '<span class="jid">'+(run?ago(j.started_at)+' so far'
          :(j.ended_at?ago(j.ended_at)+' ago':''))+'</span>'+
        '<button class="btn" data-log="'+esc(j.id)+'">'+
          (OPEN[j.id]?'hide log':'log')+'</button>'+
        /* a run that finished has nothing to continue: ultralytics answers
           resume with "nothing to resume", after a job record was made */
        /* ...and never on a ViT run, which writes no checkpoint to
           continue from: the route refuses it, so the button would only
           buy a refusal */
        (!run&&j.run&&j.run.resumable&&j.run.trainer!=='vit'&&
         j.state!=='done'
          ? '<button class="btn" data-resume="'+esc(j.id)+
            '" title="continue from weights/last.pt, with the arguments this '+
            'run recorded">resume</button>':'')+
        (run?'<button class="btn warn" data-stop="'+esc(j.id)+
             '">stop</button>'
            :'<button class="btn" data-forget="'+esc(j.id)+
             '" title="remove this record">clear</button>')+
      '</div>'+
      (pct!=null?'<div class="bar"><i style="width:'+pct+'%"></i></div>'+
        '<div class="jid">'+esc(p.what)+' — '+p.done+' of '+p.total+'</div>':'')+
      outcome(j)+
      '<div class="cmd">'+esc((j.argv||[]).join(' '))+'</div>'+
      '<div class="log" id="log-'+esc(j.id)+'"'+(OPEN[j.id]?'':' hidden')+
        '>'+(OPEN[j.id]===true?'loading…':esc(OPEN[j.id]||''))+'</div>'+
    '</div>';
  }).join('');
}

/* The one thing on this page that is about the MACHINE rather than the
   models: the installed service file. KillMode=process is what keeps a
   `systemctl restart` from killing the run -- the default kills the unit's
   whole cgroup, and a detached job is still in it. Three trainings have died
   that way, the last one at epoch 12 with the corrected unit sitting
   uninstalled in the repo. Said out loud, before it happens again. */
function paintService(){
  /* A job started inside its own scope is out of the dashboard's control
     group, so the installed kill mode cannot reach it and this warning would
     be crying wolf. It is raised only for a run that is genuinely exposed:
     one that is going right now and did NOT get a scope. */
  var s=STATE&&STATE.service, el=$('svc');
  var exposed=(STATE.jobs||[]).filter(function(x){
    return x.state==='running'&&!x.detached});
  if(!s||s.ok||!exposed.length){el.hidden=true;return}
  el.innerHTML='<b>Restarting the dashboard will kill '+
    esc(exposed[0].label||'the job running now')+'.</b> '+
    'It is running in the dashboard\'s own control group — this machine has '+
    'no user manager to give it one of its own — and the installed '+
    esc(s.unit)+' has KillMode='+esc(s.kill_mode)+', so systemd stops '+
    'everything in that group. Install the unit this repo carries: '+
    '<code>'+esc(s.fix)+'</code>';
  el.hidden=false;
}

/* ── wiring ── */
function refresh(){
  return api('/api/train/overview'+(FAM?'?family='+encodeURIComponent(FAM):''))
    .then(function(j){
      STATE=j;
      if(!FAM)FAM=(j.families[0]||{}).key;
      paintService();
      paintModels();paintBuild();paintDatasets();paintJobs();
      var live=j.jobs.some(function(x){return x.state==='running'});
      clearTimeout(POLL);
      POLL=setTimeout(refresh, live?3000:20000);
      Object.keys(OPEN).forEach(function(id){
        if(OPEN[id]!==undefined&&OPEN[id]!==false)pullLog(id)});
    }).catch(fail);
}
function pullLog(id){
  return api('/api/train/log?job='+encodeURIComponent(id)).then(function(j){
    OPEN[id]=j.tail||'(nothing yet)';
    var el=$('log-'+id);
    if(el){var stick=el.scrollTop+el.clientHeight>=el.scrollHeight-24;
      el.textContent=OPEN[id]; el.hidden=false;
      if(stick)el.scrollTop=el.scrollHeight;}
  }).catch(function(){});
}
document.addEventListener('click',function(e){
  var t=e.target;
  if(!t||!t.getAttribute)return;
  var f=t.closest&&t.closest('.model');
  if(f&&f.getAttribute('data-f')){
    FAM=f.getAttribute('data-f');
    paintModels();paintBuild();paintDatasets();loadParams();
    return;
  }
  /* a size pill: one selected, '' meaning "whatever the recipe used" */
  if(t.closest&&t.closest('#wsel')&&t.hasAttribute('data-w')){
    WSEL=t.getAttribute('data-w')||'';
    var bs=$('wsel').querySelectorAll('button');
    for(var bi=0;bi<bs.length;bi++)
      bs[bi].className=(bs[bi]===t)?'on':'';
    return;
  }
  var lg=t.getAttribute('data-log');
  if(lg){ if(OPEN[lg]){delete OPEN[lg];var el=$('log-'+lg);if(el)el.hidden=true;
            t.textContent='log';}
          else {OPEN[lg]=true;t.textContent='hide log';pullLog(lg);} return }
  var rs=t.getAttribute('data-resume');
  if(rs){
    var job=null; STATE.jobs.forEach(function(x){if(x.id===rs)job=x});
    if(!job||!job.run){fail(new Error('there is no run to resume'));return}
    if(!window.confirm('Resume '+job.run.name+' from epoch '+
       (job.run.epochs||0)+'? It continues with the arguments that run '+
       'recorded, not with anything set above.'))return;
    t.disabled=true;
    api('/api/train/resume',{family:(job.meta||{}).family,run:job.run.name})
      .then(function(r){say('say','resuming — '+r.job.id,8000);return refresh()})
      .catch(fail).then(function(){t.disabled=false});
    return;
  }
  var fg=t.getAttribute('data-forget');
  if(fg){
    if(!window.confirm('Clear this record? The log goes with it. Whatever it '+
       'built stays on disk.'))return;
    t.disabled=true;
    delete OPEN[fg];
    api('/api/train/forget',{job:fg}).then(refresh).catch(fail);
    return;
  }
  var stop=t.getAttribute('data-stop');
  if(stop){
    if(!window.confirm('Stop this? Whatever it has written stays where it is.'))
      return;
    t.disabled=true;
    api('/api/train/cancel',{job:stop}).then(refresh).catch(fail);
    return;
  }
});
/* Gigabytes, one button, no undo -- so it says what it is about to remove
   and what that costs, and the server refuses a base or anything a running
   job is reading whatever this asks for. */
$('dsdel').addEventListener('click',function(){
  var sel=$('dataset'), id=sel.value||
    (sel.options[sel.selectedIndex]||{}).value;
  if(!id){fail(new Error('there is no dataset selected'));return}
  var d=null; STATE.datasets.forEach(function(x){if(x.id===id)d=x});
  var size=d&&d.counts?n(d.counts.total)+' images':'its images';
  if(!window.confirm('Delete '+id+'? That removes '+size+' and the bundle '+
     'that records how it was built. Runs already trained on it keep their '+
     'own copy of that record.'))return;
  $('dsdel').disabled=true;
  api('/api/train/dataset-delete',{dataset:id}).then(function(j){
    say('say','deleted '+id+(j.freed?' — '+Math.round(j.freed/1e9*10)/10+
        ' GB back':''),7000);
    $('dataset').value='';
    return refresh();
  }).catch(fail).then(function(){$('dsdel').disabled=false});
});
$('build').addEventListener('click',function(){
  var f=famOf(); if(!f)return;
  if(!window.confirm('Build a '+f.title+' dataset from every annotation on '+
     'record? It runs in the background and lands in a new directory.'))return;
  $('build').disabled=true;
  api('/api/train/build',{family:FAM}).then(function(j){
    say('say','building — '+j.job.id,8000); return refresh();
  }).catch(function(e){fail(e);$('build').disabled=false});
});
$('train').addEventListener('click',function(){
  var ds=$('dataset').value;
  if(!ds){fail(new Error('there is no dataset to train on yet'));return}
  /* selectable so it can be deleted, never trainable: the launcher refuses
     it too, this is only so the refusal arrives before the confirm box */
  var pick=null; STATE.datasets.forEach(function(x){if(x.id===ds)pick=x});
  if(pick&&pick.unfinished){
    fail(new Error(ds+' is an unfinished build — delete it and build again'));
    return;
  }
  var over=overrides();
  var lines=Object.keys(over).sort().map(function(k){return k+'='+over[k]});
  if(!window.confirm('Train '+(famOf()||{}).title+' on '+ds+
     (WSEL?'\nstarting from '+WSEL:(TRAINER==='vit'?'\nstarting from '+
      vitStart():''))+
     (lines.length?'\nwith '+lines.join(', '):'\nwith the inherited parameters')+
     '?\n\nIt runs in the background on the GPU.'))return;
  $('train').disabled=true;
  /* the trainer this form was drawn for: the server refuses a form drawn
     for another one (a tab open across the leash model's move to the ViT) */
  var body={family:FAM,dataset:ds,params:over,trainer:TRAINER};
  if(WSEL)body.weights=WSEL;
  api('/api/train/start',body)
    .then(function(j){say('say','training — '+j.job.id,8000);return refresh()})
    .catch(fail).then(function(){$('train').disabled=false});
});
$('pmore').addEventListener('click',function(){ALL=!ALL;paintParams()});
$('preset').addEventListener('click',function(){EDITS={};loadParams()});
$('dataset').addEventListener('change',paintDsNote);
document.addEventListener('visibilitychange',function(){
  if(!document.hidden)refresh()});
refresh().then(loadParams);
</script></body></html>"""


def page_html(account=('', '')):
    """The page, with the identity strip spliced in like every other."""
    out = TRAIN_HTML
    for key, value in (('__ACCTCSS__', account[0]),
                       ('__ACCOUNT__', account[1])):
        out = out.replace(key, value)
    return out
