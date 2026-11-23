#!/usr/bin/env python3
"""Train one model on one built dataset, and record exactly what was done.

    python tools/detect/train_model.py --family dogdet --dataset dogdet_2026...
    python tools/detect/train_model.py --family dogbin --dataset <id> \\
        --set epochs=200 --set batch=8
    python tools/detect/train_model.py --family dogdet --show-defaults

WHERE THE PARAMETERS COME FROM. Not a list written down here -- a list here is
correct until somebody trains a better run and silently wrong afterwards. The
starting point is the args.yaml of the PROMOTED run in this family's project
(the one data/best_models.json names), which is ultralytics' own record of
what the shipping model was launched with; only when no promoted run can be
found is it the BEST-SCORING run instead. Whatever was learned by getting the
model that earned the slot is therefore what the next one starts from, and
`--show-defaults` prints it, and says which of the two it was, so nobody has
to guess what they are about to inherit. See last_args().

WHERE THE WEIGHTS COME FROM. The detector's promoted model was a fine-tune of
the detector before it, so its recipe (25 epochs at lr0 0.002) is a fine-tune
recipe: the detector starts from the PROMOTED checkpoint, not from COCO. The
classifiers start from the base network their promoted runs started from. See
start_weights().

THE LEASH CLASSIFIER IS NOT A YOLO MODEL ANY MORE. The promoted one is a
DINOv3 ViT fine-tune, and best_models.json says so ("trainer": "vit"). For it
this launcher reads the recipe out of the promoted model's own summary.json,
checks it, and hands the run to tools/detect/train_leash_vit.py under the
interpreter that has torch + transformers. `--trainer yolo` still trains a
YOLO leash classifier from the command line.

EVERY KEY IS CHECKED AGAINST ULTRALYTICS ITSELF. The settable keys are
DEFAULT_CFG_DICT in the installed version, not a list copied off the
documentation page: the docs describe several versions at once, and this
version does not have `label_smoothing` at all. A key ultralytics does not
know is refused before the run starts rather than ignored inside it, because
an ignored parameter is a training run that quietly did something else.

THESE VALUES ARRIVE FROM A WEB FORM. So they are coerced to the type
ultralytics declares for them, checked against a range where one exists, and
anything that is not a parameter is refused by name.

THE RUN CARRIES ITS OWN BUNDLE, in <save_dir>/bundle/:

    manifest.json   the full resolved parameters, where each one came from,
                    the dataset trained on and the digest of ITS manifest, the
                    argv, the interpreter, the library versions, the git
                    commit, the start and end times, and how it ended

Which is the other half of a reproducible run: the dataset bundle says what it
was trained ON, and this says what it was trained WITH. Together they are
enough to run it again.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import build_dataset as bd                                    # noqa: E402

# task and project per family. The project is a DIRECTORY under
# <training root>/runs/<task>/, and it is also the Comet project name -- see
# the note in launch() about why those are set separately.
# The starting weights are the ones the PROMOTED model in each project was
# trained from, not the newest architecture available: both promoted
# classifiers (dogbin_008, leash_v2_001) are yolo26x-cls, and offering
# yolo11x-cls as the family's base quietly started every new classifier from a
# different network than the one that earned the slot.
#
# 'start': 'promoted' -- the family's default start is the PROMOTED model's
# own checkpoint (best_models.json best.weights, relative to the repo), with
# 'weights' as the fallback when that file is not on this machine. Only the
# detector: its promoted run was a 25-epoch, lr0 0.002 fine-tune of the
# detector before it, and that recipe applied to COCO weights is a different
# and under-trained run. The dog-bin gate is NOT one: its promoted run
# started from yolo26x-cls.pt and trained 500 epochs at lr0 0.01, and
# re-running that recipe on top of the promoted gate is not its recipe.
#
# 'trainer': 'promoted' -- which trainer runs this family is whatever trained
# its promoted model (best_models.json best.trainer: 'vit', else 'yolo'). See
# trainer_of().
PROJECTS = {
    'dogdet': {'task': 'detect', 'project': 'dogdetection',
               'weights': 'yolo26x.pt', 'start': 'promoted'},
    'dogbin': {'task': 'classify', 'project': 'dog-bin',
               'weights': 'yolo26x-cls.pt'},
    # 'leash-models', hyphen: the spelling best_models.json tracks,
    # gate_store.STAGES runs, and the promoted run's own args.yaml carries.
    # This file alone said leash_models -- so a new leash run inherited from
    # a THREE-CLASS run in the underscore directory, logged to a Comet
    # project nobody tracks, and landed in a project the dashboard config
    # hides. One spelling, and it is the one every other record uses.
    'leash': {'task': 'classify', 'project': 'leash-models',
              'weights': 'yolo26x-cls.pt', 'trainer': 'promoted'},
}

TRAINERS = ('yolo', 'vit')

# The promoted model per project, by hand (see its own _comment). A module
# constant so the checks can point it at a fixture.
REGISTRY = os.path.join(REPO, 'data', 'best_models.json')

# The ViT leash trainer, run as its own process under vit_python: torch +
# transformers live in another environment than ultralytics does.
VIT_TRAINER = os.path.join(HERE, 'train_leash_vit.py')

# The one framing the ViT trainer reads (<dataset>/pad050/...), which is also
# the one production cuts for it (leash_vit.FRAMINGS). Named here rather than
# imported: leash_vit is fine to import, but this file runs in the dashboard
# process too, and a constant is one fewer thing that can fail to load there.
VIT_FRAMING = 'pad050'

# The ViT recipe the form offers: finetune.py's RECIPE_FLAGS plus stop_at,
# which is everything the promoted model's summary.json records about how it
# was trained (its "recipe", and "args" for stop_at). The VALUES are not here:
# they are read out of the promoted model's directory, for the same reason the
# YOLO parameters are read out of the promoted run's args.yaml.
VIT_FIELDS = (
    ('epochs', 'int', 'length of the cosine schedule, in epochs. Training '
                      'stops at stop_at, so this sets how fast the learning '
                      'rate falls, not how long the run is'),
    ('stop_at', 'int', 'the epoch training stops at, at most epochs (the '
                       'promoted model stopped at 4 of a 12-epoch schedule)'),
    ('batch', 'int', 'crops per step'),
    ('lr_head', 'float', 'AdamW learning rate of the head'),
    ('lr_backbone', 'float', 'AdamW learning rate of the last unfrozen block '
                             'and the final norm'),
    ('layer_decay', 'float', 'each unfrozen block below the last trains at '
                             'this times the learning rate of the one above'),
    ('wd', 'float', 'AdamW weight decay'),
    ('warmup_epochs', 'float', 'epochs of linear warmup before the cosine'),
    ('clip', 'float', 'gradient-norm clip'),
    ('head_dropout', 'fraction', 'dropout in front of the head'),
    ('unfreeze', 'int', 'how many of the last ViT blocks train; the rest stay '
                        'frozen'),
    ('res', 'int', 'the square letterbox the crop is fed at'),
    ('framing', 'text', 'how the crop is cut around the detector box: pad050 '
                        '= grown by half its long side. The dataset holds '
                        'pad050 crops and production cuts pad050, so it is '
                        'the only one'),
    ('seed', 'int', 'the random seed, so a run can be repeated'),
)

# Keys that belong to a RUN rather than to how it trains: inheriting them from
# a previous run would point the new one at the old dataset, or write it into
# the old directory.
PER_RUN = frozenset({
    'data', 'model', 'project', 'name', 'save_dir', 'exist_ok', 'resume',
    'task', 'mode', 'source', 'weights', 'cfg', 'tracker',
    # WHICH CARD IS NOT PART OF A RECIPE. dogbin_008 was launched with
    # `device: '0'` and every run inheriting from it would then pin card 0 --
    # on a box where something else holds that card, or where the cards are
    # numbered differently, that is a run that dies or a run that queues
    # behind another. Left unset, ultralytics picks; set it explicitly and it
    # is honoured, and the manifest records that a person chose it.
    'device',
})

# What the dashboard offers to change, and why anybody would. Everything else
# in DEFAULT_CFG_DICT is still settable from the command line -- this is the
# curated surface, not the permitted one.
EDITABLE = (
    ('epochs', 'how many passes over the training set'),
    ('patience', 'stop when this many epochs pass without a better one'),
    ('batch', 'images per step. The detector trains at 1280 and a 16GB card '
              'holds very few of those'),
    ('imgsz', 'the size images are resized to'),
    ('optimizer', 'SGD, Adam, AdamW, NAdam, RAdam, RMSProp, or auto'),
    ('lr0', 'starting learning rate'),
    ('lrf', 'final learning rate, as a fraction of lr0'),
    ('momentum', 'SGD momentum, or Adam beta1'),
    ('weight_decay', 'L2 penalty'),
    ('warmup_epochs', 'epochs spent ramping the learning rate up'),
    ('cos_lr', 'cosine schedule instead of linear'),
    ('close_mosaic', 'turn mosaic off for the last N epochs'),
    ('dropout', 'classify only'),
    ('freeze', 'freeze this many leading layers'),
    ('single_cls', 'treat every box as one class — the detector finds dogs '
                   'and nothing else'),
    ('rect', 'rectangular batches, less padding'),
    ('cache', 'hold images in RAM. Fast, and a large detector set will not fit'),
    ('workers', 'dataloader processes'),
    ('seed', 'the random seed, so a run can be repeated'),
    ('fraction', 'train on this share of the dataset'),
    ('hsv_h', 'hue jitter'),
    ('hsv_s', 'saturation jitter'),
    ('hsv_v', 'brightness jitter'),
    ('degrees', 'rotation'),
    ('translate', 'shift'),
    ('scale', 'zoom'),
    ('fliplr', 'left-right flip probability'),
    ('flipud', 'up-down flip probability'),
    ('mosaic', 'four images stitched into one'),
    ('mixup', 'two images blended'),
    ('erasing', 'random erasing, classify only'),
)


def _cfg_tables():
    """Ultralytics' own view of what a parameter is, in this version."""
    from ultralytics.cfg import (DEFAULT_CFG_DICT, CFG_FLOAT_KEYS,
                                 CFG_FRACTION_KEYS, CFG_INT_KEYS,
                                 CFG_BOOL_KEYS)
    return {'defaults': dict(DEFAULT_CFG_DICT),
            'float': set(CFG_FLOAT_KEYS), 'fraction': set(CFG_FRACTION_KEYS),
            'int': set(CFG_INT_KEYS), 'bool': set(CFG_BOOL_KEYS)}


def promoted_entry(family):
    """best_models.json's `best` for this family's project, or {} when the
    file is not there or names nothing promoted for this project.

    A FILE THAT IS THERE AND WILL NOT PARSE IS AN ERROR, not "nothing
    promoted". Every caller has a fallback for nothing promoted, and every
    fallback is the trap the registry exists to close: the leash button
    switched to the YOLO trainer and the detector to COCO weights -- a
    25-epoch fine-tune recipe on a network it was never fine-tuned from --
    under a subtitle that only said "no promoted run found". best_models.py
    writes the file atomically, so this is a hand edit with a typo in it,
    and the person who made it wants to hear about it now.
    """
    try:
        with open(REGISTRY) as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise SystemExit('data/best_models.json cannot be read (%s): '
                         'nothing is trained until it can, because every '
                         'start and recipe here is read from it' % (e,))
    projects = doc.get('projects') if isinstance(doc, dict) else None
    if not isinstance(projects, dict):
        raise SystemExit('data/best_models.json has no "projects" table, so '
                         'it names no promoted model for anything -- fix the '
                         'file rather than train without one')
    entry = projects.get(PROJECTS[family]['project'])
    if entry is None:
        return {}
    got = entry.get('best') if isinstance(entry, dict) else entry
    if got is None:
        return {}
    if not isinstance(got, dict):
        raise SystemExit('data/best_models.json projects.%s.best is not an '
                         'object' % (PROJECTS[family]['project'],))
    return got


def trainer_of(family):
    """Which trainer runs this family: 'yolo', or 'vit' when the family
    follows its promoted model and that model was trained by the ViT trainer.
    """
    want = PROJECTS[family].get('trainer') or 'yolo'
    if want == 'promoted':
        return 'vit' if promoted_entry(family).get('trainer') == 'vit' \
            else 'yolo'
    return want


def _trainer(family, trainer=None):
    """An explicit --trainer, checked, or the family's own."""
    got = trainer or trainer_of(family)
    if got not in TRAINERS:
        raise SystemExit('no such trainer: %s (%s)'
                         % (got, ', '.join(TRAINERS)))
    if got == 'vit' and not PROJECTS[family].get('trainer'):
        raise SystemExit('only the leash classifier has a ViT trainer; %s '
                         'trains with ultralytics' % (family,))
    return got


def runs_root(family, trainer=None):
    """Where this family's runs are written -- per trainer, because a ViT run
    is not an ultralytics run: <root>/runs/vit/<project> beside
    <root>/runs/<task>/<project>, so nothing that walks the YOLO project for a
    recipe or a resume ever reads a ViT run's args.yaml as an ultralytics
    one. With no trainer named, the family's own (trainer_of)."""
    spec = PROJECTS[family]
    if (trainer or trainer_of(family)) == 'vit':
        return os.path.join(bd.training_root(), 'runs', 'vit',
                            spec['project'])
    return os.path.join(bd.training_root(), 'runs', spec['task'],
                        spec['project'])


def _plain_name(name):
    return bool(name) and os.sep not in str(name) and \
        str(name) not in ('.', '..')


def is_vit_run(family, name):
    """Is <name> a run the ViT trainer wrote?"""
    if not family or not _plain_name(name) or \
            not PROJECTS.get(family, {}).get('trainer'):
        return False
    return os.path.isdir(os.path.join(runs_root(family, 'vit'), str(name)))


def run_dir(family, name):
    """The directory of a run of this family, whichever trainer wrote it, or
    None. A ViT run is looked for first: under trainer vit that is where the
    page's runs go, and a YOLO run of the same name cannot exist alongside
    it (the name carries the second it was launched)."""
    if not family or not _plain_name(name):
        return None
    if is_vit_run(family, name):
        return os.path.join(runs_root(family, 'vit'), str(name))
    path = os.path.join(runs_root(family, 'yolo'), str(name))
    return path if os.path.isdir(path) else None


def resume_refusal(family, name):
    """Why this run cannot be resumed when the reason is what it IS rather
    than how far it got, or None. The page's resume route shows this text."""
    if is_vit_run(family, name):
        return ('%s is a ViT run, and ViT runs cannot be resumed: the ViT '
                'trainer keeps no optimiser state or epoch checkpoint to '
                'continue from. '
                'Start a new run.' % (name,))
    return None


def trained(run_dir):
    """Did this run get anywhere, or did it fall over at the starting line?

    ultralytics writes args.yaml before it does anything else, so a run that
    died in its first second still leaves a complete-looking record of what it
    was launched with. An epoch in results.csv, or a weights file, is the
    cheapest evidence that those parameters actually ran.
    """
    csv = os.path.join(run_dir, 'results.csv')
    try:
        if os.path.isfile(csv):
            with open(csv) as fh:
                fh.readline()             # the header is not an epoch
                if fh.readline().strip():
                    return True
    except OSError:
        pass
    weights = os.path.join(run_dir, 'weights')
    try:
        return any(n.endswith('.pt') for n in os.listdir(weights))
    except OSError:
        return False


HEADLINE = {'classify': 'metrics/accuracy_top1',
            'detect': 'metrics/mAP50-95(B)'}


def scored(run_dir, task):
    """The best value this run reached of the metric its task is judged on.

    Read from the run's own results.csv, which is the same column the
    dashboard's registry reads. None when the run never wrote an epoch, or
    wrote no such column -- an unscored run is not a bad run, it is a run
    with nothing to say about how good its recipe was.
    """
    col = HEADLINE.get(task)
    if not col:
        return None
    try:
        with open(os.path.join(run_dir, 'results.csv')) as fh:
            head = fh.readline().strip().split(',')
            if col not in head:
                return None
            i = head.index(col)
            best = None
            for line in fh:
                bits = line.strip().split(',')
                if len(bits) <= i:
                    continue
                try:
                    got = float(bits[i])
                except ValueError:
                    continue
                if best is None or got > best:
                    best = got
            return best
    except OSError:
        return None


def last_args(family):
    """(params, where, label) from the PROMOTED run in this project, or the
    BEST-SCORING one when no promoted run can be found.

    ultralytics writes args.yaml into every run directory, so the record of
    what a run was launched with is the run itself. Parsed by hand rather
    than with pyyaml: the file is flat `key: value` and the dashboard's
    environment has no yaml.

    THE PROMOTED RUN WINS OUTRIGHT, score or not. The model that ships is a
    judgement in best_models.json, not an argmax over results.csv -- and the
    score in a run's results.csv is on that run's OWN val set, so two runs on
    different datasets are not even ranked by the same thing. "Train again"
    means "train the way the shipping model was trained", and a run that
    happens to print a higher number on an easier val set is not that.

    THE BEST SCORE IS THE FALLBACK, for a project whose registry entry names
    no run that is readable here. NEWEST WAS THE WRONG RULE for that, and
    dog-bin is the proof. Somebody turned every
    augmentation off for one hand-launched run; the next run through this page
    inherited those zeros because that wreck was the most recent thing in the
    directory, memorised the training set by epoch 20 (train loss 0.03, val
    loss climbing 0.25 -> 0.53) and never beat its own first epoch. A recipe
    is worth inheriting because of what it SCORED, not because of when it ran
    -- so the source is the run with the best headline metric, and a run that
    produced no epochs is not a candidate at all.

    The comparison is honest only within a project, and even there two runs
    trained on different datasets are not strictly comparable. That is
    accepted: what is being chosen here is a starting point a human then edits
    on a form, and the form says which run it came from.

    Always the YOLO project: this is an ultralytics recipe, and a ViT run's
    args.yaml under runs/vit/ is a different trainer's vocabulary.
    """
    # The promoted classifiers were trained by hand into top-level
    # directories before this launcher existed, so the promoted run is looked
    # for there too (see _promoted_args_path) -- without that a fresh family
    # fell straight through to ultralytics' own defaults, 100 epochs and no
    # augmentation recipe, while the recipe that produced the shipping model
    # sat readable in its run directory.
    promoted = _promoted_args_path(family)
    if promoted:
        out = _read_args(promoted)
        if out:
            return out, promoted, 'the promoted run'
    root = runs_root(family, 'yolo')
    task = PROJECTS[family]['task']
    cands = []
    try:
        for name in os.listdir(root):
            run = os.path.join(root, name)
            path = os.path.join(run, 'args.yaml')
            if not os.path.isfile(path) or not trained(run):
                continue
            cands.append((scored(run, task), os.path.getmtime(path), path))
    except OSError:
        pass
    if not cands:
        return {}, None, ''
    # an unscored run ranks below every scored one, and the newest breaks a tie
    best = max(cands, key=lambda c: (c[0] is not None, c[0] or 0.0, c[1]))
    path = best[2]
    out = _read_args(path)
    if not out:
        return {}, None, ''
    label = 'the best run so far' if best[0] is not None else 'the last run'
    return out, path, label


def inherited_why(label, source):
    """Which rule picked the inherited run, in the words the form shows."""
    if not source:
        return None
    if label == 'the promoted run':
        return 'promoted run'
    return 'best-scoring run (no promoted run found)'


def _read_args(path):
    """args.yaml as a flat dict. By hand: the file is flat `key: value`
    and the dashboard's environment has no yaml."""
    out = {}
    try:
        with open(path) as fh:
            for line in fh:
                if ': ' not in line or line.startswith(' '):
                    continue
                key, _, raw = line.partition(': ')
                raw = raw.strip()
                # ultralytics writes an empty string as two quotes, and
                # keeping them made `device` inherit forward, run after run,
                # as the literal string "''"
                if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in '"\'':
                    raw = raw[1:-1]
                out[key.strip()] = raw
    except OSError:
        return {}
    return out


def _promoted_args_path(family):
    """The promoted run's args.yaml, when the registry can name one.

    data/best_models.json records the promoted run per project. Tried first
    by its NAME, as a directory of this family's YOLO project: the
    detector's entry points its weights at a copy under data/engines/, which
    is no run directory at all, so the weights route below resolved nowhere
    for it and the detector's recipe came in only because it also happened to
    score best. Then by its weights: the run directory is two levels up from
    best.pt, against the training root and the repo, which is how the
    hand-trained classifiers in top-level directories are found.

    A promoted model some OTHER trainer produced (the ViT leash model) has no
    ultralytics recipe to give, and is not looked for.
    """
    best = promoted_entry(family)
    if not best or (best.get('trainer') or 'yolo') != 'yolo':
        return None
    tries = []
    run = best.get('run')
    if isinstance(run, str) and _plain_name(run):
        tries.append(os.path.join(runs_root(family, 'yolo'), run))
    weights = best.get('weights')
    if isinstance(weights, str) and weights:
        for base in (bd.training_root(), REPO):
            tries.append(os.path.dirname(os.path.dirname(
                os.path.join(base, weights))))
    for run in tries:
        path = os.path.join(run, 'args.yaml')
        if os.path.isfile(path) and trained(run):
            return path
    return None


def _coerce(key, value, tables):
    """One value, as the type ultralytics declares for that key."""
    if key == 'pretrained':
        # A PATH HERE TRAINED FROM RANDOM INIT. ultralytics takes pretrained
        # as a bool OR a checkpoint path, but it is not among its bool keys,
        # so it fell to the default's type below -- and any text that is not
        # "true" came out False: `pretrained=<a .pt>` typed into the params
        # box asked for that checkpoint and got no pretrained weights at all,
        # under a form that showed the path. A checkpoint to start from is
        # the weights selector's job (--weights), where it is resolved,
        # digested and recorded as the run's start.
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ('true', '1', 'yes', 'on'):
            return True
        if text in ('false', '0', 'no', 'off'):
            return False
        raise ValueError('pretrained is true or false here, not %r -- to '
                         'start from a checkpoint, choose it with the weights '
                         'selector (--weights), not the parameters'
                         % (value,))
    if key in tables['bool']:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ('true', '1', 'yes', 'on'):
            return True
        if text in ('false', '0', 'no', 'off'):
            return False
        raise ValueError('%s is true or false, not %r' % (key, value))
    if key == 'batch':
        # BATCH IS A COUNT OR A FRACTION, and the difference is not cosmetic.
        # ultralytics lists it as a float so that 0 < batch < 1 can mean "use
        # that share of the card", and -1 means work it out. Anything else is
        # a number of images -- and torch's BatchSampler raises on a float:
        # inheriting `batch: 2` from a previous run produced 2.0 and every
        # detector run died at the first dataloader with
        # "batch_size should be a positive integer value, but got 2.0".
        text = str(value).strip().lower()
        if text == 'auto':
            return -1
        try:
            got = float(text)
        except ValueError:
            raise ValueError('batch is a number, or "auto", not %r' % (value,))
        return got if 0.0 < got < 1.0 else int(got)
    if key in tables['int']:
        try:
            return int(float(str(value).strip()))
        except ValueError:
            # A refusal is read by whoever typed it, so it says what was
            # wanted rather than repeating float()'s complaint about a str.
            raise ValueError('%s is a whole number, not %r' % (key, value))
    if key in tables['float'] or key in tables['fraction']:
        try:
            got = float(str(value).strip())
        except ValueError:
            raise ValueError('%s is a number, not %r' % (key, value))
        if key in tables['fraction'] and not 0.0 <= got <= 1.0:
            raise ValueError('%s is a fraction between 0 and 1, not %r'
                             % (key, value))
        return got
    text = str(value).strip()
    if text.lower() in ('none', 'null', ''):
        return None
    default = tables['defaults'].get(key)
    if isinstance(default, bool):
        return text.lower() in ('true', '1', 'yes', 'on')
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(float(text))
        except ValueError:
            return text
    if isinstance(default, float):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def resolve(family, overrides=None, tables=None):
    """The parameters this run will use, and where each one came from.

    Three layers, each one able to overrule the last: ultralytics' defaults,
    the last run in this project, and whatever was asked for now. The
    provenance is kept because "why is this training at 1280" is a question
    with an answer, and the answer is usually "the run before it did".
    """
    tables = tables or _cfg_tables()
    inherited, source, label = last_args(family)
    label = label or 'the last run'
    params, whence = {}, {}
    for key, raw in sorted(inherited.items()):
        if key in PER_RUN or key not in tables['defaults']:
            continue
        try:
            got = _coerce(key, raw, tables)
        except ValueError:
            continue
        if got != tables['defaults'].get(key):
            params[key] = got
            whence[key] = label
    bad = []
    for key, raw in sorted((overrides or {}).items()):
        if key in PER_RUN:
            bad.append('%s is decided by the run, not set on it' % (key,))
            continue
        if key not in tables['defaults']:
            bad.append('%s is not a training parameter in ultralytics %s'
                       % (key, _version()))
            continue
        try:
            params[key] = _coerce(key, raw, tables)
        except ValueError as e:
            bad.append(str(e))
            continue
        whence[key] = 'you'
    # ULTRALYTICS TRAINS A CLASSIFIER AT 224 UNLESS IT IS TOLD A SIZE.
    # ClassificationTrainer.__init__ substitutes imgsz=224 whenever imgsz is
    # not among the overrides -- and this function drops every inherited value
    # that equals an ultralytics default, so `imgsz: 640` in the promoted
    # run's args.yaml (640 IS the default) was dropped here and silently
    # became 224 there. Both promoted classifiers were trained at 640, the
    # runs that went to 224 scored worse, and nothing on the form said the
    # size had changed. So a classifier always states its size.
    if PROJECTS[family]['task'] == 'classify' and 'imgsz' not in params:
        raw = inherited.get('imgsz')
        try:
            params['imgsz'] = (_coerce('imgsz', raw, tables) if raw
                               else tables['defaults']['imgsz'])
            whence['imgsz'] = label if raw else 'the ultralytics default'
        except ValueError:
            params['imgsz'] = tables['defaults']['imgsz']
            whence['imgsz'] = 'the ultralytics default'
    return params, whence, source, bad


def _version():
    try:
        import ultralytics
        return ultralytics.__version__
    except Exception:                     # noqa: BLE001
        return '?'


def find_dataset(family, want, trainer=None):
    """A dataset by id, by name, or by path -- and it must be one of this
    family's, because training a detector on crops fails deep inside
    ultralytics with a message about channels. For the ViT leash trainer it
    must also carry the pad050 crops that trainer reads."""
    root = bd.training_root()
    path = want if os.path.isabs(want) else os.path.join(root, want)
    if not os.path.isdir(path):
        raise SystemExit('no such dataset: %s' % (want,))
    man = os.path.join(path, 'bundle', 'manifest.json')
    got = None
    if os.path.isfile(man):
        try:
            with open(man) as fh:
                got = json.load(fh)
        except (OSError, ValueError):
            got = None
    if got and got.get('family') and got['family'] != family:
        raise SystemExit('%s was built for %s, not %s'
                         % (os.path.basename(path), got['family'], family))
    # A directory carrying a generated name and no bundle is a build that was
    # killed: the bundle is the last thing a build writes. However many images
    # had been copied by then look exactly like a dataset from here, and
    # training on it trains on an arbitrary fraction of one.
    if got is None and bd.BUILT_RE.match(os.path.basename(path)):
        raise SystemExit('%s is an unfinished build -- it has no bundle, so '
                         'it is however much of a dataset was copied before '
                         'the build was stopped. Delete it and build again.'
                         % (os.path.basename(path),))
    kind = PROJECTS[family]['task']
    if kind == 'detect':
        data = os.path.join(path, 'dataset.yaml')
        if not os.path.isfile(data):
            raise SystemExit('%s has no dataset.yaml, so it is not a '
                             'detector dataset' % (path,))
    else:
        data = path
        if not os.path.isdir(os.path.join(path, 'train')):
            raise SystemExit('%s has no train/ directory, so it is not a '
                             'classification dataset' % (path,))
    # THE ViT TRAINER READS ITS OWN FRAMING. The crops under train/ and val/
    # are the production YOLO framing (the detector box); the ViT model was
    # trained, and is run by gate_store, on pad050 crops cut from the full
    # frame -- which a build writes into <dataset>/pad050/. A leash dataset
    # from before that is a dataset this trainer cannot read, and saying so
    # here beats a run that dies on its first missing file.
    if PROJECTS[family].get('trainer') and \
            _trainer(family, trainer) == 'vit' and \
            not os.path.isdir(os.path.join(path, VIT_FRAMING)):
        raise SystemExit(
            '%s has no %s/ directory, which the ViT leash trainer reads -- '
            'rebuild the dataset: it has no %s crops (or add them to this '
            'one: build_dataset.py --family leash --add-framing %s '
            '--dataset %s)' % (os.path.basename(path), VIT_FRAMING,
                               VIT_FRAMING, VIT_FRAMING,
                               os.path.basename(path)))
    return {'path': path, 'data': data, 'id': os.path.basename(path),
            'manifest': got,
            'manifest_sha256': bd.sha256(man) if os.path.isfile(man) else None}


def run_name(family, dataset_id, now=None):
    """A run is named for what it trained on, plus the time, so the run list
    reads as a history rather than as train, train2, train-2, train3."""
    stamp = time.strftime('%Y%m%d-%H%M', time.localtime(now or time.time()))
    return '%s_%s' % (dataset_id, stamp)


def resumable(family, name):
    """The checkpoint a stopped run can be continued from, or None.

    ultralytics writes weights/last.pt every epoch and can pick a run up from
    it, reading back the arguments it was launched with -- but only while the
    run directory it wrote them into is still there. A run that never finished
    an epoch has nothing to continue from and is a fresh start, not a resume.

    Never a ViT run (resume_refusal says why). A YOLO run of a family whose
    page trainer is now the ViT one is still found in its YOLO project.
    """
    if not family or not name or os.sep in str(name):
        return None
    if is_vit_run(family, name):
        return None
    run = os.path.join(runs_root(family, 'yolo'), str(name))
    last = os.path.join(run, 'weights', 'last.pt')
    if not os.path.isfile(last) or \
            not os.path.isfile(os.path.join(run, 'args.yaml')):
        return None
    # A RUN THAT REACHED ITS LAST EPOCH HAS NOTHING TO CONTINUE. This is
    # ultralytics' own condition (start_epoch < epochs, trainer.py) worked out
    # from the two files that are readable without torch -- otherwise a resume
    # spends a minute scanning the dataset and then aborts on an assertion.
    want = None
    try:
        with open(os.path.join(run, 'args.yaml')) as fh:
            for line in fh:
                key, _, raw = line.partition(': ')
                if key.strip() == 'epochs' and not line.startswith(' '):
                    want = int(float(raw.strip()))
                    break
    except (OSError, ValueError):
        want = None
    done = 0
    try:
        with open(os.path.join(run, 'results.csv')) as fh:
            fh.readline()
            done = sum(1 for line in fh if line.strip())
    except OSError:
        done = 0
    if want and done >= want:
        return None
    return last


def recorded_data(run_dir):
    """The dataset a run was launched against, out of its own args.yaml."""
    path = os.path.join(run_dir, 'args.yaml')
    try:
        with open(path) as fh:
            for line in fh:
                key, _, raw = line.partition(': ')
                if key.strip() == 'data' and not line.startswith(' '):
                    got = raw.strip().strip("'\"")
                    return got or None
    except OSError:
        pass
    return None


def resume(family, name, by=''):
    """Continue a run that was stopped, in the directory it already has.

    Deliberately takes no parameters. ultralytics resumes from the arguments
    recorded in the run itself, and a resume that quietly trained on different
    settings than the epochs before it would produce one results.csv covering
    two different runs.
    """
    why = resume_refusal(family, name)
    if why:
        raise SystemExit(why)
    last = resumable(family, name)
    if last is None:
        raise SystemExit('%s cannot be resumed: no weights/last.pt beside an '
                         'args.yaml, so there is nothing to continue from'
                         % (name,))
    save_dir = os.path.dirname(os.path.dirname(last))
    # THE DATASET IS PINNED, AND HAS TO STILL BE THERE. ultralytics quietly
    # swaps in its own default when the dataset a checkpoint names has gone
    # (trainer.py check_resume), and an unset default resolves to coco8.yaml
    # for a detector, imagenet10 for a classifier -- so a resume after the
    # dataset was deleted would train on somebody else's toy dataset and
    # write the result over this run's weights.
    data = recorded_data(save_dir)
    if not data:
        raise SystemExit('%s does not record which dataset it trained on, so '
                         'it cannot be safely resumed' % (name,))
    if not os.path.exists(data):
        raise SystemExit('the dataset %s trained on is gone (%s) -- resuming '
                         'now would train on ultralytics\' default dataset '
                         'and write it over this run. Build it again and '
                         'start a new run.' % (name, data))
    started = int(time.time())
    head = bd.git_head()
    print('resuming %s' % (save_dir,), flush=True)
    print('  from      %s' % (last,), flush=True)
    print('  data      %s' % (data,), flush=True)
    os.environ.setdefault('COMET_PROJECT_NAME', PROJECTS[family]['project'])
    comet_env()
    from ultralytics import YOLO
    err = None
    metrics = None
    try:
        results = YOLO(last).train(resume=True, data=data)
        metrics = _metrics_of(results)
    except BaseException as e:            # noqa: BLE001 - recorded, re-raised
        err = '%s: %s' % (type(e).__name__, e)
        raise
    finally:
        doc = {'bundle_version': 1, 'family': family, 'name': str(name),
               'run_dir': save_dir, 'resumed_at': started,
               'resumed_at_iso': time.strftime('%Y-%m-%dT%H:%M:%S',
                                               time.localtime(started)),
               'resumed_from': weights_record(last), 'data': data,
               'by': str(by or ''), 'error': err, 'metrics': metrics,
               'command': {'argv': list(sys.argv), 'cwd': os.getcwd(),
                           'python': sys.executable},
               'versions': {'ultralytics': _version(),
                            'torch': _torch_version(),
                            'python': sys.version.split()[0]},
               'git': head}
        # BESIDE the original record, never over it: the first bundle says
        # what this run was launched with, and that is what the epochs before
        # the interruption actually trained on.
        _write_bundle_as(save_dir, 'resume.json', doc)
    print('\ndone: %s' % (save_dir,), flush=True)
    return {'ok': True, 'save_dir': save_dir, 'metrics': metrics}


def _write_bundle_as(save_dir, name, doc):
    try:
        bundle = os.path.join(save_dir, 'bundle')
        os.makedirs(bundle, exist_ok=True)
        tmp = os.path.join(bundle, name + '.tmp')
        with open(tmp, 'w') as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
        os.replace(tmp, os.path.join(bundle, name))
        src = os.path.join(save_dir, 'results.csv')
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(bundle, 'results.csv'))
    except OSError:
        pass


def comet_env(env_file=None):
    """Load the COMET_* variables from the training repo's own .env.

    The names that were loaded come back; the values go only into
    os.environ, and existing variables are never overridden -- a shell that
    exported its own key keeps it.

    WITHOUT THIS, A RUN FROM THE TRAIN PAGE NEVER REACHES COMET. The old
    runs logged because a person's shell had the key exported; the page's
    job runner starts from a clean environment, comet_ml finds no key, and
    ultralytics' Comet callback silently declines -- no error, no
    experiment, a training that looks fine everywhere except the one place
    metrics are compared. The key lives beside the datasets it describes
    (comet_env_file in the dashboard config, or <training_root>/.env) and
    is read at launch time, never copied anywhere.
    """
    path = (env_file or os.environ.get('COMET_ENV_FILE')
            or bd._cfg('comet_env_file')
            or os.path.join(bd.training_root(), '.env'))
    loaded = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                k, _, v = line.partition('=')
                k = k.strip()
                if not k.startswith('COMET_') or k in os.environ:
                    continue
                os.environ[k] = v.strip().strip('"').strip("'")
                loaded.append(k)
    except OSError:
        pass
    return loaded


def launch(family, dataset, overrides=None, weights=None, name=None,
           by='', dry_run=False, trainer=None):
    """Resolve everything, refuse anything wrong, then train."""
    if family not in PROJECTS:
        raise SystemExit('no such model: %s' % (family,))
    if _trainer(family, trainer) == 'vit':
        return launch_vit(dataset, overrides=overrides, weights=weights,
                          name=name, by=by, dry_run=dry_run)
    tables = _cfg_tables()
    ds = find_dataset(family, dataset, trainer='yolo')
    params, whence, source, bad = resolve(family, overrides, tables)
    if bad:
        for line in bad:
            print('refused: ' + line, file=sys.stderr)
        raise SystemExit('nothing was started')
    spec = PROJECTS[family]
    root = bd.training_root()
    project = os.path.join(root, 'runs', spec['task'], spec['project'])
    name = name or run_name(family, ds['id'])
    save_dir = os.path.join(project, name)
    if os.path.exists(save_dir):
        raise SystemExit('%s already exists' % (save_dir,))
    if weights:
        model, model_from = weights, 'you'
    else:
        model, model_from, _src = start_weights(family)
    started = int(time.time())
    # Taken now, not when the run ends: a training run is hours long, and the
    # manifest is written at the end, so this recorded whatever was checked
    # out by then rather than the code that trained the weights.
    head = bd.git_head()

    print('training %s on %s' % (family, ds['id']), flush=True)
    print('  weights   %s' % (model,), flush=True)
    print('            (%s)' % (model_from,), flush=True)
    print('  data      %s' % (ds['data'],), flush=True)
    print('  run       %s' % (save_dir,), flush=True)
    print('  inherited %s' % (source or 'nothing — ultralytics defaults'),
          flush=True)
    why = inherited_why(last_args(family)[2], source)
    if why:
        print('            (%s)' % (why,), flush=True)
    for key in sorted(params):
        print('  %-14s %-10r %s' % (key, params[key],
                                    whence.get(key, '')), flush=True)
    if dry_run:
        print('\n--dry-run: nothing was started', flush=True)
        # the start too: the form's tooltip says what show_defaults said,
        # and this is what YOLO() would actually have been handed
        return {'ok': True, 'dry_run': True, 'params': params,
                'save_dir': save_dir, 'dataset': ds['id'],
                'weights': model, 'weights_from': model_from}

    # THE COMET PROJECT IS SET BY ENVIRONMENT, not by `project=`. ultralytics
    # passes project= straight through as the Comet workspace name, and an
    # absolute path there creates a junk project named after a directory.
    os.environ.setdefault('COMET_PROJECT_NAME', spec['project'])
    got = comet_env()
    if got:
        print('  comet     %s loaded, project %s'
              % (', '.join(got), spec['project']), flush=True)
    elif 'COMET_API_KEY' not in os.environ:
        # Loud, because silence was the failure: the callback declines
        # quietly and the run trains to completion with no experiment.
        print('  comet     NO KEY -- this run will not reach Comet '
              '(set comet_env_file, or COMET_API_KEY)', flush=True)
    # NOTHING MAY CREATE save_dir BEFORE ULTRALYTICS DOES. It is handed
    # exist_ok=False and increments the name when the directory is already
    # there, so a bundle copied in early sent the whole run to `<name>-2`
    # while the record sat in `<name>` -- and the page, which looks up the
    # name the dashboard chose, then found a directory with no weights, no
    # score and nothing to resume, for a run that was training normally.
    from ultralytics import YOLO
    kept = {}
    err = None
    metrics = None
    try:
        model_obj = YOLO(model)
        results = model_obj.train(data=ds['data'], project=project, name=name,
                                  exist_ok=False, **params)
        metrics = _metrics_of(results)
    except BaseException as e:            # noqa: BLE001 - recorded, re-raised
        err = '%s: %s' % (type(e).__name__, e)
        raise
    finally:
        # ...so the dataset's record is copied here instead, once the run
        # directory exists. A run killed outright loses it, which is the same
        # deal the manifest itself has always had.
        try:
            kept = _keep_dataset_record(os.path.join(save_dir, 'bundle'), ds)
        except Exception:                 # noqa: BLE001 - provenance, not flow
            kept = {}
        _write_bundle(save_dir, {
            'bundle_version': 1,
            'family': family, 'task': spec['task'], 'project': spec['project'],
            'name': name, 'run_dir': save_dir,
            'started_at': started,
            'started_at_iso': time.strftime('%Y-%m-%dT%H:%M:%S',
                                            time.localtime(started)),
            'ended_at': int(time.time()),
            'seconds': int(time.time()) - started,
            'by': str(by or ''),
            'error': err,
            'metrics': metrics,
            'weights': model,
            'weights_from': model_from,
            'weights_record': weights_record(model),
            'dataset_record': kept,
            'dataset': {'id': ds['id'], 'path': ds['path'],
                        'data': ds['data'],
                        'manifest_sha256': ds['manifest_sha256'],
                        'counts': (ds['manifest'] or {}).get('counts'),
                        'built_at_iso': (ds['manifest']
                                         or {}).get('built_at_iso')},
            'params': params,
            'params_from': whence,
            'inherited_from': source,
            'inherited_why': why,
            'command': {'argv': list(sys.argv), 'cwd': os.getcwd(),
                        'python': sys.executable},
            'versions': {'ultralytics': _version(),
                         'torch': _torch_version(),
                         'python': sys.version.split()[0]},
            'git': head,
        })
    print('\ndone: %s' % (save_dir,), flush=True)
    return {'ok': True, 'save_dir': save_dir, 'params': params,
            'dataset': ds['id'], 'metrics': metrics}


def weights_record(model, root=None):
    """The checkpoint this run started from, named so it can be found again.

    `yolo26x.pt` is not a file: ultralytics resolves a bare name against the
    working directory and its own cache, and a fine-tune from a previous run
    records a path inside a run directory that later gets cleared. The one
    input to a training run with no integrity record now has one.
    """
    out = {'name': str(model), 'path': None, 'sha256': None, 'bytes': None}
    tries = [str(model)]
    if not os.path.isabs(str(model)):
        tries.append(os.path.join(root or bd.training_root(), str(model)))
        tries.append(os.path.join(os.getcwd(), str(model)))
    for path in tries:
        if os.path.isfile(path):
            out['path'] = os.path.abspath(path)
            try:
                out['bytes'] = os.path.getsize(path)
                out['sha256'] = bd.sha256(path)
            except OSError:
                pass
            break
    return out


def _inherited_weights(family):
    got, _, _ = last_args(family)
    model = got.get('model') or None
    # A run resumed from its own weights/last.pt records that absolute path as
    # its model, and inheriting it would start the next run from the previous
    # one's checkpoint instead of from pretrained weights -- silently, under a
    # form that says "inherited".
    if model and (os.sep in model or not model.endswith('.pt')):
        return None
    return model


def start_weights(family):
    """(checkpoint, where it came from, 'promoted'|'inherited'|'base'): what
    a run of this family starts from when nobody picked weights.

    THE DETECTOR STARTS FROM THE PROMOTED DETECTOR. Its promoted run was a
    fine-tune -- 25 epochs at lr0 0.002 from the detector before it -- and
    that is the recipe it now inherits. Started from yolo26x.pt instead, the
    page ran a fine-tune schedule on COCO weights: a different and badly
    under-trained run, under a form that said "inherited". The promoted
    checkpoint is best_models.json's best.weights, relative to the repo (the
    .pt beside the exported engine, sha-checked in data/engines/SHA256SUMS),
    and it has to be ON THIS MACHINE: a run that cannot open its start would
    otherwise fall over in YOLO() after a job had been recorded for it, so a
    missing one falls back to the old start and says so.

    Never a run's own weights/last.pt: that is a resume, and _inherited_weights
    refuses it for the same reason.
    """
    spec = PROJECTS[family]
    note = ''
    if spec.get('start') == 'promoted':
        rel = promoted_entry(family).get('weights')
        if isinstance(rel, str) and rel.endswith('.pt'):
            path = rel if os.path.isabs(rel) else os.path.join(REPO, rel)
            if os.path.isfile(path):
                return (path, "the promoted model's checkpoint "
                              "(best_models.json %s best.weights)"
                        % (spec['project'],), 'promoted')
            note = ('the promoted checkpoint %s is not on this machine, so '
                    % (rel,))
        else:
            note = ('best_models.json names no promoted .pt for %s, so '
                    % (spec['project'],))
    got = _inherited_weights(family)
    if got:
        return got, note + "the inherited run's starting weights", 'inherited'
    return spec['weights'], note + "the family's base weights", 'base'


# ── the ViT leash trainer ───────────────────────────────────────────────────
# Everything below hands a leash run to tools/detect/train_leash_vit.py. What
# stays HERE is what the page needs without torch: the recipe, the checks on
# what was typed into the form, and the command line. The training itself
# runs in vit_python, which has torch + transformers and not ultralytics.

def vit_dir():
    """The promoted ViT leash model's directory (best_models.json
    leash-models best.vit_model, under the training root), or None."""
    best = promoted_entry('leash')
    rel = best.get('vit_model') if best.get('trainer') == 'vit' else None
    if not isinstance(rel, str) or not rel:
        return None
    for base in (bd.training_root(), REPO):
        path = os.path.join(base, rel)
        if os.path.isfile(os.path.join(path, 'summary.json')):
            return path
    return None


def _vit_coerce(key, value, kind):
    """One ViT recipe value, typed and range-checked. The same contract as
    _coerce: the value came from a web form, and a refusal names the key."""
    text = str(value).strip()
    if kind == 'text':
        if key == 'framing' and text != VIT_FRAMING:
            raise ValueError('framing is %s, not %r: the dataset holds %s '
                             'crops only, and %s is what production cuts for '
                             'this model' % (VIT_FRAMING, value, VIT_FRAMING,
                                             VIT_FRAMING))
        return text
    if kind == 'int':
        try:
            got = float(text)
        except ValueError:
            raise ValueError('%s is a whole number, not %r' % (key, value))
        if got != int(got):
            raise ValueError('%s is a whole number, not %r' % (key, value))
        got = int(got)
        low = 0 if key in ('seed', 'unfreeze') else 1
        if got < low:
            raise ValueError('%s is at least %d, not %r' % (key, low, value))
        return got
    try:
        got = float(text)
    except ValueError:
        raise ValueError('%s is a number, not %r' % (key, value))
    if got != got or got in (float('inf'), float('-inf')):
        raise ValueError('%s is a number, not %r' % (key, value))
    if kind == 'fraction' and not 0.0 <= got < 1.0:
        raise ValueError('%s is a fraction from 0 to below 1, not %r'
                         % (key, value))
    if key == 'layer_decay' and not 0.0 < got <= 1.0:
        raise ValueError('layer_decay is above 0 and at most 1, not %r'
                         % (value,))
    if key in ('lr_head', 'lr_backbone', 'clip') and got <= 0:
        raise ValueError('%s is above 0, not %r' % (key, value))
    if got < 0:
        raise ValueError('%s is not negative, not %r' % (key, value))
    return got


def vit_recipe():
    """(recipe, summary.json path, summary): the promoted ViT model's own
    record of how it was trained, as the typed values of VIT_FIELDS.

    Its summary.json carries the recipe twice -- "recipe" (finetune.py's
    RECIPE_FLAGS) and "args" (the whole command line, where stop_at lives) --
    and the recipe wins where both have a key. A key the record does not
    have is an error, not a default: a ViT fine-tune has no library defaults
    to fall back to, and a value made up here would be a different recipe.
    """
    d = vit_dir()
    if not d:
        raise SystemExit(
            'the leash classifier trains with the ViT trainer '
            '(best_models.json leash-models best.trainer), but no promoted '
            "ViT model's summary.json was found under the training root "
            '(best.vit_model) -- there is no recipe to start from')
    path = os.path.join(d, 'summary.json')
    try:
        with open(path) as fh:
            summary = json.load(fh)
    except (OSError, ValueError) as e:
        raise SystemExit('%s is unreadable: %s' % (path, e))
    raw = dict(summary.get('args') or {})
    raw.update(summary.get('recipe') or {})
    # finetune.py: stop_at 0 means "the whole schedule"
    if not raw.get('stop_at'):
        raw['stop_at'] = summary.get('stop_at') or raw.get('epochs')
    out, missing = {}, []
    for key, kind, _why in VIT_FIELDS:
        if raw.get(key) is None:
            missing.append(key)
            continue
        try:
            out[key] = _vit_coerce(key, raw[key], kind)
        except ValueError as e:
            raise SystemExit('%s: %s' % (path, e))
    if missing:
        raise SystemExit('%s records no %s, so the recipe it was trained '
                         'with cannot be repeated'
                         % (path, ', '.join(missing)))
    return out, path, summary


def resolve_vit(overrides=None):
    """resolve() for the ViT trainer: (params, whence, source, bad), the
    promoted model's recipe with whatever was asked for now on top."""
    params, source, _summary = vit_recipe()
    whence = {k: 'the promoted run' for k in params}
    kinds = {k: kind for k, kind, _w in VIT_FIELDS}
    bad = []
    for key, raw in sorted((overrides or {}).items()):
        if key not in kinds:
            bad.append('%s is not a ViT recipe parameter (the recipe is %s)'
                       % (key, ', '.join(k for k, _t, _w in VIT_FIELDS)))
            continue
        try:
            params[key] = _vit_coerce(key, raw, kinds[key])
        except ValueError as e:
            bad.append(str(e))
            continue
        whence[key] = 'you'
    if not bad and params['stop_at'] > params['epochs']:
        bad.append('stop_at (%d) is past the end of the %d-epoch schedule'
                   % (params['stop_at'], params['epochs']))
    return params, whence, source, bad


def vit_python():
    """The interpreter that has torch + transformers: $VIT_PYTHON, or
    vit_python in the dashboard config. Refused by name when it is missing,
    because the alternative is this process -- which has ultralytics, and no
    transformers -- failing on an import an hour into nothing."""
    got = bd._cfg('vit_python')
    if not got:
        raise SystemExit('no vit_python: the ViT leash trainer needs an '
                         'interpreter with torch + transformers -- set '
                         '$VIT_PYTHON, or vit_python in '
                         'tools/dashboard/dashboard.config.json')
    if not (os.path.isfile(got) and os.access(got, os.X_OK)):
        raise SystemExit('vit_python is %s, which is not an interpreter on '
                         'this machine' % (got,))
    return got


def vit_argv(dataset_path, out, params, by=''):
    """The ViT trainer's command line. One function, so a dry run prints
    exactly what a real run executes."""
    return [vit_python(), VIT_TRAINER, '--dataset', dataset_path,
            '--out', out, '--params-json', json.dumps(params, sort_keys=True),
            '--by', str(by or '')]


def launch_vit(dataset, overrides=None, weights=None, name=None, by='',
               dry_run=False):
    """Check everything a ViT leash run needs, then run train_leash_vit.py
    in vit_python and pass its exit status back.

    THE CHILD WRITES TO THIS PROCESS'S OWN STDOUT. It inherits the file
    descriptors rather than being piped through here, so its PROGRESS lines
    land in the job log the moment it prints them, and the job runner's
    stop -- a signal to the whole process group -- reaches it as well.
    """
    if weights:
        raise SystemExit('--weights is not taken by the ViT trainer: it '
                         'always starts from the DINOv3 base model in the '
                         'local Hugging Face cache, and fine-tunes its last '
                         'blocks. A different start is a different recipe.')
    ds = find_dataset('leash', dataset, trainer='vit')
    params, whence, source, bad = resolve_vit(overrides)
    if bad:
        for line in bad:
            print('refused: ' + line, file=sys.stderr)
        raise SystemExit('nothing was started')
    try:
        with open(VIT_TRAINER):
            pass
    except OSError:
        raise SystemExit('the ViT trainer is not here: %s' % (VIT_TRAINER,))
    name = name or run_name('leash', ds['id'])
    if not _plain_name(name):
        raise SystemExit('that is not a run name: %r' % (name,))
    root = runs_root('leash', 'vit')
    out = os.path.join(root, name)
    if os.path.exists(out):
        raise SystemExit('%s already exists' % (out,))
    argv = vit_argv(ds['path'], out, params, by=by)
    print('training leash (ViT) on %s' % (ds['id'],), flush=True)
    print('  weights   %s (the DINOv3 base, last %d blocks fine-tuned)'
          % (_vit_model_id(), params['unfreeze']), flush=True)
    print('  data      %s' % (os.path.join(ds['path'], VIT_FRAMING),),
          flush=True)
    print('  run       %s' % (out,), flush=True)
    print('  inherited %s' % (source,), flush=True)
    print('            (promoted run)', flush=True)
    for key in sorted(params):
        print('  %-14s %-10r %s' % (key, params[key], whence.get(key, '')),
              flush=True)
    print('  command   %s' % (' '.join(argv),), flush=True)
    if dry_run:
        print('\n--dry-run: nothing was started', flush=True)
        return {'ok': True, 'dry_run': True, 'params': params,
                'save_dir': out, 'dataset': ds['id'], 'argv': argv,
                'trainer': 'vit'}
    # the project directory, never the run's: the trainer refuses an out
    # that is already there and not empty, and it is the one that makes it
    os.makedirs(root, exist_ok=True)
    # vit_python is run without LD_LIBRARY_PATH: the env's own torch brings
    # its CUDA libraries, and a system path in front of them loads the wrong
    # ones
    env = dict(os.environ)
    env.pop('LD_LIBRARY_PATH', None)
    rc = subprocess.call(argv, env=env)
    print('\n%s: %s' % ('done' if rc == 0 else 'failed (exit %d)' % rc, out),
          flush=True)
    return {'ok': rc == 0, 'rc': rc, 'save_dir': out, 'params': params,
            'dataset': ds['id'], 'trainer': 'vit'}


def _vit_model_id(summary=None):
    try:
        if summary is None:
            summary = vit_recipe()[2]
        return summary.get('model_id') or 'DINOv3'
    except SystemExit:
        return 'DINOv3'


def show_defaults_vit():
    """show_defaults() for the ViT trainer, in the shape the page already
    draws: one field per recipe key, its value and where it came from."""
    params, source, summary = vit_recipe()
    model = _vit_model_id(summary)
    out = {'family': 'leash', 'trainer': 'vit', 'ultralytics': None,
           'transformers': summary.get('transformers'),
           'inherited_from': source, 'inherited_why': 'promoted run',
           'weights': model,
           'weights_from': ('DINOv3 ViT-L/16 (fine-tune of the last %d '
                            'blocks), from the local Hugging Face cache'
                            % (params['unfreeze'],)),
           'weights_source': 'base',
           'fields': []}
    for key, kind, why in VIT_FIELDS:
        out['fields'].append({'key': key, 'why': why, 'value': params[key],
                              'default': params[key],
                              'from': 'the promoted run', 'type': kind})
    return out


def _torch_version():
    try:
        import torch
        return torch.__version__
    except Exception:                     # noqa: BLE001
        return None


def _metrics_of(results):
    try:
        got = getattr(results, 'results_dict', None)
        return {str(k): float(v) for k, v in (got or {}).items()
                if isinstance(v, (int, float))}
    except Exception:                     # noqa: BLE001
        return None


def _write_bundle(save_dir, doc):
    """The run's own record. Written even when the run threw, because a run
    that fell over after two hours is exactly the one somebody needs the
    parameters of."""
    try:
        bundle = os.path.join(save_dir, 'bundle')
        os.makedirs(bundle, exist_ok=True)
        tmp = os.path.join(bundle, 'manifest.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
        os.replace(tmp, os.path.join(bundle, 'manifest.json'))
        # ultralytics' own record beside it, so the run is self-contained
        for who in ('args.yaml', 'results.csv'):
            src = os.path.join(save_dir, who)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(bundle, who))
    except OSError:
        pass


def _keep_dataset_record(bundle, ds):
    """Copy the dataset's own record into the run.

    The run recorded which dataset it trained on as a path and a digest of a
    file inside that dataset -- so deleting the dataset, which is gigabytes
    somebody will eventually clear, takes the answer to "which images" with
    it, and the digest is then a hash of a file nobody can produce. A dataset
    is deleted; a run is a result. The record travels with the result.
    """
    try:
        os.makedirs(bundle, exist_ok=True)
    except OSError:
        return {}
    src = os.path.join(ds['path'], 'bundle')
    want = {'manifest.json': 'dataset_manifest.json',
            'files.json': 'dataset_files.json',
            'inputs.json': 'dataset_inputs.json',
            'label_studio_export.json': 'dataset_label_studio_export.json'}
    kept = {}
    for name, as_name in want.items():
        path = os.path.join(src, name)
        if not os.path.isfile(path):
            continue
        try:
            shutil.copy2(path, os.path.join(bundle, as_name))
            kept[as_name] = bd.sha256(os.path.join(bundle, as_name))
        except OSError:
            pass
    # ...and the class map, which for a detector lives nowhere else: the
    # dataset.yaml names the classes the label indices mean.
    yaml = os.path.join(ds['path'], 'dataset.yaml')
    if os.path.isfile(yaml):
        try:
            shutil.copy2(yaml, os.path.join(bundle, 'dataset.yaml'))
            kept['dataset.yaml'] = bd.sha256(os.path.join(bundle,
                                                          'dataset.yaml'))
        except OSError:
            pass
    return kept


def show_defaults(family, trainer=None):
    """What the dashboard needs to draw the form, without importing
    ultralytics: it runs this and reads the JSON.

    `weights` is the checkpoint a run started now with no weights picked
    really starts from (start_weights), not the family's base name: the
    page's "inherited" button says it in its tooltip. `inherited_why` says
    which rule chose `inherited_from`."""
    if _trainer(family, trainer) == 'vit':
        return show_defaults_vit()
    tables = _cfg_tables()
    params, whence, source, _bad = resolve(family, None, tables)
    model, model_from, kind = start_weights(family)
    out = {'family': family, 'trainer': 'yolo', 'ultralytics': _version(),
           'inherited_from': source,
           'inherited_why': inherited_why(last_args(family)[2], source),
           'weights': model, 'weights_from': model_from,
           'weights_source': kind,
           'fields': []}
    for key, why in EDITABLE:
        if key not in tables['defaults']:
            continue                      # not a parameter in this version
        out['fields'].append({
            'key': key, 'why': why,
            'value': params.get(key, tables['defaults'][key]),
            'default': tables['defaults'][key],
            'from': whence.get(key, 'the ultralytics default'),
            'type': ('bool' if key in tables['bool'] else
                     'int' if key in tables['int'] else
                     'fraction' if key in tables['fraction'] else
                     'float' if key in tables['float'] else 'text'),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--family', required=True, choices=sorted(PROJECTS))
    ap.add_argument('--dataset', help='a built dataset: its id, or a path')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override one parameter; repeatable')
    ap.add_argument('--params-json', help='every override at once, as JSON')
    ap.add_argument('--weights', help='starting weights (default: the '
                                      'promoted detector for dogdet, the '
                                      'base network the promoted run '
                                      'started from otherwise; refused by '
                                      'the ViT trainer)')
    ap.add_argument('--trainer', choices=TRAINERS,
                    help="which trainer (default: the one that trained the "
                         "family's promoted model; only leash has a choice)")
    ap.add_argument('--name', help='the run directory name')
    ap.add_argument('--resume', metavar='RUN',
                    help='continue a run that was stopped, from its own '
                         'weights/last.pt and its own recorded arguments')
    ap.add_argument('--by', default='')
    ap.add_argument('--show-defaults', action='store_true',
                    help='print the form the dashboard draws, as JSON')
    ap.add_argument('--dry-run', action='store_true',
                    help='resolve and check everything, start nothing')
    a = ap.parse_args(argv)
    trainer = _trainer(a.family, a.trainer)
    if a.show_defaults:
        print(json.dumps(show_defaults(a.family, trainer), indent=1,
                         sort_keys=True))
        return 0
    if not a.dataset and not a.resume:
        ap.error('--dataset is required unless --show-defaults or --resume')
    over = {}
    if a.params_json:
        try:
            got = json.loads(a.params_json)
        except ValueError as e:
            raise SystemExit('--params-json is not JSON: %s' % (e,))
        if not isinstance(got, dict):
            raise SystemExit('--params-json must be an object')
        over.update(got)
    for item in a.set:
        key, sep, value = item.partition('=')
        if not sep:
            raise SystemExit('--set wants KEY=VALUE, got %r' % (item,))
        over[key.strip()] = value
    if a.resume:
        if over or a.weights or a.dataset:
            raise SystemExit('a resume takes no dataset, no weights and no '
                             'parameters: it continues from what the run '
                             'itself recorded, and epochs trained on two '
                             'different settings would land in one '
                             'results.csv')
        if a.trainer == 'vit':
            raise SystemExit('ViT runs cannot be resumed: start a new run')
        resume(a.family, a.resume, by=a.by)
        return 0
    got = launch(a.family, a.dataset, overrides=over, weights=a.weights,
                 name=a.name, by=a.by, dry_run=a.dry_run, trainer=trainer)
    # the ViT trainer is a child process, and its exit status is the run's
    return int((got or {}).get('rc') or 0)


if __name__ == '__main__':
    sys.exit(main())
