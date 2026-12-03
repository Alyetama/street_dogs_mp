#!/usr/bin/env python3
"""Fine-tune the DINOv3 ViT leash classifier on one built leash dataset.

    <vit_python> tools/detect/train_leash_vit.py --dataset <dir or id> \\
        --out <training root>/runs/vit/leash-models/<name> \\
        [--params-json '{"stop_at": 4, ...}'] [--set KEY=VALUE] [--by NAME]
    ... --holdout-val      train on the train split, score val every epoch
    ... --smoke 24         24 crops, one epoch: does the whole path run

Normally started by `train_model.py --family leash` (the /train page's leash
button), which reads the promoted model's recipe and passes it here as
--params-json. Runs in vit_python (torch + transformers, the DINOv3 weights
in the local Hugging Face cache, offline), never in the ultralytics env.

WHAT THIS IS. A port of the training script that made the promoted leash
model (finetune.py --final in the leash90 work of the training repo; another
repo, so it is copied here, never imported), made dataset-agnostic: that
script was hardwired to its own 3,744-item list, this one reads any leash
dataset build_dataset writes. Its recipe is the one that cleared the frozen
test set (decision_u4: pad050, last 4 blocks, a 12-epoch schedule stopped at
epoch 4):

  model   facebook/dinov3-vitl16-pretrain-lvd1689m; the last `unfreeze` of
          its 24 blocks + the final norm train, everything else is frozen
          (requires_grad off, so no autograd graph is built for it -- checked
          on a real batch before the first step). The backbone is ALWAYS in
          eval(): in train mode HF DINOv3 jitters its RoPE coordinates, which
          would change the frozen blocks too. Head LN(2048) -> Dropout ->
          Linear(2048, 1) on concat[pooler_output, mean of the patch tokens
          without CLS and the 4 registers], in fp32. leash_vit._make_net is
          that network; this file only adds the head's initialisation.
  optim   AdamW (fused, its state allocated up front by a zero-lr step), head
          lr 1e-3, backbone lr 2e-5 at the top block and the norm, x0.8 per
          block going down; weight decay 0.05 on >= 2-D weights only. One
          linear warmup epoch, then cosine to 0 over `epochs` -- and the run
          STOPS at `stop_at`, so the schedule is the 12-epoch one the CV chose
          the epoch on, not a 4-epoch one. Grad clip 1.0. BCE with per-sample
          class weights n / (2 n_c). bf16 autocast, fp32 master weights,
          TF32 matmuls.
  input   the pad050 crop file (the detector box grown by half its long side,
          cut from the full frame, saved as a q95 JPEG: <dataset>/pad050/
          <split>/<label>/<uid>.jpg, written by build_dataset), decoded once
          into RAM as uint8 with the long side capped at 1.15 x res
          (BICUBIC, only if larger). Train aug BEFORE the letterbox: hflip
          p .5; a random crop of 0.8-1.0 of the area at 0.9-1.1 x the crop's
          own aspect; brightness / contrast / saturation U(0.8, 1.2) in a
          random order. Then letterbox to res x res on the ImageNet mean and
          normalise. Every random draw is seeded by [seed, 99, epoch(, item)]
          -- 99 is the final-fit tag of the original -- so two runs see the
          same shuffles and augmentations. Not the same weights bit for bit:
          the GPU's backward kernels are not deterministic, and two runs of
          the original on the same 64 crops differ by ~5e-5 in the weights
          after 4 steps, as much as a run of this port differs from either.
  items   crops.jsonl rows with split train / val and label leashed /
          unleashed, ordered by (split, label, uid): the order the promoted
          fit's item list had (it was the four class folders listed in
          turn), so on the promoted dataset the shuffles and augmentations
          are the promoted fit's own. Anything else in crops.jsonl is
          skipped and counted; the reserved test / acceptance crops are not
          in crops.jsonl at all. The FINAL fit trains on train + val merged
          (the recipe: the CV already chose the epoch), and records
          "holdout": "none". --holdout-val trains on train and reports val
          balanced accuracy and AUC after every epoch instead.

WHAT IT LEAVES in --out, which must not exist or be empty:

  config.json, trainable.pt   the model, in exactly the format leash_vit.load()
                              reads (the promoted directory's keys)
  parity.json                 64 training crops by frame and box with the p
                              the model gave them in memory, at the eval
                              batch: what gate_store --vit-model re-cuts from
                              the frames and must reproduce before it judges
                              anything (leash_vit.parity_check)
  selfcheck.npz               the same p, by crop file (finetune.py's record)
  summary.json, log.txt       the recipe, the per-epoch history, the code and
                              backbone fingerprints, the checks below
  args.yaml, results.csv      what the /train page lists a run by: the recipe
                              flat, and one row per epoch
  bundle/manifest.json        train_model's provenance record: who, when,
                              which dataset and its digest, how it ended

THE MODEL IS CHECKED BEFORE THE RUN COUNTS AS DONE. After saving it is loaded
back from disk with leash_vit.load() -- the function production uses -- and
must reproduce the in-memory p on the parity crops at the eval batch (max
|dp| <= 2e-3, no verdict flip). Then the parity crops are re-cut from their
frames through gate_store's own path and scored by the reloaded model,
exactly as `gate_store run --vit-model` will do it. Either failing exits
non-zero with the numbers: a model that does not reproduce itself is not a
model to promote. So does a fit whose parity frames can no longer be read at
the end (a drive unmounted mid-fit), unless --allow-unchecked-parity.

THE DATASET IS CHECKED BEFORE ANYTHING LOADS: its pad050/manifest.json must
record this framing, frac and JPEG quality and the digest of the crops.jsonl
it is read with, and no train / val row may name an image_id or sequence its
reserves.json holds out (a dataset with no reserves.json needs --no-reserve
on record in its rebuild_manifest.json).

Prints `PROGRESS <done> <total> <what>` per training step, which is what the
dashboard's job bar reads (tools/dashboard/jobs.py progress()).

WHERE THIS DIFFERS FROM finetune.py, and from the cat repo's port of it
(street_cats_mp tools/catgate/cv/dino_ft.py), which differ from each other in
places. finetune.py trained the promoted model, so where the two disagree this
follows finetune.py:
  * AdamW fused=True (dino_ft: fused only on cuda -- the same thing here,
    this trains on cuda only); eval batch 0 = 2 x batch (dino_ft: 32 fixed);
    read_file drops the page cache (dino_ft does not); the final fit stops at
    stop_at with no epoch choice (dino_ft runs every epoch and keeps the best
    inner-val one: that is CV, which this is not); a quick run is --limit's
    stratified subsample (dino_ft: --max-steps).
  * Predictions go through leash_vit.Forward, so a short last batch is
    padded to the eval batch (dino_ft does this; finetune.py scored its last
    batch unpadded). The final fit's only predictions are the 64 parity
    crops, two full batches of 32, so for the recipe nothing changes.
  * The parity crops are the first 64 training crops gate_store will cut
    again (readable frame, box past cut_crops' MIN_SIDE); finetune.py took
    the first 64 regardless and parity.json was made from them afterwards.
  * Not ported: the byte cache of every crop (cache/<framing>.bin, for five
    CV folds read off a USB disk -- a final fit reads each crop once), the
    FT_TEST_OOM fault injection, --cpu-amp, and the CV / --check-final modes
    (the reload check runs at the end of every fit instead).
  * Added: the input sha256 of every crop read (dino_ft's), the frames
    parity check, and the records the /train page reads.
"""
import argparse
import gc
import hashlib
import io
import itertools
import json
import math
import os
import resource
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import leash_vit as lv                    # noqa: E402  (sets HF offline)
import numpy as np                        # noqa: E402
from PIL import Image, ImageEnhance       # noqa: E402

LABELS = {'leashed': 1, 'unleashed': 0}
# ONE TRAINER, TWO CROP FAMILIES (--family). The network, the recipe's
# meaning and every check are the same; what differs is which two labels of
# crops.jsonl are read and which of them is the 1 the model's p is the
# probability of. The dog-bin gate is `dogbin`: p = P(dog). The family is
# written into config.json (leash_vit.family_of), and gate_store runs a
# model only at its own family's stage.
FAMILY_LABELS = {'leash': LABELS, 'dogbin': {'dog': 1, 'not_dog': 0}}
FAMILY_PROJECT = {'leash': 'leash-models', 'dogbin': 'dog-bin'}
SPLITS = ('train', 'val')
# finetune.py's final-fit tag in every seed, [seed, tag, epoch(, item)]
TAG = 99

# The recipe: finetune.py's RECIPE_FLAGS and its argparse defaults, with
# stop_at at the epoch the CV chose (decision_u4: "--stop-at 4"). These are
# the values a CLI run gets; the page passes the promoted model's own record
# of them (train_model.vit_recipe), which says the same today.
RECIPE = (
    ('framing', str, 'pad050'),
    ('unfreeze', int, 4),
    ('epochs', int, 12),
    ('stop_at', int, 4),
    ('batch', int, 16),
    ('lr_head', float, 1e-3),
    ('lr_backbone', float, 2e-5),
    ('layer_decay', float, 0.8),
    ('wd', float, 0.05),
    ('warmup_epochs', float, 1.0),
    ('clip', float, 1.0),
    ('head_dropout', float, 0.1),
    ('res', int, 448),
    ('seed', int, 0),
)
# finetune.py keys that are not in the form but are in its "recipe" record,
# accepted so a recipe copied out of a summary.json is accepted whole:
# eval_batch (0 = 2 x batch, the batch every prediction is made at), limit
# (0 = every crop) and cpu_amp (its test-only switch, refused when set).
EXTRA = (('eval_batch', int, 0), ('limit', int, 0), ('cpu_amp', bool, False))
# finetune.py's RUNTIME_KEYS: what does not change the model. Everything
# else in its args is the "recipe" it recorded -- the same split here, so a
# recipe from this trainer compares equal to the promoted model's.
RUNTIME_KEYS = {'fold', 'final', 'check_final', 'device', 'workers',
                'io_threads', 'threads', 'mem_frac', 'out', 'eval_batch',
                'selfcheck_n', 'skip_if_done', 'stop_at', 'dataset',
                'holdout_val', 'smoke', 'by', 'params_json', 'set',
                'allow_unchecked_parity',
                # WHAT is learned, not how: recorded beside the recipe
                # (config.family), so a leash recipe still compares equal to
                # the promoted leash model's own record of it
                'family', 'min_free_gib'}
MIN_FREE_GIB = 8          # the fit peaked at 4.1 GiB; the rest is headroom
RELOAD_TOL = 2e-3         # finetune.py check_final's bf16 tolerance
OOM_CFG = {'mem_frac': None, 'wait': 10.0, 'cap_tries': 3}
LOG = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, 'a') as fh:
            fh.write(s + '\n')


def progress(done, total, what):
    """The job bar's line. stdout only: 936 of them in log.txt are noise."""
    print('PROGRESS %d %d %s' % (done, total, what), flush=True)


# ── the recipe, as it arrives from a form or a command line ────────────────
def _coerce(key, value, kind):
    """One value, typed. A web form sends strings; a number that is not a
    whole number is not an int, and a bool is not a number."""
    if kind is bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ('true', '1', 'yes'):
            return True
        if text in ('false', '0', 'no', ''):
            return False
        raise ValueError('%s is true or false, not %r' % (key, value))
    if kind is str:
        return str(value).strip()
    if isinstance(value, bool):
        raise ValueError('%s is a number, not %r' % (key, value))
    try:
        got = float(str(value).strip())
    except ValueError:
        raise ValueError('%s is a number, not %r' % (key, value))
    if not math.isfinite(got):
        raise ValueError('%s is a number, not %r' % (key, value))
    if kind is int:
        if got != int(got):
            raise ValueError('%s is a whole number, not %r' % (key, value))
        return int(got)
    return got


def resolve(params=None, sets=()):
    """(recipe, problems): the defaults, then --params-json, then --set.
    Every key not in the recipe is refused by name, and the values are
    range-checked together (stop_at against epochs)."""
    kinds = {k: t for k, t, _ in RECIPE + EXTRA}
    out = {k: d for k, _, d in RECIPE + EXTRA}
    bad = []
    given = dict(params or {})
    for item in sets:
        key, sep, value = str(item).partition('=')
        if not sep:
            bad.append('--set wants KEY=VALUE, got %r' % (item,))
            continue
        given[key.strip()] = value
    for key in sorted(given):
        if key not in kinds:
            bad.append('%s is not a ViT recipe parameter (the recipe is %s)'
                       % (key, ', '.join(k for k, _, _ in RECIPE)))
            continue
        try:
            out[key] = _coerce(key, given[key], kinds[key])
        except ValueError as e:
            bad.append(str(e))
    if bad:
        return out, bad
    if out['framing'] not in lv.FRAMINGS:
        bad.append('framing %r is not one of %s' % (out['framing'],
                                                    sorted(lv.FRAMINGS)))
    if out['cpu_amp']:
        bad.append('cpu_amp is finetune.py\'s test switch; this trainer '
                   'trains on cuda only')
    for key in ('epochs', 'stop_at', 'batch', 'res'):
        if out[key] < 1:
            bad.append('%s is at least 1, not %r' % (key, out[key]))
    for key in ('unfreeze', 'seed', 'eval_batch', 'limit'):
        if out[key] < 0:
            bad.append('%s is not negative, not %r' % (key, out[key]))
    for key in ('lr_head', 'lr_backbone', 'clip'):
        if out[key] <= 0:
            bad.append('%s is above 0, not %r' % (key, out[key]))
    for key in ('wd', 'warmup_epochs'):
        if out[key] < 0:
            bad.append('%s is not negative, not %r' % (key, out[key]))
    if not 0 < out['layer_decay'] <= 1:
        bad.append('layer_decay is above 0 and at most 1, not %r'
                   % (out['layer_decay'],))
    if not 0 <= out['head_dropout'] < 1:
        bad.append('head_dropout is from 0 to below 1, not %r'
                   % (out['head_dropout'],))
    if out['res'] % 16:
        bad.append('res is a multiple of the 16 px patch, not %r'
                   % (out['res'],))
    if not bad and out['stop_at'] > out['epochs']:
        bad.append('stop_at (%d) is past the end of the %d-epoch schedule'
                   % (out['stop_at'], out['epochs']))
    return out, bad


def recipe_of(args):
    """finetune.py recipe_of(): every arg that changes the model."""
    return {k: v for k, v in sorted(args.items()) if k not in RUNTIME_KEYS}


# ── the dataset ─────────────────────────────────────────────────────────────
def resolve_dataset(want):
    """A dataset directory: the path given, or an id under the training
    root (build_dataset's layout)."""
    if os.path.isdir(want):
        return os.path.abspath(want)
    if os.sep not in want:
        import build_dataset as bd
        path = os.path.join(bd.training_root(), want)
        if os.path.isdir(path):
            return path
    raise SystemExit('no such dataset: %s' % (want,))


def framing_skipped(dataset, framing):
    """{uid: reason} of the crops the framing step itself did not cut, off
    <dataset>/<framing>/manifest.json -- a list of uids, of {uid, reason}
    rows, or a {uid: reason} map. A crop missing for a reason the build
    wrote down is skipped; one missing for no recorded reason is not."""
    try:
        with open(os.path.join(dataset, framing, 'manifest.json')) as fh:
            got = json.load(fh).get('skipped')
    except (OSError, ValueError, AttributeError):
        return {}
    if isinstance(got, dict):
        if all(isinstance(v, (list, dict)) for v in got.values()):
            got = got.get('items') or got.get('rows') or []
        else:
            return {str(k): str(v) for k, v in got.items()}
    out = {}
    for row in got if isinstance(got, list) else ():
        if isinstance(row, str):
            out[row] = 'skipped by the build'
        elif isinstance(row, dict) and row.get('uid'):
            out[str(row['uid'])] = str(row.get('reason') or
                                       'skipped by the build')
    return out


def framing_refusal(dataset, framing):
    """'' or why <dataset>/<framing>/ is not the cut of THIS crops.jsonl.

    Any directory of that name used to be taken: one copied in from another
    dataset, cut by another tool, or left behind when crops.jsonl was
    rewritten or relabelled after the cut would have trained on whatever
    files were there. build_dataset's manifest records what the cut was --
    the framing, its frac, the JPEG quality and the digest of the
    crops.jsonl it was cut from -- and all four have to be this trainer's
    and this dataset's."""
    path = os.path.join(dataset, framing, 'manifest.json')
    try:
        with open(path) as fh:
            man = json.load(fh)
    except (OSError, ValueError) as e:
        return ('%s cannot be read (%s): which crops.jsonl these %s crops '
                'were cut from, and how, is not on record'
                % (path, getattr(e, 'strerror', None) or e, framing))
    if not isinstance(man, dict):
        return '%s is not a framing manifest' % (path,)
    want = {'framing': framing, 'frac': lv.FRAMINGS.get(framing),
            'jpeg_q': lv.JPEG_Q,
            'crops_jsonl_sha256': file_sha(os.path.join(dataset,
                                                        'crops.jsonl'))}
    off = ['%s %r (want %r)' % (k, man.get(k), v)
           for k, v in sorted(want.items()) if man.get(k) != v]
    if off:
        return ('%s is not the %s cut of this dataset\'s crops.jsonl: %s'
                % (path, framing, '; '.join(off)))
    return ''


def dataset_reserves(dataset):
    """(image_ids, sequences) the dataset held out, from its reserves.json --
    or a refusal when that is not readable and its rebuild_manifest.json
    does not record --no-reserve (the rebuilder's own --verify-only rule).
    The cut already refuses rows like that (build_dataset.framing_reserves);
    this is the trainer not taking its word for it."""
    no_reserve = False
    try:
        with open(os.path.join(dataset, 'rebuild_manifest.json')) as fh:
            no_reserve = json.load(fh).get('no_reserve') is True
    except (OSError, ValueError, AttributeError):
        no_reserve = False
    try:
        with open(os.path.join(dataset, 'reserves.json')) as fh:
            listed = json.load(fh)
    except (OSError, ValueError) as e:
        if no_reserve:
            return set(), set()
        raise SystemExit('%s has no readable reserves.json (%s), and its '
                         'rebuild_manifest.json does not record --no-reserve:'
                         ' which acceptance / test crops it held out is not '
                         'on record -- rebuild the dataset'
                         % (dataset, getattr(e, 'strerror', None) or e))
    ids, seqs = set(), set()
    for res in listed if isinstance(listed, list) else ():
        if isinstance(res, dict):
            ids |= {str(x) for x in res.get('image_ids') or ()}
            seqs |= {str(x) for x in res.get('sequences') or ()}
    return ids, seqs


def dataset_family(dataset):
    """The crop family a dataset's bundle says it is, or None when it has
    no readable bundle manifest (a hand-made fixture)."""
    try:
        with open(os.path.join(dataset, 'bundle', 'manifest.json')) as fh:
            return json.load(fh).get('family')
    except (OSError, ValueError, AttributeError):
        return None


def load_items(dataset, framing, family='leash'):
    """-> (items, skipped {reason: n}). Items in (split, label, uid) order,
    each {uid, label, y, split, group, frame_path, box, path}. `family`
    names the two labels read (FAMILY_LABELS); a dataset whose bundle says
    it is another family's is refused -- a dog-bin set read as leash has no
    row with a leash label, and would only say "nothing to train on"."""
    labels = FAMILY_LABELS[family]
    built_as = dataset_family(dataset)
    if built_as and built_as != family:
        raise SystemExit('%s is a %s dataset, and this is a --family %s fit'
                         % (dataset, built_as, family))
    fdir = os.path.join(dataset, framing)
    if not os.path.isdir(fdir):
        raise SystemExit('%s: rebuild the dataset: it has no %s crops (or '
                         'add them: build_dataset.py --family %s '
                         '--add-framing %s --dataset %s)'
                         % (dataset, framing, family, framing,
                            os.path.basename(dataset)))
    no = framing_refusal(dataset, framing)
    if no:
        raise SystemExit('%s -- cut them again: build_dataset.py --family '
                         '%s --add-framing %s --dataset %s --force'
                         % (no, family, framing, os.path.basename(dataset)))
    reserved_ids, reserved_seqs = dataset_reserves(dataset)
    items, skipped, seen, leaked = [], {}, set(), []

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    with open(os.path.join(dataset, 'crops.jsonl')) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            split, label, uid = r.get('split'), r.get('label'), r.get('uid')
            if split not in SPLITS:
                skip('split %s' % (split,))
                continue
            if label not in labels:
                skip('label %s' % (label,))
                continue
            if not uid or os.sep in str(uid):
                skip('no uid')
                continue
            if (split, label, uid) in seen:
                raise SystemExit('%s: %s/%s/%s is in crops.jsonl twice'
                                 % (dataset, split, label, uid))
            seen.add((split, label, uid))
            if str(r.get('image_id')) in reserved_ids or (
                    r.get('sequence') and
                    str(r['sequence']) in reserved_seqs):
                leaked.append(uid)
                continue
            items.append({
                'uid': uid, 'label': label, 'y': labels[label],
                'split': split, 'group': r.get('group') or r.get('sequence'),
                'frame_path': (r.get('frame') or {}).get('path'),
                'box': [float(v) for v in r.get('box') or ()] or None,
                'path': os.path.join(fdir, split, label, uid)})
    if leaked:
        raise SystemExit('%s: %d train/val row(s) of crops.jsonl name an '
                         'image_id or sequence its reserves.json holds out '
                         '(e.g. %s) -- the dataset leaks its acceptance / '
                         'test set; nothing was trained. Rebuild it.'
                         % (dataset, len(leaked), leaked[:3]))
    items.sort(key=lambda it: (it['split'], it['label'], it['uid']))
    listed = framing_skipped(dataset, framing)
    keep, missing = [], []
    for it in items:
        if os.path.isfile(it['path']):
            keep.append(it)
        elif it['uid'] in listed:
            skip('no %s crop: %s' % (framing, listed[it['uid']]))
        else:
            missing.append(it['path'])
    if missing:
        raise SystemExit('%d crop(s) of crops.jsonl have no %s file and the '
                         'build did not say why (e.g. %s): rebuild the '
                         'dataset\'s %s crops'
                         % (len(missing), framing, missing[0], framing))
    return keep, skipped


def subsample(ix, y, k, rng):
    """finetune.py's smoke subsample: k items, both classes in proportion."""
    if len(ix) == 0:
        return ix
    pos, neg = ix[y[ix] == 1], ix[y[ix] == 0]
    kp = max(1, min(len(pos), int(round(k * len(pos) / len(ix)))))
    return np.sort(np.concatenate([
        rng.choice(pos, kp, replace=False),
        rng.choice(neg, min(len(neg), k - kp), replace=False)]))


def splits(items, holdout_val, limit):
    """(y, tr, iv): the indices trained on and the ones scored per epoch."""
    y = np.array([it['y'] for it in items])
    if holdout_val:
        is_tr = np.array([it['split'] == 'train' for it in items])
        tr, iv = np.flatnonzero(is_tr), np.flatnonzero(~is_tr)
    else:
        tr, iv = np.arange(len(items)), np.zeros(0, int)
    if limit:
        rng = np.random.default_rng(12345)
        tr = subsample(tr, y, limit, rng)
        iv = subsample(iv, y, max(8, limit // 4), rng)
    return y, tr, iv


# ── images (finetune.py, verbatim but for the constants' home) ──────────────
MEAN = np.array(lv.MEAN, np.float32)
STD = np.array(lv.STD, np.float32)


def read_file(path):
    with open(path, 'rb') as fh:
        b = fh.read()
        try:
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
    return b


def decode_cached(b, res):
    """bytes -> RGB uint8 array, long side <= round(CACHE_SCALE*res)
    (BICUBIC). Not leash_vit.prep_crop: training augments THIS array, before
    any letterbox."""
    im = Image.open(io.BytesIO(b))
    im.load()
    im = im.convert('RGB')
    cap = int(round(lv.CACHE_SCALE * res))
    w, h = im.size
    if max(w, h) > cap:
        s = cap / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))),
                       Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8).copy()


def letterbox(im, res):
    """embed.py preprocessing: aspect kept, long side = res, ImageNet-mean
    fill, normalise. The training batches only; every prediction goes
    through leash_vit.prep_crop + Forward, which is this bit for bit."""
    w, h = im.size
    s = res / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new('RGB', (res, res), lv.FILL)
    canvas.paste(im, ((res - nw) // 2, (res - nh) // 2))
    a = (np.asarray(canvas, np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def augment(arr, rng):
    im = Image.fromarray(arr)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    W, H = im.size
    s = rng.uniform(0.8, 1.0)
    r = math.exp(rng.uniform(math.log(0.9), math.log(1.1)))
    cw = min(W, max(1, round(W * math.sqrt(s * r))))
    ch = min(H, max(1, round(H * math.sqrt(s / r))))
    x0 = int(rng.integers(0, W - cw + 1))
    y0 = int(rng.integers(0, H - ch + 1))
    im = im.crop((x0, y0, x0 + cw, y0 + ch))
    ops = (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
    for k in rng.permutation(3):
        im = ops[k](im).enhance(rng.uniform(0.8, 1.2))
    return im


def train_rng(seed, ep, i=None):
    """finetune.py's seeds: the epoch's shuffle, and one item's augmentation
    in that epoch."""
    key = [seed, TAG, ep] if i is None else [seed, TAG, ep, int(i)]
    return np.random.default_rng(key)


def batch_iter(batches, fn, workers):
    """Yield fn(b) for every batch, keeping up to `workers` in flight."""
    with ThreadPoolExecutor(max(1, workers)) as ex:
        it = iter(batches)
        q = deque(ex.submit(fn, b)
                  for b in itertools.islice(it, max(1, workers)))
        while q:
            f = q.popleft()
            nb = next(it, None)
            if nb is not None:
                q.append(ex.submit(fn, nb))
            yield f.result()


# ── the schedule and the optimiser (finetune.py) ────────────────────────────
def schedule(n_train, a):
    """(steps per epoch, total steps of the SCHEDULE, warmup steps, lr_mult).
    The cosine runs over `epochs`; training stops at `stop_at`."""
    spe = math.ceil(n_train / a['batch'])
    total = a['epochs'] * spe
    warm = max(1, int(round(a['warmup_epochs'] * spe)))

    def lr_mult(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(
            1.0, (step - warm) / max(1, total - warm))))
    return spe, total, warm, lr_mult


def blocks_of(backbone, n):
    L = len(backbone.model.layer)
    return list(range(L - n, L)) if n > 0 else []


def param_groups(net, blocks, a):
    L = len(net.backbone.model.layer)
    groups = []

    def add(named, lr, tag):
        dec = [p for _n, p in named if p.requires_grad and p.ndim >= 2]
        nod = [p for _n, p in named if p.requires_grad and p.ndim < 2]
        if dec:
            groups.append({'params': dec, 'lr': lr, 'base_lr': lr,
                           'weight_decay': a['wd'], 'tag': tag})
        if nod:
            groups.append({'params': nod, 'lr': lr, 'base_lr': lr,
                           'weight_decay': 0.0, 'tag': tag + '/nd'})

    add(list(net.head.named_parameters()), a['lr_head'], 'head')
    if blocks:
        add(list(net.backbone.norm.named_parameters()), a['lr_backbone'],
            'norm')
    for i in blocks:
        add(list(net.backbone.model.layer[i].named_parameters()),
            a['lr_backbone'] * a['layer_decay'] ** (L - 1 - i),
            'block%d' % i)
    return groups


def class_weights(ytr):
    """(w_leashed, w_unleashed, n_leashed, n_unleashed): finetune.py's
    per-class weights n / (2 n_c) over the crops trained on. Its own
    expressions on the float32 labels, so the weights are the same numbers
    to the last bit."""
    npos, nneg = ytr.sum(), len(ytr) - ytr.sum()
    wpos, wneg = len(ytr) / (2 * npos), len(ytr) / (2 * nneg)
    return wpos, wneg, npos, nneg


def loss_backward(torch, net, trainable, x, yt, wpos, wneg, clip):
    """One training step's forward and backward, finetune.py's fwd_bwd body:
    bf16 autocast forward, BCE on the fp32 logits weighted per sample by its
    class weight, mean, backward, then the gradient-norm clip over every
    trainable tensor. -> (loss, the norm before clipping). A function of its
    own so the CPU checks hold the loss and the clip the GPU fit uses."""
    w = yt * float(wpos) + (1 - yt) * float(wneg)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
        logit = net(x)
    loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(
        logit.float(), yt, reduction='none')).mean()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(trainable, clip)
    return float(loss.item()), float(gn)


def unchecked_parity_refusal(why, allow=False):
    """'' or why a fit whose parity frames could not be re-cut at the end
    does not count as done. The model is saved either way; what is missing
    is the proof gate_store will reproduce it, and a run listed as finished
    on the page while that proof is missing is only found out when
    gate_store refuses the model later. --allow-unchecked-parity accepts
    it, on the record (summary.json frames_parity.ok null)."""
    if allow:
        return ''
    return ('PARITY UNCHECKED: the model is saved, but its parity crops '
            'could not be re-cut from their frames (%s), so nothing shows '
            'gate_store will reproduce it -- mount the drives and train '
            'again, or pass --allow-unchecked-parity' % (why,))


def init_head(torch, net):
    """finetune.py's head init, right after the head is built (same torch
    RNG draws in the same order: Linear's own init, then this)."""
    torch.nn.init.normal_(net.head[2].weight, std=0.01)
    torch.nn.init.zeros_(net.head[2].bias)


def autograd_check(torch, net, x, blocks):
    """One forward with hooks: frozen blocks must output tensors with no
    grad_fn, every trainable block must build one."""
    rec, hooks = {}, []
    layers = net.backbone.model.layer

    def mk(name):
        def h(m, i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            rec[name] = bool(t.requires_grad) or (t.grad_fn is not None)
        return h

    hooks.append(net.backbone.embeddings.register_forward_hook(
        mk('embeddings')))
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(mk(i)))
    net.train()
    out = net(x)
    for h in hooks:
        h.remove()
    frozen = [i for i in range(len(layers)) if i not in blocks]
    fg = [i for i in frozen if rec[i]]
    tg = [i for i in blocks if rec[i]]
    log('  autograd check: embeddings builds graph=%s; frozen blocks '
        'building a graph: %d/%d %s; trainable blocks building a graph: '
        '%d/%d; logit requires_grad=%s'
        % (rec['embeddings'], len(fg), len(frozen), fg, len(tg), len(blocks),
           out.requires_grad))
    assert not rec['embeddings'] and not fg and len(tg) == len(blocks) \
        and out.requires_grad
    del out


def _cap_bound(torch):
    """True if the GPU has more free memory than our --mem-frac cap still
    allows: the OOM is our own cap, and waiting will not help."""
    try:
        if OOM_CFG['mem_frac'] is None or not torch.cuda.is_initialized():
            return None
        free, total = torch.cuda.mem_get_info()
        room = OOM_CFG['mem_frac'] * total - torch.cuda.memory_reserved()
        return free > room + 2 ** 30
    except Exception:                     # noqa: BLE001 - diagnostics only
        return None


def with_oom_retry(torch, fn, what, on_oom=None, tries=60):
    """Run fn(); on an OOM (the card is shared with the dashboard's other
    jobs) wait and run it AGAIN. fn must be idempotent -- forward, backward
    and clip are; optimizer.step() is never wrapped."""
    cap_hits = 0
    for attempt in range(tries):
        try:
            return fn()
        except torch.OutOfMemoryError as e:
            msg = str(e).splitlines()[0][:160] if str(e) else ''
        if on_oom:
            on_oom()
        gc.collect()
        torch.cuda.empty_cache()
        log('  OOM in %s (shared GPU), retry %d/%d in %gs: %s'
            % (what, attempt + 1, tries, OOM_CFG['wait'], msg))
        cap_hits = cap_hits + 1 if _cap_bound(torch) else 0
        if cap_hits >= OOM_CFG['cap_tries']:
            raise SystemExit('OOM in %s %dx while the GPU had room: our own '
                             '--mem-frac %s cap is too small -> raise it (do '
                             'not lower the batch: that is the recipe)'
                             % (what, cap_hits, OOM_CFG['mem_frac']))
        time.sleep(OOM_CFG['wait'])
    raise SystemExit('GPU never freed up (%s)' % (what,))


def gpu_refusal(free, total, need=MIN_FREE_GIB):
    """'' or why a run must not start on a card this full. `need` GiB
    free (--min-free-gib, default MIN_FREE_GIB): lowered on purpose when
    the card is shared with a job that cannot be stopped."""
    if free >= need * 2 ** 30:
        return ''
    return ('the GPU has %.1f GiB free of %.1f; a ViT fit needs %g GiB '
            'free -- something else is using the card (a gate_store run, '
            'another training job): stop it or wait, then start again'
            % (free / 2 ** 30, total / 2 ** 30, need))


# ── predictions, the way production makes them ──────────────────────────────
def predict(fwd, net, arrs, res, workers=3):
    """P(leashed) of cached crops through leash_vit.Forward: prep_crop
    (without the JPEG round trip: these arrays ARE decoded JPEG files) at
    the fixed eval batch, a short last batch padded -- gate_store's path,
    and finetune.py's predict_arrays bit for bit on full batches (its last
    batch went in unpadded; production pads, so this does)."""
    net.eval()
    if not len(arrs):
        return np.zeros(0, np.float32)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        u8 = list(ex.map(lambda a: lv.prep_crop(Image.fromarray(a), res,
                                                roundtrip=False), arrs))
    out = []
    for i in range(0, len(u8), fwd.batch):
        out.append(fwd(u8[i:i + fwd.batch]).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def ba(y, p, t=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pos = y == 1
    if pos.sum() == 0 or (~pos).sum() == 0:
        return float('nan')
    return float(0.5 * ((p[pos] >= t).mean() + (p[~pos] < t).mean()))


def auc(y, p):
    """Mann-Whitney AUC with ties at half (no sklearn in this env)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float('nan')
    allp = np.concatenate([pos, neg])
    order = np.argsort(allp, kind='mergesort')
    _, first, counts = np.unique(allp[order], return_index=True,
                                 return_counts=True)
    r = np.empty(len(allp))
    r[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def reload_gap(p_mem, p_re, tol=RELOAD_TOL):
    """'' or why the reloaded model is not the one that was trained."""
    p_mem, p_re = np.asarray(p_mem), np.asarray(p_re)
    if p_mem.shape != p_re.shape:
        return 'reload gave %d p for %d crops' % (len(p_re), len(p_mem))
    d = np.abs(p_re - p_mem)
    flips = int(((p_re >= 0.5) != (p_mem >= 0.5)).sum())
    if d.max() > tol or flips:
        return ('RELOAD MISMATCH: %d crops, max |p_reload - p_inmem| %.2e '
                '(tol %g), %d verdict flip(s)' % (len(d), d.max(), tol, flips))
    return ''


# ── the parity crops ────────────────────────────────────────────────────────
def frame_size(path):
    """(w, h) off the frame's header, or None when it cannot be read."""
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:                     # noqa: BLE001 - None is the answer
        return None


def parity_pick(items, tr, n, framing):
    """The first n training crops (in training order, as finetune.py's
    selfcheck took them) that gate_store will cut again: the frame is
    readable, the box passes cut_crops' MIN_SIDE rule (cut_vit judges
    exactly those boxes) and the framing has pixels. -> [(index, w, h)]"""
    import gate_store as gs
    out = []
    for i in tr:
        if len(out) >= n:
            break
        it = items[i]
        if not it['frame_path'] or not it['box'] or len(it['box']) != 4:
            continue
        wh = frame_size(it['frame_path'])
        if not wh:
            continue
        if not gs.cut_crops_rects(wh[0], wh[1], [(0,) + tuple(it['box'])]):
            continue
        a, b, c, d = lv.rect_pad(it['box'], wh[0], wh[1],
                                 lv.FRAMINGS[framing])
        if c <= a or d <= b:
            continue
        out.append((int(i), wh[0], wh[1]))
    return out


def drive_of(path):
    """The drive label a frame lives on, off the gate plan's roots (what the
    promoted parity.json records beside each frame); None if unknown."""
    try:
        import gate_store as gs
        roots = gs._roots()
    except (SystemExit, Exception):       # noqa: BLE001 - a label only
        return None
    for d, r in roots.items():
        for rr in {r, os.path.realpath(r)}:
            if str(path).startswith(rr.rstrip('/') + '/'):
                return d
    return None


def parity_doc(items, picked, p, framing, eval_batch, amp):
    """parity.json, in the promoted model's shape (leash_vit.parity_check
    reads frame_path, box and p of every item)."""
    rows = []
    for (i, w, h), pi in zip(picked, p):
        it = items[i]
        rows.append({'frame_path': it['frame_path'], 'box': it['box'],
                     'p': float(pi), 'drive': drive_of(it['frame_path']),
                     'crop_file': it['path'],
                     'crop_rect': list(lv.rect_pad(it['box'], w, h,
                                                   lv.FRAMINGS[framing])),
                     'label': it['label'], 'uid': it['uid']})
    return {'what': ('training crops of this model, by frame and box, with '
                     'the p the model gave them in memory at fit time '
                     '(selfcheck.npz: eval batch %d, bf16, cuda, TF32 on, '
                     'through leash_vit.Forward). gate_store run --vit-model '
                     're-cuts them from the frames and must reproduce p '
                     '(leash_vit.parity_check).' % (eval_batch,)),
            'eval_batch': int(eval_batch), 'amp': bool(amp), 'items': rows}


# ── the records the page reads ─────────────────────────────────────────────
def _yaml_scalar(v):
    if v is None:
        return 'null'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        r = repr(v)
        # YAML 1.1 reads 2e-05 as a string: it wants the mantissa's dot
        if 'e' in r and '.' not in r.split('e')[0]:
            m, _, e = r.partition('e')
            r = m + '.0e' + e
        return r
    return json.dumps(str(v))


def write_args_yaml(path, flat):
    """args.yaml: flat `key: value`, as ultralytics writes it and as
    train_model / train_page read it (by hand, no yaml)."""
    with open(path + '.tmp', 'w') as fh:
        for k in flat:
            fh.write('%s: %s\n' % (k, _yaml_scalar(flat[k])))
    os.replace(path + '.tmp', path)


def write_results(path, hist, holdout):
    cols = ['epoch', 'train_loss', 'lr'] + (['val_ba', 'val_auc']
                                            if holdout else [])
    with open(path + '.tmp', 'w') as fh:
        fh.write(','.join(cols) + '\n')
        for h in hist:
            fh.write(','.join('%d' % h[c] if c == 'epoch' else '%.6g' % h[c]
                              for c in cols) + '\n')
    os.replace(path + '.tmp', path)


def metrics_of(hist, holdout):
    if not hist:
        return None
    last = hist[-1]
    keys = ['train_loss'] + (['val_ba', 'val_auc'] if holdout else [])
    return {k: float(last[k]) for k in keys if math.isfinite(last[k])}


def file_sha(path):
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def dataset_record(dataset, framing):
    """What the run was trained ON, by digest: the dataset bundle's
    manifest, its crops.jsonl and the framing step's manifest."""
    man = os.path.join(dataset, 'bundle', 'manifest.json')
    doc = {}
    try:
        with open(man) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        pass
    return {'id': os.path.basename(os.path.normpath(dataset)),
            'path': dataset, 'framing': framing,
            'manifest_sha256': file_sha(man),
            'crops_sha256': file_sha(os.path.join(dataset, 'crops.jsonl')),
            'framing_manifest_sha256': file_sha(
                os.path.join(dataset, framing, 'manifest.json')),
            'counts': doc.get('counts'),
            'built_at_iso': doc.get('built_at_iso')}


def keep_dataset_record(bundle, dataset, framing):
    """train_model._keep_dataset_record, plus the framing step's manifest:
    a dataset is deleted one day, a run is a result."""
    kept = {}
    want = (('bundle/manifest.json', 'dataset_manifest.json'),
            ('bundle/files.json', 'dataset_files.json'),
            ('bundle/inputs.json', 'dataset_inputs.json'),
            (framing + '/manifest.json', 'dataset_%s_manifest.json'
             % framing))
    for rel, as_name in want:
        src = os.path.join(dataset, rel)
        if not os.path.isfile(src):
            continue
        try:
            dst = os.path.join(bundle, as_name)
            with open(src, 'rb') as a, open(dst, 'wb') as b:
                b.write(a.read())
            kept[as_name] = file_sha(dst)
        except OSError:
            pass
    return kept


def write_bundle(out, doc):
    """bundle/manifest.json, written even when the run threw: the run that
    fell over is the one somebody needs the record of."""
    try:
        bundle = os.path.join(out, 'bundle')
        os.makedirs(bundle, exist_ok=True)
        tmp = os.path.join(bundle, 'manifest.json.tmp')
        with open(tmp, 'w') as fh:
            json.dump(doc, fh, indent=1, sort_keys=True, default=str)
        os.replace(tmp, os.path.join(bundle, 'manifest.json'))
        for who in ('args.yaml', 'results.csv'):
            src = os.path.join(out, who)
            if os.path.isfile(src):
                with open(src, 'rb') as a, \
                        open(os.path.join(bundle, who), 'wb') as b:
                    b.write(a.read())
    except OSError:
        pass


def out_refusal(out):
    """'' or why --out cannot be written: a run never lands on another."""
    if os.path.isdir(out):
        try:
            if os.listdir(out):
                return '%s already exists and is not empty' % (out,)
        except OSError as e:
            return '%s: %s' % (out, e)
        return ''
    if os.path.exists(out):
        return '%s exists and is not a directory' % (out,)
    return ''


# ── main ────────────────────────────────────────────────────────────────────
def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True,
                    help='a built crop dataset of --family with <framing>/ '
                         'crops: its directory, or its id under the '
                         'training root')
    ap.add_argument('--family', default='leash', choices=sorted(FAMILY_LABELS),
                    help='which crop model: leash (leashed against '
                         'unleashed, the default) or dogbin (the gate: dog '
                         'against not_dog)')
    ap.add_argument('--min-free-gib', type=float, default=MIN_FREE_GIB,
                    help='refuse to start with less GPU memory free than '
                         'this (default %d)' % MIN_FREE_GIB)
    ap.add_argument('--out', required=True,
                    help='the run directory; must not exist, or be empty')
    ap.add_argument('--params-json', default='',
                    help='recipe values as a JSON object (what the page '
                         'sends); unknown keys are refused')
    ap.add_argument('--set', action='append', default=[],
                    metavar='KEY=VALUE', help='one recipe value; repeatable, '
                                              'wins over --params-json')
    ap.add_argument('--by', default='')
    ap.add_argument('--holdout-val', action='store_true',
                    help='train on the train split only and score the val '
                         'split after every epoch (BA, AUC). Without it the '
                         'fit trains on train + val, the recipe')
    ap.add_argument('--smoke', type=int, default=0, metavar='N',
                    help='test only: N crops, one epoch. The model is '
                         'marked smoke and production refuses it')
    ap.add_argument('--limit', type=int, default=0, metavar='N',
                    help='quick run: N training crops (finetune.py --limit; '
                         'also marks the model smoke)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-frac', type=float, default=0.6)
    ap.add_argument('--workers', type=int, default=3,
                    help='batch-building threads')
    ap.add_argument('--io-threads', type=int, default=3,
                    help='crop-reading threads')
    ap.add_argument('--threads', type=int, default=4, help='torch CPU threads')
    ap.add_argument('--selfcheck-n', type=int, default=64,
                    help='parity crops written to parity.json')
    ap.add_argument('--allow-unchecked-parity', action='store_true',
                    help='count the run as done when its parity frames '
                         'cannot be re-cut at the end (a drive unmounted '
                         'mid-fit); recorded as frames_parity.ok null')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    given = {}
    if a.params_json:
        try:
            given = json.loads(a.params_json)
        except ValueError as e:
            raise SystemExit('--params-json is not JSON: %s' % (e,))
        if not isinstance(given, dict):
            raise SystemExit('--params-json must be an object')
    recipe, bad = resolve(given, a.set)
    if a.smoke < 0 or a.limit < 0:
        bad.append('--smoke and --limit are not negative')
    if a.smoke and a.limit:
        bad.append('--smoke N already limits the crops; not both')
    if bad:
        for line in bad:
            print('refused: ' + line, file=sys.stderr)
        raise SystemExit('nothing was started')
    if a.smoke:
        recipe['limit'] = a.smoke
        recipe['stop_at'] = 1
    elif a.limit:
        recipe['limit'] = a.limit
    out = os.path.abspath(a.out)
    no = out_refusal(out)
    if no:
        raise SystemExit(no)
    dataset = resolve_dataset(a.dataset)
    items, skipped = load_items(dataset, recipe['framing'], a.family)
    y, tr, iv = splits(items, a.holdout_val, recipe['limit'])
    if not len(tr) or y[tr].min() == y[tr].max():
        raise SystemExit('%s: training needs both %s crops (%d to train on)'
                         % (dataset, ' and '.join(FAMILY_LABELS[a.family]),
                            len(tr)))
    if a.holdout_val and not len(iv):
        raise SystemExit('%s: --holdout-val, and the dataset has no val '
                         'crops' % (dataset,))

    # vit_python is a config value: one that names an env without torch or
    # transformers ends here, said in a sentence rather than a traceback
    try:
        import torch
        import transformers               # noqa: F401 - checked, used later
    except ImportError as e:
        raise SystemExit('vit_python %s has no %s: the ViT crop trainer '
                         'needs an interpreter with torch + transformers '
                         '(vit_python in tools/dashboard/dashboard.config.json)'
                         % (sys.executable, e.name or e))
    if not str(a.device).startswith('cuda'):
        raise SystemExit('a ViT crop model trains and is validated on '
                         'cuda (bf16); --device %s is not cuda' % (a.device,))
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA GPU is available to this process')
    dev = torch.device(a.device)
    if dev.index is None:
        # set_per_process_memory_fraction wants the card's number
        dev = torch.device('cuda', torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(dev)
    no = gpu_refusal(free, total, a.min_free_gib)
    if no:
        raise SystemExit(no)

    os.makedirs(out, exist_ok=True)
    global LOG
    LOG = os.path.join(out, 'log.txt')
    args = dict(recipe, dataset=dataset, out=out, final=True,
                holdout_val=bool(a.holdout_val), smoke=bool(recipe['limit']),
                device=a.device, mem_frac=a.mem_frac, workers=a.workers,
                io_threads=a.io_threads, threads=a.threads,
                selfcheck_n=a.selfcheck_n, by=a.by,
                allow_unchecked_parity=bool(a.allow_unchecked_parity),
                family=a.family)
    write_args_yaml(os.path.join(out, 'args.yaml'), dict(
        [(k, args[k]) for k, _, _ in RECIPE + EXTRA] +
        [('trainer', 'vit'), ('backbone', lv.MODEL_ID),
         ('holdout', 'val' if a.holdout_val else 'none'),
         ('data', dataset), ('save_dir', out)]))
    started = int(time.time())
    run = {'hist': [], 'error': None}
    try:
        return fit(torch, dev, args, items, skipped, y, tr, iv, run)
    except BaseException as e:            # noqa: BLE001 - recorded, re-raised
        run['error'] = '%s: %s' % (type(e).__name__, e)
        raise
    finally:
        import build_dataset as bd
        bundle = os.path.join(out, 'bundle')
        os.makedirs(bundle, exist_ok=True)
        write_bundle(out, {
            'bundle_version': 1, 'family': a.family, 'trainer': 'vit',
            'task': 'vit', 'project': FAMILY_PROJECT[a.family],
            'name': os.path.basename(out), 'run_dir': out,
            'started_at': started,
            'started_at_iso': time.strftime('%Y-%m-%dT%H:%M:%S',
                                            time.localtime(started)),
            'ended_at': int(time.time()),
            'seconds': int(time.time()) - started,
            'by': str(a.by or ''), 'error': run['error'],
            'metrics': metrics_of(run['hist'], a.holdout_val),
            'weights': lv.MODEL_ID,
            'weights_record': {'name': lv.MODEL_ID, 'path': None,
                               'sha256': None,
                               'frozen_sha256': run.get('frozen_sha256')},
            'dataset_record': keep_dataset_record(bundle, dataset,
                                                  recipe['framing']),
            'dataset': dataset_record(dataset, recipe['framing']),
            'params': {k: recipe[k] for k, _, _ in RECIPE},
            'params_from': ('--params-json / --set' if (given or a.set)
                            else 'the trainer defaults (finetune.py)'),
            'holdout': 'val' if a.holdout_val else 'none',
            'smoke': bool(recipe['limit']),
            'command': {'argv': list(sys.argv), 'cwd': os.getcwd(),
                        'python': sys.executable},
            'versions': {'torch': torch.__version__,
                         'transformers': _transformers_version(),
                         'python': sys.version.split()[0]},
            'git': bd.git_head(),
        })


def _transformers_version():
    try:
        return __import__('transformers').__version__
    except Exception:                     # noqa: BLE001 - provenance
        return None


def fit(torch, dev, a, items, skipped, y, tr, iv, run):
    T0 = time.time()
    out, res, framing = a['out'], a['res'], a['framing']
    smoke = a['smoke']
    holdout = a['holdout_val']
    csha = file_sha(os.path.abspath(__file__))
    recipe = recipe_of(a)
    family = a.get('family') or 'leash'
    pos, neg = sorted(FAMILY_LABELS[family],
                      key=lambda k: -FAMILY_LABELS[family][k])
    log('== train_leash_vit %s' % ' '.join(sys.argv[1:]))
    log('  out %s' % out)
    log('  code sha %s  recipe %s' % (csha[:12], json.dumps(recipe)))
    torch.set_num_threads(a['threads'])
    torch.cuda.set_per_process_memory_fraction(a['mem_frac'], dev)
    OOM_CFG['mem_frac'] = a['mem_frac']
    torch.backends.cuda.matmul.allow_tf32 = True
    log('  torch %s  transformers %s  device %s  precision bf16 autocast, '
        'fp32 master  threads %d' % (torch.__version__,
                                     _transformers_version(), dev,
                                     torch.get_num_threads()))
    log('  dataset %s: %d items (train+val), %s %d, sequences %d%s'
        % (a['dataset'], len(items), pos, int(y.sum()),
           len({it['group'] for it in items}),
           ('; skipped ' + ', '.join('%s %d' % kv for kv in
                                     sorted(skipped.items())))
           if skipped else ''))
    if smoke:
        log('  SMOKE (%d crops): subsampled, numbers below are meaningless'
            % a['limit'])
    for nm, ix in (('train', tr), ('val', iv)):
        if len(ix):
            log('  %-5s n=%4d %s=%4d sequences=%d'
                % (nm, len(ix), pos, int(y[ix].sum()),
                   len({items[i]['group'] for i in ix})))
    picked = parity_pick(items, tr, min(a['selfcheck_n'], len(tr)), framing)
    if not picked:
        raise SystemExit('no training crop\'s frame can be read to make the '
                         'parity check from -- are the drives mounted?')
    if len(picked) < min(a['selfcheck_n'], len(tr)):
        log('  WARNING: %d parity crops, not %d (frames unreadable or boxes '
            'gate_store skips)' % (len(picked), a['selfcheck_n']))

    # ---- crops, once, into RAM
    t = time.time()
    need = np.unique(np.concatenate([tr, iv, [i for i, _, _ in picked]])
                     .astype(int))
    with ThreadPoolExecutor(a['io_threads']) as ex:
        raw = list(ex.map(read_file, [items[i]['path'] for i in need]))
    in_sha = hashlib.sha256()
    for i, b in zip(need, raw):
        in_sha.update(items[i]['uid'].encode())
        in_sha.update(hashlib.sha256(b).digest())
    with ThreadPoolExecutor(a['io_threads']) as ex:
        dec = list(ex.map(lambda b: decode_cached(b, res), raw))
    del raw
    imgs = dict(zip(need.tolist(), dec))
    log('  loaded %d %s crops in %.0fs, %.0f MiB uint8 in RAM (long side <= '
        '%d); input sha256 %s'
        % (len(need), framing, time.time() - t,
           sum(x.nbytes for x in dec) / 2 ** 20,
           int(round(lv.CACHE_SCALE * res)), in_sha.hexdigest()[:16]))
    del dec

    # ---- model
    t = time.time()
    from transformers import AutoModel
    torch.manual_seed(a['seed'])
    backbone = AutoModel.from_pretrained(lv.MODEL_ID, dtype=torch.float32)
    net = lv._make_net(torch, backbone, a['head_dropout'])
    init_head(torch, net)
    L = len(backbone.model.layer)
    if a['unfreeze'] > L:
        raise SystemExit('unfreeze %d: the backbone has %d blocks'
                         % (a['unfreeze'], L))
    lv._freeze(backbone, a['unfreeze'])
    blocks = blocks_of(backbone, a['unfreeze'])
    tot = sum(p.numel() for p in net.parameters())
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    log('  model %s: %d blocks, registers %d; trainable blocks %s + final '
        'norm + head; params %s, trainable %s'
        % (lv.MODEL_ID, L, net.nreg, blocks, format(tot, ','),
           format(n_trainable, ',')))
    bfp = {'frozen_sha256': lv._frozen_sha256(backbone),
           'commit': getattr(backbone.config, '_commit_hash', None)}
    run['frozen_sha256'] = bfp['frozen_sha256']
    log('  frozen backbone fingerprint %s (HF commit %s)'
        % (bfp['frozen_sha256'][:16], bfp['commit']))
    with_oom_retry(torch, lambda: net.to(dev), 'model to GPU',
                   on_oom=lambda: net.cpu(), tries=120)
    groups = param_groups(net, blocks, a)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
    log('  lr groups: ' + ', '.join(
        '%s=%.2e(wd %g, %s)' % (g['tag'], g['base_lr'], g['weight_decay'],
                                format(sum(p.numel() for p in g['params']),
                                       ',')) for g in groups))
    trainable = [p for p in net.parameters() if p.requires_grad]

    def prime():
        """AdamW state for every trainable tensor up front, by a zero-grad
        lr=0 step (a no-op on the weights), step count reset to 0: then
        opt.step() needs no big allocation mid-run. Idempotent."""
        opt.zero_grad(set_to_none=True)
        for q in trainable:
            q.grad = torch.zeros_like(q)
        lrs = [g['lr'] for g in opt.param_groups]
        for g in opt.param_groups:
            g['lr'] = 0.0
        try:
            opt.step()
        finally:
            for g, lr in zip(opt.param_groups, lrs):
                g['lr'] = lr
            opt.zero_grad(set_to_none=True)
        for st in opt.state.values():
            st['step'].zero_()

    before = [q.detach().cpu().clone() for q in trainable]
    with_oom_retry(torch, prime, 'optimizer state allocation',
                   on_oom=lambda: opt.zero_grad(set_to_none=True))
    assert all(torch.equal(b, q.detach().cpu())
               for b, q in zip(before, trainable)), 'priming changed weights'
    assert len(opt.state) == len(trainable) and all(
        float(st['step']) == 0 and not st['exp_avg'].any()
        and not st['exp_avg_sq'].any() for st in opt.state.values())
    del before
    log('  AdamW (fused) state pre-allocated for %d tensors; model ready in '
        '%.0fs' % (len(trainable), time.time() - t))

    ytr = y[tr].astype(np.float32)
    wpos, wneg, npos, nneg = class_weights(ytr)
    log('  class weights: %s %.3f (n=%d), %s %.3f (n=%d)'
        % (pos, wpos, npos, neg, wneg, nneg))
    spe, total, _warm, lr_mult = schedule(len(tr), a)
    stop_at = a['stop_at']
    eb = a['eval_batch'] or 2 * a['batch']
    ecfg = {'res': res, 'args': {'batch': a['batch'],
                                 'eval_batch': a['eval_batch']}}

    def build_train(ixs, ep):
        xs = [letterbox(augment(imgs[i], train_rng(a['seed'], ep, i)), res)
              for i in ixs]
        return np.stack(xs), y[ixs].astype(np.float32)

    x0, _ = build_train(tr[:min(2, len(tr))], 0)

    def do_check():
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            autograd_check(torch, net, torch.from_numpy(x0).to(dev), blocks)
    with_oom_retry(torch, do_check, 'autograd check')
    opt.zero_grad(set_to_none=True)
    x0 = None
    fwd = lv.Forward(net, ecfg, dev)

    hist = run['hist']
    step = 0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, stop_at + 1):
        te0 = time.time()
        net.train()
        order = train_rng(a['seed'], ep).permutation(tr)
        batches = [order[i:i + a['batch']]
                   for i in range(0, len(order), a['batch'])]
        losses = []
        for xb, yb in batch_iter(batches, lambda b: build_train(b, ep),
                                 a['workers']):
            m = lr_mult(step)
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * m

            def fwd_bwd():
                # idempotent: grads zeroed and recomputed, clip rescales
                # only those fresh grads
                opt.zero_grad(set_to_none=True)
                x = torch.from_numpy(xb).to(dev, non_blocking=True)
                yt = torch.from_numpy(yb).to(dev)
                return loss_backward(torch, net, trainable, x, yt, wpos,
                                     wneg, a['clip'])

            lv_, _gn = with_oom_retry(
                torch, fwd_bwd, 'train forward/backward',
                on_oom=lambda: opt.zero_grad(set_to_none=True))
            try:          # NOT retried: a half-applied update applied twice
                opt.step()
            except torch.OutOfMemoryError as e:
                raise SystemExit('OOM inside optimizer.step() at epoch %d '
                                 'step %d (%s): the update may be half '
                                 'applied; start the run again'
                                 % (ep, step, str(e)[:120]))
            if not math.isfinite(lv_):
                raise SystemExit('non-finite loss at epoch %d step %d'
                                 % (ep, step))
            losses.append(lv_)
            step += 1
            progress(step, stop_at * spe,
                     'epoch %d/%d loss %.4f' % (ep, stop_at, lv_))
        assert len(losses) == len(batches) == spe and step == ep * spe, (
            len(losses), len(batches), spe, step)
        adam = {float(st['step']) for st in opt.state.values()}
        assert adam == {float(step)} and len(opt.state) == len(trainable), (
            'Adam step count %s != optimizer steps taken %d' % (adam, step))
        ttrain = time.time() - te0
        me = lr_mult(step - 1)
        rec = {'epoch': ep, 'train_loss': round(float(np.mean(losses)), 5),
               'lr_mult_end': round(me, 4), 'lr': a['lr_head'] * me,
               'train_s': round(ttrain, 1)}
        msg = ('  epoch %2d/%d loss %.4f lr x%.3f adam steps %d train %.0fs'
               % (ep, stop_at, rec['train_loss'], me, step, ttrain))
        if holdout:
            p_iv = predict(fwd, net, [imgs[i] for i in iv], res, a['workers'])
            rec.update(val_ba=ba(y[iv], p_iv), val_auc=auc(y[iv], p_iv))
            msg += ' | val BA %.4f AUC %.4f' % (rec['val_ba'], rec['val_auc'])
        rec['epoch_s'] = round(time.time() - te0, 1)
        hist.append(rec)
        write_results(os.path.join(out, 'results.csv'), hist, holdout)
        log(msg + ' | peak GPU %.2fG | %.0fs'
            % (torch.cuda.max_memory_allocated() / 2 ** 30, rec['epoch_s']))

    # ---- save the trainable tensors + config, leash_vit.load()'s format
    sd = {n: p.detach().cpu().clone() for n, p in net.named_parameters()
          if p.requires_grad}
    sp = os.path.join(out, 'trainable.pt')
    torch.save(sd, sp)
    sha = file_sha(sp)
    cap = int(round(lv.CACHE_SCALE * res))
    cfg = {'model_id': lv.MODEL_ID, 'framing': framing, 'res': res,
           # which crop model this is, and what its p is the probability of
           'family': family, 'positive': pos, 'negative': neg,
           'unfreeze': a['unfreeze'], 'head_dropout': a['head_dropout'],
           'nreg': net.nreg,
           'features': 'concat[pooler_output, mean patch tokens excl. '
                       'CLS+registers] -> LN -> Dropout -> Linear',
           'preprocess': 'decode RGB -> downscale long side to <= %d '
                         '(BICUBIC, only if larger) -> embed.py letterbox '
                         '%d -> ImageNet normalise' % (cap, res),
           'threshold': 0.5, 'epochs_schedule': a['epochs'],
           'stop_at': stop_at, 'n_train': int(len(tr)), 'smoke': smoke,
           'trainable_keys': sorted(sd), 'state_sha256': sha,
           'precision_train': 'bf16 autocast', 'backbone': bfp,
           'recipe': recipe, 'code_sha': csha, 'torch': torch.__version__,
           'transformers': _transformers_version(), 'args': a,
           'trainer': 'tools/detect/train_leash_vit.py',
           'holdout': 'val' if holdout else 'none',
           'dataset': dataset_record(a['dataset'], framing)}
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump(cfg, fh, indent=1)
    log('  saved %d tensors (%s params, %.0f MiB) -> %s'
        % (len(sd), format(sum(v.numel() for v in sd.values()), ','),
           os.path.getsize(sp) / 2 ** 20, sp))
    del sd

    # ---- the parity crops, scored by the model in memory
    par_arrs = [imgs[i] for i, _, _ in picked]
    p_mem = predict(fwd, net, par_arrs, res, a['workers'])
    with open(os.path.join(out, 'parity.json'), 'w') as fh:
        json.dump(parity_doc(items, picked, p_mem, framing, eb, True), fh,
                  indent=1)
    np.savez(os.path.join(out, 'selfcheck.npz'),
             paths=np.array([items[i]['path'] for i, _, _ in picked]),
             p=p_mem, device=np.array(dev.type), amp=np.array(True))
    log('  parity: in-memory p on %d training crops at eval batch %d -> '
        'parity.json' % (len(picked), eb))
    peak_gpu = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    summ = {'framing': framing, 'unfreeze': a['unfreeze'], 'args': a,
            'model_id': lv.MODEL_ID, 'recipe': recipe, 'code_sha': csha,
            'leash_vit_sha': file_sha(lv.__file__), 'backbone': bfp,
            'transformers': _transformers_version(),
            'n_trainable_params': n_trainable, 'n_train': int(len(tr)),
            'n_val': int(len(iv)), 'smoke': smoke, 'history': hist,
            'holdout': 'val' if holdout else 'none',
            'dataset': dataset_record(a['dataset'], framing),
            'items_skipped': skipped, 'input_sha256': in_sha.hexdigest(),
            'peak_gpu_gib': peak_gpu, 'torch': torch.__version__,
            'final': True, 'stop_at': stop_at, 'out': out,
            'seconds_per_epoch_mean': round(float(np.mean(
                [h['epoch_s'] for h in hist])), 1)}

    def write_summary():
        summ['seconds_total'] = round(time.time() - T0, 1)
        summ['peak_rss_gib'] = round(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        with open(os.path.join(out, 'summary.json'), 'w') as fh:
            json.dump(summ, fh, indent=1)

    # ---- the reload check: off the disk, through production's loader
    # the training copy off the card before the second one loads (None,
    # not del: the closures above still name them)
    fwd = opt = trainable = groups = net = backbone = None
    gc.collect()
    torch.cuda.empty_cache()
    t = time.time()
    net2, cfg2, dev2 = lv.load(out, str(dev), allow_smoke=smoke)
    fwd2 = lv.Forward(net2, cfg2, dev2)
    p_re = predict(fwd2, net2, par_arrs, res, a['workers'])
    gap = reload_gap(p_mem, p_re)
    summ['reload_check'] = {
        'n': len(p_mem), 'max_abs_dp': float(np.abs(p_re - p_mem).max()),
        'tol': RELOAD_TOL, 'ok': not gap, 'eval_batch': eb}
    log('  reload check: %d crops, max |p_reload - p_inmem| = %.2e (tol %g),'
        ' %.0fs' % (len(p_mem), summ['reload_check']['max_abs_dp'],
                    RELOAD_TOL, time.time() - t))
    if gap:
        write_summary()
        log('  ' + gap)
        raise SystemExit(gap)

    # ---- and the way gate_store will check it: re-cut from the frames
    import gate_store as gs
    vspec = {'kind': lv.KIND, 'framing': framing,
             'frac': lv.FRAMINGS[framing], 'res': res}
    no = lv.unreadable_parity_frames(out)
    if no:
        summ['frames_parity'] = {'ok': None, 'skipped': no}
        refused = unchecked_parity_refusal(no, a['allow_unchecked_parity'])
        if refused:
            write_summary()
            log('  ' + refused)
            raise SystemExit(refused)
        log('  WARNING: parity frames not re-cut (gate_store will, before '
            'it judges anything; --allow-unchecked-parity): ' + no)
    else:
        try:
            fgap, n_par = lv.parity_check(
                fwd2, lambda f, b: gs.vit_cut_one(vspec, f, b), out,
                tol=RELOAD_TOL)
        except (OSError, ValueError, KeyError) as e:
            summ['frames_parity'] = {'ok': False, 'error': str(e)}
            write_summary()
            raise SystemExit('PARITY MISMATCH: the crops gate_store cuts '
                             'from the frames do not give the p this model '
                             'gave its training crops: %s' % (e,))
        summ['frames_parity'] = {'ok': True, 'n': n_par, 'max_abs_dp': fgap}
        log('  frames parity: %d crops re-cut from their frames by '
            'gate_store reproduce the fit-time p to %.1e' % (n_par, fgap))
    write_summary()
    log('  done in %.0fs  peak RSS %s GiB  peak GPU %s GiB'
        % (summ['seconds_total'], summ['peak_rss_gib'], peak_gpu))
    return 0


if __name__ == '__main__':
    sys.exit(main())
