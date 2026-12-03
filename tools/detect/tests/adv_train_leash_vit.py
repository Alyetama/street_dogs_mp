#!/usr/bin/env python3
"""The ViT leash trainer must train the recipe that made the promoted model,
on any leash dataset, and leave a model production can load and check.

tools/detect/train_leash_vit.py is a port of the training script that fit the
promoted DINOv3 leash model (finetune.py --final in the training repo's
leash90 work). That script lives in another repo, so the parts of it that
decide what the model learns are re-typed below as the reference, never
imported. The promoted fit's own record (its summary.json history and lr
groups, quoted below) pins the numbers.

What has to hold:

  t1  items: crops.jsonl train / val rows labelled leashed / unleashed, in
      (split, label, uid) order -- the promoted fit's item order -- with the
      pad050 crop as the pixels; test, reserved and unknown-label rows never
      trained on; a row twice refused
  t2  a dataset with no pad050/ is refused with "rebuild the dataset"; a
      missing crop the build did not account for is refused, one its
      pad050/manifest.json lists as skipped is skipped
  t3  the recipe: the defaults are decision_u4's; a form's strings are
      typed; unknown keys, a fractional epoch count, stop_at past the
      schedule, a res off the patch grid, another framing, cpu_amp refused
  t4  recipe_of() records the promoted model's 15 recipe keys, no more
  t5  the schedule: 234 steps an epoch on 3,744 crops, warmup one epoch,
      cosine over `epochs` not `stop_at` -- the promoted fit's lr_mult_end
      per epoch, 1.0 / 0.9799 / 0.921 / 0.8279
  t6  the final fit trains on train + val; --holdout-val on train, scoring
      val; --limit is finetune.py's stratified subsample, rng 12345
  t7  seeds [seed, 99, epoch(, item)] and the augmentation, draw for draw
  t8  decode_cached / letterbox == finetune.py; predict() hands Forward the
      letterboxed uint8 crops (no second JPEG round trip) with the net in
      eval mode
  t9  reload_gap refuses a drift past 2e-3, a flip inside it, a short answer
  t10 the GPU guard: under 8 GiB free refused
  t11 --out: an existing non-empty directory, or a file, refused
  t12 args.yaml parses the way train_model and train_page read it (epochs,
      stop_at, floats); results.csv has its header and one row per epoch
  t13 parity: the crops picked are ones gate_store cuts again (readable
      frame, MIN_SIDE); parity.json has the promoted file's shape, and
      leash_vit.parity_check re-cutting them from the frames through
      gate_store.vit_cut_one gives back the p written from the pad050 files
  t14 the command line train_model.launch_vit builds is the one this
      trainer takes: every VIT_FIELDS key is a recipe key and back
  t15 refused before anything is written: a bad recipe leaves no --out
  t16 the dataset: a pad050/ whose manifest is not the cut of THIS
      crops.jsonl (digest, framing, frac, q) refused; no reserves.json
      refused unless --no-reserve is on record; a train / val row naming a
      reserved image_id or sequence refused
  t17 the training core, on CPU with a stand-in network: the AdamW groups
      (layer decay, no decay on norm / bias) are the promoted log's "lr
      groups" line; the class weights n / (2 n_c); the head init; the
      weighted loss and the gradient clip, == finetune.py's re-typed step
  t18 PROGRESS lines parse with jobs.py's own progress(), on CPU
  t19 a fit whose parity frames cannot be re-cut does not count as done
      unless --allow-unchecked-parity
  g1  GPU (--smoke): the run exits 0; config.json has the promoted model's
      keys; leash_vit.read_config refuses it as a smoke fit and
      load(allow_smoke=True) loads it; its parity.json passes
      leash_vit.parity_check from the frames; PROGRESS lines reach the total;
      the bundle, args.yaml and results.csv are what the page reads; a
      second run into the same --out is refused and changes nothing
  g2  GPU (--smoke --holdout-val): val BA / AUC per epoch in results.csv
      and the bundle's metrics

Every guard is then broken on purpose in a copy of its source (a mutant) and
the check that holds it must fail; one mutant (the parity p made with the
head's dropout on) is run on the GPU and the trainer's own reload check must
stop it.

Runs in vit_python (torch + transformers + the DINOv3 weights in the local
HF cache). Without a CUDA GPU with 8 GiB free, g1 / g2 and the GPU mutant
print a SKIP line and the rest still runs:

    env -u LD_LIBRARY_PATH <vit_python> tools/detect/tests/adv_train_leash_vit.py \\
        [--dataset DIR]     # also smoke-train on a real leash dataset
"""

import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DETECT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(DETECT))
sys.path.insert(0, DETECT)

import numpy as np  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402

import gate_store  # noqa: E402
import leash_vit  # noqa: E402

TRAINER = os.path.join(DETECT, 'train_leash_vit.py')


def _load_path(name, path):
    """A module from its file, the way the mutants below are loaded."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train_leash_vit = _load_path('train_leash_vit', TRAINER)
TV = train_leash_vit                    # swapped for a mutant while it runs
TMP = tempfile.mkdtemp(prefix='adv_train_leash_vit_')
FAILS = []


def check(name, cond, detail=''):
    print(('ok   ' if cond else 'FAIL ') + name +
          (f' -- {detail}' if detail else ''))
    if not cond:
        FAILS.append(name)


# ── the reference: finetune.py's logic, re-typed ───────────────────────────
REF_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
REF_STD = np.array([0.229, 0.224, 0.225], np.float32)
REF_FILL = tuple(int(round(v * 255)) for v in REF_MEAN)
# decision_u4.json's command, and finetune.py's argparse defaults
REF_RECIPE = {'framing': 'pad050', 'unfreeze': 4, 'epochs': 12, 'stop_at': 4,
              'batch': 16, 'lr_head': 1e-3, 'lr_backbone': 2e-5,
              'layer_decay': 0.8, 'wd': 0.05, 'warmup_epochs': 1.0,
              'clip': 1.0, 'head_dropout': 0.1, 'res': 448, 'seed': 0}
# the promoted model's config.json "recipe" keys
REF_RECIPE_KEYS = {'batch', 'clip', 'cpu_amp', 'epochs', 'framing',
                   'head_dropout', 'layer_decay', 'limit', 'lr_backbone',
                   'lr_head', 'res', 'seed', 'unfreeze', 'warmup_epochs', 'wd'}
# the promoted model's config.json keys (what leash_vit.load / gate_store
# read, and the record around them)
REF_CONFIG_KEYS = {'model_id', 'framing', 'res', 'unfreeze', 'head_dropout',
                   'nreg', 'features', 'preprocess', 'threshold',
                   'epochs_schedule', 'stop_at', 'n_train', 'smoke',
                   'trainable_keys', 'state_sha256', 'precision_train',
                   'backbone', 'recipe', 'code_sha', 'torch', 'transformers',
                   'args'}
REF_PARITY_ITEM_KEYS = {'frame_path', 'box', 'p', 'drive', 'crop_file',
                        'crop_rect', 'label'}
# the promoted fit's summary.json history: lr_mult_end after epochs 1-4
REF_LR_MULT_END = [1.0, 0.9799, 0.921, 0.8279]


def ref_rect(box, w, h, frac=0.5):
    """cut_framings.rect('pad050')."""
    x1, y1, x2, y2 = (int(v) for v in box)
    p = int(frac * max(x2 - x1, y2 - y1))
    return max(0, x1 - p), max(0, y1 - p), min(w, x2 + p), min(h, y2 + p)


def ref_decode_cached(b, res):
    im = Image.open(io.BytesIO(b))
    im.load()
    im = im.convert('RGB')
    cap = int(round(1.15 * res))
    w, h = im.size
    if max(w, h) > cap:
        s = cap / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))),
                       Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8).copy()


def ref_canvas(im, res):
    w, h = im.size
    s = res / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new('RGB', (res, res), REF_FILL)
    canvas.paste(im, ((res - nw) // 2, (res - nh) // 2))
    return canvas


def ref_letterbox(im, res):
    a = (np.asarray(ref_canvas(im, res), np.float32) / 255.0
         - REF_MEAN) / REF_STD
    return a.transpose(2, 0, 1)


def ref_augment(arr, rng):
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


def ref_sub(ix, y, k, rng):
    if len(ix) == 0:
        return ix
    pos, neg = ix[y[ix] == 1], ix[y[ix] == 0]
    kp = max(1, min(len(pos), int(round(k * len(pos) / len(ix)))))
    return np.sort(np.concatenate([rng.choice(pos, kp, replace=False),
                                   rng.choice(neg, min(len(neg), k - kp),
                                              replace=False)]))


def ref_lr_mult(step, spe, epochs, warmup_epochs):
    total = epochs * spe
    warm = max(1, int(round(warmup_epochs * spe)))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm)
                                             / max(1, total - warm))))


# ── fixtures: a leash dataset with frames, cut the way build_dataset cuts ──
def _frame(w, h, seed):
    """Structured + noisy, so a wrong framing or JPEG step shows."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 255 // max(1, w - 1), yy * 255 // max(1, h - 1),
                     (xx * 3 + yy * 7 + seed * 31) % 256], -1)
    a = np.clip(base + rng.randint(-40, 41, (h, w, 3)), 0, 255)
    return Image.fromarray(a.astype(np.uint8), 'RGB')


def make_dataset(n_per=6, extra=True, cut=True):
    """-> (dataset dir, rows). n_per crops per split x label; with `extra`,
    rows the trainer must never train on (test / reserved / unsure), whose
    pad050 crops are cut too so reading them would go unnoticed."""
    d = tempfile.mkdtemp(dir=TMP)
    fr = os.path.join(d, 'frames')
    os.makedirs(fr)
    rows, k = [], 0
    cells = [(s, lab) for s in ('val', 'train') for lab in ('unleashed',
                                                            'leashed')]
    if extra:
        cells += [('test', 'leashed'), ('reserved', 'unleashed'),
                  ('train', 'unsure')]
    rng = np.random.RandomState(5)
    for split, label in cells:
        kept = split in ('train', 'val') and label != 'unsure'
        for j in range(n_per if kept else 2):
            k += 1
            w, h = 320 + 16 * (k % 5), 240 + 8 * (k % 3)
            fp = os.path.join(fr, f'{k}.jpg')
            _frame(w, h, k).save(fp, 'JPEG', quality=92)
            bw, bh = rng.uniform(12, 90), rng.uniform(12, 90)
            x1, y1 = rng.uniform(-5, w - bw), rng.uniform(-5, h - bh)
            uid = f'{"la" if k % 2 else "ls"}_{900 + 37 * k}_d{k % 3}.jpg'
            rows.append({'uid': uid, 'split': split, 'label': label,
                         'group': f'seq{k // 2}', 'box': [x1, y1, x1 + bw,
                                                          y1 + bh],
                         'frame': {'path': fp, 'w': None, 'h': None}})
    with open(os.path.join(d, 'crops.jsonl'), 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    # what the rebuilder writes: the reserves it held out (none here)
    with open(os.path.join(d, 'reserves.json'), 'w') as fh:
        json.dump([], fh)
    if cut:
        for r in rows:
            im = Image.open(r['frame']['path'])
            im.load()
            im = im.convert('RGB')
            rc = ref_rect(r['box'], *im.size)
            dst = os.path.join(d, 'pad050', r['split'], r['label'], r['uid'])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            im.crop(rc).save(dst, 'JPEG', quality=95)
        stamp(d)
    return d, rows


def stamp(d, **extra):
    """<d>/pad050/manifest.json as build_dataset's cut writes it: the cut
    of THIS crops.jsonl (its digest), pad050 at frac 0.5, q95."""
    import hashlib
    with open(os.path.join(d, 'crops.jsonl'), 'rb') as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    doc = {'framing': 'pad050', 'frac': 0.5, 'jpeg_q': 95,
           'crops_jsonl_sha256': sha, 'skipped': []}
    doc.update(extra)
    with open(os.path.join(d, 'pad050', 'manifest.json'), 'w') as fh:
        json.dump(doc, fh)


def _refused(fn, *a, want=''):
    """'' if fn(*a) raised SystemExit mentioning `want`, else why not."""
    try:
        fn(*a)
    except SystemExit as e:
        if want and want not in str(e):
            return f'refused for another reason: {e}'
        return ''
    return 'not refused'


# ── the checks: each returns [] or what is wrong ───────────────────────────
def c_items():
    bad = []
    d, rows = make_dataset()
    items, skipped = TV.load_items(d, 'pad050')
    want = sorted((r for r in rows if r['split'] in ('train', 'val')
                   and r['label'] in ('leashed', 'unleashed')),
                  key=lambda r: (r['split'], r['label'], r['uid']))
    if [it['uid'] for it in items] != [r['uid'] for r in want]:
        bad.append('items are not the train/val leashed/unleashed rows in '
                   '(split, label, uid) order')
    for it in items:
        if it['y'] != (1 if it['label'] == 'leashed' else 0):
            bad.append(f'{it["uid"]}: y {it["y"]} for {it["label"]}')
        if it['path'] != os.path.join(d, 'pad050', it['split'], it['label'],
                                      it['uid']):
            bad.append(f'{it["uid"]}: pixels from {it["path"]}')
        if it['split'] not in ('train', 'val'):
            bad.append(f'{it["uid"]}: a {it["split"]} row is trained on')
    if sum(skipped.values()) != 6:
        bad.append(f'skipped {skipped}, not the 6 test/reserved/unsure rows')
    # a row twice
    with open(os.path.join(d, 'crops.jsonl')) as fh:
        first = fh.readline()
    with open(os.path.join(d, 'crops.jsonl'), 'a') as fh:
        fh.write(first)
    stamp(d)
    no = _refused(TV.load_items, d, 'pad050', want='twice')
    if no:
        bad.append(f'a row in crops.jsonl twice: {no}')
    return bad


def c_items_promoted():
    """The promoted dataset's rows in this trainer's order are the promoted
    fit's item list (its items.json, test dropped first). Read-only, and only
    where the training root has both."""
    import build_dataset as bd
    try:
        root = bd.training_root()
    except SystemExit:
        root = ''
    ds = os.path.join(root, 'leash_20261115_bbf19d', 'crops.jsonl')
    ref = os.path.join(root, 'leash90', 'probe', 'items.json')
    if not (os.path.isfile(ds) and os.path.isfile(ref)):
        print('SKIP t1b: the promoted dataset or its fit\'s item list is not '
              'under the training root')
        return []
    d = tempfile.mkdtemp(dir=TMP)
    shutil.copy(ds, os.path.join(d, 'crops.jsonl'))
    with open(ds) as fh:
        for line in fh:
            r = json.loads(line)
            p = os.path.join(d, 'pad050', r['split'], r['label'], r['uid'])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'wb').close()
    shutil.copy(os.path.join(os.path.dirname(ds), 'reserves.json'),
                os.path.join(d, 'reserves.json'))
    stamp(d)
    items, _ = TV.load_items(d, 'pad050')
    with open(ref) as fh:
        want = [(it['split'], it['label'], it['name']) for it in json.load(fh)
                if it['split'] != 'test']
    got = [(it['split'], it['label'], it['uid']) for it in items]
    if got != want:
        k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b),
                 min(len(got), len(want)))
        return [f'{len(got)} items vs the fit\'s {len(want)}; first '
                f'difference at {k}']
    return []


def c_missing():
    bad = []
    d, rows = make_dataset(extra=False, cut=False)
    no = _refused(TV.load_items, d, 'pad050',
                  want='rebuild the dataset: it has no pad050 crops')
    if no:
        bad.append(f'no pad050/: {no}')
    d, rows = make_dataset(extra=False)
    gone = next(r for r in rows if r['split'] == 'train')
    os.remove(os.path.join(d, 'pad050', gone['split'], gone['label'],
                           gone['uid']))
    no = _refused(TV.load_items, d, 'pad050', want='have no pad050 file')
    if no:
        bad.append(f'a missing crop: {no}')
    for skipped in ([gone['uid']], [{'uid': gone['uid'], 'reason': 'tiny'}],
                    {gone['uid']: 'tiny'}):
        stamp(d, skipped=skipped)
        try:
            items, sk = TV.load_items(d, 'pad050')
        except SystemExit as e:
            bad.append(f'a crop the build skipped ({skipped!r}) refused: {e}')
            continue
        if gone['uid'] in {it['uid'] for it in items} or \
                sum(sk.values()) != 1:
            bad.append(f'skipped crop {skipped!r}: {sk}')
    return bad


def c_recipe():
    bad = []
    got, problems = TV.resolve()
    if problems:
        bad.append(f'the defaults are refused: {problems}')
    mine = {k: got[k] for k in REF_RECIPE}
    if mine != REF_RECIPE:
        bad.append(f'defaults {mine} != decision_u4 {REF_RECIPE}')
    got, problems = TV.resolve({'epochs': '12', 'stop_at': '4.0',
                                'lr_head': '0.001', 'seed': 3},
                               ['batch=16', 'head_dropout=0.2'])
    if problems or (got['epochs'], got['stop_at'], got['seed'],
                    got['head_dropout']) != (12, 4, 3, 0.2) \
            or not isinstance(got['stop_at'], int):
        bad.append(f'form strings not typed: {problems} {got}')
    for given, why in (({'patience': 5}, 'not a ViT recipe parameter'),
                       ({'epochs': '4.5'}, 'whole number'),
                       ({'epochs': True}, 'number'),
                       ({'stop_at': 13}, 'past the end'),
                       ({'res': 450}, 'patch'),
                       ({'framing': 'ctx3x'}, 'framing'),
                       ({'cpu_amp': True}, 'cpu_amp'),
                       ({'layer_decay': 0}, 'layer_decay'),
                       ({'head_dropout': 1.0}, 'head_dropout'),
                       ({'lr_head': 0}, 'lr_head')):
        _, problems = TV.resolve(given)
        if not any(why in p for p in problems):
            bad.append(f'{given} not refused ({problems})')
    # the promoted model's own record says the same, where it is readable
    try:
        import build_dataset as bd
        sj = os.path.join(bd.training_root(), 'leash-models',
                          'leash_dinov3_pad050_20261117', 'summary.json')
        with open(sj) as fh:
            s = json.load(fh)
        rec = dict(s['recipe'], stop_at=s['stop_at'])
        if {k: rec[k] for k in REF_RECIPE} != mine:
            bad.append(f'defaults differ from the promoted summary.json: '
                       f'{rec}')
    except (OSError, KeyError, ValueError, SystemExit):
        print('SKIP t3b: the promoted model\'s summary.json is not readable')
    return bad


def c_recipe_keys():
    got, _ = TV.resolve()
    args = dict(got, dataset='d', out='o', final=True, holdout_val=False,
                smoke=False, device='cuda', mem_frac=0.6, workers=3,
                io_threads=3, threads=4, selfcheck_n=64, by='')
    keys = set(TV.recipe_of(args))
    if keys != REF_RECIPE_KEYS:
        return [f'recipe keys {sorted(keys ^ REF_RECIPE_KEYS)} differ from '
                f'the promoted model\'s']
    return []


def c_schedule():
    bad = []
    a, _ = TV.resolve()
    spe, total, warm, lr_mult = TV.schedule(3744, a)
    if (spe, total, warm) != (234, 12 * 234, 234):
        bad.append(f'(spe, total, warm) {(spe, total, warm)}')
    ends = [round(lr_mult(ep * spe - 1), 4) for ep in range(1, 5)]
    if ends != REF_LR_MULT_END:
        bad.append(f'lr_mult_end {ends} != the promoted fit\'s '
                   f'{REF_LR_MULT_END}')
    for n, b in ((37, 16), (3744, 16), (100, 7)):
        a2 = dict(a, batch=b, epochs=5, warmup_epochs=0.5)
        s2, _, _, m2 = TV.schedule(n, a2)
        for step in range(0, 5 * s2, max(1, s2 // 3)):
            if abs(m2(step) - ref_lr_mult(step, s2, 5, 0.5)) > 1e-12:
                bad.append(f'n={n} batch={b} step {step}: {m2(step)}')
                break
    return bad


def c_splits():
    bad = []
    d, _ = make_dataset(n_per=12, extra=False)
    items, _ = TV.load_items(d, 'pad050')
    y, tr, iv = TV.splits(items, False, 0)
    if list(tr) != list(range(len(items))) or len(iv):
        bad.append('the final fit does not train on train + val')
    y, tr, iv = TV.splits(items, True, 0)
    if {items[i]['split'] for i in tr} != {'train'} or \
            {items[i]['split'] for i in iv} != {'val'}:
        bad.append('--holdout-val does not train on train and score val')
    yy = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0] * 20)
    rng_a, rng_b = np.random.default_rng(12345), np.random.default_rng(12345)
    ix = np.arange(len(yy))
    for k in (24, 64, 8):
        got, want = TV.subsample(ix, yy, k, rng_a), ref_sub(ix, yy, k, rng_b)
        if not np.array_equal(got, want):
            bad.append(f'--limit {k}: not finetune.py\'s subsample')
    y, tr, iv = TV.splits(items, True, 10)
    rng = np.random.default_rng(12345)
    t0 = np.flatnonzero([it['split'] == 'train' for it in items])
    v0 = np.flatnonzero([it['split'] == 'val' for it in items])
    if not (np.array_equal(tr, ref_sub(t0, y, 10, rng)) and
            np.array_equal(iv, ref_sub(v0, y, 8, rng))):
        bad.append('--limit with --holdout-val: not finetune.py\'s draws')
    return bad


def c_augment():
    bad = []
    arr = np.asarray(_frame(180, 130, 9))
    for ep, i in ((1, 0), (3, 17), (4, 3743)):
        r1 = TV.train_rng(0, ep, i)
        r2 = np.random.default_rng([0, 99, ep, i])
        a = np.asarray(TV.augment(arr, r1))
        b = np.asarray(ref_augment(arr, r2))
        if a.shape != b.shape or not np.array_equal(a, b):
            bad.append(f'epoch {ep} item {i}: not finetune.py\'s augment')
    p1 = TV.train_rng(0, 2).permutation(50)
    p2 = np.random.default_rng([0, 99, 2]).permutation(50)
    if not np.array_equal(p1, p2):
        bad.append('the epoch shuffle is not seeded [seed, 99, epoch]')
    return bad


class _Net:
    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False
        return self


class _CaptureFwd:
    batch = 4

    def __init__(self, net):
        self.net, self.seen, self.modes = net, [], []

    def __call__(self, arrs):
        import torch
        self.seen += list(arrs)
        self.modes.append(self.net.training)
        return torch.tensor([float(a.mean()) / 255 for a in arrs])


def c_pixels():
    bad = []
    res = 448
    for w, h in ((300, 200), (700, 90), (515, 515), (516, 300), (12, 40)):
        buf = io.BytesIO()
        _frame(w, h, w).save(buf, 'JPEG', quality=95)
        b = buf.getvalue()
        got, want = TV.decode_cached(b, res), ref_decode_cached(b, res)
        if got.shape != want.shape or not np.array_equal(got, want):
            bad.append(f'{w}x{h}: decode_cached differs')
            continue
        im = Image.fromarray(got)
        if not np.array_equal(TV.letterbox(im, res), ref_letterbox(im, res)):
            bad.append(f'{w}x{h}: letterbox differs')
        net = _Net()
        fwd = _CaptureFwd(net)
        p = TV.predict(fwd, net, [got] * 5, res, workers=2)
        want_u8 = np.asarray(ref_canvas(im, res), np.uint8)
        if len(p) != 5 or any(not np.array_equal(s, want_u8)
                              for s in fwd.seen):
            bad.append(f'{w}x{h}: predict() does not hand Forward the '
                       f'letterboxed crop')
        if any(fwd.modes):
            bad.append('predict() scores with the net in train mode '
                       '(head dropout on)')
    return bad


def c_reload_gap():
    bad = []
    p = np.array([0.9, 0.1, 0.4995, 0.7], np.float32)
    if TV.reload_gap(p, p + np.float32(1.5e-3) * (p > 0.6)):
        bad.append('a reload within tol refused')
    for q, name in ((p + np.array([0, 0, 0, 3e-3], np.float32), 'drift'),
                    (np.array([0.9, 0.1, 0.5005, 0.7], np.float32), 'flip'),
                    (p[:3], 'short')):
        if not TV.reload_gap(p, q):
            bad.append(f'a reload {name} passed')
    return bad


def c_gpu_guard():
    bad = []
    G = 2 ** 30
    if not TV.gpu_refusal(7.9 * G, 16 * G):
        bad.append('7.9 GiB free accepted')
    if TV.gpu_refusal(8 * G, 16 * G) or TV.gpu_refusal(12.6 * G, 16 * G):
        bad.append('8 GiB free refused')
    # --min-free-gib: lowered on purpose for a shared card, still a guard
    if TV.gpu_refusal(5.5 * G, 16 * G, 5) or not TV.gpu_refusal(4.9 * G,
                                                                16 * G, 5):
        bad.append('--min-free-gib 5 is not the line')
    return bad


def c_out():
    bad = []
    d = tempfile.mkdtemp(dir=TMP)
    if TV.out_refusal(d) or TV.out_refusal(os.path.join(d, 'new')):
        bad.append('an empty or new --out refused')
    open(os.path.join(d, 'x'), 'w').close()
    if not TV.out_refusal(d):
        bad.append('a non-empty --out accepted')
    if not TV.out_refusal(os.path.join(d, 'x')):
        bad.append('a file as --out accepted')
    return bad


def c_records():
    bad = []
    d = tempfile.mkdtemp(dir=TMP)
    p = os.path.join(d, 'args.yaml')
    TV.write_args_yaml(p, {'epochs': 12, 'stop_at': 4, 'lr_backbone': 2e-05,
                           'wd': 0.05, 'cpu_amp': False, 'framing': 'pad050',
                           'data': '/x/y z'})
    import train_model as tm
    got = tm._read_args(p)
    if (got.get('epochs'), got.get('stop_at'), got.get('framing'),
            got.get('data')) != ('12', '4', 'pad050', '/x/y z'):
        bad.append(f'train_model._read_args reads {got}')
    try:
        import yaml
        y = yaml.safe_load(open(p))
        if not isinstance(y['lr_backbone'], float) or y['lr_backbone'] != \
                2e-05 or y['cpu_amp'] is not False:
            bad.append(f'yaml reads {y}')
    except ImportError:
        pass
    # train_page's own flat read: int(float(...)) of the epochs: line
    with open(p) as fh:
        lines = {ln.split(':', 1)[0]: ln.split(':', 1)[1] for ln in fh}
    if int(float(lines['epochs'])) != 12 or int(float(lines['stop_at'])) != 4:
        bad.append('train_page cannot read epochs / stop_at')
    hist = [{'epoch': e, 'train_loss': 0.5 / e, 'lr': 1e-3 * e / 3,
             'val_ba': 0.8, 'val_auc': 0.9} for e in (1, 2, 3)]
    rp = os.path.join(d, 'results.csv')
    TV.write_results(rp, hist, True)
    with open(rp) as fh:
        head = fh.readline().strip().split(',')
        rows = [ln for ln in fh.read().splitlines() if ln.strip()]
    if head != ['epoch', 'train_loss', 'lr', 'val_ba', 'val_auc'] or \
            len(rows) != 3 or rows[-1].split(',')[0] != '3':
        bad.append(f'results.csv: {head} {rows}')
    m = TV.metrics_of(hist, True)
    if set(m) != {'train_loss', 'val_ba', 'val_auc'}:
        bad.append(f'metrics {m}')
    if set(TV.metrics_of(hist, False)) != {'train_loss'}:
        bad.append('a final fit reports val metrics it never measured')
    return bad


class _FakeFwd:
    """p = mean of the crop: what the model would see, as a number."""
    batch = 8

    def __call__(self, arrs):
        import torch
        return torch.tensor([float(np.asarray(a, np.float64).mean()) / 255
                             for a in arrs])


def c_parity():
    bad = []
    d, rows = make_dataset(n_per=10, extra=False)
    items, _ = TV.load_items(d, 'pad050')
    y, tr, iv = TV.splits(items, False, 0)
    # an unreadable frame and a box gate_store never cuts, at the front
    items[tr[0]]['frame_path'] = os.path.join(d, 'gone.jpg')
    # a 1 px box in the corner: rect_pad has pixels for it, cut_crops'
    # MIN_SIDE drops it, so cut_vit never answers for it
    items[tr[1]]['box'] = [0.0, 0.0, 1.0, 1.0]
    picked = TV.parity_pick(items, tr, 12, 'pad050')
    idx = [i for i, _, _ in picked]
    if tr[0] in idx or tr[1] in idx:
        bad.append('a crop gate_store cannot re-cut was picked')
    if idx != [int(i) for i in tr if i not in (tr[0], tr[1])][:12]:
        bad.append('not the first training crops in training order')
    res = 448
    fwd, net = _FakeFwd(), _Net()
    arrs = [TV.decode_cached(open(items[i]['path'], 'rb').read(), res)
            for i in idx]
    p = TV.predict(fwd, net, arrs, res)
    doc = TV.parity_doc(items, picked, p, 'pad050', 32, True)
    if set(doc) != {'what', 'eval_batch', 'amp', 'items'} or \
            doc['eval_batch'] != 32 or doc['amp'] is not True:
        bad.append(f'parity.json top level {sorted(doc)}')
    if any(not REF_PARITY_ITEM_KEYS <= set(it) for it in doc['items']):
        bad.append('a parity item lacks the promoted file\'s keys')
    for (i, w, h), it in zip(picked, doc['items']):
        if it['crop_rect'] != list(ref_rect(items[i]['box'], w, h)):
            bad.append(f'{it["crop_file"]}: crop_rect {it["crop_rect"]}')
            break
    md = tempfile.mkdtemp(dir=TMP)
    with open(os.path.join(md, 'parity.json'), 'w') as fh:
        json.dump(doc, fh)
    vspec = {'kind': leash_vit.KIND, 'framing': 'pad050', 'frac': 0.5,
             'res': res}
    try:
        gap, n = leash_vit.parity_check(
            fwd, lambda f, b: gate_store.vit_cut_one(vspec, f, b), md,
            tol=1e-9)
        if n != len(picked):
            bad.append(f'parity_check scored {n} of {len(picked)}')
    except (OSError, ValueError) as e:
        bad.append(f'gate_store re-cutting the parity crops from the frames '
                   f'does not give back their p: {e}')
    return bad


def c_cli():
    bad = []
    try:
        tm = __import__('train_model')
        fields = [k for k, _t, _w in tm.VIT_FIELDS]
    except (ImportError, AttributeError) as e:
        return [f'train_model.VIT_FIELDS: {e}']
    mine = [k for k, _t, _d in TV.RECIPE]
    if sorted(fields) != sorted(mine):
        bad.append(f'train_model offers {sorted(set(fields) ^ set(mine))} '
                   f'that this trainer does not take, or back')
    params = {k: REF_RECIPE[k] for k in fields if k in REF_RECIPE}
    argv = ['--dataset', 'd', '--out', 'o', '--params-json',
            json.dumps(params, sort_keys=True), '--by', 'someone']
    a = TV.build_parser().parse_args(argv)
    got, problems = TV.resolve(json.loads(a.params_json), a.set)
    if problems or a.by != 'someone':
        bad.append(f'train_model\'s command line refused: {problems}')
    return bad


def c_refused_early():
    """A bad recipe leaves no --out behind: refused before anything."""
    bad = []
    d, _ = make_dataset(extra=False)
    out = os.path.join(TMP, 'never')
    for extra in (['--set', 'stop_at=13'], ['--params-json', '{"x": 1}'],
                  ['--smoke', '4', '--limit', '4']):
        r = subprocess.run([sys.executable, TRAINER, '--dataset', d, '--out',
                            out] + extra, capture_output=True, text=True,
                           timeout=120)
        if r.returncode == 0 or 'nothing was started' not in r.stderr + \
                r.stdout:
            bad.append(f'{extra}: rc {r.returncode} {r.stderr[-200:]}')
        if os.path.exists(out):
            bad.append(f'{extra}: --out was created')
            shutil.rmtree(out, ignore_errors=True)
    return bad


# ── the GPU smoke ───────────────────────────────────────────────────────────
def c_dataset_guards():
    """t16 what the trainer reads is the cut of this dataset, and holds
    none of what it reserved."""
    bad = []
    d, rows = make_dataset(extra=False)
    try:
        TV.load_items(d, 'pad050')
    except SystemExit as e:
        return [f'a good dataset refused: {e}']
    man = os.path.join(d, 'pad050', 'manifest.json')
    with open(man) as fh:
        good = json.load(fh)
    for what, doc, want in (
            ('no manifest', None, 'cannot be read'),
            ('another crops.jsonl', dict(good, crops_jsonl_sha256='0' * 64),
             'crops_jsonl_sha256'),
            ('pad100 under the name', dict(good, frac=1.0), 'frac'),
            ('another JPEG quality', dict(good, jpeg_q=90), 'jpeg_q'),
            ('another framing', dict(good, framing='ctx3x'), 'framing')):
        if doc is None:
            os.remove(man)
        else:
            with open(man, 'w') as fh:
                json.dump(doc, fh)
        no = _refused(TV.load_items, d, 'pad050', want=want)
        if no:
            bad.append(f'a pad050/ with {what}: {no}')
    with open(man, 'w') as fh:
        json.dump(good, fh)
    # crops.jsonl relabelled after the cut: its digest moved
    with open(os.path.join(d, 'crops.jsonl'), 'a') as fh:
        fh.write('\n')
    no = _refused(TV.load_items, d, 'pad050', want='crops_jsonl_sha256')
    if no:
        bad.append(f'crops.jsonl rewritten after the cut: {no}')
    stamp(d)
    # no reserves.json: refused, unless the build recorded --no-reserve
    os.remove(os.path.join(d, 'reserves.json'))
    no = _refused(TV.load_items, d, 'pad050', want='reserves.json')
    if no:
        bad.append(f'no reserves.json: {no}')
    with open(os.path.join(d, 'rebuild_manifest.json'), 'w') as fh:
        json.dump({'no_reserve': True}, fh)
    try:
        TV.load_items(d, 'pad050')
    except SystemExit as e:
        bad.append(f'a --no-reserve build refused: {e}')
    os.remove(os.path.join(d, 'rebuild_manifest.json'))
    # a train row whose image_id / a val row whose sequence is reserved
    tr = next(r for r in rows if r['split'] == 'train')
    va = next(r for r in rows if r['split'] == 'val')
    tr['image_id'], va['sequence'] = 'reserved_img', 'reserved_seq'
    with open(os.path.join(d, 'crops.jsonl'), 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')
    stamp(d)
    for res in ([{'image_ids': ['reserved_img'], 'sequences': []}],
                [{'image_ids': [], 'sequences': ['reserved_seq']}]):
        with open(os.path.join(d, 'reserves.json'), 'w') as fh:
            json.dump(res, fh)
        no = _refused(TV.load_items, d, 'pad050', want='holds out')
        if no:
            bad.append(f'a row reserved by {res}: {no}')
    return bad


def _fake_net(torch, n_blocks=24, dim=4, nreg=1, dropout=0.1):
    """leash_vit._make_net on a stand-in backbone shaped like DINOv3's for
    everything the trainer touches: .model.layer (the blocks), .norm,
    .config, and an output with last_hidden_state / pooler_output."""
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(dim, dim)
            self.ln = nn.LayerNorm(dim)

        def forward(self, h):
            return h + self.ln(self.fc(h))

    class Out:
        pass

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type('C', (), {'hidden_size': dim,
                                         'num_register_tokens': nreg})()
            self.model = nn.Module()
            self.model.layer = nn.ModuleList(Block() for _ in range(n_blocks))
            self.norm = nn.LayerNorm(dim)

        def forward(self, pixel_values):
            h = pixel_values
            for b in self.model.layer:
                h = b(h)
            h = self.norm(h)
            o = Out()
            o.last_hidden_state, o.pooler_output = h, h[:, 0]
            return o

    return leash_vit._make_net(torch, Backbone(), dropout)


def c_core():
    """t17 the optimiser groups, class weights, head init, loss and clip."""
    import copy
    import re
    try:
        import torch
    except ImportError:
        print('SKIP t17: no torch in this interpreter')
        return []
    bad = []
    a, _ = TV.resolve()
    torch.manual_seed(0)
    net = _fake_net(torch)
    leash_vit._freeze(net.backbone, a['unfreeze'])
    blocks = TV.blocks_of(net.backbone, a['unfreeze'])
    # the promoted fit's log.txt "lr groups:" line, tags / lr / wd
    ref = ('head=1.00e-03(wd 0.05), head/nd=1.00e-03(wd 0), '
           'norm/nd=2.00e-05(wd 0), block20=1.02e-05(wd 0.05), '
           'block20/nd=1.02e-05(wd 0), block21=1.28e-05(wd 0.05), '
           'block21/nd=1.28e-05(wd 0), block22=1.60e-05(wd 0.05), '
           'block22/nd=1.60e-05(wd 0), block23=2.00e-05(wd 0.05), '
           'block23/nd=2.00e-05(wd 0)')
    groups = TV.param_groups(net, blocks, a)
    got = ', '.join('%s=%.2e(wd %g)' % (g['tag'], g['base_lr'],
                                        g['weight_decay']) for g in groups)
    if got != ref:
        bad.append(f'lr groups {got} != the promoted fit\'s {ref}')
    for g in groups:
        nd = g['tag'].endswith('/nd')
        if any((p.ndim < 2) != nd for p in g['params']):
            bad.append(f'{g["tag"]}: weight decay on norm / bias tensors, '
                       f'or none on a weight')
        m = re.match(r'block(\d+)', g['tag'])
        if m and abs(g['base_lr'] - a['lr_backbone'] * a['layer_decay'] **
                     (23 - int(m.group(1)))) > 1e-15:
            bad.append(f'{g["tag"]}: lr {g["base_lr"]}')
    want = {id(p) for p in net.parameters() if p.requires_grad}
    have = [id(p) for g in groups for p in g['params']]
    if sorted(have) != sorted(want):
        bad.append('the groups do not hold every trainable tensor once')
    # class weights: n / (2 n_c), float32 labels as the fit has them
    ytr = np.array([1] * 1908 + [0] * 1836, np.float32)
    wpos, wneg, npos, nneg = TV.class_weights(ytr)
    if (round(float(wpos), 3), round(float(wneg), 3), int(npos),
            int(nneg)) != (0.981, 1.02, 1908, 1836):
        bad.append(f'class weights {wpos}, {wneg} ({npos}, {nneg}), not the '
                   f'promoted fit\'s 0.981 / 1.020')
    # the head init, against finetune.py's (same RNG draws, same order)
    torch.manual_seed(5)
    n1 = _fake_net(torch)
    TV.init_head(torch, n1)
    torch.manual_seed(5)
    n2 = _fake_net(torch)
    torch.nn.init.normal_(n2.head[2].weight, std=0.01)
    torch.nn.init.zeros_(n2.head[2].bias)
    if not (torch.equal(n1.head[2].weight, n2.head[2].weight) and
            torch.equal(n1.head[2].bias, n2.head[2].bias)):
        bad.append('the head is not initialised N(0, 0.01), bias 0')
    # one step's loss and clipped gradients == finetune.py's fwd_bwd
    torch.manual_seed(1)
    n1 = _fake_net(torch, dropout=0.0)
    leash_vit._freeze(n1.backbone, a['unfreeze'])
    n2 = copy.deepcopy(n1)
    x = torch.randn(6, 7, 4)
    yt = torch.tensor([1., 0., 1., 1., 0., 0.])
    clip = 1e-3
    tr1 = [p for p in n1.parameters() if p.requires_grad]
    tr2 = [p for p in n2.parameters() if p.requires_grad]
    loss1, gn1 = TV.loss_backward(torch, n1, tr1, x, yt, 0.7, 1.9, clip)
    w = yt * 0.7 + (1 - yt) * 1.9
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        logit = n2(x)
    loss2 = (w * torch.nn.functional.binary_cross_entropy_with_logits(
        logit.float(), yt, reduction='none')).mean()
    loss2.backward()
    gn2 = torch.nn.utils.clip_grad_norm_(tr2, clip)
    if loss1 != float(loss2.item()) or gn1 != float(gn2):
        bad.append(f'loss {loss1} / grad norm {gn1} != finetune.py\'s '
                   f'{float(loss2.item())} / {float(gn2)}')
    if not all(torch.equal(p.grad, q.grad) for p, q in zip(tr1, tr2)):
        bad.append('the clipped gradients are not finetune.py\'s')
    after = float(torch.norm(torch.stack([p.grad.norm() for p in tr1])))
    if gn1 > clip and after > clip * 1.01:
        bad.append(f'gradient norm {after} after a clip at {clip}')
    return bad


def c_progress_line():
    """t18 the PROGRESS line, read by the job bar's own parser."""
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        TV.progress(3, 10, 'epoch 1/4 loss 0.5000')
    jobs = _load_path('jobs_for_progress', os.path.join(
        REPO, 'tools', 'dashboard', 'jobs.py'))
    jobs.tail = lambda job_id, n=0: 'some log line\n' + buf.getvalue()
    got = jobs.progress('job')
    if got != {'done': 3, 'total': 10, 'what': 'epoch 1/4 loss 0.5000'}:
        return [f'jobs.progress() reads {got!r} off {buf.getvalue()!r}: the '
                f'page draws no bar']
    return []


def c_unchecked_parity():
    """t19 unreadable parity frames at the end fail the run, unless
    --allow-unchecked-parity."""
    bad = []
    no = TV.unchecked_parity_refusal('3 frames unreadable')
    if 'PARITY UNCHECKED' not in no or '--allow-unchecked-parity' not in no:
        bad.append(f'unreadable parity frames do not fail the run: {no!r}')
    if TV.unchecked_parity_refusal('x', allow=True):
        bad.append('--allow-unchecked-parity does not allow it')
    a = TV.build_parser().parse_args(['--dataset', 'd', '--out', 'o',
                                      '--allow-unchecked-parity'])
    if not a.allow_unchecked_parity:
        bad.append('--allow-unchecked-parity is not a flag')
    if 'allow_unchecked_parity' not in TV.RUNTIME_KEYS:
        bad.append('allow_unchecked_parity would be recorded as recipe')
    return bad


def gpu_skip():
    """'' or why the GPU checks cannot run here."""
    try:
        import torch
    except ImportError as e:
        return f'no torch in {sys.executable} ({e})'
    if importlib.util.find_spec('transformers') is None:
        return f'no transformers in {sys.executable}'
    if not torch.cuda.is_available():
        return 'no CUDA GPU'
    free, _ = torch.cuda.mem_get_info()
    if free < TV.MIN_FREE_GIB * 2 ** 30:
        return f'{free / 2 ** 30:.1f} GiB free on the GPU'
    return ''


def run_trainer(dataset, out, *extra, trainer=TRAINER, env=None):
    e = dict(os.environ)
    e.pop('LD_LIBRARY_PATH', None)
    e.update(env or {})
    return subprocess.run([sys.executable, trainer, '--dataset', dataset,
                           '--out', out] + list(extra), capture_output=True,
                          text=True, env=e, timeout=900)


def last_progress(stdout):
    """jobs.progress()'s reading of a job log."""
    last = None
    for line in stdout.splitlines():
        if line.startswith('PROGRESS '):
            bits = line.split(None, 3)
            if len(bits) >= 3:
                try:
                    last = (int(bits[1]), int(bits[2]))
                except ValueError:
                    pass
    return last


def smoke_outputs(out, r, holdout, n):
    """What a finished smoke run must have left. -> [problems]"""
    bad = []
    if r.returncode != 0:
        return [f'the smoke run failed (rc {r.returncode}): '
                f'{(r.stderr or r.stdout)[-600:]}']
    for f in ('config.json', 'trainable.pt', 'parity.json', 'selfcheck.npz',
              'summary.json', 'log.txt', 'args.yaml', 'results.csv',
              os.path.join('bundle', 'manifest.json')):
        if not os.path.isfile(os.path.join(out, f)):
            bad.append(f'no {f}')
    if bad:
        return bad
    cfg = json.load(open(os.path.join(out, 'config.json')))
    if not REF_CONFIG_KEYS <= set(cfg):
        bad.append(f'config.json lacks {sorted(REF_CONFIG_KEYS - set(cfg))}')
    if set(cfg.get('recipe') or {}) != REF_RECIPE_KEYS:
        bad.append('config.json recipe keys differ from the promoted model')
    try:
        leash_vit.read_config(out)
        bad.append('leash_vit.read_config accepted a smoke fit')
    except ValueError:
        pass
    pr = last_progress(r.stdout)
    if not pr or pr[0] != pr[1] or pr[1] < 1:
        bad.append(f'PROGRESS ends at {pr}')
    summ = json.load(open(os.path.join(out, 'summary.json')))
    if not (summ.get('reload_check') or {}).get('ok'):
        bad.append(f'reload check {summ.get("reload_check")}')
    if not (summ.get('frames_parity') or {}).get('ok'):
        bad.append(f'frames parity {summ.get("frames_parity")}')
    if summ.get('holdout') != ('val' if holdout else 'none'):
        bad.append(f'holdout recorded as {summ.get("holdout")}')
    if summ.get('n_train') != n:
        bad.append(f'n_train {summ.get("n_train")}, not {n}')
    man = json.load(open(os.path.join(out, 'bundle', 'manifest.json')))
    if man.get('error') or man.get('trainer') != 'vit' or \
            not man.get('metrics'):
        bad.append(f'bundle manifest {man.get("error")} {man.get("metrics")}')
    want = {'train_loss'} | ({'val_ba', 'val_auc'} if holdout else set())
    if set(man.get('metrics') or {}) != want:
        bad.append(f'bundle metrics {man.get("metrics")}')
    a = tm_read_args(os.path.join(out, 'args.yaml'))
    if (a.get('stop_at'), a.get('trainer'), a.get('framing')) != \
            ('1', 'vit', 'pad050'):
        bad.append(f'args.yaml {a}')
    with open(os.path.join(out, 'results.csv')) as fh:
        head = fh.readline().strip().split(',')
        rows = [ln for ln in fh.read().splitlines() if ln.strip()]
    if len(rows) != 1 or ('val_ba' in head) != holdout:
        bad.append(f'results.csv {head} {rows}')
    par = json.load(open(os.path.join(out, 'parity.json')))
    if any(not REF_PARITY_ITEM_KEYS <= set(it) for it in par['items']):
        bad.append('parity.json items lack the promoted file\'s keys')
    return bad


def tm_read_args(path):
    sys.path.insert(0, DETECT)
    return __import__('train_model')._read_args(path)


def load_and_parity(out):
    """leash_vit.load + parity_check from the frames, in THIS process --
    what gate_store run --vit-model does."""
    import torch
    net, cfg, dev = leash_vit.load(out, 'cuda', allow_smoke=True)
    fwd = leash_vit.Forward(net, cfg, dev)
    vspec = {'kind': leash_vit.KIND, 'framing': cfg['framing'],
             'frac': leash_vit.FRAMINGS[cfg['framing']], 'res': cfg['res']}
    try:
        gap, n = leash_vit.parity_check(
            fwd, lambda f, b: gate_store.vit_cut_one(vspec, f, b), out)
    finally:
        del net, fwd
        torch.cuda.empty_cache()
    return gap, n


def g_smoke(dataset=None, n=16):
    bad = []
    if dataset is None:
        dataset, _ = make_dataset(n_per=8)
    out = os.path.join(tempfile.mkdtemp(dir=TMP), 'run')
    r = run_trainer(dataset, out, '--smoke', str(n))
    bad += smoke_outputs(out, r, False, n)
    if bad:
        return bad
    try:
        gap, k = load_and_parity(out)
        if not k:
            bad.append('parity.json has no crops')
    except Exception as e:                # noqa: BLE001
        bad.append(f'load + parity_check from the frames: '
                   f'{type(e).__name__}: {e}')
    before = os.stat(os.path.join(out, 'trainable.pt')).st_mtime_ns
    r2 = run_trainer(dataset, out, '--smoke', str(n))
    if r2.returncode == 0 or 'not empty' not in r2.stderr:
        bad.append(f'a second run into the same --out: rc {r2.returncode}')
    if os.stat(os.path.join(out, 'trainable.pt')).st_mtime_ns != before:
        bad.append('a second run into the same --out changed it')
    shutil.rmtree(os.path.dirname(out), ignore_errors=True)
    return bad


def g_holdout():
    dataset, _ = make_dataset(n_per=8)
    out = os.path.join(tempfile.mkdtemp(dir=TMP), 'run')
    r = run_trainer(dataset, out, '--smoke', '12', '--holdout-val')
    bad = smoke_outputs(out, r, True, 12)
    shutil.rmtree(os.path.dirname(out), ignore_errors=True)
    return bad


def g_mutant_dropout():
    """The parity p made with the head's dropout on: the trainer's own
    reload check must stop the run."""
    src = SRC.replace('    net.eval()\n    if not len(arrs):',
                      '    if not len(arrs):')
    if src == SRC:
        raise AnchorGone('train_leash_vit: predict()\'s net.eval()')
    d = os.path.join(tempfile.mkdtemp(dir=TMP), 'tools', 'detect')
    os.makedirs(d)
    path = os.path.join(d, 'train_leash_vit.py')
    with open(path, 'w') as fh:
        fh.write(src)
    dataset, _ = make_dataset(n_per=8)
    out = os.path.join(TMP, 'mutant_run')
    pp = os.pathsep.join([DETECT, os.environ.get('PYTHONPATH', '')])
    r = run_trainer(dataset, out, '--smoke', '16', trainer=path,
                    env={'PYTHONPATH': pp})
    shutil.rmtree(out, ignore_errors=True)
    if r.returncode != 0 and 'RELOAD MISMATCH' in r.stderr + r.stdout:
        return ['the reload check stopped it']
    return []


# ── mutants: each guard broken in a copy of its source ─────────────────────
SRC = open(train_leash_vit.__file__).read()


class AnchorGone(Exception):
    pass


def _load(old, new):
    if SRC.count(old) != 1:
        raise AnchorGone(f'train_leash_vit: {old!r} found {SRC.count(old)} '
                         f'times')
    d = os.path.join(tempfile.mkdtemp(dir=TMP), 'tools', 'detect')
    os.makedirs(d)
    path = os.path.join(d, 'train_leash_vit.py')
    with open(path, 'w') as fh:
        fh.write(SRC.replace(old, new))
    spec = importlib.util.spec_from_file_location('tlv_mutant', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mutant(old, new, fn):
    def run():
        global TV
        mod = _load(old, new)
        saved = TV
        try:
            TV = mod
            return fn()
        finally:
            TV = saved
    return run


def file_mutant(old, new, fn):
    """A check that runs the trainer FILE (c_refused_early) gets a mutated
    file, run the same way, with tools/detect on the path for its imports."""
    def run():
        global TRAINER
        if SRC.count(old) != 1:
            raise AnchorGone(f'train_leash_vit: {old!r} found '
                             f'{SRC.count(old)} times')
        d = os.path.join(tempfile.mkdtemp(dir=TMP), 'tools', 'detect')
        os.makedirs(d)
        path = os.path.join(d, 'train_leash_vit.py')
        with open(path, 'w') as fh:
            fh.write(SRC.replace(old, new))
        saved, TRAINER = TRAINER, path
        pp = os.environ.get('PYTHONPATH')
        os.environ['PYTHONPATH'] = os.pathsep.join([DETECT, pp or ''])
        try:
            return fn()
        finally:
            TRAINER = saved
            if pp is None:
                os.environ.pop('PYTHONPATH', None)
            else:
                os.environ['PYTHONPATH'] = pp
    return run


CHECKS = [('t1 items: train/val rows, the fit\'s order, pad050 pixels',
           c_items),
          ('t1b the promoted dataset in this order == the fit\'s item list',
           c_items_promoted),
          ('t2 no pad050 / a missing crop refused, a recorded skip skipped',
           c_missing),
          ('t3 the recipe: decision_u4 defaults, typed, refusals', c_recipe),
          ('t4 recipe_of records the promoted model\'s keys', c_recipe_keys),
          ('t5 schedule: the promoted fit\'s lr per epoch', c_schedule),
          ('t6 final = train + val; holdout; --limit draws', c_splits),
          ('t7 seeds and augmentation == finetune.py', c_augment),
          ('t8 decode / letterbox / predict pixels and eval mode', c_pixels),
          ('t9 reload_gap', c_reload_gap),
          ('t10 under 8 GiB free GPU refused', c_gpu_guard),
          ('t11 --out refusals', c_out),
          ('t12 args.yaml / results.csv as the page reads them', c_records),
          ('t13 parity crops re-cut by gate_store give back their p',
           c_parity),
          ('t14 train_model\'s ViT command line is this trainer\'s', c_cli),
          ('t15 a bad recipe is refused before --out exists',
           c_refused_early),
          ('t16 pad050 must be this crops.jsonl\'s cut; reserves held out',
           c_dataset_guards),
          ('t17 optimiser groups, class weights, head init, loss, clip',
           c_core),
          ('t18 PROGRESS lines parse with jobs.progress()', c_progress_line),
          ('t19 unchecked parity frames fail the run', c_unchecked_parity)]

MUTANTS = [
    ('a pad050/ of another crops.jsonl taken',
     mutant('    no = framing_refusal(dataset, framing)\n    if no:',
            '    no = framing_refusal(dataset, framing)\n    if False:',
            c_dataset_guards)),
    ('no reserves.json read as nothing reserved',
     mutant("        if no_reserve:\n            return set(), set()\n"
            "        raise SystemExit('%s has no readable reserves.json",
            "        return set(), set()\n"
            "        raise SystemExit('%s has no readable reserves.json",
            c_dataset_guards)),
    ('reserved rows trained on',
     mutant('                leaked.append(uid)\n                continue\n',
            '                pass\n', c_dataset_guards)),
    ('B1 layer decay one block off',
     mutant("            a['lr_backbone'] * a['layer_decay'] ** (L - 1 - i),",
            "            a['lr_backbone'] * a['layer_decay'] ** (L - i),",
            c_core)),
    ('B4 weight decay on norm and bias tensors',
     mutant("        dec = [p for _n, p in named if p.requires_grad and "
            "p.ndim >= 2]",
            "        dec = [p for _n, p in named if p.requires_grad]", c_core)),
    ('B2 class weights swapped',
     mutant('    wpos, wneg = len(ytr) / (2 * npos), len(ytr) / (2 * nneg)',
            '    wpos, wneg = len(ytr) / (2 * nneg), len(ytr) / (2 * npos)',
            c_core)),
    ('B5 the head init dropped',
     mutant('    torch.nn.init.normal_(net.head[2].weight, std=0.01)',
            '    pass', c_core)),
    ('the loss unweighted',
     mutant('    w = yt * float(wpos) + (1 - yt) * float(wneg)\n    with',
            '    w = torch.ones_like(yt)\n    with', c_core)),
    ('B3 the gradient clip removed',
     mutant('    gn = torch.nn.utils.clip_grad_norm_(trainable, clip)',
            "    gn = torch.nn.utils.clip_grad_norm_(trainable, float('inf'))",
            c_core)),
    ('B6 PROGRESS written as done/total',
     mutant("    print('PROGRESS %d %d %s' % (done, total, what), flush=True)",
            "    print('PROGRESS %d/%d %s' % (done, total, what), flush=True)",
            c_progress_line)),
    ('unreadable parity frames only a warning again',
     mutant("    if allow:\n        return ''\n    return ('PARITY UNCHECKED",
            "    return ''\n    return ('PARITY UNCHECKED",
            c_unchecked_parity)),
    ('items ordered by uid alone',
     mutant("items.sort(key=lambda it: (it['split'], it['label'], it['uid']))",
            "items.sort(key=lambda it: it['uid'])", c_items)),
    ('test rows trained on',
     mutant("SPLITS = ('train', 'val')", "SPLITS = ('train', 'val', 'test')",
            c_items)),
    ('a missing crop skipped silently',
     mutant("            missing.append(it['path'])", '            pass',
            c_missing)),
    ('no check for the pad050 directory',
     mutant('    if not os.path.isdir(fdir):\n        raise',
            '    if False:\n        raise', c_missing)),
    ('stop_at defaulting to the whole schedule',
     mutant("    ('stop_at', int, 4),", "    ('stop_at', int, 12),",
            c_recipe)),
    ('unknown recipe keys accepted',
     mutant('        if key not in kinds:\n            bad.append(',
            '        if key not in kinds:\n            continue\n'
            '            bad.append(', c_recipe)),
    ('stop_at past the schedule accepted',
     mutant("    if not bad and out['stop_at'] > out['epochs']:",
            '    if False:', c_recipe)),
    ('stop_at recorded as recipe',
     mutant("'selfcheck_n', 'skip_if_done', 'stop_at', 'dataset',",
            "'selfcheck_n', 'skip_if_done', 'dataset',", c_recipe_keys)),
    ('the cosine over stop_at, not epochs',
     mutant("    total = a['epochs'] * spe", "    total = a['stop_at'] * spe",
            c_schedule)),
    ('the final fit on the train split only',
     mutant("        tr, iv = np.arange(len(items)), np.zeros(0, int)",
            "        tr = np.flatnonzero([it['split'] == 'train' for it in "
            "items])\n        iv = np.zeros(0, int)", c_splits)),
    ('another subsample seed',
     mutant('np.random.default_rng(12345)', 'np.random.default_rng(1234)',
            c_splits)),
    ('the CV fold tag in the seeds',
     mutant('TAG = 99', 'TAG = 0', c_augment)),
    ('the cap at res, not 1.15 x res',
     mutant("    cap = int(round(lv.CACHE_SCALE * res))\n    w, h = im.size",
            '    cap = res\n    w, h = im.size', c_pixels)),
    ('predict() re-encoding the crop as JPEG',
     mutant('roundtrip=False), arrs))', 'roundtrip=True), arrs))',
            c_pixels)),
    ('predict() leaving the net in train mode',
     mutant('    net.eval()\n    if not len(arrs):', '    if not len(arrs):',
            c_pixels)),
    ('reload flips inside tol ignored',
     mutant('    if d.max() > tol or flips:', '    if d.max() > tol:',
            c_reload_gap)),
    ('the GPU guard off',
     mutant('    if free >= need * 2 ** 30:', '    if True:',
            c_gpu_guard)),
    ('a non-empty --out accepted',
     mutant("                return '%s already exists and is not empty' "
            "% (out,)", '                pass', c_out)),
    ('a float written as YAML 1.1 reads a string',
     mutant("            r = m + '.0e' + e", '            pass', c_records)),
    ('results.csv without its header',
     mutant("        fh.write(','.join(cols) + '\\n')\n", '', c_records)),
    ('parity crops picked without gate_store\'s MIN_SIDE',
     mutant("        if not gs.cut_crops_rects(wh[0], wh[1], "
            "[(0,) + tuple(it['box'])]):\n            continue\n", '',
            c_parity)),
    ('parity crops whose frame is unreadable picked',
     mutant('        if not wh:\n            continue\n',
            '        if not wh:\n            wh = (9999, 9999)\n', c_parity)),
    ('parity.json box written as the crop rectangle',
     mutant("        rows.append({'frame_path': it['frame_path'], "
            "'box': it['box'],",
            "        rows.append({'frame_path': it['frame_path'], "
            "'box': list(lv.rect_pad(it['box'], w, h, 0.5)),", c_parity)),
    ('the recipe check after --out is made',
     file_mutant("    if bad:\n        for line in bad:\n            print('refused: "
            "' + line, file=sys.stderr)\n        raise SystemExit('nothing "
            "was started')\n",
            "    os.makedirs(os.path.abspath(a.out), exist_ok=True)\n"
            "    if bad:\n        for line in bad:\n            print("
            "'refused: ' + line, file=sys.stderr)\n        raise SystemExit("
            "'nothing was started')\n", c_refused_early)),
]


def main():
    real = None
    if '--dataset' in sys.argv:
        real = sys.argv[sys.argv.index('--dataset') + 1]
    try:
        for name, fn in CHECKS:
            try:
                got = fn()
            except Exception as e:   # noqa: BLE001
                got = [f'threw {type(e).__name__}: {e}']
            check(name, not got, '; '.join(got[:4]))
        skip = gpu_skip()
        gpu = [('g1 GPU smoke: loads, parity from the frames, records',
                g_smoke), ('g2 GPU smoke --holdout-val', g_holdout)]
        if real:
            gpu.append((f'g1r GPU smoke on {real}',
                        lambda: g_smoke(real, 24)))
        for name, fn in gpu:
            if skip:
                print(f'SKIP {name}: {skip}')
                continue
            try:
                got = fn()
            except Exception as e:   # noqa: BLE001
                got = [f'threw {type(e).__name__}: {e}']
            check(name, not got, '; '.join(got[:4]))
        for name, fn in MUTANTS:
            try:
                got = fn()
            except AnchorGone as e:
                check(f'mutant: {name}', False,
                      f'its source text is gone ({e}) -- update the mutant')
                continue
            except Exception as e:   # noqa: BLE001
                got = [f'threw {type(e).__name__}']
            check(f'mutant: {name}', bool(got),
                  '' if got else 'the check still passes -- it proves nothing')
        name = 'the parity p made with the head\'s dropout on (GPU)'
        if skip:
            print(f'SKIP mutant: {name}: {skip}')
        else:
            try:
                got = g_mutant_dropout()
            except AnchorGone as e:
                check(f'mutant: {name}', False,
                      f'its source text is gone ({e}) -- update the mutant')
            else:
                check(f'mutant: {name}', bool(got),
                      '' if got else 'the trainer saved a model whose reload '
                                     'does not reproduce it')
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    if FAILS:
        print(f'{len(FAILS)} failed')
        return 1
    print(f'the ViT leash trainer trains the promoted recipe and leaves a '
          f'model production loads and checks ({len(CHECKS)} checks, '
          f'{len(MUTANTS) + (0 if skip else 1)} mutants caught'
          f'{"; GPU checks SKIPPED: " + skip if skip else ""})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
