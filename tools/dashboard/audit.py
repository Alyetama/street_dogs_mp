#!/usr/bin/env python3
"""The false-negative audit: sampling, crop cutting, and the verdict ledger.

Serving side of tools/detect/fn_audit.py. The pool is built once by that
script; everything here is per-request.

THE TILE THE PERSON SEES IS FRAMED THE WAY THE MODEL SAW IT. The thumbnail in
crops/ is cut in the pool's own view_frame (fn_audit.VIEW_FRAMES): 'pad012'
is gate_store.cut_crops' framing (PAD_FRAC and PAD_PX, imported from the
runner rather than copied), 'pad050' is the DINOv3 leash model's
(leash_vit.rect_pad at half the long side). A crop framed even slightly
differently is a different picture, and the exercise would be measuring a
model that never ran. full/ and edited/ are NOT the model's view: they are
cut_crops framing for every stage and generation, because crop_sources reuses
them as production crops and re-cuts a sample with cut_crops to prove it
(framing_check_audit) -- a pad050 full/ would fail every rebuild.

A PAGE IS A DRAW, AND A DRAW IS KEPT. "Never show the same box twice" and
"let me page back to the one I skipped" are the same requirement seen from two
sides: each draw is written to the audit dir's pages/, so paging back re-reads
a page instead of re-rolling it, and every box ever drawn is excluded from
every later draw whether it was judged or not.

ONE GENERATION PER REQUEST. A key is '<image_id>#<det_idx>', and det_idx
numbers a different box in every detector generation -- of the gen-1 gate
verdict keys, three in four exist in the gen-2 store and most of those are
another box. So every function here takes an fn_audit.AuditCtx, resolved once
per request by the route, and reads and writes only through ctx.P: the pool,
ledger, pages, crops and dataset of that one (stage, generation). Every row
written carries `gen` and `pool`; a verdict is accepted only for a key on one
of that generation's pages, a redraw only against the box_sig of that
generation's pool box. A frozen generation (not the live store's) takes no
new pages; its answers can still be changed.
"""

import glob
import json
import os
import random
import re
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 2026 drive reorganization: cells moved to new drives (tools/photo_moves.py)
if os.path.join(REPO, 'tools') not in sys.path:
    sys.path.append(os.path.join(REPO, 'tools'))
import photo_moves  # noqa: E402
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
import fn_audit as fa                                          # noqa: E402
import work_strip                                              # noqa: E402

DEFAULT_STAGE = fa.DEFAULT_STAGE
STAGES = fa.STAGES
# fn_audit owns the spelling, the same way it owns the stages: one word for
# the annotator of a row written before accounts existed, imported rather
# than repeated here.
AUTHOR_FIELD = fa.AUTHOR_FIELD
LEGACY_AUTHOR = fa.LEGACY_AUTHOR
# An annotation nobody can be named for. The gate (dashboard.py's _gate)
# answers every request before a route is matched, so a verdict POST that
# reaches here is signed in by construction and a missing annotator is a
# PROGRAMMING error -- a route that forgot to pass the session -- not a state
# a reviewer can get into. It is refused rather than recorded: these ledgers
# are append-only, nothing can take a line back out, and a row written with
# no author would read as the admin's forever. A refused write is one visible
# failure at the first click; a forged one is a fact about a person.
NO_AUTHOR = 'no annotator — this write was not made by a signed-in account'
# What a tab opened against another pool is told. Its page, crops and keys are
# that pool's, and a key names another box here -- so nothing it sends is
# written, and the only cure is the page this pool serves.
STALE_PAGE = 'this page is out of date (another audit pool) — reload it'


class Refused(Exception):
    """A request this generation's audit will not carry out, said so rather
    than half-done: a draw on a frozen generation or a moved model, a dataset
    dir that belongs to another pool. The route answers `status` with the
    message; nothing has been written when it is raised."""
    status = 409


# Paths are resolved ONCE per request, never held in module state: one process
# serves both audits of every generation and two requests can be in flight at
# once, so a global "current stage" would have one page writing into the
# other's ledger -- and a function re-resolved at every step could straddle
# two generations inside one request. So the route builds an fn_audit.AuditCtx
# and every function here reads ctx.P, never fa.paths.
#
# (There was a `P(stage)` here that called fa.paths per use, because binding
# the function object once let a test's redirected fa.paths miss this module
# and write seventeen fixture pages into the live audit. A ctx carries the
# paths it was built with, which closes that the other way round: what a
# test or a route resolved is exactly what gets written.)
#
# Two locks per (stage, generation), because they guard two different things
# and one of them is slow. A draw holds its lock across the sample and the
# page write; cutting the crops -- seconds, or twenty of them off cold drives
# -- happens between them with nothing held. Sharing one lock meant every
# verdict recorded while the next page was being cut waited for the cutting
# to finish, which is exactly when someone is judging. Per generation because
# each generation is its own ledger and drawn log.
_LOCKS = {}
_LOCKS_LOCK = threading.Lock()


def _locks(ctx):
    k = (ctx.stage, ctx.gen)
    with _LOCKS_LOCK:
        if k not in _LOCKS:
            _LOCKS[k] = (threading.Lock(), threading.Lock())
        return _LOCKS[k]


def _row_tags(ctx, d, where):
    """Raise fa.GenError unless ledger/log row `d` is this ctx's generation
    and pool: an untagged row is gen 1 (and only gen 1 may hold one), and a
    gen-1 row may carry no pool or G1_POOL_ID."""
    tag = d.get(fa.GEN_FIELD)
    if ctx.gen >= 2 and tag is None:
        raise fa.GenError(f'{where}: a row with no {fa.GEN_FIELD} in the '
                          f'gen-{ctx.gen} audit')
    if fa.gen_of(tag) != ctx.gen:
        raise fa.GenError(f'{where}: a {fa.GEN_FIELD} {tag!r} row in the '
                          f'gen-{ctx.gen} audit')
    got = d.get(fa.POOL_FIELD)
    if (ctx.gen >= 2 or got is not None) and got != ctx.pool_id:
        raise fa.GenError(f'{where}: a row of pool {got!r} in the audit of '
                          f'pool {ctx.pool_id}')


# from the runner, never copied -- see the module docstring
try:
    import gate_store
    PAD_FRAC, PAD_PX, MIN_SIDE = (gate_store.PAD_FRAC, gate_store.PAD_PX,
                                  gate_store.MIN_SIDE)
except Exception:                       # pragma: no cover - runner is present
    PAD_FRAC, PAD_PX, MIN_SIDE = 0.12, 4, 8

CROP_PX = 320          # bigger than the model's 224: a person needs to see it


def _roots(ctx):
    """Drive label -> grid root for this generation's pool.

    A gen >= 2 pool recorded the roots its plan named when it was built
    (pool.json `roots`): its drive/cell columns are that plan's, so the
    frames are found where its sweep read them, whatever a later plan says.
    Gen 1 recorded none, and reads the gate's plan as it always has -- the
    roots are the same six drives in every plan so far.

    The plan carries them because the runner could not look them up itself.
    Same reason applies here in reverse -- this runs inside the dashboard, so
    it could ask directly, but reading the plan means the audit cuts from
    exactly the roots the sweep read.
    """
    if ctx.gen >= 2:
        return dict(ctx.meta.get('roots') or {})
    try:
        with open(os.path.join(REPO, 'data', 'gate', 'plan.json')) as fh:
            got = json.load(fh).get('roots') or {}
    except (OSError, ValueError):
        got = {}
    if got:
        return got
    import dashboard as dash
    return dash._grid_roots()


def pool_ready(ctx):
    return os.path.exists(ctx.P['pool'])


def _drawn_keys(ctx):
    """Every box ever put in front of anyone in this generation's audit,
    judged or not.

    Two sources, because either alone can be incomplete: the draw log is what
    was shown, and the verdict ledger is what was answered. A box can be
    answered without the draw log surviving -- the gen-1 pool was rebuilt
    once and the log went with it -- and an answered box is seen by
    definition, so it must never come back round.

    A row of another generation or pool in either file raises fa.GenError:
    these two files are this pool's alone, and a foreign key would retire --
    or worse, hide -- a box it does not name here.
    """
    keys, seqs = set(), set()
    pp = ctx.P
    for path in (pp['drawn'], pp['verdicts']):
        try:
            with open(path) as fh:
                for n, line in enumerate(fh, 1):
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(d, dict):
                        continue
                    if d.get('key') or d.get('seq'):
                        _row_tags(ctx, d, f'{path}:{n}')
                    if d.get('key'):
                        keys.add(d['key'])
                    if d.get('seq'):
                        seqs.add(d['seq'])
        except OSError:
            pass
    return keys, seqs


def band_list(band, stage=DEFAULT_STAGE):
    """Whatever the caller asked for, as a list of band indices."""
    n = len(fa.BANDS)
    if band is None or band == 'all':
        return list(range(n))
    if band == 'rejected':
        return [i for i in range(n) if fa.BANDS[i][0] < fa.THRESHOLD]
    if band == 'kept':
        return [i for i in range(n) if fa.BANDS[i][0] >= fa.THRESHOLD]
    try:
        i = int(band)
    except (TypeError, ValueError):
        return list(range(n))
    return [i] if 0 <= i < n else list(range(n))


def sample(ctx, n=25, band=None, seed=None):
    """A page of candidates from ctx's pool: stratified by band, one box per
    sequence, none ever drawn before.

    One box per sequence is the load-bearing part. Mapillary frames come a
    second apart down one road, so a sequence's boxes are the same handful of
    objects photographed repeatedly -- scoring twenty of them would state a
    confidence twenty independent samples would earn and these do not.

    `band` may carry a draw mode -- 'rejected~least' and friends. 'least'
    takes the scores nearest the threshold, where the model could barely
    decide; 'most' takes the far ends of whichever side is asked for, its
    surest calls. Both replace the even spread with a deterministic walk:
    one distance from the threshold, ordered, and because every draw retires
    its sequences the next page picks up where this one stopped. Everything
    else -- one per sequence, never twice -- holds exactly as for a spread.
    """
    import duckdb
    sel, mode = band_mode(band)
    keys, seqs = _drawn_keys(ctx)
    pool = fa._q(ctx.P['pool'])
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order=false")
    con.execute("CREATE TEMP TABLE seen_seq(seq VARCHAR)")
    if seqs:
        con.executemany("INSERT INTO seen_seq VALUES (?)",
                        [(s,) for s in seqs])
    # A band can be one band, or a side of the threshold. False negatives --
    # the whole reason to run this -- only exist where the gate said no, so
    # "rejected" is a first-class choice and the page's default rather than
    # something to be assembled by picking five bands one at a time.
    bands = band_list(sel, ctx.stage)
    # Evenly over the bands asked for, with the remainder going to the ones
    # NEAREST the threshold -- that is where a wrong answer is most likely to
    # be found, and flooring instead quietly dropped four crops off every
    # page of twenty-four.
    base, extra = divmod(n, max(1, len(bands)))
    quota = {b: base + (1 if i >= len(bands) - extra else 0)
             for i, b in enumerate(bands)}
    per = max(quota.values()) if quota else 1
    salt = str(seed if seed is not None else random.getrandbits(48))
    if mode:
        # One ordering serves every selection: distance from the threshold,
        # walked inward for 'least' and outward for 'most'. The sequence's
        # own representative is picked by the same order, so a sequence
        # holding a 0.49 is not offered through its 0.02 on a least-confident
        # walk. Ranked WITHIN each side of the threshold and interleaved,
        # because on 'all' the ends are millions of boxes at 0.0 against a
        # few hundred thousand at 1.0 -- both exactly 0.5 away, and that tie
        # broken at random is a page entirely of the crowded end. With one
        # side asked for the partition is constant and changes nothing.
        away = f"abs(p_dog - {fa.THRESHOLD})"
        direction = 'ASC' if mode == 'least' else 'DESC'
        # Twice what is wanted, with the Python cap below taking the first n
        # that survive. The ANTI JOIN only knows sequences, so a ledger row
        # carrying a key and no seq -- the shape a rebuilt pool left behind
        # once already -- is dropped by the key filter afterwards, and at
        # LIMIT n that quietly shortened the page: 25 asked for, 24 served,
        # 'dropped' reported as 0. The spread branch over-draws for exactly
        # this reason.
        rows = con.execute(f"""
            WITH fresh AS (
                SELECT p.* FROM read_parquet('{pool}') p
                ANTI JOIN seen_seq s ON s.seq = p.seq
                WHERE p.band IN ({','.join(str(int(b)) for b in bands)})
            ), one_per_seq AS (
                SELECT * FROM (
                    SELECT *, row_number() OVER (
                        PARTITION BY seq
                        ORDER BY {away} {direction}, hash(image_id || ? )) rn
                    FROM fresh) WHERE rn = 1
            )
            SELECT band, image_id, det_idx, p_dog, x1, y1, x2, y2,
                   cell, drive, seq, conf
            FROM (SELECT *, row_number() OVER (
                      PARTITION BY (p_dog >= {fa.THRESHOLD})
                      ORDER BY {away} {direction}, hash(seq || ? )) sn
                  FROM one_per_seq)
            ORDER BY sn, {away} {direction}
            LIMIT {int(n) * 2}
        """, [salt, salt]).fetchall()
    else:
        rows = con.execute(f"""
            WITH fresh AS (
                SELECT p.* FROM read_parquet('{pool}') p
                ANTI JOIN seen_seq s ON s.seq = p.seq
                WHERE p.band IN ({','.join(str(int(b)) for b in bands)})
            ), one_per_seq AS (
                SELECT * FROM (
                    SELECT *, row_number() OVER (
                        PARTITION BY seq ORDER BY hash(image_id || ? )) rn
                    FROM fresh) WHERE rn = 1
            )
            SELECT band, image_id, det_idx, p_dog, x1, y1, x2, y2,
                   cell, drive, seq, conf
            FROM (SELECT *, row_number() OVER (
                      PARTITION BY band ORDER BY hash(seq || ? )) bn
                  FROM one_per_seq)
            WHERE bn <= {int(per)}
            ORDER BY band, bn
        """, [salt, salt]).fetchall()
    con.close()
    cols = ('band', 'image_id', 'det_idx', 'p_dog', 'x1', 'y1', 'x2', 'y2',
            'cell', 'drive', 'seq', 'conf')
    out, taken = [], {}
    for r in rows:
        d = dict(zip(cols, r))
        d['key'] = f"{d['image_id']}#{d['det_idx']}"
        if d['key'] in keys:
            continue
        if mode is None:
            b = int(d['band'])
            if taken.get(b, 0) >= quota.get(b, 0):
                continue                 # the SQL drew `per`; keep this band's
            taken[b] = taken.get(b, 0) + 1
        elif len(out) >= n:
            break                        # ordered walk: the SQL already capped
        d['p_dog'] = float(d['p_dog'])
        d['conf'] = float(d['conf'])
        out.append(d)
    return out


def _cut_rect(w, h, box):
    """gate_store.cut_crops' rectangle for `box` on a w x h frame, or None
    when its MIN_SIDE rule skips the box -- the same arithmetic, so a crop
    here is byte for byte the runner's cut."""
    x1, y1, x2, y2 = (int(v) for v in box)
    pad = int(PAD_FRAC * max(x2 - x1, y2 - y1)) + PAD_PX
    a, b = max(0, x1 - pad), max(0, y1 - pad)
    c, d = min(w, x2 + pad), min(h, y2 + pad)
    if c - a < MIN_SIDE or d - b < MIN_SIDE:
        return None
    return a, b, c, d


def _view_rect(view_frame, w, h, box):
    """The rectangle the pool's MODEL judged `box` in, or None.

    'pad012' is cut_crops' own rectangle. 'pad050' (and any other leash_vit
    framing) is gate_store.cut_vit's: the box must first survive cut_crops'
    MIN_SIDE rule -- both models answer for one set of boxes -- and is then
    grown by leash_vit.rect_pad. A framing neither knows is None: a tile this
    page cannot frame the way its model saw it is not shown at all."""
    rect = _cut_rect(w, h, box)
    if rect is None or view_frame == 'pad012':
        return rect
    try:
        import leash_vit
        frac = leash_vit.FRAMINGS[view_frame]
    except (ImportError, KeyError):
        return None
    a, b, c, d = leash_vit.rect_pad(box, w, h, frac)
    return (a, b, c, d) if c > a and d > b else None


def _cut_one(cand, roots, ctx, into=None, force=False):
    """Cut one crop to disk. Returns True if the file is there afterwards.

    Two pictures, framed for two readers. full/ (and edited/) is the training
    crop -- cut_crops framing, pad012, for every stage and generation, since
    crop_sources hands it on as a production crop and re-cuts a sample with
    cut_crops to prove it. crops/ (and edited_thumbs/) is the TILE, cut in
    the pool's view_frame: what the person is asked about is the picture the
    model was asked about, which for the gen-2 leash model is pad050.

    `into='edited'` writes the redrawn box into the corrected directories:
    that path exists so a hand-drawn box can be re-cut without disturbing
    full/, which is the picture the model was actually given.
    """
    from PIL import Image
    pp = ctx.P
    view = ctx.meta.get('view_frame') or 'pad012'
    name = cand['key'].replace('#', '_') + '.jpg'
    if into == 'edited':
        os.makedirs(pp['edited'], exist_ok=True)
        os.makedirs(pp['edited_thumbs'], exist_ok=True)
    # A redraw writes its own thumbnail rather than over the model's. The
    # tile shows the redrawn one -- you drew it, you should see it -- and
    # crops/ still holds the picture the model was given, which is what makes
    # the measurement re-checkable afterwards.
    dst = (os.path.join(pp['edited_thumbs'], name) if into == 'edited'
           else os.path.join(pp['crops'], name))
    # Safe to trust a file that is already there: a gen >= 2 dir started
    # empty (build refuses any other), and gen 1 is the dir its pool was cut
    # into, so every file in it was cut from this pool's boxes.
    if os.path.exists(dst) and not force:
        return True
    root = photo_moves.root_for(roots, cand['drive'], cand['cell'])
    if not root:
        return False
    src = os.path.join(root, cand['cell'], 'ground_animal_images',
                       f"{cand['image_id']}.jpg")
    try:
        im = Image.open(src)
        im.load()
        if im.mode != 'RGB':
            im = im.convert('RGB')
    except Exception:
        return False
    try:
        w, h = im.size
        box = (cand['x1'], cand['y1'], cand['x2'], cand['y2'])
        rect = _cut_rect(w, h, box)
        tile = _view_rect(view, w, h, box)
        if rect is None or tile is None:
            return False
        crop = im.crop(rect)
        # full resolution first: this is the one a future dataset uses, and
        # thumbnail() resizes in place
        base = pp['edited'] if into == 'edited' else pp['full']
        os.makedirs(base, exist_ok=True)
        fdst = os.path.join(base, name)
        ftmp = fdst + '.tmp'
        crop.save(ftmp, 'JPEG', quality=95)
        os.replace(ftmp, fdst)
        if tile != rect:
            crop = im.crop(tile)
        crop.thumbnail((CROP_PX, CROP_PX), Image.LANCZOS)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.tmp'
        crop.save(tmp, 'JPEG', quality=88)
        os.replace(tmp, dst)
        return True
    except Exception:
        return False
    finally:
        im.close()


def materialise(ctx, cands, workers=8):
    """Cut every crop on a page, in parallel.

    Decoding one 8000x4000 frame is ~116 ms and each candidate is a different
    frame by construction, so a page of 24 is 2.8 seconds serial and a third
    of a second spread over the decoders. Pillow drops the GIL inside decode,
    so threads are enough and there is no process pool to pay for.
    """
    from concurrent.futures import ThreadPoolExecutor
    roots = _roots(ctx)
    os.makedirs(ctx.P['crops'], exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        ok = list(ex.map(lambda c: _cut_one(c, roots, ctx), cands))
    return [c for c, good in zip(cands, ok) if good]


def _pool_row(key, ctx):
    """One box out of ctx's pool, by key, with the geometry to cut it."""
    iid, _, di = str(key).replace('#', '_').rpartition('_')
    if not iid or not di.isdigit():
        return None
    try:
        import duckdb
        con = duckdb.connect()
        try:
            row = con.execute(
                f"""SELECT band, image_id, det_idx, p_dog, x1, y1, x2, y2,
                           cell, drive, seq, conf
                    FROM read_parquet('{fa._q(ctx.P['pool'])}')
                    WHERE image_id = ? AND det_idx = ?""",
                [iid, int(di)]).fetchone()
        finally:
            con.close()
    except Exception:
        return None
    if not row:
        return None
    cols = ('band', 'image_id', 'det_idx', 'p_dog', 'x1', 'y1', 'x2', 'y2',
            'cell', 'drive', 'seq', 'conf')
    d = dict(zip(cols, row))
    d['key'] = f"{d['image_id']}#{d['det_idx']}"
    return d


# ── correcting a box ────────────────────────────────────────────────────────
# The project already has one place for hand-drawn boxes -- the review page
# writes them and harvest_flagged.py reads them -- so a correction made here
# lands in the same file, keyed the same way, and every consumer gets it.
BOX_FILE = os.path.join(REPO, 'data', 'box_corrections', 'boxes.jsonl')
_BOX_LOCK = threading.Lock()
# How much of the frame to show around the box while editing. A box is a dog
# in a street; you cannot tell whether it is framed right without seeing what
# is next to it, and you cannot drag an edge that is off-screen.
VIEW_PAD = 2.2
VIEW_MAX = 1100


def _box_sig(cand):
    """The pool's own box for a key, as the editor round-trips it: frame
    pixels, rounded to 0.1. frame_view hands it out with the picture and
    save_correction takes a redraw only when the same value comes back -- so
    a box drawn over one generation's frame can never be saved against
    another's det_idx of the same key, which names a different box."""
    return [round(float(cand[k]), 1) for k in ('x1', 'y1', 'x2', 'y2')]


def _sig_of(v):
    """A posted box_sig as four floats at 0.1, or None for anything else."""
    try:
        got = [round(float(x), 1) for x in v]
    except (TypeError, ValueError):
        return None
    return got if len(got) == 4 else None


def corrections(ctx):
    """{(image_id, det_idx): (x1, y1, x2, y2, saved_at, by)} -- last wins.

    THIS stage's redraws of THIS pool only: rows whose crop is
    'audit:<stage>' (as crop_sources.read_audit_corrections reads them),
    whose `gen` is ctx's (an untagged row is gen 1) and whose `pool` is
    ctx's pool -- required for gen >= 2, and for gen 1 either absent or
    G1_POOL_ID. The file is shared with the review page, the other audit and
    every generation of both, under the same (image_id, det_idx) key: read
    whole, a review-page redraw or the leash audit's leash-inclusive box
    showed on a gate tile as this audit's correction, and a gen-1 redraw
    would sit on a gen-2 pool's det_idx -- which names another box.

    The timestamp is carried because the tile has to be able to ASK for the
    redrawn crop. Crops are served with a day of browser cache, so without a
    version on the URL a redraw showed until the page was reloaded and then
    silently reverted to the cut it replaced.

    The author is carried through fa.author_of, so a box drawn before there
    were accounts reads as the admin here rather than as None.
    """
    want, gen, pool = f"audit:{ctx.stage}", ctx.gen, ctx.pool_id
    out = {}
    try:
        with open(BOX_FILE) as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(d, dict) or d.get('image_id') is None:
                    continue
                if d.get('crop') != want or \
                        fa.gen_of(d.get(fa.GEN_FIELD)) != gen:
                    continue
                rp = d.get(fa.POOL_FIELD)
                if (gen >= 2 or rp is not None) and rp != pool:
                    continue
                try:
                    out[(str(d['image_id']), int(d.get('det_idx') or 0))] = (
                        float(d['x1']), float(d['y1']),
                        float(d['x2']), float(d['y2']),
                        int(d.get('saved_at') or 0),
                        fa.author_of(d.get(AUTHOR_FIELD)))
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        pass
    return out


def _same_pool(ctx):
    """None when ctx's pool is still the one on disk, else why not.

    Re-read at the moment of writing: a ctx is resolved when the request
    starts, and a pool.json that has since been damaged or replaced (or a
    gen >= 2 parquet that is no longer the file it describes) is a pool
    nothing more may be written against."""
    try:
        now = fa.pool_meta(ctx.stage, ctx.gen)
    except (fa.PoolIdentityError, ValueError) as e:
        return f'{e} -- nothing saved'
    if now.get('pool_id') != ctx.pool_id:
        return (f"the gen-{ctx.gen} pool is now {now.get('pool_id')!r}, not "
                f"{ctx.pool_id!r} -- nothing saved; reload")
    return None


def save_correction(key, box, ctx, pool=None, box_sig=None, by=None):
    """Record a hand-drawn box and re-cut the crop a future model trains on.

    It does NOT touch what the audit measured. The verdict on this box is a
    verdict about the picture the model was given, and the score it gave is
    the same score whatever anyone redraws afterwards. A correction says only
    "if you train on this crop, train on this framing" -- so the model's cut
    stays in full/ and the corrected one is written beside it.

    `pool` and `box_sig` are what the page was showing: the pool id it was
    served with, and the box_sig frame_view gave out with the frame the box
    was drawn on. Both must be ctx's -- a redraw drawn over another
    generation's frame is in that frame's coordinates and of that
    generation's box, and saving it here would put it on another box under
    the same key (_box_sig). The key must also be on one of this
    generation's pages (_page_index), as for a verdict: a redraw becomes a
    detector training box (build_dogdet_v3.corrections), and a box nobody
    was shown is nobody's to redraw -- the frame route serves any pool key,
    so a box_sig alone does not prove the box was ever put in front of
    anyone. On the frozen gen 1 that is also what keeps a redraw to "a key
    already on a gen-1 page". Refusals that a reload cures carry status 409.

    The ledger is read BEFORE anything is written: a row of another
    generation or pool in it is a 409 with nothing saved, rather than an
    error after the redraw had already landed and been cut.
    """
    if pool != ctx.pool_id:
        return {'ok': False, 'msg': STALE_PAGE, 'status': 409}
    cand = _pool_row(key, ctx)
    if not cand:
        return {'ok': False, 'msg': 'not a box in this pool'}
    if cand['key'] not in _page_index(ctx):
        return {'ok': False, 'status': 409,
                'msg': f"{cand['key']!r} is on no page of the gen-{ctx.gen} "
                       f"{fa.spec(ctx.stage)['title']} audit — nothing "
                       f"saved"}
    # geometry drawn by hand is an annotation like any other, and the same
    # rule applies to it: no annotator, no line. See NO_AUTHOR.
    if not by:
        return {'ok': False, 'msg': NO_AUTHOR}
    if _sig_of(box_sig) != _box_sig(cand):
        return {'ok': False, 'status': 409,
                'msg': 'that box was drawn on another pool’s frame '
                       '(box_sig does not match) — reload the page; '
                       'nothing saved'}
    try:
        x1, y1, x2, y2 = (float(box[0]), float(box[1]),
                          float(box[2]), float(box[3]))
    except (TypeError, ValueError, IndexError):
        return {'ok': False, 'msg': 'malformed box'}
    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
        return {'ok': False, 'msg': f'a box under {MIN_SIDE}px is not a box'}
    # The detector's own box, untouched, is nobody's geometry. Written here
    # it reads to every consumer as "a person framed this", which is how
    # twelve unmoved editors became corrections in Oct 2026. It is still
    # taken when a correction is already on record: there, writing the
    # model's box back is how a reviewer withdraws their redraw (last write
    # wins), and refusing it would leave the withdrawn box in force.
    same = all(round(v, 2) == round(float(cand[k]), 2)
               for v, k in zip((x1, y1, x2, y2), ('x1', 'y1', 'x2', 'y2')))
    if same and (str(cand['image_id']),
                 int(cand['det_idx'])) not in corrections(ctx):
        return {'ok': False,
                'msg': "that is the model's own box, unchanged -- nothing "
                       "to save"}
    # the pool's generation and identity: cand's det_idx is that pool's, and
    # the file is shared with every other page and generation
    rec = {'crop': f"audit:{ctx.stage}", 'image_id': str(cand['image_id']),
           'det_idx': int(cand['det_idx']),
           'x1': round(x1, 2), 'y1': round(y1, 2),
           'x2': round(x2, 2), 'y2': round(y2, 2),
           'saved_at': int(time.time()), AUTHOR_FIELD: str(by),
           fa.GEN_FIELD: ctx.gen, fa.POOL_FIELD: ctx.pool_id}
    # what this box was answered, if anything -- read now, so a ledger that
    # holds a foreign row (or a pool replaced since this request began)
    # stops the redraw before it is written
    try:
        seen = {v['key']: v.get('verdict')
                for v in fa.read_verdicts(ctx.P['verdicts'], stage=ctx.stage,
                                          gen=ctx.gen)}
    except fa.GenError as e:
        return {'ok': False, 'status': 409, 'msg': f'{e} -- nothing saved'}
    with _BOX_LOCK:
        # a pool.json damaged or replaced since the request began names no
        # pool this row can belong to: refused, not guessed to be gen 1
        why = _same_pool(ctx)
        if why:
            return {'ok': False, 'msg': why, 'status': 409}
        os.makedirs(os.path.dirname(BOX_FILE), exist_ok=True)
        with open(BOX_FILE, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
    edited = dict(cand, x1=x1, y1=y1, x2=x2, y2=y2)
    ok = _cut_one(edited, _roots(ctx), ctx, into='edited', force=True)
    # If this box has already been judged it is already IN the dataset, cut to
    # the old framing. The rebuild would pick the new one up, but until
    # someone ran it the exported crop and the box on record disagreed -- so
    # the crop is re-filed here, the moment the correction is made.
    placed, why = None, None
    if cand['key'] in seen:
        try:
            placed = place(cand['key'], seen[cand['key']], ctx, force=True)
        except Refused as e:
            placed, why = False, str(e)
    out = {'ok': True, 'recut': bool(ok), 'refiled': placed}
    if why:
        out['place_error'] = why
    return out


def frame_view(key, ctx):
    """A window of the source frame around this box, and the maths to map it.

    The full frame is 8000x4000 and nobody can drag a handle on that, so a
    region around the box is cut and scaled down. Everything the client sends
    back is in VIEW pixels; `scale` and the offsets turn them into the
    original pixels the store speaks.

    The meta names the generation and pool it was cut from, and `box_sig`:
    the pool box in FRAME pixels (_box_sig()), which the editor posts back
    with the redraw so save_correction can tell this frame's box from another
    generation's under the same key. (`model_box` is in view pixels and is
    for drawing; it is no identity.)
    """
    from PIL import Image
    cand = _pool_row(key, ctx)
    if not cand:
        return None, None
    root = _roots(ctx).get(cand['drive'])
    if not root:
        return None, None
    src = os.path.join(root, cand['cell'], 'ground_animal_images',
                       f"{cand['image_id']}.jpg")
    cur = corrections(ctx).get((str(cand['image_id']),
                                int(cand['det_idx'])))
    x1, y1, x2, y2 = (cur[:4] if cur else (cand['x1'], cand['y1'],
                                           cand['x2'], cand['y2']))
    try:
        im = Image.open(src)
        im.load()
        if im.mode != 'RGB':
            im = im.convert('RGB')
    except Exception:
        return None, None
    try:
        w, h = im.size
        pad = int(VIEW_PAD * max(x2 - x1, y2 - y1))
        a, b = max(0, int(x1) - pad), max(0, int(y1) - pad)
        c, d = min(w, int(x2) + pad), min(h, int(y2) + pad)
        view = im.crop((a, b, c, d))
        scale = min(1.0, VIEW_MAX / max(1, max(view.size)))
        if scale < 1.0:
            view = view.resize((max(1, int(view.width * scale)),
                                max(1, int(view.height * scale))),
                               Image.LANCZOS)
        import io
        buf = io.BytesIO()
        view.save(buf, 'JPEG', quality=88)
        return buf.getvalue(), {
            'key': cand['key'], 'stage': ctx.stage,
            'gen': ctx.gen, 'pool': ctx.pool_id,
            'box_sig': _box_sig(cand),
            'off_x': a, 'off_y': b, 'scale': scale,
            'view_w': view.width, 'view_h': view.height,
            'orig_w': w, 'orig_h': h,
            # where the box sits INSIDE the view, in view pixels
            'box': [(x1 - a) * scale, (y1 - b) * scale,
                    (x2 - a) * scale, (y2 - b) * scale],
            'model_box': [(cand['x1'] - a) * scale, (cand['y1'] - b) * scale,
                          (cand['x2'] - a) * scale, (cand['y2'] - b) * scale],
            'corrected': bool(cur)}
    except Exception:
        return None, None
    finally:
        im.close()


def crop_path(key, ctx):
    """Absolute path of a cut crop in ctx's audit dir, cutting it again if it
    has gone.

    A page is kept for ever and its crops are not: the crop directory can be
    cleared, a disk swapped. When that happens the page still lists the
    boxes and every tile comes back as alt text -- which reads as a broken
    page rather than a missing file. The box is still in the pool, so it can
    just be cut again.

    The key is checked against the shape it is generated in, so nothing a
    client sends reaches a path. And only a box this generation put on a
    page (_page_index) is cut again: a GET is no way to add files to an
    audit dir -- least of all the frozen gen 1's -- for a pool key nobody
    was ever shown.
    """
    import re
    if not re.fullmatch(r'[0-9]{1,32}_[0-9]{1,6}', str(key or '')):
        return None
    pp = ctx.P
    redrawn = os.path.join(pp['edited_thumbs'], f'{key}.jpg')
    if os.path.exists(redrawn):
        return redrawn
    p = os.path.join(pp['crops'], f'{key}.jpg')
    if os.path.exists(p):
        return p
    iid, _, di = str(key).rpartition('_')
    try:
        shown = f'{iid}#{di}' in _page_index(ctx)
    except fa.GenError:
        shown = False
    if not shown:
        return None
    cand = _pool_row(key, ctx)
    if cand and _cut_one(cand, _roots(ctx), ctx) and os.path.exists(p):
        return p
    return None


def _page_file(i, ctx):
    return os.path.join(ctx.P['pages'], f'{int(i):05d}.json')


def page_count(ctx):
    try:
        return len(glob.glob(os.path.join(ctx.P['pages'], '*.json')))
    except OSError:
        return 0


def _doc_tags(ctx, doc, where):
    """fa.GenError unless page document `doc` is ctx's generation and pool.
    Gen-1 pages predate the tags and may carry none."""
    if isinstance(doc, dict):
        _row_tags(ctx, doc, where)


def get_page(i, ctx):
    """Page `i` of ctx's audit, or None. A page document of another
    generation or pool raises fa.GenError: its keys name other boxes."""
    f = _page_file(i, ctx)
    try:
        with open(f) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    _doc_tags(ctx, doc, f)
    return doc


# {(stage, gen, pages dir): (stamp, {key: item}, {page file: mtime})} -- see
# _page_index. _INDEX_BUILD holds one lock per key, so concurrent requests
# wait for one build instead of each reading every page.
_INDEX = {}
_INDEX_LOCK = threading.Lock()
_INDEX_BUILD = {}
_KEY_RE = re.compile(r'[0-9]{1,32}#[0-9]{1,6}')


def _page_items(ctx, n, idx):
    """Add page file `n`'s items to `idx` -> True, or False when it cannot
    be read (it is then tried again next time); fa.GenError on a page
    document of another generation or pool."""
    try:
        with open(n) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return False
    _doc_tags(ctx, doc, n)
    # a page item's key was minted by draw_page from a pool row, so it is
    # taken as it stands; only the ledger needs the shape filter
    for it in (doc.get('items') or []) if isinstance(doc, dict) else []:
        if isinstance(it, dict) and isinstance(it.get('key'), str) \
                and it['key']:
            idx[it['key']] = it
    return True


def _page_index(ctx):
    """{key: item} -- every box this generation's audit ever put on a page,
    with the facts a verdict on it records (band, p_dog, seq, box).

    THE CHECK THAT A VERDICT, A REDRAW OR A RE-CUT IS ABOUT A BOX THIS AUDIT
    SHOWED. record() and save_correction() take a key only if it is here,
    crop_path() cuts a missing crop only for a key that is here, and
    record() takes band/p_dog/seq from here rather than from the client: a
    tab of another generation posts keys that exist in this pool too (three
    in four gen-1 gate keys do, most as another box), and the gen-1 ledger
    already holds a key spelled "None" from when nothing checked.

    Gen 1 adds the keys its ledger answered (key-shaped ones only): the
    gen-1 ledger outlived one rebuild of its pool, so some answered crops are
    on no surviving page, and "change an answer" must still reach them. Those
    carry the ledger's own last band/p_dog/seq/box, so each ledger row is
    held to the same tags read_verdicts holds it to (_row_tags): a row of
    another generation or pool in the gen-1 ledger raises fa.GenError here
    rather than hand its box -- another generation's -- to a new gen-1 row.
    The ledger part is read when the index is first built; record() only
    ever adds keys already in it.

    Memoized on (page count, newest page mtime), and brought up to date
    incrementally: pages are written once, under an index that is the count
    before them, and never touched again, so a new stamp only reads the page
    files not seen before. A page seen before that has changed or gone is
    not how pages behave, and the whole index is rebuilt then.
    """
    k = (ctx.stage, ctx.gen, ctx.P['pages'])
    with _INDEX_LOCK:
        build_lock = _INDEX_BUILD.setdefault(k, threading.Lock())
    with build_lock:
        try:
            names = glob.glob(os.path.join(ctx.P['pages'], '*.json'))
            mtimes = {n: os.path.getmtime(n) for n in names}
        except OSError:
            names, mtimes = [], {}
        stamp = (len(mtimes), max(mtimes.values(), default=0))
        with _INDEX_LOCK:
            got = _INDEX.get(k)
        if got is not None and got[0] == stamp:
            return got[1]
        if got is not None and all(mtimes.get(n) == t
                                   for n, t in got[2].items()):
            # only new page files: read those, over a copy (a caller may
            # hold the old dict)
            idx = dict(got[1])
            for n in sorted(set(mtimes) - set(got[2])):
                if not _page_items(ctx, n, idx):
                    mtimes.pop(n)
        else:
            idx = {}
            if ctx.gen == 1:
                path = ctx.P['verdicts']
                try:
                    with open(path) as fh:
                        for no, line in enumerate(fh, 1):
                            try:
                                d = json.loads(line)
                            except ValueError:
                                continue
                            if not isinstance(d, dict):
                                continue
                            if d.get('key'):
                                _row_tags(ctx, d, f'{path}:{no}')
                            if not _KEY_RE.fullmatch(str(d.get('key') or '')):
                                continue
                            it = idx.setdefault(d['key'], {'key': d['key']})
                            for f in ('band', 'p_dog', 'seq', 'box'):
                                if d.get(f) is not None:
                                    it[f] = d[f]
                except OSError:
                    pass
            for n in sorted(mtimes):
                if not _page_items(ctx, n, idx):
                    mtimes.pop(n)
        with _INDEX_LOCK:
            # the stamp of what was READ: a page that could not be is a miss
            # next time, and read then
            _INDEX[k] = ((len(mtimes), max(mtimes.values(), default=0)),
                         idx, mtimes)
        return idx


def draw_page(ctx, n=25, band=None):
    """Draw, cut, and keep. Returns the page document.

    Refused (Refused, nothing reserved) on a generation that takes no new
    pages -- frozen, or a pool whose store has since been judged by another
    model (fa.draw_refusal)."""
    why = fa.draw_refusal(ctx)
    if why:
        raise Refused(why)
    draw_lock, _ = _locks(ctx)
    pp = ctx.P
    tags = {fa.GEN_FIELD: ctx.gen, fa.POOL_FIELD: ctx.pool_id}
    with draw_lock:
        cands = sample(ctx, n=n, band=band)
        if not cands:
            return dict(tags, index=page_count(ctx), items=[], exhausted=True,
                        band=band, n=n, dropped=0)
        # Reserved before a single frame is opened. A box counts as drawn the
        # moment it is chosen, not when it is judged or even when it is
        # successfully cut: a concurrent draw must not pick it, and a box
        # skipped on screen must not come back three pages later, or "you have
        # not seen this" is untrue and the sample quietly correlates.
        os.makedirs(pp['out'], exist_ok=True)
        with open(pp['drawn'], 'a') as fh:
            for c in cands:
                fh.write(json.dumps(dict({'key': c['key'], 'seq': c['seq']},
                                         **tags)) + '\n')

    got = materialise(ctx, cands)   # slow, and holds nothing

    with draw_lock:
        idx = page_count(ctx)
        # Frames that would not open. Usually a jpg pruned off a drive after
        # the sweep read it. Counted rather than hidden, so a short page reads
        # as a short page and not as a page that lost its crops.
        doc = dict(tags, **{
            'index': idx, 'band': band, 'n': n, 'stage': ctx.stage,
            'created': time.time(),
            'dropped': len(cands) - len(got),
            # the box rides on the item: a verdict records the box it was
            # given on, and _page_index hands it to record() from here
            'items': [dict({k: c[k] for k in
                            ('key', 'image_id', 'det_idx', 'p_dog', 'conf',
                             'band', 'seq', 'drive', 'cell')},
                           box=[float(c[k]) for k in
                                ('x1', 'y1', 'x2', 'y2')]) for c in got]})
        os.makedirs(pp['pages'], exist_ok=True)
        tmp = _page_file(idx, ctx) + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump(doc, fh)
        os.replace(tmp, _page_file(idx, ctx))
        return doc


def place(key, verdict, ctx, force=False):
    """Put one judged crop into ctx's dataset, or take it out.

    Hard-linked, not copied: the full-resolution cut already exists and a
    second copy of it would drift from the first the moment either is
    re-cut. 'unsure' is not a class -- it is removed from both, so changing
    your mind to "I cannot tell" does not leave a stale label behind.

    Only into a dataset dir that is this pool's (fa.dataset_marker_refusal):
    a file named <image_id>_<det_idx>.jpg names a different box in another
    generation, so a dir another pool filled is neither written nor
    deleted from -- Refused, before anything is touched. A gen >= 2 dir is
    given its marker on first use; gen 1's data/audit_finds* predate the
    marker and stay as they are.
    """
    sp, pp = fa.spec(ctx.stage), ctx.P
    why = fa.dataset_marker_refusal(ctx)
    if why:
        raise Refused(why)
    name = str(key).replace('#', '_') + '.jpg'
    # the hand-drawn framing when there is one, exactly as export() chooses:
    # two paths that pick a different file for the same crop is a dataset that
    # depends on which one ran last
    fixed = os.path.join(pp['edited'], name)
    src = fixed if os.path.exists(fixed) else os.path.join(pp['full'], name)
    want = fa.verdict_of(verdict, ctx.stage)
    classes = (sp['positive'], sp['negative'])
    if want not in classes:
        want = None
    for cls in classes:
        dst = os.path.join(pp['dataset'], cls, name)
        if cls == want:
            continue
        try:
            os.remove(dst)             # a changed mind moves the file
        except OSError:
            pass
    if not want or not os.path.exists(src):
        return False
    fa.write_dataset_marker(ctx)
    dst = os.path.join(pp['dataset'], want, name)
    if os.path.exists(dst):
        # `force` is what a correction needs: the file is already filed under
        # the right class, but it is the OLD framing, and returning early here
        # made re-filing after a redraw a no-op.
        if not force:
            return True
        try:
            os.remove(dst)
        except OSError:
            return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:                    # different filesystem, or no hardlinks
        import shutil
        shutil.copy2(src, dst)
    return True


def record(key, verdict, ctx, pool=None, by=None):
    """Append one human judgement, and who made it.

    Append-only and re-readable: a mind changed later is another line, and the
    reader keeps the last one. Nothing rewrites history in place, so a crash
    mid-write costs one line rather than the file.

    ``by`` is the signed-in username. It is required -- see NO_AUTHOR.

    ``pool`` is the pool id the page was served with, and must be ctx's. The
    key must be on one of this generation's pages (_page_index), and the row
    takes its band, p_dog, seq and box from THERE, never from the client: a
    tab of another generation posts keys that exist here too, naming other
    boxes. Every row names its generation and pool. A frozen generation
    still takes answers on keys already drawn -- changing an answer is not
    a new page. Refusals that a reload cures carry status 409.
    """
    stage = ctx.stage
    # `None` clears: undo is a verdict being withdrawn, not a third opinion,
    # and the ledger is append-only so it is written as one more line.
    if verdict is not None and fa.verdict_of(verdict, stage) is None:
        return {'ok': False, 'msg': f'unknown verdict {verdict!r}'}
    if not by:
        return {'ok': False, 'msg': NO_AUTHOR}
    if pool != ctx.pool_id:
        return {'ok': False, 'msg': STALE_PAGE, 'status': 409}
    key = str(key)
    item = _page_index(ctx).get(key)
    if item is None:
        return {'ok': False, 'status': 409,
                'msg': f'{key!r} is on no page of the gen-{ctx.gen} '
                       f'{fa.spec(stage)["title"]} audit — nothing '
                       f'recorded'}
    box = item.get('box')
    if box is None:
        # a gen-1 page drawn before pages carried the box: the pool has it
        got = _pool_row(key, ctx)
        if got:
            box = [float(got[k]) for k in ('x1', 'y1', 'x2', 'y2')]
    verdict = fa.verdict_of(verdict, stage) if verdict is not None else None
    rec = {'key': key, 'verdict': verdict, 'ts': time.time(),
           AUTHOR_FIELD: str(by),
           fa.GEN_FIELD: ctx.gen, fa.POOL_FIELD: ctx.pool_id}
    if box is not None:
        rec['box'] = [float(v) for v in box]
    for k in ('band', 'p_dog', 'seq'):
        if item.get(k) is not None:
            rec[k] = item[k]
    _, ledger_lock = _locks(ctx)
    pp = ctx.P
    with ledger_lock:
        why = _same_pool(ctx)
        if why:
            return {'ok': False, 'msg': why.replace('nothing saved',
                                                    'nothing recorded'),
                    'status': 409}
        os.makedirs(pp['out'], exist_ok=True)
        with open(pp['verdicts'], 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        # the ledger is the record; the dataset is a view of it, kept in step
        # as each verdict lands so it is never a rebuild away from usable. A
        # dataset dir that is not this pool's is left alone and said so: the
        # answer is on record either way, and export rebuilds the view.
        try:
            placed = place(key, verdict, ctx)
        except Refused as e:
            return {'ok': True, 'placed': False, 'place_error': str(e)}
    return {'ok': True, 'placed': placed}


def _verdicts(ctx):
    """ctx's verdict ledger through fa.read_verdicts -- the one reader, and
    the one place a row of another generation or pool raises."""
    return fa.read_verdicts(ctx.P['verdicts'], stage=ctx.stage, gen=ctx.gen)


def stats(ctx, who=None):
    s = fa.summarise(verdicts=_verdicts(ctx), stage=ctx.stage, gen=ctx.gen)
    s['counts'] = _judged_counts(ctx)
    s['pages'] = page_count(ctx)
    s['drawn'] = len(_drawn_keys(ctx)[0])
    s['split'] = class_split(ctx, who=who)
    # the page's own question, beside the pool's state: why it takes no new
    # pages, when it does not (frozen, or its model moved on)
    s['closed'] = fa.draw_refusal(ctx)
    return s


def class_split(ctx, who=None):
    """How the answers on this sheet fall between the two classes.

        {'answers', 'positive', 'negative', 'who', 'mine', 'all'}

    Two scopes, because they answer different questions. `all` is what the
    ledger holds and says what the sheet is made of; `mine` is what one
    person put there. Read together they say a third thing neither says
    alone -- whether this annotator's split looks like everybody's -- and an
    annotator calling four in five leashed against a corpus that runs half
    and half is worth knowing about while it is still fixable.

    Counted through read_verdicts(), which is the ONE reader of these
    ledgers: it collapses a crop answered twice to its latest answer, drops
    the withdrawals, and resolves the rows written before this project had
    accounts to their author. A second count with its own ideas about any of
    those is a second answer to "how many have I done".

    A row of another generation or pool raises (fa.GenError) rather than
    reading as nothing: a split of a damaged ledger is not an empty one.
    """
    stage = ctx.stage
    sp = fa.spec(stage)
    answers = list(sp['answers'])
    mine = {a: 0 for a in answers}
    every = {a: 0 for a in answers}
    who = str(who or '')
    try:
        rows = _verdicts(ctx)
    except fa.GenError:
        raise
    except Exception:
        rows = []
    for v in rows:
        got = fa.verdict_of(v.get('verdict'), stage)
        if got not in every:
            continue
        every[got] += 1
        if who and v.get(fa.AUTHOR_FIELD) == who:
            mine[got] += 1
    return {'answers': answers, 'positive': sp['positive'],
            'negative': sp['negative'],
            # The words the buttons on this page use, so the readout names
            # the classes the way the reader named them.
            'words': {sp['positive']: sp['yes'], sp['negative']: sp['no'],
                      'unsure': 'unsure'},
            'who': who, 'mine': mine, 'all': every}


# ── the page ────────────────────────────────────────────────────────────────
# Sibling to /review, so it wears the same clothes: this is one more judging
# surface, not a second product, and a reviewer moving between them should not
# have to learn a second set of controls.
#
# The hero is the MEASUREMENT, not a count. "412 judged" says how much work
# was done; "0.8% of rejected boxes were dogs [0.3%, 1.9%]" is the thing the
# page exists to produce, and it is stated with its interval because at these
# rates a handful of finds moves it a long way.
AUDIT_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Audit &mdash; __H1__</title><style>
:root{--bg:#13151a;--panel:#1b2027;--panel2:#21262d;--bd:rgba(130,140,150,.13);
--tx:#eef1f4;--mut:#98a2ad;--dim:#69727d;--acc:#e8a645;--green:#43b581;
--red:#ef5350;--gap:20px;
/* Numbers get their own face. Every score, count and interval on this page is
   read by comparison -- 0.048 against 0.462, 6/7 against 4/4 -- and in a
   proportional face the digits move under the eye between rows. This is the
   one typographic choice here and it is a functional one. */
--num:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);-webkit-font-smoothing:antialiased;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  line-height:1.5;padding:0 22px 120px}
.wrap{max-width:1560px;margin:0 auto}
a{color:inherit}
/* ── header ── */
header{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap;
  padding:22px 0 16px;border-bottom:1px solid var(--bd);margin-bottom:18px}
h1{font-size:20px;font-weight:660;letter-spacing:-.3px}
.sub{color:var(--dim);font-size:12.5px;margin-top:3px;max-width:56ch}
/* The shared judging strip. One markup, three pages -- the review queue and
   both audits carry it in the same place with the same classes, so moving
   between the surfaces reads as one product. The gate/leash cross-link that
   used to sit in the header folded into it rather than being a second copy
   of the same navigation. */
/* Where to GO, then a hairline, then whose session this is -- the same
   right-hand cluster, in the same order, on every page with a header. It is
   one flex item with an auto margin so it lands at the END of the header
   rather than wherever the tagline beside it happens to stop wrapping. */
.hdrend{display:flex;align-items:center;gap:12px;margin-left:auto}
.jtabs{display:inline-flex;gap:2px;padding:2px;margin:0 0 14px;
  border:1px solid var(--bd);border-radius:10px}
.jtab{font-size:12px;color:var(--dim);text-decoration:none;padding:5px 11px;
  border-radius:8px}
.jtab:hover{color:var(--tx)}
.jtab.on{background:rgba(232,166,69,.15);color:var(--acc);font-weight:640}
.back{font-size:12px;color:var(--mut);text-decoration:none;
  border:1px solid var(--bd);border-radius:8px;padding:6px 11px}
.back:hover{color:var(--tx);border-color:rgba(130,140,150,.3)}
/* ── the measurement ── */
/* THE WORK COMES FIRST. The measurement block, the pool notice and a
   ten-row band table sat above the photographs -- around five hundred pixels
   of statistics before the first crop, on a page whose entire job is showing
   crops and taking answers. The numbers move by a tenth of a percent per
   verdict; they are worth reading once a session, not once a click. So they
   fold into one line that is always true and open when asked. */
/* ── how the answers fall between the two classes ──
   A two-class question is a SPLIT, not two counts, so it is drawn as one
   scale running from one class to the other with the undecided sitting in
   the middle -- which is where "unsure" actually is. Two of them stacked,
   yours over everyone's and aligned on the same axis, so the thing worth
   reading is not either bar's length but whether the two break in the same
   place: somebody calling four in five leashed against a sheet that runs half
   and half is worth knowing about while it is still fixable.

   BOTH BARS ARE FULL WIDTH ON PURPOSE. Drawn to scale, one person's 344
   against a corpus of 2,787 is a stub that says nothing. The magnitudes are
   the figures at the ends; the bars are proportions.

   The colours are the ones the VERDICT BUTTONS use -- amber for the positive
   class, green for the negative -- so a length in this bar means what the
   button that produced it means. Nothing new is introduced here: this is a
   component inside an established page, and a fresh palette in it would be
   the seam showing. */
.split{display:grid;gap:7px;margin-bottom:14px;background:var(--panel);
  border:1px solid var(--bd);border-radius:12px;padding:11px 16px 12px}
.split[hidden]{display:none}
.spax{display:flex;align-items:baseline;gap:12px;font-size:10.5px;
  text-transform:uppercase;letter-spacing:.07em;color:var(--dim)}
.spxa{color:rgba(232,166,69,.85)}
.spxb{margin-left:auto;color:rgba(67,181,129,.85)}
/* Centred by taking the same auto margin the right-hand label takes, so the
   two split the gap between them. Left where it was written it butted against
   the first class name and read as a caption on that class. */
.spxn{margin-left:auto;color:var(--dim);text-transform:none;letter-spacing:0;
  font-size:11px}
.sprow{display:flex;align-items:center;gap:11px;font-size:12px}
.sprl{flex:none;width:58px;color:var(--dim)}
.spn{font-family:var(--num);font-variant-numeric:tabular-nums;font-size:13px;
  font-weight:650;flex:none;min-width:52px}
.spna{color:var(--acc);text-align:right}
.spnb{color:var(--green)}
/* One track, three segments, no gaps between them: the segments ARE the
   split, and a gap would read as a fourth thing. */
.spbar{flex:1;min-width:70px;display:flex;height:9px;border-radius:5px;
  overflow:hidden;background:rgba(130,140,150,.12)}
.spbar i{display:block;height:100%;transition:width .35s ease}
.spbar .sa{background:rgba(232,166,69,.72)}
.spbar .su{background:rgba(130,140,150,.34)}
.spbar .sb{background:rgba(67,181,129,.66)}
/* A row with nothing in it is not a row with a bar of nothing: it says so,
   because an empty rail beside somebody else's full one reads as a fault. */
.sprow.nil .spn{color:var(--dim)}
.sprow.nil .spbar{background:rgba(130,140,150,.07)}
@media(prefers-reduced-motion:reduce){.spbar i{transition:none}}
@media(max-width:640px){.sprl{width:46px}.spn{min-width:44px}}
.figures{margin-bottom:14px}
.figsum{list-style:none;cursor:pointer;display:flex;gap:12px;
  align-items:baseline;padding:9px 14px;background:var(--panel);
  border:1px solid var(--bd);border-radius:12px;font-size:12.5px;
  color:var(--mut)}
.figsum::-webkit-details-marker{display:none}
.figsum:hover{border-color:rgba(130,140,150,.3)}
.figline b{color:var(--tx);font-weight:640;font-variant-numeric:tabular-nums;
  font-family:var(--num)}
.figmore{margin-left:auto;color:var(--dim);font-size:11.5px}
.figmore::after{content:' \25b8'}
.figures[open] .figmore::after{content:' \25be'}
.figures[open] .figsum{border-radius:12px 12px 0 0;border-bottom:0}
.figures[open] .meas{border-radius:0}
.meas{display:flex;gap:26px;align-items:flex-end;flex-wrap:wrap;
  background:var(--panel);border:1px solid var(--bd);border-top:0;
  padding:16px 20px}
.mbig{font-size:34px;font-weight:680;letter-spacing:-1.2px;line-height:1.1;
  font-variant-numeric:tabular-nums;font-family:var(--num)}
/* Rides on the headline itself rather than sitting in the small print under
   it, because the small print is where "93.8% of 3.5 million" was already
   being qualified and nobody reads a qualification quieter than the thing it
   qualifies. */
.upto{font-family:inherit;font-size:11.5px;font-weight:600;letter-spacing:0;
  color:var(--acc);vertical-align:middle;margin-left:7px;
  border:1px solid rgba(232,166,69,.42);border-radius:6px;padding:2px 6px}
.mlab{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;
  color:var(--dim)}
.mci{font-size:12px;color:var(--mut);font-variant-numeric:tabular-nums}
.mnote{font-size:12px;color:var(--dim);max-width:44ch}
.mnote b{color:var(--mut);font-weight:600}
/* ── per band ──
   Each row is an ESTIMATE, so it is drawn as one: the 95% interval as a
   segment, the point estimate as a tick inside it. It used to be a plain bar
   whose length was the rate times an invented factor of six, which made a
   25% rate off four crops look exactly as solid as one off four hundred.
   The axis is shared and its top is labelled, because a bar with no scale is
   a shape, not a measurement. */
.poolwarn{background:rgba(232,166,69,.09);border:1px solid rgba(232,166,69,.3);
  border-radius:11px;padding:9px 14px;margin-bottom:12px;font-size:12px;
  color:var(--acc)}
.poolwarn[hidden]{display:none}
/* WHICH BOXES. A key names a box only within one detector generation, so the
   page says which generation's boxes it is showing, beside the heading where
   it is read first, and links the other generation's audit rather than
   folding the two together. The closed banner is outside the figures panel:
   a sheet that takes no new pages has to say so where the draw button was,
   not in a panel that starts folded. */
.gench{display:inline-flex;gap:8px;align-items:center;flex-wrap:wrap;
  margin-top:7px;font-size:11.5px;color:var(--mut);background:var(--panel2);
  border:1px solid var(--bd);border-radius:999px;padding:3px 11px}
.gench b{color:var(--tx);font-weight:620}
.gench a{color:var(--acc);text-decoration:none}
.gench a:hover{text-decoration:underline}
.genwarn{background:rgba(232,166,69,.09);border:1px solid rgba(232,166,69,.3);
  border-radius:11px;padding:9px 14px;margin:0 0 12px;font-size:12.5px;
  color:var(--acc)}
.genwarn[hidden]{display:none}
.bands{background:var(--panel);border:1px solid var(--bd);border-radius:14px;
  padding:14px 18px 16px;margin-bottom:16px;
  /* Five tracks, 470px of them fixed before the bar column gets a pixel, so
     on a phone the table is wider than the panel. It scrolls INSIDE its own
     box: without this, one tap on "the numbers" put the whole document into
     horizontal scroll and pushed the flagged and answered columns off the
     right edge of every other block on the page. */
  overflow-x:auto}
.bhead,.brow,.bfoot{min-width:470px}
/* the axis runs the width of the track column, so its end labels sit under it.
   The three labels were three grid children, and two of them landed in the
   band and store columns -- so they were hidden to get them out of the way,
   and the axis read "100%" alone, at the wrong end. */
.bfoot{display:grid;grid-template-columns:118px 96px 1fr 100px 100px;gap:14px;
  font-size:10px;color:var(--dim);padding-top:7px;margin-top:4px;
  border-top:1px solid var(--bd)}
.bfoot .axis{grid-column:3;display:flex;justify-content:space-between}
.bhead{display:grid;grid-template-columns:118px 96px 1fr 100px 100px;gap:14px;
  align-items:baseline;font-size:10px;text-transform:uppercase;
  letter-spacing:.07em;color:var(--dim);padding-bottom:8px;
  border-bottom:1px solid var(--bd);margin-bottom:4px}
.bhead .ax{text-align:right}
.brow{display:grid;grid-template-columns:118px 96px 1fr 100px 100px;gap:14px;
  align-items:center;font-size:11.5px;color:var(--mut);padding:6px 0;
  font-variant-numeric:tabular-nums}
.brow+.brow{border-top:1px solid rgba(130,140,150,.07)}
.bname{color:var(--tx)}
.brow.nil .bname{color:var(--dim)}
.bwhat{color:var(--dim)}
.btrack{position:relative;height:16px}
/* the axis line the intervals sit on, not a container the bar fills */
.btrack::before{content:'';position:absolute;left:0;right:0;top:50%;
  height:1px;background:rgba(130,140,150,.14)}
/* the gate's threshold, drawn where it actually is on the axis */
.btrack::after{content:'';position:absolute;left:50%;top:-2px;bottom:-2px;
  width:1px;background:rgba(130,140,150,.3)}
.btrack.kept{opacity:.72}
.bci{position:absolute;top:50%;transform:translateY(-50%);height:7px;
  border-radius:4px;background:rgba(232,166,69,.28);min-width:2px}
.bdot{position:absolute;top:50%;transform:translate(-50%,-50%);width:3px;
  height:13px;border-radius:2px;background:var(--acc)}
.bzero .bci{background:rgba(67,181,129,.24)}
.bzero .bdot{background:var(--green)}
.bval{text-align:right}
.bval b{color:var(--tx);font-weight:640}
.bnil{color:var(--dim)}
/* The denominator the interval beside it is missing. Dim, because it is not a
   finding -- it is how much of the band was ever looked at, and a band read
   1.7% one row and 10.2% another, which is why a single "we sampled evenly"
   sentence could not stand in for it. */
.bans{text-align:right;color:var(--dim)}
/* ── toolbar ── */
.bar{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
.btn{background:var(--panel2);border:1px solid var(--bd);color:var(--mut);
  border-radius:9px;padding:7px 13px;font-size:12.5px;cursor:pointer;
  font-family:inherit}
.btn:hover:not(:disabled){color:var(--tx);border-color:rgba(130,140,150,.32)}
.btn:disabled{opacity:.4;cursor:default}
.btn.go{color:var(--acc);border-color:rgba(232,166,69,.4)}
.pos{font-size:12px;color:var(--dim);margin-left:2px;
  font-variant-numeric:tabular-nums;font-family:var(--num)}
.spacer{margin-left:auto}
.sides{display:inline-flex;gap:2px;padding:2px;border:1px solid var(--bd);
  border-radius:10px}
/* an author display: rule beats the [hidden] attribute's UA one, so the
   toggles that hide these while the annotations are open need this said */
.sides[hidden],.pick[hidden],.drawnote[hidden]{display:none}
/* what a targeted draw costs the measurement, beside the buttons that ask
   for one -- the mode is remembered across sessions, so this cannot be a
   title= a reader saw once */
.drawnote{font-size:11px;color:var(--acc);max-width:34ch;line-height:1.35}
.sidebtn{appearance:none;background:transparent;border:0;color:var(--dim);
  border-radius:8px;padding:6px 11px;font-size:12px;cursor:pointer;
  font-family:inherit;white-space:nowrap}
.sidebtn:hover{color:var(--tx)}
.sidebtn.on{background:rgba(232,166,69,.15);color:var(--acc);font-weight:640}
.views{display:inline-flex;gap:2px;padding:2px;border:1px solid var(--bd);
  border-radius:10px;margin-right:4px}
.viewbtn{appearance:none;background:transparent;border:0;color:var(--dim);
  border-radius:8px;padding:6px 11px;font-size:12px;cursor:pointer;
  font-family:inherit}
.viewbtn:hover{color:var(--tx)}
.viewbtn.on{background:rgba(232,166,69,.15);color:var(--acc);font-weight:640}
.viewbtn b{font-family:var(--num);font-weight:640;opacity:.75;margin-left:4px}
.bar.foot{margin:18px 0 0;padding-top:14px;border-top:1px solid var(--bd)}
.pick{display:inline-flex;align-items:center;gap:7px;font-size:11.5px;
  color:var(--dim)}
.pick select{background:var(--panel2);border:1px solid var(--bd);
  color:var(--mut);border-radius:9px;padding:7px 9px;font-size:12.5px;
  font-family:inherit;cursor:pointer}
.pick select:hover{color:var(--tx)}
__DATECSS__
/* ── the sheet ──
   A CONTACT SHEET, the same conclusion the review page reached and this page
   did not inherit: at rest a tile is a photograph and the model's own verdict,
   nothing else. Three buttons under every crop is seventy-five buttons on a
   page of twenty-five, all saying the same three things, while the pictures
   they are about get what is left. They ride over the foot of the frame now,
   and only when the tile is under the cursor, focused, or the selected one.
   The keyboard never needed them. */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(178px,1fr));
  gap:12px}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:12px;
  overflow:hidden;position:relative}
.card.done{opacity:.5}
/* THE FRAME AGREES WITH THE BUTTON THAT SET IT: green where the answer was
   yes, red where it was no. It used to say whether the MODEL had been wrong --
   amber for a miss, green for a correct call -- so an answered tile could show
   a green button inside an amber frame, and green meant two opposite things
   depending on which part of the tile you looked at.

   The first answer still stays LIT rather than greying out like a finished
   question: on the gate that is a dog the model threw away, and the pile of
   them is the whole point of the page. */
.card.said-yes{border-color:rgba(67,181,129,.55);opacity:1;
  box-shadow:0 0 0 1px rgba(67,181,129,.3)}
.card.said-no{border-color:rgba(239,83,80,.4)}
.card.cur{box-shadow:0 0 0 2px var(--acc)}
.shot{position:relative;background:#0e1014;aspect-ratio:1;display:flex;
  align-items:center;justify-content:center;cursor:zoom-in}
.shot img{max-width:100%;max-height:100%;display:block}
.ptag{position:absolute;left:6px;top:6px;font-size:10.5px;border-radius:6px;
  padding:2px 7px;letter-spacing:.02em;border:1px solid var(--bd);
  background:#0a0c10;color:var(--mut)}
/* No background of its own: the plate above stays under the amber. This rule
   used to replace the scrim with a 16% wash, which left the model's own
   verdict -- the one thing on a tile that is always visible -- reading at
   1.2:1 over a pale pavement or an overexposed sky. It is the same defect the
   verdict buttons were fixed for, one element along. */
.ptag.yes{border-color:rgba(232,166,69,.42);color:var(--acc);font-weight:620}
/* a box you redrew, so the sheet shows which ones you have been through */
.redrawn{position:absolute;left:6px;bottom:6px;font-size:10px;
  letter-spacing:.04em;text-transform:uppercase;border-radius:5px;
  padding:2px 6px;background:rgba(10,12,16,.86);color:var(--mut);
  border:1px solid var(--bd)}
/* WHO judged it, opposite the redraw mark. A byline and nothing more: it is
   dimmer than every other word on the tile, it appears only where there is
   an answer to attribute, and it carries no control -- who judged a crop is
   worth knowing while you look at the crop, and is not a way to sort the
   ledger. */
.by{position:absolute;right:6px;bottom:6px;font-size:10px;border-radius:5px;
  padding:2px 6px;background:rgba(10,12,16,.72);color:var(--dim);
  border:1px solid var(--bd);max-width:60%;overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap}
/* Top-right, opposite the model's verdict -- the two things the MODEL says
   read together along the top, and the bottom belongs to what YOU say. It sat
   bottom-right, in the same corner the buttons appear in, so the score showed
   through "not a dog" whenever the row came up. */
/* ALWAYS ON. The score is the reason a tile is on this sheet at all -- a
   band IS a range of scores, and how sure the model was is what separates a
   call worth arguing with from one that is merely wrong. Revealed on hover it
   could only be read one tile at a time, which on a fifty-tile sheet is fifty
   passes of the cursor to learn what one glance should carry.
   Permanent furniture over a photograph has to be legible over ANY
   photograph, so it is opaque now rather than the 86% it could afford while
   it only ever appeared under a cursor -- the same defect the verdict buttons
   and the class tag were fixed for. Hover still does something: it brightens
   the number rather than conjuring it. */
.pchip{position:absolute;right:6px;top:6px;font-size:10.5px;
  font-family:var(--num);
  background:#0a0c10;border:1px solid var(--bd);border-radius:6px;
  padding:2px 6px;color:var(--mut);font-variant-numeric:tabular-nums;
  transition:color .12s ease}
.card:hover .pchip,.card:focus-within .pchip,.card.cur .pchip{color:var(--tx)}
@media(prefers-reduced-motion:reduce){.pchip{transition:none}}
/* The row rides over a PHOTOGRAPH, so it cannot be nearly-opaque and nearly
   legible: at 94% a bright cobbled street came through 11.5px type and the
   labels were unreadable on exactly the tiles that most need looking at. The
   buttons are solid, the gaps are dark rather than light, and a short scrim
   above them keeps the row from looking pasted onto the frame. */
/* THE SAME BUTTONS AS THE DETECTIONS QUEUE. Two surfaces asking a person to
   judge a crop should not offer two different-looking controls to do it --
   same shape, same type, same pair of colours: green for the first answer,
   red for the second, on every sheet.

   The tile's frame agrees with them (.card.said-yes / .card.said-no), so one
   colour means one thing everywhere on the tile. */
.acts{position:absolute;left:0;right:0;bottom:0;display:grid;
  /* tight: the narrowest tile is 178px, and 'unleashed' at 11px needs most
     of what is left after the crop mark takes its column. Every pixel spent
     on padding here is a pixel of label, and the label ellipsised. */
  grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto;gap:4px;
  padding:0 4px 4px;
  opacity:0;transform:translateY(4px);pointer-events:none;
  transition:opacity .13s ease,transform .13s ease}
.acts::before{content:'';position:absolute;left:0;right:0;bottom:100%;
  height:26px;pointer-events:none;
  background:linear-gradient(to top,rgba(5,7,10,.92),rgba(5,7,10,0))}
.card:hover .acts,.card:focus-within .acts,.card.cur .acts{opacity:1;
  transform:none;pointer-events:auto}
/* OPAQUE, unlike the queue's. There the buttons sit on a gradient scrim; here
   they ride directly over the photograph, and a 72%-opaque button means the
   label is read against whatever the crop shows -- which is a bright cobbled
   street often enough to matter. Same shape, same type, solid ground. */
.act{border:1px solid rgba(130,140,150,.22);border-radius:7px;
  background:#12151b;color:var(--mut);font-family:inherit;
  font-size:11px;font-weight:600;padding:6px 4px;cursor:pointer;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  transition:background .12s,color .12s,border-color .12s}
.act:hover{color:var(--tx);border-color:rgba(130,140,150,.4)}
/* THE COLOUR FOLLOWS THE ANSWER, on every sheet and on the detections queue
   alike: green for the first answer, red for the second. It used to follow
   whether the MODEL had been wrong -- amber for a miss, green for a correct
   call -- which is a different question from the one the person is answering,
   and it meant hovering a button one colour and lighting it another. */
.act.m:hover{background:#1c352f;color:#5ec89a}
.act.c:hover{background:#3e2226;color:#f0736a}
/* a verdict already recorded keeps its colour without hover, the way the
   queue's does -- hiding it until hover reads as "nothing judged here" */
.act.m.on{background:#1c352f;color:#5ec89a;
  border-color:rgba(67,181,129,.5)}
.act.c.on{background:#3e2226;color:#f0736a;
  border-color:rgba(239,83,80,.45)}
/* the crop mark, in line with the two verdicts: redrawing a box is something
   you do to a tile, so it belongs on the tile rather than two clicks deep in
   a lightbox */
.act.e{padding:6px 8px;display:flex;align-items:center;
  justify-content:center}
.act.e:hover{color:var(--acc)}
.act.e.on{color:var(--acc);border-color:rgba(232,166,69,.55);
  background:#332a1c}
.empty{color:var(--dim);font-size:13px;padding:40px 0;text-align:center}
/* ── lightbox ── */
.lb{position:fixed;inset:0;background:rgba(0,0,0,.9);display:flex;
  align-items:center;justify-content:center;flex-direction:column;gap:12px;
  z-index:50}
.lb[hidden]{display:none}
/* inline-block so the overlay's `inset:0` is the PICTURE's box and not a
   full-width block the image merely sits inside */
.lbstage{position:relative;line-height:0;display:inline-block}
.lb img{max-width:92vw;max-height:80vh;object-fit:contain}
/* The editor draws over the SAME element the picture is in, so a box in view
   pixels lands where the eye says it does. */
.boxwrap{position:absolute;inset:0}
.boxwrap[hidden]{display:none}
.mbox{position:absolute;border:1px dashed rgba(130,140,150,.7);
  pointer-events:none}
.ebox{position:absolute;border:2px solid var(--acc);cursor:move;
  box-shadow:0 0 0 9999px rgba(5,7,10,.45)}
.ebox i{position:absolute;width:14px;height:14px;background:var(--acc);
  border-radius:3px}
.ebox i[data-h=nw]{left:-8px;top:-8px;cursor:nwse-resize}
.ebox i[data-h=ne]{right:-8px;top:-8px;cursor:nesw-resize}
.ebox i[data-h=sw]{left:-8px;bottom:-8px;cursor:nesw-resize}
.ebox i[data-h=se]{right:-8px;bottom:-8px;cursor:nwse-resize}
.lbnote{font-size:12px;color:var(--dim);max-width:60ch;text-align:center}
.lbnote[hidden]{display:none}
.lbcap{font-size:12px;color:var(--mut);display:flex;gap:10px;
  align-items:center}
.lbcap button{background:var(--panel2);border:1px solid var(--bd);
  color:var(--mut);border-radius:7px;padding:4px 9px;font-size:11.5px;
  cursor:pointer;font-family:inherit}
.lbcap button:disabled{opacity:.4;cursor:default}
.undotoast{position:fixed;right:24px;bottom:24px;display:flex;gap:12px;
  align-items:center;background:var(--panel2);border:1px solid var(--bd);
  border-radius:12px;padding:10px 12px;z-index:60;
  box-shadow:0 10px 30px rgba(0,0,0,.45)}
.undotoast[hidden]{display:none}
.undotoast img{width:38px;height:38px;object-fit:cover;border-radius:8px;
  background:#000;flex:none}
.undotoast .tt{color:var(--dim);font-size:11px;white-space:nowrap}
.undotoast .tt b{display:block;color:var(--tx);font-size:12.5px;
  font-weight:620}
.toast{position:fixed;left:50%;bottom:26px;transform:translateX(-50%);
  background:var(--panel2);border:1px solid var(--bd);border-radius:9px;
  padding:8px 14px;font-size:12.5px;color:var(--tx);z-index:60}
.toast[hidden]{display:none}
.keys{font-size:11.5px;color:var(--dim);margin-top:16px}
.keys kbd{background:var(--panel2);border:1px solid var(--bd);border-radius:5px;
  padding:1px 5px;font-family:ui-monospace,monospace;font-size:11px;
  color:var(--mut)}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
@media(prefers-reduced-motion:no-preference){.card{transition:opacity .12s ease,
  border-color .12s ease}}
__ACCTCSS__
__WORKCSS__
</style></head><body><div class="wrap">
<header>
  <div><h1>__H1__</h1>
    <div class="sub">__SUB__</div>
    <div class="gench" id="gench">__GENCHIP__</div></div>
  <div class="hdrend"><a class="back" href="/">&larr; dashboard</a>__ACCOUNT__</div>
</header>
__TABS__
<div class="genwarn" id="genwarn"__GENWARNHID__>__GENWARN__</div>
<!-- WHAT YOU HAVE BEEN ASKED FOR, under the tabs and above the sheet. Empty
     and invisible unless somebody has an open target that applies to THIS
     surface -- a leash target draws no bar over the dog-bin sheet, where
     none of the work being done counts towards it. Same markup, same class
     names and same script as the review queue, because all three come out of
     work_strip.py rather than being written here as well. -->
__WORKSTRIP__

<!-- The split, filled by paintSplit() from /api/audit/stats. Empty and
     invisible until somebody has answered something on this sheet, so a
     stage nobody has touched looks exactly as it did. -->
<div class="split" id="split" hidden></div>
<details class="figures" id="figures">
  <summary class="figsum">
    <span class="figline" id="figline">nothing judged yet</span>
    <span class="figmore">the numbers</span>
  </summary>
  <div class="meas">
    <div><div class="mlab">__MISSLAB__</div>
      <div class="mbig" id="rate">&mdash;</div>
      <div class="mci" id="ci">nothing judged yet</div></div>
    <div><div class="mlab">you have judged</div>
      <div class="mbig" id="judged">0</div>
      <div class="mci" id="found">&nbsp;</div></div>
    <!-- The share of the sheets that came back. It is the denominator every
         rate on this page is quietly missing: the crops are not a sample of
         their band, they are the ones somebody chose to click. -->
    <div><div class="mlab">of what you were shown</div>
      <div class="mbig" id="ansrate">&mdash;</div>
      <div class="mci" id="answ">&nbsp;</div></div>
    <div class="mnote">Bands are drawn from evenly, so this is not a
      proportion of what you have seen &mdash; it weights each band by how
      many boxes the model really put in it. And within a band it counts only
      the crops that came back: a sheet is scrolled past as easily as it is
      clicked, so until one is answered in full its share is a ceiling rather
      than an estimate.</div>
  </div>
<div class="poolwarn" id="poolwarn" hidden></div>
<div class="bands" id="bands"></div>
</details>

<div class="bar">
  <span class="views" id="views" role="tablist">
    <button type="button" class="viewbtn on" data-view="sheet">to judge</button>
    <button type="button" class="viewbtn" data-view="judged">my annotations
      <b id="nAll">0</b></button>
  </span>
  <!-- only means anything while looking back at annotations, so it is only
       there then -->
  <label class="pick" id="annowrap" hidden>showing
    <select id="anno">
      <option value="all">everything</option>
      <option value="__POSV__">__YESTXT__</option>
      <option value="__NEGV__">__NOTXT__</option>
      <option value="unsure">unsure</option>
      <option value="wrong">where we disagreed</option>
    </select></label>
  <!-- the ledger rows carry ts, so "what did I answer this week" is a filter
       over the record -- applied in the server's judged(), because a hide on
       the client would leave the page counts describing rows nobody can see -->
  <!-- A span, not a label: a label points at ONE control, and pointing it at
       the first of a pair would leave the second unnamed for a screen reader
       and hand its clicks to the wrong field. The word sits beside them and
       each input carries its own name. -->
  <span class="pick" id="periodwrap" hidden
    title="filters by when you judged &#8212; the dates are the server&#8217;s local days, not your browser&#8217;s. Leave either side empty for open.">judged
    <input type="date" class="pdate" id="pfrom"
           aria-label="judged on or after this date">
    <span class="pdash" aria-hidden="true">&ndash;</span>
    <input type="date" class="pdate" id="pto"
           aria-label="judged on or before this date">
    <button type="button" class="pclr" id="pclr" hidden
            title="any time" aria-label="clear the date filter">&times;</button>
  </span>
  <button class="btn" id="prev">&larr; back</button>
  <button class="btn go" id="next">next page &rarr;</button>
  <span class="pos" id="pos">&mdash;</span>
  <span class="spacer"></span>
  <label class="pick">crops per page
    <select id="size">
      <option value="25">25</option><option value="50">50</option>
      <option value="75">75</option><option value="100">100</option>
    </select></label>
  <!-- Which side of the model's own line to walk is the question this page
       is about, so it is a control you can see rather than the third option
       in a list of thirteen. Narrowing to one band is a different, rarer
       question and stays in a dropdown. -->
  <span class="sides" id="sides" role="tablist">
    <button type="button" class="sidebtn" data-side="rejected">__BELOWTXT__</button>
    <button type="button" class="sidebtn" data-side="kept">__ABOVETXT__</button>
    <button type="button" class="sidebtn" data-side="all">both</button>
  </span>
  <label class="pick">band
    <select id="bandsel"><option value="">any</option></select></label>
  <!-- HOW to draw from the chosen side, not only where. The spread is the
       measurement's own draw -- even over the bands. The other two are
       deterministic walks: what each means is written on the button in this
       stage's vocabulary, because a sheet of surest calls and a sheet of
       coin-flips look identical until the reader knows which was asked for. -->
  <span class="sides" id="draws" role="tablist">
    <button type="button" class="sidebtn on" data-draw="spread">spread</button>
    <button type="button" class="sidebtn" data-draw="least">least confident</button>
    <button type="button" class="sidebtn" data-draw="most">most confident</button>
  </span>
  <!-- Said out loud, not in a tooltip: a targeted page is drawn at one end
       of a band and the measurement multiplies a band's rate by the band's
       whole population, so these answers are held out of it. They are still
       finds, and they still go to the dataset. -->
  <span class="drawnote" id="drawnote" hidden></span>
  <button class="btn" id="fresh">&#8635; draw a new page</button>
</div>

<div class="grid" id="grid"></div>
<div class="empty" id="empty" hidden></div>
<!-- A page of a hundred crops is a long way from the toolbar, and the way
     out of it should be where the reading finishes, not where it started. -->
<div class="bar foot" id="foot">
  <button class="btn" id="prev2">&larr; back</button>
  <button class="btn go" id="next2">next page &rarr;</button>
  <span class="pos" id="pos2">&mdash;</span>
</div>
<div class="keys">
  <kbd>F</kbd> __YESTXT__ &nbsp; <kbd>2</kbd> __NOTXT__ &nbsp;
  <kbd>E</kbd> redraw the box &nbsp; <kbd>3</kbd> unsure &nbsp;
  <kbd>U</kbd> undo &nbsp;
  <kbd>&larr;</kbd><kbd>&rarr;</kbd> move &nbsp;
  <kbd>Enter</kbd> enlarge &nbsp; <kbd>N</kbd> next page
</div>
</div>

<div class="lb" id="lb" hidden>
  <div class="lbstage" id="lbstage"><img id="lbimg" alt="">
    <div class="boxwrap" id="boxwrap" hidden>
      <div class="mbox" id="mbox"></div>
      <div class="ebox" id="ebox">
        <i data-h="nw"></i><i data-h="ne"></i>
        <i data-h="sw"></i><i data-h="se"></i>
      </div>
    </div></div>
  <div class="lbcap"><span id="lbtxt"></span>
    <button id="lbedit">redraw the box</button>
    <button id="lbsave" hidden>save box</button>
    <button id="lbcancel" hidden>cancel</button>
    <button id="lbcopy">copy image id</button>
    <button id="lbclose">close</button></div>
  <div class="lbnote" id="lbnote" hidden>Drag a corner. This changes the crop
    a future model trains on &mdash; not what this one was judged on.</div>
</div>
<div class="toast" id="toast" hidden></div>
<div class="undotoast" id="undotoast" hidden></div>

<script>
var BANDS=__BANDS__,STAGE=__STAGE__,POS=__POS__,NEG=__NEG__,
    YES=__YES__,NO=__NO__,BELOW=__BELOW__,ABOVE=__ABOVE__,TITLE=__TITLE__,
    DEFAULT_BAND=__DEFBAND__,THRESH=__THRESH__;
/* WHICH POOL THIS PAGE IS. A key names a box only within one detector
   generation, so every request carries the generation and pool the page was
   served with -- the server refuses one that is not its own, and a tab left
   open across a switch is told to reload instead of answering for boxes it
   never showed. READONLY is a generation that takes no new pages (frozen, or
   its model moved on): answers can still be changed, nothing is drawn. */
var GEN=__GEN__,POOL=__POOL__,READONLY=__READONLY__,CLOSED=__CLOSED__;
function GQ(){return '&gen='+GEN+'&pool='+encodeURIComponent(POOL)}
var grid=document.getElementById('grid'),empty=document.getElementById('empty'),
    posEl=document.getElementById('pos'),lb=document.getElementById('lb'),
    lbimg=document.getElementById('lbimg'),lbtxt=document.getElementById('lbtxt');
/* -1 is NOT a crop. The page used to open with the first one ringed, which
   reads as a choice already made on your behalf before you have looked. */
/* Where to draw from by default depends on which model this is. A dog the
   gate said no to is gone, so that side is the one worth walking and the
   default is "below 0.5". The leash model's two errors cost the same -- it
   was promoted on balanced accuracy -- so defaulting to one side would
   contradict the sentence at the top of its own page telling you to read
   both. */
var page=null,idx=0,cur=-1,total=0,band=DEFAULT_BAND,busy=false,size=25,
    dirty=false;
/* HOW the next page is drawn, beside WHERE from. 'spread' is the
   measurement's own draw, even over the bands; 'least' walks the scores
   nearest the threshold outward, 'most' walks the far ends inward. It rides
   the band value on the wire -- band~mode -- so a stored page carries how it
   was chosen and the position line can say so. */
var mode='spread';
function wireBand(){return mode==='spread'?band:band+'~'+mode}
/* 'sheet' draws from the pool and is the only view that spends new crops.
   The other two read the ledger back, so you can look at what you answered
   and change it -- the ledger already took withdrawals; the only thing
   missing was a way to find the crop again. */
var view='sheet',anno='all',period='';

function toast(t){var e=document.getElementById('toast');e.textContent=t;
  e.hidden=false;clearTimeout(e._t);e._t=setTimeout(function(){e.hidden=true},1600)}
function esc(s){var d=document.createElement('div');d.textContent=s;return d.innerHTML}
/* textContent->innerHTML escapes & < > and NOT the quote, which is enough for
   text between tags and not enough for a title="". Usernames cannot hold one
   (accounts.USERNAME_RE), but a ledger is a file and a value out of a file is
   never trusted to a shape the reader has not checked. */
function att(s){return esc(s).replace(/"/g,'&quot;')}
function pctTxt(v){return (v*100).toFixed(1)+'%'}
function bandName(b){
  /* the draw mode travels inside the stored band value, so a page read back
     says not only which side it came from but how its crops were chosen --
     without this the position line called a sheet of surest calls a draw */
  var how='';
  if(typeof b==='string'&&b.indexOf('~')>=0){
    var q=b.split('~');b=/^\d+$/.test(q[0])?+q[0]:q[0];
    how=q[1]==='least'?' \u00b7 least confident':
        q[1]==='most'?' \u00b7 most confident':'';
  }
  if(typeof b==='number'&&BANDS[b])
    return BANDS[b][0].toFixed(1)+'–'+BANDS[b][1].toFixed(1)+how;
  /* A page drawn with no band at all was drawn from all of them -- the server
     reads a missing band exactly as 'all' -- and the early pages in the store
     carry one, so it cannot fall through to the below-the-line wording. */
  return (b==='kept'?ABOVE : (b==='all'||b==null)?'every band' : BELOW)+how;
}
function fmtn(n){return (n||0).toLocaleString('en-US')}
var CROP_SVG='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '+
  'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '+
  'stroke-linejoin="round" aria-hidden="true">'+
  '<path d="M6.5 2v15.5H22"/><path d="M2 6.5h15.5V22"/></svg>';
/* The ONE place a crop URL is built. There were three, each assembling the
   path by hand, and the stage prefix was added to one of them -- so every
   thumbnail on the leash page asked the gate for a crop it does not have and
   the grid came back as rows of alt text. */
/* What the model called this box. It is not stored on the row -- the score
   is, and the label is the score against the threshold -- so it is derived
   here rather than carried, which means the two can never disagree. */
function predOf(it){return (+it.p_dog>=THRESH)?POS:NEG}
function cropSrc(it){
  /* Crops are served with a day of cache, which is right for a picture that
     never changes -- and wrong the moment one does. A redrawn box carries a
     version so the browser fetches the new cut instead of the one it already
     has. */
  /* ...and the GENERATION is in the path, for the same reason: a day-cached
     picture under a URL that named only the key would show a gen-1 crop on
     a gen-2 tile of the same key, which is a different box. */
  return '/audit/crop/'+STAGE+'/g'+GEN+'/'+
    esc(String(it.key).replace('#','_'))+'.jpg'+(it.v?('?v='+it.v):'');
}

/* The verdict is sent the moment it is given and the card is marked from the
   local answer, not from a reload: a reviewer working through a page at speed
   must never wait on a round trip, and the ledger is append-only so a lost
   response costs one line, not the page. */
var lastUndo=null,toastT=null;
var VERDICT_TEXT={};VERDICT_TEXT[POS]='Flagged \u2014 '+YES;
VERDICT_TEXT[NEG]=NO;VERDICT_TEXT.unsure='Left as unsure';
function judge(i,verdict){
  if(i<0)return;
  var it=page.items[i]; if(!it)return;
  it.verdict=verdict;
  if(view!=='sheet'){
    /* In a review view the crop is not work to get through -- it is a record
       you came to look at. Answering again changes the record and leaves it
       where it is, so you can see what you changed. */
    paintCard(i);
    send(it.key,verdict,it);
    return;
  }
  /* EVERY answer takes the crop off the grid. The grid is the work left, not
     a record of what was answered -- a page of a hundred where the judged ones
     linger greyed out is a page you have to keep re-reading to find the ones
     you have not done. What was flagged is in the count above and in the
     dataset; what is on screen is what is still to do.
     The cursor does not walk on by itself either: it stays where it was put,
     because the page moving your selection for you is the page choosing. */
  hide(i);
  offerUndo(it,i,verdict);
  send(it.key,verdict,it);
}
/* The key, the answer and which pool -- nothing else. The band, the score
   and the box are the server's to look up from the page the key was drawn
   on: a value the client sends is a value a stale tab can get wrong. */
function send(key,verdict,it){
  fetch('/api/audit/verdict?stage='+STAGE+GQ(),{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key:key,verdict:verdict,gen:GEN,pool:POOL})})
    .then(function(r){return r.json()})
    .then(function(j){
      if(!j||!j.ok)toast('not recorded'+(j&&j.msg?' \u2014 '+j.msg:''));
      else {if(j.place_error)toast('recorded, not filed \u2014 '+j.place_error);
            loadStats();refreshWorkStrip()}})
    .catch(function(){toast('not recorded')});
}
function hide(i){
  var el=grid.children[i];
  if(el){el.style.display='none';el.setAttribute('data-gone','1')}
  left();
}
function unhide(i){
  var el=grid.children[i];
  if(el){el.style.display='';el.removeAttribute('data-gone')}
  left();
}
/* Pure: how many crops on this page are still unanswered. Kept separate from
   the redraw because setPos() wants the number too, and the two calling each
   other is a stack overflow rather than a layout. */
function remaining(){
  if(!page||!page.items)return 0;
  var n=0;
  for(var i=0;i<page.items.length;i++)if(!page.items[i].verdict)n++;
  return n;
}
function left(){
  var n=remaining(),e=document.getElementById('empty');
  if(page&&page.items&&page.items.length){
    if(n===0){e.hidden=false;
      e.textContent='Every crop on this page is done \u2014 next page \u2192'}
    else e.hidden=true;
  }
  setPos();
  return n;
}
function offerUndo(it,i,verdict){
  lastUndo={key:it.key,i:i};
  var t=document.getElementById('undotoast');
  t.innerHTML='<img src="'+cropSrc(it)+'" alt="">'+
    '<span class="tt"><b>'+(VERDICT_TEXT[verdict]||'Recorded')+'</b>'+
    esc(it.image_id)+'</span>'+
    '<button class="btn" id="undoB">Undo</button>';
  t.hidden=false;
  document.getElementById('undoB').onclick=undoLast;
  clearTimeout(toastT);
  /* five seconds and it stands -- it is already on disk either way */
  toastT=setTimeout(function(){lastUndo=null;t.hidden=true},5000);
}
/* An undo belongs to the page it was offered on. It holds an item INDEX, and
   a page arriving under it re-points that index at a different crop -- so
   undoing after a page turn cleared an unrelated tile and sent that crop's
   band and score as the metadata of the withdrawal. */
function dropUndo(){
  lastUndo=null;clearTimeout(toastT);
  document.getElementById('undotoast').hidden=true;
}
function undoLast(){
  var u=lastUndo; if(!u)return;
  dropUndo();
  var it=page.items[u.i];
  if(it){delete it.verdict;unhide(u.i);paintCard(u.i)}
  /* a withdrawal, not a third opinion: the ledger takes a null and the box
     goes back to unjudged */
  send(u.key,null,it);
  toast('put back');
}
function paintCard(i){
  var el=grid.children[i],it=page.items[i]; if(!el||!it)return;
  /* POS and NEG, never the words themselves. These were the gate's 'dog' and
     'not_dog' spelled out, so on the leash page nothing a person answered
     ever matched: a leashed find and an unleashed one painted the same grey card,
     neither button lit, and the review view -- whose whole job is reading
     back what you recorded -- could not say which answer was on record. */
  el.className='card'+(it.verdict&&it.verdict!==POS?' done':'')+
    (it.verdict===POS?' said-yes':it.verdict===NEG?' said-no':'')+
    (i===cur?' cur':'');
  var b=el.querySelectorAll('.act');
  b[0].classList.toggle('on',it.verdict===POS);
  b[1].classList.toggle('on',it.verdict===NEG);
  /* the third button is the crop mark, not the unsure verdict it replaced --
     it was still being lit for 'unsure', which reads as a box you redrew */
  b[2].classList.toggle('on',!!it.corrected);
  el.style.boxShadow=i===cur?'0 0 0 2px var(--acc)':'';
}
function render(){
  if(!page||!page.items.length){
    grid.innerHTML='';empty.hidden=false;
    /* which view is empty decides what the emptiness MEANS: drawing a page
       adds unjudged crops and cannot produce an annotation, so telling the
       "my annotations" view to draw one was instructions that do not lead
       to the thing the view shows */
    /* ...and under a filter the emptiness belongs to the SLICE, not to the
       ledger. Pointing a reviewer who has judged 344 crops at the sheet
       because none of them landed today is an answer to a question nobody
       asked; the review queue says the same thing in the same words. */
    var narrowed=(anno!=='all'?'with that verdict':'')+
      (anno!=='all'&&period?' ':'')+(period?'in this period':'');
    empty.textContent=view!=='sheet'
      ? (narrowed
         ? 'Nothing judged '+narrowed+' — widen the filters to see the rest.'
         : 'Nothing judged at this stage yet — verdicts land here as you '+
           'record them on the sheet.')
      : READONLY
      ? 'No pages to show \u2014 '+(CLOSED||'this audit takes no new pages')+'.'
      : page&&page.exhausted
      ? 'No sequences left to draw in this band. Every one has been shown.'
      : 'Nothing here yet. Draw a page.';
    return;
  }
  empty.hidden=true;
  /* A frame that would not open is a shorter page, and a shorter page with
     no explanation reads as crops that failed to load. */
  var dr=page.dropped||0;
  posEl.title=dr?dr+' of this page\u2019s frames could not be opened '+
    '(usually a jpg pruned off a drive after the sweep read it)':'';
  grid.innerHTML=page.items.map(function(it,i){
    var lo=BANDS[it.band][0],hi=BANDS[it.band][1];
    return '<div class="card" data-i="'+i+'">'+
      '<div class="shot" data-zoom="'+i+'">'+
        '<img loading="lazy" src="'+cropSrc(it)+
        '" alt="box '+esc(it.key)+'">'+
        (it.corrected?'<span class="redrawn" title="you redrew this box; '+
          'the training crop uses your framing, the measurement uses the '+
          'model\u2019s">redrawn</span>':'')+
        /* Only where there IS an answer on record. An unjudged box on the
           sheet has nobody to name, and a byline over one would read as a
           verdict somebody had already given. */
        (it.by?'<span class="by" title="judged by '+att(it.by)+
          '">'+esc(it.by)+'</span>':'')+
        '<span class="ptag '+(predOf(it)===POS?'yes':'no')+
        '" title="what the model called it: '+predOf(it)+', scoring '+
        it.p_dog.toFixed(3)+' for '+POS+'">'+esc(predOf(it))+'</span>'+
        '<span class="pchip" title="the model scored this '+
        it.p_dog.toFixed(3)+' for '+POS+'; band '+lo.toFixed(1)+'-'+
        hi.toFixed(1)+'">'+
        it.p_dog.toFixed(3)+'</span></div>'+
      '<div class="acts">'+
        '<button class="act m" data-v="'+POS+'" data-i="'+i+'">'+YES+'</button>'+
        '<button class="act c" data-v="'+NEG+'" data-i="'+i+'">'+NO+'</button>'+
        '<button class="act e" data-edit="'+i+'" aria-label="Redraw this box" '+
        'title="redraw this box '+
        '\u2014 changes the crop a future model trains on, not what this one '+
        'was judged on">'+CROP_SVG+'</button>'+
      '</div></div>';
  }).join('');
  for(var i=0;i<page.items.length;i++){
    paintCard(i);
    /* Whether a crop is still to do is the ITEM's verdict, not a display
       style on a card. It was kept only on the node, which this function has
       just replaced, so saving a redrawn box put every crop already answered
       on the page back on the sheet to be read through again. */
    if(view==='sheet'&&page.items[i].verdict)hide(i);
  }
}
function move(d){
  if(!page||!page.items.length)return;
  /* the first arrow press selects rather than moving from an assumed first */
  if(cur<0){cur=d>0?0:page.items.length-1}
  else cur=Math.max(0,Math.min(page.items.length-1,cur+d));
  for(var i=0;i<page.items.length;i++)paintCard(i);
  var el=grid.children[cur];
  if(el&&el.scrollIntoView)el.scrollIntoView({block:'nearest'});
}
/* Which band the crops ON SCREEN came from. The side control describes the
   next draw, and a stored page was drawn with a band of its own -- so one
   press of "back" across the boundary announced a sheet of crops the gate
   KEPT as "what it rejected", on the one line whose job is saying which side
   of the threshold you are reading. The page document is the authority. */
function shownBand(){return (page&&'band' in page)?page.band:band}
function setPos(){
  /* `band` is a band index OR a side of the threshold, so it cannot be
     indexed into BANDS without asking which it is -- doing that threw and
     took the whole page down. */
  posEl.textContent=total?('page '+(idx+1)+' of '+total+
    (view!=='sheet'?' \u00b7 my annotations':'')+
    (page&&page.dropped?' \u00b7 '+page.dropped+' unreadable':'')+
    /* and annotations are not a band of anything -- they are the ledger read
       back under a verdict filter, so naming a band beside them described
       them by a control that does not touch them */
    (view==='sheet'?' \u00b7 '+bandName(shownBand()):'')+
    (page&&page.items&&page.items.length?' \u00b7 '+remaining()+' left':'')):'—';
  ['prev','prev2'].forEach(function(id){
    document.getElementById(id).disabled=busy||idx<=0});
  /* a closed generation has no page after its last one to draw */
  ['next','next2'].forEach(function(id){
    document.getElementById(id).disabled=busy||
      ((view!=='sheet'||READONLY)&&idx+1>=total)});
  var f=document.getElementById('foot');
  if(f)f.hidden=!(page&&page.items&&page.items.length);
  var p2=document.getElementById('pos2');
  if(p2)p2.textContent=posEl.textContent;
}
function show(doc,at,tot){
  /* the crop the toast is offering to put back is on the page being replaced */
  dropUndo();
  page=doc;idx=at;total=tot;cur=-1;render();setPos();left();
}
function loadJudged(at){
  busy=true;setPos();
  /* the period rides the verdict filter -- which~period -- the same way the
     draw mode rides the band, so the route passes one string through */
  fetch('/api/audit/judged?stage='+STAGE+GQ()+'&which='+
        encodeURIComponent(anno+(period?'~'+period:''))+'&page='+at+'&n='+size)
    .then(function(r){return r.json()})
    .then(function(j){
      busy=false;
      if(!j){toast('failed');setPos();return}
      counts(j.counts);
      show({index:j.page,items:j.items,dropped:0},j.page,j.pages||1);
    })
    .catch(function(){busy=false;toast('failed');setPos()});
}
/* The badge follows the VIEW. `all` is what the annotations list is showing
   -- narrowed by the period when one is set -- and `ledger` is the whole
   ledger; the period control is hidden on the sheet, so leaving today's
   sixteen on the tab there is a number with nothing on screen to explain
   it. */
var annoN=0,ledgerN=0;
function counts(c){
  if(!c)return;
  annoN=c.all||0;
  ledgerN=(c.ledger==null?c.all:c.ledger)||0;
  paintNAll();
}
function paintNAll(){
  var b=document.getElementById('nAll');
  if(b)b.textContent=fmtn(view==='sheet'?ledgerN:annoN);
}
function load(at){
  if(view!=='sheet')return loadJudged(at);
  busy=true;setPos();
  fetch('/api/audit/page?stage='+STAGE+GQ()+'&i='+at+'&n='+size+
        (band==null?'':'&band='+encodeURIComponent(wireBand()))).then(function(r){return r.json()})
    .then(function(j){busy=false;if(!j||j.error){toast(j&&j.error||'failed');setPos();return}
      show(j.page,j.index,j.total)})
    .catch(function(){busy=false;toast('failed');setPos()});
}
function draw(){
  if(READONLY){toast(CLOSED||'this audit takes no new pages');return}
  busy=true;setPos();
  document.getElementById('fresh').textContent='cutting…';
  fetch('/api/audit/draw?stage='+STAGE+GQ(),{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({band:wireBand(),n:size,gen:GEN,pool:POOL})})
    .then(function(r){return r.json()})
    .then(function(j){busy=false;
      document.getElementById('fresh').textContent='↻ draw a new page';
      if(!j||j.error){toast(j&&j.error||'failed');setPos();return}
      dirty=false;show(j.page,j.index,j.total);loadStats()})
    .catch(function(){busy=false;
      document.getElementById('fresh').textContent='↻ draw a new page';
      toast('failed');setPos()});
}
function loadStats(){
  fetch('/api/audit/stats?stage='+STAGE+GQ()).then(function(r){return r.json()}).then(paintStats)
    .catch(function(){});
}
/* WHOSE ANSWERS, AND ALL OF THEM. Two facts the page could not answer
   before: what this reader has contributed to each class, and what the sheet
   holds in each class. Drawn as one scale per scope rather than four
   figures, because the number that matters on a two-class question is where
   the split falls -- see the note over .split in the stylesheet. */
function splitRow(label,o,pos,neg,n,words){
  var a=+o[pos]||0,b=+o[neg]||0,u=Math.max(0,n-a-b);
  var pc=function(v){return n?(v/n*100).toFixed(2):'0'};
  return '<div class="sprow'+(n?'':' nil')+'">'+
    '<span class="sprl">'+esc(label)+'</span>'+
    '<b class="spn spna">'+fmtn(a)+'</b>'+
    '<span class="spbar" title="'+att(
      fmtn(a)+' '+(words[pos]||pos)+
      (u?' \u00b7 '+fmtn(u)+' unsure':'')+
      ' \u00b7 '+fmtn(b)+' '+(words[neg]||neg))+'">'+
      '<i class="sa" style="width:'+pc(a)+'%"></i>'+
      '<i class="su" style="width:'+pc(u)+'%"></i>'+
      '<i class="sb" style="width:'+pc(b)+'%"></i></span>'+
    '<b class="spn spnb">'+fmtn(b)+'</b></div>';
}
function paintSplit(sp){
  var box=document.getElementById('split');
  if(!box)return;
  var all=(sp&&sp.all)||{},mine=(sp&&sp.mine)||{},words=(sp&&sp.words)||{};
  var sum=function(o){var t=0;for(var k in o)t+=+o[k]||0;return t};
  var nAll=sum(all),nMine=sum(mine);
  if(!sp||!nAll){box.hidden=true;box.innerHTML='';return}
  /* mine is a subset of all, so equal totals mean the two rows would be the
     same bar drawn twice. One row and a plain sentence instead -- which is
     also the answer to "am I the only one working on this". */
  var alone=nMine===nAll;
  box.innerHTML=
    '<div class="spax"><span class="spxa">'+esc(words[sp.positive]||
      sp.positive)+'</span>'+
    (alone?'<span class="spxn">every answer here is yours</span>':'')+
    '<span class="spxb">'+esc(words[sp.negative]||sp.negative)+'</span></div>'+
    splitRow(alone?'you':'you',mine,sp.positive,sp.negative,nMine,words)+
    (alone?'':splitRow('everyone',all,sp.positive,sp.negative,nAll,words));
  box.hidden=false;
}
function paintStats(s){
  if(!s)return;
  paintSplit(s.split);
  counts(s.counts||{all:s.judged});
  var r=document.getElementById('rate'),ci=document.getElementById('ci'),
      rej=s.rejected||{},kept=s.kept||{};
  /* Work done counts every answer, including the ones off a targeted sheet
     -- those are held out of the RATES, not out of what you did. The rate
     block below says how many, so the two numbers never disagree silently. */
  document.getElementById('judged').textContent=fmtn((s.judged||0)+(s.aimed||0));
  /* How much of what was SHOWN came back. The sheets record every crop put in
     front of you and the ledger records the ones you answered: 63 of 1,175 the
     first time the two were compared, and between 1.7% and 10.2% band by band.
     A share off a sheet nobody finished is a share of the crops somebody chose
     to click, and on this page the one worth clicking is the one that already
     looks like a dog -- so it is a ceiling, and it says so where it shows. */
  var sh=s.sheets||{},shr=sh.shown?sh.answered/sh.shown:null,
      /* not `rej.answered<rej.shown` on its own: with no sheet on record there
         is nothing to be short of, and a bound nobody can check is worse than
         the plain number */
      ceil=!!rej.shown&&rej.answered<rej.shown,
      ar=document.getElementById('ansrate'),aw=document.getElementById('answ');
  if(ar)ar.textContent=shr===null?'\u2014':pctTxt(shr);
  if(aw)aw.textContent=shr===null
    ? 'no sheet on record for these'
    : fmtn(sh.answered)+' of '+fmtn(sh.shown)+' crops on your sheets'+
      (sh.unrecorded?' \u00b7 '+fmtn(sh.unrecorded)+
        ' more judged before the sheets were kept':'');
  var fl=document.getElementById('figline');
  /* The two errors split, because they are not the same error and this page
     was built around that. Below the line a wrong answer is a false negative
     -- something thrown away, which nothing downstream will ever see again.
     Above it a wrong answer is a false positive, which costs a click. One
     total hid which of the two the run was actually making. */
  if(fl){
    fl.title=s.judged
      ? 'false negatives scored below '+THRESH+' and you answered '+YES+
        '; false positives scored above it and you answered '+NO
      : '';
    /* Crops answered off a least/most-confident sheet are in none of these
       numbers -- that draw picks one end of a band on purpose, and every
       rate here is multiplied by its band's whole population. Saying so on
       the same line is the difference between holding them out and hiding
       them. */
    var aim=s.aimed||0,
        fn=(rej.wrong||0)+(rej.aimed_wrong||0),
        fp=(kept.wrong||0)+(kept.aimed_wrong||0),
        aimt=aim?' \u00b7 <b>'+fmtn(aim)+'</b> of those came off a '+
      'targeted draw and are held out of the rates':'';
    fl.innerHTML=s.judged
      ? '<b>'+fmtn(s.judged+aim)+'</b> judged'+
        (shr===null?'':', <b>'+pctTxt(shr)+'</b> of what you were shown')+
        ' \u00b7 <b>'+fmtn(fn)+'</b> false negative'+
        (fn===1?'':'s')+
        ', <b>'+fmtn(fp)+'</b> false positive'+
        (fp===1?'':'s')+
        ' \u00b7 '+(ceil?'at most ':'')+
        '<b>'+pctTxt(rej.rate||0)+
        '</b> of what it '+(STAGE==='gate'?'rejected':'called '+NO)+aimt
      : (aim?'<b>'+fmtn(aim)+'</b> judged on targeted draws \u2014 those are '+
             'finds, not measurement; draw a spread to start the numbers'
           : 'nothing judged yet \u2014 the numbers fill in as you go');
  }
  /* and a find is a find however it was drawn: a dog pulled out of the
     surest corner of band 0 is one the gate really threw away */
  document.getElementById('found').textContent=
    ((rej.wrong||0)+(rej.aimed_wrong||0))+' the model got wrong below '+THRESH;
  /* The headline is the one number the page exists to produce: how many dogs
     the gate threw away. It used to read "missed dogs 100.0% -- 3,945,390
     dogs across 3,945,390 rejected boxes", which is what a rate of 1.0 off
     five crops extrapolates to, stated as though it were known. An estimate
     from a handful of crops is not a count of four million things, so the
     extrapolation is only shown once there is enough behind it to mean
     anything, and it is always written as a range. There are two ways to have
     too little behind it and they are guarded in that order: too few answers,
     and answers off a sheet nobody finished. */
  if(!rej.judged){r.textContent='—';
    ci.textContent='judge some crops below '+THRESH+' and this starts counting'}
  else{
    /* An upper bound said out loud beats a point estimate that is wrong, so
       the ceiling rides on the number itself and the extrapolated range is not
       printed under it at all: a 95% interval over the crops somebody chose to
       click is arithmetic about a population nobody sampled, and it was the
       part of this block that read as rigour. */
    if(ceil)r.innerHTML=pctTxt(rej.rate||0)+
      ' <span class="upto">at most</span>';
    else r.textContent=pctTxt(rej.rate||0);
    if(rej.judged<20)
      ci.textContent='from '+rej.judged+' crops — too few to put a number on '+
        fmtn(rej.boxes)+' boxes yet';
    else if(ceil)
      ci.textContent=fmtn(rej.answered)+' of the '+fmtn(rej.shown)+' crops '+
        'shown below '+THRESH+' came back — the rest were scrolled past, so '+
        'this is a ceiling on the '+fmtn(rej.boxes)+' boxes below the line, '+
        'not an estimate';
    else{
      var lo=0,hi=0,pop=0;
      (s.bands||[]).forEach(function(b){
        if(b.kept||!b.judged)return;
        lo+=b.lo95*b.boxes; hi+=b.hi95*b.boxes; pop+=b.boxes;
      });
      /* "boxes below the line", not "it rejected": below the threshold is the
         one description that is true of both models, and the leash page was
         telling a reader its 743,120 unleashed calls had been rejected. */
      ci.textContent='somewhere between '+
        fmtn(Math.round(lo/(pop||1)*rej.boxes))+' and '+
        fmtn(Math.round(hi/(pop||1)*rej.boxes))+' of the '+
        fmtn(rej.boxes)+' boxes below the line';
    }
  }
  /* One axis, 0 to 100%, with the gate's own threshold drawn on it. The share
     of a band that really is a dog is what the model is trying to predict, so
     against the band's own score it reads as a calibration curve: it should
     climb, and where it crosses 50% is where the threshold belongs. */
  var pi=s.pool_info||{},warn=document.getElementById('poolwarn');
  if(warn){
    /* A frozen generation is not behind anything -- the live store numbers
       other boxes -- and a pool whose store has been judged by another model
       since is a different audit: both say what they are and never
       "rebuild", which would re-key every answer here. */
    /* another detector generation numbers other boxes: never "rebuild" */
    warn.textContent=pi.frozen||pi.model_moved
      ? String(pi.message||'')
      : pi.gen_mismatch
      ? 'This pool is gen-'+pi.pool_gen+' and the store is now gen-'+
        pi.plan_gen+' \u2014 start a new audit dir, do not rebuild this one.'
      : pi.stale
      ? 'This pool was cut from '+pi.shards+' shards and the run has written '+
        pi.shards_now+' since \u2014 the counts below are a snapshot of part '+
        'of the store, not all of it. Rebuild the pool to take them in.'
      : pi.unknown
        ? 'This pool does not record what it was cut from. Rebuild it to find '+
          'out whether it still covers the whole run.'
        : '';
    warn.hidden=!warn.textContent;
  }
  /* The answer rate belongs BESIDE each band, not in one sentence over the
     whole table: it ran from 1.7% to 10.2% across these ten rows, so it is not
     a constant that cancels, and a row read off 1 crop in 59 is not the same
     measurement as one read off 14 in 176. */
  function ansTxt(b){return b.shown
    ? '<b>'+fmtn(b.answered)+'</b>/'+fmtn(b.shown)
    : '—'}
  /* A targeted page lands entirely inside one band, so a band can hold a
     pile of answers and no sample. Neither the share nor the sheet count on
     this row includes them, and a row silent about it would read as work
     that was never done. */
  function aimTxt(b){return b.aimed?' · '+fmtn(b.aimed)+' aimed':''}
  /* THE SAME FIX AS THE ci SENTENCE ABOVE, WHICH REACHED ONE CALL SITE.
     Every word in this table used to be the gate's: "score the gate gave",
     "share that really are dogs", "threw away", "where the gate draws its
     line" -- all four rendered unchanged on /audit/leash, where the scores
     belong to the leash model, the share is of dogs called LEASHED, and
     nothing is thrown away at all (the 273,969 boxes below its threshold are
     dogs it called unleashed, and every one of them stays in the store). The
     stage's own words are three variables away, so they are used.
     `answered YES` rather than "really are X": it is what the number IS -- k
     verdicts out of n on crops somebody chose to click -- and it needs no
     plural, which POS ('dog', 'leashed') cannot supply for both stages. */
  document.getElementById('bands').innerHTML=
    '<div class="bhead"><span>score the '+TITLE+' gave</span>'+
    '<span>in the store</span>'+
    '<span>share you answered '+YES+', with its 95% interval</span>'+
    '<span class="ax">flagged</span>'+
    '<span class="ax">answered</span></div>'+
    (s.bands||[]).map(function(b){
      /* "below the line", not "threw away" -- the one description of this
         side that is true of both models. Same wording as the ci sentence. */
      var side=b.kept?' above the line':' below the line';
      if(!b.judged)return '<div class="brow nil"><span class="bname">'+
        b.lo.toFixed(1)+'–'+b.hi.toFixed(1)+'</span>'+
        '<span class="bwhat">'+fmtn(b.boxes)+side+'</span>'+
        '<div class="btrack'+(b.kept?' kept':'')+'"></div>'+
        '<span class="bval bnil">'+(b.aimed?'targeted only':'none seen')+
        '</span>'+
        '<span class="bans" title="'+(b.aimed?fmtn(b.aimed)+' answered off a '+
          'least/most-confident sheet, which is not a sample of this band':'')+
        '">'+ansTxt(b)+aimTxt(b)+'</span></div>';
      function at(v){var x=(+v||0)*100;
        return Math.max(0,Math.min(100,x!==x?0:x))}
      var l=at(b.lo95),h=at(b.hi95),m=at(b.rate);
      return '<div class="brow'+(b.dogs?'':' bzero')+'">'+
        '<span class="bname">'+b.lo.toFixed(1)+'–'+b.hi.toFixed(1)+'</span>'+
        '<span class="bwhat">'+fmtn(b.boxes)+side+'</span>'+
        '<div class="btrack'+(b.kept?' kept':'')+'" title="'+b.dogs+' of '+
          b.judged+' answered '+YES+' — the bar is the 95% interval, the tick '+
          'is the estimate'+(b.shown?', off '+b.answered+' of the '+b.shown+
            ' crops this band put on a sheet':'')+'">'+
          '<div class="bci" style="left:'+l.toFixed(2)+'%;width:'+
            Math.max(0.6,h-l).toFixed(2)+'%"></div>'+
          '<div class="bdot" style="left:'+m.toFixed(2)+'%"></div></div>'+
        '<span class="bval"><b>'+b.dogs+'</b>/'+b.judged+'</span>'+
        '<span class="bans" title="'+(b.aimed?fmtn(b.aimed)+' more answered '+
          'off a least/most-confident sheet — one end of this band, so in '+
          'neither number on this row':'')+'">'+ansTxt(b)+aimTxt(b)+
        '</span></div>';
    }).join('')+
    '<div class="bfoot"><span class="axis"><span>0%</span>'+
    '<span>50% — where the '+TITLE+' draws its line</span>'+
    '<span>100%</span></span></div>';
}
/* clicks */
grid.addEventListener('click',function(e){
  var ed=e.target.closest&&e.target.closest('[data-edit]');
  if(ed){openEditor(+ed.getAttribute('data-edit'));return}
  var z=e.target.closest&&e.target.closest('[data-zoom]');
  if(z){zoom(+z.getAttribute('data-zoom'));return}
  var a=e.target.closest&&e.target.closest('.act');
  if(a){cur=+a.getAttribute('data-i');judge(cur,a.getAttribute('data-v'))}
});
var sizeSel=document.getElementById('size'),bandSel=document.getElementById('bandsel'),
    sideEl=document.getElementById('sides'),drawsEl=document.getElementById('draws');
/* What each draw MEANS, in this stage's own words -- a sheet of the model's
   surest calls and a sheet of its coin-flips look identical, so the choice
   has to say which crops it puts up before anyone reads answers off them. */
var DRAW_TITLE={
  spread:'an even draw across the score bands \u2014 the measurement\u2019s '+
    'own sample',
  least:'the '+TITLE+'\u2019s least confident calls \u2014 scores nearest '+
    THRESH+', where it could barely decide',
  most:'the '+TITLE+'\u2019s surest calls \u2014 scores near 0 for '+BELOW+
    ', near 1 for '+ABOVE+', and both ends on \u201cboth\u201d'};
(function(){
  var bs=drawsEl.querySelectorAll('.sidebtn');
  for(var i=0;i<bs.length;i++)
    bs[i].title=DRAW_TITLE[bs[i].getAttribute('data-draw')]||'';
})();
for(var bi=0;bi<BANDS.length;bi++){
  var o=document.createElement('option');
  o.value=bi;o.textContent=BANDS[bi][0].toFixed(1)+' \u2013 '+
    BANDS[bi][1].toFixed(1);
  bandSel.appendChild(o);
}
/* `band` is EITHER a side of the threshold or one band index. The two
   controls show one state between them: picking a side clears the band,
   picking a band lights the side that contains it, and nothing can be set to
   a pair that means an empty page. */
function sideOf(b){
  if(typeof b!=='number')return b;
  return BANDS[b][0]>=THRESH?'kept':'rejected';
}
function paintFilter(){
  var on=sideOf(band),bs=sideEl.querySelectorAll('.sidebtn');
  for(var i=0;i<bs.length;i++)
    bs[i].classList.toggle('on',bs[i].getAttribute('data-side')===on);
  bandSel.value=(typeof band==='number')?String(band):'';
  var ds=drawsEl.querySelectorAll('.sidebtn');
  for(var j=0;j<ds.length;j++)
    ds[j].classList.toggle('on',ds[j].getAttribute('data-draw')===mode);
  /* and the mode is remembered across sessions, so what it costs cannot be
     a thing you were told once when you pressed the button */
  var dn=document.getElementById('drawnote');
  if(dn){
    dn.textContent=mode==='spread'?'':
      'answers here are finds, not measurement — a page drawn from one '+
      'end of a band is held out of the rates';
    dn.hidden=!dn.textContent||READONLY;
  }
}
/* Both choices are remembered. Working through an audit is a long sitting and
   re-picking them after every reload is a tax on the only thing this page is
   for. */
try{
  var sv=localStorage.getItem('sdAuditSize:'+STAGE);
  if(sv&&/^(25|50|75|100)$/.test(sv))sizeSel.value=sv;
  var bv=localStorage.getItem('sdAuditBand:'+STAGE);
  if(bv==='rejected'||bv==='kept'||bv==='all')band=bv;
  else if(bv!==null&&bv!==''&&+bv>=0&&+bv<BANDS.length)band=+bv;
  var dv=localStorage.getItem('sdAuditDraw:'+STAGE);
  if(dv==='least'||dv==='most')mode=dv;
}catch(_){}
size=+sizeSel.value||25;
paintFilter();
function rememberBand(){
  try{localStorage.setItem('sdAuditBand:'+STAGE,String(band))}catch(_){}
}
sizeSel.addEventListener('change',function(){
  size=+sizeSel.value||25;dirty=true;
  try{localStorage.setItem('sdAuditSize:'+STAGE,String(size))}catch(_){}
  /* The annotations re-page on the spot, the way the verdict filter beside
     them does. They are a read-back of the ledger paged by index, so keeping
     the index while the size changed under it stepped over a block of
     records -- page 3 of 5 at 25 became the last page at 50 and twenty-five
     annotations were passed with nothing saying so. The sheet waits, because
     there a new size is a new draw. */
  if(view!=='sheet'){idx=0;load(0);return}
  toast(size+' crops on the next page');
});
/* A filter is a question, and it gets answered when it is asked. Both controls
   used to set `band` and arm the draw button, so the crops on screen stayed the
   ones the LAST filter drew until you clicked a second time -- the page read
   "what it kept" over a sheet of rejections.

   Debounced, because a draw is not free: clicking through rejected, kept and
   both is one question, and each cut spends a page of sample the pool never
   offers again. And a filter the sheet was already drawn from redraws nothing,
   for the same reason. */
var filterT=null;
function applyFilter(){
  clearTimeout(filterT);
  filterT=setTimeout(function go(){
    filterT=null;
    if(busy){filterT=setTimeout(go,150);return}   /* let a cut in flight land */
    if(READONLY){toast(CLOSED||'this audit takes no new pages');return}
    if(view!=='sheet'){
      /* the ledger read-back is paged by index and filtered by verdict, not by
         the model's score -- so say where the choice landed rather than
         re-fetching a list it cannot change */
      toast(bandName(wireBand())+' — applies to the sheet');
      return;
    }
    var was=(page&&'band' in page)?page.band:null;
    if(was===wireBand()){dirty=false;return}
    draw();
  },250);
}
sideEl.addEventListener('click',function(e){
  var b=e.target.closest&&e.target.closest('.sidebtn');
  if(!b)return;
  band=b.getAttribute('data-side');dirty=true;rememberBand();paintFilter();
  applyFilter();
});
/* remembered and applied exactly the way the band is: a redraw on selection,
   debounced, and never a draw the sheet on screen already answers */
drawsEl.addEventListener('click',function(e){
  var b=e.target.closest&&e.target.closest('.sidebtn');
  if(!b)return;
  mode=b.getAttribute('data-draw')||'spread';dirty=true;
  try{localStorage.setItem('sdAuditDraw:'+STAGE,mode)}catch(_){}
  paintFilter();applyFilter();
});
document.getElementById('anno').addEventListener('change',function(){
  anno=this.value;idx=0;load(0);
});
/* The two fields ARE the filter; `period` is what they spell. Either side
   may be empty -- 'from' alone is everything since that morning, 'to' alone
   everything up to that midnight -- and the far date covers its whole day,
   which the server decides so that all three surfaces agree about it. */
function periodValue(){
  var a=document.getElementById('pfrom'),b=document.getElementById('pto'),
      x=a?a.value:'',y=b?b.value:'';
  return (x||y)?(x+'..'+y):'';
}
function periodChanged(){
  period=periodValue();
  document.getElementById('pclr').hidden=!period;
  idx=0;load(0);
}
['pfrom','pto'].forEach(function(id){
  document.getElementById(id).addEventListener('change',periodChanged);
});
document.getElementById('pclr').addEventListener('click',function(){
  document.getElementById('pfrom').value='';
  document.getElementById('pto').value='';
  periodChanged();
});
bandSel.addEventListener('change',function(){
  band=bandSel.value===''?sideOf(band)||DEFAULT_BAND:+bandSel.value;
  dirty=true;rememberBand();paintFilter();
  applyFilter();
});
function goNext(){
  if(view!=='sheet'||READONLY){if(idx+1<total)load(idx+1);return}
  /* Ask for the next page and let the server decide whether it already has
     one. Deciding here meant deciding from a `total` counted BEFORE the
     prefetch that was started to serve this very click, so it was always one
     short: every Next drew a fresh page, paid the twenty seconds the
     prefetch exists to avoid, and stepped over the queued page -- whose
     boxes and sequences are reserved the moment they are chosen and never
     come round again. Only a changed band or size draws now. */
  if(dirty)draw();else load(idx+1);
}
function goPrev(){if(idx>0)load(idx-1)}
['next','next2'].forEach(function(id){
  document.getElementById(id).addEventListener('click',goNext)});
['prev','prev2'].forEach(function(id){
  document.getElementById(id).addEventListener('click',goPrev)});
document.getElementById('fresh').addEventListener('click',draw);
document.getElementById('views').addEventListener('click',function(e){
  var b=e.target.closest&&e.target.closest('.viewbtn');
  if(!b)return;
  view=b.getAttribute('data-view');
  var all=document.querySelectorAll('.viewbtn');
  for(var i=0;i<all.length;i++)
    all[i].classList.toggle('on',all[i]===b);
  /* drawing new crops, and choosing where to draw them from, are things only
     the sheet does; filtering annotations only means anything in the other */
  var sheet=view==='sheet';
  document.getElementById('fresh').hidden=!sheet||READONLY;
  document.getElementById('sides').hidden=!sheet||READONLY;
  document.getElementById('draws').hidden=!sheet||READONLY;
  var dn=document.getElementById('drawnote');
  if(dn)dn.hidden=!sheet||mode==='spread'||READONLY;
  paintNAll();
  document.getElementById('annowrap').hidden=sheet;
  document.getElementById('periodwrap').hidden=sheet;
  idx=0;load(0);
});
/* lightbox */
function zoom(i){
  var it=page&&page.items[i]; if(!it)return;
  cur=i;lbimg.src=cropSrc(it);
  lbtxt.textContent=it.image_id+' · box '+it.det_idx+' · scored '+
    it.p_dog.toFixed(3)+' · '+it.drive;
  lb.hidden=false;
}
/* ── redrawing a box ──
   Everything here is in VIEW pixels -- the coordinates of the picture on
   screen. The server sends the offset and scale that turn those back into the
   store's original pixels, and does that conversion itself, because the
   client has no business deciding where in an 8000px frame a box lands. */
var EDIT={on:false,meta:null,box:null,drag:null,url:null};
var boxwrap=document.getElementById('boxwrap'),ebox=document.getElementById('ebox'),
    mbox=document.getElementById('mbox'),lbstage=document.getElementById('lbstage');
function edParts(){return [document.getElementById('lbedit'),
  document.getElementById('lbsave'),document.getElementById('lbcancel'),
  document.getElementById('lbnote')]}
function edShow(on){
  var p=edParts();
  p[0].hidden=on;p[1].hidden=!on;p[2].hidden=!on;p[3].hidden=!on;
  boxwrap.hidden=!on;EDIT.on=on;
}
/* View pixels are not screen pixels. The picture is served at up to 1100px
   and then CSS fits it to the window -- max-width:92vw, max-height:80vh -- so
   on any screen where that shrinks it, a box drawn at its view coordinates
   lands somewhere else entirely, further down and to the right by exactly the
   ratio. Everything is stored in view pixels and drawn through this. */
function edK(){
  var m=EDIT.meta;
  if(!m||!m.view_w||!lbimg.clientWidth)return 1;
  return lbimg.clientWidth/m.view_w;
}
function edPaint(){
  if(!EDIT.box||!EDIT.meta)return;
  var k=edK(),b=EDIT.box,m=EDIT.meta.model_box;
  function put(el,r){
    el.style.left=(r[0]*k)+'px';el.style.top=(r[1]*k)+'px';
    el.style.width=Math.max(2,(r[2]-r[0])*k)+'px';
    el.style.height=Math.max(2,(r[3]-r[1])*k)+'px';
  }
  put(ebox,b);put(mbox,m);
}
/* From the sheet straight into the editor. zoom() first so the lightbox is
   open and captioned; edStart() then swaps the picture for the window on the
   frame, which is a different image and would otherwise flash the crop. */
function openEditor(i){
  if(i==null||i<0)return;
  zoom(i);
  edStart();
}
function edStart(){
  var it=page&&page.items[cur]; if(!it)return;
  /* One request. The geometry comes back in a header on the picture itself,
     because both are products of the same decode and asking twice meant
     opening an 8000x4000 frame twice for one click. */
  fetch('/audit/frame/'+STAGE+'/g'+GEN+'/'+it.key.replace('#','_')+'.jpg'+
        '?pool='+encodeURIComponent(POOL))
    .then(function(r){
      if(!r.ok)throw 0;
      var m=JSON.parse(r.headers.get('X-Audit-Meta')||'null');
      return r.blob().then(function(b){return [m,URL.createObjectURL(b)]});
    })
    .then(function(pair){
      var m=pair[0];
      if(!m||!m.box){toast('cannot open that frame');return}
      /* Cutting the window on the frame takes seconds off a cold drive, and
         the reader can close the lightbox or move to another crop while it
         is being cut. Arming the editor then would open it over a crop it
         was never asked for, holding this one's offsets. */
      var now=page&&page.items[cur];
      if(lb.hidden||!now||now.key!==it.key){URL.revokeObjectURL(pair[1]);return}
      EDIT.meta=m;EDIT.box=m.box.slice();EDIT.start=m.box.slice();
      edDirty();
      if(EDIT.url)URL.revokeObjectURL(EDIT.url);
      EDIT.url=pair[1];
      /* Show the editor when the picture is measurable, however it gets
         there. Waiting only on onload left the handles invisible whenever
         the browser had the image ready already and fired nothing. */
      function ready(){edShow(true);edPaint()}
      lbimg.onload=ready;
      lbimg.onerror=function(){toast('cannot open that frame')};
      lbimg.src=EDIT.url;
      if(lbimg.complete&&lbimg.clientWidth)ready();
    }).catch(function(){toast('cannot open that frame')});
}
function edStop(){
  /* Everything the editor armed comes off BEFORE the picture is swapped
     back. Putting the crop back in the <img> is a real src change and fires
     load, and edStart()'s handler was still on it -- so cancel, close and
     Escape all re-opened the editor over the crop, holding the FRAME's
     offsets and scale. From then on every enlarge opened in edit mode with
     another crop's geometry, and one press of save mapped that frame's
     off_x/off_y through this crop's key: a box for a different picture
     appended to the shared corrections store, re-cut, and re-filed into the
     dataset if the crop had already been judged. */
  lbimg.onload=null;lbimg.onerror=null;
  EDIT.meta=null;EDIT.box=null;EDIT.drag=null;EDIT.start=null;
  edShow(false);
  if(EDIT.url){URL.revokeObjectURL(EDIT.url);EDIT.url=null}
  var it=page&&page.items[cur];
  if(it)lbimg.src=cropSrc(it);
}
/* The editor opens on the box already on record -- the detector's, until
   somebody redraws it -- so Save before any drag sent that box straight
   back, and the corrections store took the model's geometry as a person's.
   Twelve boxes went in that way (Oct 2026), each one Save or Enter pressed
   on an editor nobody had touched. Compared in ORIGINAL pixels at the
   ledger's two decimals, the precision the server rounds to. */
function edOrig(b){var m=EDIT.meta;return [m.off_x+b[0]/m.scale,
  m.off_y+b[1]/m.scale,m.off_x+b[2]/m.scale,m.off_y+b[3]/m.scale]}
function edMoved(){
  if(!EDIT.meta||!EDIT.box||!EDIT.start)return false;
  var a=edOrig(EDIT.box),s=edOrig(EDIT.start);
  for(var i=0;i<4;i++)if(Math.round(a[i]*100)!==Math.round(s[i]*100))return true;
  return false;
}
function edDirty(){
  var s=document.getElementById('lbsave'),on=edMoved();
  s.disabled=!on;
  s.title=on?'':'drag a corner or the box first -- nothing has changed';
}
function edSave(){
  var it=page&&page.items[cur],m=EDIT.meta,b=EDIT.box;
  if(!it||!m||!b)return;
  if(!edMoved()){toast('the box has not moved -- nothing to save');return}
  /* box_sig is the pool box the frame was cut around, as the server gave
     it: the server takes the redraw only if it is still that box, so a
     frame of one generation can never be saved against another's key */
  fetch('/api/audit/box?stage='+STAGE+GQ(),{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({key:it.key,gen:GEN,pool:POOL,box_sig:m.box_sig,box:[
      m.off_x+b[0]/m.scale, m.off_y+b[1]/m.scale,
      m.off_x+b[2]/m.scale, m.off_y+b[3]/m.scale]})})
    .then(function(r){return r.json()})
    .then(function(j){
      if(j&&j.ok){
        toast('box saved');
        it.corrected=true;
        it.v=(it.v||0)+1;      /* the tile now shows the crop you drew */
        render();
        edStop();
      }
      else toast((j&&j.msg)||'not saved');
    }).catch(function(){toast('not saved')});
}
document.getElementById('lbedit').addEventListener('click',edStart);
document.getElementById('lbsave').addEventListener('click',edSave);
document.getElementById('lbcancel').addEventListener('click',edStop);
ebox.addEventListener('mousedown',function(e){
  var h=e.target.getAttribute&&e.target.getAttribute('data-h');
  EDIT.drag={h:h||'move',x:e.clientX,y:e.clientY,box:EDIT.box.slice()};
  e.preventDefault();e.stopPropagation();
});
document.addEventListener('mousemove',function(e){
  var d=EDIT.drag; if(!d||!EDIT.on)return;
  var k=edK()||1,
      dx=(e.clientX-d.x)/k, dy=(e.clientY-d.y)/k, b=d.box.slice(),
      W=EDIT.meta.view_w, H=EDIT.meta.view_h;
  if(d.h==='move'){
    /* Moving keeps its size. Clamping each edge on its own squashed the box
       against the frame edge instead of stopping it there. */
    var w=b[2]-b[0],h=b[3]-b[1];
    b[0]=Math.max(0,Math.min(b[0]+dx,W-w));b[1]=Math.max(0,Math.min(b[1]+dy,H-h));
    b[2]=b[0]+w;b[3]=b[1]+h;
  }else{
    if(d.h[0]==='n')b[1]+=dy; else b[3]+=dy;
    if(d.h[1]==='w')b[0]+=dx; else b[2]+=dx;
    /* Dragging an edge past its opposite SWAPS them, the way every editor
       does. Forcing a minimum instead dragged the far edge along with the
       near one, so the box crept across the picture. */
    if(b[2]<b[0]){var t=b[0];b[0]=b[2];b[2]=t;
      d.h=d.h[0]+(d.h[1]==='w'?'e':'w')}
    if(b[3]<b[1]){var u=b[1];b[1]=b[3];b[3]=u;
      d.h=(d.h[0]==='n'?'s':'n')+d.h[1]}
    b[0]=Math.max(0,b[0]);b[1]=Math.max(0,b[1]);
    b[2]=Math.min(W,b[2]);b[3]=Math.min(H,b[3]);
    if(b[2]-b[0]<4)b[2]=Math.min(W,b[0]+4);
    if(b[3]-b[1]<4)b[3]=Math.min(H,b[1]+4);
  }
  EDIT.box=b;edPaint();edDirty();
});
document.addEventListener('mouseup',function(){EDIT.drag=null});
window.addEventListener('resize',function(){if(EDIT.on)edPaint()});
document.getElementById('lbclose').addEventListener('click',function(){
  if(EDIT.on)edStop();lb.hidden=true});
lb.addEventListener('click',function(e){
  if(e.target===lb){if(EDIT.on)edStop();lb.hidden=true}});
document.getElementById('lbcopy').addEventListener('click',function(){
  var it=page&&page.items[cur]; if(!it)return;
  var t=it.image_id;
  /* navigator.clipboard is absent on a plain-http origin, which this is */
  if(window.isSecureContext&&navigator.clipboard){
    navigator.clipboard.writeText(t).then(function(){toast('copied '+t)},fallback);
  }else fallback();
  function fallback(){
    var ta=document.createElement('textarea');ta.value=t;
    ta.style.position='fixed';ta.style.top='-1000px';document.body.appendChild(ta);
    ta.select();var ok=false;try{ok=document.execCommand('copy')}catch(e){}
    document.body.removeChild(ta);toast(ok?'copied '+t:'copy failed');
  }
});
/* keys */
document.addEventListener('keydown',function(e){
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  /* 1/2/3 are verdicts and also the way a keyboard user picks an option in a
     focused <select>. Judging a crop because someone was choosing a page size
     is a wrong answer recorded by the interface itself. */
  var t=e.target&&e.target.tagName;
  if(t==='SELECT'||t==='INPUT'||t==='TEXTAREA')return;
  if(!lb.hidden){
    if(e.key==='Escape'){if(EDIT.on)edStop();else lb.hidden=true;
      e.preventDefault()}
    else if(e.key==='e'||e.key==='E'){edStart();e.preventDefault()}
    else if(EDIT.on&&e.key==='Enter'){edSave();e.preventDefault()}
    return}
  if(e.key==='1'||e.key==='f'||e.key==='F'){judge(cur,POS);e.preventDefault()}
  else if(e.key==='2'){judge(cur,NEG);e.preventDefault()}
  else if(e.key==='3'){judge(cur,'unsure');e.preventDefault()}
  else if(e.key==='u'||e.key==='U'){undoLast();e.preventDefault()}
  else if(e.key==='ArrowRight'){move(1);e.preventDefault()}
  else if(e.key==='ArrowLeft'){move(-1);e.preventDefault()}
  else if(e.key==='Enter'){if(cur>=0)zoom(cur);e.preventDefault()}
  /* the crop mark's keyboard twin, from the sheet rather than the lightbox */
  else if(e.key==='e'||e.key==='E'){if(cur>=0)openEditor(cur);
    e.preventDefault()}
  /* the same door as the button: N had its own copy of the paging rule, and
     it was the copy that kept drawing over the page already queued */
  else if(e.key==='n'||e.key==='N'){goNext();e.preventDefault()}
});
/* boot: the last page if there is one, otherwise an invitation */
/* A generation that takes no new pages says so on its controls, not only in
   a toast after a click: every control that would draw is off. */
if(READONLY){
  ['fresh','sides','draws','drawnote'].forEach(function(id){
    var e=document.getElementById(id);if(e)e.hidden=true});
  ['size','bandsel'].forEach(function(id){
    var e=document.getElementById(id);
    if(e){e.disabled=true;e.title=CLOSED||''}});
}
fetch('/api/audit/page?stage='+STAGE+GQ()+'&i=-1&n='+size+
      (band==null?'':'&band='+encodeURIComponent(wireBand()))).then(function(r){return r.json()})
  .then(function(j){
    if(j&&j.page)show(j.page,j.index,j.total);
    else{total=0;setPos();render()}
    loadStats();
  }).catch(function(){loadStats()});
__WORKJS__
</script></body></html>
"""
_TEMPLATE = AUDIT_HTML


def _gen_chip(ctx):
    """The header chip: whose boxes this page shows, and the way to the
    stage's other generations -- each its own audit, never folded in."""
    import html as _h
    try:
        live = fa.live_gen(ctx.stage)[0]
    except fa.GenError:
        live = None
    bits = [f'<b>gen-{ctx.gen}</b> detector boxes']
    if ctx.gen >= 2:
        bits.append(f'judged by {_h.escape(str(ctx.meta.get("model") or "?"))}')
    gens = fa.audit_gens(ctx.stage)
    # the live generation is linked even before its pool is cut: the page
    # there says what to build, which beats a frozen page with no way on
    if live is not None and live not in gens:
        gens.append(live)
    for g in gens:
        if g == ctx.gen:
            continue
        label = (f'back to the gen-{g} audit' if g == live else
                 f'view gen-{g} answers (read-only draws)')
        bits.append(f'<a href="/audit/{_h.escape(ctx.stage)}?gen={g}">'
                    f'{label}</a>')
    return ' \u00b7 '.join(bits)


def page_html(ctx, account=('', '')):
    """The page, with this stage's words and this generation's pool in it.

    One template, because the two audits differ in vocabulary and in nothing
    else -- same grid, same keys, same undo. A second copy would be a second
    place to fix every bug found in the first. GEN and POOL are templated in
    and ride on every request the page makes (see the script header); a
    generation that takes no new pages (fa.draw_refusal) is served READONLY
    with its reason on a banner.
    """
    import html as _h
    stage = ctx.stage
    sp = fa.spec(stage)
    closed = fa.draw_refusal(ctx)
    # The shared tab strip, one contract across every judging page: the same
    # markup on the review queue and both audits, with 'jtab on' (and
    # aria-current) on the page being read. The labels and hrefs are the
    # contract's, not this module's vocabulary -- dashboard.py renders the
    # identical strip on the review page, and two spellings of one strip is
    # how cross-links drift. The old gate/leash header link folded into it.
    # Who is reading, and the way out. An annotator lives on this page and
    # not on the front one; a sign-out reachable only from / is a session
    # nobody ends. dashboard.py owns the markup and the rules -- this page
    # borrows the one copy rather than growing a second that drifts.
    acct_css, acct_html = account
    tabs = ('<nav class="jtabs" aria-label="judging surfaces">'
            + ''.join(
                f'<a href="{href}" class="jtab on" aria-current="page">'
                f'{label}</a>' if key == stage else
                f'<a href="{href}" class="jtab">{label}</a>'
                for href, label, key in (
                    ('/audit/review', 'Detections audit', 'review'),
                    ('/audit/gate', 'Dog-bin audit', 'gate'),
                    ('/audit/leash', 'Leash audit', 'leash')))
            + '</nav>')
    if sp['asymmetric']:
        sub = (f'{sp["asks"]} Below a score of 0.5 the model said no, so a '
               f'yes there is a {sp["positive"]} it threw away and nothing '
               f'downstream will ever see. Above 0.5 it said yes already.')
        h1 = sp['miss'].capitalize()
    else:
        sub = (f'{sp["asks"]} Both of this model\'s mistakes cost the same, '
               f'which is why it was promoted on balanced accuracy \u2014 so '
               f'read the two sides of 0.5 together, not one as the error.')
        h1 = f'Where the {sp["title"]} is wrong'
    out = _TEMPLATE
    for k, v in (('__ACCTCSS__', acct_css),
                 ('__ACCOUNT__', acct_html),
                 ('__BANDS__', json.dumps(fa.BANDS)),
                 ('__STAGE__', json.dumps(stage)),
                 ('__GEN__', json.dumps(ctx.gen)),
                 ('__POOL__', json.dumps(ctx.pool_id)),
                 ('__READONLY__', json.dumps(bool(closed))),
                 ('__CLOSED__', json.dumps(closed)),
                 ('__GENCHIP__', _gen_chip(ctx)),
                 ('__GENWARNHID__', '' if closed else ' hidden'),
                 ('__GENWARN__', _h.escape(closed or '')),
                 ('__POS__', json.dumps(sp['positive'])),
                 ('__NEG__', json.dumps(sp['negative'])),
                 ('__YES__', json.dumps(sp['yes'])),
                 ('__NO__', json.dumps(sp['no'])),
                 ('__BELOW__', json.dumps(sp['below'])),
                 ('__ABOVE__', json.dumps(sp['above'])),
                 # which model this page is about, for the band table's
                 # column head and axis label
                 ('__TITLE__', json.dumps(sp['title'])),
                 # asymmetric models get walked from the side where the
                 # unrecoverable error lives; symmetric ones from both
                 ('__DEFBAND__',
                  json.dumps('rejected' if sp['asymmetric'] else 'all')),
                 ('__THRESH__', json.dumps(fa.THRESHOLD)),
                 ('__YESTXT__', sp['yes']), ('__NOTXT__', sp['no']),
                 ('__POSV__', sp['positive']), ('__NEGV__', sp['negative']),
                 ('__BELOWTXT__', sp['below']),
                 ('__ABOVETXT__', sp['above']),
                 ('__MISSLAB__', sp['miss']),
                 ('__H1__', h1), ('__SUB__', sub), ('__TABS__', tabs),
                 # the target strip, from the one file the review queue reads
                 # it out of too -- three judging pages, one spelling
                 ('__DATECSS__', work_strip.DATE_CSS),
                 ('__WORKCSS__', work_strip.STRIP_CSS),
                 ('__WORKSTRIP__', work_strip.strip_html(stage)),
                 ('__WORKJS__', work_strip.STRIP_JS)):
        out = out.replace(k, v)
    return out


# ── prefetch ────────────────────────────────────────────────────────────────
# Cutting a page means opening two dozen 8000x4000 frames off six drives.
# Warm that is under a second; cold it is twenty, and twenty seconds after
# pressing Next is long enough to wonder whether the button worked. So the
# page after the one being read is drawn in the background while it is read.
_PREFETCH = {}


def prefetch(ctx, band=None, n=25):
    """Draw the next page in the background, unless one is already coming
    -- or this generation takes no new pages at all (fa.draw_refusal), when
    there is nothing to queue. One per (stage, generation): the two
    generations of one stage are two audits with their own drawn logs."""
    if fa.draw_refusal(ctx):
        return
    k = (ctx.stage, ctx.gen)
    t = _PREFETCH.get(k)
    if t is not None and t.is_alive():
        return
    def go():
        try:
            draw_page(ctx, n=n, band=band)
        except Exception:
            pass
    t = threading.Thread(target=go, daemon=True)
    _PREFETCH[k] = t
    t.start()


def await_prefetch(ctx, timeout=120):
    """Wait for the queued page to land, if one is being cut.

    Asking for the page after the last one usually means the prefetch is
    still finishing it. Drawing a second page instead would leave the queued
    one behind -- and its boxes are reserved the moment they are chosen, so a
    page nobody ever sees is a page of sample spent. This costs at worst the
    cut the reader was going to pay for anyway.
    """
    t = _PREFETCH.get((ctx.stage, ctx.gen))
    if t is not None and t.is_alive():
        t.join(timeout)


def with_verdicts(doc, ctx):
    """Stamp each item with the answer already on record for it.

    A page document is the draw, not the judging, so paging back to one
    re-read it as untouched and every verdict on it looked lost. The ledger is
    the record; the page is just which boxes were on screen.
    """
    if not doc or not doc.get('items'):
        return doc
    # the answer AND who gave it: the page is reading the ledger back, and on
    # a shared queue "already judged" is half the fact
    stage = ctx.stage
    seen = {v['key']: (v.get('verdict'), v.get(AUTHOR_FIELD))
            for v in _verdicts(ctx)}
    fixed = corrections(ctx)
    for it in doc['items']:
        # through verdict_of, because the page paints from this stage's own
        # two words and the gate's ledger still holds forty rows written in
        # the older ones -- those came back as 'missed', matched nothing on
        # the tile, and a find read as an ordinary answered card
        was, who = seen.get(it['key']) or (None, None)
        v = fa.verdict_of(was, stage)
        if v:
            it['verdict'] = v
            it[AUTHOR_FIELD] = fa.author_of(who)
        iid, _, di = str(it['key']).partition('#')
        got = fixed.get((iid, int(di or 0)))
        if got:
            it['corrected'] = True
            it['v'] = got[4]
    return doc


# The sizes the page offers. Anything else is somebody's URL, not a choice
# the interface made, and a page of 40,000 crops is a way to take the server
# down by typing. Each divides by the band count, so every band gets the same
# quota and the strata stay even.
PAGE_SIZES = (25, 50, 75, 100)


BAND_GROUPS = ('rejected', 'kept', 'all')

# The two deterministic draws. 'least' is the crops the model could barely
# decide -- scores nearest the threshold; 'most' is its surest calls -- the
# far ends of whichever side is selected. They ride inside the band value on
# the wire ('rejected~least') because the routes pass exactly one selection
# string through, and everything that has to remember what a page was drawn
# from -- the page document, the prefetch, the position line -- already
# carries that string.
# fn_audit owns the spelling: it is what reads a page document back to tell a
# stratified draw from a targeted one, and two lists of mode names is how the
# control and the estimator come to disagree about which is which.
DRAW_MODES = fa.DRAW_MODES


def band_mode(v):
    """A wire band value split into (band selection, draw mode or None).

    A mode spelled wrongly is dropped rather than kept: 'rejected~bogus' is
    somebody's URL, and the spread is the draw whose meaning does not depend
    on trusting the typo.
    """
    if isinstance(v, str) and '~' in v:
        sel, _, m = v.partition('~')
        return sel, (m if m in DRAW_MODES else None)
    return v, None


def band_arg(v):
    """A band selection off the wire: a group name, an index, or nothing --
    optionally carrying a draw mode, as '<band>~least' or '<band>~most'."""
    sel, mode = band_mode(v)
    if sel not in BAND_GROUPS:
        try:
            sel = int(sel)
        except (TypeError, ValueError):
            return None
        if not 0 <= sel < len(fa.BANDS):
            return None
    return f'{sel}~{mode}' if mode else sel


def page_size(v, default=25):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return default
    return v if v in PAGE_SIZES else default


# ── what you have already answered ──────────────────────────────────────────
# The sheet only ever shows boxes nobody has seen; that is the whole point of
# it. But an answer given at speed is an answer worth being able to look at
# again -- and the ledger already supports changing your mind, so the only
# thing missing was a way to find the crop.
# WHEN it was judged, as two dates rather than four presets. 'any time,
# today, last 7, last 30' is four windows out of every window there is, and
# the one somebody wants is the day the gate changed or the afternoon they
# went through the leash sheet. A pair says all four back -- a from-date
# alone is "the last seven days" if that is the date you pick, and the same
# date on both sides is one day -- and says the ones the presets could not.
#
# The wire format is `from..to`, either side allowed to be empty:
# '2026-08-12..' is since the 12th, '..2026-08-12' is up to and including it,
# '' is any time. It carries no '~', which is the separator the audit route
# uses to hang a window off a verdict.
#
# dashboard.py keeps an identical copy of everything down to in_period():
# three surfaces answer the same question, and two of them disagreeing about
# which rows a day covers would be a bug report. adv_fn_audit pins them equal.
PERIOD_SEP = '..'
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def _day_start(s):
    """Local midnight opening the given YYYY-MM-DD, or None if it is not one.

    Strict on purpose. mktime happily normalises the 31st of February into
    the 3rd of March, so a typo would come back as a real window over the
    wrong days -- which is worse than no window, because it looks like an
    answer. The round-trip through localtime is what catches that.
    """
    if not _DATE_RE.match(str(s or '')):
        return None
    y, m, d = int(s[:4]), int(s[5:7]), int(s[8:10])
    try:
        ts = time.mktime((y, m, d, 0, 0, 0, 0, 0, -1))
    except (OverflowError, ValueError):
        return None
    lt = time.localtime(ts)
    if (lt.tm_year, lt.tm_mon, lt.tm_mday) != (y, m, d):
        return None
    return ts


def period_norm(period):
    """The window exactly as it will be applied, or '' for none.

    What comes back is what BIT. A control reading "since the 12th" over a
    list the server never narrowed is the phantom-filter failure this project
    has shipped once already, so an unreadable date normalises to no filter
    rather than to itself, and reversed dates come back the way round they
    were used.
    """
    a, _, b = str(period or '').partition(PERIOD_SEP)
    a = a if _day_start(a) is not None else ''
    b = b if _day_start(b) is not None else ''
    if a and b and a > b:                       # ISO sorts chronologically
        a, b = b, a
    return (a + PERIOD_SEP + b) if (a or b) else ''


def period_range(period):
    """(lo, hi) the stamp on a ledger row must sit in: lo <= ts < hi.

    Either end is None for open, and both are None when nothing was picked.

    The dates are the SERVER's local days. The ledgers are stamped with this
    machine's clock, so a browser's midnight would draw the line through
    somebody else's day -- the page says so where the dates are picked.

    The far date is INCLUSIVE of its whole day: hi is the midnight AFTER it.
    Picking the same date twice means that day, and a window that stopped at
    its first second would return the handful of rows judged at 00:00 and
    call it a day's work.
    """
    a, _, b = period_norm(period).partition(PERIOD_SEP)
    lo, hi = _day_start(a), _day_start(b)
    return lo, (None if hi is None else hi + 86400)


def in_period(ts, lo, hi):
    """Whether a row's stamp sits in the window. A row without one does not:
    it cannot prove it is inside, and a filter that keeps what it cannot
    place is a filter that quietly widens."""
    if lo is None and hi is None:
        return True
    ts = ts or 0
    return bool(ts) and (lo is None or ts >= lo) and (hi is None or ts < hi)


def judged_views(stage=DEFAULT_STAGE):
    """What `which` may be, before a window is hung off it."""
    return tuple(fa.spec(stage)['answers']) + ('flagged', 'wrong', 'all')


def judged_which_ok(which, stage=DEFAULT_STAGE):
    """Whether the route may pass this `which` through.

    It was an enumerated allow-list -- every view crossed with the three
    presets -- and a pair of free dates cannot be enumerated. So the halves
    are checked for what they are: the view against the list, the window by
    whether it is spelled like one. A stale bookmark holding 'all~7d' is
    refused rather than quietly served as 'all', because a list wider than
    the address asked for is the failure that looks like an answer.
    """
    if not isinstance(which, str):
        return False
    view, sep, period = which.partition('~')
    if view not in judged_views(stage):
        return False
    return not sep or PERIOD_SEP in period


def judged(ctx, which='flagged', page=0, n=25):
    """Crops already answered, newest first.

    `flagged` is the positive class -- the dogs found, the leashes seen --
    because that is what someone means by "what I flagged". `wrong` is every
    answer that disagrees with the model, which is the same set plus the
    false positives above the threshold. `all` is everything, unsure included.
    """
    stage = ctx.stage
    sp = fa.spec(stage)
    period = ''
    if isinstance(which, str) and '~' in which:
        which, _, period = which.partition('~')
    period = period_norm(period)
    lo, hi = period_range(period)
    rows = [v for v in _verdicts(ctx)
            if fa.verdict_of(v.get('verdict'), stage)]
    if lo is not None or hi is not None:
        # In the server, before pagination -- a hide on the client would
        # leave 'page 2 of 5' describing rows nobody can see.
        rows = [v for v in rows if in_period(v.get('ts'), lo, hi)]
    for v in rows:
        v['verdict'] = fa.verdict_of(v['verdict'], stage)
    # p_dog is what decides the tag, the score chip and the threshold rule.
    # Early rows predate it being sent, so the missing ones are looked up in
    # one query rather than one per crop -- in THIS generation's pool, the
    # only one these keys name boxes in.
    need = [v['key'] for v in rows if v.get('p_dog') is None]
    if need:
        got = {}
        try:
            import duckdb
            keys = [tuple(k.split('#')) for k in need]
            con = duckdb.connect()
            con.execute('CREATE TEMP TABLE want(i VARCHAR, d INTEGER)')
            con.executemany('INSERT INTO want VALUES (?, ?)',
                            [(a, int(b or 0)) for a, b in keys])
            for iid, di, p, band in con.execute(
                    f"""SELECT p.image_id, p.det_idx, p.p_dog, p.band
                        FROM read_parquet('{fa._q(ctx.P['pool'])}') p
                        JOIN want w ON w.i = p.image_id AND w.d = p.det_idx"""
            ).fetchall():
                got[f'{iid}#{di}'] = (float(p), int(band))
            con.close()
        except Exception:
            got = {}
        for v in rows:
            if v['key'] in got:
                v['p_dog'], v['band'] = got[v['key']]
    if which in sp['answers']:
        rows = [v for v in rows if v['verdict'] == which]
    elif which == 'flagged':
        rows = [v for v in rows if v['verdict'] == sp['positive']]
    elif which == 'wrong':
        rows = [v for v in rows
                if v.get('p_dog') is not None
                and ((float(v['p_dog']) >= fa.THRESHOLD)
                     != (v['verdict'] == sp['positive']))]
    rows.sort(key=lambda v: -(v.get('ts') or 0))
    total = len(rows)
    pages = max(1, -(-total // max(1, n)))
    page = max(0, min(pages - 1, int(page)))
    fixed = corrections(ctx)
    out = []
    for v in rows[page * n:(page + 1) * n]:
        iid, _, di = str(v['key']).partition('#')
        it = {'key': v['key'], 'image_id': iid,
              'det_idx': int(di or 0), 'verdict': v['verdict'],
              'p_dog': float(v['p_dog']) if v.get('p_dog') is not None else 0.0,
              'band': v.get('band'), 'seq': v.get('seq'),
              'judged_at': v.get('ts'),
              # read_verdicts has already resolved the legacy author, so this
              # names a person on every row including the ones that predate
              # accounts
              AUTHOR_FIELD: fa.author_of(v.get(AUTHOR_FIELD)),
              'unknown_score': v.get('p_dog') is None}
        got = fixed.get((iid, int(di or 0)))
        if got:
            it['corrected'] = True
            it['v'] = got[4]
        out.append(it)
    return {'items': out, 'total': total, 'page': page, 'pages': pages,
            'which': which, 'period': period, 'stage': stage,
            'gen': ctx.gen, 'pool': ctx.pool_id,
            'counts': _judged_counts(ctx, period)}


def _judged_counts(ctx, period=None):
    """How many sit behind each view, so the switch can say so.

    The window narrows this too: a button reading 356 over a list filtered
    to one day's twelve is a count of something the view no longer shows.
    """
    lo, hi = period_range(period)
    vs = [v for v in _verdicts(ctx)
          if fa.verdict_of(v.get('verdict'), ctx.stage)]
    rows = [v for v in vs if in_period(v.get('ts'), lo, hi)]
    # `all` is the number the annotations list is showing. `ledger` is the
    # whole ledger whatever the period -- the tab keeps this badge when the
    # view goes back to the sheet, where the period control is hidden, and a
    # narrowed count under a filter nobody can see under-reports the ledger
    # with nothing on screen to explain it.
    return {'all': len(rows), 'ledger': len(vs)}


def _closed_reply(ctx, why):
    """What api_page answers where it would otherwise draw on a generation
    that takes no new pages: the reason, and no page -- the client keeps
    the page it has and says why."""
    return {'error': why, 'closed': True, 'exhausted': True,
            'gen': ctx.gen, 'pool': ctx.pool_id}


def api_page(ctx, i, n=25, band=None):
    """One page by index; -1 means the most recent. Draws if there are none.

    One past the last stored page is a request for the page that was queued
    when the page before it was handed over. It used to be clamped back onto
    the page already on screen, so the client could never reach the queued
    one: it drew instead, paid the full cut, and the prefetched page was
    stepped over with its boxes and sequences already retired.

    On a generation that takes no new pages (frozen, or its model moved) the
    two places this would draw -- no pages yet, or one past the last -- draw
    nothing and answer _closed_reply; stored pages are served as ever.
    """
    total = page_count(ctx)
    closed = fa.draw_refusal(ctx)
    if total == 0:
        if closed:
            return _closed_reply(ctx, closed)
        doc = draw_page(ctx, n=n, band=band)
        return {'page': with_verdicts(doc, ctx), 'index': doc.get('index', 0),
                'total': max(1, page_count(ctx))}
    if i is None or int(i) < 0:
        i = total - 1
    i = int(i)
    if i == total:
        if closed:
            return _closed_reply(ctx, closed)
        await_prefetch(ctx)
        total = page_count(ctx)
        if i >= total:                  # nothing was queued, so cut it now
            doc = draw_page(ctx, n=n, band=band)
            total = max(1, page_count(ctx))
            if doc.get('items'):
                prefetch(ctx, band=band, n=n)   # and queue the next
            return {'page': with_verdicts(doc, ctx),
                    'index': doc.get('index', total - 1), 'total': total}
    i = max(0, min(total - 1, i))
    doc = get_page(i, ctx)
    if doc is None:
        return {'error': f'page {i} is missing'}
    doc = with_verdicts(doc, ctx)
    # Line up the next page -- but only once judging has actually touched this
    # one. Boxes are retired the moment they are drawn, so queueing on the
    # bare GET meant every passive load of the audit page spent 25 boxes of
    # stratified sample: measured live, three page-loads moved the gate store
    # from 55 to 58 pages with the verdict ledger untouched for a week. A
    # judged last page is a reviewer working, and the draw buys them an
    # instant Next; an unjudged one is a visitor looking, and looking is free.
    # The cost is one synchronous cut at the reviewer's FIRST page turn of a
    # session (the "nothing was queued" branch above), after which the
    # prefetch chain runs as before.
    if not closed and i >= total - 1 and any(
            it.get('verdict') for it in doc.get('items') or []):
        prefetch(ctx, band=band, n=n)
    return {'page': doc, 'index': i, 'total': total}


def api_draw(ctx, n=25, band=None):
    """A fresh page, on request. Refused (Refused, 409) on a generation that
    takes no new pages."""
    doc = draw_page(ctx, n=n, band=band)
    total = max(1, page_count(ctx))
    if doc.get('items'):
        prefetch(ctx, band=band, n=n)
    return {'page': with_verdicts(doc, ctx),
            'index': doc.get('index', total - 1), 'total': total}
