"""
A self-refreshing progress dashboard for the street_dogs_mp collection.

Reads the DuckDB catalog (tools/catalog/catalog.py) and renders a beautiful
static dark dashboard showing, overall and per region: images scanned
(all_data), ground animals found, downloaded jpgs, and download progress
(downloaded / ground_animals). Each refresh appends an hourly snapshot to a
local history DB so the trend charts grow over time.

    # build once from the existing catalog (no drive scan):
    python tools/dashboard/dashboard.py build --no-refresh

    # serve + auto-refresh every hour:
    python tools/dashboard/dashboard.py serve --host <bind-addr> --port 8050

Everything it serves is behind a login (tools/dashboard/auth.py over the
accounts store in tools/dashboard/accounts.py): every page, every /api answer,
every image and the static fallback. The first admin comes from
DASHBOARD_PASSWORD in the repo-root .env -- see .env.example -- and everybody
else signs up through an invite an admin issues at /admin. Bind it to a
private interface (a Tailscale or LAN address) all the same: the login is a
gate, not a wire, and this server speaks plain HTTP.

Read-only on the data. Writes only data/dashboard/ (index.html + history.duckdb)
and refreshes the catalog.

Machine-specific settings -- drive paths, the sweep's interpreter, the crop
dataset -- are read from the environment or from an optional gitignored
tools/dashboard/dashboard.config.json; see dashboard.config.example.json and
the "configuration" block below. Nothing here is hardcoded to one host, and
tools/detect/tests/adv_no_hardcoded_paths.py fails the build if that changes.
"""

import argparse
import atexit
import collections
import contextlib
import functools
import getpass
import glob
import json
import math
import os
import posixpath
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import duckdb

REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 2026 drive reorganization: cells moved to new drives (tools/photo_moves.py)
if os.path.join(REPO, 'tools') not in sys.path:
    sys.path.append(os.path.join(REPO, 'tools'))
import photo_moves  # noqa: E402
CATALOG = os.path.join(REPO, 'tools', 'catalog', 'catalog.py')
OUT = os.path.join(REPO, 'data', 'dashboard')
HIST = os.path.join(OUT, 'history.duckdb')
# recent positive-detection crops, written by tools/detect's PreviewWriter.
# Inside OUT on purpose: the static handler already serves it at /recent_crops/.
CROPS = os.path.join(OUT, 'recent_crops')
ECHARTS_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'echarts.min.js')

# ── configuration ───────────────────────────────────────────────────────────
# Everything that is true of THIS machine and not of the repo lives here, so
# the module itself carries no absolute paths. Same shape as sweep.py's
# load_cfg(): an OPTIONAL gitignored JSON beside the script, with defaults
# that either derive from REPO or are empty.
#
# Precedence, identical for every key:  environment  >  config file  >  default
#
# An empty value is not an error. Each consumer degrades on its own: the
# command generator prints a placeholder, the dataset panel says which key to
# set, the sweep launcher falls back to the running interpreter. A fresh clone
# with no config and no environment builds and serves without a traceback.
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'dashboard.config.json')


_cfg_cache = {'mtime': None, 'data': {}}


def load_cfg():
    """Parsed dashboard.config.json, or {} if absent.

    Re-read whenever the file changes, NOT cached for the process lifetime.
    The server runs for days; when this was an lru_cache, repointing
    dogbin_dataset from v3 to v4 had no effect on the live page, and the
    review panel went on counting every flag made since v3's build as "not
    built yet" -- 641 of them, all of which were in fact in v4. A stale config
    that looks like live data is worse than no config.

    A malformed config is reported and then ignored rather than being allowed
    to take the dashboard down -- it is local preference, not data.
    """
    try:
        mtime = os.path.getmtime(CFG_PATH)
    except OSError:
        _cfg_cache.update(mtime=None, data={})
        return {}
    if _cfg_cache['mtime'] == mtime:
        return _cfg_cache['data']
    try:
        with open(CFG_PATH) as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        sys.stderr.write(f'warning: ignoring {CFG_PATH}: {e}\n')
        data = {}
    if not isinstance(data, dict):
        data = {}
    _cfg_cache.update(mtime=mtime, data=data)
    return data


def cfg(key, default='', env=None):
    """One config key. ``env`` names the environment variable, and defaults to
    ``DASHBOARD_<KEY>``; a few keys reuse a variable name that other tools in
    this repo already honour (SWEEP_PYTHON, DOGBIN_DATASET)."""
    v = os.environ.get(env or ('DASHBOARD_' + key.upper()))
    if v:
        return v
    v = load_cfg().get(key)
    if v is not None and not isinstance(v, str):
        # A key that IS set but is not a string used to fall through to the
        # default with nothing on screen -- a config the user had written and
        # the dashboard silently ignored. Lists have their own reader below.
        sys.stderr.write(
            f'warning: {CFG_PATH}: "{key}" is {type(v).__name__}, not a '
            f'string -- ignored. Use cfg_list() for a list-valued key.\n')
    return v if isinstance(v, str) and v else default


def cfg_int(key, default=0, env=None):
    """An integer config key, from a JSON number or a numeric string.

    cfg() returns strings only, so a key written the natural way -- 48, not
    "48" -- fell through to the default. It warns now, which is how this one
    was caught, but a caller that wants a number should ask for a number.
    """
    raw = os.environ.get(env or ('DASHBOARD_' + key.upper()))
    v = raw if raw else load_cfg().get(key)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def cfg_bool(key, default=False, env=None):
    """A yes/no config key, from a JSON boolean, a number or a spelling of one.

    Same reason cfg_int exists: cfg() returns strings only, so a key written
    the natural way -- true, not "true" -- warned and fell through to the
    default, which for a switch means the feature silently stayed as it was.
    JSON 1 and 0 count as spellings too: they are as natural a way to write a
    switch as "1"/"0", and refusing the unquoted form while accepting the
    quoted one is the exact silent fall-through this function was written to
    remove. Anything else that is present but unreadable WARNS before the
    default is used -- a written key must never die in silence.
    """
    envname = env or ('DASHBOARD_' + key.upper())
    raw = os.environ.get(envname)
    v = raw if raw else load_cfg().get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ('1', 'true', 'yes', 'on'):
            return True
        if s in ('0', 'false', 'no', 'off', ''):
            return False
    if v is not None:
        src = envname if raw else CFG_PATH
        sys.stderr.write(
            f'warning: {src}: "{key}" is {v!r}, which does not read as a '
            f'boolean -- using the default ({default}). Write true/false, '
            f'1/0, or one of yes/no/on/off.\n')
    return default


def cfg_list(key, env=None):
    """A list-valued config key, from JSON or a comma-separated string."""
    raw = os.environ.get(env or ('DASHBOARD_' + key.upper()))
    if raw:
        return [x.strip() for x in raw.split(',') if x.strip()]
    v = load_cfg().get(key)
    if isinstance(v, str):
        return [x.strip() for x in v.split(',') if x.strip()]
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return []

# Regions the DASHBOARD does not show. Display only: the catalog, the
# harvest, the sweep and every command still know about them, and nothing
# here deletes a row. Both are empty in practice -- between them 130
# manifest rows, no downloaded images and no ground animals at all -- so
# they contributed two permanently-0% cards, two flat bars, two markers on
# the map and two entries in every region list, and no information.
HIDE_REGIONS = frozenset(cfg_list('hide_regions') or ('Arctic', 'Antarctica'))

# The LLM annotator is an experiment that is off by default, and off here means
# absent: no link in the header and no route claimed, so /llm is a 404 rather
# than a page nobody asked for. Nothing is deleted -- llm_page.py,
# llm_annotate.py, their guard and the store of answers already collected all
# stay, and turning this on brings the page back exactly as it was, which is
# the point of a switch rather than a revert.
#
#   tools/dashboard/dashboard.config.json:  "llm_page": true
#   then rebuild (the header is baked at build time) and restart the service.
LLM_PAGE = cfg_bool('llm_page', False)

# Kept whole rather than reassembled when the switch flips: the caption is
# doing a second job -- the two links beside it are a queue somebody judges and
# the datasets those judgements build, and an LLM's answers are neither. A
# reader who arrives at /llm expecting annotations has already formed the idea
# that whole store exists to prevent. The violet stays on that page; one
# experiment does not get a colour in the header of everything else.
#
# The HTML comment explaining the control travels inside the constant for the
# same reason: baked beside the substitution point it shipped on every page
# with the switch off, describing a button that was absent and a URL that
# 404s. Off means absent -- commentary included.
LLM_NAV = """    <!-- Quiet like the one above, and the caption is doing a second job. The
         two beside it are a queue somebody judges and the datasets those
         judgements build; an LLM's answers are neither, and saying so here,
         before the click, costs one line. A reader who arrives at /llm
         expecting annotations has already formed the idea that whole store
         exists to prevent. The violet is that page's and stays there -- one
         experiment does not get a colour in the header of everything else. -->
    <a class="revbtn quiet" href="/llm" title="What an LLM said about \
crops — experimental, kept in a store of its own, and never an annotation">
      <span class="rvf">&#9708;</span>
      <span class="rvn"><b>LLM annotator</b><em>experimental &mdash; not \
annotations</em>
      </span></a>"""

REGION_SQL = """
WITH f AS (
  SELECT region,
         sum(n_rows) FILTER (WHERE kind='all_data')       AS all_data,
         sum(n_rows) FILTER (WHERE kind='ground_animals') AS dogs
  FROM files GROUP BY region),
im AS ({im_src})
SELECT f.region, coalesce(all_data,0), coalesce(dogs,0), coalesce(downloaded,0)
FROM f LEFT JOIN im USING(region) ORDER BY dogs DESC NULLS LAST
"""
# deduped per-cell image counts when available (corrects cross-drive
# double-counting); falls back to the raw per-drive sum otherwise.
DEDUP_SRC = "SELECT region, sum(n_unique) AS downloaded FROM cell_images GROUP BY region"
RAW_SRC = "SELECT region, sum(n_images) AS downloaded FROM images GROUP BY region"

WORKLIST = os.path.join(REPO, 'data', 'detect', 'worklist')
DISTINCT_CACHE = os.path.join(OUT, 'distinct_counts.json')


def latest_worklist():
    """Newest frozen worklist generation directory, or None."""
    gens = sorted(glob.glob(os.path.join(WORKLIST, 'gen=*')))
    return gens[-1] if gens else None


def distinct_counts(db, force=False):
    """DISTINCT image_id counts for both sides of the completeness figure.

    The catalog stores ROW counts, never id counts, and the two sides of
    ``dogs - downloaded`` are inflated in opposite directions:

      * ground_animals manifests re-list ids across backfill parquets --
        33,179,477 rows carry only 32,049,453 distinct ids (3.41% repeats);
      * ``cell_images.n_unique`` dedupes across drives but not across cells,
        so an image that falls in two cells is counted twice.

    Subtracting one from the other reported 637K images still to download
    that were already on disk. Both sides are counted here in the same unit.

    The jpg side reads the frozen worklist's ``.ids.npy`` arrays rather than
    walking the drives -- same ids, no I/O against the six disks. Returns
    None if either side is unavailable (no worklist, no numpy), in which case
    the caller must not present a completeness figure at all.

    ~25s to compute, so it is cached against a signature of its inputs.
    """
    gen = latest_worklist()
    if not gen:
        return None
    try:
        import numpy as np
    except ImportError:
        return None
    dirs_json = os.path.join(gen, '_dirs.json')
    con = duckdb.connect(db, read_only=True)
    try:
        files = con.execute(
            "SELECT region, path, n_rows FROM files WHERE kind='ground_animals'"
        ).fetchall()
    finally:
        con.close()
    if not files:
        return None
    try:
        sig = [len(files), sum(r[2] or 0 for r in files), gen,
               int(os.path.getmtime(dirs_json))]
    except OSError:
        return None
    if not force:
        try:
            with open(DISTINCT_CACHE) as fh:
                cached = json.load(fh)
            if cached.get('sig') == sig:
                return cached
        except (OSError, ValueError):
            pass

    def q(con, paths, group):
        src = 'read_parquet([' + ','.join(
            "'" + p.replace("'", "''") + "'" for p in paths) + '])'
        return con.execute(
            f'SELECT count(DISTINCT image_id) FROM {src}').fetchone()[0]

    by_region = {}
    for reg, path, _ in files:
        by_region.setdefault(reg, []).append(path)
    con = duckdb.connect(db, read_only=True)
    try:
        manifest = {r: q(con, p, r) for r, p in by_region.items()}
        manifest_all = q(con, [f[1] for f in files], None)
    finally:
        con.close()

    with open(dirs_json) as fh:
        pairs = json.load(fh)
    arrays = {}
    for pr in pairs:
        f = os.path.join(gen, pr['cell'], pr['drive'] + '.ids.npy')
        if os.path.exists(f):
            arrays.setdefault(pr['region'], []).append(np.load(f))
    if not arrays:
        return None
    jpg = {r: int(np.unique(np.concatenate(a)).size)
           for r, a in arrays.items()}
    jpg_all = int(np.unique(np.concatenate(
        [np.concatenate(a) for a in arrays.values()])).size)

    out = {'sig': sig, 'gen': os.path.basename(gen),
           'manifest': manifest, 'manifest_all': manifest_all,
           'jpg': jpg, 'jpg_all': jpg_all}
    os.makedirs(OUT, exist_ok=True)
    tmp = DISTINCT_CACHE + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, DISTINCT_CACHE)
    return out


def human(n):
    """Format a count compactly, always 2 decimals (2.28B, 24.70M, 9.96K).

    Trailing zeros are KEPT: 4.9M and 4.90M read as different precisions, and
    a column that alternates between them is hard to scan. The JS fmt() in the
    page mirrors this exactly -- they used to disagree (4.78M vs 4.8M for the
    same number) depending on whether a figure was rendered server- or
    client-side.
    """
    n = n or 0
    for div, suf in ((1e9, 'B'), (1e6, 'M'), (1e3, 'K')):
        if abs(n) >= div:
            return f"{n / div:.2f}{suf}"
    return f"{n:,}"


def hbytes(n):
    """Format a byte count compactly (e.g. 1.66 TB, 51 GB)."""
    n = n or 0
    for div, suf in ((1e12, 'TB'), (1e9, 'GB'), (1e6, 'MB'), (1e3, 'KB')):
        if n >= div:
            return f"{n / div:.2f}".rstrip('0').rstrip('.') + ' ' + suf
    return f"{n} B"


class CatalogMissing(Exception):
    """The DuckDB catalog has not been built yet.

    Deliberately NOT a SystemExit: serve() already treats a failed build as
    survivable (the catalog takes an exclusive lock, so a maintenance job
    holding it must not take the server down) and catches Exception. Raising
    SystemExit here would sail past that handler and reintroduce the outage.
    main() turns it into a one-line exit for the CLI.
    """


def require_catalog(db):
    """Fail with an instruction rather than a duckdb traceback.

    data/catalog.duckdb is built by scanning the drives, so it can never be
    committed -- every fresh clone starts without it. duckdb's own message
    ("Cannot open database ... in read-only mode") does not tell a new
    operator which command produces the file, and this is the first thing a
    fresh checkout hits.
    """
    if not os.path.exists(db):
        raise CatalogMissing(
            f'no catalog at {db}\n'
            '  build one:  python tools/catalog/catalog.py refresh\n'
            '  it scans the data roots in data/catalog_dirs.txt; see '
            'tools/dashboard/dashboard.config.example.json for the paths '
            'the dashboard itself needs.')


def query_metrics(db):
    """Return ``(overall, per_region)`` metrics dicts from the catalog."""
    require_catalog(db)
    con = duckdb.connect(db, read_only=True)
    try:
        has_dedup = con.execute(
            "SELECT count(*) FROM cell_images").fetchone()[0]
    except duckdb.Error:
        has_dedup = 0
    rows = con.execute(
        REGION_SQL.format(
            im_src=DEDUP_SRC if has_dedup else RAW_SRC)).fetchall()
    files = con.execute("SELECT count(*) FROM files").fetchone()[0]
    drives = con.execute(
        "SELECT count(DISTINCT d) FROM (SELECT drive d FROM "
        "files UNION SELECT drive d FROM images)").fetchone()[0]
    con.close()
    # dogs/downloaded arrive as row counts; swap in distinct-id counts where
    # we have them, so the two are subtractable. See distinct_counts().
    dc = distinct_counts(db) or {}
    man, jpg = dc.get('manifest') or {}, dc.get('jpg') or {}
    per = [{
        'region': r[0].replace('_', ' '),
        'key': r[0],
        'all_data': r[1],
        'dogs': man.get(r[0], r[2]),
        'downloaded': jpg.get(r[0], r[3]),
    } for r in rows if r[0] not in HIDE_REGIONS]
    for p in per:
        p['pct'] = (p['downloaded'] / p['dogs'] * 100) if p['dogs'] else 0
    per.sort(key=lambda p: p['dogs'], reverse=True)
    ov = {
        'all_data': sum(p['all_data'] for p in per),
        # global distinct, not the sum of per-region: 22.7K ids sit in cells
        # straddling two regions and would otherwise be counted twice.
        'dogs': dc.get('manifest_all') or sum(p['dogs'] for p in per),
        'downloaded': dc.get('jpg_all') or sum(p['downloaded'] for p in per),
        'exact': bool(dc),
        'regions': len(per),
        'files': files,
        'drives': drives
    }
    ov['pct'] = (ov['downloaded'] / ov['dogs'] * 100) if ov['dogs'] else 0
    return ov, per


def record_history(per, ts):
    """Append a per-region snapshot to the local history DB."""
    os.makedirs(OUT, exist_ok=True)
    h = duckdb.connect(HIST)
    h.execute("CREATE TABLE IF NOT EXISTS hist(ts TIMESTAMP, region VARCHAR, "
              "all_data BIGINT, dogs BIGINT, downloaded BIGINT)")
    h.executemany("INSERT INTO hist VALUES (?,?,?,?,?)",
                  [(ts, p['key'], p['all_data'], p['dogs'], p['downloaded'])
                   for p in per])
    h.close()


def trend():
    """Return the overall time series (one point per snapshot)."""
    if not os.path.exists(HIST):
        return []
    h = duckdb.connect(HIST, read_only=True)
    rows = h.execute(
        "SELECT ts, sum(all_data), sum(dogs), sum(downloaded) FROM hist "
        "GROUP BY ts ORDER BY ts").fetchall()
    h.close()
    return [{
        'ts': r[0].strftime('%Y-%m-%d %H:%M'),
        'all_data': r[1],
        'dogs': r[2],
        'downloaded': r[3]
    } for r in rows]


# The server-side twin of pctColor() in the page script: the same bar, drawn
# once at build time and once live, so the two must step the same ramp. They
# had already drifted -- same thresholds, but this one finished in #3fb27f
# and the other in #43b581, two greens nobody chose to be different.
# adv_dashboard_render.py checks them against each other.
PROGRESS_RAMP = ('#8a6529', '#a97c2e', '#c79536', '#e0ae45')


def bar_color(pct):
    """A completion bar's fill: one hue, dark to light, by how much is done."""
    if pct >= 100:
        return '#43b581'          # finished is a state, not a quantity
    return PROGRESS_RAMP[min(3, max(0, int(pct // 25)))]


# ── pipeline status board ───────────────────────────────────────────────────
STATUS_FILE = os.path.join(OUT, 'regions_status.json')
STATS_FILE = os.path.join(OUT, 'board_stats.json')
MAP_FILE = os.path.join(OUT, 'map_points.json')
# the 0.05° grid is ~4x the cells of the 0.15° one; it lives in its own file
# the page only fetches on deep zoom, so ordinary visits never pay for it
MAP_FINE_FILE = os.path.join(OUT, 'map_points_fine.json')
MAP_CONF_MIN = 0.5   # a sweep detection below this stays out of the dogs layer
# Outlier rule, measured against all 32.1M harvested points (2026-08-05):
#
#   OFF LAND     154,611 points (0.481%). Sequences with interpolated GPS
#                   string frames across open water.
#   GPS FLYER     53,537 points (0.167%), 25,951 of them ON LAND and so
#                   invisible to the land test. A Mapillary sequence is one
#                   capture session, yet 338 of them span more than a degree --
#                   every single one of those turned out to teleport between
#                   consecutive frames, the worst by 38,000 km. Not one wide
#                   sequence was a genuine long drive, so a span gate is safe:
#                   the widest continuous sequence in the whole harvest spans
#                   0.44 deg. Inside a wide sequence, frames further than
#                   MAP_SEQ_OFF from that sequence's median are the minority
#                   cluster -- the side that cannot be where it claims.
#
# Together 180,562 points, 0.562% of the harvest. Points are kept in the
# payload either way; the page filters, so "exclude" is a view and never a
# deletion.
MAP_SEQ_SPAN = 1.0   # deg: a capture session this wide is broken
MAP_SEQ_OFF = 0.5    # deg: how far off its own median a frame must sit
STAGES = [
    'pending', 'extract', 'coverage', 'backfill', 'complete', 'downloading',
    'downloaded'
]
STAGE_LABEL = {
    'pending': 'Queued',
    'extract': 'Extract',
    'coverage': 'Coverage',
    'backfill': 'Backfill missing',
    'complete': 'Awaiting download',
    'downloading': 'Downloading',
    'downloaded': 'Complete'
}
_status_lock = threading.Lock()


def derive_stage(m):
    """Best-guess pipeline stage for a region from its catalog metrics."""
    if m['all_data'] == 0 and m['dogs'] == 0:
        return 'pending'
    if m['dogs'] == 0:
        return 'downloaded'  # scanned, no ground animals -> nothing to do
    pct = m['downloaded'] / m['dogs'] * 100
    if pct >= 99:
        return 'downloaded'
    if pct >= 1:
        return 'downloading'
    return 'complete'


def load_status():
    """Read the persisted ``{region_key: stage}`` map (empty on any error)."""
    try:
        with open(STATUS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_status(d):
    """Atomically persist the status map."""
    os.makedirs(OUT, exist_ok=True)
    tmp = STATUS_FILE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=2, sort_keys=True)
    os.replace(tmp, STATUS_FILE)


def write_board_stats(per, db):
    """Snapshot per-region stats (incl. which drives hold each region's data)
    for the board + command APIs, and seed stages for any new regions.

    Seeding only *adds* stages for regions not yet in the status file -- it
    never overwrites a stage the user set, so manual board edits always win.
    """
    rd = region_drives(db)
    stats = [{
        'key': p['key'],
        'name': p['region'],
        'pct': round(p['pct'], 1),
        'downloaded': p['downloaded'],
        'dogs': p['dogs'],
        'all_data': p['all_data'],
        'suggested': derive_stage(p),
        'src_dirs': rd.get(p['key'], {}).get('src', []),
        'img_dirs': rd.get(p['key'], {}).get('img', [])
    } for p in per]
    os.makedirs(OUT, exist_ok=True)
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f)
    with _status_lock:
        cur = load_status()
        new = {p['key']: derive_stage(p) for p in per if p['key'] not in cur}
        if new:
            cur.update(new)
            save_status(cur)


def board_payload():
    """Merge the live stats snapshot with the user's saved stages."""
    try:
        with open(STATS_FILE) as f:
            stats = json.load(f)
    except (OSError, ValueError):
        stats = []
    status = load_status()
    for r in stats:
        r['stage'] = status.get(r['key'], r.get('suggested', 'pending'))
    return {'stages': STAGES, 'labels': STAGE_LABEL, 'regions': stats}


def set_stage(region, stage):
    """Persist one region's stage; returns True if valid and saved."""
    if stage not in STAGES or not region:
        return False
    with _status_lock:
        cur = load_status()
        cur[region] = stage
        save_status(cur)
    return True


WORLD_JSON = os.path.join(OUT, 'world.json')


def country_totals(fine, res):
    """Per-country totals, keyed by the names the MAP uses.

    Joined against world.json rather than the Natural Earth shapefile next
    door, because the page identifies a country by whatever name echarts
    reports for the polygon that was clicked -- matching any other source
    means maintaining a synonym table for every "United States" vs "United
    States of America" the two disagree on.

    The join is per CELL at the finest grid, not per point: 270K centres
    against 217 polygons through a spatial index, instead of 32M. A cell is
    ~5.5 km, so a count is exact and only its attribution is approximate --
    a cell straddling a border lands wholly in whichever country holds its
    centre. Returns {} rather than raising if geopandas is absent; the popup
    is a convenience and the map has to draw without it.
    """
    if not os.path.exists(WORLD_JSON):
        return {}
    try:
        import geopandas as gpd
    except Exception as e:
        print('map: no geopandas, skipping country totals:', e)
        return {}
    # Order IS the output layout -- slot n here is index n in every row, and
    # the page reads [frames, outlier frames, dog frames, outlier dog frames].
    keys = ('levels', 'out_levels', 'dog_levels', 'dog_out_levels')
    rk = str(res)
    seen = {}
    for slot, k in enumerate(keys):
        for x, y, n in ((fine.get(k) or {}).get(rk, {}).get('points') or []):
            row = seen.get((x, y))
            if row is None:
                row = seen[(x, y)] = [0, 0, 0, 0]
            row[slot] += n
    if not seen:
        return {}
    try:
        from shapely.geometry import shape

        # Built by hand, not gpd.read_file: echarts' map JSON omits the
        # per-feature "type": "Feature", and the GeoJSON reader answers a
        # frame of zero rows for it rather than failing.
        with open(WORLD_JSON) as fh:
            doc = json.load(fh)
        def rings_ok(polys):
            """Drop empty parts. world.json ships one (China) whose 15
            polygons include a 13th with no rings at all; shapely raises on
            it, and one raise used to cost every country."""
            out = []
            for poly in polys:
                keep = [r for r in poly if r and len(r) >= 4]
                if keep:
                    out.append(keep)
            return out

        names, geoms, skipped = [], [], []
        for f in doc.get('features') or []:
            nm = (f.get('properties') or {}).get('name')
            geo = f.get('geometry')
            if not nm or not geo:
                continue
            try:
                if geo.get('type') == 'MultiPolygon':
                    parts = rings_ok(geo.get('coordinates') or [])
                    if not parts:
                        continue
                    geo = {'type': 'MultiPolygon', 'coordinates': parts}
                elif geo.get('type') == 'Polygon':
                    parts = rings_ok([geo.get('coordinates') or []])
                    if not parts:
                        continue
                    geo = {'type': 'Polygon', 'coordinates': parts[0]}
                g = shape(geo)
                if not g.is_valid:
                    g = g.buffer(0)
                if g.is_empty:
                    continue
            except Exception:            # one bad outline is not 216 others
                skipped.append(nm)
                continue
            names.append(nm)
            geoms.append(g)
        if skipped:
            print(f'map: {len(skipped)} country outline(s) unusable: '
                  f'{", ".join(sorted(skipped)[:5])}')
        if not names:
            print('map: world.json has no named features, skipping countries')
            return {}
        world = gpd.GeoDataFrame({'name': names}, geometry=geoms,
                                 crs='EPSG:4326')
        cells = list(seen)
        pts = gpd.GeoDataFrame(
            {'i': range(len(cells))},
            geometry=gpd.points_from_xy([c[0] for c in cells],
                                        [c[1] for c in cells]),
            crs=world.crs)
        j = gpd.sjoin(pts, world, how='inner', predicate='within')
        j = j[~j.index.duplicated(keep='first')]   # a border point hits twice
    except Exception as e:
        print('map: country join failed:', e)
        return {}
    out = {}
    for i, nm in zip(j['i'], j['name']):
        if not isinstance(nm, str) or not nm:
            continue
        row = seen[cells[i]]
        acc = out.get(nm)
        if acc is None:
            acc = out[nm] = [0, 0, 0, 0, 0]
        for s in range(4):
            acc[s] += row[s]
        acc[4] += 1                                # cells with any frame
    # [frames, outlier frames, dog frames, outlier dog frames, cells]
    return {k: v for k, v in out.items() if v[0] or v[1]}


def build_map_points(res_list=(0.5, 0.15), fine_res=0.05):
    """Bin the harvest AND the sweep's dog calls into density grids.

    Schema 2. One pass reads ``computed_geometry`` (GeoJSON Point) from the
    ground-animal parquets into a temp table; three things aggregate from it:

      levels      harvested frames per cell, at each resolution
      dog_levels  frames with a >= MAP_CONF_MIN dog call, joined from the
                  sweep store by image_id -- where the detector actually
                  fired, and (client-side, dogs/harvest) the hit rate
      regions     one anchor point per catalog region: the MEDIAN of its
                  points, so one bad GPS sequence cannot drag a continent's
                  marker into the sea

    The browser renders cells as geo-anchored raster rects and swaps to the
    finer grid on zoom; ``fine_res`` goes to MAP_FINE_FILE, fetched only on
    deep zoom. Paths come from the lock-free catalog snapshot, so this never
    contends with the live catalog DB. READ-ONLY on the sweep store.
    """
    snap = os.path.join(REPO, 'data', 'catalog.parquet')
    if not os.path.exists(snap):
        return
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")  # stay polite to the running jobs
    con.execute("SET memory_limit='8GB'")
    con.execute("INSTALL json; LOAD json;")
    # Per-point land test: a few Mapillary sequences carry bad/interpolated
    # GPS that strings their images across open ocean (with spurious animal
    # detections), drawing fake lines on the map. Tested per point, so coastal
    # cities (whose 0.5° cell center may sit just offshore) are kept. This
    # used to be a WHERE clause; it is now one half of the outlier flag, so
    # the page can show what it hides.
    sea_test = "false"
    try:
        import numpy as np
        import pyarrow as pa
        from global_land_mask import globe

        def _is_land(lon, lat):
            lo, la = np.asarray(lon), np.asarray(lat)
            out = np.zeros(len(lo), dtype=bool)
            ok = (np.isfinite(lo) & np.isfinite(la)
                  & (np.abs(lo) <= 180) & (np.abs(la) <= 90))
            if ok.any():
                out[ok] = globe.is_land(la[ok], lo[ok])
            return pa.array(out)

        con.create_function('is_land',
                            _is_land, ['DOUBLE', 'DOUBLE'],
                            'BOOLEAN',
                            type='arrow')
        sea_test = "NOT is_land(lon, lat)"
    except Exception as e:
        print('map: land mask unavailable, no sea outliers:', e)
    rows = con.execute(
        "SELECT DISTINCT path, region FROM read_parquet(?) "
        "WHERE kind='ground_animals'", [snap]).fetchall()
    # hidden regions never enter the map at all -- not as cells, not as a
    # marker, and not in the country totals the card reads
    by_path = {p: r for p, r in rows
               if os.path.exists(p) and r not in HIDE_REGIONS}
    if not by_path:
        con.close()
        return
    con.execute("CREATE TEMP TABLE preg(path VARCHAR, region VARCHAR)")
    con.executemany("INSERT INTO preg VALUES (?, ?)", list(by_path.items()))
    # image_id rides along so the dogs layer can join the sweep store; region
    # rides along so each region gets a marker anchored where its data is;
    # sequence rides along so a frame can be judged against its own session
    con.execute(
        """
      CREATE TEMP TABLE raw AS
      SELECT lon, lat, iid, region, seq FROM (
        SELECT TRY_CAST(json_extract(computed_geometry,'$.coordinates[0]') AS DOUBLE) lon,
               TRY_CAST(json_extract(computed_geometry,'$.coordinates[1]') AS DOUBLE) lat,
               TRY_CAST(g.image_id AS UBIGINT) iid, p.region,
               CAST(g.sequence AS VARCHAR) seq
        FROM read_parquet(?, filename=true, union_by_name=true) g
        JOIN preg p ON g.filename = p.path
        WHERE computed_geometry IS NOT NULL)
      WHERE lon BETWEEN -180 AND 180 AND lat BETWEEN -90 AND 90""",
        [sorted(by_path)])
    # one row per capture session: where it sat, and how far it wandered
    con.execute("""
      CREATE TEMP TABLE sq AS
      SELECT seq, median(lon) mlon, median(lat) mlat,
             greatest(max(lat) - min(lat), max(lon) - min(lon)) span
      FROM raw WHERE seq IS NOT NULL GROUP BY seq""")
    # A sequence with no id cannot be judged against itself, so coalesce to
    # false: an unjudgeable frame is kept, never quietly called an outlier.
    con.execute(f"""
      CREATE TEMP TABLE pts AS
      SELECT r.lon, r.lat, r.iid, r.region,
             ({sea_test}) OR coalesce(
                s.span > {MAP_SEQ_SPAN}
                AND greatest(abs(r.lon - s.mlon),
                             abs(r.lat - s.mlat)) > {MAP_SEQ_OFF},
                false) AS bad
      FROM raw r LEFT JOIN sq s USING (seq)""")
    con.execute("DROP TABLE raw")
    con.execute("DROP TABLE sq")
    total, outlier_total = con.execute(
        "SELECT count(*) FILTER (WHERE NOT bad), count(*) FILTER (WHERE bad) "
        "FROM pts").fetchone()

    # frames where the sweep called a dog: distinct image_ids with a
    # confident detection, from the newest generation in the store
    dogs_total = dogs_outlier_total = 0
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        import store as _store
        det = _store._sql_src(
            _store._store_globs(_store.get_detect_root(), 'det'))
        gen = con.execute(f"SELECT max(gen) FROM {det}").fetchone()[0]
        con.execute(
            f"""
          CREATE TEMP TABLE dpts AS
          SELECT p.lon, p.lat, p.bad FROM pts p
          JOIN (SELECT DISTINCT TRY_CAST(image_id AS UBIGINT) iid
                FROM {det} WHERE gen = ? AND conf >= ?) d USING (iid)""",
            [gen, MAP_CONF_MIN])
        dogs_total, dogs_outlier_total = con.execute(
            "SELECT count(*) FILTER (WHERE NOT bad), "
            "count(*) FILTER (WHERE bad) FROM dpts").fetchone()
    except Exception as e:
        print('map: sweep store unavailable, no dogs layer:', e)
        con.execute("CREATE TEMP TABLE IF NOT EXISTS dpts(lon DOUBLE, "
                    "lat DOUBLE, bad BOOLEAN)")

    def grid(table, res, bad):
        """Cells at one resolution, from the clean points or the outliers."""
        rows = con.execute(f"""
          SELECT round(floor(lon/{res})*{res}+{res / 2}, 4) x,
                 round(floor(lat/{res})*{res}+{res / 2}, 4) y, count(*) n
          FROM {table} WHERE bad = {'true' if bad else 'false'}
          GROUP BY 1, 2""").fetchall()
        pts = [[r[0], r[1], r[2]] for r in rows]
        return {'res': res, 'max': max((p[2] for p in pts), default=0),
                'points': pts}

    levels = {str(r): grid('pts', r, False) for r in res_list}
    dog_levels = {str(r): grid('dpts', r, False) for r in res_list}
    # The outlier grids ship alongside rather than instead: the page merges
    # them back in when the box is unticked, so nothing is hidden that cannot
    # be shown again without a rebuild. They are small -- a few thousand
    # cells against seventy thousand.
    out_levels = {str(r): grid('pts', r, True) for r in res_list}
    dog_out_levels = {str(r): grid('dpts', r, True) for r in res_list}
    # The ANCHOR is clean-only on purpose -- that median is what stops one
    # teleporting sequence dragging a continent's marker into the sea. The
    # COUNT ships both ways, because the marker's tooltip says "frames on the
    # map" and the map's own total changes with the outlier toggle.
    regions = [{'key': r[0], 'lon': round(r[1], 3), 'lat': round(r[2], 3),
                'n': r[3], 'n_bad': r[4]}
               for r in con.execute(
                   "SELECT region, median(lon) FILTER (WHERE NOT bad), "
                   "median(lat) FILTER (WHERE NOT bad), "
                   "count(*) FILTER (WHERE NOT bad), "
                   "count(*) FILTER (WHERE bad) "
                   "FROM pts GROUP BY region ORDER BY region").fetchall()
               if r[1] is not None]
    fine = {'levels': {str(fine_res): grid('pts', fine_res, False)},
            'dog_levels': {str(fine_res): grid('dpts', fine_res, False)},
            'out_levels': {str(fine_res): grid('pts', fine_res, True)},
            'dog_out_levels': {str(fine_res): grid('dpts', fine_res, True)}}
    countries = country_totals(fine, fine_res)
    con.close()

    out = {'schema': 3, 'total': total, 'dogs_total': dogs_total,
           'outlier_total': outlier_total,
           'dogs_outlier_total': dogs_outlier_total,
           'seq_span': MAP_SEQ_SPAN, 'seq_off': MAP_SEQ_OFF,
           'conf_min': MAP_CONF_MIN, 'fine_res': fine_res,
           'levels': levels, 'dog_levels': dog_levels,
           'out_levels': out_levels, 'dog_out_levels': dog_out_levels,
           'regions': regions, 'countries': countries,
           'country_res': fine_res,
           'built_at': time.strftime('%Y-%m-%d %H:%M')}
    os.makedirs(OUT, exist_ok=True)
    for path, payload in ((MAP_FILE, out), (MAP_FINE_FILE, fine)):
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f)
        os.replace(tmp, path)


# ── per-region command generator ────────────────────────────────────────────
# These name drives, so they are configuration. Unset, the generator still
# renders -- with the placeholder in place of the path, which is honest about
# what the operator has to supply and is copy-paste-obvious when it is wrong.
CMD_GRID_CSV = cfg('grid_csv', 'original_global_grid_5deg.csv')
CMD_WORK = cfg('work_dir', '<work-dir>')  # outputs
CMD_IMAGE_DIR = cfg('image_dir', '<image-dir>')  # dl target
CMD_PROXIES = cfg('proxies', 'proxies.txt')
# written by consolidate_data.py; repo-relative, so not configuration
CMD_DATA_CATALOGUE = os.path.join(REPO, 'data', 'data_root.txt')


def data_root():
    """The single consolidated DATA grid_runs dir, read live from the data-root
    catalogue written by tools/catalog/consolidate_data.py. Falls back to the
    work drive's grid_runs if no catalogue exists yet."""
    try:
        with open(CMD_DATA_CATALOGUE) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    return line.rstrip('/')
    except OSError:
        pass
    return CMD_WORK + '/grid_runs'


def _drive_of(path):
    """Mount-point basename for a path (matches the catalog's drive labels)."""
    try:
        p = os.path.realpath(path)
        dev = os.stat(p).st_dev
        while True:
            par = os.path.dirname(p)
            if par == p or os.stat(par).st_dev != dev:
                return os.path.basename(p) or None
            p = par
    except OSError:
        return None


def _root_by_drive():
    """{drive label: grid_runs root} from the gitignored catalog dirs file."""
    cfg = os.path.join(REPO, 'data', 'catalog_dirs.txt')
    out = {}
    try:
        with open(cfg) as f:
            roots = [
                ln.strip() for ln in f if ln.strip() and not ln.startswith('#')
            ]
    except OSError:
        return out
    for r in roots:
        d = _drive_of(r)
        if d:
            out[d] = r
    return out


def region_data_root(region):
    """The grid_runs root where THIS region's parquet data actually lives, found
    by scanning the filesystem (so it stays accurate even right after a move,
    when the catalog/data-root catalogue may be stale). Picks the drive holding
    the most of the region's all_data; falls back to data_root() if none found."""
    best, best_n = None, 0
    for root in _root_by_drive().values():
        n = len(
            glob.glob(
                os.path.join(root, f'{region}_*',
                             f'all_data_{region}_*.parquet')))
        if n > best_n:
            best, best_n = root, n
    return best or data_root()


def region_drives(db):
    """{region: {'src': [roots with data], 'img': [roots with images]}}."""
    rbd = _root_by_drive()
    try:
        con = duckdb.connect(db, read_only=True)
    except duckdb.Error:
        return {}
    data, img = {}, {}
    try:
        for reg, drv in con.execute(
                "SELECT DISTINCT region, drive FROM files").fetchall():
            data.setdefault(reg, set()).add(drv)
        for reg, drv in con.execute(
                "SELECT DISTINCT region, drive FROM images").fetchall():
            img.setdefault(reg, set()).add(drv)
    except duckdb.Error:
        pass
    con.close()
    out = {}
    for reg in set(data) | set(img):
        allds = data.get(reg, set()) | img.get(reg, set())
        out[reg] = {
            'src': sorted({rbd[d]
                           for d in allds if d in rbd}),
            'img': sorted({rbd[d]
                           for d in img.get(reg, set()) if d in rbd}),
        }
    return out


def region_locations(db):
    """Per region: which drives hold its parquet data, and which hold its jpgs.

    Rows are sorted by region name and each region's drives biggest-first, so
    "where does Europe actually live?" is answerable at a glance -- including
    the regions whose data and images sit on different drives.
    """
    try:
        con = duckdb.connect(db, read_only=True)
    except duckdb.Error:
        return []
    data, img = {}, {}
    try:
        for reg, drv, n, b in con.execute(
                "SELECT region, drive, count(*), coalesce(sum(size_bytes),0) "
                "FROM files GROUP BY 1,2 ORDER BY 4 DESC").fetchall():
            data.setdefault(reg, []).append((drv, n, b))
        for reg, drv, n, b in con.execute(
                "SELECT region, drive, coalesce(sum(n_images),0), "
                "coalesce(sum(bytes),0) FROM images GROUP BY 1,2 "
                "ORDER BY 3 DESC").fetchall():
            img.setdefault(reg, []).append((drv, n, b))
    except duckdb.Error:
        pass
    con.close()
    return [{
        'region': r.replace('_', ' '),
        'data': data.get(r, []),
        'img': img.get(r, [])
    } for r in sorted(set(data) | set(img)) if r not in HIDE_REGIONS]


def render_locations(locs):
    """The 'where everything lives' table: data drives vs image drives."""

    def chips(items, unit, kind):
        """``kind`` ('data'/'img') tints the chip, so a drive's role is legible
        without reading the column header -- which matters because the same
        drive name can appear on both sides of a row."""
        if not items:
            return '<span class="lnone">none</span>'
        out = []
        for drv, n, b in items:
            size = f' · {hbytes(b)}' if b else ''
            lab = unit[:-1] if n == 1 else unit
            out.append(f'<span class="chip {kind}"><b>{drv}</b> '
                       f'{human(n)} {lab}{size}</span>')
        return ''.join(out)

    head = ('<div class="loc lh"><div>Region</div>'
            '<div><span class="swatch data"></span>Data — parquet</div>'
            '<div><span class="swatch img"></span>Images — jpgs</div></div>')
    return head + ''.join(
        f'<div class="loc"><div class="lname">{l["region"]}</div>'
        f'<div class="chips">{chips(l["data"], "files", "data")}</div>'
        f'<div class="chips">{chips(l["img"], "jpgs", "img")}</div></div>'
        for l in locs)


def build_commands(region, src_dirs, img_dirs):
    """The 5 ready-to-run pipeline commands for one region, drives filled in."""
    work_grid = region_data_root(region)  # per-region: where THIS region's
    work_root = os.path.dirname(work_grid)  # data actually lives (filesystem)
    # The audit's diff builds its "already have" set by scanning --dirs for
    # all_data_*.parquet, so the data drive ITSELF must be in --dirs. Leaving it
    # out makes the diff treat every already-extracted image on it as missing.
    src = [work_grid
           ] + [d for d in src_dirs if d not in (work_grid, CMD_IMAGE_DIR)]
    img = [d for d in img_dirs if d != CMD_IMAGE_DIR]
    dirs = ' \\\n         '.join(src)
    have = (' \\\n  --have-dir ' + ' '.join(img)) if img else ''
    extract = (
        f"python batch_chunks_mp_api.py {CMD_GRID_CSV} \\\n"
        f"  --parent-dir {work_grid} \\\n"
        f"  --image-dir {CMD_IMAGE_DIR}{have} \\\n"
        f"  --region {region} \\\n"
        f"  --token 1 --outer-max-workers 5 --search-max-workers 150 \\\n"
        f"  --entity-max-workers 520 --api-chunk-size 5000 \\\n"
        f"  --parquet-chunk-size 100000 --no-download-images --visualize")
    audit = (f"python coverage_audit.py audit {CMD_GRID_CSV} \\\n"
             f"  --dirs {dirs} \\\n"
             f'  --data-dir "{work_grid}" \\\n'
             f'  --missing-out "{work_root}/coverage_missing" \\\n'
             f'  --inscope-out "{work_root}/coverage_missing_inscope" \\\n'
             f"  --proxies {CMD_PROXIES} \\\n"
             f"  --wait \\\n"
             f"  --outer-workers 5 \\\n"
             f"  --region {region}")
    meta = (f"python backfill_missing.py \\\n"
            f"  --inscope {work_root}/coverage_missing_inscope \\\n"
            f"  --out-dir {work_grid} \\\n"
            f"  --no-download --entity-workers 256 --processes 2 \\\n"
            f"  --region {region}")
    dl = (f"python backfill_missing.py --download-only \\\n"
          f"  --out-dir {work_grid} \\\n"
          f"  --image-dir {CMD_IMAGE_DIR} \\\n"
          f"  --download-workers 10{have} \\\n"
          f"  --region {region}")
    consolidate = (f"python tools/catalog/consolidate_data.py \\\n"
                   f"  --dest {work_grid} \\\n"
                   f"  --region {region} \\\n"
                   f"  --on-conflict merge")
    return [extract, audit, meta, dl, consolidate]


def commands_payload(region, db):
    """Build a region's commands with drives read LIVE from the catalog.

    The region name is validated against the stats snapshot (which lists every
    region), then its drives are pulled straight from the catalog so data newly
    added to any drive is reflected on the next Generate. Falls back to the
    snapshot's stored drives only if the catalog is momentarily locked
    (mid-refresh).
    """
    try:
        with open(STATS_FILE) as f:
            stats = json.load(f)
    except (OSError, ValueError):
        stats = []
    by = {s['key']: s for s in stats}
    key = next((k for k in by if k.lower() == region.lower()), None)
    if not key:
        return None
    live = region_drives(db).get(key)  # live from the catalog
    if live is None:  # catalog busy / no data -> snapshot
        s = by[key]
        live = {'src': s.get('src_dirs', []), 'img': s.get('img_dirs', [])}
    return {
        'region': key,
        'commands': build_commands(key, live['src'], live['img'])
    }


# ── detection sweep status (§7.2) ───────────────────────────────────────────
# The sweep engine publishes $DETECT_ROOT/status.json atomically; we only ever
# read that file — never DuckDB — from a handler thread (§7.2: the catalog
# writer lock must not be contended by a status poll).
try:
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    from status import read_status as _read_detect_status
except Exception:  # detect tooling absent -> off
    _read_detect_status = None
try:
    from status import side_status_paths as _side_status_paths
    from status import default_status_path as _live_status_path
except Exception:  # older detect tooling: the live store only
    _side_status_paths = None
    _live_status_path = None


def _status_ts(path):
    """Publish time of a status document, or None when it has no usable one.

    The age read_status reports is relative to now, so the publish time is
    rebuilt from it; a document with no age (missing, unparsable) or an
    unusable one is None and can never be chosen. Never raises: one bad file
    beside the live store must not blank the panel."""
    try:
        d = _read_detect_status(path, stale_after=1e12) or {}
        ts = d.get('ts')
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            if 'age_s' not in d:
                return None
            ts = time.time() - float(d['age_s'])
        ts = float(ts)
        return ts if math.isfinite(ts) else None
    except Exception:
        return None


def _detect_status_path():
    """(path, side) of the status document the sweep panel shows.

    A candidate detector sweeps into its own store (a sibling detect_*
    directory) so the live store stays untouched; the panel reads the live
    store only, so that sweep was invisible and the panel kept showing the
    run that ended. Whichever document was published LAST is the sweep there
    is to watch: a side store's while it runs, and still after it pauses,
    crashes or finishes -- falling back to a months-old finished run the
    moment a multi-day sweep paused hid exactly the event worth seeing. Once
    the side store is promoted it becomes the live root, and the old store
    beside it is older, so the panel follows it there with no special case.
    Ties go to the live store.
    """
    if _side_status_paths is None or _live_status_path is None:
        return None, False
    live = _live_status_path()
    best, best_ts = None, _status_ts(live)
    try:
        sides = _side_status_paths()
    except Exception:
        sides = []
    for p in sides:
        ts = _status_ts(p)
        if ts is not None and (best_ts is None or ts > best_ts):
            best, best_ts = p, ts
    return (best, True) if best else (live, False)


def _side_model():
    """The model the shown side store's newest run loaded, or None while
    the panel shows the live store. Never raises."""
    try:
        path, side = _detect_status_path()
        if not side:
            return None
        cur = _sweep_archive().current_model(os.path.dirname(path)) or {}
        return {'panel_store': os.path.basename(os.path.dirname(path)),
                'panel_model': (cur.get('comet_run') or cur.get('sha8')
                                or (os.path.basename(cur['engine'])
                                    if cur.get('engine') else None)),
                'panel_started': cur.get('run_started')}
    except Exception:
        return None


_detect_lock = threading.Lock()
_detect_memo = {'t': 0.0, 'body': None}


def detect_payload():
    """Sweep status for /api/detect, memoized 2 s under a lock so N open
    tabs collapse to <=0.5 file reads/s (§7.2). Absent / unparsable degrade
    to {'running': False, 'ever': False} — nothing is known, which is not the
    same answer as an idle sweep and must not render as one."""
    with _detect_lock:
        now = time.monotonic()
        if _detect_memo['body'] is not None and now - _detect_memo['t'] < 2.0:
            return _detect_memo['body']
        if _read_detect_status is None:
            body = {'running': False, 'ever': False}
        else:
            try:
                # Read the doc WHOLE, then decide what is still true. The
                # staleness rule used to throw the whole payload away, so a
                # finished sweep -- 32.5M images, 3.3M positives, a hundred
                # per cent complete -- rendered as six em-dashes. Those totals
                # are permanent facts: the run ended, it did not un-happen.
                # Only the instantaneous fields go, because those would be
                # lies about a process that is not running.
                path, side = _detect_status_path()
                body = dict(
                    _read_detect_status(path, stale_after=1e12) or {})
                # Which store this document came from: a side store is a
                # candidate's sweep, and its numbers are not the counts the
                # rest of the page shows, so the panel has to say so.
                body['side_store'] = side
                body['store'] = (os.path.basename(os.path.dirname(path))
                                 if path else None)
                # A missing or unparsable status.json collapses to the same
                # {'running': False} a genuinely idle sweep gets, and the
                # panel drew that as "sweep idle -- 0 of 17 complete" over a
                # finished 32.5M-image harvest: a claim it had no document to
                # make. Only a real document carries an age, so that is what
                # says one was read.
                body['ever'] = 'age_s' in body
                fresh = float(body.get('age_s') or 0) <= 120.0
                live = fresh and str(body.get('state')) == 'running'
                body['running'] = live
                if not live:
                    done = float(body.get('imgs_done') or 0)
                    total = float(body.get('imgs_total') or 0)
                    body['finished'] = bool(total and done >= total)
                    # An ETA is a claim about a process, so it goes. So does
                    # the GPU sample: it is one instantaneous reading taken at
                    # the run's last publish, and left in it put "GPU 27%" on
                    # the panel two days after that run stopped, against the
                    # machine panel's live 86% three sections down the page.
                    body.pop('eta_s', None)
                    body.pop('gpu', None)
                    # Per drive, done/total is work that HAPPENED and stays --
                    # dropping the whole block took the bars with it. The rate,
                    # the queue depth and the stall flag all describe a reader
                    # that is not reading, so only those three go.
                    body['drives'] = {
                        d: {'done': v.get('done'), 'total': v.get('total')}
                        for d, v in (body.get('drives') or {}).items()
                        if isinstance(v, dict)
                    }
            except Exception:
                body = {'running': False, 'ever': False}
        _detect_memo.update(t=now, body=body)
        return body


# PreviewWriter filenames: <epoch_ms>_<image_id>_<conf*100, 3 digits>.jpg
RECENT_N = 100  # size of the pool the grid samples from
_CROP_RE = re.compile(r'^(\d{10,})_([A-Za-z0-9_-]{1,64})_(\d{3})\.jpg$')
CROP_WINDOW_S = 60.0  # keep the grid strictly "the last minute"
# The client trims this to a whole number of grid rows, so it must ask for
# MORE than it shows (a 8-wide grid wants 16) and slice off the remainder.
CROP_CAP = 24  # tiles offered; a random sample when more are eligible

# ── hard negatives (false-positive flags) ───────────────────────────────────
# recent_crops/ is a rolling ~200-file window the sweep prunes within minutes,
# so a flag CANNOT be a reference into it: we copy the pixels out at flag time
# and the jsonl record is fsync'd before the request returns. The image_id is
# recorded too, so even a flag that lost the race with the pruner can be
# re-cut from the original full-res image later.
HN_DIR = os.path.join(REPO, 'data', 'hard_negatives')
# Interpreter that runs the sweep -- a different env from the dashboard's
# (it needs torch/TensorRT/ultralytics). Falls back to the interpreter running
# this process, which is right for a single-env checkout and wrong-but-loud
# for a split one: the sweep fails on import rather than silently not starting.
SWEEP_PYTHON = cfg('sweep_python', sys.executable, env='SWEEP_PYTHON')
# The guesser needs torch and transformers; the dashboard does not, and on
# this box they are different environments. Resolved from config so no
# machine's layout ends up in a public repo.
TRIAGE_PYTHON = cfg('triage_python', sys.executable, env='TRIAGE_PYTHON')
# Confusion matrices live on Comet, so topping the cache up needs an
# interpreter with comet_ml and a file holding the key. Both are config, and
# BOTH must be set for the top-up to run at all -- a clone that has neither
# should never make a surprise network call, and the panel simply shows no
# matrix, which is what it did before any of this existed.
CONFUSION_PYTHON = cfg('confusion_python', '', env='CONFUSION_PYTHON')
# Scoring a run against its own val split needs ultralytics and torch, which
# is the sweep's environment rather than the dashboard's. Defaults to it for
# that reason; a checkout with neither simply never scores and the panel says
# so instead of pretending.
MISTAKES_PYTHON = cfg('mistakes_python', '', env='MISTAKES_PYTHON')
COMET_ENV_FILE = cfg('comet_env_file', '', env='COMET_ENV_FILE')
TRIAGE_WATCH = cfg_int('triage_watch', 300, env='TRIAGE_WATCH')
# Which model the Run button uses, and on what. Config rather than a constant:
# the better model needs a GPU to be practical, and the GPU on this kind of
# box is also the one training runs on. Empty means the tool's own defaults.
# The Run button is only offered where a run could actually work: an
# interpreter was named in config. A clone that never set one sees nothing,
# exactly as before this existed.
CONFIGURED_TRIAGE = bool(cfg('triage_python', '', env='TRIAGE_PYTHON'))
TRIAGE_MODEL = cfg('triage_model', '', env='TRIAGE_MODEL')
TRIAGE_DEVICE = cfg('triage_device', '', env='TRIAGE_DEVICE')
def leash_store():
    """The leash verdict store, or None if the tool is not present.

    Loaded lazily and never fatally: leash labelling is an extra axis on the
    review page, and a checkout without it should lose the two buttons, not
    the page.
    """
    if _LEASH.get('tried'):
        return _LEASH.get('mod')
    _LEASH['tried'] = True
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        import leash_store
        _LEASH['mod'] = leash_store
    except Exception:
        _LEASH['mod'] = None
    return _LEASH['mod']


_LEASH = {}
HN_CROPS = os.path.join(HN_DIR, 'crops')
HN_FULL = os.path.join(HN_DIR, 'full')
HN_LABELS = os.path.join(HN_DIR, 'labels.jsonl')
FLAG_LABEL = 'false_positive'
# Reviewers mine BOTH error directions. A false positive is a hard negative;
# a low-confidence detection that really is a dog is a hard POSITIVE, and for
# a gate tuned on recall those are the expensive ones to get wrong. They live
# in a parallel tree so harvest_flagged.py -- which reads hard_negatives and
# filters on label -- keeps working untouched.
HP_DIR = os.path.join(REPO, 'data', 'hard_positives')
POS_LABEL = 'true_positive'
FLAG_LABELS = (FLAG_LABEL, POS_LABEL)

# Who judged a crop, in the word every store in this repo uses for it.
# Imported and NOT lazy, unlike leash_store() above: that one is optional
# tooling and a checkout without it should lose two buttons rather than the
# page, while this is a single word shared by five ledgers, and the fallback a
# guarded import would need is precisely the second spelling of `admin` this
# constant exists to prevent. fn_audit is in-tree and imports nothing but the
# standard library, so it cannot fail the way an optional dependency can.
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
import fn_audit as _fn_audit  # noqa: E402

sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
import work_strip  # noqa: E402
from fn_audit import (AUTHOR_FIELD, GEN_FIELD,  # noqa: E402,F401
                      LEGACY_AUTHOR, LEGACY_GEN, author_of, gen_of)

# An annotation nobody can be named for. _gate() answers every request before
# a route is matched, so a POST that reaches a write path here is signed in by
# construction: a missing annotator is a PROGRAMMING error -- a route that
# forgot to pass self.session -- and not a state a reviewer can reach. It is
# refused rather than recorded, and NOT because a flag cannot be taken back:
# undo takes one out through _rewrite_labels. It is refused because a row
# written with no author reads as the admin's for the life of the project,
# which would claim a person made a call they never made. A refusal is one
# visible failure at the first click, and it writes nothing untrue.
NO_AUTHOR = 'no annotator — this write was not made by a signed-in account'

_flag_lock = threading.Lock()
_flagged = {}  # label -> set of crop names; built once, then kept in memory


def _store_for(label):
    """Paths for one label, resolved from the CURRENT module globals.

    Deliberately not a constant dict built at import: HN_DIR/HN_LABELS are
    module-level knobs that tests (and any future config) rebind, and a
    snapshot taken at import silently keeps writing to the old location.
    """
    if label == POS_LABEL:
        return {'dir': HP_DIR,
                'crops': os.path.join(HP_DIR, 'crops'),
                'full': os.path.join(HP_DIR, 'full'),
                'labels': os.path.join(HP_DIR, 'labels.jsonl')}
    return {'dir': HN_DIR, 'crops': HN_CROPS, 'full': HN_FULL,
            'labels': HN_LABELS}


def _load_flags(path=None):
    """Crop names already in a ledger. Call under ``_flag_lock``.

    A torn final line (crash mid-append) is skipped rather than fatal — the
    rest of the ledger is still authoritative.
    """
    names = set()
    try:
        with open(path or HN_LABELS) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get('crop'):
                    names.add(rec['crop'])
    except OSError:  # never flagged anything yet
        pass
    return names


def _flag_names(label=FLAG_LABEL):
    """The in-memory flag set for one label, loaded once. Under ``_flag_lock``.

    ``_flagged = None`` still means "forget everything and re-read", which is
    how tests force a reload from disk; it used to be the single set's own
    uninitialised sentinel.
    """
    global _flagged
    if not isinstance(_flagged, dict):
        _flagged = {}
    if label not in _flagged:
        _flagged[label] = _load_flags(_store_for(label)['labels'])
    return _flagged[label]


def _all_flagged_ids():
    """image_ids judged under ANY label. Under ``_flag_lock``.

    Either verdict removes a crop from the queue: the reviewer has decided,
    and showing it again is the exact waste this whole ledger exists to stop.
    """
    out = set()
    for lb in FLAG_LABELS:
        for nm in _flag_names(lb):
            m = _CROP_RE.match(nm)
            if m:
                out.add(m.group(2))
    return out


def _copy_out(src, dst):
    """Copy src->dst through a tmp file, so a partial copy is never visible.

    Returns False (not an exception) when src is already gone — that is the
    expected race with the writer's pruner, not an error.
    """
    tmp = dst + '.part'
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, 'rb') as r, open(tmp, 'wb') as w:
            shutil.copyfileobj(r, w)
            w.flush()
            os.fsync(w.fileno())
        os.replace(tmp, dst)
        return True
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def _rewrite_labels(drop, label=FLAG_LABEL):
    """Rewrite one ledger without ``drop``'s record, atomically.

    ONE crop comes out and nothing else does. A line this cannot parse is
    carried through exactly as it was read: the readers skip a torn final line
    (a crash mid-append) and call the rest authoritative, and this used to be
    the one place that quietly disagreed -- it kept what it could read and
    dropped what it could not, so an undo by one person silently spent a
    damaged line out of a ledger holding everybody's work. A line that cannot
    be read is not the crop being withdrawn, and deciding it is worthless is
    not this function's call to make.
    """
    st = _store_for(label)
    keep = []
    try:
        with open(st['labels']) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    keep.append(s)
                    continue
                if isinstance(rec, dict) and rec.get('crop') == drop:
                    continue
                keep.append(s)
    except OSError:
        keep = []
    os.makedirs(st['dir'], exist_ok=True)
    tmp = st['labels'] + '.part'
    with open(tmp, 'w') as w:
        for s in keep:
            w.write(s + '\n')
        w.flush()
        os.fsync(w.fileno())
    os.replace(tmp, st['labels'])


def flag_crop(name, label=FLAG_LABEL, undo=False, now=None, by=None):
    """Record (or undo) one crop's verdict, and who made it. (body, code).

    ``label`` picks the store: false_positive -> hard_negatives,
    true_positive -> hard_positives. ``by`` is the signed-in username and is
    required in both directions -- see NO_AUTHOR. Idempotent in both
    directions: a second flag neither duplicates the jsonl line nor re-copies,
    and undoing something never flagged is a no-op success. Only a malformed
    name, an unknown label or a nameless annotator is a 4xx; every filesystem
    failure comes back 200 with ``ok:false`` so a cosmetic button never 500s.

    A new row carries ``gen``, the detector generation of the store the crop
    is resolved against (_review_gen): its conf names a box only there. A
    flag whose generation cannot be named comes back 200 ``ok:false``
    (NO_GEN) and nothing moves.
    """
    name = name or ''
    m = _CROP_RE.match(name)
    if not m:
        return {'ok': False, 'error': 'malformed crop name'}, 400
    if label not in FLAG_LABELS:
        return {'ok': False, 'error': 'unknown label %r' % (label,)}, 400
    # An undo is held to the same rule as a flag. It is not a lesser act --
    # it REWRITES a ledger, taking a judgement out of a training set -- and
    # a caller that cannot say who is doing that is the same bug either way.
    if not by:
        return {'ok': False, 'error': NO_AUTHOR}, 400
    # which detector the crop's conf names a box of -- before anything below
    # moves a verdict out of the other ledger
    gen = None if undo else _review_gen(name)
    if not undo and gen is None:
        return {'ok': False, 'error': NO_GEN}, 200
    st = _store_for(label)
    try:
        with _flag_lock:
            names = _flag_names(label)
            if undo:
                if name in names:
                    _rewrite_labels(name, label)
                    names.discard(name)
                    for p in (os.path.join(st['crops'], name),
                              os.path.join(st['full'], name)):
                        try:
                            os.remove(p)
                        except OSError:  # never copied, or already gone
                            pass
                return {'ok': True, 'undone': True, 'label': label,
                        'total': len(names),
                        'flagged_total': len(_flag_names(FLAG_LABEL)),
                        'positive_total': len(_flag_names(POS_LABEL))}, 200
            # Already flagged -> no second line, no re-copy, and the annotator
            # on it does not change. A second reviewer pressing the verdict a
            # crop already carries is AGREEING with it, not re-deciding it:
            # the call is the same call, and it is still the first person's.
            # (The leash store answers the other way round -- see its
            # record() -- because there a second click can carry a different
            # label, and the row holds one verdict rather than a history.)
            if name in names:
                return {'ok': True, 'copied': False, 'duplicate': True,
                        'label': label, 'total': len(names),
                        'flagged_total': len(_flag_names(FLAG_LABEL)),
                        'positive_total': len(_flag_names(POS_LABEL))}, 200
            # A crop cannot be both. Re-deciding replaces the old verdict
            # rather than filing the same image under both labels, which
            # would put one image in a dataset twice with opposite classes.
            other = POS_LABEL if label == FLAG_LABEL else FLAG_LABEL
            moved_crop = moved_full = False
            if name in _flag_names(other):
                _rewrite_labels(name, other)
                _flag_names(other).discard(name)
                ost = _store_for(other)
                # MOVE the copies rather than delete-and-recopy. The recopy
                # below reads the live pool, and a crop being re-judged from
                # the audit view left that pool minutes after it was first
                # flagged -- so deleting here and copying from the pool lost
                # the image entirely, leaving a ledger entry with no picture.
                for src, dst, flag_it in (
                        (os.path.join(ost['crops'], name),
                         os.path.join(st['crops'], name), 'crop'),
                        (os.path.join(ost['full'], name),
                         os.path.join(st['full'], name), 'full')):
                    try:
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        os.replace(src, dst)
                        if flag_it == 'crop':
                            moved_crop = True
                        else:
                            moved_full = True
                    except OSError:
                        try:
                            os.remove(src)
                        except OSError:
                            pass
            # the two copies are independent: the full frame can survive the
            # prune a beat longer than the crop, or vice versa. And the source
            # is the crop's own directory -- reading recent_crops alone left
            # 368 harvested crops filed with copied:false and no picture.
            src = crop_dir(name)
            got_crop = moved_crop or _copy_out(
                os.path.join(src, name), os.path.join(st['crops'], name))
            got_full = moved_full or _copy_out(
                os.path.join(src, 'full', name),
                os.path.join(st['full'], name))
            rec = {'image_id': m.group(2),
                   'conf': round(int(m.group(3)) / 100.0, 2),
                   'ts': int(m.group(1)), 'crop': name, 'label': label,
                   'copied': bool(got_crop or got_full),
                   'flagged_at': int(time.time() if now is None else now),
                   AUTHOR_FIELD: str(by), GEN_FIELD: gen}
            os.makedirs(st['dir'], exist_ok=True)
            with open(st['labels'], 'a') as w:
                w.write(json.dumps(rec) + '\n')
                w.flush()
                os.fsync(w.fileno())  # a flag must survive a crash
            names.add(name)
            return {'ok': True, 'copied': bool(got_crop or got_full),
                    'label': label, 'total': len(names),
                    'flagged_total': len(_flag_names(FLAG_LABEL)),
                    'positive_total': len(_flag_names(POS_LABEL))}, 200
    except OSError as e:
        sys.stderr.write('flag_crop(%s,%s): %s\n' % (name, label, e))
        return {'ok': False, 'error': str(e)}, 200


def crops_payload(window_s=CROP_WINDOW_S, cap=CROP_CAP, now_ms=None):
    """Recent detection crops for /api/detect/crops.

    One ``os.listdir`` and no stat calls — the age comes out of the filename —
    so this stays cheap enough to serve from a handler thread. The writer keeps
    ~120 s of files; we show only the last ``window_s``, and when more than
    ``cap`` qualify we return a *random* sample so repeated calls (and the
    Shuffle button) surface different detections rather than the same newest N.

    A missing/unreadable directory is the normal pre-sweep state, not an error:
    it degrades to the empty payload the client renders as "no detections".

    ``has_full`` says whether the writer also left a full frame (with the box
    already drawn) in the ``full/`` subdir, i.e. whether the tile is worth
    making clickable. It comes from ONE extra listdir folded into a set — never
    a stat per crop — and an absent subdir just means "no lightboxes yet".
    """
    now_ms = time.time() * 1000 if now_ms is None else now_ms
    try:
        names = os.listdir(CROPS)
    except OSError:  # absent, unreadable, not a dir
        return {'crops': [], 'total_last_min': 0}
    try:
        full = set(os.listdir(os.path.join(CROPS, 'full')))
    except OSError:  # writer predates full frames, or none written yet
        full = frozenset()
    # Pool = the newest RECENT_N detections, not a wall-clock window. On the
    # slow drives a 60 s window can legitimately contain nothing (the sweep
    # samples ~4 crops/s only from positives), so the grid sat empty; "last
    # N detections" always has something to show once the sweep has started.
    elig = []
    for name in names:
        m = _CROP_RE.match(name)
        if not m:
            continue
        ts = int(m.group(1))
        if ts > now_ms + 5000:  # clock skew guard
            continue
        elig.append({
            'name': name,
            'image_id': m.group(2),
            'ts': ts,
            'conf': round(int(m.group(3)) / 100.0, 2),
            'age_s': max(0, int((now_ms - ts) / 1000)),
            'has_full': name in full
        })
    # newest RECENT_N form the pool, then a random sample of `cap` from it
    elig.sort(key=lambda c: -c['ts'])
    pool = elig[:RECENT_N]
    # No flag state here any more. The grid this feeds shows a random sample
    # of the last minute and nothing to do to it; judging lives on
    # /audit/review, which reads the ledger itself. Seeding it from here cost
    # the flag lock and a set intersection on every 60 s poll, for a field
    # nothing reads.
    return {
        'crops': random.sample(pool, cap) if len(pool) > cap else pool,
        'total_last_min': len(pool),
        'pool_n': RECENT_N,
    }


_build_lock = threading.Lock()
_refresh = {'running': False, 'last': None, 'error': None}


def _do_build(args):
    """Run one build under the global lock (shared by the timer and button)."""
    with _build_lock:
        try:
            build(args)
            _refresh.update(last=datetime.now().strftime('%H:%M:%S'),
                            error=None)
        except Exception as e:
            _refresh['error'] = str(e)
            print('build error:', e)


def trigger_refresh(db):
    """Kick off a full refresh (catalog + images) in the background.

    Returns False if a refresh is already in progress.
    """
    if _refresh['running']:
        return False
    _refresh['running'] = True

    def work():
        try:
            _do_build(argparse.Namespace(db=db, no_refresh=False, images=True))
        finally:
            _refresh['running'] = False

    threading.Thread(target=work, daemon=True).start()
    return True




COPY_JS = r"""
/* Copy that works off localhost. navigator.clipboard is undefined on a plain
   http origin, which is exactly how this dashboard is served, so the async API
   is tried first and a detached textarea carries the rest. Returns a promise
   resolving to whether it landed, so the button can say. */
function copyText(t){
  t=String(t==null?'':t);
  if(navigator.clipboard&&navigator.clipboard.writeText&&window.isSecureContext){
    return navigator.clipboard.writeText(t).then(function(){return true},
                                                 function(){return fallback(t)});
  }
  return Promise.resolve(fallback(t));
  function fallback(v){
    try{
      var ta=document.createElement('textarea');
      ta.value=v;
      /* off-screen but focusable: display:none or visibility:hidden makes the
         selection uncopyable */
      ta.setAttribute('readonly','');
      ta.style.position='fixed';ta.style.top='-1000px';ta.style.opacity='0';
      document.body.appendChild(ta);
      ta.select();ta.setSelectionRange(0,v.length);
      var ok=document.execCommand('copy');
      document.body.removeChild(ta);
      return !!ok;
    }catch(e){return false}
  }
}
/* Say what happened, on the button itself, and put its own label back. */
function copyOnto(btn,text,label){
  if(!btn)return;
  copyText(text).then(function(ok){
    btn.textContent=ok?'Copied':'Press \u2318C';
    btn.classList.toggle('done',ok);
    clearTimeout(btn.__t);
    btn.__t=setTimeout(function(){
      btn.textContent=label;btn.classList.remove('done');
    },1400);
  });
}
"""


REVIEW_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Not a dog — detection review</title><style>
:root{--bg:#13151a;--panel:#1b2027;--panel2:#21262d;--bd:rgba(130,140,150,.13);
--tx:#eef1f4;--mut:#98a2ad;--dim:#69727d;--acc:#e8a645;--green:#43b581;--red:#d8743a;
/* the negative VERDICT only. --red stays rust for everything else; at rust
   this one button read as orange and did not register as the "no". */
--no:#ef5350}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,
/* bottom padding clears the fixed undo toast (~80px tall incl. its offset) so
   the pager can always be scrolled above it, at any width */
"Segoe UI",Roboto,sans-serif;line-height:1.5;padding:0 24px 130px;-webkit-font-smoothing:antialiased}
.wrap{max-width:1560px;margin:0 auto}

/* ── header: identity left, the two numbers that matter right ── */
header{margin:0 -24px 16px;padding:14px 24px 0;position:sticky;top:0;z-index:20;
background:rgba(19,21,26,.93);backdrop-filter:saturate(140%) blur(12px);
border-bottom:1px solid var(--bd);transition:padding .16s ease}
/* ── the header at work ───────────────────────────────────────────────────
   Everything up here is setup, and setup is read once. Once the page has
   scrolled, the header keeps only what a reviewer ACTS on -- the count, the
   chips saying what is narrowing the queue, and the controls that change it
   -- and sheds the running tally and the two progress rows. The filter
   panel is exempt: open, it is work in progress.
   Those are ambient: worth a glance, not worth a third of the viewport on
   every screen of crops. */
/* 96px, not 1px. A one-pixel sentinel flipped the header the instant the
   page moved at all, so a small scroll near the top snapped ~60px of chrome
   in and out repeatedly. The threshold now sits below anything a reader
   nudges past by accident. */
.scrollcue{display:block;height:96px;margin-bottom:-96px;pointer-events:none}
body.compact header{padding-top:7px}
/* Collapsed, not deleted. display:none took the height in one frame and the
   grid jumped; a height transition makes the same change read as the header
   folding rather than the page lurching. */
.tally{overflow:hidden;
transition:max-height .18s ease,opacity .18s ease,padding .18s ease}
.tally{max-height:40px}
body.compact .tally{max-height:0;opacity:0;padding-top:0;
padding-bottom:0}
/* The panel is NOT shed. It used to be -- display:none under body.compact --
   which read as tidy until somebody scrolled with it open: the filters they
   were using vanished, and worse, the Filter button went dead for the whole
   scrolled life of the page, because its toggle flips [hidden] and the shed
   rule overruled it either way. An open panel is the reviewer's own doing;
   it stays until they close it, and the header folds back down when they do. */
@media(prefers-reduced-motion:reduce){.tally{transition:none}}
body.compact h1{font-size:14px}
body.compact .score>b{font-size:19px;letter-spacing:-.3px}
body.compact .score>span{font-size:11px}
body.compact .cap{padding-top:7px}
body.compact .pagebar{padding:5px 0 8px}
@media(prefers-reduced-motion:reduce){header{transition:none}}
.hrow{display:flex;flex-wrap:wrap;align-items:center;gap:16px 20px}
h1{font-size:17px;font-weight:640;letter-spacing:-.2px;display:flex;align-items:center;gap:9px}
h1 .fl{color:var(--red)}
.back{color:var(--mut);text-decoration:none;font-size:12.5px;border:1px solid var(--bd);
border-radius:8px;padding:4px 10px;transition:color .12s,border-color .12s}
.back:hover{color:var(--acc);border-color:rgba(232,166,69,.35)}
/* The shared judging strip. One markup, three pages -- this queue and both
   audits carry it in the same place with the same classes, so moving between
   the surfaces reads as one product. The rules are the audit pages' own pill
   vocabulary, byte for byte: two spellings of one strip is how the surfaces
   drift apart. */
.jtabs{display:inline-flex;gap:2px;padding:2px;margin:0 0 14px;
  border:1px solid var(--bd);border-radius:10px}
.jtab{font-size:12px;color:var(--dim);text-decoration:none;padding:5px 11px;
  border-radius:8px}
.jtab:hover{color:var(--tx)}
.jtab.on{background:rgba(232,166,69,.15);color:var(--acc);font-weight:640}
/* the audit pages ring every focusable thing with one blanket
   :focus-visible; this page rings per class, so the shared strip needs its
   own rule or it falls through to the browser's default ring here and the
   one strip wears two different rings across the three surfaces */
.jtab:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
/* The headline and the tally are different KINDS of number, so they are set
   as different kinds: one is what is left to do, the rest are what has been
   done. Ranking them by size in one row made six numbers of similar weight
   and left the reader to find the live one. */
.score{margin-left:auto;display:flex;flex-direction:column;align-items:flex-end;
gap:1px}
.score>b{font-size:26px;font-weight:660;letter-spacing:-.6px;
font-variant-numeric:tabular-nums;line-height:1.05}
.score>span{font-size:12px;color:var(--dim)}
.tally{display:flex;align-items:baseline;gap:5px;flex-wrap:wrap;
justify-content:flex-end}
.tally b{font-size:12px;font-weight:640;color:var(--mut);
font-variant-numeric:tabular-nums}
.tally b+span{margin-right:5px}
.tally span{font-size:11px;color:var(--dim)}
.tally b.pos{color:var(--green)}
.tally b.dup,.tally b.lea{color:var(--dim)}

/* ── toolbar ── */
/* ── the caption ──────────────────────────────────────────────────────────
   One line of running text, not a control strip. It states what the queue
   currently is; the count sits in it at the same size as the words, marked
   out by weight and colour rather than by being enormous. The GRID is this
   page's hero, and a display-sized number here competed with it. */
.cap{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:12px 0 0}
.capline{margin:0;font-size:12.5px;line-height:1.5;color:var(--mut);
font-variant-numeric:tabular-nums}
.capline b{color:var(--tx);font-weight:640}
/* the narrowing readout: the one thing this block exists to do, and it
   appears only when something has actually been narrowed */
.capline i{font-style:normal;color:var(--dim)}
.capsp{flex:1}
.nbtn{display:inline-flex;align-items:center;gap:5px;background:transparent;
border:1px solid var(--bd);color:var(--mut);border-radius:8px;padding:5px 11px;
font-size:12px;font-family:inherit;cursor:pointer;transition:color .12s,border-color .12s}
.nbtn:hover{color:var(--tx);border-color:var(--dim)}
.nbtn:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.nbtn.on{color:var(--acc);border-color:rgba(232,166,69,.45)}
.ncar{display:inline-block;transition:transform .16s}
.nbtn.on .ncar{transform:rotate(90deg)}
/* the count of what is applied, so the button says something when the panel
   is shut */
.nbtn em{font-style:normal;font-weight:650;color:var(--acc)}

/* ── applied filters ──────────────────────────────────────────────────── */
.chips{display:flex;gap:6px;flex-wrap:wrap;padding:9px 0 0}
.chips[hidden]{display:none}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:11px;
line-height:1.7;padding:1px 4px 1px 9px;border-radius:999px;
background:rgba(232,166,69,.11);border:1px solid rgba(232,166,69,.32);
color:#e8b877;font-variant-numeric:tabular-nums}
.chipx{background:transparent;border:0;color:inherit;opacity:.6;cursor:pointer;
font-family:inherit;font-size:13px;line-height:1;padding:2px 5px;border-radius:999px}
.chipx:hover{opacity:1;background:rgba(232,166,69,.2)}
.chipx:focus-visible{outline:2px solid var(--acc);outline-offset:1px;opacity:1}

/* ── the panel ────────────────────────────────────────────────────────────
   Inline, not a popover. This page is driven by F/D/L/N with the hands on
   the keyboard, and a floating layer that traps focus would fight the work
   it is meant to serve. */
.npanel{display:grid;gap:13px;padding:14px 0 4px;margin-top:11px;
border-top:1px solid var(--bd)}
.npanel[hidden]{display:none}
.ngrp{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap}
/* trimGroups() hides a group whose every control is hidden, and it can only
   do that if the attribute wins: a bare display:flex outranks the UA's
   [hidden]{display:none}, so the heading over nothing stayed on screen */
.ngrp[hidden]{display:none}
.nlab{flex:none;width:118px;font-size:10.5px;letter-spacing:.055em;
text-transform:uppercase;color:var(--dim)}
.nrow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;flex:1;min-width:220px}
@media(max-width:640px){.ngrp{display:block}.nlab{width:auto;display:block;
margin-bottom:6px}}
.rbtn{display:inline-flex;align-items:center;gap:6px;
background:rgba(232,166,69,.13);border:1px solid rgba(232,166,69,.34);
color:var(--acc);border-radius:8px;padding:5px 12px;font-size:12.5px;font-weight:600;
cursor:pointer;font-family:inherit;font-variant-numeric:tabular-nums;transition:background .12s}
/* Drawn, not typed. The arrows were text glyphs, and a font renders them at
   whatever weight and baseline it likes -- next to 600-weight 12.5px they
   came out as a thin squiggle riding high above the label. A stroked icon
   takes its weight from stroke-width and its position from the flex row. */
.bico{width:14px;height:14px;flex:none}
.rbtn:hover{background:rgba(232,166,69,.23)}
.rbtn[disabled]{opacity:.35;cursor:default;background:rgba(130,140,150,.08);
border-color:var(--bd);color:var(--dim)}
.rbtn:focus-visible,select:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.quiet{background:rgba(130,140,150,.09);border-color:var(--bd);color:var(--mut)}
.quiet:hover{background:rgba(130,140,150,.16);color:var(--tx)}
/* recessive until hover: it is used rarely and undoes a lot of work */
.danger{background:transparent;border-color:var(--bd);color:var(--dim)}
.danger:hover{background:rgba(216,116,58,.16);border-color:rgba(216,116,58,.5);
color:#e8894f}
.danger:focus-visible{outline-color:var(--red)}
/* Sized and coloured like the audit sheets' controls. The three judging
   surfaces are one product and the reader moves between them by a tab: a row
   of 29px radius-8 pills beside their 33px radius-9 ones is the seam
   showing. Dimmer at rest and full strength under the cursor, which is how
   those pages read too -- a filter is a thing you go and set, not a thing
   announcing itself. */
select{background:var(--panel2);border:1px solid var(--bd);color:var(--mut);
border-radius:9px;padding:7px 9px;font-size:12.5px;font-family:inherit;
cursor:pointer}
select:hover{color:var(--tx)}
.cnt{color:var(--mut);font-size:12.5px;font-variant-numeric:tabular-nums}
/* the folded legend */
#find{background:var(--panel);color:var(--tx);border:1px solid var(--bd);
border-radius:8px;padding:5px 10px;font-family:inherit;font-size:12px;
min-width:196px}
#find::placeholder{color:var(--dim)}
#find:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
#find.warn{border-color:rgba(232,166,69,.5)}
#findmsg{flex:1 1 100%;order:99;font-weight:500;font-size:11.5px;
  color:var(--acc);letter-spacing:.01em}
.keys{padding:7px 0 11px;border-top:1px solid var(--bd)}
.keys summary{display:flex;align-items:center;gap:12px;cursor:pointer;
list-style:none;color:var(--dim);font-size:11.5px}
.keys summary::-webkit-details-marker{display:none}
.keys summary:focus-visible{outline:2px solid var(--acc);outline-offset:3px;
border-radius:5px}
.klead{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.klead kbd{margin-left:7px}
.klead kbd:first-child{margin-left:0}
.kmore{margin-left:auto;color:var(--dim);opacity:.75}
.kmore::after{content:' ▾'}
.keys[open] .kmore::after{content:' ▴'}
.kbody{color:var(--dim);font-size:11.5px;padding-top:9px;display:flex;
flex-wrap:wrap;gap:6px 14px;align-items:center;max-width:1180px}
.hint{color:var(--dim);font-size:11.5px;padding-bottom:14px;display:flex;
flex-wrap:wrap;gap:6px 14px;align-items:center}
/* ── balance strip: one bar, two lines, no card chrome ── */
/* ── the progress line ────────────────────────────────────────────────────
   Your progress. It had a full-width strip, with its own bar, dot, legend
   and 27px number -- four times the volume for one number, in a block that
   is supposed to recede behind the crops. It is now one line of the caption
   type, with a hairline track sharing the row rather than owning it. */

/* A FIXED height. The sub-line's text changes length as verdicts land, and
   with a row free to wrap, the header changed height under the reader and
   shoved the grid down the page. */
.pagebar{display:flex;align-items:center;justify-content:flex-end;gap:10px;
padding:9px 0 12px}
kbd{background:var(--panel2);border:1px solid var(--bd);border-bottom-width:2px;
border-radius:5px;padding:0 5px;font:600 10.5px/17px ui-monospace,SFMono-Regular,Menlo,monospace;
color:var(--mut);display:inline-block;min-width:17px;text-align:center}

/* ── the grid: tiles are evidence, so nothing is cropped ── */
/* overflow-anchor:none -- flagging removes one tile and appends another, which
   leaves the document height identical, but Chrome's scroll anchoring still
   compensated by a full row (scrollY 1800 -> 1511, measured) and the grid
   appeared to jump down every single flag. Nothing above the viewport actually
   moves, so there is nothing to anchor to. */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(186px,1fr));gap:13px;
overflow-anchor:none}
.card{overflow-anchor:none}
.card{position:relative;background:var(--panel);border:1px solid var(--bd);
border-radius:11px;overflow:hidden;transition:opacity .16s ease,transform .16s ease,
border-color .12s}
.card:hover{border-color:rgba(130,140,150,.3)}
.card.sel{border-color:var(--acc)}
.card.go{opacity:0;transform:scale(.93)}
/* confidence meter: how sure the detector was, as a bar under the crop.
   Horizontal, because length reads as magnitude at a glance -- a vertical rail
   on the card edge reads as a border and collides with the selected state.
   A confident wrong call is a better hard negative than a hesitant one, so
   this plus the sort control is how the valuable mistakes get found. */
.rail{height:2px;background:rgba(130,140,150,.14)}
.rail i{display:block;height:100%;background:var(--acc);opacity:.75}
.thumb{width:100%;aspect-ratio:1;object-fit:contain;display:block;background:#0c0e11}
.thumb.zoom{cursor:zoom-in}
.meta{display:flex;align-items:center;justify-content:space-between;gap:6px;
padding:5px 8px;font:400 10.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
color:var(--dim);font-variant-numeric:tabular-nums}
.meta .id{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
/* HOW SURE THE DETECTOR WAS, ON THE FRAME AND ALWAYS ON. It used to be the
   last item of the caption line -- and the caption line is at the bottom of
   the card, which is exactly where the verdict row rides over it. So the
   score was legible only on a tile nobody was pointing at, and gone from
   every tile in audit mode, where the row never hides at all.
   Top-right, the one corner nothing else claims: the buttons come up from
   the bottom and the byline sits with them. Opaque rather than a wash,
   because permanent furniture over a photograph has to hold up over a bright
   pavement as well as a dark one. pointer-events:none so it is a reading, not
   a target -- the whole frame under it stays one click to zoom. */
.cfx{position:absolute;right:6px;top:6px;z-index:1;pointer-events:none;
background:#0a0c10;border:1px solid var(--bd);border-radius:6px;
padding:2px 6px;color:var(--mut);
font:600 10.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;
font-variant-numeric:tabular-nums}
/* WHO judged it, on the caption line and dimmer than the frame slug beside
   it. A byline, not a column: it appears only in the audit view, where every
   tile carries a verdict and whose verdict it is belongs to reading it back.
   The queue has nothing to attribute and shows nothing. */
.meta .by{color:var(--dim);flex:none;opacity:.85;max-width:45%;
overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
/* two verdicts, side by side and equal weight -- neither is the default, and
   a hairline keeps them from reading as one wide button */
/* A CONTACT SHEET. At rest a tile is a photograph and one caption line --
   nothing else. The verdict and leash rows used to be permanent furniture: 94px
   of every 303px tile, identical on all fifty, which is two hundred buttons on
   screen saying the same four things while the pictures they are about get the
   remainder. They ride over the foot of the frame now, and only when the tile
   is under the cursor, selected, or carrying a mark. The keyboard never needed
   them; the mouse gets them exactly where the hand already is. */
.actwrap{position:absolute;left:0;right:0;bottom:0;padding:26px 5px 5px;
background:linear-gradient(to top,rgba(10,12,15,.94) 46%,rgba(10,12,15,.72) 74%,
rgba(10,12,15,0));opacity:0;transform:translateY(5px);pointer-events:none;
transition:opacity .13s ease,transform .13s ease}
.card:hover .actwrap,.card.sel .actwrap,.card:focus-within .actwrap,
.card.changed .actwrap,.card.unjudged .actwrap,
/* A tile that already carries a mark shows it. Hiding it until hover is right
   for a queue -- an unjudged crop has nothing to report -- and wrong the
   moment there IS something to report. */
.card:has(.fbtn.on) .actwrap,
/* and audit mode is nothing BUT reading the marks: every tile there carries
   one, and hiding all fifty made the mode useless */
body.auditing .actwrap{
opacity:1;transform:none;pointer-events:auto}
@media(prefers-reduced-motion:reduce){.actwrap{transition:none}}
.acts{display:grid;grid-template-columns:1fr 1fr auto;gap:5px}
/* AUDIT MODE. Belongs in THIS stylesheet: /review is its own document with
   its own <style>, and the same rules in the dashboard's block styled nothing
   here -- the class was on the button and the button looked untouched. */
/* A recorded verdict is coloured by WHICH answer it is, the same as on the
   audit sheets and the same as hovering the button that made it. One amber
   rule for both meant hovering "not a dog" red and then watching it light
   amber, and the sheet beside it lighting the same answer red. */
.fbtn.on{font-weight:700}
.fbtn.yes.on{background:#1c352f!important;
border:1px solid rgba(67,181,129,.5)!important;color:#5ec89a!important}
.fbtn.no.on{background:#3e2226!important;
border:1px solid rgba(239,83,80,.45)!important;color:#f0736a!important}
.card.changed{box-shadow:inset 0 0 0 2px var(--acc)}
/* no verdict left on it: neither button is lit, and the tile says so rather
   than looking like a crop that was never reached */
.card.unjudged{opacity:.62}
.card.unjudged .meta::after{content:'no verdict';margin-left:auto;
font-size:10px;color:var(--dim)}
__WORKCSS__
/* The audit list is fetched with label=, leash= and period= and nothing
   else, so a group that narrows only the queue would be a control that does
   nothing here. #find is one of them: loadAudit never sends the term, so
   the search box sat visible and accepted input that changed nothing --
   while quietly saving the term to prefs, to reorder the queue later as a
   surprise. Hidden the way the country control is. */
body.auditing #ngrpWhere,
body.auditing #country,body.auditing #unkeep,
body.auditing #find,body.auditing #findmsg{display:none}
#verdict,#periodwrap{display:none}
body.auditing #verdict{display:inline-block}
body.auditing #periodwrap{display:inline-flex;align-items:center;gap:6px}
/* The word, in the audit pages' own voice. Two bare date fields standing
   beside a verdict select is a range over nothing in particular; the chip
   below says "judged" and so does the control that sets it. */
.plab{color:var(--dim);font-size:11.5px}
__DATECSS__

/* the header tally for the leash store, which is filled on its own tab */
.sec.lea{color:var(--mut)}
/* THE DOG-BIN SHEET'S BUTTON, to the pixel. Same border, radius, type and
   padding, and the same opaque ground: these sit over a photograph too, and a
   translucent one is read against whatever the crop shows. */
.fbtn{border:1px solid rgba(130,140,150,.22);border-radius:7px;
background:#12151b;color:var(--mut);padding:6px 4px;
font-size:11px;cursor:pointer;font-family:inherit;font-weight:600;
transition:background .12s,color .12s,border-color .12s;white-space:nowrap;
overflow:hidden;text-overflow:ellipsis}
/* only hover arms a button. Tinting one for the merely-selected tile read as
   "this one is already flagged". Flat colours rather than washes, for the
   reason the base rule gives. */
.fbtn:hover{color:var(--tx);border-color:rgba(130,140,150,.4)}
.fbtn.no:hover{background:#3e2226;color:#f0736a}
.fbtn.yes:hover{background:#1c352f;color:#5ec89a}
.fbtn.no:focus-visible{outline:2px solid var(--no);outline-offset:-2px}
.fbtn.yes:focus-visible{outline:2px solid var(--green);outline-offset:-2px}
/* THE CLASS SPLIT, in the audit sheets' colours. One scale per scope rather
   than four figures: on a two-class question the number that matters is where
   the split falls.

   Amber and green here, matching the same readout on the two audit pages, so
   the three surfaces show one chart rather than three. Note that the BUTTONS
   on this page are green and red, by the answer -- so on this page amber
   means "it's a dog" in the bar and green means it on the button. Deliberate,
   asked for, and the alternative was three pages disagreeing instead. */
.split{display:grid;gap:7px;margin-bottom:14px;background:var(--panel);
  border:1px solid var(--bd);border-radius:12px;padding:11px 16px 12px}
.split[hidden]{display:none}
.spax{display:flex;align-items:baseline;gap:12px;font-size:10.5px;
  text-transform:uppercase;letter-spacing:.07em;color:var(--dim)}
.spxa{color:rgba(232,166,69,.85)}
.spxb{margin-left:auto;color:rgba(67,181,129,.85)}
/* centred by taking the same auto margin the right-hand label takes, so the
   two split the gap between them */
.spxn{margin-left:auto;color:var(--dim);text-transform:none;letter-spacing:0;
  font-size:11px}
.sprow{display:flex;align-items:center;gap:11px;font-size:12px}
.sprl{flex:none;width:58px;color:var(--dim)}
.spn{font-family:var(--num);font-variant-numeric:tabular-nums;font-size:13px;
  font-weight:650;flex:none;min-width:52px}
.spna{color:var(--acc);text-align:right}
.spnb{color:var(--green)}
/* one track, three segments, no gaps between them: the segments ARE the
   split, and a gap would read as a fourth thing */
.spbar{flex:1;min-width:70px;display:flex;height:9px;border-radius:5px;
  overflow:hidden;background:rgba(130,140,150,.12)}
.spbar i{display:block;height:100%;transition:width .35s ease}
.spbar .sa{background:rgba(232,166,69,.72)}
.spbar .su{background:rgba(130,140,150,.34)}
.spbar .sb{background:rgba(67,181,129,.66)}
/* a row with nothing in it is not a row with a bar of nothing: it says so,
   because an empty rail beside somebody else's full one reads as a fault */
.sprow.nil .spn{color:var(--dim)}
.sprow.nil .spbar{background:rgba(130,140,150,.07)}
@media(prefers-reduced-motion:reduce){.spbar i{transition:none}}
@media(max-width:640px){.sprl{width:46px}.spn{min-width:44px}}
.fbtn.edit{padding:6px 10px;display:flex;align-items:center;
justify-content:center;color:var(--dim)}
.fbtn.edit:hover{color:var(--acc);border-color:rgba(232,166,69,.4)}
.fbtn.edit:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
@media(max-width:420px){.fbtn{font-size:11px;padding:8px 2px}}

/* ── states ── */
.state{padding:56px 0;text-align:center;color:var(--dim);font-size:13.5px}
.state b{display:block;color:var(--tx);font-size:15px;font-weight:620;margin-bottom:5px}
.state .rbtn{margin-top:14px}
.sk{background:var(--panel);border:1px solid var(--bd);border-radius:11px;
aspect-ratio:.78;animation:bre 1.5s ease-in-out infinite}
@keyframes bre{0%,100%{opacity:.5}50%{opacity:.85}}
.foot{display:flex;justify-content:center;align-items:center;gap:10px;padding:22px 0 0}
/* one page, or none, hides the pager with the attribute -- and display:flex
   beat it, so a queue with nothing left in it still offered Next */
.foot[hidden]{display:none}

/* ── undo: shows WHAT you discarded, and how long you have ──
   Anchored bottom-RIGHT, not bottom-centre: the pager is centred, and a
   centred toast lands straight on top of Prev/Next when you are scrolled to
   the end of a page -- exactly when you are about to use them. */
.toast{position:fixed;right:24px;bottom:24px;
background:#20252c;border:1px solid rgba(130,140,150,.24);border-radius:12px;
padding:9px 12px;font-size:12.5px;display:flex;gap:11px;align-items:center;z-index:90;
box-shadow:0 10px 34px rgba(0,0,0,.55);overflow:hidden}
.toast img{width:34px;height:34px;object-fit:cover;border-radius:7px;background:#000;flex:none}
.toast .tt{color:var(--mut);white-space:nowrap}
.toast .tt b{display:block;color:var(--tx);font-weight:620}
.tbar{position:absolute;left:0;bottom:0;height:2px;background:var(--red);width:100%}
.tbar.run{width:0;transition:width 5s linear}

/* ── lightbox ── */
.lb{position:fixed;inset:0;background:rgba(0,0,0,.88);display:flex;
align-items:center;justify-content:center;flex-direction:column;gap:13px;z-index:100;padding:24px}
.lbw{position:relative;overflow:auto;max-width:93vw;max-height:72vh;
border-radius:10px;border:1px solid var(--bd);background:#000;line-height:0;
overscroll-behavior:contain}
.lbw img{display:block;max-width:none;max-height:none;border:0;border-radius:0;
image-rendering:auto}
/* the box lives in the same scaled space as the image */
.lbw .bx{cursor:move}
.bx{position:absolute;border:1px solid var(--acc);cursor:move;
box-shadow:0 0 0 1px rgba(0,0,0,.8),inset 0 0 0 1px rgba(0,0,0,.55)}
.bx[hidden]{display:none}
/* Handles are HOLLOW and sit OUTSIDE the border, so on a 30px object they
   frame the thing instead of covering it. Their hit area is padded well
   beyond the visible dot -- easy to grab, nothing hidden. */
.hd{position:absolute;width:9px;height:9px;background:rgba(19,21,26,.55);
border:2px solid var(--acc);border-radius:2px;box-shadow:0 0 0 1px rgba(0,0,0,.8)}
.hd::after{content:'';position:absolute;inset:-7px}
.h-nw{left:-6px;top:-6px;cursor:nwse-resize}
.h-n {left:50%;top:-6px;margin-left:-6px;cursor:ns-resize}
.h-ne{right:-6px;top:-6px;cursor:nesw-resize}
.h-e {right:-6px;top:50%;margin-top:-6px;cursor:ew-resize}
.h-se{right:-6px;bottom:-6px;cursor:nwse-resize}
.h-s {left:50%;bottom:-6px;margin-left:-6px;cursor:ns-resize}
.h-sw{left:-6px;bottom:-6px;cursor:nesw-resize}
.h-w {left:-6px;top:50%;margin-top:-6px;cursor:ew-resize}
/* a tight box has no room for edge handles between the corners */
.bx.tiny .h-n,.bx.tiny .h-s,.bx.tiny .h-e,.bx.tiny .h-w{display:none}
/* crosshair through the centre: on a small object the box edges alone give
   the eye nothing to align against */
.bx::before,.bx::after{content:'';position:absolute;background:rgba(232,166,69,.35);
pointer-events:none}
.bx::before{left:50%;top:-9px;bottom:-9px;width:1px}
.bx::after{top:50%;left:-9px;right:-9px;height:1px}
/* autosave status: a word, not a button -- there is nothing to press */
.bsave{font-size:11.5px;color:var(--dim);min-width:74px}
.bsave.on{color:var(--green)}
.bsave.err{color:var(--red)}
.zoomb{display:flex;align-items:center;gap:6px}
.zoomb .rbtn{padding:3px 9px;font-size:11.5px}
.zlv{font-size:11.5px;color:var(--dim);font-variant-numeric:tabular-nums;
min-width:44px;text-align:center}
.bxy{font-variant-numeric:tabular-nums;color:var(--dim)}
.lbf{display:flex;gap:13px;align-items:center;flex-wrap:wrap;justify-content:center}
.lbcopy{font-variant-numeric:tabular-nums}
.lbcopy.done{color:var(--green);border-color:rgba(67,181,129,.5);
background:rgba(67,181,129,.14)}
.lbx{position:absolute;top:16px;right:18px}
.lbyes{background:rgba(67,181,129,.14);border-color:rgba(67,181,129,.4);color:var(--green)}
.lbyes:hover{background:rgba(67,181,129,.24)}
/* the same pairing as the tile behind it: green for yes, red for no */
.lbno{background:rgba(239,83,80,.12);border-color:rgba(239,83,80,.35);color:#f0736a}
.lbno:hover{background:rgba(239,83,80,.22)}
@media(max-width:560px){.score{margin-left:0;width:100%}.grid{grid-template-columns:repeat(auto-fill,minmax(140px,1fr))}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style></head><body><div class="wrap">

<!-- Scrolled past this, you are working rather than setting up, and the
     header sheds everything you are not acting on. A sentinel, not a scroll
     handler: the browser reports the crossing once instead of the page
     measuring itself on every frame. -->
<i class="scrollcue" id="scrollcue" aria-hidden="true"></i>

<header>
  <div class="hrow">
    <h1><span class="fl">&#9873;</span> Not a dog <span class="cnt">&middot; detection review</span></h1>
    <a class="back" href="/">&larr; dashboard</a>
    <!-- Two counts, no ratio between them: "left" is the live retained pool
         (crops age out after 24 h / 3000), "flagged" is cumulative all-time.
         A bar dividing one by the other would be a made-up percentage. -->
    <!-- One of these six numbers is the job and five are trivia, and they
         were set in the same weight, so the one that decides whether to keep
         going had to be picked out of a row. The tally moves to a second,
         quieter line under it. -->
    <div class="score">
      <b id="left">&mdash;</b><span id="leftlab">left to review</span>
      <div class="tally">
        <b class="sec" id="done">&mdash;</b><span>flagged</span>
        <b class="sec pos" id="pos">&mdash;</b><span>marked dog</span>
        <b class="sec" id="seen">&mdash;</b><span>kept</span>
        <b class="sec dup" id="dups">&mdash;</b><span>repeats hidden</span>      </div>
    </div>
  </div>
  <!-- ── what you are looking at ──────────────────────────────────────────
       Not a toolbar. Nine controls sat here in one row, styled identically,
       holding four different KINDS of thing: a view switch, four filters, two
       display options and two actions. Equal weight for unequal things is
       what made it unreadable, not the count.

       So: a caption states what the queue currently is, the filters you have
       actually applied appear as chips under it, and everything set once and
       forgotten moves behind one disclosure. Resting state is two quiet lines
       instead of a wall of pills. -->
  <!-- ── what you are looking at ──────────────────────────────────────────
       Not a toolbar. Nine controls sat in one row, styled identically,
       holding four different KINDS of thing: a view switch, four filters, two
       display options and two actions. Equal weight for unequal things is
       what made it unreadable — not the count.

       So the block became a caption. One line says what the queue currently
       is; the filters you have actually applied appear as chips beneath it;
       everything set once and forgotten sits behind one disclosure. Resting
       state is two quiet lines rather than a wall of pills. -->
</header>

<nav class="jtabs" aria-label="judging surfaces"><a href="/audit/review" class="jtab on" aria-current="page">Detections audit</a><a href="/audit/gate" class="jtab">Dog-bin audit</a><a href="/audit/leash" class="jtab">Leash audit</a></nav>
<!-- ^ the shared tab strip, one contract across every judging page:
     identical markup on this queue and both audits, with 'jtab on' (and the
     current-page mark) on the page being read, and nothing between it and
     the header. audit.py renders the same line on the audit pages, and
     adv_fn_audit's tab_checks pins it byte for byte -- so any change here
     must land there too, or the surfaces stop matching. -->

<!-- WHAT YOU HAVE BEEN ASKED FOR, under the tabs and above the work. It
     draws nothing at all unless somebody has an open target that applies to
     this surface, so a dashboard nobody delegates on looks exactly as it
     did. It is not a gate: judging past the number is not an error and
     nothing here is withheld from somebody who has not reached it. -->
__WORKSTRIP__

<!-- THE CONTROLS, under the tabs rather than inside the header.
     They used to live in a sticky <header> nine and a half thousand
     characters long: the caption, the filters, the chips, the panel
     and the pager all stacked above the tab strip, so this page put
     four rows of setup between its title and its navigation while
     the two audit sheets put none. Same reading order as those now
     -- what this page is, where else to go, then what to change. -->
  <div class="cap">
    <p class="capline" id="cap">&mdash;</p>
    <span class="capsp"></span>
    <!-- Free text over the queue. Not a filter: it ORDERS, so the near misses
         stay reachable -- they are the crops most worth a human's eye. It
         stays out here because typing is a different verb from picking, and
         it is reached constantly. -->
    <input id="find" type="search" list="findterms" hidden autocomplete="off"
           placeholder="find crops of&hellip;"
           title="type what you are looking for and the queue is reordered to bring it to the front">
    <datalist id="findterms"></datalist>
    <!-- A view switch, not a filter: it changes what the page IS. Set apart
         from the narrowing controls for that reason. -->
    <select id="mode" title="review new crops, or check the ones you already judged">
      <option value="queue">Unreviewed queue</option>
      <option value="audit">Check my annotations</option>
    </select>
    <!-- The audit view's own filter, and its ONLY one. It was folded into the
         panel beside the leash filter, which is not a question it answers, so the
         one control that view has took a click to reach and sat under a
         heading about something else. CSS shows it only while auditing. -->
    <select id="verdict" title="which verdict to check">
      <option value="all">Both verdicts</option>
      <option value="false_positive">Only &ldquo;not a dog&rdquo;</option>
      <option value="true_positive">Only &ldquo;is a dog&rdquo;</option>
    </select>
    <!-- WHEN it was judged, the audit view's other filter. The ledger rows
         carry flagged_at, so this is a filter over the record -- applied in
         the server's annotated_payload(), because a hide on the client would
         leave the page counts describing rows nobody can see. The words are
         the audit pages' own, so the judging surfaces speak one language. -->
    <!-- A span, not a label: a label points at ONE control, and pointing it
         at the first of a pair would leave the second unnamed for a screen
         reader and hand its clicks to the wrong field. The hidden input
         beside them is the FILTER -- one element with one value and one
         onchange, which is what the chip row, the panel and the clear-all
         are all written against; the two calendars are how it gets set. -->
    <span id="periodwrap"
          title="filters by when you judged &#8212; the dates are the server&#8217;s local days, not your browser&#8217;s. Leave either side empty for open.">
      <span class="plab">judged</span>
      <input type="date" class="pdate" id="pfrom"
             aria-label="judged on or after this date">
      <span class="pdash" aria-hidden="true">&ndash;</span>
      <input type="date" class="pdate" id="pto"
             aria-label="judged on or before this date">
      <button type="button" class="pclr" id="pclr" hidden
              title="any time" aria-label="clear the date filter">&times;</button>
    </span>
    <input type="hidden" id="period">
    <button type="button" class="nbtn" id="narrow" aria-expanded="false"
            aria-controls="npanel"
            title="filters and sorting">Filter<span class="ncar" aria-hidden="true">&#8250;</span></button>
  </div>

  <!-- Says out loud when the search cannot work. A search that quietly
       ordered nothing was read as the model returning nonsense, which is the
       right conclusion from the evidence the page was giving. -->
  <b id="findmsg" hidden></b>

  <!-- Only what has actually been applied. No filters, no row: an empty
       filter bar spends a line telling you nothing is set. -->
  <div class="chips" id="chips" hidden></div>

  <!-- The controls, grouped by the QUESTION each answers rather than by what
       kind of widget it is. That grouping is the fix: two filters and "50 per
       page" sat adjacent and identical, and one narrows the work while the
       other is a preference nobody sets twice. -->
  <div class="npanel" id="npanel" hidden>
    <div class="ngrp" id="ngrpWhere">
      <span class="nlab">Where</span>
      <div class="nrow">
        <!-- Populated from /api/review, which lists only countries the sweep
             has actually produced crops for, with counts. -->
        <select id="country" title="only review crops from one country">
          <option value="">All countries</option>
        </select>
      </div>
    </div>
    <div class="ngrp">
      <span class="nlab">Show</span>
      <div class="nrow">
        <select id="sort" title="which crops to surface first">
          <option value="low" selected>Least confident first</option>
          <option value="conf">Most confident first</option>
          <option value="new">Newest first</option>
        </select>
        <select id="size"><option value="50">50 per page</option>
          <option value="100">100 per page</option></select>
        <button class="rbtn quiet" id="reload" title="pull in detections found since this page loaded"><svg class="bico" viewBox="-1 -1 26 26" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>Refresh pool</button>
        <!-- destructive, and deliberately NOT beside Prev/Next: a mis-click
             there would throw away every keep decision made so far -->
        <button class="rbtn danger" id="unkeep" title="put every crop you already judged a dog back into the queue"><svg class="bico" viewBox="-1 -1 26 26" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>Restore kept</button>
      </div>
    </div>
  </div>

  <!-- The page's own progress, one quiet line. A full-width strip with its
       own bar, dot and legend said the same number at four times the
       volume. -->

  <div class="pagebar">
    <span class="cnt" id="pg">&mdash;</span>
    <button class="rbtn quiet" id="next" title="bank this screen and bring up the next unjudged crops">Next &rsaquo;</button>
  </div>

<!-- The legend is a lesson, and a lesson stops being one after the first
     day. It kept two full lines of the viewport permanently to teach four
     keys. Folded away, remembered open or shut, and the four keys that carry
     the work stay on the summary line where the hand can find them. -->
<details class="keys" id="keys">
  <summary>
    <span class="klead"><kbd>D</kbd> it&rsquo;s a dog<kbd>F</kbd> not a dog</span>
    <span class="kmore">more</span>
  </summary>
  <div class="kbody">
    <span><kbd>&larr;</kbd><kbd>&rarr;</kbd><kbd>&uarr;</kbd><kbd>&darr;</kbd> move</span>
    <span><kbd>&#9166;</kbd> full frame &amp; edit box</span>
    <span><kbd>&#8679;</kbd>+arrows nudge box &middot; saves itself</span>
    <span><kbd>U</kbd> undo</span>
    <span>Flag what is <b>not</b> a dog, and mark the low-confidence ones that <b>are</b>. Moving to another page passes on the rest, so nothing you have judged comes back.</span>
    <span>The bar under each crop is detector confidence.</span>
    <span>One crop per camera pass, and one per photo &mdash; repeat frames and
    duplicate shots of the same animal are hidden.</span>
  </div>
</details>

<!-- WHOSE ANSWERS, AND ALL OF THEM. The same readout the two audit sheets
     carry, over this queue's own ledger: what this reader has decided in each
     class, and what the queue holds in each class. Above the grid because it
     is about the pile, not about any crop in it. -->
<div class="split" id="split" hidden></div>

<div class="grid" id="grid"></div>
<div id="state"></div>
<div class="foot" id="foot" hidden>
  <span class="cnt" id="pg2"></span>
  <button class="rbtn quiet" id="next2" title="bank this screen and bring up the next unjudged crops">Next &rsaquo;</button>
</div>
</div>
<script>
__COPY_JS__

/* sel = -1 means NOTHING is selected. The page opens that way on purpose:
   a pre-selected first tile looks like a choice the user did not make. The
   first arrow press picks tile 0 and keyboard flow takes over from there. */
var page=0,size=50,sort='low',country='',countryName='',items=[],reserve=[],pages=1,sel=-1,
    smallN=0,minPx=0,harvestN=0,mode='queue',verdict='all',period='',find='',loading=false,
    todoN=0,flaggedN=0,posN=0,seenN=0,dupN=0,session=0,lastUndo=null,toastT=null,lb=null,busy={};
/* Only the tally now: the leash question is asked on its own tab, and this
   page keeps the number because it is a fact about the project rather than a
   control -- the header says how many calls exist, and nothing here makes
   one. */
/* the crop mark, drawn the same way the dog-bin sheet draws it */
var CROP_SVG='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '+
  'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '+
  'stroke-linejoin="round" aria-hidden="true">'+
  '<path d="M6.5 2v15.5H22"/><path d="M2 6.5h15.5V22"/></svg>';
function note(msg){
  /* the page has no general notice -- showUndo is about a verdict and offers
     to undo it, which is the wrong thing to say when nothing was recorded */
  var t=$('tbox');
  if(!t){t=document.createElement('div');t.className='toast';t.id='tbox';
    document.body.appendChild(t)}
  t.innerHTML='';
  var sp=document.createElement('span');sp.className='tt';sp.textContent=msg;
  t.appendChild(sp);
  clearTimeout(toastT);
  toastT=setTimeout(function(){lastUndo=null;hideToast()},4000);
}
function took(r){
  /* Did the server actually take it? The body, or null with the reader told.

     THE GUARD USED TO BE `j.ok===false`, AND THAT IS NOT THE SAME QUESTION.
     A body with no `ok` key at all answers false to it, so the success
     branch ran: the counters moved, the toast said "Flagged as not a dog"
     and the ledger never gained a line. Before the login gate no such body
     could reach here -- every answer /api/detect/flag has ever produced
     carries `ok` -- but the gate refuses with {"error":"sign in"}, on every
     request, from the moment a session ends. Fifty crops can go that way
     with the strip counting up. The leash path above has always asked
     `!j.ok`, which is the question; this is the rest of the page asking it.

     And it says so, because a 401 is the one refusal a reviewer can act on:
     nothing else in this client reads r.status, so an ended session looked
     exactly like a saved crop. */
  var st=r.status;
  return r.json().then(function(j){return j},function(){return null})
   .then(function(j){
      if(j&&j.ok)return j;
      note(st===401
        ?'Not recorded \u2014 that session has ended. Reload the page to '+
         'sign in again.'
        :('Not recorded'+((j&&j.error)?(': '+j.error):'.')));
      return null;
   });
}
function paintFind(j){
  var el=$('find'), dl=$('findterms'), msg=$('findmsg');
  if(!el)return;
  /* the control only exists once there is something to search */
  var ready=(j.find_terms||[]).length>0;
  el.hidden=!ready&&!j.find;
  if(dl&&ready)dl.innerHTML=(j.find_terms||[]).map(function(t){
    return '<option value="'+esc(t)+'">'}).join('');
  var st=j.find_state, cov=j.find_cover||[0,0];
  /* Every state that is not 'ordered the queue' gets a sentence, because the
     one thing they have in common on screen is that the queue does not move.
     Without this they are all the same event to a reader. */
  /* textContent, so the raw term goes in -- esc() here would show a search
     for "cats & dogs" as "cats &amp; dogs" */
  var say=st==='learning'
    ? 'working out what “'+j.find+'” looks like — try again in a moment'
    : st==='unknown'
    ? 'nothing has encoded “'+j.find+'” yet'
    : st==='failed'
    ? 'could not encode “'+j.find+'” — see data/crop_search.log'
    : st==='cold'
    /* Both numbers. 'cold' means nothing in THIS view is searchable, which is
       not the same as nothing being embedded at all -- a country or leash
       filter can select a slice the embedder has not reached. Naming only the
       pool size sent a reviewer chasing an embedder that was already running
       and had covered most of the pool. The embedder is named as the tool it
       is: the control that used to start it from this page is gone. */
    ? (cov[0] ? n(cov[0])+' of '+n(cov[1])+' crops are embedded, but none in '+
                'this view — clear a filter, or wait for the embedder to '+
                'catch up'
              : 'none of the '+n(cov[1])+' crops in the queue have been '+
                'embedded yet — tools/detect/triage_crops.py embeds them as '+
                'it runs')
    : st==='novectors'
    ? 'no crops have been embedded yet — run tools/detect/triage_crops.py '+
      'to embed them'
    : st==='mismatch'
    ? 'the crops were embedded with a different model — re-encoding the search '+
      'words to match, try again in a moment'
    : '';
  el.classList.toggle('warn',!!say);
  if(msg){msg.hidden=!say;msg.textContent=say;}
  el.title=st==='on'
    ? n(j.find_hits)+' of '+n(cov[1])+' crops ranked by how much they look '+
      'like '+j.find
    : say||('type what you are looking for and the queue is reordered to '+
            'bring it to the front');
}
/* ── the caption, and the filters you have applied ────────────────────────
   FILTERS is the single description of what can narrow the queue: the control
   that sets it, how to read its current value, and what resets it. Every part
   of the block below is derived from this one list, so a filter cannot appear
   in the chips and be missing from the panel, or be removable and not
   resettable. Adding one means adding one entry. */
function optText(el,strip){
  var o=el.options&&el.options[el.selectedIndex];
  if(!o)return '';
  return strip?o.text.replace(/\s*\(.*\)$/,''):o.text;
}
/* A filter whose control is not a <select> has to say its own name. The chip
   is the only place the window is written out in words, and a chip that
   cannot name itself is dropped from the row -- which is a filter narrowing
   the list with nothing on screen admitting it. */
var PDATE=/^\d{4}-\d{2}-\d{2}$/;
function periodText(v){
  var p=String(v||'').split('..'),a=p[0]||'',b=p[1]||'';
  /* A value that is not a window names nothing. The server reads it the same
     way -- period_norm() hands back '' -- so the chip and the list agree
     about there being no filter, rather than a chip announcing a narrowing
     the server never made. */
  if((a&&!PDATE.test(a))||(b&&!PDATE.test(b))||p.length!==2)return '';
  if(!a&&!b)return '';
  if(a&&b)return a===b?('judged '+a):('judged '+a+' \u2013 '+b);
  return a?('judged since '+a):('judged up to '+b);
}
/* `where` is which VIEW each filter actually narrows, and it is not
   decoration: the two views send different requests. The audit list is
   fetched with label=, leash= and period= and nothing else, so a country
   left set from the queue narrows nothing there -- and the chip row was
   advertising it while hiding the verdict filter, the one that does apply.
   A chip that names a filter the request never carried is worse than no chip:
   it explains an empty list with a cause that is not the cause. */
var FILTERS=[
  {id:'country', off:'',    where:'queue', strip:1},
  /* shown and hidden by CSS on body.auditing rather than by the hidden
     attribute, so their availability is the view, not el.hidden */
  {id:'verdict', off:'all', where:'audit', css:1},
  {id:'period',  off:'',    where:'audit', css:1, label:periodText}
];
function activeFilters(){
  var out=[];
  for(var i=0;i<FILTERS.length;i++){
    var f=FILTERS[i],el=$(f.id);
    if(!el)continue;
    if(f.where!=='both'&&f.where!==mode)continue;
    if(!f.css&&el.hidden)continue;
    if(el.value===f.off)continue;
    var t=f.label?f.label(el.value):optText(el,f.strip);
    if(t)out.push({id:f.id,off:f.off,text:t});
  }
  return out;
}
/* The sentence. It says what the queue IS, and -- only when something has
   actually been narrowed -- what it was narrowed from. That readout is the
   one thing this block exists to do, so it is the only thing in it set in the
   page's own voice rather than as a control. */
function paintCap(j){
  var el=$('cap');if(!el)return;
  /* the two payloads name their count differently; the caption is one
     sentence and must not read an undefined field in either mode */
  var act=activeFilters();
  var showing=(mode==='audit')?(j.total||0):(j.total_unflagged||0);
  var word=mode==='audit'?'annotation':'crop';
  var head=mode==='audit'
    ? 'Checking <b>'+n(showing)+'</b> '+word+(showing===1?'':'s')
    : 'Reviewing <b>'+n(showing)+'</b> unjudged '+word+(showing===1?'':'s');
  var from=(act.length&&j.pool_unfiltered&&j.pool_unfiltered>showing)
    ? ' <i>&middot; narrowed from '+n(j.pool_unfiltered)+'</i>' : '';
  el.innerHTML=head+from;
  var btn=$('narrow');
  if(btn)btn.innerHTML='Filter'+(act.length?' <em>'+act.length+'</em>':'')+
    '<span class="ncar" aria-hidden="true">›</span>';
}
/* Only what is applied, each one removable where it is read. A filter you
   cannot see is a filter you will not think to clear, which is how an empty
   queue becomes a bug report. */
function paintChips(){
  var box=$('chips');if(!box)return;
  var act=activeFilters();
  box.hidden=!act.length;
  if(!act.length){box.innerHTML='';return;}
  box.innerHTML=act.map(function(a){
    return '<span class="chip">'+esc(a.text)+
      '<button type="button" class="chipx" data-f="'+att(a.id)+
      '" title="'+att('clear '+a.text)+'" aria-label="'+
      att('clear '+a.text)+'">×</button></span>'}).join('');
}
var SOFT=!window.matchMedia||
         !window.matchMedia('(prefers-reduced-motion:reduce)').matches;
function $(i){return document.getElementById(i)}
function esc(t){var d=document.createElement('div');d.textContent=t;return d.innerHTML}
/* esc() leaves quotes alone; anything landing in a title="" needs att() */
function att(s){return esc(s).replace(/"/g,'&quot;')}
function n(v){return (v||0).toLocaleString()}

/* ── load ───────────────────────────────────────────────────────────────── */
function skeleton(){
  var g=$('grid');g.innerHTML='';
  for(var i=0;i<Math.min(size,18);i++){
    var d=document.createElement('div');d.className='sk';g.appendChild(d);
  }
  $('state').innerHTML='';
  /* The grid is honest while loading -- it shows skeletons -- but the count
     line went on describing the PREVIOUS mode, so switching to Check my
     annotations and back read "1,642 annotated" over a queue that was still
     arriving. And `items` still held the old list, so a keyboard F or D
     landed on a crop from the view being left. Both are neutralised until the
     response the page is actually waiting for lands. */
  loading=true;
  items=[];reserve=[];
  $('pg').textContent=$('pg2').textContent='loading\u2026';
  $('next').disabled=$('next2').disabled=true;
}
function toTop(){
  try{
    window.scrollTo({top:0,left:0,behavior:SOFT?'smooth':'auto'});
  }catch(_){
    window.scrollTo(0,0);          /* older engines: no options object */
  }
}
/* AUDIT MODE. A misannotation does not wait in a queue -- it goes into a
   dataset as ground truth and teaches the wrong thing, and until now nothing
   could look at one again: flagging removed a crop from the queue for good.
   This reads the ledgers instead of the pool, shows each crop's current
   verdict, and lets it be changed in place. */
/* EVERY loader stamps its request and drops a response the page has moved
   past. Both write the same globals -- items, pages, the count line, the
   pager -- so a slower fetch landing after a faster one repainted the grid
   with the other mode's data: switching to Check my annotations and back
   left the queue showing fifty lit verdict buttons and an "annotated" count,
   with mode already back to queue. Same race on sort, size, verdict and
   country, which fire the same way. */
var reqSeq=0;
function loadAudit(){
  var my=++reqSeq;
  skeleton();
  return fetch('/api/review/annotated?page='+page+'&size='+size+
               '&sort='+auditSort()+'&label='+encodeURIComponent(verdict)+
               '&period='+encodeURIComponent(period))
  .then(function(r){if(!r.ok)throw 0;return r.json()})
  .then(function(j){
    if(my!==reqSeq)return;          /* superseded before it landed */
    if(j.error)throw 0;
    loading=false;
    items=j.items||[];reserve=[];page=j.page||0;pages=j.pages||1;
        var only=verdict==='false_positive'?' marked not a dog':
             verdict==='true_positive'?' marked a dog':' annotated';
    /* "nothing annotated yet" is only true with nothing narrowing the list:
       under a verdict or a period filter the honest sentence is about the
       slice, or an empty week reads as an empty ledger */
    var lab=items.length?
      (n(items.length)+' shown \u00b7 '+n(j.total)+only+
       (verdict==='all'?' \u00b7 '+n(j.n_false_positive)+' not a dog, '+
        n(j.n_true_positive)+' a dog':'')):
      (verdict!=='all'?'none with that verdict':
       period?'none judged in this period':'nothing annotated yet');
    $('pg').textContent=lab;$('pg2').textContent=lab;
    $('next').disabled=$('next2').disabled=page>=pages-1;
    $('foot').hidden=pages<=1;
    paintChips();paintCap(j);paintSplit(j.split);
    if(sel>=items.length)sel=items.length-1;
    render();toTop();
  }).catch(function(){
    if(my!==reqSeq)return;          /* an old failure must not paint over a
                                       render that has already succeeded */
    $('state').innerHTML='<div class="state"><b>Could not load annotations</b>'+
      'The ledgers under data/hard_negatives and data/hard_positives could '+
      'not be read.</div>';
    $('grid').innerHTML='';
  });
}
/* the queue's sort names are about confidence; only two of them mean
   anything for a list that is already judged */
function auditSort(){return (sort==='conf'||sort==='low')?sort:'recent'}
function load(){
  if(mode==='audit')return loadAudit();
  var my=++reqSeq;
  skeleton();
  /* returns the promise: callers (and the test harness) can await a settled
     grid instead of guessing at microtask depth */
  return fetch('/api/review?page='+page+'&size='+size+'&sort='+sort+
    '&find='+encodeURIComponent(find)+
               '&country='+encodeURIComponent(country))
  .then(function(r){if(!r.ok)throw 0;return r.json()})
  .then(function(j){
    if(my!==reqSeq)return;          /* superseded before it landed */
    if(j.error)throw 0;
    loading=false;
    items=j.items||[];reserve=j.reserve||[];page=j.page||0;pages=j.pages||1;
    todoN=j.total_unflagged||0;flaggedN=j.flagged_total||0;
    smallN=j.too_small||0;minPx=j.min_px||0;
    harvestN=j.harvested_available||0;
    if(j.seen_total!=null)seenN=j.seen_total;
    if(j.positive_total!=null)posN=j.positive_total;
    if(j.collapsed!=null)dupN=j.collapsed;
        paintCountries(j.countries,j.country,j.country_coverage);
    paintChips();
    paintCap(j);
    paintSplit(j.split);
    trimGroups();
    paintFind(j);
    score();
    /* "Page 3 of 47" described an offset that no longer moves. What the
       reader actually needs is how much is left after this screen. */
    var more=Math.max(0,todoN-items.length);
    var lab=items.length?(n(items.length)+' shown \u00b7 '+n(more)+' left'):
      'nothing left to review';
    /* Held-back crops are stated, not silently dropped -- and the threshold
       is named so the number can be argued with. */
    if(smallN)lab+=' \u00b7 '+n(smallN)+' too small to judge (under '+minPx+'px)';
    /* the queue is two sources now, and which one a crop came from changes
       what it is: the pool is whatever the sweep passed in the last while,
       the harvested set was chosen from all 1.2M positives on purpose */
    if(harvestN)lab+=' \u00b7 '+n(harvestN)+' harvested from the full sweep';
    $('pg').textContent=lab;$('pg2').textContent=lab;
    $('next').disabled=$('next2').disabled=!more;
    $('foot').hidden=!items.length;
    if(sel>=items.length)sel=items.length-1;   /* -1 when the page is empty */
    render();
    /* New page, new content: start at the top. Every caller of load() is a
       "show me different crops" event (page step, sort, size, refresh), and
       landing mid-grid means the first rows are judged without being seen.
       mark() cannot fight this -- a fresh page has no selection. */
    toTop();
  })
  .catch(function(){
    if(my!==reqSeq)return;          /* an old failure must not paint over a
                                       render that has already succeeded */
    $('grid').innerHTML='';$('foot').hidden=true;
    $('state').innerHTML='<div class="state"><b>Could not reach the dashboard</b>'+
      'The review queue is served by the dashboard process. Check that it is '+
      'still running, then try again.'+
      '<div><button class="rbtn" id="retry">Try again</button></div></div>';
    $('retry').onclick=load;
  });
}
/* the two header numbers, from state -- never re-parsed back out of the DOM,
   so a flag and a reload can never disagree */
/* WHOSE ANSWERS, AND ALL OF THEM. Ported from the audit sheets rather than
   invented: the two surfaces answer the same shape of question, and a reader
   moving between them should not have to read a second kind of readout. */
function splitRow(label,o,pos,neg,total,words){
  var a=+o[pos]||0,b=+o[neg]||0,u=Math.max(0,total-a-b);
  var pc=function(v){return total?(v/total*100).toFixed(2):'0'};
  return '<div class="sprow'+(total?'':' nil')+'">'+
    '<span class="sprl">'+esc(label)+'</span>'+
    '<b class="spn spna">'+n(a)+'</b>'+
    '<span class="spbar" title="'+att(
      n(a)+' '+(words[pos]||pos)+
      (u?' \u00b7 '+n(u)+' other':'')+
      ' \u00b7 '+n(b)+' '+(words[neg]||neg))+'">'+
      '<i class="sa" style="width:'+pc(a)+'%"></i>'+
      '<i class="su" style="width:'+pc(u)+'%"></i>'+
      '<i class="sb" style="width:'+pc(b)+'%"></i></span>'+
    '<b class="spn spnb">'+n(b)+'</b></div>';
}
function paintSplit(sp){
  var box=$('split');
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
    splitRow('you',mine,sp.positive,sp.negative,nMine,words)+
    (alone?'':splitRow('everyone',all,sp.positive,sp.negative,nAll,words));
  box.hidden=false;
}
function score(){
  $('left').textContent=n(todoN);
  /* 'left to review' and 'repeats hidden' are scoped to the active country
     filter; 'flagged', 'marked dog' and 'kept' are all-time global. Sitting
     side by side with no marker, 198 next to 1,166 reads as "198 left in
     total". Say which country the 198 belongs to. */
  var lb=$('leftlab');
  if(lb)lb.textContent=countryName?('left in '+countryName):'left to review';
  $('done').textContent=n(flaggedN);
  var s=$('seen');if(s)s.textContent=n(seenN);
  var pz=$('pos');if(pz)pz.textContent=n(posN);
  var dz=$('dups');if(dz){dz.textContent=n(dupN);
    dz.parentNode.title=n(dupN)+' crops hidden because the same picture is '
      +'already accounted for: another frame from the same Mapillary sequence, '
      +'or a pixel-identical copy of a crop already in the queue or already '
      +'judged. The same photo reaches this queue through more than one '
      +'sequence, which is how near-identical crops used to be judged twice.';}
}

/* The training-set balance bar is gone from this page. It answered "how
   many more not-dog crops before the set is even" -- a question about the
   DATASET, on a page about the crop in front of you, taking a line of the
   viewport on every visit to say something that moves once a rebuild.
   /api/dataset still serves it and the front page still reads it. */
/* ── render ─────────────────────────────────────────────────────────────── */
function tile(c){
  var d=document.createElement('div');
  d.className='card';d.dataset.name=c.name;
  var pc=Math.round(Math.max(0,Math.min(1,+c.conf||0))*100),
      cf=(+c.conf||0).toFixed(2);
  /* PREVIEW first, HQ when it lands. The HQ cut (from the ORIGINAL -- the
     preview thumbnails are cut from the 1280 letterbox and capped at 160px,
     which throws away 3.6-5.3x the pixels actually available) is cut on
     demand, and a cold cut opens a 12MP frame plus two duckdb scans: measured
     on the live audit view, 8 of 50 tiles sat as BLANK cards for 25-30s with
     nothing to say a load was even happening. So the tile paints the cheap
     preview immediately and swaps to the HQ crop the moment the server has
     it; if the preview itself is missing it falls the other way, to /hq.
     Every crop is clickable: has_full only says a burned-in preview frame was
     saved, and the editor reads the original either way. */
  var hqURL='/hq?name='+encodeURIComponent(c.name);
  d.innerHTML='<img class="thumb zoom" loading="lazy" alt="detection crop" '+
      'src="'+
      (c.label?('/flagged?label='+encodeURIComponent(c.label)+'&name='):
       c.harvested?'/review_set/':'/recent_crops/')+
      encodeURIComponent(c.name)+'" '+
      "onerror=\"this.onerror=null;this.src='"+hqURL+"'\">"+
    /* The score, on the picture rather than under it. Same number the rail
       below draws as a length: the bar answers "which of these is the least
       sure" across a screenful, the chip answers "how sure, exactly" on the
       one being looked at. */
    '<span class="cfx" title="the detector scored this detection '+cf+
      '">'+cf+'</span>'+
    '<div class="rail"><i style="width:'+pc+'%"></i></div>'+
    /* One caption line, contact-sheet style: frame slug and exposure.
       Anything more used to ride over the top-left of the photograph --
       covering the only thing on the card worth looking at. */
    '<div class="meta"><span class="id" title="'+att(c.image_id)+'">'+esc(c.image_id)+
      '</span>'+
      /* Only where there is a verdict to attribute. A crop in the queue has
         nobody to name, and a byline on one would read as somebody having
         already judged it. */
      (c.by?'<span class="by" title="judged by '+att(c.by)+'">'+
        esc(c.by)+'</span>':'')+
      '</div>'+
    '<div class="actwrap">'+
    /* THE ANSWER THAT IS USUALLY YES COMES FIRST. This queue exists to
       confirm dogs the detector was unsure about, so the common gesture sits
       where the eye lands and the reject is the deliberate second choice.
       The leash question is not asked here at all: it has its own tab, with
       its own crops, its own threshold and its own store. */
    '<div class="acts">'+
      '<button class="fbtn yes'+(c.label==='true_positive'?' on':'')+
        '" type="button" title="'+(c.label==='true_positive'?
          'click again to remove this annotation':
          'a real dog the detector was unsure about (D)')+
        '">it\u2019s a dog</button>'+
      '<button class="fbtn no'+(c.label==='false_positive'?' on':'')+
        '" type="button" title="'+(c.label==='false_positive'?
          'click again to remove this annotation':'false positive (F)')+'">'+
        'not a dog</button>'+
      /* Redrawing the box is something you do TO a tile, so it sits with the
         verdicts rather than two clicks deep -- the same mark, in the same
         place, as the one on the dog-bin sheet. */
      '<button class="fbtn edit" type="button" aria-label="Redraw this box" '+
        'title="redraw this box \u2014 changes the crop a future model '+
        'trains on, not what this one was judged on">'+CROP_SVG+'</button>'+
    '</div>'+
    '</div>';
  var im=d.querySelector('.thumb');
  /* The upgrade starts when the PREVIEW has painted, so the lazy loader still
     decides which tiles cost anything at all, and the HQ requests trickle in
     at the pace the grid scrolls rather than 50 at once. {once:true}: the
     swap itself fires 'load' again. Guarded like prefetchNext_ -- the test
     harness has no Image, and an optimisation must not take down the tile. */
  if(typeof Image!=='undefined')
    im.addEventListener('load',function(){
      var up=new Image();
      up.onload=function(){if(im.src!==up.src)im.src=up.src};
      up.src=hqURL;
    },{once:true});
  im.onclick=function(){openLb(idx(c.name))};
  var ed=d.querySelector('.fbtn.edit');
  if(ed)ed.onclick=function(e){e.stopPropagation();openLb(idx(c.name))};
  d.querySelector('.fbtn.no').onclick=function(e){
    e.stopPropagation();flag(idx(c.name),false,'false_positive')};
  d.querySelector('.fbtn.yes').onclick=function(e){
    e.stopPropagation();flag(idx(c.name),false,'true_positive')};
  /* pressing the flag button must NOT select the tile: the tile is about to
     be removed, and selecting it means the highlight lands on whatever slides
     into that index -- an auto-advance nobody asked for */
  d.onmousedown=function(e){
    if(e&&e.target&&e.target.closest&&e.target.closest('.acts'))return;
    sel=idx(c.name);mark();
  };
  return d;
}
function render(){
  var g=$('grid');g.innerHTML='';
  if(!items.length){
    /* Two different facts share this empty grid. With a filter set, the POOL
       is not judged -- only the slice is empty -- and "Every detection has
       been judged" under a header reading "narrowed from 2,716" was the page
       disagreeing with itself. Say which one is true. */
    if(activeFilters().length){
      $('state').innerHTML='<div class="state"><b>Nothing matches these filters</b>'+
        (mode==='audit'
          ?'None of your annotations fit this slice. '
          :'The queue still holds unjudged crops; this slice of it is empty. ')+
        'Clear a chip above to widen the view.'+
        '<div><button class="rbtn" id="rl2">'+ICO_REFRESH+'Check again</button></div></div>';
      $('rl2').onclick=load;return;
    }
    $('state').innerHTML='<div class="state"><b>Queue is clear</b>'+
      'Every detection in the pool has been judged. New crops appear here as the '+
      'sweep finds them.<div><button class="rbtn" id="rl2">'+ICO_REFRESH+'Check for more</button></div></div>';
    $('rl2').onclick=load;return;
  }
  $('state').innerHTML='';
  var f=document.createDocumentFragment();
  items.forEach(function(c){f.appendChild(tile(c))});
  g.appendChild(f);
  mark();
  prefetchNext();
}
/* Warm the NEXT page's crops once THIS page has finished loading -- never
   before, or the two compete for the same connections and the page you are
   looking at gets slower to make the one you are not faster.
   `reserve` is already in the payload (it is what backfills the grid as you
   flag), and /hq answers with max-age=86400, so a warmed crop is served from
   cache when the page turns. */
var prefetchGen=0,prefetched={};
function prefetchNext(){
  /* Wrapped whole: this is an optimisation, and an optimisation that can
     throw takes down the render it was meant to speed up. It already did --
     with no Image/navigator in the environment, render() aborted after
     building the grid and the page showed nothing. */
  try{ prefetchNext_(); }catch(e){}
}
function prefetchNext_(){
  if(typeof Image==='undefined'||typeof document==='undefined') return;
  var gen=++prefetchGen;
  var conn=(typeof navigator!=='undefined'&&navigator.connection)||{};
  if(conn.saveData) return;              /* the user asked not to spend data */
  function warm(){
    if(gen!==prefetchGen||document.hidden) return;
    var queue=(reserve||[]).map(function(c){return c.name})
      .filter(function(n){return n&&!prefetched[n]});
    if(!queue.length) return;
    var at=0;
    /* four workers, each pulling the next name when its own image settles */
    function pump(){
      if(gen!==prefetchGen||at>=queue.length) return;
      var name=queue[at++];
      prefetched[name]=1;
      var im=new Image();
      /* onerror counts as settled: a crop with no full-res file must not
         stall the queue behind it */
      im.onload=im.onerror=pump;
      im.src='/hq?name='+encodeURIComponent(name);
    }
    for(var k=0;k<4;k++) pump();
  }
  var imgs=[].slice.call(document.querySelectorAll('#grid img'));
  var pending=imgs.filter(function(im){return !im.complete});
  if(!pending.length){ warm(); return; }
  var left=pending.length;
  pending.forEach(function(im){
    var fin=function(){ if(--left<=0) warm(); };
    im.addEventListener('load',fin,{once:true});
    im.addEventListener('error',fin,{once:true});
  });
}
function idx(name){
  for(var i=0;i<items.length;i++)if(items[i].name===name)return i;
  return -1;
}
function cardAt(i){
  var c=items[i];if(!c)return null;
  return document.querySelector('.card[data-name="'+CSS.escape(c.name)+'"]');
}
function mark(){
  var cards=document.querySelectorAll('.card');
  for(var i=0;i<cards.length;i++)cards[i].classList.toggle('sel',i===sel);
  if(sel<0)return;                 /* nothing selected: mark nothing, scroll nowhere */
  var e=cards[sel];
  if(e&&e.scrollIntoView)
    e.scrollIntoView({block:'nearest',behavior:SOFT?'smooth':'auto'});
}
function cols(){
  var g=$('grid');
  var t=getComputedStyle(g).gridTemplateColumns;
  return Math.max(1,(t||'').split(' ').filter(Boolean).length);
}

/* ── flag ───────────────────────────────────────────────────────────────── */
/* viaKey: the flag came from the F key, so the user is working through the
   grid by keyboard and the selection must stay put (the next crop slides into
   this index, which is exactly what they want to judge next). A MOUSE flag
   clears the selection instead -- advancing a highlight the user never asked
   for is just the grid moving on its own. */
function flag(i,viaKey,label){
  if(loading)return;               /* the list under this index is on its way out */
  var c=items[i];if(!c||busy[c.name])return;
  label=label||'false_positive';
  /* Auditing is not consuming. The crop keeps its place in the grid and its
     buttons restate the verdict, so a screenful can be checked without the
     list resequencing under the reader after every click. Re-deciding is
     already handled server-side: flag_crop rewrites the other label's ledger
     rather than filing one image under both. */
  if(mode==='audit'){
    if(busy[c.name])return;
    busy[c.name]=1;
    var was=c.label;
    /* Clicking the verdict a crop ALREADY has takes it back: the annotation
       is removed and the crop returns to the unreviewed queue. Auditing is
       for the ones you got wrong, and "wrong" includes having judged
       something that should never have been judged at all -- a crop too
       blurred to call, or one flagged by a mis-click. Without this the only
       way out of a bad annotation was to assert the opposite one, which is
       just a second guess wearing a verdict. */
    var undo=(was===label);
    return fetch('/api/detect/flag',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:c.name,label:label,undo:undo})})
     .then(took).then(function(j){
        delete busy[c.name];
        if(!j)return;
        c.label=undo?null:label;
        var el=cardAt(i);
        if(el){
          var no=el.querySelector('.fbtn.no'),ys=el.querySelector('.fbtn.yes');
          if(no)no.classList.toggle('on',c.label==='false_positive');
          if(ys)ys.classList.toggle('on',c.label==='true_positive');
          /* the border marks "this differs from what the ledger held when the
             page loaded", which a removal does too */
          el.classList.toggle('changed',was!==c.label);
          el.classList.toggle('unjudged',!c.label);
        }
        if(j.flagged_total!=null)flaggedN=j.flagged_total;
        if(j.positive_total!=null)posN=j.positive_total;
        score();
        /* note(), not toast(): this page has no toast(). The audit branch is
           the only caller that reached for one, so every verdict changed here
           threw a ReferenceError into an empty catch and confirmed nothing. */
        note(undo?'annotation removed \u2014 back in the queue':
                  'changed to '+(label==='true_positive'?'a dog':'not a dog'));
     }).catch(function(){delete busy[c.name]});
  }
  /* Nothing is held back any more: the leash question moved to its own tab,
     so a judged crop leaves the queue on click, which is what drains it. */
  busy[c.name]=1;
  var card=cardAt(i);
  if(card)card.classList.add('go');
  return fetch('/api/detect/flag',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:c.name,label:label})})
   .then(took).then(function(j){
      delete busy[c.name];
      if(!j){if(card)card.classList.remove('go');return}
      session++;
      todoN=Math.max(0,todoN-1);
      if(label==='true_positive')posN++;else flaggedN++;
      /* the bar moves with the work. Debounced inside, so holding D down is
         one request rather than one per crop. */
      refreshWorkStrip();
      score();
      /* Surgical removal + backfill: the rest of the grid does not re-render,
         so nothing reflows under the cursor and no image reloads. */
      items.splice(i,1);
      if(card&&card.parentNode)card.parentNode.removeChild(card);
      var nx=reserve.shift();
      if(nx){items.push(nx);$('grid').appendChild(tile(nx))}
      if(!viaKey)sel=-1;                         /* mouse: no auto-advance */
      if(sel>=items.length)sel=items.length-1;   /* stays -1 if unset */
      if(!items.length)render();else mark();
      showUndo(c,i,!!nx,label);
   }).catch(function(){delete busy[c.name];if(card)card.classList.remove('go')});
}

/* ── undo ───────────────────────────────────────────────────────────────── */
function showUndo(c,at,pulled,label){
  /* `pulled` records whether the flag consumed a crop from `reserve` to keep
     the grid full; undo has to hand that one back or the page grows on every
     flag/undo cycle. Every verdict consumes its crop now -- nothing is held
     back on this page any more -- so that is the only shape undo has to
     know about. */
  lastUndo={crop:c,at:at,pulled:pulled,label:label||'false_positive'};
  var t=$('tbox');
  if(!t){t=document.createElement('div');t.className='toast';t.id='tbox';
    document.body.appendChild(t)}
  t.innerHTML='<img src="/recent_crops/'+encodeURIComponent(c.name)+'" alt="">'+
    '<span class="tt"><b>'+(label==='true_positive'?'Marked as a dog'
      :'Flagged as not a dog')+'</b>'+n(session)+
    (session===1?' crop':' crops')+' this session</span>'+
    '<button class="rbtn quiet" id="undoB">Undo</button><i class="tbar"></i>';
  $('undoB').onclick=undo;
  var bar=t.querySelector('.tbar');
  /* next frame, so the transition actually runs from 100% -> 0 */
  requestAnimationFrame(function(){requestAnimationFrame(function(){
    bar.className='tbar run'})});
  clearTimeout(toastT);
  /* 5 s of no interaction and the flag stands (it is already saved on disk) */
  toastT=setTimeout(function(){lastUndo=null;hideToast()},5000);
}
function undo(){
  var u=lastUndo;if(!u)return;
  lastUndo=null;clearTimeout(toastT);hideToast();
  return fetch('/api/detect/flag',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:u.crop.name,label:u.label,undo:true})})
   .then(took).then(function(j){
      if(!j)return;
      var g=$('grid');
      /* give the backfill back FIRST, then re-insert -- doing it in this
         order there is no edge case where the popped tile is the one we are
         about to restore */
      if(u.pulled&&items.length){
        reserve.unshift(items.pop());
        var lastEl=g.children[g.children.length-1];
        if(lastEl)g.removeChild(lastEl);
      }
      var at;
      {
        /* back where it was, not at the front: the eye is still on that spot */
        at=Math.min(u.at,items.length);
        if(!items.length)$('state').innerHTML='';
        items.splice(at,0,u.crop);
        g.insertBefore(tile(u.crop),g.children[at]||null);
      }
      session=Math.max(0,session-1);
      if(sel>=0)sel=at;   /* don't invent a selection for a mouse user */
      todoN++;
      if(u.label==='true_positive')posN=Math.max(0,posN-1);
      else flaggedN=Math.max(0,flaggedN-1);
      score();
      mark();
   });
}
function hideToast(){var t=$('tbox');if(t)t.remove()}

/* ── lightbox ───────────────────────────────────────────────────────────── */
function openLb(i){
  var c=items[i];if(!c)return;
  sel=i;mark();
  if(!lb){
    lb=document.createElement('div');lb.className='lb';
    lb.innerHTML='<button class="rbtn quiet lbx" id="lbx" aria-label="close">&#10005;</button>'+
      '<div class="lbw" id="lbw">'+
        '<img id="lbi" alt="source image with the detection box">'+
        '<div class="bx" id="lbbox" hidden>'+
          ['nw','n','ne','e','se','s','sw','w'].map(function(h){
            return '<i class="hd h-'+h+'" data-h="'+h+'"></i>'}).join('')+
        '</div>'+
      '</div>'+
      '<div class="lbf">'+
        '<span class="cnt" id="lbc"></span>'+
        /* Only here, and only here on purpose: the id is a thing you want
           while looking hard at one crop, and a copy button on every tile in
           a 50-crop grid would be 50 controls nobody asked for. */
        '<button class="rbtn quiet lbcopy" id="lbcopy" '+
          'title="copy this image\u2019s Mapillary id">Copy ID</button>'+
        '<span class="cnt bxy" id="lbxy"></span>'+
        '<span class="zoomb">'+
          '<button class="rbtn quiet" id="zout" title="zoom out">&minus;</button>'+
          '<span class="zlv" id="zlv">100%</span>'+
          '<button class="rbtn quiet" id="zin" title="zoom in">+</button>'+
          '<button class="rbtn quiet" id="zbox" title="fill the view with the box">Fit box</button>'+
          '<button class="rbtn quiet" id="zfit" title="show the whole image">Fit image</button>'+
        '</span>'+
        '<span class="bsave" id="lbstat"></span>'+
        '<button class="rbtn quiet" id="lbrst">Reset box</button>'+
        '<button class="rbtn lbyes" id="lby">it\u2019s a dog</button>'+
        '<button class="rbtn lbno" id="lbf">not a dog</button></div>';
    lb.onclick=function(e){if(e.target===lb)closeLb()};
    document.body.appendChild(lb);
    document.body.style.overflow='hidden';
    $('lbx').onclick=closeLb;
    $('lbcopy').onclick=function(e){
      /* the footer sits over the image; a click here must not also count as
         a click on the backdrop or the frame behind it */
      e.stopPropagation();
      copyOnto(this,this.dataset.id||'','Copy ID');
    };
    /* the edit must be durable before the verdict is filed, or the crop is
       classified against a box that never reached disk */
    $('lbf').onclick=function(){var k=sel;
      flushSave().then(function(){closeLb();if(k>=0)flag(k,false,'false_positive')})};
    $('lby').onclick=function(){var k=sel;
      flushSave().then(function(){closeLb();if(k>=0)flag(k,false,'true_positive')})};
    $('lbrst').onclick=function(){
      if(origBox){curBox=origBox.slice();paintBox();dirty(true)}};
    $('zin').onclick=function(){zoomBy(1.5)};
    $('zout').onclick=function(){zoomBy(1/1.5)};
    $('zbox').onclick=function(){fitBox()};
    $('zfit').onclick=function(){fitImage()};
    /* A fixed step per wheel EVENT is a mouse-wheel assumption. One notch is
       one event with deltaY ~100, so 1.15x felt right; a trackpad sends a
       stream of events with deltaY ~3, so the same step compounded to 1.15^30
       and the image shot to 60x from one flick. Scale the step by how far the
       wheel actually turned, normalised across deltaMode, so both devices
       cover the same zoom for the same physical gesture. */
    $('lbw').addEventListener('wheel',function(e){
      /* not gated on curBox: ~9.5% of the live pool has no stored geometry
         yet (shard uncommitted), and those are exactly the crops worth
         zooming into. A box is needed to FIT to, never to zoom. */
      if(!$('lbi').naturalWidth)return;
      e.preventDefault();                       /* the view zooms, not the page */
      var d=e.deltaY;
      if(e.deltaMode===1)d*=16;                 /* lines -> px */
      else if(e.deltaMode===2)d*=($('lbw').clientHeight||600);   /* pages */
      /* a trackpad PINCH arrives as a ctrl-wheel with small deltas, and wants
         to move faster per unit than a two-finger scroll */
      var f=Math.exp(-d*(e.ctrlKey?0.010:0.0015));
      zoomBy(Math.max(0.5,Math.min(2,f)),e);    /* never more than 2x per event */
    },{passive:false});

    $('lbi').onload=function(){if(curBox)fitBox();else fitImage()};
    window.addEventListener('resize',function(){applyZoom()});
    initDrag();
    initPan();
    $('lbx').focus();
  }
  curBox=origBox=null;boxMeta=null;zoom=1;
  $('lbbox').hidden=true;$('lbxy').textContent='';
  saveT=null;savingP=null;setStat('');
  $('lbc').textContent=c.image_id+' · confidence '+(+c.conf||0).toFixed(2);
  /* the button carries the id it will copy, so stepping to the next crop
     cannot leave it pointing at the one before */
  var cb=$('lbcopy');
  if(cb){cb.dataset.id=c.image_id||'';cb.textContent='Copy ID';
    cb.classList.remove('done');}
  /* the burned-in full frame cannot be edited: it is cut from the 1280
     letterbox with the box already drawn on it. Editing needs the ORIGINAL
     plus the store's coordinates, so fall back to the old frame only when
     the original cannot be resolved. */
  $('lbi').src='/orig?name='+encodeURIComponent(c.name);
  fetch('/api/review/box?name='+encodeURIComponent(c.name))
   .then(function(r){return r.json()}).then(function(j){
      if(!lb||sel!==i)return;                    /* stepped away meanwhile */
      if(!j||!j.ok||!j.boxes||!j.boxes.length||!j.has_file){
        $('lbi').src='/recent_crops/full/'+encodeURIComponent(c.name);
        $('lbxy').textContent=(j&&j.error)?j.error:'box not editable';
        return;
      }
      /* pick the detection this crop came from: the filename carries its
         confidence, which is what harvest_flagged matches on too. Exactly
         one match or nothing: box 0, or one of two boxes sharing the
         confidence, would be redrawn and saved under another box's det_idx */
      var want=+c.conf||0,hits=[];
      for(var k=0;k<j.boxes.length;k++)
        if(Math.abs(j.boxes[k].conf-want)<=0.006)hits.push(j.boxes[k]);
      if(hits.length!==1){
        /* the original already loading above resolved fine; swap it only
           for the burned-in frame, which shows WHICH box this crop is --
           a harvested crop has none, and /recent_crops/full would 404 */
        if(c.has_full)
          $('lbi').src='/recent_crops/full/'+encodeURIComponent(c.name);
        $('lbxy').textContent='box not editable';
        return;
      }
      var pick=hits[0];
      boxMeta={name:c.name,det_idx:pick.det_idx,w:j.w,h:j.h};
      origBox=[pick.x1,pick.y1,pick.x2,pick.y2];
      var sv=j.saved;
      curBox=sv?[sv.x1,sv.y1,sv.x2,sv.y2]:origBox.slice();
      $('lbbox').hidden=false;
      fitBox();                       /* start where the work is */
      if(sv)setStat('Saved ✓','on');
   }).catch(function(){});
}

/* ── box editing ─────────────────────────────────────────────────────────
   curBox is always ORIGINAL-image pixels; the overlay is derived from it via
   the rendered scale. Storing display coords instead would silently rescale
   the saved box every time the window changed size. */
var curBox=null,origBox=null,boxMeta=null,drag=null,zoom=1;
function imgScale(){return zoom}
/* The image is rendered at an EXPLICIT width (natural * zoom) rather than
   being fitted by CSS. That keeps one number as the whole coordinate story,
   and it means the handles stay a constant SCREEN size however far you zoom
   in -- which is the entire point when the object is 30px wide. */
function applyZoom(){
  var im=$('lbi');
  if(!im||!im.naturalWidth)return;
  zoom=Math.max(0.02,Math.min(zoom,40));
  im.style.width=Math.round(im.naturalWidth*zoom)+'px';
  im.style.height=Math.round(im.naturalHeight*zoom)+'px';
  var z=$('zlv');if(z)z.textContent=Math.round(zoom*100)+'%';
  var w=$('lbw');if(w&&w.__cursor)w.__cursor();
  paintBox();
}
function centreOn(cx,cy){
  var w=$('lbw');if(!w)return;
  w.scrollLeft=cx*zoom-w.clientWidth/2;
  w.scrollTop =cy*zoom-w.clientHeight/2;
}
function zoomBy(f,ev){
  var w=$('lbw'),im=$('lbi');
  if(!w||!im||!im.naturalWidth)return;
  /* keep the point under the cursor (or the view centre) pinned */
  var r=w.getBoundingClientRect();
  var px=ev?ev.clientX-r.left:w.clientWidth/2;
  var py=ev?ev.clientY-r.top :w.clientHeight/2;
  var ix=(w.scrollLeft+px)/zoom, iy=(w.scrollTop+py)/zoom;
  /* bounded: unclamped, a fast gesture could leave the image at 6000% with
     nothing on screen to say where you were */
  zoom=Math.max(0.02,Math.min(16,zoom*f));
  applyZoom();
  w.scrollLeft=ix*zoom-px;w.scrollTop=iy*zoom-py;
}
function fitImage(){
  var w=$('lbw'),im=$('lbi');
  if(!w||!im||!im.naturalWidth)return;
  zoom=Math.min(w.clientWidth/im.naturalWidth,w.clientHeight/im.naturalHeight);
  applyZoom();w.scrollLeft=0;w.scrollTop=0;
}
/* Open zoomed so the BOX fills ~45% of the view. A 30px dog fitted to a 4000px
   frame is four screen pixels; no amount of handle tuning makes that editable,
   so the fix is to start where the work actually is. */
function fitBox(){
  var w=$('lbw'),im=$('lbi');
  if(!w||!im||!im.naturalWidth||!curBox)return;
  var bw=Math.max(4,curBox[2]-curBox[0]),bh=Math.max(4,curBox[3]-curBox[1]);
  zoom=Math.min(w.clientWidth*0.45/bw,w.clientHeight*0.45/bh);
  zoom=Math.max(zoom,Math.min(w.clientWidth/im.naturalWidth,
                              w.clientHeight/im.naturalHeight));
  applyZoom();
  centreOn((curBox[0]+curBox[2])/2,(curBox[1]+curBox[3])/2);
}
function paintBox(){
  var im=$('lbi'),bx=$('lbbox');
  if(!im||!bx||!curBox)return;
  bx.style.left=(curBox[0]*zoom)+'px';
  bx.style.top=(curBox[1]*zoom)+'px';
  var w=Math.max(1,(curBox[2]-curBox[0])*zoom),h=Math.max(1,(curBox[3]-curBox[1])*zoom);
  bx.style.width=w+'px';bx.style.height=h+'px';
  /* under ~46px on screen the edge handles would overlap the corners */
  bx.classList.toggle('tiny',w<46||h<46);
  $('lbxy').textContent=Math.round(curBox[0])+','+Math.round(curBox[1])+
    ' → '+Math.round(curBox[2])+','+Math.round(curBox[3])+
    '  ('+Math.round(curBox[2]-curBox[0])+'×'+
    Math.round(curBox[3]-curBox[1])+' px)';
}
function setStat(t,cls){
  var e=$('lbstat');if(!e)return;
  e.textContent=t;e.className='bsave'+(cls?' '+cls:'');
}
/* Autosave. Every edit is a correction the user meant to make; a Save button
   only adds a step they can forget, and a forgotten click files the verdict
   against the detector's box instead of theirs. Debounced, because a drag
   fires a stream of changes and a nudge repeats. */
var saveT=null,savingP=null;
function dirty(on){
  if(!on)return;
  setStat('Saving…');
  if(saveT)clearTimeout(saveT);
  saveT=setTimeout(function(){saveT=null;doSave()},400);
}
/* Commit anything still pending and resolve when it is durable. Called before
   a verdict, before stepping away and before closing: the corrected box must
   reach disk before the crop leaves the screen. */
function flushSave(){
  if(saveT){clearTimeout(saveT);saveT=null;return doSave()}
  return savingP||Promise.resolve();
}
function doSave(){
  if(!curBox||!boxMeta)return Promise.resolve();
  savingP=fetch('/api/review/box',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:boxMeta.name,det_idx:boxMeta.det_idx,
                         box:curBox.slice()})})
   .then(function(r){return r.json()}).then(function(j){
      setStat(j&&j.ok?'Saved ✓':'Not saved',j&&j.ok?'on':'err');
   }).catch(function(){setStat('Not saved','err')});
  return savingP;
}
function clampBox(){
  var w=$('lbi').naturalWidth||boxMeta.w,h=$('lbi').naturalHeight||boxMeta.h;
  curBox[0]=Math.max(0,Math.min(curBox[0],w));
  curBox[2]=Math.max(0,Math.min(curBox[2],w));
  curBox[1]=Math.max(0,Math.min(curBox[1],h));
  curBox[3]=Math.max(0,Math.min(curBox[3],h));
  if(curBox[2]<curBox[0])curBox=[curBox[2],curBox[1],curBox[0],curBox[3]];
  if(curBox[3]<curBox[1])curBox=[curBox[0],curBox[3],curBox[2],curBox[1]];
}
/* Drag anywhere on the image to pan it. Zoom already resized the <img>
   inside a scrolling wrapper, so panning is just scrollLeft/scrollTop -- but
   reaching for a scrollbar to inspect a 40-pixel animal is the wrong gesture
   for the job. The box overlay stops propagation on mousedown, so editing a
   box still wins over panning wherever the two overlap. */
function initPan(){
  var w=$('lbw'), im=$('lbi');
  if(!w||w.__pan)return;
  w.__pan=1;
  im.draggable=false;
  im.addEventListener('dragstart',function(e){e.preventDefault()});
  var p=null;
  function canPan(){
    return w.scrollWidth>w.clientWidth+1||w.scrollHeight>w.clientHeight+1;
  }
  function cursor(){ w.style.cursor=canPan()?(p?'grabbing':'grab'):''; }
  w.addEventListener('pointerdown',function(e){
    /* left button only, and never when there is nothing to pan to */
    if(e.button!==0||!canPan())return;
    /* The box overlay stops propagation on MOUSEDOWN, which does nothing to
       a pointerdown -- they are separate streams and pointer fires first. So
       this has to opt out by target, or setPointerCapture steals the drag
       and a box resize silently pans the image instead. */
    if(e.target&&e.target.closest&&e.target.closest('#lbbox'))return;
    p={x:e.clientX,y:e.clientY,l:w.scrollLeft,t:w.scrollTop,moved:0};
    try{w.setPointerCapture(e.pointerId)}catch(_){}
    cursor(); e.preventDefault();
  });
  w.addEventListener('pointermove',function(e){
    if(!p)return;
    var dx=e.clientX-p.x, dy=e.clientY-p.y;
    p.moved=Math.max(p.moved,Math.abs(dx)+Math.abs(dy));
    w.scrollLeft=p.l-dx; w.scrollTop=p.t-dy;
  });
  function end(e){
    if(!p)return;
    /* a pan that ends over the backdrop must not read as a click and close
       the lightbox; swallow the click this gesture is about to produce */
    if(p.moved>4)w.__swallow=1;
    p=null;
    try{w.releasePointerCapture(e.pointerId)}catch(_){}
    cursor();
  }
  w.addEventListener('pointerup',end);
  w.addEventListener('pointercancel',end);
  w.addEventListener('click',function(e){
    if(w.__swallow){w.__swallow=0;e.stopPropagation();e.preventDefault();}
  },true);
  w.addEventListener('mouseenter',cursor);
  w.__cursor=cursor;
}
function initDrag(){
  var bx=$('lbbox');
  bx.addEventListener('mousedown',function(e){
    if(!curBox)return;
    e.preventDefault();e.stopPropagation();
    var h=e.target&&e.target.getAttribute&&e.target.getAttribute('data-h');
    drag={h:h||'move',x:e.clientX,y:e.clientY,box:curBox.slice()};
  });
  document.addEventListener('mousemove',function(e){
    if(!drag||!curBox)return;
    var s=imgScale();if(!s)return;
    var dx=(e.clientX-drag.x)/s,dy=(e.clientY-drag.y)/s,b=drag.box;
    if(drag.h==='move')curBox=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy];
    else{
      curBox=b.slice();
      if(drag.h.indexOf('w')>=0)curBox[0]=b[0]+dx;
      if(drag.h.indexOf('e')>=0)curBox[2]=b[2]+dx;
      if(drag.h.indexOf('n')>=0)curBox[1]=b[1]+dy;
      if(drag.h.indexOf('s')>=0)curBox[3]=b[3]+dy;
    }
    clampBox();paintBox();dirty(true);
  });
  document.addEventListener('mouseup',function(){drag=null});
}
/* named entry point kept for the tests and for flushSave() */
function saveBox(){return flushSave()}
/* every crop opens now -- the editor reads the ORIGINAL jpg, which exists
   regardless of whether the writer also saved a burned-in preview frame */
function stepLb(d){
  var k=sel+d;
  if(k<0||k>=items.length)return Promise.resolve();
  return flushSave().then(function(){openLb(k)});
}
function closeLb(){
  if(!lb)return;
  flushSave();                 /* fire-and-forget: the POST outlives the DOM */
  lb.remove();lb=null;document.body.style.overflow='';
}

/* ── keyboard ───────────────────────────────────────────────────────────── */
document.addEventListener('keydown',function(e){
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.key==='Escape'){if(lb)closeLb();else hideToast();return}
  var tag=(e.target&&e.target.tagName)||'';
  if(tag==='SELECT'||tag==='INPUT')return;
  if(lb){
    /* Shift+Arrow = one-pixel nudge. Sub-pixel accuracy by mouse is not a
       thing on a 30px object, so the keyboard has to be able to finish the
       job the drag started. */
    if(e.shiftKey&&curBox&&e.key.indexOf('Arrow')===0){
      var dx=(e.key==='ArrowRight')-(e.key==='ArrowLeft');
      var dy=(e.key==='ArrowDown')-(e.key==='ArrowUp');
      curBox=[curBox[0]+dx,curBox[1]+dy,curBox[2]+dx,curBox[3]+dy];
      clampBox();paintBox();dirty(true);e.preventDefault();return;
    }
    if(e.key==='ArrowRight'){stepLb(1);e.preventDefault()}
    else if(e.key==='ArrowLeft'){stepLb(-1);e.preventDefault()}
    else if(e.key==='f'||e.key==='F'){var k=sel;
      flushSave().then(function(){closeLb();if(k>=0)flag(k,true,'false_positive')});
      e.preventDefault()}
    else if(e.key==='d'||e.key==='D'){var k2=sel;
      flushSave().then(function(){closeLb();if(k2>=0)flag(k2,true,'true_positive')});
      e.preventDefault()}
    return;
  }
  var c=cols(),moved=true;
  /* from "nothing selected", ANY arrow lands on the first tile */
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'||
     e.key==='ArrowDown'||e.key==='ArrowUp'){
    if(sel<0){sel=items.length?0:-1;mark();e.preventDefault();return}
  }
  if(e.key==='ArrowRight')sel=Math.min(items.length-1,sel+1);
  else if(e.key==='ArrowLeft')sel=Math.max(0,sel-1);
  else if(e.key==='ArrowDown')sel=Math.min(items.length-1,sel+c);
  else if(e.key==='ArrowUp')sel=Math.max(0,sel-c);
  else moved=false;
  if(moved){mark();e.preventDefault();return}
  if((e.key==='f'||e.key==='F')&&sel>=0){
    flag(sel,true,'false_positive');e.preventDefault()}
  else if((e.key==='d'||e.key==='D')&&sel>=0){
    flag(sel,true,'true_positive');e.preventDefault()}
  else if(e.key==='u'||e.key==='U'){undo();e.preventDefault()}
  else if(e.key==='Enter'&&sel>=0){openLb(sel);e.preventDefault()}
});

/* ── "I looked at these" ──────────────────────────────────────────────────
   Flagging records only the NEGATIVE decision, so without this every crop
   judged "yes, a dog" stays in the pool and the same dogs reopen on every
   visit. Paging away IS the positive decision: whatever is still on screen
   when you leave was looked at and kept. Recorded by image_id, so a cell twin
   of the same photo cannot reappear later either. */
function markSeen(){
  /* auditing pages through a fixed list -- there is nothing to bank, the same
     reason go(d) has. And banking it is not merely useless: a crop whose
     annotation was just removed is back in the queue by the promise the
     button makes, and this would retire it unjudged and unreachable. */
  if(mode==='audit')return Promise.resolve();
  var names=items.map(function(c){return c.name});
  if(!names.length)return Promise.resolve();
  return fetch('/api/review/seen',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({names:names})})
   .then(function(r){return r.json()})
   .then(function(j){if(j&&j.seen_total!=null)seenN=j.seen_total})
   .catch(function(){});
}
/* FOLLOWING A LINK OFF THIS PAGE IS NOT THE DECISION.
   The judging tab strip sits at the top of all three judging surfaces so a
   reviewer can cross between them mid-screen -- and one of its three tabs
   points at THIS page, where a click changes nothing at all. Banking on it
   retires fifty unjudged crops as "looked at and kept", and the only undo
   restores the whole 8,000-record ledger. So a click on any link here arms
   this flag and the beacon below stands down: banking is what an explicit
   page turn does (nav()/go(), which call markSeen), and what a real
   departure does -- the tab closed, the address bar, Back. */
var leavingByLink=false;
document.addEventListener('click',function(e){
  var t=e&&e.target,a=t&&t.closest?t.closest('a'):null;
  if(!a)return;
  var h=a.getAttribute('href')||'';
  /* an in-page jump and a new tab both leave this page where it is */
  if(!h||h.charAt(0)==='#'||a.getAttribute('target')==='_blank')return;
  leavingByLink=true;
},true);
/* leaving the tab counts too -- sendBeacon survives unload where fetch does not */
window.addEventListener('pagehide',function(){
  if(leavingByLink||mode==='audit'||!items.length||!navigator.sendBeacon)return;
  try{
    navigator.sendBeacon('/api/review/seen',
      new Blob([JSON.stringify({names:items.map(function(c){return c.name})})],
               {type:'application/json'}));
  }catch(_){}
});

/* ── controls ───────────────────────────────────────────────────────────── */
/* every navigation banks the current screen first, then loads the next one */
function nav(fn){return function(){markSeen().then(fn)}}
/* THE QUEUE IS CONSUMED FROM THE HEAD, NOT PAGED THROUGH.
   nav() banks every crop on screen first (markSeen removes them from the
   queue), so the queue has ALREADY advanced by a screenful by the time the
   next load runs. Adding an offset on top of that skipped a second screenful
   every turn: measured, page 2 shared 4 of 50 crops with the page-1 reserve,
   and 43 of the other 46 were still sitting at the head of the queue
   afterwards, never reviewed. Staying at offset 0 shows exactly the crops
   that banking uncovered -- which is also the block the prefetcher warmed. */
function go(d){
  /* auditing pages through a fixed list -- there is nothing to bank, and the
     list does not shrink as you look at it */
  if(mode==='audit')return function(){page=Math.max(0,page+d);sel=-1;load()};
  return nav(function(){page=0;sel=-1;load()});
}
$('next').onclick=$('next2').onclick=function(){return go(1)()};
$('reload').onclick=nav(function(){page=0;sel=-1;load()});
/* Restore kept: undoes every "this is a dog" decision. Names the real count
   in the prompt -- "are you sure?" over an unknown quantity is not consent.
   Flags are a separate ledger and are explicitly left alone. */
$('unkeep').onclick=function(){
  if(!seenN){window.alert('Nothing to restore \u2014 no crops have been kept yet.');return}
  if(!window.confirm('Put '+n(seenN)+' kept crop'+(seenN===1?'':'s')+
      ' back into the review queue?\n\nThese are the ones you already judged '+
      'to be dogs. You will be shown them again.\n\nYour '+n(flaggedN)+
      ' flagged false positives are NOT affected.'))return;
  var b=$('unkeep'),st=0;b.disabled=true;b.textContent='Restoring\u2026';
  fetch('/api/review/seen',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({reset:true})})
   /* Its own alert rather than took()'s notice: this one was reached through
      a confirm() and zeroing seenN on a refusal tells the reader the queue
      grew by nine thousand crops that are still hidden. Same defect though
      -- `j.ok===false` let the gate's {"error":"sign in"} through as a
      success -- and the same 401 worth naming. */
   .then(function(r){st=r.status;return r.json()}).then(function(j){
      b.disabled=false;b.innerHTML='\u21ba Restore kept';
      /* the status is read BEFORE the body's own words: a 401 carries the
         gate's error, not this endpoint's, and "Could not restore: sign in"
         is not a sentence that tells anybody what to do */
      if(!j||!j.ok){window.alert('Could not restore: '+
        (st===401?'that session has ended \u2014 reload the page to sign in again'
                 :((j&&j.error)||'unknown error')));return}
      seenN=0;page=0;sel=-1;load();
   }).catch(function(){b.disabled=false;b.innerHTML='\u21ba Restore kept';});
};
/* The sort choice survives the visit. Validated against the <select>'s own
   options on the way back in, so a stale value left by an older build -- or
   anything else that ends up in storage -- cannot put the page into a sort
   the server does not know. */
var ICO_REFRESH='<svg class="bico" viewBox="-1 -1 26 26" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>';
var SORT_KEY='sdReviewSort';          /* the older single-key store */
var PREFS_KEY='sdReview';
function loadPrefs(){
  var o=null;
  try{o=JSON.parse(localStorage.getItem(PREFS_KEY))}catch(_){}
  if(o&&typeof o==='object')return o;
  /* carry a sort chosen under the old key forward, so the one preference
     that already survived a visit does not get dropped by this change */
  var s=null;try{s=localStorage.getItem(SORT_KEY)}catch(_){}
  return s?{sort:s}:{};
}
function savePref(k,v){
  var o=loadPrefs();o[k]=v;
  try{localStorage.setItem(PREFS_KEY,JSON.stringify(o))}catch(_){}
}
/* Applies a stored value only if the control actually offers it. A value left
   by an older build -- or anything else that ends up in storage -- must not
   put the page into a state the server does not know. */
function restoreSel(id,val){
  var el=$(id);
  if(!el||val==null)return null;
  for(var i=0;i<el.options.length;i++){
    if(el.options[i].value===String(val)){el.value=String(val);return el.value;}
  }
  return null;
}
function restorePrefs(){
  /* keys from removed features (suggest, backend, gatef) may still sit in
     the stored object; nothing reads them, so a stale preference cannot put
     a control-less filter back into any request */
  var o=loadPrefs(),v;
  if((v=restoreSel('sort',o.sort))!==null)sort=v;
  if((v=restoreSel('size',o.size))!==null)size=parseInt(v,10)||size;
  if((v=restoreSel('verdict',o.verdict))!==null)verdict=v;
  /* NOT restoreSel: there are no options to match against any more. And it
     is validated rather than trusted -- a preference saved when this control
     offered 'last 7 days' would otherwise be sent to a server that no longer
     knows the word, and come back as a list wider than the chip claims. An
     unreadable one is dropped to 'any time', which is what the control will
     then show. */
  if(typeof o.period==='string'&&
     /^(\d{4}-\d{2}-\d{2})?\.\.(\d{4}-\d{2}-\d{2})?$/.test(o.period)&&
     o.period!=='..'){
    period=o.period;
    var pp=period.split('..');
    if($('pfrom'))$('pfrom').value=pp[0]||'';
    if($('pto'))$('pto').value=pp[1]||'';
    if($('period'))$('period').value=period;
    if($('pclr'))$('pclr').hidden=false;
  }
  if(typeof o.find==='string'){find=o.find;if($('find'))$('find').value=find;}
  if(o.npanel&&$('npanel')){$('npanel').hidden=false;
    if($('narrow')){$('narrow').classList.add('on');
      $('narrow').setAttribute('aria-expanded','true');}}
  if((v=restoreSel('mode',o.mode))!==null){
    mode=v;
    document.body.classList.toggle('auditing',mode==='audit');
  }
  /* The country <select> is built from the response, so its options do not
     exist yet. Carry the value into the first request instead and let
     paintCountries either select it or, if the pool no longer holds that
     country, clear it -- see the self-heal there. */
  if(o.country)country=o.country;
  /* AND THE ADDRESS BEATS THE STORED PREFERENCE. /review answers 301 to
     /audit/review carrying its query string, which is only worth carrying if
     something reads it: a bookmark made on ?country=ECU used to land here
     unfiltered, because the filter came from localStorage and nothing else.
     Applied for this visit and NOT saved -- a link is where you were sent,
     not a preference you set -- and an ISO the pool no longer holds is
     cleared by the same self-heal that clears a stale stored one. */
  try{
    var qs=new URLSearchParams(location.search||'');
    if(qs.has('country'))
      country=String(qs.get('country')||'').trim().toUpperCase();
  }catch(_){}
}
/* CHANGING THE VIEW IS NOT REVIEWING.
   markSeen() banks every crop on screen -- it is how "I am done with these"
   is recorded, and Next earns it. These three do not: showing 100 instead of
   50, reordering the same queue, or narrowing to one country all mean "show
   me this differently", and banking first threw the current screenful out of
   the queue unjudged. Switching 50 -> 100 quietly consumed 50 crops. */
$('sort').onchange=function(){var v=this.value;
  savePref('sort',v);sort=v;page=0;sel=-1;load()};
$('size').onchange=function(){var v=parseInt(this.value,10)||50;
  savePref('size',v);size=v;page=0;sel=-1;load()};
/* Rebuilt from every response so the hourly refresh reaches an open tab, but
   only when the option set actually CHANGED -- rewriting the <select> on each
   page turn would drop the open dropdown and reset the caret mid-click. */
var countrySig='';
function paintCountries(list,cur,cov){
  if(!list)return;
  /* What share of the queue the index can place, ON the control it limits.
     Picking a country drops every crop with no country -- there is no
     unknown-country escape -- so a coverage of 0.74 means a quarter of the
     queue is unreachable with any country selected, and the option counts
     cannot say so: they are tallied over crops that HAVE a country, so each
     one promises exactly what it delivers. The server has computed this
     number all along and nothing displayed it, which is how an entire crop
     directory sat unindexed without a symptom. */
  var csel=$('country');
  if(csel)csel.title='only review crops from one country'+
    (cov==null?'':' — the index can place '+Math.round(cov*100)+
     '% of this queue; the rest are only reachable with the filter off');
  var sig=list.map(function(c){return c.iso+':'+c.n}).join(',');
  countryName='';
  for(var q=0;q<list.length;q++)if(list[q].iso===cur)countryName=list[q].name;
  if(sig!==countrySig){
    countrySig=sig;
    var el=$('country');
    var html='<option value="">All countries</option>';
    for(var i=0;i<list.length;i++){
      var c=list[i];
      html+='<option value="'+att(c.iso)+'">'+esc(c.name)+' ('+n(c.n)+')</option>';
    }
    el.innerHTML=html;
  }
  /* A remembered country the pool no longer holds would filter every request
     down to nothing, and the <select> cannot even show it -- the option does
     not exist -- so the page would look unfiltered while returning an empty
     queue forever. Drop it and reload, once. */
  if(cur&&!countryName){
    country='';savePref('country','');
    $('country').value='';
    if(!countryHealed){countryHealed=true;load();}
    return;
  }
  if(cur!=null)$('country').value=cur;
}
var countryHealed=false;
/* A group whose every control is hidden is a heading over nothing: an
   uppercase label and 29px of panel naming a category that offers no choice.
   The flat row it replaced left no trace when its selects were hidden. */
function trimGroups(){
  var gs=document.querySelectorAll('.ngrp');
  for(var i=0;i<gs.length;i++){
    var g=gs[i],row=g.querySelector('.nrow'),live=0;
    if(!row)continue;
    for(var k=0;k<row.children.length;k++)if(!row.children[k].hidden)live++;
    g.hidden=!live;
  }
}
$('country').onchange=function(){var v=this.value;
  savePref('country',v);country=v;page=0;sel=-1;load()};
/* Switching mode does NOT bank the screen, for the same reason the other view
   controls do not: nothing on it has been judged by looking at it. Audit mode
   also hides the controls that mean nothing there -- a country filter over
   crops chosen by verdict, and a Next that would bank annotations as if they
   were fresh work. */
/* guarded: the control is absent on a checkout with no leash store, and an
   unguarded assignment there throws and takes the rest of the script with it */
if($('find')){
  var ft=null;
  $('find').addEventListener('input',function(){
    /* debounced: every keystroke would re-rank the whole pool server-side */
    clearTimeout(ft);
    var v=this.value;
    ft=setTimeout(function(){
      if(v===find)return;
      find=v;savePref('find',find);page=0;sel=-1;load();
    },420);
  });
  $('find').addEventListener('search',function(){
    clearTimeout(ft);find=this.value;savePref('find',find);page=0;sel=-1;load();
  });
}
/* Compact once the top of the page has scrolled away. Guarded because the
   test harness has no IntersectionObserver, and a page that threw here would
   lose every handler bound after it. */
(function(){
  var cue=$('scrollcue');
  if(!cue||typeof IntersectionObserver!=='function')return;
  var at=null,hold=0;
  new IntersectionObserver(function(es){
    var want=!es[0].isIntersecting;
    if(want===at)return;
    /* Hysteresis. Compacting removes height from a sticky header, which moves
       everything below it — and that settling can cross the sentinel again
       and ask for the opposite. Refusing a reversal for a moment turns a
       flutter into one change. */
    /* the observer's own timestamp, not the wall clock: it is what the
       browser measured the crossing at, and it can be driven in a test */
    var now=(typeof es[0].time==='number')?es[0].time:Date.now();
    if(at!==null&&now-hold<260)return;
    at=want;hold=now;
    document.body.classList.toggle('compact',want);
  },{threshold:0}).observe(cue);
})();
if($('narrow'))$('narrow').addEventListener('click',function(){
  /* Inline, not a popover: this page is driven by F/D/L/N with the hands on
     the keyboard, and a floating layer that took focus would fight the work
     it exists to serve. */
  var pan=$('npanel'),open=pan.hidden;
  pan.hidden=!open;
  this.classList.toggle('on',open);
  this.setAttribute('aria-expanded',open?'true':'false');
  savePref('npanel',open?'1':'');
});
/* Delegated, because the chips are rebuilt on every load and listeners bound
   to the old nodes would die with them. */
if($('chips'))$('chips').addEventListener('click',function(e){
  var b=e.target&&e.target.closest&&e.target.closest('.chipx');
  if(!b)return;
  var id=b.getAttribute('data-f'),el=$(id);
  if(!el)return;
  for(var i=0;i<FILTERS.length;i++)if(FILTERS[i].id===id)el.value=FILTERS[i].off;
  /* go through the control's own handler so one filter has one code path */
  if(el.onchange)el.onchange.call(el);
  else{page=0;sel=-1;load();}
});
$('mode').onchange=function(){
  mode=this.value;savePref('mode',mode);page=0;sel=-1;
  document.body.classList.toggle('auditing',mode==='audit');
  load();
};
/* A flip made while this filter is on leaves the tile where it is rather than
   yanking it out from under the pointer -- it carries the changed border, and
   the next load drops it. */
$('verdict').onchange=function(){verdict=this.value;
  savePref('verdict',verdict);page=0;sel=-1;load()};
/* THE HIDDEN INPUT IS THE FILTER. Everything that clears a filter -- the x
   on the chip, a reset -- writes '' here and calls this, and nothing else
   knows the two calendars exist; this is where they are brought back into
   line. One filter, one code path, whether the change arrived from a
   calendar or from a chip being dismissed. */
$('period').onchange=function(){
  var p=String(this.value||'').split('..');
  if($('pfrom'))$('pfrom').value=p[0]||'';
  if($('pto'))$('pto').value=p[1]||'';
  if($('pclr'))$('pclr').hidden=!this.value;
  period=this.value;
  savePref('period',period);page=0;sel=-1;load()};
/* the calendars spell the value, then hand over to the one path above */
function periodSet(){
  var a=$('pfrom'),b=$('pto'),el=$('period');
  el.value=(a.value||b.value)?(a.value+'..'+b.value):'';
  el.onchange.call(el);
}
['pfrom','pto'].forEach(function(id){
  if($(id))$(id).addEventListener('change',periodSet);
});
if($('pclr'))$('pclr').addEventListener('click',function(){
  $('pfrom').value='';$('pto').value='';periodSet();
});
restorePrefs();
load();
__WORKJS__
</script></body></html>"""
# Substituted at import time, so the server and the tests both read a
# finished document -- a placeholder left in REVIEW_HTML would parse as a
# bare identifier and only fail when a button was pressed.
REVIEW_HTML = (REVIEW_HTML
               .replace('__COPY_JS__', COPY_JS)
               # The target strip: one spelling, imported by this file and by
               # audit.py, so the three judging pages cannot drift into three
               # ideas of what "137 of 500" looks like.
               .replace('__DATECSS__', work_strip.DATE_CSS)
               .replace('__WORKCSS__', work_strip.STRIP_CSS)
               .replace('__WORKSTRIP__', work_strip.strip_html('review'))
               .replace('__WORKJS__', work_strip.STRIP_JS))

# ── bulk review page (/audit/review; /review redirects) + sweep control ─────

REVIEW_PAGE = 50

# ── near-duplicate collapse ─────────────────────────────────────────────────
# Mapillary ships images in SEQUENCES: consecutive frames from one camera pass,
# seconds apart, same animal, same street. Measured on a live 3,012-crop pool:
# 884 crops (29%) were a repeat of a sequence already in the queue, one
# sequence contributing 54 frames. Judging those one at a time is the same
# decision over and over.
#
# Perceptual hashing is not enough on its own -- at Hamming <= 6 it caught 59
# of those 884, because the camera moves between frames. The sequence id is
# the ground truth for "same pass", so it leads and dHash is the safety net
# for crops whose sequence cannot be resolved.
#
# The lookup costs ~41 s over the ground_animals parquets, far too slow for a
# request, so it is cached to disk and refreshed on a background thread.
SEQ_CACHE = os.path.join(OUT, 'sequence_cache.json')
# A Mapillary "sequence" is a whole recording session, not one animal. Measured
# on the live pool: 41% of the sequences being collapsed spanned more than a
# minute and one spanned 87 minutes, so collapsing a whole sequence was hiding
# genuinely different dogs -- 692 crops hidden where only 451 are repeats.
# Frames of the SAME animal on one pass are seconds apart, so only collapse
# within this window.
SEQ_WINDOW_S = 30.0
_seq_lock = threading.Lock()
_seq = None            # image_id -> sequence
_seq_busy = False
_dhash_cache = {}      # crop name -> 64-bit dHash
# Bounded: the sweep writes ~4 crops/s for days. Sized for who hashes now --
# the whole review pool (retention 3000) plus every crop both ledgers have
# judged, which is ~1800 and grows with each flag. It used to be a handful of
# sequence-less crops, so 8000 was generous; at ~4800 per request it was close
# enough to the ceiling that ordinary sweep churn would trip the wipe every
# few minutes and re-read every one of them from disk.
DHASH_MAX = 24000


def _epoch(v):
    """captured_at -> unix seconds. Mapillary ships ms ints or ISO strings."""
    if v is None:
        return None
    try:
        return float(v) / 1000.0
    except (TypeError, ValueError):
        pass
    try:
        import datetime as _dt
        return _dt.datetime.fromisoformat(
            str(v).replace('Z', '+00:00')).timestamp()
    except Exception:
        return None


def _seq_of(entry):
    """(sequence, captured_at) from a cache entry, tolerating the old format
    where the value was a bare sequence string."""
    if isinstance(entry, list) and entry:
        return entry[0], (entry[1] if len(entry) > 1 else None)
    if isinstance(entry, str) and entry:
        return entry, None
    return '', None


def _seq_map():
    """image_id -> sequence, loaded once from disk. Under ``_seq_lock``."""
    global _seq
    if _seq is None:
        try:
            with open(SEQ_CACHE) as f:
                _seq = json.load(f)
        except (OSError, ValueError):
            _seq = {}
    return _seq


def _resolve_sequences(ids, db):
    """Fill the cache for ``ids`` from the ground_animals parquets."""
    if not ids:
        return 0
    con = duckdb.connect(db, read_only=True)
    try:
        paths = [r[0] for r in con.execute(
            "SELECT path FROM files WHERE path LIKE '%ground_animals%'"
        ).fetchall()]
        if not paths:
            return 0
        con.execute('CREATE TEMP TABLE want(image_id VARCHAR)')
        con.executemany('INSERT INTO want VALUES (?)', [(i,) for i in ids])
        src = ('read_parquet([' +
               ','.join("'" + p.replace("'", "''") + "'" for p in paths) + '])')
        rows = con.execute(
            'SELECT CAST(p.image_id AS VARCHAR), CAST(p.sequence AS VARCHAR), '
            'CAST(p.captured_at AS VARCHAR) '
            f'FROM {src} p JOIN want w ON CAST(p.image_id AS VARCHAR)='
            'w.image_id').fetchall()
    finally:
        con.close()
    with _seq_lock:
        m = _seq_map()
        for i, sq, cap in rows:
            if sq:
                m[str(i)] = [str(sq), _epoch(cap)]
        # ids with no row are recorded as '' so they are not re-queried forever
        for i in ids:
            m.setdefault(str(i), '')
        # Prune. The sweep writes ~4 crops/s, so an unbounded map would reach
        # ~2.4M entries (~145 MB of JSON, re-serialised on every resolve and
        # held in RAM) over the rest of the run. Only ids still in the rolling
        # crop pool, or already judged, can ever be consulted again.
        try:
            live = {mm.group(2) for mm in
                    (_CROP_RE.match(n) for n in os.listdir(CROPS)) if mm}
        except OSError:
            live = set()
        with _flag_lock:
            live |= _all_flagged_ids()
        with _seen_lock:
            live |= set(_seen_ids())
        if live:
            for k in [k for k in m if k not in live]:
                del m[k]
        try:
            os.makedirs(os.path.dirname(SEQ_CACHE), exist_ok=True)
            tmp = SEQ_CACHE + '.part'
            with open(tmp, 'w') as f:
                json.dump(m, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, SEQ_CACHE)
        except OSError:
            pass
    return len(rows)


def warm_sequences(db, ids):
    """Kick off a background resolve for ids we have never looked up.

    Never blocks the request: until it lands those crops simply stay visible,
    which is the safe direction to fail -- showing a crop twice costs a click,
    hiding one loses a judgement.
    """
    global _seq_busy
    with _seq_lock:
        known = set(_seq_map())
        missing = [i for i in ids if i not in known]
        if not missing or _seq_busy:
            return 0
        _seq_busy = True

    def work():
        global _seq_busy
        try:
            _resolve_sequences(missing, db)
        except Exception as e:
            sys.stderr.write('sequence resolve failed: %s\n' % e)
        finally:
            _seq_busy = False

    threading.Thread(target=work, daemon=True).start()
    return len(missing)


# Visual-duplicate collapse: the Hamming distance between two 64-bit dHashes
# at which they are the same picture. 0 is exact-match only; -1 turns it off.
#
# 0 because it was measured, twice. Every duplicate pair that survived the
# sequence collapse sat at distance 0 -- the same photo reached through two
# different Mapillary sequences -- and nothing sat between 1 and 5. The two
# pairs that turned up at distance 6 were BOTH wrong on sight: a blue-toned
# dog matched to a person sitting on the ground, and a small pale crop matched
# to a dark silhouette. These crops are small, blurry and low-contrast, which
# is where a 64-bit perceptual hash is weakest, so the tolerance that looks
# generous is the one that hides a crop nobody has judged.
DUP_BITS = cfg_int('review_dup_bits', 0, env='REVIEW_DUP_BITS')
def _dup_bands(h, nb):
    """`nb` slices of a 64-bit hash, tagged by position, as evenly as they cut.

    Two hashes differing in at most nb-1 bits cannot differ in ALL nb bands, so
    sharing no band proves they are further apart than the tolerance. That turns
    the comparison from every-crop-against-every-crop into nb dict lookups --
    the difference between ~9 million popcounts per request and a few hundred.

    The band count is derived from the tolerance rather than fixed, because a
    fixed one is a trap: with 8 bands the guarantee holds only to 7 bits, and a
    tolerance of 8 or 10 set in config would have quietly started missing real
    pairs -- measured at 3 and 12 misses per 400 -- with nothing to show for it.
    """
    out, lo = [], 0
    for i in range(nb):
        hi = 64 * (i + 1) // nb
        out.append((i, (h >> lo) & ((1 << (hi - lo)) - 1)))
        lo = hi
    return out


class DupIndex:
    """Hashes seen so far, searchable by near-equality."""

    def __init__(self, bits=None):
        self.bits = DUP_BITS if bits is None else bits
        # one more band than the tolerance: see _dup_bands
        self.nb = max(1, min(64, self.bits + 1))
        self.bands = {}
        self.exact = set()

    def hit(self, h):
        """Is a hash within `bits` of this one already in the index?"""
        if h is None or self.bits < 0:
            return False
        if self.bits == 0:
            return h in self.exact       # the default: no popcount needed
        seen = set()
        for key in _dup_bands(h, self.nb):
            for other in self.bands.get(key, ()):
                if other in seen:
                    continue
                seen.add(other)
                if bin(h ^ other).count('1') <= self.bits:
                    return True
        return False

    def add(self, h):
        if h is None or self.bits < 0:
            return
        if self.bits == 0:
            self.exact.add(h)
            return
        for key in _dup_bands(h, self.nb):
            self.bands.setdefault(key, []).append(h)


_JUDGED_DUPS = {'at': None, 'index': None}


def judged_dup_index():
    """A DupIndex over the crop copies both flag ledgers keep.

    The sequence collapse already stops a judged crop's own siblings coming
    back; this is the same guarantee for the case it cannot see -- the same
    photo reached through a different sequence. That case is the one that put
    near-identical crops on both sides of a verdict.

    Rebuilt when either ledger's crop directory changes, which is once per
    flag, and the hashes themselves are cached by name.
    """
    dirs = [os.path.join(HN_DIR, 'crops'), os.path.join(HP_DIR, 'crops')]
    try:
        stamp = tuple(os.stat(d).st_mtime_ns if os.path.isdir(d) else 0
                      for d in dirs)
    except OSError:
        stamp = None
    if _JUDGED_DUPS['at'] == stamp and _JUDGED_DUPS['index'] is not None:
        return _JUDGED_DUPS['index']
    idx = DupIndex()
    if DUP_BITS >= 0:
        for d in dirs:
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for nm in names:
                if nm.lower().endswith('.jpg'):
                    idx.add(_dhash(os.path.join(d, nm), 'judged/' + nm))
    _JUDGED_DUPS.update(at=stamp, index=idx)
    return idx


def _dhash(path, name):
    """64-bit difference hash, cached by crop name (crops are immutable)."""
    if name in _dhash_cache:
        return _dhash_cache[name]
    try:
        from PIL import Image
        im = Image.open(path).convert('L').resize((9, 8), Image.BILINEAR)
        px = list(im.getdata())
        bits = 0
        for r in range(8):
            row = px[r * 9:(r + 1) * 9]
            for c in range(8):
                bits = (bits << 1) | (1 if row[c] < row[c + 1] else 0)
    except Exception:
        bits = None
    if len(_dhash_cache) >= DHASH_MAX:
        # Drop the oldest half rather than everything. A full wipe made the
        # next request re-read every crop it had just hashed; keeping the
        # newer half means the working set survives its own overflow.
        # pop, not del: two review requests are two threads, both can take
        # the same snapshot, and the second del would raise KeyError on a key
        # the first already removed. dict.clear() was idempotent and this
        # replaced it, so the property has to be put back deliberately.
        for k in list(_dhash_cache)[:len(_dhash_cache) // 2]:
            _dhash_cache.pop(k, None)
    _dhash_cache[name] = bits
    return bits

# ── best model per Comet project ────────────────────────────────────────────
BEST_MODELS = os.path.join(REPO, 'data', 'best_models.json')


def best_models():
    """The hand-curated best-model-per-project file, or {} if absent."""
    try:
        with open(BEST_MODELS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# What each metric KEY actually claims, in the operator's language.
# The keys are precise and unreadable -- acceptance_rejected_at_full_dog_recall
# is the number a promotion turns on, and nothing about the name says so. The
# first field is the plain-English claim used as the headline label; the second
# is the hover text, which says what the number measures AND on what population,
# because this project has twice promoted a model on a figure that turned out to
# be measured on training data.
METRIC_GLOSSARY = {
    # The HARVEST collects ground animals; the DETECTOR is one class -- dog.
    # train-30 and dogdet_v2 both train single_cls on a set whose only name is
    # "target", so a detector metric is a statement about dogs, and calling it
    # "ground animals" credited the model with a job it was never given.
    'recall': (
        'dogs found',
        'Share of real dogs the detector finds. The expensive error: the '
        'sweep runs once, so anything missed here is gone for good.', 'tuning split'),
    'precision': (
        'detections that were dogs',
        'Share of the detector\'s boxes that are really dogs. Cheap to get '
        'wrong -- the gate downstream and the review page both filter these.', 'tuning split'),
    'mAP50': (
        'box quality, loose overlap',
        'Mean average precision at 50% box overlap. Rewards finding the dog; '
        'forgiving about exactly where the box sits.', 'tuning split'),
    'mAP50-95': (
        'box quality, strict overlap',
        'Mean average precision averaged over overlap thresholds 50-95%. '
        'Punishes sloppy boxes, so it tracks crop quality for the classifiers.', 'tuning split'),
    'accuracy_top1': (
        'plain accuracy',
        'Share of crops classified correctly at threshold 0.5. NOT what a gate '
        'is promoted on: on a dog-heavy split, always answering "dog" already '
        'scores high.', 'tuning split'),
    'roc_auc_val': (
        'separation on the tuning split',
        'Ranking quality on the val split. That split drives early stopping, so '
        'it is a tuning set, not an independent one.', 'tuning split'),
    'acceptance_roc_auc': (
        'separation, unseen data',
        'Ranking quality on crops reserved before the dataset was split -- never '
        'trained on, never early-stopped on.', 'reserved crops'),
    'acceptance_rejected_at_full_dog_recall': (
        'false positives removed, at zero dog loss',
        'The promotion number. Share of real detector mistakes the gate discards '
        'at the strictest threshold that still keeps every dog in the val set. '
        'Measured on reserved crops the model has never seen.', 'reserved crops'),
    'acceptance_rejected_at_t0.5': (
        'false positives removed, at 0.5',
        'Same reserved crops, but at the default threshold -- which costs a few '
        'real dogs. Higher than the headline for that reason.', 'reserved crops'),
    'balanced_accuracy_acceptance': (
        'accuracy, both classes weighted equally',
        'Mean of the two class recalls on reserved crops. The headline here '
        'because leashed and unleashed cost the same to get wrong, so plain '
        'accuracy would just reward leaning on the bigger class.', 'reserved crops'),
    'roc_auc_acceptance': (
        'separation, unseen data',
        'Ranking quality on the 312 reserved image_ids, held out before the '
        'split.', 'reserved crops'),
    'recall_leashed_acceptance': (
        'leashed dogs caught',
        'Share of leashed dogs called leashed, on reserved crops.', 'reserved crops'),
    'recall_unleashed_acceptance': (
        'unleashed dogs caught',
        'Share of unleashed dogs called unleashed, on reserved crops.', 'reserved crops'),
    'balanced_accuracy_val': (
        'balanced accuracy, tuning split',
        'Same measure on the val split, which drove early stopping -- expect it '
        'to flatter the model relative to the reserved number.', 'tuning split'),
    'accuracy_top1_val': (
        'plain accuracy, tuning split',
        'Top-1 on the val split. Listed for continuity with older runs; not '
        'what this model was promoted on.', 'tuning split'),
    'roc_auc_as_split': (
        'separation, as originally split',
        'Ranking quality on the split as shipped -- which leaked, so this '
        'number is inflated.', 'leaked split'),
    'roc_auc_sequence_clean': (
        'separation, leak removed',
        'Ranking quality after dropping val images that share a Mapillary '
        'sequence with training. The honest version of the number above it.', 'leak removed'),
    'balanced_accuracy_sequence_clean': (
        'balanced accuracy, leak removed',
        'Both class recalls averaged, after removing val images that share a '
        'sequence with training.', 'leak removed'),
    'sweep_fp_rejected_at_t0.5_heldout': (
        'false positives removed, at 0.5',
        'Share of real detector mistakes discarded at threshold 0.5, on flagged '
        'crops this model did not train on.', 'held-out flags'),
    'sweep_fp_rejected_at_full_dog_recall': (
        'false positives removed, at zero dog loss',
        'Share discarded at the strictest threshold that keeps every val dog.', 'held-out flags'),
    # The frozen test sets (data/dogbin_test_v1.json, data/leash_test_v1.json):
    # human audit verdicts on detector-box crops, sequence-disjoint, held out
    # of every compared model's training. Since 2026-11-15 promotions are
    # decided on these, at threshold 0.5, unweighted.
    'test_v1_balanced_accuracy_t0.5': (
        'accuracy on the test set, both classes weighted equally',
        'The promotion number. Mean of the two class recalls at threshold 0.5 '
        'on the frozen test set: human audit verdicts on the crop production '
        'cuts, held out of every compared model\'s training and split by '
        'Mapillary sequence.', 'frozen test set'),
    'test_v1_dog_recall_t0.5': (
        'dogs kept',
        'Share of real dogs the gate passes at 0.5, on the frozen test set. A '
        'dog lost here never reaches the leash classifier.', 'frozen test set'),
    'test_v1_notdog_reject_t0.5': (
        'non-dogs removed',
        'Share of detector boxes on things that are not dogs that the gate '
        'discards at 0.5, on the frozen test set.', 'frozen test set'),
    'test_v1_roc_auc': (
        'separation on the test set',
        'Ranking quality on the frozen test set, independent of any '
        'threshold.', 'frozen test set'),
    'test_v1_leashed_recall_t0.5': (
        'leashed dogs caught',
        'Share of leashed dogs called leashed at 0.5, on the frozen test '
        'set.', 'frozen test set'),
    'test_v1_unleashed_recall_t0.5': (
        'unleashed dogs caught',
        'Share of unleashed dogs called unleashed at 0.5, on the frozen test '
        'set.', 'frozen test set'),
    'acceptance_rejected_at_t0.9': (
        'false positives removed, at 0.9',
        'Reserved crops again, at a strict threshold: a crop counts as a dog '
        'only when the gate is 90% sure.', 'reserved crops'),
    'acceptance_rejected_at_t0.5_sequence_clean': (
        'false positives removed, at 0.5, leak removed',
        'The 0.5 rate after dropping reserved crops that share a Mapillary '
        'sequence with this model\'s training data.', 'reserved crops'),
    'val_accuracy_top1': (
        'plain accuracy, tuning split',
        'Top-1 on the val split that drove early stopping and checkpoint '
        'choice. Shown for reference; not what the model was promoted on.',
        'tuning split'),
    'fn_audit_clean_weighted_dog_recall_t0.5': (
        'dogs kept, audit verdicts',
        'Dog recall at 0.5 on the false-negative audit\'s human verdicts, '
        'clean of the compared models\' training images and sequences, '
        'weighted to the gen-1 box population.', 'audit verdicts'),
    'fn_audit_clean_weighted_notdog_reject_t0.5': (
        'non-dogs removed, audit verdicts',
        'Not-dog rejection at 0.5 on the same clean, population-weighted '
        'audit verdicts.', 'audit verdicts'),
    'fn_audit_clean_weighted_roc_auc': (
        'separation, audit verdicts',
        'Ranking quality on the same clean, population-weighted audit '
        'verdicts.', 'audit verdicts'),
}


def metric_meaning(key):
    """(label, hover text, population). Unknown keys degrade to the raw name
    rather than inventing an explanation."""
    hit = METRIC_GLOSSARY.get(key)
    if hit:
        return hit
    return (key.replace('_', ' '), '', '')


# ── training tracker ────────────────────────────────────────────────────────
# The runs live in the OTHER repo (dogs_detection), so the root is
# configuration with no sensible default -- unset, the section says so instead
# of guessing.
def training_root():
    """Resolved per call, so repointing the config reaches a running server."""
    return cfg('training_root', '', env='TRAINING_ROOT')


# A training writes at most one epoch every few minutes, so a 20s window is
# fresh enough and stops a page full of assets re-walking every run directory.
# Deliberately NOT lru_cache: that is exactly what froze the reserved-crop
# count and the dataset path against a config the user had already changed.
_TRK = {'at': 0.0, 'root': None, 'runs': [], 'error': None,
        'hidden': 0}
TRK_TTL = 20


def hidden_projects():
    """Project names the panel should not list, from `training_hide_projects`.

    A folder that once held work and no longer represents a live project is
    still on disk, and nothing in the run files marks it dead -- so which ones
    to retire is a judgement, and judgements belong in config rather than in a
    constant shipped to everyone who clones this.
    """
    return {x.lower() for x in
            cfg_list('training_hide_projects', env='TRAINING_HIDE_PROJECTS')}


def training_runs():
    root = training_root()
    now = time.time()
    if _TRK['root'] == root and now - _TRK['at'] < TRK_TTL:
        return _TRK['runs']
    runs, err, n_hidden = [], None, 0
    if root:
        try:
            import training_tracker
            runs = training_tracker.collect(root, registry=best_models())
            hide = hidden_projects()
            if hide:
                keep = [r for r in runs if r['project'].lower() not in hide]
                n_hidden = len(runs) - len(keep)
                runs = keep
        except Exception as e:
            # swallowing this printed "no runs found", which is a different
            # fact and sends the reader to check the wrong thing
            err = f'{type(e).__name__}: {e}'
    _TRK.update(at=now, root=root, runs=runs, error=err,
                hidden=n_hidden)
    return runs


# Validated on the dark panels (#1b2027 and #21262d): lightness band, chroma
# floor, CVD adjacent separation (dE 21.8 protan / 22.6 tritan), normal-vision
# floor (23.3) and contrast all pass. The dashboard's own --acc (#e8a645) sits
# at OKLCH L 0.77, outside the dark band, so it stays an INK accent and never
# becomes a chart mark.
TRK_A, TRK_B = '#c2872e', '#5b93cf'
TRK_STATUS = {
    'running': ('running', 'live', '&#9679;'),
    'early_stopped': ('early-stopped', 'ok', '&#10003;'),
    'completed': ('ran to last epoch', 'ok', '&#10003;'),
    'interrupted': ('interrupted', 'halt', '&#9632;'),
    'never_started': ('no epoch finished', 'idle', '&#8212;'),
}


def _t(hint):
    return f' title="{esc_html(hint)}"' if hint else ''


def _int(v):
    """args.yaml numbers arrive as floats; "imgsz 1280.0" reads as a typo."""
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return '?'


def _hms(sec):
    if not sec or sec < 0:
        return '--'
    sec = int(sec)
    if sec < 60:
        # a 35s epoch printed as "0m", which reads as a broken clock
        return f'{sec}s'
    if sec < 3600:
        return f'{sec // 60}m'
    if sec < 86400:
        return f'{sec // 3600}h {(sec % 3600) // 60:02d}m'
    return f'{sec // 86400}d {(sec % 86400) // 3600}h'


def _pts(vals, x0, y0, w, h, lo, hi):
    n = len(vals)
    span = (hi - lo) or 1.0
    out = []
    for i, v in enumerate(vals):
        if v is None or v != v or v in (float('inf'), float('-inf')):
            continue
        x = x0 + (w * (i / (n - 1)) if n > 1 else w / 2)
        out.append((x, y0 + h - h * ((v - lo) / span), i, v))
    return out


def _path(pts):
    return ' '.join(('M' if k == 0 else 'L') + f'{x:.1f} {y:.1f}'
                    for k, (x, y, _, _) in enumerate(pts))


def _nice(lo, hi):
    """A padded range that never collapses to zero height on a flat series.

    The padding is not allowed to push a non-negative quantity below zero: a
    loss axis labelled "-0.00" invites the reader to look for a negative loss.
    """
    if hi - lo < 1e-9:
        out = (lo - max(abs(lo) * 0.05, 0.01), hi + max(abs(hi) * 0.05, 0.01))
    else:
        pad = (hi - lo) * 0.08
        out = (lo - pad, hi + pad)
    return (max(0.0, out[0]) if lo >= 0 else out[0], out[1])


def _chart(cid, run, metric, series, marks=(), fmt='.3f'):
    """One line chart as inline SVG plus the JSON its hover layer reads.

    series: [{name, values, color, dim}] -- dim renders as context gray, which
    is the emphasis form: the run being read is in colour, its predecessors
    are the grey it is being compared against.
    """
    title = f'{run} — {metric}'
    W, H = 780, 250
    L, R, T, B = 46, 16, 14, 26
    w, h = W - L - R, H - T - B
    live = [v for s in series for v in s['values'] if v is not None]
    if not live:
        return '<div class="tempty">no epochs recorded yet</div>'
    lo, hi = _nice(min(live), max(live))
    n = max((len(s['values']) for s in series), default=1)

    grid, ticks = [], []
    for k in range(4):
        y = T + h - h * (k / 3)
        grid.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L + w}" y2="{y:.1f}"/>')
        ticks.append(f'<text x="{L - 7}" y="{y + 3.5:.1f}" text-anchor="end">'
                     f'{lo + (hi - lo) * k / 3:{fmt}}</text>')
    for k, e in ((0, 1), (1, n)):
        x = L + (w * ((e - 1) / (n - 1)) if n > 1 else w / 2)
        ticks.append(f'<text x="{x:.1f}" y="{T + h + 16}" '
                     f'text-anchor="{"start" if k == 0 else "end"}">{e}</text>')

    body, keyed = [], []
    for s in series:
        p = _pts(s['values'], L, T, w, h, lo, hi)
        if not p:
            continue
        if s.get('dim'):
            body.append(f'<path class="ctx" d="{_path(p)}"/>')
        elif len(p) == 1:
            # a one-point path paints nothing; a successful 1-epoch run would
            # render as an empty plot, which is what "no data" looks like
            body.append(f'<circle class="mk" cx="{p[0][0]:.1f}" '
                        f'cy="{p[0][1]:.1f}" r="4" '
                        f'style="fill:{s["color"]}"/>')
        else:
            body.append(f'<path class="ln" d="{_path(p)}" '
                        f'style="stroke:{s["color"]}"/>')
            keyed.append({'name': s['name'], 'color': s['color'],
                          'values': [None if v is None or v != v
                                     or v in (float('inf'), float('-inf'))
                                     else round(v, 6) for v in s['values']]})
    for m in marks:
        p = _pts([m['v'] if i == m['i'] else None for i in range(n)],
                 L, T, w, h, lo, hi)
        if not p:
            continue
        x, y = p[0][0], p[0][1]
        end = x > L + w * 0.7
        body.append(
            f'<circle class="mk" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
            f'<text class="mklab" x="{x + (-11 if end else 11):.1f}" '
            f'y="{y + 4:.1f}" text-anchor="{"end" if end else "start"}">'
            f'{esc_html(m["label"])}</text>')

    legend = ''
    if len(keyed) > 1:
        legend = '<span class="tleg">' + ''.join(
            f'<span><i style="background:{s["color"]}"></i>'
            f'{esc_html(s["name"])}</span>' for s in keyed) + '</span>'
    # No rotated y-axis label: the caption already names the quantity, and
    # the rotated text landed on top of the tick values.
    axis = ''
    # allow_nan=False would raise; the point is to emit valid JSON, so
    # non-finite values become null -- the same thing a missing epoch is.
    data = json.dumps({'x0': L, 'w': w, 'n': n, 'top': T, 'h': h,
                       'series': keyed}, allow_nan=False)
    return (f'<figure class="tfig" data-chart="{esc_html(data)}">'
            f'<figcaption><b class="tmetric">{esc_html(metric)}</b>'
            f'<span class="trun">{esc_html(run)}</span>{legend}</figcaption>'
            f'<svg class="tsvg" viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{esc_html(title)}">'
            f'<g class="grid">{"".join(grid)}</g>'
            f'<g class="tick">{"".join(ticks)}</g>{axis}{"".join(body)}'
            f'<line class="cross" x1="0" y1="{T}" x2="0" y2="{T + h}"/>'
            f'<rect class="hit" x="{L}" y="{T}" width="{w}" height="{h}"/>'
            f'</svg><div class="ttip" hidden></div></figure>')


TRK_LATEST, TRK_PEAK = '#c2872e', '#5b93cf'


def _metric_card(m, label, hover):
    """One metric: what it just did, against the best it has ever done.

    The peak is drawn as a RULE ACROSS THE TRACE at its own height, and the
    latest point sits below it by exactly the shortfall -- so the gap is a
    distance rather than a second number to subtract. When the run is at its
    peak the point lands on the rule and the card resolves to one value, which
    is the state worth recognising at a glance.
    """
    vals = [v for v in m['series'] if v is not None]
    if not vals:
        return ''
    lo, hi = min(vals), m['peak']
    span = (hi - lo) or max(abs(hi) * 0.08, 1e-6)
    # RIGHT is inset by the marker radius: the current point is the whole
    # subject of the card and it was being clipped in half by the viewBox edge.
    W, H, PAD, RIGHT = 232.0, 44.0, 6.0, 6.0
    n = len(m['series'])

    def xy(i, v):
        x = ((W - RIGHT) * (i / (n - 1))) if n > 1 else (W - RIGHT) / 2
        return (x, PAD + (H - 2 * PAD) * (1 - (v - lo) / span))

    pts = [xy(i, v) for i, v in enumerate(m['series']) if v is not None]
    trace = ' '.join(('M' if k == 0 else 'L') + f'{x:.1f} {y:.1f}'
                     for k, (x, y) in enumerate(pts))
    py = xy(m['peak_index'], m['peak'])[1]
    lx, ly = xy(len(m['series']) - 1, m['latest'])
    at_peak = (m['peak'] - m['latest']) <= 1e-9
    spark = (
        f'<svg class="mspk" viewBox="0 0 {W:.0f} {H:.0f}" '
        f'preserveAspectRatio="none" aria-hidden="true">'
        # the rule: the benchmark, drawn where the benchmark actually is
        f'<line class="pk" x1="0" y1="{py:.1f}" x2="{W:.0f}" y2="{py:.1f}"/>'
        + (f'<line class="gap" x1="{lx:.1f}" y1="{py:.1f}" '
           f'x2="{lx:.1f}" y2="{ly:.1f}"/>' if not at_peak else '')
        + (f'<path class="tr" d="{trace}"/>' if len(pts) > 1 else '')
        + f'<circle class="pkd" cx="{xy(m["peak_index"], m["peak"])[0]:.1f}" '
          f'cy="{py:.1f}" r="2.6"/>'
          f'<circle class="now" cx="{lx:.1f}" cy="{ly:.1f}" r="3.4"/>'
          f'</svg>')
    # The two numbers separate by POSITION as well as by colour: the peak sits
    # on the label line, where a reference belongs, and the working value gets
    # the card to itself.
    return (
        f'<div class="mcard"{_t(hover)}>'
        f'<div class="mhead"><span class="mlab">{esc_html(label)}</span>'
        f'<span class="mpv">{m["peak"]:.4f}'
        f'<em>peak @{m["peak_epoch"]}</em></span></div>'
        f'<div class="mnow">{m["latest"]:.4f}</div>'
        f'<div class="mgap">'
        + ('at its peak' if at_peak else
           f'{m["peak"] - m["latest"]:.4f} below peak')
        + f'</div>{spark}</div>')


def _live_card(r):
    """The card that answers "how long until this stops?".

    Early stopping fires on epochs since the BEST epoch, never on epochs
    elapsed -- so that ratio is the meter and everything else is context.
    """
    ep, tot = r['epochs_done'], r['epochs_planned']
    pat, since, sec = r['patience'], r['since_best'], r['secs_per_epoch']
    tiles = []

    def tile(v, k, hint=''):
        tiles.append(f'<div class="ttile"{_t(hint)}><b>{v}</b>'
                     f'<span>{k}</span></div>')

    if not ep:
        tile('&mdash;', 'no epoch finished yet',
             'results.csv gets a row only when an epoch completes. Until then '
             'the run is loading its dataset or is inside epoch 1.')
        if r.get('started'):
            tile(_hms(time.time() - r['started']), 'running for')
        if tot:
            tile(str(tot), 'epochs planned')
        if pat:
            tile(str(pat), 'patience',
                 'Epochs without an improvement that end the run.')
    else:
        tile(f'{ep}<em>/{tot or "?"}</em>', 'epoch',
             'Epochs finished, out of the epochs= this run was started with.')
        if r['best_epoch']:
            tile(f'@{r["best_epoch"]}', 'best epoch',
                 'The epoch early stopping is measuring from -- the peak of '
                 'the fitness this run is scored on, which is not necessarily '
                 'the peak of any single metric beside it.')
        if sec:
            tile(_hms(sec), 'per epoch',
                 'Mean over the last 10 epochs, so a slowdown shows instead '
                 'of being averaged away.')

    # ── what the LATEST epoch reported ─────────────────────────────────
    # The tiles above answer "when does this stop". These answer "is it any
    # good yet", which is the other question asked mid-run. Every value is
    # from the newest epoch; the peak is shown beside it because on a metric
    # that is still climbing the two are the same number and on one that has
    # turned over they are not.
    # Two limits end this run and they are not the same race. The epoch
    # budget is fixed and visible from the start; patience moves -- it resets
    # to zero on every improvement -- and on these runs it is almost always
    # the one that fires. Showing only one of them answered half the question.
    def _meter(label, val, limit, foot, hint):
        return (f'<div class="tmeter"{_t(hint)}>'
                f'<div class="tmhead"><span>{label}</span>'
                f'<b>{val}<em>&thinsp;/&thinsp;{limit}</em></b></div>'
                f'<div class="tmtrack"><i style="width:'
                f'{min(1.0, val / limit) * 100:.1f}%"></i></div>'
                f'<div class="tmfoot">{foot}</div></div>')

    meters = []
    if tot and ep:
        left_ep = max(0, tot - ep)
        meters.append(_meter(
            'epochs run', ep, tot,
            f'{left_ep} left in the budget'
            + (f' &middot; about {_hms(left_ep * sec)} away' if sec else ''),
            'The epochs= this run was started with. Reaching it is one of the '
            'two ways the run can end, and usually the slower one.'))
    if pat and since is not None:
        left_pat = max(0, pat - since)
        meters.append(_meter(
            'epochs since the best', since, pat,
            f'{left_pat} more without an improvement and the run stops'
            + (f' &middot; about {_hms(left_pat * sec)} away' if sec else ''),
            'Ultralytics stops the run when this reaches patience. It resets '
            'to zero every time the metric improves, so this bar can go '
            'backwards while the one beside it only ever fills.'))

    meter = ''
    if meters:
        # which limit is actually nearer, said once rather than left to be
        # worked out from two bars
        note = ''
        if tot and ep and pat and since is not None:
            a_left, b_left = max(0, tot - ep), max(0, pat - since)
            note = (f'<div class="tmnote">'
                    + ('patience is nearer -- expect the run to early-stop'
                       if b_left < a_left else
                       'the epoch budget is nearer -- expect the run to use '
                       'all of it' if a_left < b_left else
                       'both limits are the same distance away')
                    + '</div>')
        meter = f'<div class="tmeters">{"".join(meters)}</div>{note}'

    return (f'<div class="tlive">'
            f'<div class="tlhead"><span class="bdg live">running</span>'
            f'<b>{esc_html(r["project"])}/{esc_html(r["name"])}</b>'
            f'<span class="tsub">{esc_html(r.get("model") or "")} &middot; '
            f'imgsz {_int(r.get("imgsz"))} &middot; '
            f'batch {_int(r.get("batch"))}'
            + (' &middot; one class' if r.get('single_cls') else '')
            + f' &middot; pid {r["pid"]}</span></div>'
            f'<div class="ttiles">{"".join(tiles)}</div>'
            + _metric_row(r)
            + f'{meter}</div>')


# A run that finished, on its own terms. early_stopped IS a completion --
# patience firing is how these runs are meant to end. 'interrupted' (killed
# before either patience or the epoch budget) and 'never_started' are not
# results, and putting them in the history invites comparing a killed run's
# best epoch against a finished one's.
REAL = ('running', 'early_stopped', 'completed')
TRK_PAGE = 8
# A run that finished one epoch is a smoke test, not a result: it "ran to last
# epoch" only because its budget WAS one epoch. Two of them sat in the history
# beside 300-epoch runs with a best epoch of 1 and a metric nobody should
# compare against anything.
TRK_MIN_EPOCHS_DEFAULT = 2


def min_epochs():
    return max(0, cfg_int('training_min_epochs', TRK_MIN_EPOCHS_DEFAULT,
                          env='TRAINING_MIN_EPOCHS'))


def is_real_run(r, floor):
    """Whether a run belongs in the history.

    A LIVE run always does, whatever its epoch count -- it is on epoch 1 for a
    while, and hiding the thing the section exists to watch would be the worst
    possible reading of "too short to matter".
    """
    if r['status'] == 'running':
        return True
    return r['status'] in REAL and (r['epochs_done'] or 0) >= floor


def best_per_project(runs):
    """{project: run name} -- the highest deciding metric in each project.

    Only runs of the SAME task are compared, because mAP50-95 and top-1
    accuracy are not the same axis. Ties keep the earlier row, matching how
    ultralytics breaks a fitness tie.

    This is a measurement over what is on disk, and it can disagree with the
    registry's `best` -- which is worth seeing rather than hiding. The registry
    records what was PROMOTED, on reserved data and after a human looked; this
    column records what merely scored highest on each run's own validation
    split. When they differ, the promoted one is usually still right.
    """
    top = {}
    for r in runs:
        v = r.get('best_headline')
        if v is None or not r.get('task'):
            continue
        key = (r['project'], r['task'])
        if key not in top or v > top[key][0]:
            top[key] = (v, r['name'])
    # one winner per project: if a project somehow holds two tasks, the
    # higher number would be meaningless across them, so keep them separate
    out = {}
    for (proj, _task), (v, name) in top.items():
        if proj not in out or v > out[proj][0]:
            out[proj] = (v, name)
    return {p: n for p, (_v, n) in out.items()}


def _history(runs):
    """Finished runs as a table -- also the non-hover route to every value."""
    top = best_per_project(runs)
    urls = comet_urls()
    body = []
    for r in runs:
        lab, cls, gly = TRK_STATUS.get(r['status'], (r['status'], 'idle', ''))
        best = ('&mdash;' if r['best_headline'] is None
                else f'{r["best_headline"]:.4f}')
        prom = ''
        if r.get('promoted'):
            p = r['promoted']
            prom = ('<span class="bdg live">in production</span>'
                    if p.get('deployed') else
                    '<span class="bdg ok">promoted</span>'
                    if not p.get('candidate') else
                    '<span class="tcand">candidate</span>')
        # results.csv already carries cumulative seconds; multiplying a
        # 10-epoch rate by the epoch count invents a number that disagrees
        # with it whenever the rate changed.
        dur = _hms(r.get('wall_clock_s')) if r.get('wall_clock_s') else '&mdash;'
        star = ''
        if top.get(r['project']) == r['name']:
            star = (f'<span class="bstar"'
                    + _t(f'Highest {r.get("headline_label") or "metric"} among '
                         f'this project\'s runs, on each run\'s own '
                         f'validation split. Not the same claim as the '
                         f'registry column, which records what was promoted, '
                         f'on reserved data.')
                    + '>&#9733; best</span>')
        # Comet holds everything this table does not: the loss curves as
        # logged, the parameters, the assets. A link only where the
        # experiment key is actually known -- see comet_urls().
        u = urls.get(run_key(r).lower())
        cmt = (f'<a class="tcmt" href="{esc_html(u)}" target="_blank" '
               f'rel="noopener"'
               + _t('Open this run on Comet') + '>Comet'
               '<span class="ext">&#8599;</span></a>' if u else
               '<span class="tcmt none"'
               + _t('No Comet experiment recorded for this run. The key '
                    'comes from data/best_models.json or the sweep '
                    'tools/detect/fetch_confusion.py leaves in '
                    'data/confusion.json, and neither names this run.')
               + '>&mdash;</span>')
        body.append(
            f'<tr data-proj="{esc_html(r["project"])}" '
            f'data-key="{esc_html(run_key(r))}" tabindex="0" '
            f'role="button" aria-label="Show metrics for '
            f'{esc_html(run_key(r))}"'
            + (' class="onair"' if r['live'] else '') + '>'
            f'<td class="tn"><b>{esc_html(r["name"])}</b>'
            f'<span>{esc_html(r["project"])}</span></td>'
            f'<td><span class="tst {cls}">{gly} {lab}</span></td>'
            f'<td class="num">{r["epochs_done"] or "&mdash;"}</td>'
            f'<td class="num">{r["best_epoch"] or "&mdash;"}</td>'
            f'<td class="num">{best}</td>'
            f'<td class="tbest">{star}</td>'
            f'<td class="num">{dur}</td>'
            f'<td>{prom}</td>'
            f'<td class="tcmtc">{cmt}</td></tr>')
    return (
        '<div class="tscroll"><table class="thist"><thead><tr>'
        '<th>run</th><th>status</th>'
        f'<th class="num"{_t("Epochs written to results.csv.")}>epochs</th>'
        f'<th class="num"{_t("The epoch early stopping measured from.")}>'
        'best@</th>'
        f'<th class="num"{_t("Best value of the deciding metric on this "
                             "run own validation split.")}>best metric</th>'
        f'<th{_t("The highest deciding metric among this projects runs, "
                  "measured from results.csv. Compared only within a task, and "
                  "on each run own validation split -- two runs trained on "
                  "different datasets are not strictly comparable.")}>'
        'best in project</th>'
        f'<th class="num"{_t("Epochs times the mean seconds per epoch.")}>'
        'wall clock</th>'
        '<th>registry</th>'
        f'<th{_t("Opens the run on Comet: the curves as logged, the "
                 "parameters, the assets. Blank where no experiment key is "
                 "recorded for the run.")}>comet</th></tr></thead><tbody>'
        + ''.join(body) + '</tbody></table></div>'
        '<div class="tpage" hidden><button type="button" class="tpb" '
        'data-d="-1" aria-label="previous page">&#8592;</button>'
        '<span class="tpn"></span>'
        '<button type="button" class="tpb" data-d="1" '
        'aria-label="next page">&#8594;</button></div>')


def run_key(r):
    """The identity the client sends back. Never a path: a directory from the
    client is a traversal waiting to happen, and this resolves by exact match
    against the runs already discovered."""
    return f'{r["project"]}/{r["name"]}'


def _metric_row(r):
    """The metric cards. Every run has them -- for a finished run the "latest"
    epoch is simply its last one, which is the number you want."""
    cards = []
    for m in (r.get('latest') or ()):
        label, hover, _ = metric_meaning(m['key'])
        cards.append(_metric_card(m, label, hover))
    if not cards:
        return ''
    return (f'<div class="tlatest"><span class="tlab">epoch '
            f'{r.get("last_epoch") or "?"} '
            f'<i class="k now"></i>latest'
            f'<i class="k pk"></i>its own peak</span>'
            f'<div class="mcards">{"".join(cards)}</div></div>')


def _charts(r):
    """The deciding metric and the losses, for one run."""
    if not r.get('epochs_done'):
        return ''
    marks = []
    if r['best_epoch'] and r['best_headline'] is not None:
        # best_epoch is the number in the epoch COLUMN; the chart is indexed
        # by row. They differ on a resumed run, which put the marker at the
        # right height and the wrong x.
        try:
            bi = r['curve'].index(r['best_headline'])
        except ValueError:
            bi = min(r['best_epoch'] - 1, len(r['curve']) - 1)
        marks = [{'i': bi, 'v': r['best_headline'],
                  'label': f'best @{r["best_epoch"]}'}]
    who = f'{r["project"]}/{r["name"]}'
    return ('<div class="tgrid">'
            + _chart('trk-metric', who,
                     r['headline_key'] or r['headline_label'],
                     [{'name': r['headline_label'], 'values': r['curve'],
                       'color': TRK_A}], marks, fmt='.3f')
            + _chart('trk-loss', who, r.get('loss_label') or 'loss',
                     [{'name': 'train', 'values': r['train_loss'],
                       'color': TRK_A},
                      {'name': 'validation', 'values': r['val_loss'],
                       'color': TRK_B}], fmt='.2f')
            + '</div>')


def _past_head(r):
    """A finished run's identity line -- the live card's shape without the
    clocks, because none of them are still running."""
    lab, cls, gly = TRK_STATUS.get(r['status'], (r['status'], 'idle', ''))
    bits = [f'{_int(r.get("imgsz"))} px', f'batch {_int(r.get("batch"))}']
    if r.get('single_cls'):
        bits.append('one class')
    if r.get('wall_clock_s'):
        bits.append(f'ran {_hms(r["wall_clock_s"])}')
    if r.get('ultralytics'):
        bits.append(f'ultralytics {esc_html(r["ultralytics"])}')
    tiles = [f'<div class="ttile"><b>{r["epochs_done"]}'
             f'<em>/{r.get("epochs_planned") or "?"}</em></b>'
             f'<span>epochs</span></div>']
    if r.get('best_epoch'):
        tiles.append(f'<div class="ttile"><b>@{r["best_epoch"]}</b>'
                     f'<span>best epoch</span></div>')
    if r.get('secs_per_epoch'):
        tiles.append(f'<div class="ttile"><b>{_hms(r["secs_per_epoch"])}</b>'
                     f'<span>per epoch</span></div>')
    return (f'<div class="tlive past">'
            f'<div class="tlhead"><span class="tst {cls}">{gly} {lab}</span>'
            f'<b>{esc_html(r["project"])}/{esc_html(r["name"])}</b>'
            f'<span class="tsub">{esc_html(r.get("model") or "")} &middot; '
            f'{" &middot; ".join(bits)}</span>'
            f'<button type="button" class="rbtn quiet tback" id="trkBack">'
            f'&larr; back to the live run</button></div>'
            f'<div class="ttiles">{"".join(tiles)}</div>'
            f'{_metric_row(r)}</div>')


def find_run(key, runs=None):
    """The run a key names, preferring the one that actually ran.

    run_key is project/name and is NOT unique. ultralytics honours its own
    runs_dir, so project=dogdetection can land at <root>/runs/detect/... while
    a stale directory of the same name sits at <root>/... -- discover()'s own
    docstring describes this exact case, and it is live on this box.

    Two resolvers disagreeing about which one they mean is worse than the
    ambiguity itself: render_run_detail scanned in order and got the
    405-epoch run, render_run_diff built a dict and got the 0-epoch stub, so
    the comparison reported "epochs run 0" for a run whose own detail page,
    one click above it, showed 405. Everything resolves through here now, and
    the one that recorded epochs wins -- a directory with no results.csv is
    the leftover in every case this arises from.
    """
    runs = training_runs() if runs is None else runs
    hits = [r for r in runs if run_key(r) == key]
    if not hits:
        return None
    # max() keeps the first on a tie, so discovery order still decides
    return max(hits, key=lambda r: (r.get('epochs_done') or 0))


def _compare_picker(key, runs):
    """The control that turns one run's detail into a comparison.

    Sorted with the same project first: the comparison anyone actually wants is
    against the run before this one, not against a detector from another
    project scored on a different metric.
    """
    here = key.split('/', 1)[0]
    others = [run_key(r) for r in runs if run_key(r) != key]
    others.sort(key=lambda k: (k.split('/', 1)[0] != here, k))
    if not others:
        return ''
    opts = ''.join(f'<option value="{esc_html(k)}">{esc_html(k)}</option>'
                   for k in others)
    return (f'<div class="dpick"><label for="trkCmp">Compare with</label>'
            f'<select id="trkCmp" data-a="{esc_html(key)}">'
            f'<option value="">&mdash; pick a run &mdash;</option>{opts}'
            f'</select></div>')


def render_run_detail(key):
    """One run's detail region, resolved by key against what was discovered."""
    runs = training_runs()
    r = find_run(key, runs)
    if r is not None:
        return (_past_head(r) + _compare_picker(key, runs)
                + _charts(r) + render_confusion(r) + render_mistakes(r))
    return '<div class="mnone">That run is no longer on disk.</div>'


# ── comparing two runs ──────────────────────────────────────────────────────
# Bookkeeping, not settings: these differ between any two runs and say nothing
# about why one won. Leaving them in buries the three lines that matter under
# twenty that do not.
DIFF_SKIP = frozenset((
    'name', 'project', 'save_dir', 'exist_ok', 'resume', 'save_period',
    'device', 'workers', 'verbose', 'plots', 'save', 'save_json', 'save_txt',
    'source', 'show', 'val', 'split', 'time',
))


def _diff_args(a, b):
    """[(key, a value, b value)] for settings the two runs did not share."""
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
        import training_tracker
    except Exception:
        return []
    out = []
    ra = training_tracker.read_args(os.path.join(a['dir'], 'args.yaml'))
    rb = training_tracker.read_args(os.path.join(b['dir'], 'args.yaml'))
    for k in sorted(set(ra) | set(rb)):
        if k in DIFF_SKIP:
            continue
        va, vb = ra.get(k), rb.get(k)
        if str(va) != str(vb):
            out.append((k, va, vb))
    return out


def _delta(av, bv, digits=4, higher_better=True, fmt=None):
    """A relative to B, as a signed cell that says which way is good.

    A is the run being examined -- the first column, the one named first in
    the heading. It used to subtract the other way, so a run that scored 0.37
    against a promoted 0.50 reported "+0.1270" in the colour of an
    improvement. Every regression read as a win.

    Formatted with the row's own formatter when it has one: a wall clock shown
    as "1h 55m" whose change reads "-559" makes the reader do arithmetic in a
    unit the row never used.
    """
    if av is None or bv is None:
        return '<td class="dnum dmid">&mdash;</td>'
    d = av - bv
    if abs(d) < 10 ** -(digits + 1):
        return '<td class="dnum dmid">no change</td>'
    good = (d > 0) if higher_better else (d < 0)
    mag = fmt(abs(d)) if fmt else f'{abs(d):.{digits}f}'
    # A change the row's own formatter cannot represent is not a change worth
    # printing: 0.2s between two epochs both shown as "35s" came out as a
    # portentous "-0s". The test is whether the row renders the two values
    # identically -- comparing against fmt(0) does not work, because _hms(0)
    # is the "--" placeholder rather than a zero.
    if fmt and fmt(av) == fmt(bv):
        return '<td class="dnum dmid">no change</td>'
    return (f'<td class="dnum {"dup" if good else "ddn"}">'
            f'{"+" if d > 0 else "&minus;"}{mag}</td>')


def render_run_diff(a_key, b_key):
    """Two runs side by side: what differed, and what it bought.

    Resolved by exact match against discovered runs, like every other run
    endpoint -- a directory arriving from the client is a traversal waiting to
    happen.
    """
    runs = training_runs()
    # the same resolver the detail view uses -- see find_run
    a, b = find_run(a_key, runs), find_run(b_key, runs)
    if not a or not b:
        return '<div class="mnone">One of those runs is no longer on disk.</div>'
    if a_key == b_key:
        return '<div class="mnone">Pick two different runs to compare.</div>'

    rows = []
    # A run that is still training has not won on cost. Its epoch count, the
    # position of its peak and its wall clock are partial totals, and against a
    # finished run every one of them comes out smaller and therefore green --
    # three of ten rows in the improvement colour on the screen a promotion is
    # decided from. The values are true and stay; the comparison does not.
    live = [r for r in (a, b) if r.get('status') == 'running']

    def line(label, av, bv, fmt=None, digits=4, higher_better=True,
             hint='', partial=False, notes=(None, None)):
        def cell(v, note=None):
            if v is None:
                return '<td class="dnum dmid">&mdash;</td>'
            # a peak belongs to an epoch, and two runs peak at different ones;
            # without the epoch beside it the row reads as one model's score
            tag = f'<em>{esc_html(str(note))}</em>' if note else ''
            return f'<td class="dnum">{fmt(v) if fmt else v}{tag}</td>'
        chg = ('<td class="dnum dmid">&mdash;</td>' if partial and live
               else _delta(av, bv, digits, higher_better, fmt))
        rows.append(f'<tr{_t(hint)}><th>{label}</th>'
                    f'{cell(av, notes[0])}{cell(bv, notes[1])}{chg}</tr>')

    am = {m['key']: m for m in (a.get('latest') or [])}
    bm = {m['key']: m for m in (b.get('latest') or [])}
    same_metric = a.get('headline_key') == b.get('headline_key')
    mlabel = a.get('headline_label') or 'headline metric'

    # On the csv column, which is the metric's one identity. This used to look
    # up by headline_label against a table keyed by the SHORT name, and the
    # two vocabularies only agree for detect: HEADLINE['classify'] labels it
    # 'top-1 accuracy' and LATEST['classify'] calls it 'accuracy_top1', so
    # every classifier comparison -- dogbin_008 vs dogbin_007, leash_v2_003 vs
    # leash_v2_002 -- missed, and both epoch notes came out None. The row then
    # read exactly the way the comment in line() says it must not: two peaks
    # from two different epochs of two different-length runs, printed side by
    # side with nothing saying so. The label fallback stays for a run payload
    # cached before `col` existed.
    def headline_metric(r, table):
        hk = r.get('headline_key')
        for m in (r.get('latest') or []):
            if hk and m.get('col') == hk:
                return m
        return table.get(r.get('headline_label')) or {}

    ah = headline_metric(a, am)
    bh = headline_metric(b, bm)
    line(f'best {esc_html(mlabel)}' if same_metric else 'best (differing metric)',
         a.get('best_headline'), b.get('best_headline'),
         fmt=lambda v: f'{v:.4f}', digits=4,
         notes=(f'epoch {ah["peak_epoch"]}' if ah.get('peak_epoch') else None,
                f'epoch {bh["peak_epoch"]}' if bh.get('peak_epoch') else None),
         hint='The peak the run reached, not where it finished.')
    # Every metric the run recorded, not just the one that picks the
    # checkpoint. A detector is promoted on mAP but SHIPPED on recall -- a
    # missed dog is unrecoverable and a false positive is one click -- and a
    # comparison that shows only the headline cannot answer the question the
    # retrain was for. Reported at each run's BEST-FITNESS epoch, because
    # that is the checkpoint that would be promoted; the peak of a metric at
    # some other epoch belongs to a model nobody would ship.
    for key in [k for k in ('recall', 'precision', 'mAP50')
                if k in am or k in bm]:
        hint = {'recall': 'Of the dogs really there, the share it found. The '
                          'error this project cannot recover from.',
                'precision': 'Of what it called a dog, the share that was '
                             'one. Costs a click, not a dog.',
                'mAP50': 'The same question as mAP50-95 but forgiving about '
                         'how tightly the box fits.'}[key]
        line(f'{key} at best epoch',
             (am.get(key) or {}).get('at_best'),
             (bm.get(key) or {}).get('at_best'),
             fmt=lambda v: f'{v:.4f}', digits=4, hint=hint)
    # and the ceiling each run reached. Only recall carried one of these, which
    # read as a run scoring worse than it ever had: a run whose precision
    # touched 0.8393 at epoch 64 was reported at the 0.7855 its promoted
    # checkpoint happened to hold, and nothing on the screen said otherwise.
    # Every metric gets its ceiling, and every ceiling names its epoch --
    # because these four peaks land on four different epochs and no single
    # checkpoint holds them all. The at-best-epoch rows above are the model
    # that would actually ship; these are the ceilings it was drawn from.
    for key in [k for k in ('recall', 'precision', 'mAP50')
                if k in am or k in bm]:
        ap, bp = am.get(key) or {}, bm.get(key) or {}
        if ap.get('peak') is None and bp.get('peak') is None:
            continue
        line(f'best {key} at any epoch',
             ap.get('peak'), bp.get('peak'),
             fmt=lambda v: f'{v:.4f}', digits=4,
             notes=(f'epoch {ap["peak_epoch"]}' if ap.get('peak_epoch') else None,
                    f'epoch {bp["peak_epoch"]}' if bp.get('peak_epoch') else None),
             hint='The highest this metric ever reached, and when. A different '
                  'epoch from the promoted one means no shipped checkpoint '
                  'ever held this number.')
    line('epochs run', a.get('epochs_done'), b.get('epochs_done'),
         digits=0, higher_better=False, partial=True,
         hint='More epochs is not better; it is what the run cost.')
    line('best epoch', a.get('best_epoch'), b.get('best_epoch'), digits=0,
         higher_better=False, partial=True,
         hint='How early the peak arrived. Earlier is cheaper.')
    line('seconds per epoch', a.get('secs_per_epoch'), b.get('secs_per_epoch'),
         fmt=lambda v: _hms(v), digits=1, higher_better=False)
    line('wall clock', a.get('wall_clock_s'), b.get('wall_clock_s'),
         fmt=lambda v: _hms(v), digits=0, higher_better=False, partial=True)
    line('final validation loss', a.get('latest_val_loss'),
         b.get('latest_val_loss'), fmt=lambda v: f'{v:.4f}', digits=4,
         higher_better=False)

    live_note = ''
    if live:
        live_note = ('<div class="dwarn">'
                     + esc_html(' and '.join(r['name'] for r in live))
                     + (' is' if len(live) == 1 else ' are')
                     + ' still training. Every figure below is true as of '
                       'now, but the cost rows are a snapshot rather than a '
                       'total, so their change is left blank rather than '
                       'reported as a saving.</div>')

    metric_note = ''
    if not same_metric:
        metric_note = ('<div class="dwarn">These runs are scored on different '
                       'metrics &mdash; ' + esc_html(str(a.get("headline_key")))
                       + ' against ' + esc_html(str(b.get("headline_key")))
                       + '. The rows below still describe each run correctly, '
                         'but the difference between them is not a '
                         'comparison.</div>')

    chart = ''
    if a.get('curve') and b.get('curve') and same_metric:
        # Padded to a common length on purpose. _pts spreads a series across
        # the full width using ITS OWN length, which is right when every series
        # in a chart is the same run's, and wrong here: a 180-epoch run and a
        # 197-epoch one would both stretch edge to edge under an axis labelled
        # 1..197, drawing the shorter run's peak at an epoch it never reached.
        # Padding with None keeps one x scale and leaves the shorter run's
        # tail blank, which is what actually happened.
        span = max(len(a['curve']), len(b['curve']))

        def pad(v):
            return list(v) + [None] * (span - len(v))

        chart = _chart('trk-diff', f'{a_key} vs {b_key}', mlabel,
                       [{'name': a['name'], 'values': pad(a['curve']),
                         'color': TRK_A},
                        {'name': b['name'], 'values': pad(b['curve']),
                         'color': TRK_B}], fmt='.3f')

    diffs = _diff_args(a, b)
    if diffs:
        drows = ''.join(
            f'<tr><th>{esc_html(k)}</th>'
            f'<td class="dnum">{esc_html(str(va)) if va is not None else "&mdash;"}</td>'
            f'<td class="dnum">{esc_html(str(vb)) if vb is not None else "&mdash;"}</td>'
            f'<td></td></tr>' for k, va, vb in diffs)
        settings = (f'<div class="dsub">settings that differ '
                    f'({len(diffs)})</div>'
                    f'<table class="dtab"><tbody>{drows}</tbody></table>')
    else:
        settings = ('<div class="dsub">settings that differ</div>'
                    '<div class="mnone">Identical settings &mdash; whatever '
                    'separates these two runs, it is not in args.yaml.</div>')

    return (f'<div class="tlive past dcmp">'
            f'<div class="tlhead"><span class="tst idle">vs</span>'
            f'<b>{esc_html(a_key)} &nbsp;vs&nbsp; {esc_html(b_key)}</b>'
            f'<button type="button" class="rbtn quiet tback" id="trkBack">'
            f'&larr; back to the live run</button></div>'
            f'{live_note}{metric_note}'
            f'<table class="dtab"><thead><tr><th></th>'
            f'<th class="dnum">{esc_html(a["name"])}</th>'
            f'<th class="dnum">{esc_html(b["name"])}</th>'
            f'<th class="dnum">change</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            f'{chart}{settings}</div>')


# ── what a run got wrong ────────────────────────────────────────────────────
# Written by tools/detect/run_mistakes.py, which scores a run against its own
# val split. Read here, never computed here: a panel must not wait on
# inference, and the answer does not change once a run has finished.
MISTAKE_DIR = os.path.join(REPO, 'data', 'mistakes')
_MISS = {}
_FLAGS = {}


def flag_store():
    """The wrong-label store, or None if the tool is not in this checkout."""
    if _FLAGS.get('tried'):
        return _FLAGS.get('mod')
    _FLAGS['tried'] = True
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        import label_flags
        _FLAGS['mod'] = label_flags
    except Exception:
        _FLAGS['mod'] = None
    return _FLAGS['mod']


def flagged_now():
    mod = flag_store()
    if not mod:
        return None
    try:
        return mod.flagged_files()
    except Exception:
        return None


# One scoring attempt per run per this many seconds. Scoring is a minute or
# two of CPU, and a run that fails to score should not be retried on every
# render of its own panel.
MISS_RETRY_S = 900
# key -> (when it was last tried, the process, or None if none ever started).
# The process is kept because "in flight" and "fell over" are different things
# to say, and holding only the timestamp made them the same one.
_MISS_TRIED = {}


def mistakes_python():
    return MISTAKES_PYTHON or SWEEP_PYTHON


_DET_VAL = {}
DET_VAL_TTL = 300


def _detect_val_ready(data, run_dir):
    """Does this detector's dataset yaml point at a val split with images?

    The same question run_mistakes.discover() asks, asked the same way, so the
    panel and the scorer cannot disagree about which runs are scorable.

    Cached: answering means parsing a yaml and listing a split of thousands of
    files, and the panel that asks re-renders on a timer.
    """
    ck = (data, run_dir)
    hit = _DET_VAL.get(ck)
    if hit and time.time() - hit[0] < DET_VAL_TTL:
        return hit[1]
    ok = False
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        import run_mistakes
        ds = run_mistakes.resolve_data(data, run_dir, training_root())
        ok = bool(ds) and run_mistakes._val_images(ds) > 0
    except Exception:
        ok = False
    _DET_VAL[ck] = (time.time(), ok)
    return ok


def scorable(r):
    """Can this run be scored: finished, weights and val split still on disk.

    Detectors count. run_mistakes.py grew score_detect() when the detector
    panels turned up empty, but this gate still said classify-only, so no
    detector was ever scored on its own: the one that has a grid was scored by
    hand from a shell, and every other one showed 'only classification runs
    can be scored this way' -- a sentence about a limit that no longer exists.
    """
    if r.get('task') not in ('classify', 'detect'):
        return False
    if r.get('status') in ('running', 'never_started'):
        return False
    ds = r.get('data') or ''
    if not os.path.exists(os.path.join(r['dir'], 'weights', 'best.pt')):
        return False
    if r.get('task') == 'classify':
        return os.path.isdir(os.path.join(ds, 'val'))
    # A detector's `data` is a yaml, and a bare `dataset.yaml` resolves against
    # several bases -- one of which can turn up an unrelated file of that name.
    # run_mistakes.py checks the split has images before it will score, and
    # this has to agree with it or the panel promises a grid that never comes.
    return _detect_val_ready(ds, r['dir'])


def mistakes_topup(r):
    """Score this run in the background if it has never been scored.

    A finished run with weights and its split still on disk is a run whose
    mistakes are knowable, and the panel used to show nothing at all until
    somebody remembered the tool -- which is exactly what happened to the
    leash runs. Triggered by opening the run, so nothing is scored that nobody
    looked at, and detached, so the panel renders now and the grid appears on
    the next look.
    """
    key = run_key(r)
    doc = mistakes_for(key)
    if not scorable(r) or (doc and not mistakes_stale(doc)):
        return False
    py = mistakes_python()
    script = os.path.join(REPO, 'tools', 'detect', 'run_mistakes.py')
    if not py or not os.path.exists(script):
        return False
    now = time.time()
    at, prev = _MISS_TRIED.get(key, (0.0, None))
    if now - at < MISS_RETRY_S:
        return False
    # A detector scored at its own 1280 on the CPU outlasts the retry window,
    # and a second scorer started beside a live one only doubles the wait
    if prev is not None and prev.poll() is None:
        return False
    # stamped BEFORE the spawn, so a Popen that raises is still a try and the
    # panel does not fork one per render
    _MISS_TRIED[key] = (now, None)
    try:
        log = open(os.path.join(REPO, 'data', 'mistakes_run.log'), 'a')
        # --force: a stale file is still on disk, and without it the scorer
        # says "already scored" and leaves it there
        proc = subprocess.Popen(
            [py, script, '--run', key, '--root', training_root()]
            + (['--force'] if doc else []),
            cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True)
        _SPAWNED.append(proc)
        _MISS_TRIED[key] = (now, proc)
        return True
    except Exception:
        return False


def mistakes_pending(key):
    """Is a scoring run for this key still in flight?

    A scorer that exited non-zero -- an interpreter without ultralytics dies on
    the import in under a second -- is not in flight, it is finished and it
    failed. Answering yes for the whole retry window made those two states the
    same sentence, so the panel said 'scoring it now, reload in a minute'
    forever and the line naming the command to run by hand was unreachable.
    """
    at, proc = _MISS_TRIED.get(key, (0.0, None))
    if not at or proc is None:
        return False
    if proc.poll() is None:
        return True           # alive is in flight, however long it has taken
    return proc.poll() == 0 and (time.time() - at) < MISS_RETRY_S


def mistakes_stale(doc):
    """Was this detector file scored under the old rule?

    run_mistakes.py now writes a `match` record: the rule that pairs a dog it
    found but boxed the other convention's way, and the run's own imgsz. A
    detector file without it counted each of those twice -- invented AND
    missed -- and was scored at 640 for models trained at 1280, so its recall
    is not one to show beside the new ones. Classifier files are unaffected.
    """
    return (isinstance(doc, dict) and doc.get('task') == 'detect'
            and not isinstance(doc.get('match'), dict))


def _mistake_path(key):
    """The cache file for a run key, tolerating how the project is spelled.

    The same project reaches this file two ways -- args.yaml says
    `dogdetection` where the directory is `DogDetection` -- and an exact match
    silently found nothing for the one detector on this box that had been
    scored.
    """
    want = str(key).replace('/', '__') + '.json'
    exact = os.path.join(MISTAKE_DIR, want)
    if os.path.exists(exact):
        return exact
    try:
        for f in os.listdir(MISTAKE_DIR):
            if f.lower() == want.lower():
                return os.path.join(MISTAKE_DIR, f)
    except OSError:
        pass
    return exact


def mistakes_for(key):
    """The cached mistakes for a run key, or None if it has not been scored."""
    path = _mistake_path(key)
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        _MISS.pop(key, None)
        return None
    hit = _MISS.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get('items'), list):
        return None
    _MISS[key] = (stamp, doc)
    return doc


def mistake_item(key, i):
    """(absolute path, item) for one mistake, or (None, None).

    Resolved from the run's OWN cache by index, so nothing the client sends is
    ever joined onto a path. The realpath check is belt and braces for a
    dataset that contains a symlink pointing out of itself.
    """
    doc = mistakes_for(key)
    if not doc:
        return None, None
    try:
        i = int(i)
        if i < 0:
            # Python would wrap -1 onto the LAST item -- the one index shape
            # the page never asks for served a crop instead of a 404
            return None, None
        item = doc['items'][i]
    except (ValueError, TypeError, IndexError, KeyError):
        return None, None
    root = os.path.realpath(doc.get('dataset') or '')
    full = os.path.realpath(os.path.join(root, item.get('file') or ''))
    if not root or not full.startswith(root + os.sep):
        return None, None
    return (full, item) if os.path.isfile(full) else (None, None)


def mistake_bytes(key, i):
    """JPEG bytes for one mistake: the crop itself, or the box within a frame.

    A classifier is wrong about a whole picture and the file IS the evidence.
    A detector is wrong about a REGION of a much larger street photo, so
    serving that photo would show a street and leave the reader hunting for
    what the argument is about. The box is cut out, with a margin, because a
    box with no surroundings cannot be judged either -- whether a thing is a
    dog is partly a question about what is next to it.
    """
    path, item = mistake_item(key, i)
    if not path:
        return None
    box = item.get('box')
    if not box or len(box) != 4:
        try:
            with open(path, 'rb') as fh:
                return fh.read()
        except OSError:
            return None
    try:
        import io

        from PIL import Image
        with Image.open(path) as im:
            W, H = im.size
            x1, y1, x2, y2 = (float(v) for v in box)
            pad = 0.35 * max(x2 - x1, y2 - y1) + 8
            crop = im.convert('RGB').crop((
                max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                min(W, int(x2 + pad)), min(H, int(y2 + pad))))
            crop.thumbnail((512, 512))
            buf = io.BytesIO()
            crop.save(buf, 'JPEG', quality=86)
            return buf.getvalue()
    except Exception:
        return None



# The frame a mistake sits in, whole, for the viewer the tiles open. The tile
# is a crop around the box, which answers "what did it see" and hides the two
# things a diagnosis needs: where in the street the box is, and what the
# labels say is really there. The viewer draws in the frame's ORIGINAL pixels
# (an SVG viewBox), so the size cap below never has to be undone by anyone.
FRAME_MAX = 4096


def _label_path(image_path):
    """YOLO's convention: the LAST /images/ becomes /labels/, suffix .txt.

    The last one, because a dataset can itself live under a directory called
    images, and replacing the first would point at a file that is not there.
    """
    head, sep, tail = str(image_path).rpartition(os.sep + 'images' + os.sep)
    if not sep:
        return None
    return os.path.splitext(head + os.sep + 'labels' + os.sep + tail)[0] + '.txt'


def _labelled_boxes(image_path, W, H):
    """Every labelled box in a frame, in pixels. [] when there are none."""
    lp = _label_path(image_path)
    out = []
    try:
        with open(lp) as fh:
            for line in fh:
                v = line.split()
                if len(v) < 5:
                    continue
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                out.append([round((cx - bw / 2) * W, 1),
                            round((cy - bh / 2) * H, 1),
                            round((cx + bw / 2) * W, 1),
                            round((cy + bh / 2) * H, 1)])
    except (OSError, TypeError, ValueError):
        return []
    return out


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
             - inter)
    return inter / union if union > 0 else 0.0


def _frame_note(item, boxes):
    """One line on what KIND of wrong this box is, read off the frame.

    run_mistakes.py matches at IoU 0.5, greedily by confidence, and records
    only what did not match -- so the geometry of the wrong box against the
    labelled ones separates three failures that look identical as a crop:

      invented, IoU >= 0.5 with a labelled box   that box was already taken by
                                                 a surer one: a duplicate
      invented, 0 < IoU < 0.5                    on a dog, but too loose to
                                                 count: a misplaced box
      invented, touching nothing                 nothing labelled there at all

    A pair the tolerant pass matched (boxed_differently) is its own kind: the
    dog was found, and the note says which way the two boxes disagree.
    """
    b = item.get('box')
    if not b or len(b) != 4:
        return ''

    def iou(v):
        # TRUNCATED, not rounded: 0.4995 rounds to "0.50", which beside "too
        # loose to count" reads as a contradiction. Cut to two places, a value
        # under the 0.5 line always prints under it.
        return f'{int(v * 100) / 100:.2f}'

    if item.get('kind') == 'boxed_differently':
        g = item.get('label')
        if not g or len(g) != 4:
            return 'found this dog, but drew its box differently from the label'
        pa = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        ga = max(0.0, g[2] - g[0]) * max(0.0, g[3] - g[1])
        way = ('its box takes in more than the label does'
               if pa > ga else 'its box is tighter than the label')
        return (f'found this dog, but {way} (IoU {iou(_box_iou(b, g))}) '
                '— one sits inside the other, so it is counted once, as '
                'found and boxed differently, not as invented and missed')
    if item.get('kind') == 'invented':
        best = max((_box_iou(b, x['box']) for x in boxes
                    if x['kind'] in ('found', 'label', 'missed', 'paired')),
                   default=0.0)
        if best >= 0.5:
            return (f'a second box on a dog it already found (IoU {iou(best)})'
                    ' — a duplicate that should have been suppressed')
        if best > 0:
            return (f'on a labelled dog, but at IoU {iou(best)} — too loose '
                    'to count, so a misplaced box rather than an invented one')
        return ('no labelled dog anywhere under it — either it saw '
                'something that is not a dog, or the label missed one')
    near = max((_box_iou(b, x['box']) for x in boxes
                if x['kind'] == 'invented'), default=0.0)
    if near > 0:
        return (f'it did put a box here, at IoU {iou(near)} — too loose to '
                'count as finding it')
    touch = max((_box_iou(b, x['box']) for x in boxes
                 if x['kind'] == 'found'), default=0.0)
    if touch > 0:
        return ('it sits against a dog it did find — one box may be '
                'covering both')
    return 'it drew nothing on this dog'


def mistake_frame(key, i):
    """Everything the viewer draws over one mistake's frame, or None.

    Every labelled box in the frame -- split into the ones the model found
    and the ones it missed -- and every other mistake it made in the same
    frame, so a wrong box is always seen beside the right one. Resolved from
    the run's own cache by index, exactly as mistake_item() does: nothing the
    client sends is ever joined onto a path.
    """
    path, item = mistake_item(key, i)
    if not path:
        return None
    doc = mistakes_for(key) or {}
    try:
        from PIL import Image
        with Image.open(path) as im:
            W, H = im.size
    except Exception:
        return None
    i = int(i)
    detect = doc.get('task') == 'detect'
    same = [(j, it) for j, it in enumerate(doc.get('items') or [])
            if it.get('file') == item.get('file')]
    boxes = []
    if detect:
        missed = [it['box'] for _, it in same
                  if it.get('kind') == 'missed' and it.get('box')]
        # the label half of a boxed-differently pair is drawn with its pair
        missed += [it['label'] for _, it in same
                   if it.get('kind') == 'boxed_differently'
                   and it.get('label') and len(it['label']) == 4]
        # A cache that kept only the surest N mistakes may have dropped some
        # of this frame's misses, so a labelled box it does not list as
        # missed is only KNOWN to be found when nothing was cut.
        cut = bool(doc.get('truncated'))
        for g in _labelled_boxes(path, W, H):
            if any(_box_iou(g, m) > 0.9 for m in missed):
                continue          # a missed box IS a labelled one; draw it once
            boxes.append({'kind': 'label' if cut else 'found', 'box': g})
        for j, it in same:
            b = it.get('box')
            if b and len(b) == 4:
                boxes.append({'kind': it.get('kind'), 'box': b,
                              'p': it.get('p'), 'i': j, 'sel': j == i})
                g = it.get('label')
                if (it.get('kind') == 'boxed_differently' and g
                        and len(g) == 4):
                    boxes.append({'kind': 'paired', 'box': g, 'i': j,
                                  'sel': j == i})
    sel = {k: item.get(k) for k in ('kind', 'p', 'cls', 'box', 'true', 'pred')}
    return {'w': W, 'h': H, 'task': doc.get('task'),
            'name': os.path.basename(path), 'sel': sel, 'boxes': boxes,
            'note': _frame_note(item, boxes) if detect else '',
            'others': max(0, len(same) - 1)}


def mistake_frame_bytes(key, i):
    """The whole frame a mistake came from, as JPEG, capped at FRAME_MAX.

    Served as-is when it already fits. Re-encoded when it does not, and when
    it carries an EXIF rotation: the boxes are in the file's raw pixels, and a
    browser that honoured the rotation would draw every box in the wrong place.
    """
    path, _ = mistake_item(key, i)
    if not path:
        return None
    try:
        import io

        from PIL import Image
        with Image.open(path) as im:
            turned = im.getexif().get(0x0112, 1) not in (0, 1)
            if im.format == 'JPEG' and max(im.size) <= FRAME_MAX and not turned:
                with open(path, 'rb') as fh:
                    return fh.read()
            im = im.convert('RGB')
            im.thumbnail((FRAME_MAX, FRAME_MAX))
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=88)
            return buf.getvalue()
    except Exception:
        return None

def render_mistakes(r):
    """The crops a run got wrong, grouped by which way it went wrong."""
    key = run_key(r)
    doc = mistakes_for(key)
    if not doc:
        # The section is part of what a finished run looks like, so it appears
        # and says where it is up to. Returning nothing made a run that had
        # simply never been scored indistinguishable from one that had nothing
        # to show.
        if not scorable(r):
            why = ('still training &mdash; a run is scored once it stops'
                   if r.get('status') == 'running' else
                   'only classify and detect runs are scored this way'
                   if r.get('task') not in ('classify', 'detect') else
                   'its weights or its validation split are no longer on disk')
            return (f'<div class="wrwrap"><div class="wrhead">'
                    f'<b>What it got wrong</b>'
                    f'<span class="wrsub">{why}</span></div></div>')
        started = mistakes_topup(r)
        note = ('scoring it against its validation split now &mdash; reload in '
                'a minute' if started or mistakes_pending(key) else
                'not scored yet. Run tools/detect/run_mistakes.py --run '
                + esc_html(key))
        return (f'<div class="wrwrap"><div class="wrhead">'
                f'<b>What it got wrong</b>'
                f'<span class="wrsub">{note}</span></div></div>')
    # A detector file from before the tolerant rule is shown, so the panel is
    # not empty while it re-scores, but its numbers are marked as the old ones
    stale = ''
    if mistakes_stale(doc):
        # the old file still renders: a re-score that cannot start is a line
        # on the panel, never a panel that fails to draw
        try:
            busy = mistakes_topup(r) or mistakes_pending(key)
        except Exception:
            busy = False
        stale = ('scored under the old rule, at imgsz '
                 f'{esc_html(str(doc.get("imgsz", "?")))} &mdash; '
                 + ('re-scoring now, reload in a few minutes'
                    if busy else 'not re-scored yet. Run '
                    'tools/detect/run_mistakes.py --force --run '
                    + esc_html(key)) + ' &middot; ')
    items = doc.get('items') or []
    if not items:
        return (f'<div class="wrwrap"><div class="wrhead"><b>Nothing wrong</b>'
                f'<span class="wrsub">all {doc.get("n", 0):,} validation crops '
                f'classified correctly</span></div></div>')
    detect = doc.get('task') == 'detect'
    flags = flagged_now()
    # A classifier's mistake is a direction between two classes, and there is
    # one group per off-diagonal cell of the confusion matrix so the two
    # readings line up. A detector's is a kind: a box it invented, or one it
    # never found. Different question, different grouping.
    groups = {}
    for i, it in enumerate(items):
        k = ((it.get('kind'), it.get('cls')) if detect
             else (it.get('true'), it.get('pred')))
        groups.setdefault(k, []).append((i, it))
    order = sorted(groups, key=lambda k: -len(groups[k]))

    def gname(k):
        if not detect:
            return f'{esc_html(k[0])} &rarr; {esc_html(k[1])}'
        if k[0] == 'boxed_differently':
            return 'found the dog, box differs'
        return ('invented a ' if k[0] == 'invented' else 'missed a ') + \
            esc_html(str(k[1]))

    def ghint(k):
        if not detect:
            return f'crops that really were {k[0]} and the model called {k[1]}'
        if k[0] == 'boxed_differently':
            return ('a labelled dog it found, with a box that sits mostly '
                    'inside the label or around it -- with or without the '
                    'leash, say -- so under IoU 0.5. Counted once, here, not '
                    'as an invented box and a missed dog')
        return ('boxes it drew where the labels say there was nothing'
                if k[0] == 'invented' else
                'labelled boxes it never found')

    chips = ['<button type="button" class="wrchip on" data-g="">'
             f'all {len(items):,}</button>']
    for k in order:
        chips.append(
            f'<button type="button" class="wrchip" '
            f'data-g="{esc_html(str(k[0]))}|{esc_html(str(k[1]))}"'
            + _t(ghint(k))
            + f'>{gname(k)} <em>{len(groups[k]):,}</em></button>')

    open_hint = ('see the whole frame: where it put the box, and what the '
                 'labels say is really there' if detect else
                 'see this crop full size')
    tiles = []
    for k in order:
        for i, it in groups[k]:
            p = it.get('p')
            if detect:
                # invented is the model's doing, missed is the model's
                # omission -- the colour marks which is the model's claim
                lead = ('<span class="wrsaid">invented</span>'
                        if k[0] == 'invented' else
                        '<span class="wrbd">boxed differently</span>'
                        if k[0] == 'boxed_differently' else
                        '<span class="wrwas">missed</span>')
                dir_html = (f'<span class="wrdir">{lead}'
                            f'<span class="wrarr">&middot;</span>'
                            f'<span class="wrwas">{esc_html(str(k[1]))}</span>'
                            f'</span>')
                sure = (f'{p * 100:.0f}% sure' if p is not None
                        else 'never fired')
            else:
                dir_html = (f'<span class="wrdir">'
                            f'<span class="wrwas">{esc_html(str(k[0]))}</span>'
                            f'<span class="wrarr">&rarr;</span>'
                            f'<span class="wrsaid">{esc_html(str(k[1]))}</span>'
                            f'</span>')
                sure = f'{(p if p is not None else 0) * 100:.0f}% sure'
            # A crop the reviewer can say is not the model's fault. Only
            # where the label is a thing that can BE wrong: a detector's miss
            # is about a box, not a class, and there is nothing to relabel.
            fl = ''
            if flags is not None and not detect:
                f = it.get('file') or ''
                on = ' on' if f in flags else ''
                fl = (f'<button type="button" class="wrflag{on}" '
                      f'data-f="{esc_html(f)}" data-was="{esc_html(str(k[0]))}"'
                      f' data-should="{esc_html(str(k[1]))}"'
                      + _t('the DATASET is wrong here, not the model \u2014 '
                           'flag it and the next build leaves it out')
                      + '>label is wrong</button>')
            # The picture is a BUTTON: it opens the whole frame with the box
            # drawn where the model put it, beside what the labels say is
            # there. A real button rather than a clickable <img>, so it can be
            # reached and pressed from the keyboard.
            tiles.append(
                f'<figure class="wrtile{" flagged" if fl and " on" in fl else ""}" '
                f'data-g="{esc_html(str(k[0]))}|{esc_html(str(k[1]))}" '
                f'data-i="{i}">'
                f'<button type="button" class="wropen"'
                + _t(open_hint)
                + f'><img loading="lazy" alt="what the model got wrong" '
                f'src="/api/training/wrong?key={quote(key)}&amp;i={i}">'
                f'</button>'
                f'<figcaption>{dir_html}'
                f'<span class="wrp">{sure}</span>{fl}'
                f'</figcaption></figure>')

    n, wrong = doc.get('n', 0), doc.get('wrong', len(items))
    more = ('' if not doc.get('truncated') else
            f' &middot; the {len(items)} it was surest about')
    if detect:
        hit = doc.get('hit', 0)
        sub = (f'{hit:,} of {n:,} labelled boxes found &middot; '
               f'{wrong:,} wrong{more}')
        tol = doc.get('hit_tolerant')
        if isinstance(tol, int) and n:
            # both, because they answer different questions: strict is the
            # number every other panel and ultralytics use, tolerant is how
            # many dogs it actually found
            sub = (f'recall {hit / n:.1%} at IoU 0.5 &middot; '
                   f'{tol / n:.1%} counting {tol - hit:,} '
                   f'found but boxed differently &middot; {n:,} labelled '
                   f'&middot; imgsz {esc_html(str(doc.get("imgsz", "?")))}'
                   f'<br>{wrong:,} listed{more}')
        keyline = (f'<span class="wrkeyi"><span class="wrsaid">invented</span>'
                   f'a box where the labels say there was nothing</span>'
                   f'<span class="wrkeyi"><span class="wrbd">boxed '
                   f'differently</span>found the dog, drew the box another '
                   f'way</span>'
                   f'<span class="wrkeyi"><span class="wrwas">missed</span>'
                   f'a labelled box it never found</span>')
    else:
        sub = (f'{wrong:,} of {n:,} validation crops &middot; surest '
               f'first{more}')
        keyline = (f'<span class="wrkeyi"><span class="wrwas">grey</span>'
                   f'what the crop really was</span>'
                   f'<span class="wrkeyi"><span class="wrarr">&rarr;</span>'
                   f'<span class="wrsaid">orange</span>what the model called '
                   f'it</span>')
    # A bounded panel with a pager. Every miss on one page ran the tiles down
    # the section with nothing holding them, and at the 240 this keeps that is
    # a page you scroll past rather than read.
    return (f'<div class="wrwrap" id="wrong" data-run="{esc_html(key)}" '
            f'data-dataset="{esc_html(str(doc.get("dataset") or ""))}">'
            f'<div class="wrhead"><b>What it got wrong</b>'
            f'<span class="wrsub">{stale}{sub}</span></div>'
            f'<div class="wrbox">'
            f'<div class="wrbar"><div class="wrchips">{"".join(chips)}</div>'
            f'<div class="wrpage"><button type="button" class="wrnav" '
            f'data-d="-1" aria-label="previous page">&lsaquo;</button>'
            f'<span class="wrat">&mdash;</span>'
            f'<button type="button" class="wrnav" data-d="1" '
            f'aria-label="next page">&rsaquo;</button></div></div>'
            f'<div class="wrgrid">{"".join(tiles)}</div>'
            # The key sits inside the panel, under the grid it explains, and
            # is drawn with the caption's own classes -- so it is a sample of
            # the thing rather than a description of it, and it cannot drift
            # out of step with what the tiles actually look like.
            f'<div class="wrkey">{keyline}'
            f'<span class="wrkeyi wrflagn" id="wrflagn" hidden></span></div>'
            f'</div>'
            f'<details class="wrfoot"><summary>why this order</summary>'
            f'<p>Sorted by how sure it was. A confident mistake is worth more '
            f'than a hesitant one &mdash; the model is not undecided about '
            f'these, and whatever it has learnt to see there it has learnt '
            f'firmly.</p></details></div>')


# ── confusion matrices ──────────────────────────────────────────────────────
# Cached from Comet by tools/detect/fetch_confusion.py. Read here rather than
# fetched: the dashboard must render without a Comet key and without a network
# round trip in the request path.
CONFUSION_FILE = os.path.join(REPO, 'data', 'confusion.json')
_CONF = {'at': None, 'runs': {}, 'fold': {}, 'exp': {}, 'ws': ''}


def confusion_index():
    """{run key: {labels, matrix, orientation, ...}} from the cache file."""
    try:
        st = os.stat(CONFUSION_FILE)
        stamp = (st.st_mtime, st.st_size)
    except OSError:
        # fold too: clearing only `runs` left confusion_for() answering from a
        # cache built out of a file that is no longer there
        _CONF.update(at=None, runs={}, fold={}, exp={}, ws='')
        return _CONF['runs']
    if _CONF['at'] == stamp:
        return _CONF['runs']
    runs, exp, ws = {}, {}, ''
    try:
        with open(CONFUSION_FILE) as fh:
            got = json.load(fh)
        if isinstance(got, dict) and isinstance(got.get('runs'), dict):
            runs = got['runs']
        # The same fetch records the experiment KEY of every experiment it
        # walked, matrix or not -- that is what a Comet URL is made of.
        if isinstance(got, dict) and isinstance(got.get('experiments'), dict):
            exp = got['experiments']
            ws = str(got.get('workspace') or '')
    except (OSError, ValueError):
        runs = {}
    # Folded once here, not per lookup. The same project reaches this file
    # spelled two ways -- args.yaml says `dogdetection` where Comet logged
    # `DogDetection` -- and an exact match silently found nothing for four of
    # the five detector runs that had a matrix waiting.
    _CONF.update(at=stamp, runs=runs, ws=ws,
                 fold={k.lower(): v for k, v in runs.items()},
                 exp={k.lower(): v for k, v in exp.items()})
    return runs


def confusion_for(key):
    """The cached matrix for a run key, tolerating how the project is spelled."""
    runs = confusion_index()
    got = runs.get(key)
    if got is None:
        got = (_CONF.get('fold') or {}).get(str(key).lower())
    return got


COMET_URL = 'https://www.comet.com/{workspace}/{project}/{key}'


def comet_urls():
    """{run key: the run's page on Comet}, from the two files that KNOW it.

    A Comet URL needs the experiment key -- a 32-hex id that appears nowhere
    in a run directory. Two local files carry it: data/best_models.json names
    the exact experiment behind every promoted and candidate run, and
    data/confusion.json carries one entry per experiment fetch_confusion.py
    has walked. Nothing here is constructed from a run NAME: a URL guessed
    that way is a 404 with a hyperlink on it, which is worse than no link,
    because the reader cannot tell the difference until they click.

    The registry wins where both know a run: it is hand-checked, and it also
    covers runs whose matrix was never fetched.
    """
    st = best_models()
    tmpl = st.get('url_template', COMET_URL)
    reg_ws = st.get('workspace') or ''

    out = {}

    def add(project, run, key, ws):
        if not (project and run and key and ws):
            return
        try:
            u = tmpl.format(workspace=ws, project=project, key=key)
        except (KeyError, IndexError):
            return
        # the run key travels through the table folded, because a project
        # reaches these files spelled two ways (`dogdetection`/`DogDetection`)
        out.setdefault(f'{project}/{run}'.lower(), u)

    for proj, d in (st.get('projects') or {}).items():
        b = d.get('best') or {}
        add(proj, b.get('run'), b.get('key'), reg_ws)
        for c in (d.get('candidates') or ()):
            add(proj, c.get('run'), c.get('key'), reg_ws)

    confusion_index()          # loads/refreshes the experiment index too
    ws = _CONF.get('ws') or reg_ws
    for k, v in (_CONF.get('exp') or {}).items():
        if not isinstance(v, dict) or not v.get('key') or not ws:
            continue
        # the lookup key stays as the TRACKER spells it (the run directory's
        # parent); the URL takes the project as COMET spells it, and the two
        # differ by case for every detector run
        proj, _, run = str(k).rpartition('/')
        try:
            out.setdefault(str(k).lower(), tmpl.format(
                workspace=ws, project=v.get('comet_project') or proj,
                key=v['key']))
        except (KeyError, IndexError):
            continue
    return out


def _is_bg(label, diag):
    """Is this class ultralytics' structural "nothing was here" pseudo-class?

    The NAME alone is not enough. In a detection matrix `background` is a
    bookkeeping row whose diagonal is zero by construction -- there is no
    correctly detecting nothing -- and its rates are undefined. But a
    classifier can be trained with a real class called background, and that
    one has a diagonal like any other: judging by name alone reported 55
    correct predictions and their recall as em-dashes. The structural zero is
    the actual invariant, so test for it.
    """
    return str(label).strip().lower() == 'background' and not diag


def _conf_stats(labels, matrix):
    """Per-class precision and recall, given rows=predicted, cols=true.

    Which way round the matrix sits is the whole ballgame here: with rows as
    the prediction, a ROW sums to everything the model called that class (so
    precision) and a COLUMN sums to everything that truly was it (so recall).
    Transposing them silently swaps the two, and a model that misses half the
    dogs would read as one that over-calls them.
    """
    n = len(labels)
    rows = [sum(matrix[i]) for i in range(n)]
    cols = [sum(matrix[i][j] for i in range(n)) for j in range(n)]
    # 'background' is not a class the model can be right about. In a detection
    # matrix its row is the misses and its column the false alarms, and its
    # diagonal is zero BY CONSTRUCTION -- there is no such thing as correctly
    # detecting nothing. Computing rates off that zero printed "0.0% precision,
    # 0.0% recall" next to background, which reads as a catastrophic failure
    # rather than a cell that has no meaning.
    prec, rec = [], []
    for i in range(n):
        undef = _is_bg(labels[i], matrix[i][i])
        prec.append(None if undef or not rows[i] else matrix[i][i] / rows[i])
        rec.append(None if undef or not cols[i] else matrix[i][i] / cols[i])
    return rows, cols, prec, rec


def _pct(x):
    return '&mdash;' if x is None else f'{x * 100:.1f}%'


def render_confusion(r):
    """One run's confusion matrix, drawn in the dashboard's own palette.

    Ultralytics also writes a confusion_matrix.png, and it is deliberately not
    what is shown: it is a light-background raster of a fixed size, so it
    cannot be themed, hovered, or read for the derived rates that are the
    reason to look at a confusion matrix at all.
    """
    got = confusion_for(run_key(r))
    if not got:
        return ''
    labels = got.get('labels') or []
    matrix = got.get('matrix') or []
    n = len(labels)
    if not n or len(matrix) != n or any(len(row) != n for row in matrix):
        return ''
    rows, cols, prec, rec = _conf_stats(labels, matrix)
    # Counted down the columns of the REAL classes. Summing every cell counts
    # the background column too, and in a detection matrix that column is the
    # false positives the model invented -- not crops the split contains. It
    # made one split report three different sizes: birds-yolov9e16, -yolov8n
    # and -yolov8n2 all score against 1,121 instances and the header read
    # 1,235, 1,251 and 1,271, moving only with each model's false-alarm count.
    # A classify matrix has no background column, so nothing changes there.
    real = [j for j in range(n) if not _is_bg(labels[j], matrix[j][j])]
    total = sum(cols[j] for j in real)
    if not total:
        return ''
    correct = sum(matrix[j][j] for j in real)
    invented = sum(rows) - total

    head = [f'<th class="cx"></th><th class="cx cxax" colspan="{n}">'
            f'true class &rarr;</th><th class="cx"></th>']
    sub = ['<th class="cx cxax cxrow">predicted &darr;</th>']
    for j in range(n):
        sub.append(f'<th class="cxt" title="{esc_html(labels[j])}: '
                   f'{cols[j]} in the validation set">'
                   f'{esc_html(labels[j])}</th>')
    sub.append(
        '<th class="cxt cxr hcue"'
        + _t('Of everything the model CALLED this class, the share that really '
             'was it. Read along a row. The diagonal cell above is the other '
             'half of the story -- recall, the share of everything that really '
             'was this class that the model found. A model can reach high '
             'precision by only ever calling the easy cases.')
        + '>precision</th>')

    body = []
    for i in range(n):
        cells = [f'<th class="cxl" title="the model predicted '
                 f'{esc_html(labels[i])} {rows[i]} times">'
                 f'{esc_html(labels[i])}</th>']
        for j in range(n):
            v = matrix[i][j]
            # Normalised down each column, which is the standard form and the
            # one ultralytics' own confusion_matrix_normalized.png uses: a
            # column is one true class, so the cell reads "this share of the
            # real dogs was called X". Raw counts cannot be compared between
            # columns when the classes are different sizes, and ours are.
            share = (v / cols[j]) if cols[j] else None
            agree = (i == j) and not _is_bg(labels[i], matrix[i][i])
            hue = 'var(--green)' if agree else 'var(--red)'
            # tint follows the share, floored so a small but real mistake stays
            # visible rather than fading into the panel
            a = 0.0 if not v or share is None else max(0.13, share ** 0.6)
            what = ('correctly called' if i == j else 'wrongly called')
            # the background diagonal is the same undefined cell the rates
            # skip -- printing "0.0%" there says the model failed at something
            # it was never asked to do
            body_txt = ('&mdash;' if share is None or (i == j and not agree)
                        else f'{share * 100:.1f}%')
            cells.append(
                f'<td class="cxc{" dg" if agree else ""}{" z" if not v else ""}"'
                f' style="--w:{a:.3f};--h:{hue}"'
                f' title="{v:,} of the {cols[j]:,} true {esc_html(labels[j])} '
                f'were {what} {esc_html(labels[i])}">'
                f'{body_txt}</td>')
        if prec[i] is None:
            why = ('Not defined for background: its diagonal is zero by '
                   'construction, so there is nothing to take a share of.'
                   if _is_bg(labels[i], matrix[i][i]) else
                   f'The model never predicted {labels[i]}.')
            cells.append(f'<td class="cxn hcue"{_t(why)}>{_pct(prec[i])}</td>')
        else:
            cells.append(
                f'<td class="cxn hcue"'
                + _t(f'The model called {rows[i]:,} crops '
                     f'{labels[i]}; {matrix[i][i]:,} of them really were '
                     f'({prec[i] * 100:.1f}%). The other '
                     f'{rows[i] - matrix[i][i]:,} are the red cells across '
                     f'this row.')
                + f'>{_pct(prec[i])}</td>')
        body.append(f'<tr>{"".join(cells)}</tr>')
    # NOT recall: normalising down the column makes the diagonal cell recall
    # already, so a recall row printed the same two numbers a few pixels below
    # themselves. What normalising actually hides is how many crops each column
    # stands for -- 81.7% of a class means something different at 169 than at
    # 12 -- so the bottom row carries the support instead.
    foot = ['<th class="cxl cxr hcue"'
            + _t('How many crops in the validation set really were each class, '
                 'and for a background column how many false alarms the model '
                 'raised. The percentages above are shares of these, so a '
                 'column with few crops moves in big jumps.')
            + '>crops</th>']
    for j in range(n):
        bgcol = _is_bg(labels[j], matrix[j][j])
        foot.append(f'<td class="cxn hcue"'
                    + _t(f'{cols[j]:,} detections the model made where there '
                         f'was nothing to find -- false alarms, not crops the '
                         f'split contains.' if bgcol else
                         f'{cols[j]:,} crops in the validation set really were '
                         f'{labels[j]}.')
                    + f'>{cols[j]:,}</td>')
    foot.append('<td class="cxn"></td>')

    src = got.get('experiment')
    note = (f' &middot; from Comet run {esc_html(src)}' if src else '')
    bg_note = ('' if not any(_is_bg(labels[i], matrix[i][i])
                            for i in range(n)) else
               ' The background row counts what the detector missed and the '
               'background column what it invented; there is no correctly '
               'detecting nothing, so that class has no precision or recall.')
    return (f'<div class="cxwrap"><div class="cxhead">'
            f'<b>Confusion matrix</b>'
            f'<span class="cxsub">normalised by true class &middot; '
            f'{total:,} labelled instances &middot; '
            f'{correct / total * 100:.1f}% found'
            f'{f" &middot; {invented:,} false alarms" if invented else ""}'
            f'{note}</span></div>'
            f'<div class="cxscroll"><table class="cx">'
            f'<thead><tr>{"".join(head)}</tr><tr>{"".join(sub)}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody>'
            f'<tfoot><tr>{"".join(foot)}</tr></tfoot></table></div>'
            # Folded. It is a note you read once to trust the orientation,
            # not a paragraph the matrix has to be read past every time.
            f'<details class="cxfoot"><summary>how to read this</summary>'
            f'<p>Each column is one true class and sums to 100%, so a cell '
            f'reads &ldquo;this share of the real X was called Y&rdquo; '
            f'&mdash; which makes the diagonal each class&rsquo;s recall. '
            f'Hover a cell for the raw count.</p>'
            f'<p>Rows are what the model predicted, columns what the crop '
            f'actually was. Comet labels its rows &ldquo;Actual Category&rdquo;; '
            f'for an ultralytics matrix that is wrong, and believing it would '
            f'swap every miss with a false alarm.{bg_note}</p></details>'
            f'</div>')


def sweep_db_path():
    """The unified DuckDB file, resolved at render time. Never a constant:
    this repo is public and the store lives on a drive specific to one box."""
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        import build_sqldb
        return build_sqldb.default_db(build_sqldb.detect_root())
    except Exception:
        return None


def _db_facts(path):
    """(built_at, images) from the database's own _meta, or (None, None).

    Read-only and best-effort: a build in progress holds the write lock, and
    the panel should still show the path rather than fail because someone is
    refreshing it.
    """
    if not path or not os.path.exists(path):
        return (None, None)
    try:
        import duckdb
        con = duckdb.connect(path, read_only=True)
        try:
            got = dict(con.execute(
                "SELECT key, value FROM _meta WHERE key IN "
                "('built_at', 'images_at_build')").fetchall())
        finally:
            con.close()
        return (got.get('built_at'), got.get('images_at_build'))
    except Exception:
        return (None, None)


# ── the dog-bin gate over the whole store ───────────────────────────────────
# tools/detect/gate_store.py judges every detection the sweep committed. It
# publishes no status of its own, and does not need to: it writes one parquet
# shard per 20,000 images, so what has actually been done is on disk. Reading
# that is ground truth, where a self-reported counter is a claim -- and it
# needs no change to a job already twelve hours into a run.
GATE_DIR = os.path.join(REPO, 'data', 'gate')
# Mirrors STAGES in tools/detect/gate_store.py, which is the authority. Only
# what the PANEL needs is here: where the shards are, what the positive class
# is called, and which stage has to finish before this one can start. The two
# lists are checked against each other by a guard rather than kept in step by
# hand -- they are read by different interpreters and cannot import each other.
# `card` and `hint` were here too, and nothing read them: the page is static
# HTML, so its labels live in the markup, and a second copy on the server was
# a source of truth that no code consulted and no guard could keep honest.
GATE_STAGES = {
    'gate': {'dir': 'gate', 'title': 'dog-bin gate', 'positive': 'dog',
             'project': 'dog-bin', 'feeds_on': None},
    'leash': {'dir': 'leash', 'title': 'leash model', 'positive': 'leashed',
              'project': 'leash-models', 'feeds_on': 'gate'},
}
_GATE = {}                     # per stage: {'at': .., 'doc': ..}
# A shard is immutable once written -- the runner builds it under a dot-name
# and os.replace()s it into place, and a resumed run skips the indices it
# already has. So a file only ever needs reading ONCE, and the scan costs one
# glob plus a footer per file that is new since the last call. That is what
# makes a 2-second window affordable: with a 20-second cache a shard landing
# could sit invisible for twenty seconds after the fact, which on a panel that
# only moves when a shard lands is most of the time between moves.
_GATE_FILES = {}
GATE_TTL_S = 2


def gate_dir(stage='gate', root=None):
    """A stage's directory: under data/, or under `root` for a pass over a
    store that is not live yet (gate_store's $GATE_ROOT)."""
    return os.path.join(root or os.path.join(REPO, 'data'),
                        GATE_STAGES[stage]['dir'])


def _gate_activity(d):
    """Newest mtime of anything a run writes in a stage dir, 0 if none."""
    import glob
    newest = 0.0
    for f in ([os.path.join(d, 'plan.json'), os.path.join(d, 'progress.json')]
              + glob.glob(os.path.join(d, '*-*.parquet'))):
        try:
            newest = max(newest, os.path.getmtime(f))
        except OSError:
            pass
    return newest


def side_gate_root(stage='gate'):
    """The stages root of a gate/leash pass over a side store, or None.

    A candidate detector's boxes are judged under their own root
    (data/gate_<store>/, gate_store's $GATE_ROOT) so data/gate keeps the live
    store's verdicts. The panel read data/ only, so that pass was invisible.
    Shown -- the way the sweep panel shows a side-store sweep -- while it is
    running or newer than the live record; never a root without a plan.
    """
    import glob
    data = os.path.join(REPO, 'data')
    live = _gate_activity(gate_dir(stage))
    best, best_t = None, 0.0
    for r in sorted(glob.glob(os.path.join(data, 'gate_*'))):
        if not os.path.isfile(os.path.join(gate_dir(stage, r), 'plan.json')):
            continue
        t = _gate_activity(gate_dir(stage, r))
        if (gate_pids(stage, r) or t > live) and t >= best_t:
            best, best_t = r, t
    return best


def _gate_shards(stage='gate', root=None):
    """The written record, read incrementally."""
    now = time.time()
    key = stage if root is None else f'{stage}@{root}'
    memo = _GATE.setdefault(key, {'at': 0.0, 'doc': None})
    files = _GATE_FILES.setdefault(key, {})
    if memo['doc'] is not None and now - memo['at'] < GATE_TTL_S:
        return memo['doc']
    d, pre = gate_dir(stage, root), GATE_STAGES[stage]['dir']
    doc = None
    try:
        with open(os.path.join(d, 'plan.json')) as fh:
            plan = json.load(fh)
    except (OSError, ValueError):
        memo.update(at=now, doc=doc)
        return doc
    try:
        import glob

        import pyarrow.parquet as pq
    except Exception:
        memo.update(at=now, doc=doc)
        return doc
    fs = sorted(glob.glob(os.path.join(d, f'{pre}-*.parquet')))
    for f in fs:
        try:
            mt = os.path.getmtime(f)
        except OSError:
            continue
        if files.get(f, (None,))[0] == mt:
            continue
        try:
            # Both numbers in one pass, once per shard for the life of the
            # process. Counting dogs used to mean re-reading a label column
            # every 20 seconds, which is why it was limited to the newest
            # three shards and why the share was a sample rather than the
            # whole record -- read once, it can be all of it.
            # and which model wrote them, so a re-run can say what it is
            # replacing; a shard from before the stamp counts as unknown
            have = pq.ParquetFile(f).schema_arrow.names
            t = pq.read_table(f, columns=['label'] + (
                ['model'] if 'model' in have else []))
            col = t.column('label').to_pylist()
            pos = GATE_STAGES[stage]['positive']
            by = {}
            for m in (t.column('model').to_pylist() if 'model' in have
                      else ['unknown'] * len(col)):
                by[m or 'unknown'] = by.get(m or 'unknown', 0) + 1
            files[f] = (mt, len(col), sum(1 for v in col if v == pos), by)
        except Exception:
            continue
    for f in list(files):                # a shard that went away is not a fact
        if f not in fs:
            files.pop(f, None)
    rows = sum(v[1] for v in files.values())
    dogs = sum(v[2] for v in files.values())
    models = {}
    for v in files.values():
        for m, k in v[3].items():
            models[m] = models.get(m, 0) + k
    seen = rows
    times = sorted(v[0] for v in files.values())
    total = int(plan.get('rows') or 0)
    images = int(plan.get('images') or 0)
    # The runner shards by IMAGE and skips any shard index whose file is
    # already there, so "every planned shard exists" is the same test it uses
    # to decide there is nothing left to do. Rows are not that test: a frame it
    # could not decode, or a drive that dropped mid-run, leaves a shard a few
    # rows short that no rerun can ever top up -- and two missing rows out of
    # 4.7M then blocked the leash stage forever while the panel read 100.0%.
    # The size is whatever the job pinned on its first run; the plan's value is
    # the fallback for a job written before that pin existed.
    try:
        with open(os.path.join(d, 'shard_size')) as fh:
            per_shard = int(fh.read().strip())
    except (OSError, ValueError):
        per_shard = int(plan.get('shard_rows') or 0)
    shards_total = -(-images // per_shard) if images and per_shard else 0
    # rate from the shard timestamps: the run writes one every few minutes,
    # so the last handful is a real recent throughput and not a lifetime mean
    rate = sus = 0.0
    per = (rows / len(files)) if files else 0
    if len(times) >= 2:
        # Measured over the gaps BETWEEN shards, not first-to-last mtime.
        # Stop/Resume is an ordinary workflow here -- the gate shares the GPU
        # with training, so an overnight stop is the usual reason to press it
        # -- and spanning the whole run counted those hours as working time:
        # after a 12 h pause the ETA card read 22 h for work with 10 h left.
        # A gap far longer than the usual one is a pause, so it and the shard
        # that closed it are dropped rather than averaged in.
        gaps = sorted(b - a for a, b in zip(times, times[1:]))
        typical = gaps[len(gaps) // 2]
        kept = [g for g in gaps if 0 < g <= 5 * typical]
        if kept:
            sus = per * len(kept) / sum(kept)
        k = min(len(times) - 1, 5)
        span = times[-1] - times[-1 - k]
        if span > 0:
            rate = per * k / span
    doc = {'rows': rows, 'total': total, 'shards': len(files),
           'shards_total': shards_total,
           # a plan too old to say how many shards it wants falls back to the
           # row test, which is what this was before
           'done': (len(files) >= shards_total if shards_total
                    else bool(total) and rows >= total),
           'dogs': dogs, 'seen': seen, 'last': times[-1] if times else 0.0,
           'rate': rate, 'sustained': sus,
           'model': plan.get('model') or 'dog-bin gate',
           'models': models,
           'images': images,
           'created': plan.get('created') or ''}
    memo.update(at=now, doc=doc)
    return doc


def _gate_beat(stage='gate', root=None):
    """What the run is doing BETWEEN shards.

    A shard is 20,000 frames, so on a cold start the footers say nothing for
    several minutes: the panel read 0%, 0 judged, no rate and no share while
    sixteen decoders were flat out, and pressing Run looked like it had done
    nothing. The shards stay the record; this fills the gap between them, and
    only while it is fresh enough to be about a process that still exists (a
    killed run cannot clean up after itself). Read every call, never cached --
    it is the one part of this panel that changes by the second.
    """
    try:
        with open(os.path.join(gate_dir(stage, root), 'progress.json')) as fh:
            b = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(b, dict):
        return None
    try:
        fresh = time.time() - float(b.get('updated') or 0) <= 30.0
    except (TypeError, ValueError):
        return None
    return b if fresh else None


def gate_upstream(stage, root=None):
    """How far the stage this one FEEDS ON has got, or None.

    The leash model judges the gate's dogs, so it cannot be planned until the
    gate is done: shard numbering is fixed at plan time, and a plan built
    early would permanently omit every dog the gate had not reached. The panel
    has to be able to say that rather than offer a button that fails.
    """
    up = GATE_STAGES[stage]['feeds_on']
    if not up:
        return None
    s = _gate_shards(up, root)
    if s is None:
        return {'stage': up, 'title': GATE_STAGES[up]['title'],
                'rows': 0, 'total': 0, 'shards': 0, 'shards_total': 0,
                'ready': False}
    return {'stage': up, 'title': GATE_STAGES[up]['title'],
            'rows': s['rows'], 'total': s['total'],
            'shards': s['shards'], 'shards_total': s['shards_total'],
            'ready': s['done']}


def gate_progress(stage='gate', root=None):
    """How far a stage has got: the shards it has written, plus the shard it
    is in the middle of."""
    if stage not in GATE_STAGES:
        return {'ever': False, 'error': f'unknown stage {stage}'}
    shards = _gate_shards(stage, root)
    up = gate_upstream(stage, root)
    if shards is None:
        return {'ever': False, 'stage': stage, 'upstream': up,
                'planned': False}
    beat = _gate_beat(stage, root) or {}
    rows = shards['rows'] + int(_num_or(beat.get('rows_flight'), 0))
    total, dogs, seen = shards['total'], shards['dogs'], shards['seen']
    rate, sus = shards['rate'], shards['sustained']
    if beat:
        # measured by the run itself, not inferred from file timestamps
        rate = _num_or(beat.get('box_s'), 0.0)
        if not sus:
            sus = rate
        # Real counts, not a share and a 1.0 -- the panel shows both the
        # percentage and the two numbers under it, and a synthesised
        # denominator would put "0.213 of 1 boxes" in the tooltip.
        boxes = _num_or(beat.get('boxes'), 0)
        if seen <= 0 and boxes > 0:
            # `dogs` is newer than `dog_share`. A run started before it
            # existed keeps publishing the share, and reading the absent
            # count as zero would report a gate that calls nothing a dog --
            # so the count is derived from the share when it has to be.
            n = beat.get('dogs')
            dogs = (_num_or(n, 0) if n is not None
                    else round(_num_or(beat.get('dog_share'), 0) * boxes))
            seen = boxes
    left = max(0, total - rows)
    warm = bool(shards['last']) and (time.time() - shards['last']) < 900
    return {'ever': bool(shards['shards']) or total > 0,
            'stage': stage, 'planned': True, 'upstream': up,
            'running': bool(beat) or warm,
            # every planned shard is on disk: the stage is finished, which is
            # not the same as one stopped at shard 82 even though both have
            # no process behind them
            'done': shards['done'],
            'rows': rows, 'total': total, 'shards': shards['shards'],
            'shards_total': shards['shards_total'],
            'pct': (rows / total) if total else 0,
            'dog_share': (dogs / seen) if seen else None,
            # the two numbers the share is made of: a percentage alone cannot
            # say whether it is drawn from a thousand boxes or four million
            'dogs': int(dogs) if seen else None,
            'dogs_of': int(seen) if seen else None,
            'rate': round(rate, 1), 'sustained': round(sus, 1),
            'eta_s': (left / sus) if sus > 0 else None,
            'model': shards['model'], 'images': shards['images'],
            # frames opened, which moves every second -- the judged count only
            # moves when a shard lands, and a run whose first shard is still
            # minutes away needs something true to show
            'images_done': int(_num_or(beat.get('images'), 0)) if beat else None,
            'img_s': _num_or(beat.get('img_s'), 0.0) if beat else None,
            'created': shards['created']}


# ── drive health ────────────────────────────────────────────────────────────
# The harvest is spread across six roots on separate disks, and the two ways
# that goes wrong are silent. A drive that is not mounted does not error: the
# catalog simply finds no cells under it and every region it held reads as
# zero. A drive that is full does not error either until a write fails, by
# which point a sweep has been dropping frames for hours.
#
# Both are visible in one number each -- is it there, and how much room is
# left -- so this section is one row per drive and nothing else. Where each
# region's data lives is a different question, and the section above answers
# it.
DRIVE_TIGHT_PCT = 0.90        # used share at which a disk needs attention
DRIVE_TIGHT_GB = 50.0         # ...or an absolute floor, whichever bites first
# SMART is read, never started. `smartctl -H` asks the drive for the verdict it
# already holds; it does not unmount, does not interrupt I/O and does not touch
# the filesystem. `smartctl -t`, which would START a self-test, is deliberately
# not used anywhere here.
SMART_CACHE = os.path.join(REPO, 'data', 'dashboard', 'drive_smart.json')
SMART_TTL_S = 900
SMART_CACHE_V = 2       # bumped when the cached shape changes
SMART_TIMEOUT_S = 12


def _mount_devices():
    """{mountpoint: (device, bus)} from lsblk, or {} if it is not there."""
    out = {}
    try:
        got = subprocess.run(['lsblk', '-J', '-o', 'NAME,PATH,TRAN,MOUNTPOINT'],
                             capture_output=True, text=True, timeout=15)
        tree = json.loads(got.stdout or '{}')
    except (OSError, ValueError, subprocess.SubprocessError):
        return out

    def walk(nodes, bus=None):
        for n in nodes:
            b = n.get('tran') or bus
            if n.get('mountpoint'):
                out[n['mountpoint']] = (n.get('path'), b)
            walk(n.get('children') or [], b)
    walk(tree.get('blockdevices') or [])
    return out


def _device_for(path, mounts):
    """(device, bus) holding `path`, by longest mountpoint match.

    realpath FIRST. One of these roots is a symlink onto another disk, and
    matching the literal path walked up to '/' instead -- reporting the root
    filesystem's device, and its SMART verdict, for an 18 TB drive.
    """
    real = os.path.realpath(path)
    best = ''
    for mp in mounts:
        if (real == mp or real.startswith(mp.rstrip(os.sep) + os.sep)) \
                and len(mp) > len(best):
            best = mp
    return mounts.get(best, (None, None))


ATA_WANT = {5: ('reallocated', 'sectors the drive had to move'),
            197: ('pending', 'sectors it cannot read and has not moved yet'),
            198: ('uncorrectable', 'sectors it gave up on'),
            199: ('CRC errors', 'garbled transfers — usually the cable or the '
                                'USB bridge, not the disk')}


def _num(x):
    try:
        return int(str(x).split()[0].split('h')[0])
    except (TypeError, ValueError, IndexError):
        return None


def _smart_facts(doc):
    """[(label, value, level)] — what the drive says about its own wear.

    The same four questions whichever kind of disk answered: how hot, how long
    it has been running, how worn, and how much damage it has already found.
    NVMe and ATA report those under completely different names, so they are
    normalised here rather than in the markup.
    """
    out = []
    t = ((doc.get('temperature') or {}).get('current'))
    # 0 is what a bridge returns when it did not really answer, not a drive
    # sitting at freezing; showing it as a reading would be inventing one
    if t:
        out.append((f'{t} \u00b0C', 'temperature',
                    'bad' if t >= 65 else 'warn' if t >= 55 else 'ok'))
    hrs = ((doc.get('power_on_time') or {}).get('hours'))
    if hrs:
        yrs = hrs / 8760.0
        out.append((f'{yrs:.1f} yr powered' if yrs >= 1
                    else f'{hrs:,} h powered', 'how long it has been running',
                    'ok'))
    nv = doc.get('nvme_smart_health_information_log') or {}
    if nv:
        w = nv.get('percentage_used')
        if w is not None:
            out.append((f'{w}% worn', 'share of its rated write life used',
                        'bad' if w >= 90 else 'warn' if w >= 80 else 'ok'))
        sp = nv.get('available_spare')
        if sp is not None and sp < 100:
            out.append((f'{sp}% spare', 'spare blocks left',
                        'bad' if sp < 20 else 'warn'))
        me = nv.get('media_errors')
        if me is not None:
            out.append((f'{me:,} media error' + ('' if me == 1 else 's'),
                        'unrecoverable data errors',
                        'bad' if me else 'ok'))
        us = nv.get('unsafe_shutdowns')
        if us:
            out.append((f'{us:,} unsafe shutdowns',
                        'lost power with writes in flight', 'ok'))
        return out
    for a in ((doc.get('ata_smart_attributes') or {}).get('table') or []):
        want = ATA_WANT.get(a.get('id'))
        if not want:
            continue
        v = _num((a.get('raw') or {}).get('string'))
        if v is None:
            continue
        label, why = want
        # a zero here is the good news and worth stating; a non-zero one is
        # the whole reason to read SMART at all
        lvl = 'ok' if v == 0 else ('warn' if a['id'] == 199 else 'bad')
        out.append((f'{v:,} {label}', why, lvl))
    return out


def _smart_read(dev, bus):
    """('passed'|'failing'|'unreadable', detail) for one device.

    Read-only: -H returns the drive's own stored self-assessment. USB bridges
    often need to be told how to talk to the disk behind them, so one retry
    with -d sat before giving up -- that is still a read.
    """
    sm = shutil.which('smartctl')
    if not dev or not sm:
        return 'unreadable', 'smartctl is not installed', []
    # Unprivileged first, and only then through sudo -n -- which fails
    # immediately when no rule grants it rather than waiting on a password
    # prompt no page build could answer. Without this second form the sudoers
    # rule the section asks for would change nothing: the rule permits
    # `sudo smartctl`, and nothing here was running sudo.
    base = ['-H', '-j', '-A']
    # `-d sat` for every device, not just the ones lsblk calls USB. Auto
    # detection answers for three of the six roots with a verdict and an empty
    # attribute table -- including one on a plain SATA port -- and an empty
    # table reads as a healthy drive with nothing to report, which is the one
    # thing SMART must never be mistaken for.
    tries = [[sm] + base + [dev], [sm] + base + ['-d', 'sat', dev]]
    tries += [['sudo', '-n'] + t for t in list(tries)]
    last, best = '', None
    for argv in tries:
        try:
            got = subprocess.run(argv, capture_output=True, text=True,
                                 timeout=SMART_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            return 'unreadable', 'smartctl could not be run', []
        try:
            doc = json.loads(got.stdout or '{}')
        except ValueError:
            doc = {}
        st = (doc.get('smart_status') or {})
        if 'passed' in st:
            got = ('passed' if st['passed'] else 'failing',
                   'the drive reports itself FAILING — replace it'
                   if not st['passed'] else '', _smart_facts(doc))
            # a verdict with no attributes behind it is worth keeping only
            # until something fuller answers
            if got[2]:
                return got
            best = best or got
            continue
        msgs = ' '.join(m.get('string', '')
                        for m in (doc.get('smartctl') or {}).get('messages')
                        or [])
        last = msgs or (got.stderr or '').strip() or 'no verdict returned'
        if 'permission' in last.lower() and argv[0] == 'sudo':
            # sudo refused too: the rule is absent, so stop asking
            return best or ('unreadable', 'needs root', [])
        if 'sudo:' in last.lower() or 'a password is required' in last.lower():
            return best or ('unreadable', 'needs root', [])
    return best or ('unreadable', last[:120], [])


def drive_smart(force=False):
    """{device: {state, detail}}, cached — one probe per drive per 15 minutes.

    Cached because the page rebuilds far more often than a disk's verdict
    changes, and six subprocess round trips inside a page build is a cost paid
    for nothing.
    """
    now = time.time()
    if not force:
        try:
            with open(SMART_CACHE) as fh:
                doc = json.load(fh)
            # versioned: a cache written before the attributes were collected
            # would keep every card factless until it aged out on its own
            if (doc.get('v') == SMART_CACHE_V
                    and now - float(doc.get('at') or 0) < SMART_TTL_S):
                return doc.get('by_device') or {}
        except (OSError, ValueError, TypeError):
            pass
    mounts = _mount_devices()
    by_dev = {}
    for _label, root in sorted(_grid_roots().items()):
        dev, bus = _device_for(root, mounts)
        if not dev or dev in by_dev:
            continue
        state, detail, facts = _smart_read(dev, bus)
        by_dev[dev] = {'state': state, 'detail': detail, 'bus': bus,
                       'facts': facts}
    try:
        os.makedirs(os.path.dirname(SMART_CACHE), exist_ok=True)
        tmp = SMART_CACHE + '.tmp'
        with open(tmp, 'w') as fh:
            json.dump({'v': SMART_CACHE_V, 'at': now,
                       'by_device': by_dev}, fh)
        os.replace(tmp, SMART_CACHE)
    except OSError:
        pass
    return by_dev


def _drive_free(path):
    """(total, used, free) bytes for the filesystem holding `path`, or None."""
    try:
        u = shutil.disk_usage(path)
        return u.total, u.used, u.free
    except OSError:
        return None


# ── the machine itself ──────────────────────────────────────────────────────
# Every long job on this box is one of three things: waiting on a disk,
# waiting on the CPU, or waiting on the GPU. Which one decides whether a knob
# is worth turning, and the answer is not guessable -- the gate runs at 75
# boxes/s with the GPU at 0%, because decoding an 8000x4000 panorama is 98% of
# the work and the card is idle waiting for pixels. So the four figures here
# are chosen to answer that question rather than to fill a row of gauges.
_CPU = {'t': 0.0, 'idle': 0.0, 'total': 0.0, 'pct': None}
# The card is sampled CONTINUOUSLY, not once per request, and this is the
# whole reason the panel is worth having. Measured on this box while the gate
# ran: 44 readings over 22 s came back 0, 0, 0, ... 63, 0, 0, 29 -- forty
# zeroes and four bursts. The work is real (mean 4.2%) but it arrives in
# fractions of a second between long decode stalls, so a reading taken at the
# moment a browser happens to ask lands on a zero nine times in ten. The card
# read "0%" forever and looked broken. A window, not a glance.
_GPU = {'proc': None, 'samples': None, 'meta': {}, 'retry_at': 0.0,
        'lock': threading.Lock()}
GPU_WINDOW = 30          # readings kept; nvidia-smi -l 1 gives one a second
GPU_RETRY_S = 60.0       # a box with no card must not respawn nvidia-smi hourly


def _gpu_reader(proc):
    """Drain one nvidia-smi -l 1 into the ring. Runs until the pipe closes."""
    try:
        for line in proc.stdout:
            f = [x.strip() for x in line.split(',')]
            if len(f) < 7:
                continue
            _GPU['meta'] = {'name': f[0],
                            'mem_used': _num_or(f[2], None),
                            'mem_total': _num_or(f[3], None),
                            'temp': _num_or(f[4], None),
                            'power': _num_or(f[5], None),
                            'power_max': _num_or(f[6], None)}
            u = _num_or(f[1], None)
            if u is not None and _GPU['samples'] is not None:
                # stamped, because "the last thirty readings" is only the last
                # half minute while they keep arriving -- an nvidia-smi that
                # wedges with its pipe open leaves `proc` set, so nothing here
                # respawns and nothing else could age the window out
                _GPU['samples'].append((time.time(), u))
    except Exception:
        pass
    finally:
        with _GPU['lock']:
            if _GPU['proc'] is proc:
                _GPU['proc'] = None
                # the window goes with the process it was read from. Left
                # behind, a dead reader's last frame was served as the live
                # card for the whole back-off -- 90% util and "gpu bound" in
                # the header from an nvidia-smi that had already exited
                _GPU['samples'] = None
                _GPU['meta'] = {}
                _GPU['retry_at'] = time.time() + GPU_RETRY_S


def _gpu_start():
    """One long-lived nvidia-smi for the life of the server. Forking one per
    request cost 30 ms of a 2 s poll and still only bought a single glance."""
    with _GPU['lock']:
        if _GPU['proc'] is not None or time.time() < _GPU['retry_at']:
            return
        try:
            proc = subprocess.Popen(
                ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,'
                 'memory.total,temperature.gpu,power.draw,power.limit',
                 '--format=csv,noheader,nounits', '-l', '1'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1)
        except (OSError, ValueError):
            _GPU['retry_at'] = time.time() + GPU_RETRY_S
            return
        _GPU['proc'] = proc
        _GPU['samples'] = collections.deque(maxlen=GPU_WINDOW)
        threading.Thread(target=_gpu_reader, args=(proc,), daemon=True).start()


def _cpu_pct():
    """Busy share since the last SAMPLE. /proc/stat is a set of counters since
    boot, so a single read says what the machine has averaged over days --
    only the delta between two reads is about now.

    The window is held at a second minimum whatever the request rate. The
    delta is consumed by whoever reads it, so two open tabs polling every two
    seconds would have measured alternating one-second windows, and ten of
    them windows short enough to be mostly scheduling noise. The sampling
    cadence has to be the server's, not the audience's.
    """
    # On time, not on "have we got a number yet": gating on the latter let the
    # call right after the baseline through, and it measured a window of
    # microseconds -- one scheduler tick either way reads as 0% or 100%.
    if _CPU['t'] and time.time() - _CPU['t'] < 1.0:
        return _CPU['pct']
    try:
        with open('/proc/stat') as fh:
            parts = fh.readline().split()
    except OSError:
        return None
    if len(parts) < 5 or parts[0] != 'cpu':
        return None
    try:
        v = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    total = sum(v)
    idle = v[3] + (v[4] if len(v) > 4 else 0.0)     # idle + iowait
    first = _CPU['total'] <= 0
    dt, di = total - _CPU['total'], idle - _CPU['idle']
    _CPU.update(t=time.time(), idle=idle, total=total)
    # The first call has nothing to subtract from, and the delta against zero
    # is the counter itself -- the machine's average since BOOT, which on a
    # box that has been up for days is a small number that looks like an
    # answer. One tick of "unknown" beats a plausible wrong number.
    if first or dt <= 0:
        return None if first else _CPU['pct']
    _CPU['pct'] = max(0.0, min(100.0, 100.0 * (1.0 - di / dt)))
    return _CPU['pct']


def _meminfo():
    """Bytes: (total, available, swap_total, swap_free). MemAvailable, not
    MemFree -- the page cache is free memory that happens to be useful, and
    counting it as used reports 60 GB in use on an idle box."""
    want = {'MemTotal': 0, 'MemAvailable': 0, 'SwapTotal': 0, 'SwapFree': 0}
    try:
        with open('/proc/meminfo') as fh:
            for line in fh:
                k, _, rest = line.partition(':')
                if k in want:
                    want[k] = float(rest.split()[0]) * 1024.0
    except (OSError, IndexError, ValueError):
        return None
    return want


def _pressure(kind):
    """PSI: the share of the last 10 s in which EVERY task was stalled on this
    resource. `full` is the honest one -- `some` counts a single blocked
    thread on a box with fifteen others working."""
    try:
        with open(f'/proc/pressure/{kind}') as fh:
            for line in fh:
                if line.startswith('full'):
                    for tok in line.split():
                        if tok.startswith('avg10='):
                            return float(tok[6:])
    except (OSError, ValueError):
        pass
    return None


def _gpu():
    """The card over the last half minute. None when there is no card or no
    driver -- a machine without one is not a broken dashboard."""
    _gpu_start()
    now = time.time()
    # readings older than the window are not "the last half minute", they are
    # the last half minute the reader managed before it stopped answering
    s = [u for t, u in list(_GPU['samples'] or ()) if now - t <= GPU_WINDOW]
    if not _GPU['meta'] or not s:
        return None
    doc = dict(_GPU['meta'])
    # The MEAN is the headline: it is what share of the window the card had
    # work, which is the question. The peak goes beside it, because a mean of
    # 4% built from bursts of 63% is a different machine from one sitting at a
    # flat 4%, and only the two together say which this is.
    doc['util'] = sum(s) / len(s)
    doc['util_peak'] = max(s)
    doc['window'] = len(s)
    return doc


def sys_stats():
    """CPU, memory, GPU and what the machine is stalled on. Never raises: a
    missing card or an older kernel means one figure is unknown, not that the
    panel is."""
    m = _meminfo() or {}
    tot, avail = m.get('MemTotal') or 0, m.get('MemAvailable') or 0
    sw_t, sw_f = m.get('SwapTotal') or 0, m.get('SwapFree') or 0
    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = None
    return {'cpu': _cpu_pct(), 'cores': os.cpu_count() or 0, 'load': load1,
            'mem_used': tot - avail, 'mem_total': tot,
            'swap_used': sw_t - sw_f, 'swap_total': sw_t,
            'io_stall': _pressure('io'), 'cpu_stall': _pressure('cpu'),
            'gpu': _gpu(), 'ts': time.time()}


def drive_health():
    """One record per configured root: is it there, is it sound, is there room.

    Never raises. This runs inside the page build, and a drive that has gone
    away is the case it exists to report -- failing the whole dashboard
    because one root is unplugged would hide the answer behind the symptom.
    """
    mounts = _mount_devices()
    smart = drive_smart()
    out = []
    for label, root in sorted(_grid_roots().items()):
        dev, bus = _device_for(root, mounts)
        sm = smart.get(dev) or {}
        rec = {'label': label, 'root': root, 'mounted': os.path.isdir(root),
               'device': dev, 'bus': bus,
               'smart': sm.get('state') or 'unreadable',
               'smart_detail': sm.get('detail') or '',
               'smart_facts': sm.get('facts') or [],
               'total': None, 'used': None, 'free': None}
        if rec['mounted']:
            got = _drive_free(root)
            if got:
                rec['total'], rec['used'], rec['free'] = got
        out.append(rec)
    return out


def _gb(n):
    return n / (1024.0 ** 3)


def _drive_tight(r):
    if not r.get('total'):
        return False
    return (r['used'] / r['total'] >= DRIVE_TIGHT_PCT
            or _gb(r['free']) < DRIVE_TIGHT_GB)


def _drive_verdict(r):
    """(rank, word, class) -- the one thing to know about this drive."""
    if not r['mounted']:
        return 0, 'not mounted', 'bad'
    if r['smart'] == 'failing':
        return 0, 'SMART failing', 'bad'
    if _drive_tight(r):
        return 1, 'nearly full', 'warn'
    return 2, 'healthy', 'ok'


def render_drives():
    """One card per root, worst first. A verdict, then the numbers behind it."""
    rows = drive_health()
    if not rows:
        return ('<div class="mnone">no data/catalog_dirs.txt &mdash; nothing '
                'to check</div>')
    rows.sort(key=lambda r: (_drive_verdict(r)[0], r['label']))

    cards = []
    for r in rows:
        _, word, kind = _drive_verdict(r)
        pct = (r['used'] / r['total']) if r.get('total') else None
        meter = ''
        if pct is not None:
            meter = ('<i class="dhmeter"><i style="width:'
                     + f'{min(100.0, pct * 100):.1f}' + '%"></i></i>')
        # the meter already carries the proportion; a percentage beside it is
        # the third telling of one number
        room = ((f'<b>{_gb(r["free"]):,.0f} GB</b><span> free of '
                 f'{_gb(r["total"]):,.0f} GB</span>') if pct is not None
                else ('<span>capacity unreadable while unmounted</span>'
                      if not r['mounted']
                      else '<span>capacity unreadable</span>'))
        # Only when SMART has something to say. Six cards each reading "SMART
        # passed" is six repetitions of the normal case; that it was read at
        # all is one fact about the whole section, and it is stated once.
        smrow = ''
        if r['smart'] != 'passed':
            sm = ('SMART FAILING' if r['smart'] == 'failing'
                  else 'SMART unavailable')
            smcls = 'bad' if r['smart'] == 'failing' else 'dim'
            why = (f' &middot; {esc_html(r["smart_detail"])}'
                   if r['smart_detail'] else '')
            smrow = f'<div class="dhsm {smcls}">{sm}{why}</div>'
        # What the drive says about its own wear. A zero here is the good
        # news and worth stating -- "0 reallocated" is the reason to keep
        # using the disk -- so the values are shown whatever they are, and
        # only the ones that are not zero take a colour.
        facts = ''.join(
            f'<span class="dhf {lvl}" title="{esc_html(why)}">'
            f'{esc_html(val)}</span>'
            for val, why, lvl in (r.get('smart_facts') or []))
        if facts:
            facts = f'<div class="dhfacts">{facts}</div>'
        cards.append(
            f'<div class="dh {kind}">'
            f'<div class="dhtop"><b class="dhname">{esc_html(r["label"])}</b>'
            f'<span class="dhverdict">{word}</span></div>'
            f'{meter}'
            f'<div class="dhroom">{room}</div>'
            f'{facts}'
            f'{smrow}'
            f'</div>')

    # That SMART was consulted at all is worth one line, so a section with
    # nothing to report cannot be mistaken for one that never checked.
    npass = sum(1 for r in rows if r['smart'] == 'passed')
    nfail = sum(1 for r in rows if r['smart'] == 'failing')
    if nfail:
        lead = (f'<p class="dhlead">SMART reports {nfail} of {len(rows)} '
                f'drive{"" if nfail == 1 else "s"} FAILING</p>')
    elif npass == len(rows):
        lead = f'<p class="dhsum">SMART passed on all {len(rows)} drives</p>'
    elif npass:
        lead = (f'<p class="dhsum">SMART passed on {npass} of {len(rows)} '
                f'&middot; the rest could not be read</p>')
    else:
        lead = '<p class="dhsum">SMART could not be read on any drive</p>'

    note = ''
    if any(r['smart'] == 'unreadable' and r['smart_detail'] == 'needs root'
           for r in rows):
        # The rule is narrow on purpose: one read-only subcommand, no wildcard
        # over smartctl's whole surface, and nothing that could start a test.
        who = esc_html(os.environ.get('USER') or 'you')
        smpath = esc_html(shutil.which('smartctl') or '/usr/sbin/smartctl')
        note = (
            '<p class="dhnote">SMART needs root to read. It is a read-only '
            'query &mdash; it does not unmount anything, interrupt I/O or '
            'touch the filesystem &mdash; but the kernel still gates it. '
            'Grant just that one command in its own drop-in file, which '
            '<code>visudo</code> syntax-checks before saving:<br>'
            '<code>sudo visudo -f /etc/sudoers.d/smartctl-dashboard</code>'
            '<br>and put one line in it:<br>'
            '<code>' + who + ' ALL=(root) NOPASSWD: ' + smpath
            + ' -H -j *</code><br>'
            'Until then the capacity and mount checks above still hold.</p>')
    return lead + '<div class="dhs">' + ''.join(cards) + '</div>' + note


def render_store_path():
    """The one path worth copying: what you paste into duckdb or a notebook.

    It is a DERIVED file, so the line says so. A path handed over without that
    is an invitation to read a stale copy as the live one -- and this database
    is stale by design, the moment the sweep writes another part.

    RELATIVE TO THE CHECKOUT, not absolute. This dashboard is on the public
    internet now and its readers are volunteers: the absolute path told every
    one of them the operator's account name and drive layout, which is the
    same string the repository's own leak check refuses to let into a commit.
    Whoever can use this path has a checkout to run it in.
    """
    db = sweep_db_path()
    if not db:
        return ''
    try:
        rel = os.path.relpath(db, REPO)
        if not rel.startswith('..'):
            db = rel
    except ValueError:                    # a different drive on Windows
        pass
    built, imgs = _db_facts(db)
    cmd = 'python tools/detect/build_sqldb.py build'
    if not os.path.exists(db):
        hint = (f'not built yet &mdash; run <code>{esc_html(cmd)}</code>')
    else:
        n = f'{int(imgs):,} images' if imgs and str(imgs).isdigit() else ''
        hint = ('derived from the parquet store beside it'
                + (f' &middot; built {esc_html(built)}' if built else '')
                + (f' &middot; {n}' if n else '')
                + f' &middot; refresh with <code>{esc_html(cmd)}</code>')
    return (f'<div class="spath">'
            f'<span class="splab">sweep database</span>'
            f'<code id="storePath">{esc_html(db)}</code>'
            f'<button type="button" class="cp" id="storeCp" '
            f'title="Copy the database path" '
            f'aria-label="Copy the database path">'
            f'<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round"><rect x="9" y="9" width="12" '
            f'height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 '
            f'2-2h9a2 2 0 0 1 2 2v1"/></svg></button>'
            f'<span class="sphint">{hint}</span></div>')


# At most one top-up attempt per this many seconds, however many runs finish.
CONF_TOPUP_S = 600
_CONF_TOPUP = {'at': 0.0}
# The key sweep walks every experiment in the workspace, so it is measured in
# minutes and is worth doing about as often as somebody starts a new project.
IDX_SWEEP_S = 6 * 3600
_IDX_SWEEP = {'at': 0.0}


def confusion_topup():
    """Fetch matrices for finished runs that have none cached, in the background.

    The cache was a manual snapshot, so every run that finished after the last
    fetch showed no confusion matrix until somebody remembered to re-run the
    tool -- which is exactly what happened to dogbin_008. A finished run whose
    matrix is missing is a fact the dashboard can see for itself, so it acts on
    it.

    Detached and debounced, and it never blocks the render: the worst case is
    that the matrix appears on the next page load instead of this one.
    """
    if not CONFUSION_PYTHON or not COMET_ENV_FILE:
        return False
    now = time.time()
    if now - _CONF_TOPUP['at'] < CONF_TOPUP_S:
        return False
    try:
        have = confusion_index()
        urls = comet_urls()
        want = set()
        # A run with no experiment key is a run the table cannot link, and an
        # interrupted run never triggers a matrix fetch -- so the key sweep is
        # asked for separately, and is cheap: no assets, just the ids.
        want_idx = set()
        for r in training_runs():
            if r.get('status') != 'never_started' and not urls.get(
                    run_key(r).lower()):
                want_idx.add(r['project'])
        for r in training_runs():
            # only a run that has FINISHED has a matrix to fetch; a live one
            # has not run its final validation yet
            if r.get('status') in ('running', 'never_started'):
                continue
            if confusion_for(run_key(r)):
                continue
            # ultralytics writes confusion_matrix.png beside the run at the
            # same moment it logs the numbers to Comet, so the PNG is a free
            # local answer to "did this run ever produce one". Without this
            # test every interrupted run, and every run never logged to Comet,
            # counts as missing forever -- and the top-up would go back to
            # Comet every ten minutes for a matrix that does not exist.
            if not os.path.exists(os.path.join(r['dir'],
                                               'confusion_matrix.png')):
                continue
            want.add(r['project'])
        script = os.path.join(REPO, 'tools', 'detect', 'fetch_confusion.py')
        if not os.path.exists(script):
            return False
        # --update indexes whatever it walks anyway, so a project needing a
        # matrix never also needs the key-only pass. The key sweep runs
        # unfiltered and rarely: a project is spelled one way on disk and
        # another on Comet, so --projects would miss exactly the runs asking
        # for it -- and runs that were never logged to Comet at all would keep
        # asking for it every ten minutes, forever.
        if want:
            _CONF_TOPUP['at'] = now
            arg = ['--update', '--projects', ','.join(sorted(want))]
        elif want_idx and now - _IDX_SWEEP['at'] >= IDX_SWEEP_S:
            _IDX_SWEEP['at'] = now
            arg = ['--index']
        else:
            return False
        env = dict(os.environ, COMET_ENV_FILE=COMET_ENV_FILE)
        log = open(os.path.join(REPO, 'data', 'confusion_fetch.log'), 'a')
        _SPAWNED.append(subprocess.Popen(
            [CONFUSION_PYTHON, script] + arg,
            cwd=REPO, env=env, stdout=log, stderr=log,
            stdin=subprocess.DEVNULL, start_new_session=True))
        return True
    except Exception:
        # a cache top-up is never worth failing a page render over
        return False


def render_training():
    """Runs on disk: what is training now, how it compares, what came before.

    The live run leads because it is the only part that changes while the page
    is open, and the only question with a deadline attached.
    """
    # A finished run with no cached matrix is a fact this function can see;
    # acting on it here means the panel repairs itself instead of waiting for
    # someone to remember the tool. Detached, debounced, never blocking.
    confusion_topup()
    root = training_root()
    if not root:
        return ('<div class="mnone">No training root configured. Set '
                '<code>training_root</code> in the dashboard config (or '
                '<code>$TRAINING_ROOT</code>) to the directory holding the '
                'ultralytics project folders.</div>')
    if not os.path.isdir(root):
        what = ('is a file, not a directory' if os.path.exists(root)
                else 'does not exist')
        return (f'<div class="mnone">Training root <code>{esc_html(root)}'
                f'</code> {what}. Fix <code>training_root</code> in the '
                f'dashboard config.</div>')
    if not os.access(root, os.R_OK | os.X_OK):
        return (f'<div class="mnone">Training root <code>{esc_html(root)}'
                f'</code> is not readable by the dashboard process.</div>')
    runs = training_runs()
    if _TRK.get('error'):
        return (f'<div class="mnone">Could not read training runs under '
                f'<code>{esc_html(root)}</code>: '
                f'<code>{esc_html(_TRK["error"])}</code></div>')
    if not runs:
        return (f'<div class="mnone">No ultralytics runs found under '
                f'<code>{esc_html(root)}</code>. A run is any directory with '
                f'an <code>args.yaml</code> in it.</div>')

    out = ['<div id="trkdet">']
    for r in runs:
        if r['live']:
            out.append(_live_card(r))

    # Decided before anything reads it: the charts, the project dropdown and
    # the table all have to agree on which runs count.
    floor = min_epochs()
    shown = [r for r in runs if is_real_run(r, floor)]
    hidden = sum(1 for r in runs if r['status'] not in REAL)
    too_short = len(runs) - len(shown) - hidden

    focus = next((r for r in runs if r['live'] and r['epochs_done']), None) \
        or next((r for r in shown if r['epochs_done']), None) \
        or next((r for r in runs if r['epochs_done']), None)
    if focus:
        if not focus['live']:
            any_live = any(r['live'] for r in runs)
            out.append('<div class="tlead">'
                       + ('The live run has not written an epoch yet. Charts '
                          'below are the most recent run that did.'
                          if any_live else
                          'Nothing is training. Charts below are the most '
                          'recent run that recorded epochs.')
                       + '</div>')
        out.append(_charts(focus))
    out.append('</div>')

    out.append('<div class="tbar"><label for="tproj">project</label>'
               '<select id="tproj" title="scope the table below to one '
               'project"><option value="">all projects</option>'
               + ''.join(f'<option value="{esc_html(p)}">{esc_html(p)}'
                         f'</option>' for p in
                         sorted({r['project'] for r in shown}))
               + '</select>'
                 # The table below says how each run scored; the one thing it
                 # cannot say is what the run was scored ON. That is a
                 # directory, and this is the way to it.
                 '<a href="/datasets" class="rbtn nav" title="open the '
                 'datasets these runs trained on and look inside">'
                 '&#9638; Datasets</a>'
               + '<span class="tnote">Numbers here are each run\'s '
                 'own validation split &mdash; the split that drove its early '
                 'stopping. What a model is <em>accepted</em> on is the '
                 'reserved set, in Best models above.</span></div>')
    out.append(_history(shown))
    # Never silently, and never with one reason standing in for two: a run
    # left out for being unfinished and a project retired in the config are
    # different facts, and one sentence covering both said something untrue
    # about each.
    why = []
    if hidden:
        why.append(f'{hidden} interrupted before patience or the epoch '
                   f'budget, or never finished an epoch')
    if too_short:
        why.append(f'{too_short} shorter than {floor} epoch'
                   f'{"s" if floor != 1 else ""} &mdash; a smoke test, not a '
                   f'result')
    if _TRK.get('hidden'):
        why.append(f'{_TRK["hidden"]} in projects hidden by '
                   f'<code>training_hide_projects</code>')
    if why:
        out.append('<div class="thid">Not listed: ' + '; '.join(why)
                   + '.</div>')
    return ''.join(out)


def render_models():
    """The three projects as the PIPELINE they are, not three cards.

    A crop must clear stage 1 to reach stage 2. So a stage with no accepted
    model does not just lack a model -- it stops everything downstream, and
    that is the fact this view exists to show. The rail is solid where work
    flows and broken below the first stage that has nothing.

    Metrics render as tags rather than a run-on string, with the one that
    decided the promotion (key_metric) carrying the accent. Values are set in
    a monospace face so they read as instrument readings, not prose.
    """
    st = best_models()
    projs = (st.get('projects') or {})
    if not projs:
        return '<div class="mnone">no data/best_models.json yet</div>'
    tmpl = st.get('url_template',
                  'https://www.comet.com/{workspace}/{project}/{key}')
    ws = st.get('workspace', '')

    def link(project, rec):
        k = (rec or {}).get('key')
        if not k:
            return None
        try:
            return tmpl.format(workspace=ws, project=project, key=k)
        except (KeyError, IndexError):
            return None

    def readout(metrics, key):
        """The deciding metric, large, labelled with the claim it makes.

        The key names are precise and unreadable. Leading with
        'acceptance_rejected_at_full_dog_recall = 0.5234' asks the reader to
        already know which of six numbers decided the promotion and what it
        was measured on; leading with the claim does not.
        """
        if not metrics or not key or key not in metrics:
            return ''
        label, hover, pop = metric_meaning(key)
        v = metrics[key]
        try:
            shown = (f'{float(v) * 100:.1f}%' if 0 <= float(v) <= 1
                     else f'{float(v):.4g}')
        except (TypeError, ValueError):
            shown = str(v)
        # The population, always. Without it the leash headline read
        # "accuracy, both classes weighted equally" directly above a chip
        # reading "balanced accuracy, tuning split" -- the same measure on
        # different data, with only the chip saying which.
        eb = (f'<em class="pop">{esc_html(pop)}</em>' if pop else '')
        return (f'<div class="hero" title="{esc_html(hover)}">'
                f'{eb}<b>{esc_html(shown)}</b>'
                f'<span>{esc_html(label)}</span></div>')

    def tags(metrics, key=None, small=False):
        """Metric chips, with the deciding one accented.

        A key_metric naming a metric the model does not carry accents NOTHING
        and looks identical to a project that simply has no headline -- which
        is how leash-models sat unhighlighted after its metrics were renamed,
        while dog-bin quietly accented accuracy_top1, the one metric its own
        entry says it was NOT promoted on. So an unmatched key is called out
        rather than rendered as silence.
        """
        if not metrics:
            return ''
        out = []
        for k, v in metrics.items():
            if k == key:
                continue          # already the headline; twice is noise
            label, hover, pop = metric_meaning(k)
            tail = (f'<em class="pop">{esc_html(pop)}</em>' if pop else '')
            out.append(f'<span class="tag" title="{esc_html(hover or label)}">'
                       f'<i>{esc_html(label)}</i><b>{esc_html(v)}</b>'
                       f'{tail}</span>')
        if key and key not in metrics:
            out.append('<span class="tag warn" title="key_metric names a '
                       'metric this model does not report, so nothing is '
                       'accented -- fix data/best_models.json">'
                       f'<i>key_metric</i><b>{esc_html(key)}?</b></span>')
        return f'<div class="tags{" sm" if small else ""}">{"".join(out)}</div>'

    order = sorted(projs.items(), key=lambda kv: kv[1].get('stage', 99))
    # the first stage with nothing accepted is where the pipeline stops
    broken_at = next((d.get('stage') for _, d in order if not d.get('best')),
                     None)
    rows = []
    for name, d in order:
        b = d.get('best')
        stage = d.get('stage', 0)
        live = bool(b)
        blocked = broken_at is not None and stage > broken_at
        cls = 'live' if live else ('halt' if stage == broken_at else 'idle')
        # A promoted model is not a deployed one. Only the detector runs
        # inside the sweep today; the gate and the leash classifier are
        # accepted but not wired in, and printing "in production" for all
        # three told the operator the pipeline was doing work it is not.
        deployed = bool(b and b.get('deployed'))
        badge = (('<span class="bdg live">in production</span>' if deployed
                  else '<span class="bdg ok">promoted &middot; not wired in'
                       '</span>') if live else
                 '<span class="bdg halt">pipeline stops here</span>'
                 if stage == broken_at else
                 '<span class="bdg idle">waiting on stage %d</span>' % broken_at)
        head = (f'<div class="sh"><span class="sname">'
                f'{esc_html(d.get("short") or name)}</span>{badge}'
                f'<span class="semit">&rarr; {esc_html(d.get("emits") or "")}</span>'
                f'<span class="sproj">{esc_html(name)}</span></div>')
        if live:
            u = link(name, b)
            run = (f'<a class="srun" href="{esc_html(u)}" target="_blank" '
                   f'rel="noopener">{esc_html(b.get("run"))}<span class="ext">'
                   f'&#8599;</span></a>' if u else
                   f'<span class="srun">{esc_html(b.get("run"))}</span>')
            body = (run + readout(b.get('metrics'), d.get('key_metric'))
                    + tags(b.get('metrics'), d.get('key_metric')))
            w = b.get('weights')
            if w:
                body += f'<div class="sfile">{esc_html(w)}</div>'
            note = b.get('why') or ''
            cav = b.get('caveat')
            if cav:
                note = note + '\n\n' + cav
        else:
            body = '<span class="srun none">no model accepted</span>'
            note = d.get('why_blank') or ''
            cands = d.get('candidates') or []
            if cands:
                cl = []
                for c in cands:
                    u = link(name, c)
                    # no key_metric here: the accent means "this is why the
                    # model was promoted", and nothing in this list was.
                    # Amber on a rejected run's score reads as endorsement.
                    inner = (f'<span class="cname">{esc_html(c.get("run"))}</span>'
                             + tags(c.get('metrics'), None, True))
                    cl.append(f'<a class="cand" href="{esc_html(u)}" '
                              f'target="_blank" rel="noopener">{inner}</a>'
                              if u else f'<span class="cand">{inner}</span>')
                body += ('<div class="cwrap"><div class="clab">tried</div>'
                         + ''.join(cl) + '</div>')
        # The justification is 200-400 words of measurement history -- the
        # reason to trust the number, which matters exactly once and then
        # never again until someone questions it. Collapsed by default: at
        # full length it buried the number it was defending.
        why = ''
        if note:
            paras = ''.join(f'<p>{esc_html(x)}</p>'
                            for x in note.split('\n\n') if x.strip())
            why = ('<details class="swhy"><summary>Why this model'
                   '</summary>' + paras + '</details>')
        rows.append(f'<div class="stg {cls}"><div class="dot"></div>'
                    f'{head}<div class="sbody">{body}{why}</div></div>')
    upd = esc_html(st.get('updated_at') or '')
    # The words under every number, defined once. Which data a figure came
    # from is the whole difference between a result and a train-set score
    # here, and "reserved crops" carries that difference in two words -- so
    # the two words have to be defined somewhere the reader can reach them.
    terms = [
        ('reserved crops',
         'Images set aside BEFORE the dataset was split, listed in a '
         'dogbin_/leash_acceptance_set.json. They appear in no training and no '
         'validation split, so a model has never seen them in any form. This '
         'is the only population a promotion is written from.'),
        ('tuning split',
         'The val folder. It decides when training stops, which makes the '
         'model indirectly fitted to it -- so its numbers run optimistic and '
         'are shown here for context, not for deciding.'),
        ('leak removed',
         'A number recomputed after dropping validation images that share a '
         'Mapillary sequence with training. Consecutive frames of one animal '
         'seconds apart are effectively the same photo; counting them as '
         'held-out inflated two models in this project by 4-6 points.'),
        ('at zero dog loss',
         'The strictest threshold that still keeps every dog in the '
         'validation set. The sweep runs once over 32.5M images, so a discarded '
         'dog is gone for good, while a surviving false positive costs one '
         'click in the review page.'),
        ('separation',
         'ROC AUC: the chance the model scores a random positive above a '
         'random negative. Independent of where the threshold sits, so it says '
         'whether the two classes are distinguishable at all.'),
        ('promoted, not wired in',
         'Accepted as the best model for its stage, but nothing runs it yet. '
         'Only the detector currently executes inside the sweep.'),
    ]
    gl = ''.join(
        f'<div class="gt"><dt>{esc_html(t)}</dt><dd>{esc_html(v)}</dd></div>'
        for t, v in terms)
    return (f'<div class="pipe">{"".join(rows)}</div>'
            f'<div class="mfoot">data/best_models.json &middot; updated {upd} '
            f'&middot; refresh with <code>tools/detect/best_models.py --update</code>'
            # Two panels on this page put a "best" number on the same run: this
            # card carries Comet's metrics as logged at promotion, the run
            # registry below reads the per-epoch results.csv, and the two
            # bookkeepings can differ in the third decimal (train-30: 0.4973 vs
            # 0.4968). Saying which ledger each number is from beats a page
            # that silently disagrees with itself by 0.0005.
            f' &middot; <span title="The registry table computes its best '
            f'column from each run\'s per-epoch results.csv; Comet logs its '
            f'own final validation, and the two can differ in the third '
            f'decimal.">metrics as logged by Comet &mdash; the run registry '
            f'reads results.csv, so the same run can read a shade different '
            f'there</span>'
            f'</div>'
            f'<details class="gloss"><summary>'
            f'<span class="gk">Glossary</span>'
            f'How to read these numbers'
            f'</summary>'
            f'<dl class="gwrap">{gl}</dl></details>')


def esc_html(v):
    return (str(v if v is not None else '')
            .replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('"', '&quot;'))


# ── box correction ──────────────────────────────────────────────────────────
# The saved full frames have the box BURNED IN and are cut from the 1280
# letterboxed tensor, so neither the pixels nor the geometry can be edited
# from them. Editing works off the ORIGINAL jpg plus the store's own
# x1,y1,x2,y2 (already in original-image pixels, spec 5.3).
BOX_DIR = os.path.join(REPO, 'data', 'box_corrections')
BOX_LABELS = os.path.join(BOX_DIR, 'boxes.jsonl')
_box_lock = threading.Lock()
_ID_RE = re.compile(r'^[0-9]{6,24}$')
_CELL_RE = re.compile(r'^[A-Za-z_]+(?:_-?\d+){4}$')


@functools.lru_cache(maxsize=1)
def _grid_roots():
    """{drive label: grid_runs root} from the gitignored roots file."""
    out = {}
    try:
        for ln in open(os.path.join(REPO, 'data', 'catalog_dirs.txt')):
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            # Ask the filesystem where the mount actually is. The old parser
            # split on '/media/<user>/<drive>' | '/home/<user>/<drive>', which
            # is one distro's automount convention -- on '/mnt/<drive>' it
            # matched nothing and every box correction silently lost its root.
            label = _drive_of(ln)
            if not label:
                parts = os.path.abspath(ln).split(os.sep)
                for i, p in enumerate(parts):
                    if p in ('media', 'home') and i + 2 < len(parts):
                        label = parts[i + 2]
                        break
            if label:
                out.setdefault(label, ln)
    except OSError:
        pass
    return out


LEDGER_ROOT_FILE = os.path.join('data', 'ledger_detect_root.txt')


def _ledger_detect_root():
    """The store the review queue and its ledgers were recorded against.

    Named by the gitignored data/ledger_detect_root.txt -- NOT detect_root.txt,
    which names the LIVE store and is repointed when a new detector goes live.
    A crop names its detection by (image_id, conf) only, and a redraw is saved
    under that store's det_idx: read through the live store after a switch,
    a gen-1 crop opens on another detector's box and its redraw is filed under
    a det_idx from the wrong generation. No fallback to detect_root.txt: a
    missing pin raises, and every caller turns that into "box not editable",
    the preview, or no size floor.
    """
    p = os.path.join(REPO, LEDGER_ROOT_FILE)
    try:
        with open(p) as fh:
            root = fh.read().strip()
    except OSError:
        root = ''
    if not root:
        raise RuntimeError('%s is missing or empty -- it names the store the '
                           'review crops were cut from' % LEDGER_ROOT_FILE)
    if not os.path.isabs(root):
        root = os.path.join(REPO, root)
    if not os.path.isdir(os.path.join(root, 'shards')):
        raise RuntimeError('%s names %s, which holds no shards'
                           % (LEDGER_ROOT_FILE, root))
    return root.rstrip('/')


# A verdict, redraw or "kept" whose detector generation cannot be named is
# refused, not written: its conf and det_idx mean a box only in the store the
# crop was resolved against, and a row with no `gen` reads as gen 1.
NO_GEN = ('no detector generation — %s or its store names none, or this '
          'crop\'s review set was cut from another generation, so which '
          'detector\'s box this crop is cannot be recorded; nothing was '
          'written' % LEDGER_ROOT_FILE)


def _review_gen(name=None):
    """The detector generation the review crops' det_idx and conf belong to.

    The generation of the store they are resolved against -- the pinned
    ledger store (_ledger_detect_root), never the live one and never a
    constant -- read with crop_sources.store_gen_of, the same function every
    reader joins with. Every row the review page writes (flags, redraws,
    reviewed-and-kept, leash calls) carries it as `gen`, so a reader joining
    another generation's store skips it instead of landing it on a box
    nobody judged. None when the pin or its generation cannot be read: the
    writers refuse then (NO_GEN).

    With a crop `name`: a crop served from the harvested set
    (review_extra_dir) was cut from the generation its review_set.json
    names (none recorded: gen 1). One cut from another generation than the
    pinned store's -- a `build_review_set.py --gen 2` set -- is None too: its
    conf is another detector's, and tagging it with the pin's gen would hide
    exactly that. (recent_crops has no manifest; sweep.py writes no preview
    crops from a store of another generation than the pin's.)
    """
    try:
        root = _ledger_detect_root()
    except RuntimeError:
        return None
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        from crop_sources import store_gen_of
    except ImportError:
        return None
    gen = store_gen_of(root)
    if gen is None or name is None:
        return gen
    extra = review_extra_dir()
    if extra and os.path.realpath(crop_dir(name)) == os.path.realpath(extra):
        try:
            with open(os.path.join(extra, 'review_set.json')) as fh:
                doc = json.load(fh)
            made = gen_of(doc.get('gen')) if isinstance(doc, dict) else None
        except FileNotFoundError:
            made = LEGACY_GEN
        except (OSError, ValueError):
            made = None
        if made != gen:
            return None
    return gen


def _detect_sql():
    """(img_src, det_src) duckdb sources for the store the review crops came
    from: the pinned ledger store, never the live one (_ledger_detect_root)."""
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    import store as _store
    root = _ledger_detect_root()
    return (_store._sql_src(_store._store_globs(root, 'img')),
            _store._sql_src(_store._store_globs(root, 'det')))


def box_for(name):
    """Original-pixel boxes + source jpg for one crop, or an error dict.

    Read-only. The image_id and cell come back from the store and are both
    re-validated against strict patterns before touching the filesystem --
    they decide a path, so treating them as trusted would be a traversal.
    """
    m = _CROP_RE.match(name or '')
    if not m:
        return {'ok': False, 'error': 'malformed crop name'}
    iid = m.group(2)
    if not _ID_RE.match(iid):
        return {'ok': False, 'error': 'unexpected image_id'}
    try:
        img, det = _detect_sql()
        con = duckdb.connect()
        meta = con.execute(
            f"SELECT orig_w, orig_h, cell, drive FROM {img} "
            f"WHERE CAST(image_id AS VARCHAR)=? LIMIT 1", [iid]).fetchall()
        # DISTINCT: a cell twin (one image stored under two cells) repeats
        # every detection row, and the conf match below must count boxes,
        # not rows -- 329 queue crops read as "two boxes match" otherwise
        rows = con.execute(
            f"SELECT DISTINCT det_idx, x1, y1, x2, y2, conf FROM {det} "
            f"WHERE CAST(image_id AS VARCHAR)=? ORDER BY det_idx",
            [iid]).fetchall()
        con.close()
    except Exception as e:
        return {'ok': False, 'error': str(e)}
    if not meta:
        # ~9.5% of the live pool at any moment: the crop was written by the
        # preview sampler but its shard has not been committed yet, so the
        # store has no geometry for it. It becomes editable on its own.
        return {'ok': False, 'pending': True,
                'error': 'not committed yet — this detection\'s shard is '
                         'still in flight; it becomes editable once the '
                         'sweep commits it'}
    w, h, cell, drive = meta[0]
    if not _CELL_RE.match(str(cell or '')):
        return {'ok': False, 'error': 'unexpected cell'}
    root = photo_moves.root_for(_grid_roots(), str(drive), str(cell))
    if not root:
        return {'ok': False, 'error': 'unknown drive %r' % (drive,)}
    path = os.path.join(root, str(cell), 'ground_animal_images', iid + '.jpg')
    if not os.path.realpath(path).startswith(os.path.realpath(root) + os.sep):
        return {'ok': False, 'error': 'path escapes the drive root'}
    saved = _saved_box(name)
    return {'ok': True, 'image_id': iid, 'w': int(w or 0), 'h': int(h or 0),
            'has_file': os.path.exists(path), 'path': path,
            'boxes': [{'det_idx': int(d), 'x1': float(a), 'y1': float(b),
                       'x2': float(c), 'y2': float(e), 'conf': round(float(f), 3)}
                      for d, a, b, c, e, f in rows],
            'saved': saved}


def _orig_path(name):
    """Filesystem path of the original jpg behind a crop, or None.

    box_for() already resolved (cell, drive) and validated the path; re-running
    the whole lookup and then querying duckdb a SECOND time doubled the work on
    every image load for nothing.
    """
    info = box_for(name)
    p = info.get('path') if info.get('ok') else None
    return p if p and os.path.exists(p) else None


HQ_DIR = os.path.join(OUT, 'hq_crops')
HQ_MAX = 512          # long side; boxes are rarely larger, so no upscaling
HQ_PAD = 0.12         # same context padding the preview writer uses
# (pinned root, name) of crops hq_crop found zero or several boxes for. They
# are never cut, so without this every /hq request and warm pass re-ran
# box_for's two store scans (~1 s) for each of them. Keyed by the pin, so
# repointing data/ledger_detect_root.txt forgets them.
_hq_ambig = set()


def _hq_pin():
    try:
        return _ledger_detect_root()
    except RuntimeError:
        return None


def hq_crop(name):
    """Path to a high-quality crop cut from the ORIGINAL, generating it once.

    The grid used the preview thumbnails, which are cut from the 1280
    letterboxed tensor and then capped at 160 px -- measured on live crops,
    that discards 3.6-5.3x the pixels actually available (a 309x223 box shown
    at 128x101). At that size a distant dog and a distant goat look the same,
    which is exactly the judgement this page asks for.

    Cut from the source jpg at native box resolution instead. Cached to disk
    because decoding a 12 MP original per tile is far too slow to repeat, and
    returns None on any failure so the client can fall back to the preview.
    """
    m = _CROP_RE.match(name or '')
    if not m:
        return None
    out = os.path.join(HQ_DIR, name)
    if os.path.exists(out):
        return out
    pin = _hq_pin()
    if pin is None or (pin, name) in _hq_ambig:
        return None
    info = box_for(name)
    if not info.get('ok') or not info.get('boxes') or not info.get('path'):
        return None
    # the crop's own confidence picks its detection, as everywhere else -- and
    # only a single match does. Another box (or one of two that share the
    # confidence) cut here would be cached under this crop's name for good;
    # None falls back to the preview, which is at least this crop's pixels.
    want = round(int(m.group(3)) / 100.0, 2)
    hits = [b for b in info['boxes'] if abs(b['conf'] - want) <= 0.006]
    if len(hits) != 1:
        _hq_ambig.add((pin, name))
        return None
    box = hits[0]
    # one temp name per writer: the browser prefetches four at a time over the
    # same names warm_hq is cutting, and on a shared '<name>.part' the second
    # os.replace hit a file the first had already moved -- hq_crop returned
    # None, the handler 404'd, and the tile was judged at the 160px preview for
    # the rest of the page's life
    tmp = '%s.%d.%d.part' % (out, os.getpid(), threading.get_ident())
    try:
        from PIL import Image
        im = Image.open(info['path'])
        im.draft('RGB', im.size)          # no-op scale, but primes the decoder
        w, h = im.size
        bw, bh = box['x2'] - box['x1'], box['y2'] - box['y1']
        pad = HQ_PAD * max(bw, bh)
        r = im.convert('RGB').crop((
            int(max(0, box['x1'] - pad)), int(max(0, box['y1'] - pad)),
            int(min(w, box['x2'] + pad)), int(min(h, box['y2'] + pad))))
        if max(r.size) > HQ_MAX:
            r.thumbnail((HQ_MAX, HQ_MAX), Image.LANCZOS)
        os.makedirs(HQ_DIR, exist_ok=True)
        r.save(tmp, 'JPEG', quality=92, optimize=True)
        os.replace(tmp, out)
        return out
    except Exception as e:
        # the prune below leaves .part names alone now, so a half-written temp
        # would sit in the cache dir forever if nobody dropped it here
        try:
            os.remove(tmp)
        except OSError:
            pass
        sys.stderr.write('hq_crop(%s): %s\n' % (name, e))
        return None


_hq_lock = threading.Lock()
_hq_busy = False
# The warmer outlives the request that started it, which is the point -- but it
# must not outlive the interpreter. A daemon thread holding a half-read parquet
# when the process exits takes duckdb's static teardown down with it: every
# check passes, the summary prints, and then the run dies of SIGABRT on
# `TProtocolException: Invalid data`, so the exit code says failure about work
# that succeeded. Rare on a server that never exits; near-certain in a script
# that imports this module, builds one review page and returns.
_hq_stop = threading.Event()
_hq_thread = None


def _hq_shutdown():
    """Ask the warmer to stop, and give it a moment to notice."""
    _hq_stop.set()
    t = _hq_thread
    if t is not None and t.is_alive():
        t.join(timeout=2.0)


atexit.register(_hq_shutdown)


def warm_hq(names):
    """Pre-generate HQ crops for a page in the background.

    A cold tile costs ~0.45 s (decode a 12 MP original, crop, re-encode). The
    browser fetches six at a time, so a cold page is a few seconds -- fine
    once, irritating every page. Warming the page AND its reserve means only
    the very first page is ever slow. One worker at a time: this competes with
    the sweep for the same drives.
    """
    global _hq_busy
    with _hq_lock:
        if _hq_busy:
            return
        pin = _hq_pin()
        todo = [n for n in names
                if not os.path.exists(os.path.join(HQ_DIR, n))
                and (pin, n) not in _hq_ambig][:120]
        if not todo:
            return
        _hq_busy = True

    def work():
        global _hq_busy
        try:
            for n in todo:
                if _hq_stop.is_set():
                    return
                try:
                    hq_crop(n)
                except Exception:
                    pass
            if _hq_stop.is_set():
                return
            # drop cached cuts whose crop has aged out of the rolling pool --
            # the preview writer prunes recent_crops, nothing pruned this.
            # every directory the queue serves counts as "still live": pruning
            # against recent_crops alone deleted each harvested crop's cut in
            # the same pass that made it, so 37% of the queue was permanently
            # cold and re-decoded a 12 MP original on every page turn
            pool = set()
            for d in (CROPS, review_extra_dir()):
                try:
                    pool |= set(os.listdir(d))
                except OSError:
                    pass
            try:
                cached = os.listdir(HQ_DIR) if pool else []
            except OSError:
                cached = []
            for f in cached:
                # an in-flight '<name>.jpg.<pid>.<tid>.part' is a writer's
                # temp, never a pool name -- removing it 404'd the tile
                if f not in pool and not f.endswith('.part'):
                    try:
                        os.remove(os.path.join(HQ_DIR, f))
                    except OSError:
                        pass
        finally:
            _hq_busy = False

    global _hq_thread
    _hq_thread = threading.Thread(target=work, daemon=True)
    _hq_thread.start()


def _saved_box(name):
    """The most recent correction for a crop, if any.

    The author comes back resolved: a box redrawn before there were accounts
    carries no `by`, and it was the admin who drew it.
    """
    out = None
    try:
        with open(BOX_LABELS) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get('crop') == name:
                    out = r          # last write wins
    except OSError:
        pass
    if out is not None:
        out[AUTHOR_FIELD] = author_of(out.get(AUTHOR_FIELD))
    return out


def save_box(name, det_idx, box, now=None, by=None):
    """Record a corrected box in ORIGINAL pixels. Append-only, last wins.

    ``by`` is the signed-in username and is required: hand-drawn geometry is
    an annotation like a verdict, and the same rule covers it (NO_AUTHOR).
    ``det_idx`` is the pinned ledger store's (box_for), so the row records
    that store's generation as ``gen`` -- and is refused without one (NO_GEN).
    """
    m = _CROP_RE.match(name or '')
    if not m:
        return {'ok': False, 'error': 'malformed crop name'}
    if not by:
        return {'ok': False, 'error': NO_AUTHOR}
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return {'ok': False, 'error': 'box must be four numbers'}
    if not all(v == v and abs(v) < 1e7 for v in (x1, y1, x2, y2)):
        return {'ok': False, 'error': 'box out of range'}   # NaN/inf guard
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return {'ok': False, 'error': 'box is degenerate'}
    # det_idx is the pinned store's (box_for), so the row names its gen
    gen = _review_gen(name)
    if gen is None:
        return {'ok': False, 'error': NO_GEN}
    rec = {'crop': name, 'image_id': m.group(2),
           'det_idx': int(det_idx or 0),
           'x1': round(x1, 2), 'y1': round(y1, 2),
           'x2': round(x2, 2), 'y2': round(y2, 2),
           'saved_at': int(time.time() if now is None else now),
           AUTHOR_FIELD: str(by), GEN_FIELD: gen}
    try:
        with _box_lock:
            os.makedirs(BOX_DIR, exist_ok=True)
            with open(BOX_LABELS, 'a') as f:
                f.write(json.dumps(rec) + '\n')
                f.flush()
                os.fsync(f.fileno())
    except OSError as e:
        return {'ok': False, 'error': str(e)}
    return {'ok': True, 'saved': rec}

# ── "already looked at" ledger ──────────────────────────────────────────────
# Flagging records the NEGATIVE decision. Without recording the positive one
# too, every crop judged "yes that's a dog" stays in the pool forever, so each
# visit to the review page reopens the same dogs -- the queue never advances.
# Paging past a screen IS the decision: everything on it that was not flagged
# was judged a dog. So a row here names its annotator like any other verdict,
# and the 8,996 written before there were accounts carry none and read as the
# admin's. Nothing reads that name back yet -- the two consumers, _load_seen()
# below and build_review_set.py, both want image_ids and nothing else -- but
# what a person decided is recorded where it happened, because the queue moves
# on and the decision cannot be reconstructed afterwards from anything else.
SEEN_FILE = os.path.join(HN_DIR, 'reviewed.jsonl')
_seen_lock = threading.Lock()
_seen = None  # set of image_ids judged and kept


def _load_seen():
    """image_ids already reviewed-and-kept. Call under ``_seen_lock``."""
    out = set()
    try:
        with open(SEEN_FILE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # torn final line from a crash mid-append
                if isinstance(rec, dict) and rec.get('image_id'):
                    out.add(str(rec['image_id']))
    except OSError:
        pass
    return out


def _seen_ids():
    global _seen
    if _seen is None:
        _seen = _load_seen()
    return _seen


def reset_seen(now=None):
    """Put every kept crop back in the review queue.

    The ledger is RENAMED, not unlinked: this discards review work that cannot
    be recreated by re-deriving anything, so a mis-click should cost a rename
    to undo rather than the decisions themselves. Flags live in a separate
    file and are never touched -- they are training data.
    """
    now = int(time.time() if now is None else now)
    with _seen_lock:
        n = len(_seen_ids())
        bak = None
        if os.path.exists(SEEN_FILE):
            bak = '%s.%d.bak' % (SEEN_FILE, now)
            try:
                os.replace(SEEN_FILE, bak)
            except OSError as e:
                return {'ok': False, 'error': str(e), 'seen_total': n}
        globals()['_seen'] = set()
        return {'ok': True, 'restored': n, 'seen_total': 0,
                'backup': os.path.basename(bak) if bak else None}


def mark_seen(names, now=None, by=None):
    """Record crops as reviewed-and-kept, and who kept them.

    Keyed by image_id, not crop name, so a cell twin of the same photo cannot
    come back on a later page.

    ``by`` is the signed-in username and is required, on the same terms as a
    flag -- see NO_AUTHOR. This ledger is the AFFIRMATIVE half of the same
    decision the flag button records: paging past a screen says everything on
    it was judged a dog, build_review_set.py reads it beside the two flag
    ledgers as one exclusion set, and it is the largest of the three. A page
    whose negative verdicts name a person and whose positive ones name nobody
    records half of what the reviewer did.

    Each row carries ``gen`` like a flag does (_review_gen; NO_GEN without).
    """
    now = int(time.time() if now is None else now)
    if not by:
        return {'ok': False, 'error': NO_AUTHOR, 'added': 0}
    # every crop's own generation, and one for the batch: a page is kept
    # whole or not at all
    gens = {_review_gen(str(nm)) for nm in (names or [])}
    gen = gens.pop() if len(gens) == 1 else None
    if names and gen is None:
        return {'ok': False, 'error': NO_GEN, 'added': 0}
    added = 0
    with _seen_lock:
        cur = _seen_ids()
        new = []
        for nm in (names or []):
            m = _CROP_RE.match(str(nm) or '')
            if not m:
                continue
            iid = m.group(2)
            if iid in cur:
                continue
            cur.add(iid)
            new.append({'image_id': iid, 'crop': str(nm), 'seen_at': now,
                        AUTHOR_FIELD: str(by), GEN_FIELD: gen})
        if new:
            try:
                os.makedirs(HN_DIR, exist_ok=True)
                with open(SEEN_FILE, 'a') as f:
                    for r in new:
                        f.write(json.dumps(r) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                added = len(new)
            except OSError as e:
                for r in new:      # keep memory honest if the write failed
                    cur.discard(r['image_id'])
                return {'ok': False, 'error': str(e), 'seen_total': len(cur)}
        return {'ok': True, 'added': added, 'seen_total': len(cur)}

# ── dataset balance: how much more flagging buys a balanced gate dataset ────
# The crop dataset lives outside the repo (it is tens of thousands of jpgs),
# so its location is configuration with no sensible default. Unset, the panel
# says so instead of guessing. $DOGBIN_DATASET is the same variable
# tools/detect/eval_dogbin.py and rebuild_crop_dataset.py already read.
def dataset_dir():
    """Resolved per call, not frozen at import.

    A module constant here is what made repointing the config invisible to a
    server that had already started: load_cfg() could reload all it liked and
    this name still held the value read at import.
    """
    return cfg('dogbin_dataset', '', env='DOGBIN_DATASET')
DATASET_CLASSES = ('dog', 'not_dog')
# Crops that survive per FLAG, measured -- not guessed. Across the dogbin_v4
# build: 1,075 flags -> 714 harvested at full res -> 494 reached the dataset.
#
# The v3-era value was 0.829 and is now wrong by 1.8x, because a term was
# added between those two numbers: 30% of every harvest is reserved into
# data/dogbin_acceptance_set.json and NEVER enters training. Those crops are
# not wasted -- they are the only honest way to accept the gate -- but a
# tracker that ignores them tells the reviewer to flag ~900 more when the real
# figure is ~1,600, and the panel exists precisely to answer "how much longer".
#
# The rest of the shortfall is unchanged: a flag is matched to its own box
# (ambiguous ones dropped), crops under the 64px floor go, and the
# near-duplicate and per-sequence caps trim what is left.
#
# MEASURED ON THE PRE-9f642b92 HARVEST. That commit recovered flags the match
# stage was mis-filing as ambiguous: re-run read-only over today's ledgers,
# match-stage survival moves from 2,640/2,778 (95.0%) to 2,757/2,778 (99.2%),
# so this value now runs ~4-5% conservative -- the panel over-asks slightly,
# which wastes minutes and never data. Re-measure at the next dogbin build,
# the first made end-to-end with the fixed pipeline.
FLAG_YIELD = 0.460
# Verdicts needed before the observed dog/not-dog mix is used to project how
# much reviewing is left. Below this the share is noise, and a couple of
# early "a dog" calls would swing the estimate by thousands.
MIX_MIN_SAMPLE = 50


def dataset_balance():
    """Class counts in the built dataset + how much flagging is still needed.

    Answers the only two questions the review page cannot: how far from
    balanced the training data is, and whether the work left is flagging
    (negatives) or annotating (positives). Flagging only ever produces
    negatives, so while not_dog < dog the answer is always "keep flagging" --
    adding dogs would move the target further away.
    """
    DATASET_DIR = dataset_dir()
    if not DATASET_DIR:
        # Unconfigured is a distinct state from missing, and the fix differs.
        # Without this guard os.path.join('', 'train', 'dog') is RELATIVE and
        # would quietly count whatever happens to sit under the cwd.
        return {'ok': False, 'dataset': None, 'dog': 0, 'not_dog': 0,
                'error': 'set DOGBIN_DATASET (or "dogbin_dataset" in '
                         'tools/dashboard/dashboard.config.json) to the crop '
                         'dataset directory'}
    counts = {}
    for cls in DATASET_CLASSES:
        n = 0
        for split in ('train', 'val'):
            d = os.path.join(DATASET_DIR, split, cls)
            try:
                n += sum(1 for f in os.listdir(d) if f.endswith('.jpg'))
            except OSError:
                pass
        counts[cls] = n
    pos, neg = counts.get('dog', 0), counts.get('not_dog', 0)
    if not pos and not neg:
        # A missing or empty dataset dir used to fall through the arithmetic
        # below and report "Balanced" -- deficit is 0 when there is nothing to
        # balance. Absence of data must never render as success.
        # The name, never the path: this JSON is served to the browser over a
        # no-auth LAN endpoint, and an absolute path discloses the host layout.
        return {'ok': False, 'dataset': os.path.basename(DATASET_DIR),
                'error': 'dataset directory not found',
                'dog': 0, 'not_dog': 0}
    deficit = max(0, pos - neg)

    # flags recorded AFTER the dataset was built are not in it yet
    built = 0.0
    try:
        built = os.path.getmtime(
            os.path.join(DATASET_DIR, 'rebuild_manifest.json'))
    except OSError:
        pass
    def _fresh(path, want):
        k = 0
        try:
            with open(path) as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    if r.get('label') == want and \
                            float(r.get('flagged_at') or 0) > built:
                        k += 1
        except OSError:
            pass
        return k

    fresh = _fresh(HN_LABELS, FLAG_LABEL)
    fresh_pos = _fresh(_store_for(POS_LABEL)['labels'], POS_LABEL)

    pending = int(round(fresh * FLAG_YIELD))       # negatives already earned
    # hard positives join the DOG class, so they raise the bar rather than
    # closing it -- worth collecting, but the estimate must say so
    pending_pos = int(round(fresh_pos * FLAG_YIELD))
    still = max(0, (pos + pending_pos) - (neg + pending))

    # How many more crops must be JUDGED, which is the thing the reviewer
    # actually does. Dividing the shortfall by FLAG_YIELD answers a
    # different question -- how many more NEGATIVES are needed -- and only
    # matches reality if every future verdict is "not a dog". It is not:
    # a fifth of them come back "a dog", each one adding to the class being
    # chased. So a judgement closes the gap by yield x (negatives - positives)
    # rather than by yield, and the honest figure is meaningfully larger.
    judged = fresh + fresh_pos
    # Under a small sample the observed mix is noise; fall back to the
    # negatives-only figure rather than extrapolating from a handful.
    share = (fresh_pos / judged) if judged >= MIX_MIN_SAMPLE else 0.0
    net = FLAG_YIELD * (1 - 2 * share)
    if not still:
        judgements = 0
    elif net > 0:
        judgements = int(-(-still // net))
    else:
        judgements = None       # marking dogs at least as fast: never closes
    return {
        'dataset': os.path.basename(DATASET_DIR),
        'dog': pos,
        'not_dog': neg,
        'ratio': round(pos / neg, 2) if neg else None,
        'deficit': deficit,
        'new_flags': fresh,
        'new_positive_flags': fresh_pos,
        'pending_negatives': pending,
        'pending_positives': pending_pos,
        'flags_needed': int(-(-still // FLAG_YIELD)) if still else 0,
        'judgements_needed': judgements,
        'positive_share': round(share, 4),
        'mix_min_sample': MIX_MIN_SAMPLE,
        'yield_per_flag': FLAG_YIELD,
        # so the panel can explain why the target is what it is, rather than
        # the number just doubling one day with no visible reason
        'reserved_ids': _reserved_count(),
        'balanced': still == 0,
    }


_reserved_cache = {'mtime': None, 'n': 0}


def _reserved_count():
    """How many flagged ids are withheld as the acceptance set.

    mtime-keyed, NOT lru_cache. reserve_acceptance_set.py --force rewrites this
    file, and a process-lifetime cache would leave a server that has been up
    for days quoting the old reservation forever -- the same staleness that
    made the review panel count 641 already-built flags as pending.
    """
    p = os.path.join(REPO, 'data', 'dogbin_acceptance_set.json')
    try:
        mtime = os.path.getmtime(p)
    except OSError:
        _reserved_cache.update(mtime=None, n=0)
        return 0
    if _reserved_cache['mtime'] != mtime:
        try:
            with open(p) as fh:
                n = len(json.load(fh).get('image_ids') or [])
        except (OSError, ValueError):
            n = 0
        _reserved_cache.update(mtime=mtime, n=n)
    return _reserved_cache['n']


# ── country filter ──────────────────────────────────────────────────────────
COUNTRY_INDEX = os.path.join(OUT, 'countries.json')
# seconds between incremental rebuilds. Well under the ~4 minute pool
# turnover, and an incremental pass is ~1.7s, so the duty cycle is ~1%.
COUNTRY_REFRESH = 120
# The Explore index describes finished work -- a sweep that has run, a gate
# that has judged -- so it moves when a stage finishes, not minute to minute.
# Checked twice an hour, rebuilt when the file is older than this.
EXPLORE_REFRESH = 6 * 3600
EXPLORE_CHECK = 1800
_country_cache = {'mtime': None, 'doc': {'by_image': {}, 'counts': {},
                                         'names': {}}}


def country_index():
    """Reloaded on mtime, like load_cfg -- the hourly rebuild has to reach a
    server that has been up for days, which an lru_cache would prevent."""
    try:
        mtime = os.path.getmtime(COUNTRY_INDEX)
    except OSError:
        return _country_cache['doc']
    if _country_cache['mtime'] != mtime:
        try:
            with open(COUNTRY_INDEX) as fh:
                doc = json.load(fh)
            _country_cache.update(mtime=mtime, doc=doc)
        except (OSError, ValueError) as e:
            sys.stderr.write(f'warning: bad {COUNTRY_INDEX}: {e}\n')
    return _country_cache['doc']


def refresh_countries():
    """Rebuild the index in-process. Failure is never fatal: the filter is a
    convenience and the queue must stay reviewable without it."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import country_index as ci

        # the directories THIS server serves crops from, not the index's own
        # guess at them: whatever review_pool_names() walks is what the
        # country filter has to be able to place.
        ci.build(REPO, COUNTRY_INDEX,
                 extra_dirs=[d for d in (review_extra_dir(),) if d])
    except Exception as e:                       # geopandas missing, lock, ...
        sys.stderr.write(f'country index refresh failed: {e}\n')


# One name for the default, because it was written in three places and the
# request handler's copy shadowed the one inside review_payload -- the page
# said "least confident" while the API still answered newest-first.
REVIEW_SORT_DEFAULT = 'low'
REVIEW_SORTS = {
    'new': lambda c: -c['ts'],
    'conf': lambda c: (-c['conf'], -c['ts']),
    'low': lambda c: (c['conf'], -c['ts']),
}


# ── the harvested review set ────────────────────────────────────────────────
# recent_crops/ is a rolling window: 2 crops/s written, newest 3,000 kept, and
# 0.24% of the sweep's positives held at any moment. Everything else is pruned
# unreviewed. build_review_set.py picks crops from the WHOLE store on purpose
# -- confidence band, size floor, spread over cells -- and writes them here,
# where nothing prunes them.
#
# Same filename convention, so every existing mechanism works untouched: the
# flag ledgers, /hq, the box editor, the country filter, the size floor.
def review_extra_dir():
    d = cfg('review_extra_dir', '', env='REVIEW_EXTRA_DIR')
    # resolved against the REPO, never the cwd: the server is started from
    # wherever, and a relative path that depends on that is a path that works
    # until someone starts it from somewhere else
    return os.path.join(REPO, d) if d and not os.path.isabs(d) else d


# ── the Duel page's review sets ─────────────────────────────────────────────
# The directory that holds review_<name>/ sets written by a detector
# comparison's review.py (data/detector_diagnosis/<run>/). Read per call like
# training_root(), so pointing it somewhere else reaches a running server; a
# relative value is the repo's, never the cwd's. Unset, the Duel page says
# which key to set, and none of its routes serve anything.
def duel_dir():
    d = cfg('duel_dir', '', env='DUEL_DIR')
    return os.path.join(REPO, d) if d and not os.path.isabs(d) else d


def review_pool_names():
    """[(name, directory)] across the live pool and the harvested set.

    The live pool comes first so a fresh detection still surfaces promptly;
    within a directory the sort decides the order anyway.
    """
    out = []
    for d in (CROPS, review_extra_dir()):
        if not d:
            continue
        try:
            for n in os.listdir(d):
                out.append((n, d))
        except OSError:
            continue          # absent or unreadable is not an error here
    return out


def crop_dir(name):
    """Which of the queue's directories a crop file is actually in.

    Everything that copies a crop out at verdict time has to ask. Naming
    recent_crops alone was right for the rolling pool and wrong for every
    harvested crop, which is not a race but a certainty: the copy simply never
    happened, and the verdict was recorded anyway with no image beside it.

    Falls back to the pool, which is where a crop that has just aged out was.
    """
    for d in (CROPS, review_extra_dir()):
        if d and os.path.exists(os.path.join(d, name)):
            return d
    return CROPS


# ── crops too small for anyone to judge ─────────────────────────────────────
# /hq cuts each tile from the ORIGINAL at native box resolution, so what the
# reviewer sees is the box's true pixel size. A 17x15 box in a 1920x1080 frame
# is ~255 pixels of animal blown up to 640 -- not a rendering problem, and not
# a judgement any person or model can make. Asking for one is worse than
# skipping it: a coin-flip "not a dog" can turn the whole frame into a
# detector NEGATIVE, teaching it to miss a dog it did find.
#
# Off by default (0). A fresh clone behaves exactly as before.
_SZ = {'by_key': {}, 'lock': threading.Lock()}
SZ_MAX = 50000        # ten times the live queue; a refill needs only the pool


def min_review_px():
    return max(0, cfg_int('review_min_px', 0, env='REVIEW_MIN_PX'))


def box_short_sides(keys):
    """{(image_id, conf2): shorter side in ORIGINAL pixels}.

    One query for the whole page, not two per crop like box_for. Keyed on
    (image_id, conf x100) because that is how a crop filename names its own
    detection everywhere else in this file -- an image with a big box and a
    tiny one must not have the tiny crop judged by the big box's size.
    """
    # A box's short side is a fact about a frame that was decoded once: it
    # cannot go stale, so the cache is bounded by size rather than by age. The
    # wall-clock wipe was pure loss -- `at` was refreshed only when it fired,
    # so a header polling the queue depth every 30 s paid a full scan of the
    # detection store every fourth minute for the life of the server.
    #
    # One scan at a time, too: this is seconds of multi-core duckdb against the
    # drives the sweep is already reading, and concurrent callers were each
    # paying it in full for the same answer. The second one waits and then
    # finds the cache filled.
    with _SZ['lock']:
        if len(_SZ['by_key']) > SZ_MAX:
            _SZ['by_key'].clear()
        want = [k for k in keys if k not in _SZ['by_key']]
        if want:
            ids = sorted({i for i, _ in want if _ID_RE.match(i)})
            if ids:
                try:
                    _, det = _detect_sql()
                    lst = ','.join("'" + i + "'" for i in ids)
                    con = duckdb.connect()
                    rows = con.execute(
                        f"SELECT CAST(image_id AS VARCHAR), "
                        f"CAST(round(conf * 100) AS INT), "
                        f"min(least(x2 - x1, y2 - y1)) "
                        f"FROM {det} WHERE CAST(image_id AS VARCHAR) "
                        f"IN ({lst}) GROUP BY 1, 2").fetchall()
                    con.close()
                    for iid, c2, side in rows:
                        _SZ['by_key'][(iid, int(c2))] = float(side)
                except Exception:
                    # the store is the source; if it cannot be read the floor
                    # simply does not apply. Never drop a crop on a failed
                    # lookup.
                    pass
    return _SZ['by_key']


ANNOT_SORTS = {
    'recent': lambda r: -r['flagged_at'],
    'oldest': lambda r: r['flagged_at'],
    'conf': lambda r: (-r['conf'], -r['ts']),
    'low': lambda r: (r['conf'], -r['ts']),
}

# "What did I judge on the 12th" over the annotation ledgers. Two dates, not
# the four presets they replace -- see the long note in audit.py, which keeps
# a copy of every line below. Three surfaces answer the same question, and
# two of them disagreeing about which rows a day covers would be a bug
# report; adv_fn_audit pins the two copies equal, character for character.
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


def _review_verdicts(want=None):
    """Every LIVE dog/not-dog verdict on the review queue, one per crop.

    Lifted out of annotated_payload because two things read this now -- the
    audit list and the count behind a delegated target -- and two readings of
    an append-only ledger with their own ideas about which line wins is two
    different answers to "how many have I done". The rules are here once:
    the newest line for a name is its verdict, and a name the in-memory set
    no longer agrees with is not a verdict at all.

    Returns (items, live) -- the collapsed list, and the live name sets the
    caller needs for its own baselines.
    """
    want = list(FLAG_LABELS) if want is None else list(want)
    items = []
    for lb in want:
        st = _store_for(lb)
        try:
            fh = open(st['labels'])
        except OSError:
            continue
        with fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(r, dict):
                    continue
                nm = r.get('crop') or ''
                m = _CROP_RE.match(nm)
                if not m:
                    continue
                # LAST LINE WINS. The ledger is append-only and a re-decision
                # rewrites the other label's file, but a name can still appear
                # twice within one file; the newest line is the verdict.
                items.append({
                    'name': nm, 'image_id': m.group(2),
                    'ts': int(m.group(1)),
                    'conf': round(int(m.group(3)) / 100.0, 2),
                    'label': lb,
                    'flagged_at': int(r.get('flagged_at') or 0),
                    # WHO judged it, beside WHEN. The rows written before the
                    # dashboard had accounts carry no author and resolve to
                    # the admin, which is who made them.
                    AUTHOR_FIELD: author_of(r.get(AUTHOR_FIELD)),
                    'has_crop': True})
    # collapse to one entry per crop, keeping the newest verdict
    by_name = {}
    for it in items:
        prev = by_name.get(it['name'])
        if prev is None or it['flagged_at'] >= prev['flagged_at']:
            by_name[it['name']] = it
    # and drop any whose verdict the in-memory set no longer agrees with --
    # an undo rewrites the file, but a stale line could survive a crash
    live = {lb: _flag_names(lb) for lb in FLAG_LABELS}
    return ([it for it in by_name.values() if it['name'] in live[it['label']]],
            live)


def review_split(who=''):
    """Whose answers, and all of them, per class.

    The same readout the two audit sheets carry, over this queue's own ledger:
    what this reader has decided in each class, and what the queue holds in
    each class. One scale per scope rather than four figures, because on a
    two-class question the number that matters is where the split falls.

    Every LIVE verdict, so it agrees with the audit list and with the count
    behind a delegated target rather than being a fifth reading of an
    append-only file.
    """
    items, _live = _review_verdicts()
    every = {'true_positive': 0, 'false_positive': 0}
    mine = {'true_positive': 0, 'false_positive': 0}
    for it in items:
        lb = it.get('label')
        if lb not in every:
            continue
        every[lb] += 1
        if who and it.get(AUTHOR_FIELD) == who:
            mine[lb] += 1
    return {'positive': 'true_positive', 'negative': 'false_positive',
            # the words the buttons on THIS page use, so the readout names
            # the classes the way the reader named them
            'words': {'true_positive': 'it\u2019s a dog',
                      'false_positive': 'not a dog'},
            'who': who, 'mine': mine, 'all': every}


def annotated_payload(page=0, size=REVIEW_PAGE, label='all', sort='recent',
                      leash='', period='', who=''):
    """Crops that already carry a verdict, for auditing the annotations.

    A misannotation is worse than an unjudged crop: it does not sit in a queue
    waiting, it goes into a dataset as ground truth and teaches the wrong
    thing. Nothing in this project could look at one again -- once flagged, a
    crop left the queue for good.

    Reads the ledgers rather than the pool. The pool rotates every few
    minutes; these crops were copied out of it when they were flagged, and
    their originals are still in the store, so an audit works on crops the
    live queue has long forgotten.
    """
    size = 100 if int(size) >= 100 else REVIEW_PAGE
    page = max(0, int(page))
    sort = sort if sort in ANNOT_SORTS else 'recent'
    want = [label] if label in FLAG_LABELS else list(FLAG_LABELS)
    items, live = _review_verdicts(want)
    # Held before the filters narrow `items`: the per-verdict tallies below
    # describe the whole list this request is reading, not the slice left
    # after the period and the leash filter.
    base = items

    # WHEN it was judged, applied server-side and before anything counts or
    # paginates: a client-side hide would leave total/pages describing rows
    # nobody can see. A row without a flagged_at cannot prove when it was
    # judged, so it sits in no period -- only in 'any time'.
    want_period = period_norm(period)
    plo, phi = period_range(want_period)
    if plo is not None or phi is not None:
        items = [it for it in items if in_period(it['flagged_at'], plo, phi)]

    items.sort(key=ANNOT_SORTS[sort])
    # Counted before the filter narrows them, so the option can say how many
    # it would show -- and counted over the SAME list the filter is applied to.
    # Taken over the dogs alone, "needs a leash call" advertised 112 and handed
    # back 2,765, because the filter also ran over every crop judged not a dog
    # and all of them satisfy "no leash verdict".
    want_leash = leash if leash in LEASH_FILTERS else 'all'
    leash_offer = {k: len(_leash_keep(items, k)) for k in LEASH_FILTERS}
    if want_leash != 'all':
        items = _leash_keep(items, want_leash)
    total = len(items)
    pages = max(1, (total + size - 1) // size)
    page = min(page, pages - 1)
    lo = page * size
    shown = items[lo:lo + size]
    return {'items': shown, 'page': page, 'size': size,
            'leash': _leash_for([c['name'] for c in shown]),
            'leash_totals': _leash_counts(),
            'split': review_split(who),
            'leash_filter': want_leash, 'leash_counts': leash_offer,
            'pages': pages, 'total': total, 'sort': sort, 'label': label,
            'period': want_period,
            # What the list holds before ANY filter. len(by_name) was
            # wrong: `want` decides which ledger files are read at all, so the
            # verdict filter narrows upstream of the baseline and the baseline
            # collapsed onto the total exactly when the one filter this view
            # has was on. Counted from the live sets instead, which do not
            # move with the request.
            'pool_unfiltered': sum(len(live[lb]) for lb in FLAG_LABELS),
            # the per-verdict tallies describe the list being read, so the
            # period narrows them too -- "5 not a dog" over a week holding 1
            # is the count line disagreeing with the grid under it
            'n_false_positive': sum(1 for i in base
                                    if i['label'] == FLAG_LABEL
                                    and i['name'] in live[FLAG_LABEL]
                                    and in_period(i['flagged_at'],
                                                  plo, phi)),
            'n_true_positive': sum(1 for i in base
                                   if i['label'] == POS_LABEL
                                   and i['name'] in live[POS_LABEL]
                                   and in_period(i['flagged_at'],
                                                 plo, phi))}


# ── model suggestions: a way to sort the queue, never a label ───────────────
# Written by tools/detect/triage_crops.py, read here and nowhere else. The
# file is a sibling of the ledgers, not part of them: nothing that builds a
# training set opens it, and tools/detect/tests/adv_triage_isolation.py
# asserts that against the source. Every record carries unverified=True.
TRIAGE_FILE = os.path.join(OUT, 'triage.jsonl')
TRIAGE_STATUS = os.path.join(OUT, 'triage_status.json')
# A run that dies leaves its last position behind and no way to know it died,
# so a status older than this is reported as stopped rather than running. The
# writer touches the file every batch, which is seconds apart even on CPU.
TRIAGE_STALE_S = 90
TRIAGE_BUCKETS = ('dog', 'animal', 'object', 'not_dog')
# What each guesser can actually SAY, in the order the filter offers it. Per
# backend because they do not answer the same question: the dog-bin gate is
# binary and has no opinion about what a not-dog is, and folding its 'not_dog'
# into 'object' would file every cow under "not an animal".
BUCKET_LABELS = {'dog': 'Looks like a dog', 'animal': 'Other animal',
                 'object': 'Not an animal', 'not_dog': 'Not a dog'}
OPEN_BUCKETS = ('dog', 'animal', 'object')
# The guessers, and what it takes to run each. A backend is only offered when
# an interpreter for it is named in config -- they are different environments
# on purpose: RF-DETR wants transformers>=5 and the SigLIP backend does not
# run on that, so installing them together would break the one that works.
TRIAGE_BACKENDS = ('siglip', 'dogbin', 'rfdetr')
RFDETR_PYTHON = cfg('rfdetr_python', '', env='RFDETR_PYTHON')
RFDETR_MODEL = cfg('rfdetr_model', 'rfdetr', env='RFDETR_MODEL')
# The dog-bin gate runs under ultralytics, a third environment again. Its
# weights are NOT config: the promoted checkpoint is already recorded in
# data/best_models.json, and a second place to write it down is a second place
# for it to go stale.
DOGBIN_PYTHON = cfg('dogbin_python', '', env='DOGBIN_PYTHON')
# The fine-tuned DINOv3 leash model (tools/detect/leash_vit.py) runs under
# torch + transformers, which the ultralytics environment does not have. Used
# only for a leash stage pinned to that model, or for a fresh leash run while
# data/best_models.json promotes one ("vit_model").
VIT_PYTHON = cfg('vit_python', '', env='VIT_PYTHON')
# Share of the 120 crops in data/hard_positives -- ones the DETECTOR was
# unsure about and a human then confirmed are dogs -- that each guesser files
# under 'dog'. Both measured the same way on the same set, which is the only
# thing that makes them comparable: the first number here was 0.98, carried
# over from a different measurement (how many real dogs land in 'other
# animals', 2.0%), and putting it beside RF-DETR's overstated the gap by
# twenty points on the one screen meant to prevent exactly that.
#
# These are the HARD positives by construction -- detector confidence 0.05 to
# 0.10 -- so neither number is this pipeline's accuracy on an average crop.
# They are a like-for-like comparison between the two guessers, which is what
# the dropdown is for.
BACKEND_INFO = {
    'siglip': {'label': 'SigLIP 2', 'recall': 0.977, 'clears': 0.943,
               'buckets': OPEN_BUCKETS,
               'note': 'a general-purpose model asked our question in our own '
                       'words. Reads the whole crop, always has an opinion, '
                       'and is the only one that leaves behind the vectors '
                       'the search box needs.'},
    'dogbin': {'label': 'Dog-bin gate', 'recall': 0.936, 'clears': 0.943,
               'buckets': ('dog', 'not_dog'),
               'note': 'the classifier this project trained on its own '
                       'reviewers\' verdicts — the only one of the three that '
                       'has seen nothing but this data. It answers a narrower '
                       'question, dog or not, with no opinion on what a '
                       'not-dog is. It does not win: SigLIP finds more of the '
                       'dogs and clears the same share of not-dogs. Writes no '
                       'search vectors.'},
    'rfdetr': {'label': 'RF-DETR', 'recall': 0.678, 'clears': 0.957,
               'buckets': OPEN_BUCKETS,
               'note': 'a COCO detector: names a concrete class or says '
                       'nothing. Weakest at finding dogs — most crops are '
                       'under 64px and a detector needs pixels on target — '
                       'but it is the least likely to call a non-dog a dog, '
                       'so it is the one for finding cows, horses and people. '
                       'Writes no search vectors.'},
}
# What the percentage beside each guesser IS. Sent to the page rather than
# written into it, so the sentence and the numbers it explains come from one
# place and cannot drift apart. '% of known dogs' on its own does not say
# which dogs, or what the guesser had to do to count -- and a number nobody
# can interpret is not the safeguard it was put there to be.
RECALL_BASIS = (
    'One fixed test, the same crops for all three: the 342 dogs and 300 '
    'not-dogs of the dog-bin validation split, every one of them labelled by '
    'a reviewer. "Finds" is the share of the dogs a guesser files under '
    '"dog"; "clears" is the share of the not-dogs it does not. A guesser that '
    'called everything a dog would score 100% and 0%, so the pair is the '
    'claim, never one number alone.')
# The part that is easy to leave out and expensive to leave out. Two of the
# three had a hand in choosing themselves against this split, which flatters
# exactly the two that lead.
RECALL_CAVEAT = (
    'None of the three trained on these crops, but two of them were TUNED '
    'against them: the dog-bin gate picked its best epoch here, and SigLIP\'s '
    'bucket rule was chosen here too. RF-DETR is the only one that has never '
    'seen this split in any form. Read the gap between the leaders as the '
    'optimistic end of its range.')
_triage_cache = {'mtime': None, 'by': {}}


def backend_of(model_id):
    """Which guesser wrote a record, from the model it names.

    52,000 records predate the backend field and carry only `model`, so the
    answer has to be derivable from that or they all vanish from a filter.
    Kept in step with triage_crops.backend_of by adv_cross_module_signatures.
    """
    m = str(model_id or '')
    if m.startswith('rfdetr'):
        return 'rfdetr'
    if m.startswith('dogbin'):
        return 'dogbin'
    if m == 'imagenet' or m.startswith('efficientnet'):
        return 'imagenet'
    return 'siglip'


def dogbin_weights():
    """The promoted dog-bin checkpoint, or '' if there is none on disk.

    Read from data/best_models.json every time rather than cached: promoting a
    new gate rewrites that file, and a guesser still running the old one
    because the dashboard read the path at import is the kind of staleness
    nobody notices.
    """
    try:
        with open(BEST_MODELS) as fh:
            best = (json.load(fh).get('projects') or {}) \
                .get('dog-bin', {}).get('best') or {}
    except (OSError, ValueError, AttributeError):
        return ''
    rel = str(best.get('weights') or '')
    if not rel:
        return ''
    p = rel if os.path.isabs(rel) else os.path.join(training_root(), rel)
    return p if os.path.exists(p) else ''


def backends_available():
    """Backends this checkout can actually RUN, in offer order."""
    out = []
    if CONFIGURED_TRIAGE:
        out.append('siglip')
    # weights as well as an interpreter: the gate is a checkpoint on this
    # machine, and offering to run one that is not there wastes a click
    if DOGBIN_PYTHON and dogbin_weights():
        out.append('dogbin')
    if RFDETR_PYTHON:
        out.append('rfdetr')
    return out


def backends_offered():
    """Backends the page may select: runnable, plus any with guesses on file.

    A backend whose interpreter is gone still has opinions worth reading, and
    the legacy `--model imagenet` one has no interpreter of its own at all --
    filtering the dropdown by runnability alone made its guesses invisible to
    every index while the tool still documented how to write them.
    """
    out = list(backends_available())
    for b in TRIAGE_BACKENDS:
        if b not in out and triage_seen(b):
            out.append(b)
    return out


def pick_backend(want):
    """The backend a request actually gets. ONE rule, used by every caller.

    The strip and the queue validated this differently -- one against the list
    of names that exist, the other against the list that can run -- so a saved
    preference for a backend this checkout cannot run had the strip describing
    one guesser while the queue served another's opinions, with nothing on
    screen admitting it.
    """
    offered = backends_offered()
    if want in offered:
        return want
    return offered[0] if offered else 'siglip'


def triage_index(backend='siglip'):
    """{crop name: {bucket, p, top}} for ONE guesser, reloaded on change.

    Per backend, because the two disagree on purpose and a filter that mixed
    them would answer with whichever ran last. Same mtime discipline as
    country_index(): the hourly rebuild has to reach a server that has been up
    for days, and a triage run appends to this file while that server is
    running.
    """
    return _triage_load(backend)[0]


def triage_seen(backend='siglip'):
    """Crops this guesser has LOOKED at, guess or no guess.

    Not the same set as the index. RF-DETR is allowed to find nothing and
    writes that down; 922 of its records on this box say exactly that. Those
    crops are finished work -- it will not re-run them -- but they carry no
    bucket, so counting coverage off the index alone left the strip reporting
    a permanent shortfall and sitting in the warn state no amount of guessing
    could clear.
    """
    return _triage_load(backend)[1]


def _triage_load(backend):
    """(guesses, looked-at) for one backend, reloaded when the file changes."""
    backend = backend if backend in TRIAGE_BACKENDS else 'siglip'
    try:
        mtime = os.path.getmtime(TRIAGE_FILE)
    except OSError:
        return _triage_cache['by'].get(backend, ({}, set()))
    # Kept per backend rather than one slot: two tabs on different guessers
    # would otherwise evict each other on every poll and re-read 52,000 lines
    # each time.
    if _triage_cache['mtime'] != mtime:
        _triage_cache.update(mtime=mtime, by={})
    if backend not in _triage_cache['by']:
        doc, seen = {}, set()
        try:
            with open(TRIAGE_FILE) as fh:
                for ln in fh:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    nm = isinstance(r, dict) and r.get('name')
                    if not nm:
                        continue
                    if backend_of(r.get('backend') or r.get('model')) \
                            != backend:
                        continue
                    seen.add(nm)
                    if r.get('bucket') not in TRIAGE_BUCKETS:
                        # A detector is allowed to find nothing, and it writes
                        # that down. The record proves the crop was looked at,
                        # which is why it is not simply absent -- but it is
                        # not a guess, so it must not become one here. Dropping
                        # any earlier guess for the crop is deliberate: last
                        # line wins, and 'this backend saw nothing' is the
                        # later word.
                        doc.pop(nm, None)
                        continue
                    # last line wins, so a --refresh re-run supersedes
                    # prefer the in-bucket name; fall back to the overall
                    # top-1 for records written before that field existed
                    doc[nm] = {'b': r['bucket'], 'p': r.get('p'),
                               # 'guess' is the current key; 'label' was used
                               # briefly and is read only so records written
                               # then still render
                               'top': r.get('guess') or r.get('label')
                               or (r.get('top') or [[None]])[0][0]}
        except OSError:
            doc, seen = {}, set()
        _triage_cache['by'][backend] = (doc, seen)
    return _triage_cache['by'][backend]


# Failures worth repeating back to the reader, most specific first.
_TRIAGE_REASONS = (
    ('out of memory', 'the GPU was full \u2014 something else on this box has it'),
    ('No module named', 'that interpreter is missing a package it needs'),
    ('CUDA driver', 'the CUDA driver would not initialise'),
    ('No such file or directory', 'a file it needed was not there'),
)


def _triage_last_error():
    """A short reason from the tail of the run log, or None.

    The tail only, and only if it is recent: the log is appended to across
    runs, and a reason lifted from one that ended yesterday is worse than
    saying nothing.
    """
    path = os.path.join(REPO, 'data', 'triage_run.log')
    try:
        if time.time() - os.path.getmtime(path) > 3600:
            return None
        with open(path, 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4096))
            tail = fh.read().decode('utf-8', 'replace')
    except OSError:
        return None
    for needle, said in _TRIAGE_REASONS:
        if needle in tail:
            return said
    return None


def _num_or(v, default):
    """A number out of a status file, or the default.

    Every caller reads a file some other process is writing, so a truncated
    write, a changed schema or a JSON NaN has to degrade to "unknown" rather
    than reach arithmetic. NaN is the one that hides: it is a float, it
    passes this cast, and it poisons everything downstream silently.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


def triage_status(backend='siglip'):
    """Progress of the suggestion run, plus how much of the queue it covers.

    Coverage is the useful half: a finished run still leaves crops unguessed
    because the live pool keeps growing underneath it, and that is the number
    that decides whether the filter is worth trusting right now. Coverage is
    per backend for the same reason the index is: RF-DETR having guessed the
    pool says nothing about whether SigLIP has.
    """
    backend = pick_backend(backend)
    doc = {}
    try:
        with open(TRIAGE_STATUS) as fh:
            doc = json.load(fh) or {}
    except (OSError, ValueError):
        doc = {}
    if not isinstance(doc, dict):
        doc = {}
    age = time.time() - float(doc.get('updated') or 0)
    # Liveness comes from the process table, not from the pid in the file.
    # os.kill(pid, 0) was the obvious check and it is wrong twice over: it
    # succeeds for a ZOMBIE, which is a dead process the parent has not waited
    # on, and it succeeds for whatever unrelated process later inherits a
    # recycled pid. Scanning for a python actually running triage_crops.py
    # answers the question that was meant -- a zombie has no command line, so
    # it cannot match.
    _reap()
    alive = bool(triage_pids())
    # A --watch run is SUPPOSED to go quiet: it finishes a pass and sleeps for
    # its whole interval before looking again. With a 90s threshold against a
    # 300s interval it read as stopped for 210 of every 300 seconds while
    # perfectly healthy, so the silence a run has announced it will keep is
    # added to the grace rather than counted against it.
    quiet_ok = TRIAGE_STALE_S + max(0, _num_or(doc.get('watch'), 0))
    # WHOSE run this is. One status file serves both guessers, so a live run
    # answers for the backend that started it and for no other. Without this
    # the strip reported an RF-DETR run as SigLIP's the moment the dropdown
    # moved -- same progress bar, same Pause button, and pressing it would
    # have stopped a run the reader was not looking at.
    run_backend = (doc.get('backend') or backend_of(doc.get('model'))) \
        if doc else None
    live = bool(doc.get('running')) and age < quiet_ok and alive
    running = live and run_backend == backend
    # STALLED means genuinely hung: the process is still alive but has stopped
    # writing. A DEAD pid is not stalled -- the run simply ended (a kill -9
    # leaves running=True with no chance to write finished=True), so it falls
    # through to the plain "not running" state instead of alarming with
    # "Run stopped, no progress for 114 min" when nothing is wrong.
    # ...and a stall belongs to the run that stalled, for the same reason
    stalled = (bool(doc.get('running')) and alive and age >= quiet_ok
               and run_backend == backend)
    tri = triage_index(backend)
    # Coverage is "has this guesser dealt with the crop", which includes the
    # ones it looked at and had nothing to say about. Counting only the crops
    # with a bucket made RF-DETR's coverage permanently short by the 922 it
    # had honestly declined, and the strip could never leave its warning.
    done = triage_seen(backend)
    pool = review_pool_names()
    have = sum(1 for n, _ in pool if n in done)
    return {'ever': bool(doc) or bool(tri),
            # Which guesser this coverage is about, what else could be asked,
            # and how each did against the crops a human has already ruled on.
            # The recall belongs on the page: switching to the weaker guesser
            # without being told it is the weaker one is a trap.
            # The OTHER guesser, when it is the one running. Only one runs at a
            # time -- they share a GPU and a status file -- so a Run press
            # while the other works can only be refused, and a button that
            # refuses without saying why is worse than one that is not there.
            'busy_with': (BACKEND_INFO.get(run_backend, {}).get('label')
                          or run_backend) if (live and run_backend != backend)
                         else None,
            'backend': backend, 'recall_basis': RECALL_BASIS,
            'recall_caveat': RECALL_CAVEAT, 'backends': [
                dict(BACKEND_INFO.get(b, {}), key=b,
                     running=(b == run_backend and live))
                for b in backends_offered()],
            # Whether a run could be STARTED, which is not the same fact as
            # whether one ever has. The strip hides itself until something has
            # run, and it carries the Run button -- so clearing the guesses hid
            # the only control that could put them back.
            'can_run': backend in backends_available(),
            # Why it is NOT running, when the run left a reason behind. A run
            # can die long after the start call returned -- a GPU filling up
            # takes as long as a model takes to load -- and the strip just went
            # quiet, so a full graphics card looked like a broken dashboard.
            'why': None if running else _triage_last_error(),
            'running': running,
            'starting': bool(doc.get('starting')) and running,
            'stalled': stalled,
            'idle': bool(doc.get('idle')),
            'watch': doc.get('watch') or 0,
            'model': doc.get('model') or '',
            'done': doc.get('done') or 0,
            'total': doc.get('total') or 0,
            'rate': doc.get('rate') or 0,
            'passes': doc.get('passes') or 0,
            'age_s': int(age) if doc else None,
            'pool': len(pool), 'guessed': have,
            'coverage': round(have / len(pool), 3) if pool else 0}


LEASH_FILTERS = ('all', 'none', 'leashed', 'unleashed')

# ── free-text search over the queue ─────────────────────────────────────────
# The crops carry a SigLIP vector each (triage_crops.py keeps the one it
# already computes) and terms carry one too (crop_search.py encodes them). A
# search is therefore a dot product here -- no model in this process, and the
# dashboard's environment has no torch to run one with.
VEC_FILE = os.path.join(OUT, 'triage_vecs.npz')
TERM_FILE = os.path.join(OUT, 'search_terms.npz')
_VEC = {'at': None, 'names': None, 'vecs': None, 'model': ''}
_TERM = {'at': None, 'terms': {}, 'model': ''}
SEARCH_RETRY_S = 120
SEARCH_TERM_MAX = 48
_TERM_TRIED = {}
# The single in-flight encoder: 'sent' is the batch it carries, 'want' the
# words queued behind it, 'bad' the ones whose last attempt exited non-zero.
_TERM_JOB = {'proc': None, 'want': set(), 'sent': set(), 'bad': set()}


def search_term_ok(term):
    """Whether a word is one this dashboard will hand to the encoder.

    Anything accepted is permanent: crop_search.py has --add and no --remove,
    and the whole store comes back as the review page's suggestion list. A
    plain GET reaches this -- a typo'd URL, a bookmark, an <img src> on any
    page the operator visits -- so an unvalidated term meant a stranger could
    put a sentence in front of the next reviewer. '../../etc/passwd' is in the
    live store because a route probe asked for it once.

    A search phrase, then: words, spaces, and the punctuation that occurs
    inside words. Nothing shaped like a path, a flag or a shell.
    """
    return (2 <= len(term) <= SEARCH_TERM_MAX
            and all(c.isalnum() or c in " '-" for c in term))


def _npz(path, state, load):
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        state.update(at=None)
        return False
    if state['at'] == stamp:
        return True
    try:
        import numpy as np
        d = np.load(path, allow_pickle=False)
    except Exception:
        state.update(at=None)
        return False
    load(d)
    state['at'] = stamp
    return True


def crop_vectors():
    """(names, matrix, model) for the pool, or (None, None, '')."""
    def load(d):
        _VEC.update(names=[str(x) for x in d['names']], vecs=d['vecs'],
                    model=str(d['model']))
    if not _npz(VEC_FILE, _VEC, load):
        return None, None, ''
    return _VEC['names'], _VEC['vecs'], _VEC['model']


def search_terms():
    """({term: vector}, model) that have been encoded."""
    def load(d):
        _TERM.update(terms={str(t): d['vecs'][i]
                            for i, t in enumerate(d['terms'])},
                     model=str(d['model']))
    if not _npz(TERM_FILE, _TERM, load):
        return {}, ''
    return _TERM['terms'], _TERM['model']


def search_ready():
    """Terms that can be searched right now, for the page's datalist."""
    terms, tmodel = search_terms()
    _, _, cmodel = crop_vectors()
    # a term encoded by one model cannot be compared with crops embedded by
    # another; the numbers would still come out and mean nothing
    return sorted(terms) if (terms and tmodel == cmodel) else []


def search_scores(term):
    """({crop name: similarity}, why) -- `why` is None when scores are usable.

    The two failure modes are worth telling apart, because one is a wait and
    the other is a job to do. 'unknown' means nobody has encoded this word
    yet, which fixes itself. 'mismatch' means the crops and the words come
    from different models, which nothing on this page can fix.
    """
    term = (term or '').strip()
    if not term:
        return None, 'unknown'
    terms, tmodel = search_terms()
    names, vecs, cmodel = crop_vectors()
    if names is None:
        return None, 'novectors'
    if tmodel and cmodel and tmodel != cmodel:
        return None, 'mismatch'
    if term not in terms:
        return None, 'unknown'
    sims = vecs.astype('float32') @ terms[term].astype('float32')
    return {names[i]: float(sims[i]) for i in range(len(names))}, None


def search_coverage(pooled=None):
    """(crops with a vector, crops in the pool) -- how much of it is searchable.

    A vector belongs to a crop FILE, and the review pool rotates: 3,000 crops,
    turned over in under an hour while the harvest runs. Vectors are written
    by the guesser as it works, so leaving it stopped lets coverage fall to
    nothing while every part of the search still looks healthy. It did: 4,513
    vectors, 3,010 crops in the pool, zero crops in both, and a search that
    silently reordered nothing. This number is what makes that visible.
    """
    names, _, _ = crop_vectors()
    have = set(names or ())
    # the caller has usually just listed the pool; listing it again is five
    # thousand stat entries per page turn for an answer already in hand
    pool = {n for n, _ in (review_pool_names() if pooled is None else pooled)}
    return len(pool & have), len(pool)


def search_learn(term):
    """Ask for a term to be encoded in the background. Returns what to say.

    'learning' one is running, or has just been started
    'failed'   the last attempt at this word exited badly
    'unknown'  there is no interpreter here that could encode it

    ONE encoder at a time, with the rest queued. Every unknown word spawned
    its own process, each of which loads SigLIP; typing three words in a row
    put three copies of it in memory and -- before crop_search.py took a lock
    -- let them overwrite each other's work.

    A failed attempt has to be sayable. The encoder needs an environment with
    transformers in it, and when it does not have one it dies on the import in
    under a second -- while the page went on promising an answer 'in a moment'
    for as long as anyone cared to wait.
    """
    term = (term or '').strip()
    # TRIAGE_PYTHON, not the scorer's: encoding a word needs transformers,
    # and the environment that made the crop vectors is the one env guaranteed
    # to have it. MISTAKES_PYTHON is an ultralytics env and on this box has no
    # transformers at all, so preferring it meant every newly typed word died
    # on the import in under a second while the page said 'learning' forever.
    py = TRIAGE_PYTHON if CONFIGURED_TRIAGE else (mistakes_python() or
                                                  TRIAGE_PYTHON)
    script = os.path.join(REPO, 'tools', 'detect', 'crop_search.py')
    # A term that will not be stored is answered exactly like one nobody has
    # encoded, which is what it is and always will be -- there is no path from
    # here that ends with it in the store.
    if not term or not search_term_ok(term):
        return 'unknown'
    if not py or not os.path.exists(script):
        return 'unknown'
    now = time.time()
    with _SPAWN_LOCK:
        job = _TERM_JOB
        if job['proc'] is not None and job['proc'].poll() is None:
            # one is already running: ride along with it rather than start a
            # second copy of the model
            job['want'].add(term)
            return 'learning'
        if job['proc'] is not None:
            # It has exited: judge the batch it was carrying before starting
            # another, or a broken environment retries in silence forever.
            # Judged PER TERM, by whether the word actually landed in the
            # cache -- not by the exit code over the whole batch. One word
            # argparse would not take (anything starting with '-') sinks the
            # whole --add, and blaming the exit code told a reviewer that the
            # perfectly good word they had typed 'could not be encoded'.
            done = set(search_terms()[0])
            for t in job['sent']:
                if t in done:
                    job['bad'].discard(t)
                else:
                    job['bad'].add(t)
            job.update(proc=None, sent=set())
        # keyed by whatever anyone typed, so it needs a ceiling for the same
        # reason _TERM_TRIED does
        if len(job['bad']) > 512:
            job['bad'] = set(sorted(job['bad'])[-256:])
        if now - _TERM_TRIED.get(term, 0) < SEARCH_RETRY_S:
            return 'failed' if term in job['bad'] else 'learning'
        job['want'].add(term)
        batch = sorted(job['want'])
        # `pop`, not `del`: two threads reaching this under different terms
        # both prune, and the second one used to raise KeyError
        if len(_TERM_TRIED) > 512:
            for k, _ in sorted(_TERM_TRIED.items(),
                               key=lambda kv: kv[1])[:256]:
                _TERM_TRIED.pop(k, None)
        for t in batch:
            _TERM_TRIED[t] = now
        try:
            log = open(os.path.join(REPO, 'data', 'crop_search.log'), 'a')
            # --add-json, not --add: a word beginning with '-' is a word
            # somebody can type, and as an --add value argparse reads it as a
            # flag and rejects the batch it was in
            proc = subprocess.Popen(
                [py, script, '--add-json', json.dumps(batch)], cwd=REPO,
                stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                start_new_session=True)
            _SPAWNED.append(proc)
            job.update(proc=proc, want=set(), sent=set(batch))
            return 'learning'
        except Exception:
            job['want'].discard(term)
            job['bad'].add(term)
            return 'failed'


def _leash_keep(items, want, key='name'):
    """Narrow a list of crops by leash state. 'none' = no verdict recorded.

    Kept separate from the dog verdict on purpose: "a dog I have not decided
    the leash for" is the question this whole axis exists to answer, and it is
    not expressible as a value of the dog verdict.
    """
    if want not in LEASH_FILTERS or want == 'all':
        return items
    got = _leash_for([c[key] for c in items])
    if want == 'none':
        return [c for c in items if c[key] not in got]
    return [c for c in items if got.get(c[key]) == want]


def _leash_for(names):
    """{crop: 'leashed'|'unleashed'} for the crops about to be shown."""
    mod = leash_store()
    if not mod:
        return {}
    try:
        return mod.labels_for(names)
    except Exception:
        return {}


def _leash_counts():
    mod = leash_store()
    if not mod:
        return None            # None means "no store", not "none recorded"
    try:
        return mod.counts()
    except Exception:
        return None


GATE_FILTERS = ('all', 'dog', 'not_dog', 'none')


def _gate_covers(backend):
    """Does the gate's own filter already answer this backend's question?

    The dog-bin gate has a dedicated control, so the page does not also offer
    it as a guess filter -- two dropdowns over one model's verdict is a choice
    the reader has to work out is not a choice. Written once, here, because
    the page's decision to hide a control and the server's decision to ignore
    its value have to be the same decision.
    """
    return backend == 'dogbin' and bool(triage_index('dogbin'))


def review_payload(page=0, size=REVIEW_PAGE, sort=None, country='',
                   suggest='', leash='', find='', backend='siglip', gate='',
                   who=''):
    """Unflagged crops for the bulk-review page, paginated (§ bulk flagging).

    Flagged names are excluded server-side so a reload, a restart or a second
    browser can never resurface something already judged. One listdir over the
    pool (retention is 3000), no per-file stat.

    ``sort`` matters for what this page is actually FOR, and the default is
    'low' -- least confident first. The detector's low-confidence boxes are
    where it is least sure and where a human adds the most information: they
    are the crops most likely to be wrong in either direction, so judging them
    both cleans the pipeline and teaches the gate the most per click.

    'conf' (highest first) is still one option away, and it answers a
    different question -- the confident mistakes are the ones worth mining as
    hard negatives. It was the default until the queue grew a size floor;
    with unjudgeable crops now held back, the low end is worth a person's
    time again.

    ``reserve`` is the next slice after the page. The client consumes it to
    backfill a tile it just flagged, so the grid keeps a constant length
    without a round trip and without renumbering everything on screen.

    ``size=0`` is the header's queue-depth poll: the total, and no crops. It
    used to land on REVIEW_PAGE one line down, so a poll every 30 s built the
    full page AND its reserve and warmed a hundred HQ cuts for a page nobody
    was looking at.
    """
    count_only = int(size) == 0
    size = 100 if int(size) >= 100 else REVIEW_PAGE
    page = max(0, int(page))
    sort = sort if sort in REVIEW_SORTS else REVIEW_SORT_DEFAULT
    key = REVIEW_SORTS[sort]
    # _flag_names(), never the raw global: _flagged is None until something
    # lazily loads the ledger, so reading it directly made /review 500 on a
    # freshly started server that had not yet served /api/detect/crops.
    with _flag_lock:
        flagged = set(_flag_names(FLAG_LABEL))
        positives = set(_flag_names(POS_LABEL))
        judged_ids = _all_flagged_ids()
        n_pos = len(positives)
    # the empty payload carries the dropdown too, or a reviewer who filters
    # down to zero crops loses the control that would let them filter back out
    _cd = country_index()
    empty = {'items': [], 'reserve': [], 'page': 0, 'size': size, 'sort': sort,
             'total_unflagged': 0, 'flagged_total': len(flagged), 'pages': 0,
             'positive_total': n_pos, 'seen_total': 0,
             'country': (country or '').upper(),
             'countries': [{'iso': i, 'name': _cd.get('names', {}).get(i, i),
                            'n': n}
                           for i, n in sorted((_cd.get('counts') or {}).items(),
                                              key=lambda kv: (-kv[1], kv[0]))],
             'countries_generated': _cd.get('generated')}
    pooled = review_pool_names()
    if not pooled:
        return empty
    names = [n for n, _ in pooled]
    # which directory each crop came from, so the client can be served the
    # right bytes without guessing
    where = {n: d for n, d in pooled}
    try:
        full = set(os.listdir(os.path.join(CROPS, 'full')))
    except OSError:
        full = set()
    # An image_id can legitimately produce SEVERAL crops: the harvest wrote the
    # same Mapillary image into more than one 5-degree cell (boundary overlap),
    # and the sweep enumerates per cell, so it detects on the same jpg once per
    # cell. Showing all of them wastes the reviewer's time on identical tiles.
    # Judge each image ONCE: keep one crop per image_id, and treat the image as
    # already judged if ANY of its crops was flagged -- otherwise flagging one
    # copy just promotes its twin into the queue.
    flagged_ids = {m.group(2) for m in
                   (_CROP_RE.match(nm) for nm in flagged) if m}
    with _seen_lock:
        seen_ids = set(_seen_ids())
    # either verdict, or a pass, takes the image out of the queue
    judged = judged_ids | seen_ids
    # The country of each crop, by point-in-polygon on the image's real
    # lat/lon (see country_index.py). '' means the lookup found no coordinates
    # or the point fell outside every polygon -- at sea, usually. Those crops
    # stay in the unfiltered queue; hiding them would silently shrink the
    # reviewable pool.
    cdoc = country_index()
    by_country = cdoc.get('by_image') or {}
    want_backend = pick_backend(backend)
    _tri = triage_index(want_backend)
    want = (country or '').upper()
    want_sg = suggest if suggest in TRIAGE_BUCKETS or suggest == 'none' else ''
    # A filter the chosen guesser cannot honour is dropped, not applied. The
    # control hides itself when a backend has no guesses, so switching to a
    # fresh one while filtered to 'Looks like a dog' emptied the queue and
    # took away the only thing that could put it back.
    if not _tri and want_sg:
        want_sg = ''
    # ...and neither is a bucket this guesser cannot produce. The page hides
    # the guess filter whenever the dog-bin gate's own axis covers it, but
    # hiding a control does not unset it: the value stayed in the request and
    # the server kept honouring it, so choosing the gate could empty the queue
    # with no chip, no cross to clear it, no control on screen and no
    # "narrowed from" -- every surface the redesign added to make an empty
    # queue explainable, silent at once. The server decides, and echoes what
    # it decided so the page can follow.
    _can_say = set(BACKEND_INFO.get(want_backend, {}).get('buckets')
                   or OPEN_BUCKETS) | {'none'}
    if want_sg and (want_sg not in _can_say or _gate_covers(want_backend)):
        want_sg = ''
    want_leash = leash if leash in LEASH_FILTERS else 'all'
    # Always the dog-bin gate, whatever the toggle above is set to: this axis
    # is ONE model's verdict on the reviewer's own question, not "the current
    # guesser's opinion", so it must not move when the toggle does.
    _gate = triage_index('dogbin')
    want_gate = gate if gate in GATE_FILTERS else 'all'
    if not _gate:
        want_gate = 'all'
    want_find = (find or '').strip()
    cands = []
    for name in names:
        m = _CROP_RE.match(name)
        if not m or name in flagged or name in positives:
            continue
        iid = m.group(2)
        if iid in judged:      # flagged, or already looked at and kept
            continue
        iso = by_country.get(iid, '')
        sg = _tri.get(name) or {}
        cands.append({'name': name, 'image_id': iid,
                      'ts': int(m.group(1)),
                      'conf': round(int(m.group(3)) / 100.0, 2),
                      'country': iso,
                      # a GUESS, carried under its own keys so no reader can
                      # confuse it with the verdict fields
                      'sg': sg.get('b', ''), 'sgp': sg.get('p'),
                      'sgl': sg.get('top'),
                      # harvested crops have no burned-in preview frame, so
                      # the lightbox opens on the ORIGINAL through /hq
                      'harvested': where.get(name) != CROPS,
                      'has_full': name in full})
    # Hold back what cannot be judged. A crop whose geometry the store does
    # not have yet (~9.5% of the live pool, shard not committed) is NOT
    # dropped: unknown size is not the same fact as too small.
    too_small = 0
    floor = min_review_px()
    if floor > 0 and cands:
        sides = box_short_sides([(c['image_id'], int(round(c['conf'] * 100)))
                                 for c in cands])
        big = []
        for c in cands:
            side = sides.get((c['image_id'], int(round(c['conf'] * 100))))
            if side is not None and side < floor:
                too_small += 1
                continue
            big.append(c)
        cands = big
    cands.sort(key=key)          # sort first: the survivor is the best copy
    # NB: not `seen_ids` -- that name holds the reviewed-and-kept ledger above,
    # and reusing it here reported the page count as the reviewed total
    items, emitted = [], set()
    for c in cands:
        if c['image_id'] in emitted:
            continue
        emitted.add(c['image_id'])
        items.append(c)

    # ── collapse near-duplicates ───────────────────────────────────────────
    # One row per Mapillary sequence: consecutive frames of the same animal on
    # the same pass are one judgement, not eight. A crop whose sequence is not
    # cached yet stays visible (failing toward showing it twice, never toward
    # hiding a judgement) and gets queued for a background lookup.
    with _seq_lock:
        smap = dict(_seq_map())
    warm_sequences(getattr(BoardHandler, 'db', 'data/catalog.duckdb'),
                   [c['image_id'] for c in items])
    # A verdict covers the whole pass. Without this the collapse would be
    # cosmetic: judge the one crop on screen and its seven siblings simply
    # promote themselves into the next page.
    # a verdict covers the frames around it, not the whole recording session
    judged_seq = {}
    for i in judged:
        sq, ts = _seq_of(smap.get(i))
        if sq and ts is not None:
            judged_seq.setdefault(sq, []).append(ts)
    kept, seen_seq, collapsed = [], {}, 0
    # Pool-wide, not a fallback. The perceptual hash used to run only for a
    # crop whose sequence was unknown, so two crops from DIFFERENT sequences
    # showing the same animal in the same frame both survived -- which is how
    # near-identical crops ended up judged twice. Measured on the live pool:
    # 127 of 1,742 hashable survivors had a twin, every one of them from
    # another sequence.
    dup_seen = DupIndex()
    dup_judged = judged_dup_index()

    def near(bucket, sq, ts):
        """Another frame of this pass already accounted for, within the window."""
        if ts is None:
            return sq in bucket          # no timestamp: fall back to per-session
        return any(abs(ts - t) <= SEQ_WINDOW_S for t in bucket.get(sq, []))

    for c in items:
        sq, ts = _seq_of(smap.get(c['image_id']))
        if sq and near(judged_seq, sq, ts):
            collapsed += 1
            continue
        if sq and near(seen_seq, sq, ts):
            collapsed += 1
            continue
        # Hashed from the directory the crop is actually in. Joining CROPS
        # unconditionally silently returned None for every harvested crop --
        # 1,023 of 2,757, 37% of the pool -- so the hash check had no effect
        # on more than a third of the queue.
        h = _dhash(os.path.join(where.get(c['name'], CROPS), c['name']),
                   c['name'])
        if h is not None:
            if dup_judged.hit(h) or dup_seen.hit(h):
                collapsed += 1
                continue
            dup_seen.add(h)
        if sq:
            seen_seq.setdefault(sq, []).append(ts if ts is not None else 0.0)
            c['seq'] = sq
        kept.append(c)

    # Tally, then filter -- in that order, and both AFTER the collapse.
    # Filtering at candidate time made the counts describe a larger population
    # than the queue: the per-image dedup and the sequence collapse run later
    # and remove more, so every option overstated (BRA advertised 1,460 and
    # returned 1,079). Counting what actually survives makes the number the
    # option shows identical to the number it delivers, by construction.
    offer, tallied = {}, set()
    for c in kept:
        if c['country'] and c['image_id'] not in tallied:
            tallied.add(c['image_id'])
            offer[c['country']] = offer.get(c['country'], 0) + 1
    coverage = (round(len(tallied) / len(kept), 3)) if kept else 0
    # Counted on the same population the filter will select from, and after
    # the collapse, so the number on the option is the number it delivers.
    sg_offer = {'none': 0}
    for c in kept:
        k = c.get('sg') or 'none'
        sg_offer[k] = sg_offer.get(k, 0) + 1
    # What the queue would hold with nothing narrowed, for the caption's
    # "narrowed from" readout. Taken here, after the dedup and the sequence
    # collapse, because those are not filters -- they are what the queue IS.
    # Comparing against the raw pool would advertise a reduction the reviewer
    # never chose and could not undo.
    pool_unfiltered = len(kept)
    if want:
        kept = [c for c in kept if c['country'] == want]
    if want_sg:
        kept = [c for c in kept
                if (c.get('sg') or 'none') == want_sg]
    # The gate is its own axis, not a rival taxonomy. It answers the question
    # the REVIEWER is answering -- is this a dog -- where the guess filter
    # answers what kind of thing it is, so narrowing by one while reading the
    # other is the useful move and swapping between them is not. Same shape as
    # the leash axis, and for the same reason.
    gate_offer = {'all': len(kept), 'none': 0, 'dog': 0, 'not_dog': 0}
    for c in kept:
        k = (_gate.get(c['name']) or {}).get('b') or 'none'
        if k in gate_offer:
            gate_offer[k] += 1
    if want_gate and want_gate != 'all':
        kept = [c for c in kept
                if ((_gate.get(c['name']) or {}).get('b') or 'none')
                == want_gate]
    # after the collapse and the country/guess/gate filters, for the same
    # reason those are: the number an option advertises has to be the number it
    # hands back, and every filter above this one has already removed crops
    leash_offer = {k: len(_leash_keep(kept, k))
                   for k in ('all', 'none', 'leashed', 'unleashed')}
    if want_leash and want_leash != 'all':
        kept = _leash_keep(kept, want_leash)
    # Search orders the queue, it does not cut it. "Find me cats" means "put
    # the cat-looking ones first so I can work through them", and a hard cut
    # would also throw away the near-misses, which are exactly the crops worth
    # a human's eye.
    find_state, find_hits = 'off', 0
    if want_find:
        scores, why = search_scores(want_find)
        if scores is None:
            # A mismatch has to ask for an encode too, or it is terminal.
            # crop_search.add() re-encodes the whole vocabulary under whichever
            # model the CROP vectors carry, so this is exactly what clears it
            # -- and search_learn() is the only thing in the dashboard that
            # runs it. Gating the call on 'unknown' meant the one state that
            # cannot fix itself was the one state that never asked for help,
            # and free-text search stayed dead until somebody ran the tool by
            # hand. Which is the state this box was left in earlier today.
            if why in ('unknown', 'mismatch'):
                asked = search_learn(want_find)
                find_state = why if (why == 'mismatch' and asked == 'learning')\
                    else asked
            else:
                find_state = why
        else:
            scored = [(scores.get(c['name']), c) for c in kept]
            have = [(v, c) for v, c in scored if v is not None]
            miss = [c for v, c in scored if v is None]
            have.sort(key=lambda t: -t[0])
            for v, c in have:
                c['find'] = round(v, 4)
            kept = [c for _, c in have] + miss
            # 'on' only if it actually ordered something. A word encoded
            # against a vector store that covers none of this queue used to
            # report success and change nothing, which is indistinguishable
            # from a model returning nonsense -- and is what it looked like.
            find_state, find_hits = ('on' if have else 'cold'), len(have)
    items = kept
    total = len(items)
    pages = max(1, -(-total // size))
    page = min(page, pages - 1)
    lo = page * size
    shown = [] if count_only else items[lo:lo + size]
    ahead = [] if count_only else items[lo + size:lo + 2 * size]
    if not count_only:
        warm_hq([c['name'] for c in items[lo:lo + 2 * size]])
    return {'items': shown, 'reserve': ahead,
            'page': page, 'size': size, 'sort': sort, 'total_unflagged': total,
            # images judged, not crop FILES judged -- so it is the same unit as
            # total_unflagged and the two sum to a meaningful denominator
            'pages': pages, 'flagged_total': len(flagged_ids),
            # never a silent cap: the page says how many it is holding back
            'too_small': too_small, 'min_px': floor,
            # what the model guessed, and how many of each are in the queue.
            # 'suggest_ready' is how the page knows whether to offer the
            # control at all -- an empty file means nobody has run the tool.
            'suggest': want_sg, 'suggest_counts': sg_offer,
            'suggest_ready': bool(_tri),
            # what the queue holds before any filter, so the caption can
            # say what it was narrowed from
            'pool_unfiltered': pool_unfiltered,
            # which guesser's opinions the filter above is showing, and what
            # that guesser is able to say. The dog-bin gate answers dog or
            # not-dog and nothing else, so offering it 'Other animal' would be
            # offering an option that can only ever return nothing.
            'backend': want_backend,
            'buckets': [{'key': b, 'label': BUCKET_LABELS.get(b, b)}
                        for b in (BACKEND_INFO.get(want_backend, {})
                                  .get('buckets') or OPEN_BUCKETS)],
            # The gate's own axis. Offered only once it has verdicts covering
            # this queue -- an empty dropdown that filters nothing is worse
            # than no dropdown, the same rule the guess filter follows.
            'gate': want_gate, 'gate_counts': gate_offer,
            'gate_ready': bool(_gate),
            'gate_label': BACKEND_INFO.get('dogbin', {}).get('label')
                          or 'Dog-bin gate',
            # crops only: the set's manifest sits in the same directory
            'harvested_available': sum(1 for n, d in pooled
                                       if d != CROPS and _CROP_RE.match(n)),
            'positive_total': n_pos, 'seen_total': len(seen_ids),
            'collapsed': collapsed,
            # leash verdicts for the crops on THIS page, so a button can show
            # what was already decided. Its own axis and its own store: a crop
            # can be a dog and unjudged for leash, or the reverse.
            'leash': _leash_for([c['name'] for c in shown + ahead]),
            'leash_totals': _leash_counts(),
            'split': review_split(who),
            'leash_filter': want_leash, 'leash_counts': leash_offer,
            'find': want_find, 'find_state': find_state,
            'find_hits': find_hits, 'find_terms': search_ready(),
            # searchable / in the pool, so a search that can't work says why
            'find_cover': search_coverage(pooled),
            # Options tallied from the live queue, NOT from the index's
            # counts. The index spans the rolling pool plus both flag ledgers,
            # while this queue excludes everything already judged, kept, or
            # collapsed -- so index counts advertised crops that could never be
            # returned. Measured on the running server: 60 of 60 options were
            # dead, together promising 4,090 crops that did not exist. Counting
            # what actually survives makes an empty option impossible rather
            # than merely unintended.
            'country': want,
            'countries': [{'iso': i,
                           'name': cdoc.get('names', {}).get(i, i), 'n': n}
                          for i, n in sorted(offer.items(),
                                             key=lambda kv: (-kv[1], kv[0]))],
            'countries_generated': cdoc.get('generated'),
            # how much of the queue the index can currently place. The pool
            # turns over every ~4 minutes at sweep rate, so this is the number
            # that says whether the filter is usable at all -- shown on the
            # country <select>'s own tooltip, because for a long time it was
            # computed here and rendered nowhere, and a crop directory the
            # index never walked cost the filter 1,593 crops in silence.
            'country_coverage': coverage}


# Children this server started, kept only so they can be reaped. A Popen whose
# object is dropped is never waited on, so when the child exits it stays in the
# table as a zombie -- and a zombie still has a /proc entry, so os.kill(pid, 0)
# reports it alive. That is how a finished guesser went on claiming to be
# "Guessing crops" with a Pause button underneath it.
_SPAWNED = []
# Guards the check-then-spawn in triage_control, and _SPAWNED with it. This is
# a ThreadingHTTPServer: two tabs pressing Run land in two threads, both see no
# process running, and both start one. Measured -- two simultaneous POSTs both
# answered "guessing started", and two guessers then worked the same queue and
# appended to the same file.
_SPAWN_LOCK = threading.Lock()


def _reap():
    """Collect any spawned child that has exited. Cheap and idempotent."""
    for proc in list(_SPAWNED):
        try:
            if proc.poll() is not None:
                _SPAWNED.remove(proc)
        except Exception:
            _SPAWNED.remove(proc)


def _script_pids(script, *need_args):
    """PIDs of processes that ARE `python .../<script>`, with those arguments.

    Matched on argv structure, not on the command line as one string. The
    substring version matched any process whose command line merely CONTAINED
    the script's name and the word python -- which is true of every shell
    running a command that mentions it, including `pgrep -f triage_crops.py`
    typed with a full interpreter path. Harmless while only reading, and not
    harmless at all one function later, where the answer is handed to SIGTERM.

    argv[0] must be a python, and some later argument must BE the script --
    a `python -c` whose code quotes the filename carries it inside one large
    argument and no longer matches.
    """
    out = []
    try:
        listing = os.listdir('/proc')
    except OSError:
        return out
    for d in listing:
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as f:
                argv = [a for a in f.read().decode('utf-8', 'replace').split('\0')
                        if a]
        except OSError:
            continue
        if len(argv) < 2 or 'python' not in os.path.basename(argv[0]):
            continue
        if not any(a == script or a.endswith('/' + script) for a in argv[1:]):
            continue
        if any(w not in argv[1:] for w in need_args):
            continue
        out.append(int(d))
    return out


def sweep_pids():
    """PIDs of running sweep processes (never matches this server)."""
    return _script_pids('sweep.py', 'run')


def triage_pids():
    """PIDs running the crop guesser.

    Found by scanning /proc rather than read from the status file: a killed run
    never gets to clear its own `running: true`, so that file's pid outlives it
    and can be recycled onto something else entirely. Signalling a pid because
    a stale JSON named it is how you kill an unrelated process.
    """
    return _script_pids('triage_crops.py')


def triage_control(action, backend='siglip'):
    """stop = SIGTERM; start = relaunch detached in --watch mode.

    Stopping loses nothing: the guesser appends each batch to triage.jsonl as
    it goes, and a fresh run skips crops already in there.

    Serialised: deciding whether one is running and starting one has to be a
    single step, or two clicks race into two guessers.
    """
    with _SPAWN_LOCK:
        return _triage_control(action, backend)


def _running_backend():
    """Which guesser the live status file belongs to, or None if none is."""
    try:
        with open(TRIAGE_STATUS) as fh:
            doc = json.load(fh) or {}
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    # the run says so itself when it can; backend_of(model) is the fallback
    # for a status file written before the field existed
    return doc.get('backend') or backend_of(doc.get('model'))


def _triage_control(action, backend='siglip'):
    _reap()
    backend = pick_backend(backend)
    pids = triage_pids()
    if action == 'stop':
        if not pids:
            return {'ok': True, 'running': False, 'msg': 'already stopped'}
        # Stop MY guesser, never the other one. SIGTERM went to every
        # triage_crops.py alive whatever backend it was running, and the
        # button reads Pause for a moment after the dropdown moves, before
        # the next poll corrects it -- so a fast click could end the other
        # guesser's run with nothing on screen saying it had.
        other = _running_backend()
        if other and other != backend:
            return {'ok': False, 'running': False,
                    'msg': f'that is the '
                           f'{BACKEND_INFO.get(other, {}).get("label") or other}'
                           f' run — switch to it to stop it'}
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        return {'ok': True, 'running': False,
                'msg': 'stopping — guesses already written are kept'}
    if action == 'start':
        if pids:
            # Which guesser is already on the card. 'already running' under a
            # dropdown set to the other one reads as a bug in the button.
            other = _running_backend()
            if other and other != backend:
                return {'ok': False, 'running': False,
                        'msg': f'the {BACKEND_INFO.get(other, {}).get("label") or other} '
                               f'guesser is running — they share the card, so '
                               f'pause it first'}
            return {'ok': True, 'running': True, 'msg': 'already running'}
        # Each backend has its own interpreter, because they cannot share one:
        # RF-DETR needs transformers>=5 and SigLIP 2 is loaded by the 4.x the
        # rest of this pipeline runs on. Refusing here beats launching a
        # process that dies on an import.
        if backend not in backends_available():
            return {'ok': False, 'running': False,
                    'msg': f'no interpreter configured for the {backend} '
                           f'guesser (set {backend}_python in the dashboard '
                           f'config)' if backend != 'siglip' else
                           'no interpreter configured for the guesser'}
        py = {'rfdetr': RFDETR_PYTHON,
              'dogbin': DOGBIN_PYTHON}.get(backend) or TRIAGE_PYTHON
        script = os.path.join(REPO, 'tools', 'detect', 'triage_crops.py')
        if not os.path.exists(script):
            return {'ok': False, 'running': False, 'msg': 'triage_crops.py is missing'}
        logp = os.path.join(REPO, 'data', 'triage_run.log')
        try:
            log = open(logp, 'a')
            argv = [py, script, '--watch', str(TRIAGE_WATCH)]
            model = {'rfdetr': RFDETR_MODEL,
                     'dogbin': 'dogbin'}.get(backend) or TRIAGE_MODEL
            if model:
                argv += ['--model', model]
            if backend == 'dogbin':
                argv += ['--weights', dogbin_weights()]
            if TRIAGE_DEVICE:
                argv += ['--device', TRIAGE_DEVICE]
            proc = subprocess.Popen(
                argv,
                cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                start_new_session=True)
            _SPAWNED.append(proc)
        except Exception as e:
            return {'ok': False, 'running': False, 'msg': str(e)}
        # The usual failure is a python without torch or transformers, and it
        # dies on the import -- instantly, and after this call has already
        # returned "started". Wait long enough to catch that and hand back the
        # reason instead of a strip that says "not running" for no visible
        # cause.
        try:
            code = proc.wait(timeout=2.5)
            if proc in _SPAWNED:
                _SPAWNED.remove(proc)      # wait() already reaped it
        except subprocess.TimeoutExpired:
            # Stamp the status file as ours before returning. The guesser
            # rewrites it, but only once the model is loaded, which is tens of
            # seconds -- and until then the file still describes the PREVIOUS
            # run. A stale `updated` next to a process that is now alive is
            # exactly the shape of "stalled", so the strip announced "Run
            # stopped" the moment you pressed Run.
            try:
                tmp = TRIAGE_STATUS + '.tmp'
                now = time.time()
                with open(tmp, 'w') as fh:
                    # Whose run this is, said outright. Everything that asks
                    # reads it, and a stamp that omitted it fell back to
                    # backend_of(model) over an absent model -- which answers
                    # 'siglip', so every freshly started RF-DETR run was
                    # attributed to the other guesser for the tens of seconds
                    # its model takes to load.
                    json.dump({'running': True, 'starting': True,
                               'backend': backend, 'model': model,
                               'pid': proc.pid, 'started': now,
                               'updated': now, 'done': 0, 'total': 0,
                               'watch': TRIAGE_WATCH, 'schema': 1}, fh)
                os.replace(tmp, TRIAGE_STATUS)
            except OSError:
                pass
            return {'ok': True, 'running': True, 'msg': 'guessing started'}
        tail = ''
        try:
            with open(logp) as fh:
                lines = [x.strip() for x in fh.readlines() if x.strip()]
            tail = lines[-1] if lines else ''
        except OSError:
            pass
        hint = ('' if 'triage_python' in load_cfg() or
                os.environ.get('TRIAGE_PYTHON') else
                ' Set "triage_python" in dashboard.config.json to an '
                'interpreter that has torch and transformers.')
        return {'ok': False, 'running': False,
                'msg': f'exited immediately (code {code}). {tail}{hint}'.strip()}
    return {'ok': False, 'msg': 'unknown action'}


def _pid_gate_root(pid):
    """The stages root a gate_store process writes under: its $GATE_ROOT
    (anchored at the repo, as gate_store anchors it), or data/."""
    data = os.path.realpath(os.path.join(REPO, 'data'))
    try:
        with open(f'/proc/{pid}/environ', 'rb') as f:
            env = dict(kv.split('=', 1) for kv in
                       f.read().decode('utf-8', 'replace').split('\0')
                       if '=' in kv)
    except OSError:
        return data
    r = env.get('GATE_ROOT')
    if not r:
        return data
    return os.path.realpath(r if os.path.isabs(r) else os.path.join(REPO, r))


def gate_pids(stage='gate', root=None):
    """PIDs running gate_store.py for THIS stage.

    Both stages are the same script with the same subcommand, so matching on
    those alone would have shown the gate's twelve-hour run as the leash
    model's -- and offered a Stop button that killed it. The stage is read off
    the argv the process was actually started with; an absent --stage is the
    gate, which is the default the flag carries.
    """
    out = []
    for pid in _script_pids('gate_store.py', 'run'):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = [a for a in
                        f.read().decode('utf-8', 'replace').split('\0') if a]
        except OSError:
            continue
        got = 'gate'
        for i, a in enumerate(argv):
            if a == '--stage' and i + 1 < len(argv):
                got = argv[i + 1]
            elif a.startswith('--stage='):
                got = a.split('=', 1)[1]
        # and the ROOT: a pass over a side store is the same script, stage
        # and subcommand, and counting it here showed it as the live gate --
        # with a Stop button that would have killed it
        want = os.path.realpath(root or os.path.join(REPO, 'data'))
        if got == stage and _pid_gate_root(pid) == want:
            out.append(pid)
    return out


def _gate_plan(stage, sp):
    """Spawn the planner for a stage that has none, and say so."""
    script = os.path.join(REPO, 'tools', 'detect', 'gate_store.py')
    if _script_pids('gate_store.py', 'plan'):
        return {'ok': True, 'running': False,
                'msg': f'planning the {sp["title"]} — a few minutes over the '
                       f'whole store; the Run button appears when it lands'}
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return {'ok': False, 'running': False,
                'msg': f'no plan yet, and this interpreter has no duckdb to '
                       f'build one — run `gate_store.py plan --stage {stage}`'}
    # the store's own generation, never the planner's default of 1: against
    # the gen-2 store that default planned 0 boxes and "finished" at once
    try:
        gen = _store_gen()
    except Exception as e:
        return {'ok': False, 'running': False, 'msg': str(e)}
    if gen is None:
        return {'ok': False, 'running': False,
                'msg': 'the live store names no generation (no gen in its '
                       'status.json, no worklist/gen=*) — nothing to plan'}
    try:
        log = open(os.path.join(REPO, 'data', f'{sp["dir"]}_run.log'), 'a')
        env = dict(os.environ)
        env['TRAINING_ROOT'] = training_root()
        proc = subprocess.Popen(
            [sys.executable, script, 'plan', '--stage', stage,
             '--gen', str(gen)],
            cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
            start_new_session=True, env=env)
        _SPAWNED.append(proc)
    except Exception as e:
        return {'ok': False, 'running': False, 'msg': str(e)}
    try:
        # the planner refuses an unfinished upstream, and it does so instantly
        code = proc.wait(timeout=2.5)
        if proc in _SPAWNED:
            _SPAWNED.remove(proc)
        tail = ''
        try:
            with open(os.path.join(REPO, 'data', f'{sp["dir"]}_run.log')) as fh:
                lines = [x.strip() for x in fh if x.strip()]
            tail = lines[-1] if lines else ''
        except OSError:
            pass
        # An exit inside the window is not a failure -- it is a planner that
        # finished. The leash plan is a 1-second query over the gate's own
        # shards, so it is USUALLY done before this wait is, and reporting a
        # clean exit as "planning failed (code 0)" told the reader the
        # opposite of what had just happened.
        if code == 0:
            return {'ok': True, 'running': False,
                    'msg': f'{sp["title"]} planned. ' + tail[:200]}
        return {'ok': False, 'running': False,
                'msg': f'planning failed (code {code}). ' + tail[:200]}
    except subprocess.TimeoutExpired:
        pass
    return {'ok': True, 'running': False,
            'msg': f'planning the {sp["title"]} — a few minutes over the '
                   f'whole store; the Run button appears when it lands'}


_AUDIT = {'mod': None, 'tried': False}


def _audit():
    """The audit module, imported once and only when asked for.

    It pulls in duckdb and the pool, neither of which a dashboard that nobody
    has opened /audit on should pay for -- and a missing pool is a state the
    page reports rather than an import error at boot.
    """
    if not _AUDIT['tried']:
        _AUDIT['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import audit as _a
            _AUDIT['mod'] = _a
        except Exception:
            _AUDIT['mod'] = None
    # Readiness is per stage and belongs to the caller. Answering None unless
    # the GATE pool existed made data/fn_audit/pool.parquet a hard dependency
    # of the leash routes too: with only the leash pool built, /audit/leash
    # fell through to the static handler as a 404 and its endpoints reported
    # judged:0 rather than naming the pool that was actually missing.
    return _AUDIT['mod']


_DATASETS = {'mod': None, 'tried': False}


def _datasets():
    """The datasets module, imported once and only when asked for.

    It reaches back into this one -- what turns a directory into a dataset is
    the run list, and that is training_runs() -- so an import at module scope
    here is a cycle that breaks the dashboard at boot. On the first request
    this module is already built and the cycle closes harmlessly. Missing, it
    is a page naming the two files rather than a 500.
    """
    if not _DATASETS['tried']:
        _DATASETS['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import datasets as _d
            _DATASETS['mod'] = _d
        except Exception:
            _DATASETS['mod'] = None
    return _DATASETS['mod']


_LLM = {'mod': None, 'tried': False}


def _llm():
    """The experimental LLM annotator page, imported once and only when asked.

    It pulls in tools/detect/llm_annotate.py at its own module scope, and that
    module owns a store nothing else in this dashboard reads or should read.
    Lazy for the same reason the two above are: a checkout missing either file
    is a page naming both rather than a dashboard that will not boot, and
    nobody who never opens /llm pays for the import.
    """
    if not _LLM['tried']:
        _LLM['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import llm_page as _l
            _LLM['mod'] = _l
        except Exception:
            _LLM['mod'] = None
    return _LLM['mod']


_AUTH = {'mod': None, 'tried': False, 'why': ''}


def _auth():
    """The login gate, imported once and held. None when it will not load.

    Lazy like the three above -- it pulls in accounts.py and through it
    sqlite3 and scrypt -- but the resemblance stops at the import. A missing
    audit module is a page saying so; a missing GATE is the whole dashboard
    with no lock on it, so every caller of this treats None as "serve
    nothing", never as "carry on". _gate() is the only caller for that
    reason, and it fails closed on the spot.

    The reason it fails is kept, because "the gate would not load" with no
    second half is a message that sends whoever reads it to the wrong file.
    """
    if not _AUTH['tried']:
        _AUTH['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import auth as _g
            _AUTH['mod'] = _g
        except Exception as e:
            _AUTH['mod'] = None
            _AUTH['why'] = f'{type(e).__name__}: {e}'
    return _AUTH['mod']


def gate_planning():
    """True while a planner is building a work list."""
    return bool(_script_pids('gate_store.py', 'plan'))


def gate_control(action, stage='gate'):
    """stop = SIGTERM (the shard in flight is lost, the written ones are not);
    start = relaunch detached, which resumes at the first unwritten shard;
    rerun = set the stage's verdicts aside, then start it over with the model
    promoted now."""
    if stage not in GATE_STAGES:
        return {'ok': False, 'msg': f'unknown stage {stage}'}
    sp = GATE_STAGES[stage]
    with _SPAWN_LOCK:
        _reap()
        if action == 'rerun':
            moved = _gate_set_aside(stage, sp)
            if not moved.get('ok'):
                return moved
            out = _gate_act('start', stage, sp, gate_pids(stage))
            out['archived'] = moved.get('archived')
            out['msg'] = moved['msg'] + ' ' + (out.get('msg') or '')
            return out
        return _gate_act(action, stage, sp, gate_pids(stage))


def _stage_best_entry(stage):
    proj = (best_models().get('projects') or {}).get(
        GATE_STAGES[stage]['project']) or {}
    return proj.get('best') or {}


def stage_best_vit(stage):
    """The directory of the ViT leash model promoted for this stage -- the
    optional "vit_model" of its project's best entry in data/best_models.json,
    absolute or relative to training_root() -- or None when the promoted model
    is a YOLO run. Only the leash stage has one: gate_store refuses
    --vit-model anywhere else."""
    if stage != 'leash':
        return None
    rel = str(_stage_best_entry(stage).get('vit_model') or '')
    if not rel:
        return None
    if os.path.isabs(rel):
        return os.path.normpath(rel)
    root = training_root()
    # unresolvable without a root: left relative, and the launch refuses it
    return os.path.normpath(os.path.join(root, rel)) if root else rel


def stage_best(stage):
    """The run promoted for a stage's project in data/best_models.json, or
    None. The runner loads exactly this (gate_store.gate_weights, or the
    promoted "vit_model" directory, whose name is the run), so it is the
    model a re-run will judge with."""
    vit = stage_best_vit(stage)
    if vit:
        return os.path.basename(os.path.normpath(vit))
    best = _stage_best_entry(stage)
    return best.get('run') if best.get('weights') else None


# leash_vit.KIND, repeated: the panel reads the pin, it never imports torch
VIT_KIND = 'dinov3-leash'


def stage_vit(stage, root=None):
    """The ViT model a stage's record is pinned to, or None.

    A `gate_store.py run --vit-model DIR` pins protocol.json as
    {kind: dinov3-leash, model, model_dir, ...}; such a stage can only be
    resumed with that model (gate_store refuses a YOLO run on it). Returns
    {'model', 'model_dir', 'error'}: `error` says why it cannot be resumed
    (the directory is gone) -- still a ViT stage, never None for that.
    """
    try:
        with open(os.path.join(gate_dir(stage, root), 'protocol.json')) as fh:
            pin = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(pin, dict) or pin.get('kind') != VIT_KIND:
        return None
    d = str(pin.get('model_dir') or '')
    name = str(pin.get('model') or os.path.basename(os.path.normpath(d))
               or 'unknown')
    title = GATE_STAGES[stage]['title']
    err = None
    if not d:
        err = (f'the {title} is pinned to the ViT model {name}, but its '
               f'protocol.json names no model_dir')
    elif not os.path.isdir(d):
        err = (f'the {title} is pinned to the ViT model {name}, and its '
               f'directory is not on disk: {d}')
    return {'model': name, 'model_dir': d, 'error': err}


def _gate_has_verdicts(stage, root=None):
    """Any verdict shard on disk -- gate_store.done_shards' test."""
    pre = GATE_STAGES[stage]['dir'] + '-'
    try:
        return any(f.startswith(pre) and f.endswith('.parquet')
                   for f in os.listdir(gate_dir(stage, root)))
    except OSError:
        return False


def _gate_launch(stage, fresh=False):
    """How a start of this stage runs: {'py', 'vit_dir', 'model', 'key',
    'error'}.

    A stage pinned to a ViT model resumes with exactly that model; a stage
    with no verdicts yet starts with the promoted ViT model when there is
    one; everything else is today's YOLO run (the promoted weights, under
    dogbin_python). `fresh` is the state a re-run leaves -- the record set
    aside -- so only the promoted model counts.
    """
    sp = GATE_STAGES[stage]
    pin = None if fresh else stage_vit(stage)
    vit = model = None
    if pin:
        if pin['error']:
            return {'error': pin['error'], 'vit_dir': pin['model_dir'],
                    'model': pin['model'], 'key': 'vit_python', 'py': None}
        vit, model = pin['model_dir'], pin['model']
    else:
        best_vit = stage_best_vit(stage)
        if best_vit and (fresh or not _gate_has_verdicts(stage)):
            vit = best_vit
            model = os.path.basename(os.path.normpath(vit))
            if not (os.path.isabs(vit) and os.path.isdir(vit)):
                return {'error': (f'the promoted {sp["project"]} ViT model '
                                  f'is not on disk: {vit} (a relative '
                                  f'"vit_model" resolves against '
                                  f'training_root)'),
                        'vit_dir': vit, 'model': model, 'key': 'vit_python',
                        'py': None}
    if vit:
        if not VIT_PYTHON:
            return {'error': (f'no interpreter for the ViT {sp["title"]} '
                              f'{model} (set vit_python in the dashboard '
                              f'config: torch + transformers + pyarrow)'),
                    'vit_dir': vit, 'model': model, 'key': 'vit_python',
                    'py': None}
        return {'error': None, 'vit_dir': vit, 'model': model,
                'key': 'vit_python', 'py': VIT_PYTHON}
    if not DOGBIN_PYTHON:
        return {'error': (f'no interpreter for the {sp["title"]} (set '
                          f'dogbin_python in the dashboard config)'),
                'vit_dir': None, 'model': None, 'key': 'dogbin_python',
                'py': None}
    return {'error': None, 'vit_dir': None, 'model': None,
            'key': 'dogbin_python', 'py': DOGBIN_PYTHON}


def gate_rerun_blocked(stage, root=None):
    """Why a re-run must not replace this stage's record, or None.

    A re-run judges with the promoted model. A record by the ViT leash model
    while the promoted model is the YOLO run would be archived and judged
    again by the weaker model -- refused until the ViT one is promoted."""
    pin = stage_vit(stage, root)
    if not pin or stage_best_vit(stage):
        return None
    best = stage_best(stage)
    return (f'this stage holds verdicts by the ViT model {pin["model"]}, '
            f'while the promoted {GATE_STAGES[stage]["title"]} is the YOLO '
            f'run {best or "(none promoted)"}: re-running would replace '
            f'better verdicts with worse ones. To re-run with the ViT model, '
            f'promote it ("vit_model" in data/best_models.json).')


def _gate_stale_plan(stage):
    """Is this stage's work list older than the upstream verdicts it was
    built from? The leash list is the gate's dogs: re-run the gate and the
    list names last model's dogs, so it has to be built again."""
    up = GATE_STAGES[stage]['feeds_on']
    try:
        made = os.path.getmtime(os.path.join(gate_dir(stage), 'work.parquet'))
    except OSError:
        return False
    if not up:
        # the gate's list is the detector's boxes: a sweep run since (a
        # re-run with a promoted detector writes its manifest first) makes it
        # a list of boxes that may no longer exist
        try:
            import glob
            runs = glob.glob(os.path.join(_detect_root(), 'runs', 'gen=*',
                                          'run_*.json'))
            return bool(runs) and max(map(os.path.getmtime, runs)) > made
        except Exception:
            return False
    s = _gate_shards(up)
    return bool(s and s.get('last')) and s['last'] > made


def gate_last_archive(stage):
    """The newest record a re-run set aside for this stage, or None: what
    wrote it, what replaced it, and the command that puts it back."""
    base = os.path.join(gate_dir(stage), 'archive')
    try:
        names = sorted(os.listdir(base), reverse=True)
    except OSError:
        return None
    for n in names:
        try:
            with open(os.path.join(base, n, 'ARCHIVED.json')) as fh:
                note = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(note, dict):
            continue
        return {'name': n, 'models': note.get('models') or {},
                'replaced_by': note.get('replaced_by'),
                'archived_at': note.get('archived_at'),
                'restored': bool(note.get('restored_at')),
                'restore': note.get('restore')}
    return None


def _gate_set_aside(stage, sp):
    """Move a stage's verdicts out of the runner's way, or say why not."""
    if gate_pids(stage):
        return {'ok': False, 'running': True,
                'msg': f'the {sp["title"]} is running \u2014 stop it before '
                       f're-running it'}
    if gate_planning():
        return {'ok': False, 'running': False,
                'msg': 'a work list is being built \u2014 wait for it'}
    if sweep_pids():
        return {'ok': False, 'running': False,
                'msg': 'the detector sweep is running \u2014 the '
                       f'{sp["title"]} judges its boxes, so wait for it'}
    up = gate_upstream(stage)
    if up and not up['ready']:
        return {'ok': False, 'running': False,
                'msg': f'the {up["title"]} has not finished \u2014 the '
                       f'{sp["title"]} judges its verdicts'}
    # ViT verdicts while the promoted model is YOLO: a re-run would archive
    # the better record and judge everything again with the worse model
    blocked = gate_rerun_blocked(stage)
    if blocked:
        return {'ok': False, 'running': False, 'msg': blocked}
    best = stage_best(stage)
    if not best:
        return {'ok': False, 'running': False,
                'msg': f'no {sp["project"]} model is promoted in '
                       f'data/best_models.json'}
    # A re-run with the promoted ViT model needs its interpreter and its
    # directory: say so BEFORE the record moves, not after, when nothing
    # would be running and the verdicts would sit in an archive.
    launch = _gate_launch(stage, fresh=True)
    if launch['vit_dir'] and launch['error']:
        return {'ok': False, 'running': False, 'msg': launch['error']}
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    import gate_store
    shards = _gate_shards(stage) or {}
    try:
        note = gate_store.archive_run(
            stage, shards.get('models') or {}, best,
            replan=_gate_stale_plan(stage),
            reason='re-run from the dashboard with the promoted model',
            repo=REPO)
    except Exception as e:
        return {'ok': False, 'running': False,
                'msg': f'could not set the old verdicts aside: {e}'}
    _GATE.pop(stage, None)          # the panel re-reads what is left
    if not note:
        return {'ok': True, 'archived': None,
                'msg': f'nothing to set aside; judging with {best}.'}
    return {'ok': True, 'archived': note['name'],
            'msg': (f'{len(note["files"])} files set aside in data/'
                    f'{sp["dir"]}/archive/{note["name"]} (undo: '
                    f'gate_store.py restore --stage {stage} --archive '
                    f'{note["name"]}); judging with {best}.')}


def _gate_act(action, stage, sp, pids):
    """Stop or start one stage; the caller holds _SPAWN_LOCK."""
    if action == 'stop':
        if not pids:
            return {'ok': True, 'running': False, 'msg': 'already stopped'}
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        return {'ok': True, 'running': False,
                'msg': 'stopping — finished shards are kept'}
    if action != 'start':
        return {'ok': False, 'msg': 'unknown action'}
    if pids:
        return {'ok': True, 'running': True, 'msg': 'already running'}
    # which model and interpreter: a stage pinned to the ViT leash model
    # resumes with it, a fresh one starts with a promoted ViT model, and
    # anything else is the promoted YOLO run under dogbin_python
    launch = _gate_launch(stage)
    py = launch['py']
    script = os.path.join(REPO, 'tools', 'detect', 'gate_store.py')
    if not py:
        return {'ok': False, 'running': False, 'msg': launch['error']}
    if not os.path.exists(script):
        return {'ok': False, 'running': False,
                'msg': 'tools/detect/gate_store.py is missing'}
    # A stage that reads another's output cannot start before that one is
    # done, and saying so beats a button that fails.
    up = gate_upstream(stage)
    if up and not up['ready']:
        return {'ok': False, 'running': False,
                'msg': f'the {up["title"]} has judged '
                       f'{up["rows"]:,} of {up["total"]:,} boxes — the '
                       f'{sp["title"]} reads its verdicts and cannot be '
                       f'planned until it finishes'}
    if not os.path.exists(os.path.join(gate_dir(stage), 'work.parquet')):
        # Plan it here rather than sending someone to a terminal. The
        # planner needs duckdb, and THIS interpreter has it -- it is the
        # only one that can both parse this file and open the catalog, so
        # the "run it where duckdb lives" instruction was pointing at the
        # process reading it. Detached, because a 4.8M-row join is minutes
        # and a request handler is not the place to spend them.
        return _gate_plan(stage, sp)
    try:
        log = open(os.path.join(REPO, 'data',
                                f'{sp["dir"]}_run.log'), 'a')
        env = dict(os.environ)
        # the runner resolves the promoted weights against this
        env['TRAINING_ROOT'] = training_root()
        argv = [py, script, 'run', '--stage', stage]
        if launch['vit_dir']:
            argv += ['--vit-model', launch['vit_dir']]
            # The shell this server was started from may export an
            # LD_LIBRARY_PATH into another environment's cuDNN; torch in the
            # ViT environment then loads that cuDNN against its own and dies
            # with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. Its own wheels
            # find their libraries without it.
            env.pop('LD_LIBRARY_PATH', None)
        proc = subprocess.Popen(
            argv,
            cwd=REPO, stdout=log, stderr=log,
            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        _SPAWNED.append(proc)
    except Exception as e:
        return {'ok': False, 'running': False, 'msg': str(e)}
    # the usual failure is an interpreter without ultralytics, which dies
    # on the import in under a second and after this call has returned
    try:
        code = proc.wait(timeout=2.5)
        if proc in _SPAWNED:
            _SPAWNED.remove(proc)
        tail = ''
        try:
            with open(os.path.join(REPO, 'data',
                                   f'{sp["dir"]}_run.log')) as fh:
                lines = [x.strip() for x in fh if x.strip()]
            tail = lines[-1] if lines else ''
        except OSError:
            pass
        # A run that ends this fast has done nothing -- but say WHICH
        # kind of nothing: a clean exit means there was no work left,
        # not that it fell over.
        if code == 0:
            return {'ok': True, 'running': False,
                    'msg': f'the {sp["title"]} finished immediately — '
                           f'nothing left to judge. ' + tail[:160]}
        return {'ok': False, 'running': False,
                'msg': f'the {sp["title"]} exited immediately '
                       f'(code {code}). ' + tail[:160]}
    except subprocess.TimeoutExpired:
        pass
    return {'ok': True, 'running': True,
            'msg': f'{sp["title"]} started' + (
                f' with the ViT model {launch["model"]}'
                if launch['vit_dir'] else '')}


def _sweep_archive():
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    import sweep_archive
    return sweep_archive


def _detect_root():
    sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
    import store
    return store.get_detect_root(REPO)


def _store_gen(root=None):
    """The generation the live store (or `root`) holds, as an int, or None.

    Never a constant: the gen-1 and gen-2 stores share one layout, and a
    planner or sweep told `1` against the gen-2 store plans 0 boxes or goes
    looking for a worklist that is not there. status.store_gen when the
    detect tooling has it, else the same reading here: the store's
    status.json, else its newest worklist/gen=* -- which a re-run's
    archive_store keeps when it moves status.json aside."""
    root = root or _detect_root()
    try:
        sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
        from status import store_gen
    except ImportError:
        store_gen = None
    if store_gen is not None:
        return store_gen(root)
    try:
        with open(os.path.join(root, 'status.json')) as fh:
            g = json.load(fh).get('gen')
        if isinstance(g, int) and not isinstance(g, bool) and g >= 0:
            return g
    except (OSError, ValueError, AttributeError):
        pass
    try:
        names = os.listdir(os.path.join(root, 'worklist'))
    except OSError:
        names = []
    gens = [int(n[4:]) for n in names
            if n.startswith('gen=') and n[4:].isascii() and n[4:].isdigit()]
    return max(gens) if gens else None


def detector_best():
    """The detector promoted in data/best_models.json: its run name, its
    TensorRT engine (absolute) and the engine's digest, or None."""
    best = ((best_models().get('projects') or {}).get('dogdetection')
            or {}).get('best') or {}
    if not best.get('run'):
        return None
    eng = str(best.get('engine') or '')
    if eng and not os.path.isabs(eng):
        eng = os.path.join(REPO, eng)
    return {'run': best['run'], 'engine': eng or None,
            'engine_ok': bool(eng) and os.path.exists(eng),
            'sha256': best.get('sha256_engine')}


def sweep_model_state():
    """What wrote the store, what is promoted, and whether they are one."""
    try:
        cur = _sweep_archive().current_model(_detect_root()) or {}
    except Exception:
        cur = {}
    best = detector_best()
    same = _same_detector(best, cur)
    return {'store_model': (cur.get('comet_run') or cur.get('sha8')
                            or (os.path.basename(cur['engine'])
                                if cur.get('engine') else None)),
            'store_engine': cur.get('engine'),
            'store_started': cur.get('run_started'),
            'best_model': best and best['run'],
            'best_engine_ok': bool(best and best['engine_ok']),
            'same': same,
            'best_side_store': None if same else promoted_side_store(best)}


def _same_detector(best, cur):
    """True when the store record `cur` was written by the promoted `best`:
    same engine digest, or the same engine file."""
    return bool(best) and bool(cur) and bool(
        (best['sha256'] and best['sha256'] == cur.get('sha256'))
        or (bool(best['engine']) and bool(cur.get('engine'))
            and os.path.realpath(best['engine']) == os.path.realpath(
                os.path.join(REPO, cur['engine']))))


def promoted_side_store(best=None):
    """The side store (a sibling detect_* directory) the promoted detector
    has already swept into, or None.

    A detector is promoted BEFORE it goes live: dogdet_20261104 swept all
    32.5M images into data/detect_dogdet20261104 while the live store stayed
    train-30's, and it goes live at switch-over (detect_root.txt repointed),
    after the gate and leash have judged that store. In that window the
    live store and the promoted model differ, and 'Re-run with <promoted>'
    would set the live store aside and spend ~4 days of GPU sweeping again
    what the side store already holds. Never raises."""
    best = best if best is not None else detector_best()
    if not best or _side_status_paths is None:
        return None
    try:
        live = os.path.realpath(_detect_root())
        for p in _side_status_paths():
            root = os.path.dirname(p)
            if os.path.realpath(root) == live:
                continue
            cur = _sweep_archive().current_model(root) or {}
            if _same_detector(best, cur):
                return os.path.basename(root)
    except Exception:
        return None
    return None


def _sweep_spawn(engine=None, gen=None):
    # the store's own generation: a hardcoded '1' against the gen-2 store
    # opened runs/gen=0001 in it and then died on a worklist it does not have.
    # A re-run passes the gen it checked BEFORE archive_store moved
    # status.json aside; re-reading it here would fall back to the newest
    # worklist/gen=*, which need not be the gen whose _dirs.json was checked
    gen = gen if gen is not None else _store_gen()
    if gen is None:
        raise RuntimeError('the live store names no generation (no gen in '
                           'its status.json, no worklist/gen=*)')
    py = os.environ.get('SWEEP_PYTHON', SWEEP_PYTHON)
    log = open(os.path.join(REPO, 'data', 'sweep_resume.log'), 'a')
    argv = [py, os.path.join(REPO, 'tools', 'detect', 'sweep.py'),
            'run', '--gen', str(gen)]
    if engine:
        argv += ['--engine', engine]
    _SPAWNED.append(subprocess.Popen(
        argv, cwd=REPO, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        start_new_session=True))


def sweep_control(action):
    """stop = SIGTERM (graceful: commits its contiguous prefix, loses nothing);
    resume = relaunch detached. Resume is safe because the store's tiling
    resume replays only uncommitted ranges -- and it loads the engine the
    store's newest run loaded, so a re-run with a promoted detector is not
    finished by the config default. rerun = set the whole sweep aside and
    start it over with the promoted detector."""
    pids = sweep_pids()
    if action == 'stop':
        if not pids:
            return {'ok': True, 'running': False, 'msg': 'already stopped'}
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        return {'ok': True, 'running': False,
                'msg': 'stopping \u2014 the sweep commits what it has, then exits'}
    if action == 'resume':
        if pids:
            return {'ok': True, 'running': True, 'msg': 'already running'}
        st = sweep_model_state()
        eng = st['store_engine']
        if eng and not os.path.exists(eng if os.path.isabs(eng)
                                      else os.path.join(REPO, eng)):
            return {'ok': False, 'running': False,
                    'msg': f'the store was written by {eng}, which is no '
                           f'longer on disk \u2014 resuming with another '
                           f'engine would mix two models in one store'}
        try:
            _sweep_spawn(eng)
        except Exception as e:
            return {'ok': False, 'running': False, 'msg': str(e)}
        return {'ok': True, 'running': True, 'msg': 'resuming'}
    if action == 'rerun':
        if pids:
            return {'ok': False, 'running': True,
                    'msg': 'the sweep is running \u2014 stop it before '
                           're-running it'}
        if any(gate_pids(s) for s in GATE_STAGES) or gate_planning():
            return {'ok': False, 'running': False,
                    'msg': 'a classifier stage is reading the store \u2014 '
                           'stop it first'}
        best = detector_best()
        if not best:
            return {'ok': False, 'running': False,
                    'msg': 'no detector is promoted in data/best_models.json'}
        if not best['engine_ok']:
            return {'ok': False, 'running': False,
                    'msg': f'{best["run"]} has no TensorRT engine on disk '
                           f'(the "engine" of its entry in data/best_models.'
                           f'json) \u2014 the sweep loads only an engine'}
        # the same model again is allowed: the page says so before the
        # click is confirmed, and it is the operator's GPU to spend
        st = sweep_model_state()
        if st.get('best_side_store'):
            return {'ok': False, 'running': False,
                    'msg': f'{best["run"]} has already swept into '
                           f'data/{st["best_side_store"]} -- sweeping the '
                           f'live store again would repeat days of work. '
                           f'Switch over instead: run the gate and leash on '
                           f'that store, then point data/detect_root.txt '
                           f'at it.'}
        # the sweep that follows needs the store's worklist for its
        # generation; without it the store would be set aside and the sweep
        # would die on a missing _dirs.json, leaving no live shards at all
        try:
            root = _detect_root()
            gen = _store_gen(root)
        except Exception as e:
            return {'ok': False, 'running': False,
                    'msg': f'could not read the live store: {e}'}
        dirs = (os.path.join(root, 'worklist', 'gen=%04d' % gen, '_dirs.json')
                if gen is not None else None)
        if not dirs or not os.path.exists(dirs):
            return {'ok': False, 'running': False,
                    'msg': f'the live store has no work list for its '
                           f'generation ({dirs or "no gen in its status"}) '
                           f'\u2014 nothing set aside, the sweep would have '
                           f'nothing to run'}
        try:
            note = _sweep_archive().archive_store(
                root, {st['store_model'] or 'unknown': 'all'}, best['run'],
                reason='re-run from the dashboard with the promoted detector')
        except Exception as e:
            return {'ok': False, 'running': False,
                    'msg': f'could not set the sweep aside: {e}'}
        try:
            _sweep_spawn(best['engine'], gen)
        except Exception as e:
            return {'ok': False, 'running': False,
                    'msg': f'set aside, but the sweep did not start: {e}'}
        where = (f'set aside in archive/{note["name"]} (undo: sweep_archive.py '
                 f'restore --archive {note["name"]}); ' if note else '')
        return {'ok': True, 'running': True, 'archived': note and note['name'],
                'msg': where + f'sweeping again with {best["run"]}'
                       + (' (the model that wrote it)' if st['same'] else '')
                       + '. The gate '
                       f'and leash stages read these boxes: re-run them '
                       f'when it finishes.'}
    return {'ok': False, 'msg': 'unknown action'}


# The tab icon, served from memory at /favicon.ico. One dog, drawn by the
# system's emoji font.
FAVICON_SVG = (b"<svg xmlns='http://www.w3.org/2000/svg' "
               b"viewBox='0 0 100 100'>"
               b"<text y='0.9em' font-size='90'>\xf0\x9f\x90\x95</text></svg>")

# What the static fallback may serve out of OUT, which doubles as the server's
# working directory. Everything the five pages actually fetch by a bare path
# is named here; serve.log, history.duckdb, triage.jsonl and the rest of the
# working files are the server's own and stay unreachable.
STATIC_FILES = frozenset({'/', '/index.html', '/echarts.min.js',
                          '/world.json', '/map_points.json',
                          '/map_points_fine.json', '/map_layer_dogs.json',
                          '/map_layer_leash.json'})
STATIC_DIRS = ('/recent_crops/', '/review_set/')


def _static_name(path):
    """The name the static fallback will actually OPEN, for a request path.

    SimpleHTTPRequestHandler.translate_path cuts the query off, cuts the
    fragment off, unquotes what is left and runs posixpath.normpath over that
    before opening anything -- so the string a client typed and the file it
    lands on are two different strings. This is those four steps in that
    order, and nothing else, so the allow-list below can be applied to the
    name rather than to the request.

    THE ORDER IS THE WHOLE POINT, and the fragment is the step that is easy
    to leave out. Drop it and /recent_crops/../accounts.db#/x/../../
    recent_crops/y normalises, in full, to a path under an allow-listed
    directory -- while the server, having cut at the '#' first, opens
    OUT/accounts.db. Any step this does not copy is a pair of strings that
    disagree, and every such pair is the same hole again.
    """
    path = path.split('?', 1)[0].split('#', 1)[0]
    try:
        # errors='surrogatepass' is translate_path's own spelling. A path
        # this cannot decode is a path we must not guess at, so the second
        # form matches its fallback rather than inventing a third answer.
        path = unquote(path, errors='surrogatepass')
    except UnicodeDecodeError:
        path = unquote(path)
    return posixpath.normpath(path)


def _static_allowed(path):
    """May the static fallback serve this request path out of OUT?

    THE ALLOW-LIST IS APPLIED TO THE RESOLVED NAME, NOT THE TYPED ONE, and
    that is the whole point of this function. Matching the raw path is how
    /recent_crops/../accounts.db gets served: it starts with an allow-listed
    prefix, so a startswith() says yes, and then translate_path collapses the
    .. and hands back OUT/accounts.db. Every file in OUT is a sibling of the
    page -- the accounts database with every scrypt hash in it, session.key,
    the -wal carrying recent rows in the clear, serve.log with client
    addresses -- and a signed-in MEMBER, the lowest-trust account this server
    issues, could read all of them by asking for a name the allow-list exists
    to keep unreachable. With session.key in hand a member mints a cookie for
    the admin row and the invite page opens. %2e%2e worked too, because the
    unquote runs before the normpath.

    Normalising HERE rather than at the two call sites is deliberate: a check
    that only holds when the caller remembers to clean the path first is a
    check that fails the day a third call site is written.
    """
    p = _static_name(path)
    if '..' in p.split('/'):
        # normpath cannot leave a .. in an absolute path, so this is a path
        # that did not start at the root. Nothing legitimate asks that way.
        return False
    return p in STATIC_FILES or any(p.startswith(d) for d in STATIC_DIRS)


class BoardHandler(SimpleHTTPRequestHandler):
    """Serve the static dashboard plus a tiny JSON board API."""

    db = 'data/catalog.duckdb'
    # Documents whose markup changes whenever this file does. Served with
    # only a Last-Modified, a browser is free to reuse them without asking
    # -- HTTP lets it guess a lifetime from the age of the file -- so a
    # rebuilt page kept showing the previous build until a hard reload.
    # Every visible change here landed on disk and stayed invisible.
    # no-cache is not no-store: the copy is kept, it just has to be
    # revalidated, so an unchanged page still answers 304.
    _NO_CACHE_PATHS = ('/', '/index.html', '/review', '/audit/review')
    # The built page carries the training section between these, so the server
    # can swap in a fresh render without parsing HTML -- the section nests
    # divs, so "up to the next </div>" would cut it in the wrong place.
    _TRK_OPEN = b'<!--TRK-->'
    _TRK_CLOSE = b'<!--/TRK-->'
    # The header's account strip, spliced the same way and for a related
    # reason: one built page is read by several people and it has to say
    # which of them this is.
    _NAV_OPEN = b'<!--NAV-->'
    _NAV_CLOSE = b'<!--/NAV-->'
    _ACCT_OPEN = b'<!--ACCT-->'
    _ACCT_CLOSE = b'<!--/ACCT-->'

    # The ONLY address an unauthenticated caller may reach that auth.py does
    # not own itself (it owns /login, /logout and /signup). A browser asks
    # for /favicon.ico before anybody has typed a password -- it is the tab
    # icon of the login page -- and bouncing that to /login answers an image
    # request with an HTML document on every visit. What it serves is a
    # constant in this file: an exact path, GET and HEAD only, no query, no
    # argument, nothing read from the data. Everything else is denied by
    # default, including every route added after this line was written.
    AUTH_FREE = frozenset({'/favicon.ico'})

    # Routes whose answer is a picture. A signed-out one is told so with a
    # 401 rather than the redirect a document gets: an <img> does not follow
    # a redirect into a login form in any useful way -- it renders the HTML
    # as a broken image and the reader is left wondering which crop is
    # missing. Every one of them answers with the same short JSON, so a crop
    # that exists and a name somebody invented are byte for byte the same
    # reply. Two collections because two shapes: /hq?name=... is a path with
    # a query, /audit/crop/<key>.jpg is a path with the key IN it.
    AUTH_IMAGE_PATHS = frozenset({'/hq', '/orig', '/flagged',
                                  '/datasets/thumb', '/datasets/image',
                                  '/annotate/frame.jpg', '/duel/img'})
    AUTH_IMAGE_DIRS = ('/audit/crop/', '/audit/frame/') + STATIC_DIRS

    def end_headers(self):
        try:
            if self.path.split('?', 1)[0] in self._NO_CACHE_PATHS:
                self.send_header('Cache-Control', 'no-cache, must-revalidate')
        except Exception:
            pass          # a header is never worth failing a response over
        SimpleHTTPRequestHandler.end_headers(self)

    def _train_admin(self):
        """True when this request may start work. Answers the 404 itself."""
        if not self.session or not self._is_admin(self.session):
            self.send_error(404)
            return False
        return True

    def _train_get(self, path):
        """The training page's read-only API. True when it answered."""
        if not self._train_admin():
            return True
        t, j = _train_page(), _jobs()
        if t is None or j is None:
            self._json({'error': 'the training tools would not load'})
            return True
        q = parse_qs(urlparse(self.path).query)
        try:
            if path == '/api/train/overview':
                self._json(t.overview(q.get('family', [None])[0]))
                return True
            if path == '/api/train/params':
                self._json(_train_params(q.get('family', [''])[0]))
                return True
            if path == '/api/train/log':
                job_id = q.get('job', [''])[0]
                job = j.read(job_id)
                if job is None:
                    self._json({'error': 'no such job'})
                    return True
                self._json({'id': job_id, 'state': job.get('state'),
                            'exit_code': job.get('exit_code'),
                            'tail': j.tail(job_id, 24000)})
                return True
        except Exception as e:            # noqa: BLE001 - a page, not a 500
            self._json({'error': '%s: %s' % (type(e).__name__, e)})
            return True
        return False

    def _explore_get(self, path):
        """The Explore page's read-only API. True when it answered.

        Three routes: the built index, a live sample out of the parquets, and
        one frame as a picture. Nothing here writes, and nothing takes a
        parameter that is not checked in explore_page.py before it reaches a
        filesystem path.
        """
        e = _explore_page()
        if e is None:
            self._json({'error': 'the explore page would not load'})
            return True
        q = parse_qs(urlparse(self.path).query)
        try:
            if path == '/api/explore/index':
                self._json(e.overview())
                return True
            if path == '/api/explore/sample':
                self._json(e.sample(q.get('cc', [''])[0],
                                    q.get('src', ['ground_animals'])[0],
                                    q.get('n', ['12'])[0]))
                return True
            if path == '/explore/frame':
                # The thumbnail is cut once and cached, so the browser may
                # keep it: the frame behind it is a file that never changes.
                got = e.thumb(q.get('cell', [''])[0], q.get('id', [''])[0])
                if not got:
                    self.send_error(404)
                    return True
                with open(got, 'rb') as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'public, max-age=86400')
                self.end_headers()
                self.wfile.write(body)
                return True
        except Exception as ex:           # noqa: BLE001 - a page, not a 500
            self._json({'error': '%s: %s' % (type(ex).__name__, ex)})
            return True
        return False

    def _annotate_get(self, path):
        """The Annotate page's reads. True when it answered.

        Every frame is named by its batch and its index in that batch's
        manifest -- annotate_page.py resolves both, and nothing the client
        sends is joined onto a path.
        """
        a = _annotate_page()
        if a is None:
            self._json({'error': 'the annotate page would not load'})
            return True
        q = parse_qs(urlparse(self.path).query)
        batch = q.get('batch', [''])[0]
        try:
            if path == '/api/annotate/batches':
                self._json({'batches': a.batches()})
                return True
            if path == '/api/annotate/next':
                got = a.next_frame(batch, self._annotator(),
                                   q.get('after', [None])[0])
                self._json(got if got is not None
                           else {'error': 'no such batch, or its frames '
                                          'could not be read'})
                return True
            if path == '/api/annotate/frame':
                got = a.frame(batch, q.get('i', [''])[0], self._annotator())
                self._json(got if got is not None
                           else {'error': 'no such frame in that batch'})
                return True
            if path == '/annotate/frame.jpg':
                got = a.frame_path(batch, q.get('i', [''])[0])
                if not got:
                    self.send_error(404)
                    return True
                with open(got, 'rb') as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(body)))
                # a harvested frame never changes under its id
                self.send_header('Cache-Control', 'private, max-age=86400')
                self.end_headers()
                self.wfile.write(body)
                return True
        except Exception as ex:           # noqa: BLE001 - a page, not a 500
            self._json({'error': '%s: %s' % (type(ex).__name__, ex)})
            return True
        return False

    def _duel_get(self, path):
        """The Duel page's reads. True when it answered.

        Every item is named by its set and its number -- duel_page.py looks
        the set up among the directories that exist and builds the file name
        itself, so nothing the client sends is joined onto a path. The
        annotator is the session's, never one named in the query string.

        An error answers with the exception's TYPE only, unlike the pages
        around it: the text of an exception raised while reading a key.json
        can quote the key, and the key is exactly what this page is blinded
        to.
        """
        m = _duel_page()
        if m is None:
            self._json({'error': 'the duel page would not load'})
            return True
        q = parse_qs(urlparse(self.path).query)
        name = q.get('set', [''])[0]
        who = self._annotator()
        try:
            if path == '/api/duel/sets':
                self._json(m.sets(duel_dir(), who))
                return True
            if path == '/api/duel/set':
                self._json(m.set_view(duel_dir(), name, who))
                return True
            if path == '/api/duel/export':
                self._json(m.export(duel_dir(), name, who))
                return True
            if path == '/duel/img':
                got = m.image_path(duel_dir(), name, q.get('n', [''])[0],
                                   q.get('v', [''])[0])
                if not got:
                    self.send_error(404)
                    return True
                with open(got, 'rb') as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(body)))
                # an hour, not a day: a set rebuilt in place puts a different
                # picture behind the same item number
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                self.wfile.write(body)
                return True
        except Exception as ex:           # noqa: BLE001 - a page, not a 500
            self._json({'error': 'the duel page failed (%s)'
                        % (type(ex).__name__, )})
            return True
        return False

    def _train_post(self, path):
        """Everything that starts or stops work. True when it answered."""
        if not self._train_admin():
            return True
        t, j = _train_page(), _jobs()
        if t is None or j is None:
            self._json({'error': 'the training tools would not load'})
            return True
        try:
            n = int(self.headers.get('Content-Length', 0) or 0)
            if n > 1 << 20:
                self._json({'error': 'that request was too large'})
                return True
            data = json.loads(self.rfile.read(n) or b'{}')
            if not isinstance(data, dict):
                self._json({'error': 'expected an object'})
                return True
            who = (self.session or {}).get('username') or ''
            if path == '/api/train/build':
                self._json(_train_build(j, data.get('family'), who))
                return True
            if path == '/api/train/start':
                self._json(_train_start(j, data, who))
                return True
            if path == '/api/train/resume':
                self._json(_train_resume(j, data, who))
                return True
            if path == '/api/train/dataset-delete':
                self._json(_train_dataset_delete(j, data.get('dataset')))
                return True
            if path == '/api/train/forget':
                got = j.forget(str(data.get('job') or ''))
                self._json({'ok': got['ok'],
                            'error': got['message'] or None})
                return True
            if path == '/api/train/cancel':
                got = j.cancel(str(data.get('job') or ''))
                self._json({'ok': got['ok'], 'error': got['message'] or None,
                            'job': got['job'] and {
                                'id': got['job']['id'],
                                'state': got['job']['state']}})
                return True
        except Exception as e:            # noqa: BLE001
            self._json({'error': '%s: %s' % (type(e).__name__, e)})
            return True
        return False

    def _gate(self):
        """Has the login gate already answered this request?

        THE choke point. Called first in do_GET, do_HEAD and do_POST, before
        a single path is matched, because gating the routes we recognise
        AFTER dispatching them is how the page added next month ships
        unprotected -- the failure mode of a deny-list is the route nobody
        remembered to add to it. Everything is behind this: the pages, the
        whole /api surface, /hq, /orig, /flagged, the audit crops and frames,
        the dataset thumbnails and the static fallback.

        True  -- the gate wrote the entire response; the caller returns now.
        False -- carry on. Either the request is signed in, and self.session
                 says by whom, or the path is on AUTH_FREE above.
        """
        path = self.path.split('?', 1)[0]
        self.session = None
        if path in self.AUTH_FREE and self.command in ('GET', 'HEAD'):
            return False
        g = _auth()
        if g is None:
            self._gate_broken(path)
            return True
        try:
            req = g.Request.from_handler(self)
            reply = g.serve_request(req)
        except Exception as e:
            # A gate that raises must never become a gate that is open. This
            # is for what auth.py's own belt and braces cannot reach -- the
            # drive holding data/dashboard unmounting between two requests,
            # a key file that stopped being readable -- and it answers the
            # same way a missing module does, because from out here the two
            # are the same event: nobody can be identified, so nobody sees
            # anything.
            self._gate_broken(path, e)
            return True
        if reply is None:
            self.session = req.session
            return False
        if reply.status == 404 and not reply.body:
            # /admin to a member. send_error so it is byte-identical to every
            # other dead address -- a 404 that looks special is a 404 that
            # says the page is there and worth attacking.
            self.send_error(404)
        elif (reply.header('Location').startswith(g.LOGIN_PATH)
                and (path in self.AUTH_IMAGE_PATHS
                     or path.startswith(self.AUTH_IMAGE_DIRS))):
            g.json_reply({'error': 'sign in'}, status=401).send(self)
        else:
            reply.send(self)
        return True

    def _annotator(self):
        """The username to attribute this request's annotations to.

        Read off the session _gate() resolved, never off the request body: a
        client that could name its own annotator could sign somebody else's
        name to a verdict, and the ledgers are append-only.

        Empty when there is no session, which the gate makes unreachable for a
        real request -- see NO_AUTHOR. The write paths refuse it; this returns
        it rather than inventing one, because inventing one here is exactly
        the forgery the field exists to prevent.
        """
        return str((getattr(self, 'session', None) or {}).get('username')
                   or '')

    def _gate_broken(self, path, exc=None):
        """Serve the explanation, and only the explanation.

        The gate could not run, so nothing here can tell one caller from
        another and NOTHING is served but this: no page, no image, no /api
        answer. 503 rather than 500 -- the dashboard is not broken, it is
        unable to check who you are, and that is a state that ends when
        somebody fixes the file it names.

        The page names the FILE and the exception TYPE; the rest goes to
        stderr once, for the journal. A SyntaxError's text carries the path
        it was reading, and handing an absolute path to whoever knocked
        without signing in is the sort of small gift this gate exists to stop
        giving.
        """
        if not _AUTH.get('told'):
            _AUTH['told'] = True
            if exc is None:
                # The import failed, which happened before any request was
                # read: this message can only be about a file.
                print(f'the login gate would not run ({_AUTH["why"]}); '
                      f'serving nothing but the explanation', file=sys.stderr)
            else:
                # A request-time failure gets its TYPE and the route, never
                # the exception's own words and never the query string. An
                # exception raised while reading a request quotes what it was
                # reading -- int('abc') puts 'abc' in its message -- and the
                # request being read on /signup carries an invite token.
                print(f'the login gate raised {type(exc).__name__} on {path}; '
                      f'serving nothing but the explanation', file=sys.stderr)
        kind = (type(exc).__name__ if exc is not None
                else (_AUTH['why'].split(':', 1)[0] if _AUTH['why'] else ''))
        # An exception class name is a Python identifier and this page has no
        # escaper of its own -- keeping the identifier characters and dropping
        # the rest is shorter than importing one, and leaves nothing that
        # could close a tag if the name ever came from somewhere unexpected.
        kind = ''.join(c for c in kind if c.isalnum() or c == '_')
        if path.startswith('/api/'):
            self._json({'error': 'the login gate would not run'}, 503)
            return
        body = ('<!doctype html><meta charset=utf-8><title>Dashboard</title>'
                '<body style="background:#13151a;color:#98a2ad;'
                'font:14px system-ui;padding:40px;line-height:1.6">'
                'The login gate would not run'
                + (f' ({kind})' if kind else '')
                + ', so nothing is being served.<br>'
                'Check <code>tools/dashboard/auth.py</code> and '
                '<code>tools/dashboard/accounts.py</code>, then restart. '
                'The reason is in the server log.</body>').encode('utf-8')
        self.send_response(503)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    @staticmethod
    def _finite(obj):
        """The same data with NaN and Infinity replaced by null.

        Python writes them as bare NaN and Infinity, which no browser will
        parse -- one such number anywhere in a payload and the page's whole
        poll dies on JSON.parse. ultralytics produces them: a metric for a
        class with no instances in val is NaN.
        """
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: BoardHandler._finite(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [BoardHandler._finite(v) for v in obj]
        return obj

    def _json(self, obj, code=200):
        try:
            body = json.dumps(obj, allow_nan=False).encode()
        except ValueError:
            body = json.dumps(self._finite(obj), allow_nan=False).encode()
        # A CLIENT THAT HAS GONE IS NOT AN ERROR. Refusing an oversized body
        # is exactly the case: the answer goes out while the sender is still
        # pushing, the socket breaks, and a public server that logged a
        # traceback for each one would hand anybody a way to fill its log.
        try:
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')  # live data (§7.2)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _html(self, body):
        # A reader who closes the tab mid-page is not an error worth a
        # traceback in the log -- the same hang-up guard _json carries.
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-cache, must-revalidate')
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _audit_stage(self, q=None, strict=False):
        """Which audit a request is for. Unknown names are the default, never
        a directory: the stage reaches a path.

        `strict` is for the writes: there an unknown or missing stage is None
        and the route answers 400 with nothing written. Falling back to the
        gate is a page render's kindness; for a POST it filed a leash answer
        into the gate's ledger under a key that may name a gate box."""
        a = _audit()
        if a is None:
            return None
        if strict:
            v = (q or {}).get('stage', [None])[0]
            return v if v in a.STAGES else None
        p = self.path.split('?', 1)[0]
        # /audit/<stage>, and /audit/<anything>/<stage>/... -- named rather
        # than listed, because the list was crop/ alone and the day a frame/
        # route appeared it silently answered for the gate on every stage.
        parts = [x for x in p.split('/') if x]
        for name in a.STAGES:
            if p == f'/audit/{name}':
                return name
            if len(parts) >= 3 and parts[0] == 'audit' and parts[2] == name:
                return name
        v = (q or {}).get('stage', [None])[0]
        return v if v in a.STAGES else a.DEFAULT_STAGE

    # A generation as a path token (/audit/crop/<stage>/g2/<key>.jpg) or a
    # query value: a plain decimal >= 1, nothing else.
    _AUDIT_GEN_RE = re.compile(r'[1-9][0-9]{0,3}')

    def _audit_gen(self, stage, q=None, token=None, default=None, body=None):
        """The detector generation a request is for -> (gen, None), or
        (None, (status, why)).

        In order: a `g<N>` path token (crop and frame URLs), the POST body's
        `gen`, then `?gen=`. Two of them that disagree are a 400. With none:

          'live'  the page GET -- the stage's live generation
                  (fn_audit.live_gen; none that can be told is a 409);
          1       a crop/frame URL with no token or an API GET with no gen:
                  only a tab served before generations had their own dirs
                  sends those, and its every key was gen 1's;
          None    a POST: refused, "page out of date -- reload". Reading a
                  missing gen as 1 would let a dropped parameter on a gen-2
                  tab write a gen-2 answer onto a gen-1 key that collides.
        """
        got = []
        if token is not None:
            got.append(('path', token[1:] if token[:1] == 'g' else token))
        if body is not None and body.get('gen') is not None:
            g = body.get('gen')
            got.append(('body', str(g) if isinstance(g, int)
                        and not isinstance(g, bool) else repr(g)))
        v = (q or {}).get('gen', [None])[0]
        if v is not None:
            got.append(('query', v))
        vals = set()
        for where, v in got:
            if not self._AUDIT_GEN_RE.fullmatch(str(v)):
                return None, (400, f'{where} gen {v!r} is not a generation')
            vals.add(int(v))
        if len(vals) > 1:
            return None, (400, 'the request names two generations '
                               f'({sorted(vals)}) -- nothing done')
        if vals:
            return vals.pop(), None
        if default == 'live':
            try:
                return _fn_audit.live_gen(stage)[0], None
            except _fn_audit.GenError as e:
                return None, (409, str(e))
        if default is None:
            return None, (400, 'this page is out of date (it names no audit '
                               'generation) — reload it; nothing was '
                               'recorded')
        return int(default), None

    def _audit_ctx(self, stage, gen):
        """fn_audit.ctx(stage, gen) -> (ctx, None), or (None, (status, why)):
        409 for a pool that cannot vouch for itself (not built, a build that
        stopped, a pool.json of another generation), 400 for a bad name."""
        try:
            return _fn_audit.ctx(stage, gen), None
        except _fn_audit.GenError as e:
            return None, (409, str(e))
        except (KeyError, ValueError) as e:
            return None, (400, str(e))

    def _audit_pool_ok(self, ctx, q=None, body=None):
        """None when the request's `pool` (body, else query) is ctx's or
        absent on a GET; else (409, why). A tab of another pool reads and
        writes nothing here."""
        p = (body or {}).get('pool')
        if p is None:
            p = (q or {}).get('pool', [None])[0]
        if p is None or p == ctx.pool_id:
            return None
        return (409, f'this page is for audit pool {p!r}; the gen-{ctx.gen} '
                     f'{ctx.stage} audit is pool {ctx.pool_id!r} — '
                     f'reload it')

    def _audit_split(self, prefix, path):
        """'/audit/crop/<stage>/[g<N>/]<key>.jpg' -> (stage, token, key).
        The stage is the path's (else the default); the key is whatever is
        left, matched later against the shape it is minted in -- nothing a
        client sends is ever joined onto a directory."""
        stage = self._audit_stage()
        rest = path[len(prefix):-4]
        if rest.startswith(stage + '/'):
            rest = rest[len(stage) + 1:]
        token = None
        head, sep, tail = rest.partition('/')
        if sep and head[:1] == 'g' and self._AUDIT_GEN_RE.fullmatch(head[1:]):
            token, rest = head, tail
        return stage, token, rest

    def _audit_hint(self, body_html):
        self._html(('<!doctype html><meta charset=utf-8>'
                    '<body style="background:#13151a;color:#98a2ad;'
                    'font:14px system-ui;padding:40px;line-height:1.6">'
                    + body_html + '</body>').encode('utf-8'))

    def _audit_get(self):
        """The audit pages, their crops and their read endpoints -- each for
        ONE generation of one stage, resolved once (_audit_gen, _audit_ctx)
        and handed to audit.py as an fn_audit.AuditCtx."""
        import html as _h
        path = self.path.split('?', 1)[0]
        q = parse_qs(urlparse(self.path).query)
        a = _audit()
        pages = ['/audit'] + ([f'/audit/{k}' for k in a.STAGES] if a else [])
        if path in pages:
            if a is None:
                self._html(b'<!doctype html><meta charset=utf-8>'
                           b'<body style="background:#13151a;color:#98a2ad;'
                           b'font:14px system-ui;padding:40px">'
                           b'The audit module would not load. Check '
                           b'<code>tools/dashboard/audit.py</code> and '
                           b'<code>tools/detect/fn_audit.py</code>.</body>')
                return True
            stage = self._audit_stage()
            title = _h.escape(a.STAGES[stage]['title'])
            gen, err = self._audit_gen(stage, q, default='live')
            if err:
                self._audit_hint(
                    f'Which generation the {title} audit is cannot be told: '
                    f'{_h.escape(err[1])}<br><br>'
                    f'<a href="/audit/{stage}?gen=1" style="color:#e8a645">'
                    f'Open the gen-1 audit</a> (closed for new pages; its '
                    f'answers can still be changed).')
                return True
            ctx, err = self._audit_ctx(stage, gen)
            if ctx is None or not a.pool_ready(ctx):
                # NEVER a silent fall back to another generation: its keys
                # name other boxes. Say which pool is missing and how to cut
                # it, and link the generation that exists.
                why = _h.escape(err[1]) if err else 'no pool.parquet'
                other = '' if gen == 1 else (
                    f'<br><br><a href="/audit/{stage}?gen=1" '
                    f'style="color:#e8a645">Open the gen-1 audit</a> '
                    f'(closed for new pages; its answers can still be '
                    f'changed).')
                self._audit_hint(
                    f'No gen-{gen} audit pool for the {title} yet ({why}).'
                    '<br>Build one from the store of that generation:<br><br>'
                    f'<code>python tools/detect/fn_audit.py build '
                    f'--stage {stage} --gen {gen} --tmp &lt;spill dir on a '
                    f'large disk&gt;</code>' + other)
                return True
            try:
                body = a.page_html(ctx, account=account_strip(
                    getattr(self, 'session', None)))
            except _fn_audit.GenError as e:
                self._audit_hint(f'The gen-{gen} {title} audit cannot be '
                                 f'served: {_h.escape(str(e))}')
                return True
            self._html(body.encode('utf-8'))
            return True
        for prefix in ('/audit/crop/', '/audit/frame/'):
            if not (path.startswith(prefix) and path.endswith('.jpg')):
                continue
            if a is None:
                self.send_error(404)
                return True
            stage, token, rest = self._audit_split(prefix, path)
            # no token: a URL minted before generations had their own dirs,
            # so its key is gen 1's (and so is anything it has cached)
            gen, err = self._audit_gen(stage, q, token=token, default=1)
            ctx = None
            if not err:
                ctx, err = self._audit_ctx(stage, gen)
            if ctx is not None and not err:
                err = self._audit_pool_ok(ctx, q)
            if ctx is None or err:
                self.send_error(err[0] if err else 404)
                return True
            if prefix == '/audit/crop/':
                p = a.crop_path(rest, ctx)
                if not p:
                    self.send_error(404)
                    return True
                try:
                    with open(p, 'rb') as fh:
                        body = fh.read()
                except OSError:
                    self.send_error(404)
                    return True
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(body)))
                # a day of cache is safe because the URL names the
                # generation: one URL is one box, for ever
                self.send_header('Cache-Control', 'public, max-age=86400')
                self.end_headers()
                self.wfile.write(body)
                return True
            body, meta = a.frame_view(rest, ctx)
            if not body:
                self.send_error(404)
                return True
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            # The geometry rides along with the picture. Asking for it
            # separately meant opening the same 8000x4000 frame twice for one
            # click -- a quarter of a second of decoding to learn four numbers
            # that the decode had already produced. It names the generation,
            # pool and box_sig the editor must post back with a redraw.
            self.send_header('X-Audit-Meta', json.dumps(meta))
            self.send_header('Access-Control-Expose-Headers', 'X-Audit-Meta')
            self.end_headers()
            self.wfile.write(body)
            return True
        if path in ('/api/audit/page', '/api/audit/judged',
                    '/api/audit/stats'):
            stage = self._audit_stage(q)
            empty = {'/api/audit/page': {'error': 'pool not built'},
                     '/api/audit/judged': {'items': [], 'total': 0,
                                           'pages': 1, 'page': 0},
                     '/api/audit/stats': {'judged': 0, 'bands': []}}[path]
            if a is None:
                self._json(empty)
                return True
            # no gen: a tab served before generations had their own dirs,
            # whose pages, keys and stats were all gen 1's
            gen, err = self._audit_gen(stage, q, default=1)
            ctx = None
            if not err:
                ctx, err = self._audit_ctx(stage, gen)
            if ctx is not None and not err:
                err = self._audit_pool_ok(ctx, q)
            if err:
                self._json(dict(empty, error=err[1]), err[0])
                return True
            if not a.pool_ready(ctx):
                self._json(empty)
                return True
            try:
                if path == '/api/audit/page':
                    try:
                        i = int((q.get('i', ['-1'])[0]))
                    except ValueError:
                        i = -1
                    self._json(a.api_page(
                        ctx, i, n=a.page_size(q.get('n', [None])[0]),
                        band=a.band_arg(q.get('band', [None])[0])))
                elif path == '/api/audit/judged':
                    which = q.get('which', ['all'])[0]
                    if not a.judged_which_ok(which, stage):
                        which = 'all'
                    try:
                        pg = int(q.get('page', ['0'])[0])
                    except ValueError:
                        pg = 0
                    self._json(a.judged(ctx, which, pg,
                                        a.page_size(q.get('n', [None])[0])))
                elif path == '/api/audit/stats':
                    # WHOSE ANSWERS, off the session the gate resolved and
                    # never off the query string. The split is a measurement
                    # of a person, and one any signed-in reader could ask for
                    # by name is a scoreboard of their colleagues.
                    who = (self.session or {}).get('username') or ''
                    self._json(a.stats(ctx, who=who))
            except _audit_refusals(a) as e:
                # a page, ledger or log row of another generation or pool,
                # or a draw this generation does not take: said, not served
                self._json(dict(empty, error=str(e)), 409)
            return True
        return False

    def _audit_post(self, path):
        """POST /api/audit/{box,draw,verdict}: one write into ONE generation
        of one stage's audit.

        Every write names its stage (strictly: no default), its generation
        and its pool, and each must be this server's: an unknown stage is a
        400, a missing generation a 400 "reload" (never read as gen 1), a
        pool that is not the generation's own a 409. Then audit.py checks
        the rest -- the key is on one of that generation's pages, a redraw
        is of that pool's box (box_sig) -- and nothing is written on any
        refusal."""
        a = _audit()
        try:
            data = self._body()
            if data is None:
                return
            if not isinstance(data, dict):
                self._json({'ok': False, 'error': 'send a JSON object'}, 400)
                return
            if a is None:
                self._json({'ok': False,
                            'error': 'the audit module would not load'})
                return
            q = parse_qs(urlparse(self.path).query)
            stage = self._audit_stage(q, strict=True)
            if stage is None:
                self._json({'ok': False, 'msg': 'unknown audit stage',
                            'error': 'unknown audit stage'}, 400)
                return
            gen, err = self._audit_gen(stage, q, default=None, body=data)
            ctx = None
            if not err:
                ctx, err = self._audit_ctx(stage, gen)
            if ctx is not None and not err:
                if (data.get('pool') is None
                        and q.get('pool', [None])[0] is None):
                    err = (400, 'this page is out of date (it names no '
                                'audit pool) — reload it; nothing was '
                                'recorded')
                else:
                    err = self._audit_pool_ok(ctx, q, body=data)
            if err:
                self._json({'ok': False, 'msg': err[1], 'error': err[1]},
                           err[0])
                return
            if not a.pool_ready(ctx):
                # which pool, so a leash annotator is not sent to build the
                # gate's, nor a gen-2 one to rebuild gen 1
                why = (f'the gen-{gen} {stage} audit pool is not built — '
                       f'run tools/detect/fn_audit.py build --stage {stage} '
                       f'--gen {gen} --tmp DIR')
                self._json({'ok': False, 'msg': why, 'error': why}, 409)
                return
            pool = data.get('pool')
            if pool is None:
                pool = q.get('pool', [None])[0]
            if path == '/api/audit/box':
                got = a.save_correction(
                    data.get('key'), data.get('box') or [], ctx, pool=pool,
                    box_sig=data.get('box_sig'), by=self._annotator())
            elif path == '/api/audit/draw':
                got = a.api_draw(ctx, n=a.page_size(data.get('n')),
                                 band=a.band_arg(data.get('band')))
            else:
                v = data.get('verdict')
                got = a.record(data.get('key'),
                               None if v is None else str(v), ctx,
                               pool=pool, by=self._annotator())
            self._json(got, got.pop('status', 200)
                       if isinstance(got, dict) else 200)
        except Exception as e:
            # getattr: during an install the other module can be the old one
            # for a moment, without Refused / GenError -- this handler must
            # still answer, not raise AttributeError over the real error
            refused = isinstance(e, getattr(a, 'Refused', ()))
            if refused or isinstance(e, getattr(_fn_audit, 'GenError', ())):
                self._json({'ok': False, 'msg': str(e), 'error': str(e),
                            'closed': refused}, 409)
                return
            self._json({'ok': False, 'msg': str(e), 'error': str(e)})

    def _datasets_get(self):
        """The datasets page, its three listings and its two pictures.

        `key` and `rel` go through verbatim. They are resolved in there,
        against a realpathed root that refuses anything landing outside it,
        and a second opinion formed here would only be somewhere for the two
        to disagree -- which is how a traversal gets through.
        """
        path = self.path.split('?', 1)[0]
        d = _datasets()
        if path == '/datasets':
            if d is None:
                self._html(b'<!doctype html><meta charset=utf-8>'
                           b'<body style="background:#13151a;color:#98a2ad;'
                           b'font:14px system-ui;padding:40px">'
                           b'The datasets module would not load. Check '
                           b'<code>tools/dashboard/datasets.py</code> and '
                           b'<code>tools/detect/dataset_index.py</code>.'
                           b'</body>')
                return True
            self._html(d.page_html(account=account_strip(
                getattr(self, 'session', None))).encode('utf-8'))
            return True
        if d is None:
            return False       # the page above already said which file is out
        q = parse_qs(urlparse(self.path).query)
        if path == '/api/datasets':
            # refresh is the page's rescan button, and only that: it forces a
            # live re-walk of every root, which is seconds on a cold cache.
            self._json(d.api_list(q.get('refresh', ['0'])[0]
                                  in ('1', 'true')))
            return True
        if path == '/api/datasets/tree':
            self._json(d.api_tree(q.get('key', [''])[0]))
            return True
        if path == '/api/datasets/files':
            try:
                pg = int(q.get('page', ['0'])[0])
            except ValueError:
                pg = 0
            self._json(d.api_files(q.get('key', [''])[0],
                                   q.get('rel', [''])[0], pg,
                                   d.page_size(q.get('n', [None])[0])))
            return True
        if path == '/datasets/thumb':
            body, ctype = d.thumb(q.get('key', [''])[0],
                                  q.get('rel', [''])[0])
            if not body:
                # a refused path and a file deleted mid-walk answer the same
                # thing, and the client draws the same broken tile for both
                self.send_error(404)
                return True
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            # Same day the review page's crops get. `v` on the URL is the
            # source file's mtime and it is aimed at THIS cache: a picture
            # replaced at the same path is a new URL, so nothing here has to
            # read the parameter -- or trust it.
            self.send_header('Cache-Control', 'private, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return True
        if path == '/datasets/image':
            body, ctype = d.full(q.get('key', [''])[0], q.get('rel', [''])[0])
            if not body:
                self.send_error(404)
                return True
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'private, max-age=300')
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def _llm_get(self):
        """The experimental LLM annotator page, its four reads and its crops.

        Everything is answered by llm_page, including the words: what the model
        said is spelled with the store's own tokens and this handler never
        translates one into 'dog' or into a verdict. It is a third tier below a
        person's answer and below a model's score, and a route here that
        rephrased it would be the first place the three got mixed up.

        `source` and `key` go through verbatim. The source is checked against
        llm_annotate.SOURCES over there and the key is LOOKED UP in that pool's
        dictionary, so nothing a client sends is joined onto a directory --
        and a second opinion formed here would only be somewhere for the two to
        disagree, which is how a traversal gets through.
        """
        path = self.path.split('?', 1)[0]
        lp = _llm()
        if path == '/llm':
            if lp is None:
                self._html(b'<!doctype html><meta charset=utf-8>'
                           b'<body style="background:#13151a;color:#98a2ad;'
                           b'font:14px system-ui;padding:40px">'
                           b'The LLM annotator module would not load. Check '
                           b'<code>tools/dashboard/llm_page.py</code> and '
                           b'<code>tools/detect/llm_annotate.py</code>.'
                           b'</body>')
                return True
            self._html(lp.page_html().encode('utf-8'))
            return True
        if lp is None:
            return False       # the page above already said which file is out
        q = parse_qs(urlparse(self.path).query)
        if path == '/api/llm':
            self._json(lp.api_overview())
            return True
        if path == '/api/llm/status':
            self._json(lp.api_status())
            return True
        if path == '/api/llm/disagreements':
            # An absent limit is passed on as it arrives: the module answers
            # its own ceiling to anything that is not a number, and a default
            # spelled again here is the copy that drifts from GRID_MAX.
            self._json(lp.api_disagreements(
                q.get('source', [''])[0] or None,
                q.get('direction', [''])[0] or None,
                q.get('limit', [None])[0]))
            return True
        if path == '/api/llm/unparsed':
            self._json(lp.api_unparsed(q.get('source', [''])[0] or None,
                                       q.get('limit', [None])[0]))
            return True
        if path == '/llm/crop':
            body, ctype = lp.crop(q.get('source', [''])[0],
                                  q.get('key', [''])[0])
            if not body:
                # a refused pool, a key that has left it and a crop
                # deduplicated off the disk are one answer here, and the tile
                # draws the same missing picture for all three
                self.send_error(404)
                return True
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            # Private, like the review and datasets pictures: these are crops
            # off someone's harvest, not something a proxy should hold.
            self.send_header('Cache-Control', 'private, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def _llm_post(self):
        """Start and stop a batch, and nothing else.

        These are the only two routes on this page that are not a read, and
        neither writes an annotation: they signal llm_annotate, which appends
        to its own ledger and refuses any path outside its own store. There is
        no route here that promotes a verdict into a dataset, not even a
        refused one -- that decision is a person's, by hand, later.
        """
        path = self.path.split('?', 1)[0]
        if path not in ('/api/llm/run', '/api/llm/stop'):
            return False
        lp = _llm()
        if lp is None:
            self._json({'ok': False,
                        'msg': 'the LLM annotator module would not load — '
                               'check tools/dashboard/llm_page.py and '
                               'tools/detect/llm_annotate.py'})
            return True
        if path == '/api/llm/stop':
            self._json(lp.api_stop())
            return True
        try:
            data = self._body()
            if data is None:
                # True, not None: in THIS handler the return value means "I
                # answered it", and a bare return sends the dispatcher on to
                # the next handler, which writes a SECOND reply down a socket
                # that already carries a 400.
                return True
            # Nothing in the body reaches a path, a prompt or a command line.
            # The pool is one of four names, matched over there; the size is
            # clamped to one the interface offers, here, the way the audit and
            # datasets pages clamp a page size at this boundary.
            args = {'n': lp.run_size(data.get('n'))}
            # A body that never named a pool gets the module's default rather
            # than the empty string, which api_run answers as "unknown pool
            # ''" -- a message about a bug in the page, for a request that
            # simply left the choice open.
            if data.get('source'):
                args['source'] = str(data['source'])
            self._json(lp.api_run(**args))
        except Exception as e:
            self._json({'ok': False, 'msg': str(e)})
        return True

    def do_GET(self):
        if not self._sane_path():
            return
        # The gate, before anything looks at the path. See _gate().
        if self._gate():
            return
        if self._admin_only(self.path.split('?', 1)[0], self.ADMIN_GET):
            return
        # split('?') so cache-busting query strings still match (§7.2 —
        # /api/board's == match 404s on ?t=1 and that bit us before). The two
        # routes the comment is ABOUT were the two it was never applied to.
        if self.path.split('?', 1)[0] == '/api/board':
            try:
                self._json(board_payload())
            except Exception as e:
                self._json({'error': str(e)}, 500)
            return
        if self.path.split('?', 1)[0] == '/api/refresh':
            self._json(_refresh)
            return
        if self.path.split('?', 1)[0] == '/api/detect':
            try:
                self._json(detect_payload())
            except Exception:
                # 404-safe by construction, and honest about it: this says
                # nothing is known, not that the sweep is idle
                self._json({'running': False, 'ever': False})
            return
        if self.path.split('?', 1)[0] == '/api/review':
            try:
                q = {}
                if '?' in self.path:
                    # parse_qs is imported at module scope; a local import
                    # here made the NAME function-local, so every earlier use
                    # in do_GET raised UnboundLocalError
                    q = {k: v[0] for k, v in
                         parse_qs(self.path.split('?', 1)[1]).items()}
                # suggest=, backend= and gate= are still ACCEPTED and
                # deliberately not passed through: the guess controls are
                # gone from the page, so a stale bookmark carrying them must
                # neither 500 nor quietly narrow a queue that no longer
                # offers a way to see or clear the narrowing.
                self._json(review_payload(int(q.get('page', 0)),
                                          int(q.get('size', REVIEW_PAGE)),
                                          str(q.get('sort', REVIEW_SORT_DEFAULT)),
                                          str(q.get('country', '')),
                                          leash=str(q.get('leash', '')),
                                          find=str(q.get('find', '')),
                                          who=(self.session or {}).get(
                                              'username') or ''))
            except Exception as e:
                self._json({'items': [], 'error': str(e)})
            return
        _p = self.path.split('?', 1)[0]
        # The review queue is a judging surface, so it lives beside the two
        # audits at /audit/review -- the address the shared tab strip links
        # from every judging page. Claimed BEFORE the generic /audit
        # dispatch: _audit_get owns that prefix, and the day it grows a
        # catch-all this page would silently become its 404.
        if _p == '/train':
            # ADMIN ONLY, and answered with the same empty 404 a dead address
            # gets. Every button on it starts work on shared hardware, and a
            # member who guesses the name learns nothing they did not know.
            t = _train_page()
            if not self.session or not self._is_admin(self.session) \
                    or t is None:
                self.send_error(404)
                return
            body = t.page_html(account=account_strip(self.session)) \
                .encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if _p.startswith('/api/train/'):
            if self._train_get(_p):
                return
        # ── Explore ──────────────────────────────────────────────────────
        # Readable by anyone with a session, like the review queue: it starts
        # no work and changes nothing. Claimed before the static handler,
        # which would otherwise answer /explore with a 404 from OUT.
        if _p == '/explore':
            e = _explore_page()
            if e is None:
                self.send_error(503, 'the explore page would not load')
                return
            body = e.page_html(account=account_strip(self.session)) \
                .encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if _p.startswith('/api/explore/') or _p == '/explore/frame':
            if self._explore_get(_p):
                return
        # ── Annotate ─────────────────────────────────────────────────────
        # Every signed-in account, like the review queue: drawing a dog is
        # annotating, and the label is signed with the session's name.
        if _p == '/annotate':
            a = _annotate_page()
            if a is None:
                self.send_error(503, 'the annotate page would not load')
                return
            body = a.page_html(account=account_strip(self.session)) \
                .encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if _p.startswith('/api/annotate/') or _p == '/annotate/frame.jpg':
            if self._annotate_get(_p):
                return
        # ── Export ───────────────────────────────────────────────────────
        # Every signed-in account (user decision, 2026-12-02): the labels
        # people gave, as CSV. The store is chosen from a fixed list by id --
        # nothing the client sends is joined onto a path -- and the files
        # name no path on this machine (annotations_export.py).
        if _p == '/export/sweep/counted_dogs.csv.gz':
            # The prebuilt file, streamed: it is hundreds of MB, and is never
            # built on this request (sweep_export.kick runs the build in its
            # own process). A fixed name -- nothing from the client reaches
            # a path.
            sw = _sweep_export()
            f = sw.paths()['csv'] if sw is not None else None
            try:
                fh = open(f, 'rb') if f else None
            except OSError:
                fh = None
            if fh is None:
                self.send_error(404)
                return
            with fh:
                size = os.fstat(fh.fileno()).st_size
                day = time.strftime('%Y%m%d', time.localtime(
                    os.fstat(fh.fileno()).st_mtime))
                self.send_response(200)
                self.send_header('Content-Type', 'application/gzip')
                self.send_header('Content-Length', str(size))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Disposition',
                                 'attachment; filename="street_dogs_sweep_'
                                 'counted_dogs_%s.csv.gz"' % day)
                self.end_headers()
                try:
                    shutil.copyfileobj(fh, self.wfile, 1 << 20)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
            return
        if _p in ('/export', '/export/csv', '/export/all.zip'):
            x = _export_page()
            if x is None:
                self.send_error(503, 'the export page would not load')
                return
            try:
                if _p == '/export':
                    # the model section: start a rebuild if the sweep moved
                    # (never waits for it), then say what there is
                    sw, sweep = _sweep_export(), None
                    if sw is not None:
                        try:
                            sw.kick()
                            sweep = sw.status()
                        except Exception as e:   # noqa: BLE001 - a section
                            sweep = {'error': type(e).__name__}
                    else:
                        sweep = {'error': 'the sweep export would not load'}
                    body = x.page_html(account=account_strip(self.session),
                                       sweep=sweep).encode('utf-8')
                    ctype, fname = 'text/html; charset=utf-8', None
                elif _p == '/export/all.zip':
                    fname, body = x.export_all()
                    ctype = 'application/zip'
                else:
                    store = parse_qs(urlparse(self.path).query) \
                        .get('store', [''])[0]
                    try:
                        fname, body = x.export(store)
                    except KeyError:
                        self.send_error(404)
                        return
                    ctype = 'text/csv; charset=utf-8'
            except Exception as e:        # noqa: BLE001 - a page, not a 500
                sys.stderr.write('export failed: %s: %s\n'
                                 % (type(e).__name__, e))
                self.send_error(500, 'the export failed (%s)'
                                % type(e).__name__)
                return
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if fname:
                self.send_header('Content-Disposition',
                                 'attachment; filename="%s"' % fname)
            self.end_headers()
            self.wfile.write(body)
            return
        # ── Duel ─────────────────────────────────────────────────────────
        # Every signed-in account, like Annotate: judging a box is
        # annotating, and the answer is signed with the session's name.
        if _p == '/duel':
            m = _duel_page()
            if m is None:
                self.send_error(503, 'the duel page would not load')
                return
            body = m.page_html(account=account_strip(self.session)) \
                .encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
            return
        if _p.startswith('/api/duel/') or _p == '/duel/img':
            if self._duel_get(_p):
                return
        if _p == '/audit/review':
            body = REVIEW_HTML.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if _p == '/review':
            # The old address, answered with the new one. Bookmarks and
            # muscle memory predate the move, and the query string rides
            # along -- a redirect that drops ?country=JPN loses the filter
            # the bookmark was made for. (end_headers adds no-cache here, so
            # a browser cannot pin the 301 past a change of mind.)
            q = self.path.split('?', 1)[1] if '?' in self.path else ''
            self.send_response(301)
            self.send_header('Location',
                             '/audit/review' + (('?' + q) if q else ''))
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if _p.startswith('/audit') or _p.startswith('/api/audit'):
            if self._audit_get():
                return
        # The /datasets prefix carries its two picture routes as well, and all
        # of it has to be claimed before the static handler below, which is
        # what turned /audit/leash into a 404 the day it was added.
        if _p.startswith('/datasets') or _p.startswith('/api/datasets'):
            if self._datasets_get():
                return
        # /llm carries its crop route under the same prefix, so both are
        # claimed here rather than beside the other JSON endpoints below --
        # anything left to the static handler is a 404 that looks like a
        # missing page instead of an unclaimed route.
        if LLM_PAGE and (_p.startswith('/llm')
                         or _p.startswith('/api/llm')):
            if self._llm_get():
                return
        if self.path.split('?', 1)[0] == '/api/review/annotated':
            try:
                q = parse_qs(urlparse(self.path).query)
                self._json(annotated_payload(
                    int(q.get('page', [0])[0]),
                    int(q.get('size', [REVIEW_PAGE])[0]),
                    str(q.get('label', ['all'])[0]),
                    str(q.get('sort', ['recent'])[0]),
                    str(q.get('leash', [''])[0]),
                    str(q.get('period', [''])[0]),
                    who=(self.session or {}).get('username') or ''))
            except Exception as e:
                self._json({'items': [], 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/flagged':
            # The copy taken when the crop was flagged. The client tries /hq
            # first (cut from the ORIGINAL), and falls back here for an image
            # the store can no longer resolve -- which is the whole reason the
            # copy is made at flag time.
            q = parse_qs(urlparse(self.path).query)
            nm = q.get('name', [''])[0]
            lb = q.get('label', [''])[0]
            if not _CROP_RE.match(nm or '') or lb not in FLAG_LABELS:
                self.send_error(404)
                return
            try:
                with open(os.path.join(_store_for(lb)['crops'], nm), 'rb') as f:
                    body = f.read()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'private, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?', 1)[0] == '/api/assignment':
            # WHOEVER IS READING, and nobody else. The username comes off the
            # session the gate resolved, never off the query string: a target
            # is a measurement of a person, and one that any signed-in reader
            # could ask about by name is a scoreboard of their colleagues.
            # Counting reads ledgers off six drives, so it can fail for
            # reasons that have nothing to do with this request. Answered as
            # JSON either way: every route beside this one does, and a
            # dropped connection reaches the page as the same nothing a
            # target that does not exist would.
            try:
                self._json({'assignments': assignments_for(self.session)})
            except Exception as e:
                self._json({'assignments': [], 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/assignments':
            # The roster. Admin only, and the same empty 404 as an address
            # that does not exist for anybody else -- a 403 here would tell a
            # member the roster is real and worth asking about again.
            if not self.session or not self._is_admin(self.session):
                self.send_error(404)
                return
            q = parse_qs(urlparse(self.path).query)
            try:
                self._json({'assignments': assignment_roster(
                    open_only=q.get('open', [''])[0] == '1')})
            except Exception as e:
                self._json({'assignments': [], 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/review/count':
            # Just the queue depth. review_payload does one listdir over a
            # pool capped at 3000 plus the ledgers, so asking for size=0 is
            # the whole computation without serialising any crop.
            try:
                self._json({'left': review_payload(0, 0)['total_unflagged']})
            except Exception as e:
                self._json({'left': None, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training/wrong':
            q = parse_qs(urlparse(self.path).query)
            body = mistake_bytes(q.get('key', [''])[0], q.get('i', [''])[0])
            if not body:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            # immutable: a val crop does not change under a finished run
            self.send_header('Cache-Control', 'public, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?', 1)[0] == '/api/training/wrongframe':
            q = parse_qs(urlparse(self.path).query)
            doc = mistake_frame(q.get('key', [''])[0], q.get('i', [''])[0])
            if doc is None:
                self.send_error(404)
                return
            self._json(doc)
            return
        if self.path.split('?', 1)[0] == '/api/training/wrongframe.jpg':
            q = parse_qs(urlparse(self.path).query)
            body = mistake_frame_bytes(q.get('key', [''])[0],
                                       q.get('i', [''])[0])
            if not body:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            # immutable, as the crop is: a val frame does not change under a
            # finished run
            self.send_header('Cache-Control', 'public, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?', 1)[0] == '/api/training/diff':
            try:
                q = parse_qs(urlparse(self.path).query)
                self._json({'html': render_run_diff(q.get('a', [''])[0],
                                                    q.get('b', [''])[0])})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training/run':
            try:
                q = parse_qs(urlparse(self.path).query)
                self._json({'html': render_run_detail(
                    q.get('key', [''])[0])})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training':
            # The page itself is a build artefact, so the live card, its
            # clock and the patience countdown were frozen until the next
            # hourly rebuild -- the one part of the page whose whole purpose
            # is to be current. Rendered here, in Python, so there is still
            # exactly one implementation of the section.
            try:
                self._json({'html': render_training()})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/sweep':
            doc = {'running': bool(sweep_pids())}
            # what wrote the store beside what is promoted, for the re-run
            # button; never the reason the Stop/Resume answer goes missing
            try:
                # the panel may be showing a candidate's side store: name the
                # model that is writing THOSE numbers, not the live store's
                doc.update(_side_model() or {})
                doc.update(sweep_model_state())
                got = _sweep_archive().archives(_detect_root())
                doc['last_archive'] = ({
                    k: got[0].get(k)
                    for k in ('name', 'models', 'replaced_by', 'archived_at',
                              'restore')
                } | {'restored': bool(got[0].get('restored_at'))}
                    if got else None)
            except Exception:
                pass
            self._json(doc)
            return
        if self.path.split('?', 1)[0] == '/api/sys':
            try:
                self._json(sys_stats())
            except Exception as e:
                self._json({'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/gate':
            try:
                q = parse_qs(urlparse(self.path).query)
                # the name is checked against the table before it reaches a
                # path; an unknown one is an error, never a directory
                stage = (q.get('stage', ['gate'])[0]
                         if q.get('stage', ['gate'])[0] in GATE_STAGES
                         else 'gate')
                # a pass over a side store, while it runs or is newer than
                # the live record; its numbers are not the live verdicts and
                # the controls act on data/ only, so it is shown read-only
                side = side_gate_root(stage)
                doc = gate_progress(stage, side)
                # liveness from the process table, not from the file dates:
                # a run killed mid-shard leaves recent mtimes behind
                doc['running'] = bool(gate_pids(stage, side))
                doc['planning'] = gate_planning()
                # what a re-run would judge with, beside what judged so far
                doc['best_model'] = stage_best(stage)
                doc['models'] = (_gate_shards(stage, side) or {}).get(
                    'models') or {}
                doc['last_archive'] = None if side else gate_last_archive(
                    stage)
                doc['last_shard_at'] = (_gate_shards(stage, side) or {}).get(
                    'last')
                doc['side_store'] = bool(side)
                doc['store'] = os.path.basename(side) if side else None
                # the interpreter a start would use: vit_python for a stage
                # pinned to the ViT leash model (or a fresh one while a ViT
                # model is promoted), dogbin_python otherwise
                launch = _gate_launch(stage)
                ready = (not doc.get('upstream')
                         or doc['upstream']['ready'])
                # The same button is Stop while a run is live, and stopping
                # only signals pids: it needs no interpreter, no model dir
                # and no finished upstream. Gating it on the start config
                # would grey out Stop on a ViT run started from a terminal
                # with no vit_python here, or with the model drive gone.
                live = bool(doc['running'])
                doc['can_run'] = (not side) and (
                    live or (not launch['error'] and ready))
                doc['run_error'] = (None if side or live
                                    else launch['error'])
                doc['run_model'] = launch['model']
                # a re-run judges with the PROMOTED model, which can need the
                # other interpreter; and a ViT record is never re-judged by a
                # promoted YOLO run (the reason, for the panel to show)
                again = _gate_launch(stage, fresh=True)
                doc['can_rerun'] = (not side) and not again['error'] and ready
                doc['rerun_error'] = None if side else again['error']
                doc['rerun_blocked'] = gate_rerun_blocked(stage, side)
                pin = stage_vit(stage, side)
                doc['vit_model'] = pin and pin['model']
                self._json(doc)
            except Exception as e:
                self._json({'ever': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/review/box':
            q = parse_qs(urlparse(self.path).query)
            info = box_for((q.get('name', [''])[0]))
            # 'path' is for _orig_path only -- the browser has no use for a
            # server filesystem path and every reason not to be handed one
            info.pop('path', None)
            self._json(info)
            return
        if self.path.split('?', 1)[0] == '/hq':
            q = parse_qs(urlparse(self.path).query)
            p = hq_crop((q.get('name', [''])[0]))
            if not p:
                self.send_error(404)   # client falls back to the preview
                return
            try:
                with open(p, 'rb') as f:
                    body = f.read()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'private, max-age=86400')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?', 1)[0] == '/orig':
            q = parse_qs(urlparse(self.path).query)
            p = _orig_path((q.get('name', [''])[0]))
            if not p:
                self.send_error(404)
                return
            try:
                with open(p, 'rb') as f:
                    body = f.read()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'private, max-age=300')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.split('?', 1)[0] == '/api/triage':
            try:
                bq = {}
                if '?' in self.path:
                    bq = {k: v[0] for k, v in
                          parse_qs(self.path.split('?', 1)[1]).items()}
                self._json(triage_status(str(bq.get('backend', 'siglip'))))
            except Exception as e:
                self._json({'ever': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/dataset':
            try:
                self._json(dataset_balance())
            except Exception as e:
                self._json({'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/detect/crops':
            try:
                self._json(crops_payload())
            except Exception:  # never 500 on a cosmetic grid
                self._json({'crops': [], 'total_last_min': 0})
            return
        if self.path.startswith('/api/commands'):
            q = parse_qs(urlparse(self.path).query)
            region = (q.get('region', [''])[0]).strip()
            payload = commands_payload(region, self.db)
            if payload:
                self._json(payload)
            else:
                self._json({'error': 'unknown region'}, 404)
            return
        if self.path.split('?', 1)[0] in ('/', '/index.html'):
            if self._serve_index_fresh():
                return
        if self.path.split('?', 1)[0] == '/favicon.ico':
            # No page carried a <link rel="icon">, so every tab load in a real
            # browser fired a request that 404'd into the log. Served from
            # memory; browsers take an SVG here.
            self.send_response(200)
            self.send_header('Content-Type', 'image/svg+xml')
            self.send_header('Content-Length', str(len(FAVICON_SVG)))
            self.send_header('Cache-Control', 'public, max-age=604800')
            self.end_headers()
            self.wfile.write(FAVICON_SVG)
            return
        if not _static_allowed(self.path.split('?', 1)[0]):
            # The static fallback's directory is OUT, and OUT doubles as the
            # server's working directory: serve.log (client IPs), a 2MB
            # history.duckdb, a 38MB triage.jsonl and the search-term vectors
            # all sit beside the page, and SimpleHTTPRequestHandler hands out
            # anything in its directory by name. The pages fetch exactly the
            # names in the allow-list; everything else here is the server's.
            self.send_error(404)
            return
        super().do_GET()

    def _splice(self, page, open_tag, close_tag, make):
        """Replace what sits between two sentinels, or leave the page alone.

        Byte surgery rather than parsing: the training section nests divs, so
        "up to the next </div>" cuts it in the wrong place. Both sections
        return the page untouched on anything unexpected -- a build made
        before the sentinels existed, a render that raises -- because a page
        with a stale section is a worse page and a page with none is a
        broken one.
        """
        i = page.find(open_tag)
        j = page.find(close_tag, i + 1) if i >= 0 else -1
        if i < 0 or j < 0:
            return page
        try:
            fresh = make().encode('utf-8')
        except Exception:
            return page
        return page[:i + len(open_tag)] + fresh + page[j:]

    def _serve_index_fresh(self):
        """index.html with the two per-request sections rendered for THIS one.

        The page is a build artefact written on an interval, so the one section
        whose entire purpose is to be current was baked stale into it. The
        client polls /api/training, but on a 30s timer and not at all on load,
        so opening the dashboard showed an hour-old "running" row -- naming a
        run that had already been cancelled -- for the first half minute.
        Splicing here makes the very first paint correct, and correct without
        JavaScript.

        The account strip is here for a related reason and a different one:
        one build is read by several people, and the header has to say which
        of them is holding this browser -- and whether to offer them the
        accounts page at all.

        Returns False to fall through to the plain file whenever anything is
        off: a page that will not open, or a training section whose sentinels
        are missing. Serving the page as built is a worse page, not a broken
        one.
        """
        try:
            with open(os.path.join(OUT, 'index.html'), 'rb') as fh:
                page = fh.read()
        except OSError:
            return False
        if self._TRK_OPEN not in page or self._TRK_CLOSE not in page:
            return False
        body = self._splice(page, self._TRK_OPEN, self._TRK_CLOSE,
                            render_training)
        if body is page:
            return False        # the training render raised; serve the file
        body = self._splice(
            body, self._ACCT_OPEN, self._ACCT_CLOSE,
            lambda: render_account(getattr(self, 'session', None)))
        # Explore, Datasets, Train, Accounts: what there is, where the
        # material is, where the work is done, and who may do it -- the order
        # they are wanted in. The last three are admin-only and drawn for
        # nobody else, because a link that 404s for most of the people who can
        # see it undoes the gate in the header; Explore is drawn for everyone
        # with a session, which is why it leads.
        body = self._splice(
            body, self._NAV_OPEN, self._NAV_CLOSE,
            lambda: (render_explore_nav(getattr(self, 'session', None))
                     + render_annotate_nav(getattr(self, 'session', None))
                     + render_duel_nav(getattr(self, 'session', None))
                     + render_export_nav(getattr(self, 'session', None))
                     + render_datasets_nav(getattr(self, 'session', None))
                     + render_train_nav(getattr(self, 'session', None))
                     + render_account_nav(getattr(self, 'session', None))))
        # OPERATING THE MACHINE IS NOT ANNOTATING, and the buttons that do it
        # follow the routes that were closed: /api/refresh and /api/sweep
        # answer a member with a bare 404, so a member's page drew a Refresh
        # button and a green "Resume sweep" that could only ever fail. The
        # readouts stay -- what the sweep has done is everybody's to see;
        # starting one is not.
        if not self._is_admin(getattr(self, 'session', None)):
            body = _strip_admin(body)
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def handle_one_request(self):
        """One request, and a reader who walks away is not an error.

        THE WRITERS IN THIS CLASS ARE MANY AND THE HANG-UP IS ONE. Nine
        routes here write a body straight to the socket -- two picture
        servers, the favicon, the boot page, the training page, a val crop,
        the index -- and a browser that closes a tab mid-image, or a scanner
        that opens and drops, raised out of every one of them: a traceback
        per dropped connection, into a log a public address can fill at will.
        Guarding it here rather than at nine call sites covers the tenth
        somebody writes next month, and costs the same.

        The reply is left half-written on purpose. There is nobody to finish
        it for.
        """
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_HEAD(self):
        """HEAD, gated and held to the same allow-list GET is.

        SimpleHTTPRequestHandler brings its own do_HEAD and it answers out of
        OUT without passing through this class at all -- so before the gate
        went in, HEAD named every working file in the document root and gave
        its size: serve.log, history.duckdb, triage.jsonl, and now the
        accounts database and the session key. An ungated route nobody wrote.
        """
        # BEFORE the gate, the same as do_GET and do_POST: a NUL in the
        # path raises out of the standard library's own translate_path, and
        # the one verb that skipped this check was the one nobody types.
        if not self._sane_path():
            return
        if self._gate():
            return
        if not _static_allowed(self.path.split('?', 1)[0]):
            self.send_error(404)
            return
        super().do_HEAD()

    # OPERATING THE MACHINE IS NOT ANNOTATING. Everything here starts, stops
    # or resets something shared -- a six-drive rescan, the sweep, the
    # guessers, the ledger of what everybody has already been shown. It was
    # all reachable by anyone with a session, which was fine when the only
    # session belonged to the person who owns the machine. The annotators are
    # volunteers on the public internet now, and one of them idly pressing a
    # button they were never meant to see costs the operator a rescan of
    # 68,000 files, or hands the whole queue back to everyone.
    #
    # Answered with the same empty 404 a dead address gets, like /train: a
    # member who guesses the name learns nothing they did not already know.
    ADMIN_POST = frozenset({
        '/api/refresh', '/api/sweep', '/api/gate', '/api/triage', '/api/board',
    })

    # A JUDGEMENT IS A FEW HUNDRED BYTES. Every POST here read
    # Content-Length and handed exactly that many bytes to json.loads, so a
    # member -- or anything holding a session -- could post a gigabyte and the
    # server would try to hold all of it. /train already capped its own bodies;
    # this is the same ceiling for the routes annotators actually use.
    BODY_CAP = 1 << 20

    def _body(self, cap=None):
        """The request body as JSON, or None when it is too big or not JSON.

        Answers the client itself when it refuses, so a caller that gets None
        returns without writing a second reply.
        """
        cap = self.BODY_CAP if cap is None else cap
        try:
            n = int(self.headers.get('Content-Length', 0) or 0)
        except (TypeError, ValueError):
            n = -1
        if n < 0:
            self._json({'ok': False, 'error': 'that request was malformed'},
                       400)
            return None
        if n > cap:
            self._json({'ok': False,
                        'error': 'that request was too large'}, 413)
            return None
        try:
            got = json.loads(self.rfile.read(n) or b'{}')
        except ValueError:
            self._json({'ok': False, 'error': 'that request was not JSON'},
                       400)
            return None
        # `null` PARSES, AND None IS THIS FUNCTION'S "I ALREADY ANSWERED".
        # A body of null (or a list, or a number) came back as None, every
        # caller read that as "the reply is written, return", and the request
        # ended with no status line at all -- a hung curl and an empty fetch.
        # Every route here reads fields off an object, so anything else is
        # malformed and is told so.
        if not isinstance(got, dict):
            self._json({'ok': False,
                        'error': 'that request was not an object'}, 400)
            return None
        return got

    @staticmethod
    def _is_admin(session):
        """Does this session carry admin rights -- or the owner's, which
        include them?

        Through the store's ranking, never `role == 'admin'`: the owner tier
        sits ABOVE admin, and a comparison that missed it would leave the
        person who owns the machine with less than the people they invited.
        """
        g = _auth()
        if g is None:
            return False
        return g.accounts.is_admin((session or {}).get('role'))

    # AND THE OPERATOR'S OWN READING. /datasets walks the training tree: it
    # names every root by absolute path -- the account and the drives -- and
    # hands out every image in every dataset on the box. None of that is
    # annotating, and an annotator does not need it to judge a crop.
    #
    # THE PICTURE ROUTES ARE THE POINT, and this set named neither of them
    # until now: it listed /api/datasets/thumb, which no handler has ever
    # compared against -- a route that does not exist, guarded, while the two
    # that do serve bytes off the training drives answered anybody with a
    # session. They are spelled correctly two hundred lines up in
    # AUTH_IMAGE_PATHS, and are spelled the same way here.
    ADMIN_GET = frozenset({
        '/datasets', '/api/datasets', '/api/datasets/tree',
        '/api/datasets/files', '/datasets/thumb', '/datasets/image',
    })

    def send_error(self, code, message=None, explain=None):
        """The standard refusal, minus the traceback when nobody is listening.

        A public address is scanned constantly, and a scanner that reads the
        status line and hangs up mid-body is the normal case, not an error --
        but socketserver logs a stack trace for each one. Same reasoning as
        _json(): a client that has gone is not a fault of ours.
        """
        try:
            super().send_error(code, message, explain)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _sane_path(self):
        """False when the request line is not something a path can be made of.

        A NUL byte in a URL reaches open() as an embedded null and raises a
        ValueError out of the standard library's own static handler, which
        takes the connection down with a traceback rather than an answer. On
        a public deployment that is a way to fill the log, one request at a
        time. Checked here rather than in each route: it is a property of the
        request line, and every route inherits it.
        """
        raw = self.path or ''
        if '\x00' in raw or '%00' in raw.lower():
            self.send_error(400, 'Bad Request')
            return False
        return True

    def _admin_only(self, path, table=None):
        """True when this request may not have that route. Answers the 404."""
        if path not in (self.ADMIN_POST if table is None else table):
            return False
        if self._is_admin(self.session):
            return False
        self.send_error(404)
        return True

    def do_POST(self):
        if not self._sane_path():
            return
        # The gate, before anything looks at the path. See _gate(). It reads
        # the request body ONLY for the routes auth.py owns -- the JSON that
        # /api/audit/verdict and its neighbours read for themselves is still
        # sitting in rfile when they get here.
        if self._gate():
            return
        if self._admin_only(self.path.split('?', 1)[0]):
            return
        # The same prefix guard do_GET uses, so both verbs claim /llm the same
        # way and neither can end up owning half of it.
        _p = self.path.split('?', 1)[0]
        if LLM_PAGE and (_p.startswith('/llm')
                         or _p.startswith('/api/llm')):
            if self._llm_post():
                return
        if self.path.split('?', 1)[0].startswith('/api/train/'):
            if self._train_post(self.path.split('?', 1)[0]):
                return
        if _p == '/api/annotate/save':
            data = self._body()
            if data is None:
                return
            a = _annotate_page()
            if a is None:
                self._json({'ok': False,
                            'error': 'the annotate page would not load'})
                return
            try:
                got = a.save(data.get('batch'), data.get('i'),
                             data.get('boxes'), data.get('empty'),
                             by=self._annotator())
            except Exception as e:        # noqa: BLE001 - a reply, not a 500
                got = {'ok': False, 'error': '%s: %s' % (type(e).__name__, e)}
            self._json(got, 200 if got.get('ok') else 400)
            return
        if _p == '/api/duel/answer':
            # JSON only. A form or text/plain POST is one a page on another
            # site can send without asking first; application/json makes the
            # browser ask (a CORS preflight), and nothing here answers yes.
            # The SameSite=Lax cookie already keeps such a POST signed out --
            # this is the second lock on the one door that writes.
            ctype = str(self.headers.get('Content-Type', '') or '')
            if ctype.split(';', 1)[0].strip().lower() != 'application/json':
                self._json({'ok': False,
                            'error': 'send the answer as application/json'},
                           415)
                return
            data = self._body()
            if data is None:
                return
            m = _duel_page()
            if m is None:
                self._json({'ok': False,
                            'error': 'the duel page would not load'})
                return
            try:
                got = m.save(duel_dir(), data.get('set'), data.get('n'),
                             data.get('answer'), by=self._annotator())
            except Exception as e:        # noqa: BLE001 - a reply, not a 500
                got = {'ok': False, 'error': 'not saved (%s)'
                       % (type(e).__name__, )}
            self._json(got, 200 if got.get('ok') else 400)
            return
        if self.path.split('?', 1)[0] in ('/api/audit/box', '/api/audit/draw',
                                          '/api/audit/verdict'):
            self._audit_post(self.path.split('?', 1)[0])
            return
        if self.path.split('?', 1)[0] == '/api/board':
            try:
                data = self._body()
                if data is None:
                    return
                ok = set_stage(data.get('region', ''), data.get('stage', ''))
                self._json({'ok': ok}, 200 if ok else 400)
            except Exception as e:
                self._json({'error': str(e)}, 500)
            return
        if self.path.split('?', 1)[0] == '/api/training/diff':
            try:
                q = parse_qs(urlparse(self.path).query)
                self._json({'html': render_run_diff(q.get('a', [''])[0],
                                                    q.get('b', [''])[0])})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training/run':
            try:
                q = parse_qs(urlparse(self.path).query)
                self._json({'html': render_run_detail(
                    q.get('key', [''])[0])})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training':
            # The page itself is a build artefact, so the live card, its
            # clock and the patience countdown were frozen until the next
            # hourly rebuild -- the one part of the page whose whole purpose
            # is to be current. Rendered here, in Python, so there is still
            # exactly one implementation of the section.
            try:
                self._json({'html': render_training()})
            except Exception as e:
                self._json({'html': '', 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/sweep':
            try:
                data = self._body()
                if data is None:
                    return
                self._json(sweep_control(str(data.get('action') or '')))
            except Exception as e:
                self._json({'ok': False, 'msg': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/gate':
            # The argv is built here, from config. The client chooses one of
            # two words and nothing else reaches a command line.
            try:
                data = self._body()
                if data is None:
                    return
                stage = str(data.get('stage') or 'gate')
                self._json(gate_control(str(data.get('action') or ''), stage))
            except Exception as e:
                self._json({'ok': False, 'msg': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/triage':
            # The argv is built here, from config -- nothing the client sends
            # reaches it. The only thing it chooses is which of two words.
            try:
                data = self._body()
                if data is None:
                    return
                self._json(triage_control(
                    str(data.get('action') or ''),
                    str(data.get('backend') or 'siglip')))
            except Exception as e:
                self._json({'ok': False, 'msg': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/training/relabel':
            # Says the DATASET is wrong here, not the model. Its own store,
            # removable, and it never edits a dataset in place -- the next
            # build reads the export and leaves those ids out.
            try:
                mod = flag_store()
                if not mod:
                    self._json({'ok': False, 'error': 'flag store missing'})
                    return
                data = self._body()
                if data is None:
                    return
                f = str(data.get('file') or '')
                if data.get('remove'):
                    body, code = mod.remove(f)
                else:
                    body, code = mod.add(
                        f, dataset=str(data.get('dataset') or ''),
                        class_was=str(data.get('was') or ''),
                        should_be=str(data.get('should') or ''),
                        run=str(data.get('run') or ''),
                        by=self._annotator())
                self._json(body, code)
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/review/leash':
            # Its own store and its own axis. Nothing here touches the
            # dog/not-dog ledgers: those answer a different question, feed a
            # different model, and hard_positives in particular means "a dog
            # the detector was unsure about", not "a dog".
            try:
                mod = leash_store()
                if not mod:
                    self._json({'ok': False, 'error': 'leash store missing'})
                    return
                data = self._body()
                if data is None:
                    return
                name = str(data.get('name') or '')
                if data.get('remove'):
                    body, code = mod.remove(name)
                else:
                    # the crop's OWN directory: the queue serves the harvested
                    # set too, and those never pass through recent_crops, so
                    # the store's "a label whose image has aged out is not
                    # trainable" copy found nothing every single time
                    src = crop_dir(name)
                    # which detector the crop's conf is a box of: refused
                    # here when it cannot be named (NO_GEN), never left to
                    # the store to guess
                    gen = _review_gen(name)
                    if gen is None:
                        body, code = {'ok': False, 'error': NO_GEN}, 400
                    else:
                        body, code = mod.record(
                            name, str(data.get('label') or ''),
                            copy_from={'crop': src,
                                       'full': os.path.join(src, 'full')},
                            by=self._annotator(), gen=gen)
                self._json(body, code)
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/review/box':
            try:
                d = self._body()
                if d is None:
                    return
                self._json(save_box(str(d.get('name') or ''),
                                    d.get('det_idx'),
                                    d.get('box') or [],
                                    by=self._annotator()))
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/review/seen':
            try:
                data = self._body()
                if data is None:
                    return
                if isinstance(data, dict) and data.get('reset'):
                    # MARKING WHAT YOU HAVE SEEN IS ANNOTATING; HANDING THE
                    # WHOLE QUEUE BACK TO EVERYBODY IS NOT. The same route
                    # carries both, so the reset is checked here rather than
                    # by path: a volunteer resetting it restores nine thousand
                    # crops into every other annotator's queue.
                    if not self._is_admin(self.session):
                        self._json({'ok': False,
                                    'error': 'only an admin can hand the '
                                             'queue back to everyone'}, 403)
                        return
                    self._json(reset_seen())
                    return
                names = data.get('names') if isinstance(data, dict) else None
                self._json(mark_seen(names or [], by=self._annotator()))
            except Exception as e:
                self._json({'ok': False, 'error': str(e)})
            return
        if self.path.split('?', 1)[0] == '/api/detect/flag':
            try:
                data = self._body()
                if data is None:
                    return
                if not isinstance(data, dict):
                    raise ValueError('body is not an object')
                body, code = flag_crop(str(data.get('name') or ''),
                                       str(data.get('label') or FLAG_LABEL),
                                       bool(data.get('undo')),
                                       by=self._annotator())
            except Exception as e:  # a cosmetic button never 500s
                body, code = {'ok': False, 'error': str(e)}, 200
            self._json(body, code)
            return
        if self.path.split('?', 1)[0] == '/api/refresh':
            started = trigger_refresh(self.db)
            self._json({'started': started, 'running': _refresh['running']})
            return
        self.send_error(404)

    def log_message(self, *a):
        pass


def render(ov, per, tr, now, locs=()):
    """Render the full dashboard HTML."""
    # 'hot' marks the number that implies work left to do -- at 97% complete the
    # interesting figure is the remainder, not the headline total.
    # Both operands are distinct image_ids (see distinct_counts). When they are
    # not, there is no honest subtraction to do and the cell shows nothing
    # rather than the row-count-minus-id-count figure it used to.
    remaining = ov['dogs'] - ov['downloaded']
    rem = (human(remaining) if remaining > 0 else '0') if ov.get('exact') else '--'
    kpis = [
        ('Images scanned', human(ov['all_data']), ''),
        ('Ground animals', human(ov['dogs']), ''),
        ('Downloaded', human(ov['downloaded']), ' ok'),
        ('Remaining', rem, ' hot' if remaining > 0 and ov.get('exact') else ' ok'),
        ('Regions', str(ov['regions']), ''),
        ('Drives', str(ov['drives']), ''),
    ]
    kpi_html = ''.join(
        f'<div class="kpi{cls}"><div class="kpi-label">{lab}</div>'
        f'<div class="kpi-val">{val}</div></div>' for lab, val, cls in kpis)

    cards = ''.join(f'''<div class="rcard">
  <div class="rtop"><span class="rname">{p['region']}</span>
    <span class="rpct">{p['pct']:.0f}%</span></div>
  <div class="bar"><div class="fill" style="width:{min(p['pct'],100):.1f}%;background:{bar_color(p['pct'])}"></div></div>
  <div class="rmeta"><span>{human(p['downloaded'])} / {human(p['dogs'])} ground animals</span>
    <span class="b">{human(p['all_data'])} imgs</span></div>
</div>''' for p in per)

    data = {
        'regions': [p['region'] for p in per][::-1],
        'dogs': [p['dogs'] for p in per][::-1],
    }
    page = (TEMPLATE
            .replace('__KPIS__', kpi_html)
            .replace('__CARDS__', cards)
            .replace('__LOCS__', render_locations(locs))
            .replace('__DATA__', json.dumps(data))
            .replace('__LLMNAV__', LLM_NAV if LLM_PAGE else '')
            .replace('__NOW__', now.strftime('%Y-%m-%d %H:%M'))
            .replace('__CLOCK__', now.strftime('%H:%M'))
            .replace('__EPOCH__', str(int(now.timestamp())))
            .replace('__ACCTCSS__', account_css())
            .replace('__PROG__', f"{ov['pct']:.1f}")
            .replace('__LB_CSS__', LB_CSS)
            .replace('__LB_HTML__', LB_HTML)
            .replace('__LB_JS__', LB_JS)
            .replace('__COPY_JS__', COPY_JS)
            .replace('__MODELS__', render_models())
            .replace('__TRAINING__', render_training())
            .replace('__DRIVES__', render_drives())
            .replace('__STOREPATH__', render_store_path()))
    # A placeholder that survives is not cosmetic: __LB_JS__ left inside the
    # <script> is a syntax error that kills EVERY handler on the page (charts,
    # polling, folds, the sweep control) in one shot. Fail the build instead --
    # build() then never writes index.html, so the last good page stays served.
    missed = sorted(set(re.findall(r'__[A-Z][A-Z0-9_]*__', page)))
    if missed:
        raise RuntimeError('render(): unsubstituted template placeholder(s) '
                           + ', '.join(missed))
    return page


_MAP_LAYERS = {'mod': None, 'tried': False}


def _map_layers():
    """The model-layer builder, imported once and only when a build asks.

    Same contract as _audit()/_datasets(): the atlas's model layers are a
    convenience, so a map_layers.py that is missing or broken must cost this
    server nothing at boot -- the harvest map draws without it, and the two
    chips it feeds fetch a file that simply is not there.
    """
    if not _MAP_LAYERS['tried']:
        _MAP_LAYERS['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import map_layers as _ml
            _MAP_LAYERS['mod'] = _ml
        except Exception:
            _MAP_LAYERS['mod'] = None
    return _MAP_LAYERS['mod']


def build(args):
    """Refresh (optionally) the catalog, snapshot history, write index.html."""
    if not getattr(args, 'no_refresh', False):
        subprocess.run([sys.executable, CATALOG, 'refresh'],
                       cwd=REPO,
                       check=False)
        if getattr(args, 'images', False):
            subprocess.run([sys.executable, CATALOG, 'images'],
                           cwd=REPO,
                           check=False)
    now = datetime.now()
    ov, per = query_metrics(args.db)
    record_history(per, now)
    write_board_stats(per, args.db)
    # The atlas refreshes on its own clock. Its full-parquet scan is too
    # heavy for every hourly build (that is what tied it to --images-every),
    # but its dogs layer is fed by the LIVE sweep -- left to --images-every
    # alone it would fossilize while the sweep adds positives. Cap staleness.
    map_stale = (not os.path.exists(MAP_FILE)
                 or not os.path.exists(MAP_FINE_FILE)
                 or time.time() - os.path.getmtime(MAP_FILE) > 6 * 3600)
    if map_stale or (getattr(args, 'images', False) and not getattr(
            args, 'no_refresh', False)):
        try:
            build_map_points()
        except Exception as e:
            print('map build error:', e)
    # The MODEL layers (gate-kept dogs, leashed vs loose) ride every cycle,
    # not the atlas's 6-hour clock: refresh() signatures on the shard mtimes
    # and answers in ~0.1s when nothing moved, so the interval loop can
    # afford it -- and no page request ever pays for the 32M-row join.
    # Duplicate boxes first: the sidecar both model layers and the explore
    # rollup count through (tools/detect/box_nms.py, NMS IoU 0.7 at count
    # time). A subprocess, because the cold build peaks near 2 GB and this
    # server is long-lived; it answers in well under a second when neither
    # the store nor the gate ledger moved. If it fails, the layers notice the
    # sidecar is not current and publish raw counts that say so.
    nms_py = os.path.join(REPO, 'tools', 'detect', 'box_nms.py')

    def nms_refresh():
        if not os.path.exists(nms_py):
            return False
        try:
            r = subprocess.run([sys.executable, nms_py, 'refresh'], cwd=REPO,
                               capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                print('duplicate-box sidecar not rebuilt:',
                      (r.stderr or r.stdout).strip()[-400:])
                return False
            if 'skipped' not in r.stdout:
                print(r.stdout.strip())
            return True
        except Exception as e:
            print('duplicate-box sidecar error:', e)
            return False

    nms_ok = nms_refresh()
    ml = _map_layers()
    if ml:
        try:
            info = ml.refresh()
            # A shard landing while the sidecar built leaves it stale before
            # the layers read it, and they publish raw for the hour. Once,
            # not in a loop: a store that moves faster than a 4-second
            # rebuild is a sweep, and raw-and-saying-so is right for it.
            if nms_ok and info.get('built') and not info.get('dedup'):
                if nms_refresh():
                    info = ml.refresh()
            # Two of refresh()'s exits are returns, not raises -- no catalog
            # snapshot, and a manifest set with files missing off it (which
            # is what an unmounted drive looks like, and is refused rather
            # than published as a wrong 'unlocated' count). Thrown away here,
            # the layers simply stopped advancing while the page rebuilt
            # around them every hour, and nothing said why. 'signature match'
            # is the normal quiet answer and stays quiet.
            if not info.get('built') and info.get('reason') != 'signature match':
                print('map layers not rebuilt:', info.get('reason'))
        except Exception as e:
            print('map layers refresh error:', e)
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, 'echarts.min.js')
    if os.path.exists(ECHARTS_SRC) and not os.path.exists(dst):
        shutil.copy(ECHARTS_SRC, dst)
    # Atomically, because the server keeps serving through a rebuild: a page
    # fetched mid-write got a truncated script, and a browser that had just
    # loaded the previous script against the new map_points.json threw on
    # every frame. The data files already replace this way; the page did not.
    page = os.path.join(OUT, 'index.html')
    with open(page + '.tmp', 'w') as f:
        f.write(render(ov, per, trend(), now, region_locations(args.db)))
    os.replace(page + '.tmp', page)
    print(f"[{now:%H:%M:%S}] dashboard built · {human(ov['downloaded'])}/"
          f"{human(ov['dogs'])} downloaded ({ov['pct']:.1f}%) · "
          f"{os.path.join(OUT, 'index.html')}")


def serve(args):
    """Build once, serve the dashboard dir, and refresh on an interval."""
    os.makedirs(OUT, exist_ok=True)
    try:
        build(
            argparse.Namespace(db=args.db,
                               no_refresh=args.no_initial_refresh,
                               images=True))
    except Exception as e:
        # A failed FIRST build must not stop the server. The catalog takes an
        # exclusive lock, so any maintenance job holding it (a refresh, an
        # --with-size image scan) made the dashboard refuse to start at all --
        # turning a transient lock into an outage. Serve the last good
        # index.html and let the interval loop rebuild when the lock clears.
        print(f'initial build failed ({e}); serving the existing page',
              file=sys.stderr)
        if not os.path.exists(os.path.join(OUT, 'index.html')):
            raise

    # The gate, before the first request rather than on it. bootstrap() reads
    # the repo-root .env -- the systemd unit passes no Environment= beyond
    # PYTHONUNBUFFERED, so nothing else puts it in front of this process --
    # and turns DASHBOARD_PASSWORD into a row in the accounts store. It never
    # raises: a store that will not open comes back as a sentence, and the
    # gate serves that sentence instead of the harvest. Doing it lazily on
    # the first request would work too, and would charge whoever opened the
    # page a scrypt hash to find out.
    #
    # .env is read here and nowhere earlier on purpose. load_env() never
    # overwrites a variable that is already set, and the only names in this
    # repo's .env are MLY_KEY* and OPENCODE_API_KEY -- none of them a key
    # cfg() reads -- so no config a build already made can change underneath
    # it.
    _g = _auth()
    if _g is None:
        # Not fatal, and deliberately so: this process re-execs itself
        # whenever a source file changes, with nobody watching, so refusing
        # to start over a missing module is an outage we caused ourselves.
        # Every request will be the explanation and none of them will be data.
        print(f'the login gate would not import ({_AUTH["why"]}); the '
              f'dashboard will serve nothing but an explanation',
              file=sys.stderr)
    else:
        _boot = _g.bootstrap()
        if not _boot.get('ok'):
            # The locked state: login page and this sentence, nothing else.
            # It names variables and never values (accounts.ensure_admin's
            # contract), so it is safe in a journal anybody can read.
            print(f'dashboard locked: {_boot.get("detail", "")}',
                  file=sys.stderr)
        elif _boot.get('action') in ('created', 'updated'):
            print(_boot.get('detail', ''), flush=True)

    # A serving process holds the module it imported at startup, and its
    # interval rebuild REGENERATES index.html from that copy. So editing this
    # file and rebuilding by hand looked fine, and then an hour later the page
    # silently reverted to the old one -- the map came back upside down with
    # controls that had been added since simply missing. Whoever edits the
    # source is not necessarily watching the server, so the server checks.
    # Not only this file. The pages this process serves also come out of
    # audit.py, datasets.py and llm_page.py, imported once and held -- so an
    # edit to a sibling sat invisible behind a healthy-looking server until
    # somebody restarted it by hand, which is the same failure this watcher
    # exists to close.
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    _watched = {os.path.abspath(__file__)}
    # auth.py and accounts.py are on the list for the reason everything else
    # is -- this process holds the copy it imported -- and for one of their
    # own: an edit to the gate that sits invisible behind a healthy-looking
    # server is a lock somebody believes they changed and did not.
    for _m in ('audit.py', 'datasets.py', 'llm_page.py', 'auth.py',
               'accounts.py', 'annotate_page.py', 'duel_page.py',
               'annotations_export.py', 'sweep_export.py'):
        _q = os.path.join(_src_dir, _m)
        if os.path.exists(_q):
            _watched.add(_q)
    # fn_audit.py too, though it is not a page: it owns the audit's paths,
    # generations and pool identity, and this process imports it at boot. An
    # edit to it alone sat behind the running copy -- which, once paths()
    # took a generation, is an old paths() answering a new audit.py.
    _q = os.path.join(os.path.dirname(_src_dir), 'detect', 'fn_audit.py')
    if os.path.exists(_q):
        _watched.add(_q)
    _src_mtimes = {q: os.path.getmtime(q) for q in _watched}

    def _reexec_if_stale():
        """Restart in place when any served source file changes underneath us."""
        for q, was in _src_mtimes.items():
            try:
                if os.path.getmtime(q) == was:
                    continue
                with open(q) as fh:
                    body = fh.read()
                compile(body, q, 'exec')  # never exec into a half-written file
            except (OSError, SyntaxError) as e:
                print(f'{os.path.basename(q)} changed but will not load ({e}); '
                      f'staying on the running copy', file=sys.stderr)
                return
            print(f'{os.path.basename(q)} changed on disk -- restarting to '
                  f'serve it', flush=True)
            os.execv(sys.executable, [sys.executable] + sys.argv)

    def loop():
        cyc = 1
        while True:
            time.sleep(args.interval)
            _reexec_if_stale()
            try:
                sw = _sweep_export()
                if sw is not None:
                    sw.kick()
            except Exception as e:        # noqa: BLE001 - never the loop
                print('sweep export kick failed: %s' % (e,), file=sys.stderr)
            _do_build(
                argparse.Namespace(db=args.db,
                                   no_refresh=False,
                                   images=(cyc % args.images_every == 0)))
            cyc += 1

    # The country index gets its OWN cadence, not the hourly build's. At sweep
    # rate the 3000-crop pool turns over about every 4 minutes, so an hourly
    # index described a queue that no longer existed: measured on the running
    # server, every one of 50 returned crops had no country at all. An
    # incremental rebuild costs ~1.7s, so this was never a cost trade -- just
    # the wrong number.
    def country_loop():
        while True:
            refresh_countries()
            time.sleep(COUNTRY_REFRESH)

    threading.Thread(target=country_loop, daemon=True).start()

    # The Explore index is a different animal again: a 160-second pass over
    # 32M harvest coordinates, a hive-partitioned store and two ledgers, which
    # peaks at several GB. So it runs as a SUBPROCESS -- the memory goes back
    # to the operating system when it exits, instead of sitting in a server
    # that stays up for weeks -- and it asks the builder whether the file is
    # stale rather than deciding here, so one definition of stale serves the
    # command line and the loop alike.
    def explore_loop():
        script = os.path.join(REPO, 'tools', 'dashboard', 'explore_index.py')
        while True:
            if os.path.exists(script):
                try:
                    _reap()               # the loop runs for weeks
                    log = open(os.path.join(REPO, 'data',
                                            'explore_index.log'), 'a')
                    _SPAWNED.append(subprocess.Popen(
                        [sys.executable, script, '--top', '0',
                         '--stale-after', str(EXPLORE_REFRESH)],
                        cwd=REPO, stdout=log, stderr=log,
                        stdin=subprocess.DEVNULL, start_new_session=True))
                except Exception as e:    # noqa: BLE001 - a page, not the gate
                    sys.stderr.write('explore index refresh failed: %s\n' % (e,))
            time.sleep(EXPLORE_CHECK)

    threading.Thread(target=explore_loop, daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()
    BoardHandler.db = args.db
    handler = functools.partial(BoardHandler, directory=OUT)
    # --host takes a comma-separated list, because the two addresses anyone
    # actually wants -- the Tailscale IP for the phone and 127.0.0.1 for the
    # machine itself -- are one socket each, and binding 0.0.0.0 to get both
    # would also hand the unauthenticated review queue to the whole LAN. One
    # server per address, sharing the handler and everything behind it.
    hosts = [h.strip() for h in args.host.split(',') if h.strip()]
    servers = []
    for h in hosts:
        try:
            servers.append(ThreadingHTTPServer((h, args.port), handler))
        except OSError as e:
            # a machine whose Tailscale is down still gets its localhost
            print(f'cannot bind {h}:{args.port} ({e}); continuing without it',
                  file=sys.stderr)
    if not servers:
        raise SystemExit(f'none of {", ".join(hosts)} could be bound')
    for srv in servers:
        print(f"serving dashboard on http://{srv.server_address[0]}:"
              f"{args.port}/ (refresh every {args.interval // 60} min)")
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        for srv in servers:
            srv.shutdown()


_TRAIN = {'mod': None, 'tried': False}
_JOBS = {'mod': None, 'tried': False}


_EXPLORE = {'tried': False, 'mod': None}
_ANNOTATE = {'tried': False, 'mod': None}
_DUEL = {'tried': False, 'mod': None}
_EXPORT = {'tried': False, 'mod': None}
_SWEEP_EXPORT = {'tried': False, 'mod': None}


def _train_page():
    """The training page, imported once and only when asked for."""
    if not _TRAIN['tried']:
        _TRAIN['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import train_page as _t
            _TRAIN['mod'] = _t
        except Exception:                 # noqa: BLE001 - a page, not the gate
            _TRAIN['mod'] = None
    return _TRAIN['mod']


def _explore_page():
    """The Explore page, imported once and only when asked for.

    Same shape as _train_page(): the module pulls duckdb, geopandas and PIL in
    on demand, and a dashboard that cannot import one of those must still
    serve every other page rather than fail at startup.
    """
    if not _EXPLORE['tried']:
        _EXPLORE['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import explore_page as _e
            _EXPLORE['mod'] = _e
        except Exception as e:            # noqa: BLE001 - a page, not the gate
            sys.stderr.write('explore page unavailable: %s\n' % (e,))
            _EXPLORE['mod'] = None
    return _EXPLORE['mod']


def _annotate_page():
    """The Annotate page, imported once and only when asked for -- a
    dashboard that cannot import it (PIL missing) still serves the rest."""
    if not _ANNOTATE['tried']:
        _ANNOTATE['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import annotate_page as _a
            _ANNOTATE['mod'] = _a
        except Exception as e:            # noqa: BLE001 - a page, not the gate
            sys.stderr.write('annotate page unavailable: %s\n' % (e,))
            _ANNOTATE['mod'] = None
    return _ANNOTATE['mod']


def _duel_page():
    """The Duel page, imported once and only when asked for -- a dashboard
    that cannot import it still serves the rest. duel_page.py never imports
    this module: the review-set directory is resolved here and passed in."""
    if not _DUEL['tried']:
        _DUEL['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import duel_page as _d
            _DUEL['mod'] = _d
        except Exception as e:            # noqa: BLE001 - a page, not the gate
            sys.stderr.write('duel page unavailable: %s\n' % (e,))
            _DUEL['mod'] = None
    return _DUEL['mod']


def _export_page():
    """The Export page (annotations_export.py), imported once and only when
    asked for -- a dashboard that cannot import it still serves the rest."""
    if not _EXPORT['tried']:
        _EXPORT['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import annotations_export as _x
            _EXPORT['mod'] = _x
        except Exception as e:            # noqa: BLE001 - a page, not the gate
            sys.stderr.write('export page unavailable: %s\n' % (e,))
            _EXPORT['mod'] = None
    return _EXPORT['mod']


def _sweep_export():
    """The Export page's model section (sweep_export.py), imported once and
    only when asked for. None when it will not import: the page then says the
    model results are unavailable and the human labels still export."""
    if not _SWEEP_EXPORT['tried']:
        _SWEEP_EXPORT['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import sweep_export as _s
            _SWEEP_EXPORT['mod'] = _s
        except Exception as e:            # noqa: BLE001 - a page, not the gate
            sys.stderr.write('sweep export unavailable: %s\n' % (e,))
            _SWEEP_EXPORT['mod'] = None
    return _SWEEP_EXPORT['mod']


def _jobs():
    """The job runner. Separate from the page above because the dashboard
    reads job state on routes the page does not serve."""
    if not _JOBS['tried']:
        _JOBS['tried'] = True
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'dashboard'))
            import jobs as _j
            _JOBS['mod'] = _j
        except Exception:                 # noqa: BLE001
            _JOBS['mod'] = None
    return _JOBS['mod']


def train_python():
    """The interpreter that has ultralytics -- the training environment.

    Its own config key so it can be moved without moving the one the gate
    uses to score crops, and it falls back to that one because on this
    machine they are the same environment.
    """
    return (cfg('train_python', env='TRAIN_PYTHON')
            or cfg('dogbin_python', env='DOGBIN_PYTHON')
            or sys.executable)


def build_python():
    """The interpreter that has duckdb -- which is this one, since the
    dashboard cannot start without it."""
    return cfg('build_python', env='BUILD_PYTHON') or sys.executable


# ── the three module-level helpers the training routes lean on ─────────────
# Outside the handler because they are the whole of what those routes DO, and
# a route is easier to trust when its body is a call and a reply.

_TRAIN_PARAMS = {}


def _train_params(family, ttl=90.0):
    """The parameter form, from the training environment.

    Read by running train_model.py --show-defaults over there: this process
    has no ultralytics and should not need one to draw a field. Memoed for a
    minute and a half because the page asks on every model switch and the
    answer only moves when somebody finishes a run.
    """
    if family not in ('dogdet', 'dogbin', 'leash'):
        return {'error': 'no such model'}
    got = _TRAIN_PARAMS.get(family)
    if got and time.time() - got[0] < ttl:
        return got[1]
    out = subprocess.run(
        [train_python(), os.path.join(REPO, 'tools', 'detect',
                                      'train_model.py'),
         '--family', family, '--show-defaults'],
        capture_output=True, text=True, timeout=180)
    if out.returncode != 0:
        return {'error': 'could not read the parameters: %s'
                         % ((out.stderr or '').strip()[-300:],)}
    try:
        doc = json.loads(out.stdout)
    except ValueError:
        return {'error': 'the training environment did not answer with JSON'}
    _TRAIN_PARAMS[family] = (time.time(), doc)
    return doc


def _train_build(j, family, who):
    """Submit a dataset build. The argv is what a terminal would run."""
    if family not in ('dogdet', 'dogbin', 'leash'):
        return {'error': 'no such model'}
    py = build_python()
    argv = [py, os.path.join(REPO, 'tools', 'detect', 'build_dataset.py'),
            '--family', family, '--by', str(who or ''),
            '--duckdb-python', py, '--crop-python', train_python()]
    got = j.submit('build', argv, lane='build',
                   label='%s dataset' % (family,), by=who,
                   meta={'family': family})
    if not got['ok']:
        return {'error': got['message']}
    return {'ok': True, 'job': {'id': got['job']['id']}}


def _train_resume(j, data, who):
    """Continue a run that was stopped, in the directory it already has."""
    family = data.get('family')
    if family not in ('dogdet', 'dogbin', 'leash'):
        return {'error': 'no such model'}
    name = str(data.get('run') or '')
    if not name or '/' in name or name.startswith('.'):
        return {'error': 'that is not a run'}
    t = _train_page()
    tm = getattr(t, 'tm', None) if t is not None else None
    if tm is None:
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
            import train_model as tm
        except Exception as e:            # noqa: BLE001 - a page, not a tool
            return {'error': 'the trainer would not load: %s' % (e,)}
    # A ViT run is refused for what it IS, before the generic refusal below,
    # whose "no weights/last.pt" is true of it and explains nothing.
    why = getattr(t, 'resume_refusal', None) if t is not None else None
    why = why(family, name) if why else None
    if why:
        return {'error': why}
    # Refuse here rather than letting a doomed job be recorded: a run with no
    # weights/last.pt beside its args.yaml has nothing to continue from.
    if not tm.resumable(family, name):
        return {'error': '%s cannot be resumed -- it has no weights/last.pt '
                         'beside its args.yaml' % (name,)}
    # ...and the dataset it will read is locked for as long as it runs, the
    # same way a fresh run's is. Without this the delete button would happily
    # remove the dataset out from under it -- and ultralytics answers a
    # missing dataset by quietly substituting its own.
    dataset = ''
    # run_dir, not runs_root: the leash family's runs_root() is the ViT
    # trainer's while that is its promoted trainer, and a YOLO leash run
    # looked for there read as no dataset at all -- an unlocked one
    run_dir = getattr(tm, 'run_dir', None)
    run_dir = (run_dir(family, name) if run_dir else None) or \
        os.path.join(tm.runs_root(family), name)
    data = tm.recorded_data(run_dir)
    if data:
        dataset = os.path.basename(os.path.dirname(data)) \
            if data.endswith('.yaml') else os.path.basename(data)
    argv = [train_python(),
            os.path.join(REPO, 'tools', 'detect', 'train_model.py'),
            '--family', family, '--resume', name, '--by', str(who or '')]
    got = j.submit('train', argv, lane='train',
                   label='resuming %s' % (name,), by=who,
                   meta={'family': family, 'run': name, 'resumed': True,
                         'dataset': dataset})
    if not got['ok']:
        return {'error': got['message']}
    return {'ok': True, 'job': {'id': got['job']['id']}}


def _train_dataset_delete(j, dataset):
    """Delete a built dataset. Gigabytes, so the rails live in the builder.

    Whatever any job is reading right now is off limits, and the jobs are the
    only thing out here that knows that: a build writing a dataset and a run
    training on one both name it in their record.
    """
    t = _train_page()
    bd = getattr(t, 'bd', None) if t is not None else None
    if bd is None:
        return {'error': 'the training tools would not load'}
    busy = []
    for lane in j.LANES:
        held = j.lane_holder(lane)
        if not held:
            continue
        meta = held.get('meta') or {}
        for key in ('dataset', 'out'):
            if meta.get(key):
                busy.append(os.path.basename(str(meta[key])))
    # ...and a build records only which model it is building, because the
    # name is generated inside it. While that lane is busy, an unfinished
    # dataset is as likely to be the one being written as one left behind.
    if j.lane_holder('build'):
        for row in bd.catalogue():
            if row['id'] == str(dataset or '') and row.get('unfinished'):
                return {'error': 'a build is running, and %s has no bundle '
                                 'yet -- wait for the build to finish or '
                                 'stop it' % (dataset,)}
    got = bd.remove(str(dataset or ''), in_use=busy)
    if not got['ok']:
        return {'error': got['message']}
    return {'ok': True, 'freed': got.get('freed'), 'dataset': str(dataset)}


def _train_start(j, data, who):
    """Submit a training run.

    THE PARAMETERS ARE NOT VALIDATED HERE. They are handed over as JSON and
    checked by train_model.py against ultralytics' own table, in the
    environment that has ultralytics -- one place that can answer whether a
    key is real, rather than a second list here that would drift from it. A
    bad key fails the job in a second with a line saying which key.
    """
    family = data.get('family')
    if family not in ('dogdet', 'dogbin', 'leash'):
        return {'error': 'no such model'}
    dataset = str(data.get('dataset') or '')
    if not dataset or '/' in dataset or dataset.startswith('.'):
        return {'error': 'that is not a dataset built here'}
    params = data.get('params') or {}
    if not isinstance(params, dict):
        return {'error': 'the parameters must be an object'}
    # The size selector. A bare architecture name, matched here against the
    # one shape ultralytics weights have, because this string becomes a
    # command-line argument: yolo26x.pt, yolo11s-cls.pt and nothing else.
    # A PATH CANNOT BE CHOSEN FROM THIS PAGE, and the parameter box is not a
    # way round that: the launcher refuses model= and weights= there, and
    # refuses a pretrained= that is not true/false. Sending no name at all is
    # the default start, which train_model decides -- the promoted detector
    # checkpoint for the detector, the base architecture for a classifier --
    # and a path beyond that is for the command line's --weights.
    # Checked with the other input checks, so a bad name is refused as a bad
    # name rather than hiding behind whichever check happens to run first.
    size = str(data.get('weights') or '')
    if size and not re.fullmatch(r'yolo\d{1,2}[nsmlx](-cls)?\.pt', size):
        return {'error': 'that is not a starting-weights name this page '
                         'offers'}
    # The dataset has to exist, and be this model's, BEFORE a job is recorded.
    # Left to the launcher the answer was the same, one second later, as a
    # failed job on the page that somebody then has to read and clear.
    t = _train_page()
    tm = getattr(t, 'tm', None) if t is not None else None
    if tm is None:
        try:
            sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))
            import train_model as tm
        except Exception as e:            # noqa: BLE001 - a page, not a tool
            return {'error': 'the trainer would not load: %s' % (e,)}
    # WHICH TRAINER THE FORM WAS DRAWN FOR. The leash form is the ViT one now,
    # and a tab drawn before that sends the YOLO form's edits -- epochs=200
    # is a valid ViT key too, and quietly became a 200-epoch schedule stopped
    # at 4. The page sends the trainer its form came from; a form that says
    # none (older than this check) is only trusted for a YOLO family. Then
    # what the ViT launcher would refuse a second later is refused here,
    # before a job is recorded: a size pill, and a vit_python that is not
    # there.
    try:
        trainer = tm.trainer_of(family) if hasattr(tm, 'trainer_of') \
            else 'yolo'
        sent = str(data.get('trainer') or '')
        if sent != trainer and (sent or trainer != 'yolo'):
            return {'error': 'this form is out of date (it was drawn for the '
                             '%s trainer, and %s trains with the %s one) -- '
                             'reload the page' % (sent or 'yolo', family,
                                                  trainer)}
        if trainer == 'vit':
            if size:
                return {'error': '--weights is not taken by the ViT trainer: '
                                 'it always starts from the DINOv3 base '
                                 'model -- reload the page'}
            tm.vit_python()
        tm.find_dataset(family, dataset)
    except SystemExit as e:
        return {'error': str(e)}
    # THE RUN IS NAMED HERE, not by the launcher, so the job knows from the
    # start which directory it is producing. Left to the launcher, the only
    # place the run's name ever appeared was a line in the log -- and a
    # finished run then reported as 'done, exit 0' with no way to reach its
    # score, its weights, or itself.
    # to the second: a run refused because a name from the same minute is
    # already taken is a confusing way to lose a click
    name = '%s_%s' % (dataset, time.strftime('%Y%m%d-%H%M%S'))
    argv = [train_python(),
            os.path.join(REPO, 'tools', 'detect', 'train_model.py'),
            '--family', family, '--dataset', dataset,
            '--name', name, '--by', str(who or '')]
    if size:
        argv += ['--weights', size]
    if params:
        argv += ['--params-json', json.dumps(params, sort_keys=True)]
    got = j.submit('train', argv, lane='train',
                   label='%s on %s' % (family, dataset), by=who,
                   meta={'family': family, 'dataset': dataset,
                         'run': name, 'params': params,
                         'weights': size or None})
    if not got['ok']:
        return {'error': got['message']}
    return {'ok': True, 'job': {'id': got['job']['id']}}


def account_css():
    """The identity strip's stylesheet, from the module that owns the strip.

    A constant here was a SECOND spelling of rules auth.py also needed for its
    own Accounts page, and the two drifted into a sign-out that was a bordered
    button on five pages and an underlined link on the sixth. There is one
    now, in auth.py, and every page that renders a header asks for it.

    Empty when the gate will not load -- there is no session to describe, and
    the pages that splice this in are all behind the gate anyway.
    """
    g = _auth()
    return '' if g is None else g.IDENTITY_CSS


_ADM_OPEN, _ADM_CLOSE = b'<!--ADM-->', b'<!--/ADM-->'


def _strip_admin(body):
    """The operator's controls, removed from a member's copy of the page.

    Sentinel comments rather than a parse, the same trade _splice makes: the
    template nests too much for a regex over tags, and the sentinels are
    written where the buttons are, so a control added next month is one pair
    of comments away from behaving.
    """
    while True:
        a = body.find(_ADM_OPEN)
        if a < 0:
            return body
        b = body.find(_ADM_CLOSE, a)
        if b < 0:
            return body
        body = body[:a] + body[b + len(_ADM_CLOSE):]


def render_datasets_nav(session):
    """The way to the datasets page, for the action row.

    Admins only, for the reason /train is: /datasets walks the training tree,
    names every root by absolute path, and hands out every image on the box,
    so it answers a member with the same empty 404 an address that does not
    exist gets. The link was left in the template when that gate went in,
    which put a dead one in front of every annotator on the front page.
    """
    g = _auth()
    if not session or g is None or \
            not g.accounts.is_admin(session.get('role')):
        return ''
    return ('<a class="hnav" href="/datasets" title="Every dataset the '
            'logged runs trained on \u2014 open one and look inside">'
            '<span class="hnf">&#9638;</span>Datasets</a>')


def render_train_nav(session):
    """The way to the training page, for the action row.

    Admins only, and drawn for nobody else -- /train answers a member with the
    same empty 404 an address that does not exist gets, and a link that 404s
    for half the people who can see it undoes that in the header.
    """
    g = _auth()
    if not session or g is None or \
            not g.accounts.is_admin(session.get('role')):
        return ''
    return ('<a class="hnav" href="/train" title="Build a dataset from the '
            'annotations, and train on it">'
            '<span class="hnf">&#9881;</span>Train</a>')


def render_explore_nav(session):
    """The way to the Explore page, for the action row.

    Everyone with a session, unlike Datasets and Train: it starts nothing and
    names no path on this machine. An annotator judging crops in one country
    has the same reason to look at what is in it as anybody else.
    """
    if not session:
        return ''
    return ('<a class="hnav" href="/explore" title="Every layer of the data, '
            'one country at a time \u2014 images, frames, boxes, dogs, '
            'leashes">'
            '<span class="hnf">&#9673;</span>Explore</a>')


def render_annotate_nav(session):
    """The way to the Annotate page, for the action row. Everyone with a
    session, like Explore: drawing the dogs in a frame is annotating."""
    if not session:
        return ''
    return ('<a class="hnav" href="/annotate" title="Box every dog in a '
            'whole frame \u2014 the ones the detector missed">'
            '<span class="hnf">&#9635;</span>Annotate</a>')


def render_duel_nav(session):
    """The way to the Duel page, for the action row. Everyone with a
    session, like Annotate: saying whether a box holds a dog is annotating."""
    if not session:
        return ''
    return ('<a class="hnav" href="/duel" title="Two detectors disagree '
            '\u2014 say, blind, whether each box holds a dog">'
            '<span class="hnf">&#9878;</span>Duel</a>')


def render_export_nav(session):
    """The way to the Export page, for the action row. Everyone with a
    session (user decision, 2026-12-02), like Annotate and Duel."""
    if not session:
        return ''
    return ('<a class="hnav" href="/export" title="Download every label '
            'people gave here, as CSV">'
            '<span class="hnf">&#8615;</span>Export</a>')


def render_account_nav(session):
    """The admin's way to the Accounts page, for the action row.

    Split from the identity strip below because the two are different kinds of
    thing standing in one place. Accounts is somewhere to GO, and belongs
    beside Datasets; who is reading and the way out are CONTEXT, and belong
    beside the title. Rendering them together put a person's name in the
    middle of a row of controls, which is what made that row read as seven
    equal things instead of two doing something and the rest reporting.
    """
    g = _auth()
    if not session or g is None or \
            not g.accounts.is_admin(session.get('role')):
        return ''
    return ('<a class="hnav" href="/admin" title="Invite someone, '
            'or retire an account">'
            '<span class="hnf">&#9781;</span>Accounts</a>')


def render_account(session):
    """The header's account strip: who is reading, and the way back out.

    Spliced into the page per request rather than built into it, the way the
    training section is, and for the same reason: index.html is written on an
    interval and this is the one thing on it that is not the same for
    everybody. A build-time render would show whoever rebuilt it last.

    The markup itself is auth.py's. LOGOUT_PATH, CSRF_FIELD and the session
    are all that strip is made of, and all three are that module's -- so a
    copy here was a form posting nowhere, or a token under a name nothing
    reads, on the day auth.py renamed one. Both of those fail as "the button
    did nothing", which is the failure the strip exists to prevent.

    Nothing is drawn for a signed-out reader, who cannot reach this page at
    all; the empty string keeps the sentinels in place for the next request.
    """
    g = _auth()
    if g is None:
        return ''      # no gate, so no session and nothing to sign out of
    return g.identity_html(session)


# ── delegated work ──────────────────────────────────────────────────────────
# accounts.py holds the TARGET -- who, how many, on which surface, from when.
# The LEDGERS hold what has actually been done. Nothing caches a progress
# number anywhere, and that is the whole design: a stored count is a second
# answer to a question the annotations already answer, and it goes wrong
# quietly the first time somebody undoes a verdict. Counting costs two small
# jsonl reads, which is nothing beside being wrong.
#
# WHAT COUNTS AS ONE. A crop judged dog-or-not is one annotation on the review
# surface. The leash call that may follow on the same crop is a second axis on
# the same picture, not a second piece of work, so it does not count again --
# 'five hundred crops' would otherwise be met by two hundred and fifty. The
# 'leash' surface is the leash AUDIT sheet, which is its own pile.

# One ledger read serves a whole roster. Progress is counted per ROW, and a
# roster is one row per target -- so twenty targets re-read the same three
# ledgers twenty times. The memo is held for the length of one call by
# _counting() and dropped after, because a cache that outlives the request is
# a count that goes stale the moment somebody judges a crop.
_COUNT_MEMO = threading.local()


@contextlib.contextmanager
def _counting():
    """Read each ledger at most once for everything counted inside."""
    outer = getattr(_COUNT_MEMO, 'cache', None)
    if outer is not None:
        yield                              # already inside one; keep its memo
        return
    _COUNT_MEMO.cache = {}
    try:
        yield
    finally:
        _COUNT_MEMO.cache = None


def _memo(key, make):
    cache = getattr(_COUNT_MEMO, 'cache', None)
    if cache is None:
        return make()
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _done_review(user, since, until=None):
    """Dog/not-dog verdicts this person left on the review queue since then."""
    items, _ = _memo('review', _review_verdicts)
    return sum(1 for it in items
               if it[AUTHOR_FIELD] == user
               and it['flagged_at'] >= since
               and (until is None or it['flagged_at'] < until))


def _audit_refusals(a):
    """The exception classes an audit read answers 409 for: fn_audit's
    GenError and audit.py's Refused. Looked up with getattr, so a moment of
    an install in which one module is still the old one (without them) is
    an ordinary error reply rather than an AttributeError inside the except
    clause."""
    return tuple(c for c in (getattr(_fn_audit, 'GenError', None),
                             getattr(a, 'Refused', None))
                 if isinstance(c, type))


def _done_audit(user, stage, since, until=None):
    """Answers this person gave on one audit sheet since then -- over EVERY
    generation of it (fn_audit.audit_gens).

    read_verdicts() is the one reader of those ledgers: it collapses a crop
    answered twice to its latest answer, drops the withdrawals, and resolves
    the legacy author -- so counting its output counts verdicts rather than
    lines, which is what somebody is being asked for five hundred of.

    Summed across generations because each generation's audit is its own
    ledger, so a verdict sits in exactly one of them: a target set before the
    switch to gen 2 keeps counting what was done on gen 1, and nothing is
    counted twice. A ledger that cannot be read (or holds a row of another
    generation, which read_verdicts raises on) counts nothing rather than
    taking the work strip down with it.
    """
    def gens():
        try:
            return _fn_audit.audit_gens(stage)
        except Exception:
            return [1]
    n = 0
    for g in _memo('audit:' + str(stage) + ':gens', gens):
        def read(g=g):
            try:
                return _fn_audit.read_verdicts(stage=stage, gen=g)
            except Exception:
                return []
        rows = _memo(f'audit:{stage}:g{g}', read)
        for v in rows:
            if not _fn_audit.verdict_of(v.get('verdict'), stage):
                continue
            if v.get(AUTHOR_FIELD) != user:
                continue
            ts = int(v.get('ts') or 0)
            if ts >= since and (until is None or ts < until):
                n += 1
    return n


def done_by(user, surface='any', since=0, until=None):
    """How many annotations this person has left, on one surface or all."""
    user = str(user or '')
    if not user:
        return 0
    since = int(since or 0)
    if surface == 'review':
        return _done_review(user, since, until)
    if surface in _fn_audit.STAGES:
        return _done_audit(user, surface, since, until)
    return (_done_review(user, since, until)
            + sum(_done_audit(user, s, since, until)
                  for s in _fn_audit.STAGES))


def assignment_progress(row, now=None, mark_done=True):
    """One target, with how far along it is -- and stamped when it is met.

    The stamp is what makes "reached it on the 14th" survive an annotation
    being undone afterwards. Reached is something that HAPPENED; a bar that
    slid back under the line and un-finished somebody's week would be the
    scoreboard arguing with them.

    mark_done=False for a read that must not write -- the admin roster, which
    lists everybody and has no business completing anything as a side effect
    of being looked at.
    """
    if not row:
        return None
    ts = int(time.time() if now is None else now)
    done = done_by(row.get('username'), row.get('surface'),
                   row.get('start_at') or 0)
    target = int(row.get('target') or 0)
    out = dict(row)
    if (mark_done and done >= target > 0 and not row.get('done_at')
            and not row.get('cancelled_at')):
        g, db = _accounts(), _accounts_db()
        # NO STORE, NO STAMP. The path is the one the GATE is using, and
        # passing None instead falls through to the DEFAULT accounts.db --
        # so a request served while the gate could not name its own store
        # would write to the live file, and with a colliding row id it would
        # finish the wrong person's target. A count that cannot be recorded
        # is still a count; it is reported and simply not written down.
        if g is not None and db:
            try:
                fresh = g.complete_assignment(row['id'], now=ts, path=db)
                if fresh:
                    out = dict(fresh)
            except Exception:
                pass                       # a count is not worth a 500
    out['done'] = done
    out['left'] = max(0, target - done)
    # A MET TARGET READS AS MET, stamped or not. The stamp records WHEN it
    # was reached and is only written by the reader's own page; the roster is
    # a pure read, so without this an admin sees a full green bar beside the
    # word "open" until that person next opens a judging page -- the table
    # arguing with the bar in the same row.
    if done >= target > 0 and out.get('state') in ('open', 'overdue'):
        out['state'] = 'done'
    # THE DAY, not the instant. due_at is the midnight AFTER the last day
    # somebody has, so printing it raw names the morning after the deadline
    # -- the same off-by-a-day the annotated-date window is built to avoid.
    out['due_txt'] = (time.strftime('%d %b', time.localtime(row['due_at'] - 1))
                      if row.get('due_at') else '')
    # Rounded DOWN and capped just under the line, so 499 of 500 cannot read
    # as 100% on a bar somebody is being measured against.
    out['pct'] = (0 if target <= 0 else
                  100 if done >= target else
                  min(99, int(done * 100 // target)))
    return out


# A target that has just been met stays on screen for a week. Dropping the
# strip the instant somebody reaches 500 takes the one moment the whole thing
# was for and shows them an empty space instead.
ASSIGN_DONE_LINGER_S = 7 * 86400


def assignments_for(session, now=None):
    """The targets whoever is reading should see: open, and just finished.

    Cancelled ones never appear. Work called off is the admin's answer to
    "is this still wanted", and a bar for it would go on asking.
    """
    g = _accounts()
    if g is None or not session or not session.get('username'):
        return []
    ts = int(time.time() if now is None else now)
    try:
        rows = g.list_assignments(who=session['username'], now=now,
                                  path=_accounts_db())
    except Exception:
        return []
    keep = [r for r in rows
            if not r.get('cancelled_at')
            and (not r.get('done_at')
                 or ts - r['done_at'] <= ASSIGN_DONE_LINGER_S)]
    with _counting():
        return [p for p in (assignment_progress(r, now=now) for r in keep)
                if p]


def assignment_roster(now=None, open_only=False):
    """Every target anybody holds, with progress. For an admin only.

    A pure read: nothing here completes an assignment, because a roster that
    stamped rows as it rendered would make "an admin looked at the page" part
    of when somebody finished.
    """
    g = _accounts()
    if g is None:
        return []
    try:
        rows = g.list_assignments(open_only=open_only, now=now,
                                  path=_accounts_db())
    except Exception:
        return []
    with _counting():
        return [p for p in (assignment_progress(r, now=now, mark_done=False)
                            for r in rows) if p]


def _accounts():
    """The account store, through the gate that already imports it."""
    g = _auth()
    return None if g is None else getattr(g, 'accounts', None)


def _accounts_db():
    """The file the gate is using, so a test store is not written past."""
    g = _auth()
    if g is None:
        return None
    try:
        return g._state()['db']
    except Exception:
        return None


def account_strip(session):
    """The account strip AND the CSS it needs, for a page dashboard.py does not
    render.

    /audit/review, /audit/gate, /audit/leash and /datasets are built by audit.py
    and datasets.py, which carry none of the header's stylesheet -- so the strip
    that render_account() splices into the front page arrived on those pages as
    unstyled text, and the only way out of a session was to go back to / first.
    An annotator lives on those pages; the way out belongs where the reader is.

    Returns (css, html). Both are empty for a signed-out reader, who cannot
    reach those pages anyway.
    """
    body = render_account(session)
    if not body:
        return '', ''
    return account_css(), body


def passwd(args):
    """Print a password hash to paste into .env. Writes nothing, anywhere.

    The dashboard admin's credential can be given two ways: DASHBOARD_PASSWORD,
    which is the password itself, or DASHBOARD_PASSWORD_HASH, which is this.
    The hash is the better one on a shared box -- .env is read by every tool
    in this repo and backed up with the rest of it, and a hash that leaks is
    an offline attack against scrypt rather than a login.

    It does not touch .env. Editing somebody's .env from a script is how a
    hundred Mapillary keys get rewritten by a bug in the parser, and the one
    line this produces is a line they can paste. It does not touch the
    accounts store either: nothing here needs to exist yet, so this works on
    a fresh clone before the first serve.

    The password is typed, twice, and never echoed and never read from argv --
    a command line is in /proc for every account on the machine to read.
    """
    g = _auth()
    if g is None:
        raise SystemExit(f'the gate would not import ({_AUTH["why"]}); check '
                         f'tools/dashboard/auth.py and accounts.py')
    acc = g.accounts          # auth.py's own import of the store module
    first = getpass.getpass('password: ')
    again = getpass.getpass('again: ')
    if first != again:
        raise SystemExit('the two entries did not match; nothing was printed')
    try:
        acc.check_password(first)
    except acc.AccountError as e:
        raise SystemExit(f'refused: {e.message}')
    # The guidance goes to stderr so that stdout is exactly the line to paste
    # and a redirect of it carries nothing else.
    print(f'paste this into {os.path.join(REPO, ".env")} '
          f'(and set {acc.ENV_USER} beside it to change the name from '
          f'"{acc.DEFAULT_ADMIN}"), then restart the dashboard:',
          file=sys.stderr)
    print(f'{acc.ENV_PASSWORD_HASH}={acc.hash_password(first)}')
    return 0


def main():
    """Parse the CLI and dispatch to build / serve."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--db',
                   default='data/catalog.duckdb',
                   help='Catalog DuckDB file (default: data/catalog.duckdb).')
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build',
                       help='Refresh + regenerate the dashboard once.')
    b.add_argument('--no-refresh',
                   action='store_true',
                   help='Use the existing catalog (skip the drive scan).')
    b.add_argument('--images',
                   action='store_true',
                   help='Also re-scan downloaded jpg counts (slow).')
    b.set_defaults(func=build)

    s = sub.add_parser('serve', help='Serve + auto-refresh on an interval.')
    s.add_argument('--host',
                   default='0.0.0.0',
                   help='Bind address, or a comma-separated list of them '
                        '(e.g. a Tailscale IP plus 127.0.0.1). '
                        'Default 0.0.0.0.')
    s.add_argument('--port', type=int, default=8050)
    s.add_argument('--interval',
                   type=int,
                   default=3600,
                   help='Seconds between refreshes (default 3600 = hourly).')
    s.add_argument('--images-every',
                   type=int,
                   default=1,
                   help='Re-scan jpg counts every N cycles (default 1; the '
                   'scan is incremental, so hourly is cheap).')
    s.add_argument('--no-initial-refresh',
                   action='store_true',
                   help='Skip the catalog scan on the very first build.')
    s.set_defaults(func=serve)

    w = sub.add_parser('passwd',
                       help='Hash a typed password for .env (prints one '
                            'line; writes nothing).')
    w.set_defaults(func=passwd)

    args = p.parse_args()
    try:
        args.func(args)
    except CatalogMissing as e:
        sys.exit(str(e))


# ── shared lightbox ─────────────────────────────────────────────────────────
# The full frame with the detection box ALREADY BAKED IN by PreviewWriter —
# nothing is drawn client-side, there is no canvas here. Both the dashboard's
# live grid and the /review page mount the same markup, CSS and component, so
# the overlay can only ever look and behave one way.
LB_CSS = """
/* above the sticky header (20) and the toast (9) -- not tied with either */
.lb{position:fixed;inset:0;z-index:60;background:rgba(0,0,0,.85);
  display:flex;align-items:center;justify-content:center;flex-direction:column;gap:12px;padding:24px}
.lb[hidden]{display:none}
.lb img{max-width:92vw;max-height:88vh;object-fit:contain;border:1px solid var(--bd);
  border-radius:12px;background:var(--bg);display:block}
.lbcap{color:var(--mut);font-size:12.5px;font-variant-numeric:tabular-nums;text-align:center}
.lbfoot{display:flex;align-items:center;justify-content:center;gap:14px;flex-wrap:wrap}
/* the flag button sits in the footer row, so scope the absolute nav buttons
   to DIRECT children of .lb only */
.lb>.rbtn{position:absolute;padding:3px 11px;font-size:15px;line-height:1.35;background:rgba(33,38,45,.9)}
.lb>.rbtn:hover{background:rgba(232,166,69,.24)}
.lbcopy{font-variant-numeric:tabular-nums}
.lbcopy.done{color:var(--green);border-color:rgba(67,181,129,.5);
background:rgba(67,181,129,.14)}
.lbx{top:16px;right:18px}
.lbprev{left:14px;top:50%;transform:translateY(-50%)}
.lbnext{right:14px;top:50%;transform:translateY(-50%)}"""

# Lives at body level on both pages: it is a fixed overlay, and nesting it in
# a panel would let that panel's own hide/refresh yank it away mid-view.
LB_HTML = """
<div class="lb" id="cropLb" hidden role="dialog" aria-modal="true" aria-label="full frame with detection box">
  <button class="rbtn lbx" id="cropLbClose" title="close (Esc)" aria-label="close">✕</button>
  <button class="rbtn lbprev" id="cropLbPrev" title="previous detection (←)" aria-label="previous">‹</button>
  <button class="rbtn lbnext" id="cropLbNext" title="next detection (→)" aria-label="next">›</button>
  <img id="cropLbImg" alt="full frame with the detection box drawn">
  <div class="lbfoot">
    <div class="lbcap" id="cropLbCap"></div>
    <button class="rbtn quiet lbcopy" id="cropLbCopy" title="copy this image’s Mapillary id">Copy ID</button>
  </div>
</div>"""

# A viewer, and only a viewer: the full frame, its caption and its id. It used
# to carry a flag button too, wired to whichever page opened it -- the only
# page that ever did was the sweep panel, where judging did not belong. The
# judging surfaces (/audit/review and the two model audits) draw their own.
LB_JS = r"""
function makeLightbox(){
  var lb=document.getElementById('cropLb'),
      img=document.getElementById('cropLbImg'),
      cap=document.getElementById('cropLbCap'),
      bx=document.getElementById('cropLbClose'),
      bp=document.getElementById('cropLbPrev'),
      bn=document.getElementById('cropLbNext'),
      bc=document.getElementById('cropLbCopy');
  var list=[],at=-1,prevOv='';
  function show(i){
    if(!list.length)return;
    at=(i%list.length+list.length)%list.length;   /* wraps both ways */
    var c=list[at];
    if(img)img.src='/recent_crops/full/'+encodeURIComponent(''+c.name);
    if(cap)cap.textContent='image_id '+c.image_id+' · conf '+
      (+c.conf||0).toFixed(2)+' · '+Math.max(0,Math.round(+c.age_s||0))+'s ago';
    /* re-armed on every step, so the button can never copy the id of the
       crop you were looking at a moment ago */
    if(bc){bc.dataset.id=c.image_id||'';bc.textContent='Copy ID';
      bc.classList.remove('done');}
    var many=list.length>1?'':'none';   /* one crop: nothing to step to */
    if(bp)bp.style.display=many;
    if(bn)bn.style.display=many;
  }
  /* The caller hands over a SNAPSHOT: a refresh on the host page can neither
     close the overlay nor swap the picture out from under the arrow keys. */
  function open(items,i){
    if(!lb||!items||!items.length)return;
    list=items.slice();
    show(i);
    lb.hidden=false;
    prevOv=document.body.style.overflow||'';
    document.body.style.overflow='hidden';        /* freeze the page behind */
    if(bx&&bx.focus)bx.focus();
  }
  function close(){
    if(!lb||lb.hidden)return;
    lb.hidden=true;
    if(img&&img.removeAttribute)img.removeAttribute('src');   /* stop load */
    document.body.style.overflow=prevOv;          /* restore, don't assume '' */
    list=[];at=-1;
  }
  function step(d){if(lb&&!lb.hidden&&list.length)show(at+d)}
  if(lb)lb.addEventListener('click',function(e){if(e.target===lb)close()});
  if(bx)bx.addEventListener('click',function(){close()});
  if(bc)bc.addEventListener('click',function(e){
    e.stopPropagation();
    copyOnto(this,this.dataset.id||'','Copy ID');
  });
  if(bp)bp.addEventListener('click',function(){step(-1)});
  if(bn)bn.addEventListener('click',function(){step(1)});
  document.addEventListener('keydown',function(e){
    if(!lb||lb.hidden)return;              /* keys are ours only when open */
    if(e.key==='Escape')close();
    else if(e.key==='ArrowLeft')step(-1);
    else if(e.key==='ArrowRight')step(1);
    else return;
    e.preventDefault();
  });
  return {open:open,close:close,step:step,
          list:function(){return list},at:function(){return at}};
}"""


TEMPLATE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="3600">
<title>Street Dogs — harvest to model</title>
<script src="echarts.min.js"></script>
<style>
:root{--bg:#13151a;--panel2:#21262d;--bd:rgba(130,140,150,.13);
--tx:#eef1f4;--mut:#98a2ad;--dim:#69727d;--acc:#e8a645;--green:#43b581;
/* used by .tst.halt, .tag.warn and the diff's down-arrow long before it was
   declared here -- as a plain colour that silently inherited, so an
   interrupted run never actually rendered rust. It only became visible when
   color-mix() got hold of it: an undefined custom property makes the whole
   declaration invalid, so every error cell in the confusion matrix came out
   fully transparent.
   It was rust, #d8743a, which is 12.5 OKLab units from the amber accent --
   under the 15 an average reader needs to tell two colours apart, so a
   failure was rendered in very nearly the page's ambient colour and did not
   read as one. The review page had already hit this and kept its own red for
   the "no" button; this is the same fix, made once. */
--red:#ef5350;
/* The progress ramp is NOT declared here. Every bar that uses it is filled
   from script, inline, so a custom property would be five names no rule ever
   reads -- and the page already carried two of those. It lives in
   PROGRESS_RAMP and pctColor(), which a guard holds to each other. */
--gap:22px}
*{box-sizing:border-box;margin:0;padding:0}
body{background:radial-gradient(1100px 560px at 72% -12%,#1d222b 0%,#13151a 56%) fixed,#13151a;
color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
/* no top padding: the sticky header supplies its own, and any gap above it
   shows as a dead band once the header has a background of its own */
line-height:1.5;padding:0 24px 56px;-webkit-font-smoothing:antialiased}
.wrap{max-width:1300px;margin:0 auto}
/* one spacing scale instead of per-section inline margins */
.sec{margin-bottom:var(--gap)}
/* the page is ~7 sections tall; keep identity + the refresh control reachable */
header{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:12px;
  margin:0 -24px 20px;padding:18px 24px 15px;position:sticky;top:0;z-index:20;
  background:rgba(19,21,26,.82);backdrop-filter:saturate(140%) blur(12px);
  border-bottom:1px solid var(--bd);transition:padding .18s ease}
h1{font-size:clamp(21px,3vw,29px);font-weight:650;letter-spacing:-.4px;
transition:font-size .18s ease,letter-spacing .18s ease}
/* ── the header at work ───────────────────────────────────────────────────
   The top of this page is identity, and identity is read once. Once the page
   has scrolled the header keeps only what someone ACTS on -- the queue count,
   the two links, the refresh button -- and sheds the tagline, the "updated
   ... auto-refreshes hourly" line, the sub-labels under the two button
   numbers, and most of a 29px title. Those are ambient: worth a glance, not
   worth 100px of every screen on a page seven sections tall. */
/* 96px, not 1px. A one-pixel sentinel flips the header the instant the page
   moves at all, so a small scroll near the top snapped ~60px of chrome in and
   out repeatedly on /review. 96px of content past the header is more than
   anyone nudges by accident. The negative margin cancels the height, so the
   sentinel costs no layout. */
.scrollcue{display:block;height:96px;margin-bottom:-96px;pointer-events:none}
/* 24px shorter once folded, so the point the header unfolds at sits a little
   below the point it folded at. Without that they are the SAME point to
   within a pixel -- the sentinel rides under the header, so folding moves it
   and the browser's scroll anchoring moves the viewport by the same amount,
   and the crossing lands back exactly on itself -- and an exact boundary
   ping-pongs on a rounding error. */
body.compact .scrollcue{height:72px;margin-bottom:-72px}
body.compact header{padding-top:8px;padding-bottom:8px}
/* Shrunk, not hidden. display:none takes the height in one frame and every
   section below lurches, and this header is sticky so that is the whole page
   moving under the cursor. Type rather than the max-height /review folds its
   rows with, because all three of these are one run of text: max-height needs
   a cap to transition FROM, and any cap is a clip waiting for the width where
   the tagline wraps to a third line or "what runs trained on" to a second.
   Shrinking the type collapses both axes and needs no such number -- and the
   "updated ..." line shares a row with the button it belongs to, so what it
   costs is width, which a folded max-height would have left as a hole. The
   words stay in the accessibility tree either way, which is the point: they
   are ambient on screen, not gone from the page. */
.sub,.updt,.revbtn em{transition:font-size .18s ease,opacity .18s ease,
margin .18s ease}
body.compact .sub,body.compact .updt,body.compact .revbtn em{font-size:0;
opacity:0;margin-top:0}
/* A flex item of zero width still takes the gap on BOTH sides, so shedding
   the sentence left the live dot floating 14px off the Refresh button it
   annotates, reading as a stray light rather than a status one. */
body.compact .updt{margin-right:-7px}
/* the count is what the button is for and stays full size; the padding
   around it is what gives way */
body.compact .revbtn{padding:4px 10px 4px 11px}
/* /review drops its h1 by 3px and can snap it. 29px to 15px is a fifth of
   the header's height arriving in one frame while the padding around it
   eases, which read as a jolt, so the title is eased too (above). */
body.compact h1{font-size:15px;letter-spacing:-.2px}
/* Last, not first: a media query adds no specificity, so this block sitting
   above h1's own rule left the biggest text on the page as the ONE thing
   still easing for the reader who asked for no motion. */
@media(prefers-reduced-motion:reduce){
  header,h1,.sub,.updt,.revbtn em{transition:none}
}
h1 .o{color:var(--acc)}
.sub{color:var(--dim);font-size:13px;margin-top:3px}
.upd{display:flex;align-items:center;gap:7px;color:var(--mut);font-size:12.5px}
/* Who is reading, and the way out. Quieter than everything beside it: an
   account is context, not an action, and the only reason it is on screen at
   all is that a dashboard you cannot sign out of is a dashboard that stays
   signed in on a phone somebody leaves on a table. */
__ACCTCSS__
/* Green and pulsing said "live" on a page that had been sitting in a tab
   since yesterday: the mark was rendered at build time and never reconsidered,
   so the one element whose whole job is to say how current this is was the one
   element that could not tell. Age is decided in the browser now, against the
   moment the page was built, and re-decided while the tab is open. */
.dot{width:7px;height:7px;border-radius:50%;background:var(--green);animation:pulse 2.4s infinite}
.dot.aging{background:var(--acc);animation:none}
.dot.stale{background:var(--dim);animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(67,181,129,.5)}70%{box-shadow:0 0 0 7px rgba(67,181,129,0)}100%{box-shadow:0 0 0 0 rgba(67,181,129,0)}}
/* The one solid-filled control on the page. Everything else is a tint or an
   outline, so filling exactly one thing makes it unambiguously THE action --
   and the action this dashboard exists to send someone to is the queue.
   #13151a on #e8a645 is the page background on the page accent: 8.9:1. */
/* THE ROW READS AS THREE TIERS, NOT SEVEN CONTROLS.
   It held a filled button, two bordered cards each carrying a two-line
   caption, a name, a sign-out, a sentence and a second button -- eight boxes
   at one weight, and the eye had nowhere to land. The tiers now are: the one
   thing to DO (filled), the places to GO (a mark and a word, no box), and
   what the page KNOWS (pushed to the far end by .hgap). Identity left the row
   entirely and went up beside the title, where it belongs. */
.hact{display:flex;align-items:center;flex-wrap:wrap;gap:10px 14px;
justify-content:flex-end;flex:1 1 auto}
/* The elastic between doing and reporting. Everything used to pack against
   the right edge in one contiguous run -- queue, nav, name, status, refresh --
   so the row had a dead gap after the title and no seam where its meaning
   changes. This holds the reader's own details and the page's clock at the far
   edge while the controls stay with the title, and it collapses to nothing
   when the row wraps, so the narrow layout is unchanged. */
.hgap{flex:1 1 0;min-width:0}
/* Navigation: a mark and a word. No border, because a border makes a
   destination look like an action, and this page has exactly one action. */
.hnav{display:inline-flex;align-items:center;gap:7px;text-decoration:none;
color:var(--mut);font-size:13px;font-weight:600;letter-spacing:-.1px;
border-radius:8px;padding:6px 9px;transition:color .12s,background .12s}
.hnav:hover{color:var(--tx);background:rgba(130,140,150,.08)}
.hnav:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.hnav .hnf{font-size:14px;opacity:.55}
.hnav:hover .hnf{opacity:.8}
.revbtn{display:inline-flex;align-items:center;gap:10px;text-decoration:none;
background:var(--acc);color:#13151a;border:1px solid var(--acc);
border-radius:10px;padding:7px 12px 7px 13px;line-height:1.1;
transition:transform .12s ease,box-shadow .12s ease,background .12s ease,
padding .18s ease}
.revbtn:hover{background:#f0b45c;transform:translateY(-1px);
box-shadow:0 6px 16px rgba(232,166,69,.18)}
.revbtn:focus-visible{outline:2px solid var(--acc);outline-offset:3px}
.revbtn .rvf{font-size:15px;opacity:.7}
/* still here for the LLM button below, which is the one that stacks a name
   over a caption */
.revbtn .rvn{display:flex;flex-direction:column}
/* A WORD, so it is sized like one. 17px and tabular figures were for a
   four-digit count; a single word set that big reads as a shout in a row of
   13px navigation. */
.revbtn b{font-size:14.5px;font-weight:660;letter-spacing:-.1px}
.revbtn em{font-style:normal;font-size:10px;font-weight:600;opacity:.68;
letter-spacing:.04em;text-transform:uppercase}
/* .quiet is the LLM button's own dress now. It used to be flipped onto the
   review button when the queue hit zero -- which only made sense while the
   button was showing the zero. A control that greys itself out for a reason
   it no longer states is a control nobody can account for. */
.revbtn.quiet{background:transparent;color:var(--mut);
border-color:var(--bd);box-shadow:none}
.revbtn.quiet:hover{background:rgba(130,140,150,.08);transform:none;
box-shadow:none}
.revbtn.quiet b{font-size:13px;font-weight:600}
@media (prefers-reduced-motion:reduce){
  .revbtn,.revbtn:hover{transition:none;transform:none}
}
/* ONE filled control on the page, and it is the queue. This one was tinted
   in the accent too, so the eye had two things to land on in a row whose
   whole problem was that everything looked equally urgent. Re-scanning the
   catalog is a rare, deliberate act that annotates the status beside it --
   it earns a control, not the page's one loud colour. */
.rbtn{background:transparent;border:1px solid var(--bd);color:var(--mut);border-radius:8px;padding:4px 11px;font-size:12px;font-weight:600;cursor:pointer;transition:background .12s,color .12s;font-variant-numeric:tabular-nums}
.rbtn:hover{background:rgba(130,140,150,.08);color:var(--tx)}
.rbtn:disabled{cursor:default;opacity:.85}
.rbtn:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.rbtn.nav{text-decoration:none;display:inline-flex;align-items:center}
/* ── sweep control: lives in the Detection sweep header, beside what it acts
   on, not in the page-meta line. State is spelled out in the pill so the
   button label is never the only thing carrying it. ── */
.swctl{margin-left:auto;align-self:center;display:flex;align-items:center;gap:9px}
/* A bare display:flex outranks the UA's [hidden]{display:none}, so the stage
   switch hid neither control and the header carried four buttons: Resume
   sweep and Run gate side by side, only one of which the visible stage was
   about. The section shows ONE stage, so it offers ONE run to start. */
.swctl[hidden]{display:none}
.swpill{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:600;
  letter-spacing:.04em;text-transform:uppercase;color:var(--dim);
  border:1px solid var(--bd);border-radius:999px;padding:3px 10px}
.swpill::before{content:'';width:6px;height:6px;border-radius:50%;background:currentColor;flex:none}
.swpill.on{color:var(--green);border-color:rgba(67,181,129,.32);background:rgba(67,181,129,.09)}
.swpill.on::before{animation:pulse 2.4s infinite}
.swpill.off{color:var(--mut);background:rgba(130,140,150,.08)}
/* stopping a multi-day GPU job is not a primary action: neutral until hover */
.rbtn.sw{background:rgba(130,140,150,.1);border-color:rgba(130,140,150,.28);color:var(--mut)}
.rbtn.sw:disabled{opacity:.45;cursor:not-allowed}
.smodel{margin:0 0 12px;padding:8px 12px;border-radius:8px;font-size:13px;
  background:rgba(130,140,150,.08);border:1px solid rgba(130,140,150,.22)}
.smodel b{font-weight:600}
.smodel .same{color:var(--mut)}
.smodel .diff{color:var(--green)}
.rbtn.sw.stop:hover{background:rgba(216,116,58,.18);border-color:rgba(216,116,58,.5);color:#e0864f}
.rbtn.sw.go{background:rgba(67,181,129,.13);border-color:rgba(67,181,129,.4);color:var(--green)}
.rbtn.sw.go:hover{background:rgba(67,181,129,.22)}
.spin{display:inline-block;animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.ring-row{display:flex;flex-wrap:wrap;gap:26px;align-items:center;margin-bottom:18px;
background:linear-gradient(180deg,#1d222a,#181c22);border:1px solid var(--bd);border-radius:18px;padding:24px 28px}
.ring{position:relative;width:140px;height:140px;flex:none}
.ring svg{transform:rotate(-90deg)}
.ring .ctr{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring .ctr b{font-size:27px;font-weight:680;color:var(--acc);letter-spacing:-.5px}
.ring .ctr span{font-size:10.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em;margin-top:2px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(116px,1fr));gap:12px;flex:1;min-width:280px}
.kpi{background:var(--panel2);border:1px solid rgba(130,140,150,.07);border-radius:13px;padding:14px 16px}
.kpi-label{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;color:var(--dim)}
.kpi-val{font-size:23px;font-weight:650;margin-top:5px;letter-spacing:-.5px;font-variant-numeric:tabular-nums}
/* semantic accent: what is left to do reads differently from what is done */
.kpi.hot{border-color:rgba(232,166,69,.3);background:linear-gradient(180deg,rgba(232,166,69,.09),transparent),var(--panel2)}
.kpi.hot .kpi-val{color:var(--acc)}
.kpi.ok .kpi-val{color:var(--green)}
.grid2{display:grid;grid-template-columns:1.4fr 1fr;gap:18px;margin-bottom:22px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.panel{background:linear-gradient(180deg,#1c2128,#181c22);border:1px solid var(--bd);border-radius:18px;padding:20px 22px}
.phead{display:flex;align-items:center;gap:9px;margin-bottom:12px}
.phead b{font-size:13.5px;font-weight:620;color:var(--tx)}
.phead i{width:9px;height:9px;border-radius:3px;background:var(--acc)}
.phint{font-size:11px;color:var(--dim);font-weight:400}
.chart{width:100%;height:430px}
.mapwrap{position:relative}
.mapgate{position:absolute;inset:0;z-index:2;display:flex;align-items:center;
justify-content:center;cursor:pointer;border-radius:12px;
background:rgba(19,21,26,.32);transition:background .15s,opacity .15s}
.mapgate:hover{background:rgba(19,21,26,.2)}
.mapgate[hidden]{display:none}
.mapgb{background:rgba(19,21,26,.9);border:1px solid var(--bd);border-radius:10px;
padding:8px 14px;font-size:12.5px;color:var(--mut);pointer-events:none}
.mapgate:hover .mapgb{color:var(--tx);border-color:rgba(232,166,69,.4)}
.maplock{position:absolute;right:12px;top:12px;z-index:3}
.maplock[hidden]{display:none}
/* ── atlas chrome: layer chips, fly-to, surveyor HUD, ramp legend ── */
.mapbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:0 0 12px}
.mchip{appearance:none;background:transparent;border:1px solid var(--bd);color:var(--mut);
border-radius:999px;padding:4px 13px;font-size:11.5px;font-family:inherit;cursor:pointer;
transition:color .12s,border-color .12s,background .12s}
.mchip:hover{color:var(--tx)}
.mchip:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
/* the active chip wears its layer's ink: amber = harvest, green = the
   detector, blue = the rate — the same coding the ramps use */
.mchip.on{color:#f0b85f;border-color:rgba(240,184,95,.55);background:rgba(232,166,69,.08)}
.mchip.on[data-l=dogs]{color:#43b581;border-color:rgba(67,181,129,.55);background:rgba(67,181,129,.08)}
.mchip.on[data-l=rate]{color:#7fb2d8;border-color:rgba(127,178,216,.55);background:rgba(127,178,216,.08)}
.mchip.on[data-l=gate]{color:#a99aec;border-color:rgba(169,154,236,.55);background:rgba(169,154,236,.08)}
.mchip.on[data-l=leash]{color:#4ec9c3;border-color:rgba(78,201,195,.5);background:rgba(78,201,195,.08)}
/* a model chip whose file is still in flight: the click lands when it does */
.mchip.busy{opacity:.55;cursor:progress}
.mtog{display:flex;align-items:center;gap:6px;font-size:11.5px;color:var(--mut);cursor:pointer;margin-left:4px}
/* a toggle that has nothing to act on: taken off screen by class, never by a
   second writer of style.display on the same element */
.mtog.off{display:none}
.mtog input{accent-color:var(--acc)}
#mapFind{margin-left:auto;background:var(--panel2);border:1px solid var(--bd);border-radius:8px;
color:var(--tx);font-family:inherit;font-size:12px;padding:5px 10px;width:180px}
#mapFind:focus{outline:none;border-color:rgba(232,166,69,.45)}
#mapFind::placeholder{color:var(--dim)}
.mreset{appearance:none;background:transparent;border:1px solid var(--bd);color:var(--mut);
border-radius:8px;padding:5px 11px;font-size:11.5px;font-family:inherit;cursor:pointer;
transition:color .12s,border-color .12s}
.mreset:hover{color:var(--tx);border-color:rgba(232,166,69,.4)}
.mreset:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
/* the lede says what the visible layer MEANS, for the reader who never
   hovers a chip; it swaps with the layer */
.maplede{margin:0 0 12px;font-size:11.5px;line-height:1.5;color:var(--dim);max-width:76ch}
.maphud{position:absolute;left:12px;bottom:10px;z-index:1;pointer-events:none;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;
color:var(--mut);background:rgba(13,17,23,.62);border:1px solid var(--bd);
border-radius:7px;padding:3px 9px;letter-spacing:.02em}
.maphud:empty{display:none}
/* country card: sits inside the map, opposite the lock button so the two
   never collide, and never taller than the panel it floats in */
.cpop{position:absolute;left:12px;top:12px;z-index:4;width:250px;
max-height:calc(100% - 24px);overflow:auto;background:#161b22;
border:1px solid var(--bd);border-radius:12px;padding:12px 13px 11px;
box-shadow:0 10px 28px rgba(0,0,0,.45)}
.cpop[hidden]{display:none}
.cpx{position:absolute;right:6px;top:5px;background:none;border:0;color:var(--dim);
font-size:17px;line-height:1;cursor:pointer;padding:2px 6px;border-radius:6px}
.cpx:hover{color:var(--tx)}
.cpx:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.cpname{font-size:13.5px;font-weight:620;color:var(--tx);padding-right:18px;
margin-bottom:1px}
.cprank{font-size:10.5px;color:var(--dim);margin-bottom:9px}
.cpbig{font-size:21px;font-weight:640;font-variant-numeric:tabular-nums;
line-height:1.15}
.cpunit{font-size:10.5px;color:var(--mut);margin-bottom:9px}
.cprow{display:flex;justify-content:space-between;gap:10px;font-size:11px;
padding:3px 0;border-top:1px solid rgba(130,140,150,.10)}
.cprow span:first-child{color:var(--dim)}
.cprow span:last-child{color:var(--mut);font-variant-numeric:tabular-nums}
.cpbar{height:4px;border-radius:3px;background:rgba(130,140,150,.14);
margin:2px 0 9px;overflow:hidden}
.cpbar i{display:block;height:100%;border-radius:3px}
.cpnote{font-size:10.5px;color:var(--dim);margin-top:8px;line-height:1.45}
.maplegend{display:flex;align-items:center;gap:9px;margin-top:10px;font-size:11px;
color:var(--dim);flex-wrap:wrap}
.mramp{width:170px;height:7px;border-radius:4px;border:1px solid rgba(130,140,150,.18)}
.mlmax{font-variant-numeric:tabular-nums;color:var(--mut)}
.mstats{margin-left:auto;font-variant-numeric:tabular-nums;text-align:right}
/* wrap, because the sweeps header carries a stage switch and a run control:
   at phone widths their fixed minimums pushed the page to 535px of sideways
   scroll while the heading collapsed to one word per line. With room, no
   wrap ever happens. */
.sect{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px;font-size:15px;font-weight:620;margin:8px 0 14px}
.sect span{font-size:12.5px;font-weight:400;color:var(--dim)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(292px,1fr));gap:13px}
.rcard{background:linear-gradient(180deg,#1c2128,#181c22);border:1px solid var(--bd);border-radius:14px;padding:15px 17px;transition:border-color .15s,transform .15s}
.rcard:hover{border-color:rgba(232,166,69,.4);transform:translateY(-2px)}
.rtop{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px;gap:8px}
.rname{font-size:14.5px;font-weight:620}
.rpct{font-size:14px;font-weight:680;font-variant-numeric:tabular-nums;
  color:var(--tx)}
.bar{height:8px;border-radius:6px;background:rgba(130,140,150,.16);overflow:hidden}
.fill{height:100%;border-radius:6px;transition:width .5s ease}
.rmeta{display:flex;justify-content:space-between;margin-top:10px;font-size:12px;color:var(--mut);font-variant-numeric:tabular-nums;gap:8px}
.rmeta .b{color:var(--dim)}
/* ── best models: the three projects ARE a pipeline, so draw the pipe ──
   The rail runs down the left. It is solid while work flows and goes dashed
   below the first stage with no accepted model, because that stage stops
   everything after it. Metric values sit in a monospace face so they read as
   readings rather than prose; the metric that decided the promotion is the
   only thing here allowed to wear the accent. */
.pipe{position:relative;padding-left:30px}
.stg{position:relative;padding:0 0 26px 0}
.stg:last-child{padding-bottom:2px}
/* the rail segment BELOW each node */
.stg::before{content:'';position:absolute;left:-22px;top:16px;bottom:-4px;
width:2px;background:var(--green);opacity:.55}
.stg:last-child::before{display:none}
/* below the break, flow is only potential -- dash it and drain the colour */
.stg.halt::before,.stg.idle::before{background:none;opacity:1;
border-left:2px dashed rgba(130,140,150,.38)}
/* SCOPED to the pipeline rail. Unscoped, this rule also captured the header's
   status dot -- .upd is position:static, so left:-27px resolved against the
   page and parked a pulsing green ring off the left edge of the window, the
   only part of it still visible. Same collision as .spk vs .kpi.ok.spk. */
.stg .dot{position:absolute;left:-27px;top:5px;width:12px;height:12px;
border-radius:50%;background:var(--bg);border:2px solid var(--green)}
.stg.live .dot{background:var(--green);animation:pulse 2.6s infinite}
.stg.halt .dot{border-color:var(--mut);border-style:dashed}
.stg.idle .dot{border-color:rgba(130,140,150,.4)}
.sh{display:flex;align-items:baseline;flex-wrap:wrap;gap:8px 10px}
.sname{font-size:14.5px;font-weight:650;letter-spacing:-.2px;color:var(--tx)}
.stg.live .sname{color:var(--green)}
.semit{font-size:11.5px;color:var(--dim)}
.sproj{font-size:10.5px;color:var(--dim);font-family:ui-monospace,SFMono-Regular,
Menlo,monospace;margin-left:auto;opacity:.7}
.bdg{font-size:10px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
border-radius:999px;padding:2px 8px;border:1px solid}
.bdg.live{color:var(--green);border-color:rgba(67,181,129,.35);
background:rgba(67,181,129,.1)}
/* accepted, but nothing downstream runs it yet -- neutral, not green: green
   here would claim the pipeline is doing work it is not */
.bdg.ok{color:var(--mut);border-color:rgba(130,140,150,.28);
background:rgba(130,140,150,.07)}
.bdg.halt{color:var(--mut);border-color:rgba(130,140,150,.3);
background:rgba(130,140,150,.08)}
.bdg.idle{color:var(--dim);border-color:transparent;background:transparent;
padding-left:0}
.sbody{margin-top:9px}
.srun{display:inline-block;font-size:13px;font-weight:650;color:var(--tx);
text-decoration:none;border-bottom:1px solid rgba(130,140,150,.35);padding-bottom:1px}
a.srun:hover{color:var(--acc);border-bottom-color:var(--acc)}
.srun .ext{font-size:10px;margin-left:3px;opacity:.6}
.srun.none{color:var(--dim);font-weight:500;border:0}
/* ── the ask: metrics as tags ── */
.tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.tag{display:inline-flex;align-items:baseline;gap:6px;background:var(--panel2);
cursor:help;
border:1px solid var(--bd);border-radius:7px;padding:3px 9px}
/* sentence case, not caps: these were metric KEYS (MAP50) and are now short
   phrases ("separation on the tuning split"), which caps turns into shouting */
.tag i{font-style:normal;font-size:10.5px;letter-spacing:.005em;
color:var(--dim)}
.tag b{font-size:12.5px;font-weight:640;color:var(--tx);
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
font-variant-numeric:tabular-nums}
/* the metric the promotion actually turned on */
.tag.hot{border-color:rgba(232,166,69,.45);background:rgba(232,166,69,.09)}
.tag.hot i{color:var(--acc)}
.tag.hot b{color:var(--acc)}
/* a key_metric that matches nothing: red, not amber -- amber is the accent
   that means "this decided the promotion", and reusing it here would make a
   config error look like a result */
.tag.warn{border-color:rgba(219,84,84,.5);background:rgba(219,84,84,.10)}
.tag.warn i,.tag.warn b{color:var(--red)}
.tags.sm{margin-top:5px;gap:4px}
.tags.sm .tag{padding:0;border:0;background:none}
.tags.sm .tag b{color:var(--mut)}
a.cand:hover .tags.sm .tag b{color:var(--tx)}
.tags.sm .tag i{font-size:9px}
.tags.sm .tag b{font-size:11px}
/* ── the deciding metric, as an instrument readout ────────────────────────
   Everything else on the card is a supporting reading. The value is set in
   the mono face at display size with the CLAIM underneath, because the metric
   key alone ("acceptance_rejected_at_full_dog_recall") tells a reader nothing
   about which of six numbers the promotion rests on. */
.hero{margin:12px 0 2px;display:flex;flex-direction:column;gap:1px;
cursor:help;width:max-content}
.hero b{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
font-size:34px;font-weight:600;line-height:1;letter-spacing:-.02em;
color:var(--acc);font-variant-numeric:tabular-nums}
.hero span{font-size:11.5px;color:var(--mut);letter-spacing:.01em;
max-width:34ch;line-height:1.35}
.stg.live .hero b{color:var(--acc)}

/* ── the audit trail, closed ──────────────────────────────────────────────
   Kept on the card because "why should I believe this" is a real question,
   collapsed because it is asked once. The word count sets the expectation
   before the click. */
.swhy{margin-top:14px;max-width:74ch}
.swhy summary{font-size:11.5px;color:var(--mut);cursor:pointer;
list-style:none;display:inline-flex;align-items:center;gap:8px;
padding:3px 9px 3px 0;border-radius:5px;user-select:none}
.swhy summary::-webkit-details-marker{display:none}
.swhy summary::before{content:"";width:0;height:0;
border-left:4.5px solid currentColor;border-top:3.5px solid transparent;
border-bottom:3.5px solid transparent;margin-right:1px;
transition:transform .15s ease}
.swhy[open] summary::before{transform:rotate(90deg)}
.swhy summary:hover{color:var(--tx)}
.swhy summary:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.swhy p{font-size:11.5px;color:var(--dim);line-height:1.65;margin-top:9px}
.swhy p+p{margin-top:7px}

/* ── the population marker ────────────────────────────────────────────────
   Which data a number came from, on the number itself. Deliberately quiet:
   it is a qualifier, not a reading. */
.pop{font-style:normal;font-size:9.5px;letter-spacing:.06em;
text-transform:uppercase;color:var(--dim);white-space:nowrap}
.hero .pop{margin-bottom:5px}
.tag .pop{margin-left:2px;padding-left:7px;
border-left:1px solid rgba(130,140,150,.22)}

/* ── the shared vocabulary, closed ─────────────────────────────────────── */
/* A block of its own, not a third disclosure on the last card. Panel fill and
   full width put it at section scope; the per-card "Why this one" stays a bare
   caret inside the rail. */
.gloss{margin:14px 0 0;background:var(--panel2);border:1px solid var(--bd);
border-radius:9px;padding:11px 14px}
.gloss[open]{padding-bottom:15px}
.gloss summary{font-size:11.5px;color:var(--mut);cursor:pointer;
list-style:none;display:flex;align-items:center;gap:9px;user-select:none}
.gloss .gk{font-size:9.5px;letter-spacing:.09em;text-transform:uppercase;
color:var(--acc);font-weight:600}
.gloss summary{font-size:12.5px;color:var(--tx)}
.gloss summary::-webkit-details-marker{display:none}
.gloss summary::before{content:"";width:0;height:0;
border-left:4.5px solid currentColor;border-top:3.5px solid transparent;
border-bottom:3.5px solid transparent;transition:transform .15s ease}
.gloss[open] summary::before{transform:rotate(90deg)}
.gloss summary:hover{color:var(--tx)}
.gloss summary:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.gloss .wc{font-size:10px;color:var(--dim);
font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.gwrap{margin-top:14px;display:grid;gap:12px;
grid-template-columns:repeat(auto-fit,minmax(280px,1fr));max-width:none}
.gt dt{font-size:10px;letter-spacing:.07em;text-transform:uppercase;
color:var(--acc);margin-bottom:3px}
.gt dd{font-size:11.5px;color:var(--dim);line-height:1.6}
@media(prefers-reduced-motion:reduce){.gloss summary::before{transition:none}}

@media(prefers-reduced-motion:reduce){.swhy summary::before{transition:none}}
.sfile{font-size:10.5px;color:var(--dim);margin-top:8px;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.cwrap{margin-top:12px;display:flex;flex-wrap:wrap;gap:6px 18px;align-items:flex-start}
.clab{font-size:9.5px;letter-spacing:.08em;text-transform:uppercase;
color:var(--dim);padding-top:6px;margin-right:2px}
.cand{display:block;padding:5px 10px 6px 0;text-decoration:none;
border-left:2px solid var(--bd);padding-left:10px;transition:border-color .12s}
a.cand:hover{border-left-color:var(--acc)}
.cname{font-size:11.5px;color:var(--mut);font-weight:600}
a.cand:hover .cname{color:var(--tx)}
.mfoot{font-size:11px;color:var(--dim);margin-top:18px;padding-top:12px;
border-top:1px solid var(--bd)}
.mfoot code{background:var(--panel2);padding:1px 6px;border-radius:5px}
/* ── drive health ─────────────────────────────────────────────────────────
   A verdict, then the numbers behind it. The first version was a flat list of
   identical grey rows: six readouts of equal weight, when five of the six
   facts on a healthy disk are things you never act on. Each drive is a card
   now, led by the one word that decides whether to do anything, and the cards
   sort worst first so the top of the section is the story.

   The capacity meter is the only ink that carries state, and it carries it in
   the drive's own colour -- so a glance across the grid is the whole report.
   The cell count went: it answered a question nobody was asking. */
.dhs{display:grid;gap:10px;
grid-template-columns:repeat(auto-fill,minmax(232px,1fr))}
.dh{border:1px solid var(--bd);border-radius:11px;padding:12px 13px 11px;
background:var(--panel);display:grid;gap:8px;align-content:start}
.dhtop{display:flex;align-items:baseline;gap:9px}
.dhname{font-size:13.5px;font-weight:660;color:var(--tx);letter-spacing:-.1px}
.dhverdict{margin-left:auto;font-size:10.5px;letter-spacing:.05em;
text-transform:uppercase;color:var(--dim)}
.dhmeter{display:block;height:5px;border-radius:3px;
background:rgba(130,140,150,.18);overflow:hidden}
.dhmeter i{display:block;height:100%;border-radius:3px;background:var(--green);
transition:width .4s ease}
.dhroom{font-size:11.5px;color:var(--dim);font-variant-numeric:tabular-nums}
.dhroom b{color:var(--tx);font-weight:650;font-size:13px}
/* The drive's own numbers, as chips: they are read by scanning for the one
   that is not grey, which a sentence of them would not allow. */
.dhfacts{display:flex;flex-wrap:wrap;gap:4px}
.dhf{font-size:10.5px;line-height:1.7;padding:0 6px;border-radius:4px;
background:rgba(130,140,150,.10);border:1px solid var(--bd);color:var(--dim);
font-variant-numeric:tabular-nums;cursor:help}
.dhf.warn{color:var(--acc);border-color:rgba(232,166,69,.42);
background:rgba(232,166,69,.10)}
.dhf.bad{color:var(--red);border-color:rgba(216,116,58,.5);
background:rgba(216,116,58,.12);font-weight:650}
.dhsm{font-size:11px;color:var(--dim)}
.dhsm.ok{color:var(--green)}
.dhsm.bad{color:var(--red);font-weight:650}
/* the two states worth interrupting a glance for */
.dh.warn{border-color:rgba(232,166,69,.42)}
.dh.warn .dhmeter i{background:var(--acc)}
.dh.warn .dhverdict{color:var(--acc)}
.dh.bad{border-color:rgba(216,116,58,.55);background:rgba(216,116,58,.07)}
.dh.bad .dhmeter i{background:var(--red)}
.dh.bad .dhverdict{color:var(--red);font-weight:650}
.dhsum{margin:0 0 11px;font-size:11.5px;color:var(--dim)}
.dhlead{margin:0 0 11px;font-size:12.5px;color:var(--red);font-weight:650}
.dhnote{margin:12px 0 0;font-size:11.5px;line-height:1.6;color:var(--dim);
max-width:78ch}
.dhnote code{font-size:11px;background:var(--panel2);border:1px solid var(--bd);
border-radius:4px;padding:1px 5px;color:var(--mut)}
.mnone{font-size:12px;color:var(--dim)}
@media(max-width:760px){.pipe{padding-left:24px}.sproj{margin-left:0;width:100%}}
@media(prefers-reduced-motion:reduce){.stg.live .dot{animation:none}}
.board{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:12px;margin-bottom:22px;align-items:start}
@media(max-width:1600px){.board{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:1040px){.board{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:560px){.board{grid-template-columns:1fr}}
.col{background:linear-gradient(180deg,#1a1f25,#161a20);border:1px solid var(--bd);border-radius:14px;padding:11px 11px 5px;min-height:88px;transition:background .15s,border-color .15s}
.col.over{border-color:var(--acc);background:#1e242c}
.col h3{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--dim);margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.col h3 .lab{display:flex;align-items:center;gap:6px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.col h3 .cnt{background:rgba(130,140,150,.16);color:var(--mut);border-radius:9px;padding:1px 7px;font-size:11px;flex:none}
.colbody{max-height:332px;overflow-y:auto;overscroll-behavior:contain;padding-right:3px;margin-right:-3px}
.colbody::-webkit-scrollbar{width:6px}
.colbody::-webkit-scrollbar-thumb{background:rgba(130,140,150,.3);border-radius:3px}
.colbody::-webkit-scrollbar-thumb:hover{background:rgba(232,166,69,.5)}
.colbody{scrollbar-width:thin;scrollbar-color:rgba(130,140,150,.3) transparent}
.dotc{width:8px;height:8px;border-radius:50%;flex:none}
.rc{background:#232830;border:1px solid rgba(130,140,150,.12);border-radius:9px;padding:9px 11px;margin-bottom:7px;cursor:grab}
.rc:active{cursor:grabbing}.rc.drag{opacity:.35}
.rc:hover{border-color:rgba(232,166,69,.4)}
.rc .rn{display:flex;align-items:center;justify-content:space-between;gap:6px;font-size:12.5px;font-weight:600;letter-spacing:-.2px}
.rc .rn .nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cp{background:none;border:0;color:var(--dim);cursor:pointer;padding:2px;border-radius:5px;display:flex;align-items:center;flex:none;opacity:.5;transition:opacity .12s,color .12s,background .12s}
.rc:hover .cp{opacity:1}
.cp:hover{color:var(--acc);background:rgba(232,166,69,.12)}
.cp:active{transform:scale(.9)}
.rc .rs{display:flex;justify-content:space-between;align-items:center;margin-top:5px;font-size:11px;color:var(--mut);font-variant-numeric:tabular-nums}
/* The percentage wore the bar's colour, which put 11px text at 3.4:1 on the
   dim end of the ramp -- unreadable exactly where a region is furthest
   behind and you most want to read it. The bar beside it already carries the
   magnitude; the number only has to be legible. */
.rc .rpc{color:var(--tx);font-weight:600}
.rc .mini{height:4px;border-radius:3px;background:rgba(130,140,150,.18);margin-top:6px;overflow:hidden}
.rc .mini i{display:block;height:100%;border-radius:3px}
.toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%) translateY(16px);background:#21262d;border:1px solid var(--bd);color:var(--tx);padding:9px 16px;border-radius:10px;font-size:13px;opacity:0;transition:.25s;pointer-events:none;z-index:9}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
.cmdbar{display:flex;gap:8px;align-items:center;margin-bottom:13px;flex-wrap:wrap}
.cmdbar input{background:var(--panel2);border:1px solid var(--bd);border-radius:9px;color:var(--tx);padding:7px 12px;font-size:13px;min-width:210px;font-family:inherit}
.cmdbar input:focus{outline:none;border-color:var(--acc)}
.genbtn{background:var(--acc);border:0;color:#15100a;border-radius:9px;padding:7px 16px;font-size:13px;font-weight:680;cursor:pointer;transition:filter .12s}
.genbtn:hover{filter:brightness(1.08)}
.cmdblock{margin-bottom:11px;border:1px solid var(--bd);border-radius:12px;overflow:hidden;background:#15191e}
.cmdhead{display:flex;justify-content:space-between;align-items:center;padding:8px 13px;font-size:11.5px;font-weight:600;color:var(--mut);background:#1c2128;border-bottom:1px solid var(--bd)}
.cmdblock pre{margin:0;padding:13px 15px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;line-height:1.55;color:#cdd6df;overflow-x:auto;white-space:pre}
.fold>summary{cursor:pointer;list-style:none;user-select:none}
.fold>summary::-webkit-details-marker{display:none}
.fold>summary::before{content:'';display:inline-block;width:0;height:0;flex:none;
  border-left:5px solid var(--dim);border-top:4px solid transparent;border-bottom:4px solid transparent;
  margin-right:8px;transition:transform .15s;transform-origin:2px 50%}
.fold[open]>summary::before{transform:rotate(90deg)}
.fold>summary:hover::before{border-left-color:var(--acc)}
.fold>summary.sect{display:flex;align-items:baseline}
.fold>summary.phead{display:flex;align-items:center}
/* collapsed: drop the summary's own bottom margin, but keep a gap between
   this header and the next section (they touched otherwise) */
.fold:not([open])>summary.phead{margin-bottom:0}
.fold:not([open])>summary.sect{margin-bottom:0}
.fold:not([open]){margin-bottom:var(--gap)}
.fold.panel:not([open]){padding-bottom:14px}
.loc{display:grid;grid-template-columns:minmax(140px,.9fr) 1.5fr 1.5fr;gap:12px;align-items:center;padding:10px 4px;border-top:1px solid var(--bd)}
.loc.lh{border-top:0;padding-top:0;font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--dim)}
.lname{font-size:13px;font-weight:620;letter-spacing:-.2px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{background:#232830;border:1px solid rgba(130,140,150,.14);border-radius:8px;padding:3px 9px;font-size:11.5px;color:var(--mut);font-variant-numeric:tabular-nums;white-space:nowrap}
.chip b{color:var(--tx);font-weight:620;margin-right:2px}
/* Colour encodes ROLE (parquet vs jpgs), not size: the same drive can hold both,
   so the tint is what tells you which side of the split you are looking at. */
.chip.data{border-color:rgba(91,143,214,.4);background:rgba(91,143,214,.09)}
.chip.data b{color:#7fb0ea}
.chip.img{border-color:rgba(79,182,196,.4);background:rgba(79,182,196,.09)}
.chip.img b{color:#5fcbd8}
.swatch{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px;vertical-align:middle}
.swatch.data{background:#7fb0ea}
.swatch.img{background:#5fcbd8}
.lnone{color:var(--dim);font-size:12px}
@media(max-width:760px){.loc{grid-template-columns:1fr;gap:6px;padding:12px 4px}
  .loc.lh{display:none}}
footer{margin-top:32px;color:var(--dim);font-size:11.5px;text-align:center;line-height:1.7}
/* ── the stage switch ─────────────────────────────────────────────────────
   Two passes over one store, one section. The switch is a pair of tabs and
   not a dropdown: there are two, they are peers, and which one is showing
   should be readable without opening anything. */
.stagesw{display:inline-flex;gap:2px;margin-left:14px;padding:2px;
border:1px solid var(--bd);border-radius:999px;vertical-align:middle}
.stagebtn{appearance:none;background:transparent;border:0;color:var(--dim);
font-family:inherit;font-size:11.5px;padding:3px 11px;border-radius:999px;
cursor:pointer;transition:color .12s,background .12s}
.stagebtn:hover{color:var(--tx)}
.stagebtn.on{background:rgba(232,166,69,.15);color:var(--acc);font-weight:640}
.stagebtn:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
/* ── detection sweep panel (§7.4) ── */
.dnone{color:var(--dim);font-size:12.5px;padding:2px}
.dsub{font-size:10.5px;text-transform:uppercase;letter-spacing:.07em;color:var(--dim);margin:16px 0 8px}
/* headline: compact KPI chips (the page's existing .kpi look); the img/s
   sparkline draws as the subtle BACKGROUND of the img/s (now) chip */
/* One number leads. Six cards at one weight is six headlines, so the panel
   had no answer to the question it exists to answer -- how far along is it --
   and "boxes/s (sustained)" shouted as loudly as "complete". Size carries the
   rank, not colour: the accent is already the progress bar directly below,
   and a hero in the same amber would just be the loudest thing twice. */
.kpi.lead{grid-column:span 2}
.kpi.lead .kpi-val{font-size:34px;line-height:1.12;letter-spacing:-1.2px}
@media(max-width:620px){.kpi.lead{grid-column:span 1}
  .kpi.lead .kpi-val{font-size:26px}}
.kpi.spk{position:relative;overflow:hidden}
.kpi.spk .kpi-label,.kpi.spk .kpi-val{position:relative;z-index:1}
/* ── the machine ──
   Four cards, one row, same shape as every other KPI on the page: this is a
   readout, not a feature, and a section that invented its own look would
   claim more attention than it earns. What it adds is the second line -- the
   figure under each headline that says what the headline is against (16
   cores, 63 GB, a 16 GB card), because a bare "48%" is not actionable. */
.sykpis .kpi{padding:12px 15px}
.sykpis .kpi-val{font-size:20px;margin-top:3px;position:relative;z-index:1}
.sysub{font-size:10.5px;color:var(--dim);margin-top:3px;position:relative;
  z-index:1;font-variant-numeric:tabular-nums;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.sysub.warn{color:var(--acc)}
.sysub.bad{color:var(--red)}
.symeta{font-size:11px;color:var(--dim);margin-top:11px}
.symeta:empty{display:none}
/* one word in the header: what the box is waiting on right now */
.syverdict{margin-left:auto;align-self:center;font-size:11px;font-weight:600;
  letter-spacing:.04em;text-transform:uppercase;color:var(--dim);
  border:1px solid var(--bd);border-radius:999px;padding:3px 10px}
.syverdict:empty{display:none}
.syverdict.io{color:var(--acc);border-color:rgba(232,166,69,.35)}
.syverdict.gpu{color:var(--green);border-color:rgba(67,181,129,.3)}
.dspark{position:absolute;inset:0;z-index:0;opacity:.5;pointer-events:none}
.dmain{height:10px}
.dcount{font-size:12.5px;color:var(--mut);font-variant-numeric:tabular-nums;margin:7px 0 0}
/* per-PROCESS tally, deliberately quieter than the all-time headline */
.drun{font-size:11.5px;color:var(--dim);font-variant-numeric:tabular-nums;margin:2px 0 4px}
/* "sweep idle" reads as a status line above the cards, not as their stand-in */
.dstat{margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid var(--bd)}
.dgrid{display:grid;grid-template-columns:1fr 1fr;gap:0 26px}
@media(max-width:900px){.dgrid{grid-template-columns:1fr}}
.drow{display:flex;align-items:center;gap:10px;padding:4px 0;font-size:12px;color:var(--mut);font-variant-numeric:tabular-nums}
.drow .dn{width:86px;font-weight:620;color:var(--tx);flex:none;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
.drow .bar{flex:1}
.drow .dv{flex:none;text-align:right;white-space:nowrap}
.drow.dmut{opacity:.55}
.dbadge{background:rgba(239,83,80,.13);border:1px solid rgba(239,83,80,.45);color:var(--red);border-radius:7px;padding:0 7px;font-size:10.5px;font-weight:620;flex:none}
/* not_a_dog gauge: the 7–16% labelled prior renders as a shaded healthy zone
   (Addendum A.5) so in/out of band is legible without reading numbers */
.dband{position:relative;height:10px;border-radius:6px;background:rgba(130,140,150,.16);flex:1}
.dband .zone{position:absolute;top:0;bottom:0;background:rgba(67,181,129,.3);border-radius:2px}
.dband .cur{position:absolute;top:-3px;bottom:-3px;width:3px;border-radius:2px;background:var(--acc)}
.dband .cur.bad{background:var(--red)}
.dchips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
/* live detection crops: a random sample of the last minute's positives.
   Fixed square tiles so a row of wildly different crop aspect ratios still
   reads as a grid; the confidence badge sits over the image, not beside it,
   because the thumbnails are too small to spare a caption row. */
.dcrophead{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.dcrophead .dsub{margin:0}
.dcropsub{font-size:11px;color:var(--dim);font-variant-numeric:tabular-nums}
.dcrophead .rbtn{padding:2px 9px;font-size:11px}
/* Shuffle + Review sit together at the right end, both acting on this grid */
.dcrophead #dcropShuffle{margin-left:auto}
/* Review all is the one control here that leaves the page for a task, so it
   does not wear the amber every other button wears. Rust ties it to the flag
   it opens. The pulse is a ring, not a scale/opacity bounce -- next to live
   numbers a moving button is noise, a breathing outline is a nudge -- and it
   stops on hover and focus so it never animates under an active pointer. */
.dcrophead .rev{text-decoration:none;background:rgba(216,116,58,.16);
  border-color:rgba(216,116,58,.5);color:#e8894f;
  animation:revpulse 2.8s ease-out infinite}
@keyframes revpulse{
  0%{box-shadow:0 0 0 0 rgba(216,116,58,.5)}
  65%{box-shadow:0 0 0 7px rgba(216,116,58,0)}
  100%{box-shadow:0 0 0 0 rgba(216,116,58,0)}}
.dcrophead .rev:hover,.dcrophead .rev:focus-visible{
  animation:none;background:rgba(216,116,58,.3);color:#f2a473;
  border-color:rgba(216,116,58,.75)}
@media(prefers-reduced-motion:reduce){.dcrophead .rev{animation:none}}
.dcrops{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px;margin-top:8px}
.dcrop{position:relative;aspect-ratio:1;border:1px solid var(--bd);border-radius:8px;overflow:hidden;background:#15191e}
.dcrop img{width:100%;height:100%;object-fit:cover;display:block}
.dcrop .cf{position:absolute;right:4px;bottom:4px;background:rgba(19,21,26,.78);border:1px solid rgba(130,140,150,.28);
  color:var(--tx);border-radius:6px;padding:0 5px;font-size:10.5px;font-weight:620;font-variant-numeric:tabular-nums}
/* only tiles whose full frame actually exists on disk advertise the click */
.dcrop.cx{cursor:pointer;transition:border-color .12s,transform .12s}
.dcrop.cx:hover{border-color:var(--acc);transform:translateY(-1px)}
.dcrop.cx:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
/* NO per-tile flag here. This grid is a random sample of the last minute --
   a glance at what the sweep is finding, not a judging surface. Flagging
   lives on /audit/review, which draws a stable page, counts what was judged
   and can be paged back through; a one-click flag on a tile that vanishes in
   60 seconds could not be checked, corrected or found again. */
__LB_CSS__
.derr{font-size:12px;color:var(--mut);margin-top:14px}
.derr.ok{color:var(--green)}
.derr .dt{cursor:pointer;user-select:none}
.derr .dt:hover{color:var(--tx)}
.dmeta{font-size:11px;color:var(--dim);margin-top:12px}
.spath{display:flex;align-items:center;gap:9px;flex-wrap:wrap;
margin:0 0 13px;padding:8px 11px;background:var(--panel2);
border:1px solid var(--bd);border-radius:9px}
.splab{font-size:9.5px;letter-spacing:.09em;text-transform:uppercase;
color:var(--dim)}
.spath > code{font-size:12px;color:var(--tx);font-family:ui-monospace,
SFMono-Regular,Menlo,Consolas,monospace;word-break:break-all;min-width:0}
.spath .cp{flex:none}
/* The hint carries the staleness caveat and the rebuild command, so it wraps
   to its own line rather than being hidden on a narrow screen -- a path handed
   over without "this is derived" is the whole risk of showing it at all. */
.sphint{font-size:11px;color:var(--dim);margin-left:auto}
.sphint code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
font-size:10.5px;color:var(--mut)}
@media (max-width:820px){
  .sphint{margin-left:0;flex-basis:100%}
}
/* ── training tracker ─────────────────────────────────────────────────── */
/* a history row is a control: it opens that run's metrics above */
.thist tbody tr{cursor:pointer;transition:background .1s}
.thist tbody tr:hover{background:rgba(130,140,150,.06)}
.thist tbody tr:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
.thist tbody tr.sel{background:rgba(232,166,69,.09);
box-shadow:inset 2px 0 0 var(--acc)}
.thist tbody tr.onair .tn b{color:var(--green)}
/* ── comparing two runs ── */
.dpick{display:flex;align-items:center;gap:9px;margin:12px 0 4px;font-size:12px}
.dpick label{color:var(--mut)}
.dpick select{background:var(--panel);color:var(--tx);border:1px solid var(--bd);
border-radius:8px;padding:5px 9px;font-family:inherit;font-size:12px;max-width:340px}
.dpick select:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.dtab{width:100%;border-collapse:collapse;font-size:12.5px;margin:10px 0 4px}
.dtab th,.dtab td{padding:6px 10px;text-align:left;
border-bottom:1px solid var(--bd)}
.dtab thead th{color:var(--dim);font-weight:600;font-size:11px;
text-transform:lowercase;letter-spacing:.04em}
.dtab tbody th{color:var(--mut);font-weight:500}
.dtab .dnum{text-align:right;font-variant-numeric:tabular-nums;color:var(--tx)}
.dtab .dnum em{font-style:normal;font-size:10px;color:var(--dim);margin-left:6px}
.dtab thead .dnum{color:var(--dim)}
.dtab .dmid{color:var(--dim)}
/* direction, not sentiment: green means the second run moved the number the
   way you want for THAT row, which for wall clock is downwards */
.dtab .dup{color:var(--green)}
.dtab .ddn{color:var(--red)}
.dsub{margin:16px 0 0;font-size:11px;color:var(--dim);
text-transform:lowercase;letter-spacing:.04em}
.dwarn{margin:10px 0 0;padding:8px 11px;border-radius:9px;font-size:12px;
color:var(--tx);background:rgba(216,116,58,.10);
border:1px solid rgba(216,116,58,.30)}
/* ── what a run got wrong ──
   The confusion matrix counts them; this is the same fact in the only form
   you can act on. Tiles are small and dense because the value is in seeing a
   KIND emerge across twenty of them, not in studying one. */
.wrwrap{margin:22px 0 2px;padding-top:18px;border-top:1px solid var(--bd)}
.wrhead{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:11px}
.wrhead b{font-size:13px;color:var(--tx)}
.wrsub{font-size:11.5px;color:var(--dim)}
/* the panel that holds them: a bounded object in the section, not a run of
   tiles down the page */
.wrbox{background:var(--panel2);border:1px solid var(--bd);border-radius:11px;
padding:11px 12px 12px}
.wrbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;
margin-bottom:11px}
.wrpage{margin-left:auto;display:flex;align-items:center;gap:4px;flex:none}
.wrat{font-size:11px;color:var(--dim);font-variant-numeric:tabular-nums;
min-width:92px;text-align:center}
.wrnav{appearance:none;background:transparent;border:1px solid var(--bd);
color:var(--mut);border-radius:7px;width:24px;height:24px;line-height:1;
font-size:14px;font-family:inherit;cursor:pointer;
transition:color .12s,border-color .12s}
.wrnav:hover:not(:disabled){color:var(--tx);border-color:var(--dim)}
.wrnav:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.wrnav:disabled{opacity:.35;cursor:default}
.wrchips{display:flex;gap:7px;flex-wrap:wrap}
.wrchip{appearance:none;background:transparent;border:1px solid var(--bd);
color:var(--mut);border-radius:999px;padding:4px 12px;font-size:11.5px;
font-family:inherit;cursor:pointer;transition:color .12s,border-color .12s,
background .12s}
.wrchip em{font-style:normal;color:var(--dim);margin-left:5px;
font-variant-numeric:tabular-nums}
.wrchip:hover{color:var(--tx);border-color:var(--dim)}
.wrchip:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.wrchip.on{color:var(--tx);border-color:rgba(216,116,58,.5);
background:rgba(216,116,58,.13)}
.wrchip.on em{color:var(--red)}
.wrgrid{display:grid;grid-template-columns:repeat(8,1fr);gap:9px;
grid-auto-rows:1fr}
@media(max-width:1500px){.wrgrid{grid-template-columns:repeat(6,1fr)}}
@media(max-width:1100px){.wrgrid{grid-template-columns:repeat(4,1fr)}}
@media(max-width:720px){.wrgrid{grid-template-columns:repeat(3,1fr)}}
.wrtile{margin:0;border:1px solid var(--bd);border-radius:9px;overflow:hidden;
background:var(--panel2);transition:border-color .12s}
.wrtile:hover{border-color:rgba(216,116,58,.45)}
.wrtile[hidden]{display:none}
.wrtile img{width:100%;aspect-ratio:1;object-fit:contain;display:block;
background:#0c0e11}
.wrtile figcaption{padding:5px 7px 6px;
font:400 10px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;
font-variant-numeric:tabular-nums}
.wrdir{display:flex;align-items:baseline;gap:4px;min-width:0}
/* what it SAID is the mistake, so that is the word that carries the colour */
.wrsaid{color:var(--red);font-weight:600;overflow:hidden;
text-overflow:ellipsis;white-space:nowrap}
.wrwas{color:var(--dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
/* found, but drawn the other convention's way: not the model's claim of a dog
   that is not there, so not the red of an invention */
.wrbd{color:#6cb4ee;font-weight:600;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap}
.wrarr{color:var(--dim);flex:none;opacity:.7}
.wrp{display:block;color:var(--mut);margin-top:1px}
/* the reviewer's own verdict on the label, so it is the one thing on the tile
   that is a control rather than a report */
.wrflag{display:block;width:100%;margin-top:5px;appearance:none;
background:transparent;border:1px dashed var(--bd);border-radius:6px;
color:var(--dim);padding:3px 4px;font-family:inherit;font-size:9.5px;
cursor:pointer;transition:color .12s,border-color .12s,background .12s}
.wrflag:hover{color:var(--tx);border-color:var(--dim)}
.wrflag:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.wrflag.on{border-style:solid;color:var(--acc);
border-color:rgba(232,166,69,.55);background:rgba(232,166,69,.15);
font-weight:600}
.wrtile.flagged{border-color:rgba(232,166,69,.5)}
.wrtile.flagged img{opacity:.55}
.wrflagn{color:var(--acc)}
/* the key: the caption's own type and colours, so it is a sample of the
   thing rather than a description that can drift out of step with it */
.wrkey{display:flex;gap:18px;flex-wrap:wrap;align-items:baseline;
margin-top:11px;padding-top:10px;border-top:1px solid var(--bd);
font:400 10px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.wrkeyi{display:flex;align-items:baseline;gap:5px;color:var(--dim)}
/* saytally() hides the flag count with the attribute, and a bare display:flex
   outranks the UA's [hidden]{display:none} -- the empty span kept its 18px of
   the key row */
.wrkeyi[hidden]{display:none}
.wrfoot{margin-top:11px;font-size:11px;color:var(--dim);max-width:640px;
line-height:1.5}
/* the matrix's own off-diagonal cells jump here */
.cxc.err{cursor:pointer}
.cxc.err:hover{outline:1px solid rgba(216,116,58,.55);outline-offset:-1px}
/* the tile's picture opens the whole frame */
.wropen{display:block;width:100%;padding:0;margin:0;border:0;background:none;
cursor:zoom-in}
.wropen:focus-visible{outline:2px solid var(--acc);outline-offset:-2px}
/* ── the frame viewer: where in the street the wrong box is ──
   Drawn in the frame's own pixels -- an SVG whose viewBox IS the frame -- so
   a box from the scoring cache lands exactly where the model put it, and
   zooming is a change of viewBox rather than arithmetic on every box. */
/* opaque: at .94 the page's own header read through the title bar */
.wfv{position:fixed;inset:0;z-index:70;background:#0b0d10;
display:flex;flex-direction:column;gap:10px;padding:14px 18px 12px}
.wfv[hidden]{display:none}
.wfvbar{display:flex;align-items:flex-start;justify-content:space-between;
gap:18px}
.wfvhead{min-width:0}
.wfvtitle{font:600 13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;
color:var(--tx);font-variant-numeric:tabular-nums;overflow:hidden;
text-overflow:ellipsis;white-space:nowrap}
.wfvtitle .wfvdim{color:var(--dim);font-weight:400}
.wfvnote{margin-top:3px;font-size:12.5px;line-height:1.45;color:var(--mut);
max-width:86ch}
.wfvctl{display:flex;align-items:center;gap:6px;flex:none}
.wfvctl button{appearance:none;background:var(--panel2);color:var(--tx);
border:1px solid var(--bd);border-radius:7px;padding:4px 11px;font-size:12px;
line-height:1.4;cursor:pointer}
.wfvctl button:hover{border-color:var(--dim)}
.wfvctl button:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.wfvctl button:disabled{opacity:.4;cursor:default}
.wfvz[aria-pressed="true"]{color:var(--acc);border-color:rgba(232,166,69,.5)}
.wfvat{min-width:70px;text-align:center;color:var(--mut);
font:400 12px ui-monospace,SFMono-Regular,Menlo,monospace;
font-variant-numeric:tabular-nums}
.wfvstage{position:relative;flex:1;min-height:0}
.wfvsvg{position:absolute;inset:0;width:100%;height:100%;display:block;
cursor:zoom-out}
.wfvsvg.wide{cursor:zoom-in}
.wfvmsg{position:absolute;inset:0;display:flex;align-items:center;
justify-content:center;color:var(--mut);font-size:13px;pointer-events:none}
.wfvbox rect{fill:none;vector-effect:non-scaling-stroke}
/* a dark halo under every line, so a box stays visible on a white wall */
.wfvbox .halo{stroke:#000;stroke-opacity:.6;stroke-width:5}
.wfvbox .inv{stroke:var(--red);stroke-width:2}
.wfvbox .mis{stroke:#dfe3e8;stroke-width:2;stroke-dasharray:7 5}
.wfvbox .fnd{stroke:var(--green);stroke-width:1.5}
.wfvbox .bdf{stroke:#6cb4ee;stroke-width:2}
.wfvbox .bdl{stroke:var(--green);stroke-width:1.5;stroke-dasharray:3 3}
.wfvbox .sel{stroke-width:3.5}
.wfvbox .halo.sel{stroke-width:7.5}
.wfvkey{display:flex;gap:18px;flex-wrap:wrap;align-items:center;
color:var(--dim);font:400 11px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
.wfvkey i{display:inline-block;width:17px;height:10px;margin-right:6px;
vertical-align:-1px;border:2px solid}
.wfvkey .inv{border-color:var(--red)}
.wfvkey .mis{border-color:#dfe3e8;border-style:dashed}
.wfvkey .fnd{border-color:var(--green);border-width:1.5px}
.wfvkey .bdf{border-color:#6cb4ee}
.wfvkey .bdl{border-color:var(--green);border-width:1.5px;border-style:dotted}
.wfvhint{margin-left:auto}
.wfv.plain .wfvk{display:none}
@media(max-width:720px){.wfvbar{flex-direction:column}.wfvhint{display:none}}
/* ── confusion matrix ── */
.cxwrap{margin:18px 0 2px}
.cxhead{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;
margin-bottom:9px}
.cxhead b{font-size:13px;color:var(--tx)}
.cxsub{font-size:11.5px;color:var(--dim)}
.cxscroll{overflow-x:auto}
table.cx{border-collapse:separate;border-spacing:4px;font-size:13px}
table.cx th{font-weight:500;color:var(--mut);padding:4px 9px;white-space:nowrap}
.cxax{color:var(--dim);font-size:11.5px;text-align:center;letter-spacing:.04em}
.cxrow{text-align:right;white-space:nowrap}
.cxt{font-size:12.5px;text-align:center}
.cxl{text-align:right;font-size:12.5px}
.cxr{color:var(--dim);font-size:11.5px}
/* the cell tint is the count's share of the biggest cell; the hue says
   whether the cell is agreement or a mistake, so errors read warm at a
   glance without having to compare numbers */
.cxc{text-align:center;font-variant-numeric:tabular-nums;color:var(--tx);
min-width:104px;padding:20px 16px;border-radius:10px;font-size:16px;
background:color-mix(in srgb, var(--h) calc(var(--w) * 100%), transparent);
border:1px solid transparent}
.cxc.dg{border-color:rgba(67,181,129,.30)}
.cxc.z{color:var(--dim)}
.cxn{text-align:center;font-variant-numeric:tabular-nums;color:var(--mut);
font-size:12.5px;padding:8px 10px}
.cxfoot{margin-top:10px;font-size:11px;color:var(--dim);max-width:640px;
line-height:1.5}
.cxfoot summary,.wrfoot summary{cursor:pointer;list-style:none;
display:inline-flex;align-items:center;gap:4px;opacity:.85}
.cxfoot summary::-webkit-details-marker,
.wrfoot summary::-webkit-details-marker{display:none}
.cxfoot summary::after,.wrfoot summary::after{content:'▾'}
.cxfoot[open] summary::after,.wrfoot[open] summary::after{content:'▴'}
.cxfoot summary:hover,.wrfoot summary:hover{color:var(--mut)}
.cxfoot summary:focus-visible,.wrfoot summary:focus-visible{
outline:2px solid var(--acc);outline-offset:3px;border-radius:4px}
.cxfoot p,.wrfoot p{margin:8px 0 0}
/* there is no way to tell a label that explains itself from one that does
   not, except the cursor */
.cx .hcue{cursor:help}
/* --bd is rgba(...,.13) and vanished against the panel: a cue nobody can
   see is not a cue */
.cx th.hcue{text-decoration:underline dotted var(--dim);
text-underline-offset:3px}
.tlive.past{border-color:var(--bd)}
.tlive.past .tlhead b{font-size:15px}
.tback{margin-left:auto;flex:none}
.rbtn.quiet{background:transparent;border-color:var(--bd);color:var(--mut)}
.rbtn.quiet:hover{background:rgba(130,140,150,.1);color:var(--tx)}
@media (prefers-reduced-motion:reduce){.thist tbody tr{transition:none}}

.tlive{background:var(--panel2);border:1px solid rgba(67,181,129,.22);
border-radius:11px;padding:15px 16px 16px;margin-bottom:14px}
.tlhead{display:flex;align-items:center;flex-wrap:wrap;gap:8px 11px;
margin-bottom:13px}
.tlhead b{font-size:15px;font-weight:640;letter-spacing:-.15px}
.tsub{color:var(--dim);font-size:11.5px}
.ttiles{display:flex;flex-wrap:wrap;gap:10px}
.ttile{flex:0 1 190px;background:var(--panel);border:1px solid var(--bd);
border-radius:9px;padding:10px 12px 9px}
.ttile b{display:block;font-size:21px;font-weight:600;letter-spacing:-.4px;
font-variant-numeric:tabular-nums;line-height:1.15}
.ttile b em{font-style:normal;font-size:13px;color:var(--dim);font-weight:500}
.ttile span{display:block;margin-top:2px;font-size:11px;color:var(--mut)}
/* the latest-epoch row is context for the row above it, so it reads quieter:
   smaller numbers, its own rule, and a label that says what it is */
.tlatest{margin-top:13px;padding-top:12px;border-top:1px solid var(--bd)}
.tlab{display:block;font-size:9.5px;letter-spacing:.09em;text-transform:uppercase;
color:var(--dim);margin-bottom:8px}
/* two roles, held to across the card and the charts:
   amber = the working value, what the run just produced
   blue  = the benchmark it is measured against (its own peak; validation loss)
   validated on both panel surfaces -- lightness band, chroma, CVD dE 21.8
   protan / 22.6 tritan, normal-vision 23.3, contrast all pass */
.tlab .k{display:inline-block;width:12px;height:2px;border-radius:1px;
vertical-align:middle;margin:0 5px 0 14px}
.tlab .k.now{background:#c2872e}
.tlab .k.pk{background:#5b93cf}
/* Tracks share the row so four cards fit on one line; the CARD is what gets
   capped, not the track. Capping the track at 340px meant four could not fit
   at panel width and the fourth orphaned onto a row of its own -- but a 1fr
   track with no cap on the card was the original bug, where a lone card
   spanned the full width and smeared its sparkline flat. */
.mcards{display:grid;gap:12px;justify-content:start;
grid-template-columns:repeat(auto-fit,minmax(238px,1fr))}
.mcard{max-width:360px}
.mcard{background:var(--panel);border:1px solid var(--bd);border-radius:10px;
padding:11px 13px 9px;min-width:0}
.mcard:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
@media (max-width:430px){
  .mcards{grid-template-columns:1fr}
  .mhead{flex-wrap:wrap;gap:2px 10px}
}
.mhead{display:flex;align-items:baseline;gap:10px;margin-bottom:4px}
.mlab{font-size:11px;color:var(--mut);white-space:nowrap;overflow:hidden;
text-overflow:ellipsis;flex:1 1 auto;min-width:0}
.mnow{font-size:27px;font-weight:600;letter-spacing:-.7px;line-height:1.05;
color:#c2872e;font-variant-numeric:tabular-nums}
.mpv{flex:none;font-size:12.5px;color:#5b93cf;font-variant-numeric:tabular-nums;
font-weight:560}
.mpv em{font-style:normal;font-size:10px;color:var(--dim);margin-left:5px;
font-weight:500}
.mgap{margin-top:2px;font-size:11.5px;color:var(--mut);
font-variant-numeric:tabular-nums}
/* NOT .spk: the detection-sweep KPI chip is .kpi.ok.spk, and a bare
   .spk{height:44px} here clipped its value away with overflow:hidden --
   the chip rendered its label and nothing else. */
.mspk{display:block;width:100%;height:44px;margin-top:8px;
overflow:visible}
/* the signature: the benchmark is a rule at its own height, and the drop from
   it to the current point IS the shortfall -- not a badge describing one */
.mspk .pk{stroke:#5b93cf;stroke-width:1;stroke-dasharray:2 4;opacity:.6}
.mspk .gap{stroke:#5b93cf;stroke-width:1.5;opacity:.8;stroke-linecap:round}
.mspk .tr{fill:none;stroke:rgba(150,160,172,.42);stroke-width:1.5;
stroke-linejoin:round;stroke-linecap:round}
.mspk .pkd{fill:#5b93cf}
.mspk .now{fill:#c2872e;stroke:var(--panel);stroke-width:1.5}
.tmeters{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));
gap:14px 22px;margin-top:13px}
.tmnote{margin-top:7px;font-size:11px;color:var(--mut)}
.tmeter{margin-top:0}
.tmhead{display:flex;justify-content:space-between;align-items:baseline;
font-size:11.5px;color:var(--mut)}
.tmhead b{color:var(--tx);font-size:13.5px;font-variant-numeric:tabular-nums}
.tmhead b em{font-style:normal;color:var(--dim);font-weight:500}
/* a meter, not a chart mark: one hue on its own track */
.tmtrack{height:7px;border-radius:4px;background:rgba(130,140,150,.16);
margin:6px 0 5px;overflow:hidden}
.tmtrack i{display:block;height:100%;border-radius:4px;background:#c2872e;
transition:width .4s ease}
.tmfoot{font-size:11px;color:var(--dim)}

.tgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));
gap:12px;margin-bottom:14px}
/* below ~370px the 330px track is wider than the viewport and the whole page
   scrolls sideways; one column is the right answer, not a scrollbar */
@media (max-width:420px){.tgrid{grid-template-columns:1fr}}
.tfig{position:relative;background:var(--panel2);border:1px solid var(--bd);
border-radius:10px;padding:11px 12px 6px;min-width:0}
.tfig figcaption{font-size:11.5px;color:var(--mut);margin-bottom:6px;
display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.tleg{display:flex;gap:11px;margin-left:auto}
.tleg span{display:inline-flex;align-items:center;gap:5px;font-size:11px;
color:var(--mut)}
/* lines get a line key, never a filled box */
.tleg i{width:13px;height:2px;border-radius:1px}
.tsvg{width:100%;height:auto;display:block;overflow:visible}
.tsvg .grid line{stroke:rgba(130,140,150,.13);stroke-width:1}
.tsvg .tick{fill:var(--dim);font-size:9.5px;
font-variant-numeric:tabular-nums}
.tsvg .ylab{fill:var(--dim);font-size:9.5px;letter-spacing:.03em}
.tsvg .ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.tsvg .ctx{fill:none;stroke:rgba(130,140,150,.34);stroke-width:1.5}
.tsvg .mk{fill:#c2872e;stroke:var(--panel2);stroke-width:2}
.tsvg .mklab{fill:var(--mut);font-size:10px}
.tsvg .cross{stroke:rgba(150,160,172,.5);stroke-width:1;stroke-dasharray:3 3;
display:none;pointer-events:none}
.tsvg .hit{fill:transparent;cursor:crosshair}
.tsvg .dot{fill:var(--panel2);stroke-width:2;display:none}
.ttip{position:absolute;pointer-events:none;z-index:6;background:#0f1116;
border:1px solid var(--bd);border-radius:8px;padding:8px 10px;font-size:11.5px;
box-shadow:0 8px 22px rgba(0,0,0,.5);min-width:118px}
.ttip .tth{color:var(--dim);font-size:10px;letter-spacing:.05em;
text-transform:uppercase;margin-bottom:5px}
.ttip .ttr{display:flex;align-items:center;gap:7px;margin-top:3px}
.ttip .ttr i{width:11px;height:2px;border-radius:1px;flex:none}
.ttip .ttr b{font-variant-numeric:tabular-nums;font-size:12.5px}
.ttip .ttr span{color:var(--mut);font-size:11px}
.tempty{color:var(--dim);font-size:12px;padding:22px 0;text-align:center}

.tbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:2px 0 9px}
.tbar label{font-size:11px;color:var(--dim);text-transform:uppercase;
letter-spacing:.06em}
.tbar select{background:var(--panel2);color:var(--tx);border:1px solid var(--bd);
border-radius:7px;padding:5px 9px;font-size:12px;font-family:inherit}
.tnote{font-size:11px;color:var(--dim);flex:1 1 260px;min-width:0}
.tnote em{color:var(--mut);font-style:normal}

.thist{width:100%;border-collapse:collapse;font-size:12.5px}
.thist th{text-align:left;font-weight:600;font-size:10.5px;color:var(--dim);
text-transform:uppercase;letter-spacing:.06em;padding:0 10px 7px;
border-bottom:1px solid var(--bd)}
.thist td{padding:9px 10px;border-bottom:1px solid rgba(130,140,150,.07)}
.thist tr:last-child td{border-bottom:0}
.thist .num{text-align:right;font-variant-numeric:tabular-nums}
.thist .tn b{display:block;font-weight:600}
.thist .tn span{color:var(--dim);font-size:10.5px}
.tst{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;
color:var(--mut);white-space:nowrap}
.tst.live{color:var(--green)}
.tst.halt{color:var(--red)}
.tst.idle{color:var(--dim)}
.tcand{font-size:10.5px;color:var(--dim)}
/* the measured winner, said quietly: the registry column beside it carries
   the stronger claim and should keep the louder styling */
.bstar{display:inline-flex;align-items:center;gap:4px;font-size:11px;
color:var(--acc);white-space:nowrap}
.tbest{white-space:nowrap}
.tscroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.thist{min-width:640px}
/* the one cell in this table that leaves the page: it says where it goes */
.tcmtc{white-space:nowrap}
.tcmt{display:inline-flex;align-items:center;gap:3px;font-size:11px;
color:var(--acc);text-decoration:none;border:1px solid rgba(232,166,69,.28);
border-radius:6px;padding:2px 7px}
.tcmt:hover{background:rgba(232,166,69,.10)}
.tcmt:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.tcmt.none{color:var(--dim);border-color:transparent;padding:2px 0}
.tcmt .ext{font-size:9px;opacity:.8}
.tpage{display:flex;align-items:center;gap:10px;justify-content:flex-end;
margin-top:11px}
/* a bare display:flex beats the UA's [hidden]{display:none}, so pager.hidden
   had no visual effect and an unpaginated table still showed "1-3 of 3" */
.tpage[hidden]{display:none}
.tpage .tpn{font-size:11.5px;color:var(--dim);
font-variant-numeric:tabular-nums}
.tpb{background:var(--panel2);color:var(--tx);border:1px solid var(--bd);
border-radius:7px;width:28px;height:26px;font-size:13px;cursor:pointer;
line-height:1}
.tpb:disabled{color:var(--dim);cursor:default;opacity:.5}
.tpb:focus-visible,.tfig:focus-visible{outline:2px solid var(--acc);
outline-offset:2px}
.thid{margin-top:10px;font-size:11px;color:var(--dim)}
.tlead{font-size:11.5px;color:var(--mut);margin:0 0 9px}
.tmetric{font-size:12.5px;font-weight:620;color:var(--tx);letter-spacing:-.1px}
.trun{font-size:11px;color:var(--dim)}
@media (max-width:700px){
  /* wall clock is column 7 now that "best in project" sits at 6 -- an
     nth-child that does not move with the table hides the wrong column */
  .thist th:nth-child(7),.thist td:nth-child(7){display:none}
}
@media (prefers-reduced-motion:reduce){
  .tmtrack i{transition:none}
}
</style></head><body><div class="wrap">

<header>
  <!-- Who is reading sits with the title, not in the row below. It is context
       -- the answer to "whose session is this", asked once a day -- and it was
       standing between two controls, which is what made a row of two actions
       read as a row of seven. -->
  <div><h1>Street Dogs &middot; <span class="o">harvest to model</span></h1>
    <div class="sub">worldwide Mapillary survey &mdash; collecting, detecting,
    judging, training</div></div>
  <div class="hact">
    <!-- The ONE filled control here; every other thing in this row is
         somewhere to go or something to report, and dressing those as
         buttons too is what crowded it.
         It used to carry the queue depth. A number that big is a
         measurement, and a measurement on the one thing you press reads as
         a workload rather than a way in -- 1,922 is not an invitation. The
         depth is still on the page it leads to, counted the same way and
         next to the crops it is about. -->
    <a class="revbtn" id="revBtn" href="/audit/review"
       title="Judge detections one by one — dog or not a dog">
      <span class="rvf">&#9873;</span><b>Review</b></a>
    <!-- Navigation, not action: a mark and a word. The captions these carried
         ("what runs trained on", "invites & people") are worth reading once
         and cost width on every visit after, so they live in the title
         attribute now, where a first-time reader still finds them. -->
    <!--NAV--><!--/NAV-->
__LLMNAV__
    <span class="hgap"></span>
    <!-- What the page knows and when it knew it. The date is today on a page
         rebuilt hourly and the cadence never changes, so both moved into the
         title and the line says the one thing worth a glance: how old this is. -->
    <div class="upd" id="upd" data-at="__EPOCH__"><span class="dot" id="updDot"></span><span class="updt" id="updT" title="Rebuilt __NOW__ · refreshes on the hour">updated __CLOCK__</span><!--ADM--><button id="refreshBtn" class="rbtn" title="Re-scan the catalog + image counts now">↻ Refresh now</button><!--/ADM--></div>
    <!-- WHOSE SESSION THIS IS, last and behind a hairline, on this page and
         on every other page with a header. It stood between the nav and the
         status line before, so a name and a sign-out sat in the middle of a
         run of controls and the row read as six equal things instead of
         three kinds of thing. The divider arrives with the strip, so a
         signed-out reader gets neither. -->
    <!--ACCT--><!--/ACCT-->
  </div>
</header>

<!-- Scrolled past this, a screenful of the page has gone by and the header
     sheds everything nobody acts on. A sentinel, not a scroll handler: the
     browser reports the crossing once instead of the page measuring itself
     on every frame.
     It rides UNDER the header, not above it, and that is the whole trick.
     Above the header it stays put while folding takes 54px (140px narrow)
     out of a sticky element, and the browser's scroll anchoring answers that
     by moving the viewport the same distance -- straight back over a
     sentinel that had only just been crossed. The header then asked to
     unfold, was refused as a flutter, and stayed folded at the very top of
     the page with no title and no tagline. Down here the sentinel moves with
     the fold, the anchoring moves the viewport with it, and the two cancel:
     measured, the crossing point holds to within a pixel at every width. -->
<i class="scrollcue" id="scrollcue" aria-hidden="true"></i>

<div class="ring-row">
  <div class="ring">
    <svg width="140" height="140" viewBox="0 0 140 140">
      <defs><linearGradient id="rg" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#e8a645"/><stop offset="1" stop-color="#f5c570"/></linearGradient></defs>
      <circle cx="70" cy="70" r="60" fill="none" stroke="rgba(130,140,150,.16)" stroke-width="12"/>
      <circle id="ringfill" cx="70" cy="70" r="60" fill="none" stroke="url(#rg)" stroke-width="12"
        stroke-linecap="round" stroke-dasharray="377" stroke-dashoffset="377"/>
    </svg>
    <div class="ctr"><b>__PROG__%</b><span>downloaded</span></div>
  </div>
  <div class="kpis">__KPIS__</div>
</div>

<details class="fold sec" id="f-sys" open>
<summary class="sect">The machine <span id="syHint">cpu, memory and the card &mdash; every 2 s</span>
  <span class="syverdict" id="syVerdict"></span></summary>
<div class="panel">
  <div class="kpis sykpis">
    <div class="kpi spk"><div id="sySparkCpu" class="dspark"></div>
      <div class="kpi-label" title="busy share of all cores since the last reading, iowait counted as idle">cpu</div>
      <div class="kpi-val" id="syCpu">&mdash;</div>
      <div class="sysub" id="syLoad">&mdash;</div></div>
    <div class="kpi spk"><div id="sySparkMem" class="dspark"></div>
      <div class="kpi-label" title="MemTotal minus MemAvailable — the page cache is not counted as used">memory</div>
      <div class="kpi-val" id="syMem">&mdash;</div>
      <div class="sysub" id="sySwap">&mdash;</div></div>
    <div class="kpi spk"><div id="sySparkGpu" class="dspark"></div>
      <div class="kpi-label" title="share of the last 30 seconds the card had work in flight — sampled every second, because this workload runs in bursts a single reading lands between">gpu</div>
      <div class="kpi-val" id="syGpu">&mdash;</div>
      <div class="sysub" id="syVram">&mdash;</div></div>
    <div class="kpi spk"><div id="sySparkIo" class="dspark"></div>
      <!-- PSI `full`: the share of the last ten seconds in which EVERY task
           was stalled waiting on a disk. On this box it is the number that
           explains the others -- the gate runs with the GPU near zero
           because decoding 8000x4000 panoramas is what it is waiting for. -->
      <div class="kpi-label" title="share of the last 10 s in which every task on the box was stalled waiting on storage">io stall</div>
      <div class="kpi-val" id="syIo">&mdash;</div>
      <div class="sysub" id="syCpuStall">&mdash;</div></div>
  </div>
  <div class="symeta" id="syMeta"></div>
</div>
</details>

<details class="fold sec" id="f-detect" open>
<summary class="sect">Model sweeps <span id="stgHint">live, updates every 5 s while open</span>
  <!-- Two stages of one pipeline, so one section with a switch rather than
       two sections saying the same six things. The detector finds ground
       animals; the gate decides which of them are dogs. They run at different
       times over the same store, and the question "how far along is it" has
       the same shape for both. -->
  <span class="stagesw" id="stagesw" role="tablist">
    <button type="button" class="stagebtn on" data-stage="detect" role="tab" aria-selected="true">Detector</button>
    <button type="button" class="stagebtn" data-stage="gate" role="tab" aria-selected="false">Dog-bin gate</button>
    <!-- Same panel, next stage. The gate and the leash model differ in what
         they read and what they call the positive class, and in nothing the
         layout can see -- so one set of cards serves both and the labels are
         swapped, rather than a second copy that drifts. -->
    <button type="button" class="stagebtn" data-stage="leash" role="tab" aria-selected="false">Leash model</button>
  </span>
  <!-- one control slot, and the stage decides which run it drives -->
  <!--ADM--><span class="swctl" id="sweepCtl"><span class="swpill" id="sweepState">checking</span><button id="sweepBtn" class="rbtn sw" disabled>Checking&hellip;</button><button id="sweepRerun" class="rbtn sw" type="button" hidden>Re-run</button></span><!--/ADM-->
  <!--ADM--><span class="swctl" id="gateCtl" hidden><span class="swpill" id="gateState">checking</span><button id="gateBtn" class="rbtn sw" disabled>Checking&hellip;</button><button id="gateRerun" class="rbtn sw" type="button" hidden>Re-run</button></span><!--/ADM--></summary>
<div class="panel">
  <!-- status line ABOVE the cards, never instead of them: the layout below is
       always present and goes to em-dashes when idle, so nothing jumps when
       the sweep starts. #detOn is kept (and never hidden) as the cards' box. -->
  __STOREPATH__
  <div id="detOff" class="dnone dstat">sweep idle</div>
  <div class="dmeta" id="detArch" hidden></div>
  <div id="detOn">
    <!-- which model wrote what is on screen, beside the one a re-run would
         use: the thing to read before pressing Re-run -->
    <div class="smodel" id="detModel" hidden></div>
    <div class="kpis" style="margin-bottom:12px">
      <div class="kpi lead"><div class="kpi-label">Complete</div><div class="kpi-val" id="dhPct">—</div></div>
      <div class="kpi"><div class="kpi-label" title="images the detector has covered all-time, across every restart">Processed</div><div class="kpi-val" id="dhDone" style="font-size:19px">—</div></div>
      <div class="kpi"><div class="kpi-label">ETA</div><div class="kpi-val" id="dhEta" style="font-size:19px">—</div></div>
      <div class="kpi"><div class="kpi-label" title="images with at least one detection, all-time across every restart">Positives</div><div class="kpi-val" id="dhPos" style="font-size:19px">—</div></div>
      <div class="kpi ok spk"><div id="detSpark" class="dspark"></div><div class="kpi-label" title="throughput over the last 60 seconds">img/s (now)</div><div class="kpi-val" id="dhNow" style="font-size:19px">—</div></div>
      <div class="kpi"><div class="kpi-label" title="throughput over the last 15 minutes — the ETA is computed from this">img/s (sustained)</div><div class="kpi-val" id="dhSus" style="font-size:19px">—</div></div>
    </div>
    <div class="bar dmain"><div class="fill" id="dhFill" style="background:var(--acc)"></div></div>
    <div class="dcount" id="dhCount">—</div>
    <!-- secondary: this PROCESS's tally. The headline above is all-time. -->
    <div class="drun" id="dhRun">—</div>
    <div class="dgrid">
      <div><div class="dsub">Per drive</div><div id="detDrives"></div></div>
      <div><div class="dsub" id="detRegHead">Per region</div>
        <div id="detRegions" class="colbody" style="max-height:300px"></div></div>
    </div>
    <div class="dsub" id="detHealthHead" hidden>Classifier</div>
    <div id="detHealth"></div>
    <div id="detErrs"></div>
    <div class="dmeta" id="detMeta"></div>
    <!-- the one exception to "always visible": an empty grid is just dead
         space, so no crops keeps the muted line instead of blank tiles -->
    <div class="dcrophead" style="margin-top:16px">
      <div class="dsub">Live detections</div>
      <span class="dcropsub" id="dcropSub">random sample from the last minute</span>
      <button id="dcropShuffle" class="rbtn" title="draw a different random sample from the last minute">↻ Shuffle</button>
      <a href="/audit/review" class="rbtn nav rev" title="flag false positives in bulk — 50 or 100 per page">⚑ Review all</a>
    </div>
    <div class="dcrops" id="dcropGrid"></div>
  </div>

  <!-- The gate, in the same shapes. Not every card carries over: the gate has
       no per-drive lanes of its own and no live crops, and inventing an empty
       one for symmetry would be worse than leaving it out. -->
  <div id="gateOn" hidden>
    <div class="smodel" id="gModel" hidden></div>
    <div class="kpis" style="margin-bottom:12px">
      <div class="kpi lead"><div class="kpi-label">Complete</div><div class="kpi-val" id="gPct">—</div></div>
      <div class="kpi"><div class="kpi-label" title="detections the gate has judged">Judged</div><div class="kpi-val" id="gDone" style="font-size:19px">—</div></div>
      <div class="kpi"><div class="kpi-label">ETA</div><div class="kpi-val" id="gEta" style="font-size:19px">—</div></div>
      <!-- the counts behind the share go in the card's own title, filled in
           as the numbers arrive; a percentage cannot say whether it is drawn
           from a thousand boxes or four million -->
      <div class="kpi" id="gDogCard"><div class="kpi-label" id="gDogLbl">Called dog</div><div class="kpi-val" id="gDog" style="font-size:19px">—</div></div>
      <div class="kpi ok spk"><div id="gateSpark" class="dspark"></div><div class="kpi-label" title="boxes per second, measured by the run itself">boxes/s (now)</div><div class="kpi-val" id="gNow" style="font-size:19px">—</div></div>
      <div class="kpi"><div class="kpi-label" title="boxes per second over the whole run — the ETA is computed from this">boxes/s (sustained)</div><div class="kpi-val" id="gSus" style="font-size:19px">—</div></div>
    </div>
    <div class="bar dmain"><div class="fill" id="gFill" style="background:var(--acc)"></div></div>
    <div class="dcount" id="gCount">—</div>
    <div class="drun" id="gRun">—</div>
    <div class="dmeta" id="gMeta"></div>
    <div class="dmeta" id="gArch" hidden></div>
    <!-- The rejected pile is the one nothing downstream will ever look at
         again, so the way in has to be here, next to the number that made
         it. -->
    <div class="dcrophead" style="margin-top:14px">
      <div class="dsub">Rejected boxes</div>
      <span class="dcropsub" id="gAuditSub">sample what the gate threw away and
        count what it got wrong</span>
      <a href="/audit" class="rbtn nav rev" id="gAuditLink"
         title="judge a stratified sample of what this model decided">
        &#9873; Audit this model</a>
    </div>
  </div>
</div>
</details>

<details class="fold sec" id="f-training" open>
<summary class="sect">Training <span>what is training now, its curves, and the runs behind it</span></summary>
<div class="panel" id="trk"><!--TRK-->__TRAINING__<!--/TRK--></div>
</details>

<details class="fold sec" id="f-models" open>
<summary class="sect">Best models <span>one per Comet project — click a run to open it</span></summary>
<div class="panel">__MODELS__</div>
</details>

<details class="fold sec" id="f-board" open>
<summary class="sect">Pipeline tracker <span>drag a region between stages — saved automatically</span></summary>
<div class="board" id="board"></div>
</details>
<div class="toast" id="toast"></div>

__LB_HTML__

<details class="fold panel sec" id="f-cmd" open>
  <summary class="phead"><i></i><b>Generate commands</b><span class="phint">enter a region — drives auto-filled from where its data &amp; images live</span></summary>
  <div class="cmdbar">
    <input id="cmdRegion" list="cmdRegions" placeholder="region, e.g. Greenland" autocomplete="off">
    <datalist id="cmdRegions"></datalist>
    <button class="genbtn" id="cmdGen">Generate</button>
  </div>
  <div id="cmdOut"></div>
</details>

<details class="fold panel sec" id="f-map" open>
  <summary class="phead"><i></i><b>Atlas</b><span class="phint">where the harvest went, what the detector called a dog, what the gate kept, leashed vs unleashed, and each region's stage &mdash; click any country for its numbers</span></summary>
  <div class="mapbar">
    <button type="button" class="mchip on" data-l="harvest"
      title="Every Mapillary frame the harvest downloaded, binned by where it was taken. This is coverage — where you have looked, not what was found.">Harvest</button>
    <button type="button" class="mchip" data-l="dogs"
      title="Frames where the detection sweep called at least one dog with confidence 0.5 or better. Unreviewed model output, so some of these are goats, sheep and shadows.">Dog calls</button>
    <button type="button" class="mchip" data-l="rate"
      title="Dog calls ÷ harvest, per cell. Corrects for how hard each place was searched: a bright cell here means dogs were common in the frames, not just that many frames exist. Needs 30+ frames in a cell to show.">Hit rate</button>
    <button type="button" class="mchip" data-l="gate"
      title="Dog crops the dog/not-dog gate kept at p ≥ 0.5, placed where their frame was taken. Model-called and unreviewed — counts crops, so one frame can hold several dogs.">Dogs found</button>
    <button type="button" class="mchip" data-l="leash"
      title="The leash model on every kept crop: a cell leans orange where its crops were called unleashed, teal where they were called leashed. Model-called shares, not human verdicts — hover a cell for its counts.">Leashed vs unleashed</button>
    <label class="mtog" title="One marker per region, placed at the median of its frames. Its colour follows the layer; its stage and download progress are in the tooltip. Turn them off if they are in the way of the map."><input type="checkbox" id="mapRegions" checked> region markers</label>
    <label class="mtog" id="mapCleanWrap" title="Hides frames whose GPS cannot be right: points out at sea, and frames sitting a continent away from the rest of their own capture session. Untick to see them."><input type="checkbox" id="mapClean" checked> exclude GPS outliers</label>
    <input id="mapFind" list="cmdRegions" placeholder="fly to a region&hellip;" autocomplete="off"
      title="Jump the camera to a region">
    <button type="button" class="mreset" id="mapReset" title="Back to the whole world at the default zoom">Reset view</button>
  </div>
  <p class="maplede" id="mapLede">Every Mapillary frame the harvest downloaded, binned by where it was taken. This is coverage — where you have looked, not what was found.</p>
  <!-- The map roams on wheel, so hovering it while scrolling the page used to
       zoom the map instead. A scrim swallows wheel/drag until you opt in;
       echarts keeps roam:true and never has to be reconfigured. -->
  <div class="mapwrap">
    <div id="map" style="width:100%;height:520px"></div>
    <div class="mapgate" id="mapGate">
      <span class="mapgb">Click to interact &mdash; scroll to zoom, drag to pan</span>
    </div>
    <button class="rbtn maplock" id="mapLock" hidden>&#128274; Lock map</button>
    <div class="maphud" id="mapHud"></div>
    <div class="cpop" id="mapPop" hidden>
      <button type="button" class="cpx" id="mapPopX" aria-label="Close">&times;</button>
      <div class="cpbody" id="mapPopBody"></div>
    </div>
  </div>
  <div class="maplegend">
    <span class="mlmax" id="mapMin">1</span><i class="mramp" id="mapRamp"></i><span class="mlmax" id="mapMax"></span>
    <span id="mapRampLab">frames harvested per cell</span>
    <span class="mstats" id="mapStats"></span>
  </div></details>

<details class="fold panel sec" id="f-bars" open>
  <summary class="phead"><i></i><b>Ground animals by region</b></summary>
  <div id="bars" class="chart"></div></details>

<details class="fold sec" id="f-cards" open>
<summary class="sect">By region — download progress <span>downloaded ÷ ground-animal manifest</span></summary>
<div class="cards">__CARDS__</div>
</details>

<details class="fold sec" id="f-locs" open>
<summary class="sect">Where everything lives <span>which drive holds each region's parquet data vs its jpgs — colour marks the role, drives ordered biggest first</span></summary>
<div class="panel">__LOCS__</div>
</details>

<details class="fold sec" id="f-drives" open>
<summary class="sect">Drive health</summary>
<div class="panel">__DRIVES__</div>
</details>

<footer>Source: DuckDB catalog · downloaded jpgs ÷ ground-animal manifest rows<br>generated by tools/dashboard/dashboard.py</footer>
</div>

<script>
var D=__DATA__;
/* Progress ring. A round linecap paints half the stroke width PAST each end of
   the arc, so a naive dashoffset overstates the fill by a full stroke width
   (12px here) -- at 97.5% the 9.4px gap is swallowed and the two caps overlap,
   drawing a closed circle. Shorten the arc by that overhang so the ink matches
   the number, and drop to butt caps when the arc is too short to shorten. */
(function(){
  var C=2*Math.PI*60, cap=6;                    /* r=60, stroke-width 12 */
  var el=document.getElementById('ringfill');
  var pct=Math.max(0,Math.min(parseFloat("__PROG__")||0,100));
  var arc=C*pct/100;
  if(pct>=100){ el.setAttribute('stroke-linecap','butt'); el.setAttribute('stroke-dashoffset',0); }
  else if(arc>3*cap){ el.setAttribute('stroke-dashoffset',C-(arc-2*cap)); }
  else { el.setAttribute('stroke-linecap','butt'); el.setAttribute('stroke-dashoffset',C-arc); }
})();
/* mirrors human() in dashboard.py exactly -- see the note there */
/* "Last sweep: X · started … · promoted: Y (same model)" -- what made the
   results on screen, beside what a re-run would load. Escaped: the names
   come from files a person edits. */
function modelLine(what,had,when,best){
  function e(t){return String(t).replace(/[&<>"]/g,function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
  var s=what+': <b>'+e(had||'unknown')+'</b>'+(when?' \u00b7 '+e(when):'');
  if(best)s+=' \u00b7 promoted model: <b>'+e(best)+'</b> '+
    (had&&had===best
      ?'<span class="same">(same model \u2014 a re-run would use it again)</span>'
      :'<span class="diff">(different \u2014 a re-run would switch to it)</span>');
  return s;
}
function fmt(v){v=+v;if(v>=1e9)return (v/1e9).toFixed(2)+'B';if(v>=1e6)return (v/1e6).toFixed(2)+'M';if(v>=1e3)return (v/1e3).toFixed(2)+'K';return ''+v}
/* ── pipeline tracker board ── */
/* The stages are a SEQUENCE -- pending, extract, coverage, backfill,
   complete, downloading, downloaded -- so the colour says how far along a
   region is, not which of seven unrelated things it is. It used to be seven
   scattered hues, and two of them (#5b8fd6 coverage, #8b7fd6 extract) were
   6.9 OKLab units apart for an average reader and 0.2 apart for a red-green
   colourblind one: on the board that decides where every region stands, two
   columns were painted the same colour. Seven hues cannot be separated on a
   dark ground; a ramp does not have to be, because it climbs in lightness,
   which every kind of colour vision keeps.
   Grey is the absence of the ramp, which is what "not started" is. Green is
   kept for the end, because finished is a state and not a quantity. */
var STAGE_COLOR={pending:'#7d8893',extract:'#8a6529',coverage:'#a97c2e',
  backfill:'#c79536',complete:'#e0ae45',downloading:'#f5c570',
  downloaded:'#43b581'};
/* cards past this many stay in the column's scroll area (see .colbody max-height) */
/* Same ramp, same reason: how much of a thing is done is a magnitude. The
   old three-colour version reported 69% in the same red as 3% and 71% in the
   same amber as 98%, which is a claim about kind rather than degree. Full
   stays green -- done IS a state. */
function pctColor(p){return p>=100?'#43b581'
  :p>=75?'#e0ae45':p>=50?'#c79536':p>=25?'#a97c2e':'#8a6529'}
/* One sparkline, several cards. The detection panel grew its own and every
   later card that wanted the same thing would have copied the four details
   that make it read as a trend rather than a rendering fault: hold it back
   until there are enough points, resize on every draw because the KPI card
   is a grid track with no final width on first paint, run the line edge to
   edge, and pin the floor at zero so a flat series does not look like a
   cliff. Written once, they stay true everywhere.
   `cap` is the y-axis ceiling for a value with a known range: a percentage
   drawn against its own maximum shows noise at full scale, so 3% CPU would
   fill the card. Omit it and the axis follows the data, which is what a
   throughput wants. */
function mkSpark(el,color,cap){
  var ch=null;
  return function(vals){
    if(typeof echarts==='undefined'||!el)return;
    if(!vals||vals.length<4){el.style.display='none';return}
    el.style.display='';
    if(!ch)ch=echarts.init(el,null,{renderer:'canvas'});
    ch.resize();
    ch.setOption({backgroundColor:'transparent',animation:false,
      grid:{left:0,right:0,top:2,bottom:0},
      xAxis:{type:'category',show:false,boundaryGap:false,
             data:vals.map(function(_,i){return i})},
      yAxis:{type:'value',show:false,min:0,max:cap||null},
      tooltip:{show:false},
      series:[{type:'line',data:vals,symbol:'none',
        lineStyle:{width:1,color:color+'.55)'},
        areaStyle:{color:color+'.10)'}}]});
    return ch;
  };
}
var SPARK_ACC='rgba(232,166,69,',SPARK_OK='rgba(67,181,129,',
    SPARK_COOL='rgba(91,143,214,',SPARK_HOT='rgba(216,116,58,';
var COPY_SVG='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
/* Says what happened, in the toast. This page's three copy buttons are all
   icon-only, so copyOnto() -- which writes "Copied" onto the button and puts
   its label back -- would eat the glyph; the toast is where they can speak.
   They used to have a copyText() of their own that toasted, declared in the
   same scope as the one in COPY_JS below and shadowed by it, which left all
   three silent on success AND on failure. */
function copySay(t,what){
  copyText(t).then(function(ok){toast(ok?'copied '+what:'copy failed')});
}
var boardEl=document.getElementById('board'),toastEl=document.getElementById('toast'),dragKey=null,toastT;
function toast(t){toastEl.textContent=t;toastEl.classList.add('show');clearTimeout(toastT);toastT=setTimeout(function(){toastEl.classList.remove('show')},1700)}
function bcard(r){
  var d=document.createElement('div');d.className='rc';d.draggable=true;d.dataset.key=r.key;
  d.innerHTML='<div class="rn"><span class="nm">'+r.name+'</span><button type="button" class="cp" title="Copy &quot;'+r.key+'&quot;" aria-label="Copy region name">'+COPY_SVG+'</button></div><div class="rs"><span>'+fmt(r.downloaded)+' / '+fmt(r.dogs)+'</span><span class="rpc">'+r.pct+'%</span></div><div class="mini"><i style="width:'+Math.min(r.pct,100)+'%;background:'+pctColor(r.pct)+'"></i></div>';
  var cp=d.querySelector('.cp');cp.draggable=false;
  cp.addEventListener('mousedown',function(e){e.stopPropagation()});
  cp.addEventListener('click',function(e){e.stopPropagation();e.preventDefault();copySay(r.key,r.key)});
  d.addEventListener('dragstart',function(e){dragKey=r.key;d.classList.add('drag');e.dataTransfer.effectAllowed='move';try{e.dataTransfer.setData('text/plain',r.key)}catch(_){}});
  d.addEventListener('dragend',function(){d.classList.remove('drag')});
  return d;
}
function brender(data){
  boardEl.innerHTML='';var by={};data.stages.forEach(function(s){by[s]=[]});
  data.regions.forEach(function(r){(by[r.stage]||by.pending).push(r)});
  data.stages.forEach(function(s){
    var col=document.createElement('div');col.className='col s-'+s;col.dataset.stage=s;
    var items=(by[s]||[]).sort(function(a,b){return b.dogs-a.dogs});
    col.innerHTML='<h3><span class="lab"><span class="dotc" style="background:'+STAGE_COLOR[s]+'"></span>'+data.labels[s]+'</span><span class="cnt">'+items.length+'</span></h3>';
    var body=document.createElement('div');body.className='colbody';
    items.forEach(function(r){body.appendChild(bcard(r))});
    col.appendChild(body);
    col.addEventListener('dragover',function(e){e.preventDefault();col.classList.add('over')});
    col.addEventListener('dragleave',function(){col.classList.remove('over')});
    col.addEventListener('drop',function(e){e.preventDefault();col.classList.remove('over');if(dragKey)bmove(dragKey,s)});
    boardEl.appendChild(col);
  });
  var cl=document.getElementById('cmdRegions');
  if(cl)cl.innerHTML=data.regions.map(function(r){return '<option value="'+r.key+'">'+(r.name||r.key)+'</option>'}).join('');
}
function bmove(key,stage){
  fetch('/api/board',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({region:key,stage:stage})}).then(function(r){return r.json()}).then(function(j){if(j&&j.ok){toast(key.replace(/_/g,' ')+' → '+stage.replace(/_/g,' '));bload()}else toast('save failed')}).catch(function(){toast('save failed (offline?)')});
}
function bload(){fetch('/api/board').then(function(r){return r.json()}).then(brender).catch(function(){boardEl.innerHTML='<div style="color:#69727d;padding:18px">board API unavailable — is the server running?</div>'})}
if(boardEl)bload();
/* ── how old is what you are looking at ── */
(function(){
  var box=document.getElementById('upd'),dot=document.getElementById('updDot'),
      txt=document.getElementById('updT');
  if(!box||!dot||!txt)return;
  var at=parseInt(box.getAttribute('data-at'),10);
  if(!at)return;
  var stamp=txt.textContent.replace('updated ','').trim();
  function paint(){
    var mins=Math.round((Date.now()/1000-at)/60);
    /* the rebuild is hourly, so an hour and a bit is still on time */
    dot.className='dot'+(mins<75?'':(mins<360?' aging':' stale'));
    txt.textContent=mins<75?('updated '+stamp)
      :(mins<1440?('updated '+Math.round(mins/60)+'h ago')
                 :('updated '+Math.round(mins/1440)+'d ago'));
    txt.title=(mins<75?'Rebuilt':'Last rebuilt')+' at '+stamp+
      ' · refreshes on the hour';
  }
  paint();setInterval(paint,30000);
})();
/* ── force refresh ── */
var rbtn=document.getElementById('refreshBtn');
function refreshNow(){
  if(!rbtn||rbtn.disabled)return;
  var t0=Date.now(),tick;
  rbtn.disabled=true;rbtn.innerHTML='<span class="spin">↻</span> Refreshing… 0s';
  tick=setInterval(function(){rbtn.innerHTML='<span class="spin">↻</span> Refreshing… '+Math.round((Date.now()-t0)/1000)+'s';},1000);
  function stop(msg){clearInterval(tick);rbtn.disabled=false;rbtn.innerHTML='↻ Refresh now';if(msg)toast(msg);}
  function poll(){fetch('/api/refresh').then(function(r){return r.json()}).then(function(s){
    if(s.running){setTimeout(poll,2500);}
    else if(s.error){stop('refresh failed: '+s.error);}
    else{clearInterval(tick);toast('refreshed ✓');setTimeout(function(){location.reload()},400);}
  }).catch(function(){setTimeout(poll,3000)});}
  fetch('/api/refresh',{method:'POST'}).then(function(r){return r.json()}).then(function(j){if(j&&j.error){stop('refresh failed');return;}poll();}).catch(function(){stop('refresh failed (offline?)')});
}
if(rbtn)rbtn.addEventListener('click',refreshNow);
/* ── copy the store path ── */
(function(){
  var b=document.getElementById('storeCp'),p=document.getElementById('storePath');
  if(b&&p) b.addEventListener('click',function(e){
    e.preventDefault(); copySay(p.textContent.trim(),'the database path');
  });
})();
/* ── command generator ── */
var cmdRegion=document.getElementById('cmdRegion'),cmdOut=document.getElementById('cmdOut'),cmdGen=document.getElementById('cmdGen');
function esc(s){return (''+s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
__COPY_JS__
__LB_JS__
/* ── training tracker: crosshair + tooltip, one readout for every series ── */
/* Split deliberately. Opening a past run replaces only the detail region, so
   it re-binds CHARTS alone; calling the whole initialiser there re-entered the
   selection-restore at its tail and openRun called itself forever. */
function bindCharts(){
  var figs=document.querySelectorAll('.tfig[data-chart]');
  Array.prototype.forEach.call(figs,function(fig){
    var spec;
    try{ spec=JSON.parse(fig.getAttribute('data-chart')); }catch(e){ return; }
    if(!spec||!spec.series||!spec.series.length) return;
    var svg=fig.querySelector('svg'), cross=fig.querySelector('.cross'),
        tip=fig.querySelector('.ttip'), hit=fig.querySelector('.hit');
    if(!svg||!hit) return;
    /* one dot per series, so the reader sees which point is being read */
    var dots=spec.series.map(function(s){
      var c=document.createElementNS('http://www.w3.org/2000/svg','circle');
      c.setAttribute('class','dot'); c.setAttribute('r','4');
      c.setAttribute('stroke',s.color); svg.appendChild(c); return c;
    });

    function idxFor(clientX){
      var box=svg.getBoundingClientRect();
      /* viewBox units, not pixels: the svg scales with the column */
      var vb=svg.viewBox.baseVal.width||780;
      var ux=(clientX-box.left)*(vb/box.width);
      var f=(ux-spec.x0)/spec.w;
      return Math.max(0,Math.min(spec.n-1,Math.round(f*(spec.n-1))));
    }
    function xOf(i){
      return spec.x0+(spec.n>1?spec.w*(i/(spec.n-1)):spec.w/2);
    }
    function show(clientX){
      var i=idxFor(clientX), x=xOf(i);
      cross.setAttribute('x1',x); cross.setAttribute('x2',x);
      /* NOT '' -- clearing the inline style falls back to the stylesheet,
         where these start at display:none, so the crosshair never appeared */
      cross.style.display='block';
      /* values ARE reachable without this -- the history table below holds
         every run's numbers, and the best epoch is direct-labelled */
      while(tip.firstChild) tip.removeChild(tip.firstChild);
      var head=document.createElement('div');
      head.className='tth';
      head.appendChild(document.createTextNode('epoch '+(i+1)));
      tip.appendChild(head);
      spec.series.forEach(function(s,k){
        var v=s.values[i];
        var row=document.createElement('div'); row.className='ttr';
        var key=document.createElement('i'); key.style.background=s.color;
        var val=document.createElement('b');
        /* series names come from directory names -- untrusted text */
        val.appendChild(document.createTextNode(
          v===null||v===undefined?'--':(+v).toFixed(4)));
        var nm=document.createElement('span');
        nm.appendChild(document.createTextNode(s.name));
        row.appendChild(key); row.appendChild(val); row.appendChild(nm);
        tip.appendChild(row);
        var d=dots[k];
        if(v===null||v===undefined){ d.style.display='none'; return; }
        d.setAttribute('cx',x);
        d.setAttribute('cy',yAt(s,i));
        d.style.display='block';
      });
      tip.hidden=false;
      var box=svg.getBoundingClientRect(), fb=fig.getBoundingClientRect();
      var px=box.left-fb.left+(x/(svg.viewBox.baseVal.width||780))*box.width;
      var tw=tip.offsetWidth;
      tip.style.left=Math.max(4,Math.min(fb.width-tw-4,px+12))+'px';
      tip.style.top='34px';
    }
    /* the y a value maps to, recomputed from the same range the server used */
    var all=[];
    spec.series.forEach(function(s){ s.values.forEach(function(v){
      if(v!==null&&v!==undefined) all.push(v); }); });
    var lo=Math.min.apply(null,all), hi=Math.max.apply(null,all);
    var lo0=lo;
    if(hi-lo<1e-9){ var p=Math.max(Math.abs(hi)*0.05,0.01); lo-=p; hi+=p; }
    else { var pad=(hi-lo)*0.08; lo-=pad; hi+=pad; }
    /* Python's _nice() clamps the low end to 0 for non-negative data. Without
       the same clamp here the axes differ and the hover dot sits off the line
       on every loss chart. */
    if(lo0>=0&&lo<0) lo=0;
    function yAt(s,i){
      var v=s.values[i];
      return spec.top+spec.h-spec.h*((v-lo)/((hi-lo)||1));
    }

    function hide(){
      cross.style.display='none'; tip.hidden=true;
      dots.forEach(function(d){ d.style.display='none'; });
    }
    hit.addEventListener('pointermove',function(e){ show(e.clientX); });
    hit.addEventListener('pointerleave',hide);
    /* keyboard gets the same readout as the pointer */
    fig.tabIndex=0;
    var kb=0;
    fig.addEventListener('keydown',function(e){
      if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight') return;
      kb=Math.max(0,Math.min(spec.n-1,kb+(e.key==='ArrowRight'?1:-1)));
      e.preventDefault();
      var box=svg.getBoundingClientRect();
      show(box.left+(xOf(kb)/(svg.viewBox.baseVal.width||780))*box.width);
    });
    fig.addEventListener('blur',hide);
  });

  /* filter and pagination are ONE pass: paging the raw row list would page
     rows the filter has already removed, and the reader would land on an
     empty page 3 of a two-row project. */
}

function initTracker(){
  bindCharts();
  var sel=document.getElementById('tproj'),
      rows=[].slice.call(document.querySelectorAll('.thist tbody tr')),
      pager=document.querySelector('.tpage'),
      pnum=pager&&pager.querySelector('.tpn'),
      PER=8, page=0;
  function draw(){
    var want=sel?sel.value:'';
    var keep=rows.filter(function(tr){
      return !want||tr.getAttribute('data-proj')===want;
    });
    var pages=Math.max(1,Math.ceil(keep.length/PER));
    if(page>=pages) page=pages-1;
    if(page<0) page=0;
    rows.forEach(function(tr){ tr.style.display='none'; });
    keep.slice(page*PER,(page+1)*PER).forEach(function(tr){
      tr.style.display='';
    });
    if(pager){
      pager.hidden=pages<2;
      if(pnum){
        while(pnum.firstChild) pnum.removeChild(pnum.firstChild);
        pnum.appendChild(document.createTextNode(
          (page*PER+1)+'\u2013'+Math.min(keep.length,(page+1)*PER)+
          ' of '+keep.length));
      }
      [].forEach.call(pager.querySelectorAll('.tpb'),function(b){
        var d=+b.getAttribute('data-d');
        b.disabled=(d<0&&page===0)||(d>0&&page>=pages-1);
      });
    }
  }
  if(pager){
    [].forEach.call(pager.querySelectorAll('.tpb'),function(b){
      b.addEventListener('click',function(){
        page+=+b.getAttribute('data-d'); draw();
      });
    });
  }
  if(sel) sel.addEventListener('change',function(){ page=0; draw(); });
  if(rows.length) draw();
  /* Clicking a run opens its metrics in the same region the live run uses --
     one detail view, not a second layout that could drift from it. The key is
     project/name and the server resolves it against the runs it already
     discovered; a path from the client is never accepted. */
  var det=document.getElementById('trkdet');
  /* Controls that appear inside a swapped-in detail region. Called after every
     swap, because innerHTML threw the old nodes and their listeners away. */
  /* ── the frame viewer ──────────────────────────────────────────────────
     A tile is a crop around the box. This is the street it came out of, with
     the box drawn where the model put it and every labelled box beside it --
     which is what separates a duplicate from a misplaced box from a dog that
     is not there. Built once and kept on <body>, because the detail region it
     is opened from is replaced wholesale on every refresh. The list it steps
     through is a SNAPSHOT of the tiles under the chip that was on when it
     opened, so a refresh behind it can neither close it nor reorder it. */
  var wfv=(function(){
    var NS='http://www.w3.org/2000/svg';
    var el,svg,img,gb,title,note,at,bz,bp,bn,bx,msg,kf;
    var key='',list=[],pos=0,whole=false,cur=null,seq=0,back=null,ov='';
    function mk(tag,cls,txt){
      var n=document.createElement(tag);
      if(cls)n.className=cls;
      if(txt!=null)n.textContent=txt;
      return n;
    }
    function build(){
      el=mk('div','wfv');
      el.hidden=true;
      el.setAttribute('role','dialog');
      el.setAttribute('aria-modal','true');
      el.setAttribute('aria-label','where the model put the box');
      el.innerHTML='<div class="wfvbar"><div class="wfvhead">'+
        '<div class="wfvtitle"></div><div class="wfvnote"></div></div>'+
        '<div class="wfvctl">'+
        '<button type="button" class="wfvz" aria-pressed="false" '+
        'title="show the whole frame, or zoom back to the box (Z)">whole frame</button>'+
        '<button type="button" class="wfvp" aria-label="previous mistake">&lsaquo;</button>'+
        '<span class="wfvat"></span>'+
        '<button type="button" class="wfvn" aria-label="next mistake">&rsaquo;</button>'+
        '<button type="button" class="wfvx" aria-label="close">&times;</button>'+
        '</div></div>'+
        '<div class="wfvstage"><svg class="wfvsvg" xmlns="'+NS+'" '+
        'preserveAspectRatio="xMidYMid meet" aria-hidden="true">'+
        '<image class="wfvimg" preserveAspectRatio="none"></image>'+
        '<g class="wfvbox"></g></svg><div class="wfvmsg"></div></div>'+
        '<div class="wfvkey">'+
        '<span class="wfvk"><i class="inv"></i>invented: it drew this, the labels have nothing here</span>'+
        '<span class="wfvk"><i class="mis"></i>missed: labelled, never found</span>'+
        '<span class="wfvk"><i class="bdf"></i>its box, on a dog it found</span>'+
        '<span class="wfvk"><i class="bdl"></i>that dog&rsquo;s label</span>'+
        '<span class="wfvk wfvfnd"><i class="fnd"></i>labelled, and found</span>'+
        '<span class="wfvhint">&larr; &rarr; step &middot; Z zoom &middot; Esc close</span>'+
        '</div>';
      document.body.appendChild(el);
      svg=el.querySelector('.wfvsvg');
      img=el.querySelector('.wfvimg');
      gb=el.querySelector('.wfvbox');
      title=el.querySelector('.wfvtitle');
      note=el.querySelector('.wfvnote');
      at=el.querySelector('.wfvat');
      bz=el.querySelector('.wfvz');
      bp=el.querySelector('.wfvp');
      bn=el.querySelector('.wfvn');
      bx=el.querySelector('.wfvx');
      msg=el.querySelector('.wfvmsg');
      kf=el.querySelector('.wfvfnd');
      bx.addEventListener('click',close);
      bp.addEventListener('click',function(){step(-1)});
      bn.addEventListener('click',function(){step(1)});
      bz.addEventListener('click',toggle);
      svg.addEventListener('click',toggle);
      /* the dim margin around everything is the backdrop */
      el.addEventListener('click',function(e){if(e.target===el)close()});
      img.addEventListener('load',function(){if(cur)msg.textContent=''});
      img.addEventListener('error',function(){
        if(cur)msg.textContent='the frame is no longer on disk';
      });
      /* capture phase, so a key the viewer answers is not ALSO handled by
         whatever the page behind it listens for */
      document.addEventListener('keydown',function(e){
        if(el.hidden)return;
        var k=e.key;
        if(k==='Escape')close();
        else if(k==='ArrowLeft')step(-1);
        else if(k==='ArrowRight')step(1);
        else if(k==='z'||k==='Z')toggle();
        else if(k==='Tab'){
          /* keep focus inside the dialog: it is modal, and a tab that walks
             off into the page behind it lands on controls you cannot see */
          var bs=[bz,bp,bn,bx].filter(function(b){return !b.disabled});
          var i=bs.indexOf(document.activeElement);
          if(i<0||(e.shiftKey?i===0:i===bs.length-1)){
            (e.shiftKey?bs[bs.length-1]:bs[0]).focus();
          }else return;
        }else return;
        e.preventDefault();
        e.stopPropagation();
      },true);
    }
    function rect(b,cls){
      var r=document.createElementNS(NS,'rect');
      r.setAttribute('x',b[0]);
      r.setAttribute('y',b[1]);
      r.setAttribute('width',Math.max(1,b[2]-b[0]));
      r.setAttribute('height',Math.max(1,b[3]-b[1]));
      r.setAttribute('class',cls);
      r.setAttribute('vector-effect','non-scaling-stroke');
      return r;
    }
    function clear(){while(gb.firstChild)gb.removeChild(gb.firstChild)}
    function draw(){
      clear();
      var cls={invented:'inv',missed:'mis',found:'fnd',label:'fnd',
        boxed_differently:'bdf',paired:'bdl'};
      /* the selected box goes on last, so it is never under one it overlaps */
      (cur.boxes||[]).slice().sort(function(a,b){
        return (a.sel?1:0)-(b.sel?1:0);
      }).forEach(function(x){
        if(!x.box||x.box.length!==4)return;
        var s=x.sel?' sel':'';
        gb.appendChild(rect(x.box,'halo'+s));
        gb.appendChild(rect(x.box,(cls[x.kind]||'fnd')+s));
      });
    }
    /* Zoomed is the default: a 70px dog in a 1280px street is the thing you
       came to look at. The window keeps the frame's own shape, is never less
       than a third of the frame -- the surroundings are half the diagnosis --
       and is clamped inside the picture. */
    function view(){
      if(!cur)return;
      var W=cur.w,H=cur.h,b=cur.sel&&cur.sel.box,x=0,y=0,w=W,h=H;
      var can=!!(b&&b.length===4);
      if(!whole&&can){
        var cx=(b[0]+b[2])/2,cy=(b[1]+b[3])/2;
        w=Math.max((b[2]-b[0])*5,W*0.35);
        h=Math.max((b[3]-b[1])*5,H*0.35);
        if(w/h>W/H)h=w*H/W;else w=h*W/H;
        w=Math.min(W,w);
        h=Math.min(H,h);
        x=Math.max(0,Math.min(W-w,cx-w/2));
        y=Math.max(0,Math.min(H-h,cy-h/2));
      }
      svg.setAttribute('viewBox',[x,y,w,h].map(function(v){
        return +v.toFixed(1);
      }).join(' '));
      var wide=whole||!can;
      svg.classList.toggle('wide',wide);
      bz.setAttribute('aria-pressed',wide?'true':'false');
      bz.disabled=!can;
    }
    function toggle(){if(!cur)return;whole=!whole;view()}
    function head(){
      title.textContent='';
      var s=cur.sel||{},det=cur.task==='detect';
      if(det){
        var inv=s.kind==='invented',bd=s.kind==='boxed_differently';
        title.appendChild(mk('span',inv?'wrsaid':bd?'wrbd':'wrwas',
          inv?'invented':bd?'found, boxed differently':'missed'));
        title.appendChild(document.createTextNode(' a '+(s.cls||'box')+' · '+
          (s.p!=null?Math.round(s.p*100)+'% sure':'never fired')));
      }else{
        title.appendChild(mk('span','wrwas',''+(s.true==null?'':s.true)));
        title.appendChild(document.createTextNode(' → '));
        title.appendChild(mk('span','wrsaid',''+(s.pred==null?'':s.pred)));
        title.appendChild(document.createTextNode(' · '+
          Math.round((s.p||0)*100)+'% sure'));
      }
      title.appendChild(mk('span','wfvdim',' · '+cur.name+
        (cur.others?(' · '+cur.others+' more wrong in this frame'):'')));
      note.textContent=cur.note||'';
      /* found is only claimed when the cache kept every mistake; otherwise
         the server says label, and so does the key */
      kf.lastChild.textContent=(cur.boxes||[]).some(function(x){
        return x.kind==='label';
      })?'labelled':'labelled, and found';
      el.classList.toggle('plain',!det);
    }
    function show(){
      var i=list[pos],mine=++seq;
      at.textContent=(pos+1)+' / '+list.length;
      bp.disabled=bn.disabled=list.length<2;
      cur=null;
      title.textContent='';
      note.textContent='';
      clear();
      img.removeAttribute('href');
      msg.textContent='loading…';
      var q='?key='+encodeURIComponent(key)+'&i='+i;
      fetch('/api/training/wrongframe'+q)
        .then(function(r){if(!r.ok)throw new Error(r.status);return r.json()})
        .then(function(d){
          if(mine!==seq)return;   /* stepped on again before this arrived */
          cur=d;
          img.setAttribute('width',d.w);
          img.setAttribute('height',d.h);
          img.setAttribute('href','/api/training/wrongframe.jpg'+q);
          head();
          draw();
          view();
        })
        .catch(function(){
          if(mine===seq)msg.textContent='could not load this frame';
        });
    }
    function step(d){
      if(list.length<2)return;
      pos=(pos+d+list.length)%list.length;
      show();
    }
    function open(k,l,p,from){
      if(!el)build();
      if(!l||!l.length)return;
      key=k;
      list=l.slice();
      pos=Math.max(0,Math.min(list.length-1,p));
      back=from||null;
      if(el.hidden){
        ov=document.body.style.overflow||'';
        document.body.style.overflow='hidden';   /* freeze the page behind */
      }
      el.hidden=false;
      show();
      bx.focus();
    }
    function close(){
      if(!el||el.hidden)return;
      el.hidden=true;
      seq++;                          /* a fetch still in flight is dropped */
      cur=null;
      img.removeAttribute('href');
      document.body.style.overflow=ov;    /* restore, don't assume '' */
      /* back to the tile it came from -- unless a refresh replaced it */
      if(back&&document.contains(back))back.focus();
      back=null;
    }
    return {open:open};
  })();
  /* The chips and the matrix are two views of one fact, so they drive each
     other: picking a direction filters the grid, and clicking an off-diagonal
     cell of the matrix picks that direction. */
  function wireWrong(){
    var wrap=document.getElementById('wrong');
    if(!wrap)return;
    var chips=wrap.querySelectorAll('.wrchip'),
        tiles=[].slice.call(wrap.querySelectorAll('.wrtile')),
        grid=wrap.querySelector('.wrgrid'),
        at=wrap.querySelector('.wrat'),
        navs=wrap.querySelectorAll('.wrnav'),
        group='',page=0;
    /* rows x whatever the grid is currently laying out, so a page is always a
       whole number of rows and the panel never changes height mid-flick */
    function perPage(){
      var cols=getComputedStyle(grid).gridTemplateColumns.split(' ').length;
      return Math.max(1,cols)*2;
    }
    function draw(){
      var mine=tiles.filter(function(t){return !group||t.dataset.g===group});
      var per=perPage(),pages=Math.max(1,Math.ceil(mine.length/per));
      if(page>=pages)page=pages-1;
      if(page<0)page=0;
      var lo=page*per,hi=lo+per;
      tiles.forEach(function(t){t.hidden=true});
      mine.slice(lo,hi).forEach(function(t){t.hidden=false});
      at.textContent=mine.length?
        ((lo+1)+'\u2013'+Math.min(hi,mine.length)+' of '+mine.length.toLocaleString()):
        'none';
      navs[0].disabled=page<=0;
      navs[1].disabled=page>=pages-1;
      [].forEach.call(chips,function(c){c.classList.toggle('on',c.dataset.g===group)});
    }
    function show(g){group=g;page=0;draw()}
    [].forEach.call(chips,function(c){
      c.addEventListener('click',function(){show(c.dataset.g)});
    });
    [].forEach.call(navs,function(b){
      b.addEventListener('click',function(){page+=(+b.dataset.d);draw()});
    });
    /* the column count changes with the viewport, so the page size does too */
    addEventListener('resize',draw);

    /* Flagging says the DATASET is wrong here, not the model. It is the one
       control on a panel that is otherwise all report, so it looks like one
       and it is reversible -- this is a judgement about someone else's
       judgement and it will sometimes be the one that is wrong. */
    var tally=document.getElementById('wrflagn'),
        run=(document.querySelector('.wrwrap')||{}).dataset||{};
    function saytally(n){
      if(!tally)return;
      tally.hidden=!n;
      tally.textContent=n?(n.toLocaleString()+' flagged for removal'):'';
    }
    [].forEach.call(wrap.querySelectorAll('.wrflag'),function(b){
      b.addEventListener('click',function(e){
        e.stopPropagation();
        var had=b.classList.contains('on'),tile=b.closest('.wrtile');
        b.disabled=true;
        b.classList.toggle('on',!had);
        if(tile)tile.classList.toggle('flagged',!had);
        fetch('/api/training/relabel',{method:'POST',
          headers:{'Content-Type':'application/json'},
          body:JSON.stringify(had?{file:b.dataset.f,remove:true}:{
            file:b.dataset.f,was:b.dataset.was,should:b.dataset.should,
            dataset:run.dataset||'',run:run.run||''})})
          .then(function(r){return r.json()})
          .catch(function(){return null})
          .then(function(j){
            b.disabled=false;
            if(!j||!j.ok){
              /* an optimistic mark the server refused is a lie about what is
                 recorded, so put it back */
              b.classList.toggle('on',had);
              if(tile)tile.classList.toggle('flagged',had);
              return;
            }
            saytally(j.total);
          });
      });
    });
    /* the picture opens its whole frame, and steps through the tiles under
       the chip that is on -- the same set, in the same order, as the grid */
    [].forEach.call(wrap.querySelectorAll('.wropen'),function(b){
      b.addEventListener('click',function(){
        var mine=tiles.filter(function(t){return !group||t.dataset.g===group}),
            idx=mine.map(function(t){return +t.dataset.i}),
            me=+b.closest('.wrtile').dataset.i;
        wfv.open(wrap.dataset.run||'',idx,idx.indexOf(me),b);
      });
    });
    saytally(wrap.querySelectorAll('.wrflag.on').length);
    draw();
    /* an off-diagonal cell IS a direction: true class down the column,
       predicted across the row -- the same pair the chips are keyed on */
    var cx=document.querySelector('.cxscroll table.cx');
    if(cx){
      var rows=cx.querySelectorAll('tbody tr'),
          heads=cx.querySelectorAll('thead tr:last-child .cxt');
      [].forEach.call(rows,function(tr,i){
        var pred=tr.querySelector('.cxl'), cells=tr.querySelectorAll('.cxc');
        [].forEach.call(cells,function(td,j){
          if(i===j||!heads[j]||!pred)return;
          var g=heads[j].textContent.trim()+'|'+pred.textContent.trim();
          if(!wrap.querySelector('.wrchip[data-g="'+g.replace(/"/g,'\\"')+'"]'))return;
          td.classList.add('err');
          td.title=(td.title?td.title+' ':'')+'\u2014 click to see them';
          td.addEventListener('click',function(){
            show(g);
            wrap.scrollIntoView({block:'start',
              behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?
                'auto':'smooth'});
          });
        });
      });
    }
  }
  function wireDetail(){
    var back=document.getElementById('trkBack');
    if(back) back.addEventListener('click',function(){
      window.__trkSel=null;
      var d=document.getElementById('trkdet');
      if(d) delete d.dataset.run;
      refreshTracker(true);
    });
    var cmp=document.getElementById('trkCmp');
    if(cmp) cmp.addEventListener('change',function(){
      var b=cmp.value; if(!b) return;
      openDiff(cmp.getAttribute('data-a'),b);
    });
  }
  function openDiff(a,b){
    if(!det) return;
    fetch('/api/training/diff?a='+encodeURIComponent(a)
          +'&b='+encodeURIComponent(b))
      .then(function(r){return r.json()}).then(function(j){
        if(!j||!j.html) return;
        det.innerHTML=j.html;
        /* the comparison is a view of the run that is still selected, so the
           selection and the periodic refresh both stay on it */
        bindCharts();
        wireDetail();
        wireWrong();
      }).catch(function(){});
  }
  function openRun(key,tr,quiet){
    if(!det) return;
    /* A finished run's detail does not change while you look at it, so a
       refresh that finds the same one already open leaves the DOM alone --
       every rebuild reset the mistake grid to page one and dropped the
       filter, on a 30 second timer. */
    if(quiet&&det.dataset.run===key&&det.firstChild){
      [].forEach.call(document.querySelectorAll('.thist tbody tr'),
        function(x){ x.classList.toggle('sel',x===tr); });
      return;
    }
    fetch('/api/training/run?key='+encodeURIComponent(key))
      .then(function(r){return r.json()}).then(function(j){
        if(!j||!j.html) return;
        det.innerHTML=j.html;
        det.dataset.run=key;
        window.__trkSel=key;
        [].forEach.call(document.querySelectorAll('.thist tbody tr'),
          function(x){ x.classList.toggle('sel',x===tr); });
        bindCharts();
        wireDetail();
        wireWrong();
        if(!quiet)det.scrollIntoView({block:'nearest',
          behavior:(matchMedia('(prefers-reduced-motion:reduce)').matches
                    ?'auto':'smooth')});
      }).catch(function(){});
  }
  [].forEach.call(document.querySelectorAll('.thist tbody tr'),function(tr){
    var key=tr.getAttribute('data-key');
    if(!key) return;
    /* the Comet cell is a real link. Without this the click both opened
       Comet in a tab and expanded the run below, on a page the reader was
       leaving anyway. */
    tr.addEventListener('click',function(e){
      if(e.target&&e.target.closest&&e.target.closest('a')) return;
      openRun(key,tr); });
    tr.addEventListener('keydown',function(e){
      if(e.key==='Enter'||e.key===' '){ e.preventDefault(); openRun(key,tr); }
    });
  });
  if(window.__trkSel){
    var keep=document.querySelector(
      '.thist tbody tr[data-key="'+window.__trkSel.replace(/"/g,'\\"')+'"]');
    /* quiet: this is the 30s refresh putting the panel back, not a click. It
       must not scroll the page -- the reader is somewhere, and moving them
       there every half minute is the whole complaint -- and it must not
       rebuild a detail that has not changed, because rebuilding it throws
       away the mistake grid's filter and page. */
    if(keep) openRun(window.__trkSel,keep,true);
  }
}
initTracker();
/* Re-render the section from the server on an interval. The markup comes from
   render_training() so the client never re-implements a chart; after the swap
   the hover layer is re-bound because the old nodes are gone. Paused while the
   tab is hidden -- a background tab polling a duckdb-backed endpoint every
   30s is pure waste. */
var refreshTracker;
(function(){
  var host=document.getElementById('trk');
  if(!host) return;
  var busy=false;
  function refresh(force){
    /* a forced refresh (back to the live run) runs even mid-poll */
    if((busy||document.hidden)&&!force) return;
    /* While a past run is open, leave the panel alone. Its detail does not
       change -- the run finished -- and rebuilding it every 30 seconds threw
       away the mistake grid's filter and page, and scrolled the reader back
       to it. The live card resumes the moment they go back to it, which is a
       forced refresh anyway. */
    if(window.__trkSel&&!force) return;
    busy=true;
    fetch('/api/training').then(function(r){return r.json()}).then(function(j){
      /* keep the previous render on failure rather than blanking the panel */
      if(j&&j.html){
        var open=document.getElementById('tproj');
        var want=open?open.value:'';
        host.innerHTML=j.html;
        var sel=document.getElementById('tproj');
        if(sel&&want){ sel.value=want; }
        initTracker();
        if(sel&&want){ sel.dispatchEvent(new Event('change')); }
      }
    }).catch(function(){}).then(function(){ busy=false; });
  }
  refreshTracker=refresh;
  /* once immediately: the server splices a fresh section into the page, but a
     tab restored from bfcache or left open across a run change starts from
     whatever it last held */
  refresh(true);
  setInterval(refresh,30000);
  document.addEventListener('visibilitychange',function(){
    if(!document.hidden) refresh();
  });
})();

/* The queue depth used to be polled every thirty seconds to paint that
   button. The button says a word now, so nothing on this page needs the
   number and nothing asks for it -- /api/review/count is still served, and
   the review page counts its own queue in the line above the crops. */
function genCommands(){
  var region=(cmdRegion.value||'').trim();
  if(!region){cmdOut.innerHTML='';return;}
  fetch('/api/commands?region='+encodeURIComponent(region)).then(function(r){return r.json()}).then(function(j){
    if(j.error){cmdOut.innerHTML='<div style="color:var(--red);padding:8px 2px">unknown region: '+esc(region)+'</div>';return;}
    var labels=['① Extract','② Coverage audit','③ Backfill metadata (no download)','④ Download images','⑤ Consolidate data → one drive (dry-run; add --execute)'];
    cmdOut.innerHTML=j.commands.map(function(c,i){
      return '<div class="cmdblock"><div class="cmdhead"><span>'+labels[i]+'</span><button type="button" class="cp" data-i="'+i+'" title="Copy command">'+COPY_SVG+'</button></div><pre>'+esc(c)+'</pre></div>';
    }).join('');
    cmdOut.querySelectorAll('.cp').forEach(function(b){b.addEventListener('click',function(e){e.preventDefault();copySay(j.commands[+b.dataset.i],'the command')})});
  }).catch(function(){cmdOut.innerHTML='<div style="color:var(--red);padding:8px 2px">failed to generate</div>'});
}
if(cmdGen){cmdGen.addEventListener('click',genCommands);cmdRegion.addEventListener('keydown',function(e){if(e.key==='Enter')genCommands()});}
/* ── atlas (Equal Earth, five layers, zoom-adaptive raster) ── */
(function(){
  var mapEl=document.getElementById('map');
  if(!mapEl||typeof echarts==='undefined')return;
  /* click-to-interact gate: the scrim eats wheel and drag, so the page keeps
     scrolling past the map until the user asks for the map instead. Esc, the
     lock button, or scrolling the map out of view re-arms it. */
  var unlockMap=function(){};
  (function(){
    var gate=document.getElementById('mapGate'),lock=document.getElementById('mapLock'),
        wrap=gate&&gate.parentNode;
    if(!gate||!lock)return;
    function setLocked(on){
      gate.hidden=!on;lock.hidden=on;
    }
    unlockMap=function(){setLocked(false)};
    gate.addEventListener('click',function(){setLocked(false)});
    lock.addEventListener('click',function(){setLocked(true)});
    document.addEventListener('keydown',function(e){
      if(e.key==='Escape'&&!lock.hidden)setLocked(true);
    });
    /* re-arm once the map leaves the viewport, so it is never left live
       under a scroll the user has moved on from */
    if(window.IntersectionObserver&&wrap){
      new IntersectionObserver(function(es){
        if(es[0]&&!es[0].isIntersecting&&!lock.hidden)setLocked(true);
      },{threshold:0}).observe(wrap);
    }
  })();
  /* Equal Earth (Šavrič et al. 2018), the closed-form equal-area projection.
     Hand-rolled because no CDN is allowed at runtime; forward is the
     published polynomial, inverse is 12 Newton steps on theta. */
  var EA1=1.340264,EA2=-0.081106,EA3=0.000893,EA4=0.003796,EM=Math.sqrt(3)/2,RAD=Math.PI/180;
  /* Equal Earth is separable: y depends on latitude alone, and x is
     longitude times a factor that also depends on latitude alone. Both
     factors are tabulated once at 0.005° and read back with linear
     interpolation, because echarts re-projects the ENTIRE world geometry on
     every frame of a zoom -- 68,000 calls per wheel tick here -- and four
     trigonometric functions per call is a cost paid sixty times a second.
     Interpolating a smooth function at that step is accurate to ~1e-10 deg,
     nine orders of magnitude below a pixel. */
  var LATN=36001,LAT0=-90,LATD=180/(LATN-1),TK=new Float64Array(LATN),
      TY=new Float64Array(LATN);
  (function(){
    for(var i=0;i<LATN;i++){
      var t=Math.asin(EM*Math.sin((LAT0+i*LATD)*RAD)),t2=t*t,t6=t2*t2*t2;
      TK[i]=Math.cos(t)/(EM*(EA1+3*EA2*t2+t6*(7*EA3+9*EA4*t2)));
      TY[i]=t*(EA1+EA2*t2+t6*(EA3+EA4*t2));
    }
  })();
  /* screen y grows DOWN, the math's grows up: negate y both ways */
  function eeFwd(lp){
    var lat=lp[1];
    if(!(lat>-90))lat=-90; else if(lat>90)lat=90;   /* also catches NaN */
    var f=(lat-LAT0)/LATD,i=f|0;
    if(i>LATN-2)i=LATN-2;
    var w=f-i;
    return [lp[0]*RAD*(TK[i]+(TK[i+1]-TK[i])*w),-(TY[i]+(TY[i+1]-TY[i])*w)];
  }
  function eeInv(xy){
    var x=xy[0],y=-xy[1],t=y,i,t2,t6,f,fp;
    for(i=0;i<12;i++){
      t2=t*t;t6=t2*t2*t2;
      f=t*(EA1+EA2*t2+t6*(EA3+EA4*t2))-y;
      fp=EA1+3*EA2*t2+t6*(7*EA3+9*EA4*t2);
      t-=f/fp;
    }
    t2=t*t;t6=t2*t2*t2;
    var c=Math.cos(t);if(Math.abs(c)<1e-9)c=1e-9;
    var s=Math.sin(t)/EM;if(s>1)s=1;if(s<-1)s=-1;
    return [EM*x*(EA1+3*EA2*t2+t6*(7*EA3+9*EA4*t2))/c/RAD,Math.asin(s)/RAD];
  }
  /* graticule + projected globe edge, so the projection reads as a globe and
     not as a warped rectangle. Sampled: meridians and the frame curve. */
  function graticule(){
    var lines=[],lon,lat,seg;
    for(lon=-150;lon<=150;lon+=30){
      seg=[];for(lat=-88;lat<=88;lat+=2)seg.push([lon,lat]);
      lines.push({coords:seg});
    }
    for(lat=-60;lat<=60;lat+=30){
      seg=[];for(lon=-180;lon<=180;lon+=3)seg.push([lon,lat]);
      lines.push({coords:seg});
    }
    var edge=[];
    for(lon=-180;lon<=180;lon+=3)edge.push([lon,88.8]);
    for(lat=88;lat>=-88;lat-=2)edge.push([180,lat]);
    for(lon=180;lon>=-180;lon-=3)edge.push([lon,-88.8]);
    for(lat=-88;lat<=88;lat+=2)edge.push([-180,lat]);
    return {lines:lines,edge:edge};
  }
  var mchips=Array.prototype.slice.call(document.querySelectorAll('.mchip')),
      regTog=document.getElementById('mapRegions'),
      cleanTog=document.getElementById('mapClean'),
      findEl=document.getElementById('mapFind'),
      resetEl=document.getElementById('mapReset'),
      ledeEl=document.getElementById('mapLede'),
      hud=document.getElementById('mapHud'),
      rampEl=document.getElementById('mapRamp'),
      minEl=document.getElementById('mapMin'),maxEl=document.getElementById('mapMax'),
      labEl=document.getElementById('mapRampLab'),statsEl=document.getElementById('mapStats');
  /* the layers wear the site's own inks: amber = the harvest, green = the
     detector's calls, cool blue = the rate between them, violet = what the
     gate kept. Leash is the odd one out on purpose -- it is a SHARE, not a
     density, so its ramp runs between its two answers (orange = unleashed,
     teal = leashed) instead of dark-to-bright. */
  var RAMPS={
    harvest:['#191024','#3b1a4e','#7c2d59','#c15a41','#e89a4d','#f0b85f','#fdf0cd'],
    dogs:['#08211c','#0d3f31','#1a6b4c','#2f9a68','#43b581','#8ce8b6','#e2fbee'],
    rate:['#141d2b','#1e3a5c','#2f6296','#4a8fc2','#8cc3e8','#e8f6ff'],
    gate:['#120e26','#251d4e','#3d3380','#5a4cb4','#8577dd','#b3a7f0','#eae6fc'],
    leash:['#e8734a','#e9a77c','#e0d7c4','#7fd0ca','#2fb5ad']
  };
  var RATE_MIN=30;  /* a rate needs a denominator: cells with fewer harvested
                       frames than this stay off the hit-rate layer */
  /* The cells are drawn as BANDS: one echarts series per colour step, each in
     large mode. A single scatter with a visualMap builds one graphic element
     per cell, and at 15,000 cells that is 150-190ms of work on every frame of
     a zoom -- the jank. Large mode batches a whole series into one element,
     but it paints every point in one colour, which would throw away the
     density ramp. Twelve large series, each a flat colour sampled from the
     ramp, keeps the ramp and pays the batched price: measured 1 slow frame
     per zoom instead of 11, worst frame 57ms instead of 192ms. The ramp is
     quantised rather than continuous, which on a log scale is invisible. */
  var BANDS=12;
  function rampAt(cols,t){
    t=t<0?0:(t>1?1:t);
    var x=t*(cols.length-1),i=x|0;
    if(i>cols.length-2)i=cols.length-2;
    var f=x-i,a=cols[i],b=cols[i+1],o='#',j,va,vb;
    for(j=1;j<7;j+=2){
      va=parseInt(a.substr(j,2),16);vb=parseInt(b.substr(j,2),16);
      o+=('0'+Math.round(va+(vb-va)*f).toString(16)).slice(-2);
    }
    return o;
  }
  Promise.all([
    fetch('world.json').then(function(r){return r.json()}),
    fetch('map_points.json').then(function(r){return r.json()}),
    fetch('/api/board').then(function(r){return r.json()}).catch(function(){return null})
  ]).then(function(res){
    var world=res[0],md=res[1],board=res[2];
    echarts.registerMap('world',world);
    var levels=md.levels||{},dogLevels=md.dog_levels||{},
        outLevels=md.out_levels||{},dogOutLevels=md.dog_out_levels||{};
    if(!Object.keys(levels).length&&md.points)levels[String(md.res)]={res:md.res,max:md.max,points:md.points};
    var hasDogs=!!Object.keys(dogLevels).length;
    /* only the two chips FED by map_points.json follow its age -- the model
       chips have their own files and answer for themselves on first click */
    if(!hasDogs)mchips.forEach(function(c){if(c.dataset.l==='dogs'||c.dataset.l==='rate')c.style.display='none'});
    /* an older map_points.json has no outlier grids: nothing to leave out,
       so the toggle is forced on and taken off screen by syncClean() below
       rather than left offering a choice that does nothing */
    var hasOut=!!Object.keys(outLevels).length;
    if(!hasOut&&cleanTog)cleanTog.checked=true;
    var fineRes=md.fine_res||0,fine={state:'none'};   /* none|loading|ready|failed */
    var keys=Object.keys(levels).map(parseFloat).sort(function(a,b){return b-a}); // coarse→fine
    var layer='harvest',wantLayer='harvest',cache={};
    /* The two MODEL layers live in their own files (built by map_layers.py,
       refreshed by every dashboard build) and are fetched the first time
       their chip is clicked -- an ordinary visit never downloads them. Both
       carry all three grids inline, 0.05° included, and a 'source' naming
       the model: every number they contribute is a model's, never a
       human's, and the legend says so. */
    var MODEL={gate:{file:'map_layer_dogs.json',doc:null,state:'none'},
               leash:{file:'map_layer_leash.json',doc:null,state:'none'}};
    /* Whether a layer's counts had the duplicate boxes taken out (NMS at
       IoU 0.7, tools/detect/box_nms.py) and the detector's count-time conf
       floor applied (count_conf_min in best_models.json; the same sidecar
       carries both). A layer built without the sidecar has neither, and
       says so rather than passing for deduplicated -- on gen 2 most of
       what the sidecar removes is under the floor, not duplicates. */
    function dedupNote(d){
      var x=d&&d.dedup;
      if(!x)return 'duplicate boxes NOT removed, no conf floor applied';
      var f=x.count_conf_min||{},v=[];
      Object.keys(f).forEach(function(k){if(v.indexOf(f[k])<0)v.push(f[k])});
      return 'duplicate boxes removed (IoU '+x.iou+')'+
        (v.length?' · boxes at conf <= '+v.sort().join('/')+' left out':'');
    }
    function cellKey(p){return p[0]+'|'+p[1]}
    function clean(){return !cleanTog||cleanTog.checked}
    /* One owner for the outlier control, because it now has two reasons to
       be absent and two writers of display on one element is how a control
       comes back from the dead. It applies only where a layer HAS an outlier
       grid to leave out: an older map_points.json carries none, and the
       model layers count from their own files, which place every crop at its
       raw coordinate and carry no outlier split at all. Ticked over one of
       those, "exclude GPS outliers" claimed an exclusion that was not
       happening -- 154 gate crops sit in 89 cells the harvest layer hides.
       Keyed on MODEL, so a third layer built the same way inherits this
       instead of having to be remembered. */
    function cleanApplies(){return hasOut&&!MODEL[layer]}
    function syncClean(){
      var cw=document.getElementById('mapCleanWrap');
      if(cw)cw.classList.toggle('off',!cleanApplies());
    }
    /* The clean grid and the outlier grid are separate files of cells, and a
       cell can appear in both (a real street with one bad frame in it), so
       showing outliers means SUMMING per cell, not concatenating -- a
       concatenation would draw two rects on the same spot and report the
       smaller count on hover. */
    function pointsOf(base,extra,resKey){
      var L=base[resKey];
      if(clean()||!L)return L||{res:parseFloat(resKey),max:0,points:[]};
      var X=(extra||{})[resKey];
      if(!X||!X.points.length)return L;
      var by={},outp=[],mx=0;
      L.points.forEach(function(p){by[cellKey(p)]=[p[0],p[1],p[2]]});
      X.points.forEach(function(p){
        var k=cellKey(p),h=by[k];
        if(h)h[2]+=p[2]; else by[k]=[p[0],p[1],p[2]];
      });
      for(var k in by){outp.push(by[k]);if(by[k][2]>mx)mx=by[k][2];}
      return {res:L.res,max:mx,points:outp};
    }
    function density(lyr,resKey){
      var ck=lyr+'|'+resKey+'|'+(clean()?'c':'a');
      if(cache[ck])return cache[ck];
      var out;
      if(lyr==='rate'){
        var H=pointsOf(levels,outLevels,resKey).points,
            D=pointsOf(dogLevels,dogOutLevels,resKey).points,dd={};
        D.forEach(function(p){dd[cellKey(p)]=p[2]});
        var data=[],vals=[];
        H.forEach(function(p){
          if(p[2]<RATE_MIN)return;
          var r=(dd[cellKey(p)]||0)/p[2];
          data.push({value:[p[0],p[1],r],cnt:p[2],hits:dd[cellKey(p)]||0});
          vals.push(r);
        });
        vals.sort(function(a,b){return a-b});
        /* p99 cap: one 30-frame cell at 100% must not flatten the ramp */
        out={res:parseFloat(resKey),max:vals.length?vals[Math.floor(vals.length*0.99)]:1,data:data};
        if(!out.max)out.max=0.01;
      }else if(lyr==='gate'){
        /* crops the dog/not-dog gate kept, from the layer's own file --
           binned on the harvest's exact grid, no outlier split to merge */
        var G=((MODEL.gate.doc||{}).levels||{})[resKey]||{res:parseFloat(resKey),max:0,points:[]};
        out={res:G.res,max:Math.log10((G.max||1)+1),
          data:G.points.map(function(p){return {value:[p[0],p[1],Math.log10(p[2]+1)],cnt:p[2]}})};
      }else if(lyr==='leash'){
        /* one cell, one colour: the share of the model calls here that said
           leashed. The file ships the two sides as separate grids, but two
           overlaid count layers would paint two rects on one spot (the
           pointsOf problem), so the sides are joined per cell instead and
           the ramp runs unleashed-orange to leashed-teal. */
        var ld=MODEL.leash.doc||{},
            A=(((ld.leashed_levels||{})[resKey])||{points:[]}).points,
            B=(((ld.loose_levels||{})[resKey])||{points:[]}).points,
            by2={},ldata=[],k2;
        A.forEach(function(p){by2[cellKey(p)]={value:[p[0],p[1],1],lsh:p[2],lse:0}});
        B.forEach(function(p){
          var c=by2[cellKey(p)];
          if(c)c.lse=p[2];else by2[cellKey(p)]={value:[p[0],p[1],0],lsh:0,lse:p[2]};
        });
        for(k2 in by2){
          var c2=by2[k2];
          c2.value[2]=c2.lsh/(c2.lsh+c2.lse);c2.cnt=c2.lsh+c2.lse;
          ldata.push(c2);
        }
        out={res:parseFloat(resKey),max:1,data:ldata};
      }else{
        var L=lyr==='dogs'?pointsOf(dogLevels,dogOutLevels,resKey)
                          :pointsOf(levels,outLevels,resKey);
        out={res:L.res,max:Math.log10((L.max||1)+1),
          data:L.points.map(function(p){return {value:[p[0],p[1],Math.log10(p[2]+1)],cnt:p[2]}})};
      }
      cache[ck]=out;
      return out;
    }
    /* region anchors, dressed with the board's stage + progress when it is
       reachable; without it they still show name + frame count */
    var byKey={},labels={};
    if(board&&board.regions){
      board.regions.forEach(function(r){byKey[r.key]=r});
      labels=board.labels||{};
    }
    var regData=(md.regions||[]).map(function(r){
      var b=byKey[r.key]||{};
      return {name:(b.name||r.key).replace(/_/g,' '),value:[r.lon,r.lat],
        key:r.key,n:r.n,nb:r.n_bad||0,stage:b.stage||'',pct:b.pct,
        downloaded:b.downloaded,dogs:b.dogs};
    });
    /* Markers borrow the ACTIVE layer's ink rather than carrying stage
       colour on the glyph. An anchor is a region's median point, so it
       always lands on that region's densest ground -- a green stage dot sat
       inside the green dogs layer and vanished, and stage green on the amber
       harvest read as a third data colour that meant nothing on that map.
       Stage stays where it can be read: the tooltip. The dark fill and halo
       keep the ring legible over both a bright cell and open ocean. */
    var RING={harvest:'#f7d9a0',dogs:'#bff0d6',rate:'#cfe6f8',
              gate:'#d9d0f8',leash:'#bfe9e5'};
    function rings(){
      var c=RING[layer];
      return regData.map(function(r){
        return Object.assign({},r,{itemStyle:{color:'rgba(15,18,23,.72)',
          borderColor:c,borderWidth:1.6,
          shadowBlur:5,shadowColor:'rgba(10,12,16,.95)'},
          label:{color:c}});
      });
    }
    var regRings=rings();
    var cur=density(layer,String(keys[0]));
    var ch=echarts.init(mapEl,null,{renderer:'canvas'});
    function cellPx(res){ /* pixel footprint of one res° cell at current zoom */
      try{
        var a=ch.convertToPixel({geoIndex:0},[0,0]),b=ch.convertToPixel({geoIndex:0},[res,res]);
        return [Math.max(Math.abs(b[0]-a[0]),1.1),Math.max(Math.abs(b[1]-a[1]),1.1)];
      }catch(e){return [3,3];}
    }
    /* Cell size is read from here at paint time instead of being pushed in
       with setOption. A cell is a geo-anchored rect, so it has to grow as you
       zoom; pushing the new size through setOption meant the size only caught
       up when the roam debounce fired, so mid-zoom the raster was drawn at the
       previous zoom's size -- gaps opening up, then snapping shut. Now a wheel
       tick just writes this variable and the very next frame is already
       right. */
    /* large mode takes a number, not a [w,h]; the larger side so that the
       raster stays gapless where the projection stretches a cell */
    var cellSize=3;
    function cellNum(res){var s=cellPx(res);return Math.max(s[0],s[1]);}
    var REG=2+BANDS;              /* the region markers sit after the bands */
    /* series array for a partial update: pass null to leave a slot alone */
    function upd(bandData,size,regionData){
      var a=[{},{}],i;
      for(i=0;i<BANDS;i++){
        var s={};
        /* large mode CANNOT hold an empty series: echarts throws inside its
           own afterBrush when the batched point buffer is undefined, the
           paint aborts, and the map stops redrawing entirely -- which looks
           exactly like a freeze. Culling empties whichever bands are off
           screen, so an empty band falls back to the ordinary path, where
           empty is fine and costs nothing to draw. */
        if(bandData){s.data=bandData[i];s.large=bandData[i].length>0;}
        if(size)s.symbolSize=size;
        a.push(s);
      }
      a.push(regionData?{data:regionData}:{});
      return a;
    }
    function bandSeries(){
      var out=[],i,b=bandsOf(cur.data,cur.max);
      for(i=0;i<BANDS;i++)out.push({
        name:'cells'+i,type:'scatter',coordinateSystem:'geo',symbol:'rect',z:2,
        large:b[i].length>0,largeThreshold:0,symbolSize:cellSize,data:b[i],
        itemStyle:{color:rampAt(RAMPS[layer],(i+0.5)/BANDS),opacity:.92},
        animation:false});
      return out;
    }
    function bandsOf(data,max){
      var out=[],i;
      for(i=0;i<BANDS;i++)out.push([]);
      for(i=0;i<data.length;i++){
        var b=Math.floor(data[i].value[2]/(max||1)*BANDS);
        out[b<0?0:(b>BANDS-1?BANDS-1:b)].push(data[i]);
      }
      return out;
    }
    /* Only draw the cells that are on screen. echarts runs every point of the
       series through the projection on every repaint, so at the 0.15° grid a
       wheel tick was projecting ~72,000 points and at 0.05° a quarter of a
       million -- while the viewport held a few hundred. Zoomed in, that is
       the whole frame budget spent on cells nobody can see. Sampling the
       viewport edge (rather than just the corners) because the projection
       curves: on Equal Earth a corner is not the extreme of its own edge. */
    function viewBox(){
      var r=mapEl.getBoundingClientRect(),i,c,
          x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,n=0;
      if(!r.width||!r.height)return null;
      for(i=0;i<=8;i++){
        var f=i/8,probes=[[r.width*f,0],[r.width*f,r.height],
                          [0,r.height*f],[r.width,r.height*f]];
        for(var j=0;j<4;j++){
          c=pxToLL(probes[j][0],probes[j][1]);
          if(!c||!isFinite(c[0])||!isFinite(c[1]))continue;
          n++;
          if(c[0]<x0)x0=c[0];if(c[0]>x1)x1=c[0];
          if(c[1]<y0)y0=c[1];if(c[1]>y1)y1=c[1];
        }
      }
      if(n<4)return null;   /* edges off the globe: cannot bound, draw it all */
      var mx=(x1-x0)*0.3+1,my=(y1-y0)*0.3+1;   /* margin so a pan has cells
                                                  ready before the next update */
      return {x0:x0-mx,x1:x1+mx,y0:y0-my,y1:y1+my};
    }
    /* what the cell layer currently holds, and the box it was culled to */
    var painted={box:null,world:true,n:0};
    function cullTo(data,b){
      var out=[],i,v;
      for(i=0;i<data.length;i++){
        v=data[i].value;
        if(v[0]>=b.x0&&v[0]<=b.x1&&v[1]>=b.y0&&v[1]<=b.y1)out.push(data[i]);
      }
      return out;
    }
    /* Repaint only when it would change something. setOption reprocesses the
       whole series, so calling it on every roam settle costs a second full
       render on top of the one the roam already did -- which is worse than
       the culling saves. Skip while the view stays inside the box the cells
       were culled to and the set has not shrunk much. */
    function paint(force){
      var b=viewBox(),world=!b||(b.x1-b.x0>=350&&b.y1-b.y0>=170);
      var data=world?cur.data:cullTo(cur.data,b);
      if(!force){
        if(world&&painted.world)return;
        if(!world&&!painted.world&&painted.box
           &&b.x0>=painted.box.x0&&b.x1<=painted.box.x1
           &&b.y0>=painted.box.y0&&b.y1<=painted.box.y1
           &&data.length>painted.n*0.5)return;
      }
      painted={box:world?null:b,world:world,n:data.length};
      ch.setOption({series:upd(bandsOf(data,cur.max),cellSize,null)});
    }
    var g=graticule();
    /* kept as its own object so Reset view can rebuild geo from it verbatim */
    /* center:[0,0] is not cosmetic. Left to fit, echarts centres on the
       PROJECTED BOUNDING BOX OF THE DATA, and world.json carries no
       Antarctica -- so the resting centre sat 0.138 units north of the
       origin the clamp bounds are built around. The first drag then snapped
       the map ~25px to meet a bound it had always been outside of, and
       Reset put it back outside again. Fitting at the origin makes the
       resting view, Reset and the clamp agree on one point, and frames the
       globe symmetrically in the panel besides. */
    var geoOpt={map:'world',roam:true,center:[0,0],scaleLimit:{min:1,max:40},
      projection:{project:eeFwd,unproject:eeInv},
      itemStyle:{areaColor:'#1d232c',borderColor:'#323a44',borderWidth:.5},
      emphasis:{disabled:true},select:{disabled:true}};
    function tipDensity(p){
      if(!p.data)return '';
      if(layer==='rate')
        return '<b>'+(p.data.value[2]*100).toFixed(1)+'%</b> of '+fmt(p.data.cnt)+
          ' frames had a dog call<br><span style="color:#98a2ad">'+cur.res+'° cell</span>';
      if(layer==='gate')
        return '<b>'+fmt(p.data.cnt)+'</b> model-called dog crops kept'+
          '<br><span style="color:#98a2ad">'+cur.res+'° cell</span>';
      if(layer==='leash')
        return '<b>'+Math.round(p.data.value[2]*100)+'%</b> of model calls here said leashed'+
          '<br>'+fmt(p.data.lsh)+' leashed · '+fmt(p.data.lse)+' unleashed'+
          '<br><span style="color:#98a2ad">'+cur.res+'° cell</span>';
      return '<b>'+fmt(p.data.cnt)+'</b> '+(layer==='dogs'?'frames with a dog call':'frames harvested')+
        '<br><span style="color:#98a2ad">'+cur.res+'° cell</span>';
    }
    function tipRegion(p){
      var d=p.data,rows='<b>'+d.name+'</b>';
      if(d.stage)rows+='<br><span style="color:'+(STAGE_COLOR[d.stage]||'#7d8893')+'">&#9679;</span> '+(labels[d.stage]||d.stage);
      if(d.downloaded!=null)rows+='<br>'+fmt(d.downloaded)+' / '+fmt(d.dogs)+' downloaded ('+d.pct+'%)';
      rows+='<br>'+fmt(d.n+(clean()?0:d.nb))+' frames on the map';
      if(!clean()&&d.nb)rows+=' <span style="color:#98a2ad">('+fmt(d.nb)+' GPS outliers)</span>';
      rows+='<br><span style="color:#69727d">click for its numbers</span>';
      return rows;
    }
    ch.setOption({
      backgroundColor:'transparent',
      /* No transition on any update. The cells are a raster: when the grid
         swaps at a zoom threshold, tweening every rect from its old cell to
         its new one sends the whole layer sliding across the map and back,
         which is the "it flies away and returns" of a zoom. A raster should
         cut, not dissolve. */
      animation:false,
      tooltip:{trigger:'item',backgroundColor:'#21262d',borderColor:'#2c333b',borderWidth:1,
        textStyle:{color:'#eef1f4'},
        formatter:function(p){return p.seriesIndex===REG?tipRegion(p):tipDensity(p)}},
      geo:geoOpt,
      series:[
        {type:'lines',coordinateSystem:'geo',polyline:true,silent:true,z:1,
         data:g.lines,lineStyle:{color:'rgba(130,140,150,.10)',width:.7}},
        {type:'lines',coordinateSystem:'geo',polyline:true,silent:true,z:1,
         data:[{coords:g.edge}],lineStyle:{color:'rgba(130,140,150,.28)',width:1.1}}
      ].concat(bandSeries()).concat([
        /* rings, not dots: a filled dot in stage green disappears into the
           dogs layer's own green cells; a ring reads as a marker */
        {name:'regions',type:'scatter',coordinateSystem:'geo',z:3,
         symbolSize:9,data:regRings,
         /* The label sits ON the densest part of its own region -- the
            anchor is that region's median frame -- so plain grey text was
            being read straight through a field of bright cells. A dark
            halo separates the glyphs from whatever is behind them without
            adding a box the map has to carry. */
         label:{show:true,position:'bottom',distance:4,fontSize:9.5,
           fontWeight:600,color:'#e8edf2',formatter:'{b}',
           textBorderColor:'rgba(8,10,14,.92)',textBorderWidth:3},
         emphasis:{scale:1.6,label:{color:'#fff',fontSize:11}},
         cursor:'pointer'}
      ])
    });
    function legend(){
      rampEl.style.background='linear-gradient(90deg,'+RAMPS[layer].join(',')+')';
      /* The model layers count from their own files, and every figure is
         prefixed model-called: on this dashboard a model number must never
         read as a human one, and the caption is where that line is drawn. */
      if(layer==='gate'){
        var dg=MODEL.gate.doc||{};
        minEl.textContent='1';
        maxEl.textContent=fmt(Math.round(Math.pow(10,cur.max)-1));
        labEl.textContent='model-called dog crops kept at p ≥ '+(dg.conf_min!=null?dg.conf_min:0.5)+' per '+cur.res+'° cell · '+(dg.source||'model');
        statsEl.textContent=fmt(dg.total||0)+' model-called dog crops on '+fmt(dg.images||0)+' frames · '+fmt(dg.unlocated||0)+' unlocated · '+cur.data.length.toLocaleString()+' cells @ '+cur.res+'° · '+dedupNote(dg);
        return;
      }
      if(layer==='leash'){
        var dl=MODEL.leash.doc||{};
        minEl.textContent='all unleashed';
        maxEl.textContent='all leashed';
        labEl.textContent='share of model-called crops the leash model called leashed · '+(dl.source||'model');
        statsEl.textContent=fmt(dl.leashed_total||0)+' model-called leashed · '+fmt(dl.loose_total||0)+' unleashed · '+fmt(dl.unlocated||0)+' unlocated · '+cur.data.length.toLocaleString()+' cells @ '+cur.res+'° · '+dedupNote(dl);
        return;
      }
      if(layer==='rate'){
        minEl.textContent='0%';
        maxEl.textContent=(cur.max*100).toFixed(cur.max<0.1?1:0)+'%';
        labEl.textContent='share of harvested frames with a dog call ≥ '+(md.conf_min||0.5)+' — cells with ≥ '+RATE_MIN+' frames';
      }else{
        minEl.textContent='1';
        maxEl.textContent=fmt(Math.round(Math.pow(10,cur.max)-1));
        labEl.textContent=(layer==='dogs'?'frames with a dog call ≥ '+(md.conf_min||0.5):'frames harvested')+' per '+cur.res+'° cell';
      }
      var s=fmt(md.total+(clean()?0:(md.outlier_total||0)))+' frames';
      if(hasDogs)s+=' · '+fmt(md.dogs_total+(clean()?0:(md.dogs_outlier_total||0)))+' with a dog call';
      s+=' · '+cur.data.length.toLocaleString()+' cells @ '+cur.res+'°';
      if(hasOut)s+=clean()
        ? ' · '+fmt(md.outlier_total||0)+' GPS outliers hidden'
        : ' · showing '+fmt(md.outlier_total||0)+' GPS outliers';
      statsEl.textContent=s;
    }
    function apply(){
      cur=density(layer,String(cur.res));
      regRings=rings();
      cellSize=cellNum(cur.res);
      /* the band colours belong to the layer, so a layer switch replaces them */
      ch.setOption({series:[{},{}].concat(bandSeries()).concat(
        [{data:(!regTog||regTog.checked)?regRings:[]}])});
      paint(true);
      /* the lede is the chip's own tooltip text, so the two never drift */
      var src=mchips.filter(function(c){return c.dataset.l===layer})[0];
      if(ledeEl&&src)ledeEl.textContent=src.title;
      legend();
      /* here rather than in setLayer(): the reset button puts the layer back
         to harvest without going through it, and this is the one path both
         take */
      syncClean();
    }
    cellSize=cellNum(cur.res);  // sizeable only once the geo layout exists
    ch.setOption({series:upd(null,cellSize,null)});
    legend();
    syncClean();
    /* Keep the world inside the frame. echarts roam has no pan bounds, so a
       drag could carry the whole map off the panel and leave an empty field
       with no way back but Reset. The rule is the ordinary one for a map:
       never show emptiness past an edge. Along an axis where the map is
       larger than the viewport, the centre may travel only as far as its own
       edge; where it is smaller, it stays centred, which locks panning at the
       resting zoom -- correct, since the whole world is already in view.
       geo.center is in PROJECTED units, so the bounds are the projected
       extent of the globe, not 180/90. */
    var WY=Math.abs(eeFwd([0,90])[1]);
    function pxPerUnit(){
      try{
        var a=ch.convertToPixel({geoIndex:0},[0,0]),
            b=ch.convertToPixel({geoIndex:0},[90,45]),f=eeFwd([90,45]);
        var s=(b[0]-a[0])/f[0];
        return isFinite(s)&&s>0?s:null;
      }catch(_){return null;}
    }
    function clampCenter(){
      var g;
      /* getOption() DEEP CLONES the whole option -- every one of the tens of
         thousands of cell objects -- to hand back two numbers, and this runs
         once per drag mousemove. Read the live component instead. */
      try{g=ch.getModel().getComponent('geo').option;}catch(_){return;}
      if(!g||!g.center)return;
      var s=pxPerUnit();
      if(!s)return;
      var r=mapEl.getBoundingClientRect();
      if(!r.width||!r.height)return;   /* fold shut: nothing to measure */
      var hw=(r.width/2)/s,hh=(r.height/2)/s;
      var my=Math.max(0,WY-hh),
          cy=Math.min(my,Math.max(-my,g.center[1]));
      /* Equal Earth is not a rectangle. Its half-width falls from 2.707 at
         the equator to 1.604 at the poles, so bounding x by the globe's
         bounding BOX let the viewport sit in a corner wedge that holds no
         map at all: at zoom 14 with the camera against that bound, 0.4% of
         the panel was inside the globe and the nearest ink was four panel
         widths away. Bound x by the NARROWEST row actually on screen, so
         every visible row spans the panel. */
      var latA=eeInv([0,cy-hh])[1],latB=eeInv([0,cy+hh])[1],
          lat=Math.max(Math.abs(latA),Math.abs(latB));
      if(!isFinite(lat)||lat>90)lat=90;
      var mx=Math.max(0,Math.abs(eeFwd([180,lat])[0])-hw),
          cx=Math.min(mx,Math.max(-mx,g.center[0]));
      if(cx!==g.center[0]||cy!==g.center[1])
        ch.setOption({geo:{center:[cx,cy]}});
    }
    /* pick the finest grid whose cells are big enough to see; the 0.05° grid
       lives in its own file and is fetched the first time zoom warrants it */
    function wantRes(){
      /* a model layer carries all three grids inline, so its ladder is its
         own file's keys -- deep zoom on it never fetches the harvest's fine
         file, and never waits on one either */
      if(MODEL[layer]&&MODEL[layer].doc){
        var md2=MODEL[layer].doc,
            mk=Object.keys(layer==='gate'?(md2.levels||{}):(md2.leashed_levels||{}))
              .map(parseFloat).sort(function(a,b){return b-a}),
            mw=mk.length?mk[0]:keys[0],mi;
        for(mi=0;mi<mk.length;mi++)if(cellPx(mk[mi])[0]>=1.9)mw=mk[mi];
        return mw;
      }
      var want=keys[0],i;
      for(i=0;i<keys.length;i++)if(cellPx(keys[i])[0]>=1.9)want=keys[i];
      if(fineRes&&cellPx(fineRes)[0]>=1.9){
        if(fine.state==='ready')want=fineRes;
        else if(fine.state==='none'){
          fine.state='loading';
          fetch('map_points_fine.json').then(function(r){return r.json()}).then(function(f){
            var k=String(fineRes);
            if((f.levels||{})[k]){
              levels[k]=f.levels[k];
              if((f.dog_levels||{})[k])dogLevels[k]=f.dog_levels[k];
              /* without these the toggle would silently stop working at the
                 deepest zoom, which is exactly where a stray point shows */
              if((f.out_levels||{})[k])outLevels[k]=f.out_levels[k];
              if((f.dog_out_levels||{})[k])dogOutLevels[k]=f.dog_out_levels[k];
              keys.push(fineRes);fine.state='ready';roamed();
            }else fine.state='failed';
          }).catch(function(){fine.state='failed'});
        }
      }
      return want;
    }
    var t=null;
    function roamed(){
      var want=wantRes(),swap=want!==cur.res;
      if(swap){
        cur=density(layer,String(want));
        cellSize=cellNum(cur.res);
        legend();
      }
      paint(swap);
    }
    /* Two speeds, on purpose. Resizing the cells is two convertToPixel calls
       and must land on the very next frame, so it runs on every roam event.
       Swapping to a different grid replaces tens of thousands of points, so
       it waits for the wheel to stop. */
    ch.on('georoam',function(){
      clampCenter();
      cellSize=cellNum(cur.res);
      ch.setOption({series:upd(null,cellSize,null)});
      drawHud();
      if(t)clearTimeout(t);
      t=setTimeout(roamed,130);
    });
    /* layer chips */
    function setLayer(l){
      layer=l;
      mchips.forEach(function(x){x.classList.toggle('on',x.dataset.l===l)});
      apply();
      /* re-pick the grid: a model layer has 0.05° inline while the harvest
         may not have loaded it yet, and vice versa -- staying on the old res
         would paint an empty grid the new layer does not carry */
      roamed();
      /* the card is a view of the active layer, so it follows the tab --
         without this, clicking the same country after a switch read as a
         second click on it and just closed the card */
      if(popName)showCountry(popName);
    }
    /* A model chip's first click fetches its file, and the click lands when
       the payload does. A second click while in flight is a no-op, not a
       second fetch; a failed fetch says what is missing instead of leaving
       a chip that silently does nothing. */
    function loadModel(l,c){
      var m=MODEL[l];
      if(m.state==='loading')return;
      m.state='loading';c.classList.add('busy');
      fetch(m.file).then(function(r){
        if(!r.ok)throw new Error('http '+r.status);
        return r.json();
      }).then(function(doc){
        m.doc=doc;m.state='ready';c.classList.remove('busy');
        if(wantLayer===l)setLayer(l);   /* unless another tab won since */
      }).catch(function(){
        m.state='failed';c.classList.remove('busy');
        toast('the '+(l==='gate'?'dogs-found':'leash')+' layer file is missing — a dashboard build writes it');
      });
    }
    mchips.forEach(function(c){c.addEventListener('click',function(){
      if(c.dataset.l===layer)return;
      wantLayer=c.dataset.l;
      var m=MODEL[c.dataset.l];
      if(m&&!m.doc){loadModel(c.dataset.l,c);return;}
      setLayer(c.dataset.l);
    })});
    /* region markers on/off */
    if(regTog)regTog.addEventListener('change',function(){
      ch.setOption({series:upd(null,null,regTog.checked?regRings:[])});
    });
    /* outliers in or out: same grid pipeline, so every layer and every zoom
       level follows without a second code path */
    if(cleanTog)cleanTog.addEventListener('change',function(){
      apply();
      if(popName)showCountry(popName);
    });
    /* ── country card ── click a country, read it in the terms of the layer
       you are looking at. The totals are joined per 0.05° cell at build
       time, so a count is exact and only its attribution is approximate
       where a cell straddles a border. */
    var CT=md.countries||{},cRes=md.country_res||0.05;
    var cRank={},cList=Object.keys(CT);
    (function(){
      ['n','d','rate'].forEach(function(kind){
        var arr=cList.filter(function(k){
          return kind==='rate'?CT[k][0]>=RATE_MIN:true;
        }).sort(function(a,b){
          var A=CT[a],B=CT[b];
          if(kind==='n')return B[0]-A[0];
          if(kind==='d')return B[2]-A[2];
          return (B[2]/Math.max(B[0],1))-(A[2]/Math.max(A[0],1));
        });
        var m={};arr.forEach(function(k,i){m[k]=[i+1,arr.length]});
        cRank[kind]=m;
      });
    })();
    function pct(a,b){return b?(100*a/b):0;}
    /* Bar scale: the leading country, not the world total. A share-of-world
       bar is a sliver for everyone (the biggest single country is under 40%
       of the harvest), which says nothing about how one country compares to
       another -- the only question the card is being asked. */
    var cMax={n:1,d:1,rate:0.0001};
    cList.forEach(function(k){
      var v=CT[k];
      if(v[0]>cMax.n)cMax.n=v[0];
      if(v[2]>cMax.d)cMax.d=v[2];
      if(v[0]>=RATE_MIN){var r=v[2]/v[0];if(r>cMax.rate)cMax.rate=r;}
    });
    function popRow(k,v){
      return '<div class="cprow"><span>'+k+'</span><span>'+v+'</span></div>';
    }
    function showCountry(name){
      var v=CT[name],ink=RING[layer];
      if(!v){
        popBody.innerHTML='<div class="cpname">'+esc(name)+'</div>'
          +'<div class="cpnote">No harvested frames here. The atlas only '
          +'covers ground the sweep actually walked.</div>';
        pop.hidden=false;return;
      }
      var frames=v[0]+(clean()?0:v[1]),dogs=v[2]+(clean()?0:v[3]),
          worldF=md.total+(clean()?0:(md.outlier_total||0)),
          worldD=md.dogs_total+(clean()?0:(md.dogs_outlier_total||0)),
          rate=pct(dogs,frames),worldRate=pct(worldD,worldF),h='';
      h+='<div class="cpname">'+esc(name)+'</div>';
      /* the per-country join covers the harvest trio only; on a model layer
         the card answers with the harvest's numbers and says so below */
      var rk=cRank[layer==='dogs'?'d':(layer==='rate'?'rate':'n')][name];
      h+='<div class="cprank">'+(rk?('#'+rk[0]+' of '+rk[1]+' countries'
            +(layer==='rate'?' with enough frames to rate':''))
          :'not ranked')+'</div>';
      if(layer==='rate'){
        if(v[0]<RATE_MIN){
          h+='<div class="cpnote">Only '+fmt(frames)+' frames here &mdash; '
            +'below the '+RATE_MIN+' a rate needs to mean anything, so this '
            +'country is left off the hit-rate layer.</div>';
        }else{
          h+='<div class="cpbig" style="color:'+ink+'">'+rate.toFixed(1)+'%</div>'
            +'<div class="cpunit">of frames here had a dog call</div>'
            +'<div class="cpbar"><i style="width:'+Math.min(100,pct(rate/100,cMax.rate))
            +'%;background:'+ink+'"></i></div>'
            +popRow('Dog calls',fmt(dogs))
            +popRow('Frames',fmt(frames))
            +popRow('Worldwide rate',worldRate.toFixed(1)+'%')
            +'<div class="cpnote">'+(rate>=worldRate
              ?(rate/Math.max(worldRate,0.0001)).toFixed(1)+'&times; the worldwide rate.'
              :'Below the worldwide rate.')+'</div>';
        }
      }else if(layer==='dogs'){
        h+='<div class="cpbig" style="color:'+ink+'">'+fmt(dogs)+'</div>'
          +'<div class="cpunit">frames with a dog call &ge; '+(md.conf_min||0.5)+'</div>'
          +'<div class="cpbar"><i style="width:'+Math.min(100,pct(dogs,cMax.d))
          +'%;background:'+ink+'"></i></div>'
          +popRow('Share of all dog calls',pct(dogs,worldD).toFixed(2)+'%')
          +popRow('Frames harvested',fmt(frames))
          +popRow('Hit rate',frames?rate.toFixed(1)+'%':'&mdash;')
          +'<div class="cpnote">Unreviewed detector output &mdash; some of '
          +'these are goats, sheep and shadows.</div>';
      }else{
        h+='<div class="cpbig" style="color:'+ink+'">'+fmt(frames)+'</div>'
          +'<div class="cpunit">frames harvested</div>'
          +'<div class="cpbar"><i style="width:'+Math.min(100,pct(frames,cMax.n))
          +'%;background:'+ink+'"></i></div>'
          +popRow('Share of the harvest',pct(frames,worldF).toFixed(2)+'%')
          +popRow('Cells with frames',v[4].toLocaleString()+' @ '+cRes+'°')
          +popRow('Dog calls',fmt(dogs));
        if(!clean()&&v[1])h+=popRow('GPS outliers shown',fmt(v[1]));
        if(clean()&&v[1])h+=popRow('GPS outliers hidden',fmt(v[1]));
        if(MODEL[layer])h+='<div class="cpnote">No per-country join for the '
          +'model layers yet, so this card shows the country’s harvest '
          +'numbers.</div>';
      }
      popBody.innerHTML=h;
      pop.hidden=false;
    }
    var pop=document.getElementById('mapPop'),
        popBody=document.getElementById('mapPopBody'),
        popX=document.getElementById('mapPopX'),popName=null;
    function closePop(){pop.hidden=true;popName=null;}
    if(popX)popX.addEventListener('click',closePop);
    document.addEventListener('keydown',function(e){
      if(e.key==='Escape'&&pop&&!pop.hidden)closePop();
    });
    /* Which country is under the pointer, worked out from the coordinates
       rather than from an echarts region event. Two reasons: the geo emits
       nothing for a region unless triggerEvent is set, and even then the
       cells are a series ON TOP of the map, so over land -- the only place
       worth clicking -- the click never reaches the country underneath.
       Resolving from lon/lat treats a cell, a bare country and open sea
       alike. world.json is already in the page; 217 bounding boxes reject
       almost everything before any ray casting happens. */
    var cIdx=null;
    function buildCIdx(){
      cIdx=[];
      (world.features||[]).forEach(function(f){
        var nm=(f.properties||{}).name;
        if(!nm||!f.geometry)return;
        var polys=f.geometry.type==='MultiPolygon'?f.geometry.coordinates
                                                 :[f.geometry.coordinates];
        var x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,parts=[];
        polys.forEach(function(poly){
          if(!poly||!poly.length)return;
          parts.push(poly);
          poly.forEach(function(ring){
            (ring||[]).forEach(function(pt){
              if(pt[0]<x0)x0=pt[0];if(pt[0]>x1)x1=pt[0];
              if(pt[1]<y0)y0=pt[1];if(pt[1]>y1)y1=pt[1];
            });
          });
        });
        if(parts.length)cIdx.push({n:nm,b:[x0,y0,x1,y1],p:parts});
      });
    }
    function inRing(x,y,ring){
      var inside=false,i,j,xi,yi,xj,yj;
      for(i=0,j=ring.length-1;i<ring.length;j=i++){
        xi=ring[i][0];yi=ring[i][1];xj=ring[j][0];yj=ring[j][1];
        if(((yi>y)!==(yj>y))&&(x<(xj-xi)*(y-yi)/(yj-yi)+xi))inside=!inside;
      }
      return inside;
    }
    function countryAt(x,y){
      if(!cIdx)buildCIdx();
      for(var k=0;k<cIdx.length;k++){
        var c=cIdx[k],b=c.b;
        if(x<b[0]||x>b[2]||y<b[1]||y>b[3])continue;
        for(var m=0;m<c.p.length;m++){
          var poly=c.p[m],hit=false;
          /* even-odd across every ring, so a hole punches back out */
          for(var r=0;r<poly.length;r++)if(inRing(x,y,poly[r]))hit=!hit;
          if(hit)return c.n;
        }
      }
      return null;
    }
    /* Every click on the map answers the same question -- which country is
       this -- so it is answered here and nowhere else. A click used to have
       to wait a tick first, to see whether a region marker had claimed it
       for the command generator; that deferral is what made the card feel
       slow, and a click that landed on a marker did nothing at all. Since
       the markers sit on their region's densest ground, that was much of the
       map. The generator is still there, above, driven by its own box. */
    buildCIdx();     /* ~26K vertices: built now so the first click is not
                        the one that pays for it */
    ch.getZr().on('click',function(e){
      var c=pxToLL(e.offsetX,e.offsetY),nm=c?countryAt(c[0],c[1]):null;
      if(!nm||nm===popName){closePop();return;}
      popName=nm;showCountry(nm);
    });
    /* Reset view: whole world at the resting zoom, harvest layer, markers on.
       At rest geo.center is NULL -- echarts fits the map to the container and
       only fills center in once you roam -- so there is no "home" pair to
       stash and put back. Rebuilding the geo component restores that fitted
       state exactly, at whatever size the panel is now. */
    if(resetEl)resetEl.addEventListener('click',function(){
      wantLayer='harvest';   /* a model fetch still in flight must not undo this */
      if(layer!=='harvest'){
        layer='harvest';
        mchips.forEach(function(x){x.classList.toggle('on',x.dataset.l==='harvest')});
      }
      if(regTog)regTog.checked=true;
      if(cleanTog&&hasOut)cleanTog.checked=true;
      if(findEl)findEl.value='';
      ch.setOption({geo:geoOpt},{replaceMerge:['geo']});
      ch.resize();          /* re-fit if the panel was resized while roaming */
      apply();
      roamed();
      toast('map reset');
    });
    /* fly to a region by name */
    if(findEl)findEl.addEventListener('change',function(){
      var q=findEl.value.trim().toLowerCase().replace(/ /g,'_');
      if(!q)return;
      var hit=regData.filter(function(r){return r.key.toLowerCase()===q||r.key.toLowerCase().indexOf(q)===0})[0];
      if(!hit){toast('no region called '+findEl.value);return;}
      unlockMap();
      /* with a custom projection, geo.center is in PROJECTED coordinates --
         lon/lat here pans the camera off the globe into blank space */
      ch.setOption({geo:{center:eeFwd(hit.value),zoom:5}});
      clampCenter();
      roamed();
      findEl.blur();
    });
    /* surveyor HUD. echarts 5.6 hands convertFromPixel's input to unproject
       BEFORE undoing the view transform, so that path returns garbage;
       invert it ourselves from two convertToPixel anchors instead. */
    function pxToLL(px,py){
      try{
        var a=ch.convertToPixel({geoIndex:0},[0,0]);        /* projects to (0,0) */
        var b=ch.convertToPixel({geoIndex:0},[90,45]);
        var f=eeFwd([90,45]);
        var s=(b[0]-a[0])/f[0];
        if(!isFinite(s)||!s)return null;
        return eeInv([(px-a[0])/s,(py-a[1])/s]);
      }catch(_){return null;}
    }
    /* Redrawn on roam as well as on move: zooming under a still cursor
       changes both the coordinate and the grid beneath it, and the readout
       was left asserting the grid it had a moment ago. */
    var hudPx=null;
    function drawHud(){
      if(!hudPx){hud.textContent='';return;}
      var c=pxToLL(hudPx[0],hudPx[1]);
      if(!c||!isFinite(c[0])||Math.abs(c[0])>180||Math.abs(c[1])>90){hud.textContent='';return;}
      hud.textContent=Math.abs(c[1]).toFixed(1)+'°'+(c[1]<0?'S':'N')+' '+
        Math.abs(c[0]).toFixed(1)+'°'+(c[0]<0?'W':'E')+' · '+cur.res+'° grid';
    }
    mapEl.addEventListener('mousemove',function(e){
      var r=mapEl.getBoundingClientRect();
      hudPx=[e.clientX-r.left,e.clientY-r.top];
      drawHud();
    });
    mapEl.addEventListener('mouseleave',function(){hudPx=null;hud.textContent=''});
    /* A resize refits the map, so a centre that was against an edge a moment
       ago can now sit outside the bounds -- narrowing the window while panned
       into a corner left a quarter of the panel empty. The clamp only ran on
       roam, and a resize is not one. Repaint too: the viewport the cells were
       culled to is the old one. */
    function refit(){
      var r=mapEl.getBoundingClientRect();
      if(!r.width||!r.height)return;   /* fold shut: nothing to measure */
      ch.resize();clampCenter();paint(true);drawHud();
    }
    window.addEventListener('resize',refit);
    /* Reopening the fold is a viewport change too. While it was shut the
       panel measured 0x0, so a resize in the meantime clamped against
       nothing; the generic fold handler only calls resize(), which refits
       the geo but leaves the centre where it was. */
    var mfold=document.getElementById('f-map');
    if(mfold)mfold.addEventListener('toggle',function(){
      if(mfold.open)refit();
    });
  }).catch(function(){mapEl.innerHTML='<div style="color:#69727d;padding:40px;text-align:center">map data unavailable</div>'});
})();
var bEl=document.getElementById('bars');
if(typeof echarts==='undefined'){
  bEl.innerHTML='<div style="color:#69727d;padding:50px;text-align:center">Chart library not loaded.</div>';
}else{
var grid={lineStyle:{color:'rgba(130,140,150,.09)'}};
echarts.init(bEl,null,{renderer:'canvas'}).setOption({
  backgroundColor:'transparent',
  tooltip:{trigger:'axis',axisPointer:{type:'shadow'},backgroundColor:'#21262d',borderColor:'#2c333b',borderWidth:1,textStyle:{color:'#eef1f4'},formatter:function(p){return p[0].name+'<br/><b>'+fmt(p[0].value)+'</b> ground animals'}},
  grid:{left:6,right:56,top:6,bottom:6,containLabel:true},
  xAxis:{type:'value',axisLine:{show:false},axisTick:{show:false},axisLabel:{color:'#98a2ad',fontSize:11,formatter:fmt},splitLine:grid},
  yAxis:{type:'category',data:D.regions,axisLine:{lineStyle:{color:'#2c333b'}},axisTick:{show:false},axisLabel:{color:'#c4ccd4',interval:0,fontSize:11}},
  series:[{type:'bar',data:D.dogs,barWidth:'66%',itemStyle:{borderRadius:[0,4,4,0],color:new echarts.graphic.LinearGradient(0,0,1,0,[{offset:0,color:'#d8923a'},{offset:1,color:'#f0b85f'}])},label:{show:true,position:'right',color:'#828d98',fontSize:10,formatter:function(p){return fmt(p.value)}}}]});
}
window.addEventListener('resize',function(){var c=echarts.getInstanceByDom(bEl);if(c)c.resize()});
/* ── the machine: cpu, memory, the card, and what it is all waiting on ───── */
(function(){
  var el={}, ids=['syCpu','syLoad','syMem','sySwap','syGpu','syVram','syIo',
                  'syCpuStall','syMeta','syVerdict'];
  for(var i=0;i<ids.length;i++)el[ids[i]]=document.getElementById(ids[i]);
  if(!el.syCpu)return;
  var N=90,hist={cpu:[],mem:[],gpu:[],io:[]},DASH='\\u2014';
  /* percentages are drawn against 100, not against their own maximum: a card
     whose axis follows the data turns 3% jitter into a mountain range */
  var draw={
    cpu:mkSpark(document.getElementById('sySparkCpu'),SPARK_ACC,100),
    mem:mkSpark(document.getElementById('sySparkMem'),SPARK_COOL,100),
    gpu:mkSpark(document.getElementById('sySparkGpu'),SPARK_OK,100),
    io:mkSpark(document.getElementById('sySparkIo'),SPARK_HOT,100)};
  function gb(b){return (b/1073741824)}
  function push(k,v){
    if(v==null||v!==v)return;
    hist[k].push(+v.toFixed(1));
    if(hist[k].length>N)hist[k].shift();
    draw[k](hist[k]);
  }
  function pc(v,d){return v==null?DASH:v.toFixed(d==null?0:d)+'%'}
  function paint(j){
    if(!j)return;
    el.syCpu.textContent=pc(j.cpu);
    el.syLoad.textContent=(j.load==null?DASH:j.load.toFixed(2)+' load')+
      ' \\u00b7 '+j.cores+' cores';
    /* load is per-core: 18 on a 16-core box is a queue, not a busy machine,
       and the two readings disagreeing is the interesting case */
    el.syLoad.className='sysub'+(j.load!=null&&j.cores&&j.load>j.cores*1.25
      ?' warn':'');
    var mu=gb(j.mem_used||0),mt=gb(j.mem_total||0);
    el.syMem.textContent=mt?mu.toFixed(1)+' / '+mt.toFixed(0)+' GB':DASH;
    /* Swap in use is the line that matters on this box: the target is to sit
       just under the RAM ceiling, and the first sign of overshooting is not
       a memory figure but pages going to disk. */
    var su=gb(j.swap_used||0);
    el.sySwap.textContent=j.swap_total
      ?(su<0.05?'no swap in use':su.toFixed(1)+' GB swapped')
      :'no swap configured';
    el.sySwap.className='sysub'+(su>=8?' bad':su>=0.5?' warn':'');
    var g=j.gpu;
    /* one decimal: this workload's honest figure is single-digit, and a whole
       number would round the difference between an idle card and a working
       one away to nothing */
    el.syGpu.textContent=g?pc(g.util,1):'no card';
    el.syVram.textContent=g&&g.mem_total
      ?(g.util_peak?'peak '+g.util_peak.toFixed(0)+'% \\u00b7 ':'')+
       (g.mem_used/1024).toFixed(1)+' GB'+
       (g.temp!=null?' \\u00b7 '+g.temp.toFixed(0)+'\\u00b0C':'')+
       (g.power!=null?' \\u00b7 '+g.power.toFixed(0)+' W':'')
      :(g?DASH:'nvidia-smi not answering');
    el.syIo.textContent=j.io_stall==null?DASH:pc(j.io_stall,1);
    el.syCpuStall.textContent=j.cpu_stall==null
      ?'kernel reports no pressure'
      :'cpu stall '+j.cpu_stall.toFixed(1)+'%';
    el.syIo.parentNode.className='kpi spk'+(j.io_stall>=40?' hot':'');
    /* The one sentence worth putting in the header: on a box that spends its
       life on long batch jobs, WHICH resource is the ceiling decides whether
       any knob is worth turning. Storage wins here more often than not --
       decoding a 8000x4000 panorama is 98% of the gate's cost, so the card
       sits near zero while six disks are read flat out. */
    var v='';
    if(j.io_stall!=null&&j.io_stall>=40)v='waiting on disk';
    else if(g&&g.util!=null&&g.util>=70)v='gpu bound';
    else if(j.cpu!=null&&j.cpu>=85)v='cpu bound';
    el.syVerdict.textContent=v;
    el.syVerdict.className='syverdict'+(v==='waiting on disk'?' io':
      v==='gpu bound'?' gpu':'');
    el.syMeta.textContent=g&&g.name?g.name:'';
    push('cpu',j.cpu);
    push('mem',mt?100*mu/mt:null);
    push('gpu',g?g.util:null);
    push('io',j.io_stall);
  }
  /* A collapsed fold is not being read, and this one costs a live nvidia-smi
     to answer. The detection panel already stops when its fold shuts; this
     one polled on regardless, twice a second, at whatever the section was
     hiding. */
  var fold=document.getElementById('f-sys');
  function poll(){
    if(document.hidden||(fold&&!fold.open))return;
    fetch('/api/sys').then(function(r){return r.json()})
      .catch(function(){return null}).then(paint);
  }
  if(fold)fold.addEventListener('toggle',function(){
    if(fold.open){poll();for(var k in hist)draw[k](hist[k])}
  });
  document.addEventListener('visibilitychange',function(){
    if(!document.hidden)poll();
  });
  poll();setInterval(poll,2000);
  var rz=null;
  window.addEventListener('resize',function(){
    if(rz)clearTimeout(rz);
    rz=setTimeout(function(){
      for(var k in hist)draw[k](hist[k]);
    },150);
  });
})();

/* ── which stage the section is showing ─────────────────────────────────────
   Three passes over one store, so one section and one set of card shapes.
   Only one polls at a time: the others' numbers do not change while they are
   not running, and three pollers for one open fold is a cost with nothing
   behind it.
   The two classifier stages share the SAME panel. They differ in what they
   read and what they call the positive class, and in nothing the layout can
   see, so the labels are swapped rather than the markup duplicated. */
(function(){
  var sw=document.getElementById('stagesw');
  if(!sw)return;
  var STAGES={detect:1,gate:1,leash:1};
  var stage=STAGES[localStorage.getItem('sdStage')]
    ?localStorage.getItem('sdStage'):'detect';
  function paintStage(){
    var det=stage==='detect';
    var a=document.getElementById('detOn'), b=document.getElementById('gateOn'),
        off=document.getElementById('detOff');
    if(a)a.hidden=!det;
    if(off)off.hidden=!det;
    if(b)b.hidden=det;
    /* by id, not by class: querySelector('.swctl') meant "whichever control
       comes first in the document", which is only the detector's by accident
       of source order */
    var sc=document.getElementById('sweepCtl'), gc=document.getElementById('gateCtl');
    if(sc)sc.hidden=!det;
    if(gc)gc.hidden=det;
    var h=document.getElementById('stgHint');
    if(h)h.textContent=det
      ? 'live, updates every 5 s while open'
      : stage==='leash'
        ? 'over every box the gate called a dog'
        : 'over every detection the sweep committed';
    /* the share card is the one label that is about the model rather than
       the run, so it is the one that has to follow the stage */
    var dl=document.getElementById('gDogLbl');
    if(dl)dl.textContent=stage==='leash'?'On a leash':'Called dog';
    /* each stage audits itself; the link follows the tab rather than always
       pointing at the gate's */
    var al=document.getElementById('gAuditLink');
    if(al)al.href=stage==='leash'?'/audit/leash':'/audit';
    var bs=sw.querySelectorAll('.stagebtn');
    for(var i=0;i<bs.length;i++){
      var on=bs[i].getAttribute('data-stage')===stage;
      bs[i].classList.toggle('on',on);
      bs[i].setAttribute('aria-selected',on?'true':'false');
    }
    window.__stage=stage;
    if(!det&&window.__gatePoll)window.__gatePoll();
  }
  sw.addEventListener('click',function(e){
    var b=e.target&&e.target.closest&&e.target.closest('.stagebtn');
    if(!b)return;
    stage=b.getAttribute('data-stage');
    localStorage.setItem('sdStage',stage);
    paintStage();
  });
  paintStage();
})();

/* ── the gate's progress, read from the shards it has written ────────────── */
(function(){
  var box=document.getElementById('gateOn');
  if(!box)return;
  function fmt(n){return (n||0).toLocaleString()}
  function dur(s){
    if(s==null||!isFinite(s))return '—';
    var h=Math.floor(s/3600), m=Math.round((s%3600)/60);
    return h?h+'h '+m+'m':m+'m';
  }
  /* Same trend line the detector's img/s card carries. It is worth more here
     than there: this rate is what the ETA is built from, and a run whose
     throughput is sagging as it moves onto a slower drive says so in the
     shape long before it says so in the number. */
  var gSpark=mkSpark(document.getElementById('gateSpark'),SPARK_OK),
      gHist=[],GN=90,histFor=null;
  function paint(j){
    if(!j)return;
    /* the trend belongs to ONE stage: carrying the gate's rate into the leash
       panel would draw a line from a run that is not this one */
    if(j.stage!==histFor){gHist=[];histFor=j.stage}
    pace(j.running?2000:5000);
    /* only while it runs: a stopped run's last rate repeated ninety times
       would draw a flat line that looks like a measurement */
    if(j.running&&j.rate!=null&&j.rate===j.rate){
      gHist.push(+(+j.rate).toFixed(1));
      if(gHist.length>GN)gHist.shift();
    }
    gSpark(gHist);
    /* A stage with no plan yet has no totals at all, and fmt(undefined) is
       the string "NaN" -- six of them across the cards, which reads as a
       broken panel rather than one that has not been asked to do anything.
       Absent is a dash. */
    /* `planned` is set on every payload this server builds, so a missing one
       means the response is not a progress document at all -- the error path
       returns {ever:false,error:...}, and treating that as "planned" put
       "0 of 0 detections judged" under the error message. Absent is unknown,
       and unknown is a dash. */
    var DASH='\u2014',known=j.planned===true;
    /* A stage with every planned shard on disk is FINISHED, which is a third
       thing next to running and stopped-part-way -- and the server is the one
       that knows it, because "done" is the shard test the runner itself uses
       and not rows>=total. Without it a gate that had judged all 4,688,510 of
       its detections said "paused", offered "Resume", and put "3,292,062
       frames to open" under a full bar reading 100.0%. */
    var done=known&&j.done===true;
    function K(v,f){return (!known||v==null||v!==v)?DASH:f(v)}
    var pct=(j.pct||0)*100;
    document.getElementById('gPct').textContent=
      (known&&j.total)?pct.toFixed(1)+'%':DASH;
    document.getElementById('gDone').textContent=K(j.rows,fmt);
    /* a finished stage has no ETA and does not need one -- it says so, the
       same word the detector's card uses for the same state */
    document.getElementById('gEta').textContent=
      j.running?dur(j.eta_s):(done?'complete':DASH);
    document.getElementById('gDog').textContent=
      j.dog_share==null?'—':(j.dog_share*100).toFixed(1)+'%';
    /* Hover gives the counts in full. fmt() abbreviates past a thousand
       everywhere on this page, which is right for a headline and wrong for
       the one place you went looking for the exact number -- so these are
       written out in full, with separators. */
    var dcard=document.getElementById('gDogCard');
    if(dcard)dcard.title=(!known||j.dogs==null)
      ?'no verdicts yet'
      :j.dogs.toLocaleString('en-US')+' of '+j.dogs_of.toLocaleString('en-US')+
       ' boxes judged so far were called a dog \\u2014 '+
       (j.dogs_of-j.dogs).toLocaleString('en-US')+' were not';
    document.getElementById('gNow').textContent=j.running?K(j.rate,fmt):DASH;
    document.getElementById('gSus').textContent=K(j.sustained,fmt);
    document.getElementById('gFill').style.width=Math.min(100,pct)+'%';
    document.getElementById('gCount').textContent=known
      ?fmt(j.rows)+' of '+fmt(j.total)+' detections judged'+
       (j.shards?' \u00b7 '+fmt(j.shards)+' shards written':'')
      :'nothing planned for this stage yet';
    /* while it runs, the honest headline is frames OPENED: a shard is 20,000
       of them, so the judged count above sits still for minutes at a time and
       a run that had just started read as a run that had done nothing */
    document.getElementById('gRun').textContent=
      j.images_done!=null
        ? fmt(j.images_done)+' of '+fmt(j.images)+' frames opened'+
          (j.img_s?' · '+j.img_s.toFixed(0)+' frames/s':'')+
          ' · '+(j.model||'')
        : (j.images?fmt(j.images)+(done?' frames opened · ':' frames to open · ')+
            (j.model||'')+
            (j.created?' · planned '+j.created:''):'—');
    /* Three things this line has to be able to say, and only one of them is
       an error: a stage waiting on the one upstream, a stage that has never
       been planned, and a run that has started but not yet closed a shard. */
    var up=j.upstream, waiting=up&&!up.ready;
    /* a pass over a candidate detector's store: not the live verdicts, and
       the buttons act on the live record only, so they go */
    var gctl=document.getElementById('gateCtl');
    if(gctl&&window.__stage!=='detect')gctl.hidden=!!j.side_store;
    document.getElementById('gMeta').textContent=(j.side_store
      ? 'separate store '+(j.store||'')+' \u2014 a candidate detector\u2019s '+
        'boxes, not the live verdicts. ':'')+(j.error||
      (waiting
        ? 'waiting on the '+up.title+' \u2014 '+fmt(up.rows)+' of '+
          fmt(up.total)+' boxes judged. This stage reads its verdicts, so it '+
          'cannot be planned until that finishes.'
        : !j.planned
          ? (j.planning
              ? 'building the work list for this stage \u2014 a join over '+
                'the whole store, a few minutes'
              : 'no work list for this stage yet \u2014 Plan builds one')
          : j.running&&j.images_done==null&&!j.rows
            ? 'running \u2014 nothing is written until the first shard '+
              'closes at 20,000 frames'
            : ''));
    var pill=document.getElementById('gateState'),
        btn=document.getElementById('gateBtn');
    if(pill){
      pill.textContent=j.running?'running'
        :j.planning?'planning'
        :done?'complete'
        :waiting?'waiting':(j.rows?'paused':'not started');
      pill.className='swpill'+(j.running?' on':'');
    }
    if(btn&&btn.dataset.busy!=='1'){
      var what=j.stage==='leash'?'leash':'gate';
      /* A stage with no work list needs one built before it can run, and
         that is a different button doing a different thing -- saying Run and
         quietly planning instead would be a lie about what the click does. */
      var needsPlan=known===false&&!waiting;
      /* Nothing to press on a finished stage: the runner skips every shard
         already on disk, so a click would start a job that exits having done
         nothing -- and "Resume" said it would pick up work that does not
         exist. Unavailable with a sentence saying why, the way `waiting` is. */
      var over=done&&!j.running;
      btn.disabled=!j.can_run||j.planning||over;
      btn.textContent=j.planning?'Planning\u2026'
        :j.running?'Stop'
        :needsPlan?'Plan '+what
        :(j.rows&&!over?'Resume':'Run '+what);
      btn.title=waiting
        ? 'the '+up.title+' has to finish first \u2014 this stage judges its dogs'
        : j.planning
          ? 'building the work list \u2014 a few minutes over the whole store'
          : needsPlan
            /* a greyed-out Plan says why (no interpreter, model dir gone) */
            ? (!j.can_run&&j.run_error?j.run_error
                :'build the work list for this stage, then run it')
            : over
              ? 'every planned shard is written \u2014 this stage has judged '+
                'all of it, and there is nothing left to resume'
              : j.can_run
                ? (j.running?'stop after the shard in flight \u2014 finished shards are kept'
                            :(what==='leash'
                              ?'judge every box the gate called a dog; resumes where it left off'
                              :'judge every detection the sweep committed; resumes where it left off'))
                : (j.run_error||'no interpreter configured for the '+what);
    }
    /* Re-run with the promoted model: offered wherever there is a record to
       replace and nothing in flight. The runner skips every shard on disk,
       so the old verdicts are moved to an archive first -- never deleted. */
    var rr=document.getElementById('gateRerun');
    if(rr&&rr.dataset.busy!=='1'){
      var best=j.best_model||'',had=Object.keys(j.models||{});
      var same=had.length===1&&had[0]===best;
      /* a ViT record while the promoted model is YOLO: no re-run at all --
         it would archive the better verdicts and judge with the worse model.
         The reason is on the model line below instead. */
      rr.hidden=!best||!j.rows||!!j.running||!!j.planning||!!waiting||
        !!j.rerun_blocked;
      rr.disabled=!j.can_rerun;
      rr.textContent=same?'Re-run':'Re-run with '+best;
      rr.dataset.best=best;
      rr.dataset.had=had.join(', ')||'an unknown model';
      rr.dataset.rows=String(j.rows||0);
      rr.title=(same?'every verdict here is already '+best+
                     '; this judges every box again with it'
                    :'judged so far by '+rr.dataset.had+
                     '; this judges every box again with '+best)+
               ' — the old verdicts are moved to an archive, not deleted'+
               (j.rerun_error?'. Unavailable: '+j.rerun_error:'');
    }
    var gm=document.getElementById('gModel');
    if(gm){
      var by=j.models||{},names=Object.keys(by);
      gm.hidden=!names.length&&!j.best_model;
      gm.innerHTML=modelLine('Verdicts by',
        names.length?names.join(' + '):'',
        (names.length>1?names.map(function(n){return n+' '+fmt(by[n])}).join(', ')+' \u00b7 ':'')+
        (j.last_shard_at?'last shard '+new Date(j.last_shard_at*1000).toLocaleString():''),
        j.rerun_blocked?'':j.best_model)+
        (j.rerun_blocked?' \u00b7 <span class="diff">'+
          String(j.rerun_blocked).replace(/[&<>"]/g,function(c){
            return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})+
          '</span>':'');
    }
    var ga=document.getElementById('gArch'),la=j.last_archive;
    if(ga){
      ga.hidden=!la;
      if(la)ga.textContent='previous run ('+
        (Object.keys(la.models||{}).join(', ')||'unknown model')+
        ') archived '+(la.archived_at||la.name)+
        (la.restored?' — since restored'
                    :' — to put it back: '+(la.restore||''));
    }
  }
  var gen=0;
  var gfold=document.getElementById('f-detect');
  function poll(){
    var st=window.__stage;
    if((st!=='gate'&&st!=='leash')||document.hidden)return;
    /* same rule as the detector's: a shut fold is not being looked at, and
       this one now asks every two seconds */
    if(gfold&&!gfold.open)return;
    var mine=++gen;
    fetch('/api/gate?stage='+encodeURIComponent(st))
      .then(function(r){return r.json()})
      .catch(function(){return null})
      .then(function(j){if(mine===gen)paint(j)});
  }
  window.__gatePoll=poll;
  /* A running gate publishes every second, so ask at a rate you can see it
     at. Idle, nothing changes between shards or at all, and 5 s of a poll
     that returns the same document is 5 s of nothing. */
  var tick=null,every=0;
  function pace(ms){
    if(every===ms)return;
    every=ms;
    if(tick)clearInterval(tick);
    tick=setInterval(poll,ms);
  }
  pace(5000);
  var btn=document.getElementById('gateBtn');
  if(btn)btn.addEventListener('click',function(){
    var stopping=this.textContent.indexOf('Stop')===0;
    /* one line: the page template is a NON-raw Python string, so a \n
       written here arrives as a real newline and takes the whole script
       with it -- the same trap an escaped apostrophe sprang once already */
    if(stopping&&!confirm('Stop the gate? The shard in flight is lost; every '+
      'finished shard is kept, and Resume picks up from there.'))return;
    btn.dataset.busy='1';btn.disabled=true;
    btn.textContent=stopping?'Stopping…':'Starting…';
    fetch('/api/gate',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action:stopping?'stop':'start',
                           stage:window.__stage==='leash'?'leash':'gate'})})
      .then(function(r){return r.json()})
      .catch(function(){return {ok:false,msg:'the dashboard did not answer'}})
      .then(function(j){
        btn.dataset.busy='';btn.disabled=false;
        if(j&&!j.ok&&j.msg)document.getElementById('gMeta').textContent=j.msg;
        poll();setTimeout(poll,1500);
      });
  });
  var rr=document.getElementById('gateRerun');
  if(rr)rr.addEventListener('keydown',function(e){
    if(e.key===' '||e.key==='Enter')e.stopPropagation();
  });
  if(rr)rr.addEventListener('click',function(e){
    /* inside <summary>: a bare click would fold the panel */
    e.preventDefault();e.stopPropagation();
    var st=window.__stage==='leash'?'leash':'gate';
    /* one line, for the same reason as the Stop confirm above */
    if(!confirm('Re-run the '+(st==='leash'?'leash model':'dog-bin gate')+
      ' with '+rr.dataset.best+'? The '+fmt(Number(rr.dataset.rows))+
      ' verdicts from '+rr.dataset.had+' are moved to data/'+st+
      '/archive (not deleted; gate_store.py restore puts them back), and '+
      'every box is judged again from the start.'+
      (st==='gate'?' The leash stage reads these verdicts: re-run it after '+
       'this finishes.':'')))return;
    rr.dataset.busy='1';rr.disabled=true;
    rr.textContent='Setting aside…';
    fetch('/api/gate',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action:'rerun',stage:st})})
      .then(function(r){return r.json()})
      .catch(function(){return {ok:false,msg:'the dashboard did not answer'}})
      .then(function(j){
        rr.dataset.busy='';rr.disabled=false;
        if(j&&j.msg)document.getElementById('gMeta').textContent=j.msg;
        poll();setTimeout(poll,1500);
      });
  });
})();

/* ── detection sweep panel (§7.4 / A.5) ── polls /api/detect every 5 s, but
   ONLY while its fold is open and the tab is visible — every fetch consumes a
   ThreadingHTTPServer thread. The img/s sparkline (last ~15 min at 5 s
   samples) draws as the subtle background of the "img/s (now)" KPI chip.
   Raw window keys (w60/w900) never reach the page — they render as
   "img/s (now)" / "img/s (sustained)". */
(function(){
  var fold=document.getElementById('f-detect');
  if(!fold)return;
  var off=document.getElementById('detOff'),on=document.getElementById('detOn'),
      dEl=document.getElementById('detDrives'),rEl=document.getElementById('detRegions'),
      rHead=document.getElementById('detRegHead'),hEl=document.getElementById('detHealth'),
      hHead=document.getElementById('detHealthHead'),
      eEl=document.getElementById('detErrs'),mEl=document.getElementById('detMeta'),
      sEl=document.getElementById('detSpark'),
      hPct=document.getElementById('dhPct'),hEta=document.getElementById('dhEta'),
      hNow=document.getElementById('dhNow'),hSus=document.getElementById('dhSus'),
      hDone=document.getElementById('dhDone'),hRun=document.getElementById('dhRun'),
      hFill=document.getElementById('dhFill'),hCount=document.getElementById('dhCount'),
      hPos=document.getElementById('dhPos');
  var POLL=5000,SPARK_N=180,timer=null,inflight=false,spark=null,samples=[];
  var lastJ=null,errOpen=false,srz=null;
  window.addEventListener('resize',function(){
    if(srz)clearTimeout(srz);
    srz=setTimeout(function(){if(spark)spark.resize()},150);
  });
  /* The cards NEVER disappear: an idle sweep (or a field the writer has not
     published) renders this dash in the number's place, so the layout is
     identical before and after the sweep starts and nothing jumps. */
  var DASH='\\u2014',live=false;
  function n(v,f){return (!live||v==null||v!==v)?DASH:f(v)}
  /* What stays true after the run stops. A finished sweep's totals are facts
     about work that happened; only rates and an ETA describe a process, and
     only those go to a dash when there is no process. */
  function p(v,f){return (v==null||v!==v)?DASH:f(v)}
  /* An idle payload carries no drives/regions at all, so the row rosters would
     vanish with it. Remember the last one we saw (and across reloads) and draw
     it dashed instead. */
  var roster={drives:[],regions:[]};
  try{var _r=JSON.parse(localStorage.getItem('sdDetRoster'));
      if(_r&&_r.drives&&_r.regions)roster=_r;}catch(_){}
  function keep(k,names){
    if(!names.length||roster[k].join()===names.join())return;
    roster[k]=names;
    try{localStorage.setItem('sdDetRoster',JSON.stringify(roster))}catch(_){}
  }
  function hnum(v){v=+v||0;return v>=1e6?fmt(v):v.toLocaleString('en-US')}
  function etaTxt(s){if(s==null||!isFinite(s))return '\\u2014';
    if(s<=0)return 'done';
    if(s<60)return '<1 min left';
    if(s<5400)return Math.round(s/60)+' min left';
    if(s<129600)return (s/3600).toFixed(1)+' hours left';
    return (s/86400).toFixed(1)+' days left';}
  function agoTxt(s){s=Math.max(0,Math.round(s));
    if(s<90)return s+' s ago';
    if(s<5400)return Math.round(s/60)+' min ago';
    if(s<129600)return (s/3600).toFixed(1)+' h ago';
    return (s/86400).toFixed(1)+' days ago';}
  function bar(p,color){return '<div class="bar"><div class="fill" style="width:'+Math.max(0,Math.min(+p||0,100)).toFixed(1)+'%;background:'+(color||'var(--acc)')+'"></div></div>'}
  function chip(t,warn){return '<span class="chip"'+(warn?' style="border-color:rgba(216,116,58,.5);color:#d8743a"':'')+'>'+t+'</span>'}
  function errSum(j){var e=(j&&j.errors)||{},n=0,k;for(k in e)n+=e[k]||0;return n}
  function drawSpark(){
    if(typeof echarts==='undefined'||!sEl)return;
    /* `samples` is in-memory, so it restarts empty on every page load. Two
       points on a band-centred category axis paint a line from 25% to 75% of
       the card -- a hard-edged block that reads as a rendering fault. Show
       nothing until the series is long enough to be a trend. */
    if(samples.length<4){sEl.style.display='none';return}
    sEl.style.display='';
    if(!spark)spark=echarts.init(sEl,null,{renderer:'canvas'});
    /* The canvas is sized at init(). The KPI card is a grid track whose width
       is not final on the first paint, so without this the chart keeps the
       stale size and its fill stops mid-card. */
    spark.resize();
    spark.setOption({backgroundColor:'transparent',animation:false,
      grid:{left:0,right:0,top:2,bottom:0},
      /* boundaryGap:false -- a sparkline must run edge to edge, not sit
         inset by half a band at each end */
      xAxis:{type:'category',show:false,boundaryGap:false,
             data:samples.map(function(_,i){return i})},
      yAxis:{type:'value',show:false,min:0},
      tooltip:{show:false},
      series:[{type:'line',data:samples,symbol:'none',
        lineStyle:{width:1,color:'rgba(232,166,69,.55)'},
        areaStyle:{color:'rgba(232,166,69,.10)'}}]});
  }
  function render(j){
    /* Three states, not two. A fetch that failed and a status document that
       is not there both say NOTHING about the sweep, and painting either as
       "idle" redrew a finished 32.5M-image harvest as "0 of 17 complete":
       the remembered roster with every bar at zero and a header counting
       them as not started. Unknown holds the last good numbers instead, the
       way the machine and the gate panels beside it do with `if(!j)return`.
       Only the very first poll has nothing to hold, and that says so. */
    if(!j||j.ever===false){
      if(!lastJ){
        off.textContent='no sweep status yet';
        dEl.innerHTML='<div class="dnone">no drives reported</div>';
        rEl.innerHTML='<div class="dnone">no per-region data</div>';
      }
      return;
    }
    lastJ=j;
    live=!!j.running;
    /* idle is a STATUS LINE now — the cards below stay put and go to dashes */
    off.style.display=live?'none':'';
    if(!live)off.textContent='sweep idle'+(j.age_s!=null?' \\u2014 last run '+agoTxt(j.age_s):'')+
      (j.state==='failed'?' (failed)':'');
    /* headline: % complete, human ETA, now/sustained throughput. imgs_done is
       GLOBAL (all-time, across restarts) — the %, the bar and the ETA are all
       against imgs_total, never against the per-process run_imgs_done. */
    var ips=j.img_per_sec||{},rNow=+ips.w60||0,rSus=+ips.w900||0;
    /* NOT gated on live: how much of the store has been swept is a fact about
       work done. Gating it printed 0.00% and an empty bar under a finished
       sweep, which reads as "nothing happened" -- the exact opposite. */
    var tot=+j.imgs_total||0,pct=tot?100*(+j.imgs_done||0)/tot:0;
    /* always 2 decimals: at ~50 img/s the third digit is the only one that
       visibly moves, and a field that switches precision at 10% jitters */
    hPct.textContent=tot?(pct.toFixed(2)+'%'):DASH;
    hDone.textContent=p(j.imgs_done,hnum);
    /* a finished run has no ETA and does not need one -- it says so */
    hEta.textContent=live?etaTxt(j.eta_s):(j.finished?'complete':DASH);
    hNow.textContent=n(ips.w60,function(v){return (+v).toFixed(1)});
    hSus.textContent=n(ips.w900,function(v){return (+v).toFixed(1)});
    hFill.style.width=Math.min(pct||0,100).toFixed(2)+'%';
    if(hPos)hPos.textContent=p(j.positives,hnum);
    /* every figure on this line is ALL-TIME, so say so -- the same line used
       to mix a global image count with a per-process positives count and
       reported a 0.1% hit rate against a true ~2.8% */
    hCount.textContent='all-time: '+p(j.imgs_done,hnum)+' of '+
      (tot?hnum(tot):DASH)+' images \\u00b7 '+p(j.positives,hnum)+' positives'+
      (j.positive_rate!=null?' ('+j.positive_rate+'%)':'')+
      (j.boxes_total!=null?' \\u00b7 '+hnum(j.boxes_total)+' boxes':'');
    if(hRun)hRun.textContent=(live?'this run: ':'last run: ')+
      p(j.run_imgs_done,hnum)+' images'+
      (j.run_positives!=null?' \\u00b7 '+p(j.run_positives,hnum)+' positives':'')+
      (j.started_at?' \\u00b7 since '+j.started_at:'');
    if(live){samples.push(+rNow.toFixed(1));if(samples.length>SPARK_N)samples.shift();}
    drawSpark();
    /* per drive: name · bar · rate; queue only when nonzero, badge only when
       stalled. Idle keeps the rows (from the remembered roster) and dashes
       the numbers rather than dropping the block. */
    var dr=j.drives||{},dk=Object.keys(dr).sort();
    keep('drives',dk);
    dEl.innerHTML=(dk.length?dk:roster.drives).map(function(nm){
      /* the bar is progress (permanent); only the img/s beside it needs a
         running reader to mean anything */
      var d=dr[nm]||{},known=d.total!=null,p=known&&d.total?100*d.done/d.total:0;
      return '<div class="drow'+(known?'':' dmut')+'"><span class="dn">'+esc(nm)+'</span>'+
        bar(known?p:0,pctColor(known?p:0))+
        '<span class="dv">'+(known&&d.total?p.toFixed(0)+'% \\u00b7 ':'')+
        (live?n(d.rate,function(v){return (+v).toFixed(1)}):DASH)+' img/s'+
        (live&&d.queue_depth?' \\u00b7 queue '+fmt(d.queue_depth):'')+'</span>'+
        /* The 30 s threshold was tuned against a USB enclosure that parks its
           disk aggressively; the badge means "no bytes moved", which is a
           spin-down on that hardware but may be anything on yours. The tooltip
           says what was MEASURED, not what this one host's enclosure does. */
        (live&&d.stalled?'<span class="dbadge" title="no progress for 30 s">stalled</span>':'')+
        '</div>';
    }).join('')||'<div class="dnone">no drives reported</div>';
    /* regions: the FULL planned roster (scrolls past ~300px) so a partial
       sweep never reads as "only these regions exist".
       Order: IN PROGRESS first (that is the only group anything is happening
       to), nearest-to-done first within it; then finished; then untouched,
       muted. A plain % desc put every 100% region above the ones actually
       moving -- which is the comment this code carried while doing the
       opposite. */
    var rg=j.regions||{},rk=Object.keys(rg);
    keep('regions',rk);
    function rank(r){
      if(r.p!=null&&r.p>0&&r.p<100) return 0;   /* moving */
      if(r.p!=null&&r.p>=100) return 1;         /* done */
      return 2;                                  /* not started */
    }
    var all=(rk.length?rk:roster.regions).map(function(nm){
        return {n:nm,p:(rg[nm]!=null)?+rg[nm]||0:null}})
      .sort(function(a,b){
        var ra=rank(a),rb=rank(b);
        if(ra!==rb) return ra-rb;
        if(ra===0) return (b.p||0)-(a.p||0)||a.n.localeCompare(b.n);
        return a.n.localeCompare(b.n);
      });
    var prog=all.filter(function(r){return r.p>0&&r.p<100});
    var doneN=all.filter(function(r){return r.p!=null&&r.p>=100}).length;
    /* the count is only a count of what this payload said. A remembered
       roster has no percentages in it at all, and counting those as "0 of 17
       complete" reports work not done from the absence of an answer. */
    rHead.textContent=(!all.length||!rk.length)?'Per region'
      : live?('Per region \\u2014 '+prog.length+' of '+all.length+' in progress')
      : ('Per region \\u2014 '+doneN+' of '+all.length+' complete');
    rEl.innerHTML=all.map(function(r){
      return '<div class="drow'+(r.p>0?'':' dmut')+'"><span class="dn">'+esc(r.n.replace(/_/g,' '))+'</span>'+
        bar(r.p||0,pctColor(r.p||0))+
        /* a region's completion is what was DONE, not what is happening:
           it survives the sweep stopping, so it is not gated on live */
        '<span class="dv">'+p(r.p,function(v){return v.toFixed(1)+'%'})+'</span></div>';
    }).join('')||'<div class="dnone">no per-region data</div>';
    /* classifier: gauge only once crops actually flow (A.5). What it measured
       is a share of crops already classified, so it outlives the run that
       measured it -- the gate on `live` said "unknown" about a number the
       panel was holding, which is the same mistake as the error line below. */
    /* A HEADING OVER NOTHING IS NOISE. Until crops have been classified this
       section has no number to give, and it used to take two lines to say
       so: a title, and a sentence under it explaining the absence. The whole
       section now appears with its first measurement. */
    var haveClass=(j.crops_classified||0)>0;
    if(hHead)hHead.hidden=!haveClass;
    if(hEl)hEl.hidden=!haveClass;
    if(haveClass){
      var band=j.not_a_dog_band||{lo:7,hi:16},nd=j.not_a_dog_rate,SCALE=30;
      var bad=band.in_band===false;
      hEl.innerHTML='<div class="drow" title="share of detected crops that aren\\u2019t dogs \\u2014 expected '+band.lo+'\\u2013'+band.hi+'% from labelled data">'+
        '<span class="dn">not_a_dog</span>'+
        '<div class="dband"><div class="zone" style="left:'+(100*band.lo/SCALE)+'%;width:'+(100*(band.hi-band.lo)/SCALE)+'%"></div>'+
        (nd!=null?'<div class="cur'+(bad?' bad':'')+'" style="left:'+Math.min(100*nd/SCALE,99)+'%"></div>':'')+
        '</div><span class="dv">'+(nd!=null?nd+'%'+(bad?' \\u26a0 outside ':' \\u00b7 healthy ')+band.lo+'\\u2013'+band.hi+'%':'\\u2014')+'</span></div>'+
        '<div class="dnone">'+fmt(j.crops_classified)+' crops classified</div>';
    }else{
      hEl.innerHTML='';
    }
    /* errors: one muted line; details expand on click; green zero state.
       Cumulative, like the positives above, and so NOT gated on live: these
       count frames the sweep already failed on, and the moment you want them
       is the postmortem -- a run killed mid-sweep left 64 decode errors with
       no state of the page in which they could be read. */
    var errN=errSum(j),errs=j.errors||{};
    if(!j.errors){
      eEl.innerHTML='<div class="derr">'+DASH+' errors</div>';
    }else if(!errN){
      eEl.innerHTML='<div class="derr ok">0 errors</div>';
    }else{
      eEl.innerHTML='<div class="derr"><span class="dt" data-t="err">'+fmt(errN)+
        ' error'+(errN===1?'':'s')+' \\u2014 '+(errOpen?'hide':'details')+'</span>'+
        '<div class="dchips"'+(errOpen?'':' style="display:none"')+'>'+
        Object.keys(errs).filter(function(k){return errs[k]>0}).map(function(k){
          return chip(esc(k)+' <b>'+fmt(errs[k])+'</b>',true)}).join('')+
        (j.last_error?chip('last: '+esc(j.last_error),true):'')+
        (j.publish_errors?chip('publish <b>'+fmt(j.publish_errors)+'</b>',true):'')+
        '</div></div>';
    }
    /* muted run meta */
    var g=j.gpu,meta=[];
    /* a candidate detector sweeping its own store: these are not the counts
       the rest of the page shows, and the line has to say whose they are */
    if(j.side_store)meta.push('<b>separate store '+esc(j.store||'')+
      '</b> \\u2014 not the live counts');
    if(j.run_id)meta.push('run '+esc(j.run_id)+(j.gen!=null?' \\u00b7 gen '+j.gen:''));
    if(g)meta.push('GPU '+(g.util!=null?g.util+'%':'\\u2014')+(g.temp!=null?' \\u00b7 '+g.temp+'\\u00b0C':''));
    if(j.boxes_per_img!=null)meta.push(j.boxes_per_img+' boxes/img');
    if(j.started_at)meta.push('since '+esc(j.started_at));
    mEl.innerHTML=meta.join('&ensp;\\u00b7&ensp;')||DASH;
  }
  eEl.addEventListener('click',function(ev){var t=ev.target;
    if(t&&t.getAttribute&&t.getAttribute('data-t')==='err'){errOpen=!errOpen;if(lastJ)render(lastJ);}});
  function tick(){
    if(inflight)return;
    inflight=true;
    fetch('/api/detect').then(function(r){return r.json()}).then(render)
      .catch(function(){render(null)})
      .then(function(){inflight=false;schedule();});
  }
  function schedule(){
    if(timer)clearTimeout(timer);
    if(!fold.open||document.hidden)return;      /* no polling when unseen */
    timer=setTimeout(tick,POLL);
  }
  fold.addEventListener('toggle',function(){
    if(fold.open){tick();if(spark)spark.resize();}
    else if(timer)clearTimeout(timer);
  });
  document.addEventListener('visibilitychange',function(){
    if(!document.hidden&&fold.open)tick();
    else if(timer)clearTimeout(timer);
  });
  if(fold.open)tick();
})();
/* ── live detection crops (§7.4) ── a SEPARATE 60 s loop, deliberately NOT
   folded into the 5 s status poll: the writer emits ~4 crops/s and prunes at
   120 s, so re-fetching thumbnails every 5 s would be ~12x the bytes for the
   same handful of pictures. Same gating as the status poll (fold open + tab
   visible), and the grid sits inside #detOn so an idle sweep hides it with
   the rest of the panel. The sample is drawn server-side, so "↻ Shuffle" is
   just an immediate re-fetch.

   The API hands back up to CROP_CAP (24) but the grid shows only a WHOLE
   number of rows: 12 tiles in an 8-wide grid left a ragged 8+4 second row
   with dead space beside it. We measure the real column count after layout
   and slice to floor(available/cols)*cols, capped at ROWS. Re-fitted on a
   debounced resize and on every refresh/Shuffle.

   Clicking a tile whose full frame exists (has_full) opens the lightbox on
   /recent_crops/full/<name> — the SAME frame with the box already burned in by
   PreviewWriter. Nothing is drawn client-side; there is no canvas here. */
(function(){
  var fold=document.getElementById('f-detect'),
      grid=document.getElementById('dcropGrid'),
      sub=document.getElementById('dcropSub'),
      btn=document.getElementById('dcropShuffle');
  if(!fold||!grid)return;
  var POLL=60000,timer=null,inflight=false;
  var ROWS=2,MINW=110,GAP=8;   /* must match .dcrops minmax()/gap in the CSS */
  /* `shown` is what the grid currently holds; makeLightbox() takes its own
     SNAPSHOT of it when opened, so a 60 s refresh landing mid-view can neither
     close the overlay nor swap the picture out from under the arrow keys. */
  var shown=[];
  /* `pool` is everything the API returned; the grid paints a fitted slice */
  var pool=[],poolN=0,rz=null;
  /* esc() leaves quotes alone; these values land in a title="" attribute */
  function att(s){return esc(s).replace(/"/g,'&quot;')}
  function cap(c){
    return 'image_id '+c.image_id+' \\u00b7 conf '+(+c.conf||0).toFixed(2)+
      ' \\u00b7 '+Math.max(0,Math.round(+c.age_s||0))+'s ago';
  }
  /* the tracks auto-fill actually resolved to; the arithmetic is only a
     fallback for a grid that has not been laid out yet (fold still closed) */
  function cols(){
    var c=0;
    try{
      var t=typeof getComputedStyle==='function'&&getComputedStyle(grid).gridTemplateColumns;
      if(t&&t!=='none')c=t.split(/\\s+/).filter(function(s){return s}).length;
    }catch(_){}
    if(!c)c=Math.floor(((grid.clientWidth||0)+GAP)/(MINW+GAP));
    return Math.max(1,c);
  }
  /* whole rows only: floor(have/cols)*cols, at most ROWS. If we cannot even
     fill one row we show what we have — that is a single short row, never a
     ragged row trailing a full one. */
  function fit(have){
    var c=cols(),full=Math.min(Math.floor(have/c),ROWS);
    return full>0?full*c:have;
  }
  function paint(){
    var cs=pool.slice(0,fit(pool.length));
    shown=cs;
    if(sub)sub.textContent='random sample from the last minute \\u00b7 '+poolN+' found';
    if(!cs.length){
      grid.innerHTML='<div class="dnone" style="grid-column:1/-1">no detections in the last minute</div>';
      return;
    }
    grid.innerHTML=cs.map(function(c,i){
      var conf=(+c.conf||0).toFixed(2),age=Math.max(0,Math.round(+c.age_s||0)),
          hit=!!c.has_full;   /* no full frame on disk -> not clickable */
      return '<div class="dcrop'+(hit?' cx':'')+'"'+
        (hit?' data-i="'+i+'" role="button" tabindex="0"':'')+
        ' title="image_id '+att(c.image_id)+' \\u00b7 conf '+conf+' \\u00b7 '+age+
        's ago'+(hit?' \\u2014 click for the full frame':'')+'">'+
        '<img loading="lazy" alt="detection crop" src="/recent_crops/'+
        encodeURIComponent(''+c.name)+'"><span class="cf">'+conf+'</span></div>';
    }).join('');
  }
  function renderCrops(j){
    pool=(j&&j.crops)||[];poolN=(j&&j.total_last_min)||0;
    paint();
  }
  /* a resize changes the column count, so the whole-row slice changes with it */
  window.addEventListener('resize',function(){
    if(rz)clearTimeout(rz);
    rz=setTimeout(paint,150);
  });
  /* the shared component (see makeLightbox): the full frame, and nothing to
     do to it — judging is /audit/review's job */
  var LB=makeLightbox();
  function openLb(i){if(shown.length)LB.open(shown,i)}
  function closeLb(){LB.close()}
  function step(d){LB.step(d)}
  function hitOf(e){
    var t=e&&e.target;
    return t&&t.closest?t.closest('.dcrop.cx'):null;
  }
  function onGridClick(e){
    var t=hitOf(e);
    if(t)openLb(+t.getAttribute('data-i')||0);
  }
  grid.addEventListener('click',onGridClick);
  grid.addEventListener('keydown',function(e){
    if(e.key!=='Enter'&&e.key!==' ')return;
    var t=hitOf(e);
    if(t){e.preventDefault();openLb(+t.getAttribute('data-i')||0)}
  });
  /* NO lightbox listeners here: makeLightbox() binds the scrim, close, prev,
     next and the Escape/arrow keys itself. Binding them a second time
     made every ‹/› click and every arrow press fire step() twice, so the
     overlay skipped a crop each time. */
  function load(){
    if(inflight)return;
    inflight=true;
    fetch('/api/detect/crops').then(function(r){return r.json()}).then(renderCrops)
      .catch(function(){renderCrops(null)})
      .then(function(){inflight=false;schedule();});
  }
  function schedule(){
    if(timer)clearTimeout(timer);
    if(!fold.open||document.hidden)return;     /* no polling when unseen */
    timer=setTimeout(load,POLL);
  }
  if(btn)btn.addEventListener('click',function(){load()});
  fold.addEventListener('toggle',function(){
    if(fold.open)load();else if(timer)clearTimeout(timer);
  });
  document.addEventListener('visibilitychange',function(){
    if(!document.hidden&&fold.open)load();
    else if(timer)clearTimeout(timer);
  });
  if(fold.open)load();
})();
/* ── sweep stop/resume ── confirmation required; stop is graceful
   (SIGTERM -> the sweep commits its contiguous prefix), resume replays only
   uncommitted ranges, so neither loses work. ── */
(function(){
  var b=document.getElementById('sweepBtn'),pill=document.getElementById('sweepState');
  if(!b)return;
  var running=null,busy=false;
  function paint(r){
    running=r;
    if(busy)return;                 /* don't stomp "Stopping…" mid-flight */
    b.disabled=false;
    b.className='rbtn sw '+(r?'stop':'go');
    b.textContent=r?'Stop sweep':'Resume sweep';
    b.title=r?'stop the detection sweep — asks for confirmation first'
             :'resume the detection sweep from where it stopped';
    if(pill){pill.className='swpill '+(r?'on':'off');
             pill.textContent=r?'running':'stopped'}
  }
  /* Re-run with the promoted detector. Offered while the sweep is stopped
     and always clickable: what it costs -- days of GPU, and the same boxes
     again when the store is already that model's -- is said in the confirm,
     and a refusal (no engine on disk) comes back as a message. A disabled
     button here looked enabled and did nothing. */
  var rr=document.getElementById('sweepRerun'),da=document.getElementById('detArch');
  function paintRerun(j){
    if(!rr||rr.dataset.busy==='1')return;
    var best=j.best_model||'';
    /* the promoted detector already swept into its own store: the next
       step is the switch-over, not a re-sweep of the live store */
    rr.hidden=!best||!!j.running||!!j.best_side_store;
    rr.disabled=false;
    rr.textContent=j.same?'Re-run':'Re-run with '+best;
    rr.dataset.best=best;
    rr.dataset.same=j.same?'1':'';
    rr.dataset.had=j.store_model||'an unknown model';
    rr.title=j.same
      ? 'the store is already '+best+'\u2019s \u2014 a re-run sweeps every image again with it'
      : !j.best_engine_ok
        ? best+' has no TensorRT engine on disk \u2014 the sweep loads only an engine'
        : 'swept so far by '+rr.dataset.had+'; this sweeps every image again with '+
          best+' \u2014 the old boxes are moved to an archive, not deleted';
    var la=j.last_archive;
    if(da){
      da.hidden=!la;
      if(la)da.textContent='previous sweep ('+
        (Object.keys(la.models||{}).join(', ')||'unknown model')+
        ') archived '+(la.archived_at||la.name)+
        (la.restored?' \u2014 since restored'
                    :' \u2014 to put it back: '+(la.restore||''));
    }
  }
  /* painted before the controls, and whatever state they are in */
  function paintModel(j){
    var dm=document.getElementById('detModel');
    if(!dm)return;
    dm.hidden=!j.store_model&&!j.best_model&&!j.panel_store;
    /* the numbers below are a candidate's side store: say whose they are,
       and keep what wrote the live store on the same line */
    dm.innerHTML=j.panel_store
      ?modelLine('Candidate sweep',j.panel_model,
         j.panel_started?'started '+j.panel_started:'',null)+
       ' \\u00b7 live store: <b>'+String(j.store_model||'unknown')
         .replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;',
           '>':'&gt;','"':'&quot;'}[c]})+'</b>'
      :modelLine('Last sweep',j.store_model,
         j.store_started?'started '+j.store_started:'',j.best_model);
  }
  function poll(){
    fetch('/api/sweep').then(function(x){return x.json()})
      .then(function(j){paintModel(j);paint(!!j.running);paintRerun(j)})
      .catch(function(){});
  }
  if(rr)rr.addEventListener('click',function(e){
    /* inside <summary>, like the button beside it: never fold the panel */
    e.preventDefault();e.stopPropagation();
    if(rr.dataset.busy==='1'||busy)return;
    if(!window.confirm('Re-run the detection sweep with '+rr.dataset.best+
      '? Every image is swept again from the start, which takes days.'+
      (rr.dataset.same?' The store is already '+rr.dataset.best+
       '\u2019s, so expect the same boxes back.':'')+' The '+
      'boxes from '+rr.dataset.had+' are moved to an archive in the detect '+
      'store (not deleted; sweep_archive.py restore puts them back). Until '+
      'the new sweep catches up, the review page and the counts see only '+
      'what it has done, and the gate and leash stages must be re-run '+
      'after it finishes.'))return;
    rr.dataset.busy='1';rr.disabled=true;rr.textContent='Setting aside\u2026';
    fetch('/api/sweep',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action:'rerun'})})
     .then(function(x){return x.json()})
     .catch(function(){return {ok:false,msg:'the dashboard did not answer'}})
     .then(function(j){
        rr.dataset.busy='';
        if(typeof toast==='function'&&j&&j.msg)toast(j.msg);
        else if(j&&j.msg)window.alert(j.msg);
        poll();
     });
  });
  if(rr)rr.addEventListener('keydown',function(e){
    if(e.key===' '||e.key==='Enter')e.stopPropagation();
  });
  b.addEventListener('click',function(e){
    /* the button lives inside <summary>: a bare click would fold the panel */
    e.preventDefault();e.stopPropagation();
    if(running===null||busy)return;
    /* NOTE: TEMPLATE is a non-raw Python string -- a single \n here would be
       consumed by Python and emit a real newline INSIDE this JS string
       literal, which is a syntax error that kills the whole page script. */
    var msg=running
      ? 'Stop the detection sweep?\\n\\nIt finishes the images already in '
        + 'flight and commits them, so no work is lost. Resume picks up '
        + 'exactly where it left off.'
      : 'Resume the detection sweep?\\n\\nIt restarts from the last committed '
        + 'position — already-processed images are not redone.';
    if(!window.confirm(msg))return;
    var wasRunning=running;
    busy=true;b.disabled=true;
    b.textContent=wasRunning?'Stopping…':'Resuming…';
    if(pill){pill.className='swpill off';
             pill.textContent=wasRunning?'stopping':'starting'}
    fetch('/api/sweep',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action:wasRunning?'stop':'resume'})})
     .then(function(x){return x.json()})
     .then(function(j){
        if(typeof toast==='function'&&j&&j.msg)toast(j.msg);
        /* stop is asynchronous (drain + commit): hold the busy label until
           /api/sweep actually reports the new state, or ~30 s have passed */
        var n=0,iv=setInterval(function(){
          fetch('/api/sweep').then(function(x){return x.json()})
            .then(function(s){
               if(!!s.running!==wasRunning||++n>20){
                 clearInterval(iv);busy=false;paint(!!s.running);
               }
            }).catch(function(){if(++n>20){clearInterval(iv);busy=false;poll()}});
        },1500);
     }).catch(function(){busy=false;poll()});
  });
  /* keyboard activation of the button must not fold the panel either */
  b.addEventListener('keydown',function(e){
    if(e.key===' '||e.key==='Enter')e.stopPropagation();
  });
  poll();setInterval(poll,10000);
})();
/* ── foldable sections ── state survives the hourly auto-refresh ── */
(function(){
  var KEY='sdFolds',saved={};
  try{saved=JSON.parse(localStorage.getItem(KEY))||{}}catch(_){}
  Array.prototype.forEach.call(document.querySelectorAll('details.fold'),function(d){
    if(saved[d.id]===false)d.open=false;
    d.addEventListener('toggle',function(){
      saved[d.id]=d.open;
      try{localStorage.setItem(KEY,JSON.stringify(saved))}catch(_){}
      /* a chart initialised while hidden has zero size — re-measure on open */
      if(d.open)Array.prototype.forEach.call(d.querySelectorAll('#map,#bars,#detSpark'),
        function(el){var c=echarts.getInstanceByDom(el);if(c)c.resize()});
    });
  });
})();
/* Fold the header once a screenful of the page has gone by. Guarded because
   the test harness has no IntersectionObserver, and a page that threw here
   would lose every handler bound after it. */
(function(){
  var cue=document.getElementById('scrollcue');
  if(!cue||typeof IntersectionObserver!=='function')return;
  /* hold is the timestamp of the last change, and null until there has been
     one. Not 0: entry.time counts from navigation start, so 0 is not "long
     ago", it is the load — and the callback that arrives at observe() time
     only records where the page started. Arming the window there spent it on
     the load, and a scroll in the first quarter-second was refused. */
  var at=null,hold=null,pend=null,tid=0;
  function set(want,now){
    at=want;hold=now;
    document.body.classList.toggle('compact',want);
  }
  new IntersectionObserver(function(es){
    var want=!es[0].isIntersecting;
    /* back where we already are: whatever was being held is stale */
    if(want===at){pend=null;return;}
    /* the observer's own timestamp, not the wall clock: it is what the
       browser measured the crossing at, and it can be driven in a test */
    var now=(typeof es[0].time==='number')?es[0].time:Date.now();
    /* Hysteresis. Compacting removes height from a sticky header, which moves
       everything below it — and that settling can cross the sentinel again
       and ask for the opposite. Refusing a reversal for a moment turns a
       flutter into one change. */
    if(hold!==null&&now-hold<260){
      /* Held, NOT dropped. An IntersectionObserver only reports changes, so a
         reversal thrown away here is never offered again: a wheel flicked
         down and straight back up folded the header and left it folded at
         the top of the page with nothing left to unfold it. pend carries the
         observer's latest reading, and a later crossing either replaces it or
         cancels it above. */
      pend=want;
      /* hold+260 is when the window closes, on the same clock the crossings
         are stamped with. Reading a fresh Date.now() here would put an epoch
         millisecond into hold and make every later comparison nonsense. */
      if(!tid)tid=setTimeout(function(){
        tid=0;
        var w=pend;pend=null;
        if(w!==null&&w!==at)set(w,hold+260);
      },260-(now-hold));
      return;
    }
    /* at===null is the callback observe() delivers straight away: it records
       where the page started and is nobody's scroll, so it leaves hold unset
       rather than spending the window on the load. */
    set(want,at===null?null:now);
  },{threshold:0}).observe(cue);
})();
</script></body></html>"""

if __name__ == '__main__':
    main()
