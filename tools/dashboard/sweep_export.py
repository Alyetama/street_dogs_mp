#!/usr/bin/env python3
"""The model sweep's counted dogs, as one gzipped CSV for the Export page.

MODEL OUTPUT, NOT LABELS. Every row is what the detector, the gate (dog-bin)
and the leash classifier said; nothing a person judged is in it. The Export
page keeps it in its own section, under its own heading, for that reason
(the human labels are annotations_export.py).

ONE ROW PER DOG THE DASHBOARD COUNTS, by the map's own rule
(map_layers.py): a gate crop with p_dog >= map_layers.P_DOG_MIN that the
duplicate-box sidecar (box_nms.py, sup_gate -- NMS at IoU 0.7 within the
gate's call, plus the promoted detector's count-time confidence floor) does
not suppress. The leash columns are the leash classifier's call on that same
box, split at map_layers.P_LEASH_SPLIT exactly as the map splits it. The
location is the image's harvest coordinate from the ground_animals
manifests, read the way the map reads it, hidden regions left out; a dog
whose image has no coordinate is still a row, with lon/lat empty (the map
reports those as 'unlocated'). So rows with a lon equal the map's dog total.

PREBUILT, NOT PER CLICK. The join reads the whole detector store (tens of
millions of rows) and takes minutes, so it runs as its own low-priority
process, one at a time (a lock file), and writes
data/dashboard/exports/sweep_counted_dogs.csv.gz atomically (.tmp, then
rename) with a meta JSON beside it. The page serves the last good file and
starts a rebuild when the stores have moved since it was made (the same
signature map_layers.refresh keys on: gate and leash shards, the manifest
set, the duplicate sidecar). A build that cannot use the count rule (the
sidecar is not current) or would be missing manifests refuses, and the old
file stays.

    python tools/dashboard/sweep_export.py build [--force]
    python tools/dashboard/sweep_export.py status
"""

import argparse
import datetime
import fcntl
import glob
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
DETECT = os.path.join(REPO, 'tools', 'detect')
for _d in (HERE, DETECT):
    if _d not in sys.path:
        sys.path.insert(0, _d)

OUT_DIR = os.path.join(REPO, 'data', 'dashboard', 'exports')
NAME = 'sweep_counted_dogs'
CSV = NAME + '.csv.gz'
META = NAME + '.json'
LOCK = '.' + NAME + '.lock'
LOG = NAME + '.log'

COLUMNS = ('image_id', 'det_idx', 'x1', 'y1', 'x2', 'y2', 'detector_conf',
           'gate_p_dog', 'leash_call', 'p_leashed', 'lon', 'lat', 'region',
           'cell', 'detector_model', 'gate_model', 'leash_model')


def paths(out_dir=None):
    d = out_dir or OUT_DIR
    return {'dir': d, 'csv': os.path.join(d, CSV),
            'meta': os.path.join(d, META), 'lock': os.path.join(d, LOCK),
            'log': os.path.join(d, LOG)}


def _read_json(path):
    try:
        with open(path) as fh:
            v = json.load(fh)
        return v if isinstance(v, dict) else None
    except (OSError, ValueError):
        return None


def inputs():
    """What a build would read and the signature over it -- or (None, why)
    when a build must not run. Read-only and quick: no row is scanned."""
    import map_layers as ml
    gate = sorted(glob.glob(os.path.join(ml.GATE_DIR, 'gate-*.parquet')))
    leash = sorted(glob.glob(os.path.join(ml.LEASH_DIR, 'leash-*.parquet')))
    if not gate:
        return None, 'no gate results in the store yet'
    if not os.path.exists(ml.SNAPSHOT):
        return None, 'no catalog snapshot'
    named, dated = ml._manifests(ml.SNAPSHOT, ml._hide_regions())
    found = [p for p, _m, _s in named if os.path.exists(p)]
    if not found:
        return None, 'no ground_animals manifests'
    if len(found) != len(named):
        return None, ('%s of the %s manifests the catalog names are not on '
                      'disk (a drive is not mounted)'
                      % ('{:,}'.format(len(named) - len(found)),
                         '{:,}'.format(len(named))))
    nms, bn = ml._box_nms(None, None, ml.GATE_DIR)
    if not nms:
        return None, ('the duplicate-box sidecar (box_nms.py) does not match '
                      'the store, so the count rule cannot be applied')
    sig = ml._signature(gate, leash, named, None if dated else ml.SNAPSHOT,
                        dedup=nms['sig'])
    return {'gate': gate, 'leash': leash, 'manifests': found, 'nms': nms,
            'bn': bn, 'sig': sig, 'det_root': bn.det_root_default()}, None


def _building(p):
    """True when another process holds the build lock."""
    try:
        fh = open(p['lock'], 'a')
    except OSError:
        return False
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        fh.close()
    return False


def status(out_dir=None, check_inputs=True):
    """{ready, built_at, rows, located, bytes, stale, building, error,
    source} for the page."""
    p = paths(out_dir)
    meta = _read_json(p['meta'])
    ready = bool(meta) and os.path.isfile(p['csv'])
    out = {'ready': ready, 'building': _building(p), 'stale': None,
           'error': None, 'built_at': None, 'rows': None, 'located': None,
           'bytes': None, 'source': None, 'rule': None}
    if ready:
        out.update({k: meta.get(k) for k in ('built_at', 'rows', 'located',
                                             'source', 'rule')})
        out['bytes'] = os.path.getsize(p['csv'])
    if check_inputs:
        try:
            got, why = inputs()
        except Exception as e:            # noqa: BLE001 - shown, not raised
            got, why = None, type(e).__name__
        if got is None:
            out['error'] = why
        else:
            out['stale'] = not ready or meta.get('sig') != got['sig']
    last = _read_json(p['meta'] + '.failed')
    if last and (not ready or (last.get('at') or 0)
                 > (meta.get('built_ts') or 0)):
        out['last_failure'] = last.get('why')
    return out


def kick(out_dir=None, python=None):
    """Start a background build if the file is missing or stale and no build
    is running. Returns 'started', 'building', 'current' or the reason it
    cannot build. Never waits for the build."""
    st = status(out_dir)
    if st['building']:
        return 'building'
    if st['error']:
        return st['error']
    if not st['stale']:
        return 'current'
    p = paths(out_dir)
    os.makedirs(p['dir'], exist_ok=True)
    argv = [python or sys.executable, os.path.abspath(__file__), 'build']
    if out_dir:
        argv += ['--out', out_dir]
    with open(p['log'], 'a') as log:
        subprocess.Popen(['nice', '-n', '19'] + argv, stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         cwd=REPO, start_new_session=True,
                         env={k: v for k, v in os.environ.items()
                              if k != 'LD_LIBRARY_PATH'})
    return 'started'


def _sql_str(path):
    return "'" + str(path).replace("'", "''") + "'"


def build(force=False, out_dir=None, memory='8GB', threads=4):
    """Write the CSV if anything changed. Returns a report dict."""
    import duckdb
    import map_layers as ml
    p = paths(out_dir)
    os.makedirs(p['dir'], exist_ok=True)
    lockfh = open(p['lock'], 'a')
    try:
        fcntl.flock(lockfh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lockfh.close()
        return {'built': False, 'reason': 'another build is running'}
    t0 = time.time()
    try:
        got, why = inputs()
        if got is None:
            _fail(p, why)
            return {'built': False, 'reason': why}
        old = _read_json(p['meta'])
        if (not force and old and old.get('sig') == got['sig']
                and os.path.isfile(p['csv'])):
            return {'built': False, 'reason': 'current'}
        det = got['bn'].det_files(got['det_root'])
        if not det:
            _fail(p, 'no detector shards')
            return {'built': False, 'reason': 'no detector shards'}
        tmp = p['csv'] + '.tmp'
        con = duckdb.connect()
        try:
            con.execute('PRAGMA threads=%d' % threads)
            con.execute("SET memory_limit='%s'" % memory)
            con.execute("SET temp_directory=%s"
                        % _sql_str(os.path.join(p['dir'], '.duckdb_tmp')))
            con.execute('INSTALL json; LOAD json;')
            sup = got['bn'].suppressed_sql(got['nms'], 'gate')
            # the counted dogs: the map's gate_w, one row per box
            con.execute(
                f"""CREATE TEMP TABLE dogs AS
                SELECT CAST(g.image_id AS VARCHAR) image_id,
                       CAST(g.det_idx AS INTEGER) det_idx,
                       any_value(g.p_dog) p_dog, any_value(g.model) gmodel
                FROM read_parquet(?) g
                ANTI JOIN {sup} s
                  ON s.image_id = CAST(g.image_id AS VARCHAR)
                 AND s.det_idx = g.det_idx
                WHERE g.p_dog >= {ml.P_DOG_MIN}
                GROUP BY 1, 2""", [got['gate']])
            if got['leash']:
                con.execute(
                    """CREATE TEMP TABLE lsh AS
                    SELECT CAST(image_id AS VARCHAR) image_id,
                           CAST(det_idx AS INTEGER) det_idx,
                           any_value(p_leashed) p_leashed,
                           any_value(model) lmodel
                    FROM read_parquet(?) WHERE p_leashed IS NOT NULL
                    GROUP BY 1, 2""", [got['leash']])
            else:
                con.execute('CREATE TEMP TABLE lsh (image_id VARCHAR, '
                            'det_idx INTEGER, p_leashed FLOAT, '
                            'lmodel VARCHAR)')
            # the detector's box: cell twins store one box more than once
            # with identical geometry, so any copy is the box
            con.execute(
                """CREATE TEMP TABLE box AS
                SELECT CAST(d.image_id AS VARCHAR) image_id,
                       CAST(d.det_idx AS INTEGER) det_idx,
                       any_value(d.x1) x1, any_value(d.y1) y1,
                       any_value(d.x2) x2, any_value(d.y2) y2,
                       any_value(d.conf) conf, any_value(d.region) region,
                       any_value(d.cell) cell,
                       any_value(d.model_sha8) dmodel
                FROM read_parquet(?, union_by_name=true) d
                SEMI JOIN dogs k
                  ON k.image_id = CAST(d.image_id AS VARCHAR)
                 AND k.det_idx = d.det_idx
                WHERE d.det_idx IS NOT NULL
                GROUP BY 1, 2""", [det])
            # one location per image, read as the map reads it
            con.execute(
                """CREATE TEMP TABLE loc AS
                SELECT image_id, any_value(lon) lon, any_value(lat) lat FROM (
                  SELECT CAST(g.image_id AS VARCHAR) image_id,
                    TRY_CAST(json_extract(g.computed_geometry,
                                          '$.coordinates[0]') AS DOUBLE) lon,
                    TRY_CAST(json_extract(g.computed_geometry,
                                          '$.coordinates[1]') AS DOUBLE) lat
                  FROM read_parquet(?, union_by_name=true) g
                  SEMI JOIN (SELECT DISTINCT image_id FROM dogs) w
                    ON CAST(g.image_id AS VARCHAR) = w.image_id
                  WHERE g.computed_geometry IS NOT NULL)
                WHERE lon BETWEEN -180 AND 180 AND lat BETWEEN -90 AND 90
                GROUP BY image_id""", [got['manifests']])
            split = ml.P_LEASH_SPLIT
            con.execute(
                f"""COPY (
                SELECT k.image_id, k.det_idx,
                       round(b.x1, 1) x1, round(b.y1, 1) y1,
                       round(b.x2, 1) x2, round(b.y2, 1) y2,
                       round(b.conf, 4) detector_conf,
                       round(k.p_dog, 4) gate_p_dog,
                       CASE WHEN l.p_leashed IS NULL THEN NULL
                            WHEN l.p_leashed >= {split} THEN 'leashed'
                            ELSE 'unleashed' END leash_call,
                       round(l.p_leashed, 4) p_leashed,
                       round(o.lon, 6) lon, round(o.lat, 6) lat,
                       b.region, b.cell,
                       b.dmodel detector_model, k.gmodel gate_model,
                       l.lmodel leash_model
                FROM dogs k
                LEFT JOIN box b USING (image_id, det_idx)
                LEFT JOIN lsh l USING (image_id, det_idx)
                LEFT JOIN loc o USING (image_id)
                ORDER BY b.region NULLS LAST, k.image_id, k.det_idx
                ) TO {_sql_str(tmp)} (FORMAT csv, HEADER, COMPRESSION gzip)
                """)
            rows, located, leashed, unleashed, no_box = con.execute(
                """SELECT count(*),
                          count(*) FILTER (WHERE o.lon IS NOT NULL),
                          count(*) FILTER (WHERE l.p_leashed >= ?),
                          count(*) FILTER (WHERE l.p_leashed < ?),
                          count(*) FILTER (WHERE b.image_id IS NULL)
                   FROM dogs k
                   LEFT JOIN box b USING (image_id, det_idx)
                   LEFT JOIN lsh l USING (image_id, det_idx)
                   LEFT JOIN loc o USING (image_id)""",
                [split, split]).fetchone()
            models = {
                'detector': sorted(r[0] for r in con.execute(
                    'SELECT DISTINCT dmodel FROM box WHERE dmodel IS NOT '
                    'NULL').fetchall()),
                'gate': sorted(r[0] for r in con.execute(
                    'SELECT DISTINCT gmodel FROM dogs WHERE gmodel IS NOT '
                    'NULL').fetchall()),
                'leash': sorted(r[0] for r in con.execute(
                    'SELECT DISTINCT lmodel FROM lsh WHERE lmodel IS NOT '
                    'NULL').fetchall())}
        finally:
            con.close()
        os.replace(tmp, p['csv'])
        now = time.time()
        meta = {
            'schema': 1, 'sig': got['sig'], 'built_ts': now,
            'built_at': datetime.datetime.fromtimestamp(now)
            .strftime('%Y-%m-%d %H:%M'),
            'secs': round(now - t0, 1), 'rows': int(rows),
            'located': int(located), 'leashed': int(leashed),
            'unleashed': int(unleashed), 'no_detector_box': int(no_box),
            'columns': list(COLUMNS), 'source': models,
            'rule': {'p_dog_min': ml.P_DOG_MIN,
                     'p_leash_split': ml.P_LEASH_SPLIT,
                     'dedup': got['bn'].dedup_note(got['nms'])
                     if hasattr(got['bn'], 'dedup_note') else None}}
        tmpm = p['meta'] + '.tmp'
        with open(tmpm, 'w') as fh:
            json.dump(meta, fh, indent=1)
        os.replace(tmpm, p['meta'])
        return {'built': True, 'rows': int(rows), 'secs': meta['secs']}
    except Exception as e:                # noqa: BLE001 - recorded, re-raised
        _fail(p, '%s: %s' % (type(e).__name__, e))
        try:
            os.remove(p['csv'] + '.tmp')
        except OSError:
            pass
        raise
    finally:
        fcntl.flock(lockfh, fcntl.LOCK_UN)
        lockfh.close()


def _fail(p, why):
    try:
        with open(p['meta'] + '.failed', 'w') as fh:
            json.dump({'at': time.time(), 'why': str(why)[:500]}, fh)
    except OSError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('build', 'status'))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd == 'status':
        print(json.dumps(status(a.out), indent=1, default=str))
        return 0
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'build start', flush=True)
    r = build(force=a.force, out_dir=a.out)
    print(time.strftime('%Y-%m-%d %H:%M:%S'), json.dumps(r), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
