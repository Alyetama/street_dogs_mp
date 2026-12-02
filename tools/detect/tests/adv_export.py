#!/usr/bin/env python3
"""The Export page gives every human label as CSV, current labels only,
safe to open in a spreadsheet, to anyone signed in and nobody else.

    python tools/detect/tests/adv_export.py

The page (tools/dashboard/annotations_export.py, /export) offers one CSV per
label store and a zip of all of them.

  e1  LATEST ONLY. On temp ledgers: a review flag saved twice for one image
      exports once, as its second save, and the same image on another
      detector generation is its own row; an Annotate frame saved again
      without one of its boxes exports only the later boxes; a frame marked
      empty is one row with no box; a box redrawn twice exports the second
      box, and the same det_idx on the review page and an audit are two rows
  e2  SPREADSHEET SAFETY. A typed cell starting = + - @ is prefixed with an
      apostrophe; a negative number is not
  e3  LIVE STORES (read-only). Every store's CSV parses, its header is its
      own, its row count is the page's, the zip holds one CSV per store, and
      no file names a path on this machine
  e4  ROUTES. A member gets the page, each CSV and the zip with a
      Content-Disposition attachment name; an unknown store is a 404; no
      export route is admin-only; the nav is drawn for a member and nobody
      signed out; the source watcher restarts on annotations_export.py
  e5  AUTH. Over real HTTP through the real gate, signed out, the page is a
      302 to /login and the CSV, zip and sweep-file routes give no data
  e6  MODEL RESULTS APART. The page has a "Human annotations" section and a
      "Model sweep results" section, in that order, each tagged (people /
      models), with a divider between them; the sweep file is offered only
      when it is built, is streamed with an attachment name, and is a 404
      when it is not there; opening the page never builds it in-request
  e7  SAME COUNT AS THE MAP. When the built sweep file and the map's dog
      layer were made from the same stores (same signature), the file's
      located rows are the map's dog total

Every live ledger is fingerprinted before and compared after: the export
only reads.
"""
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DASH = os.path.join(REPO, 'tools', 'dashboard')
sys.path.insert(0, DASH)
sys.path.insert(0, os.path.join(REPO, 'tools', 'detect'))

import annotations_export as ae  # noqa: E402

FAILS = []


def check(label, ok, detail=''):
    print('%s %s%s' % ('ok  ' if ok else 'FAIL', label,
                       '' if ok else '  -- %r' % (detail, )))
    if not ok:
        FAILS.append(label)


def fingerprint():
    out = {}
    for rel in ('hard_positives/labels.jsonl', 'hard_negatives/labels.jsonl',
                'box_corrections/boxes.jsonl', 'frame_labels/labels.jsonl',
                'fn_audit/verdicts.jsonl', 'fn_audit_gen2/verdicts.jsonl',
                'leash_audit/verdicts.jsonl',
                'leash_audit_gen2/verdicts.jsonl', 'leash_labels/leash.db',
                'label_flags/label_flags.db'):
        p = os.path.join(REPO, 'data', rel)
        try:
            with open(p, 'rb') as fh:
                out[rel] = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            out[rel] = None
    return out


def parse(body):
    text = body.decode('utf-8')
    return list(csv.reader(io.StringIO(text.lstrip('﻿'))))


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


before = fingerprint()
tmp = tempfile.mkdtemp(prefix='adv_export_')
srv = None
try:
    # ── e1: latest only, on temp ledgers ─────────────────────────────────
    import crop_sources
    import harvest_flagged as hf
    saved = (dict(hf.LEDGERS), crop_sources.FRAME_LABELS, ae.D)
    try:
        pos = os.path.join(tmp, 'hard_positives', 'labels.jsonl')
        neg = os.path.join(tmp, 'hard_negatives', 'labels.jsonl')
        write_jsonl(pos, [
            {'image_id': '111', 'conf': 0.5, 'label': 'true_positive',
             'flagged_at': 1000, 'by': 'first'},
            {'image_id': '111', 'conf': 0.6, 'label': 'true_positive',
             'flagged_at': 2000, 'by': 'second'},
            {'image_id': '111', 'conf': 0.7, 'label': 'true_positive',
             'flagged_at': 3000, 'by': 'gen2', 'gen': 2},
        ])
        write_jsonl(neg, [
            {'image_id': '222', 'conf': 0.4, 'label': 'false_positive',
             'flagged_at': 1500},
        ])
        hf.LEDGERS['true_positive'] = pos
        hf.LEDGERS['false_positive'] = neg
        cols, rows = ae.review_verdicts()
        got = sorted((r[0], r[1], r[4], r[5]) for r in rows)
        check('e1a a review flag saved twice exports its latest save, once '
              'per detector generation; no author reads as the legacy one',
              got == sorted([('dog', '111', 1, 'second'),
                             ('dog', '111', 2, 'gen2'),
                             ('not_dog', '222', 1,
                              ae._author(None))]), got)

        fl = os.path.join(tmp, 'frame_labels', 'labels.jsonl')
        write_jsonl(fl, [
            {'image_id': '333', 'batch': 'b1', 'w': 100, 'h': 50,
             'boxes': [[1, 2, 3, 4], [5, 6, 7, 8]], 'empty': False,
             'by': 'a', 'at': 10},
            {'image_id': '333', 'batch': 'b1', 'w': 100, 'h': 50,
             'boxes': [[9, 9, 19, 19]], 'empty': False, 'by': 'b', 'at': 20},
            {'image_id': '444', 'batch': 'b1', 'w': 100, 'h': 50,
             'boxes': [], 'empty': True, 'by': 'c', 'at': 30},
        ])
        crop_sources.FRAME_LABELS = fl
        cols, rows = ae.frame_boxes()
        r333 = [r for r in rows if r[0] == '333']
        r444 = [r for r in rows if r[0] == '444']
        check('e1b an Annotate frame saved again exports only its later '
              'boxes', len(r333) == 1 and r333[0][3:7] == [9, 9, 19, 19]
              and r333[0][10] == 'b', r333)
        check('e1c a frame marked empty is one row with no box',
              len(r444) == 1 and r444[0][7] == 'true'
              and r444[0][2:7] == [''] * 5, r444)

        bx = os.path.join(tmp, 'box_corrections', 'boxes.jsonl')
        write_jsonl(bx, [
            {'crop': 'c.jpg', 'image_id': '555', 'det_idx': 0, 'x1': 1,
             'y1': 1, 'x2': 2, 'y2': 2, 'saved_at': 1, 'by': 'a'},
            {'crop': 'c.jpg', 'image_id': '555', 'det_idx': 0, 'x1': 3,
             'y1': 3, 'x2': 4, 'y2': 4, 'saved_at': 2, 'by': 'b'},
            {'crop': 'audit:gate', 'image_id': '555', 'det_idx': 0, 'x1': 7,
             'y1': 7, 'x2': 8, 'y2': 8, 'saved_at': 3, 'by': 'c', 'gen': 2,
             'pool': 'p'},
        ])
        ae.D = lambda *p: os.path.join(tmp, *p)
        cols, rows = ae.box_redraws()
        got = sorted((r[0], r[3], r[10]) for r in rows)
        check('e1d a box redrawn twice exports the later box, and the review '
              'page and an audit are separate rows',
              got == [('audit:gate', 7, 'c'), ('review', 3, 'b')], got)
    finally:
        hf.LEDGERS.clear()
        hf.LEDGERS.update(saved[0])
        crop_sources.FRAME_LABELS, ae.D = saved[1], saved[2]

    # ── e2: spreadsheet safety ───────────────────────────────────────────
    check('e2a a typed cell starting = + - @ is prefixed',
          [ae._text(v) for v in ('=1+1', '+x', '-x', '@x', 'ok')]
          == ["'=1+1", "'+x", "'-x", "'@x", 'ok'])
    check('e2b a negative number stays a number', ae._num('-1.5') == -1.5
          and ae._num(-3) == -3, (ae._num('-1.5'), ae._num(-3)))

    # ── e3: the live stores, read-only ───────────────────────────────────
    summ = {s['id']: s for s in ae.summary()}
    machine = [REPO, '/media/', '/home/', '/mnt/', '/tmp/']
    for sid, _t, _w, reader in ae.STORES:
        cols, _rows = reader()
        name, body = ae.export(sid)
        table = parse(body)
        text = body.decode('utf-8')
        check('e3 %s parses, has its own header and the page\'s count' % sid,
              table and table[0] == cols
              and len(table) - 1 == summ[sid]['rows']
              and name.startswith('street_dogs_%s_' % sid)
              and name.endswith('.csv'),
              (table[:1], len(table) - 1, summ[sid]))
        check('e3 %s names no path on this machine' % sid,
              not any(m in text for m in machine),
              [m for m in machine if m in text])
    zname, zbody = ae.export_all()
    names = zipfile.ZipFile(io.BytesIO(zbody)).namelist()
    check('e3z the zip holds one CSV per store',
          zname.endswith('.zip') and len(names) == len(ae.STORES)
          and all(n.endswith('.csv') for n in names), names)

    # ── e4: routes, in process ───────────────────────────────────────────
    import accounts as A  # noqa: E402,F401
    import auth  # noqa: E402
    got = auth.bootstrap(db_path=os.path.join(tmp, 'a.db'),
                         key_path=os.path.join(tmp, 'k'),
                         env={'DASHBOARD_USER': 'zzexport_boss',
                              'DASHBOARD_PASSWORD': 'a-password-long-enough'})
    if not got.get('ok'):
        print('FAIL the gate would not start on a temp store: %r' % (got, ))
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(
        'dashboard', os.path.join(DASH, 'dashboard.py'))
    dash = importlib.util.module_from_spec(spec)
    sys.modules['dashboard'] = dash
    spec.loader.exec_module(dash)
    check('e4a the dashboard loads this export module',
          dash._export_page() is ae, dash._export_page())
    MEMBER = {'id': 2, 'username': 'zzexport_member', 'role': 'member',
              'csrf': 'x'}

    def get(path, session=MEMBER):
        h = dash.BoardHandler.__new__(dash.BoardHandler)
        h.path = path
        h.command = 'GET'
        h.headers = {}
        h.rfile = io.BytesIO(b'')
        h.wfile = io.BytesIO()
        h.session = session
        h.client_address = ('127.0.0.1', 0)
        h.request_version = 'HTTP/1.1'
        out = {'status': [], 'errors': [], 'headers': {}}
        h._json = lambda o, c=200: out['status'].append(c)
        h._gate = lambda: False
        h.send_response = lambda c, m=None: out['status'].append(c)
        h.send_header = lambda k, v: out['headers'].__setitem__(k, v)
        h.end_headers = lambda: None
        h.send_error = lambda c, m=None, e=None: out['errors'].append(c)
        h.do_GET()
        out['body'] = h.wfile.getvalue()
        return out

    import sweep_export as se
    kicked = []
    se_saved = (se.OUT_DIR, se.kick)
    se.OUT_DIR = os.path.join(tmp, 'exports')
    se.kick = lambda *a, **k: kicked.append(1) or 'current'
    page = get('/export')
    check('e4b a member gets the page, with a download for every store',
          page['status'] == [200] and b'Human annotations' in page['body']
          and all(('/export/csv?store=%s' % s[0]).encode() in page['body']
                  for s in ae.STORES), (page['status'], page['errors']))
    for sid in ('review_verdicts', 'frame_boxes'):
        r = get('/export/csv?store=%s' % sid)
        cd = r['headers'].get('Content-Disposition', '')
        check('e4c a member gets the %s CSV as an attachment' % sid,
              r['status'] == [200] and 'attachment' in cd
              and '.csv' in cd and r['headers'].get('Content-Type', '')
              .startswith('text/csv') and parse(r['body'])[0]
              == ae._BY_ID[sid][3]()[0], (r['status'], cd))
    r = get('/export/all.zip')
    check('e4d a member gets the zip as an attachment', r['status'] == [200]
          and r['headers'].get('Content-Type') == 'application/zip'
          and '.zip' in r['headers'].get('Content-Disposition', ''),
          r['status'])
    for bad in ('/export/csv?store=nope', '/export/csv',
                '/export/csv?store=../../etc/passwd'):
        r = get(bad)
        check('e4e %s is a 404' % bad, r['errors'] == [404]
              and not r['status'], (r['status'], r['errors']))
    # ── e6: the model section, on a temp exports dir ───────────────────
    body = page['body']
    hi = body.find(b'Human annotations')
    sp = body.find(b'<hr class="split">')
    mo = body.find(b'Model sweep results')
    check('e6a human section, divider, model section, in that order, each '
          'tagged', 0 <= hi < sp < mo and b'tag human">people' in body
          and b'tag model">models' in body, (hi, sp, mo))
    check('e6b with no sweep file built, the page offers no sweep download '
          'and opening it asked for a background build, never built inline',
          b'/export/sweep/counted_dogs.csv.gz' not in body and kicked
          and not os.path.exists(se.paths()['csv']), kicked)
    r = get('/export/sweep/counted_dogs.csv.gz')
    check('e6c the sweep file is a 404 when it is not built',
          r['errors'] == [404] and not r['status'], r)
    sp_ = se.paths()
    os.makedirs(sp_['dir'], exist_ok=True)
    import gzip
    payload = gzip.compress(b'image_id,det_idx\n1,0\n')
    with open(sp_['csv'], 'wb') as fh:
        fh.write(payload)
    with open(sp_['meta'], 'w') as fh:
        json.dump({'sig': 'x', 'built_at': '2026-01-01 00:00', 'rows': 1,
                   'built_ts': 1}, fh)
    page2 = get('/export')['body']
    check('e6d once built, the page offers the sweep download',
          b'href="/export/sweep/counted_dogs.csv.gz"' in page2
          and b'1 rows' in page2, page2[page2.find(b'Counted dogs'):][:400])
    r = get('/export/sweep/counted_dogs.csv.gz')
    cd = r['headers'].get('Content-Disposition', '')
    check('e6e the sweep file streams whole, as a gzip attachment',
          r['status'] == [200] and r['body'] == payload
          and r['headers'].get('Content-Type') == 'application/gzip'
          and 'attachment' in cd and cd.endswith('.csv.gz"'), (r['status'], cd))

    BH = dash.BoardHandler
    check('e4f no export route is admin-only', not any(
        p.startswith('/export') for p in BH.ADMIN_GET | BH.ADMIN_POST))
    nav = dash.render_export_nav({'username': 'm', 'role': 'member'})
    check('e4g the nav link is drawn for a member and nobody signed out',
          'href="/export"' in nav and '>Export</a>' in nav
          and dash.render_export_nav(None) == '', nav)
    src = open(os.path.join(DASH, 'dashboard.py')).read()
    at = src.find("for _m in ('audit.py'")
    check('e4h the source watcher restarts on annotations_export.py and '
          'sweep_export.py', at >= 0
          and 'annotations_export.py' in src[at:at + 320]
          and 'sweep_export.py' in src[at:at + 320], src[at:at + 320])
    lp = src.find('def loop():')
    check('e6f the hourly loop asks for a sweep-file rebuild',
          lp >= 0 and 'sw.kick()' in src[lp:lp + 700], src[lp:lp + 700])

    # ── e5: the real gate, over HTTP ─────────────────────────────────────
    class Quiet(dash.BoardHandler):
        def log_message(self, *a):
            pass

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    srv = ThreadingHTTPServer(('127.0.0.1', 0), Quiet)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:%d' % srv.server_port

    def http(path):
        try:
            r = opener.open(base + path, timeout=60)
            return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    st, hd, body = http('/export')
    check('e5a signed out, /export is a redirect to the login page',
          st == 302 and hd.get('Location', '').startswith('/login'),
          (st, hd.get('Location')))
    for path in ('/export/csv?store=review_verdicts', '/export/all.zip',
                 '/export/sweep/counted_dogs.csv.gz'):
        st, hd, body = http(path)
        check('e5b signed out, %s gives no data' % path,
              st in (302, 401, 404) and b'image_id' not in body
              and not body.startswith(b'PK')
              and not body.startswith(b'\x1f\x8b'), (st, body[:80]))
    se.OUT_DIR, se.kick = se_saved

    # ── e7: the live sweep file, against the map ────────────────────────
    meta = se._read_json(se.paths()['meta'])
    try:
        with open(os.path.join(REPO, 'data', 'dashboard',
                               'map_layer_dogs.json')) as fh:
            mapd = json.load(fh)
    except (OSError, ValueError):
        mapd = None
    if meta and mapd and meta.get('sig') == mapd.get('sig'):
        check('e7 the sweep file\'s located dogs are the map\'s dog total',
              meta.get('located') == mapd.get('total')
              and meta.get('rows') - meta.get('located')
              == mapd.get('unlocated'),
              (meta.get('located'), meta.get('rows'), mapd.get('total'),
               mapd.get('unlocated')))
    else:
        print('SKIP e7: no live sweep file built from the map\'s stores')
finally:
    if srv is not None:
        srv.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)

after = fingerprint()
check('e9 no live ledger changed', before == after,
      [k for k in before if before[k] != after.get(k)])

if FAILS:
    print('%d FAILED' % len(FAILS))
    sys.exit(1)
print('every label exports once, as its current answer, spreadsheet-safe, '
      'to anyone signed in and nobody else')
