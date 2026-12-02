"""Every human label on the dashboard, as CSV -- one file per store.

The labels live in separate stores, written by separate pages, each with its
own idea of which record is the label: an append-only ledger where the latest
line wins, a database keyed on the crop, an audit ledger where a null verdict
withdraws the answer. This module reads each store THE WAY THE DATASET BUILDS
DO -- through the store's own reader where one exists, with the same key and
the same last-write-wins rule where it does not -- so a row in the export is
the label a build would read today, and an answer somebody later changed or
withdrew is not in it.

WHAT IS EXPORTED. Only what a person said. A model's score is a column where
the page showed it to the annotator (the audit's p_dog, the review page's
detector confidence), never a label; the LLM and triage ledgers are not here
at all.

WHO SEES IT. Every signed-in account (user decision, 2026-12-02), so nothing
that names this machine goes out: a label flag's dataset is its directory
NAME, never the absolute path the run panel stored.

SPREADSHEET SAFETY. A cell a person typed (an annotator name, a note) that
starts with = + - @ or a tab/CR is prefixed with an apostrophe, so a
spreadsheet opening the file shows the text instead of running it as a
formula. Numbers are written as numbers and are never prefixed.
"""

import csv
import datetime
import io
import json
import os
import sys
import zipfile

REPO = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DETECT = os.path.join(REPO, 'tools', 'detect')
if DETECT not in sys.path:
    sys.path.insert(0, DETECT)


def D(*parts):
    return os.path.join(REPO, 'data', *parts)


# ── cells ──────────────────────────────────────────────────────────────────

_FORMULA_START = ('=', '+', '-', '@', '\t', '\r')


def _text(v):
    """A typed string, made safe to open in a spreadsheet."""
    if v is None:
        return ''
    s = str(v)
    return "'" + s if s.startswith(_FORMULA_START) else s


def _num(v):
    if v is None or v == '':
        return ''
    try:
        f = float(v)
    except (TypeError, ValueError):
        return _text(v)
    if f != f or f in (float('inf'), float('-inf')):
        return ''
    return int(f) if f.is_integer() and abs(f) < 2 ** 53 else round(f, 6)


def _when(v):
    """Unix seconds (or milliseconds) as ISO 8601 UTC; '' if absent."""
    if v is None or v == '':
        return ''
    try:
        t = float(v)
    except (TypeError, ValueError):
        return ''
    if t > 1e11:                       # milliseconds
        t /= 1000.0
    try:
        return datetime.datetime.fromtimestamp(
            t, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except (OverflowError, OSError, ValueError):
        return ''


def _author(v):
    import fn_audit
    return _text(fn_audit.author_of(v))


def _gen(v):
    import fn_audit
    return fn_audit.gen_of(v)


def _jsonl(path):
    """Dict rows of an append-only ledger, in file order. A torn or foreign
    line is skipped, as every reader of these ledgers does."""
    try:
        fh = open(path)
    except OSError:
        return
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                yield r


def _split_key(key):
    """'<image_id>#<det_idx>' -> (image_id, det_idx)."""
    iid, _, di = str(key).partition('#')
    return iid, (_num(di) if di else '')


# ── the stores ─────────────────────────────────────────────────────────────

def review_verdicts():
    """The review page's dog / not-dog calls (hard positives and negatives).

    harvest_flagged.read_flags' rule: per ledger, one label per image_id per
    detector generation, last write wins.
    """
    import harvest_flagged as hf
    cols = ['verdict', 'image_id', 'detector_conf', 'crop', 'detector_gen',
            'annotator', 'labelled_at']
    rows = []
    for want, verdict in (('true_positive', 'dog'),
                          ('false_positive', 'not_dog')):
        latest = {}
        for r in _jsonl(hf.LEDGERS[want]):
            if r.get('label') != want or not r.get('image_id'):
                continue
            latest[(str(r['image_id']), _gen(r.get('gen')))] = r
        for (iid, g), r in latest.items():
            rows.append([verdict, iid, _num(r.get('conf')),
                         _text(r.get('crop')), g, _author(r.get('by')),
                         _when(r.get('flagged_at') or r.get('ts'))])
    rows.sort(key=lambda x: (x[6], x[1]))
    return cols, rows


def box_redraws():
    """Boxes a person redrew, on the review page and on both audits.

    Last write wins per (page, image_id, det_idx, generation, audit pool) --
    the key read_corrections and read_audit_corrections each keep within
    their own page.
    """
    cols = ['page', 'image_id', 'det_idx', 'x1', 'y1', 'x2', 'y2',
            'detector_gen', 'audit_pool', 'crop', 'annotator', 'saved_at']
    latest = {}
    for r in _jsonl(D('box_corrections', 'boxes.jsonl')):
        if not r.get('image_id'):
            continue
        crop = str(r.get('crop') or '')
        page = crop if crop.startswith('audit:') else 'review'
        g = _gen(r.get('gen'))
        try:
            di = int(r.get('det_idx') or 0)
        except (TypeError, ValueError):
            continue
        latest[(page, str(r['image_id']), di, g, r.get('pool'))] = r
    rows = []
    for (page, iid, di, g, pool), r in latest.items():
        rows.append([page, iid, di, _num(r.get('x1')), _num(r.get('y1')),
                     _num(r.get('x2')), _num(r.get('y2')), g,
                     _text(pool), '' if page != 'review'
                     else _text(r.get('crop')),
                     _author(r.get('by')), _when(r.get('saved_at'))])
    rows.sort(key=lambda x: (x[11], x[1], x[2]))
    return cols, rows


def frame_boxes():
    """The Annotate page: every dog box in a whole frame, or the frame
    declared empty. The latest save for an image is its label
    (crop_sources.read_frame_labels), so a box a later save left out is not
    exported. One row per box; an empty frame is one row with no box."""
    import crop_sources
    cols = ['image_id', 'batch', 'box_index', 'x1', 'y1', 'x2', 'y2',
            'frame_empty', 'frame_w', 'frame_h', 'annotator', 'saved_at']
    rows = []
    for iid, r in crop_sources.read_frame_labels().items():
        base = [_text(r.get('batch'))]
        tail = [_num(r.get('w')), _num(r.get('h')), _author(r.get('by')),
                _when(r.get('at'))]
        boxes = r.get('boxes') or []
        if r.get('empty') or not boxes:
            rows.append([iid] + base + ['', '', '', '', '', 'true'] + tail)
            continue
        for k, b in enumerate(boxes):
            try:
                x1, y1, x2, y2 = (_num(v) for v in b[:4])
            except (TypeError, ValueError):
                continue
            rows.append([iid] + base + [k, x1, y1, x2, y2, 'false'] + tail)
    rows.sort(key=lambda x: (x[11], x[0], str(x[2])))
    return cols, rows


def _audit_gens(stage):
    """The generations of this stage's audit that have a ledger on disk."""
    import fn_audit
    out, g = [], 1
    while g < 100:
        p = fn_audit.paths(stage, gen=g)['verdicts']
        if not os.path.exists(os.path.dirname(p)):
            if g > 1:
                break
        elif os.path.isfile(p):
            out.append(g)
        g += 1
    return out


def _audit(stage):
    """One audit's verdicts, every generation, through fn_audit.read_verdicts
    -- THE reader of these ledgers: latest answer per box, a null verdict
    withdraws it, the legacy author applied."""
    import fn_audit
    cols = ['detector_gen', 'image_id', 'det_idx', 'verdict', 'model_score',
            'score_band', 'x1', 'y1', 'x2', 'y2', 'sequence', 'annotator',
            'judged_at']
    rows = []
    for g in _audit_gens(stage):
        for r in fn_audit.read_verdicts(stage=stage, gen=g):
            v = fn_audit.verdict_of(r.get('verdict'), stage)
            if v is None:
                continue
            iid, di = _split_key(r['key'])
            box = r.get('box') if isinstance(r.get('box'), list) else []
            box = [_num(b) for b in box[:4]] if len(box) >= 4 else [''] * 4
            rows.append([g, _text(iid), di, v, _num(r.get('p_dog')),
                         _num(r.get('band'))] + box +
                        [_text(r.get('seq')), _text(r.get('by')),
                         _when(r.get('ts'))])
    rows.sort(key=lambda x: (x[0], x[12], x[1], str(x[2])))
    return cols, rows


def gate_audit():
    return _audit('gate')


def leash_audit():
    return _audit('leash')


def leash_calls():
    """The review page's leashed / unleashed calls (leash.db). Keyed on the
    crop file, so the table already holds one call per crop."""
    import leash_store
    cols = ['label', 'image_id', 'detector_conf', 'crop', 'detector_gen',
            'annotator', 'labelled_at']
    if not os.path.isfile(leash_store.DB_PATH):
        return cols, []
    rows = [[_text(r.get('label')), _text(r.get('image_id')),
             _num(r.get('conf')), _text(r.get('crop')), _gen(r.get('gen')),
             _author(r.get('by')), _when(r.get('labelled_at'))]
            for r in leash_store.read_calls()]
    rows.sort(key=lambda x: (x[6], x[1]))
    return cols, rows


def label_flags():
    """Training-set crops a person flagged as carrying the wrong class, from
    the run panel. One row per flagged file (the table's key)."""
    import label_flags as lf
    cols = ['file', 'image_id', 'dataset', 'class_was', 'should_be', 'run',
            'note', 'annotator', 'flagged_at']
    rows = []
    for f, r in lf.flagged_files().items():
        ds = str(r.get('dataset') or '').rstrip('/\\')
        rows.append([_text(f), _text(r.get('image_id')),
                     _text(os.path.basename(ds)), _text(r.get('class_was')),
                     _text(r.get('should_be')), _text(r.get('run')),
                     _text(r.get('note')), _text(r.get('by')),
                     _when(r.get('flagged_at'))])
    rows.sort(key=lambda x: (x[8], x[0]))
    return cols, rows


# id, title, what one row is, reader. The order is the page's.
STORES = (
    ('review_verdicts', 'Review verdicts',
     'Dog / not-dog calls on the review page. One row per crop.',
     review_verdicts),
    ('leash_calls', 'Leash calls',
     'Leashed / unleashed calls on the review page. One row per crop.',
     leash_calls),
    ('gate_audit', 'Gate audit',
     'Dog / not-dog verdicts on the gate audit, every detector generation. '
     'One row per box.', gate_audit),
    ('leash_audit', 'Leash audit',
     'Leashed / unleashed / not-a-dog verdicts on the leash audit, every '
     'detector generation. One row per box.', leash_audit),
    ('frame_boxes', 'Annotate boxes',
     'Dogs boxed on the Annotate page. One row per box; a frame marked '
     'empty is one row with no box.', frame_boxes),
    ('box_redraws', 'Box redraws',
     'Boxes redrawn on the review page and the audits. One row per box.',
     box_redraws),
    ('label_flags', 'Label flags',
     'Training crops flagged as having the wrong class. One row per crop.',
     label_flags),
)
_BY_ID = {s[0]: s for s in STORES}


def _csv_bytes(cols, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\r\n')
    w.writerow(cols)
    w.writerows(rows)
    # a BOM, so Excel reads the file as UTF-8 (annotator names are not ASCII)
    return ('﻿' + buf.getvalue()).encode('utf-8')


def _stamp(now=None):
    return datetime.datetime.fromtimestamp(
        now if now is not None else datetime.datetime.now().timestamp()
    ).strftime('%Y%m%d')


def export(store, now=None):
    """(file name, CSV bytes) for one store id. KeyError for an unknown id."""
    sid, _title, _what, reader = _BY_ID[store]
    cols, rows = reader()
    return 'street_dogs_%s_%s.csv' % (sid, _stamp(now)), \
        _csv_bytes(cols, rows)


def export_all(now=None):
    """(file name, zip bytes): every store's CSV in one archive. A store that
    will not read is a short text file in the archive saying so, rather than
    the whole download failing."""
    day = _stamp(now)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for sid, _title, _what, reader in STORES:
            try:
                cols, rows = reader()
            except Exception as e:        # noqa: BLE001 - one store, not all
                z.writestr('street_dogs_%s_%s.ERROR.txt' % (sid, day),
                           'this store could not be read: %s\n'
                           % type(e).__name__)
                continue
            z.writestr('street_dogs_%s_%s.csv' % (sid, day),
                       _csv_bytes(cols, rows))
    return 'street_dogs_annotations_%s.zip' % day, buf.getvalue()


def summary():
    """[{id, title, what, rows, error}] for the page."""
    out = []
    for sid, title, what, reader in STORES:
        item = {'id': sid, 'title': title, 'what': what, 'rows': None,
                'error': None}
        try:
            item['rows'] = len(reader()[1])
        except Exception as e:            # noqa: BLE001 - shown, not raised
            item['error'] = type(e).__name__
        out.append(item)
    return out


# ── the page ───────────────────────────────────────────────────────────────

def _bytes(n):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return ('%d %s' % (n, unit)) if unit == 'B' \
                else ('%.1f %s' % (n, unit))
        n /= 1024.0


def sweep_items(st):
    """The model-results section's rows, from sweep_export.status()."""
    import html
    st = st or {}
    what = ('One row per dog the dashboard counts &mdash; the map&rsquo;s '
            'rule: gate p_dog &ge; 0.5, duplicate boxes and boxes under the '
            'detector&rsquo;s count floor removed. Detector box and '
            'confidence, gate score, leash call and score, location.')
    if st.get('ready'):
        n = st.get('rows') or 0
        count = '%s rows &middot; %s<br><span class="when">built %s</span>' % (
            '{:,}'.format(n), _bytes(st.get('bytes') or 0),
            html.escape(str(st.get('built_at') or '')))
        btn = ('<a class="btn" href="/export/sweep/counted_dogs.csv.gz" '
               'download>Download CSV.gz</a>')
    else:
        count = '<span class="when">not built yet</span>'
        btn = '<span class="btn off">Download CSV.gz</span>'
    notes = []
    if st.get('building'):
        notes.append('Rebuilding now with the latest sweep results &mdash; '
                     'this takes a few minutes. Reload the page to see it.')
    elif st.get('stale') and st.get('ready'):
        notes.append('The sweep has new results since this file was built; '
                     'a rebuild has been started.')
    if st.get('error'):
        notes.append('Cannot rebuild right now: %s.'
                     % html.escape(str(st['error'])))
    if st.get('last_failure'):
        notes.append('The last rebuild failed (%s).'
                     % html.escape(str(st['last_failure'])[:160]))
    note = ''.join('<span class="state">%s</span>' % s for s in notes)
    return ('<li><div class="what"><b>Counted dogs</b><span>%s</span>%s</div>'
            '<div class="n">%s</div>%s</li>' % (what, note, count, btn))


def page_html(account=('', ''), sweep=None):
    """The Export page: one line per store, its row count, and its download.
    Counted at request time, so the numbers are the files the buttons give.
    `sweep` is sweep_export.status(); the model section says what it says."""
    import html
    items = []
    for s in summary():
        if s['error']:
            count = '<span class="bad">could not be read (%s)</span>' \
                % html.escape(s['error'])
            btn = '<span class="btn off">Download CSV</span>'
        else:
            n = s['rows']
            count = '%s row%s' % ('{:,}'.format(n), '' if n == 1 else 's')
            btn = ('<a class="btn" href="/export/csv?store=%s" download>'
                   'Download CSV</a>' % html.escape(s['id']))
        items.append(
            '<li><div class="what"><b>%s</b><span>%s</span></div>'
            '<div class="n">%s</div>%s</li>'
            % (html.escape(s['title']), html.escape(s['what']), count, btn))
    out = EXPORT_HTML.replace('__ITEMS__', '\n'.join(items)) \
        .replace('__SWEEP__', sweep_items(sweep))
    for key, value in (('__ACCTCSS__', account[0]),
                       ('__ACCOUNT__', account[1])):
        out = out.replace(key, value)
    return out


EXPORT_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Export &mdash; Street Dogs</title><style>
:root{--bg:#13151a;--panel:#1b2027;--panel2:#21262d;--bd:rgba(130,140,150,.13);
--tx:#eef1f4;--mut:#98a2ad;--dim:#69727d;--acc:#e8a645;--red:#ef5350;
--num:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);-webkit-font-smoothing:antialiased;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  line-height:1.5;padding:0 18px 18px}
a{color:inherit}
header{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap;
  padding:16px 0 12px;border-bottom:1px solid var(--bd)}
h1{font-size:19px;font-weight:660;letter-spacing:-.3px}
.sub{color:var(--dim);font-size:12.5px;margin-top:2px;max-width:78ch}
.hdrend{display:flex;align-items:center;gap:12px;margin-left:auto}
.back{font-size:12px;color:var(--mut);text-decoration:none;
  border:1px solid var(--bd);border-radius:8px;padding:6px 11px}
.back:hover{color:var(--tx);border-color:rgba(130,140,150,.3)}
__ACCTCSS__
main{max-width:900px;margin:0 auto;padding-top:14px}
ul{list-style:none;border:1px solid var(--bd);border-radius:12px;
  background:var(--panel);overflow:hidden}
li{display:flex;align-items:center;gap:16px;padding:12px 16px;
  border-top:1px solid var(--bd)}
li:first-child{border-top:0}
.what{flex:1;min-width:0}
.what b{display:block;font-size:14.5px;font-weight:600}
.what span{color:var(--mut);font-size:12.5px}
.n{font:400 12.5px var(--num);color:var(--mut);white-space:nowrap;
  font-variant-numeric:tabular-nums}
.bad{color:var(--red)}
.btn{appearance:none;background:var(--panel2);color:var(--tx);
  border:1px solid var(--bd);border-radius:8px;padding:7px 13px;
  font-size:13px;text-decoration:none;white-space:nowrap;line-height:1.3}
.btn:hover{border-color:rgba(130,140,150,.4)}
.btn:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.btn.off{opacity:.4}
.btn.all{background:var(--acc);border-color:var(--acc);color:#1a1405;
  font-weight:600}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:0 0 12px}
.note{color:var(--dim);font-size:12.5px;margin-top:14px;max-width:78ch}
.sec{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin:0 0 4px}
.sec h2{font-size:15px;font-weight:640;letter-spacing:-.2px}
.tag{font:600 10.5px var(--num);letter-spacing:.06em;text-transform:uppercase;
  border-radius:5px;padding:2px 7px;border:1px solid}
.tag.human{color:#7fc8a0;border-color:rgba(127,200,160,.45)}
.tag.model{color:#8fb3e8;border-color:rgba(143,179,232,.45)}
.lede{color:var(--mut);font-size:12.5px;margin:0 0 10px;max-width:78ch}
.split{border:0;border-top:1px solid rgba(130,140,150,.28);margin:30px 0 24px}
.model ul{border-color:rgba(143,179,232,.25)}
.when{color:var(--dim);font-size:11.5px}
.state{display:block;color:var(--acc);font-size:12px;margin-top:3px}
@media (max-width:620px){li{flex-wrap:wrap}.what{flex-basis:100%}}
</style></head><body>
<header>
  <div>
    <h1>Export</h1>
    <p class="sub">What people labelled, and what the models found, as CSV.
    The two are kept apart: nothing in the first section is a model&rsquo;s
    output, and nothing in the second was checked by a person.</p>
  </div>
  <div class="hdrend"><a class="back" href="/">&larr; dashboard</a>__ACCOUNT__</div>
</header>
<main>
  <section class="human" aria-labelledby="h-human">
    <div class="sec"><h2 id="h-human">Human annotations</h2>
      <span class="tag human">people</span></div>
    <p class="lede">Every label a person gave on this dashboard. Each item
    appears once, with its current label: an answer that was later changed
    or withdrawn is left out.</p>
    <div class="bar"><a class="btn all" href="/export/all.zip" download>Download
    all annotations (.zip)</a></div>
    <ul>
__ITEMS__
    </ul>
  </section>
  <hr class="split">
  <section class="model" aria-labelledby="h-model">
    <div class="sec"><h2 id="h-model">Model sweep results</h2>
      <span class="tag model">models</span></div>
    <p class="lede">What the detector, the gate and the leash classifier found
    across the whole sweep. Model output, not labels: no person checked these
    rows. Built in the background whenever the sweep changes.</p>
    <ul>
__SWEEP__
    </ul>
  </section>
  <p class="note">Times are UTC. Image ids are 15&ndash;17 digits: Excel rounds
  numbers that long, so import the <code>image_id</code> column as text
  there. Boxes are in the full frame&rsquo;s pixels.</p>
</main>
</body></html>
"""
