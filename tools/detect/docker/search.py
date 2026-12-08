"""Run one rung of a hyperparameter search: every trial of a YAML file, one
per GPU at a time, then a table of what each scored on val.

    python /opt/dogdet/search.py /opt/dogdet/search_r1.yaml

A trial is train.py started with the rung's recipe, the rung's `base`
overrides and the trial's own, under RUN_NAME <rung>_<trial>. So a trial
that was cut short resumes like any other run, and one whose results are
complete is not run again: restarting the container continues the rung.

The table ranks by the best epoch's mAP50 and prints recall beside it. One
seed per trial: differences of about a point are noise, and the rung is for
choosing what to combine next, not for quoting.

Environment, besides train.py's: GPUS (comma-separated ids; default all),
STAGGER (seconds between launches, default 120, so the first trial writes
the label cache before the next reads it).
"""
import csv
import json
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as tr  # noqa: E402


def expand(v):
    if isinstance(v, str):
        out = os.path.expandvars(v)
        if '${' in out:
            raise SystemExit('unset variable in %r' % (v,))
        return out
    return v


def read_results(run_dir):
    """[{epoch, mAP50, mAP50-95, recall, precision}] off a run's
    results.csv, or [] when there is none."""
    path = os.path.join(run_dir, 'results.csv')
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r = {k.strip(): v for k, v in r.items()}
            try:
                out.append({
                    'epoch': int(float(r['epoch'])),
                    'mAP50': float(r['metrics/mAP50(B)']),
                    'mAP50-95': float(r['metrics/mAP50-95(B)']),
                    'recall': float(r['metrics/recall(B)']),
                    'precision': float(r['metrics/precision(B)'])})
            except (KeyError, ValueError):
                continue
    return out


def summarise(name, rows, epochs):
    if not rows:
        return {'trial': name, 'done': False}
    best = max(rows, key=lambda r: r['mAP50'])
    return {'trial': name, 'done': rows[-1]['epoch'] >= epochs,
            'epochs_run': rows[-1]['epoch'], 'best_epoch': best['epoch'],
            'mAP50': best['mAP50'], 'mAP50-95': best['mAP50-95'],
            'recall': best['recall'], 'precision': best['precision'],
            'last_mAP50': rows[-1]['mAP50'],
            'last_recall': rows[-1]['recall']}


def table(rows):
    done = sorted((r for r in rows if r.get('mAP50') is not None),
                  key=lambda r: -r['mAP50'])
    base = next((r for r in done if r['trial'].endswith('_base')), None)
    lines = ['%-28s %7s %7s %7s %7s %6s  %s' % (
        'trial', 'mAP50', 'vs base', 'recall', 'prec', 'epoch', '')]
    for r in done:
        lines.append('%-28s %7.4f %+7.4f %7.4f %7.4f %3d/%-3d %s' % (
            r['trial'], r['mAP50'],
            r['mAP50'] - base['mAP50'] if base else float('nan'),
            r['recall'], r['precision'], r['best_epoch'], r['epochs_run'],
            '' if r['done'] else 'UNFINISHED'))
    for r in rows:
        if r.get('mAP50') is None:
            lines.append('%-28s no results' % (r['trial'],))
    return '\n'.join(lines)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        'SEARCH', os.path.join(HERE, 'search_r1.yaml'))
    with open(path) as f:
        cfg = yaml.safe_load(f)
    rung = cfg['rung']
    base = cfg.get('base') or {}
    trials = cfg['trials']

    import torch
    gpus = [g for g in os.environ.get('GPUS', '').split(',') if g] or [
        str(i) for i in range(torch.cuda.device_count())]
    if not gpus:
        raise SystemExit('no GPU')
    tr.log('rung %s: %d trials on GPU(s) %s' % (rung, len(trials),
                                                ','.join(gpus)))

    # fetch once, before anything runs in parallel
    data_dir = os.environ.get('DATA_DIR', os.path.join(tr.WORK, 'data'))
    tr.get_dataset(data_dir)
    jobs = []
    for name, t in trials.items():
        t = t or {}
        args = dict(base.get('args') or {})
        args.update(t.get('args') or {})
        env = {k: expand(v) for k, v in (base.get('env') or {}).items()}
        env.update({k: expand(v) for k, v in (t.get('env') or {}).items()})
        jobs.append(('%s_%s' % (rung, name), args, env))
    for w in sorted({e['WEIGHTS'] for _, _, e in jobs if e.get('WEIGHTS')}
                    | {os.environ.get('WEIGHTS', 'yolo26x.pt')}):
        os.environ['WEIGHTS'], keep = w, os.environ.get('WEIGHTS')
        tr.get_weights()
        if keep is None:
            del os.environ['WEIGHTS']
        else:
            os.environ['WEIGHTS'] = keep

    epochs = {n: int(a.get('epochs', 0)) for n, a, _ in jobs}
    todo = []
    for name, args, env in jobs:
        rows = read_results(os.path.join(tr.RUNS, name))
        if rows and rows[-1]['epoch'] >= epochs[name]:
            tr.log('%s already complete' % (name,))
        else:
            todo.append((name, args, env))

    stagger = float(os.environ.get('STAGGER', '120'))
    free, running, failed = list(gpus), {}, []
    os.makedirs(tr.RUNS, exist_ok=True)
    while todo or running:
        while todo and free:
            name, args, env = todo.pop(0)
            gpu = free.pop(0)
            e = dict(os.environ)
            e.update(env)
            e.update({'CUDA_VISIBLE_DEVICES': gpu, 'RUN_NAME': name,
                      'RECIPE': cfg.get('recipe', 'recipe.yaml')})
            cmd = [sys.executable, os.path.join(HERE, 'train.py')] + [
                '%s=%s' % (k, json.dumps(v) if isinstance(v, bool) else v)
                for k, v in args.items()]
            logf = open(os.path.join(tr.RUNS, name + '.log'), 'a')
            tr.log('start %s on GPU %s: %s %s' % (name, gpu, args, env))
            running[name] = (subprocess.Popen(
                cmd, env=e, stdout=logf, stderr=subprocess.STDOUT), gpu,
                logf)
            if todo and free:
                time.sleep(stagger)
        time.sleep(20)
        for name in list(running):
            proc, gpu, logf = running[name]
            if proc.poll() is None:
                continue
            logf.close()
            del running[name]
            free.append(gpu)
            if proc.returncode != 0:
                failed.append(name)
            tr.log('%s %s' % (name, 'finished' if proc.returncode == 0
                              else 'FAILED (%d), see runs/%s.log'
                              % (proc.returncode, name)))

    rows = [summarise(n, read_results(os.path.join(tr.RUNS, n)), epochs[n])
            for n, _, _ in jobs]
    text = table(rows)
    print(text, flush=True)
    out = os.path.join(tr.RUNS, '%s_summary' % rung)
    with open(out + '.json', 'w') as f:
        json.dump({'rung': rung, 'config': cfg, 'failed': failed,
                   'trials': rows}, f, indent=1)
    with open(out + '.txt', 'w') as f:
        f.write(text + '\n')
    dest = os.environ.get('OUTPUT_URI')
    if dest:
        for ext in ('.json', '.txt'):
            subprocess.run(['rclone', 'copyto', out + ext,
                            dest.rstrip('/') + '/' + os.path.basename(out)
                            + ext, '-q'])
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
