"""Container entrypoint: fetch the detector dataset and start weights, train
with recipe.yaml, and copy the run directory out while it trains.

Everything that names data or a place comes from the environment, so the
image itself carries no bucket, path or credential:

  DATASET_URI   the dataset tar (required unless DATA_DIR already holds it):
                an rclone path (remote:bucket/key.tar), an http(s) URL, or a
                file inside the container. `<DATASET_URI>.sha256` is checked
                when it can be fetched.
  WEIGHTS       start weights: an rclone path, an http(s) URL, a file, or an
                ultralytics model name such as yolo26x.pt (default).
  OUTPUT_URI    rclone path (or a mounted directory) the run is copied to
                every SYNC_MINUTES (default 30) and at the end. With RUN_NAME
                set to a run already there, training resumes from its last.pt.
  RUN_NAME      run directory name (default <dataset>_<UTC time>).
  RECIPE        which recipe file of this image to start from (default
                recipe.yaml, the promoted detector's; recipe_cloud.yaml is
                the large-GPU baseline).
  DATA_YAML     another yaml of the same dataset (default dataset.yaml).
  DATA_DIR      where the dataset is unpacked (default /workspace/data).
  KEEP_TAR      1 keeps the downloaded tar after unpacking (default 0).

rclone remotes come from RCLONE_CONFIG_<NAME>_* variables or a mounted
rclone.conf. Arguments after the image name are ultralytics key=value
overrides of recipe.yaml, e.g. `epochs=40 batch=16 device=0,1`.
"""
import datetime
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import threading

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = '/workspace'
RUNS = os.path.join(WORK, 'runs')


def log(msg):
    print('[dogdet] %s' % (msg,), flush=True)


def is_url(uri):
    return uri.startswith(('http://', 'https://'))


def is_rclone(uri):
    # remote:path, but not a local absolute path and not a URL
    return (not is_url(uri) and not uri.startswith('/') and ':' in uri
            and not os.path.exists(uri))


def fetch(uri, dest, quiet_missing=False):
    """Copy `uri` to the file `dest`. Returns False when the source is
    missing and quiet_missing is set; raises on any other failure."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if is_url(uri):
        cmd = ['curl', '-fL', '--retry', '5', '--retry-delay', '5',
               '-C', '-', '-o', dest, uri]
        if quiet_missing:
            cmd[1:1] = ['-s']
    elif is_rclone(uri):
        cmd = ['rclone', 'copyto', uri, dest, '--retries', '5',
               '--stats', '60s', '--stats-one-line', '-v']
    else:
        if not os.path.exists(uri):
            if quiet_missing:
                return False
            raise SystemExit('not found: %s' % (uri,))
        shutil.copyfile(uri, dest)
        return True
    r = subprocess.run(cmd)
    if r.returncode != 0:
        if quiet_missing:
            if os.path.exists(dest):
                os.remove(dest)
            return False
        raise SystemExit('fetch failed (%d): %s' % (r.returncode, uri))
    return True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def find_yaml(data_dir):
    """The dataset.yaml of the dataset DATASET_URI names, when it is already
    unpacked; with no URI, the only dataset there."""
    uri = os.environ.get('DATASET_URI')
    if uri:
        name = os.path.basename(uri)
        name = name[:-4] if name.endswith('.tar') else name
        one = os.path.join(data_dir, name, 'dataset.yaml')
        return one if os.path.exists(one) else None
    hits = sorted(glob.glob(os.path.join(data_dir, '*', 'dataset.yaml'))
                  + glob.glob(os.path.join(data_dir, 'dataset.yaml')))
    if len(hits) > 1:
        raise SystemExit('%s holds %d datasets: name one with DATASET_URI'
                         % (data_dir, len(hits)))
    return hits[0] if hits else None


def get_dataset(data_dir):
    """Unpack the dataset once; a second start (resume, restart) reuses it."""
    have = find_yaml(data_dir)
    if have:
        log('dataset already in place: %s' % (os.path.dirname(have),))
        return have
    uri = os.environ.get('DATASET_URI')
    if not uri:
        raise SystemExit('DATASET_URI is not set and %s holds no dataset'
                         % (data_dir,))
    tar = os.path.join(data_dir, '_download', os.path.basename(uri))
    log('fetching %s' % (uri,))
    fetch(uri, tar)
    want_file = tar + '.sha256'
    if fetch(uri + '.sha256', want_file, quiet_missing=True):
        want = open(want_file).read().split()[0].strip()
        log('checking sha256')
        got = sha256(tar)
        if got != want:
            raise SystemExit('sha256 mismatch for %s: got %s, want %s'
                             % (tar, got, want))
        log('sha256 ok')
    else:
        log('no .sha256 beside the tar; not checked')
    log('unpacking')
    subprocess.run(['tar', '-xf', tar, '-C', data_dir, '--no-same-owner',
                    '--no-same-permissions'], check=True)
    if os.environ.get('KEEP_TAR', '0') != '1':
        shutil.rmtree(os.path.dirname(tar))
    have = find_yaml(data_dir)
    if not have:
        raise SystemExit('the tar holds no dataset.yaml')
    return have


def write_yaml(src, tag='run'):
    """The dataset's yaml with an absolute path: ultralytics resolves a
    relative one against its own datasets dir, not against the yaml.

    DATA_YAML picks another yaml of the same dataset (a tile set ships one
    per training list); a split is a directory or a text file of images."""
    root = os.path.dirname(src)
    pick = os.environ.get('DATA_YAML')
    if pick:
        src = os.path.join(root, pick)
        if not os.path.exists(src):
            raise SystemExit('DATA_YAML %s is not in %s' % (pick, root))
    with open(src) as f:
        data = yaml.safe_load(f)
    data['path'] = root
    n = {}
    for split in ('train', 'val'):
        p = os.path.join(root, data[split])
        if os.path.isdir(p):
            n[split] = len(os.listdir(p))
        elif os.path.isfile(p):
            with open(p) as f:
                n[split] = sum(1 for line in f if line.strip())
        else:
            raise SystemExit('dataset split missing: %s' % (p,))
    out = os.path.join(WORK, 'dataset_%s.yaml' % tag)
    with open(out, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
    log('dataset %s (%s): %d train, %d val images' % (
        os.path.basename(root), os.path.basename(src), n['train'],
        n['val']))
    return out, os.path.basename(root)


def get_weights():
    w = os.environ.get('WEIGHTS', 'yolo26x.pt')
    if is_url(w) or is_rclone(w):
        dest = os.path.join(WORK, 'weights', os.path.basename(w))
        if not os.path.exists(dest):
            log('fetching weights %s' % (w,))
            fetch(w, dest)
        return dest
    return w          # a file, or a model name ultralytics downloads itself


def overrides(argv):
    out = {}
    for a in argv:
        if '=' not in a:
            raise SystemExit('arguments are key=value overrides, got %r'
                             % (a,))
        k, v = a.split('=', 1)
        out[k] = yaml.safe_load(v)
    return out


def sync(where, name):
    """Copy the run to OUTPUT_URI/<name>. `where['dir']` is the directory
    ultralytics actually writes to, read from the trainer once it exists."""
    dest = os.environ.get('OUTPUT_URI')
    run_dir = where['dir']
    if not dest or not os.path.isdir(run_dir):
        return
    target = dest.rstrip('/') + '/' + name
    r = subprocess.run(['rclone', 'copy', run_dir, target, '--retries', '3',
                        '-q'])
    log('synced run to %s%s' % (target, '' if r.returncode == 0
                                else ' -- FAILED (%d)' % r.returncode))


def syncer(where, name, stop):
    every = float(os.environ.get('SYNC_MINUTES', '30')) * 60
    while not stop.wait(every):
        sync(where, name)


def try_resume(name):
    """Pull a run of this name back from OUTPUT_URI when it has a last.pt."""
    dest = os.environ.get('OUTPUT_URI')
    run_dir = os.path.join(RUNS, name)
    last = os.path.join(run_dir, 'weights', 'last.pt')
    if os.path.exists(last):
        return last
    if not dest:
        return None
    src = dest.rstrip('/') + '/' + name
    # probe into a scratch file: creating run_dir for a run that is not there
    # would make ultralytics (exist_ok=False) train into '<name>-2' instead
    probe = os.path.join(WORK, '_resume', 'last.pt')
    if not fetch(src + '/weights/last.pt', probe, quiet_missing=True):
        return None
    shutil.rmtree(os.path.dirname(probe))
    subprocess.run(['rclone', 'copy', src, run_dir, '-q'], check=True)
    log('resuming %s from %s' % (name, src))
    return last


def main():
    import torch
    log('torch %s, cuda %s, %d GPU(s)%s' % (
        torch.__version__, torch.version.cuda, torch.cuda.device_count(),
        ''.join(', %s' % torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count()))))
    os.environ.setdefault('COMET_PROJECT_NAME', 'dogdetection')

    data_dir = os.environ.get('DATA_DIR', os.path.join(WORK, 'data'))
    src_yaml = get_dataset(data_dir)
    name = os.environ.get('RUN_NAME') or '%s_%s' % (
        os.path.basename(os.path.dirname(src_yaml)),
        datetime.datetime.utcnow().strftime('%Y%m%d-%H%M'))
    data_yaml, ds_id = write_yaml(src_yaml, tag=name)

    recipe = os.environ.get('RECIPE', 'recipe.yaml')
    with open(os.path.join(HERE, recipe)) as f:
        params = yaml.safe_load(f)
    log('recipe %s' % (recipe,))
    params.update(overrides(sys.argv[1:]))
    for k in ('data', 'project', 'name', 'exist_ok', 'resume'):
        params.pop(k, None)
    run_dir = os.path.join(RUNS, name)

    from ultralytics import YOLO, settings
    # without a key the Comet callback only prints an error every run
    settings.update({'comet': bool(os.environ.get('COMET_API_KEY'))})
    where = {'dir': run_dir}

    def found(trainer):
        if str(trainer.save_dir) != where['dir']:
            log('ultralytics writes to %s' % (trainer.save_dir,))
        where['dir'] = str(trainer.save_dir)

    stop = threading.Event()
    t = threading.Thread(target=syncer, args=(where, name, stop),
                         daemon=True)
    t.start()
    try:
        last = try_resume(name)
        if last:
            model = YOLO(last)
            model.add_callback('on_pretrain_routine_start', found)
            model.train(resume=True, data=data_yaml)
        else:
            weights = get_weights()
            log('run %s from %s' % (name, weights))
            for k in sorted(params):
                log('  %-16s %r' % (k, params[k]))
            model = YOLO(weights)
            model.add_callback('on_pretrain_routine_start', found)
            model.train(data=data_yaml, project=RUNS, name=name,
                        exist_ok=False, **params)
    finally:
        stop.set()
        sync(where, name)
    log('done: %s' % (where['dir'],))


if __name__ == '__main__':
    main()
