# Detector training on a cloud GPU

A self-contained image that trains the dog detector with the promoted model's
recipe (`recipe.yaml`, ultralytics 8.4.115). The container fetches the dataset
tar and the start weights itself, trains, and copies the run directory to
object storage every 30 minutes and at the end, so a preempted instance loses
at most half an hour.

Nothing about the data, a bucket or a credential is baked into the image.

## Build

```bash
docker build -t dogdet-train:8.4.115 tools/detect/docker
```

To use it on a cloud GPU service, push it to a registry the service can pull
from (Docker Hub, GHCR, ...):

```bash
docker tag dogdet-train:8.4.115 <registry>/<user>/dogdet-train:8.4.115
docker push <registry>/<user>/dogdet-train:8.4.115
```

The tag is the ultralytics version; a rebuild of the same version with
other changes adds `-r2`, `-r3`, ... (`8.4.115-r2` added the shell tools
below). A machine already running an older tag is not affected.

## Working on the machine

For a rented machine reached over SSH the image carries a few comforts:

- `zsh` with Oh My Zsh is root's login shell.
- `tmux` with Oh My Tmux (prefix `Ctrl-b` or `Ctrl-a`), so a run survives a
  dropped connection.
- `nvtop` for the GPU and `btop` for CPU, memory and disk.

Both shell configurations are pinned to a commit in the Dockerfile. The
entrypoint is unchanged: `docker run <image>` still starts training, and the
scripts under `/opt/dogdet` do not depend on the shell.

## Data layout in object storage

```
<prefix>/<dataset>/<dataset>.tar           images/, labels/, dataset.yaml, manifests
<prefix>/<dataset>/<dataset>.tar.sha256    checked after download
<prefix>/<dataset>/weights/<model>.pt      start weights
```

## Run

Credentials go in as rclone environment variables (or mount an
`rclone.conf` at `/root/.config/rclone/rclone.conf`):

```bash
docker run --gpus all --shm-size 16g \
  -e RCLONE_CONFIG_STORE_TYPE=s3 \
  -e RCLONE_CONFIG_STORE_PROVIDER=<provider> \
  -e RCLONE_CONFIG_STORE_ENDPOINT=<endpoint> \
  -e RCLONE_CONFIG_STORE_ACCESS_KEY_ID=<key id> \
  -e RCLONE_CONFIG_STORE_SECRET_ACCESS_KEY=<secret> \
  -e DATASET_URI=store:<bucket>/<prefix>/<dataset>/<dataset>.tar \
  -e WEIGHTS=store:<bucket>/<prefix>/<dataset>/weights/<model>.pt \
  -e OUTPUT_URI=store:<bucket>/<prefix>/runs \
  -v /path/on/host:/workspace \
  <registry>/<user>/dogdet-train:8.4.115
```

| Variable | Meaning |
|---|---|
| `DATASET_URI` | dataset tar: rclone path, http(s) URL, or a file in the container |
| `WEIGHTS` | start weights: rclone path, URL, file, or an ultralytics name (default `yolo26x.pt`) |
| `OUTPUT_URI` | rclone path the run is copied to; unset keeps it only in `/workspace/runs` |
| `RUN_NAME` | run name (default `<dataset>_<UTC time>`); reuse one to resume it |
| `SYNC_MINUTES` | copy interval (default 30) |
| `DATA_DIR` | where the tar is unpacked (default `/workspace/data`) |
| `KEEP_TAR` | `1` keeps the tar after unpacking |
| `COMET_API_KEY` | optional; logs to Comet project `dogdetection` (override with `COMET_PROJECT_NAME`) |

Anything after the image name overrides `recipe.yaml`, ultralytics style:

```bash
... dogdet-train:8.4.115 epochs=40 batch=16
... dogdet-train:8.4.115 device=0,1,2,3 batch=32     # several GPUs: give a batch
```

`batch: -1` (the default) lets ultralytics size the batch to the GPU; it only
works on one GPU. `nbs: 64` accumulates gradients to an effective batch of 64
at any batch size, so the learning rate stays valid.

**Resume:** start a new container with the same `RUN_NAME` and `OUTPUT_URI`.
It pulls the run back and continues from `weights/last.pt`.

**Disk:** about twice the tar size while unpacking (the tar is deleted after).
Mount a volume at `/workspace` so a restart reuses the unpacked dataset.

**Shared memory:** dataloader workers need more than Docker's 64 MB default;
pass `--shm-size 16g` or `--ipc host`.

## Recipes

`RECIPE` picks the starting hyperparameters:

| File | What it is |
|---|---|
| `recipe.yaml` (default) | the promoted detector's own recipe, as trained on a 16 GB GPU |
| `recipe_cloud.yaml` | the large-GPU baseline: real batch size, MuSGD at 0.01, 60 epochs, full warmup; its header says what changed and why |

`DATA_YAML` picks another training list of the same dataset. A tile dataset
ships `dataset.yaml` (tiles + whole frames), `dataset_train_tiles.yaml`,
`dataset_train_full.yaml` and `dataset_train_allbg.yaml`.

## Hyperparameter search

`search.py` runs every trial of a rung file, one per GPU at a time, and
prints a table ranked on val. Each trial is an ordinary run named
`<rung>_<trial>`, so a stopped container continues the rung when restarted.

```bash
docker run --gpus all --shm-size 32g --env-file train.env \
  -e WEIGHTS_PROMOTED=store:<bucket>/<prefix>/<dataset>/weights/<promoted>.pt \
  -e WEIGHTS_L=store:<bucket>/<prefix>/<dataset>/weights/yolo26l.pt \
  -v /path/on/host:/workspace \
  --entrypoint python <image> /opt/dogdet/search.py /opt/dogdet/search_r1.yaml
```

`search_r1.yaml` changes one thing at a time against the base: start
weights, optimizer and rate, augmentation, image size, loss weights, the
training list, and model size. A short run ranks choices; it does not
predict the final score, and a difference of about a point is noise. The
winners are combined by hand into the next rung file.

## Scoring on the frozen tests

`score.py` runs weights over the test frames the way a sweep could: the
whole frame at 1280 (today's sweep), 1920 and 2560, and native-resolution
tiles. It reports dogs found by size, false boxes per frame, and how many
human-rejected boxes are still drawn, with intervals.

```bash
docker run --gpus all --env-file train.env \
  -e TESTS_URI=store:<bucket>/<prefix>/<tests>/<tests>.tar \
  -v /path/on/host:/workspace --entrypoint python <image> \
  /opt/dogdet/score.py score --weights /workspace/runs/<run>/weights/best.pt \
  --out /workspace/scores/<run>.json --upload

... /opt/dogdet/score.py compare scores/<promoted>.json scores/<run>.json
```

## The model has to run where the sweep runs

Training size does not change what prediction needs: a model trained on an
80 GB GPU runs on the 16 GB one. What does change it is the model size and
the sweep resolution, so a candidate is not chosen on score alone. Before a
model is picked, its `best.pt` is exported to a TensorRT engine on the
prediction machine and timed there at each candidate resolution; a
(model, resolution) pair that cannot finish the sweep in acceptable time is
out, whatever it scored.

## After training

The run directory holds `weights/best.pt`, `weights/last.pt`, `args.yaml` and
`results.csv`. Bring it back under the training root's
`runs/detect/dogdetection/` to compare it with the promoted detector; promotion
still goes through `data/best_models.json` by hand.
