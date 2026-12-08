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

## After training

The run directory holds `weights/best.pt`, `weights/last.pt`, `args.yaml` and
`results.csv`. Bring it back under the training root's
`runs/detect/dogdetection/` to compare it with the promoted detector; promotion
still goes through `data/best_models.json` by hand.
