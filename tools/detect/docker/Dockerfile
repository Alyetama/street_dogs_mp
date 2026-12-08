# Detector training image for a rented cloud GPU.
#
#   docker build -t dogdet-train tools/detect/docker
#
# Nothing about the data, the bucket or any credential is baked in: the
# container fetches the dataset tar and start weights named by environment
# variables, trains with recipe.yaml, and copies the run out as it goes.
# See README.md in this directory.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/workspace/.ultralytics

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        rclone curl ca-certificates tar libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# The version the promoted detector was trained and exported with.
RUN pip install ultralytics==8.4.115 comet_ml

COPY recipe.yaml recipe_cloud.yaml search_r1.yaml train.py search.py score.py /opt/dogdet/

WORKDIR /workspace
ENTRYPOINT ["python", "/opt/dogdet/train.py"]
