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

# Shell comforts for working on a rented machine over SSH: zsh with Oh My Zsh
# as root's login shell, tmux with Oh My Tmux, and two monitors (nvtop for the
# GPU, btop for everything else). Both configurations are pinned to a commit,
# so a rebuild gives the same shell. This layer sits after the heavy one above
# on purpose: changing it does not re-download or re-upload the Python stack.
ARG OHMYZSH_REF=2a1aa549f6faa644e3f2de609d1cc2754866ee9b
ARG OHMYTMUX_REF=58a3dcc0d718ec0fa1c0d5a2fddd640a1ad7a5b7
RUN apt-get update \
 && apt-get install -y --no-install-recommends zsh tmux git less nvtop btop \
 && rm -rf /var/lib/apt/lists/* \
 && pinned() { git init -q "$2" && git -C "$2" fetch -q --depth 1 "$1" "$3" \
        && git -C "$2" checkout -q FETCH_HEAD; } \
 && pinned https://github.com/ohmyzsh/ohmyzsh.git /root/.oh-my-zsh "$OHMYZSH_REF" \
 && pinned https://github.com/gpakosz/.tmux.git /root/.tmux "$OHMYTMUX_REF" \
 && cp /root/.oh-my-zsh/templates/zshrc.zsh-template /root/.zshrc \
 && sed -i "s/^# zstyle ':omz:update' mode disabled/zstyle ':omz:update' mode disabled/" /root/.zshrc \
 && grep -q "^zstyle ':omz:update' mode disabled" /root/.zshrc \
 && ln -sf /root/.tmux/.tmux.conf /root/.tmux.conf \
 && cp /root/.tmux/.tmux.conf.local /root/.tmux.conf.local \
 && printf '%s\n' \
        '# An SSH login does not inherit the image environment: keep python on the path.' \
        'case ":$PATH:" in *:/opt/conda/bin:*) ;; *) export PATH=/opt/conda/bin:$PATH ;; esac' \
        ': ${LANG:=C.UTF-8}; export LANG' \
        >> /etc/zsh/zshenv \
 && chsh -s /usr/bin/zsh root
ENV SHELL=/usr/bin/zsh \
    LANG=C.UTF-8

COPY recipe.yaml recipe_cloud.yaml search_r1.yaml train.py search.py score.py /opt/dogdet/

WORKDIR /workspace
ENTRYPOINT ["python", "/opt/dogdet/train.py"]
