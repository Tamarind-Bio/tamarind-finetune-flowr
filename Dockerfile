# FLOWR.root finetuning on Tamarind. Public base only; every weight is baked because the run has no network.
#
# Upstream: jule-c/flowr_root (MIT) at commit 9ff49e892f38cdde1c6e68a98d1d2db8fddda8cb. The built-in tool patched this
# source in place at the start of every job and ran `pip install mlflow` at run time; here both happen once, at build.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

# Miniforge, pinned (the built-in image took `latest`). Outside /app, which the uploaded source replaces at run time.
ARG MINIFORGE_VERSION=26.9.4-2
RUN curl -fsSL "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" -o /tmp/mf.sh \
    && bash /tmp/mf.sh -b -p /opt/miniforge3 \
    && rm /tmp/mf.sh

# FLOWR.root source from the pinned commit. flowr_vis/ (the UI) is under a restrictive source-available licence and is
# never run, so it is removed.
ARG FLOWR_SHA=9ff49e892f38cdde1c6e68a98d1d2db8fddda8cb
RUN mkdir -p /opt/flowr_root \
    && curl -fsSL "https://github.com/jule-c/flowr_root/archive/${FLOWR_SHA}.tar.gz" | tar xz -C /opt/flowr_root --strip-components=1 \
    && rm -rf /opt/flowr_root/flowr_vis

# The flowr_root conda env (upstream's environment_docker.yml, edited as noted in the file).
COPY environment_docker.yml /opt/build/environment_docker.yml
RUN /opt/miniforge3/bin/mamba env create -f /opt/build/environment_docker.yml \
    && /opt/miniforge3/bin/conda clean -afy
ENV PATH=/opt/miniforge3/envs/flowr_root/bin:$PATH \
    PYTHONPATH=/opt/flowr_root

# scriptutil.build_trainer builds an MLFlowLogger unconditionally, so mlflow is part of the image (the built-in tool
# installed it at job time and ignored a failure). Recent mlflow rejects the local file store without the opt-out below.
# gdown fetches the public Google Drive weights; the SDK is the pinned commit of the public repo.
# numpy is held at the env's 1.26.4 and pyarrow at 18.1.0: the latest pyarrow wheels need NumPy 2 and break pandas against this env.
RUN pip install numpy==1.26.4 pyarrow==18.1.0 mlflow==3.18.0 gdown==6.5.2 \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz
ENV MLFLOW_ALLOW_FILE_STORE=true

# The edits the built-in wrapper made to the upstream source at every job, applied once; a missing anchor fails the build.
COPY build_tools/patch_flowr.py /opt/build/patch_flowr.py
RUN python /opt/build/patch_flowr.py /opt/flowr_root \
    && python -m py_compile /opt/flowr_root/flowr/finetune.py /opt/flowr_root/flowr/scriptutil.py \
    && grep -q "tamarind-flowr-finetune-best-ckpt v2" /opt/flowr_root/flowr/finetune.py \
    && python -c "import flowr, lightning, mlflow, posebusters, rdkit; print('imports ok')"

# Base checkpoint, from upstream's public Google Drive folder (README: https://drive.google.com/drive/folders/1NWpzTY-BG_9C4zXZndWlKwdu7UJNCYj8).
# Same file size as the checkpoint the built-in image carries (677,535,671 bytes). Drive offers no checksum, so the size is
# the pin; the build prints the sha256 to record.
RUN mkdir -p /opt/flowr/weights \
    && gdown "https://drive.google.com/uc?id=1tti0P8-4Xqpdb4Rf19V_HNDp47VVEGdS" -O /opt/flowr/weights/flowr_root.ckpt \
    && test "$(stat -c%s /opt/flowr/weights/flowr_root.ckpt)" = "677535671" \
    && sha256sum /opt/flowr/weights/flowr_root.ckpt

WORKDIR /app
COPY . /app
