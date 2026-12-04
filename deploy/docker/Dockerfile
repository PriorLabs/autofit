# autofit-serve with open-weights TabPFN, for AUTOFIT_BACKEND=remote on a GPU
# cluster (docs/reference.md, "Open-weights models"). Build from the repository
# root:
#
#   docker build --platform linux/amd64 -f deploy/docker/Dockerfile -t <registry>/autofit-serve:<tag> .
#
# Kubernetes runs it as it is (`autofit-cluster up kubernetes --image ...`), SLURM
# through Apptainer (`autofit-cluster up slurm --apptainer docker://...`). The
# weights are not in the image: the `tabpfn` package downloads them on the first
# request under the licence of a TabPFN token (TABPFN_TOKEN), into
# TABPFN_MODEL_CACHE_DIR when set (a volume keeps them between runs).
#
# The base image's PyTorch (CUDA 12.8) has no kernels for GPUs older than Turing
# (compute capability 7.5): on a V100 the server stops at start. Keep such nodes
# out (`--node-label`, `--exclude-node`) or build on a base that supports them.
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md LICENSE NOTICE /src/
COPY src /src/src
# Keep the base image's PyTorch: a newer one from PyPI may be built for other
# CUDA versions and drop older GPUs (a V100 got "no kernel image" this way).
RUN python -c "import torch; print('torch==' + torch.__version__)" > /tmp/keep-torch.txt \
    && pip install --constraint /tmp/keep-torch.txt "/src[open-weights]" \
    && python -c "import torch, tabpfn, autofit.serve; print('torch', torch.__version__, torch.cuda.get_arch_list())"

EXPOSE 8765
CMD ["autofit-serve", "--host", "0.0.0.0", "--port", "8765"]
