# Running `autofit-serve` on a cluster

`AUTOFIT_BACKEND=remote` sends the experiments' model fits to an `autofit-serve`
server on a GPU (docs/reference.md, "Open-weights models"). `autofit-cluster`
starts one as a cluster job and connects this machine to it:

```bash
# SLURM, through the login host `hpc` (as ssh knows it)
autofit-cluster up slurm --ssh hpc --partition gpu --time 4:00:00 \
    --setup 'eval "$(conda shell.bash hook)"' --setup 'conda activate autofit-serve'

# Kubernetes, with the image below
autofit-cluster up kubernetes --image <registry>/autofit-serve:<tag> \
    --tabpfn-secret tabpfn-token:TABPFN_TOKEN

eval "$(autofit-cluster env)"   # then start Claude Code, or `autofit start`
autofit-cluster status
autofit-cluster connect         # after `up` gave up on a queued job, or a dropped tunnel
autofit-cluster down
```

`--time` is how long the server runs. On SLURM it is the job's `--time`; on
Kubernetes the server stops itself that long after it starts listening
(`autofit-serve --stop-after`), and the Job's `activeDeadlineSeconds` adds the
wait for a node (`--timeout`) and ten minutes as a hard stop.

What differs between clusters is an option; `autofit-cluster up slurm --help`
and `up kubernetes --help` list them.

- SLURM: `--partition`, `--account`, `--gpus` with `--gpu-option gres|gpus`,
  `--time`, `--cpus`, `--memory`, the environment as `--setup` lines (conda,
  modules, a venv) or `--apptainer IMAGE` (a `.sif` or `docker://` image), and
  any other `--sbatch-arg`. The server picks a free port on its node and writes
  it to `~/.autofit/serve/` on the cluster; the tunnel goes through the login
  host, so the node must accept connections from it.
- Kubernetes: `--namespace`, `--gpus` and `--gpu-resource`, CPU and memory,
  `--priority-class`, `--node-label KEY=A,B` (required, preferred in that
  order), `--exclude-node`, `--toleration`, `--pull-secret`, `--cache-pvc` (keeps
  the weights between pods) and `--submit` for a cluster that creates Jobs
  through its own command (it gets the manifest on stdin; default `kubectl
  create -f -`). `--render` prints the Job without starting it; edit it and start
  it with `--manifest`. The connection is `kubectl port-forward`.

The weights download on the server's first request, under the licence of a
TabPFN token: on SLURM the `tabpfn` package's own sign-in, or a cached
download in the cluster home; on Kubernetes a Secret (`--tabpfn-secret`).

## Files

- `docker/Dockerfile`: the image, `autofit[open-weights]` on a PyTorch CUDA
  base. Kubernetes runs it as it is, SLURM through Apptainer.
- `slurm/autofit-serve.sbatch`: the server as a plain batch job, for clusters
  where you prefer to submit and tunnel by hand.
