r"""`autofit-cluster`: run `autofit-serve` on a SLURM or Kubernetes cluster.

`up` starts the server as a cluster job, waits until it listens, connects this
machine to it (an SSH tunnel through the SLURM login host, `kubectl
port-forward` on Kubernetes) and checks it answers. `env` prints the variables
that point Autofit at it (`autofit.backend`), `status` says whether it still
runs and `down` stops the job and the connection.

    autofit-cluster up slurm --ssh hpc-login --partition gpu --time 4:00:00 \\
        --setup "module load anaconda && conda activate autofit-serve"
    autofit-cluster up kubernetes --image registry.example.org/autofit-serve:0.1.0 \\
        --tabpfn-secret tabpfn-token:TABPFN_TOKEN
    eval "$(autofit-cluster env)"     # then start Claude Code, or `autofit start`
    autofit-cluster down

Nothing here is specific to one cluster: what differs between clusters (the
partition, the account, how GPUs are requested, the environment, node labels,
tolerations, a queue in front of the API server) is an option. `up kubernetes
--render` prints the Job without starting it, to edit it and start it with
`--manifest`; `--submit` replaces `kubectl create -f -` with the cluster's own
command (for example a queue wrapper that reads a manifest on stdin).

The shared secret is made here and travels to the server as a file only its
owner can read (SLURM) or as a Kubernetes Secret, never on a command line.
What `up` started is kept in `~/.autofit/cluster/` (`AUTOFIT_CLUSTER_DIR`).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# The port `autofit-serve` listens on inside a Kubernetes pod (its own network).
POD_PORT = 8765
# How long `up` waits for the job to start and the server to listen; a queue
# can be longer: `--timeout`.
DEFAULT_TIMEOUT_S = 1800
_POLL_S = 5.0


class ClusterError(RuntimeError):
    """A cluster command failed, with what it printed."""


def state_dir() -> Path:
    """Where `up` keeps what it started (`AUTOFIT_CLUSTER_DIR`)."""
    path = os.environ.get("AUTOFIT_CLUSTER_DIR") or "~/.autofit/cluster"
    return Path(path).expanduser()


@dataclass
class Server:
    """A server `up` started: the job, the connection to it, and its secret."""

    name: str
    kind: str  # "slurm" or "kubernetes"
    job: str  # SLURM job id, or Kubernetes Job name
    local_port: int
    connect_pid: int | None = None  # the SSH tunnel or kubectl port-forward
    ssh: str | None = None  # SLURM: the login host
    remote_dir: str | None = None  # SLURM: where the token and address files live
    namespace: str | None = None  # Kubernetes
    kubectl: list[str] = field(default_factory=lambda: ["kubectl"])
    created: float = field(default_factory=time.time)

    @property
    def url(self) -> str:
        """The address Autofit uses (`AUTOFIT_REMOTE_URL`)."""
        return f"http://127.0.0.1:{self.local_port}"

    def token(self) -> str:
        """The shared secret (`AUTOFIT_REMOTE_TOKEN`)."""
        return _token_path(self.name).read_text().strip()


def _state_path(name: str) -> Path:
    return state_dir() / f"{name}.json"


def _token_path(name: str) -> Path:
    return state_dir() / f"{name}.token"


def save(server: Server, token: str | None = None) -> None:
    """Keep `server` (and its token, readable by the owner only)."""
    directory = state_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if token is not None:
        path = _token_path(server.name)
        path.touch(mode=0o600, exist_ok=True)
        path.write_text(token)
    _state_path(server.name).write_text(json.dumps(asdict(server), indent=2))


def load(name: str | None = None) -> Server:
    """The server named `name`, or the one started last.

    Raises:
        LookupError: If there is none.
    """
    if name is not None:
        path = _state_path(name)
        if not path.exists():
            raise LookupError(f"no server named {name!r} in {state_dir()}")
    else:
        found = sorted(state_dir().glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise LookupError(f"no server started (nothing in {state_dir()})")
        path = found[-1]
    return Server(**json.loads(path.read_text()))


def forget(server: Server) -> None:
    """Drop what `up` kept about `server`."""
    for path in (_state_path(server.name), _token_path(server.name)):
        path.unlink(missing_ok=True)


def env_lines(server: Server) -> str:
    """Shell lines that point Autofit at `server` (for `eval`)."""
    return "\n".join(
        [
            "export AUTOFIT_BACKEND=remote",
            f"export AUTOFIT_REMOTE_URL={shlex.quote(server.url)}",
            f"export AUTOFIT_REMOTE_TOKEN={shlex.quote(server.token())}",
        ]
    )


# --- SLURM -------------------------------------------------------------------


def slurm_script(
    *,
    name: str,
    remote_dir: str,
    model: str,
    gpus: int,
    gpu_option: str,
    partition: str | None,
    account: str | None,
    time_limit: str,
    cpus: int,
    memory: str,
    setup: list[str],
    apptainer: str | None,
) -> str:
    """The batch script of `up slurm`: `autofit-serve` on a free port.

    The server picks its port and writes it with the node's name to
    `<remote_dir>/<name>.json`; the token is read from `<name>.token` there.
    """
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}"]
    lines += [
        f"#SBATCH --output={remote_dir}/{name}.log",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={memory}",
        f"#SBATCH --time={time_limit}",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    if gpus:
        flag = {"gres": f"--gres=gpu:{gpus}", "gpus": f"--gpus={gpus}"}[gpu_option]
        lines.append(f"#SBATCH {flag}")
    lines += [
        "",
        "# The environment, before `set -u`: activation scripts read unset names.",
    ]
    lines += setup
    lines += [
        "set -euo pipefail",
        f'export AUTOFIT_REMOTE_TOKEN="$(cat {shlex.quote(remote_dir)}/{name}.token)"',
        'echo "autofit-serve on $(hostname), job ${SLURM_JOB_ID}"',
    ]
    serve = [
        "autofit-serve",
        "--host",
        "0.0.0.0",
        "--port",
        "0",
        "--address-file",
        f"{remote_dir}/{name}.json",
        "--model",
        model,
        "--device",
        "cuda" if gpus else "cpu",
    ]
    if apptainer:
        serve = ["apptainer", "exec", *(["--nv"] if gpus else []), apptainer, *serve]
    lines.append("exec " + " ".join(shlex.quote(a) for a in serve))
    return "\n".join(lines) + "\n"


def _ssh(host: str, command: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, command],
        input=stdin,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ClusterError(f"ssh {host} {command!r}: {result.stderr.strip()}")
    return result.stdout


def up_slurm(args: argparse.Namespace) -> Server:
    """Submit `autofit-serve`, wait for its address, tunnel to it."""
    name = args.name or _new_name()
    token = secrets.token_hex(32)
    home = _ssh(args.ssh, 'printf %s "$HOME"').strip()
    remote_dir = f"{home}/.autofit/serve"
    _ssh(
        args.ssh,
        f"mkdir -p {shlex.quote(remote_dir)} && chmod 700 {shlex.quote(remote_dir)}"
        f" && rm -f {shlex.quote(remote_dir)}/{name}.json"
        f" && umask 077 && cat > {shlex.quote(remote_dir)}/{name}.token",
        stdin=token,
    )
    script = slurm_script(
        name=name,
        remote_dir=remote_dir,
        model=args.model,
        gpus=args.gpus,
        gpu_option=args.gpu_option,
        partition=args.partition,
        account=args.account,
        time_limit=args.time,
        cpus=args.cpus,
        memory=args.memory,
        setup=args.setup or [],
        apptainer=args.apptainer,
    )
    extra = " ".join(shlex.quote(a) for a in args.sbatch_arg or [])
    job = _ssh(args.ssh, f"sbatch --parsable {extra}", stdin=script).strip()
    job = job.split(";")[0]
    print(
        f"submitted SLURM job {job} ({name}); waiting for it to listen", file=sys.stderr
    )
    server = Server(
        name=name,
        kind="slurm",
        job=job,
        local_port=args.local_port or _free_port(),
        ssh=args.ssh,
        remote_dir=remote_dir,
    )
    save(server, token)
    connect(server, args.timeout)
    return server


def _wait_slurm_address(server: Server, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    address_file = f"{server.remote_dir}/{server.name}.json"
    while True:
        out = _ssh(
            server.ssh,
            f"cat {shlex.quote(address_file)} 2>/dev/null; echo; "
            f"squeue -h -j {server.job} -o %T 2>/dev/null",
        )
        first, _, rest = out.partition("\n")
        if first.strip().startswith("{"):
            return json.loads(first)
        if not rest.strip():  # left the queue without listening
            log = _ssh(
                server.ssh,
                f"tail -n 30 {shlex.quote(server.remote_dir)}/{server.name}.log "
                "2>/dev/null || true",
            )
            raise ClusterError(f"job {server.job} ended before it listened:\n{log}")
        if time.monotonic() > deadline:
            raise ClusterError(
                f"job {server.job} is {rest.strip()} after {timeout_s:.0f}s; it "
                "stays submitted: `autofit-cluster connect "
                f"{server.name}` waits again, `autofit-cluster down "
                f"{server.name}` cancels it"
            )
        time.sleep(_POLL_S)


# --- Kubernetes --------------------------------------------------------------


def _label_values(spec: str) -> tuple[str, list[str]]:
    key, _, values = spec.partition("=")
    if not key or not values:
        raise ValueError(f"--node-label wants KEY=VALUE[,VALUE...], not {spec!r}")
    return key, [v for v in values.split(",") if v]


def _toleration(spec: str) -> dict:
    """`KEY[=VALUE]:EFFECT` as a toleration."""
    head, _, effect = spec.rpartition(":")
    if not head or not effect:
        raise ValueError(f"--toleration wants KEY[=VALUE]:EFFECT, not {spec!r}")
    key, eq, value = head.partition("=")
    toleration = {"key": key, "effect": effect}
    toleration |= (
        {"operator": "Equal", "value": value} if eq else {"operator": "Exists"}
    )
    return toleration


def kubernetes_job(args: argparse.Namespace, name: str) -> dict:
    """The Job of `up kubernetes`: `autofit-serve` in one pod, on `POD_PORT`.

    `--node-label KEY=A,B` requires one of the values and prefers them in the
    order given; `--exclude-node` keeps the pod off named nodes.
    """
    env = [
        {"name": "PYTHONUNBUFFERED", "value": "1"},
        {
            "name": "AUTOFIT_REMOTE_TOKEN",
            "valueFrom": {"secretKeyRef": {"name": name, "key": "token"}},
        },
    ]
    if args.tabpfn_secret:
        secret, _, key = args.tabpfn_secret.partition(":")
        env.append(
            {
                "name": "TABPFN_TOKEN",
                "valueFrom": {"secretKeyRef": {"name": secret, "key": key or "token"}},
            }
        )
    mounts, volumes = [], []
    if args.cache_pvc:
        env.append({"name": "TABPFN_MODEL_CACHE_DIR", "value": "/cache/tabpfn"})
        mounts.append({"name": "cache", "mountPath": "/cache"})
        volumes.append(
            {"name": "cache", "persistentVolumeClaim": {"claimName": args.cache_pvc}}
        )
    limits = {"cpu": args.cpu_limit or args.cpu, "memory": args.memory}
    if args.gpus:
        limits[args.gpu_resource] = str(args.gpus)
    container = {
        "name": "autofit-serve",
        "image": args.image,
        "imagePullPolicy": "Always",
        "command": [
            "autofit-serve",
            "--host",
            "0.0.0.0",
            "--port",
            str(POD_PORT),
            "--model",
            args.model,
            "--device",
            "cuda" if args.gpus else "cpu",
            # From when the server listens: a Job's activeDeadlineSeconds would
            # count the time the pod waits for a node too.
            "--stop-after",
            str(_seconds(args.time)),
        ],
        "ports": [{"containerPort": POD_PORT}],
        "env": env,
        "readinessProbe": {"tcpSocket": {"port": POD_PORT}, "periodSeconds": 5},
        "resources": {
            "requests": {"cpu": args.cpu, "memory": args.memory},
            "limits": limits,
        },
        "volumeMounts": mounts,
    }
    pod: dict = {
        "restartPolicy": "Never",
        "containers": [container],
        "volumes": volumes,
    }
    if args.priority_class:
        pod["priorityClassName"] = args.priority_class
    if args.pull_secret:
        pod["imagePullSecrets"] = [{"name": args.pull_secret}]
    if args.toleration:
        pod["tolerations"] = [_toleration(t) for t in args.toleration]
    terms, preferred = [], []
    for spec in args.node_label or []:
        key, values = _label_values(spec)
        terms.append({"key": key, "operator": "In", "values": values})
        preferred += [
            {
                "weight": max(1, 100 - 20 * i),
                "preference": {
                    "matchExpressions": [{"key": key, "operator": "In", "values": [v]}]
                },
            }
            for i, v in enumerate(values)
            if len(values) > 1
        ]
    if args.exclude_node:
        terms.append(
            {
                "key": "kubernetes.io/hostname",
                "operator": "NotIn",
                "values": list(args.exclude_node),
            }
        )
    if terms:
        affinity = {
            "requiredDuringSchedulingIgnoredDuringExecution": {
                "nodeSelectorTerms": [{"matchExpressions": terms}]
            }
        }
        if preferred:
            affinity["preferredDuringSchedulingIgnoredDuringExecution"] = preferred
        pod["affinity"] = {"nodeAffinity": affinity}
    labels = {"app": "autofit-serve", "autofit-cluster": name}
    spec: dict = {
        "backoffLimit": 0,
        # A hard stop behind --stop-after, for a server that hangs. Kubernetes
        # counts it from when the Job starts, including the wait for a node, so
        # it allows `--timeout` for that wait and ten minutes to start.
        "activeDeadlineSeconds": _seconds(args.time) + int(args.timeout) + 600,
        "template": {"metadata": {"labels": labels}, "spec": pod},
    }
    metadata: dict = {"name": name, "labels": labels}
    if args.namespace:
        metadata["namespace"] = args.namespace
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": metadata, "spec": spec}


def _kubectl(server_or_base: list[str], *args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        [*server_or_base, *args], input=stdin, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise ClusterError(
            f"{' '.join(server_or_base + list(args))}: {result.stderr.strip()}"
        )
    return result.stdout


def up_kubernetes(args: argparse.Namespace) -> Server | None:
    """Create the secret, submit the Job, wait for its pod, port-forward to it."""
    if args.manifest:
        job = json.loads(Path(args.manifest).read_text())
        name = job["metadata"]["name"]
    else:
        name = args.name or _new_name()
        job = kubernetes_job(args, name)
    if args.render:
        print(json.dumps(job, indent=2))
        return None
    if not args.manifest and not args.image:
        raise ValueError("up kubernetes needs --image (or --manifest)")
    namespace = job["metadata"].get("namespace") or args.namespace
    kubectl = ["kubectl", *(["-n", namespace] if namespace else [])]
    token = secrets.token_hex(32)
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name, "labels": {"autofit-cluster": name}},
        "type": "Opaque",
        "data": {"token": base64.b64encode(token.encode()).decode()},
    }
    _kubectl(kubectl, "create", "-f", "-", stdin=json.dumps(secret))
    server = Server(
        name=name,
        kind="kubernetes",
        job=name,
        local_port=args.local_port or _free_port(),
        namespace=namespace,
        kubectl=kubectl,
    )
    save(server, token)
    submit = (
        shlex.split(args.submit) if args.submit else [*kubectl, "create", "-f", "-"]
    )
    result = subprocess.run(
        submit, input=json.dumps(job), capture_output=True, text=True
    )
    if result.returncode != 0:
        raise ClusterError(
            f"{args.submit or 'kubectl create'}: {result.stderr.strip()}\n"
            f"`autofit-cluster down {name}` deletes its secret"
        )
    print(f"submitted Kubernetes Job {name}; waiting for its pod", file=sys.stderr)
    connect(server, args.timeout)
    return server


def _wait_pod_ready(server: Server, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    while True:
        pods = json.loads(
            _kubectl(
                server.kubectl,
                "get",
                "pods",
                "-l",
                f"job-name={server.job}",
                "-o",
                "json",
            )
        )["items"]
        for pod in pods:
            phase = pod["status"].get("phase")
            ready = any(
                c.get("type") == "Ready" and c.get("status") == "True"
                for c in pod["status"].get("conditions") or []
            )
            if phase == "Running" and ready:
                return pod["metadata"]["name"]
            if phase in ("Failed", "Succeeded"):
                log = subprocess.run(
                    [*server.kubectl, "logs", pod["metadata"]["name"], "--tail=30"],
                    capture_output=True,
                    text=True,
                ).stdout
                raise ClusterError(
                    f"pod {pod['metadata']['name']} ended ({phase}):\n{log}"
                )
        if time.monotonic() > deadline:
            raise ClusterError(
                f"no ready pod for Job {server.job} after {timeout_s:.0f}s; it stays "
                f"submitted: `autofit-cluster connect {server.name}` waits again, "
                f"`autofit-cluster down {server.name}` deletes it"
            )
        time.sleep(_POLL_S)


# --- common ------------------------------------------------------------------


_NAME = re.compile(r"[a-z0-9]([-a-z0-9]{0,51}[a-z0-9])?")


def _name(text: str) -> str:
    """`--name`: it goes into file names, a shell command and Kubernetes names."""
    if not _NAME.fullmatch(text):
        raise argparse.ArgumentTypeError(
            "use 1 to 53 of [a-z0-9-], starting and ending with a letter or digit"
        )
    return text


def _new_name() -> str:
    return f"autofit-serve-{secrets.token_hex(3)}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _seconds(limit: str) -> int:
    """A time limit in seconds, read as `sbatch --time` reads it.

    `M`, `M:S`, `H:M:S`, `D-H`, `D-H:M` or `D-H:M:S`.
    """
    days, dash, clock = limit.partition("-")
    if not dash:
        days, clock = "0", limit
    parts = [int(p) for p in clock.split(":")]
    if dash:  # after the day: hours, then minutes and seconds
        h, m, sec = (parts + [0, 0])[:3]
    elif len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    else:
        h, m, sec = parts
    return int(days) * 86400 + h * 3600 + m * 60 + sec


def _start_detached(command: list[str], name: str) -> int:
    """Start the tunnel or port-forward in the background; its pid."""
    log = (state_dir() / f"{name}.connect.log").open("ab")
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    return process.pid


def connect(server: Server, timeout_s: float) -> None:
    """Wait until the job listens, connect this machine to it, check it answers.

    `up` ends here, and `autofit-cluster connect` comes back here after `up` gave
    up waiting for a queued job or the connection dropped. A connection from
    before is closed first.
    """
    if _alive(server.connect_pid):
        os.kill(server.connect_pid, signal.SIGTERM)
    if server.kind == "slurm":
        address = _wait_slurm_address(server, timeout_s)
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-N",
            "-L",
            f"127.0.0.1:{server.local_port}:{address['host']}:{address['port']}",
            server.ssh,
        ]
    else:
        pod = _wait_pod_ready(server, timeout_s)
        command = [
            *server.kubectl,
            "port-forward",
            f"pod/{pod}",
            f"{server.local_port}:{POD_PORT}",
        ]
    server.connect_pid = _start_detached(command, server.name)
    save(server)
    _wait_healthy(server, timeout_s=120)


def _health(server: Server, timeout_s: float = 10.0) -> dict | None:
    import httpx

    try:
        response = httpx.get(
            f"{server.url}/v1/health",
            headers={"Authorization": f"Bearer {server.token()}"},
            timeout=timeout_s,
            trust_env=False,  # the tunnel is on this machine: no proxy
        )
    except httpx.HTTPError:
        return None
    return response.json() if response.status_code == 200 else None


def _wait_healthy(server: Server, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        health = _health(server)
        if health is not None:
            return health
        if time.monotonic() > deadline:
            log = state_dir() / f"{server.name}.connect.log"
            tail = log.read_text()[-2000:] if log.exists() else ""
            raise ClusterError(
                f"the server does not answer at {server.url} after "
                f"{timeout_s:.0f}s:\n{tail}"
            )
        time.sleep(2)


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def down(server: Server) -> None:
    """Stop the connection and the job; delete the secret."""
    if _alive(server.connect_pid):
        os.kill(server.connect_pid, signal.SIGTERM)
    if server.kind == "slurm":
        _ssh(
            server.ssh,
            f"scancel {server.job} 2>/dev/null || true; rm -f "
            f"{shlex.quote(server.remote_dir)}/"
            f"{server.name}.token {shlex.quote(server.remote_dir)}/{server.name}.json",
        )
    else:
        for kind in ("job", "secret"):
            # Raises on a failed delete, before `forget`: the state stays, so
            # `down` can be run again.
            _kubectl(server.kubectl, "delete", kind, server.job, "--ignore-not-found")
    forget(server)


def _job_state(job: dict) -> str:
    """A Kubernetes Job's state in a word: queued, running, succeeded or failed."""
    status = job.get("status") or {}
    conditions = {
        c.get("type"): c
        for c in status.get("conditions") or []
        if c.get("status") == "True"
    }
    if "Failed" in conditions:
        return f"failed ({conditions['Failed'].get('reason', '')})".replace(" ()", "")
    if "Complete" in conditions:
        return "succeeded"
    if "Suspended" in conditions or job.get("spec", {}).get("suspend"):
        return "queued"
    return "running" if status.get("active") else "pending"


def status(server: Server) -> dict:
    """Whether the job runs, the connection is up and the server answers."""
    if server.kind == "slurm":
        state = _ssh(server.ssh, f"squeue -h -j {server.job} -o %T 2>/dev/null").strip()
    else:
        state = _job_state(
            json.loads(_kubectl(server.kubectl, "get", "job", server.job, "-o", "json"))
        )
    health = _health(server)
    return {
        "name": server.name,
        "kind": server.kind,
        "job": server.job,
        "job_state": state or "gone",
        "connected": _alive(server.connect_pid),
        "url": server.url,
        "health": health,
    }


# --- command line ------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autofit-cluster",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("up", help="start autofit-serve on a cluster and connect")
    kinds = up.add_subparsers(dest="kind", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--name",
            type=_name,
            help="a name of [a-z0-9-] (default: autofit-serve-XXXXXX)",
        )
        p.add_argument("--model", default="v3.5", help="tabpfn ModelVersion")
        p.add_argument("--gpus", type=int, default=1, help="0 runs on CPU")
        p.add_argument("--time", default="8:00:00", help="time limit, [D-]HH:MM:SS")
        p.add_argument(
            "--memory", default="64G" if p.prog.endswith("slurm") else "64Gi"
        )
        p.add_argument("--local-port", type=int, help="default: a free one")
        p.add_argument(
            "--timeout",
            type=float,
            default=DEFAULT_TIMEOUT_S,
            help="seconds to wait for the job to start listening",
        )

    slurm = kinds.add_parser("slurm", help="sbatch through an SSH login host")
    common(slurm)
    slurm.add_argument("--ssh", required=True, help="the login host, as ssh knows it")
    slurm.add_argument("--partition")
    slurm.add_argument("--account")
    slurm.add_argument(
        "--gpu-option",
        choices=("gres", "gpus"),
        default="gres",
        help="request GPUs as --gres=gpu:N (default) or --gpus=N",
    )
    slurm.add_argument("--cpus", type=int, default=8)
    slurm.add_argument(
        "--setup",
        action="append",
        help="a line that prepares the environment, e.g. 'conda activate X' "
        "(repeat for several)",
    )
    slurm.add_argument(
        "--apptainer", help="run autofit-serve in this image (.sif or docker://...)"
    )
    slurm.add_argument(
        "--sbatch-arg", action="append", help="one more sbatch option (repeat)"
    )

    kube = kinds.add_parser("kubernetes", help="a Job through kubectl (or --submit)")
    common(kube)
    kube.add_argument("--image", help="an image with autofit[open-weights]")
    kube.add_argument("--namespace")
    kube.add_argument("--gpu-resource", default="nvidia.com/gpu")
    kube.add_argument("--cpu", default="2", help="CPU request")
    kube.add_argument("--cpu-limit", help="CPU limit (default: the request)")
    kube.add_argument("--priority-class")
    kube.add_argument("--pull-secret", help="imagePullSecrets name")
    kube.add_argument(
        "--node-label",
        action="append",
        help="KEY=A,B: run on nodes with one of these values, preferring them in order",
    )
    kube.add_argument(
        "--exclude-node", action="append", help="a node to avoid (repeat)"
    )
    kube.add_argument(
        "--toleration", action="append", help="KEY[=VALUE]:EFFECT (repeat)"
    )
    kube.add_argument(
        "--tabpfn-secret",
        help="SECRET[:KEY] holding a TabPFN token, for the weights download",
    )
    kube.add_argument("--cache-pvc", help="a PVC to keep the weights between pods")
    kube.add_argument(
        "--submit",
        help="command that creates the Job from a manifest on stdin "
        "(default: kubectl create -f -)",
    )
    kube.add_argument("--manifest", help="a Job (JSON) to start instead of the default")
    kube.add_argument(
        "--render", action="store_true", help="print the Job as JSON and start nothing"
    )

    reconnect = sub.add_parser(
        "connect", help="wait for a started server again and connect to it"
    )
    reconnect.add_argument("name", nargs="?", help="default: the one started last")
    reconnect.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    for name, text in (
        ("env", "print the variables that point Autofit at a server"),
        ("status", "whether a server's job runs and it answers"),
        ("down", "stop a server's job and connection"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("name", nargs="?", help="default: the one started last")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point of `autofit-cluster`."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "up":
            server = up_slurm(args) if args.kind == "slurm" else up_kubernetes(args)
            if server is not None:
                print(
                    f"{server.name} answers at {server.url}. Point Autofit at it:\n"
                    f'  eval "$(autofit-cluster env {server.name})"',
                    file=sys.stderr,
                )
            return 0
        server = load(args.name)
        if args.command == "connect":
            connect(server, args.timeout)
            print(f"{server.name} answers at {server.url}", file=sys.stderr)
        elif args.command == "env":
            print(env_lines(server))
        elif args.command == "status":
            print(json.dumps(status(server), indent=2))
        else:
            down(server)
            print(f"stopped {server.name}", file=sys.stderr)
        return 0
    except (ClusterError, LookupError, ValueError) as e:
        print(f"autofit-cluster: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
