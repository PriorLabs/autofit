"""`autofit-cluster` builds jobs that fit any cluster, and keeps its servers."""

import argparse
import json
import stat
import threading
import time
from pathlib import Path

import pytest

from autofit import cluster, serve


def _kube_args(**overrides: object) -> argparse.Namespace:
    args = cluster._parser().parse_args(
        ["up", "kubernetes", "--image", "registry.example.org/autofit-serve:1"]
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_slurm_script_takes_the_clusters_own_settings() -> None:
    script = cluster.slurm_script(
        name="autofit-serve-abc",
        remote_dir="/home/me/.autofit/serve",
        model="v3.5",
        gpus=2,
        gpu_option="gpus",
        partition="a100",
        account="kiwi",
        time_limit="4:00:00",
        cpus=8,
        memory="64G",
        setup=["module load cuda", "conda activate autofit-serve"],
        apptainer=None,
    )
    lines = script.splitlines()
    assert "#SBATCH --gpus=2" in lines and "#SBATCH --partition=a100" in lines
    assert "#SBATCH --account=kiwi" in lines
    # The environment comes before strict mode, the token from its file.
    assert lines.index("conda activate autofit-serve") < lines.index(
        "set -euo pipefail"
    )
    assert "cat /home/me/.autofit/serve/autofit-serve-abc.token" in script
    assert (
        "--port 0 --address-file /home/me/.autofit/serve/autofit-serve-abc.json"
        in script
    )
    assert script.rstrip().endswith("--device cuda")


def test_slurm_script_on_cpu_and_in_apptainer() -> None:
    script = cluster.slurm_script(
        name="s",
        remote_dir="/d",
        model="v3.5",
        gpus=0,
        gpu_option="gres",
        partition=None,
        account=None,
        time_limit="1:00:00",
        cpus=2,
        memory="8G",
        setup=[],
        apptainer="docker://registry.example.org/autofit-serve:1",
    )
    assert "gres" not in script and "--partition" not in script
    image = "docker://registry.example.org/autofit-serve:1"
    assert f"exec apptainer exec {image} autofit-serve" in script
    assert "--nv" not in script and "--device cpu" in script


def test_kubernetes_job_defaults_are_a_plain_gpu_job() -> None:
    job = cluster.kubernetes_job(_kube_args(), "autofit-serve-abc")
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert job["kind"] == "Job" and job["spec"]["backoffLimit"] == 0
    assert pod["restartPolicy"] == "Never"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "1"
    # The time limit counts from when the server listens, not from submission.
    assert container["command"][-2:] == ["--stop-after", str(8 * 3600)]
    # A hard stop behind it, allowing for the wait for a node.
    assert job["spec"]["activeDeadlineSeconds"] == (
        8 * 3600 + cluster.DEFAULT_TIMEOUT_S + 600
    )
    token = next(e for e in container["env"] if e["name"] == "AUTOFIT_REMOTE_TOKEN")
    assert token["valueFrom"]["secretKeyRef"] == {
        "name": "autofit-serve-abc",
        "key": "token",
    }
    assert "affinity" not in pod and "priorityClassName" not in pod


def test_kubernetes_job_takes_scheduling_options() -> None:
    args = _kube_args(
        node_label=["gpu=h100,a100"],
        exclude_node=["node-7"],
        toleration=["gpu=shared:NoSchedule", "dedicated:NoExecute"],
        priority_class="normal",
        pull_secret="registry-auth",
        tabpfn_secret="tabpfn-token:TABPFN_TOKEN",
        cache_pvc="weights",
        namespace="team",
        gpu_resource="amd.com/gpu",
    )
    job = cluster.kubernetes_job(args, "n")
    pod = job["spec"]["template"]["spec"]
    affinity = pod["affinity"]["nodeAffinity"]
    required = affinity["requiredDuringSchedulingIgnoredDuringExecution"]
    terms = required["nodeSelectorTerms"][0]["matchExpressions"]
    assert terms[0] == {"key": "gpu", "operator": "In", "values": ["h100", "a100"]}
    assert terms[1]["operator"] == "NotIn" and terms[1]["values"] == ["node-7"]
    weights = [
        p["weight"] for p in affinity["preferredDuringSchedulingIgnoredDuringExecution"]
    ]
    assert weights == [100, 80]
    assert pod["tolerations"] == [
        {"key": "gpu", "effect": "NoSchedule", "operator": "Equal", "value": "shared"},
        {"key": "dedicated", "effect": "NoExecute", "operator": "Exists"},
    ]
    assert pod["priorityClassName"] == "normal"
    assert pod["imagePullSecrets"] == [{"name": "registry-auth"}]
    assert job["metadata"]["namespace"] == "team"
    container = pod["containers"][0]
    assert "amd.com/gpu" in container["resources"]["limits"]
    names = {e["name"] for e in container["env"]}
    assert {"TABPFN_TOKEN", "TABPFN_MODEL_CACHE_DIR"} <= names


def test_bad_options_are_refused() -> None:
    with pytest.raises(ValueError, match="KEY=VALUE"):
        cluster.kubernetes_job(_kube_args(node_label=["gpu"]), "n")
    with pytest.raises(ValueError, match="EFFECT"):
        cluster.kubernetes_job(_kube_args(toleration=["gpu"]), "n")


@pytest.mark.parametrize(
    ("limit", "seconds"),
    [
        ("90", 5400),
        ("1:30", 90),  # minutes:seconds, as sbatch reads it
        ("8:00:00", 28800),
        ("2-00:00:00", 172800),
        ("1-12", 129600),
        ("1-2:30", 95400),
    ],
)
def test_time_limits(limit: str, seconds: int) -> None:
    assert cluster._seconds(limit) == seconds


def test_servers_are_kept_with_a_private_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_CLUSTER_DIR", str(tmp_path / "cluster"))
    server = cluster.Server(
        name="a", kind="slurm", job="42", local_port=9001, ssh="hpc"
    )
    cluster.save(server, "s3cret")
    later = cluster.Server(name="b", kind="kubernetes", job="b", local_port=9002)
    cluster.save(later, "other")
    assert cluster.load().name == "b" and cluster.load("a").job == "42"
    token_file = tmp_path / "cluster" / "a.token"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    env = cluster.env_lines(cluster.load("a"))
    assert "AUTOFIT_REMOTE_URL=http://127.0.0.1:9001" in env
    assert "AUTOFIT_REMOTE_TOKEN=s3cret" in env and "AUTOFIT_BACKEND=remote" in env
    cluster.forget(server)
    with pytest.raises(LookupError):
        cluster.load("a")


def test_serve_picks_a_free_port_and_writes_its_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    address = tmp_path / "serve" / "x.json"
    started = threading.Event()

    def fake_serve_forever(self: serve._Server) -> None:
        started.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(serve._Server, "serve_forever", fake_serve_forever)
    serve.main(["--host", "127.0.0.1", "--port", "0", "--address-file", str(address)])
    assert started.is_set()
    written = json.loads(address.read_text())
    assert written["port"] > 0 and written["host"] and written["model"] == "v3.5"


@pytest.mark.parametrize("name", ["Upper", "a;rm -rf ~", "-x", "a_b", "x" * 54])
def test_names_that_reach_a_shell_are_refused(
    name: str, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit):
        cluster._parser().parse_args(["up", "slurm", "--ssh", "h", f"--name={name}"])
    assert "[a-z0-9-]" in capsys.readouterr().err


def test_down_keeps_the_state_when_kubernetes_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_CLUSTER_DIR", str(tmp_path))
    server = cluster.Server(name="k", kind="kubernetes", job="k", local_port=9003)
    cluster.save(server, "t")

    def refuse(*args: object, **kwargs: object) -> str:
        raise cluster.ClusterError("forbidden")

    monkeypatch.setattr(cluster, "_kubectl", refuse)
    with pytest.raises(cluster.ClusterError):
        cluster.down(server)
    assert cluster.load("k").job == "k"  # `down` can be run again


def test_serve_stops_after_its_time() -> None:
    started = time.monotonic()
    serve.main(["--host", "127.0.0.1", "--port", "0", "--stop-after", "0.3"])
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("kind", ["slurm", "kubernetes"])
def test_connect_replaces_the_old_connection(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOFIT_CLUSTER_DIR", str(tmp_path))
    server = cluster.Server(
        name="c", kind=kind, job="c", local_port=9004, ssh="hpc", connect_pid=111
    )
    cluster.save(server, "t")
    killed, started = [], []
    monkeypatch.setattr(cluster, "_alive", lambda pid: pid == 111)
    monkeypatch.setattr(cluster.os, "kill", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(
        cluster, "_wait_slurm_address", lambda s, t: {"host": "node7", "port": 4242}
    )
    monkeypatch.setattr(cluster, "_wait_pod_ready", lambda s, t: "c-pod")
    monkeypatch.setattr(
        cluster, "_start_detached", lambda cmd, name: started.append(cmd) or 222
    )
    monkeypatch.setattr(cluster, "_wait_healthy", lambda s, timeout_s: {})

    cluster.connect(cluster.load("c"), timeout_s=5)

    assert killed == [111] and cluster.load("c").connect_pid == 222
    expected = "127.0.0.1:9004:node7:4242" if kind == "slurm" else "9004:8765"
    assert expected in started[0]


def test_server_close_does_not_wait_for_a_stuck_fit() -> None:
    srv = serve._Server(("127.0.0.1", 0), model="v3.5", device="cpu", token=None)
    release = threading.Event()
    srv.gpu.submit(release.wait)
    started = time.monotonic()
    srv.server_close()
    assert time.monotonic() - started < 2
    release.set()
