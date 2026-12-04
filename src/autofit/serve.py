"""`autofit-serve`: open-weights TabPFN on a GPU, for the `remote` backend.

Runs on the machine with the GPU (a SLURM job, a Kubernetes pod or any server)
and answers the experiments of Autofit sessions elsewhere, which set
`AUTOFIT_BACKEND=remote` and `AUTOFIT_REMOTE_URL` (`autofit.backend`). Deployment
examples are in `deploy/`.

    autofit-serve --port 8765 --model v3.5

Each `POST /v1/predict` carries the training rows, the rows to predict and the
model's settings (`autofit.core.open_models.pack`: float arrays in an `.npz`,
no pickled objects); the server fits TabPFN on them, predicts and keeps nothing.
Requests run one at a time per server, so one GPU holds one model at a time;
the others wait. `GET /v1/health` says the model and the device.

Every request must carry `Authorization: Bearer <AUTOFIT_REMOTE_TOKEN>`. Without
a token the server listens on 127.0.0.1 only (reach it through an SSH tunnel).
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from autofit.core import open_models

logger = logging.getLogger("autofit.serve")

# The largest request body accepted: a 10M-cell table and its predictions fit.
MAX_BODY_BYTES = 4 * 1024**3


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], *, model: str, device: str, token: str | None
    ):
        super().__init__(address, _Handler)
        self.model = model
        self.device = device
        self.token = token
        # Every model runs on this one long-lived thread, one at a time, so one
        # GPU holds one model. Run on the per-request handler threads instead,
        # each thread kept its own malloc arena and the server's memory grew by
        # about 0.85 GiB per request on Adult (48k rows) until the pod was killed.
        self.gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
        self.served = 0

    def server_close(self) -> None:
        super().server_close()
        # Not waiting: a fit that hangs must not keep the server from stopping.
        self.gpu.shutdown(wait=False, cancel_futures=True)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        logger.info("%s %s", self.address_string(), format % args)

    def _authorized(self) -> bool:
        if self.server.token is None:
            return True
        sent = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.token}"
        return hmac.compare_digest(sent.encode(), expected.encode())

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send(status, message.encode(), "text/plain; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            return self._error(HTTPStatus.UNAUTHORIZED, "token refused")
        if self.path != "/v1/health":
            return self._error(HTTPStatus.NOT_FOUND, "unknown path")
        body = json.dumps(
            {
                "model": self.server.model,
                "device": self.server.device,
                "protocol": open_models.PROTOCOL,
                "served": self.server.served,
            }
        ).encode()
        self._send(HTTPStatus.OK, body, "application/json")

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return self._error(HTTPStatus.UNAUTHORIZED, "token refused")
        if self.path != "/v1/predict":
            return self._error(HTTPStatus.NOT_FOUND, "unknown path")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY_BYTES:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "bad body size")
        try:
            meta, arrays = open_models.unpack(self.rfile.read(length))
            if meta.get("protocol") != open_models.PROTOCOL:
                raise ValueError(f"protocol {meta.get('protocol')!r} is not supported")
            out = self._predict(meta, arrays)
        except Exception as e:  # the client gets the error, the server goes on
            logger.exception("request failed")
            return self._error(HTTPStatus.BAD_REQUEST, f"{type(e).__name__}: {e}")
        self._send(
            HTTPStatus.OK, open_models.pack({}, out=out), "application/octet-stream"
        )

    def _predict(self, meta: dict, arrays: dict) -> np.ndarray:
        kind = meta["kind"]
        if kind not in (open_models.PROBA, *open_models.OUTPUT_TYPES):
            raise ValueError(f"unknown prediction kind {kind!r}")
        weights = {
            k: arrays[k] for k in ("sample_weight", "label_reliability") if k in arrays
        }
        X_train, X_test = arrays["X_train"], arrays["X_test"]
        waited = time.monotonic()

        def fit_predict() -> tuple[float, np.ndarray]:
            started = time.monotonic()
            model = open_models.fit_tabpfn(
                classifier=bool(meta["classifier"]),
                version=self.server.model,
                X=X_train,
                y=arrays["y_train"],
                categorical=[int(i) for i in meta.get("categorical") or []],
                params=dict(meta.get("params") or {}),
                weights=weights,
                device=self.server.device,
            )
            out = open_models.predict_tabpfn(model, X_test, kind)
            self.server.served += 1
            return started, out

        started, out = self.server.gpu.submit(fit_predict).result()
        logger.info(
            "request %d: fit %d x %d, predict %d rows, %s; waited %.1fs, ran %.1fs",
            self.server.served,
            *X_train.shape,
            len(X_test),
            kind,
            started - waited,
            time.monotonic() - started,
        )
        return out


def _write_address(path: str, port: int, model: str, device: str) -> None:
    """Where this server listens, as `autofit-cluster` reads it (written whole)."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    address = {
        "host": socket.gethostname(),
        "port": port,
        "pid": os.getpid(),
        "model": model,
        "device": device,
    }
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(address))
    os.replace(temporary, target)


def _check_device(device: str) -> None:
    """Run one operation on `device`, so an unsupported GPU fails at start.

    A GPU this PyTorch has no kernels for (an old one, say) would otherwise fail
    only on the first request.
    """
    if device == "cpu":
        return
    import torch

    if device == "auto":
        if not torch.cuda.is_available():
            return
        device = "cuda"
    (torch.ones(1, device=device) + 1).cpu()


def main(argv: list[str] | None = None) -> None:
    """Run the server until interrupted."""
    parser = argparse.ArgumentParser(prog="autofit-serve", description=__doc__)
    parser.add_argument("--host", help="default: 0.0.0.0 with a token, else 127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="0 picks a free port (see --address-file)",
    )
    parser.add_argument(
        "--address-file",
        help="write the host and port the server listens on to this JSON file, "
        "for `autofit-cluster` to connect",
    )
    parser.add_argument(
        "--stop-after",
        type=float,
        help="stop, and exit cleanly, this many seconds after it starts listening",
    )
    parser.add_argument("--model", default="v3.5", help="tabpfn ModelVersion")
    parser.add_argument("--device", default="auto", help="cuda, cpu, mps or auto")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    token = os.environ.get("AUTOFIT_REMOTE_TOKEN", "").strip() or None
    host = args.host or ("0.0.0.0" if token else "127.0.0.1")
    if token is None and host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("set AUTOFIT_REMOTE_TOKEN to listen beyond this machine")

    from tabpfn.constants import ModelVersion

    ModelVersion(args.model)  # an unknown version fails here, not per request
    _check_device(args.device)
    server = _Server(
        (host, args.port), model=args.model, device=args.device, token=token
    )
    port = server.server_address[1]
    if args.address_file:
        _write_address(args.address_file, port, args.model, args.device)
    logger.info(
        "autofit-serve: TabPFN %s on %s at http://%s:%d (token %s)",
        args.model,
        args.device,
        host,
        port,
        "required" if token else "off",
    )
    if args.stop_after:
        stop = threading.Timer(args.stop_after, server.shutdown)
        stop.daemon = True
        stop.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
