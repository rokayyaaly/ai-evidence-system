"""Shared loader for the optional trained models (ONNX, run with OpenCV's cv2.dnn).

Each model is a pair of files in models/: <name>.onnx (the network) and <name>.json (its
settings and measured accuracy). Like the AI image detector, a model can instead be
downloaded on first use from a URL given in an environment variable, which keeps it out of
the deployment bundle. When a model is missing, its check is simply skipped.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("evidence")
ROOT = Path(__file__).resolve().parents[2]


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "veritrace"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def weight_for_accuracy(acc: float | None, full: float = 0.7) -> float:
    """A weak model must not drive the verdict: its weight follows its measured accuracy."""
    if acc is None or acc >= 0.85:
        return full
    if acc >= 0.75:
        return min(full, 0.5)
    return 0.0


class OnnxModel:
    def __init__(self, filename: str, path_env: str, url_env: str, defaults: dict):
        self.filename = filename
        self.path_env = path_env
        self.url_env = url_env
        self.defaults = defaults
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()  # a cv2.dnn network runs one input at a time
        self.reset()

    def reset(self) -> None:
        self.loaded = False
        self.net = None
        self.meta: dict | None = None
        self.error: str | None = None

    def _locate(self) -> tuple[Path | None, Path | None]:
        path = Path(os.getenv(self.path_env, str(ROOT / "models" / f"{self.filename}.onnx")))
        if path.exists():
            return path, path.with_suffix(".json")
        url = os.getenv(self.url_env, "").strip()
        if not url:
            return None, None
        cache = Path(tempfile.gettempdir()) / "veritrace-models"
        cache.mkdir(parents=True, exist_ok=True)
        onnx_path, meta_path = cache / f"{self.filename}.onnx", cache / f"{self.filename}.json"
        if not onnx_path.exists():
            log.info("downloading %s from %s", self.filename, url)
            _download(url, onnx_path)
        if not meta_path.exists() and url.endswith(".onnx"):
            try:
                _download(url[: -len(".onnx")] + ".json", meta_path)
            except Exception:
                log.warning("no settings file next to %s", url)
        return onnx_path, meta_path

    def load(self):
        if self.loaded:
            return self.net, self.meta
        with self._lock:
            if self.loaded:
                return self.net, self.meta
            try:
                onnx_path, meta_path = self._locate()
                if onnx_path is not None:
                    net = cv2.dnn.readNetFromONNX(str(onnx_path))
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                    meta = {}
                    if meta_path is not None and meta_path.exists():
                        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                    self.net, self.meta = net, {**self.defaults, **meta}
            except Exception as e:
                log.exception("%s could not be loaded", self.filename)
                self.error = str(e)
            self.loaded = True
        return self.net, self.meta

    def status(self) -> dict:
        net, meta = self.load()
        if net is None:
            return {"installed": False, "error": self.error}
        return {
            "installed": True,
            "name": meta.get("name"),
            "version": meta.get("version"),
            "test_accuracy": meta.get("metrics", {}).get("accuracy"),
        }

    def run(self, x: np.ndarray) -> np.ndarray:
        """Run one input of shape (1, ...) and return the raw output."""
        net, _ = self.load()
        with self._run_lock:
            net.setInput(np.ascontiguousarray(x, dtype=np.float32))
            return np.asarray(net.forward(), dtype=np.float32)
