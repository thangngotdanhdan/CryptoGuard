"""Local serialized execution and integrity-checked continuation."""

import hashlib
import io
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
import torch
from rgcn_v2_core import capture_rng, restore_rng


@contextmanager
def gpu_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,pin TEXT NOT NULL,status TEXT NOT NULL)"
        )

    def claim(self, run, pin, resume=False):
        with self.db:
            if resume:
                self.transition(run, "interrupted", "running", pin)
            else:
                self.db.execute("INSERT INTO runs VALUES(?,?,'running')", (run, pin))

    def transition(self, run, old, new, pin):
        with self.db:
            if (
                self.db.execute(
                    "UPDATE runs SET status=? WHERE id=? AND status=? AND pin=?",
                    (new, run, old, pin),
                ).rowcount
                != 1
            ):
                raise ValueError("invalid transition")


def save(path, model, optimizer, progress, fingerprint):
    rng = capture_rng()
    n = rng["numpy"]
    rng["numpy"] = (n[0], torch.tensor(n[1].astype("int64")), *n[2:])
    buf = io.BytesIO()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": rng,
            "progress": progress,
            "pin": fingerprint,
        },
        buf,
    )
    data = buf.getvalue()
    digest = hashlib.sha256(data).digest()
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
        f.write(digest + data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    return digest.hex()


def restore(path, model, optimizer, fingerprint):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError("checkpoint corruption")
    d = torch.load(io.BytesIO(raw[32:]), weights_only=True, map_location="cpu")
    if d["pin"] != fingerprint:
        raise ValueError("checkpoint scope")
    model.load_state_dict(d["model"], strict=True)
    optimizer.load_state_dict(d["optimizer"])
    n = d["rng"]["numpy"]
    d["rng"]["numpy"] = (n[0], n[1].numpy().astype("uint32"), *n[2:])
    restore_rng(d["rng"])
    return d["progress"]


class Monitor:
    def __init__(self, device):
        self.device = torch.device(device)
        self.stop = threading.Event()
        self.rss = 0

    def sample(self):
        proc = psutil.Process()
        while True:
            self.rss = max(self.rss, proc.memory_info().rss)
            if self.stop.wait(0.05):
                break

    def __enter__(self):
        self.start = time.perf_counter()
        self.worker = threading.Thread(target=self.sample, daemon=True)
        if self.device.type == "cuda":
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()
        self.seconds = time.perf_counter() - self.start

    def report(self):
        gpu = self.device.type == "cuda"
        return {
            "seconds": self.seconds,
            "cpu_mib": self.rss / 2**20,
            "allocated_mib": torch.cuda.max_memory_allocated(self.device) / 2**20 if gpu else 0,
            "reserved_mib": torch.cuda.max_memory_reserved(self.device) / 2**20 if gpu else 0,
        }
