"""Serialized synthetic execution and proposed production order. No real-data launch."""

import hashlib
from pathlib import Path

from m445_analysis import ARMS, SEEDS, diagnostics
from m445_fit import fit_fixture
from m445_state import Ledger, Monitor, gpu_lock


def matrix():
    return [
        {"arm": arm, "seed": seed, "stage": "A" if seed == 42 else "B", "id": f"{arm}-{seed}"}
        for seed in SEEDS
        for arm in ARMS
    ]


def eligible(verified, confirmation=False):
    ids = [r["id"] for r in matrix()]
    if list(verified) != ids[: len(verified)] or any(v is not True for v in verified.values()):
        raise ValueError("invalid receipts")
    if len(verified) >= 5 and not confirmation:
        return None
    return next(iter(ids[len(verified) :]), None)


def supervise_fixture(ctx, root, arm, seed, pin, resume=False, stop_after=None):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    key = next(x["id"] for x in matrix() if x["arm"] == arm and x["seed"] == seed)
    path = root / (key + ".pt")
    with gpu_lock(root / "worker.lock"):
        db = Ledger(root / "jobs.sqlite")
        try:
            db.claim(key, pin, resume)
            try:
                with Monitor("cpu") as meter:
                    state = fit_fixture(
                        ctx, arm, seed, path, pin, resume=resume, stop_after=stop_after
                    )
                if state is None:
                    db.transition(key, "running", "interrupted", pin)
                    return None
                receipt = {
                    "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "resources": meter.report(),
                    "summary": diagnostics(state),
                    "audit": state["audit"],
                }
            except BaseException:
                db.transition(key, "running", "interrupted", pin)
                raise
            db.transition(key, "running", "verified", pin)
            return receipt
        finally:
            db.db.close()
