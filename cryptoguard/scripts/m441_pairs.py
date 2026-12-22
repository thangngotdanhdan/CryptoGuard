import numpy as np
import pandas as pd

CODES = ("t0", "t1", "t2", "t2c", "a0", "a1", "a1c", "a2")
SEEDS = (42, 123, 2024)
PAIRS = (
    ("t1", "t0"),
    ("t2", "t0"),
    ("t2", "t1"),
    ("t2", "t2c"),
    ("a1", "a0"),
    ("a2", "a0"),
    ("a2", "a1"),
    ("a1", "a1c"),
)
EXPECTED = {(c, s) for c in CODES for s in SEEDS}
COLS = ["left", "right", "d42", "d123", "d2024", "mean_delta", "sd_delta", "wins"]


def paired(results: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(results, pd.DataFrame) or not {"code", "seed", "ap"}.issubset(
        results.columns
    ):
        raise ValueError("results must be a DataFrame with columns code, seed, ap")
    if len(results) != 24:
        raise ValueError("results must have exactly 24 rows")
    ap_map = {}
    for code, seed, ap in zip(results["code"], results["seed"], results["ap"], strict=True):
        if not isinstance(code, str):
            raise TypeError("code must be a string")
        if not (isinstance(seed, (int, np.integer)) and not isinstance(seed, (bool, np.bool_))):
            raise TypeError("seed must be an integer")
        if not (
            isinstance(ap, (int, float, np.integer, np.floating))
            and not isinstance(ap, (bool, np.bool_))
        ):
            raise TypeError("ap must be a real number")
        val = float(ap)
        if not (np.isfinite(val) and 0.0 <= val <= 1.0):
            raise ValueError("ap must be finite and in [0, 1]")
        ap_map[(code, int(seed))] = val
    if set(ap_map) != EXPECTED:
        raise ValueError("results must contain the 24 unique (code, seed) rows")
    rows = []
    for left, right in PAIRS:
        d = np.array([ap_map[(left, s)] - ap_map[(right, s)] for s in SEEDS], dtype=float)
        rows.append(
            (
                left,
                right,
                d[0],
                d[1],
                d[2],
                float(d.mean()),
                float(d.std(ddof=1)),
                int((d > 0.0).sum()),
            )
        )
    return pd.DataFrame(rows, columns=COLS)
