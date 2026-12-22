"""Independent checks for the post-training utilities. Synthetic inputs only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m441_pairs import CODES, SEEDS, paired
from verify_m441 import score


def sample():
    return pd.DataFrame(
        [(c, s, 0.1 * i) for i, c in enumerate(CODES) for s in SEEDS],
        columns=["code", "seed", "ap"],
    )


def test_delta_direction_pairing_ties_and_sample_sd():
    table = sample()
    table.loc[table.code == "t1", "ap"] = [0, 0.2, 0.4]
    pairs = paired(table.sample(frac=1, random_state=1))
    assert len(pairs) == 8
    assert list(pairs.iloc[0][["d42", "d123", "d2024"]]) == pytest.approx([0, 0.2, 0.4])
    assert pairs.iloc[0].sd_delta == pytest.approx(0.2)
    assert pairs.iloc[0].wins == 2
    assert pairs.iloc[3].mean_delta == pytest.approx(-0.1)


@pytest.mark.parametrize("case", ["missing", "duplicate", "nan", "seed", "infinite"])
def test_incomplete_or_invalid_matrix(case):
    df = sample()
    if case == "missing":
        df = df.iloc[:-1]
    if case == "duplicate":
        df.loc[0] = df.loc[1]
    if case == "seed":
        df.loc[0, "seed"] = 999
    if case in ("nan", "infinite"):
        df.loc[0, "ap"] = np.nan if case == "nan" else np.inf
    with pytest.raises(ValueError):
        paired(df)


def test_f1_threshold_tie():
    # At rank 1 and 4 F1 = 2/3. Highest score wins.
    y = np.array([1, 0, 0, 1])
    p = np.array([0.8, 0.6, 0.6, 0.1])
    m = score(y, p)
    assert m["threshold_opt"] == 0.8
    assert m["f1_opt"] == pytest.approx(2 / 3)
    assert m["f1_05"] == pytest.approx(0.4)
