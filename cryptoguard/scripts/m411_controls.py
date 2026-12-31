"""Array-only controls for snapshot-close address messages. No data loader or training."""

import numpy as np


def controls(gaps, degrees, step, seed):
    """Return R gains and P gaps for active addresses in stable ascending order.

    Zero denotes no prior history. Columns of degrees count current input and
    reverse-output incidences respectively. Random keys match the S4 stream.
    """
    g, d = np.asarray(gaps), np.asarray(degrees)
    if (
        seed not in (42, 123, 2024)
        or not isinstance(step, (int, np.integer))
        or not 1 <= step <= 34
        or g.ndim != 1
        or d.shape != (len(g), 2)
        or g.dtype.kind not in "iu"
        or d.dtype.kind not in "iu"
        or np.any((g < 0) | (g >= step))
        or np.any(d < 0)
        or np.any((d == 0).all(axis=1))
    ):
        raise ValueError(
            "Expected valid integer gaps, current degrees and a registered step and seed."
        )
    keys = np.random.Generator(np.random.PCG64([410, seed, step])).permutation(g.size)
    pos = np.flatnonzero(g > 0)
    a, b = d[pos].T
    recipients = pos[np.lexsort((pos, b, a))]
    donors = pos[np.lexsort((keys[pos], b, a))]
    shuffled = g.copy()
    shuffled[recipients] = g[donors]
    return np.where(g > 0, 1.5, 1.0), shuffled


def temporal_gain(gaps):
    """Observed or permuted gaps use the registered four-step half-life."""
    g = np.asarray(gaps)
    if g.dtype.kind not in "iu" or np.any((g < 0) | (g > 33)):
        raise ValueError("Gaps must be integers between 0 and 33.")
    return np.where(g > 0, 1 + np.exp2(-g.astype(float) / 4), 1.0)
