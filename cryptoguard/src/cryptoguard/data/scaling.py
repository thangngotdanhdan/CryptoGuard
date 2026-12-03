"""Train-only numerical feature standardization matching scikit-learn semantics.

Uses float64 accumulation and Chan-Golub-LeVeque constant-feature detection
without requiring scikit-learn at import time. See docs/methodology.md.
"""

from __future__ import annotations

import numpy as np

from cryptoguard.data.validation import _validate_bool_mask, _validate_feature_matrix

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _is_constant_feature(
    var: np.ndarray,
    mean: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Match scikit-learn's Chan-Golub-LeVeque constant/near-constant feature detector."""
    eps = np.finfo(np.float64).eps
    upper_bound = n_samples * eps * var + (n_samples * mean * eps) ** 2
    return var <= upper_bound


class TrainOnlyStandardScaler:
    """StandardScaler fitted strictly on training rows using float64 accumulation.

    Matches ``sklearn.preprocessing.StandardScaler`` mean, variance, and
    constant-feature handling (see docs/methodology.md).
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_samples_seen_: int | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        x: np.ndarray,
        fit_mask: np.ndarray | None = None,
    ) -> TrainOnlyStandardScaler:
        """Fit mean and std on training rows (all rows of ``x`` if ``fit_mask`` is ``None``)."""
        arr = _validate_feature_matrix(x)
        if fit_mask is not None:
            mask = _validate_bool_mask(fit_mask, expected_len=arr.shape[0], name="fit_mask")
            if not np.any(mask):
                raise ValueError("fit_mask must select at least one training sample")
            x_fit = arr[mask].astype(np.float64, copy=False)
        else:
            x_fit = arr.astype(np.float64, copy=False)

        n_samples = int(x_fit.shape[0])
        mean = np.mean(x_fit, axis=0)
        var = np.var(x_fit, axis=0, ddof=0)
        std = np.sqrt(var)

        # Match sklearn StandardScaler: detect exact and near-constant features using
        # Chan-Golub-LeVeque variance error bounds without an extra absolute std cutoff.
        constant_mask = _is_constant_feature(var, mean, n_samples)
        scale = np.where(constant_mask, 1.0, std)

        self.mean_ = mean
        self.var_ = var
        self.scale_ = scale
        self.n_samples_seen_ = n_samples
        self.n_features_in_ = int(arr.shape[1])
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize ``x`` using parameters fitted on training samples only."""
        if self.mean_ is None or self.scale_ is None or self.n_features_in_ is None:
            raise ValueError("TrainOnlyStandardScaler must be fitted before calling transform")

        arr = _validate_feature_matrix(x, allow_empty_rows=True)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {arr.shape[1]}")

        if arr.shape[0] == 0:
            return np.empty((0, self.n_features_in_), dtype=np.float32)

        scaled64 = (arr.astype(np.float64, copy=False) - self.mean_) / self.scale_
        if not np.isfinite(scaled64).all():
            raise ValueError("Scaled features contain NaN or infinite values")
        if np.any(np.abs(scaled64) > _FLOAT32_MAX):
            raise ValueError("Scaled features exceed float32 finite range")

        return np.array(scaled64, dtype=np.float32, copy=True, order="C")

    def fit_transform(
        self,
        x: np.ndarray,
        fit_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit on training samples and return standardized features."""
        return self.fit(x, fit_mask).transform(x)


__all__ = ["TrainOnlyStandardScaler"]
