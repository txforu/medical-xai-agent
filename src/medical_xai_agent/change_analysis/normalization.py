"""Robust per-channel normalization inside the common retinal ROI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import M3ProcessingError


@dataclass(frozen=True)
class RobustStats:
    median: tuple[float, float, float]
    iqr: tuple[float, float, float]


def _stats(image: np.ndarray, mask: np.ndarray) -> RobustStats:
    pixels = image[mask]
    if len(pixels) < 16:
        raise M3ProcessingError("Retinal ROI contains too few pixels")
    median = np.median(pixels, axis=0)
    q25, q75 = np.percentile(pixels, [25.0, 75.0], axis=0)
    return RobustStats(
        tuple(float(x) for x in median), tuple(float(x) for x in q75 - q25)
    )


def robust_normalize_trajectory(
    images: list[np.ndarray],
    mask: np.ndarray,
    *,
    lower_percentile: float,
    upper_percentile: float,
    epsilon: float,
) -> tuple[list[np.ndarray], list[tuple[RobustStats, RobustStats]]]:
    """Winsorize and median/IQR-match every frame to the reconstruction."""

    prepared: list[np.ndarray] = []
    before: list[RobustStats] = []
    for image in images:
        value = image.astype(np.float32) / 255.0
        pixels = value[mask]
        low, high = np.percentile(pixels, [lower_percentile, upper_percentile], axis=0)
        clipped = np.clip(value, low, high)
        prepared.append(clipped.astype(np.float32))
        before.append(_stats(clipped, mask))

    reference = before[0]
    ref_median = np.asarray(reference.median, dtype=np.float32)
    ref_iqr = np.maximum(np.asarray(reference.iqr, dtype=np.float32), epsilon)
    normalized: list[np.ndarray] = []
    pairs: list[tuple[RobustStats, RobustStats]] = []
    for image, source_stats in zip(prepared, before, strict=True):
        source_median = np.asarray(source_stats.median, dtype=np.float32)
        source_iqr = np.maximum(np.asarray(source_stats.iqr, dtype=np.float32), epsilon)
        matched = (image - source_median) / source_iqr * ref_iqr + ref_median
        matched = np.clip(matched, 0.0, 1.0).astype(np.float32)
        matched[~mask] = 0.0
        after_stats = _stats(matched, mask)
        normalized.append(matched)
        pairs.append((source_stats, after_stats))
    return normalized, pairs


__all__ = ["RobustStats", "robust_normalize_trajectory"]
