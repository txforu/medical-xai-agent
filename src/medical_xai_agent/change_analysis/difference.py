"""Adjacent trajectory differences, robust map scaling and consistency."""

from __future__ import annotations

import numpy as np

from .errors import M3ConfigurationError, M3ProcessingError


def adjacent_difference_maps(
    images: list[np.ndarray], ages: list[float], mask: np.ndarray
) -> list[np.ndarray]:
    if len(images) != len(ages) or len(images) < 2:
        raise M3ProcessingError(
            "Images and ages must describe the same N>=2 trajectory"
        )
    maps = []
    for left, right, left_age, right_age in zip(
        images[:-1], images[1:], ages[:-1], ages[1:], strict=True
    ):
        delta = abs(right_age - left_age)
        if delta <= 0:
            raise M3ProcessingError("Adjacent trajectory ages must be distinct")
        difference = np.mean(np.abs(right - left), axis=2) / delta
        difference[~mask] = 0.0
        maps.append(difference.astype(np.float32))
    return maps


def endpoint_difference_map(
    images: list[np.ndarray], ages: list[float], mask: np.ndarray
) -> np.ndarray:
    delta = abs(ages[-1] - ages[0])
    if delta <= 0:
        raise M3ProcessingError("Trajectory endpoint ages must be distinct")
    result = np.mean(np.abs(images[-1] - images[0]), axis=2) / delta
    result[~mask] = 0.0
    return result.astype(np.float32)


def robust_scale_map(
    value: np.ndarray,
    mask: np.ndarray,
    *,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[np.ndarray, float, float]:
    low, high = (
        float(x)
        for x in np.percentile(value[mask], [lower_percentile, upper_percentile])
    )
    if high <= low:
        normalized = np.zeros_like(value, dtype=np.float32)
    else:
        normalized = np.clip((value - low) / (high - low), 0.0, 1.0).astype(np.float32)
    normalized[~mask] = 0.0
    return normalized, low, high


def resolve_threshold(
    value: np.ndarray,
    mask: np.ndarray,
    *,
    mode: str,
    configured: float,
    absolute_floor: float = 0.0,
) -> float:
    if mode == "percentile":
        if not 0.0 <= configured <= 100.0:
            raise M3ConfigurationError("Percentile threshold must be in [0, 100]")
        return max(float(np.percentile(value[mask], configured)), absolute_floor)
    if mode == "absolute":
        if configured < 0.0:
            raise M3ConfigurationError("Absolute threshold must be non-negative")
        return float(configured)
    raise M3ConfigurationError(f"Unsupported threshold mode: {mode}")


def consistency_map(
    differences: list[np.ndarray],
    mask: np.ndarray,
    *,
    mode: str,
    configured: float,
    absolute_floor: float,
) -> tuple[np.ndarray, list[float]]:
    thresholds = [
        resolve_threshold(
            difference,
            mask,
            mode=mode,
            configured=configured,
            absolute_floor=absolute_floor,
        )
        for difference in differences
    ]
    votes = np.stack(
        [
            difference >= threshold
            for difference, threshold in zip(differences, thresholds, strict=True)
        ]
    )
    result = votes.mean(axis=0, dtype=np.float32)
    result[~mask] = 0.0
    return result.astype(np.float32), thresholds


__all__ = [
    "adjacent_difference_maps",
    "consistency_map",
    "endpoint_difference_map",
    "resolve_threshold",
    "robust_scale_map",
]
