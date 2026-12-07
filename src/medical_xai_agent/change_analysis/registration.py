"""Conservative translation-only registration quality measurements."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TranslationEstimate:
    dx: float
    dy: float
    response: float


def estimate_translations(
    images: list[np.ndarray], mask: np.ndarray
) -> list[TranslationEstimate]:
    """Estimate frame translation relative to baseline without warping pixels."""

    window = mask.astype(np.float32)
    baseline = cv2.cvtColor(images[0], cv2.COLOR_RGB2GRAY).astype(np.float32) * window
    estimates = [TranslationEstimate(dx=0.0, dy=0.0, response=1.0)]
    for image in images[1:]:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) * window
        (dx, dy), response = cv2.phaseCorrelate(baseline, gray, window)
        estimates.append(
            TranslationEstimate(dx=float(dx), dy=float(dy), response=float(response))
        )
    return estimates


__all__ = ["TranslationEstimate", "estimate_translations"]
