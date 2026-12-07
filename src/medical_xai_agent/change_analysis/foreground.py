"""Retinal foreground extraction that excludes black CFP background."""

from __future__ import annotations

import cv2
import numpy as np

from .errors import M3ProcessingError


def _largest_or_center_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        raise M3ProcessingError("No retinal foreground component was found")
    height, width = mask.shape
    center_label = int(labels[height // 2, width // 2])
    label = (
        center_label
        if center_label
        else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    )
    selected = (labels == label).astype(np.uint8)
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(selected)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def retinal_foreground_mask(
    image: np.ndarray,
    *,
    near_black_threshold: int,
    closing_radius: int,
) -> np.ndarray:
    """Return the filled central retinal field for one uint8 RGB frame."""

    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise M3ProcessingError("Foreground extraction expects one uint8 RGB image")
    candidate = np.max(image, axis=2) > near_black_threshold
    if closing_radius > 0:
        size = closing_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        candidate = cv2.morphologyEx(
            candidate.astype(np.uint8), cv2.MORPH_CLOSE, kernel
        ).astype(bool)
    return _largest_or_center_component(candidate)


def consensus_foreground_mask(
    images: list[np.ndarray],
    *,
    near_black_threshold: int,
    closing_radius: int,
    erosion_radius: int,
    minimum_fraction: float,
) -> np.ndarray:
    """Intersect all frame masks so changing borders never enter normalization."""

    if len(images) < 2:
        raise M3ProcessingError("M3 requires at least two trajectory frames")
    masks = [
        retinal_foreground_mask(
            image,
            near_black_threshold=near_black_threshold,
            closing_radius=closing_radius,
        )
        for image in images
    ]
    consensus = np.logical_and.reduce(masks).astype(np.uint8)
    if erosion_radius > 0:
        size = erosion_radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        consensus = cv2.erode(consensus, kernel, iterations=1)
    fraction = float(consensus.mean())
    if fraction < minimum_fraction:
        raise M3ProcessingError(
            f"Common retinal foreground is too small: {fraction:.4f}"
        )
    return consensus.astype(bool)


__all__ = ["consensus_foreground_mask", "retinal_foreground_mask"]
