"""Fine-mask morphology, vessel-aware components and contextual crop boxes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RegionCandidate:
    mask: np.ndarray
    change_bbox: tuple[int, int, int, int]
    crop_bbox: tuple[int, int, int, int]
    area: int
    centroid: tuple[float, float]
    major_axis_length: float
    minor_axis_length: float
    elongation: float
    mean_change_score: float
    max_change_score: float
    trajectory_consistency: float


def conservative_morphology(
    mask: np.ndarray, *, opening_radius: int, closing_radius: int
) -> np.ndarray:
    value = mask.astype(np.uint8)
    for operation, radius in (
        (cv2.MORPH_OPEN, opening_radius),
        (cv2.MORPH_CLOSE, closing_radius),
    ):
        if radius > 0:
            size = radius * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            value = cv2.morphologyEx(value, operation, kernel)
    return value.astype(bool)


def expanded_crop_bbox(
    change_bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    *,
    expand_ratio: float,
    minimum_size: int,
    square: bool,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = change_bbox
    height, width = image_shape
    target_width = max(math.ceil((x1 - x0) * expand_ratio), minimum_size)
    target_height = max(math.ceil((y1 - y0) * expand_ratio), minimum_size)
    if square:
        target_width = target_height = max(target_width, target_height)
    target_width = min(target_width, width)
    target_height = min(target_height, height)
    center_x = (x0 + x1) / 2.0
    center_y = (y0 + y1) / 2.0
    crop_x0 = max(0, min(round(center_x - target_width / 2), width - target_width))
    crop_y0 = max(0, min(round(center_y - target_height / 2), height - target_height))
    return crop_x0, crop_y0, crop_x0 + target_width, crop_y0 + target_height


def _axes(coordinates: np.ndarray) -> tuple[float, float, float]:
    if len(coordinates) < 2:
        return 0.0, 0.0, 1.0
    covariance = np.cov(coordinates.astype(np.float64), rowvar=False)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    minor = float(4.0 * math.sqrt(eigenvalues[0]))
    major = float(4.0 * math.sqrt(eigenvalues[-1]))
    elongation = max(1.0, major / max(minor, 0.25))
    return major, minor, elongation


def extract_regions(
    mask: np.ndarray,
    heatmap: np.ndarray,
    consistency: np.ndarray,
    *,
    min_area: int,
    min_major_axis_length: float,
    elongation_threshold: float,
    crop_expand_ratio: float,
    crop_minimum_size: int,
    crop_square: bool,
) -> list[RegionCandidate]:
    """Keep components by area OR sufficiently long elongated morphology."""

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    candidates = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        ys, xs = np.where(labels == label)
        coordinates = np.column_stack((xs, ys))
        major, minor, elongation = _axes(coordinates)
        if area < min_area and not (
            major >= min_major_axis_length and elongation >= elongation_threshold
        ):
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        change_bbox = (x, y, x + width, y + height)
        region_mask = labels == label
        candidates.append(
            RegionCandidate(
                mask=region_mask,
                change_bbox=change_bbox,
                crop_bbox=expanded_crop_bbox(
                    change_bbox,
                    mask.shape,
                    expand_ratio=crop_expand_ratio,
                    minimum_size=crop_minimum_size,
                    square=crop_square,
                ),
                area=area,
                centroid=(float(centroids[label, 0]), float(centroids[label, 1])),
                major_axis_length=major,
                minor_axis_length=minor,
                elongation=elongation,
                mean_change_score=float(heatmap[region_mask].mean()),
                max_change_score=float(heatmap[region_mask].max()),
                trajectory_consistency=float(consistency[region_mask].mean()),
            )
        )
    return sorted(
        candidates,
        key=lambda item: (-item.mean_change_score, -item.area, item.change_bbox),
    )


__all__ = [
    "RegionCandidate",
    "conservative_morphology",
    "expanded_crop_bbox",
    "extract_regions",
]
