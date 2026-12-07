"""Unit tests for deterministic M3 image operations."""

from __future__ import annotations

import cv2
import numpy as np

from medical_xai_agent.change_analysis.difference import (
    adjacent_difference_maps,
    consistency_map,
)
from medical_xai_agent.change_analysis.foreground import consensus_foreground_mask
from medical_xai_agent.change_analysis.normalization import robust_normalize_trajectory
from medical_xai_agent.change_analysis.regions import extract_regions


def retinal_image(size: int = 96, level: int = 100) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]
    circle = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size * 0.42) ** 2
    gradient = np.clip(level + (xx - size / 2) * 0.5, 20, 230).astype(np.uint8)
    image[circle] = np.stack([gradient, gradient, gradient], axis=2)[circle]
    return image


def test_consensus_foreground_excludes_black_background():
    first = retinal_image()
    second = retinal_image(level=120)
    second[:4] = 0
    mask = consensus_foreground_mask(
        [first, second],
        near_black_threshold=8,
        closing_radius=1,
        erosion_radius=1,
        minimum_fraction=0.2,
    )
    assert mask.dtype == np.bool_
    assert mask[48, 48]
    assert not mask[0, 0]
    assert 0.4 < mask.mean() < 0.7


def test_robust_normalization_reduces_exposure_offset_inside_roi():
    first = retinal_image(level=90)
    second = retinal_image(level=140)
    mask = consensus_foreground_mask(
        [first, second],
        near_black_threshold=8,
        closing_radius=1,
        erosion_radius=1,
        minimum_fraction=0.2,
    )
    normalized, _ = robust_normalize_trajectory(
        [first, second],
        mask,
        lower_percentile=1,
        upper_percentile=99,
        epsilon=1e-6,
    )
    assert float(np.mean(np.abs(normalized[1][mask] - normalized[0][mask]))) < 0.01
    assert np.all(normalized[0][~mask] == 0)


def test_adjacent_differences_support_n2_and_unequal_age_intervals():
    mask = np.ones((8, 8), dtype=bool)
    images = [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.full((8, 8, 3), 0.1, dtype=np.float32),
        np.full((8, 8, 3), 0.3, dtype=np.float32),
    ]
    differences = adjacent_difference_maps(images, [45, 50, 60], mask)
    assert len(adjacent_difference_maps(images[:2], [45, 50], mask)) == 1
    assert np.allclose(differences[0], 0.02)
    assert np.allclose(differences[1], 0.02)


def test_consistency_is_fraction_of_significant_adjacent_steps():
    mask = np.ones((2, 2), dtype=bool)
    differences = [
        np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    ]
    result, thresholds = consistency_map(
        differences,
        mask,
        mode="absolute",
        configured=0.5,
        absolute_floor=0.0,
    )
    assert thresholds == [0.5] * 4
    assert result[0, 0] == 1.0
    assert result[1, 0] == 0.25


def test_component_filter_keeps_low_area_elongated_structure():
    mask = np.zeros((80, 80), dtype=bool)
    cv2.line(mask.view(np.uint8), (10, 40), (50, 40), 1, thickness=1)
    heatmap = mask.astype(np.float32)
    candidates = extract_regions(
        mask,
        heatmap,
        heatmap,
        min_area=100,
        min_major_axis_length=12,
        elongation_threshold=4,
        crop_expand_ratio=2,
        crop_minimum_size=32,
        crop_square=True,
    )
    assert len(candidates) == 1
    assert candidates[0].area < 100
    assert candidates[0].elongation >= 4
    x0, y0, x1, y1 = candidates[0].crop_bbox
    assert x1 - x0 == y1 - y0
