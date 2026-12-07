"""Debug-only deterministic visualizations for M3 evidence."""

from __future__ import annotations

import cv2
import numpy as np


def grayscale_preview(value: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(value, 0.0, 1.0) * 255.0).astype(np.uint8)


def heatmap_overlay(
    image: np.ndarray, normalized: np.ndarray, foreground: np.ndarray
) -> np.ndarray:
    heat_bgr = cv2.applyColorMap(grayscale_preview(normalized), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = image.copy()
    blended[foreground] = np.rint(
        0.55 * image[foreground].astype(np.float32)
        + 0.45 * heat_rgb[foreground].astype(np.float32)
    ).astype(np.uint8)
    return blended


def contour_overlay(image: np.ndarray, region_masks: list[np.ndarray]) -> np.ndarray:
    result = image.copy()
    for index, mask in enumerate(region_masks, start=1):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        color = (255, int((index * 83) % 256), 0)
        cv2.drawContours(result, contours, -1, color, thickness=1)
    return result


def single_region_contour(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return contour_overlay(image, [mask])


__all__ = [
    "contour_overlay",
    "grayscale_preview",
    "heatmap_overlay",
    "single_region_contour",
]
