"""MatSAM structure-aware point grids ported to SAM2.

The public MatSAM code fixes the Canny/OTSU preprocessing and regular-grid
parameters.  The paper additionally specifies 3-pixel ROI/grid suppression,
three crop layers, 0.5 overlap, and denser edge prompts, but does not release
the edge-point geometry.  ``edge_dense_grid`` therefore makes that one
explicit reproduction assumption: insert perimeter points at half the native
grid spacing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatSAMPromptConfig:
    method: str = "canny"
    crop_layers: int = 2
    grid_downscale: int = 3
    points_per_side: int = 32
    dedup_distance_px: float = 3.0
    canny_low: int = 80
    canny_high: int = 130
    min_edge_component: int = 15
    dilation_size: int = 5
    edge_densification: bool = True
    preserve_upstream_coordinate_normalization: bool = False


def regular_grid(n_per_side: int) -> np.ndarray:
    """Return the centered normalized grid used by SAM/MatSAM."""
    if n_per_side < 1:
        raise ValueError("n_per_side must be positive")
    offset = 1.0 / (2 * n_per_side)
    axis = np.linspace(offset, 1.0 - offset, n_per_side, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def edge_dense_grid(n_per_side: int) -> np.ndarray:
    """Add perimeter samples halfway between native grid samples.

    This operationalizes the paper's unreleased ``Edge(I, Pointsgrid)`` step.
    Points lie half a native grid interval from the image/crop boundary and
    are interleaved at half the regular spacing.
    """
    if n_per_side < 1:
        raise ValueError("n_per_side must be positive")
    inset = 1.0 / (2 * n_per_side)
    axis = np.linspace(inset / 2, 1.0 - inset / 2, 2 * n_per_side, dtype=np.float32)
    top = np.column_stack((axis, np.full_like(axis, inset / 2)))
    bottom = np.column_stack((axis, np.full_like(axis, 1.0 - inset / 2)))
    side_axis = axis[1:-1]
    left = np.column_stack((np.full_like(side_axis, inset / 2), side_axis))
    right = np.column_stack((np.full_like(side_axis, 1.0 - inset / 2), side_axis))
    return np.concatenate((top, bottom, left, right), axis=0)


def _remove_small_components(binary: np.ndarray, min_size: int) -> np.ndarray:
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(binary.shape, dtype=np.uint8)
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) >= min_size:
            keep[labels == component] = 255
    return keep


def roi_centroids(image: np.ndarray, config: MatSAMPromptConfig) -> np.ndarray:
    """Reproduce public MatSAM Canny/OTSU contour centroid extraction."""
    import cv2

    image = np.asarray(image, dtype=np.uint8)
    method = config.method.lower()
    if method == "canny":
        segmented = cv2.Canny(image, config.canny_low, config.canny_high)
        segmented = _remove_small_components(segmented > 0, config.min_edge_component)
        kernel = np.ones((config.dilation_size, config.dilation_size), dtype=np.uint8)
        segmented = cv2.dilate(segmented, kernel)
    elif method == "otsu":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, segmented = cv2.threshold(blurred, 50, 225, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError("method must be 'canny' or 'otsu'")
    contours, _ = cv2.findContours(segmented, cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)
    height, width = image.shape[:2]
    points = []
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            x = moments["m10"] / moments["m00"]
            y = moments["m01"] / moments["m00"]
            if config.preserve_upstream_coordinate_normalization:
                # The released MatSAM PromptGenerator divides x by image
                # height and y by image width. Preserve this for exact
                # backend comparisons, including its behavior on UHCS.
                points.append((x / height, y / width))
            else:
                points.append((x / width, y / height))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def suppress_grid_near_roi(
    grid: np.ndarray,
    roi: np.ndarray,
    image_shape: tuple[int, int],
    threshold_px: float,
) -> np.ndarray:
    """Remove grid points within the paper's fixed pixel threshold of ROI points."""
    grid = np.asarray(grid, dtype=np.float32).reshape(-1, 2)
    roi = np.asarray(roi, dtype=np.float32).reshape(-1, 2)
    if not len(grid) or not len(roi):
        return grid
    height, width = image_shape
    scale = np.asarray((width, height), dtype=np.float32)
    # Chunking avoids an unbounded grid-by-ROI allocation on dense images.
    keep = np.ones(len(grid), dtype=bool)
    for start in range(0, len(grid), 1024):
        delta = (grid[start : start + 1024, None] - roi[None]) * scale
        keep[start : start + 1024] = np.all(np.sum(delta * delta, axis=2) >= threshold_px**2, axis=1)
    return grid[keep]


def build_matsam_point_grids(
    image: np.ndarray,
    config: MatSAMPromptConfig = MatSAMPromptConfig(),
) -> tuple[list[np.ndarray], dict]:
    """Build one normalized point set for every SAM2 crop layer."""
    roi = roi_centroids(image, config)
    layers: list[np.ndarray] = []
    layer_stats = []
    for layer in range(config.crop_layers + 1):
        n_side = max(1, int(config.points_per_side / (config.grid_downscale**layer)))
        grid = regular_grid(n_side)
        edge = edge_dense_grid(n_side) if config.edge_densification else np.empty((0, 2), np.float32)
        modulated = suppress_grid_near_roi(
            np.concatenate((grid, edge), axis=0),
            roi,
            image.shape[:2],
            config.dedup_distance_px,
        )
        merged = np.concatenate((roi, modulated), axis=0).astype(np.float32)
        layers.append(merged)
        layer_stats.append({
            "layer": layer,
            "points_per_side": n_side,
            "native_grid_points": int(len(grid)),
            "edge_points": int(len(edge)),
            "grid_points_after_3px_suppression": int(len(modulated)),
            "merged_points": int(len(merged)),
        })
    metadata = {
        "roi_method": config.method,
        "roi_points": int(len(roi)),
        "upstream_coordinate_normalization": config.preserve_upstream_coordinate_normalization,
        "crop_fractions": ["1/1", "1/4", "1/16"][: config.crop_layers + 1],
        "edge_geometry": (
            "half-grid-spacing perimeter (paper step specified; geometry not released)"
            if config.edge_densification else "disabled"
        ),
        "layers": layer_stats,
    }
    return layers, metadata
