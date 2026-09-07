import numpy as np

from topometa.matsam_prompts import edge_dense_grid, regular_grid, suppress_grid_near_roi


def test_regular_grid_is_centered_and_complete():
    grid = regular_grid(2)
    assert grid.shape == (4, 2)
    assert set(map(tuple, grid)) == {(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)}


def test_edge_densification_adds_only_perimeter_points():
    edge = edge_dense_grid(4)
    assert edge.shape == (28, 2)
    assert np.all((edge > 0) & (edge < 1))
    inset = 1 / 16
    assert np.all(np.any(np.isclose(edge, inset) | np.isclose(edge, 1 - inset), axis=1))


def test_three_pixel_roi_suppression_uses_pixel_distance():
    grid = np.asarray([[0.50, 0.50], [0.80, 0.80]], dtype=np.float32)
    roi = np.asarray([[0.51, 0.50]], dtype=np.float32)
    kept = suppress_grid_near_roi(grid, roi, (100, 200), threshold_px=3)
    assert kept.shape == (1, 2)
    assert np.allclose(kept[0], (0.80, 0.80))
