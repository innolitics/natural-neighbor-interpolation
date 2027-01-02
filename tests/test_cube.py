import math

import numpy as np
from numpy.testing import assert_allclose
import pytest

from naturalneighbor import griddata


def known_cube(side_length=1):
    return np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ], dtype=np.float) * side_length


@pytest.mark.parametrize("grid_ranges", [
    [[0, 1, 2j], [0, 1, 2j], [0, 1, 2j]],
    [[0, 1, 4j], [0, 1, 7j], [0, 1, 10j]],
])
def test_interp_on_known_points(grid_ranges):
    known_points = known_cube()
    known_values = np.random.rand(8)

    actual_interp_values = griddata(
        known_points,
        known_values,
        grid_ranges,
    )

    for value, point in zip(known_values, known_points):
        i, j, k = point.astype(int)
        # we only want to compare the corners of the cube, so we use the fact
        # we know i, j, and k will each be 0 or 1 (and a well-placed negative sign)
        # to grab just the corners
        assert_allclose(actual_interp_values[-i, -j, -k], value, rtol=0, atol=1e-8)


def test_interp_constant_values():
    known_points = known_cube()
    known_values = np.ones((8,)) * 7

    interp_grid_ranges = [
        [0, 1.5, 0.5],
        [0, 1.5, 0.5],
        [0, 1.5, 0.5],
    ]

    actual_interp_values = griddata(
        known_points,
        known_values,
        interp_grid_ranges,
    )

    expected_interp_values = np.ones_like(actual_interp_values) * 7
    assert_allclose(actual_interp_values, expected_interp_values, rtol=0, atol=1e-8)


def test_interp_between_cube_edges():
    known_points = known_cube()
    known_values = np.array([0, 0, 0, 1, 0, 1, 1, 1])

    num_points = 1001
    interp_grid_ranges = [
        [0, 1, 2j],
        [0, 1, 2j],
        [0, 1, num_points * 1j],
    ]

    actual_interp_values = griddata(
        known_points,
        known_values,
        interp_grid_ranges
    )

    expected_interp_values = np.linspace(0, 1, num_points)

    # note the tolerance is loose, because discrete natural neighbor does
    # introduce errors into the interpolated values
    assert_allclose(actual_interp_values[0, 0, :], expected_interp_values, rtol=0, atol=1e-2)


@pytest.mark.parametrize("num_points", [10, 11])
def test_cube_symmetrical(num_points):
    known_points = known_cube()
    known_values = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    interp_grid_ranges = [
        [0, 1, num_points * 1j],
        [0, 1, num_points * 1j],
        [0, 1, num_points * 1j],
    ]

    interp_values = griddata(known_points, known_values, interp_grid_ranges)

    middle = int(math.floor(num_points / 2))
    quadrant_1 = interp_values[0:middle, 0:middle, :]
    quadrant_2 = interp_values[0:middle, :-middle - 1:-1, :]
    quadrant_3 = interp_values[:-middle - 1:-1, 0:middle, :]
    quadrant_4 = interp_values[:-middle - 1:-1, :-middle - 1:-1, :]

    assert_allclose(quadrant_1, quadrant_2, rtol=0, atol=1e-9)
    assert_allclose(quadrant_1, quadrant_3, rtol=0, atol=1e-9)
    assert_allclose(quadrant_1, quadrant_4, rtol=0, atol=1e-9)


def _reference_discrete_sibson(known_points_ijk, known_values, shape):
    ni, nj, nk = shape
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.int64)
    grid_i, grid_j, grid_k = np.indices(shape, dtype=np.float64)

    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                d2_pts = np.sum((known_points_ijk - np.array([i, j, k], dtype=np.float64)) ** 2, axis=1)
                best_d2 = np.min(d2_pts)
                val = float(np.mean(known_values[d2_pts == best_d2]))
                roi_d2 = (grid_i - i) ** 2 + (grid_j - j) ** 2 + (grid_k - k) ** 2
                mask = (roi_d2 == 0.0) | (roi_d2 < best_d2)
                sums[mask] += val
                counts[mask] += 1

    out = np.zeros(shape, dtype=np.float64)
    nz = counts != 0
    out[nz] = sums[nz] / counts[nz]
    return out


def test_scattered_matches_exact_discrete_sibson():
    rng = np.random.RandomState(42)
    shape = (9, 8, 7)
    known_points = np.vstack([
        np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 3.0], [8.0, 7.0, 6.0]]),
        rng.rand(12, 3) * np.array([8.0, 7.0, 6.0]),
    ])
    known_values = np.linspace(-5.0, 9.0, len(known_points))
    interp_ranges = [[0, shape[0], 1], [0, shape[1], 1], [0, shape[2], 1]]

    actual = griddata(known_points, known_values, interp_ranges)
    expected = _reference_discrete_sibson(known_points, known_values, shape)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_multithreaded_slab_matches_reference():
    # Shape 22x20x20 = 8800 voxels exercises the multi-threaded slab path (>= 8192)
    # alongside both multi-voxel Voronoi buckets and tiny/singleton buckets.
    known_points = np.array([
        [0.0, 0.0, 0.0],
        [21.0, 0.0, 0.0],
        [0.0, 19.0, 0.0],
        [0.0, 0.0, 19.0],
        [21.0, 19.0, 19.0],
        [10.0, 10.0, 10.0],
        [10.0, 10.0, 11.0],
        [5.5, 14.5, 3.5],
    ], dtype=np.float64)
    known_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, -7.0, 13.5], dtype=np.float64)
    interp_ranges = [[0, 22, 1], [0, 20, 1], [0, 20, 1]]

    actual = griddata(known_points, known_values, interp_ranges)
    assert actual.shape == (22, 20, 20)
    # Verify exact values at on-grid known points (r_sq == 0 fast path) and finite bounds.
    for pt, val in zip(known_points[:7], known_values[:7]):
        i, j, k = pt.astype(int)
        assert_allclose(actual[i, j, k], val, rtol=0, atol=1e-12)
    assert np.all(np.isfinite(actual))
    assert np.min(actual) >= np.min(known_values) - 1e-12
    assert np.max(actual) <= np.max(known_values) + 1e-12
    # Check deterministic interior voxel against direct open-ball formula.
    gi, gj, gk = np.mgrid[0:22, 0:20, 0:20]
    coords = np.stack([gi, gj, gk], axis=-1).reshape(-1, 3).astype(np.float64)
    d2_all = np.sum((coords[:, None, :] - known_points[None, :, :]) ** 2, axis=2)
    best_d2 = np.min(d2_all, axis=1)
    ties = (d2_all == best_d2[:, None])
    nearest_val = (ties @ known_values) / np.sum(ties, axis=1)
    for ti, tj, tk in [(0, 0, 0), (10, 9, 10), (11, 10, 10), (21, 19, 19), (7, 13, 5)]:
        target_d2 = np.sum((coords - np.array([ti, tj, tk], dtype=np.float64)) ** 2, axis=1)
        contrib = (target_d2 == 0.0) | (target_d2 < best_d2)
        expected_v = float(np.mean(nearest_val[contrib]))
        assert_allclose(actual[ti, tj, tk], expected_v, rtol=1e-12, atol=1e-12)
