"""Tests for stm_sim.core — STM simulation logic."""

import numpy as np
import pytest

from stm_sim.core import STMParams, simulate, _real_space_projection
from stm_sim.io import read_cube


class TestConstantCurrent:
    def test_output_shape(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, sigma=1, zoom=1)
        result = simulate(cube, params)
        # Transposed for matplotlib: (rows=ny, cols=nx)
        assert result.imdata.shape == (cube.ny, cube.nx)

    def test_output_shape_with_repeat(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(
            mode="constant_current", rho=1e-3, repeat=(2, 2), sigma=1, zoom=1
        )
        result = simulate(cube, params)
        assert result.imdata.shape == (cube.ny * 2, cube.nx * 2)

    def test_no_nans(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, sigma=1, zoom=1)
        result = simulate(cube, params)
        assert not np.any(np.isnan(result.imdata))

    def test_result_metadata(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, sigma=1, zoom=1)
        result = simulate(cube, params)
        assert result.mode == "constant_current"
        assert result.parameter == 1e-3


class TestConstantHeight:
    def test_output_shape(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_height", height=1.0, sigma=1, zoom=1)
        result = simulate(cube, params)
        # Transposed for matplotlib: (rows=ny, cols=nx)
        assert result.imdata.shape == (cube.ny, cube.nx)

    def test_positive_density(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_height", height=1.0, sigma=1, zoom=1)
        result = simulate(cube, params)
        assert np.all(result.imdata >= 0)


class TestRealSpaceProjection:
    def test_shape_matches_input(self):
        cell = np.diag([5.0, 5.0, 10.0])
        xa, ya = _real_space_projection((10, 20), cell, repeat=(1, 1))
        assert xa.shape == (10, 20)
        assert ya.shape == (10, 20)

    def test_coordinate_range(self):
        cell = np.diag([5.0, 4.0, 10.0])
        xa, ya = _real_space_projection((50, 40), cell, repeat=(1, 1))
        assert np.isclose(xa[0, 0], 0.0, atol=0.2)
        assert np.isclose(ya[0, 0], 0.0, atol=0.2)
        # Max values should be close to cell lengths
        assert abs(np.max(xa) - 5.0) < 0.5
        assert abs(np.max(ya) - 4.0) < 0.5

    def test_repeat_scales_coordinates(self):
        cell = np.diag([5.0, 4.0, 10.0])
        xa1, ya1 = _real_space_projection((10, 10), cell, repeat=(1, 1))
        xa2, ya2 = _real_space_projection((20, 20), cell, repeat=(2, 2))
        # With 2x repeat, the max coordinate should roughly double
        assert np.max(xa2) > np.max(xa1) * 1.5

    def test_nonorthogonal_cell(self):
        """Verify projection works for a non-orthogonal cell (like graphene)."""
        cell = np.array([
            [2.46, 0.0, 0.0],
            [1.23, 2.13, 0.0],
            [0.0, 0.0, 20.0],
        ])
        xa, ya = _real_space_projection((30, 30), cell, repeat=(1, 1))
        assert not np.any(np.isnan(xa))
        assert not np.any(np.isnan(ya))
        # y should span a range > 0 (unlike the old buggy code where y=0)
        assert np.ptp(ya) > 1.0


class TestSTMParams:
    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            STMParams(mode="invalid")
