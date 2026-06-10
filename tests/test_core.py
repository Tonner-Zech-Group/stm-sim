"""Tests for stm_sim.core — STM simulation logic."""

import numpy as np
import pytest

from stm_sim.core import (
    STMParams,
    _convolve_sphere,
    _disk_kernel,
    _real_space_projection,
    _sphere_kernel,
    simulate,
)
from stm_sim.io import read_cube


class TestConstantCurrent:
    def test_output_shape(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, radius=0, zoom=1)
        result = simulate(cube, params)
        # Transposed for matplotlib: (rows=ny, cols=nx)
        assert result.imdata.shape == (cube.ny, cube.nx)

    def test_output_shape_with_repeat(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(
            mode="constant_current", rho=1e-3, repeat=(2, 2), radius=0, zoom=1
        )
        result = simulate(cube, params)
        assert result.imdata.shape == (cube.ny * 2, cube.nx * 2)

    def test_no_nans(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, radius=0, zoom=1)
        result = simulate(cube, params)
        assert not np.any(np.isnan(result.imdata))

    def test_result_metadata(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_current", rho=1e-3, radius=0, zoom=1)
        result = simulate(cube, params)
        assert result.mode == "constant_current"
        assert result.parameter == 1e-3


class TestConstantHeight:
    def test_output_shape(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_height", height=1.0, radius=0, zoom=1)
        result = simulate(cube, params)
        # Transposed for matplotlib: (rows=ny, cols=nx)
        assert result.imdata.shape == (cube.ny, cube.nx)

    def test_positive_density(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        params = STMParams(mode="constant_height", height=1.0, radius=0, zoom=1)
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

    def test_negative_radius_raises(self):
        with pytest.raises(ValueError, match="radius"):
            STMParams(radius=-0.1)

    def test_default_radius(self):
        # Hendrik's spec: default tip radius is 1.4 Å
        assert STMParams().radius == 1.4

    def test_default_convolve_3d_is_false(self):
        # 2D disk is the default; 3D sphere is opt-in.
        assert STMParams().convolve_3d is False


class TestSphereKernel:
    def test_unit_sum(self):
        kernel = _sphere_kernel(1.4, 0.1, 0.1, 0.1)
        assert np.isclose(kernel.sum(), 1.0)

    def test_isotropic_grid_is_symmetric(self):
        """On an isotropic grid the kernel must be invariant under axis swaps."""
        kernel = _sphere_kernel(1.4, 0.1, 0.1, 0.1)
        assert kernel.shape[0] == kernel.shape[1] == kernel.shape[2]
        # Sphere is symmetric about every axis pair
        assert np.array_equal(kernel, np.transpose(kernel, (1, 0, 2)))
        assert np.array_equal(kernel, np.transpose(kernel, (0, 2, 1)))

    def test_radius_drives_shape(self):
        """Half-extent per axis equals floor(radius/d_axis)."""
        kernel = _sphere_kernel(1.4, 0.5, 0.2, 0.1)
        # nx = floor(1.4/0.5) = 2; shape = 2*2+1 = 5
        # ny = floor(1.4/0.2) = 7; shape = 2*7+1 = 15
        # nz = floor(1.4/0.1) = 14; shape = 2*14+1 = 29
        assert kernel.shape == (5, 15, 29)

    def test_inside_sphere_has_weight(self):
        """The centre voxel is always inside the sphere (distance 0)."""
        kernel = _sphere_kernel(1.4, 0.1, 0.1, 0.1)
        cx, cy, cz = (s // 2 for s in kernel.shape)
        assert kernel[cx, cy, cz] > 0


class TestSphereConvolution:
    def test_preserves_shape(self, ldos_cube_path):
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        smoothed = _convolve_sphere(cube, radius=1.4)
        assert smoothed.data.shape == cube.data.shape

    def test_radius_zero_is_noop(self, ldos_cube_path):
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        smoothed = _convolve_sphere(cube, radius=0.0)
        # radius=0 short-circuits — same object returned, data unchanged
        assert smoothed is cube

    def test_preserves_total_volume(self, ldos_cube_path):
        """`mode='wrap'` + unit-sum kernel preserves total integrated LDOS."""
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        smoothed = _convolve_sphere(cube, radius=1.4)
        assert np.isclose(smoothed.data.sum(), cube.data.sum(), rtol=1e-10)


class TestDiskKernel:
    def test_unit_sum(self):
        kernel = _disk_kernel(1.4, 0.1, 0.1)
        assert np.isclose(kernel.sum(), 1.0)

    def test_isotropic_grid_is_symmetric(self):
        kernel = _disk_kernel(1.4, 0.1, 0.1)
        assert kernel.shape[0] == kernel.shape[1]
        # 90° rotation symmetry on an isotropic grid
        assert np.array_equal(kernel, kernel.T)

    def test_radius_drives_shape(self):
        """Half-extent per axis equals floor(radius/d_axis + eps)."""
        kernel = _disk_kernel(1.4, 0.5, 0.1)
        # n0 = floor(1.4/0.5) = 2 -> 5
        # n1 = floor(1.4/0.1 + eps) = 14 -> 29
        assert kernel.shape == (5, 29)

    def test_center_is_inside(self):
        kernel = _disk_kernel(1.4, 0.1, 0.1)
        c0, c1 = (s // 2 for s in kernel.shape)
        assert kernel[c0, c1] > 0


class TestSimulateDispatch:
    """The convolve_3d flag selects between the two smoothing paths."""

    def test_default_runs_2d_path(self, ldos_cube_path):
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        result = simulate(cube, STMParams(radius=1.4, zoom=1, rho=1e-3,
                                          mode="constant_height", height=1.0))
        # Smoke check: shape correct, no NaNs.
        assert result.imdata.shape == (cube.ny, cube.nx)
        assert not np.any(np.isnan(result.imdata))

    def test_3d_path_differs_from_2d(self, ldos_cube_path):
        """Switching to the 3D sphere must produce a measurably different
        image — proves the flag actually routes to the other code path."""
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        common = dict(radius=1.4, zoom=1, rho=1e-3,
                      mode="constant_height", height=1.0)
        r2d = simulate(cube, STMParams(convolve_3d=False, **common))
        r3d = simulate(cube, STMParams(convolve_3d=True, **common))
        assert r2d.imdata.shape == r3d.imdata.shape
        assert not np.allclose(r2d.imdata, r3d.imdata), (
            "2D and 3D paths produced identical images — the flag may be "
            "ignored or both paths collapsed to the same operation."
        )

    def test_radius_zero_skips_smoothing(self, ldos_cube_path):
        """radius=0 should bypass the disk convolution in the 2D path."""
        from stm_sim.io import read_cube
        cube = read_cube(ldos_cube_path)
        r_zero = simulate(cube, STMParams(radius=0.0, zoom=1, rho=1e-3,
                                          mode="constant_height", height=1.0))
        r_small = simulate(cube, STMParams(radius=1.4, zoom=1, rho=1e-3,
                                           mode="constant_height", height=1.0))
        # With smoothing on, image should differ from the raw slice.
        assert not np.allclose(r_zero.imdata, r_small.imdata)
