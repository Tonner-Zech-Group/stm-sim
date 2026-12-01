"""Tests for stm_sim.core — STM simulation logic."""

import numpy as np
import pytest

from stm_sim.core import (
    STMParams,
    _real_space_projection,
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
        # Hendrik's spec (2026-07-14): default tip radius is 1.4 Å
        assert STMParams().radius == 1.4

def _synthetic_cube(kappa=1.1, corr_gamma=0.8, amp=0.5, nx=24, ny=24, nz=120,
                    lz=12.0, lat=4.0):
    """CubeData with an analytic vacuum tail (z-FLIPPED like read_cube).

    rho(x, z) = e^{-2 kappa z} * (1 + amp cos(2 pi x / lat) e^{-corr_gamma z})
    with z measured downward from the vacuum side (index 0), matching the
    io.read_cube convention.  The corrugated component decays FASTER by
    corr_gamma, as higher lateral Fourier components physically do;
    amp=0 gives a laterally flat pure exponential.
    """
    from ase import Atoms
    from stm_sim.io import CubeData

    dz = lz / nz
    x = np.arange(nx)[:, None, None] * lat / nx
    z = np.arange(nz)[None, None, :] * dz
    base = np.exp(-2.0 * kappa * (lz - z))          # grows toward index nz
    data = base * (1.0 + amp * np.cos(2 * np.pi * x / lat)
                   * np.exp(-corr_gamma * (lz - z)))
    data = np.broadcast_to(data, (nx, ny, nz)).copy()
    atoms = Atoms(cell=np.diag([lat, lat, lz]), pbc=True)
    return CubeData(data=data, atoms=atoms, origin=np.zeros(3),
                    nx=nx, ny=ny, nz=nz, dx=lat / nx, dy=lat / ny, dz=dz)


class TestTersoffHamannTip:
    """Physics of the analytic TH finite-tip model."""

    def test_estimate_kappa_recovers_input(self):
        from stm_sim.core import estimate_kappa
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.0)
        assert abs(estimate_kappa(cube) - 1.1) < 0.02

    def test_log_interpolation_exact_for_exponential(self):
        """Iso-crossing on a pure exponential is exact to ~machine level."""
        kappa = 1.1
        cube = _synthetic_cube(kappa=kappa, amp=0.0)
        rho_iso = 1e-4
        res = simulate(cube, STMParams(mode="constant_current", rho=rho_iso,
                                       radius=0, zoom=1))
        # In the flipped frame the crossing sits at depth
        # lz + ln(rho_iso)/(2 kappa); after the inversion in
        # _constant_current the reported height is -ln(rho_iso)/(2 kappa).
        z_expected = -np.log(rho_iso) / (2 * kappa)
        assert np.nanmax(np.abs(res.imdata - z_expected)) < 1e-6

    def test_separable_field_unchanged_by_radius(self):
        """When every Fourier component decays with the same kappa, a TH
        tip changes nothing: iso-shift and apex-shift cancel exactly."""
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.0)
        common = dict(mode="constant_current", rho=1e-4, zoom=1, kappa=1.1)
        r0 = simulate(cube, STMParams(radius=0.0, **common))
        r2 = simulate(cube, STMParams(radius=2.0, **common))
        assert np.nanmax(np.abs(r0.imdata - r2.imdata)) < 1e-6

    def test_th_tip_reduces_corrugation(self):
        """With a faster-decaying corrugated component, a finite TH tip
        must reduce the corrugation amplitude (resolution loss), while
        the mean height stays put."""
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.8)
        common = dict(mode="constant_current", rho=1e-4, zoom=1, kappa=1.1)
        r0 = simulate(cube, STMParams(radius=0.0, **common))
        r2 = simulate(cube, STMParams(radius=1.5, **common))
        corr0 = np.nanmax(r0.imdata) - np.nanmin(r0.imdata)
        corr2 = np.nanmax(r2.imdata) - np.nanmin(r2.imdata)
        assert corr2 < 0.75 * corr0
        assert abs(np.nanmean(r2.imdata) - np.nanmean(r0.imdata)) < 0.1

    def test_gain_reported(self):
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.0)
        res = simulate(cube, STMParams(mode="constant_current", rho=1e-4,
                                       radius=2.0, kappa=1.1, zoom=1))
        assert abs(res.tip_gain - np.exp(2 * 1.1 * 2.0)) < 1e-9
        assert res.kappa == 1.1

    def test_missed_as_nan(self):
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.0)
        # iso far above every density value -> every pixel missed
        res = simulate(cube, STMParams(mode="constant_current", rho=1e6,
                                       radius=0, zoom=1, missed_as_nan=True))
        assert np.all(np.isnan(res.imdata))


class TestChenTipOrbitals:
    """Chen derivative rule: p_z / d_z2 tips from z-derivatives of sqrt(rho)."""

    COMMON = dict(mode="constant_current", rho=1e-4, radius=0.0,
                  kappa=1.1, zoom=1, missed_as_nan=True)

    def test_flat_surface_orbital_invariant(self):
        """The kappa-normalisation makes all orbitals identical on a
        laterally flat exponential tail."""
        cube = _synthetic_cube(kappa=1.1, amp=0.0)
        imgs = [simulate(cube, STMParams(tip_orbital=orb, **self.COMMON)).imdata
                for orb in ("s", "pz", "dz2")]
        # interior planes only (gradient endpoints are one-sided)
        assert np.nanmax(np.abs(imgs[1] - imgs[0])) < 0.02
        assert np.nanmax(np.abs(imgs[2] - imgs[0])) < 0.02

    def test_contrast_ordering(self):
        """Corrugation sharpens s -> p_z -> d_z2 when the corrugated
        component decays faster than the mean tail (it always does)."""
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.8, amp=0.5)
        corr = {}
        for orb in ("s", "pz", "dz2"):
            im = simulate(cube, STMParams(tip_orbital=orb, **self.COMMON)).imdata
            corr[orb] = np.nanmax(im) - np.nanmin(im)
        assert corr["pz"] > corr["s"] * 1.05
        assert corr["dz2"] > corr["pz"] * 1.05

    def test_invalid_orbital_raises(self):
        with pytest.raises(ValueError, match="tip_orbital"):
            STMParams(tip_orbital="f")

    def test_kappa_reported_for_chen_tip(self):
        cube = _synthetic_cube(kappa=1.1, amp=0.0)
        res = simulate(cube, STMParams(tip_orbital="pz", **self.COMMON))
        assert res.kappa == 1.1

    def test_px_images_lateral_gradient(self):
        """p_x signal vanishes at corrugation extrema (d/dx = 0 there)
        and is finite in between.  The synthetic cube varies only in x:
        cos maxima sit at column x=0."""
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.8, amp=0.5)
        res = simulate(cube, STMParams(mode="constant_height", height=4.0,
                                       radius=0.0, kappa=1.1, zoom=1,
                                       tip_orbital="px"))
        im = res.imdata          # rows=y, cols=x
        assert im.max() > 0
        assert np.all(im[:, 0] < 1e-3 * im.max())   # extremum column dark

    def test_dxy_zero_for_x_only_corrugation(self):
        """The synthetic cube has no y-dependence -> d_xy tip sees nothing."""
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.8, amp=0.5)
        res = simulate(cube, STMParams(mode="constant_height", height=4.0,
                                       radius=0.0, kappa=1.1, zoom=1,
                                       tip_orbital="dxy"))
        assert np.allclose(res.imdata, 0.0)

    def test_dx2y2_finite_for_x_only_corrugation(self):
        cube = _synthetic_cube(kappa=1.1, corr_gamma=0.8, amp=0.5)
        res = simulate(cube, STMParams(mode="constant_height", height=4.0,
                                       radius=0.0, kappa=1.1, zoom=1,
                                       tip_orbital="dx2y2"))
        assert res.imdata.max() > 0


class TestKappaFitFailure:
    """A failed kappa fit must raise, never fall back to a typical value."""

    # The graphene test cube is only ~3.2 Angstrom tall: no vacuum tail.
    def test_finite_tip_raises(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        with pytest.raises(ValueError, match="kappa estimation failed"):
            simulate(cube, STMParams(radius=1.4, rho=1e-3))

    def test_chen_tip_raises(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        with pytest.raises(ValueError, match="kappa estimation failed"):
            simulate(cube, STMParams(radius=0.0, rho=1e-3, tip_orbital="pz"))

    def test_explicit_kappa_bypasses_fit(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        res = simulate(cube, STMParams(radius=1.4, rho=1e-3, kappa=1.0))
        assert res.kappa == 1.0

    def test_point_s_tip_needs_no_kappa(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        assert simulate(cube, STMParams(radius=0.0, rho=1e-3)).kappa is None


class TestNoSilentFallbacks:
    """Auto-rho failure and invalid kappa must raise, never substitute."""

    def test_auto_rho_failure_raises(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)      # too small for auto iso
        assert cube.auto_rho is None
        with pytest.raises(ValueError, match="automatic constant-current iso failed"):
            simulate(cube, STMParams(mode="constant_current", radius=0.0))

    def test_auto_rho_not_needed_for_constant_height(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        simulate(cube, STMParams(mode="constant_height", height=1.5,
                                 radius=0.0))

    def test_explicit_rho_bypasses_auto(self, ldos_cube_path):
        cube = read_cube(ldos_cube_path)
        res = simulate(cube, STMParams(mode="constant_current", rho=1e-3,
                                       radius=0.0))
        assert res.parameter == 1e-3

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_kappa_rejected(self, bad):
        with pytest.raises(ValueError, match="kappa must be a positive finite"):
            STMParams(kappa=bad)
