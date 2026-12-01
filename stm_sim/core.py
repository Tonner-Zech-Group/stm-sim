"""Core STM simulation: constant-current, constant-height, real-space projection.

Pure Tersoff-Hamann.  The tunneling current is proportional to the sample
LDOS at the tip's center of curvature:

    I  ∝  e^{2κR} · ρ(tip center)

so a finite tip radius R shifts the probe point R farther from the surface
and multiplies the current by a uniform gain — nothing is convolved. (The
full Tersoff-Hamann prefactor also carries an R² tip-size factor; it is
deliberately omitted here since R is fixed across any given comparison and
including it would break the invariant below without changing image shape.)
Constant current: the tip center follows the iso-surface of ρ·e^{−2κR};
the reported (apex) height is that surface minus R.  Constant height: the
signal is e^{2κR}·ρ evaluated R farther from the surface.  Lateral
resolution loss emerges naturally because iso-surfaces farther from the
surface are smoother.  With radius=0 both modes reduce to the ideal
point-tip expressions.  For a field that decays with a single, uniform κ
everywhere, the iso-shift and apex-shift cancel exactly, so constant-current
height is independent of R (see test_separable_field_unchanged_by_radius).

The vacuum decay constant κ is estimated from the cube itself unless
supplied (STMParams.kappa).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from .defaults import (
    DEFAULT_COLORMAP,
    DEFAULT_HEIGHT,
    DEFAULT_MODE,
    DEFAULT_RADIUS,
    DEFAULT_REPEAT,
    DEFAULT_TIP_ORBITAL,
    DEFAULT_ZOOM,
)
from .io import CubeData


@dataclass
class STMResult:
    """Result of an STM simulation.

    Attributes
    ----------
    imdata : np.ndarray
        2-D image array (after tiling with repeats).
    xarray : np.ndarray
        2-D array of real-space x coordinates (Angstrom).
    yarray : np.ndarray
        2-D array of real-space y coordinates (Angstrom).
    mode : str
        ``"constant_current"`` or ``"constant_height"``.
    parameter : float
        The rho (constant-current) or height (constant-height) value used.
    missed : int
        Number of grid points where the isosurface was not found
        (constant-current only).
    kappa : float or None
        Vacuum decay constant (1/Angstrom) used for the finite tip;
        None for a point tip (radius=0).
    tip_gain : float
        Uniform Tersoff-Hamann current gain exp(2*kappa*radius)
        (1.0 for a point tip).
    """

    imdata: np.ndarray
    xarray: np.ndarray
    yarray: np.ndarray
    mode: str
    parameter: float
    missed: int = 0
    kappa: float | None = None
    tip_gain: float = 1.0


@dataclass
class STMParams:
    """Parameters controlling the STM simulation.

    radius
        Tip radius in Angstrom, handled analytically per Tersoff-Hamann.
        0 = ideal point tip.
    kappa
        Vacuum decay constant in 1/Angstrom.  None -> estimated from the
        cube's plane-averaged density profile (only needed when radius > 0).
    missed_as_nan
        Constant-current pixels where the isosurface is not found become
        NaN instead of the zmax sentinel, so they cannot silently enter
        downstream statistics.
    sigma
        Gaussian smearing of the 2-D image, standard deviation in grid
        points of the input density (0 = off).  With radius=0 this is the
        broadening model of the original STM.py (point tip + Gaussian);
        it is applied periodically on one unit cell before tiling, so
        tiles stay seamless.
    """

    mode: str = DEFAULT_MODE
    rho: float | None = None      # None -> dynaSTM auto iso (cube.auto_rho)
    height: float = DEFAULT_HEIGHT
    repeat: tuple[int, int] = DEFAULT_REPEAT
    radius: float = DEFAULT_RADIUS
    kappa: float | None = None
    tip_orbital: str = DEFAULT_TIP_ORBITAL
    zoom: int = DEFAULT_ZOOM
    colormap: str = DEFAULT_COLORMAP
    zcut: float = 0.0
    missed_as_nan: bool = False
    sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("constant_current", "constant_height"):
            raise ValueError(
                f"Unknown mode {self.mode!r}; "
                "use 'constant_current' or 'constant_height'"
            )
        if self.tip_orbital not in TIP_ORBITALS:
            raise ValueError(
                f"Unknown tip_orbital {self.tip_orbital!r}; "
                f"use one of {TIP_ORBITALS}"
            )
        if self.radius < 0:
            raise ValueError(
                f"radius must be non-negative, got {self.radius!r}"
            )
        if not (np.isfinite(self.sigma) and self.sigma >= 0):
            raise ValueError(
                f"sigma must be a non-negative number of grid points, "
                f"got {self.sigma!r}"
            )
        if self.kappa is not None and not (
                np.isfinite(self.kappa) and self.kappa > 0):
            raise ValueError(
                f"kappa must be a positive finite number in 1/Angstrom, "
                f"got {self.kappa!r}"
            )


_KAPPA_HINT = (
    "Set kappa explicitly (STMParams.kappa / CLI --kappa / web kappa "
    "field), or use a point s tip (radius 0, tip orbital s)."
)


def estimate_kappa(
    cube: CubeData,
    rel_lo: float = 1e-6,
    rel_hi: float = 1e-2,
) -> float:
    """Estimate the vacuum decay constant kappa (1/Angstrom) from the cube.

    Fits the slope of the plane-averaged ln(rho) against z over the
    exponential tail on the imaging (index-0, vacuum) side: the planes
    where the profile lies between `rel_lo` and `rel_hi` of its maximum.
    rho(z) ~ exp(-2*kappa*z)  =>  kappa = |slope| / 2.

    Only the contiguous run of planes closest to the surface is used, so
    the noise floor in far vacuum and the tail below the slab cannot
    contaminate the fit.
    """
    prof = np.abs(cube.data).mean(axis=(0, 1))
    i_max = int(np.argmax(prof))
    top = prof[i_max]
    ok = np.where((prof[:i_max] > rel_lo * top)
                  & (prof[:i_max] < rel_hi * top))[0]
    if len(ok) >= 2:
        # keep the contiguous run ending nearest the surface
        end = len(ok) - 1
        start = end
        while start > 0 and ok[start - 1] == ok[start] - 1:
            start -= 1
        ok = ok[start:]
    if len(ok) < 4:
        raise ValueError(
            "kappa estimation failed: fewer than 4 usable vacuum planes "
            "in the density profile. " + _KAPPA_HINT
        )
    slope = np.polyfit(ok * cube.dz, np.log(prof[ok]), 1)[0]
    kappa = abs(slope) / 2.0
    if not 0.3 < kappa < 3.0:
        raise ValueError(
            f"kappa estimation failed: fit gave {kappa:.2f}/Angstrom, "
            "outside the plausible 0.3-3.0 range. " + _KAPPA_HINT
        )
    return float(kappa)


def simulate(cube: CubeData, params: STMParams | None = None) -> STMResult:
    """Run a full STM simulation: compute image, tile, project.

    Parameters
    ----------
    cube : CubeData
        Parsed cube file (from :func:`stm_sim.io.read_cube`).
    params : STMParams, optional
        Simulation parameters.  Uses defaults if *None*.

    Returns
    -------
    STMResult

    Raises
    ------
    ValueError
        If kappa is needed (radius > 0 or a non-s tip), not given, and
        cannot be estimated from the cube.
    """
    if params is None:
        params = STMParams()

    # Resolve the constant-current density: rho=None -> dynaSTM auto iso
    # (geometric mean of the density in the tunnelling shell above the surface,
    # computed at load time).  A failed auto iso raises; there is no fallback.
    rho_eff = params.rho
    if rho_eff is None and params.mode == "constant_current":
        if cube.auto_rho is None:
            raise ValueError(
                "automatic constant-current iso failed: fewer than 100 "
                "density points above 20x the vacuum noise floor in the "
                "2.2-5.5 Angstrom shell above the surface (or the grid is "
                "degenerate). Set rho explicitly (STMParams.rho / CLI --rho)."
            )
        rho_eff = cube.auto_rho

    # Finite Tersoff-Hamann tip: resolve kappa and the uniform gain once.
    # A failed estimate raises (ValueError) instead of silently substituting
    # a typical value: the caller must supply kappa or use a point s tip.
    finite_tip = params.radius > 0
    chen_tip = params.tip_orbital != "s"
    kappa = params.kappa
    if (finite_tip or chen_tip) and kappa is None:
        kappa = estimate_kappa(cube)
    gain = float(np.exp(2.0 * kappa * params.radius)) if finite_tip else 1.0

    # Chen derivative rule: non-s tips image z-derivatives of the sample
    # wavefunction instead of its value.  Applied once to the whole cube.
    if chen_tip:
        cube = _chen_orbital(cube, params.tip_orbital, kappa)

    if params.mode == "constant_current":
        # The tip CENTER follows the iso-surface of rho/gain; the
        # apparent (apex) height is that surface minus the radius.
        imdata, missed = _constant_current(
            cube, rho_eff / gain, params.zcut, params.missed_as_nan)
        if finite_tip:
            imdata = imdata - params.radius
    else:
        # Signal at the same tip-apex position is gain * rho evaluated
        # R farther from the surface (toward the vacuum / index-0 side).
        depth = params.height - (params.radius if finite_tip else 0.0)
        imdata, missed = gain * _constant_height(cube, depth), 0

    # Gaussian smearing (grid points), periodic on the single cell
    if params.sigma > 0:
        imdata = ndimage.gaussian_filter(imdata, sigma=params.sigma,
                                         order=0, mode="wrap")

    # Tile to requested repeats (note: repeat order is [y, x] for numpy)
    tile_reps = (params.repeat[1], params.repeat[0])
    imdata = np.tile(imdata, tile_reps)

    # Transpose: cube data is (x-grid, y-grid) but matplotlib expects
    # (rows=y, cols=x) so that X increases along columns.
    imdata = imdata.T

    # Real-space projection (now in matplotlib orientation: rows=y, cols=x)
    xarray, yarray = _real_space_projection(
        imdata.shape, cube.atoms.cell, params.repeat
    )

    # Interpolation zoom
    if params.zoom != 1:
        imdata = ndimage.zoom(imdata, params.zoom, order=3)
        xarray = ndimage.zoom(xarray, params.zoom, order=3)
        yarray = ndimage.zoom(yarray, params.zoom, order=3)

    return STMResult(
        imdata=imdata,
        xarray=xarray,
        yarray=yarray,
        mode=params.mode,
        parameter=rho_eff if params.mode == "constant_current"
        else params.height,
        missed=missed,
        kappa=kappa if (finite_tip or chen_tip) else None,
        tip_gain=gain,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


TIP_ORBITALS = ("s", "pz", "px", "py", "dz2", "dxz", "dyz", "dxy", "dx2y2")


def _chen_orbital(cube: CubeData, orbital: str, kappa: float) -> CubeData:
    """Apply Chen's derivative rule for a non-s tip orbital to the cube.

    Chen (PRB 42, 8841 (1990)): the tunneling matrix element of a tip
    orbital is the corresponding derivative of the sample wavefunction
    at the tip position:

        s      :  I ∝ |psi|²                          -> rho
        p_x/y/z:  I ∝ |d psi / d(x|y|z)|²
        d_xy   :  I ∝ |d² psi / dx dy|²        (d_xz, d_yz analogous)
        d_x²-y²:  I ∝ |(d²/dx² - d²/dy²) psi / 2|²
        d_z²   :  I ∝ |(3 kappa^-2 d²/dz² - 1) psi / 2|²

    A PARCHG/cube stores only rho = Σ|psi|², so psi is approximated by
    sqrt(rho) — exact when one state (or one common decay) dominates the
    vacuum tail, the same single-state approximation the whole
    Tersoff-Hamann image rests on.  Every derivative is normalised by
    kappa, so z-character orbitals (s, p_z, d_z²) give the SAME image on
    a laterally flat exponential tail, while orbitals with lateral
    character (p_x/y, d_xy, d_xz, d_yz, d_x²-y²) image lateral
    GRADIENTS: they are dark wherever the surface is locally flat —
    that is their physics, not a bug (expect missed pixels there in
    constant-current mode).

    Lateral derivatives use periodic central differences (the surface
    is periodic in x, y); z uses one-sided-at-boundary differences on
    the flipped (index 0 = vacuum) grid.  Grid axes are assumed
    orthogonal.  Signs are irrelevant since every expression is squared.
    """
    def dlat(f, d, axis):
        return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2.0 * d)

    def d2lat(f, d, axis):
        return (np.roll(f, -1, axis) - 2.0 * f + np.roll(f, 1, axis)) / d ** 2

    psi = np.sqrt(np.maximum(cube.data, 0.0))
    k, k2 = kappa, kappa ** 2
    if orbital == "pz":
        data = (np.gradient(psi, cube.dz, axis=2) / k) ** 2
    elif orbital == "px":
        data = (dlat(psi, cube.dx, 0) / k) ** 2
    elif orbital == "py":
        data = (dlat(psi, cube.dy, 1) / k) ** 2
    elif orbital == "dz2":
        d2z = np.gradient(np.gradient(psi, cube.dz, axis=2), cube.dz, axis=2)
        data = (0.5 * (3.0 * d2z / k2 - psi)) ** 2
    elif orbital == "dxz":
        data = (np.gradient(dlat(psi, cube.dx, 0), cube.dz, axis=2) / k2) ** 2
    elif orbital == "dyz":
        data = (np.gradient(dlat(psi, cube.dy, 1), cube.dz, axis=2) / k2) ** 2
    elif orbital == "dxy":
        data = (dlat(dlat(psi, cube.dx, 0), cube.dy, 1) / k2) ** 2
    elif orbital == "dx2y2":
        data = (0.5 * (d2lat(psi, cube.dx, 0) - d2lat(psi, cube.dy, 1))
                / k2) ** 2
    else:
        raise ValueError(f"Unknown tip orbital {orbital!r}")
    return replace(cube, data=data)


def _log_linear_fraction(greater: float, smaller: float, rho: float) -> float:
    """Fractional distance of the rho-crossing back from the `greater` plane.

    Interpolates in ln(rho): exact when the density decays exponentially
    between adjacent planes, which is the physical behaviour in vacuum.
    Linear-in-rho interpolation places the crossing systematically on the
    vacuum side by up to ~kappa*dz^2/4 because the exponential is convex.
    Falls back to linear when a bracketing value is non-positive
    (noise-floor voxels in far vacuum).
    """
    if greater > 0.0 and smaller > 0.0:
        return float(
            (np.log(greater) - np.log(rho))
            / (np.log(greater) - np.log(smaller))
        )
    return float((greater - rho) / (greater - smaller))


def _constant_current(
    cube: CubeData, rho: float, zcut: float = 0.0, missed_as_nan: bool = False
) -> tuple[np.ndarray, int]:
    """Compute constant-current STM image.

    For each (x, y) grid point, find the z-height where the electron density
    first exceeds *rho* (scanning from the vacuum side).  The returned plane
    contains the apparent height values.
    """
    z_total = cube.nz * cube.dz
    zmax = z_total - zcut
    # Minimum z threshold: at least 1 grid point, but not more than 10% of cell
    z_floor = min(cube.dz, z_total * 0.1)
    plane = np.empty((cube.nx, cube.ny))
    missed_val = np.nan if missed_as_nan else zmax
    missed = 0

    for i in range(cube.nx):
        for j in range(cube.ny):
            itmp = np.argmax(cube.data[i, j, :] > rho)
            z_val = itmp * cube.dz
            if z_val < z_floor or z_val > zmax:
                plane[i, j] = missed_val
                missed += 1
            else:
                # Log-linear interpolation between the bracketing planes
                greater = cube.data[i, j, itmp]
                smaller = cube.data[i, j, itmp - 1]
                frac = _log_linear_fraction(greater, smaller, rho)
                plane[i, j] = cube.dz * (itmp - frac)

    # Invert so that higher density → higher apparent height
    plane = cube.dz * cube.nz - plane
    return plane, missed


def _constant_height(cube: CubeData, height: float) -> np.ndarray:
    """Compute constant-height STM image.

    Returns the electron density at a fixed probe plane.  NOTE on
    semantics: `height` has always been applied to the z-FLIPPED data
    (index 0 = vacuum), so it is the depth measured from the vacuum-side
    top of the box, not "above the bottom of the slab" as the old
    docstring claimed.  The convention is kept for backward
    compatibility.

    The density is interpolated log-linearly between the two bracketing
    grid planes (a nearest-plane snap would quantise the probe height
    by dz).
    """
    fidx = height / cube.dz
    i0 = int(np.clip(np.floor(fidx), 0, cube.nz - 2))
    t = float(np.clip(fidx - i0, 0.0, 1.0))
    a = cube.data[:, :, i0]
    b = cube.data[:, :, i0 + 1]
    both_pos = (a > 0) & (b > 0)
    safe_a = np.where(both_pos, a, 1.0)
    safe_b = np.where(both_pos, b, 1.0)
    log_interp = np.exp((1 - t) * np.log(safe_a) + t * np.log(safe_b))
    return np.where(both_pos, log_interp, (1 - t) * a + t * b)


def _real_space_projection(
    shape: tuple[int, int],
    cell: np.ndarray,
    repeat: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map grid indices to real-space Cartesian coordinates.

    Uses a vectorised meshgrid + matrix multiply instead of the original
    double loop.

    Parameters
    ----------
    shape : (rows, cols)
        Shape of the (tiled) image data.
    cell : array-like, shape (3, 3)
        Unit cell vectors (Angstrom).
    repeat : (r0, r1)
        Number of unit-cell repeats.  After the data transpose in
        :func:`simulate`, ``repeat[0]`` tiles along cell[1] (image rows)
        and ``repeat[1]`` tiles along cell[0] (image columns).

    Returns
    -------
    xarray, yarray : np.ndarray
        2-D coordinate arrays matching *shape*.
    """
    nrows, ncols = shape  # after transpose: rows=y-grid, cols=x-grid
    cell = np.asarray(cell)

    # 2-D cell vectors scaled by repeats
    #   repeat[1] scales cell[0] (columns/x), repeat[0] scales cell[1] (rows/y)
    cell_x = cell[0, :2] * repeat[1]  # x-direction cell vector
    cell_y = cell[1, :2] * repeat[0]  # y-direction cell vector

    # Fractional coordinates: cols map to x (cell[0]), rows map to y (cell[1])
    frac_x = np.linspace(0, 1, ncols)  # x fractions along columns
    frac_y = np.linspace(0, 1, nrows)  # y fractions along rows

    # Build 2-D coordinate arrays with correct orientation for pcolormesh:
    # X[i,j] must increase along j (columns), Y[i,j] along i (rows)
    fx, fy = np.meshgrid(frac_x, frac_y)  # default indexing="xy"

    # Transform fractional → Cartesian
    # Each point: cart = frac_x * cell_x + frac_y * cell_y
    xarray = fx * cell_x[0] + fy * cell_y[0]
    yarray = fx * cell_x[1] + fy * cell_y[1]

    return xarray, yarray
