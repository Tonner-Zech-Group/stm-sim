"""Core STM simulation: constant-current, constant-height, and real-space projection."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from .defaults import (
    DEFAULT_COLORMAP,
    DEFAULT_HEIGHT,
    DEFAULT_MODE,
    DEFAULT_RADIUS,
    DEFAULT_REPEAT,
    DEFAULT_RHO,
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
    """

    imdata: np.ndarray
    xarray: np.ndarray
    yarray: np.ndarray
    mode: str
    parameter: float
    missed: int = 0


@dataclass
class STMParams:
    """Parameters controlling the STM simulation."""

    mode: str = DEFAULT_MODE
    rho: float = DEFAULT_RHO
    height: float = DEFAULT_HEIGHT
    repeat: tuple[int, int] = DEFAULT_REPEAT
    radius: float = DEFAULT_RADIUS
    convolve_3d: bool = False
    zoom: int = DEFAULT_ZOOM
    colormap: str = DEFAULT_COLORMAP
    zcut: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("constant_current", "constant_height"):
            raise ValueError(
                f"Unknown mode {self.mode!r}; "
                "use 'constant_current' or 'constant_height'"
            )
        if self.radius < 0:
            raise ValueError(
                f"radius must be non-negative, got {self.radius!r}"
            )


def simulate(cube: CubeData, params: STMParams | None = None) -> STMResult:
    """Run a full STM simulation: compute image, tile, project, smooth.

    Parameters
    ----------
    cube : CubeData
        Parsed cube file (from :func:`stm_sim.io.read_cube`).
    params : STMParams, optional
        Simulation parameters.  Uses defaults if *None*.

    Returns
    -------
    STMResult
    """
    if params is None:
        params = STMParams()

    # Optional 3D sphere convolution on the LDOS — physically the
    # correct finite-tip model, but cubic in the kernel half-extent and
    # often too heavy for interactive use. Default is the 2D disk
    # applied to the projected image (further down), which matches the
    # placement of the old Gaussian smoothing.
    if params.convolve_3d:
        working = _convolve_sphere(cube, params.radius)
    else:
        working = cube

    if params.mode == "constant_current":
        imdata, missed = _constant_current(working, params.rho, params.zcut)
    else:
        imdata, missed = _constant_height(working, params.height), 0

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

    # 2D disk smoothing on the projected image (default path). Skipped
    # when the 3D sphere already smoothed the LDOS, or when radius=0.
    # `imdata` is in matplotlib orientation: axis 0 = y (spacing dy),
    # axis 1 = x (spacing dx).
    if not params.convolve_3d and params.radius > 0:
        kernel2d = _disk_kernel(params.radius, cube.dy, cube.dx)
        if kernel2d.size > 1:
            imdata = ndimage.convolve(imdata, kernel2d, mode="wrap")

    # Interpolation zoom
    imdata = ndimage.zoom(imdata, params.zoom, order=3)
    xarray = ndimage.zoom(xarray, params.zoom, order=3)
    yarray = ndimage.zoom(yarray, params.zoom, order=3)

    return STMResult(
        imdata=imdata,
        xarray=xarray,
        yarray=yarray,
        mode=params.mode,
        parameter=params.rho if params.mode == "constant_current" else params.height,
        missed=missed,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _constant_current(
    cube: CubeData, rho: float, zcut: float = 0.0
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
    missed = 0

    for i in range(cube.nx):
        for j in range(cube.ny):
            itmp = np.argmax(cube.data[i, j, :] > rho)
            z_val = itmp * cube.dz
            if z_val < z_floor or z_val > zmax:
                plane[i, j] = zmax
                missed += 1
            else:
                # Linear interpolation between the two bracketing grid points
                greater = cube.data[i, j, itmp]
                smaller = cube.data[i, j, itmp - 1]
                plane[i, j] = cube.dz * (itmp - (greater - rho) / (greater - smaller))

    # Invert so that higher density → higher apparent height
    plane = cube.dz * cube.nz - plane
    return plane, missed


def _constant_height(cube: CubeData, height: float) -> np.ndarray:
    """Compute constant-height STM image.

    Returns the electron density at a fixed *height* (Angstrom) above the
    bottom of the slab.
    """
    grid_idx = int(round(height / cube.dz))
    grid_idx = np.clip(grid_idx, 0, cube.nz - 1)
    return cube.data[:, :, grid_idx].copy()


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


def _sphere_kernel(
    radius: float, dx: float, dy: float, dz: float
) -> np.ndarray:
    """Build a 3D ball-shaped convolution kernel of physical radius.

    Half-extents per axis are ``floor(radius/d_axis)`` grid points, so
    grid points whose centre is inside the sphere of physical radius
    ``radius`` (Å) contribute. The kernel is normalised to unit sum so
    the convolution preserves the local mean (isotropic moving average
    over the spherical neighbourhood).

    Parameters
    ----------
    radius : float
        Physical sphere radius in Angstrom.
    dx, dy, dz : float
        Grid spacings in Angstrom per grid point.

    Returns
    -------
    np.ndarray
        Shape ``(2*nx+1, 2*ny+1, 2*nz+1)`` float array; outside-the-sphere
        entries are zero, inside entries sum to 1.
    """
    # Half-extents along each axis: largest integer k with k*d <= radius.
    # The small epsilon keeps the boundary ring (k*d == radius) inside the
    # sphere when the ratio is an exact integer but rounds down in floats
    # (e.g. radius=1.4, d=0.1 evaluates to 13.999... instead of 14.0).
    eps = 1e-9
    nx = int(np.floor(radius / dx + eps))
    ny = int(np.floor(radius / dy + eps))
    nz = int(np.floor(radius / dz + eps))
    ii = np.arange(-nx, nx + 1) * dx
    jj = np.arange(-ny, ny + 1) * dy
    kk = np.arange(-nz, nz + 1) * dz
    II, JJ, KK = np.meshgrid(ii, jj, kk, indexing="ij")
    inside = (II ** 2 + JJ ** 2 + KK ** 2) <= radius ** 2
    kernel = inside.astype(float)
    total = kernel.sum()
    if total > 0:
        kernel /= total
    return kernel


def _disk_kernel(
    radius: float, d0: float, d1: float
) -> np.ndarray:
    """Build a 2D disk-shaped convolution kernel of physical radius.

    Half-extents per axis are ``floor(radius/d_axis + eps)`` grid
    points. The kernel is normalised to unit sum so the convolution
    preserves the local mean (isotropic moving average over the disk).

    Parameters
    ----------
    radius : float
        Physical disk radius in Angstrom.
    d0, d1 : float
        Grid spacings in Angstrom per grid point along axis 0 and 1
        of the array the kernel will convolve. For an ``imdata`` in
        matplotlib orientation ``(y, x)``, pass ``cube.dy, cube.dx``.

    Returns
    -------
    np.ndarray
        Shape ``(2*n0+1, 2*n1+1)`` float array; outside-the-disk entries
        are zero, inside entries sum to 1.
    """
    eps = 1e-9
    n0 = int(np.floor(radius / d0 + eps))
    n1 = int(np.floor(radius / d1 + eps))
    ii = np.arange(-n0, n0 + 1) * d0
    jj = np.arange(-n1, n1 + 1) * d1
    II, JJ = np.meshgrid(ii, jj, indexing="ij")
    inside = (II ** 2 + JJ ** 2) <= radius ** 2
    kernel = inside.astype(float)
    total = kernel.sum()
    if total > 0:
        kernel /= total
    return kernel


def _convolve_sphere(cube: CubeData, radius: float) -> CubeData:
    """Convolve the volumetric LDOS with a sphere of physical radius.

    Replaces the old 2D Gaussian smoothing step. Operating on the full
    3D dataset before projection is the physically correct model of a
    finite spherical STM tip in the Tersoff-Hamann approximation.

    Returns a new :class:`CubeData` with the smoothed ``data`` and all
    other fields shared with the input.

    Short-circuits (returns the input unchanged) when ``radius <= 0`` or
    when the sphere fits inside a single voxel along every axis (kernel
    shape ``(1, 1, 1)``). If the sphere is wider than the voxel along
    some axes but narrower than the voxel along others, the kernel is
    effectively lower-dimensional along the collapsed axes — the
    convolution still runs and acts as a sphere within the surviving
    axes; that is the best the grid resolution supports.
    """
    if radius <= 0:
        return cube
    kernel = _sphere_kernel(radius, cube.dx, cube.dy, cube.dz)
    if kernel.size <= 1:
        return cube
    # mode='wrap' is correct in xy (the slab is periodic) and acceptable
    # in z when the slab is centered with vacuum > radius on both sides.
    smoothed = ndimage.convolve(cube.data, kernel, mode="wrap")
    return replace(cube, data=smoothed)
