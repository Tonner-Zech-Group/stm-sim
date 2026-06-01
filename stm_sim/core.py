"""Core STM simulation: constant-current, constant-height, and real-space projection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .defaults import (
    DEFAULT_COLORMAP,
    DEFAULT_HEIGHT,
    DEFAULT_MODE,
    DEFAULT_REPEAT,
    DEFAULT_RHO,
    DEFAULT_SIGMA,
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
    sigma: float = DEFAULT_SIGMA
    zoom: int = DEFAULT_ZOOM
    colormap: str = DEFAULT_COLORMAP
    zcut: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("constant_current", "constant_height"):
            raise ValueError(
                f"Unknown mode {self.mode!r}; "
                "use 'constant_current' or 'constant_height'"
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

    if params.mode == "constant_current":
        imdata, missed = _constant_current(cube, params.rho, params.zcut)
    else:
        imdata, missed = _constant_height(cube, params.height), 0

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

    # Gaussian smoothing
    imdata = ndimage.gaussian_filter(imdata, sigma=params.sigma, order=0)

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
