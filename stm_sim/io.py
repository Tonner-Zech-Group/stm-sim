"""Read volumetric data from Gaussian cube files using ASE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read as ase_read


@dataclass
class CubeData:
    """Parsed cube file contents.

    Attributes
    ----------
    data : np.ndarray
        3-D volumetric data array, shape ``(nx, ny, nz)``.
    atoms : Atoms
        ASE Atoms object with cell and positions (Angstrom).
        Positions are shifted to grid-relative coordinates (origin subtracted).
    origin : np.ndarray
        Grid origin in Angstrom, shape ``(3,)``.
    nx, ny, nz : int
        Grid dimensions.
    dx, dy, dz : float
        Grid spacing along each cell axis (Angstrom).
    """

    data: np.ndarray
    atoms: Atoms
    origin: np.ndarray
    nx: int
    ny: int
    nz: int
    dx: float
    dy: float
    dz: float


def read_cube(path: str | Path) -> CubeData:
    """Read a Gaussian cube file and return structured data.

    The volumetric data is **not** normalised (raw values from the cube file).
    The z-axis is flipped so that index 0 corresponds to the vacuum side,
    which is the convention expected by the constant-current algorithm.

    Parameters
    ----------
    path : str or Path
        Path to the ``.cube`` file.

    Returns
    -------
    CubeData
    """
    path = Path(path)
    dct = ase_read(str(path), format='cube', read_data=True, full_output=True)
    data = dct['data']
    atoms = dct['atoms']
    origin = np.asarray(dct['origin'])  # (3,) in Angstrom

    # Shift atom positions into grid-relative frame so they align with the
    # volumetric data, which spans [0, cell_length] in each direction.
    # Positions are NOT wrapped into the cell here because the cube file
    # grid cell may differ from the crystal unit cell (e.g. hexagonal
    # crystal on an orthogonal grid).  The overlay handles periodicity
    # by generating explicit periodic images.
    atoms.positions -= origin

    # Flip z so index 0 = vacuum (far from surface)
    data = data[:, :, ::-1]

    cell = atoms.cell
    cell_lengths = [np.linalg.norm(vec) for vec in cell]
    nx, ny, nz = data.shape

    return CubeData(
        data=data,
        atoms=atoms,
        origin=origin,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=cell_lengths[0] / nx,
        dy=cell_lengths[1] / ny,
        dz=cell_lengths[2] / nz,
    )
