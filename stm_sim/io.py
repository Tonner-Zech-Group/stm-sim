"""Read volumetric data from Gaussian cube files using ASE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io.cube import read_cube_data


@dataclass
class CubeData:
    """Parsed cube file contents.

    Attributes
    ----------
    data : np.ndarray
        3-D volumetric data array, shape ``(nx, ny, nz)``.
    atoms : Atoms
        ASE Atoms object with cell and positions (Angstrom).
    nx, ny, nz : int
        Grid dimensions.
    dx, dy, dz : float
        Grid spacing along each cell axis (Angstrom).
    """

    data: np.ndarray
    atoms: Atoms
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
    data, atoms = read_cube_data(str(path))

    # Flip z so index 0 = vacuum (far from surface)
    data = data[:, :, ::-1]

    cell = atoms.cell
    cell_lengths = [np.linalg.norm(vec) for vec in cell]
    nx, ny, nz = data.shape

    return CubeData(
        data=data,
        atoms=atoms,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=cell_lengths[0] / nx,
        dy=cell_lengths[1] / ny,
        dz=cell_lengths[2] / nz,
    )
