"""Read volumetric data (Gaussian cube or VASP PARCHG/CHGCAR) via ASE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

# --- auto constant-current density (ported from dynaSTM) -------------------
# The "best rho" is the geometric mean of the density in a shell 2.2-5.5 Å above
# the surface envelope, restricted to signal well above the vacuum noise floor.
_NOISE_FACTOR = 20.0            # keep only rho > NOISE_FACTOR * noise floor
_ZWIN_LO, _ZWIN_HI = 2.2, 5.5  # fit shell above the local surface envelope (Å)
_CONE_SLOPE = 0.75             # envelope: z_top(x,y) = max_a(z_a - slope * d_lat)


def noise_floor(data: np.ndarray, cell_z: float) -> float:
    """Std of the density in the emptiest z-plane region (deep vacuum)."""
    nz = data.shape[2]
    zg = np.arange(nz) * cell_z / nz
    prof = np.abs(data).mean(axis=(0, 1))
    k0 = int(np.argmin(prof))
    sel = (zg > zg[k0] - 1.0) & (zg < zg[k0] + 1.0)
    return float(data[:, :, sel].std())


def _surface_envelope(positions, lx, ly, nx, ny):
    xs = np.arange(nx) * lx / nx
    ys = np.arange(ny) * ly / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    env = np.full((nx, ny), -np.inf)
    for x0, y0, z0 in positions:
        dx = X - x0; dx -= lx * np.round(dx / lx)
        dy = Y - y0; dy -= ly * np.round(dy / ly)
        env = np.maximum(env, z0 - _CONE_SLOPE * np.hypot(dx, dy))
    return env


def auto_iso(data: np.ndarray, atoms: Atoms, cell_lengths) -> float | None:
    """dynaSTM 'best rho': geometric mean of the density in a shell 2.2-5.5 Å
    above the surface envelope, restricted to rho > 20 x noise floor.

    Returns None if too few points qualify (caller falls back to a fixed rho).
    Must be called with *data* and *atoms* in the same (grid) frame."""
    lx, ly, lz = (float(c) for c in cell_lengths)
    nx, ny, nz = data.shape
    if lz <= 0 or nx < 2 or ny < 2:
        return None
    noise = noise_floor(data, lz)
    env = _surface_envelope(atoms.get_positions(), lx, ly, nx, ny)
    zg = np.arange(nz) * lz / nz
    mask = ((zg[None, None, :] > env[:, :, None] + _ZWIN_LO)
            & (zg[None, None, :] < env[:, :, None] + _ZWIN_HI)
            & (data > _NOISE_FACTOR * noise))
    y = data[mask]
    if y.size < 100:
        return None
    return float(np.exp(np.mean(np.log(y))))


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
    auto_rho: float | None = None   # dynaSTM-style auto constant-current iso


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
    return _finalize(data, atoms, origin)


def read_parchg(path: str | Path) -> CubeData:
    """Read a VASP ``PARCHG`` / ``CHGCAR`` file and return structured data.

    Uses ASE's :class:`~ase.calculators.vasp.VaspChargeDensity`, which returns
    the density as electrons/Å³ (VASP stores ρ·V; ASE divides by the cell
    volume). The last image is used (for a spin-polarised file this is the last
    spin channel written; pass a pre-split single-density PARCHG for a specific
    band/spin). The grid origin is 0 (VASP grids start at the cell origin).
    Output matches :func:`read_cube` so the rest of the pipeline is unchanged.
    """
    from ase.calculators.vasp import VaspChargeDensity

    vcd = VaspChargeDensity(str(Path(path)))
    if not vcd.chg:
        raise ValueError(f"no charge-density grid found in {path}")
    data = np.asarray(vcd.chg[-1])          # (nx, ny, nz), e/Å³
    atoms = vcd.atoms[-1]
    origin = np.zeros(3)
    return _finalize(data, atoms, origin)


# extension / filename hints for format auto-detection
_PARCHG_HINTS = ("parchg", "chgcar", "chg")


def read_volumetric(path: str | Path, fmt: str = "auto") -> CubeData:
    """Read volumetric data, dispatching on *fmt* ('cube', 'parchg', or 'auto').

    'auto' picks PARCHG for files whose name contains PARCHG/CHGCAR/CHG or ends
    in ``.vasp``; otherwise cube.
    """
    p = Path(path)
    if fmt == "auto":
        name = p.name.lower()
        fmt = "parchg" if (any(h in name for h in _PARCHG_HINTS)
                           or p.suffix.lower() == ".vasp") else "cube"
    if fmt == "cube":
        return read_cube(p)
    if fmt == "parchg":
        return read_parchg(p)
    raise ValueError(f"unknown volumetric format: {fmt!r} (use cube|parchg|auto)")


def _finalize(data: np.ndarray, atoms: Atoms, origin: np.ndarray) -> CubeData:
    """Shared post-processing for cube/PARCHG: grid-frame shift, z-centre, flip."""
    # Shift atom positions into grid-relative frame so they align with the
    # volumetric data, which spans [0, cell_length] in each direction.
    # Positions are NOT wrapped into the cell here because the cube file
    # grid cell may differ from the crystal unit cell (e.g. hexagonal
    # crystal on an orthogonal grid).  The overlay handles periodicity
    # by generating explicit periodic images.
    atoms.positions -= origin

    # --- Z-centering -----------------------------------------------------
    # Shift the slab so the atom z-range sits at the centre of the cell
    # (equal vacuum above and below). The volumetric data is rolled by
    # the same integer number of grid points along axis 2 so the LDOS
    # stays co-registered with the atoms. Rounding the shift to a whole
    # grid point keeps atom translation (Å) and data roll (grid points)
    # in lock-step without sub-grid resampling.
    cell = atoms.cell
    cell_lengths = [np.linalg.norm(vec) for vec in cell]
    nx, ny, nz = data.shape
    dz = cell_lengths[2] / nz
    if len(atoms) > 0 and dz > 0:
        z = atoms.positions[:, 2]
        target = cell_lengths[2] / 2.0
        midpoint = 0.5 * (float(z.min()) + float(z.max()))
        n_shift = int(round((target - midpoint) / dz))
        if n_shift != 0:
            atoms.positions[:, 2] += n_shift * dz
            data = np.roll(data, n_shift, axis=2)

    # dynaSTM "best rho": compute on the centred data+atoms (co-registered),
    # before the z-flip, so the surface envelope aligns with the density.
    # None = too few qualifying points; simulate() raises if it is needed.
    arho = auto_iso(data, atoms, cell_lengths)

    # Flip z so index 0 = vacuum (far from surface)
    data = data[:, :, ::-1]

    return CubeData(
        data=data,
        atoms=atoms,
        origin=origin,
        nx=nx,
        ny=ny,
        nz=nz,
        dx=cell_lengths[0] / nx,
        dy=cell_lengths[1] / ny,
        dz=dz,
        auto_rho=arho,
    )
