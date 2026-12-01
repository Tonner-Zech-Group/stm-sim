"""Tests for stm_sim.io — cube file reading."""

import numpy as np

from stm_sim.io import read_cube, read_parchg, read_volumetric


def _write_parchg(path, ng=(8, 8, 12), cell=(6.0, 6.0, 10.0)):
    """Write a minimal VASP PARCHG/CHGCAR (1 Ge atom, gaussian blob)."""
    gx, gy, gz = np.meshgrid(*[np.linspace(0, 1, n, endpoint=False) for n in ng],
                             indexing="ij")
    rho = np.exp(-(((gx - .5) ** 2 + (gy - .5) ** 2 + (gz - .5) ** 2) / 0.02))
    chg = (rho * (cell[0] * cell[1] * cell[2])).ravel(order="F")
    lines = ["parchg test", "1.0", f"  {cell[0]} 0 0", f"  0 {cell[1]} 0",
             f"  0 0 {cell[2]}", "Ge", "1", "Direct", "0.5 0.5 0.5", "",
             f" {ng[0]} {ng[1]} {ng[2]}",
             " ".join(f"{v:.6E}" for v in chg)]
    path.write_text("\n".join(lines) + "\n")
    return ng


def test_read_parchg_shape_and_atoms(tmp_path):
    p = tmp_path / "PARCHG"
    ng = _write_parchg(p)
    cd = read_parchg(p)
    assert cd.data.shape == ng
    assert len(cd.atoms) == 1 and cd.atoms.get_chemical_symbols() == ["Ge"]
    assert cd.data.min() >= 0.0            # density non-negative
    assert np.isclose(cd.dz, 10.0 / ng[2])


def test_read_volumetric_autodetects_parchg(tmp_path):
    p = tmp_path / "PARCHG"; _write_parchg(p)
    # auto-detect by name -> parchg; explicit format on an odd name also works
    assert read_volumetric(p).data.shape == read_parchg(p).data.shape
    q = tmp_path / "density.dat"; _write_parchg(q)
    assert read_volumetric(q, "parchg").data.shape == read_parchg(p).data.shape


def test_read_cube_shape(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    assert cube.nx == 42
    assert cube.ny == 37
    assert cube.nz == 30
    assert cube.data.shape == (42, 37, 30)


def test_read_cube_atoms(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    assert len(cube.atoms) == 2
    symbols = cube.atoms.get_chemical_symbols()
    assert symbols == ["C", "C"]


def test_read_cube_cell(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    cell_lengths = [np.linalg.norm(v) for v in cube.atoms.cell]
    # 42 voxels * 0.105835 Bohr * 0.529177 Ang/Bohr ≈ 2.35 Ang
    # but ASE converts automatically, so check reasonable range
    for length in cell_lengths:
        assert 1.0 < length < 10.0, f"Cell length {length} out of expected range"


def test_read_cube_grid_spacing(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    assert cube.dx > 0
    assert cube.dy > 0
    assert cube.dz > 0


def test_read_cube_data_positive(ldos_cube_path):
    """LDOS data should be non-negative."""
    cube = read_cube(ldos_cube_path)
    assert np.all(cube.data >= 0)


def test_read_cube_zflip(ldos_cube_path):
    """Verify the z-axis was flipped (vacuum side at index 0)."""
    cube = read_cube(ldos_cube_path)
    # For the graphene slab, the density at the vacuum edge (index 0)
    # should be lower than near the slab centre
    vacuum_avg = np.mean(cube.data[:, :, 0])
    centre_avg = np.mean(cube.data[:, :, cube.nz // 2])
    assert vacuum_avg < centre_avg


def test_read_cube_has_origin(ldos_cube_path):
    """Origin should be a 3-element array matching the cube file header."""
    cube = read_cube(ldos_cube_path)
    assert cube.origin.shape == (3,)
    # Test cube has origin ≈ (-2.17, -1.91, -1.53) Angstrom
    np.testing.assert_allclose(cube.origin, [-2.17, -1.905, -1.535], atol=0.01)


def test_read_cube_positions_origin_subtracted(ldos_cube_path):
    """After origin subtraction, positions should be shifted into the
    grid-relative frame (positive coordinates near the cell)."""
    cube = read_cube(ldos_cube_path)
    # Origin was subtracted, so positions should be offset from absolute
    shifted = cube.atoms.positions[:, :2]
    # All coordinates should be positive (origin is negative for this file)
    assert np.all(shifted > 0), "Positions should be positive after origin subtraction"


def test_read_cube_z_centered(ldos_cube_path):
    """`read_cube` centres the atom z-range at cell_z / 2 within one
    grid step (the shift is rounded to a whole `dz`)."""
    cube = read_cube(ldos_cube_path)
    cell_z = cube.dz * cube.nz
    z = cube.atoms.positions[:, 2]
    midpoint = 0.5 * (float(z.min()) + float(z.max()))
    # Rounding to nearest grid point bounds the residual by dz/2.
    assert abs(midpoint - cell_z / 2) <= cube.dz / 2 + 1e-9, (
        f"Atom z-midpoint {midpoint:.3f} not centred at {cell_z / 2:.3f} "
        f"within {cube.dz / 2:.3f}"
    )


def test_read_cube_centering_preserves_density_total(ldos_cube_path):
    """Rolling the data along z is a permutation — total LDOS is invariant."""
    import ase.io
    raw = ase.io.read(str(ldos_cube_path), format="cube",
                      read_data=True, full_output=True)
    raw_total = float(np.asarray(raw["data"]).sum())
    cube = read_cube(ldos_cube_path)
    assert np.isclose(float(cube.data.sum()), raw_total, rtol=1e-10)
