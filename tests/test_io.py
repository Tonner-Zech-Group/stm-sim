"""Tests for stm_sim.io — cube file reading."""

import numpy as np

from stm_sim.io import read_cube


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
