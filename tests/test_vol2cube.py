"""Tests for stm_sim.vol2cube — TAPE41-to-cube conversion."""

from pathlib import Path

import numpy as np
import pytest

from stm_sim.vol2cube import (
    HAS_PLAMS,
    _read_atoms_from_kf,
    convert_tape41,
)

pytestmark = pytest.mark.skipif(not HAS_PLAMS, reason="plams not installed")

TAPE41_PATH = Path(__file__).parent / "test_data" / "TAPE41"


def test_read_atoms_from_kf():
    from scm.plams.tools.kftools import KFFile

    kf = KFFile(str(TAPE41_PATH))
    atoms = _read_atoms_from_kf(kf)
    assert len(atoms) == 2
    assert atoms.get_chemical_symbols() == ["C", "C"]
    # Positions should be in Angstrom, reasonable range
    assert np.all(np.abs(atoms.positions) < 5.0)


def test_convert_tape41(tmp_path):
    written = convert_tape41(TAPE41_PATH, output_dir=tmp_path)
    assert len(written) >= 1
    for p in written:
        assert p.exists()
        assert p.suffix == ".cube"
        assert p.stat().st_size > 100


def test_convert_tape41_specific_volume(tmp_path):
    written = convert_tape41(TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path)
    assert len(written) == 1
    assert "LDOS" in written[0].name


def test_converted_cube_readable(tmp_path):
    """Verify the generated cube file can be read back by stm_sim.io."""
    from stm_sim.io import read_cube

    written = convert_tape41(TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path)
    cube = read_cube(written[0])
    assert cube.nx == 42
    assert cube.ny == 37
    assert cube.nz == 30
    assert len(cube.atoms) == 2


def test_convert_with_centering(tmp_path):
    written = convert_tape41(
        TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path, do_centering=True
    )
    from stm_sim.io import read_cube

    cube = read_cube(written[0])
    # vol2cube centering puts the atom centroid at zero.  read_cube keeps
    # that laterally (it only subtracts the origin), but along z it
    # re-centres the slab on the cell midpoint, rounded to a whole grid
    # step -- so z is checked against the midpoint within dz/2.
    centroid_abs = cube.atoms.positions.mean(axis=0) + cube.origin
    assert np.allclose(centroid_abs[:2], 0.0, atol=1e-6)
    z = cube.atoms.positions[:, 2]
    z_mid = 0.5 * (z.min() + z.max())
    assert abs(z_mid - cube.atoms.cell[2, 2] / 2) <= cube.dz / 2 + 1e-9


def test_convert_with_flip(tmp_path):
    from stm_sim.io import read_cube

    (tmp_path / "normal").mkdir()
    written_normal = convert_tape41(
        TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path / "normal"
    )
    (tmp_path / "flipped").mkdir()
    written_flipped = convert_tape41(
        TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path / "flipped", do_flip=True
    )
    normal = read_cube(written_normal[0])
    flipped = read_cube(written_flipped[0])
    # y-coordinates in absolute frame should be negated
    # (read_cube subtracts origin from both, but origin is the same)
    normal_abs_y = normal.atoms.positions[:, 1] + normal.origin[1]
    flipped_abs_y = flipped.atoms.positions[:, 1] + flipped.origin[1]
    assert np.allclose(np.sort(normal_abs_y), np.sort(-flipped_abs_y))


def test_full_pipeline(tmp_path):
    """End-to-end: TAPE41 → cube → simulate → PNG."""
    from stm_sim.core import STMParams, simulate
    from stm_sim.plotting import render_to_bytes

    written = convert_tape41(TAPE41_PATH, volumes=["LDOS"], output_dir=tmp_path)
    from stm_sim.io import read_cube

    cube = read_cube(written[0])
    result = simulate(cube, STMParams(mode="constant_height", height=0.5, radius=0, zoom=1))
    img = render_to_bytes(result, atoms=cube.atoms)
    assert img[:4] == b"\x89PNG"
    assert len(img) > 1000
