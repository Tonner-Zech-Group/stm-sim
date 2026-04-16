"""Tests for stm_sim.plotting — image rendering."""

from pathlib import Path

import matplotlib
import matplotlib.collections
matplotlib.use("Agg")

from stm_sim.core import STMParams, simulate
from stm_sim.io import read_cube
from stm_sim.plotting import render, render_to_bytes, save_png


def test_render_returns_figure(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(sigma=1, zoom=1, rho=1e-3))
    fig = render(result, atoms=cube.atoms)
    assert fig is not None
    assert len(fig.axes) >= 1


def test_render_to_bytes(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(sigma=1, zoom=1, rho=1e-3))
    data = render_to_bytes(result, atoms=cube.atoms)
    # PNG magic bytes
    assert data[:4] == b"\x89PNG"
    assert len(data) > 1000


def test_save_png(ldos_cube_path, tmp_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(sigma=1, zoom=1, rho=1e-3))
    outfile = tmp_path / "test_stm.png"
    save_png(result, outfile, atoms=cube.atoms, dpi=72)
    assert outfile.exists()
    assert outfile.stat().st_size > 1000


def test_render_without_atoms(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(sigma=1, zoom=1, rho=1e-3))
    fig = render(result, show_atoms=False)
    assert fig is not None


def test_render_constant_height(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(
        cube, STMParams(mode="constant_height", height=1.0, sigma=1, zoom=1)
    )
    fig = render(result, atoms=cube.atoms)
    assert fig is not None


def test_overlay_atom_count_asymmetric_repeat(ldos_cube_path):
    """Atom overlay with asymmetric repeat should produce correct count."""
    cube = read_cube(ldos_cube_path)
    n_atoms = len(cube.atoms)
    for rep in [(1, 2), (2, 1), (2, 3)]:
        result = simulate(
            cube, STMParams(sigma=1, zoom=1, rho=1e-3, repeat=rep)
        )
        fig = render(result, atoms=cube.atoms, repeat=rep)
        ax = fig.axes[0]
        # The scatter collection is the last PathCollection on the axes
        scatters = [c for c in ax.collections
                    if isinstance(c, matplotlib.collections.PathCollection)]
        assert len(scatters) > 0, f"No scatter found for repeat={rep}"
        offsets = scatters[-1].get_offsets()
        expected = n_atoms * rep[0] * rep[1]
        assert len(offsets) == expected, (
            f"repeat={rep}: expected {expected} atoms, got {len(offsets)}"
        )
