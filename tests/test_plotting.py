"""Tests for stm_sim.plotting — image rendering."""

from pathlib import Path

import matplotlib
import matplotlib.collections
import numpy as np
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


def test_overlay_atoms_present(ldos_cube_path):
    """Atom overlay should produce visible atoms for various repeats."""
    cube = read_cube(ldos_cube_path)
    for rep in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        result = simulate(
            cube, STMParams(sigma=1, zoom=1, rho=1e-3, repeat=rep)
        )
        fig = render(result, atoms=cube.atoms, repeat=rep)
        ax = fig.axes[0]
        scatters = [c for c in ax.collections
                    if isinstance(c, matplotlib.collections.PathCollection)]
        assert len(scatters) > 0, f"No scatter found for repeat={rep}"
        offsets = scatters[-1].get_offsets()
        # At minimum, each tile should have atoms visible
        assert len(offsets) >= len(cube.atoms), (
            f"repeat={rep}: expected >= {len(cube.atoms)} atoms, got {len(offsets)}"
        )


def test_overlay_bond_lengths(ldos_cube_path):
    """Bonds in the overlay should be at physical bond lengths, not
    spurious long-range connections from wrapping artefacts."""
    cube = read_cube(ldos_cube_path)
    result = simulate(
        cube, STMParams(mode="constant_height", height=1.0, sigma=1, zoom=1)
    )
    fig = render(result, atoms=cube.atoms, repeat=(2, 2))
    ax = fig.axes[0]
    # Extract bond lines (Line2D objects)
    lines = [l for l in ax.get_lines()]
    bond_lengths = []
    for line in lines:
        xd, yd = line.get_xdata(), line.get_ydata()
        if len(xd) == 2:
            bond_lengths.append(np.sqrt((xd[1]-xd[0])**2 + (yd[1]-yd[0])**2))
    assert len(bond_lengths) > 0, "No bonds found"
    # All bonds should be near the C-C bond length (1.42 Å), not spurious
    for bl in bond_lengths:
        assert bl < 1.6, f"Bond length {bl:.2f} Å is too long (wrapping artefact?)"
