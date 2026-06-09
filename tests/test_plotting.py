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
    result = simulate(cube, STMParams(radius=0, zoom=1, rho=1e-3))
    fig = render(result, atoms=cube.atoms)
    assert fig is not None
    assert len(fig.axes) >= 1


def test_render_to_bytes(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(radius=0, zoom=1, rho=1e-3))
    data = render_to_bytes(result, atoms=cube.atoms)
    # PNG magic bytes
    assert data[:4] == b"\x89PNG"
    assert len(data) > 1000


def test_save_png(ldos_cube_path, tmp_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(radius=0, zoom=1, rho=1e-3))
    outfile = tmp_path / "test_stm.png"
    save_png(result, outfile, atoms=cube.atoms, dpi=72)
    assert outfile.exists()
    assert outfile.stat().st_size > 1000


def test_render_without_atoms(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(radius=0, zoom=1, rho=1e-3))
    fig = render(result, show_atoms=False)
    assert fig is not None


def test_render_constant_height(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    result = simulate(
        cube, STMParams(mode="constant_height", height=1.0, radius=0, zoom=1)
    )
    fig = render(result, atoms=cube.atoms)
    assert fig is not None


def test_axes_have_angstrom_labels(ldos_cube_path):
    """The STM image axes should be labelled in Angstrom so cells of
    different sizes are visibly distinguishable."""
    cube = read_cube(ldos_cube_path)
    result = simulate(cube, STMParams(radius=0, zoom=1, rho=1e-3))
    fig = render(result, atoms=cube.atoms)
    ax = fig.axes[0]

    def has_angstrom(label):
        return "Å" in label or r"\AA" in label or "AA" in label

    assert has_angstrom(ax.get_xlabel()), (
        f"xlabel missing Å: {ax.get_xlabel()!r}"
    )
    assert has_angstrom(ax.get_ylabel()), (
        f"ylabel missing Å: {ax.get_ylabel()!r}"
    )


def test_overlay_atoms_present(ldos_cube_path):
    """Atom overlay should plot at least one point per atom in the
    tiled supercell handed to the overlay backend. We count total
    scatter *offsets* (plotted points) rather than scatter *handles*
    so the test doesn't depend on whether the backend draws one
    PathCollection per atom or batches them together."""
    cube = read_cube(ldos_cube_path)
    for rep in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        result = simulate(
            cube, STMParams(radius=0, zoom=1, rho=1e-3, repeat=rep)
        )
        fig = render(result, atoms=cube.atoms, repeat=rep)
        ax = fig.axes[0]
        scatters = [c for c in ax.collections
                    if isinstance(c, matplotlib.collections.PathCollection)]
        total_points = sum(len(s.get_offsets()) for s in scatters)
        expected_atoms = len(cube.atoms) * rep[0] * rep[1]
        assert total_points >= expected_atoms, (
            f"repeat={rep}: expected >= {expected_atoms} plotted atoms, "
            f"got {total_points}"
        )


def test_overlay_bond_lengths(ldos_cube_path):
    """Bonds in the overlay should be at physical bond lengths, not
    spurious long-range connections from wrapping artefacts.

    AtomsPlotter draws bonds either as ``LineCollection`` (gradient
    colours) or ``Line2D`` (matched colours, drawn via ``ax.plot``),
    so we check both.
    """
    cube = read_cube(ldos_cube_path)
    result = simulate(
        cube, STMParams(mode="constant_height", height=1.0, radius=0, zoom=1)
    )
    fig = render(result, atoms=cube.atoms, repeat=(2, 2))
    ax = fig.axes[0]

    bond_lengths = []

    # Line2D from ax.plot (matched-colour bonds)
    for line in ax.get_lines():
        xd, yd = line.get_xdata(), line.get_ydata()
        if len(xd) == 2:
            bond_lengths.append(
                float(np.hypot(xd[1] - xd[0], yd[1] - yd[0]))
            )

    # LineCollection from add_collection (gradient bonds). Each
    # collection holds many short segments along one bond; reduce
    # each collection to its start->end distance.
    for coll in ax.collections:
        if not isinstance(coll, matplotlib.collections.LineCollection):
            continue
        segments = coll.get_segments()
        if not len(segments):
            continue
        first = segments[0][0]
        last = segments[-1][-1]
        bond_lengths.append(
            float(np.hypot(last[0] - first[0], last[1] - first[1]))
        )

    assert len(bond_lengths) > 0, "No bonds found"
    for bl in bond_lengths:
        assert bl < 1.6, (
            f"Bond length {bl:.2f} Å is too long (wrapping artefact?)"
        )
