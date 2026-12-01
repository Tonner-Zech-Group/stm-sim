"""Tests for stm_sim.plotting — image rendering."""

from pathlib import Path

import matplotlib
import matplotlib.collections
import numpy as np
matplotlib.use("Agg")

from stm_sim.core import STMParams, simulate
from stm_sim.io import read_cube
from stm_sim.plotting import _overlay_cutoff, render, render_to_bytes, save_png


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


def _synthetic_slab_and_adsorbate():
    """Build a synthetic Ge-slab-like structure with H termination and a
    physisorbed-style adsorbate, laid out along z like the real cyclooctyne/
    Ge(001) systems this cutoff was built for: four substrate layers ~0.6-0.8 A
    apart, H bottom termination bonded at ~1.55 A, and an adsorbate with a
    ~1.3 A vacuum gap to the surface (larger than any substrate inter-layer
    gap) so a naive "largest gap" search would wrongly cut below it.
    """
    pos, symbols = [], []
    # 4 Ge layers, 4 atoms each, spaced 0.7 A apart starting at z=10
    for layer, z in enumerate([10.0, 10.7, 11.4, 12.1]):
        for i in range(4):
            pos.append([i * 2.0, layer * 2.0, z])
            symbols.append("Ge")
    # H termination bonded directly under the bottom Ge layer
    for i in range(4):
        pos.append([i * 2.0, 0.0, 10.0 - 1.55])
        symbols.append("H")
    # Adsorbate floating above the top Ge layer with a 1.3 A vacuum gap
    top_ge_z = 12.1
    pos.append([4.0, 4.0, top_ge_z + 1.3])
    symbols.append("C")
    pos.append([4.0, 4.5, top_ge_z + 1.3 + 0.5])
    symbols.append("H")
    return np.array(pos), np.array(symbols)


def test_overlay_cutoff_auto_keeps_adsorbate_and_top_substrate():
    """The auto cutoff must never strip the substrate out from under an
    on-surface (non-embedded) adsorbate just because the adsorbate-to-surface
    vacuum gap is the largest gap in the window (the original bug: only the
    floating molecule survived, with nothing drawn underneath it)."""
    pos, symbols = _synthetic_slab_and_adsorbate()
    keep = _overlay_cutoff(pos, symbols, "auto")

    is_adsorbate = np.isin(symbols, ["C"]) | (
        (symbols == "H") & (pos[:, 2] > 11.0)
    )
    assert keep[is_adsorbate].all(), "adsorbate atoms must always be kept"

    top_ge = (symbols == "Ge") & (pos[:, 2] == 12.1)
    assert keep[top_ge].all(), "top substrate layer must survive the auto cutoff"


def test_overlay_cutoff_auto_drops_bonded_termination():
    """A minority-species atom bonded directly to the substrate (bottom H
    termination, ~1.55 A from Ge) must be treated as substrate and culled
    with the rest of the deep slab, not kept forever as if it were part of
    the adsorbate."""
    pos, symbols = _synthetic_slab_and_adsorbate()
    keep = _overlay_cutoff(pos, symbols, "auto")

    termination_h = (symbols == "H") & (pos[:, 2] < 9.0)
    assert termination_h.any(), "test fixture should contain termination H"
    assert not keep[termination_h].any(), (
        "bonded termination H leaked through the auto cutoff as if it were "
        "always-visible adsorbate"
    )


def test_overlay_cutoff_auto_n_keeps_exactly_n_substrate_layers():
    """'auto:N' must keep exactly the top N substrate layers regardless of gap
    size (unlike plain 'auto', which follows whichever gap happens to be
    largest), while still always keeping the adsorbate and still excluding
    bonded termination."""
    pos, symbols = _synthetic_slab_and_adsorbate()
    keep = _overlay_cutoff(pos, symbols, "auto:2")

    top_two_layers = (symbols == "Ge") & np.isin(pos[:, 2], [12.1, 11.4])
    bottom_two_layers = (symbols == "Ge") & np.isin(pos[:, 2], [10.7, 10.0])
    assert keep[top_two_layers].all(), "top 2 requested layers must be kept"
    assert not keep[bottom_two_layers].any(), "layers beyond N must be dropped"

    is_adsorbate = (symbols == "C") | ((symbols == "H") & (pos[:, 2] > 11.0))
    assert keep[is_adsorbate].all(), "adsorbate must still always be kept"

    termination_h = (symbols == "H") & (pos[:, 2] < 9.0)
    assert not keep[termination_h].any(), "bonded termination must still be excluded"


def test_overlay_cutoff_auto_n_keeps_all_when_fewer_layers_exist():
    """Requesting more layers than exist should keep everything rather than
    silently dropping layers that don't exist yet to satisfy N."""
    pos, symbols = _synthetic_slab_and_adsorbate()
    keep = _overlay_cutoff(pos, symbols, "auto:10")
    all_ge = symbols == "Ge"
    assert keep[all_ge].all()


def test_overlay_cutoff_numeric_depth_applies_to_all_atoms():
    """A fixed numeric overlay_depth is a uniform cutoff (unlike 'auto') and
    should still apply identically regardless of species."""
    pos, symbols = _synthetic_slab_and_adsorbate()
    ztop = pos[:, 2].max()
    keep = _overlay_cutoff(pos, symbols, 2.0)
    assert np.array_equal(keep, pos[:, 2] >= ztop - 2.0)
