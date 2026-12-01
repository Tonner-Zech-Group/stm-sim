"""Headless STM image rendering (Agg backend, no GUI dependencies).

Atom and bond overlay is delegated to the AtomsPlotter package
(``AtomsPlotter.atoms_plotter``), which owns covalent radii, element
colours, gradient bonds and outlines. This module is responsible only
for the STM image itself, axis decoration in Angstrom, and stitching
AtomsPlotter onto the same matplotlib Axes.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from ase.build import make_supercell
from mpl_toolkits.axes_grid1 import make_axes_locatable

from AtomsPlotter.atoms_plotter import (
    BOND_WIDTH_ANG,
    atoms_plotter,
)

from .core import STMResult
from .defaults import DEFAULT_DPI, DEFAULT_COLORMAP

matplotlib.use("Agg")


def render(
    result: STMResult,
    *,
    atoms=None,
    repeat: tuple[int, int] = (1, 1),
    overlay_repeat: tuple[int, int] | None = None,
    colormap: str = DEFAULT_COLORMAP,
    show_colorbar: bool = True,
    show_atoms: bool = True,
    atom_scale: float = 0.35,
    overlay_depth=None,
    dpi: int = DEFAULT_DPI,
    title: str | None = None,
) -> matplotlib.figure.Figure:
    """Render an STM simulation result to a matplotlib Figure.

    Parameters
    ----------
    result : STMResult
        Output of :func:`stm_sim.core.simulate`.
    atoms : ase.Atoms, optional
        Atoms to overlay on the image.  If *None*, atom overlay is skipped.
    repeat : (int, int)
        Repeat factors used (for tiling the atom overlay to match the
        STM image).
    colormap : str
        Matplotlib colormap name.
    show_colorbar : bool
        Whether to add a colour bar.
    show_atoms : bool
        Whether to overlay atom positions.
    dpi : int
        Figure resolution.
    title : str, optional
        Title text placed above the image.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [$\mathrm{\AA}$]")
    ax.set_ylabel(r"$y$ [$\mathrm{\AA}$]")
    ax.tick_params(direction="out")

    # Draw on the true Cartesian grid: for a non-orthogonal cell the image
    # is a parallelogram, which imshow (axis-aligned rectangle) would stretch.
    extent = [
        result.xarray.min(), result.xarray.max(),
        result.yarray.min(), result.yarray.max(),
    ]
    mesh = ax.pcolormesh(
        result.xarray,
        result.yarray,
        np.ma.masked_invalid(result.imdata),
        cmap=colormap,
        shading="gouraud",
        rasterized=True,
    )
    outline = _image_outline(result)

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15)
        if result.mode == "constant_height":
            cbar = fig.colorbar(mesh, cax=cax, format="%.1E")
            cbar.set_label(r"$\rho$ [a.u.]")
        else:
            cbar = fig.colorbar(mesh, cax=cax, format="%.1f")
            cbar.set_label("tip height z (Å)")

    if show_atoms and atoms is not None:
        # overlay_repeat lets the density tile more than the atom overlay, e.g.
        # repeat=(1,2) with overlay_repeat=(1,1) draws the surface twice in x but
        # the adsorbate/atoms only on the left cell.
        _overlay_atoms(ax, atoms, overlay_repeat or repeat,
                       atom_scale=atom_scale, overlay_depth=overlay_depth)
        # Clip the overlay to the image parallelogram (a no-op for
        # orthogonal cells, where it equals the axes rectangle).
        clip = matplotlib.patches.Polygon(outline, closed=True,
                                          transform=ax.transData)
        artists = list(ax.collections) + list(ax.lines) + list(ax.patches)
        for art in artists:
            if art is not mesh:
                art.set_clip_path(clip)

    # Clip to image extent so periodic images outside don't expand the figure
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    if title:
        ax.set_title(title, fontsize=12, pad=10)

    fig.tight_layout()
    return fig


def save_png(
    result: STMResult,
    path: str | Path,
    **kwargs,
) -> None:
    """Render and save an STM image as PNG.

    Accepts the same keyword arguments as :func:`render`.
    """
    dpi = kwargs.pop("dpi", DEFAULT_DPI)
    fig = render(result, dpi=dpi, **kwargs)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_to_bytes(
    result: STMResult,
    fmt: str = "png",
    **kwargs,
) -> bytes:
    """Render an STM image and return raw image bytes.

    Useful for serving images from a web application.
    """
    dpi = kwargs.pop("dpi", DEFAULT_DPI)
    fig = render(result, dpi=dpi, **kwargs)
    buf = BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Atom overlay (delegated to AtomsPlotter)
# ---------------------------------------------------------------------------


LAYER_GAP = 0.35   # A z-gap bigger than this is a real inter-layer step, not
                    # in-layer buckling noise (buckled dimer rows here span up
                    # to ~0.3 A; real inter-layer spacing is >=0.5 A)


def _overlay_cutoff(pos, symbols, overlay_depth):
    """Keep-mask for the atom overlay height cutoff (hide bottom slab layers).

    ``overlay_depth`` is None (show all), a float in Å (keep atoms within that depth of
    the topmost atom, applied to every atom alike), ``"auto"``, or ``"auto:N"``.

    Both ``"auto"`` forms restrict the cutoff to the substrate: the majority species by
    atom count (e.g. Ge) is culled, and every other atom (the adsorbate) is always kept
    regardless of depth. Searching among substrate atoms only — rather than across
    everyone, as the first version of this did — matters because a molecule sitting on
    top of (rather than embedded in) the surface leaves a vacuum gap to the surface that
    is typically LARGER than any real inter-layer gap within the substrate; naively
    taking the single largest gap in the window picked that vacuum gap and cut the
    entire substrate away, leaving only the molecule floating with nothing under it.

    - ``"auto"``: cut at the largest inter-layer z-gap in the substrate's own top ~8 Å
      (layer count follows the data — 2 substrate layers survive for an on-surface
      adsorbate, more for an embedded one, since the largest real gap sits deeper).
    - ``"auto:N"``: cluster the substrate into layers by z-gap (a new layer starts
      after any gap > 0.35 Å) and always keep exactly the top N, regardless of gap
      size — a fixed, predictable substrate depth across panels instead of one that
      varies with each structure's own gap pattern.

    A minority-species atom directly bonded to the substrate (e.g. bottom-of-slab
    H termination, ~1.5-1.6 Å from Ge) is reclassified as substrate rather than
    treated as always-visible adsorbate — otherwise it would never be culled no
    matter how deep it sits. A chemisorbed adsorbate's own anchor atom sits much
    farther from its nearest substrate neighbour (~2.0-2.2 Å for a C-Ge bond here)
    than any substrate-substrate bond, so a single distance cutoff cleanly tells
    "bonded to the lattice" apart from "bonded to the molecule".
    """
    z = pos[:, 2]
    if overlay_depth is None:
        return np.ones(len(z), dtype=bool)
    ztop = float(np.max(z))
    is_auto = isinstance(overlay_depth, str) and overlay_depth.split(":")[0] == "auto"
    if not is_auto:
        return z >= ztop - float(overlay_depth)
    parts = overlay_depth.split(":")
    n_layers = int(parts[1]) if len(parts) > 1 else None

    symbols = np.asarray(symbols)
    elements, counts = np.unique(symbols, return_counts=True)
    substrate = symbols == elements[np.argmax(counts)]

    other = np.where(~substrate)[0]
    if len(other) and substrate.any():
        d_to_substrate = np.linalg.norm(
            pos[other, None, :] - pos[None, substrate, :], axis=-1
        ).min(axis=1)
        substrate[other[d_to_substrate < 1.8]] = True  # e.g. Ge-H ~1.55 Å termination

    sub_z = z[substrate]
    if len(sub_z) == 0:
        return np.ones(len(z), dtype=bool)

    if n_layers is not None:
        zmin_sub = _nth_layer_zmin(sub_z, n_layers)
    else:
        zmin_sub = float(sub_z.max()) - 4.5    # fallback: keep the top ~2 substrate layers
        zs = np.sort(sub_z)
        hi = zs[zs > ztop - 8.0]
        if len(hi) > 2:
            gaps = np.diff(hi)
            k = int(np.argmax(gaps))
            if gaps[k] > LAYER_GAP:             # a genuine inter-layer gap, not buckling noise
                zmin_sub = float(hi[k + 1] - 0.1)
    return (~substrate) | (z >= zmin_sub)


def _nth_layer_zmin(sub_z, n_layers):
    """z-cutoff keeping exactly the top ``n_layers`` substrate layers.

    Layers are runs of z-values with no internal gap bigger than ``LAYER_GAP``.
    If fewer than ``n_layers`` distinct layers exist, everything is kept.
    """
    zs_desc = np.sort(sub_z)[::-1]
    gaps = -np.diff(zs_desc)
    boundaries = np.where(gaps > LAYER_GAP)[0]
    if len(boundaries) < n_layers:
        return float(zs_desc.min()) - 0.05
    return float(zs_desc[boundaries[n_layers - 1]]) - 0.05


def _image_outline(result: STMResult) -> np.ndarray:
    """Corners of the (tiled) image in Cartesian coordinates, shape (4, 2)."""
    X, Y = result.xarray, result.yarray
    idx = [(0, 0), (0, -1), (-1, -1), (-1, 0)]
    return np.array([[X[i, j], Y[i, j]] for i, j in idx])


def _overlay_atoms(ax, atoms, repeat, atom_scale=0.35, overlay_depth=None):
    """Overlay atoms + bonds using :class:`AtomsPlotter.atoms_plotter`.

    AtomsPlotter does bond detection via ``ase.neighborlist`` against
    the supercell we hand it, draws gradient colour bonds, and applies
    a black outline to atoms and bonds. It owns its own covalent radii
    and colour dictionary (Au included since 0.3.2), so we just hand
    it a tiled :class:`ase.Atoms` matching the STM image and let it
    draw onto the same Axes.

    The supercell is padded by one unit in each direction beyond the
    requested ``repeat`` so ``ase.neighborlist`` finds bonds across
    the visible edges — without that, e.g. a graphene 2×2 plot loses
    every bond at the seam between tiles. We then drop atoms whose
    projected position lies well outside the STM image extent, so
    AtomsPlotter only issues scatter / bond calls for atoms that can
    actually contribute to the visible picture (one ``ax.scatter``
    per atom would otherwise scale linearly with the padded supercell
    size, which gets expensive for large repeats).
    """
    pad = 1
    tile_x = int(repeat[1]) + 2 * pad
    tile_y = int(repeat[0]) + 2 * pad
    tiled = make_supercell(atoms, np.diag([tile_x, tile_y, 1]))

    # Shift the padded supercell so the central repeat[0] x repeat[1]
    # block coincides with the STM image (which starts at the origin
    # of the original cell).
    cell_x = np.array(atoms.cell[0])
    cell_y = np.array(atoms.cell[1])
    tiled.translate(-pad * (cell_x + cell_y))

    # Crop to the OVERLAY region — the first `repeat` cells starting at the
    # origin — not the (possibly larger) density extent. This is what lets the
    # density tile more than the atoms: with overlay repeat (1,1) over a density
    # tiled (1,2), atoms are drawn only on the left cell. Margin large enough
    # that a bond from an in-view atom to an out-of-view atom keeps both
    # endpoints (2x the max AtomsPlotter cutoff, covalent_radii max ~1.65 Å).
    # Done in fractional coordinates of the in-plane cell so it also holds
    # for non-orthogonal cells; the Angstrom margin is converted per axis via
    # the cell height perpendicular to the other vector.
    a2, b2 = cell_x[:2], cell_y[:2]
    area = abs(a2[0] * b2[1] - a2[1] * b2[0])
    margin = 3.5
    m_a = margin / (area / np.linalg.norm(b2))   # fractional margin along a
    m_b = margin / (area / np.linalg.norm(a2))   # fractional margin along b
    pos = tiled.get_positions()
    frac = pos[:, :2] @ np.linalg.inv(np.array([a2, b2]))
    keep = (
        (frac[:, 0] >= -m_a) & (frac[:, 0] <= int(repeat[1]) + m_a)
        & (frac[:, 1] >= -m_b) & (frac[:, 1] <= int(repeat[0]) + m_b)
    )
    # Height cutoff: hide the bottom slab layers that don't contribute to the STM image.
    # Classification runs on the FULL padded supercell, not the margin-cropped subset:
    # "auto" mode identifies substrate-bonded atoms (e.g. bottom H termination) by
    # distance to their nearest substrate neighbour, and that neighbour can sit just
    # outside the lateral margin (tuned for bond-drawing continuity, not for this) —
    # cropping first was silently dropping the one atom the distance check needed.
    symbols = np.array(tiled.get_chemical_symbols())
    height_keep = _overlay_cutoff(pos, symbols, overlay_depth)
    keep = keep & height_keep
    visible = tiled[keep]
    if len(visible) == 0:
        return

    plotter = atoms_plotter(
        atoms=visible,
        dimension="2D",
        colorbonds=True,
        draw_outline=True,
        show=False,
        show_unit_cell=False,
        constraints=False,
        scale=None,
        atom_scale=atom_scale,
        bondlinewidth=1.0,
    )
    plotter.ax = ax
    fig = ax.get_figure()
    ax_w_in = ax.get_position().width * fig.get_size_inches()[0]
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    plotter._pt_per_ang = 72.0 * ax_w_in / span
    plotter._bond_lw = plotter.bondlinewidth * BOND_WIDTH_ANG * plotter._pt_per_ang
    plotter.plot_atoms_2D()
