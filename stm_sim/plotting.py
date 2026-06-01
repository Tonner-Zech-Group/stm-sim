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
import matplotlib.pyplot as plt
import numpy as np
from ase.build import make_supercell
from mpl_toolkits.axes_grid1 import make_axes_locatable

from AtomsPlotter.atoms_plotter import atoms_plotter

from .core import STMResult
from .defaults import DEFAULT_DPI

matplotlib.use("Agg")


def render(
    result: STMResult,
    *,
    atoms=None,
    repeat: tuple[int, int] = (1, 1),
    colormap: str = "Greys_r",
    show_colorbar: bool = True,
    show_atoms: bool = True,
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

    extent = [
        result.xarray.min(), result.xarray.max(),
        result.yarray.min(), result.yarray.max(),
    ]
    mesh = ax.imshow(
        result.imdata,
        cmap=colormap,
        extent=extent,
        origin="lower",
        interpolation="bilinear",
        aspect="equal",
    )

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15)
        if result.mode == "constant_height":
            cbar = fig.colorbar(mesh, cax=cax, format="%.1E")
            cbar.set_label(r"$\rho$ [a.u.]")
        else:
            cbar = fig.colorbar(mesh, cax=cax, format="%.1f")
            cbar.set_label(r"$z$ [$\mathrm{\AA}$]")

    if show_atoms and atoms is not None:
        _overlay_atoms(ax, atoms, repeat, extent)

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


def _overlay_atoms(ax, atoms, repeat, extent):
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

    # Crop to atoms within the visible extent plus a margin large
    # enough that a bond from an in-view atom to an out-of-view atom
    # still has both endpoints in the cropped set. Twice the maximum
    # AtomsPlotter cutoff (covalent_radii max ~1.65 Å * bond_cutoff=1)
    # is a safe margin.
    margin = 3.5
    x_lo, x_hi, y_lo, y_hi = extent
    pos = tiled.get_positions()
    keep = (
        (pos[:, 0] >= x_lo - margin) & (pos[:, 0] <= x_hi + margin)
        & (pos[:, 1] >= y_lo - margin) & (pos[:, 1] <= y_hi + margin)
    )
    visible = tiled[keep]
    if len(visible) == 0:
        return

    # Scale atoms and bond lines with the image extent so they stay
    # readable across different cell sizes — same heuristic the previous
    # hand-rolled overlay used (~3000 / image span for atom size).
    img_span = max(extent[1] - extent[0], 1.0)
    atom_scale = 3000.0 / img_span
    bondlinewidth = max(10.0 / img_span, 0.5)

    plotter = atoms_plotter(
        atoms=visible,
        dimension="2D",
        colorbonds=True,
        draw_outline=True,
        show=False,
        show_unit_cell=False,
        constraints=False,
        scale=atom_scale,
        bondlinewidth=bondlinewidth,
    )
    plotter.ax = ax
    plotter.plot_atoms_2D()
