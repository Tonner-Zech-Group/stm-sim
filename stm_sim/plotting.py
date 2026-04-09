"""Headless STM image rendering (Agg backend, no GUI dependencies)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .core import STMResult
from .defaults import DEFAULT_DPI, ELEMENT_COLORS, DEFAULT_ELEMENT_COLOR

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
        Repeat factors used (for positioning atom overlay).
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
    ax.axis("off")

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
            cbar.set_label(r"$z$ [$\AA$]")

    if show_atoms and atoms is not None:
        _overlay_atoms(ax, atoms, repeat, result.xarray)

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
# Atom overlay
# ---------------------------------------------------------------------------


def _overlay_atoms(ax, atoms, repeat, xarray):
    """Plot atom positions projected onto the 2-D image plane.

    Uses simple scatter markers — no bond drawing. If the external
    ``ase_atomsplotter`` package is available in the future, this can be
    swapped for richer visualisation.
    """
    positions = atoms.positions
    symbols = atoms.get_chemical_symbols()
    cell = np.asarray(atoms.cell)

    all_x = []
    all_y = []
    all_colors = []

    scale_factor = 2500 * 30 / max(np.amax(xarray), 1.0)

    for ry in range(repeat[1]):
        for rx in range(repeat[0]):
            offset = rx * cell[0, :2] + ry * cell[1, :2]
            for pos, sym in zip(positions, symbols):
                all_x.append(pos[0] + offset[0])
                all_y.append(pos[1] + offset[1])
                all_colors.append(ELEMENT_COLORS.get(sym, DEFAULT_ELEMENT_COLOR))

    ax.scatter(
        all_x,
        all_y,
        s=scale_factor,
        c=all_colors,
        edgecolors="black",
        linewidths=0.5,
        zorder=10,
        alpha=0.7,
    )
