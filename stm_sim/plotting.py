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
        img_extent = (extent[0], extent[1], extent[2], extent[3])
        _overlay_atoms(ax, atoms, repeat, img_extent)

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
# Atom overlay
# ---------------------------------------------------------------------------


_COVALENT_RADII = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
    "Si": 1.11, "Ge": 1.20, "Ga": 1.22, "As": 1.19, "Ti": 1.60,
}
_DEFAULT_RADIUS = 0.80
_BOND_TOLERANCE = 0.15  # Angstrom tolerance above sum of covalent radii


def _overlay_atoms(ax, atoms, repeat, img_extent):
    """Plot atom positions with bonds projected onto the 2-D image plane.

    Generates periodic images of all atoms and keeps those within the
    visible image extent.  This avoids wrapping artefacts when the cube
    file grid cell differs from the crystal unit cell (e.g. hexagonal
    crystals on an orthogonal grid).
    """
    positions = atoms.positions[:, :2].copy()
    symbols = atoms.get_chemical_symbols()
    cell = np.asarray(atoms.cell)

    x_lo, x_hi, y_lo, y_hi = img_extent

    # Generate periodic images that could fall inside the image.
    # Sweep one extra cell beyond each edge to catch atoms and bonds
    # that straddle the boundary.
    all_pos = []
    all_sym = []
    for ry in range(-1, repeat[0] + 1):
        for rx in range(-1, repeat[1] + 1):
            offset = rx * cell[0, :2] + ry * cell[1, :2]
            for pos, sym in zip(positions, symbols):
                all_pos.append(pos + offset)
                all_sym.append(sym)

    all_pos = np.array(all_pos)

    # Clip to image extent (with padding for atoms/bonds near the edge)
    pad = max(_DEFAULT_RADIUS, _BOND_TOLERANCE) + 0.5
    mask = (
        (all_pos[:, 0] > x_lo - pad) & (all_pos[:, 0] < x_hi + pad) &
        (all_pos[:, 1] > y_lo - pad) & (all_pos[:, 1] < y_hi + pad)
    )
    all_pos = all_pos[mask]
    all_sym = [s for s, m in zip(all_sym, mask) if m]

    if len(all_pos) == 0:
        return

    all_colors = [ELEMENT_COLORS.get(s, DEFAULT_ELEMENT_COLOR) for s in all_sym]
    all_radii = [_COVALENT_RADII.get(s, _DEFAULT_RADIUS) for s in all_sym]

    # Draw bonds: connect atoms within sum of covalent radii + tolerance
    n = len(all_pos)
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(all_pos[i] - all_pos[j])
            max_bond = all_radii[i] + all_radii[j] + _BOND_TOLERANCE
            if dist < max_bond:
                ax.plot(
                    [all_pos[i, 0], all_pos[j, 0]],
                    [all_pos[i, 1], all_pos[j, 1]],
                    color="black", linewidth=1.5, alpha=0.6, zorder=9,
                )

    # Scale atom markers relative to image extent
    img_span = max(x_hi - x_lo, 1.0)
    base_size = 3000 / img_span

    sizes = [base_size * (r / _DEFAULT_RADIUS) ** 2 for r in all_radii]

    ax.scatter(
        all_pos[:, 0],
        all_pos[:, 1],
        s=sizes,
        c=all_colors,
        edgecolors="black",
        linewidths=0.5,
        zorder=10,
        alpha=0.7,
    )
