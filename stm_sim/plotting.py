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


_COVALENT_RADII = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
    "Si": 1.11, "Ge": 1.20, "Ga": 1.22, "As": 1.19, "Ti": 1.60,
}
_DEFAULT_RADIUS = 0.80
_BOND_TOLERANCE = 0.3  # Angstrom tolerance above sum of covalent radii


def _overlay_atoms(ax, atoms, repeat, xarray):
    """Plot atom positions with bonds projected onto the 2-D image plane."""
    positions = atoms.positions.copy()
    symbols = atoms.get_chemical_symbols()
    cell = np.asarray(atoms.cell)

    # Wrap atom positions into the unit cell via fractional coordinates.
    # Positions are already in grid-relative frame (origin subtracted in io.py),
    # but may still fall outside [0, cell] for centered or shifted structures.
    cell_2d = cell[:2, :2]
    if abs(np.linalg.det(cell_2d)) > 1e-10:
        frac_xy = np.linalg.solve(cell_2d.T, positions[:, :2].T).T
        frac_xy = frac_xy % 1.0
        positions[:, :2] = frac_xy @ cell_2d

    # Collect all atom positions across repeats.
    # After transpose in core.py, the image has repeat[1] tiles along cell[0]
    # (columns/x) and repeat[0] tiles along cell[1] (rows/y).
    all_pos = []
    all_sym = []
    for ry in range(repeat[0]):
        for rx in range(repeat[1]):
            offset = rx * cell[0, :2] + ry * cell[1, :2]
            for pos, sym in zip(positions, symbols):
                all_pos.append([pos[0] + offset[0], pos[1] + offset[1]])
                all_sym.append(sym)

    all_pos = np.array(all_pos)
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
    extent = max(np.ptp(xarray), 1.0)
    base_size = 3000 / extent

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
