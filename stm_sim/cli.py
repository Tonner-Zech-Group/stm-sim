"""Command-line interface for stm-sim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stm-sim",
        description="Generate simulated STM images from DFT cube files "
        "(Tersoff-Hamann approximation).",
    )
    parser.add_argument("cubefile", type=str, help="Path to a Gaussian .cube file")
    parser.add_argument(
        "-m",
        "--mode",
        default="constant_height",
        choices=["constant_current", "constant_height"],
        help="Imaging mode (default: constant_height)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=1e-4,
        help="Density threshold for constant-current mode (default: 1e-4)",
    )
    parser.add_argument(
        "-H",
        "--height",
        type=float,
        default=20.0,
        help="Scan height in Angstrom for constant-height mode (default: 20)",
    )
    parser.add_argument(
        "-r",
        "--repeat",
        type=str,
        default="11",
        help="Unit cell repetitions as two digits, e.g. '22' for 2x2 (default: 11)",
    )
    parser.add_argument(
        "-c",
        "--colormap",
        default="Greys_r",
        help="Matplotlib colormap (default: Greys_r)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=1.4,
        help="STM tip radius in Angstrom; the projected image is "
        "convolved with a 2D disk of this radius (default: 1.4; "
        "0 = no smoothing). Combine with --convolve-3d to instead "
        "convolve the volumetric LDOS with a 3D sphere before "
        "projection (physically more accurate, but slow).",
    )
    parser.add_argument(
        "--convolve-3d",
        action="store_true",
        help="Use a 3D sphere convolution of the volumetric LDOS "
        "before projection instead of the default 2D disk on the "
        "projected image. Slow but physically the correct tip model.",
    )
    parser.add_argument(
        "-z",
        "--zoom",
        type=int,
        default=2,
        help="Interpolation zoom factor (default: 2)",
    )
    parser.add_argument(
        "--zcut",
        type=float,
        default=0.0,
        help="Height cutoff below which interactions are ignored (default: 0)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output PNG path (default: <cubefile_stem>_stm.png)",
    )
    parser.add_argument(
        "--no-atoms",
        action="store_true",
        help="Do not overlay atom positions",
    )
    parser.add_argument(
        "--no-colorbar",
        action="store_true",
        help="Do not show the colour bar",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Image resolution in DPI (default: 300)",
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}"
    )

    args = parser.parse_args(argv)

    # Lazy imports so --help is fast
    from .core import STMParams, simulate
    from .io import read_cube
    from .plotting import save_png

    cubepath = Path(args.cubefile)
    if not cubepath.exists():
        print(f"Error: file not found: {cubepath}", file=sys.stderr)
        sys.exit(1)

    repeat = (int(args.repeat[0]), int(args.repeat[1]))

    cube = read_cube(cubepath)
    params = STMParams(
        mode=args.mode,
        rho=args.rho,
        height=args.height,
        repeat=repeat,
        radius=args.radius,
        convolve_3d=args.convolve_3d,
        zoom=args.zoom,
        colormap=args.colormap,
        zcut=args.zcut,
    )

    print(f"Reading {cubepath.name} ... grid {cube.nx}x{cube.ny}x{cube.nz}")
    result = simulate(cube, params)

    if params.mode == "constant_current" and result.missed > 0:
        print(
            f"Warning: {result.missed} grid points did not reach rho={params.rho:.1e}"
        )

    outpath = Path(args.output) if args.output else cubepath.with_name(
        cubepath.stem + "_stm.png"
    )

    save_png(
        result,
        outpath,
        atoms=cube.atoms,
        repeat=repeat,
        colormap=args.colormap,
        show_colorbar=not args.no_colorbar,
        show_atoms=not args.no_atoms,
        dpi=args.dpi,
    )
    print(f"Saved: {outpath}")
