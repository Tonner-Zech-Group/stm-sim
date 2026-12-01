"""Command-line interface for stm-sim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .defaults import DEFAULT_MODE, DEFAULT_COLORMAP


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stm-sim",
        description="Generate simulated STM images from DFT cube files "
        "(Tersoff-Hamann approximation).",
    )
    parser.add_argument("cubefile", type=str,
                        help="Path to a Gaussian .cube or VASP PARCHG/CHGCAR file")
    parser.add_argument(
        "--format", choices=["auto", "cube", "parchg"], default="auto",
        help="Input volumetric format (default: auto-detect from filename: "
             "PARCHG/CHGCAR/CHG or .vasp -> parchg, else cube)",
    )
    parser.add_argument(
        "-m",
        "--mode",
        default=DEFAULT_MODE,
        choices=["constant_current", "constant_height"],
        help="Imaging mode (default: constant_current)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=None,
        help="Constant-current density iso-surface (default: AUTO — the dynaSTM "
             "geometric-mean iso from the tunnelling shell above the surface; "
             "pass a value to override).",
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
        "--overlay-repeat",
        type=str,
        default=None,
        help="Repeat for the ATOM OVERLAY only (two digits, e.g. '11'); lets the "
             "density tile more than the atoms — e.g. --repeat 21 --overlay-repeat 11 "
             "draws the surface twice in x but atoms on the left cell only "
             "(default: same as --repeat).",
    )
    parser.add_argument(
        "-c",
        "--colormap",
        default=DEFAULT_COLORMAP,
        help="Matplotlib colormap (default: afmhot)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=1.4,
        help="STM tip radius in Angstrom (default: 1.4; 0 = point tip). "
        "Handled per Tersoff-Hamann: the probe point shifts by the "
        "radius with a uniform current gain — no convolution.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.0,
        help="Gaussian smearing of the image, standard deviation in grid points "
        "of the input density (default: 0 = off). Applied periodically on one "
        "unit cell; with --radius 0 this is the broadening model of the "
        "original STM.py.",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=None,
        help="Vacuum decay constant in 1/Angstrom for the finite tip "
        "(default: estimated from the cube's density profile).",
    )
    parser.add_argument(
        "--tip-orbital",
        choices=("s", "pz", "px", "py", "dz2", "dxz", "dyz", "dxy", "dx2y2"),
        default="s",
        help="Tip orbital character per Chen's derivative rule. "
        "z-character ('s', 'pz', 'dz2'): progressively sharper lateral "
        "contrast. Lateral character ('px', 'py', 'dxy', 'dxz', 'dyz', "
        "'dx2y2'): images lateral gradients — dark over locally flat "
        "regions (expect missed pixels there in constant-current mode).",
    )
    parser.add_argument(
        "-z",
        "--zoom",
        type=int,
        default=1,
        help="Interpolation zoom factor (default: 1)",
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
        "--atom-scale",
        type=float,
        default=0.35,
        help="Overlay atom size as a fraction of the covalent radius "
             "(default: 0.35; smaller = smaller atoms)",
    )
    parser.add_argument(
        "--overlay-depth",
        default=None,
        help="Hide bottom slab layers in the atom overlay: 'auto' cuts at the largest "
             "inter-layer z-gap in the substrate's top ~8 Å (adsorbate + top substrate "
             "only, layer count follows the data); 'auto:N' always keeps exactly the top "
             "N substrate layers regardless of gap size; a number keeps atoms within that "
             "many Å of the topmost atom; omit to show all layers.",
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
    from .io import read_volumetric
    from .plotting import save_png

    cubepath = Path(args.cubefile)
    if not cubepath.exists():
        print(f"Error: file not found: {cubepath}", file=sys.stderr)
        sys.exit(1)

    repeat = (int(args.repeat[0]), int(args.repeat[1]))
    overlay_repeat = ((int(args.overlay_repeat[0]), int(args.overlay_repeat[1]))
                      if args.overlay_repeat else None)

    cube = read_volumetric(cubepath, args.format)
    print(f"Reading {cubepath.name} ... grid {cube.nx}x{cube.ny}x{cube.nz}",
          flush=True)
    try:
        params = STMParams(
            mode=args.mode,
            rho=args.rho,
            height=args.height,
            repeat=repeat,
            radius=args.radius,
            kappa=args.kappa,
            tip_orbital=args.tip_orbital,
            zoom=args.zoom,
            colormap=args.colormap,
            zcut=args.zcut,
            sigma=args.sigma,
        )
        result = simulate(cube, params)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if params.mode == "constant_current":
        auto = " (auto)" if params.rho is None else ""
        print(f"Constant-current iso rho = {result.parameter:.2e}{auto}")
        if result.missed > 0:
            print(f"Warning: {result.missed} grid points did not reach that rho")

    outpath = Path(args.output) if args.output else cubepath.with_name(
        cubepath.stem + "_stm.png"
    )

    save_png(
        result,
        outpath,
        atoms=cube.atoms,
        repeat=repeat,
        overlay_repeat=overlay_repeat,
        colormap=args.colormap,
        show_colorbar=not args.no_colorbar,
        show_atoms=not args.no_atoms,
        atom_scale=args.atom_scale,
        overlay_depth=_parse_overlay_depth(args.overlay_depth),
        dpi=args.dpi,
    )
    print(f"Saved: {outpath}")


def _parse_overlay_depth(val):
    """CLI --overlay-depth -> None | 'auto' | 'auto:N' | float."""
    if val is None:
        return None
    if str(val).lower().split(":")[0] == "auto":
        return str(val).lower()
    return float(val)
