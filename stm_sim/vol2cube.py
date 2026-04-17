"""Convert AMS TAPE41 volume data to Gaussian cube files.

Requires ``plams`` for reading KF binary files::

    pip install "plams[chem]"

Can also be run as a script::

    python -m stm_sim.vol2cube path/to/TAPE41 --centering --flip
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.units import Bohr as BOHR_TO_ANG

try:
    from scm.plams.tools.kftools import KFFile

    HAS_PLAMS = True
except ImportError:
    HAS_PLAMS = False


def _check_plams() -> None:
    if not HAS_PLAMS:
        raise ImportError(
            "plams is required for TAPE41 conversion but not installed. "
            "Install with: pip install 'plams[chem]'"
        )


def _read_atoms_from_kf(kf: "KFFile") -> Atoms:
    """Extract atomic geometry from a KF file's Geometry section.

    The TAPE41 stores atoms in the ``Geometry`` section:
    - ``nnuc``: number of atoms
    - ``labels``: fixed-width string of element symbols
    - ``xyznuc``: flat array of xyz coordinates in Bohr

    Returns an ASE Atoms object with positions in Angstrom.
    """
    nnuc = kf.read("Geometry", "nnuc")
    raw_labels = kf.read("Geometry", "labels")
    xyz_bohr = np.array(kf.read("Geometry", "xyznuc")).reshape(-1, 3)

    # Parse fixed-width label string: each label is padded to equal width
    label_len = len(raw_labels) // nnuc
    symbols = [raw_labels[i * label_len:(i + 1) * label_len].strip() for i in range(nnuc)]

    positions_ang = xyz_bohr * BOHR_TO_ANG

    return Atoms(symbols=symbols, positions=positions_ang)


def flip_atoms(atoms: Atoms) -> None:
    """Flip atomic positions by multiplying y-coordinates by -1.

    Compensates for an AMS artifact in 2-D periodic boundary conditions.
    """
    flipped = atoms.positions * np.array([1, -1, 1])
    atoms.set_positions(flipped)


def center_atoms(atoms: Atoms) -> None:
    """Shift atoms so that their centroid is at the origin."""
    centroid = atoms.positions.mean(axis=0)
    atoms.set_positions(atoms.positions - centroid)


def write_cube(fileobj, atoms: Atoms, data: np.ndarray, origin=None, comment=None) -> None:
    """Write a Gaussian cube file.

    Parameters
    ----------
    fileobj : file-like
        Open text file for writing.
    atoms : ase.Atoms
        Atomic structure (positions in Angstrom, cell in Angstrom).
    data : np.ndarray
        3-D volumetric data, shape ``(nx, ny, nz)``.
    origin : np.ndarray, optional
        Origin of the grid in Bohr.  Defaults to ``(0, 0, 0)``.
    comment : str, optional
        Comment line for the cube file header.
    """
    if data.dtype == complex:
        data = np.abs(data)
    if comment is None:
        comment = "Cube file from stm_sim, written on " + time.strftime("%c")

    if origin is None:
        origin = np.zeros(3)

    fileobj.write(comment.strip() + "\n")
    fileobj.write("OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n")
    fileobj.write(f"{len(atoms):5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")

    for i in range(3):
        n = data.shape[i]
        d = atoms.cell[i] / n / BOHR_TO_ANG  # convert Angstrom → Bohr
        fileobj.write(f"{n:5d}{d[0]:12.6f}{d[1]:12.6f}{d[2]:12.6f}\n")

    for Z, (x, y, z) in zip(atoms.numbers, atoms.positions):
        fileobj.write(
            f"{Z:5d}{0.0:12.6f}{x / BOHR_TO_ANG:12.6f}"
            f"{y / BOHR_TO_ANG:12.6f}{z / BOHR_TO_ANG:12.6f}\n"
        )

    for nx_i in range(data.shape[0]):
        for ny_i in range(data.shape[1]):
            for nz_i in range(data.shape[2]):
                fileobj.write(f"{data[nx_i, ny_i, nz_i]:12.6f}")
                if nz_i % 6 == 5:
                    fileobj.write("\n")
            fileobj.write("\n")


def convert_tape41(
    tape41_path: str | Path,
    *,
    volumes: list[str] | None = None,
    kfkey: str = "FOO",
    do_centering: bool = False,
    do_flip: bool = False,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Convert volumes from a TAPE41 file to Gaussian cube files.

    Parameters
    ----------
    tape41_path : str or Path
        Path to the TAPE41 (KF binary) file.
    volumes : list of str, optional
        Specific volume names to convert.  If *None*, converts all volumes
        found in the KF file.
    kfkey : str
        KF section key where volumes are stored (default: ``FOO``).
    do_centering : bool
        Apply centroid centering to atom positions.
    do_flip : bool
        Flip y-coordinates of atom positions.
    output_dir : str or Path, optional
        Directory for output cube files.  Defaults to the parent directory
        of *tape41_path*.

    Returns
    -------
    list of Path
        Paths to the written cube files.
    """
    _check_plams()

    tape41_path = Path(tape41_path)
    if output_dir is None:
        output_dir = tape41_path.parent
    else:
        output_dir = Path(output_dir)

    kf = KFFile(str(tape41_path))
    skeleton = kf.get_skeleton()

    # Determine which KF sections contain volume data
    if kfkey in skeleton:
        kf_keys = [kfkey]
    else:
        general_keys = {"Geometry", "Grid"}
        kf_keys = [k for k in skeleton if k not in general_keys]

    # Read grid info
    nx = kf.read("Grid", "nr of points x")
    ny = kf.read("Grid", "nr of points y")
    nz = kf.read("Grid", "nr of points z")
    vx = np.array(kf.read("Grid", "x-vector")) * BOHR_TO_ANG
    vy = np.array(kf.read("Grid", "y-vector")) * BOHR_TO_ANG
    vz = np.array(kf.read("Grid", "z-vector")) * BOHR_TO_ANG
    origin = np.array(kf.read("Grid", "Start_point"))

    # Extract atoms directly from the TAPE41 geometry section
    atoms = _read_atoms_from_kf(kf)

    if do_flip:
        flip_atoms(atoms)

    atoms.set_cell([vx * nx, vy * ny, vz * nz])

    if do_centering:
        center_atoms(atoms)

    written = []
    for key in kf_keys:
        vol_names = volumes if volumes else list(skeleton[key])
        for vol_name in vol_names:
            raw = kf.read(key, vol_name)
            data = np.reshape(np.array(raw), (nx, ny, nz), order="F")

            out_name = "_".join(vol_name.split(",")) + ".cube"
            out_path = output_dir / out_name
            with open(out_path, "w") as f:
                write_cube(f, atoms, data=data, origin=origin)
            written.append(out_path)

    return written


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for vol2cube conversion."""
    _check_plams()

    parser = argparse.ArgumentParser(
        description="Convert AMS TAPE41 volume data to Gaussian cube files."
    )
    parser.add_argument("tape41", help="Path to TAPE41 (KF binary) file")
    parser.add_argument(
        "-v", "--volume", nargs="*", help="Specific volume names to convert"
    )
    parser.add_argument(
        "--kfkey", default="FOO", help="KF section key (default: FOO)"
    )
    parser.add_argument(
        "--centering",
        action="store_true",
        help="Apply centroid centering to atom positions",
    )
    parser.add_argument(
        "-f", "--flip",
        action="store_true",
        help="Flip y-coordinates (compensate AMS 2D-PBC artifact)",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Output directory for cube files (default: same as TAPE41)",
    )
    parser.add_argument(
        "-p", "--print-skeleton",
        action="store_true",
        help="Print available volumes in the KF file and exit",
    )

    args = parser.parse_args(argv)

    kf = KFFile(str(args.tape41))

    if args.print_skeleton:
        skeleton = kf.get_skeleton()
        for section, keys in skeleton.items():
            print(f"[{section}]")
            for k in keys:
                print(f"  {k}")
        return

    written = convert_tape41(
        args.tape41,
        volumes=args.volume,
        kfkey=args.kfkey,
        do_centering=args.centering,
        do_flip=args.flip,
        output_dir=args.output_dir,
    )
    for p in written:
        print(f"Written: {p}")


if __name__ == "__main__":
    main()
