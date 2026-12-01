# stm-sim

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24715978.svg)](https://doi.org/10.5281/zenodo.24715978)

Simulated STM images (Python library + command-line tool) in the Tersoff-Hamann approximation.

**Supported inputs**

| Format | Source | How |
|---|---|---|
| Gaussian cube (`.cube`) | any code, e.g. AMS/BAND, VASP post-processing | read directly |
| VASP densities (`PARCHG`, `CHGCAR`, `CHG`) | VASP partial/total charge density | read directly (auto-detected from the file name, or `--format parchg`) |
| AMS-BAND `TAPE41` | AMS/BAND | converted to cube with the bundled `vol2cube` (needs the `plams` extra) |

## Quick start

```bash
pip install "stm-sim @ git+https://github.com/hweiske/stm-sim.git"
stm-sim PARCHG                  # -> PARCHG_stm.png
```

This gives a constant-current topograph with an automatically chosen iso-density, a
1.4 Å Tersoff-Hamann tip and the atoms drawn on top. `stm-sim --help` lists all options.

## Examples

All images below were made with the command shown (plus `--dpi 90`); `docs/images/make_images.sh` regenerates them. Ge examples:
cyclooctyne on Ge(001), VASP `PARCHG` (filled states); graphene: `tests/test_data/LDOS.cube`.

| | |
|:---:|:---:|
| ![constant current](docs/images/ge_constant_current.png) | ![tiled](docs/images/ge_repeat.png) |
| **Constant current** (default) — tip height map, top substrate layer only in the overlay<br>`stm-sim PARCHG --overlay-depth auto` | **Tiling** — density repeated 2×2, atoms drawn in one cell<br>`stm-sim PARCHG -r 22 --overlay-repeat 11 --overlay-depth auto` |
| ![point tip](docs/images/ge_tip_point.png) | ![1.4 A tip](docs/images/ge_tip_1.4.png) |
| **Point tip** — ideal Tersoff-Hamann<br>`stm-sim PARCHG --no-atoms --radius 0` | **Finite tip, R = 1.4 Å** (default) — smoother, broader features<br>`stm-sim PARCHG --no-atoms` |
| ![gaussian](docs/images/ge_point_gaussian.png) | |
| **Point tip + Gaussian smearing** (σ = 3 grid points), the broadening model of the original `STM.py`<br>`stm-sim PARCHG --no-atoms --radius 0 --sigma 3` | |
| ![constant height s](docs/images/ge_constant_height_s.png) | ![constant height pz](docs/images/ge_constant_height_pz.png) |
| **Constant height** — current map; the protruding molecule dominates exponentially<br>`stm-sim PARCHG --no-atoms -m constant_height -H 6` | **Chen p<sub>z</sub> tip** — sharper lateral contrast<br>`stm-sim PARCHG --no-atoms -m constant_height -H 6 --tip-orbital pz` |
| ![graphene](docs/images/graphene_constant_height.png) | |
| **Cube input**, point tip, constant height<br>`stm-sim LDOS.cube --radius 0 -m constant_height -H 2.5` | |

`-H` is the depth of the probe plane **below the top of the cell** (vacuum side), not a
height above the surface: in the Ge example the topmost atom sits 8 Å below the cell top,
so `-H 6` (minus the 1.4 Å tip shift) places the plane about 3.4 Å above the molecule.

### Chen tip orbitals

Constant height with the plane close to the molecule (`-H 8`, ≈1.4 Å above the topmost
atom after the tip shift), one image per `--tip-orbital`:
`stm-sim PARCHG --no-atoms -m constant_height -H 8 --tip-orbital <orbital>`

| z-character | | |
|:---:|:---:|:---:|
| ![s](docs/images/ge_chen_s.png) | ![pz](docs/images/ge_chen_pz.png) | ![dz2](docs/images/ge_chen_dz2.png) |
| `s` | `pz` — sharper | `dz2` — sharpest |
| **x-character** | | **y-character** |
| ![px](docs/images/ge_chen_px.png) | ![dxz](docs/images/ge_chen_dxz.png) | ![py](docs/images/ge_chen_py.png) |
| `px` — two lobes along x, node over the protrusion | `dxz` | `py` — two lobes along y |
| ![dyz](docs/images/ge_chen_dyz.png) | | |
| `dyz` | | |

Lateral derivative tips image the *gradient* of the wavefunction, so a protrusion
appears as a pair of lobes with a dark node on top. Far from the surface (small `-H`)
the density approaches the noise floor of the input and the derivatives become noisy;
move the plane closer for the non-s tips. **Known limitation:** `dxy` and `dx2y2`
(lateral second derivatives of ψ ≈ √ρ) are currently dominated by grid-scale artefacts
over near-zero-density regions and are not shown.

## Method

- **Constant current**: finds the z-height where the electron density equals a threshold — a topographic map. Without `--rho` the threshold is chosen automatically (dynaSTM geometric-mean iso from the tunnelling shell above the surface).
- **Constant height**: the density on a fixed plane — a current map.

The finite tip radius `--radius` (default **1.4 Å**) is handled per Tersoff-Hamann: for a spherical tip the current is `I ∝ R² e^{2κR} ρ(tip center)`, so the radius shifts the probe point `R` farther from the surface (constant current: the tip center follows the iso-surface of `ρ·e^{−2κR}`, apex height = that surface − R; constant height: signal = `e^{2κR}·ρ` evaluated R farther out) with a uniform current gain — no convolution anywhere. The decay constant κ is estimated from the vacuum tail unless given via `--kappa`. Resolution loss emerges naturally because iso-surfaces farther from the surface are smoother. Set `--radius 0` for an ideal point tip.

**Gaussian smearing** (`--sigma`): a Gaussian filter on the 2-D image, σ in grid points of the
input density. With `--radius 0` this is the broadening model of the original `STM.py` (point
tip + Gaussian). Unlike the original, the filter is applied periodically on one unit cell before
tiling, so tiled images have no seams. `--sigma` can also be combined with the finite tip.

**Non-orthogonal cells** are drawn on their true parallelogram (each pixel at its Cartesian
position), and the atom overlay is clipped to it.

Non-s tip orbitals (`--tip-orbital`) follow Chen's derivative rule with ψ ≈ √ρ (single-state approximation).

On read, atoms are centred along the z-direction of the cell so that there is vacuum above **and** below the slab; the density is rolled by the same number of grid points along z, keeping it aligned with the atoms. The shift is rounded to the nearest grid point so no resampling is introduced.

## Installation

From GitHub:
```bash
pip install "stm-sim @ git+https://github.com/hweiske/stm-sim.git"            # core + CLI
pip install "stm-sim[plams] @ git+https://github.com/hweiske/stm-sim.git"     # + TAPE41 conversion
```

From a checkout:
```bash
pip install -e ".[dev]"          # adds pytest
```

## Usage

### Command line

```bash
# Constant-current image (default; iso-density chosen automatically)
stm-sim LDOS.cube -o stm_image.png
stm-sim PARCHG -o stm_image.png

# Explicit iso-density, point tip
stm-sim LDOS.cube --rho 1e-3 --radius 0

# Constant-height image, plane 6 Å below the top of the cell
stm-sim PARCHG -m constant_height -H 6 -o stm_image.png

# 2x2 supercell repeat
stm-sim PARCHG -r 22 -o stm_2x2.png

# All options
stm-sim --help
```

### Python API

```python
from stm_sim.io import read_volumetric      # cube or PARCHG/CHGCAR
from stm_sim.core import STMParams, simulate
from stm_sim.plotting import save_png

cube = read_volumetric("PARCHG")
params = STMParams(repeat=(2, 2))           # constant current, auto iso, 1.4 Å tip
result = simulate(cube, params)
save_png(result, "stm_image.png", atoms=cube.atoms, repeat=(2, 2))
```

### Converting AMS TAPE41 to cube files

If your DFT calculation was run with AMS/BAND and produced a TAPE41 file, use the included `vol2cube` converter:

```bash
# Convert all volumes
python -m stm_sim.vol2cube path/to/TAPE41

# Convert specific volume with centering and y-flip
python -m stm_sim.vol2cube path/to/TAPE41 -v LDOS --centering --flip

# List available volumes
python -m stm_sim.vol2cube path/to/TAPE41 -p
```

Requires `plams` (`pip install -e ".[plams]"`). The converter reads geometry directly from the TAPE41 file — no full AMS installation or ams.rkf needed.

## CLI options

| Flag | Default | Description |
|---|---|---|
| `cubefile` | (required) | Gaussian `.cube` or VASP PARCHG/CHGCAR file |
| `--format` | `auto` | `auto`, `cube` or `parchg` (auto: PARCHG/CHGCAR/CHG or `.vasp` → parchg, else cube) |
| `-m, --mode` | `constant_current` | `constant_current` or `constant_height` |
| `--rho` | auto | Constant-current iso-density; default = dynaSTM geometric-mean iso from the tunnelling shell above the surface |
| `-H, --height` | `20` | Constant-height probe plane, depth in Å below the top of the cell |
| `-r, --repeat` | `11` | Unit cell repeats as two digits, e.g. `22` |
| `--overlay-repeat` | = `--repeat` | Repeat for the atom overlay only |
| `-c, --colormap` | `afmhot` | Matplotlib colormap name |
| `--radius` | `1.4` | STM tip radius in Å, analytic Tersoff-Hamann (`0` = point tip) |
| `--sigma` | `0` | Gaussian smearing of the image in grid points (`0` = off; with `--radius 0` = original `STM.py` model) |
| `--kappa` | auto | Vacuum decay constant in 1/Å for the finite tip (default: estimated from the cube) |
| `--tip-orbital` | `s` | Chen derivative rule, ψ ≈ √ρ (single-state approximation). z-character: `s`, `pz`, `dz2` — progressively sharper contrast. Lateral character: `px`, `py`, `dxy`, `dxz`, `dyz`, `dx2y2` — image lateral gradients, dark over flat regions |
| `-z, --zoom` | `1` | Interpolation zoom factor |
| `--zcut` | `0` | Height cutoff (Å) |
| `-o, --output` | `<stem>_stm.png` | Output file path |
| `--no-atoms` | | Disable atom overlay |
| `--atom-scale` | `0.35` | Overlay atom size as fraction of the covalent radius |
| `--overlay-depth` | all layers | `auto`, `auto:N` or a depth in Å to hide lower slab layers in the overlay |
| `--no-colorbar` | | Disable colour bar |
| `--dpi` | `300` | Image resolution |

## Package structure

```
stm_sim/
    __init__.py     # Version
    defaults.py     # Default parameters
    io.py           # Cube / VASP PARCHG readers, z-centring, auto iso-density
    core.py         # STM simulation (constant-current, constant-height, projection)
    plotting.py     # Headless image rendering (atom overlay via AtomsPlotter)
    cli.py          # Command-line interface
    vol2cube.py     # AMS TAPE41 → cube converter (optional, requires scm.plams)
```

## Web interface

The browser upload UI (FastAPI) built on this package lives in the
GrafPeter services repository (`stm-web`), which installs `stm-sim` as a dependency.

## Tests

```bash
pytest tests/ -v
```

## Citation and license

MIT licensed (see [LICENSE](LICENSE)). If you use stm-sim in published work, please cite
it via its Zenodo DOI [10.5281/zenodo.24715978](https://doi.org/10.5281/zenodo.24715978)
(always the latest version; each release also has its own version DOI) or
[CITATION.cff](CITATION.cff) (GitHub: "Cite this repository").
