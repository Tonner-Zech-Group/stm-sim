# stm-sim

Simulated STM image generation (library + command-line tool) from DFT cube / VASP PARCHG files using the Tersoff-Hamann approximation.

Part of the PThC3 (BSc 6th semester) Praktikum at Universitat Leipzig.

## Overview

`stm-sim` reads Gaussian cube files (e.g. LDOS data from BAND/AMS or VASP) and produces simulated Scanning Tunneling Microscopy images in two modes:

- **Constant current**: finds the z-height where electron density equals a threshold -- produces a topographic map
- **Constant height**: slices the density at a fixed height -- produces a current map

The finite tip radius `--radius` (default **1.4 Å**) is handled per Tersoff-Hamann: for a spherical tip the current is `I ∝ R² e^{2κR} ρ(tip center)`, so the radius shifts the probe point `R` farther from the surface (constant current: the tip center follows the iso-surface of `ρ·e^{−2κR}`, apex height = that surface − R; constant height: signal = `e^{2κR}·ρ` evaluated R farther out) with a uniform current gain -- no convolution anywhere. The decay constant κ is estimated from the cube's vacuum tail unless given via `--kappa`. Resolution loss emerges naturally because iso-surfaces farther from the surface are smoother. Set `--radius 0` for an ideal point tip.

On read, atoms are centred along the z-direction of the cell so that there is vacuum above **and** below the slab; the cube data is rolled by the same number of grid points along z, keeping the LDOS aligned with the atoms. The shift is rounded to the nearest grid point so no resampling is introduced.

## Installation

```bash
pip install -e .
```

For the desktop interactive GUI (requires Tk):
```bash
pip install -e ".[interactive]"
```

For development (adds pytest):
```bash
pip install -e ".[dev]"
```

## Usage

### Command line

```bash
# Constant-current image (default; iso-density chosen automatically)
stm-sim LDOS.cube -o stm_image.png

# Constant-height image
stm-sim LDOS.cube -m constant_height -H 1.5 -o stm_image.png

# 2x2 supercell repeat
stm-sim LDOS.cube --rho 0.001 -r 22 -o stm_2x2.png

# All options
stm-sim --help
```

### Python API

```python
from stm_sim.io import read_cube
from stm_sim.core import STMParams, simulate
from stm_sim.plotting import save_png

cube = read_cube("LDOS.cube")
params = STMParams(mode="constant_current", rho=1e-3, repeat=(2, 2))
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
| `-H, --height` | `20` | Scan height in Å (constant-height) |
| `-r, --repeat` | `11` | Unit cell repeats as two digits, e.g. `22` |
| `--overlay-repeat` | = `--repeat` | Repeat for the atom overlay only |
| `-c, --colormap` | `afmhot` | Matplotlib colormap name |
| `--radius` | `1.4` | STM tip radius in Å, analytic Tersoff-Hamann (`0` = point tip) |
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
    io.py           # Cube file reader (ASE)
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
