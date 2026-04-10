# stm-sim

Simulated STM image generation from DFT cube files using the Tersoff-Hamann approximation.

Part of the PThC3 (BSc 6th semester) Praktikum at Universitat Leipzig.

## Overview

`stm-sim` reads Gaussian cube files (e.g. LDOS data from BAND/AMS or VASP) and produces simulated Scanning Tunneling Microscopy images in two modes:

- **Constant current**: finds the z-height where electron density equals a threshold -- produces a topographic map
- **Constant height**: slices the density at a fixed height -- produces a current map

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
# Constant-current image (default)
stm-sim LDOS.cube --rho 0.001 -o stm_image.png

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

Requires `plams` (automatically included in the Docker image). The converter reads geometry directly from the TAPE41 file — no full AMS installation or ams.rkf needed.

## CLI options

| Flag | Default | Description |
|---|---|---|
| `cubefile` | (required) | Path to Gaussian .cube file |
| `-m, --mode` | `constant_current` | `constant_current` or `constant_height` |
| `--rho` | `1e-4` | Density threshold (constant-current) |
| `-H, --height` | `20` | Scan height in Angstrom (constant-height) |
| `-r, --repeat` | `11` | Unit cell repeats as two digits, e.g. `22` |
| `-c, --colormap` | `Greys_r` | Matplotlib colormap name |
| `--sigma` | `3` | Gaussian smoothing sigma (grid points) |
| `-z, --zoom` | `2` | Interpolation zoom factor |
| `--zcut` | `0` | Height cutoff (Angstrom) |
| `-o, --output` | `<stem>_stm.png` | Output file path |
| `--no-atoms` | | Disable atom overlay |
| `--no-colorbar` | | Disable colour bar |
| `--dpi` | `300` | Image resolution |

## Package structure

```
stm_sim/
    __init__.py     # Version
    defaults.py     # Colour dictionaries, default parameters
    io.py           # Cube file reader (ASE)
    core.py         # STM simulation (constant-current, constant-height, projection)
    plotting.py     # Headless image rendering (Agg backend)
    cli.py          # Command-line interface
    vol2cube.py     # AMS TAPE41 → cube converter (optional, requires scm.plams)
stm_web/
    app.py          # FastAPI web application
    sessions.py     # Cube data cache
    templates/      # Jinja2 HTML templates
    static/         # CSS
```

## Web interface

A FastAPI-based web app lets students upload cube files **or TAPE41 files** and generate STM images in the browser. TAPE41 files are automatically converted to cube format on upload.

### Development

```bash
pip install -e ".[web,plams,dev]"
uvicorn stm_web.app:app --reload
```

Open http://localhost:8000 to access the upload form.

### Docker deployment

```bash
docker compose up -d
```

The service listens on port 8000. TAPE41 conversion is included (`plams` installed automatically).

### Web app structure

```
stm_web/
    __init__.py
    app.py              # FastAPI application
    sessions.py         # Cube data cache (SHA-256 keyed, TTL 2h)
    templates/
        index.html      # Upload form + result display
    static/
        style.css       # Universitat Leipzig themed styling
```

## Tests

```bash
pytest tests/ -v
```

## Planned features

- Session persistence across container restarts
