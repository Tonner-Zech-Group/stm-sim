# stm-sim

Simulated STM image generation from DFT cube files using the Tersoff-Hamann approximation.

Part of the PThC3 (BSc 6th semester) Praktikum at Universitat Leipzig.

## Overview

`stm-sim` reads Gaussian cube files (e.g. LDOS data from BAND/AMS or VASP) and produces simulated Scanning Tunneling Microscopy images in two modes:

- **Constant current**: finds the z-height where electron density equals a threshold -- produces a topographic map
- **Constant height**: slices the density at a fixed height -- produces a current map

By default the projected image is convolved with a 2D disk of physical radius `--radius` (default **1.4 Å**) -- a fast tip-broadening model that sits where the old Gaussian smoothing used to. For a physically more accurate (but slower) tip model, add `--convolve-3d` to instead convolve the volumetric LDOS with a 3D sphere *before* projection. Set `--radius 0` to disable smoothing entirely.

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
| `-m, --mode` | `constant_height` | `constant_current` or `constant_height` |
| `--rho` | `1e-4` | Density threshold (constant-current) |
| `-H, --height` | `20` | Scan height in Angstrom (constant-height) |
| `-r, --repeat` | `11` | Unit cell repeats as two digits, e.g. `22` |
| `-c, --colormap` | `Greys_r` | Matplotlib colormap name |
| `--radius` | `1.4` | STM tip radius in Å (2D disk convolution of the projected image by default; `0` = no smoothing) |
| `--convolve-3d` | | Use a 3D sphere convolution of the volumetric LDOS *before* projection instead of the default 2D disk -- physically the correct tip model, but slow |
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
    defaults.py     # Default parameters
    io.py           # Cube file reader (ASE)
    core.py         # STM simulation (constant-current, constant-height, projection)
    plotting.py     # Headless image rendering (atom overlay via AtomsPlotter)
    cli.py          # Command-line interface
    vol2cube.py     # AMS TAPE41 → cube converter (optional, requires scm.plams)
stm_web/
    app.py          # FastAPI web application
    sessions.py     # Cube data cache
    templates/      # Jinja2 HTML templates
    static/         # CSS
```

## Web interface

A FastAPI-based web app lets students upload cube files **or TAPE41 files** and generate STM images in the browser. TAPE41 files are automatically converted to cube format on upload. Uploaded files are cached so that imaging parameters can be adjusted without re-uploading; the session expires after 2 hours of inactivity.

The Display Options panel includes toggles for **Show atoms**, **Show colorbar**, and **Show title**. Unchecking all three produces a clean image suitable for VR visualisation or further processing. Pressing **Enter** in any input field submits the form (generates the image).

The STM image carries `x [Å]` / `y [Å]` axes so structures with different cell sizes are visibly distinguishable. The atom + bond overlay is rendered by the [AtomsPlotter](https://github.com/Tonner-Zech-Group/AtomsPlotter) package (`atoms_plotter.plot_atoms_2D` with `colorbonds=True`, `draw_outline=True`) — gradient colour bonds, per-element atom colours including Au, and a thin black outline on atoms and bonds. The default image is **constant-height with a 2D disk smoothing of radius 1.4 Å** (set `radius=0` for the raw electron density; check **3D sphere (slower)** under the radius field for the physically correct tip model).

### Development

```bash
pip install -e ".[web,plams,dev]"
uvicorn stm_web.app:app --reload
```

Open http://localhost:8000 to access the upload form.

### Production deployment (systemd)

One-time setup (as root):
```bash
sudo bash systemd/install.sh
```

This installs a systemd service and a polkit rule so that **any local user** can manage it:
```bash
systemctl start stm-sim     # start the service
systemctl stop stm-sim      # stop
systemctl restart stm-sim   # rebuild and restart
systemctl status stm-sim    # check status
```

The service listens on **port 80** and is accessible from the network. TAPE41 conversion is included (`plams` installed automatically in the Docker image).

### Docker (manual)

```bash
docker compose up -d
```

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
