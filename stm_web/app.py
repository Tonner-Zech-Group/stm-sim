"""FastAPI web application for STM image generation.

Students upload a cube file or TAPE41, select imaging parameters,
and receive an annotated STM image.
"""

from __future__ import annotations

import base64
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from stm_sim.core import STMParams, simulate
from stm_sim.io import read_cube
from stm_sim.plotting import render_to_bytes
from stm_sim.vol2cube import HAS_PLAMS, convert_tape41

from .sessions import SessionCache

WEB_DIR = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))

cache = SessionCache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    cache.clear()


app = FastAPI(title="STM Simulator", version="0.2.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


def _is_tape41(filename: str) -> bool:
    """Detect whether an uploaded file is a TAPE41 (not a cube file)."""
    name = filename.lower()
    return not name.endswith((".cube", ".cub"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the upload form."""
    return TEMPLATES.TemplateResponse(
        request, "index.html", context={"has_plams": HAS_PLAMS}
    )


@app.post("/simulate", response_class=HTMLResponse)
async def run_simulation(
    request: Request,
    cubefile: UploadFile = File(None),
    session_key: str = Form(""),
    group_number: str = Form(""),
    mode: str = Form("constant_height"),
    rho: float = Form(1e-4),
    height: float = Form(20.0),
    repeat: str = Form("11"),
    colormap: str = Form("Greys_r"),
    radius: float = Form(0.7),
    convolve_3d: bool = Form(False),
    zoom: int = Form(1),
    centering: bool = Form(False),
    flip: bool = Form(False),
    show_atoms: bool = Form(False),
    show_colorbar: bool = Form(False),
    show_title: bool = Form(False),
):
    """Process an uploaded cube or TAPE41 file and return the STM image."""
    raw = b""
    if cubefile is not None:
        raw = await cubefile.read()
    has_file = bool(raw) and bool(getattr(cubefile, "filename", ""))

    # Try to reuse a cached session when no new file is uploaded
    cube = None
    key = session_key

    if not has_file and key:
        cube = cache.get(key)

    if not has_file and cube is None:
        return TEMPLATES.TemplateResponse(
            request, "index.html",
            context={
                "error": "No file uploaded and no active session. "
                         "Please upload a file.",
                "has_plams": HAS_PLAMS,
            },
        )

    if has_file:
        filename = cubefile.filename or "upload.cube"
        key = cache.file_hash(raw)

        # Handle TAPE41 files: convert to cube first
        if _is_tape41(filename):
            if not HAS_PLAMS:
                return TEMPLATES.TemplateResponse(
                    request, "index.html",
                    context={
                        "error": "TAPE41 upload requires plams, which is "
                                 "not installed.",
                        "has_plams": HAS_PLAMS,
                    },
                )
            cube = cache.get(key)
            if cube is None:
                with tempfile.TemporaryDirectory(prefix="stm_tape41_") as tmpdir:
                    tape41_path = Path(tmpdir) / "TAPE41"
                    tape41_path.write_bytes(raw)
                    cube_paths = convert_tape41(
                        tape41_path,
                        output_dir=tmpdir,
                        do_centering=centering,
                        do_flip=flip,
                    )
                    if not cube_paths:
                        return TEMPLATES.TemplateResponse(
                            request, "index.html",
                            context={
                                "error": "No volume data found in TAPE41.",
                                "has_plams": HAS_PLAMS,
                            },
                        )
                    cube = read_cube(cube_paths[0])
                    cube_bytes = cube_paths[0].read_bytes()
                    cache.store_cube(key, cube_bytes, "converted.cube")
        else:
            cube = cache.store_cube(key, raw, filename)

    # Parse repeat string
    try:
        rep = (int(repeat[0]), int(repeat[1]))
    except (IndexError, ValueError):
        rep = (1, 1)

    params = STMParams(
        mode=mode,
        rho=rho,
        height=height,
        repeat=rep,
        radius=radius,
        convolve_3d=convolve_3d,
        zoom=zoom,
        colormap=colormap,
    )

    result = simulate(cube, params)

    # Build title string
    if mode == "constant_current":
        param_str = f"ρ = {rho:.1e}"
    else:
        param_str = f"z = {height:.1f} Å"
    title_parts = [f"STM ({mode.replace('_', ' ')}, {param_str})"]
    if group_number:
        title_parts.append(f"Group {group_number}")
    title = " — ".join(title_parts)

    img_bytes = render_to_bytes(
        result,
        atoms=cube.atoms if show_atoms else None,
        repeat=rep,
        colormap=colormap,
        title=title if show_title else None,
        show_colorbar=show_colorbar,
    )
    img_b64 = base64.b64encode(img_bytes).decode()

    return TEMPLATES.TemplateResponse(
        request,
        "index.html",
        context={
            "has_plams": HAS_PLAMS,
            "session_key": key,
            "image_data": img_b64,
            "title": title,
            "group_number": group_number,
            "mode": mode,
            "rho": rho,
            "height": height,
            "repeat": repeat,
            "colormap": colormap,
            "radius": radius,
            "convolve_3d": convolve_3d,
            "zoom": zoom,
            "centering": centering,
            "flip": flip,
            "show_atoms": show_atoms,
            "show_colorbar": show_colorbar,
            "show_title": show_title,
            "missed": result.missed if mode == "constant_current" else None,
            "grid_info": f"{cube.nx} × {cube.ny} × {cube.nz}",
        },
    )


@app.post("/unload", response_class=HTMLResponse)
async def unload_session(
    request: Request,
    session_key: str = Form(""),
):
    """Clear a cached session and return a fresh form."""
    if session_key:
        cache.evict(session_key)
    return TEMPLATES.TemplateResponse(
        request, "index.html", context={"has_plams": HAS_PLAMS}
    )
