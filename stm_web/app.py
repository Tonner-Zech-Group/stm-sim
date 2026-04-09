"""FastAPI web application for STM image generation.

Students upload a cube file (or TAPE41), select imaging parameters,
and receive an annotated STM image.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from stm_sim.core import STMParams, simulate
from stm_sim.plotting import render_to_bytes

from .sessions import SessionCache

WEB_DIR = Path(__file__).parent
TEMPLATES = Jinja2Templates(directory=str(WEB_DIR / "templates"))

cache = SessionCache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    cache.clear()


app = FastAPI(title="STM Simulator", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the upload form."""
    return TEMPLATES.TemplateResponse(request, "index.html")


@app.post("/simulate", response_class=HTMLResponse)
async def run_simulation(
    request: Request,
    cubefile: UploadFile = File(...),
    group_number: str = Form(""),
    mode: str = Form("constant_current"),
    rho: float = Form(1e-4),
    height: float = Form(20.0),
    repeat: str = Form("11"),
    colormap: str = Form("Greys_r"),
    sigma: float = Form(3.0),
    zoom: int = Form(2),
):
    """Process an uploaded cube file and return the STM image."""
    raw = await cubefile.read()
    if not raw:
        return TEMPLATES.TemplateResponse(
            request, "index.html", context={"error": "No file uploaded."}
        )

    # Parse repeat string
    try:
        rep = (int(repeat[0]), int(repeat[1]))
    except (IndexError, ValueError):
        rep = (1, 1)

    # Cache the parsed cube data
    key = cache.file_hash(raw)
    cube = cache.store_cube(key, raw, cubefile.filename or "upload.cube")

    params = STMParams(
        mode=mode,
        rho=rho,
        height=height,
        repeat=rep,
        sigma=sigma,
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
        atoms=cube.atoms,
        repeat=rep,
        colormap=colormap,
        title=title,
    )
    img_b64 = base64.b64encode(img_bytes).decode()

    return TEMPLATES.TemplateResponse(
        request,
        "index.html",
        context={
            "image_data": img_b64,
            "title": title,
            "group_number": group_number,
            "mode": mode,
            "rho": rho,
            "height": height,
            "repeat": repeat,
            "colormap": colormap,
            "sigma": sigma,
            "zoom": zoom,
            "missed": result.missed if mode == "constant_current" else None,
            "grid_info": f"{cube.nx} × {cube.ny} × {cube.nz}",
        },
    )
