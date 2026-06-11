"""Tests for the FastAPI web application."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stm_sim.vol2cube import HAS_PLAMS
from stm_web.app import app, cache

client = TestClient(app)

CUBE_PATH = Path(__file__).parent / "test_data" / "LDOS.cube"
TAPE41_PATH = Path(__file__).parent / "test_data" / "TAPE41"


@pytest.fixture(autouse=True)
def _clear_cache():
    yield
    cache.cleanup_expired()


def test_index_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "STM Simulator" in r.text


def test_simulate_constant_current():
    with open(CUBE_PATH, "rb") as f:
        r = client.post(
            "/simulate",
            files={"cubefile": ("LDOS.cube", f, "application/octet-stream")},
            data={
                "group_number": "7",
                "mode": "constant_current",
                "rho": "0.001",
                "height": "20",
                "repeat": "11",
                "colormap": "Greys_r",
                "radius": "0",
                "zoom": "1",
            },
        )
    assert r.status_code == 200
    assert "image_data" in r.text or "data:image/png;base64," in r.text
    assert "Group 7" in r.text


def test_simulate_constant_height():
    with open(CUBE_PATH, "rb") as f:
        r = client.post(
            "/simulate",
            files={"cubefile": ("LDOS.cube", f, "application/octet-stream")},
            data={
                "group_number": "2",
                "mode": "constant_height",
                "rho": "0.001",
                "height": "1.0",
                "repeat": "11",
                "colormap": "afmhot",
                "radius": "0",
                "zoom": "1",
            },
        )
    assert r.status_code == 200
    assert "data:image/png;base64," in r.text


def test_simulate_empty_upload():
    r = client.post(
        "/simulate",
        files={"cubefile": ("empty.cube", b"", "application/octet-stream")},
        data={"mode": "constant_current", "rho": "0.001", "height": "20",
              "repeat": "11", "colormap": "Greys_r", "radius": "0", "zoom": "1"},
    )
    assert r.status_code == 200
    assert "No file uploaded" in r.text


@pytest.mark.skipif(not HAS_PLAMS, reason="plams not installed")
def test_simulate_tape41_upload():
    """Upload a TAPE41 file and verify it gets converted and rendered."""
    with open(TAPE41_PATH, "rb") as f:
        r = client.post(
            "/simulate",
            files={"cubefile": ("TAPE41", f, "application/octet-stream")},
            data={
                "group_number": "5",
                "mode": "constant_height",
                "rho": "0.001",
                "height": "0.5",
                "repeat": "11",
                "colormap": "Greys_r",
                "radius": "0",
                "zoom": "1",
            },
        )
    assert r.status_code == 200
    assert "data:image/png;base64," in r.text
    assert "Group 5" in r.text


def test_session_reuse():
    """After uploading once, the session key lets us re-generate without
    uploading again."""
    import re

    with open(CUBE_PATH, "rb") as f:
        r1 = client.post(
            "/simulate",
            files={"cubefile": ("LDOS.cube", f, "application/octet-stream")},
            data={
                "mode": "constant_height", "height": "1.0", "rho": "0.001",
                "repeat": "11", "colormap": "Greys_r", "radius": "0", "zoom": "1",
            },
        )
    assert r1.status_code == 200
    assert "data:image/png;base64," in r1.text

    # Extract session key from hidden field
    m = re.search(r'name="session_key"\s+value="([a-f0-9]+)"', r1.text)
    assert m, "session_key not found in response"
    key = m.group(1)

    # Re-submit with different colormap but NO file — should reuse cache
    r2 = client.post(
        "/simulate",
        data={
            "session_key": key,
            "mode": "constant_height", "height": "1.0", "rho": "0.001",
            "repeat": "22", "colormap": "inferno", "radius": "0", "zoom": "1",
        },
    )
    assert r2.status_code == 200
    assert "data:image/png;base64," in r2.text
    assert "inferno" in r2.text or "session_key" in r2.text


def test_unload_session():
    """The /unload endpoint clears the cached session."""
    import re

    with open(CUBE_PATH, "rb") as f:
        r1 = client.post(
            "/simulate",
            files={"cubefile": ("LDOS.cube", f, "application/octet-stream")},
            data={
                "mode": "constant_height", "height": "1.0", "rho": "0.001",
                "repeat": "11", "colormap": "Greys_r", "radius": "0", "zoom": "1",
            },
        )
    m = re.search(r'name="session_key"\s+value="([a-f0-9]+)"', r1.text)
    key = m.group(1)

    # Unload
    r2 = client.post("/unload", data={"session_key": key})
    assert r2.status_code == 200
    assert "session_key" not in r2.text or 'value=""' in r2.text

    # Re-submit with old key should fail (no file, expired session)
    r3 = client.post(
        "/simulate",
        data={"session_key": key, "mode": "constant_height", "height": "1.0",
              "rho": "0.001", "repeat": "11", "colormap": "Greys_r",
              "radius": "0", "zoom": "1"},
    )
    assert "No file uploaded" in r3.text


@pytest.mark.skipif(not HAS_PLAMS, reason="plams not installed")
def test_simulate_tape41_with_centering():
    with open(TAPE41_PATH, "rb") as f:
        r = client.post(
            "/simulate",
            files={"cubefile": ("TAPE41", f, "application/octet-stream")},
            data={
                "group_number": "1",
                "mode": "constant_height",
                "height": "0.5",
                "rho": "0.001",
                "repeat": "11",
                "colormap": "Greys_r",
                "radius": "0",
                "zoom": "1",
                "centering": "true",
            },
        )
    assert r.status_code == 200
    assert "data:image/png;base64," in r.text
