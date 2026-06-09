"""Tests for stm_sim.cli — command-line interface."""

from pathlib import Path

from stm_sim.cli import main


def test_cli_basic(ldos_cube_path, tmp_path):
    outfile = tmp_path / "out.png"
    main([
        str(ldos_cube_path),
        "-m", "constant_current",
        "--rho", "0.001",
        "--radius", "0",
        "-z", "1",
        "-o", str(outfile),
    ])
    assert outfile.exists()
    assert outfile.stat().st_size > 1000


def test_cli_constant_height(ldos_cube_path, tmp_path):
    outfile = tmp_path / "height.png"
    main([
        str(ldos_cube_path),
        "-m", "constant_height",
        "-H", "1.0",
        "--radius", "0",
        "-z", "1",
        "-o", str(outfile),
    ])
    assert outfile.exists()


def test_cli_repeat(ldos_cube_path, tmp_path):
    outfile = tmp_path / "repeat.png"
    main([
        str(ldos_cube_path),
        "-r", "22",
        "--radius", "0",
        "-z", "1",
        "--rho", "0.001",
        "-o", str(outfile),
    ])
    assert outfile.exists()
