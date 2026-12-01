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


def test_cli_kappa_fit_failure_exits(ldos_cube_path, tmp_path, capsys):
    """Default finite tip on a cube without a vacuum tail: clean error, exit 1."""
    import pytest

    outfile = tmp_path / "never.png"
    with pytest.raises(SystemExit) as exc:
        main([str(ldos_cube_path), "--rho", "1e-3", "-o", str(outfile)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "kappa estimation failed" in err and "--kappa" in err
    assert not outfile.exists()


def test_cli_invalid_kappa_exits(ldos_cube_path, tmp_path, capsys):
    import pytest

    with pytest.raises(SystemExit) as exc:
        main([str(ldos_cube_path), "--kappa", "-1",
              "-o", str(tmp_path / "never.png")])
    assert exc.value.code == 1
    assert "kappa must be a positive finite" in capsys.readouterr().err


def test_cli_auto_rho_failure_exits(ldos_cube_path, tmp_path, capsys):
    import pytest

    with pytest.raises(SystemExit) as exc:
        main([str(ldos_cube_path), "-m", "constant_current", "--radius", "0",
              "-o", str(tmp_path / "never.png")])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "automatic constant-current iso failed" in err and "--rho" in err
