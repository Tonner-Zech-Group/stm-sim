"""Non-orthogonal cells (true parallelogram rendering) and Gaussian smearing."""

import matplotlib
import matplotlib.collections
import numpy as np
import pytest
from ase import Atoms

matplotlib.use("Agg")

from stm_sim.cli import main
from stm_sim.core import STMParams, simulate
from stm_sim.io import CubeData, read_cube
from stm_sim.plotting import _image_outline, render


def _skewed_cube(nx=24, ny=20, nz=40):
    """Synthetic slab in a 60-degree, rotated cell with a single bright atom."""
    a = np.array([6.0, -2.0, 0.0])
    b = np.array([1.0, 5.5, 0.0])
    c = np.array([0.0, 0.0, 16.0])
    atoms = Atoms("Cu", positions=[0.4 * a + 0.5 * b + [0, 0, 6.0]],
                  cell=[a, b, c], pbc=True)
    z = np.linspace(0, 16, nz, endpoint=False)
    data = np.exp(-2.0 * np.abs(z - 6.0))[None, None, :] * np.ones((nx, ny, 1))
    data = data[:, :, ::-1].copy()  # index 0 = vacuum side, like read_cube
    return CubeData(data=data, atoms=atoms, origin=np.zeros(3),
                    nx=nx, ny=ny, nz=nz, dx=np.linalg.norm(a) / nx,
                    dy=np.linalg.norm(b) / ny, dz=16 / nz)


def test_projection_follows_cell_vectors():
    cube = _skewed_cube()
    res = simulate(cube, STMParams(mode="constant_height", height=8, radius=0,
                                   repeat=(2, 3)))
    a, b = cube.atoms.cell[0, :2], cube.atoms.cell[1, :2]
    corners = _image_outline(res)
    np.testing.assert_allclose(corners[0], [0, 0], atol=1e-12)
    np.testing.assert_allclose(corners[1], 3 * a, atol=1e-12)        # columns -> a
    np.testing.assert_allclose(corners[2], 3 * a + 2 * b, atol=1e-12)
    np.testing.assert_allclose(corners[3], 2 * b, atol=1e-12)        # rows -> b


def test_render_uses_parallelogram_mesh():
    cube = _skewed_cube()
    res = simulate(cube, STMParams(mode="constant_height", height=8, radius=0))
    fig = render(res, atoms=cube.atoms)
    ax = fig.axes[0]
    assert not ax.get_images(), "imshow would stretch a skewed cell"
    meshes = [c for c in ax.collections
              if isinstance(c, matplotlib.collections.QuadMesh)]
    assert len(meshes) == 1
    # overlay artists are clipped to the image parallelogram
    others = [c for c in ax.collections if c is not meshes[0]]
    assert others and all(c.get_clip_path() is not None for c in others)


def test_sigma_zero_is_identity(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    p = dict(mode="constant_height", height=2.5, radius=0)
    a = simulate(cube, STMParams(**p)).imdata
    b = simulate(cube, STMParams(**p, sigma=0)).imdata
    np.testing.assert_array_equal(a, b)


def test_sigma_smooths_periodically(ldos_cube_path):
    cube = read_cube(ldos_cube_path)
    p = dict(mode="constant_height", height=2.5, radius=0)
    raw = simulate(cube, STMParams(**p)).imdata
    sm = simulate(cube, STMParams(**p, sigma=3)).imdata
    # periodic Gaussian conserves the mean and reduces the variance
    assert sm.mean() == pytest.approx(raw.mean(), rel=1e-6)
    assert sm.std() < raw.std()
    # tiling a periodically smeared cell is seamless: tile == smeared cell repeated
    tiled = simulate(cube, STMParams(**p, sigma=3, repeat=(2, 2))).imdata
    np.testing.assert_allclose(tiled, np.tile(sm, (2, 2)))


def test_sigma_validation():
    with pytest.raises(ValueError):
        STMParams(sigma=-1)


def test_cli_sigma(ldos_cube_path, tmp_path, monkeypatch):
    seen = {}
    import stm_sim.core as core
    orig = core.simulate

    def spy(cube, params):
        seen["p"] = params
        return orig(cube, params)

    monkeypatch.setattr(core, "simulate", spy)
    out = tmp_path / "sigma.png"
    main([str(ldos_cube_path), "--radius", "0", "--sigma", "3", "--rho", "1e-3",
          "-o", str(out)])
    assert out.exists()
    assert seen["p"].radius == 0.0 and seen["p"].sigma == 3.0
    main([str(ldos_cube_path), "--radius", "0", "--rho", "1e-3", "-o", str(out)])
    assert seen["p"].sigma == 0.0
