import numpy as np
import pytest
from scipy.spatial import cKDTree

from ukb import atlas, hexgrid, hextopology, smooth


@pytest.fixture(scope="module")
def points(atlas_path):
    return atlas.generate_points(atlas_path, mode=-1).ED


@pytest.fixture(scope="module")
def topo(points):
    return hextopology.topology(points)


@pytest.fixture(scope="module")
def walls(points, topo):
    return hexgrid.wall_blocks(points, topo, n=4, layers=4, order=1)


@pytest.mark.parametrize(
    "n, layers, expected", [(4, 4, 4), (4, 6, 6), (8, 8, 8), (8, 4, 6), (16, 8, 10)]
)
def test_diagonal_cells(n, layers, expected):
    assert hexgrid.diagonal_cells(n, layers) == expected


@pytest.mark.parametrize("n, layers, smallest", [(4, 2, 4), (8, 5, 4), (16, 6, 8), (32, 10, 12)])
def test_diagonal_cells_invalid(n, layers, smallest):
    with pytest.raises(ValueError, match=f"the smallest valid value is {smallest}\\)"):
        hexgrid.diagonal_cells(n, layers)


def test_cells_per_side():
    assert [hexgrid.cells_per_side(r) for r in range(4)] == [4, 8, 16, 32]


def test_triangle_split():
    assert hexgrid.triangle_split(4, 4, 4) == (2, 2, 2)
    assert hexgrid.triangle_split(4, 4, 6) == (1, 3, 3)
    with pytest.raises(ValueError):
        hexgrid.triangle_split(3, 4, 4)
    with pytest.raises(ValueError):
        hexgrid.triangle_split(2, 2, 6)


def test_coons_unit_square():
    p, q = 3, 5
    s = np.linspace(0, 1, p + 1)
    t = np.linspace(0, 1, q + 1)
    expected = np.stack([*np.meshgrid(s, t, indexing="ij"), np.zeros((p + 1, q + 1))], axis=-1)
    result = hexgrid.coons(expected[0], expected[-1], expected[:, 0], expected[:, -1])
    assert result.shape == (p + 1, q + 1, 3)
    np.testing.assert_allclose(result, expected, atol=1e-15)


def test_coons_mismatched_corners():
    side = np.zeros((3, 3))
    other = side.copy()
    other[0] = 1.0
    with pytest.raises(ValueError):
        hexgrid.coons(side, side, other, side)


def test_wall_blocks(points, topo, walls):
    assert len(walls) == len(topo.walls) == 167
    for block, wall in zip(walls, topo.walls):
        assert block.grid.shape == (5, 5, 5, 3)
        np.testing.assert_allclose(block.grid[:, :, 0], points[topo.grids[wall.inner]], atol=1e-9)
        np.testing.assert_allclose(block.grid[:, :, -1], points[topo.grids[wall.outer]], atol=1e-9)
        assert block.faces["w0"] == f"inner:{wall.kind}"
        assert block.faces["w1"] == f"outer:{wall.kind}"
        face_of = {"i0": "u0", "i4": "u1", "j0": "v0", "j4": "v1"}
        valves = {face_of[s]: v for s, v in wall.sides.items() if v != "junction"}
        assert {f: r for f, r in block.faces.items() if f[0] != "w"} == valves


def test_wall_blocks_order_2(points, topo):
    blocks = hexgrid.wall_blocks(points, topo, n=4, layers=6, order=2)
    assert blocks[0].grid.shape == (9, 9, 13, 3)


def test_wall_blocks_refine_1(points, topo):
    blocks = hexgrid.wall_blocks(points, topo, n=8, layers=4, order=1)
    refined = cKDTree(smooth.refine(points, 1)[0])
    surface = np.concatenate([b.grid[:, :, [0, -1]].reshape(-1, 3) for b in blocks])
    distance, _ = refined.query(surface)
    assert distance.max() < 1e-9


def test_junction_blocks_ring(points, topo, walls):
    blocks = hexgrid.junction_blocks(walls, points, topo, n=4, layers=4, order=1)
    assert len(blocks) == 20 * 6
    per_station = [blocks[6 * k : 6 * k + 6] for k in range(20)]
    for k in range(20):
        for now, before in zip(per_station[k], per_station[k - 1]):
            np.testing.assert_allclose(now.grid[0], before.grid[-1], atol=1e-9)
    assert blocks[0].label == "junction station 0, ABC patch at A"
    roles = {r for b in blocks for r in b.faces.values()}
    assert roles == {"strip", "bridge"}

    lv_only = hexgrid.junction_blocks(walls, points, topo, 4, 4, 1, triangles=("ABC",))
    assert len(lv_only) == 20 * 3


def test_cell_counts(points, topo, walls):
    junction = hexgrid.junction_blocks(walls, points, topo, n=4, layers=4, order=1)
    cells = sum(int(np.prod(np.array(b.grid.shape[:3]) - 1)) for b in walls + junction)
    assert cells == 12608
