import numpy as np
import pytest
from cardiac_geometries_core.structured import (
    check_facets_outward,
    jacobian_determinants,
    scaled_jacobians,
)
from scipy.spatial import cKDTree

from ukb import atlas, hexgrid, hexmesh, hextopology, smooth, surface


@pytest.fixture(scope="module")
def shapes(atlas_path):
    return atlas.generate_points(atlas_path, mode=-1)


@pytest.fixture(scope="module")
def points(shapes):
    return shapes.ED


@pytest.fixture(scope="module")
def biv(points):
    return hexmesh.build(points, "biv", refine=0, layers=4)


@pytest.fixture(scope="module")
def lv(points):
    return hexmesh.build(points, "lv", refine=0, layers=4)


def _sizes(mesh):
    return {g.name: len(g.entities) for g in mesh.groups}


@pytest.mark.parametrize("geometry", ["biv", "lv"])
@pytest.mark.parametrize("refine, order", [(0, 1), (0, 2), (1, 1), (1, 2)])
def test_build(points, geometry, refine, order):
    mesh = hexmesh.build(points, geometry, refine=refine, order=order)
    assert mesh.cell_type == "hexahedron"
    assert mesh.order == order
    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == hexmesh.markers(geometry)
    check_facets_outward(mesh)
    assert scaled_jacobians(mesh).min() > 0
    if order == 2:
        assert jacobian_determinants(mesh)[0].min() > 0


def test_markers():
    assert hexmesh.markers("biv") == {
        "LV_ENDO": (2, 1),
        "RV_ENDO": (2, 2),
        "EPI": (2, 3),
        "MV": (2, 4),
        "AV": (2, 5),
        "TV": (2, 6),
        "PV": (2, 7),
        "Wall": (3, 8),
    }
    assert hexmesh.markers("lv")["Wall"] == (3, 7)


def test_counts_biv(biv):
    assert len(biv.cells) == 12608
    assert _sizes(biv) == {
        "LV_ENDO": 1536,
        "RV_ENDO": 1840,
        "EPI": 2288,
        "MV": 192,
        "AV": 96,
        "TV": 160,
        "PV": 128,
        "Wall": 12608,
    }


def test_counts_lv(lv):
    assert len(lv.cells) == 7104
    assert _sizes(lv) == {
        "LV_ENDO": 1536,
        "RV_SEPTUM": 704,
        "EPI": 832,
        "SEPTAL_BRIDGE": 320,
        "MV": 192,
        "AV": 96,
        "Wall": 7104,
    }


@pytest.mark.parametrize("refine, layers, cells", [(0, 6, 19792), (1, 4, 48832), (1, None, 100864)])
def test_layer_variants(points, refine, layers, cells):
    mesh = hexmesh.build(points, "biv", refine=refine, layers=layers)
    assert len(mesh.cells) == cells


@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4, 5, 9])
@pytest.mark.parametrize("std", [-3.0, 3.0])
def test_extreme_modes_build(atlas_path, mode, std):
    points = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    mesh = hexmesh.build(points, "biv", layers=4, where=f"mode {mode} at {std} std")
    assert scaled_jacobians(mesh).min() > 0


@pytest.mark.slow
def test_build_refine_2(points):
    mesh = hexmesh.build(points, "biv", refine=2)
    assert mesh.cells.shape == (806912, 8)
    assert scaled_jacobians(mesh).min() > 0.02


def test_es_shape_builds(shapes):
    mesh = hexmesh.build(shapes.ES, "biv", layers=4, where="mean ES")
    assert scaled_jacobians(mesh).min() > 0


def test_lv_wall_cells_map_onto_biv_cells(biv, lv):
    """Biv smooths the junction cross-sections, so only lv cells made of nodes that are also
    biv nodes (the wall elements) are compared: they must be biv cells."""
    assert len(lv.cells) == 7104 and len(biv.cells) == 12608
    distance, mapped = cKDTree(biv.points).query(lv.points)
    close = (distance[lv.cells] < 1e-9).all(axis=1)
    assert close.sum() >= (52 + 44) * 4 * 4 * 4
    biv_cells = {tuple(c) for c in np.sort(biv.cells, axis=1)}
    lv_cells = np.sort(mapped[lv.cells[close]], axis=1)
    assert all(tuple(c) in biv_cells for c in lv_cells)


def test_surface_nodes_refine_0(points, biv):
    tpl = smooth.refine(points, 0)[1]
    nodes = np.unique(tpl.faces[tpl.regions["LV_ENDO"]])
    expected = points[nodes]
    group = biv.group("LV_ENDO").entities
    got = biv.points[np.unique(group)]
    key = lambda a: a[np.lexsort(a.T)]  # noqa: E731
    np.testing.assert_allclose(key(got), key(expected), atol=1e-9)


def test_surface_nodes_refine_1(points):
    mesh = hexmesh.build(points, "biv", refine=1, layers=4)
    refined, tpl = smooth.refine(points, 1)
    nodes = np.unique(tpl.faces[tpl.regions["LV_ENDO"]])
    got = mesh.points[np.unique(mesh.group("LV_ENDO").entities)]
    key = lambda a: a[np.lexsort(a.T)]  # noqa: E731
    np.testing.assert_allclose(key(got), key(refined[nodes]), atol=1e-9)


def _damaged(points, factor=3.0):
    topo = hextopology.topology(points)
    wall = next(w for w in topo.walls if w.kind == "lv")
    inner, outer = topo.grids[wall.inner][2, 2], topo.grids[wall.outer][2, 2]
    bad = points.copy()
    bad[inner] = points[inner] + factor * (points[outer] - points[inner])
    return topo, bad


def test_fold_is_caught_by_check_blocks(points, monkeypatch):
    """A node moved far outside its element folds a block. The damaged shape no longer
    matches the control faces, so the topology of the undamaged one is used."""
    topo, bad = _damaged(points)
    monkeypatch.setattr(hexmesh.hextopology, "topology", lambda _: topo)
    where = "mode 0 at 3.0 std, case ED"
    with pytest.raises(ValueError, match=rf"^{where}: lv element \d+ folds over .* at \[") as e:
        hexmesh.build(bad, "biv", layers=4, where=where)
    assert e.value.__cause__ is None


def test_damaged_shape_names_where(points):
    """The face matching of a damaged shape fails in topology(): the error names the shape."""
    _, bad = _damaged(points)
    where = "mode 0 at 3.0 std, case ED"
    with pytest.raises(ValueError, match=rf"^{where}: ") as e:
        hexmesh.build(bad, "biv", layers=4, where=where)
    assert isinstance(e.value.__cause__, ValueError)


def test_damaged_shape_key_error_names_where(points):
    topo = hextopology.topology(points)
    wall = next(w for w in topo.walls if w.kind == "lv")
    outer, inner = topo.grids[wall.outer][1, 1], topo.grids[wall.inner][1, 1]
    bad = points.copy()
    bad[outer] = points[inner]
    with pytest.raises(ValueError, match="^somewhere: ") as e:
        hexmesh.build(bad, "biv", layers=4, where="somewhere")
    assert isinstance(e.value.__cause__, KeyError)


def test_check_blocks_names_block(points):
    topo = hextopology.topology(points)
    walls = hexgrid.wall_blocks(points, topo, 4, 4, 1)
    flipped = walls[0]._replace(grid=walls[0].grid.copy())
    flipped.grid[2, 2, 2] += 10 * (flipped.grid[2, 2, 4] - flipped.grid[2, 2, 0])
    label = walls[0].label
    with pytest.raises(ValueError, match=rf"^somewhere: {label} folds over \(.* at \[.*\]\)"):
        hexmesh.check_blocks([flipped], where="somewhere")


def test_invalid_arguments(points):
    with pytest.raises(ValueError, match="smallest valid"):
        hexmesh.build(points, "biv", layers=5)
    with pytest.raises(ValueError, match="closed geometries are not supported for hexahedra"):
        hexmesh.build(points, "biv-closed")
    with pytest.raises(ValueError, match="Unknown geometry"):
        hexmesh.build(points, "heart")
    with pytest.raises(ValueError, match="order 1 or 2"):
        hexmesh.build(points, "biv", order=3)


def test_geometries_match_recipes():
    for geometry in hexmesh.HEX_GEOMETRIES:
        names = list(surface.RECIPES[geometry].surfaces)
        assert [k for k, (d, _) in hexmesh.markers(geometry).items() if d == 2] == names
