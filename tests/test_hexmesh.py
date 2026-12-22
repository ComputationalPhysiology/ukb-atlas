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


# --- clipped LV-only -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def plane():
    from ukb import clip

    origin, normal = np.array(clip.default_origin()), np.array(clip.default_normal())
    return origin, normal / np.linalg.norm(normal)


@pytest.fixture(scope="module")
def clipped_mean(points, plane):
    return hexmesh.build_clipped_lv(points, *plane, where="mean ED")


def _assert_clipped(mesh, plane):
    origin, normal = plane
    assert scaled_jacobians(mesh).min() > 0.3
    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == hexmesh.CLIPPED_LV_MARKERS
    base = np.unique(mesh.group("BASE").entities)
    assert np.abs((mesh.points[base] - origin) @ normal).max() < 1e-6
    assert ((mesh.points - origin) @ normal).max() < 1e-6
    assert len(mesh.group("RV_SEPTUM").entities) > 0
    check_facets_outward(mesh)


def test_clipped_lv_mean(clipped_mean, plane):
    _assert_clipped(clipped_mean, plane)
    assert clipped_mean.cell_type == "hexahedron"


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("std", [-1.5, 1.5])
def test_clipped_lv_shapes(atlas_path, plane, mode, std):
    pts = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    _assert_clipped(hexmesh.build_clipped_lv(pts, *plane), plane)


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("std", [-3.0, 3.0])
def test_clipped_lv_extreme_shapes(atlas_path, plane, mode, std):
    """Extreme shapes mesh, or raise naming the shape: never a folded mesh."""
    pts = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    where = f"mode {mode} at {std}"
    try:
        mesh = hexmesh.build_clipped_lv(pts, *plane, where=where)
    except ValueError as e:
        assert where in str(e)
        return
    _assert_clipped(mesh, plane)


def test_clipped_lv_es(shapes, plane):
    origin, normal = plane
    with pytest.raises(ValueError, match="mean ES.*toward the apex"):
        hexmesh.build_clipped_lv(shapes.ES, origin, normal, where="mean ES")
    lower = (origin - 10 * normal, normal)
    _assert_clipped(hexmesh.build_clipped_lv(shapes.ES, *lower), lower)


def test_clipped_lv_surfaces_on_atlas(points, plane, clipped_mean):
    from ukb import meridian

    endo, outer = meridian.clipped_lv(points, 2, *plane, "mean ED")
    for name, surf in (("LV_ENDO", endo), ("EPI", outer), ("RV_SEPTUM", outer)):
        nodes = clipped_mean.points[np.unique(clipped_mean.group(name).entities)]
        _, closest = surf.find_closest_cell(nodes, return_closest_point=True)
        # between two meridians a node lies on a chord: within 0.1 mm (< 5% of a cell)
        assert np.linalg.norm(nodes - closest, axis=1).max() < 0.1, name


def test_clipped_lv_order_2(points, plane):
    mesh = hexmesh.build_clipped_lv(points, *plane, order=2)
    assert mesh.order == 2
    dets, _ = jacobian_determinants(mesh)
    assert dets.min() > 0
    _assert_clipped(mesh, plane)


def test_clipped_lv_layers(points, plane):
    three = hexmesh.build_clipped_lv(points, *plane, layers=3)
    six = hexmesh.build_clipped_lv(points, *plane, layers=6)
    _assert_clipped(six, plane)
    assert len(six.cells) == 2 * len(three.cells)


def test_clipped_lv_refine_1(points, plane, clipped_mean):
    import time

    start = time.perf_counter()
    mesh = hexmesh.build_clipped_lv(points, *plane, refine=1)
    assert time.perf_counter() - start < 60
    _assert_clipped(mesh, plane)
    assert len(mesh.cells) > 4 * len(clipped_mean.cells)


def test_cell_size(points):
    assert 1.5 < hexmesh.cell_size(points, 0) < 4.0
    assert np.isclose(hexmesh.cell_size(points, 1), hexmesh.cell_size(points, 0) / 2)


# --- clipped BiV ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def biv_plane(plane):
    origin, normal = plane
    return origin - hexmesh.BIV_HEX_BASE_OFFSET * normal, normal


@pytest.fixture(scope="module")
def clipped_biv_mean(points, biv_plane):
    return hexmesh.build_clipped_biv(points, *biv_plane, where="mean ED")


def _assert_clipped_biv(mesh, plane, worst=0.1):
    origin, normal = plane
    assert mesh.cell_type == "hexahedron"
    assert scaled_jacobians(mesh).min() > worst
    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == hexmesh.CLIPPED_BIV_MARKERS
    base = np.unique(mesh.group("BASE").entities)
    assert np.abs((mesh.points[base] - origin) @ normal).max() < 1e-6
    assert ((mesh.points - origin) @ normal).max() < 1e-6
    check_facets_outward(mesh)


def test_clipped_biv_mean(clipped_biv_mean, biv_plane):
    _assert_clipped_biv(clipped_biv_mean, biv_plane)


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("std", [-1.5, 1.5])
def test_clipped_biv_shapes(atlas_path, biv_plane, mode, std):
    pts = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    _assert_clipped_biv(hexmesh.build_clipped_biv(pts, *biv_plane), biv_plane)


@pytest.mark.parametrize(
    "case, mode, std",
    [("ED", 0, -3.0), ("ED", 0, 3.0), ("ED", 1, -3.0), ("ED", 1, 3.0), ("ES", 0, 0.0)],
)
def test_clipped_biv_extreme_shapes(atlas_path, biv_plane, case, mode, std):
    """Extreme shapes and ES mesh, or raise naming the shape: never a folded mesh."""
    pts = getattr(atlas.generate_points(atlas_path, mode=mode, std=std), case)
    where = f"mode {mode} at {std}, {case}"
    try:
        mesh = hexmesh.build_clipped_biv(pts, *biv_plane, where=where)
    except ValueError as e:
        assert where in str(e)
        return
    _assert_clipped_biv(mesh, biv_plane, worst=0.0)  # the quality gate only: not folded


def test_clipped_biv_surfaces_on_atlas(points, biv_plane, clipped_biv_mean):
    from ukb import meridian

    c = meridian.clipped_biv(points, 2, *biv_plane, "mean ED")
    region = np.asarray(c.outer.cell_data["region"])
    outer = {
        name: c.outer.extract_cells(region == meridian.REGIONS_OUTER.index(name)).extract_surface()
        for name in ("LV_EPI", "RV_SEPTUM")
    }
    targets = {
        "LV_ENDO": [c.endo],
        "RV_ENDO": [outer["RV_SEPTUM"], c.rv_endo_rays],
        "EPI": [outer["LV_EPI"], c.rv_epi_rays],
    }
    for name, surfaces in targets.items():
        nodes = clipped_biv_mean.points[np.unique(clipped_biv_mean.group(name).entities)]
        dist = np.min(
            [
                np.linalg.norm(
                    nodes - s.find_closest_cell(nodes, return_closest_point=True)[1], axis=1
                )
                for s in surfaces
            ],
            axis=0,
        )
        assert dist.max() < 0.1, name


@pytest.mark.parametrize(
    "mode, std", [(-1, 0.0), (0, -1.5), (0, 1.5), (1, -1.5), (1, 1.5), (2, -1.5), (2, 1.5)]
)
def test_clipped_biv_order_2(atlas_path, biv_plane, mode, std):
    pts = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    mesh = hexmesh.build_clipped_biv(pts, *biv_plane, order=2)
    assert mesh.order == 2
    _assert_clipped_biv(mesh, biv_plane, worst=0.0)  # the quality gate only: not folded


def _unit_hex(order):
    from cardiac_geometries_core.structured import Block, assemble

    faces = {f: "Surface" for f in ("u0", "u1", "v0", "v1", "w0", "w1")}
    block = Block(lambda u, v, w: np.stack([u, v, w], axis=-1), (1, 1, 1), faces)
    return assemble([block], order, {"Surface": (2, 1), "Wall": (3, 1)})


def _fold_mid_node(mesh, depth):
    """Pull the mid-node of the edge between corners 0 and 1 across the cell by ``depth``."""
    points = mesh.points.copy()
    c = mesh.cells[0]
    mid = [k for k in c[8:] if np.allclose(points[k], 0.5 * (points[c[0]] + points[c[1]]))]
    points[mid[0]] += depth * (points[c[3]] - points[c[0]])
    return type(mesh)(points, mesh.cells, mesh.cell_type, mesh.order, mesh.groups), mid[0]


def test_straighten_inverted_warns(caplog):
    mesh, mid = _fold_mid_node(_unit_hex(2), 0.6)
    assert jacobian_determinants(mesh)[0].min() <= 0
    with caplog.at_level("WARNING", logger="ukb.hexmesh"):
        out = hexmesh._straighten_inverted(mesh, "the cube", max_move=1.0)
    assert jacobian_determinants(out)[0].min() > 0
    assert np.allclose(out.points[mid], [0.5, 0.0, 0.0])
    assert any(
        r.levelname == "WARNING" and "the cube" in r.message and "1 " in r.message
        for r in caplog.records
    )


def test_straighten_inverted_bounded():
    mesh, _ = _fold_mid_node(_unit_hex(2), 0.6)
    with pytest.raises(ValueError, match="the cube"):
        hexmesh._straighten_inverted(mesh, "the cube", max_move=0.5)


def test_clipped_biv_layers(points, biv_plane):
    _assert_clipped_biv(hexmesh.build_clipped_biv(points, *biv_plane, layers=4), biv_plane)


def test_clipped_biv_refine_1(points, biv_plane):
    _assert_clipped_biv(hexmesh.build_clipped_biv(points, *biv_plane, refine=1), biv_plane)


def test_clipped_biv_default_plane_raises(points, plane):
    with pytest.raises(ValueError, match="mean ED.*toward the apex"):
        hexmesh.build_clipped_biv(points, *plane, where="mean ED")
