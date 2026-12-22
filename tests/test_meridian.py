import numpy as np
import pytest

from ukb import atlas, clip, meridian

pv = pytest.importorskip("pyvista")


def cup(a, c, res=120):
    """Half an ellipsoid below z = 0; the base plane is z = 0 with normal +z."""
    s = pv.ParametricEllipsoid(a, a, c, u_res=res, v_res=res, w_res=res).triangulate().clean()
    return s.clip(normal=(0, 0, 1), origin=(0, 0, 0), invert=True).triangulate().clean()


def test_meridian_on_ellipsoid():
    s = cup(25, 60)
    f = meridian.frame(s, np.zeros(3), np.array([0, 0, 1.0]))
    assert np.allclose(f.axis, [0, 0, -1], atol=1e-3)
    m = meridian.MeridianSurface(s, f)
    assert np.allclose(m.point(0.0, 0.0), [0, 0, -60], atol=0.5)
    rim = m.point(np.ones(16), np.linspace(0, 2 * np.pi, 16, endpoint=False))
    assert np.allclose(rim[:, 2], 0, atol=1e-6)
    assert np.allclose(np.hypot(rim[:, 0], rim[:, 1]), 25, atol=0.2)
    # theta runs counter-clockwise seen from the base (around +z)
    a, b = m.point(1.0, 0.0), m.point(1.0, 0.5 * np.pi)
    assert np.cross(a, b)[2] > 0


def test_meridian_not_star_shaped_raises():
    s = pv.merge([cup(10, 40).translate((-15, 0, 0)), cup(10, 40).translate((15, 0, 0))])
    f = meridian.Frame(
        np.zeros(3), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    )
    with pytest.raises(ValueError, match="star-shaped"):
        meridian.MeridianSurface(s, f, where="test shape")


def _cut_through_apex(noise):
    """A cut through the apex, which is two duplicate points (one per half) with sides ``noise``.

    Points: 0-2 on the far half (side < 0), 3 and 4 at the apex, 5-7 on the near half (side > 0).
    """
    side = np.array([-3.0, -2.0, -1.0, *noise, 1.0, 2.0, 3.0])
    height = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0])
    points = np.stack([side, np.zeros(8), height], axis=-1)
    lines = np.array([(k, k + 1) for k in range(7)])
    return points, lines, side, height


@pytest.mark.parametrize("noise", [(-5e-14, 3e-15), (3e-15, -5e-14), (0.0, 0.0), (1e-15, 1e-15)])
def test_walk_from_axis_ignores_rounding_at_the_apex(noise):
    """Which duplicate apex point is on which side is rounding noise (it differs between
    platforms): the walk must still go down the near half."""
    points, lines, side, height = _cut_through_apex(noise)

    def fail(reason):
        return ValueError(reason)

    out = meridian._walk_from_axis(points, lines, side, height, 1e-9, fail)
    assert np.allclose(out[-3:, 0], [1.0, 2.0, 3.0])
    assert (out[:, 0] >= -1e-9).all()


@pytest.fixture(scope="module")
def plane():
    origin, normal = np.array(clip.default_origin()), np.array(clip.default_normal())
    return origin, normal / np.linalg.norm(normal)


def boundary_nodes(s):
    tri = s.regular_faces
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[cnt == 1])


def test_clipped_lv_mean(atlas_path, plane):
    origin, normal = plane
    pts = atlas.generate_points(atlas_path).ED
    endo, outer = meridian.clipped_lv(pts, 2, origin, normal, "mean ED")
    for s in (endo, outer):
        rim = np.asarray(s.points)[boundary_nodes(s)]
        assert np.abs((rim - origin) @ normal).max() < 1e-6
        assert ((np.asarray(s.points) - origin) @ normal).max() < 1e-6
    assert set(np.unique(outer.cell_data["region"])) == {0, 1, 2}


def test_clipped_lv_es_raises(atlas_path, plane):
    origin, normal = plane
    pts = atlas.generate_points(atlas_path).ES
    with pytest.raises(ValueError, match="mean ES.*toward the apex"):
        meridian.clipped_lv(pts, 2, origin, normal, "mean ES")


def test_clipped_lv_flipped_plane_raises(atlas_path, plane):
    origin, normal = plane
    pts = atlas.generate_points(atlas_path).ED
    with pytest.raises(ValueError, match="flipped"):
        meridian.clipped_lv(pts, 2, origin, -normal, "flipped")


def test_clipped_lv_plane_near_apex(atlas_path, plane):
    """A plane close to the apex leaves small cups: they mesh or raise, never fold."""
    origin, normal = plane
    pts = atlas.generate_points(atlas_path).ED
    try:
        endo, outer = meridian.clipped_lv(pts, 2, origin - 60 * normal, normal, "low plane")
    except ValueError as e:
        assert "low plane" in str(e)
        return
    f = meridian.frame(endo, origin - 60 * normal, normal)
    for s in (endo, outer):
        try:
            meridian.MeridianSurface(s, f, where="low plane")
        except ValueError as e:
            assert "low plane" in str(e)


def test_meridians_of_the_mean(atlas_path, plane):
    origin, normal = plane
    pts = atlas.generate_points(atlas_path).ED
    endo, outer = meridian.clipped_lv(pts, 2, origin, normal, "mean ED")
    f = meridian.frame(endo, origin, normal)
    e, o = meridian.MeridianSurface(endo, f), meridian.MeridianSurface(outer, f)
    theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    for m in (e, o):
        rim = m.point(np.ones(32), theta)
        assert np.abs((rim - origin) @ normal).max() < 1e-6
    # the epicardium lies outside the endocardium at the same (t, theta)
    t = np.full(32, 0.6)
    radial = lambda p: np.linalg.norm(np.cross(p - f.centre, f.axis), axis=1)  # noqa: E731
    assert (radial(o.point(t, theta)) > radial(e.point(t, theta))).all()


# --- clipped BiV ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def biv_plane(plane):
    origin, normal = plane
    return origin - 10 * normal, normal


@pytest.fixture(scope="module")
def clipped_biv(atlas_path, biv_plane):
    pts = atlas.generate_points(atlas_path).ED
    return meridian.clipped_biv(pts, 2, *biv_plane, "mean ED")


def test_clipped_biv_surfaces(clipped_biv, biv_plane):
    origin, normal = biv_plane
    for name in ("endo", "outer", "rv_endo_rays", "rv_epi_rays", "rv_epi"):
        s = getattr(clipped_biv, name)
        assert len(np.unique(s.connectivity()["RegionId"])) == 1, name
    for name in ("rv_endo_rays", "rv_epi_rays"):
        top = ((np.asarray(getattr(clipped_biv, name).points) - origin) @ normal).max()
        assert top == pytest.approx(meridian.RAY_MARGIN, abs=1e-6), name
    top = ((np.asarray(clipped_biv.rv_epi.points) - origin) @ normal).max()
    assert top == pytest.approx(0.0, abs=1e-6)


def _boundary_between(outer, a, b):
    """The segments (start, end) shared by a triangle of region a and one of region b."""
    tri, reg = outer.regular_faces, np.asarray(outer.cell_data["region"])
    ia, ib = meridian.REGIONS_OUTER.index(a), meridian.REGIONS_OUTER.index(b)
    owners = {}
    for c, (i, j, k) in enumerate(tri):
        for e in ((i, j), (j, k), (k, i)):
            owners.setdefault(tuple(sorted(e)), set()).add(int(reg[c]))
    segments = np.array([e for e, rs in owners.items() if rs == {ia, ib}])
    p = np.asarray(outer.points)
    return p[segments[:, 0]], p[segments[:, 1]]


def _distance_to_segments(x, starts, ends):
    d = ends - starts
    s = np.clip(((x[:, None] - starts[None]) * d[None]).sum(-1) / (d * d).sum(-1)[None], 0, 1)
    return np.linalg.norm(x[:, None] - (starts[None] + s[..., None] * d[None]), axis=-1).min(1)


@pytest.fixture(scope="module")
def biv_edges(clipped_biv, biv_plane):
    f = meridian.frame(clipped_biv.endo, *biv_plane)
    m = meridian.MeridianSurface(clipped_biv.outer, f)
    cav = meridian.region_edge(clipped_biv.outer, "RV_SEPTUM", "SEPTAL_BRIDGE", m, f, "mean ED")
    wall = meridian.region_edge(clipped_biv.outer, "SEPTAL_BRIDGE", "LV_EPI", m, f, "mean ED")
    return m, cav, wall


def test_region_edges(clipped_biv, biv_edges):
    m, cav, wall = biv_edges
    s = np.linspace(0, 1, 101)
    for edge, regions in (
        (cav, ("RV_SEPTUM", "SEPTAL_BRIDGE")),
        (wall, ("SEPTAL_BRIDGE", "LV_EPI")),
    ):
        assert np.array_equal(edge(np.array([0.0, 1.0]))[:, 0], [1.0, 1.0])
        assert 150 < edge.length < 250
        assert edge.ends[0] > edge.ends[1]
        on = m.point(*edge(s).T)
        starts, ends = _boundary_between(clipped_biv.outer, *regions)
        assert _distance_to_segments(on, starts, ends).max() < 0.5
    # the cavity edge lies inside the wall edge
    assert wall.ends[0] > cav.ends[0] > cav.ends[1] > wall.ends[1]


def test_region_edge_not_one_curve_raises():
    s = pv.Plane(i_resolution=20, j_resolution=20).triangulate()
    c = np.asarray(s.cell_centers().points)
    region = np.zeros(s.n_cells, dtype=int)  # LV_EPI
    region[c[:, 1] > -0.3] = 2  # SEPTAL_BRIDGE
    two_patches = (c[:, 1] > 0) & ((np.abs(c[:, 0] + 0.25) < 0.1) | (np.abs(c[:, 0] - 0.25) < 0.1))
    region[two_patches] = 1  # RV_SEPTUM
    s.cell_data["region"] = region
    with pytest.raises(ValueError, match="test shape.*one open curve"):
        meridian.region_edge(s, "RV_SEPTUM", "SEPTAL_BRIDGE", None, None, "test shape")
