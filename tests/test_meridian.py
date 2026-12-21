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
