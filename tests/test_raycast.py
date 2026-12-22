import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from ukb import raycast  # noqa: E402


@pytest.fixture(scope="module")
def sphere():
    return pv.Sphere(radius=10, theta_resolution=200, phi_resolution=200)


# off the axes, so that the rays do not run exactly through the sphere's vertices
OFF = np.array([0.0, 0.0137, 0.0071])


def cast(sphere, origin, direction):
    ray = raycast.ray_surface(sphere)
    return float(ray(np.array([origin], float) + OFF, np.array([direction], float))[0])


def test_ray_from_the_centre(sphere):
    assert cast(sphere, (0, 0, 0), (1, 0, 0)) == pytest.approx(10, abs=0.05)


def test_ray_in_units_of_the_direction(sphere):
    assert cast(sphere, (0, 0, 0), (2, 0, 0)) == pytest.approx(5, abs=0.025)


def test_ray_from_the_surface(sphere):
    assert cast(sphere, (10, 0, 0), (1, 0, 0)) == pytest.approx(0, abs=0.05)


def test_ray_outside_misses(sphere):
    # 1.5 mm off the surface: beyond GRAZE
    assert np.isnan(cast(sphere, (11.5, 0, 0), (0, 1, 0)))


def test_ray_grazing_projects_the_nearest_point(sphere):
    # 0.5 mm off the surface, along it: the nearest point (10, 0, 0) projected onto the ray
    assert cast(sphere, (10.5, 0, 0), (0, 1, 0)) == pytest.approx(0, abs=0.05)


def test_ray_graze_is_a_parameter(sphere):
    # 1.5 mm off the surface: a miss by default, a graze within 2 mm
    ray = raycast.ray_surface(sphere, graze=2.0)
    lam = ray(np.array([[11.5, 0, 0]]) + OFF, np.array([[0.0, 1.0, 0.0]]))[0]
    assert lam == pytest.approx(0, abs=0.05)


def test_ray_inside_near_the_surface(sphere):
    expected = np.sqrt(100 - 9.9**2)
    assert cast(sphere, (9.9, 0, 0), (0, 0, 1)) == pytest.approx(expected, abs=0.1)


def test_ray_takes_the_near_crossing(sphere):
    assert cast(sphere, (5, 0, 0), (1, 0, 0)) == pytest.approx(5, abs=0.05)


def test_ray_keeps_the_shape(sphere):
    ray = raycast.ray_surface(sphere)
    origins = np.zeros((2, 3, 3)) + OFF
    directions = np.broadcast_to([1.0, 0, 0], (2, 3, 3))
    assert ray(origins, directions).shape == (2, 3)


def test_nearest_point(sphere):
    nearest = raycast.nearest_point(sphere)
    p = nearest(np.array([[20.0, 0, 0]]))
    assert np.allclose(p, [[10, 0, 0]], atol=0.05)
    assert nearest(np.zeros((2, 3, 3)) + [20.0, 0, 0]).shape == (2, 3, 3)


def test_ray_in_double_precision():
    """Two blocks cast the same rays: their hits must agree to double precision, or the
    blocks' shared nodes do not merge (vtk's hit points are single precision)."""
    x = 60.123456789012
    points = np.array([[x, -5, -5], [x, 5, -5], [x, 0, 5]], dtype=float)
    tri = pv.PolyData(points, np.array([3, 0, 1, 2]))
    ray = raycast.ray_surface(tri)
    lam = ray(np.array([[0.0, 0.0137, 0.0071]]), np.array([[1.0, 0.0, 0.0]]))
    assert lam[0] == pytest.approx(x, abs=1e-9)
