import collections

import numpy as np
import pytest

from ukb import atlas, hextopology, template

OPPOSITE = {"i0": "i4", "i4": "i0", "j0": "j4", "j4": "j0"}


@pytest.fixture(scope="module")
def tpl():
    return template.load_template()


@pytest.fixture(scope="module")
def topo(atlas_path):
    return hextopology.topology(atlas.generate_points(atlas_path, mode=-1).ED)


def test_kind_counts(topo):
    assert collections.Counter(w.kind for w in topo.walls) == {"septum": 44, "lv": 52, "rv": 71}
    assert len(topo.stations) == 20
    elements = [w.element for w in topo.walls]
    assert elements == sorted(elements)


def test_side_census(topo):
    census = {
        kind: collections.Counter(v for w in topo.walls if w.kind == kind for v in w.sides.values())
        for kind in ("lv", "rv", "septum")
    }
    assert census["lv"] == {"junction": 20, "MV": 12, "AV": 6}
    assert census["rv"] == {"junction": 20, "TV": 10, "PV": 8}
    assert census["septum"] == {"junction": 20}


def _line(topo, ss, face):
    """Nodes of a station side in the ring direction."""
    wall = topo.walls[ss.wall]
    nodes = hextopology.side_nodes(topo.grids[getattr(wall, face)], ss.side)
    return nodes[::-1] if ss.reverse else nodes


def _strip_line(topo, st, side):
    """Nodes of a side of the strip face in the ring direction."""
    nodes = hextopology.side_nodes(topo.grids[st.strip], side)
    return nodes[::-1] if st.a_reverse else nodes


def test_stations_lines(topo):
    for st in topo.stations:
        a = _strip_line(topo, st, st.a_side)
        d = _strip_line(topo, st, OPPOSITE[st.a_side])
        assert topo.walls[st.lv.wall].kind == "lv"
        assert topo.walls[st.septum.wall].kind == "septum"
        assert topo.walls[st.rv.wall].kind == "rv"
        np.testing.assert_array_equal(_line(topo, st.lv, "outer"), a)
        np.testing.assert_array_equal(_line(topo, st.lv, "inner"), _line(topo, st.septum, "inner"))
        np.testing.assert_array_equal(_line(topo, st.septum, "outer"), _line(topo, st.rv, "inner"))
        np.testing.assert_array_equal(_line(topo, st.rv, "outer"), d)


def test_ring_closes(topo):
    n = len(topo.stations)
    a = [_strip_line(topo, s, s.a_side) for s in topo.stations]
    for k in range(n):
        assert a[k][-1] == a[(k + 1) % n][0]


def test_seam_and_insertion(topo, tpl):
    seam: set[int] = set()
    insertion: set[int] = set()
    for st in topo.stations:
        seam |= set(map(int, _strip_line(topo, st, st.a_side)))
        insertion |= set(map(int, _line(topo, st.septum, "outer")))
    assert len(seam) == 80
    assert seam == set(map(int, tpl.epi_seam))
    assert any(s.a_reverse for s in topo.stations)
    assert len(insertion) == 80
    assert insertion == set(map(int, tpl.insertion))


def test_side_nodes():
    g = np.arange(25).reshape(5, 5)
    np.testing.assert_array_equal(hextopology.side_nodes(g, "i0"), g[0, :])
    np.testing.assert_array_equal(hextopology.side_nodes(g, "i4"), g[4, :])
    np.testing.assert_array_equal(hextopology.side_nodes(g, "j0"), g[:, 0])
    np.testing.assert_array_equal(hextopology.side_nodes(g, "j4"), g[:, 4])
    with pytest.raises(ValueError):
        hextopology.side_nodes(g, "k0")


def test_shape_independent(topo, atlas_path):
    other = hextopology.topology(atlas.generate_points(atlas_path, mode=3, std=3.0).ED)
    assert other.walls == topo.walls
    assert other.stations == topo.stations
