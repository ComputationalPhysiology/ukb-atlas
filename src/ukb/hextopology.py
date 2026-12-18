"""Topology of the biv-me control mesh, for structured hexahedral meshes.

The control mesh has 187 elements. 167 of them span the wall (an inner and an
outer face, with the nodes of the two faces paired one to one) and 20 are one
sided strips on the RV epicardium, which close into a ring. Under the ring the
septum, the LV wall and the RV wall meet; at each of its 20 *stations* the cross
section is a quadrilateral ABCD with the A line on the LV epicardium seam, the
B line on the LV endocardium (shared with the septum), the C line on the RV
insertion and the D line on the RV epicardium.

Everything here is derived from the node indices of the faces of the control
mesh (the boundary nodes of the faces are matched by position, see
:func:`ukb.smooth.face_grids`), and the result is the same for every atlas shape
(checked by ``test_shape_independent``).
"""

from __future__ import annotations

import collections
import logging
from typing import Literal, NamedTuple

import numpy as np

from . import smooth, template

logger = logging.getLogger(__name__)

WallKind = Literal["septum", "lv", "rv"]
#: Sides of a face grid: ``i0`` is ``grid[0, :]``, ``i4`` is ``grid[4, :]``,
#: ``j0`` is ``grid[:, 0]`` and ``j4`` is ``grid[:, 4]``
SIDES = ("i0", "i4", "j0", "j4")
_KINDS: dict[tuple[str, str], WallKind] = {
    ("LV_ENDO", "RV_SEPTUM"): "septum",
    ("LV_ENDO", "LV_EPI"): "lv",
    ("RV_FREEWALL", "RV_EPI"): "rv",
}
_VALVES = ("MV", "AV", "TV", "PV")
_OPPOSITE = {"i0": "i4", "i4": "i0", "j0": "j4", "j4": "j0"}


class WallElement(NamedTuple):
    """A control element spanning the wall.

    Parameters
    ----------
    element : int
        Control element number
    kind : WallKind
        ``"septum"``, ``"lv"`` or ``"rv"``
    inner, outer : int
        Face rows in the grids (``xi3 = 0`` and ``xi3 = 1``)
    sides : dict[str, str]
        Side -> ``"MV"``, ``"AV"``, ``"TV"``, ``"PV"`` or ``"junction"``;
        sides shared with another wall element are absent
    """

    element: int
    kind: WallKind
    inner: int
    outer: int
    sides: dict[str, str]


class StationSide(NamedTuple):
    """A side of a wall element at a station.

    Parameters
    ----------
    wall : int
        Index into ``Topology.walls``
    side : str
        One of ``SIDES``
    reverse : bool
        True if the grid index along the side runs against the ring direction
    """

    wall: int
    side: str
    reverse: bool


class Station(NamedTuple):
    """Junction of the septum, LV and RV walls under one strip face.

    Parameters
    ----------
    strip : int
        Face row of the strip face
    a_side : str
        The strip face's side on the A line (shared with the lv element)
    lv : StationSide
        Its outer side is the A line, its inner side the B line
    septum : StationSide
        Its inner side is the B line, its outer side the C line
    rv : StationSide
        Its inner side is the C line, its outer side the D line
    a_reverse : bool
        True if the grid index along the strip's ``a_side`` runs against the ring
        direction (the grids of the strip faces do not all run the same way)
    """

    strip: int
    a_side: str
    lv: StationSide
    septum: StationSide
    rv: StationSide
    a_reverse: bool = False


class Topology(NamedTuple):
    """Topology of the control mesh.

    Parameters
    ----------
    grids : np.ndarray
        ``(354, 5, 5)`` node indices, from ``smooth.face_grids``
    walls : list[WallElement]
        In ascending order of the control element
    stations : list[Station]
        In ring order: station k ends where station k + 1 starts (cyclic). The
        ring direction is that of increasing grid index along the
        ``a_side`` of the first station; the others follow by continuity
        (see ``Station.a_reverse``).
    """

    grids: np.ndarray
    walls: list[WallElement]
    stations: list[Station]


def side_nodes(grid: np.ndarray, side: str) -> np.ndarray:
    """Return the 5 node indices along a side of a face grid, in increasing grid index."""
    if side == "i0":
        return grid[0, :]
    if side == "i4":
        return grid[smooth.GRID, :]
    if side == "j0":
        return grid[:, 0]
    if side == "j4":
        return grid[:, smooth.GRID]
    raise ValueError(f"Unknown side {side!r}, expected one of {SIDES}")


def _key(nodes: np.ndarray) -> frozenset[int]:
    return frozenset(int(n) for n in nodes)


def _face_region(grid: np.ndarray, node_regions: dict[int, set[str]]) -> str:
    counts = collections.Counter(
        r for n in grid[1:-1, 1:-1].ravel() for r in node_regions.get(int(n), ())
    )
    return counts.most_common(1)[0][0]


def _orientation(nodes: np.ndarray, line: np.ndarray) -> bool:
    """Return True if ``nodes`` run against ``line`` (and raise if they are not the same line)."""
    if np.array_equal(nodes, line):
        return False
    if np.array_equal(nodes[::-1], line):
        return True
    raise ValueError("Expected the nodes of a side to be those of the line")


def topology(points: np.ndarray, tpl: template.Template | None = None) -> Topology:
    """Classify the elements of the control mesh and find the stations of the ring.

    Parameters
    ----------
    points : np.ndarray
        Node coordinates, shape ``(5810, 3)``
    tpl : template.Template | None
        Template to use, by default the vendored biv-me template

    Returns
    -------
    Topology
        Grids, wall elements and stations

    Raises
    ------
    ValueError
        If an element matches none of the expected patterns
    """
    if tpl is None:
        tpl = template.load_template()
    grids = smooth.face_grids(points, tpl)
    element = np.loadtxt(template.data_dir / "etVertexElementNum.txt", dtype=int)
    xi = np.loadtxt(template.data_dir / "etVertexXi.txt")

    node_regions: dict[int, set[str]] = {}
    for name, tris in tpl.regions.items():
        for n in np.unique(tpl.faces[tris]):
            node_regions.setdefault(int(n), set()).add(name)
    valve_nodes = {v: {int(n) for n in np.unique(tpl.faces[tpl.regions[v]])} for v in _VALVES}

    faces_of: dict[int, dict[int, int]] = collections.defaultdict(dict)
    for f, g in enumerate(grids):
        faces_of[int(element[g[2, 2]])][int(round(xi[g[2, 2], 2]))] = f

    # Wall elements
    walls: list[WallElement] = []
    strips: list[int] = []
    pending: list[tuple[int, int, int, WallKind]] = []
    for el in sorted(faces_of):
        faces = faces_of[el]
        if set(faces) == {0, 1}:
            pair = (
                _face_region(grids[faces[0]], node_regions),
                _face_region(grids[faces[1]], node_regions),
            )
            if pair not in _KINDS:
                raise ValueError(f"Element {el} has regions {pair}, which is not a wall element")
            pending.append((el, faces[0], faces[1], _KINDS[pair]))
        elif len(faces) == 1 and next(iter(faces)) == 1:
            f = next(iter(faces.values()))
            if _face_region(grids[f], node_regions) != "RV_EPI":
                raise ValueError(f"Element {el} has one face, which is not on RV_EPI")
            strips.append(f)
        else:
            raise ValueError(f"Element {el} has faces with xi3 = {sorted(faces)}")

    # (inner edge, outer edge) of every side -> the walls with that side
    by_side: dict[tuple[frozenset[int], frozenset[int]], list[int]] = collections.defaultdict(list)
    for wi, (_, fi, fo, _) in enumerate(pending):
        for side in SIDES:
            inner_key = _key(side_nodes(grids[fi], side))
            by_side[(inner_key, _key(side_nodes(grids[fo], side)))].append(wi)
    for el, fi, fo, kind in pending:
        sides = {}
        for side in SIDES:
            inner, outer = side_nodes(grids[fi], side), side_nodes(grids[fo], side)
            if len(by_side[(_key(inner), _key(outer))]) > 1:
                continue
            nodes = _key(inner) | _key(outer)
            valves = [v for v in _VALVES if nodes <= valve_nodes[v]]
            if len(valves) > 1:
                raise ValueError(f"Side {side} of element {el} is on valves {valves}")
            sides[side] = valves[0] if valves else "junction"
        walls.append(WallElement(el, kind, fi, fo, sides))

    # Outer sides of the lv and rv walls, and inner sides of the lv and septum walls
    outer_side = {
        (w.kind, _key(side_nodes(grids[w.outer], s))): (i, s)
        for i, w in enumerate(walls)
        for s in SIDES
        if w.kind != "septum"
    }
    inner_side = collections.defaultdict(list)
    for i, w in enumerate(walls):
        for s in SIDES:
            if w.kind == "septum":
                inner_side[_key(side_nodes(grids[w.inner], s))].append((i, s))

    # One station per strip face, each with its A line in the direction of its strip grid
    found = []
    for f in sorted(strips):
        grid = grids[f]
        a = d = None
        for s in SIDES:
            key = _key(side_nodes(grid, s))
            if ("lv", key) in outer_side:
                a = (s, *outer_side[("lv", key)])
            if ("rv", key) in outer_side:
                d = (s, *outer_side[("rv", key)])
        if a is None or d is None or d[0] != _OPPOSITE[a[0]]:
            raise ValueError(f"Strip face {f} does not lie between an lv and an rv element")
        a_side, lv_i, lv_s = a[0], a[1], a[2]
        rv_i, rv_s = d[1], d[2]
        b_key = _key(side_nodes(grids[walls[lv_i].inner], lv_s))
        c_key = _key(side_nodes(grids[walls[rv_i].inner], rv_s))
        septa = [
            (i, s)
            for i, s in inner_side[b_key]
            if _key(side_nodes(grids[walls[i].outer], s)) == c_key
        ]
        if len(septa) != 1:
            raise ValueError(f"Strip face {f} has {len(septa)} septum elements, expected 1")
        found.append((f, a_side, (lv_i, lv_s), septa[0], (rv_i, rv_s)))

    # Order the stations around the ring. The grids of the strip faces do not all run the same way
    # along the ring, so the first station sets the direction and the next ones follow by
    # continuity.
    def ends(st):
        nodes = side_nodes(grids[st[0]], st[1])
        return int(nodes[0]), int(nodes[-1])

    at_node = collections.defaultdict(list)
    for st in found:
        for n in ends(st):
            at_node[n].append(st)
    if any(len(v) != 2 for v in at_node.values()):
        raise ValueError("Expected each end of an A line to be shared by exactly two strip faces")
    ordered = [(found[0], False)]
    while len(ordered) < len(found):
        st, flip = ordered[-1]
        first, last = ends(st)
        tip = first if flip else last
        (nxt,) = [o for o in at_node[tip] if o is not st]
        if any(nxt is o for o, _ in ordered):
            raise ValueError("The strip faces do not form a single ring")
        ordered.append((nxt, ends(nxt)[1] == tip))
    st, flip = ordered[-1]
    close = ends(st)[0] if flip else ends(st)[1]
    first = ends(ordered[0][0])[0]
    if close != first:
        raise ValueError("The strip faces do not close into a ring")

    stations = []
    for (f, a_side, (lv_i, lv_s), (sp_i, sp_s), (rv_i, rv_s)), a_rev in ordered:
        a_line = side_nodes(grids[f], a_side)
        a_line = a_line[::-1] if a_rev else a_line
        lv_rev = _orientation(side_nodes(grids[walls[lv_i].outer], lv_s), a_line)
        b_line = side_nodes(grids[walls[lv_i].inner], lv_s)
        b_line = b_line[::-1] if lv_rev else b_line
        sp_rev = _orientation(side_nodes(grids[walls[sp_i].inner], sp_s), b_line)
        c_line = side_nodes(grids[walls[sp_i].outer], sp_s)
        c_line = c_line[::-1] if sp_rev else c_line
        rv_rev = _orientation(side_nodes(grids[walls[rv_i].inner], rv_s), c_line)
        stations.append(
            Station(
                strip=f,
                a_side=a_side,
                lv=StationSide(lv_i, lv_s, lv_rev),
                septum=StationSide(sp_i, sp_s, sp_rev),
                rv=StationSide(rv_i, rv_s, rv_rev),
                a_reverse=a_rev,
            )
        )
    logger.debug("%d wall elements, %d stations", len(walls), len(stations))
    return Topology(grids=grids, walls=walls, stations=stations)
