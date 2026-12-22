"""Clipped LV surfaces in shared coordinates around a long axis.

For the clipped LV-only hexahedral mesh (:func:`ukb.hexmesh.build_clipped_lv`): the LV
endocardium and the outer wall of the refined atlas are clipped with the plane of
``ukb-atlas clip`` (:func:`clipped_lv`), each a cup whose rim lies on the plane. Both cups get
the coordinates ``(t, theta)`` of :class:`MeridianSurface`: ``theta`` picks a half-plane through
a long axis shared by both (:func:`frame`), and ``t`` runs along the cut of the cup with that
half-plane, from the axis (``t = 0``, the apex) to the rim (``t = 1``), by arc length. Sharing the
axis keeps the two surfaces aligned, so blending them at equal ``(t, theta)`` gives straight
lines through the wall.

pyvista is imported inside the functions (an optional dependency).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from . import smooth, template

if TYPE_CHECKING:
    import pyvista as pv
    from cardiac_geometries_core.structured.biv import EdgeCurve

logger = logging.getLogger(__name__)

#: Template regions of the outer wall of the clipped LV, in the order of the ``region`` cell data
REGIONS_OUTER = ("LV_EPI", "RV_SEPTUM", "SEPTAL_BRIDGE")
#: Physical group of each outer region
OUTER_GROUPS = {"LV_EPI": "EPI", "RV_SEPTUM": "RV_SEPTUM", "SEPTAL_BRIDGE": "SEPTAL_BRIDGE"}
#: Distance (mm) within which a node counts as on the clip plane
ON_PLANE = 1e-6


def _polydata(points: np.ndarray, triangles: np.ndarray) -> pv.PolyData:
    import pyvista as pv

    cells = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    return pv.PolyData(np.asarray(points, dtype=float), cells)


def _boundary_loops(surf: pv.PolyData) -> list[np.ndarray]:
    """The nodes of each boundary loop of a triangle surface."""
    import scipy.sparse as sp

    tri = surf.regular_faces
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary) == 0:
        return []
    nodes, local = np.unique(boundary, return_inverse=True)
    local = local.reshape(-1, 2)
    graph = sp.coo_matrix((np.ones(len(local)), (local[:, 0], local[:, 1])), (len(nodes),) * 2)
    _, labels = sp.csgraph.connected_components(graph, directed=False)
    return [nodes[labels == k] for k in np.unique(labels)]


def _clip_cup(
    surf: pv.PolyData, origin: np.ndarray, normal: np.ndarray, name: str, where: str
) -> pv.PolyData:
    import pyvista as pv

    clipped = surf.clip(normal=normal, origin=origin, invert=True).triangulate().clean()
    if not isinstance(clipped, pv.PolyData):
        clipped = clipped.extract_surface()
    if clipped.n_cells == 0:
        raise ValueError(f"{where}: the clip plane leaves nothing of the {name}")
    clipped = clipped.compute_normals(
        consistent_normals=True, split_vertices=False, cell_normals=True, point_normals=False
    )
    components = np.unique(clipped.connectivity()["RegionId"])
    loops = _boundary_loops(clipped)
    if len(components) != 1 or len(loops) != 1:
        raise ValueError(
            f"{where}: the clipped {name} is not one cup with one rim ({len(components)} "
            f"parts, {len(loops)} rims); check the clip plane (its normal points from the apex "
            "to the base) or move it toward the apex"
        )
    depth = (np.asarray(clipped.points)[loops[0]] - origin) @ normal
    if np.abs(depth).max() > ON_PLANE:
        raise ValueError(
            f"{where}: the clip plane passes through the valves (the rim of the clipped {name} "
            f"reaches {-depth.min():.1f} mm below the plane); move the plane toward the apex"
        )
    return clipped


def clipped_lv(
    points: np.ndarray, level: int, origin: np.ndarray, normal: np.ndarray, where: str
) -> tuple[pv.PolyData, pv.PolyData]:
    """Clip the LV endocardium and outer wall of an atlas shape with a plane.

    Parameters
    ----------
    points : np.ndarray
        Atlas node coordinates, shape ``(5810, 3)``
    level : int
        Refinement level of the surfaces (:func:`ukb.smooth.refine`)
    origin, normal : np.ndarray
        The clip plane; the part on the side the normal points to (the base) is removed
    where : str
        Description of the shape and case, used in error messages

    Returns
    -------
    tuple[pyvista.PolyData, pyvista.PolyData]
        The clipped endocardium and outer wall; the outer wall has the cell data ``region``,
        the index of the triangle's region in :data:`REGIONS_OUTER`

    Raises
    ------
    ValueError
        If a clipped surface is not one cup with its rim on the plane (the plane passes
        through the valves, misses the LV or has its normal flipped)
    """
    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    refined, tpl = smooth.refine(points, level)
    return _clipped_lv(refined, tpl, origin, normal, where)


def _region_surface(refined: np.ndarray, tpl, regions: tuple[str, ...]) -> pv.PolyData:
    """The template regions as one surface, with the cell data ``region`` (index in
    ``regions``)."""
    import pyvista as pv

    parts = []
    for index, region in enumerate(regions):
        m = template.extract(refined, [region], tpl)
        part = _polydata(m.points, m.cells_dict["triangle"])
        part.cell_data["region"] = np.full(part.n_cells, index)
        parts.append(part)
    surf = pv.merge(parts, merge_points=True).clean() if len(parts) > 1 else parts[0]
    if not isinstance(surf, pv.PolyData):
        surf = surf.extract_surface()
    return surf


def _clipped_lv(
    refined: np.ndarray, tpl, origin: np.ndarray, normal: np.ndarray, where: str
) -> tuple[pv.PolyData, pv.PolyData]:
    endo = _region_surface(refined, tpl, ("LV_ENDO",))
    outer = _region_surface(refined, tpl, REGIONS_OUTER)
    return (
        _clip_cup(endo, origin, normal, "endocardium", where),
        _clip_cup(outer, origin, normal, "outer wall", where),
    )


#: Distance (mm) above the base plane to which the RV ray targets reach, so that the free-wall
#: rays in the base plane still hit them
RAY_MARGIN = 5.0


class ClippedBiV(NamedTuple):
    """The clipped surfaces of the BiV hexahedral mesh (:func:`clipped_biv`)."""

    #: The LV endocardium, a cup on the plane
    endo: pv.PolyData
    #: The LV outer wall (``LV_EPI``, ``RV_SEPTUM``, ``SEPTAL_BRIDGE``; cell data ``region``)
    outer: pv.PolyData
    #: ``RV_FREEWALL`` reaching :data:`RAY_MARGIN` above the plane
    rv_endo_rays: pv.PolyData
    #: ``RV_EPI`` reaching :data:`RAY_MARGIN` above the plane
    rv_epi_rays: pv.PolyData
    #: ``RV_EPI`` clipped at the plane
    rv_epi: pv.PolyData


def _clip_sheet(
    surf: pv.PolyData, origin: np.ndarray, normal: np.ndarray, name: str, where: str
) -> pv.PolyData:
    import pyvista as pv

    clipped = surf.clip(normal=normal, origin=origin, invert=True).triangulate().clean()
    if not isinstance(clipped, pv.PolyData):
        clipped = clipped.extract_surface()
    parts = len(np.unique(clipped.connectivity()["RegionId"])) if clipped.n_cells else 0
    if parts != 1:
        raise ValueError(
            f"{where}: the clipped {name} is not one piece ({parts} parts); check the clip "
            "plane or move it toward the apex"
        )
    return clipped


def clipped_biv(
    points: np.ndarray, level: int, origin: np.ndarray, normal: np.ndarray, where: str
) -> ClippedBiV:
    """Clip the surfaces of the BiV hexahedral mesh of an atlas shape with a plane.

    Parameters
    ----------
    points : np.ndarray
        Atlas node coordinates, shape ``(5810, 3)``
    level : int
        Refinement level of the surfaces (:func:`ukb.smooth.refine`)
    origin, normal : np.ndarray
        The base plane; the part on the side the normal points to is removed
    where : str
        Description of the shape and case, used in error messages

    Returns
    -------
    ClippedBiV
        The LV endocardium and outer wall as :func:`clipped_lv`, and the RV surfaces

    Raises
    ------
    ValueError
        As :func:`clipped_lv`, or if a clipped RV surface is not one piece
    """
    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    refined, tpl = smooth.refine(points, level)
    endo, outer = _clipped_lv(refined, tpl, origin, normal, where)
    free_wall = _region_surface(refined, tpl, ("RV_FREEWALL",))
    rv_epi = _region_surface(refined, tpl, ("RV_EPI",))
    above = origin + RAY_MARGIN * normal
    return ClippedBiV(
        endo,
        outer,
        _clip_sheet(free_wall, above, normal, "RV endocardium", where),
        _clip_sheet(rv_epi, above, normal, "RV epicardium", where),
        _clip_sheet(rv_epi, origin, normal, "RV epicardium", where),
    )


def region_edge(
    outer: pv.PolyData,
    region_a: str,
    region_b: str,
    surface: MeridianSurface,
    f: Frame,
    where: str,
) -> EdgeCurve:
    """The boundary between two regions of the outer wall, as an edge curve of core's BiV
    layout in the ``(t, theta)`` of ``surface``.

    The boundary is the edges shared by a triangle of each region; it must be one open curve
    with both ends on the surface's rim (the base). ``t`` of each point is that of the nearest
    point on its meridian; the ends are set to ``t = 1``. The curve runs from the end with the
    larger theta, ``sigma`` by 3D arc length.

    Raises
    ------
    ValueError
        If the boundary is not one open curve ending on the rim (the message contains ``where``)
    """
    from cardiac_geometries_core.structured.biv import EdgeCurve

    tri = outer.regular_faces
    region = np.asarray(outer.cell_data["region"])
    ia, ib = REGIONS_OUTER.index(region_a), REGIONS_OUTER.index(region_b)
    owners: dict[tuple[int, int], set[int]] = {}
    for c, (i, j, k) in enumerate(tri):
        for a, b in ((i, j), (j, k), (k, i)):
            owners.setdefault((min(a, b), max(a, b)), set()).add(int(region[c]))
    neighbours: dict[int, list[int]] = {}
    for (a, b), regions in owners.items():
        if regions == {ia, ib}:
            neighbours.setdefault(int(a), []).append(int(b))
            neighbours.setdefault(int(b), []).append(int(a))

    def fail(reason: str) -> ValueError:
        return ValueError(
            f"{where}: the boundary between {region_a} and {region_b} is not one open curve "
            f"ending on the base ({reason}); check the clip plane or move it toward the apex"
        )

    ends = [v for v, nb in neighbours.items() if len(nb) == 1]
    if len(ends) != 2 or any(len(nb) > 2 for nb in neighbours.values()):
        raise fail(f"{len(ends)} ends")
    chain, prev = [ends[0]], -1
    while True:
        nxt = [x for x in neighbours[chain[-1]] if x != prev]
        if not nxt:
            break
        prev = chain[-1]
        chain.append(nxt[0])
    if len(chain) != len(neighbours):
        raise fail("more than one piece")
    rim = set(int(x) for loop in _boundary_loops(outer) for x in loop)
    if chain[0] not in rim or chain[-1] not in rim:
        raise fail("an end is off the base")

    poly = np.asarray(outer.points)[chain]
    v = poly - f.centre
    theta = np.unwrap(np.arctan2(v @ f.e2, v @ f.e1))
    ts = np.linspace(0.0, 1.0, 4001)
    t = np.array(
        [
            ts[np.argmin(np.linalg.norm(surface.point(ts, np.full_like(ts, th)) - p, axis=1))]
            for p, th in zip(poly, theta)
        ]
    )
    t[0] = t[-1] = 1.0
    if theta[0] < theta[-1]:
        poly, t, theta = poly[::-1], t[::-1], theta[::-1]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    sig = arc / arc[-1]

    def evaluate(sigma: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(sigma, sig, t), np.interp(sigma, sig, theta)], axis=-1)

    return EdgeCurve(evaluate, float(arc[-1]), (float(theta[0]), float(theta[-1])))


class Frame(NamedTuple):
    """The long axis and an in-plane frame: ``centre`` on the base, ``axis`` toward the apex,
    and ``e1``, ``e2`` perpendicular to it (theta = 0 along ``e1``)."""

    centre: np.ndarray
    axis: np.ndarray
    e1: np.ndarray
    e2: np.ndarray


def frame(endo: pv.PolyData, origin: np.ndarray, normal: np.ndarray) -> Frame:
    """The long axis of a clipped endocardium: from the centroid of its rim to the point
    farthest from the plane. ``theta`` runs counter-clockwise seen from the base."""
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    p = np.asarray(endo.points)
    (rim,) = _boundary_loops(endo)
    centre = p[rim].mean(axis=0)
    apex = p[np.argmin((p - np.asarray(origin, dtype=float)) @ normal)]
    axis = (apex - centre) / np.linalg.norm(apex - centre)
    seed = np.eye(3)[np.argmin(np.abs(axis))]
    e1 = np.cross(axis, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    if np.dot(np.cross(e1, e2), normal) < 0:
        e2 = -e2
    return Frame(centre, axis, e1, e2)


def _walk_from_axis(
    p: np.ndarray,
    lines: np.ndarray,
    side: np.ndarray,
    height: np.ndarray,
    tol: float,
    fail: Callable[[str], ValueError],
) -> np.ndarray:
    """Walk a cut (points ``p``, segments ``lines``) from where it meets the axis, along the half
    with ``side > 0``, to its end. ``height`` is along the axis toward the apex."""
    neighbours: dict[int, list[int]] = {}
    for a, b in lines:
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    if sum(len(v) == 1 for v in neighbours.values()) != 2:
        raise fail("the cut is not one curve")
    crossing = [(a, b) for a, b in lines if side[a] * side[b] <= 0]
    if not crossing:
        raise fail("the cut does not reach the axis")
    a, b = max(crossing, key=lambda e: height[e[0]] + height[e[1]])

    def decisive(cur: int, prev: int) -> float:
        # the side of the first point past ``cur`` (away from ``prev``) that is off the axis:
        # points on the axis (e.g. duplicate apex points) have a side that is rounding noise
        seen = {prev}
        while abs(side[cur]) <= tol:
            seen.add(cur)
            rest = [x for x in neighbours[int(cur)] if x not in seen]
            if not rest:
                break
            prev, cur = cur, rest[0]
        return float(side[cur])

    start, nxt = (a, b) if decisive(b, a) > decisive(a, b) else (b, a)
    s = side[start] / (side[start] - side[nxt]) if side[start] != side[nxt] else 0.0
    out = [p[start] + s * (p[nxt] - p[start])]
    prev, cur = start, nxt
    seen = {int(start)}
    while True:
        if side[cur] < -tol:
            raise fail("the cut crosses the axis again")
        out.append(p[cur])
        seen.add(int(cur))
        rest = [x for x in neighbours[int(cur)] if x != prev]
        if not rest:
            break
        prev, cur = cur, rest[0]
        if int(cur) in seen:
            raise fail("the cut is a loop")
    return np.array(out)


def _half_meridian(
    surf: pv.PolyData, f: Frame, r: np.ndarray, where: str, theta: float
) -> np.ndarray:
    """The cut of ``surf`` with the half-plane of direction ``r``, from the axis to the rim."""

    def fail(reason: str) -> ValueError:
        return ValueError(
            f"{where}: the surface is not star-shaped around its long axis ({reason} at "
            f"theta = {theta:.3f}); a different clip plane may help"
        )

    cut = surf.slice(normal=np.cross(f.axis, r), origin=f.centre)
    p = np.asarray(cut.points)
    lines = cut.lines.reshape(-1, 3)[:, 1:] if cut.n_lines else np.empty((0, 2), dtype=int)
    lines = lines[lines[:, 0] != lines[:, 1]]
    side = (p - f.centre) @ r
    tol = 1e-9 * max(1.0, float(np.abs(side).max()))
    height = (p - f.centre) @ f.axis
    return _walk_from_axis(p, lines, side, height, tol, fail)


class MeridianSurface:
    """A clipped cup evaluated at ``(t, theta)``: the point a fraction ``t`` (by arc length)
    along its cut with the half-plane at angle ``theta``, from the axis to the rim.

    Raises ``ValueError`` (containing ``where``) if a half-plane does not cut the cup in one
    curve from the axis to the rim.
    """

    def __init__(
        self, surf: pv.PolyData, f: Frame, n_theta: int = 360, n_t: int = 201, where: str = ""
    ) -> None:
        self.n_theta, self.n_t = n_theta, n_t
        self.grid = np.zeros((n_theta, n_t, 3))
        for k, theta in enumerate(np.linspace(0, 2 * math.pi, n_theta, endpoint=False)):
            r = math.cos(theta) * f.e1 + math.sin(theta) * f.e2
            line = _half_meridian(surf, f, r, where, theta)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            s = np.linspace(0.0, arc[-1], n_t)
            self.grid[k] = np.stack([np.interp(s, arc, line[:, j]) for j in range(3)], axis=-1)
        self.apex = self.grid[:, 0].mean(axis=0)
        self.grid[:, 0] = self.apex

    def point(self, t: np.ndarray | float, theta: np.ndarray | float) -> np.ndarray:
        """Points at ``(t, theta)``, shape ``(..., 3)``; ``t`` is clipped to [0, 1]."""
        t, theta = np.broadcast_arrays(np.asarray(t, float), np.asarray(theta, float))
        x = np.mod(theta, 2 * math.pi) / (2 * math.pi) * self.n_theta
        i0 = np.floor(x).astype(int) % self.n_theta
        i1 = (i0 + 1) % self.n_theta
        a = (x - np.floor(x))[..., None]
        y = np.clip(t, 0.0, 1.0) * (self.n_t - 1)
        j0 = np.minimum(np.floor(y).astype(int), self.n_t - 2)
        b = (y - j0)[..., None]
        g = self.grid
        return (1 - a) * ((1 - b) * g[i0, j0] + b * g[i0, j0 + 1]) + a * (
            (1 - b) * g[i1, j0] + b * g[i1, j0 + 1]
        )
