"""Node grids of the blocks of a structured hexahedral mesh.

Each wall element of the control mesh (see :mod:`ukb.hextopology`) becomes one block: its
in-plane nodes lie on the splines of its inner and outer faces (see :mod:`ukb.smooth`), and
the nodes are linear through the wall. At each station of the ring under the RV epicardial
strip the cross section ABCD is split along the diagonal AC into the triangles ABC and ACD,
and each triangle into three quad patches around its centroid. Swept along the ring, each
patch is a block.

The blocks are node grids, ready to be merged by cardiac-geometries-core's ``assemble``:
neighbouring blocks have coincident nodes on the faces they share.
"""

from __future__ import annotations

import itertools
import logging
from typing import NamedTuple

import numpy as np
import scipy.optimize
import scipy.sparse

from . import hextopology, smooth

logger = logging.getLogger(__name__)

_SIDE_FACE = {"i0": "u0", "i4": "u1", "j0": "v0", "j4": "v1"}
#: The corners of the triangles (X, Y, Z) and the role of the patch faces on their sides
_TRIANGLES = {"ABC": ("A", "B", "C"), "ACD": ("A", "C", "D")}
_ROLES = {"ABC": {"ZX": "bridge"}, "ACD": {"XY": "bridge", "ZX": "strip"}}
#: The sides of a triangle after and before each corner
_NEXT = {"X": "XY", "Y": "YZ", "Z": "ZX"}
_PREVIOUS = {"X": "ZX", "Y": "XY", "Z": "YZ"}
#: Laplacian iterations smoothing the nodes inside a cross section ABCD
_SMOOTHING_ITERATIONS = 200
#: Regularisation of the corner areas in untangling, relative to their median
_EPSILON = 0.05
#: Iteration budget of the untangling optimiser (L-BFGS) per cross section: at least
#: ``_MIN_ITERATIONS``, else ``_ITERATIONS_PER_FREE_NODE`` per free node; it stops earlier
#: when converged
_MIN_ITERATIONS = 100
_ITERATIONS_PER_FREE_NODE = 5
#: Relative decrease of the untangling objective per iteration below which it has converged
_TOLERANCE = 1e-7


class HexBlock(NamedTuple):
    """The node grid of a block of hexahedra.

    Parameters
    ----------
    label : str
        Description of the block, e.g. ``"lv element 37"``
    grid : np.ndarray
        ``(order * nu + 1, order * nv + 1, order * nw + 1, 3)`` node coordinates
    faces : dict[str, str]
        Face (``"u0"`` .. ``"w1"``) -> role; faces not listed are interior
    """

    label: str
    grid: np.ndarray
    faces: dict[str, str]


def cells_per_side(refine: int) -> int:
    """Return the number of cells along each side of a control face, ``4 * 2**refine``."""
    return smooth.GRID * 2**refine


def diagonal_cells(n: int, layers: int) -> int:
    """Return the number of cells m along the diagonal AC of the junction.

    Parameters
    ----------
    n : int
        Cells per side of a control face
    layers : int
        Layers of cells through the wall

    Returns
    -------
    int
        The even number in ``[max(2, n - L + 2, L - n + 2), min(2L - 2, L + n - 2)]``
        closest to ``L = layers``

    Raises
    ------
    ValueError
        Unless ``layers`` is even with ``3 * layers >= n + 4``
    """
    if layers % 2 != 0 or 3 * layers < n + 4:
        smallest = -(-(n + 4) // 3)
        smallest += smallest % 2
        raise ValueError(
            f"layers must be even with 3 * layers >= {n + 4} "
            f"(the smallest valid value is {smallest}); got {layers}"
        )
    low = max(2, n - layers + 2, layers - n + 2)
    high = min(2 * layers - 2, layers + n - 2)
    return min(max(layers, low), high)


def triangle_split(a: int, b: int, c: int) -> tuple[int, int, int]:
    """Split a triangle with a, b and c cells on its sides XY, YZ and ZX into three patches.

    Returns
    -------
    tuple[int, int, int]
        ``(alpha, beta, gamma)``: XY is split alpha cells from X, YZ beta cells from Y and
        ZX gamma cells from Z. The patches are X: alpha x beta, Y: beta x gamma and
        Z: gamma x alpha.

    Raises
    ------
    ValueError
        If ``a + b + c`` is odd or a patch would have no cells
    """
    if (a + b + c) % 2 != 0:
        raise ValueError(
            f"The cells on the sides of a triangle must add up to an even number, got {(a, b, c)}"
        )
    split = ((a + b - c) // 2, (b + c - a) // 2, (a - b + c) // 2)
    if min(split) < 1:
        raise ValueError(
            f"A triangle with {(a, b, c)} cells on its sides cannot be split into three patches"
        )
    return split


def coons(u0: np.ndarray, u1: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """Transfinite (Coons) interpolation of a patch from its four sides.

    Parameters
    ----------
    u0, u1 : np.ndarray
        ``(Q + 1, 3)`` sides at u = 0 and u = 1, running along v
    v0, v1 : np.ndarray
        ``(P + 1, 3)`` sides at v = 0 and v = 1, running along u

    Returns
    -------
    np.ndarray
        ``(P + 1, Q + 1, 3)`` nodes, with equally spaced parameters along each side. The
        boundary nodes are the sides.

    Raises
    ------
    ValueError
        If the sides do not meet at the corners
    """
    u0, u1, v0, v1 = (np.asarray(x, dtype=float) for x in (u0, u1, v0, v1))
    if u0.shape != u1.shape or v0.shape != v1.shape:
        raise ValueError(
            f"Opposite sides must have the same shape, got u: {u0.shape}, "
            f"{u1.shape} and v: {v0.shape}, {v1.shape}"
        )
    sides = np.concatenate([u0, u1, v0, v1])
    tol = 1e-9 * max(1.0, float(np.linalg.norm(np.ptp(sides, axis=0))))
    corners = [(u0[0], v0[0]), (u1[0], v0[-1]), (u0[-1], v1[0]), (u1[-1], v1[-1])]
    if any(np.linalg.norm(a - b) > tol for a, b in corners):
        raise ValueError("The sides of the patch do not meet at its corners")
    s = np.linspace(0.0, 1.0, len(v0))[:, None, None]
    t = np.linspace(0.0, 1.0, len(u0))[None, :, None]
    c00, c10, c01, c11 = u0[0], u1[0], u0[-1], u1[-1]
    grid = (
        (1 - s) * u0[None]
        + s * u1[None]
        + (1 - t) * v0[:, None]
        + t * v1[:, None]
        - ((1 - s) * (1 - t) * c00 + s * (1 - t) * c10 + (1 - s) * t * c01 + s * t * c11)
    )
    grid[0], grid[-1], grid[:, 0], grid[:, -1] = u0, u1, v0, v1
    return grid


def _face_nodes(points: np.ndarray, grid: np.ndarray, count: int) -> np.ndarray:
    """The spline of a face evaluated on ``count x count`` equispaced local coordinates."""
    t = np.linspace(0.0, 1.0, count)
    uv = np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)
    grid_points = np.broadcast_to(points[grid], (len(uv), *grid.shape, 3))
    return smooth.evaluate(grid_points, uv).reshape(count, count, 3)


def wall_blocks(
    points: np.ndarray, topo: hextopology.Topology, n: int, layers: int, order: int
) -> list[HexBlock]:
    """Return the block of each wall element, in the order of ``topo.walls``.

    The u and v axes follow the i and j axes of the face grids, and w runs through the
    wall from the inner (w = 0) to the outer face.

    Parameters
    ----------
    points : np.ndarray
        Node coordinates, shape ``(5810, 3)``
    topo : hextopology.Topology
        Topology of the control mesh
    n : int
        Cells per side of a control face
    layers : int
        Layers of cells through the wall
    order : int
        Order of the cells (1 or 2)

    Returns
    -------
    list[HexBlock]
        Faces ``w0``/``w1`` have the roles ``"inner:{kind}"``/``"outer:{kind}"``, and a side
        on a valve has the valve's name.
    """
    count = order * n + 1
    w = np.linspace(0.0, 1.0, order * layers + 1)[None, None, :, None]
    blocks = []
    for wall in topo.walls:
        inner = _face_nodes(points, topo.grids[wall.inner], count)[:, :, None]
        outer = _face_nodes(points, topo.grids[wall.outer], count)[:, :, None]
        grid = (1 - w) * inner + w * outer
        faces = {"w0": f"inner:{wall.kind}", "w1": f"outer:{wall.kind}"}
        faces.update({_SIDE_FACE[s]: v for s, v in wall.sides.items() if v != "junction"})
        blocks.append(HexBlock(f"{wall.kind} element {wall.element}", grid, faces))
    return blocks


def _side_slice(grid: np.ndarray, side: str) -> np.ndarray:
    """The ``(ring, w, 3)`` nodes of a wall block on a side of its face grids."""
    return {
        "i0": grid[0, :, :],
        "i4": grid[-1, :, :],
        "j0": grid[:, 0, :],
        "j4": grid[:, -1, :],
    }[side]


def _column(walls: list[HexBlock], side: hextopology.StationSide) -> np.ndarray:
    """Through-wall columns of a wall block along a station side, in ring order."""
    nodes = _side_slice(walls[side.wall].grid, side.side)
    return nodes[::-1] if side.reverse else nodes


def _strip_lines(nodes: np.ndarray, a_side: str, a_reverse: bool) -> np.ndarray:
    """``(ring, across, 3)`` lines across the strip face from D to A, in ring order."""
    if a_side[0] == "j":
        nodes = nodes.transpose(1, 0, 2)
    # Now the first axis runs across the strip and the second along the ring
    if a_side.endswith("0"):
        nodes = nodes[::-1]
    lines = nodes.transpose(1, 0, 2)
    return lines[::-1] if a_reverse else lines


def _segment(start: np.ndarray, end: np.ndarray, cells: int) -> np.ndarray:
    """``(ring, cells + 1, 3)`` equally spaced nodes on straight lines."""
    t = np.linspace(0.0, 1.0, cells + 1)[None, :, None]
    return (1 - t) * start[:, None] + t * end[:, None]


def _triangle_patches(
    sides: dict[str, np.ndarray], cells: tuple[int, int, int], order: int
) -> dict[str, np.ndarray]:
    """Split a triangle swept along the ring into its three patches.

    ``sides`` maps ``"XY"``, ``"YZ"`` and ``"ZX"`` to ``(ring, order * cells + 1, 3)``
    nodes. Returns corner (``"X"``, ``"Y"``, ``"Z"``) -> ``(ring, nv + 1, nw + 1, 3)``
    nodes, with v along the corner's next side and w along its previous side.
    """
    alpha, beta, gamma = triangle_split(*cells)
    xy, yz, zx = sides["XY"], sides["YZ"], sides["ZX"]
    centre = (xy[:, 0] + yz[:, 0] + zx[:, 0]) / 3
    s_xy, s_yz, s_zx = xy[:, order * alpha], yz[:, order * beta], zx[:, order * gamma]
    # Corner -> (next side from the corner to its split point, the same along the
    # previous side, the split points on the next and previous sides)
    layout = {
        "X": (xy[:, : order * alpha + 1], zx[:, order * gamma :][:, ::-1], s_xy, s_zx),
        "Y": (yz[:, : order * beta + 1], xy[:, order * alpha :][:, ::-1], s_yz, s_xy),
        "Z": (zx[:, : order * gamma + 1], yz[:, order * beta :][:, ::-1], s_zx, s_yz),
    }
    patches = {}
    for corner, (along_next, along_previous, s_next, s_previous) in layout.items():
        nv, nw = along_next.shape[1] - 1, along_previous.shape[1] - 1
        spoke_next = _segment(s_next, centre, nw)  # at v = 1, along w
        spoke_previous = _segment(s_previous, centre, nv)  # at w = 1, along v
        patches[corner] = np.stack(
            [
                coons(along_previous[r], spoke_next[r], along_next[r], spoke_previous[r])
                for r in range(len(centre))
            ]
        )
    return patches


class _Ids:
    """Allocator of consecutive node ids."""

    def __init__(self) -> None:
        self.count = 0

    def new(self, size: int) -> np.ndarray:
        ids = np.arange(self.count, self.count + size)
        self.count += size
        return ids

    def line(self, start: int, end: int, cells: int) -> np.ndarray:
        return np.concatenate([[start], self.new(cells - 1), [end]])


def _triangle_ids(
    xy: np.ndarray,
    yz: np.ndarray,
    zx: np.ndarray,
    cells: tuple[int, int, int],
    order: int,
    ids: _Ids,
) -> dict[str, np.ndarray]:
    """Node ids of the patches of a split triangle with the given ids on its sides, laid out
    as in :func:`_triangle_patches`."""
    alpha, beta, gamma = (order * k for k in triangle_split(*cells))
    centre = int(ids.new(1)[0])
    spoke_xy = ids.line(xy[alpha], centre, beta)
    spoke_yz = ids.line(yz[beta], centre, gamma)
    spoke_zx = ids.line(zx[gamma], centre, alpha)
    layout = {
        "X": (xy[: alpha + 1], zx[gamma:][::-1], spoke_xy, spoke_zx),
        "Y": (yz[: beta + 1], xy[alpha:][::-1], spoke_yz, spoke_xy),
        "Z": (zx[: gamma + 1], yz[beta:][::-1], spoke_zx, spoke_yz),
    }
    patches = {}
    for corner, (along_next, along_previous, spoke_next, spoke_previous) in layout.items():
        nv, nw = len(along_next) - 1, len(along_previous) - 1
        grid = np.full((nv + 1, nw + 1), -1)
        grid[1:-1, 1:-1] = ids.new((nv - 1) * (nw - 1)).reshape(nv - 1, nw - 1)
        grid[0], grid[-1], grid[:, 0], grid[:, -1] = (
            along_previous,
            spoke_next,
            along_next,
            spoke_previous,
        )
        patches[corner] = grid
    return patches


def _cross_section_ids(
    counts: dict[str, tuple[int, int, int]], order: int
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    """Node ids of the six patches of a cross section ABCD, as one lattice at node resolution.

    Returns triangle -> corner -> ``(nv + 1, nw + 1)`` ids, and a mask of the nodes on the
    sides AB, BC, CD and DA (the corners included).
    """
    ids = _Ids()
    a, b, c, d = (int(x) for x in ids.new(4))
    layers, _, m = counts["ABC"]
    n = counts["ACD"][2]
    sides = {
        "AB": ids.line(a, b, order * layers),
        "BC": ids.line(b, c, order * layers),
        "CD": ids.line(c, d, order * layers),
        "DA": ids.line(d, a, order * n),
    }
    fixed = ids.count
    sides["AC"] = ids.line(a, c, order * m)
    sides["CA"] = sides["AC"][::-1]
    patches = {}
    for name, (x, y, z) in _TRIANGLES.items():
        patches[name] = _triangle_ids(
            sides[x + y], sides[y + z], sides[z + x], counts[name], order, ids
        )
    mask = np.zeros(ids.count, dtype=bool)
    mask[:fixed] = True
    return patches, mask


def _smooth_ring(
    station_patches: list[dict[str, dict[str, np.ndarray]]],
    counts: dict[str, tuple[int, int, int]],
    order: int,
) -> list[dict[str, dict[str, np.ndarray]]]:
    """Smooth the cross sections of all stations as one closed ring.

    Each cross section is smoothed once (the last of station k is the first of station
    k + 1), so the stations get identical nodes on the cross sections they share.
    """
    ring = {
        name: {
            corner: np.concatenate([p[name][corner][:-1] for p in station_patches])
            for corner in station_patches[0][name]
        }
        for name in station_patches[0]
    }
    smoothed = _smooth_cross_sections(ring, counts, order)
    step = station_patches[0]["ABC"]["X"].shape[0] - 1
    total = step * len(station_patches)
    result = []
    for k in range(len(station_patches)):
        rows = np.arange(k * step, (k + 1) * step + 1) % total
        result.append(
            {
                name: {c: grid[rows] for c, grid in corners.items()}
                for name, corners in smoothed.items()
            }
        )
    return result


def _smooth_cross_sections(
    patches: dict[str, dict[str, np.ndarray]], counts: dict[str, tuple[int, int, int]], order: int
) -> dict[str, dict[str, np.ndarray]]:
    """Smooth the nodes inside each cross section ABCD of the closed ring, keeping the nodes
    on its sides.

    The first axis of the patches runs once around the ring. The six patches of a cross
    section are one quad lattice; its nodes off the sides AB, BC, CD and DA (the interior
    nodes of AC, both centres, the spokes and the patch interiors) are free. The free cell
    corners (every ``order``-th node across and along the ring) take equal weight
    Laplacian iterations from the Coons layout and are then untangled (see
    :func:`_untangle`) across the ring direction, one cross section after the other in ring
    order, each starting from its Laplacian layout plus the previous one's displacement.
    For order 2 the other free nodes are then placed from the corners (see
    :func:`_fill_mid_nodes`), so the quadratic cells stay straight inside.
    """
    ids, fixed = _cross_section_ids(counts, order)
    num_ring = patches["ABC"]["X"].shape[0]
    nodes = np.zeros((num_ring, len(fixed), 3))
    for name, corners in ids.items():
        for corner, grid in corners.items():
            nodes[:, grid] = patches[name][corner]
    grids = [g[::order, ::order] for corners in ids.values() for g in corners.values()]
    is_corner = np.zeros(len(fixed), dtype=bool)
    for g in grids:
        is_corner[g] = True
    free = is_corner & ~fixed
    pairs = np.concatenate(
        [np.stack([g[:-1].ravel(), g[1:].ravel()], axis=1) for g in grids]
        + [np.stack([g[:, :-1].ravel(), g[:, 1:].ravel()], axis=1) for g in grids]
    )
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    size = len(fixed)
    adjacency = scipy.sparse.csr_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(size, size)
    )
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
    average = (scipy.sparse.diags(1.0 / degree) @ adjacency).tocsr()[free]
    sections = nodes[::order]
    flat = sections.transpose(1, 0, 2).reshape(size, -1)
    for _ in range(_SMOOTHING_ITERATIONS):
        flat[free] = average @ flat
    sections = flat.reshape(size, len(sections), 3).transpose(1, 0, 2).copy()
    quads = np.concatenate(
        [
            np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], axis=-1).reshape(-1, 4)
            for g in grids
        ]
    )
    ahead = np.roll(sections, -1, axis=0) - np.roll(sections, 1, axis=0)
    tangents = ahead / np.linalg.norm(ahead, axis=-1, keepdims=True)
    # Each cross section starts from its Laplacian layout moved as the previous one was moved
    # by its untangling: neighbouring cross sections are alike, so this is close to the
    # optimum, and it keeps them alike
    shift = np.zeros_like(sections[0])
    at_budget = 0
    worst = np.inf
    for r in range(len(sections)):
        moved, stopped, quality = _untangle(
            sections[r], quads, free, tangents[r], sections[r] + shift
        )
        at_budget += stopped
        worst = min(worst, quality)
        shift = moved - sections[r]
        sections[r] = moved
    logger.debug(
        f"Untangled {len(sections)} cross sections of {int(free.sum())} free nodes: "
        f"{at_budget} stopped at the budget of {_iteration_budget(int(free.sum()))} "
        f"iterations, minimum scaled corner {worst:.3g}"
    )
    nodes[::order, free] = sections[:, free]
    if order == 2:
        _fill_mid_nodes(nodes, ids, fixed)
    return {
        name: {corner: nodes[:, grid] for corner, grid in corners.items()}
        for name, corners in ids.items()
    }


def _fill_mid_nodes(
    nodes: np.ndarray, ids: dict[str, dict[str, np.ndarray]], fixed: np.ndarray
) -> None:
    """Place the free nodes of an order-2 ring of cross sections that are not cell corners.

    ``nodes`` is ``(ring, nodes, 3)``, with an even number of cross sections; the cell
    corners are at even indices along the ring and in each patch grid. Each free node is the
    transfinite (Coons) interpolation of its edge, face or cell at its centre: an edge
    mid-node the mean of the edge's ends, a face node ``(sum of its edges' mid-nodes) / 2 -
    (sum of its corners) / 4``, a cell centre ``(faces) / 2 - (edges) / 4 + (corners) / 8``.
    Fixed nodes keep their positions. Modified in place.
    """
    num_ring = len(nodes)
    patterns = sorted(itertools.product((0, 1), repeat=3), key=sum)[1:]
    grids = [g for corners in ids.values() for g in corners.values()]
    for pattern in patterns:
        for grid in grids:
            # The nodes with odd indices exactly on the axes of the pattern (1 = odd)
            ring = np.arange(1 if pattern[0] else 0, num_ring, 2)
            ii = np.arange(1 if pattern[1] else 0, grid.shape[0], 2)
            jj = np.arange(1 if pattern[2] else 0, grid.shape[1], 2)
            r, i, j = np.meshgrid(ring, ii, jj, indexing="ij")
            keep = ~fixed[grid[i, j]]
            r, i, j = r[keep], i[keep], j[keep]
            if len(r) == 0:
                continue
            value = np.zeros((len(r), 3))
            axes = [k for k in range(3) if pattern[k]]
            for shift in itertools.product((-1, 0, 1), repeat=len(axes)):
                level = sum(1 for x in shift if x)
                if not level:
                    continue
                offset = [0, 0, 0]
                for k, x in zip(axes, shift):
                    offset[k] = x
                weight = (-1) ** (level + 1) / 2**level
                value += (
                    weight * nodes[(r + offset[0]) % num_ring, grid[i + offset[1], j + offset[2]]]
                )
            nodes[r, grid[i, j]] = value


def _distortion(
    nodes: np.ndarray, tangents: np.ndarray, corners: np.ndarray, sign: float, epsilon: float
) -> tuple[float, np.ndarray]:
    """Sum of the regularised condition numbers of the corners of quads swept along the
    ring, and its gradient with respect to the nodes.

    A corner at node 0 with edges e1 (to the next corner) and e2 (to the previous one) has
    ``(|e1|^2 + |e2|^2) / (2 h)``, with ``h = (d + sqrt(d^2 + epsilon^2)) / 2`` and
    ``d = sign * det(t, e1, e2)``, ``t`` the ring tangent at node 0. It is smallest for a
    square corner at right angles to the ring, and ``h`` keeps it finite for inverted
    corners, so minimising it untangles (Escobar et al. 2003, simultaneous untangling and
    smoothing).
    """
    p0 = nodes[corners[..., 0]]
    e1, e2 = nodes[corners[..., 1]] - p0, nodes[corners[..., 2]] - p0
    t = tangents[corners[..., 0]]
    d = sign * np.einsum("...i,...i->...", t, np.cross(e1, e2))
    root = np.sqrt(d**2 + epsilon**2)
    h = 0.5 * (d + root)
    size = np.einsum("...i,...i->...", e1, e1) + np.einsum("...i,...i->...", e2, e2)
    value = size / (2 * h)
    factor = (value / h * 0.5 * (1 + d / root))[..., None]
    g1 = e1 / h[..., None] - factor * sign * np.cross(e2, t)
    g2 = e2 / h[..., None] - factor * sign * np.cross(t, e1)
    parts = np.stack([-g1 - g2, g1, g2], axis=-2)
    grad = np.stack(
        [
            np.bincount(corners.ravel(), parts[..., k].ravel(), minlength=len(nodes))
            for k in range(3)
        ],
        axis=1,
    )
    return float(value.sum()), grad


def _iteration_budget(num_free: int) -> int:
    """Return the most iterations of the untangling optimiser for ``num_free`` free nodes."""
    return max(_MIN_ITERATIONS, _ITERATIONS_PER_FREE_NODE * num_free)


def _untangle(
    nodes: np.ndarray,
    quads: np.ndarray,
    free: np.ndarray,
    tangents: np.ndarray,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Untangle and smooth the free nodes of a cross section.

    The free nodes move to minimise the sum of the regularised condition numbers of the
    quads' corners measured across the ring (``tangents``, unit vectors per node; see
    :func:`_distortion`), a proxy for the corner scaled Jacobians of the hexahedra whose
    edges along the ring follow the tangents. The optimiser starts from the free nodes of
    ``start`` (by default ``nodes``), and runs until converged or for at most
    :func:`_iteration_budget` iterations.

    Returns
    -------
    tuple[np.ndarray, bool, float]
        The nodes, with the free ones moved; whether the optimiser stopped at the iteration
        budget; and the smallest scaled corner ``det(t, e1, e2) / (|e1| |e2|)`` of the quads
        (oriented to be positive), the cross-section part of the hexahedra's scaled Jacobian
    """
    corners = np.stack([quads, np.roll(quads, -1, axis=1), np.roll(quads, 1, axis=1)], axis=2)
    p0 = nodes[corners[..., 0]]
    e1, e2 = nodes[corners[..., 1]] - p0, nodes[corners[..., 2]] - p0
    volume = np.einsum("...i,...i->...", tangents[corners[..., 0]], np.cross(e1, e2))
    sign = 1.0 if np.median(volume) > 0 else -1.0
    epsilon = _EPSILON * float(np.median(np.abs(volume)))
    index = np.flatnonzero(free)
    work = nodes.copy()

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        work[index] = x.reshape(-1, 3)
        value, grad = _distortion(work, tangents, corners, sign, epsilon)
        return value, grad[index].ravel()

    result = scipy.optimize.minimize(
        objective,
        (nodes if start is None else start)[index].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": _iteration_budget(len(index)), "ftol": _TOLERANCE},
    )
    moved = nodes.copy()
    moved[index] = result.x.reshape(-1, 3)
    p0 = moved[corners[..., 0]]
    e1, e2 = moved[corners[..., 1]] - p0, moved[corners[..., 2]] - p0
    det = sign * np.einsum("...i,...i->...", tangents[corners[..., 0]], np.cross(e1, e2))
    scaled = det / (np.linalg.norm(e1, axis=-1) * np.linalg.norm(e2, axis=-1))
    # L-BFGS-B's status 1: the iteration (or evaluation) limit was reached
    return moved, result.status == 1, float(scaled.min())


def junction_blocks(
    walls: list[HexBlock],
    points: np.ndarray,
    topo: hextopology.Topology,
    n: int,
    layers: int,
    order: int,
    triangles: tuple[str, ...] = ("ABC", "ACD"),
) -> list[HexBlock]:
    """Return the blocks of the junction under the ring of strip faces.

    For each station, in ring order, and each triangle of ``triangles``, the patches at
    its corners X, Y and Z (ABC: A, B, C; ACD: A, C, D). The u axis runs along the ring;
    a patch's face on its corner's next side (X -> Y, Y -> Z, Z -> X) is w0 and on its
    previous side v0.

    With both triangles the nodes inside each cross section ABCD (AC included) are
    smoothed and untangled, keeping the sides AB, BC, CD and DA (see
    :func:`_smooth_cross_sections`). With ABC only, AC stays straight and nothing is
    smoothed.

    Parameters
    ----------
    walls : list[HexBlock]
        The wall blocks, from :func:`wall_blocks`
    points : np.ndarray
        Node coordinates, shape ``(5810, 3)``
    topo : hextopology.Topology
        Topology of the control mesh
    n : int
        Cells per side of a control face
    layers : int
        Layers of cells through the wall
    order : int
        Order of the cells (1 or 2)
    triangles : tuple[str, ...]
        ``"ABC"`` and/or ``"ACD"``

    Returns
    -------
    list[HexBlock]
        Patch faces on DA have the role ``"strip"``, on AC ``"bridge"``

    Raises
    ------
    ValueError
        If ``layers`` is not valid for ``n`` (see :func:`diagonal_cells`)
    """
    unknown = set(triangles) - set(_TRIANGLES)
    if unknown:
        raise ValueError(f"Unknown triangles {sorted(unknown)}, expected ABC and/or ACD")
    m = diagonal_cells(n, layers)
    counts = {"ABC": (layers, layers, m), "ACD": (m, layers, n)}
    count = order * n + 1
    blocks = []
    station_patches = []
    for st in topo.stations:
        ab = _column(walls, st.lv)[:, ::-1]  # A -> B
        bc = _column(walls, st.septum)  # B -> C
        cd = _column(walls, st.rv)  # C -> D
        da = _strip_lines(_face_nodes(points, topo.grids[st.strip], count), st.a_side, st.a_reverse)
        ac = _segment(ab[:, 0], bc[:, -1], order * m)
        lines = {"AB": ab, "BC": bc, "CD": cd, "DA": da, "AC": ac, "CA": ac[:, ::-1]}
        patches = {}
        for name in triangles:
            x, y, z = _TRIANGLES[name]
            sides = {"XY": lines[x + y], "YZ": lines[y + z], "ZX": lines[z + x]}
            patches[name] = _triangle_patches(sides, counts[name], order)
        station_patches.append(patches)
    if set(triangles) == set(_TRIANGLES):
        station_patches = _smooth_ring(station_patches, counts, order)
    for k, patches in enumerate(station_patches):
        for name in triangles:
            x, y, z = _TRIANGLES[name]
            roles = _ROLES[name]
            for corner, label in zip("XYZ", (x, y, z)):
                faces = {}
                if _NEXT[corner] in roles:
                    faces["w0"] = roles[_NEXT[corner]]
                if _PREVIOUS[corner] in roles:
                    faces["v0"] = roles[_PREVIOUS[corner]]
                blocks.append(
                    HexBlock(
                        f"junction station {k}, {name} patch at {label}",
                        patches[name][corner],
                        faces,
                    )
                )
    return blocks
