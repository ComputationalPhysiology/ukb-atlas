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

import logging
from typing import NamedTuple

import numpy as np

from . import hextopology, smooth

logger = logging.getLogger(__name__)

_SIDE_FACE = {"i0": "u0", "i4": "u1", "j0": "v0", "j4": "v1"}
#: The corners of the triangles (X, Y, Z) and the role of the patch faces on their sides
_TRIANGLES = {"ABC": ("A", "B", "C"), "ACD": ("A", "C", "D")}
_ROLES = {"ABC": {"ZX": "bridge"}, "ACD": {"XY": "bridge", "ZX": "strip"}}
#: The sides of a triangle after and before each corner
_NEXT = {"X": "XY", "Y": "YZ", "Z": "ZX"}
_PREVIOUS = {"X": "ZX", "Y": "XY", "Z": "YZ"}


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
    for k, st in enumerate(topo.stations):
        ab = _column(walls, st.lv)[:, ::-1]  # A -> B
        bc = _column(walls, st.septum)  # B -> C
        cd = _column(walls, st.rv)  # C -> D
        da = _strip_lines(_face_nodes(points, topo.grids[st.strip], count), st.a_side, st.a_reverse)
        ac = _segment(ab[:, 0], bc[:, -1], order * m)
        lines = {"AB": ab, "BC": bc, "CD": cd, "DA": da, "AC": ac, "CA": ac[:, ::-1]}
        for name in triangles:
            x, y, z = _TRIANGLES[name]
            sides = {"XY": lines[x + y], "YZ": lines[y + z], "ZX": lines[z + x]}
            patches = _triangle_patches(sides, counts[name], order)
            roles = _ROLES[name]
            for corner, label in zip("XYZ", (x, y, z)):
                faces = {}
                if _NEXT[corner] in roles:
                    faces["w0"] = roles[_NEXT[corner]]
                if _PREVIOUS[corner] in roles:
                    faces["v0"] = roles[_PREVIOUS[corner]]
                blocks.append(
                    HexBlock(
                        f"junction station {k}, {name} patch at {label}", patches[corner], faces
                    )
                )
    return blocks
