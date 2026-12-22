"""Structured hexahedral meshes of the UKB atlas shapes.

The blocks of :mod:`ukb.hexgrid` (one per control element of the wall, plus the blocks of
the junction under the ring of strip faces) are merged into one conforming mesh by
``cardiac_geometries_core.structured.assemble``, and checked for validity.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from cardiac_geometries_core.structured import (
    Block,
    Mesh,
    PhysicalGroup,
    assemble,
    biv_surface_blocks,
    check_facets_outward,
    corner_scaled_jacobians,
    jacobian_determinants,
    lv_surface_blocks,
    write_msh,
)

from . import clip, hexgrid, hextopology, meridian, surface, template

logger = logging.getLogger(__name__)

HEX_GEOMETRIES = ("biv", "lv")
#: Minimum corner scaled Jacobian below which a warning is logged
WARN_SCALED_JACOBIAN = 0.03

#: geometry -> role of a block face -> physical name (None: not marked)
ROLES: dict[str, dict[str, str | None]] = {
    "biv": {
        "inner:septum": "LV_ENDO",
        "inner:lv": "LV_ENDO",
        "inner:rv": "RV_ENDO",
        "outer:septum": "RV_ENDO",
        "outer:lv": "EPI",
        "outer:rv": "EPI",
        "strip": "EPI",
        "MV": "MV",
        "AV": "AV",
        "TV": "TV",
        "PV": "PV",
        # Both the ABC and the ACD patches carry the bridge on AC, which is interior
        "bridge": None,
    },
    "lv": {
        "inner:septum": "LV_ENDO",
        "inner:lv": "LV_ENDO",
        "outer:septum": "RV_SEPTUM",
        "outer:lv": "EPI",
        "MV": "MV",
        "AV": "AV",
        "bridge": "SEPTAL_BRIDGE",
    },
}
#: Hexahedron corners in gmsh order, as (i, j, k) offsets
_CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def _check_geometry(geometry: str) -> None:
    if geometry not in surface.RECIPES:
        raise ValueError(
            f"Unknown geometry {geometry!r}, expected one of {', '.join(surface.RECIPES)}"
        )
    if geometry not in HEX_GEOMETRIES:
        raise ValueError(
            f"The {geometry!r} geometry cannot be meshed with hexahedra: closed geometries "
            f"are not supported for hexahedra (use one of {', '.join(HEX_GEOMETRIES)})"
        )


def markers(geometry: str) -> dict[str, tuple[int, int]]:
    """Return the physical groups of the hexahedral mesh, ``name -> (dim, tag)``.

    The surfaces get the tags 1..k in the order of ``surface.RECIPES[geometry].surfaces``
    and the volume ``Wall`` gets k + 1, as in the tetrahedral mesh.

    Parameters
    ----------
    geometry : str
        ``"biv"`` or ``"lv"``
    """
    _check_geometry(geometry)
    names = list(surface.RECIPES[geometry].surfaces)
    result = {name: (2, tag) for tag, name in enumerate(names, start=1)}
    result["Wall"] = (3, len(names) + 1)
    return result


def _corner_cells(grid: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Corner points and the ``(cells, 8)`` corner indices of a block grid."""
    corners = grid[::order, ::order, ::order]
    ids = np.arange(corners.shape[0] * corners.shape[1] * corners.shape[2]).reshape(
        corners.shape[:3]
    )
    nu, nv, nw = (s - 1 for s in corners.shape[:3])
    base = np.stack(np.meshgrid(*(np.arange(k) for k in (nu, nv, nw)), indexing="ij"), axis=-1)
    base = base.reshape(-1, 3)
    cells = np.stack([ids[tuple((base + off).T)] for off in _CORNERS], axis=1)
    return corners.reshape(-1, 3), cells


def check_blocks(blocks: list[hexgrid.HexBlock], where: str, order: int = 1) -> None:
    """Check that no block folds over, before the blocks are merged.

    The corner scaled Jacobians of each block (on its corner lattice) must be all
    positive or all negative: a block of mixed sign has cells turned inside out.

    Parameters
    ----------
    blocks : list[hexgrid.HexBlock]
        The blocks
    where : str
        Description of the shape and case, used in the message
    order : int
        Order of the cells of the blocks' grids, by default 1

    Raises
    ------
    ValueError
        If a block has corners of both signs, or a degenerate one
    """
    for block in blocks:
        points, cells = _corner_cells(block.grid, order)
        values = corner_scaled_jacobians(points, cells, "hexahedron")
        if np.all(values > 0) or np.all(values < 0):
            continue
        # The sign of the block is that of most of its corners; the worst cell disagrees most
        sign = 1.0 if np.median(values) >= 0 else -1.0
        signed = values * sign
        worst = int(np.argmin(signed.min(axis=1)))
        value = float(values[worst][np.argmin(signed[worst])])
        centroid = np.round(points[cells[worst]].mean(axis=0), 2).tolist()
        raise ValueError(
            f"{where}: {block.label} folds over (scaled Jacobian {value:.3g} at {centroid})"
        )


def check_quality(mesh: Mesh, where: str) -> None:
    """Check the orientation and the quality of the cells of an assembled mesh.

    Raises a ``ValueError`` if a boundary facet points inward, a corner scaled Jacobian is
    not positive or (order 2) a Jacobian determinant at the Gauss points is not positive.
    Logs the minimum and the 1st percentile of the scaled Jacobian, and warns when the
    minimum is below :data:`WARN_SCALED_JACOBIAN`.

    Parameters
    ----------
    mesh : Mesh
        The mesh
    where : str
        Description of the shape and case, used in the message
    """
    try:
        check_facets_outward(mesh)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e

    values = corner_scaled_jacobians(mesh.points, mesh.cells, mesh.cell_type)
    per_cell = values.min(axis=1)
    worst = int(np.argmin(per_cell))
    centroid = np.round(mesh.points[mesh.cells[worst]].mean(axis=0), 2).tolist()
    if per_cell[worst] <= 0:
        raise ValueError(
            f"{where}: non-positive scaled Jacobian {per_cell[worst]:.3g} in the cell at {centroid}"
        )
    if mesh.order == 2:
        det = jacobian_determinants(mesh)[0]
        per_cell_det = det.min(axis=1)
        worst_det = int(np.argmin(per_cell_det))
        if per_cell_det[worst_det] <= 0:
            centroid = np.round(mesh.points[mesh.cells[worst_det]].mean(axis=0), 2).tolist()
            raise ValueError(
                f"{where}: non-positive Jacobian determinant {per_cell_det[worst_det]:.3g} "
                f"in the cell at {centroid}"
            )
    first = float(np.percentile(per_cell, 1))
    logger.info(
        f"{where}: minimum scaled Jacobian {per_cell[worst]:.3g}, 1st percentile {first:.3g}"
    )
    if per_cell[worst] < WARN_SCALED_JACOBIAN:
        logger.warning(
            f"{where}: minimum scaled Jacobian {per_cell[worst]:.3g} is below "
            f"{WARN_SCALED_JACOBIAN} (cell at {centroid})"
        )


def build(
    points: np.ndarray,
    geometry: str = "biv",
    refine: int = 0,
    layers: int | None = None,
    order: int = 1,
    where: str = "the shape",
) -> Mesh:
    """Build the structured hexahedral mesh of a shape of the atlas.

    Parameters
    ----------
    points : np.ndarray
        Node coordinates of the atlas shape, shape ``(5810, 3)``
    geometry : str
        ``"biv"`` or ``"lv"``, by default ``"biv"``
    refine : int
        Each control face side gets ``4 * 2**refine`` cells, by default 0
    layers : int | None
        Layers of cells through the wall: even, with ``3 * layers >= n + 4``. By default
        the number of cells per control face side
    order : int
        Order of the cells (1 or 2), by default 1
    where : str
        Description of the shape and case, used in error messages

    Returns
    -------
    Mesh
        The mesh, with the physical groups of :func:`markers`

    Raises
    ------
    ValueError
        For an unsupported geometry, order or number of layers, or if the mesh has an
        inverted cell (the message contains ``where``)
    """
    _check_geometry(geometry)
    if order not in (1, 2):
        raise ValueError(f"Only order 1 or 2 is supported, got {order}")
    n = hexgrid.cells_per_side(refine)
    layers = n if layers is None else layers
    hexgrid.diagonal_cells(n, layers)  # validates the number of layers

    try:
        topo = hextopology.topology(points)
        triangles: tuple[str, ...] = ("ABC",) if geometry == "lv" else ("ABC", "ACD")
        walls = hexgrid.wall_blocks(points, topo, n, layers, order)
        junction = hexgrid.junction_blocks(walls, points, topo, n, layers, order, triangles)
        if geometry == "lv":
            # The junction looks up the RV columns, so the RV walls are dropped only afterwards
            walls = [b for b in walls if not b.label.startswith("rv ")]
        blocks = walls + junction
    except (ValueError, KeyError) as e:
        # A damaged shape breaks the matching of the control faces (ValueError, or a KeyError
        # from a node that finds no neighbour) or leaves the blocks unbuildable
        raise ValueError(f"{where}: {e}") from e
    check_blocks(blocks, where, order)

    roles = ROLES[geometry]
    core_blocks = []
    for block in blocks:
        faces = {f: roles[r] for f, r in block.faces.items() if roles[r] is not None}
        cells = tuple((np.array(block.grid.shape[:3]) - 1) // order)
        core_blocks.append(Block(map=lambda *_, g=block.grid: g, n=cells, faces=faces))
    mesh = assemble(core_blocks, order, markers(geometry))
    check_quality(mesh, where)
    return mesh


def describe_shape(folder: Path, case: str) -> str:
    """Describe the shape of ``case`` in ``folder`` from the ``parameters.json`` of ``surf``.

    Gives e.g. "the mean shape, case ED", used to name the shape in error messages.
    """
    try:
        params = json.loads((Path(folder) / "parameters.json").read_text())
    except (OSError, ValueError):
        params = {}
    if params.get("custom_points") is not None:
        shape = "custom points"
    elif params.get("score") is not None:
        shape = "a PCA score vector"
    elif params.get("mode", -1) is not None and params.get("mode", -1) >= 0:
        shape = f"mode {params['mode']} at {params.get('std')} std"
    elif params:
        shape = "the mean shape"
    else:
        shape = "the shape"
    return f"{shape}, case {case}"


def create_hex_mesh(folder: Path, case: str, layers: int | None, order: int) -> Path:
    """Build the hexahedral mesh of ``case`` from the files of ``surf`` and write it.

    The file ``folder/{case}.msh`` is only written once the mesh is built and has passed
    the quality gate, so an existing file is left alone if this raises.

    Parameters
    ----------
    folder : Path
        Folder written by ``ukb-atlas surf``
    case : str
        ``"ED"`` or ``"ES"``
    layers : int | None
        Layers of cells through the wall, see :func:`build`
    order : int
        Order of the cells (1 or 2)

    Returns
    -------
    Path
        The mesh file
    """
    folder = Path(folder)
    inputs = surface.read_hex_inputs(folder, case)
    logger.info(f"Building hexahedral mesh for {case} ({inputs.geometry}, {order=})")
    mesh = build(
        inputs.points,
        inputs.geometry,
        refine=inputs.refine,
        layers=layers,
        order=order,
        where=describe_shape(folder, case),
    )
    return write_msh(mesh, folder / f"{case}.msh")


# --- clipped LV-only ------------------------------------------------------------------------

#: Physical groups of the clipped LV-only mesh, ``name -> (dim, tag)``: the ``lv`` geometry's
#: surfaces with ``BASE`` in place of the valves
CLIPPED_LV_MARKERS: dict[str, tuple[int, int]] = {
    "LV_ENDO": (2, 1),
    "EPI": (2, 2),
    "RV_SEPTUM": (2, 3),
    "SEPTAL_BRIDGE": (2, 4),
    "BASE": (2, 5),
    "Wall": (3, 6),
}
#: Groups of core's LV blocks, renamed to :data:`CLIPPED_LV_MARKERS` after assembly
_LV_BLOCK_MARKERS = {"ENDO": (2, 1), "EPI": (2, 2), "BASE": (2, 5), "MYOCARDIUM": (3, 6)}


def cell_size(points: np.ndarray, refine: int) -> float:
    """The cell size (mm) of the hexahedral meshes at ``refine``: the median edge of the
    atlas's ``LV_ENDO`` triangles (a 4 x 4 split of the control faces) over ``2**refine``."""
    endo = template.extract(points, ["LV_ENDO"])
    tri = endo.cells_dict["triangle"]
    p = np.asarray(endo.points)
    edges = np.concatenate([p[tri[:, k]] - p[tri[:, (k + 1) % 3]] for k in range(3)])
    return float(np.median(np.linalg.norm(edges, axis=1))) / 2**refine


def _split_outer(mesh: Mesh, outer) -> tuple[PhysicalGroup, ...]:
    """Rename the groups of core's LV blocks and split ``EPI`` by the atlas region nearest to
    each face (``outer``: the clipped outer wall with the cell data ``region``)."""
    groups = []
    for g in mesh.groups:
        if g.name == "EPI":
            centres = mesh.points[g.entities[:, :4]].mean(axis=1)
            cells = np.atleast_1d(outer.find_closest_cell(centres))
            region = np.asarray(outer.cell_data["region"])[cells]
            for index, name in enumerate(meridian.REGIONS_OUTER):
                group = meridian.OUTER_GROUPS[name]
                dim, tag = CLIPPED_LV_MARKERS[group]
                groups.append(PhysicalGroup(group, dim, tag, g.entities[region == index]))
        else:
            name = {"ENDO": "LV_ENDO", "MYOCARDIUM": "Wall"}.get(g.name, g.name)
            dim, tag = CLIPPED_LV_MARKERS[name]
            groups.append(PhysicalGroup(name, dim, tag, g.entities))
    return tuple(sorted(groups, key=lambda g: (g.dim, g.tag)))


def build_clipped_lv(
    points: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    refine: int = 0,
    layers: int | None = None,
    order: int = 1,
    where: str = "the shape",
) -> Mesh:
    """Build the clipped LV-only hexahedral mesh of an atlas shape.

    The LV endocardium and outer wall are clipped with the plane (:mod:`ukb.meridian`) and
    filled with core's LV layout (:func:`~cardiac_geometries_core.structured.lv_surface_blocks`:
    4 wall blocks and an O-grid cap at the apex). The base lies on the plane.

    Parameters
    ----------
    points : np.ndarray
        Node coordinates of the atlas shape, shape ``(5810, 3)``
    origin, normal : np.ndarray
        The clip plane; the normal points from the apex to the base
    refine : int
        Sets the cell size (:func:`cell_size`), by default 0
    layers : int | None
        Cells through the wall, by default from the wall thickness at the base
    order : int
        Order of the cells (1 or 2), by default 1
    where : str
        Description of the shape and case, used in error messages

    Returns
    -------
    Mesh
        The mesh, with the physical groups of :data:`CLIPPED_LV_MARKERS`

    Raises
    ------
    ValueError
        If the plane does not cut the LV into a cup (e.g. it passes through the valves), the
        surfaces are not star-shaped around the long axis, or the mesh has an inverted cell
        (the message contains ``where``)
    """
    if order not in (1, 2):
        raise ValueError(f"Only order 1 or 2 is supported, got {order}")
    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    endo, outer = meridian.clipped_lv(points, max(2, refine + 1), origin, normal, where)
    f = meridian.frame(endo, origin, normal)
    inner_map = meridian.MeridianSurface(endo, f, where=where)
    outer_map = meridian.MeridianSurface(outer, f, where=where)
    try:
        blocks = lv_surface_blocks(
            inner_map.point, outer_map.point, cell_size(points, refine), layers=layers
        )
        mesh = assemble(blocks, order, _LV_BLOCK_MARKERS)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    mesh = Mesh(mesh.points, mesh.cells, mesh.cell_type, mesh.order, _split_outer(mesh, outer))
    check_quality(mesh, where)
    return mesh


#: Groups of the clipped BiV hexahedral mesh: those of the clipped BiV tetrahedral mesh
CLIPPED_BIV_MARKERS: dict[str, tuple[int, int]] = {
    "LV_ENDO": (2, 1),
    "RV_ENDO": (2, 2),
    "EPI": (2, 3),
    "BASE": (2, 4),
    "Wall": (3, 5),
}
#: Core's BiV layout roles (``structured.biv.ROLES``) -> the groups of :data:`CLIPPED_BIV_MARKERS`
_BIV_ROLE_NAMES = {
    "LV_ENDO": "LV_ENDO",
    "SEPTUM": "RV_ENDO",
    "RV_FREEWALL": "RV_ENDO",
    "LV_EPI": "EPI",
    "RV_EPI": "EPI",
    "BASE": "BASE",
}
#: Distance (mm) toward the apex from the clip plane to the base of the clipped BiV hex mesh.
#: Near the base the RV wall leaves the septum along the LV epicardium's normal, where the
#: layout's free-wall rays would run inside the wall; 10 mm lower they cross it.
BIV_HEX_BASE_OFFSET = 10.0
#: Rays within this distance (mm) of the RV insertion turn toward the RV epicardium
BEND_DISTANCE = 10.0
#: Fraction of the height over which the free-wall rays turn into the base plane
BASE_TURN = 0.5
#: Graze distance (mm) of the rays to the RV free wall: the order 2 rays in the base plane at
#: the ends of the RV insertion pass up to ~1.5 mm beside its edge
FREE_WALL_GRAZE = 2.0
#: Order 2 straightening (:func:`_straighten_inverted`) may move a mid-node at most this many
#: cell sizes
MAX_STRAIGHTEN = 0.75


def build_clipped_biv(
    points: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    refine: int = 0,
    layers: int | None = None,
    order: int = 1,
    where: str = "the shape",
) -> Mesh:
    """Build the clipped BiV hexahedral mesh of an atlas shape, its base on a plane.

    The LV endocardium, the LV outer wall and the RV surfaces are clipped with the plane
    (:func:`ukb.meridian.clipped_biv`), and filled with core's BiV layout
    (:func:`~cardiac_geometries_core.structured.biv_surface_blocks`). Its two edges are template
    region boundaries on the LV outer wall: the RV insertion (``RV_SEPTUM`` / ``SEPTAL_BRIDGE``)
    and the epicardial seam (``SEPTAL_BRIDGE`` / ``LV_EPI``). The RV free wall is rays from the
    septum to the RV surfaces (:mod:`ukb.raycast`).

    Parameters
    ----------
    points : np.ndarray
        Node coordinates of the atlas shape, shape ``(5810, 3)``
    origin, normal : np.ndarray
        The base plane itself (the caller applies :data:`BIV_HEX_BASE_OFFSET`); the normal
        points from the apex to the base
    refine : int
        Sets the cell size (:func:`cell_size`), by default 0
    layers : int | None
        Cells through the LV wall, by default from its thickness at the base
    order : int
        Order of the cells (1 or 2), by default 1
    where : str
        Description of the shape and case, used in error messages

    Returns
    -------
    Mesh
        The mesh, with the physical groups of :data:`CLIPPED_BIV_MARKERS`

    Raises
    ------
    ValueError
        If the surfaces do not fit the layout (e.g. the plane passes through the valves or too
        close to them) or the mesh has an inverted cell; the message contains ``where``
    """
    from . import raycast

    if order not in (1, 2):
        raise ValueError(f"Only order 1 or 2 is supported, got {order}")
    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    hint = "; move the plane toward the apex (clip --origin-*)"
    try:
        c = meridian.clipped_biv(points, max(2, refine + 1), origin, normal, where)
        f = meridian.frame(c.endo, origin, normal)
        inner_map = meridian.MeridianSurface(c.endo, f, where=where)
        outer_map = meridian.MeridianSurface(c.outer, f, where=where)
        cavity = meridian.region_edge(c.outer, "RV_SEPTUM", "SEPTAL_BRIDGE", outer_map, f, where)
        wall = meridian.region_edge(c.outer, "SEPTAL_BRIDGE", "LV_EPI", outer_map, f, where)
    except ValueError as e:
        raise ValueError(f"{e}{hint}") from e
    size = cell_size(points, refine)
    try:
        blocks = biv_surface_blocks(
            inner_map.point,
            outer_map.point,
            raycast.ray_surface(c.rv_endo_rays, graze=FREE_WALL_GRAZE),
            raycast.ray_surface(c.rv_epi_rays),
            cavity,
            wall,
            normal,
            size,
            lv_layers=layers,
            names=_BIV_ROLE_NAMES,
            base_turn=BASE_TURN,
            rv_epi_nearest=raycast.nearest_point(c.rv_epi),
            bend_distance=BEND_DISTANCE,
        )
        mesh = assemble(blocks, order, CLIPPED_BIV_MARKERS)
    except ValueError as e:
        raise ValueError(f"{where}: {e}{hint}") from e
    if order == 2:
        mesh = _straighten_inverted(mesh, where, max_move=MAX_STRAIGHTEN * size)
    check_quality(mesh, where)
    return mesh


def _straighten_inverted(mesh: Mesh, where: str, max_move: float, rounds: int = 5) -> Mesh:
    """Give the order 2 cells with a non-positive Jacobian determinant straight sides.

    Their mid-nodes move to where the cell's corners put them (trilinear), so these cells get
    the shape of the order 1 mesh. Where the free-wall rays bend sharply (near the base at the
    RV insertion) the curved cells can fold although their corners do not. Shared mid-nodes
    move for both cells, so the mesh stays conforming; a neighbour that folds in turn is
    straightened in the next round. Logs a warning with the number of cells and the largest
    move.

    Raises
    ------
    ValueError
        If a mid-node would move more than ``max_move``: then it is not a curved cell that
        folds, but a misplaced node; the message contains ``where``
    """
    from cardiac_geometries_core.structured.mesh import GRID_NODE_OFFSETS

    ref = np.array(GRID_NODE_OFFSETS[("hexahedron", 2)], dtype=float) / 2.0
    corners = ref[:8]
    weights = np.ones((len(ref), 8))
    for c in range(8):
        for axis in range(3):
            weights[:, c] *= np.where(corners[c, axis] > 0.5, ref[:, axis], 1 - ref[:, axis])
    points = mesh.points.copy()
    straightened: set[int] = set()
    for _ in range(rounds):
        trial = Mesh(points, mesh.cells, mesh.cell_type, mesh.order, mesh.groups)
        bad = np.flatnonzero(jacobian_determinants(trial)[0].min(axis=1) <= 0)
        if len(bad) == 0:
            break
        for cell in bad:
            nodes = mesh.cells[cell]
            points[nodes[8:]] = weights[8:] @ points[nodes[:8]]
        straightened.update(int(c) for c in bad)
    if straightened:
        move = float(np.linalg.norm(points - mesh.points, axis=1).max())
        if move > max_move:
            raise ValueError(
                f"{where}: straightening the folded order 2 cells moves a mid-node {move:.3g} "
                f"mm, more than {max_move:.3g} mm"
            )
        logger.warning(
            f"{where}: straightened {len(straightened)} folded order 2 cells "
            f"(mid-nodes moved up to {move:.3g} mm)"
        )
    return Mesh(points, mesh.cells, mesh.cell_type, mesh.order, mesh.groups)


def create_clipped_hex_mesh(folder: Path, case: str, layers: int | None, order: int) -> Path:
    """Build the clipped hexahedral mesh of ``case`` and write ``folder/{case}_clipped.msh``.

    Reads the atlas nodes saved by ``surf`` and the plane saved by ``clip``. The file is only
    written once the mesh has passed the quality gate.

    Raises
    ------
    ValueError
        For a geometry other than ``lv`` and ``biv``, or see :func:`build_clipped_lv` and
        :func:`build_clipped_biv`
    FileNotFoundError
        If ``clip`` was not run for ``case``
    """
    folder = Path(folder)
    inputs = surface.read_hex_inputs(folder, case)
    if inputs.geometry not in ("lv", "biv"):
        raise ValueError(
            "Clipped hexahedral meshes are only supported for the lv and biv geometries, "
            f"{folder} has {inputs.geometry!r}"
        )
    origin, normal = clip.read_plane(folder, case)
    where = describe_shape(folder, case)
    logger.info(f"Building clipped hexahedral mesh for {case} ({inputs.geometry}, {order=})")
    if inputs.geometry == "lv":
        mesh = build_clipped_lv(
            inputs.points,
            origin,
            normal,
            refine=inputs.refine,
            layers=layers,
            order=order,
            where=where,
        )
    else:
        logger.info(f"The base plane is {BIV_HEX_BASE_OFFSET} mm below the clip plane")
        mesh = build_clipped_biv(
            inputs.points,
            origin - BIV_HEX_BASE_OFFSET * normal,
            normal,
            refine=inputs.refine,
            layers=layers,
            order=order,
            where=where,
        )
    return write_msh(mesh, folder / f"{case}_clipped.msh")
