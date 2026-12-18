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
    assemble,
    check_facets_outward,
    corner_scaled_jacobians,
    jacobian_determinants,
    write_msh,
)

from . import hexgrid, hextopology, surface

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
