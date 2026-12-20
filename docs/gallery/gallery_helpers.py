"""Helpers for the geometry gallery pages.

Every page builds coarse meshes at docs-build time with ukb-atlas's own ``surf``, ``clip`` and
``mesh`` steps, reads them with meshio and shows one row of linked, interactive pyvista views,
coloured by physical group. Adapted from the gallery of cardiac-geometries-core.
"""

from __future__ import annotations

import contextlib
import html
import io
import logging
import tempfile
import warnings
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.colors
import meshio
import numpy as np
import pyvista as pv
from IPython.display import HTML, display

import ukb.clip as clip
import ukb.mesh as mesh
import ukb.surface as surface

pv.OFF_SCREEN = True
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pv.PyVistaDeprecationWarning)
warnings.filterwarnings("ignore", message="Consider using IPython.display.IFrame")
# Offscreen-rendering fallbacks (no X server, no EGL) are logged by VTK; they are noise here.
# pyvista < 0.44 (e.g. in the DOLFINx 0.9 docs image) has no vtk_verbosity.
if hasattr(pv, "vtk_verbosity"):
    pv.vtk_verbosity("off")

_CELL_TYPES = {
    3: {"tetra": pv.CellType.TETRA, "hexahedron": pv.CellType.HEXAHEDRON},
    2: {"triangle": pv.CellType.TRIANGLE, "quad": pv.CellType.QUAD},
    1: {"line": pv.CellType.LINE},
}


def _grid(mesh: meshio.Mesh, dim: int, with_markers: bool) -> pv.UnstructuredGrid:
    """Collect all cells of topological dimension ``dim`` into one pyvista grid."""
    names = {int(tag): name for name, (tag, tdim) in mesh.field_data.items() if int(tdim) == dim}
    cells: list[np.ndarray] = []
    types: list[np.ndarray] = []
    markers: list[str] = []
    physical = mesh.cell_data.get("gmsh:physical")
    for i, block in enumerate(mesh.cells):
        vtk_type = _CELL_TYPES[dim].get(block.type)
        if vtk_type is None:
            continue
        data = block.data
        n = data.shape[1]
        cells.append(np.hstack([np.full((len(data), 1), n), data]).ravel())
        types.append(np.full(len(data), vtk_type, dtype=np.uint8))
        if with_markers:
            tags = physical[i] if physical is not None else np.zeros(len(data), dtype=int)
            markers.extend(names.get(int(t), str(int(t))) for t in tags)
    grid = pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), mesh.points)
    if with_markers:
        grid.cell_data["marker"] = np.array(markers)
    return grid


def _embed(plotter: pv.Plotter, height: int, title: str) -> str:
    """Export the plotter as a self-contained interactive (vtk.js) page in an iframe.

    A widget output would need a live kernel; this works on the static docs site.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "view.html"
        plotter.export_html(path)
        page = path.read_text()
    plotter.close()
    return (
        f'<iframe title="{html.escape(title)}" srcdoc="{html.escape(page)}" '
        f'style="width: 100%; height: {height}px; border: none;"></iframe>'
    )


def _row_html(titles: list[str], view: str, colours: dict[str, tuple]) -> str:
    """Panel titles above the views and a marker legend below them.

    They are plain HTML because the vtk.js export drops text and legend actors.
    """
    columns = f"grid-template-columns: repeat({len(titles)}, 1fr);"
    header = "".join(f'<div style="text-align: center;">{html.escape(t)}</div>' for t in titles)
    swatches = "".join(
        '<span style="margin-right: 1.2em; white-space: nowrap;">'
        f'<span style="display: inline-block; width: 0.9em; height: 0.9em; '
        f"background: {matplotlib.colors.to_hex(c)}; vertical-align: middle; "
        f'margin-right: 0.3em;"></span>{html.escape(name)}</span>'
        for name, c in colours.items()
    )
    return (
        '<div class="gallery-row">'
        f'<div class="gallery-titles" style="display: grid; {columns} font-weight: bold;">'
        f"{header}</div>{view}"
        f'<div class="gallery-legend" style="text-align: center;">{swatches}</div></div>'
    )


def load_mesh(path: Path, tdim: int) -> tuple[pv.UnstructuredGrid, pv.UnstructuredGrid]:
    """Read a gmsh file and return ``(cells, facets)``.

    ``cells`` holds the ``tdim``-dimensional cells and ``facets`` the ``tdim - 1``
    dimensional ones, with the name of their physical group in the cell array ``"marker"``.
    """
    mesh = meshio.read(path)
    return _grid(mesh, tdim, with_markers=False), _grid(mesh, tdim - 1, with_markers=True)


def build(
    geometry: str,
    folder: Path,
    *,
    cell_type: Literal["tet", "hex"] = "tet",
    case: Literal["ED", "ES"] = "ED",
    mode: int = -1,
    std: float = 1.5,
    clipped: bool = False,
) -> Path:
    """Run ``surf`` (and ``clip`` for a clipped mesh) and ``mesh`` in ``folder``.

    Returns the path of the mesh file. The atlas is downloaded into the default cache the first
    time and reused after that.
    """
    surface.main(folder, geometry=geometry, case=case, mode=mode, std=std)
    if clipped:
        clip.main(folder, case=case)
    mesh.main(folder, case=case, clipped=clipped, cell_type=cell_type)
    return folder / f"{case}{'_clipped' if clipped else ''}.msh"


def show_row(cases: list[tuple[str, dict]]) -> None:
    """Build one mesh per ``(title, build_kwargs)`` case and show them side by side.

    The views are linked, coloured by physical group name (the same name has the same colour
    in every view) and show the mesh edges.
    """
    meshes = []
    previous = logging.root.manager.disable
    # ukb logs progress (and, for extreme shapes, a quality warning); keep it off the page.
    logging.disable(logging.WARNING)
    try:
        for _, kwargs in cases:
            with tempfile.TemporaryDirectory() as tmpdir:
                # gmsh and meshio print progress, blank lines and warnings; keep them off the page.
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    path = build(folder=Path(tmpdir), **kwargs)
                    meshes.append(load_mesh(path, 3))
    finally:
        logging.disable(previous)

    names = sorted({str(n) for _, facets in meshes for n in facets.cell_data["marker"]})
    cmap = matplotlib.colormaps["tab10" if len(names) <= 10 else "tab20"]
    colours = {name: cmap(i % cmap.N)[:3] for i, name in enumerate(names)}

    plotter = pv.Plotter(shape=(1, len(cases)), window_size=(320 * len(cases), 360), border=False)
    for col, (_, facets) in enumerate(meshes):
        plotter.subplot(0, col)
        for name in names:
            part = facets.extract_cells(np.flatnonzero(facets.cell_data["marker"] == name))
            if part.n_cells == 0:
                continue
            plotter.add_mesh(part, color=colours[name], show_edges=True)
    plotter.link_views()
    titles = [title for title, _ in cases]
    view = _embed(plotter, height=360, title=", ".join(titles))
    display(HTML(_row_html(titles, view, colours)))
