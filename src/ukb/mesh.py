from textwrap import dedent
from pathlib import Path
from typing import Any, Callable, Literal
from argparse import ArgumentParser
import json
import shutil
import subprocess
import sys
import logging

from . import surface

logger = logging.getLogger(__name__)

#: The surfaces of the clipped tetrahedral meshes, from ``ukb-atlas clip``, in the order of
#: their physical groups. The LV's are the groups and ids of the clipped hexahedral LV
#: (``hexmesh.CLIPPED_LV_MARKERS``); the BiV numbers its groups in order
CLIPPED_SURFACES = {
    "biv": ["LV_ENDO", "RV_ENDO", "EPI"],
    "lv": ["LV_ENDO", "EPI", "RV_SEPTUM", "SEPTAL_BRIDGE"],
}
CLIPPED_LV_IDS = {"LV_ENDO": 1, "EPI": 2, "RV_SEPTUM": 3, "SEPTAL_BRIDGE": 4, "BASE": 5, "Wall": 6}

# gmsh's 3D Delaunay boundary recovery fails sporadically ("PLC Error"), also for
# input it meshes fine on another attempt, so failed meshing is retried
MAX_ATTEMPTS = 3


def with_retries(create: Callable[[], None]) -> None:
    """Call ``create`` until it succeeds, at most ``MAX_ATTEMPTS`` times."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            create()
            return
        except Exception as e:
            if attempt == MAX_ATTEMPTS:
                raise
            logger.warning(f"Meshing failed ({e}), retrying ({attempt}/{MAX_ATTEMPTS})")


def run_gmsh(target: Callable[..., None], isolate: bool, **kwargs: Any) -> None:
    """Call ``target(**kwargs)``, in a separate Python process if ``isolate`` is true.

    The high order optimizer of gmsh sporadically aborts the whole process
    (with an uncaught C++ exception) instead of raising an error, so meshes of
    higher order are created in a separate process, where an abort becomes an
    error that can be retried. The arguments are passed as JSON, so paths are
    passed as strings.
    """
    if not isolate:
        target(**kwargs)
        return
    code = (
        "import importlib, json, sys; "
        "target = getattr(importlib.import_module(sys.argv[1]), sys.argv[2]); "
        "target(**json.loads(sys.argv[3]))"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            target.__module__,
            target.__name__,
            json.dumps(kwargs, default=str),
        ],
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        error = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"gmsh exited with code {result.returncode}:\n{error}")


def add_parser_arguments(parser: ArgumentParser) -> None:
    """Add parser arguments for mesh generation.

    Parameters
    ----------
    parser : ArgumentParser
        The argument parser to add arguments to.

    """
    parser.add_argument(
        "folder",
        type=Path,
        help="Directory to save the generated meshes.",
    )
    parser.add_argument(
        "--char_length_max",
        type=float,
        default=5.0,
        help="Maximum characteristic length of the mesh elements.",
    )
    parser.add_argument(
        "--char_length_min",
        type=float,
        default=5.0,
        help="Minimum characteristic length of the mesh elements.",
    )
    parser.add_argument(
        "--order",
        type=int,
        default=1,
        help="Order of the mesh elements. The nodes of higher order elements are placed "
        "on the surfaces.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print verbose output.",
    )
    parser.add_argument(
        "-c",
        "--case",
        choices=["ED", "ES", "both"],
        default="ED",
        help="Case to generate surfaces for.",
    )
    parser.add_argument(
        "--clipped",
        action="store_true",
        help="Create a clipped mesh.",
    )
    parser.add_argument(
        "--cell-type",
        dest="cell_type",
        choices=["tet", "hex"],
        default="tet",
        help="Cell type of the mesh: tetrahedra (gmsh) or structured hexahedra (no gmsh "
        "needed; biv and lv geometries, also --clipped).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Hexahedral meshes only: number of layers of cells through the wall (even, "
        "at least 4; default is the number of cells per control face side).",
    )


geo_template = dedent(
    """
 // merge STL files - each one will create a new surface:
{merges}
Coherence Mesh;

Mesh.Optimize = 1;
Mesh.OptimizeNetgen = {netgen};
Mesh.Smoothing = 1;

CreateTopology;

// Create geometry for all curves and surfaces:
CreateGeometry;

// Define the volumes. Since we did not create any new surface, the surface
// tags are the merge positions of the files
{volumes}

{physical}

Mesh.CharacteristicLengthMax = {char_length_max};
Mesh.CharacteristicLengthMin = {char_length_min};
Mesh.ElementOrder = {order};
// Placing the high order nodes on the faceted surfaces can invert elements,
// which the high order optimizer untangles
Mesh.HighOrderOptimize = {high_order_optimize};
// Mesh.CharacteristicLengthFromCurvature = 1;
// Mesh.MinimumElementsPerTwoPi = 20;
// Mesh.AngleToleranceFacetOverlap = 0.04;
// Mesh.MeshSizeFromCurvature = 12;

// OptimizeMesh "Gmsh";
// OptimizeNetgen 1;
// Coherence Mesh;
// Set a threshold for optimizing tetrahedra that have a quality below; default 0.3
// Mesh.OptimizeThreshold = 0.5;
// Mesh.AngleToleranceFacetOverlap = 0.04;

// 3D mesh algorithm (1: Delaunay, 3: Initial mesh only,
// 4: Frontal, 7: MMG3D, 9: R-tree, 10: HXT); Default 1
Mesh.Algorithm3D = 1;
Coherence;
Mesh.MshFileVersion = 2.2;
"""
)


def geo_script(
    files: dict[str, list[Path]],
    volumes: dict[str, list[str]],
    char_length_max: float,
    char_length_min: float,
    netgen: bool = True,
    order: int = 1,
) -> str:
    """Return a gmsh .geo script that meshes the volumes enclosed by ``files``.

    Each merged file becomes one surface whose tag is its (1-based) merge
    position, which is used for the volumes and the physical groups. The
    Netgen optimizer is only enabled if ``netgen`` is true, and the elements
    have order ``order``.
    """
    merges: list[str] = []
    tags: dict[str, list[int]] = {}
    for name, paths in files.items():
        tags[name] = list(range(len(merges) + 1, len(merges) + len(paths) + 1))
        merges.extend(f'Merge "{path.name}";' for path in paths)

    def join(values) -> str:
        return ", ".join(map(str, values))

    geo_volumes: list[str] = []
    physical: list[str] = []
    for i, surfaces in enumerate(volumes.values(), start=1):
        geo_volumes.append(f"Surface Loop({i}) = {{{join(t for s in surfaces for t in tags[s])}}};")
        geo_volumes.append(f"Volume({i}) = {{{i}}};")
    for name, surface_tags in tags.items():
        physical.append(
            f'Physical Surface("{name}", {len(physical) + 1}) = {{{join(surface_tags)}}};'
        )
    for i, name in enumerate(volumes, start=1):
        physical.append(f'Physical Volume("{name}", {len(physical) + 1}) = {{{i}}};')
    return geo_template.format(
        merges="\n".join(merges),
        volumes="\n".join(geo_volumes),
        physical="\n".join(physical),
        char_length_max=char_length_max,
        char_length_min=char_length_min,
        netgen=int(netgen),
        order=order,
        high_order_optimize=int(order > 1),
    )


def find_gmsh() -> tuple[str, str] | None:
    """Return the path of a working gmsh binary and the output of ``gmsh -info``.

    Returns None if there is no gmsh on the PATH or it cannot be run (e.g. the
    launcher script installed by the gmsh wheel on Windows).
    """
    executable = shutil.which("gmsh")
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, "-info"], capture_output=True, text=True)
    except OSError:
        return None
    return executable, result.stdout + result.stderr


def create_mesh_geo(
    folder: Path,
    char_length_max: float,
    char_length_min: float,
    case: Literal["ED", "ES", "both"] = "ED",
    order: int = 1,
) -> None:
    """Create a mesh by writing a .geo file and running the gmsh binary.

    Parameters
    ----------
    folder : Path
        Folder with the surfaces generated by ``ukb-atlas surf``
    char_length_max : float
        Maximum characteristic length of the mesh elements
    char_length_min : float
        Minimum characteristic length of the mesh elements
    case : str
        Case name, by default "ED"
    order : int
        Order of the mesh elements, by default 1
    """
    files, volumes = surface.read_manifest(folder, case)
    geofile = folder / f"{case}.geo"
    logger.debug(f"Writing {geofile}")
    gmsh_binary = find_gmsh()
    if gmsh_binary is None:
        raise RuntimeError(
            "Could not run gmsh. Install the gmsh Python API (pip install gmsh) or the gmsh binary."
        )
    executable, info = gmsh_binary
    # Not all gmsh builds (e.g. some Linux distributions) include Netgen
    netgen = "Netgen" in info
    if not netgen:
        logger.warning("gmsh is built without Netgen, skipping Netgen optimization")
    geofile.write_text(geo_script(files, volumes, char_length_max, char_length_min, netgen, order))

    mshfile = folder / f"{case}.msh"
    logger.debug(f"Create mesh {mshfile} using gmsh")

    def create() -> None:
        result = subprocess.run(
            [executable, geofile.name, "-2", "-3", "-o", mshfile.name],
            cwd=folder,
            capture_output=True,
            text=True,
        )
        logger.debug(result.stdout)
        if result.returncode != 0:
            raise RuntimeError(f"gmsh failed to create {mshfile}:\n{result.stdout}{result.stderr}")

    with_retries(create)
    logger.info(f"Created mesh {mshfile}")


def set_mesh_options(gmsh, char_length_max: float, char_length_min: float, order: int = 1) -> None:
    gmsh.option.setNumber("Mesh.Optimize", 1)
    # Not all gmsh builds (e.g. some Linux distributions) include Netgen
    if "Netgen" in gmsh.option.getString("General.BuildOptions"):
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    else:
        logger.warning("gmsh is built without Netgen, skipping Netgen optimization")
    gmsh.option.setNumber("Mesh.Smoothing", 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", char_length_max)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", char_length_min)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    # Placing the high order nodes on the faceted surfaces can invert elements,
    # which the high order optimizer untangles
    gmsh.option.setNumber("Mesh.HighOrderOptimize", int(order > 1))
    # gmsh 5 writes MSH 4.2 by default, which meshio (and older readers) cannot read;
    # 4.1 is what gmsh 4 wrote, so the files stay the same across gmsh versions
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)


def main(
    folder: Path,
    case: Literal["ED", "ES", "both"] = "ED",
    char_length_max: float = 5.0,
    char_length_min: float = 5.0,
    verbose: bool = False,
    clipped: bool = False,
    order: int = 1,
    cell_type: Literal["tet", "hex"] = "tet",
    layers: int | None = None,
) -> None:
    """Create a gmsh mesh file from the surface mesh representation.

    The surfaces listed for ``case`` in the manifest written by ``ukb-atlas surf``
    are merged, and each becomes a physical surface with the same name. The
    enclosed volume is the physical volume "Wall".

    Parameters
    ----------
    folder : Path
        Path to the output folder
    case : str
        Case name, by default "ED"
    char_length_max : float
        Maximum characteristic length of the mesh elements, by default 5.0
    char_length_min : float
        Minimum characteristic length of the mesh elements, by default 5.0
    verbose : bool, optional
        Print verbose output, by default False
    clipped : bool, optional
        Create a clipped mesh, by default False
    order : int, optional
        Order of the mesh elements, by default 1
    cell_type : str, optional
        ``"tet"`` for a tetrahedral mesh made with gmsh, or ``"hex"`` for a structured
        hexahedral mesh (see ``ukb.hexmesh``), by default "tet"
    layers : int, optional
        Hexahedral meshes only: layers of cells through the wall, by default the
        number of cells per control face side
    """
    if cell_type == "hex":
        if (char_length_max, char_length_min) != (5.0, 5.0):
            logger.info("--char_length_max and --char_length_min are ignored for hexahedra")
        if clipped and case == "both":
            raise ValueError("The clipped surfaces are for a single case; use --case ED or ES")
        cases = ("ED", "ES") if case == "both" else (case,)
        from . import hexmesh  # no gmsh; pyvista only for --clipped

        create = hexmesh.create_clipped_hex_mesh if clipped else hexmesh.create_hex_mesh
        for hex_case in cases:
            path = create(folder, hex_case, layers, order)
            logger.info(f"Created mesh {path}")
        return
    if cell_type != "tet":
        raise ValueError(f"Unknown cell type {cell_type!r}, expected 'tet' or 'hex'")
    if layers is not None:
        raise ValueError("--layers applies to --cell-type hex only")
    if case == "both":
        if clipped:
            raise ValueError("The clipped surfaces are for a single case; use --case ED or ES")
        for c in ("ED", "ES"):
            main(folder, c, char_length_max, char_length_min, verbose, clipped, order)
        return
    if clipped:
        files, _ = surface.read_manifest(folder, case)
        if "LV_ENDO" not in files or "EPI" not in files:
            raise ValueError(
                "Clipped tetrahedral meshes are supported for the biv and lv geometries"
            )
        return create_clipped_mesh(
            folder=folder,
            case=case,
            char_length_max=char_length_max,
            char_length_min=char_length_min,
            order=order,
            geometry="biv" if "RV_ENDO" in files else "lv",
        )
    files, volumes = surface.read_manifest(folder, case)
    logger.info(f"Creating mesh for {case} with {char_length_max=}, {char_length_min=}, {order=}")
    try:
        import gmsh  # noqa: F401

    except ImportError:
        logger.warning("gmsh python API not installed. Try subprocess.")
        return create_mesh_geo(folder, char_length_max, char_length_min, case, order)

    with_retries(
        lambda: run_gmsh(
            generate_mesh,
            isolate=order > 1,
            folder=folder,
            case=case,
            files=files,
            volumes=volumes,
            char_length_max=char_length_max,
            char_length_min=char_length_min,
            verbose=verbose,
            order=order,
        )
    )
    logger.info(f"Created mesh {folder}/{case}.msh")


def create_clipped_mesh(
    folder: Path,
    case: Literal["ED", "ES", "both"] = "ED",
    char_length_max: float = 5.0,
    char_length_min: float = 5.0,
    verbose: bool = False,
    order: int = 1,
    geometry: Literal["biv", "lv"] = "biv",
) -> None:
    """Create a gmsh mesh from the clipped surfaces written by ``ukb-atlas clip``.

    Parameters
    ----------
    folder : Path
        Path to the output folder
    case : str
        Case name
    char_length_max : float
        Maximum characteristic length of the mesh elements
    char_length_min : float
        Minimum characteristic length of the mesh elements
    verbose : bool, optional
        Print verbose output, by default False
    order : int, optional
        Order of the mesh elements, by default 1
    geometry : str, optional
        "biv" or "lv": which clipped surfaces (:data:`CLIPPED_SURFACES`), by default "biv"
    """
    from .clip import CLIPPED_FILES

    missing = [
        CLIPPED_FILES[name]
        for name in CLIPPED_SURFACES[geometry]
        if not (Path(folder) / CLIPPED_FILES[name]).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"The clipped {geometry} mesh needs {', '.join(missing)} in {folder}: run "
            "`ukb-atlas clip` (again, if it was run by an older ukb-atlas)"
        )
    logger.info(
        f"Creating clipped mesh for {case} with {char_length_max=}, {char_length_min=}, {order=}"
    )
    with_retries(
        lambda: run_gmsh(
            generate_clipped_mesh,
            isolate=order > 1,
            folder=folder,
            case=case,
            char_length_max=char_length_max,
            char_length_min=char_length_min,
            verbose=verbose,
            order=order,
            surfaces=[[name, CLIPPED_FILES[name]] for name in CLIPPED_SURFACES[geometry]],
            ids=CLIPPED_LV_IDS if geometry == "lv" else None,
        )
    )
    logger.info(f"Created mesh {(folder / f'{case}_clipped').with_suffix('.msh')}")


def generate_mesh(
    folder: Path | str,
    case: str,
    files: dict[str, list[Path]] | dict[str, list[str]],
    volumes: dict[str, list[str]],
    char_length_max: float,
    char_length_min: float,
    verbose: bool,
    order: int,
) -> None:
    """Mesh the volumes enclosed by ``files`` with gmsh and write ``folder/case.msh``."""
    import gmsh

    gmsh.initialize()
    try:
        if not verbose:
            gmsh.option.setNumber("General.Verbosity", 0)

        # Merge all surfaces, recording which surface entities each file created
        tags: dict[str, list[int]] = {}
        for name, paths in files.items():
            before = set(gmsh.model.getEntities(2))
            for path in paths:
                gmsh.merge(str(path))
            tags[name] = sorted(tag for _, tag in set(gmsh.model.getEntities(2)) - before)

        num_surfaces = len(gmsh.model.getEntities(2))
        gmsh.model.mesh.removeDuplicateNodes()
        gmsh.model.mesh.create_topology()
        gmsh.model.mesh.create_geometry()
        surfaces = gmsh.model.getEntities(2)
        if len(surfaces) != num_surfaces:
            raise RuntimeError(
                "gmsh changed the surfaces while merging; physical groups would be wrong"
            )

        # One volume per declared volume; volumes sharing a surface (e.g. the wall
        # and a cavity sharing the endocardium) give a conforming mesh
        volume_tags = {}
        for name, volume_surfaces in volumes.items():
            loop = gmsh.model.geo.addSurfaceLoop([t for s in volume_surfaces for t in tags[s]])
            volume_tags[name] = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()

        for name, surface_tags in tags.items():
            p = gmsh.model.addPhysicalGroup(2, surface_tags)
            gmsh.model.setPhysicalName(2, p, name)

        for name, volume_tag in volume_tags.items():
            p = gmsh.model.addPhysicalGroup(3, [volume_tag])
            gmsh.model.setPhysicalName(3, p, name)

        set_mesh_options(gmsh, char_length_max, char_length_min, order)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(3)
        gmsh.write(f"{folder}/{case}.msh")
    finally:
        gmsh.finalize()


def generate_clipped_mesh(
    folder: Path | str,
    case: str,
    char_length_max: float,
    char_length_min: float,
    verbose: bool,
    order: int,
    surfaces: list[list[str]] | None = None,
    ids: dict[str, int] | None = None,
) -> None:
    """Mesh the volume enclosed by the clipped surfaces with gmsh and write the mesh.

    ``surfaces`` lists ``[name, file]`` (by default the BiV's); ``ids`` gives the id of each
    physical group (by default gmsh numbers them in order)."""
    import gmsh

    gmsh.initialize()
    try:
        if not verbose:
            gmsh.option.setNumber("General.Verbosity", 0)

        # Merge all surfaces
        tags: dict[str, list[int]] = {}
        if surfaces is None:
            surfaces = [
                ["LV_ENDO", "lv_clipped.ply"],
                ["RV_ENDO", "rv_clipped.ply"],
                ["EPI", "epi_clipped.ply"],
            ]
        for name, filename in surfaces:
            before = set(gmsh.model.getEntities(2))
            gmsh.merge(f"{folder}/{filename}")
            tags[name] = sorted(tag for _, tag in set(gmsh.model.getEntities(2)) - before)

        gmsh.model.mesh.removeDuplicateNodes()
        gmsh.model.mesh.create_topology()
        gmsh.model.mesh.create_geometry()

        # Close the base with a plane surface bounded by the cut curves: the curves on one
        # surface only (the others are seams between surfaces, e.g. the LV's EPI and RV_SEPTUM)
        curves = [
            c for _, c in gmsh.model.getEntities(1) if len(gmsh.model.getAdjacencies(1, c)[0]) == 1
        ]
        base_ring = gmsh.model.geo.addCurveLoop(curves)
        tags["BASE"] = [gmsh.model.geo.addPlaneSurface([base_ring])]
        gmsh.model.geo.synchronize()

        surfaces = gmsh.model.getEntities(2)
        loop = gmsh.model.geo.addSurfaceLoop([s[1] for s in surfaces])
        vol = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()

        for name, surface_tags in tags.items():
            p = gmsh.model.addPhysicalGroup(2, surface_tags, tag=(ids or {}).get(name, -1))
            gmsh.model.setPhysicalName(2, p, name)

        p = gmsh.model.addPhysicalGroup(3, [vol], tag=(ids or {}).get("Wall", -1))
        gmsh.model.setPhysicalName(3, p, "Wall")

        set_mesh_options(gmsh, char_length_max, char_length_min, order)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(3)
        outfile = (Path(folder) / f"{case}_clipped").with_suffix(".msh")
        gmsh.write(str(outfile))
    finally:
        gmsh.finalize()
