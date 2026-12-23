# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`ukb-atlas` turns the UK Biobank biventricular PCA atlas (https://www.cardiacatlas.org/biventricular-modes/)
into STL surfaces, labelled point clouds, and gmsh volume meshes. The Python package lives in
`src/ukb` and installs a single console script, `ukb-atlas` (entry point `ukb.cli:main`).

## Commands

```bash
python -m pip install -e ".[test,dev]"   # dev install (test extra pulls in pyvista + gmsh)
pre-commit install                        # ruff (lint+format) and mypy run on commit

python -m pytest                          # full test suite
python -m pytest tests/test_ukb.py::test_generate_mesh -v          # single test
python -m pytest "tests/test_ukb.py::test_pointcloud[.tsv-both]"   # single parametrized case
python -m pytest --cov=ukb --cov-report term-missing               # as CI runs it

pre-commit run --all                      # lint/format/typecheck everything
mypy                                      # config in pyproject: files = src/ukb, tests

jupyter-book build -W --keep-going .      # docs (needs the `docs` extra; ToC in _toc.yml)
bump-my-version bump patch                # version lives only in pyproject.toml; commits + tags
```

Tests download the real ~30 MB atlas once per session via the `atlas_path` session fixture, so the
first run needs network access. `UKB_CACHE_DIR` (default `~/.ukb`) controls where the atlas is cached.
CI (`.github/workflows/main.yml`) installs only the `test` extra and, on Ubuntu, the system `gmsh`
binary and `libgl1-mesa-dev` (needed by pyvista).

## Architecture

The pipeline is strictly file-based — each CLI subcommand reads what the previous one wrote into a
shared `folder`, so stages can be run and re-run independently:

```
atlas.py  →  surface.py   →  clip.py      →  mesh.py
(PCA h5)     *_ED.stl +      *_clipped.ply    ED.msh / ED_clipped.msh
             surfaces.json
             pointcloud.py → ED_pointcloud.tsv
```

- **`atlas.py`** — downloads the atlas from the `atlas-data` GitHub release of this repo (the
  cardiacatlas.org links are broken), streaming to a `.part` file and checking it against the
  SHA-256 in `ATLAS_FILES` before moving it into the cache — replacing a release asset means
  updating that hash. It then reconstructs coordinates from the PCA decomposition in `compute_S`:
  mean `MU`, or `MU + std*sqrt(LATENT[mode])*COEFF[mode]`, or a full score vector.
  It handles two on-disk layouts: the UKB `.h5` (`COEFF` is `(modes, N)`) and the Burns
  `.mat` (`COEFF` is `(N, modes)`, loaded through `scipy.io.loadmat`, nested under `pca200`) —
  `compute_S` distinguishes them by comparing `COEFF.shape[0]` against `LATENT.size`. The returned
  `Points` NamedTuple splits the flat vector in half: first half ED, second half ES. Both arrays
  have all 5810 template nodes. `--all` (the all-subjects UKB atlas) deliberately raises
  `NotImplementedError` (`atlas.ALL_NOT_SUPPORTED`): it is a 5352-node subset of the template with
  the aortic/pulmonary outflow tracts removed, and supporting it is not planned.
- **`template.py`** — the geometry definition. The triangulation and per-triangle region labels
  come from the biv-me template files vendored verbatim in `src/ukb/data/biv-me/` (Apache-2.0,
  provenance in the README there; excluded from pre-commit so they stay byte-identical).
  `load_template()` (cached) validates the files and returns a `Template`: `faces`, `regions`
  (region name → face rows; `LV_ENDO, RV_SEPTUM, RV_FREEWALL, LV_EPI, RV_EPI`, valve rims
  `MV/AV/TV/PV`, valve caps `*_CAP` fanned to the valve centre nodes, and `SEPTAL_BRIDGE` joining
  the RV insertion line to the LV/RV epicardial seam), plus `rings`, `centres`, `insertion`,
  `epi_seam`. `extract(points, regions)` returns one compacted triangle mesh.
- **`surface.py`** — a *recipe* (`Recipe(surfaces, volumes)` in `RECIPES`: `biv`, `biv-closed`,
  `lv`, `lv-closed`, selected with `surf --geometry`) maps each mesh surface name to template
  regions and each volume name to the surfaces enclosing it (closed variants add valve caps and
  `LV_CAVITY`/`RV_CAVITY`). `surf` writes one STL per region (`{REGION}_{case}.stl`) and a `surfaces.json` manifest
  mapping surface name → files per case, plus the volumes; `read_manifest` returns
  `(files, volumes)` and is how later stages find them. Geometries with an RV also get
  `landmarks_{case}.json` (`template.landmarks`: the ordered RV insertion loop, the RV free-wall and
  septum nodes, the valve centres), listed under `"landmarks"` in the manifest. Regions are
  kept in separate files on purpose: gmsh fails to mesh the volume when the RV septum and free wall
  are one surface. New geometries (LV-only, closed valves) should be new recipes.
- **`smooth.py`** — `surf --refine N`. The template subdivides the 354 faces of the biv-me
  control mesh (wall surfaces only) into 4 x 4 quads; `etVertexElementNum.txt`/`etVertexXi.txt`
  give each node's element and xi, so `face_grids(points)` assembles the 5 x 5 node grid of each
  face (boundary nodes are stored with one face only, so they are matched geometrically and
  validated against the template triangles). `refine` splits every triangle into four, placing new
  nodes on a per-face tensor-product cubic spline through the atlas nodes (C0 across faces, exact
  at the nodes); rims, caps and the septal bridge get edge midpoints. Original nodes keep their
  indices. Fitting biv-me's own control points does not work: the UKB atlas is not in the span of
  biv-me's basis (errors up to ~10 mm on the RV epicardium).
- **`pointcloud.py`** — labels every node by template region with the fixed integer mapping
  `LABELS` (first entry wins for shared nodes) and writes TSV/CSV.
- **`clip.py` / `mesh.py`** — clip merges each surface's files, cuts the outflow tracts with a
  pyvista plane (hard-coded default origin/normal); mesh merges the manifest's files in gmsh, builds
  one gmsh volume per manifest volume (conforming where they share surfaces), and names
  physical groups after the manifest. `clip` supports biv and lv (for lv: `lv_clipped.ply`,
  and `epi_clipped.ply`, `rv_septum_clipped.ply`, `septal_bridge_clipped.ply` for the outer wall's
  regions; `clip.CLIPPED_FILES`) and saves its plane in `clip.json` (`clip.read_plane`). Clipped
  tets (`generate_clipped_mesh`) take the geometry's files from `mesh.CLIPPED_SURFACES`; the LV
  gets the clipped hex LV's group ids (`mesh.CLIPPED_LV_IDS` = `hexmesh.CLIPPED_LV_MARKERS`), the
  BiV gmsh's numbering. The clipped path adds a `BASE` plane surface bounded by the cut curves
  (curves on one surface only; the others are seams between regions). Mesh paths always `gmsh.finalize()` — a leaked gmsh session corrupts later meshes in the same process (e.g. in tests).
  For `--order > 1` the gmsh work (`generate_mesh`/`generate_clipped_mesh`) runs in a separate
  `python -c` process via `run_gmsh` (args as JSON, so paths arrive as strings): gmsh's high
  order optimizer sporadically aborts the process with an uncaught C++ exception, which this turns
  into a retryable error. Order 1 stays in-process (tests patch gmsh there).
- **`hextopology.py` → `hexgrid.py` → `hexmesh.py`** — `mesh --cell-type hex` (no gmsh/pyvista, so
  `mesh.main` branches to it before anything gmsh-related). Input is `{case}_nodes.npy` (atlas
  nodes saved by `surf`, listed under `"nodes"` in the manifest; `surface.read_hex_inputs`
  raises `FileNotFoundError` for older folders). `hextopology` defines the blocks: one per
  wall-spanning control element of the biv-me template, plus the junction under the RV_EPI strip
  (a ring of cross-sections ABCD split along the diagonal AC into triangles, each three quad
  patches). `hexgrid` evaluates the node grid of each block on the `smooth` face splines, linear
  through the wall. `hexmesh.build` assembles them with core's `structured.assemble`, and
  `create_hex_mesh` writes `{case}.msh` with `write_msh` only after the quality gate. Roles →
  groups: `hexmesh.ROLES` maps block faces to the physical names (same names/ids as the tet mesh
  of the geometry); only `biv` and `lv` are supported. In `biv` the junction cross-sections are
  smoothed and untangled (AC bends); `lv` keeps AC straight so `SEPTAL_BRIDGE` is the template's.
  The gate raises on any non-positive scaled Jacobian (corners; Gauss points for order 2) and warns
  below `WARN_SCALED_JACOBIAN` = 0.03. `--layers` is validated by `build`.
- **`meridian.py` → `hexmesh.build_clipped_lv`** — `mesh --clipped --cell-type hex`, lv only
  (needs pyvista, not gmsh). Does not reuse the atlas hex blocks (the plane is not aligned with
  them): `meridian.clipped_lv` clips the refined LV endocardium and outer wall (cell data `region`)
  and raises if the plane passes through the valves (rim off the plane) or leaves no single cup;
  `MeridianSurface` parametrises each cup by `(t, theta)` from half-plane slices through a long
  axis shared by both (walked by connectivity; raises if not star-shaped). Core's
  `structured.lv_surface_blocks` lays its LV layout (4 wall blocks + O-grid cap) on the two maps;
  `EPI` faces are split by nearest region. Groups: `hexmesh.CLIPPED_LV_MARKERS`. Writes
  `{case}_clipped.msh` after the same quality gate.
- **`meridian.clipped_biv` + `raycast` → `hexmesh.build_clipped_biv`** — `mesh --clipped
  --cell-type hex` on biv. The base is `hexmesh.BIV_HEX_BASE_OFFSET` (10 mm) below `clip.json`'s
  plane: near the base the RV wall leaves the septum along the LV normal, which core's layout
  cannot mesh. Core's `structured.biv_surface_blocks` (>= 2.3) gets the LV endo/outer
  `MeridianSurface` maps, the two edges from `meridian.region_edge` (RV_SEPTUM/SEPTAL_BRIDGE =
  RV insertion, SEPTAL_BRIDGE/LV_EPI = epicardial seam), and the RV free wall / RV epi as ray
  casts (`raycast.ray_surface`: vtkStaticCellLocator, nearest crossing, intersected in double
  precision so shared nodes merge; targets clipped `meridian.RAY_MARGIN` above the plane so rays
  in the base plane hit), with `base_turn=0.5` and rays bent toward the RV epicardium within
  `BEND_DISTANCE` of the insertion. Order 2 straightens the few cells that fold
  (`_straighten_inverted`: warns; raises past `MAX_STRAIGHTEN` cell sizes); the free-wall casts
  graze up to `FREE_WALL_GRAZE` (2 mm), for the order 2 rays at the insertion's ends. Groups: `hexmesh.CLIPPED_BIV_MARKERS` (the clipped tet mesh's).

### Node numbering

All indices are raw atlas node indices (0–5809); nothing is deleted or shifted. The four valve
centres (MV 5630, AV 5655, TV 5696, PV 5729) are only used by the cap regions.

### CLI convention

Subcommand names differ from module names: `surf` → `surface.py`, `points` → `pointcloud.py`
(`clip` and `mesh` match).

`cli.py` owns only the subparser wiring. Each of `surface`, `clip`, `mesh`, `pointcloud` exposes
`add_parser_arguments(parser)` and `main(**kwargs)`; `dispatch` parses argv into a dict, pops
`command` and `verbose`, and splats the rest into the module's `main`. So **argparse dest names must
match the `main` signature exactly** — adding a flag without the matching keyword raises a TypeError
at runtime. Add a new subcommand by writing that pair and registering it in `get_parser`/`dispatch`.

`surface.main` and `pointcloud.main` both dump their resolved arguments to `folder/parameters.json`
for provenance; keep that in sync when adding options.

### Optional dependencies

`pyvista` and `gmsh` are optional extras, imported lazily inside functions. `clip.main` logs a
warning and returns if pyvista is missing; `mesh.main` falls back to writing a `.geo` file and
shelling out to the `gmsh` binary (`create_mesh_geo`), while the clipped path re-raises. Preserve
this lazy-import pattern — importing either at module scope breaks installs without the extras.

## Conventions

- ruff: line length 100, target py311, rules `E`/`F`. Python floor is 3.11; use
  `from __future__ import annotations`.
- numpydoc-style docstrings; module-level `logger = logging.getLogger(__name__)` for all user output.
