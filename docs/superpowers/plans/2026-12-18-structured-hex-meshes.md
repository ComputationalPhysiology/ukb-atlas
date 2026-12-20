# Structured hexahedral UKB meshes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ukb-atlas mesh FOLDER --cell-type hex` writes a conforming, all-hexahedral `{case}.msh` for the `biv` and `lv` geometries, without gmsh.

**Architecture:**
- Each of the 167 wall-spanning control elements of the biv-me template becomes one block of hexahedra. Its node grid is evaluated on `smooth`'s per-face splines and is linear through the wall.
- The junction under the RV_EPI strip is a closed ring of 20 stations. At each station the cross-section ABCD is split along the diagonal AC into triangles ABC and ACD, each three quad patches, swept along the ring as blocks.
- cardiac-geometries-core's `assemble` merges the blocks into a `Mesh`, and its `write_msh` writes the file.
- Task 1 makes core's assembler and two quality checks public; it ships with the `mesh_backend` rename as core 2.1.0.

**Tech Stack:** Python ≥ 3.11, numpy, scipy, meshio (tests), cardiac-geometries-core ≥ 2.1 (`structured` package), pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-structured-hex-meshes-design.md` (ukb-atlas)

## Global Constraints

- **Repositories:**
  - Task 1 runs in the core worktree `/home/shared/third_party/.worktrees/core-mesh-backend`, on branch `feat/mesh-backend`.
  - Tasks 2–6 run in `/home/shared/third_party/ukb-atlas`, on branch `feat/structured-hex`.
  - Commit after each task. Never push: Henrik confirms every push.
- **Environment:**
  - Neither `/dolfinx-env` install is usable as-is: ukb-atlas is a stale non-editable copy, and core is an editable install of a stale checkout. Always run with an explicit `PYTHONPATH`:
    - core: `cd /home/shared/third_party/.worktrees/core-mesh-backend && PYTHONPATH=$PWD/src:$PYTHONPATH /dolfinx-env/bin/python -m pytest tests -q`
    - ukb: `cd /home/shared/third_party/ukb-atlas && PYTHONPATH=$PWD/src:/home/shared/third_party/.worktrees/core-mesh-backend/src:$PYTHONPATH /dolfinx-env/bin/python -m pytest -q`
  - Never apt-install anything that pulls in OpenMPI.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Style:**
  - ukb: `from __future__ import annotations`, ruff (line 100, E/F), numpydoc docstrings, `logger = logging.getLogger(__name__)`. `pre-commit run --all` must pass before each commit.
  - core: its own pre-commit config (py310 target).
- **Dependency:** `cardiac-geometries-core>=2.1` (numpy-only). The hex path imports neither gmsh nor pyvista.
- **The tetrahedral path is unchanged** and stays the default (`cell_type="tet"`).
- **Physical groups** have the same names and ids as the tet mesh of the same geometry: surfaces get tags 1..k in `surface.RECIPES[geometry].surfaces` order, and the volume `Wall` gets k + 1. For biv: `LV_ENDO 1, RV_ENDO 2, EPI 3, MV 4, AV 5, TV 6, PV 7, Wall 8`.
- **Resolution:**
  - In-plane cells per control-face side: n = 4·2^refine.
  - Layers through the wall: L, default n. L must be even with 3L ≥ n + 4; otherwise a `ValueError` names the smallest valid L (4, 4, 8, 12 for refine 0–3).
  - Orders 1 and 2 only.
- **Quality gate:**
  - Any non-positive corner scaled Jacobian, or (order 2) any non-positive Jacobian determinant at the Gauss points, raises `ValueError` naming the shape, the case and the position. No file is written.
  - Log the minimum and the 1st percentile of the scaled Jacobian, and warn below 0.1.
- **Scope:**
  - Hex supports the `biv` and `lv` geometries.
  - `--clipped` and the closed geometries (`biv-closed`, `lv-closed`) raise a clear `ValueError`.

## Review Focus

1. **The ES case.** ES walls are thicker and the cavities smaller. Expect the same validity as ED (Task 5: an ES build).
2. **A folder re-surfed at a different `--refine`.** A stale node file or manifest entry from the earlier run must not be mixed in. Expect only the new run's cases to be listed (Task 2).
3. **`--layers` given with `--cell-type tet`.** Expect a clear error, not silently ignoring the option (Task 6).
4. **Extreme shapes beyond the modes the spec lists.** Mode 9 at ±3 std was in the spike. Expect it to build (Task 5 includes it).
5. **A folder surfed with `-g lv`.** Expect `mesh --cell-type hex` to produce the lv groups (`RV_SEPTUM`, `SEPTAL_BRIDGE`, no TV/PV) with the tet mesh's ids (Task 6 compares against the tet `field_data`).

## Facts the tasks rely on (from the spike, verified on the mean shape)

- **Control faces:** `smooth.face_grids(points)` gives 354 face grids (5 × 5 nodes).
  - A face's control element is `etVertexElementNum[grid[2, 2]]`, and its side is `etVertexXi[grid[2, 2], 2]` (0 = inner, 1 = outer).
  - There are 187 elements.
- **Wall elements:** 167 have two faces, and each pairs grid node (i, j) of the inner face with node (i, j) of the outer face. By the majority template region of the interior nodes (inner, outer):
  - 44 septum: (LV_ENDO, RV_SEPTUM)
  - 52 lv: (LV_ENDO, LV_EPI)
  - 71 rv: (RV_FREEWALL, RV_EPI)
- **Strip elements:** 20 have one face, on RV_EPI.
- **Element sides:** a side of a wall element is grid side `i0`, `i4`, `j0` or `j4` of both its faces.
  - A side is a **valve** side if all 10 of its nodes (inner edge and outer edge) are nodes of that valve's rim region.
  - It is **interior** if another wall element has the same inner-edge and outer-edge node sets.
  - Otherwise it is a **junction** side.
  - Census: lv {junction 20, MV 12, AV 6}; rv {junction 20, TV 10, PV 8}; septum {junction 20}.
- **Stations:** each strip face has two long sides, which share all 5 nodes with:
  - the outer face side of exactly one lv element (the A line), and
  - the outer face side of exactly one rv element (the D line).

  The same lv element's inner side (B line) equals the inner side of exactly one septum element. That septum element's outer side (C line) equals the inner side of the same rv element. The strip's other two sides are shared with neighbouring strip faces, so the 20 stations form one closed ring.
- **The ring and the bridge:** the A lines together are exactly `tpl.epi_seam` (80 nodes), and the C lines together are exactly `tpl.insertion` (80 nodes).
- **Triangle split:** take a triangle XYZ with a, b, c cells on sides XY, YZ, ZX. It splits into three quad patches around an interior point P:
  - Let α = (a + b − c)/2, β = (b + c − a)/2 and γ = (a − b + c)/2.
  - Split XY at α cells from X, YZ at β cells from Y, and ZX at γ cells from Z.
  - The patches are X: α × β, Y: β × γ and Z: γ × α.
  - This needs a + b + c even and α, β, γ ≥ 1.
- **Junction triangles:** ABC has (a, b, c) = (L, L, m) with X = A, Y = B, Z = C. ACD has (m, L, n) with X = A, Y = C, Z = D. The diagonal count m is the even number in [max(2, n − L + 2, L − n + 2), min(2L − 2, L + n − 2)] closest to L.
  - This corrects the spec's bounds, which omitted L − n + 2 and L + n − 2. Those two matter when L > n.
  - It is feasible exactly when L is even and 3L ≥ n + 4.
- **Cell counts:** 167·n²·L + 20·n·(cells(ABC) + cells(ACD)). Checked values:
  - biv refine 0, L 4: 12608. lv: 7104.
  - biv refine 0, L 6 (m 6): 19792.
  - biv refine 1, L 4 (m 6): 48832.
  - biv refine 1, L 8: 100864.

---

### Task 1: Public assembler and quality checks in cardiac-geometries-core

**Files:**
- Modify: `src/cardiac_geometries_core/structured/quality.py`, `src/cardiac_geometries_core/structured/__init__.py`, `README.md` (one sentence in the structured-meshes paragraph)
- Modify: `tests/structured/_helpers.py`, `tests/structured/test_cylinder.py`, `tests/structured/test_lv.py`, `tests/structured/test_lv2d.py`, `tests/structured/test_cylinder_profiles.py` (use the public functions; delete the moved helpers)
- Test: `tests/structured/test_quality.py` (new)

**Interfaces:**
- Produces, in `cardiac_geometries_core.structured.quality`:
  - `facet_normals(points: np.ndarray, corners: np.ndarray) -> np.ndarray`, moved from `_helpers.py` unchanged.
  - `check_facets_outward(mesh: Mesh) -> None`. It applies the rule of `_helpers.assert_facets_outward` and raises `ValueError(f"{group}: {k} of {total} facets point into the mesh")` for the first bad group. It raises `ValueError` if the mesh has no facet groups.
  - `jacobian_determinants(mesh: Mesh, points_per_axis: int = 4) -> tuple[np.ndarray, np.ndarray]` returns the determinant of the isoparametric map at each Gauss point of each cell, shape `(cells, q)`, and the weights, shape `(q,)`. The weights are scaled so that `(det * w).sum()` is the mesh's volume (area in 2D).
    - Cells: hexahedron, tetrahedron (Duffy-collapsed cube), quadrilateral and triangle (xy-plane), each order 1 and 2.
    - Move the code from `test_cylinder.quadrature_volume` and its gradient helpers, and from `test_lv2d.smallest_jacobian` and `gradients`.
- Produces, exported from `cardiac_geometries_core.structured` (add to `__all__`): `Block`, `assemble`, `check_conforming`, `check_facets_outward`, `corner_scaled_jacobians`, `jacobian_determinants`, `scaled_jacobians`.

- [ ] **Step 1: Write the failing tests** in `tests/structured/test_quality.py`:

```python
from cardiac_geometries_core import structured
from cardiac_geometries_core.structured import check_facets_outward, jacobian_determinants

@pytest.mark.parametrize("order", [1, 2])
def test_jacobian_determinants_give_the_slab_volume(order):
    mesh = structured.slab(lx=2.0, ly=3.0, lz=0.5, dx=0.5, cell_type="hexahedron", order=order)
    det, w = jacobian_determinants(mesh)
    assert det.shape == (len(mesh.cells), len(w)) and det.min() > 0
    assert (det * w).sum() == pytest.approx(3.0)

def test_jacobian_determinants_tetrahedra_volume():
    mesh = structured.slab(lx=2.0, ly=3.0, lz=0.5, dx=0.5, cell_type="tetrahedron", order=2)
    det, w = jacobian_determinants(mesh)
    assert (det * w).sum() == pytest.approx(3.0)

def test_inverted_hexahedron_has_negative_determinant():
    mesh = structured.slab(lx=1.0, ly=1.0, lz=1.0, dx=1.0, cell_type="hexahedron")
    flipped = dataclasses.replace(mesh, cells=mesh.cells[:, [4, 5, 6, 7, 0, 1, 2, 3]])
    assert jacobian_determinants(flipped)[0].max() < 0

def test_check_facets_outward_passes_and_names_a_reversed_group():
    mesh = structured.slab(lx=1.0, ly=1.0, lz=1.0, dx=0.5, cell_type="hexahedron")
    check_facets_outward(mesh)
    i, g = next((i, g) for i, g in enumerate(mesh.groups) if g.dim == 2)
    bad = dataclasses.replace(g, entities=g.entities[:, [0, 3, 2, 1]])
    broken = dataclasses.replace(mesh, groups=mesh.groups[:i] + (bad,) + mesh.groups[i + 1:])
    with pytest.raises(ValueError, match=f"{g.name}: {len(g.entities)} of {len(g.entities)}"):
        check_facets_outward(broken)

def test_public_exports():
    for name in ["Block", "assemble", "check_conforming", "check_facets_outward",
                 "corner_scaled_jacobians", "jacobian_determinants", "scaled_jacobians"]:
        assert name in structured.__all__ and hasattr(structured, name)
```

Use slab keyword names as `structured.slab` defines them; adjust only the spelling, not the values. Add a 2D case: `lv_ellipsoid_2D(cell_type="quadrilateral", order=2)` gives a positive minimum determinant.

- [ ] **Step 2: Run them and see them fail.**
  - Run: `PYTHONPATH=$PWD/src:$PYTHONPATH /dolfinx-env/bin/python -m pytest tests/structured/test_quality.py -q`
  - Expected: ImportError for `check_facets_outward`.
- [ ] **Step 3: Implement the functions** above, export them, and switch the existing tests to the public functions:
  - `assert_facets_outward(mesh)` becomes a call to `check_facets_outward`.
  - `quadrature_volume` and `smallest_jacobian` become `jacobian_determinants`.
  - Add one README sentence saying these are public for downstream mesh builders.
- [ ] **Step 4: Run the full core suite.**
  - Run: `PYTHONPATH=$PWD/src:$PYTHONPATH /dolfinx-env/bin/python -m pytest tests -q`
  - Expected: no failures, at least 542 + the new tests passed.
  - Then run `pre-commit run --all`: clean.
- [ ] **Step 5: Commit** on `feat/mesh-backend` ("Make the block assembler and the facet and Jacobian checks public"). Append a section on the new public API to `/tmp/claude-0/s/044043313186/scratchpad/pr-mesh-backend.md`.

### Task 2: `surf` saves the atlas nodes; `read_hex_inputs`

**Files:**
- Modify: `src/ukb/surface.py`
- Test: `tests/test_surface.py`

**Interfaces:**
- Produces:
  - `surface.main` saves each case's unrefined atlas points (5810 × 3) with `np.save` to `folder / f"{case}_nodes.npy"`.
  - `write_manifest(folder, geometry, volumes, files, refine: int = 0, nodes: dict[str, str] | None = None)`:
    - It writes the top-level keys `"refine"` and `"nodes"` (case → file name).
    - It keeps an earlier run's cases and nodes only if both the geometry and the refine level match.
    - `read_manifest` is unchanged.
  - `class HexInputs(NamedTuple): points: np.ndarray; geometry: str; refine: int`
  - `read_hex_inputs(folder: Path, case: str) -> HexInputs`:
    - If the case is missing, raise the same `FileNotFoundError` as `read_manifest`.
    - If the manifest has no `"nodes"` entry for the case, or the file is missing, raise `FileNotFoundError` with a message containing ``"rerun `ukb-atlas surf`"``.

- [ ] **Step 1: Write the failing tests** (use the `atlas_path` fixture from `conftest.py`):
  - `test_surf_writes_nodes`: surf ED with `--refine 1`.
    - `np.load(folder/"ED_nodes.npy")` equals `atlas.generate_points(atlas_path, mode=-1).ED`.
    - The manifest has `refine == 1` and `nodes == {"ED": "ED_nodes.npy"}`.
    - `read_hex_inputs(folder, "ED")` returns those points, `"biv"` and `1`.
  - `test_resurf_other_refine_drops_old_cases`: surf ED with refine 1, then surf ES with refine 0 into the same folder. The manifest's cases and nodes are only `{"ES"}`, and `read_hex_inputs(folder, "ED")` raises `FileNotFoundError`.
  - `test_read_hex_inputs_old_folder`: delete `"nodes"` from the manifest. `read_hex_inputs` raises a `FileNotFoundError` whose message matches ``"rerun `ukb-atlas surf`"``.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `PYTHONPATH=… pytest tests/test_surface.py -q`
  - Expected: the 3 new tests fail.
- [ ] **Step 3: Implement** the changes. Also record `refine` in `parameters.json`; it is already there.
- [ ] **Step 4: Run the tests.**
  - Run `tests/test_surface.py` and `tests/test_ukb.py -k "surf or manifest"`: all pass.
  - Run `pre-commit run --all`: clean.
- [ ] **Step 5: Commit** ("surf: save the atlas nodes for hexahedral meshing").

### Task 3: Topology of the control mesh (`ukb/hextopology.py`)

**Files:**
- Create: `src/ukb/hextopology.py`
- Test: `tests/test_hextopology.py`

**Interfaces:**
- Consumes: `smooth.face_grids(points, tpl)`, `template.load_template()`, the vendored `etVertexElementNum.txt` and `etVertexXi.txt` (as `smooth.load_control_faces` reads them).
- Produces:

```python
WallKind = Literal["septum", "lv", "rv"]
SIDES = ("i0", "i4", "j0", "j4")  # face-grid side i == 0, i == 4, j == 0, j == 4

class WallElement(NamedTuple):
    element: int              # control element number
    kind: WallKind
    inner: int                # face row in the grids (xi3 = 0)
    outer: int                # face row in the grids (xi3 = 1)
    sides: dict[str, str]     # side -> "MV" | "AV" | "TV" | "PV" | "junction"; interior sides absent

class StationSide(NamedTuple):
    wall: int                 # index into Topology.walls
    side: str                 # one of SIDES
    reverse: bool             # True if the side's grid index runs against the ring direction

class Station(NamedTuple):
    strip: int                # face row of the strip face
    a_side: str               # the strip face's side on the A line (shared with the lv element)
    lv: StationSide           # its outer side is the A line, inner side the B line
    septum: StationSide       # inner side the B line, outer side the C line
    rv: StationSide           # inner side the C line, outer side the D line

class Topology(NamedTuple):
    grids: np.ndarray         # (354, 5, 5) node indices, from smooth.face_grids
    walls: list[WallElement]
    stations: list[Station]   # in ring order; station k ends where station k + 1 starts (cyclic)

def topology(points: np.ndarray, tpl: template.Template | None = None) -> Topology: ...
def side_nodes(grid: np.ndarray, side: str) -> np.ndarray: ...  # the 5 node indices along a side, increasing grid index
```

The ring direction of a station is the strip face's increasing grid index along its `a_side`. Any element that matches no pattern in the facts section raises `ValueError`.

- [ ] **Step 1: Write the failing tests** with the mean ED points:
  - Kind counts are septum 44, lv 52, rv 71, and there are 20 stations.
  - The side census per kind equals the facts section exactly.
  - At each station, `side_nodes` of the strip's `a_side` equals the lv outer side's nodes after reversal (if `reverse`). Likewise lv inner = septum inner, septum outer = rv inner, and the strip's opposite side = rv outer.
  - Station k's last A-line node equals station k + 1's first, cyclically.
  - The union of the A lines is `tpl.epi_seam`, and the union of the C lines is `tpl.insertion`.
  - `topology(mode 3, +3 std points)` gives the same walls and stations as the mean shape.
- [ ] **Step 2: Run and see them fail.**
  - Run: `pytest tests/test_hextopology.py -q`
  - Expected: ModuleNotFoundError.
- [ ] **Step 3: Implement** `topology` and `side_nodes`. Kinds come from the majority region of the interior 3 × 3 nodes, and sides follow the rules in the facts section. Order the stations by walking strip neighbours, and orient each station so that its start meets the previous station's end.
- [ ] **Step 4: Run the tests.**
  - Run: `pytest tests/test_hextopology.py -q`: pass.
  - Run `pre-commit run --all`: clean.
- [ ] **Step 5: Commit** ("Add the topology of the control mesh for hexahedral meshing").

### Task 4: Node grids of the blocks (`ukb/hexgrid.py`)

**Files:**
- Create: `src/ukb/hexgrid.py`
- Test: `tests/test_hexgrid.py`

**Interfaces:**
- Consumes: Task 3's `Topology`, `Station`, `StationSide`, `side_nodes`; `smooth.evaluate(grid_points, uv)`.
- Produces:

```python
def cells_per_side(refine: int) -> int: ...                 # 4 * 2**refine
def diagonal_cells(n: int, layers: int) -> int: ...          # m (facts section); ValueError otherwise
def triangle_split(a: int, b: int, c: int) -> tuple[int, int, int]: ...  # (alpha, beta, gamma)
def coons(u0: np.ndarray, u1: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> np.ndarray: ...

class HexBlock(NamedTuple):
    label: str                # e.g. "lv element 37", "junction station 4, ABC patch at B"
    grid: np.ndarray          # (order*nu + 1, order*nv + 1, order*nw + 1, 3)
    faces: dict[str, str]     # "u0".."w1" -> role; faces not listed are interior

def wall_blocks(points, topo, n: int, layers: int, order: int) -> list[HexBlock]: ...       # one per topo.walls entry, same order
def junction_blocks(walls: list[HexBlock], points, topo, n: int, layers: int, order: int,
                    triangles: tuple[str, ...] = ("ABC", "ACD")) -> list[HexBlock]: ...
```

- **`diagonal_cells`.** The error message is `f"layers must be even with 3 * layers >= {n + 4} (the smallest valid value is {smallest}); got {layers}"`.
- **`coons`.** `u0`/`u1` are the sides at u = 0 and u = 1 (each running along v, length Q + 1), and `v0`/`v1` are the sides at v = 0 and v = 1 (along u, length P + 1). It returns a `(P + 1, Q + 1, 3)` transfinite interpolation, with equal-spaced parameters along each side. Mismatched corners raise `ValueError`.
- **Wall blocks.**
  - Axes: u along face-grid i, v along j, w through the wall from inner (w = 0) to outer.
  - In-plane nodes are `smooth.evaluate` on each face's 5 × 5 grid points at `linspace(0, 1, order*n + 1)²`; through-wall nodes are linear between inner and outer.
  - Faces: `w0` → `f"inner:{kind}"`, `w1` → `f"outer:{kind}"`. `u0`/`u1`/`v0`/`v1` are sides `i0`/`i4`/`j0`/`j4`; a valve side gets the valve name as its role. Junction and interior sides are not listed.
- **Junction blocks.**
  - Per station and per ring node (order·n + 1 of them, in ring direction), take the cross-section sides from the wall grids' through-wall columns along the station's sides:
    - AB from the lv block (B at w = 0, A at w = 1)
    - BC from the septum block
    - CD from the rv block
    - DA from the strip face's spline across the strip (D → A)
    - AC straight from A to C with order·m + 1 nodes
  - The interior point P is the centroid of the triangle's three corners, and the spokes are straight. Patch interiors come from `coons`.
  - Block axes: u along the ring, v and w the patch's two directions, with the patch face on side XY at w = 0 and on side ZX at v = 0.
  - Roles: patch faces on DA → `"strip"`, on AC → `"bridge"`. Everything else is interior.

- [ ] **Step 1: Write the failing tests:**
  - `diagonal_cells`: (4, 4) → 4; (4, 6) → 6; (8, 8) → 8; (8, 4) → 6; (4, 2), (8, 5), (16, 6) and (32, 10) raise, with "smallest valid value is 4", "4", "8" and "12" respectively.
  - `triangle_split`: (4, 4, 4) → (2, 2, 2); (4, 4, 6) → (1, 3, 3); (3, 4, 4) raises; (2, 2, 6) raises.
  - `coons` on the boundary of a flat unit square reproduces the bilinear grid exactly.
  - Wall blocks at refine 0, order 1, L 4 (mean ED):
    - `grid[:, :, 0]` equals `points[grids[inner]]`, and `grid[:, :, -1]` equals `points[grids[outer]]`.
    - At refine 1 every `w0`/`w1` node is within 1e-9 of a node of `smooth.refine(points, 1)[0]`.
  - Junction blocks at refine 0, order 1, L 4:
    - The u = 0 cross-section nodes of station k equal the u = end nodes of station k − 1, cyclically, within 1e-9.
    - There are 20 × 6 blocks, and with `triangles=("ABC",)` 20 × 3.
- [ ] **Step 2: Run and see them fail.**
  - Run: `pytest tests/test_hexgrid.py -q`
  - Expected: ModuleNotFoundError.
- [ ] **Step 3: Implement** the module.
- [ ] **Step 4: Run the tests.** `pytest tests/test_hexgrid.py tests/test_hextopology.py -q` passes, and `pre-commit run --all` is clean.
- [ ] **Step 5: Commit** ("Add the node grids of the hexahedral blocks").

### Task 5: Assemble and check the mesh (`ukb/hexmesh.py`)

**Files:**
- Create: `src/ukb/hexmesh.py`
- Modify: `pyproject.toml` (add `"cardiac-geometries-core>=2.1"` to `dependencies`)
- Test: `tests/test_hexmesh.py`

**Interfaces:**
- Consumes: Tasks 3–4; `cardiac_geometries_core.structured` (`Block`, `assemble`, `Mesh`, `check_facets_outward`, `corner_scaled_jacobians`, `scaled_jacobians`, `jacobian_determinants`); `surface.RECIPES`.
- Produces:

```python
HEX_GEOMETRIES = ("biv", "lv")
ROLES: dict[str, dict[str, str | None]]   # geometry -> role -> physical name (None: interior)
def markers(geometry: str) -> dict[str, tuple[int, int]]: ...   # name -> (dim, tag), tags as in Global Constraints
def build(points: np.ndarray, geometry: str = "biv", refine: int = 0, layers: int | None = None,
          order: int = 1, where: str = "the shape") -> Mesh: ...
def check_blocks(blocks: list[HexBlock], where: str) -> None: ...
def check_quality(mesh: Mesh, where: str) -> None: ...
```

- **`ROLES`:**
  - biv: `inner:septum`, `inner:lv` → `LV_ENDO`; `inner:rv`, `outer:septum` → `RV_ENDO`; `outer:lv`, `outer:rv`, `strip` → `EPI`; each valve → itself; `bridge` → None.
  - lv: `inner:*` → `LV_ENDO`; `outer:septum` → `RV_SEPTUM`; `outer:lv` → `EPI`; `MV`, `AV` → themselves; `bridge` → `SEPTAL_BRIDGE`. The lv geometry uses only septum and lv walls and the `ABC` triangle.
- **`build`:**
  - An unknown geometry raises `ValueError`. So do the closed geometries, with "closed geometries are not supported for hexahedra", and an order outside {1, 2}, with "order 1 or 2".
  - `layers=None` means n.
  - It wraps each `HexBlock` as `Block(map=lambda *_, g=grid: g, n=cells, faces=…)`, calls `assemble`, then `check_quality`.
- **`check_blocks`.** It runs before `assemble`. Each block's corner scaled Jacobians must be all positive or all negative; otherwise it raises `ValueError(f"{where}: {label} folds over (scaled Jacobian {v:.3g} at {centroid})")`.
- **`check_quality`:**
  - Runs `check_facets_outward`.
  - A minimum corner scaled Jacobian ≤ 0, or (order 2) a minimum `jacobian_determinants` ≤ 0, raises `ValueError` with `where`, the value and the worst cell's centroid.
  - Logs the minimum and the 1st percentile at INFO, and warns below 0.1.

- [ ] **Step 1: Write the failing tests** with mean ED points unless stated:
  - `test_build` over (geometry ∈ biv, lv) × ((0, 1), (0, 2), (1, 1), (1, 2)) for (refine, order). Check that:
    - the cell type is hexahedron with the given order;
    - group names and tags equal `markers(geometry)`;
    - `check_facets_outward` passes;
    - `scaled_jacobians(mesh).min() > 0`.
  - Counts at refine 0, L 4:
    - biv: 12608 cells; group sizes LV_ENDO 1536, RV_ENDO 1840, EPI 2288, MV 192, AV 96, TV 160, PV 128.
    - lv: 7104 cells; LV_ENDO 1536, RV_SEPTUM 704, EPI 832, SEPTAL_BRIDGE 320, MV 192, AV 96.
  - Layer variants: refine 0, L 6 → 19792 cells; refine 1, L 4 → 48832; refine 1, default → 100864 (order 1).
  - Modes 0, 1, 2, 3, 4, 5 and 9 at ±3 std (refine 0, L 4) build, with minimum scaled Jacobian > 0. Also the mean ES shape builds.
  - `lv ⊂ biv`: every lv node is within 1e-9 of a biv node, and each lv cell, mapped to biv node ids, is a biv cell.
  - Surface nodes:
    - At refine 0, order 1, the biv `LV_ENDO` group's node coordinates equal (as sorted row sets) the atlas points of the template's `LV_ENDO` nodes.
    - At refine 1 they equal the nodes of `smooth.refine(points, 1)` used by the refined `LV_ENDO` triangles.
  - `test_inverted_shape_raises`: move one interior LV_ENDO node (a `grids[inner][2, 2]` of an lv element) to 3 × (outer − inner) beyond the outer face. `build(..., where="mode 0 at 3.0 std, case ED")` raises `ValueError` matching that `where`.
  - `layers=5` raises; `geometry="biv-closed"` raises; `order=3` raises.
- [ ] **Step 2: Run and see them fail.** Run `pytest tests/test_hexmesh.py -q`; expect ModuleNotFoundError.
- [ ] **Step 3: Implement** the module and add the dependency.
- [ ] **Step 4: Run the tests.** `pytest tests/test_hexmesh.py -q` passes, and `pre-commit run --all` is clean.
- [ ] **Step 5: Commit** ("Build structured hexahedral UKB meshes").

### Task 6: `mesh --cell-type hex`, file output, docs

**Files:**
- Modify: `src/ukb/mesh.py`, `src/ukb/hexmesh.py`, `README.md`, `CLAUDE.md`
- Test: `tests/test_hex_cli.py` (new)

**Interfaces:**
- Consumes: `surface.read_hex_inputs`, `hexmesh.build`, `cardiac_geometries_core.structured.write_msh`.
- Produces:
  - In `mesh.add_parser_arguments`: `--cell-type` (choices `tet`, `hex`, default `tet`, dest `cell_type`) and `--layers` (int, default None).
  - `mesh.main(..., cell_type: Literal["tet", "hex"] = "tet", layers: int | None = None)`. For hex it checks first:
    - `clipped` → `ValueError` "--clipped is not supported for hexahedra yet".
    - `layers` with tet → `ValueError` "--layers applies to --cell-type hex only".
    - A non-default `char_length_*` → `logger.info` saying it is ignored.
    - `case == "both"` loops over ED and ES.
  - `hexmesh.create_hex_mesh(folder: Path, case: str, layers: int | None, order: int) -> Path` reads the inputs, builds with `where=describe_shape(folder, case)`, and only then writes `folder / f"{case}.msh"`.
  - `hexmesh.describe_shape(folder: Path, case: str) -> str` reads `parameters.json`. It gives "the mean shape", "mode {m} at {std} std", "a PCA score vector" or "custom points", followed by `f", case {case}"`.

- [ ] **Step 1: Write the failing tests** (`atlas_path` fixture; CLI via `ukb.cli.main`):
  - `surf` then `mesh --cell-type hex` for `-g biv` and `-g lv`:
    - meshio reads `ED.msh` with only `hexahedron` cells.
    - `field_data` equals that of a tet `mesh` run on a second folder surfed with the same geometry.
    - The hex volume (`jacobian_determinants` on a core `Mesh` from the read points and cells) is within 1% of `tet_volumes(...)["Wall"]` (copy the helper from `test_ukb.py`).
  - `--order 2` reads back as `hexahedron27`.
  - `--case both` writes `ED.msh` and `ES.msh`.
  - The hex path imports neither gmsh nor pyvista: with `monkeypatch.setitem(sys.modules, "gmsh", None)` and the same for `"pyvista"`, `mesh --cell-type hex` still writes the file.
  - Error paths, each raising `ValueError` or `FileNotFoundError` with no `ED.msh` written:
    - `--clipped`
    - a `-g biv-closed` folder
    - `--layers 3`
    - `--layers 2` (message contains "smallest valid value is 4")
    - `--order 3`
    - a manifest without `"nodes"`
    - `--layers 4` with `--cell-type tet`
- [ ] **Step 2: Run and see them fail.** Run `pytest tests/test_hex_cli.py -q`; expect argparse errors for `--cell-type`.
- [ ] **Step 3: Implement** the changes. Then add the docs:
  - **README:** a "Hexahedral meshes" section: the command, `--layers` and its rule, what refine controls, the supported geometries, and that no gmsh is needed.
  - **CLAUDE.md:** add `hextopology.py` → `hexgrid.py` → `hexmesh.py` to the architecture section, noting the `{case}_nodes.npy` input and the roles → groups mapping.
- [ ] **Step 4: Run the full suite.** `pytest -q` passes with no failures, and `pre-commit run --all` is clean.
- [ ] **Step 5: Commit** ("mesh: --cell-type hex writes structured hexahedral meshes").

Releasing core 2.1.0 and ukb-atlas 2.2.0 (version bumps, tags, pushes) is Henrik's. ukb-atlas's CI cannot install `cardiac-geometries-core>=2.1` until core 2.1.0 is on PyPI.
