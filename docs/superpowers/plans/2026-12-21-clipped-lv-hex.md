# Clipped LV-only hexahedral mesh — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ukb-atlas mesh --clipped --cell-type hex` on an `lv` folder writes `{case}_clipped.msh`: hexahedra only, the base exactly on the clip plane.

**Architecture:** clip the LV endocardium and outer wall of the refined atlas with pyvista; give both cups shared `(t, theta)` coordinates by slicing half-planes through a common long axis; build core's LV block layout (4 wall blocks + O-grid apex cap) on these two surfaces with a new public core function, assemble, rename the groups to ukb's, gate on quality, write.

**Tech Stack:** Python ≥ 3.11, numpy, pyvista (lazy), cardiac-geometries-core (`structured`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-clipped-lv-hex-design.md`

## Global Constraints

- Tetrahedra stay the default; hexahedra are opt-in (`--cell-type hex`).
- pyvista and gmsh are imported lazily inside functions, never at module scope; the clipped hex path needs pyvista, not gmsh.
- Physical groups of the clipped LV hex mesh: `LV_ENDO` (2, 1), `EPI` (2, 2), `RV_SEPTUM` (2, 3), `SEPTAL_BRIDGE` (2, 4), `BASE` (2, 5), `Wall` (3, 6).
- Quality gate as the unclipped hex mesh (`hexmesh.check_quality`): raise on a non-positive scaled Jacobian, warn below `WARN_SCALED_JACOBIAN` = 0.03. Write the file only after the gate passes.
- `BASE` nodes on the plane within 1e-6 mm.
- Plane through the valves (a clipped-surface boundary node more than 1e-6 mm off the plane): `ValueError` naming the case and suggesting to move the plane toward the apex.
- `cap_fraction` default 0.3 (a fraction of `t`, not core's ellipsoid `cap_fraction(n_mu, n_quarter)` rule).
- Cell size: median edge length of the atlas `LV_ENDO` triangles divided by `2**refine`; clipped surfaces refined with `smooth.refine(points, max(2, refine + 1))`.
- core: new public `lv_surface_blocks`, released as cardiac-geometries-core 2.2.0; ukb-atlas requires `cardiac-geometries-core>=2.2`. `lv_ellipsoid` output unchanged.
- ruff line length 100, numpydoc docstrings (ukb), `from __future__ import annotations`, `logger = logging.getLogger(__name__)`.
- Git: commit per task; never push. Henrik pushes and releases.

## Review Focus

1. **A plane that does not cut a cup** (normal flipped, plane near the apex, plane above the base): a clear `ValueError`, never a folded mesh or a crash deep in pyvista/core. Test in Task 3.
2. **The mean ES with the default plane**: the "plane through the valves" error; with the plane 10 mm toward the apex it builds. Test in Task 4.
3. **Extreme shapes** (PCA mode 0 and 1 at ±3 std): either meshes passing the gate or raises the star-shaped/through-valves `ValueError` with the case in the message. Test in Task 4.
4. **A stale or missing `clip.json`** (old folder; `clip` run for ES, mesh asked for ED): a clear error telling to run `ukb-atlas clip` (for that case). Test in Task 5.
5. **refine 1**: cell size halves and the mesh still passes the gate in reasonable time (< 60 s for the mean). Test in Task 4.

## Environment

- core worktree: `/home/shared/third_party/.worktrees/core-mesh-backend` (clean; currently on the merged `feat/structured-public-api`). Work on a new branch `feat/lv-surface-blocks` from `origin/main` (3344ec5, v2.1.0).
- ukb-atlas: `/home/shared/third_party/ukb-atlas`, branch `feat/clipped-lv-hex`.
- Run Python as `/dolfinx-env/bin/python`. Extend, never replace, `PYTHONPATH`:
  - core: `cd <core> && PYTHONPATH=src:$PYTHONPATH /dolfinx-env/bin/python -m pytest tests/structured/test_lv.py`
  - ukb: `cd <ukb> && PYTHONPATH=$PWD/src:<core>/src:$PYTHONPATH /dolfinx-env/bin/python -m pytest ...` (the core in /dolfinx-env is a stale 1.7).
- Lint: `/dolfinx-env/bin/pre-commit run --files <files>`.
- Spike code (reference only, may be gone): `/tmp/claude-0/s/607233395835/scratchpad/meridian_lv.py`, `template_lv.py`.

---

### Task 1: core — `lv_surface_blocks`

**Files:**
- Modify: `src/cardiac_geometries_core/structured/lv.py`, `src/cardiac_geometries_core/structured/__init__.py` (export), `CHANGELOG`/docs if core keeps one for public API
- Test: `tests/structured/test_lv.py`

**Interfaces:**
- Produces: `lv_surface_blocks(endo: SurfaceMap, epi: SurfaceMap, size: float, *, cap_fraction: float = 0.3, layers: int | None = None) -> list[Block]` where `SurfaceMap = Callable[[np.ndarray, np.ndarray], np.ndarray]` takes broadcastable `t` (0 apex … 1 base) and `theta`, returns points of shape `(..., 3)`. Blocks: 4 wall blocks `Block(wall, (n_quarter, n_mu, n_d), {"v1": "BASE", "w0": "ENDO", "w1": "EPI"})` with `theta = (q - 0.5 + u) * pi / 2`, `t = cap_fraction + (1 - cap_fraction) * v`; then `ogrid_blocks(circle(1.0), n_quarter, n_radial, cap, {"s0": "ENDO", "s1": "EPI"}, n_s=n_d)` with `cap(x, y, s) = blend(cap_fraction * hypot(x, y), atan2(y, x), s)`; `blend(t, theta, w) = (1 - w) * endo(t, theta) + w * epi(t, theta)`.
- Counts: `n_quarter = cells_along(rim_length(epi) / 4, size, even=True)`; `n_mu = cells_along(meridian(endo, cap_fraction, 1), size)` (meridian length at `theta = 0`, polyline of 257 points); `first = meridian(endo, f, f + (1 - f) / n_mu)`; `n_d = layers if layers is not None else cells_along(median wall thickness at t = 1 over 64 thetas, min(size, first))`; `n_radial = cells_along(ring_depth(disc) * cap_fraction, (1 - cap_fraction) / n_mu)`.

- [ ] **Step 1: Write the failing tests**

```python
def ellipsoid_map(r_long, r_short, mu_base):
    s = structured.lv.Surface(r_long, r_short, -math.pi, mu_base)
    return lambda t, theta: s.point(s.mu(t), theta)


def test_lv_surface_blocks_ellipsoid():
    endo = ellipsoid_map(0.09, 0.025, -math.acos(5 / 17))
    epi = ellipsoid_map(0.097, 0.035, -math.acos(5 / 20))
    blocks = structured.lv_surface_blocks(endo, epi, 0.005)
    mesh = structured.assemble(
        blocks, 1, {"BASE": (2, 5), "ENDO": (2, 6), "EPI": (2, 7), "MYOCARDIUM": (3, 8)}
    )
    assert mesh.cell_type == "hexahedron"
    assert structured.scaled_jacobians(mesh).min() > 0.3
    assert {g.name for g in mesh.groups} == {"BASE", "ENDO", "EPI", "MYOCARDIUM"}
    assert_facets_outward(mesh)
    # the base is the t = 1 plane of both ellipsoids: x = r_long * cos(mu_base) is not shared,
    # so check instead that BASE nodes lie on the segments between the two base circles
    base = np.unique(mesh.group("BASE").entities)
    assert len(base) > 0


def test_lv_surface_blocks_layers():
    endo = ellipsoid_map(0.09, 0.025, -math.acos(5 / 17))
    epi = ellipsoid_map(0.097, 0.035, -math.acos(5 / 20))
    blocks = structured.lv_surface_blocks(endo, epi, 0.005, layers=6)
    assert {b.n[2] for b in blocks[:4]} == {6}


@pytest.mark.parametrize("cap_fraction", [0.0, 1.0, -0.1, 1.5])
def test_lv_surface_blocks_bad_cap_fraction(cap_fraction):
    endo = ellipsoid_map(0.09, 0.025, -math.acos(5 / 17))
    epi = ellipsoid_map(0.097, 0.035, -math.acos(5 / 20))
    with pytest.raises(ValueError, match="cap_fraction"):
        structured.lv_surface_blocks(endo, epi, 0.005, cap_fraction=cap_fraction)
```

Also `layers < 1` raises `ValueError` matching `"layers"`. `test_lv_default_unchanged` (existing) must still pass.

- [ ] **Step 2: Run, expect failure** — `AttributeError: ... has no attribute 'lv_surface_blocks'`.
- [ ] **Step 3: Implement** in `lv.py` next to `lv_blocks`; validate `0 < cap_fraction < 1`, `layers is None or layers >= 1`, `size > 0`. Do not change `lv_blocks`/`lv_ellipsoid` behaviour (sharing helpers is fine). Export from `structured/__init__.py` and `__all__`.
- [ ] **Step 4: Run** `tests/structured/test_lv.py` — all pass; then the full `tests/structured` suite.
- [ ] **Step 5: Commit** in core: `structured: lv_surface_blocks, the LV layout on any two surfaces`.

**Stop after Task 1:** report to the controller; Henrik reviews, merges and releases core 2.2.0. Tasks 2–6 run against the core branch via `PYTHONPATH` meanwhile.

---

### Task 2: `clip` accepts `lv` and records the plane

**Files:**
- Modify: `src/ukb/clip.py`
- Test: `tests/test_ukb.py` (replace `test_clip_lv_raises`)

**Interfaces:**
- Produces: `clip.CLIP_FILE = "clip.json"`; `clip.read_plane(folder: Path, case: str) -> tuple[np.ndarray, np.ndarray]` returning `(origin, unit normal)`; raises `FileNotFoundError` ("run `ukb-atlas clip` first") when missing and `ValueError` ("… clipped for ES, run `ukb-atlas clip --case ED`") on a case mismatch.
- `clip.main` writes `clip.json` = `{"case": case, "origin": [..3], "normal": [..3]}` for every geometry it clips (normal as given, not normalised; `read_plane` normalises).
- For an `lv` manifest (surfaces `LV_ENDO`, `EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE`, no `RV_ENDO`): writes `lv_clipped.ply` and `epi_clipped.ply` (EPI + RV_SEPTUM + SEPTAL_BRIDGE merged); no `rv_clipped.ply`, no RV smoothing. Other manifests lacking `LV_ENDO`/`EPI` still raise.

- [ ] **Step 1: Write the failing tests**

```python
def test_clip_lv(tmp_path, atlas_path):
    ukb.cli.main(["surf", str(tmp_path), "-g", "lv", "--cache-dir", str(atlas_path.parent)])
    ukb.cli.main(["clip", str(tmp_path)])
    assert (tmp_path / "lv_clipped.ply").exists()
    assert (tmp_path / "epi_clipped.ply").exists()
    assert not (tmp_path / "rv_clipped.ply").exists()
    origin, normal = ukb.clip.read_plane(tmp_path, "ED")
    assert np.allclose(origin, ukb.clip.default_origin())
    assert np.isclose(np.linalg.norm(normal), 1.0)


def test_clip_plane_case_mismatch(tmp_path, atlas_path):
    ukb.cli.main(["surf", str(tmp_path), "--case", "both", "--cache-dir", str(atlas_path.parent)])
    ukb.cli.main(["clip", str(tmp_path), "--case", "ES"])
    with pytest.raises(ValueError, match="ES"):
        ukb.clip.read_plane(tmp_path, "ED")


def test_clip_plane_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="ukb-atlas clip"):
        ukb.clip.read_plane(tmp_path, "ED")
```

`test_clip_mesh` (biv) additionally asserts `(tmp_path / "clip.json").exists()`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_ukb.py -k clip` — pass.
- [ ] **Step 5: Commit** `clip: support the lv geometry and record the plane in clip.json`.

---

### Task 3: `ukb.meridian` — clipped surfaces and shared coordinates

**Files:**
- Create: `src/ukb/meridian.py`
- Test: `tests/test_meridian.py`

**Interfaces:**
- Produces:
  - `REGIONS_OUTER = ("LV_EPI", "RV_SEPTUM", "SEPTAL_BRIDGE")`, and the group name per region `OUTER_GROUPS = {"LV_EPI": "EPI", "RV_SEPTUM": "RV_SEPTUM", "SEPTAL_BRIDGE": "SEPTAL_BRIDGE"}`.
  - `clipped_lv(points: np.ndarray, level: int, origin, normal, where: str) -> tuple[pv.PolyData, pv.PolyData]`: `smooth.refine(points, level)`, extract `LV_ENDO` and the outer regions (cell data `"region"`: index into `REGIONS_OUTER`), merge, clip (`invert=True`), `triangulate()`, `clean()`, consistent orientation. Raises `ValueError` (message contains `where` and "toward the apex") if a surface is not one disc (one component, one boundary loop) or a boundary node is > 1e-6 off the plane.
  - `class Frame(NamedTuple): centre, axis, e1, e2` and `frame(endo: pv.PolyData, origin, normal) -> Frame`: centre = centroid of the endocardial boundary loop nodes; axis = unit vector from centre to the endocardial node farthest from the plane (on the side opposite the normal); `e1`, `e2` perpendicular to `axis`, right-handed so that `cross(e1, e2)` has a positive dot with `normal`.
  - `class MeridianSurface: __init__(surf, frame, n_theta=360, n_t=201, where="")`; `point(t, theta) -> np.ndarray (..., 3)`; attribute `apex`.
- Algorithm (the part a reader cannot guess): for each `theta_k`, `r = cos θ e1 + sin θ e2`; slice with the plane of normal `cross(axis, r)` through `centre`; in the slice polyline find the edges whose endpoints straddle `(p - centre)·r = 0`, take the one highest along `axis` (the apex crossing), interpolate the crossing point, then **walk the polyline by connectivity** toward `(p - centre)·r > 0` until its end (the rim). Raise `ValueError` (with `where`, "not star-shaped") if there is no crossing, the walk revisits a node, or the end is not on the plane. Resample at `n_t` points equally spaced in arc length. Set every meridian's first point to their mean (`apex`). `point`: bilinear in `(theta index, t index)`, periodic in theta, `t` clipped to [0, 1].

- [ ] **Step 1: Write the failing tests** (synthetic ellipsoid cups, no atlas):

```python
def cup(a, c, res=120):  # half ellipsoid below z = 0, base plane normal +z
    s = pv.ParametricEllipsoid(a, a, c, u_res=res, v_res=res, w_res=res).triangulate().clean()
    return s.clip(normal=(0, 0, 1), origin=(0, 0, 0), invert=True).triangulate().clean()


def test_meridian_on_ellipsoid():
    s = cup(25, 60)
    f = meridian.frame(s, np.zeros(3), np.array([0, 0, 1.0]))
    m = meridian.MeridianSurface(s, f)
    assert np.allclose(m.point(0.0, 0.0), [0, 0, -60], atol=0.5)
    rim = m.point(np.ones(16), np.linspace(0, 2 * np.pi, 16, endpoint=False))
    assert np.allclose(rim[:, 2], 0, atol=1e-6)
    assert np.allclose(np.hypot(rim[:, 0], rim[:, 1]), 25, atol=0.2)


def test_meridian_not_star_shaped_raises():
    # a cup with a fold: two ellipsoid bowls side by side, merged
    s = pv.merge([cup(10, 40).translate((-15, 0, 0)), cup(10, 40).translate((15, 0, 0))])
    f = meridian.Frame(
        np.zeros(3), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    )
    with pytest.raises(ValueError, match="star-shaped"):
        meridian.MeridianSurface(s, f, where="test shape")
```

Atlas tests (use `atlas_path`): `clipped_lv` on the mean ED with the default plane returns two discs whose boundary is on the plane; on the mean ES it raises `ValueError` matching `"toward the apex"`; with the plane normal negated it raises `ValueError` (Review Focus 1), as with the origin moved 60 mm toward the apex (plane near the apex: endocardium still a disc but tiny — must build or raise, not fold; assert it raises or returns discs).

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** (pyvista imported inside functions).
- [ ] **Step 4: Run** `tests/test_meridian.py` — pass.
- [ ] **Step 5: Commit** `meridian: clipped LV surfaces in shared coordinates around the long axis`.

---

### Task 4: `hexmesh` — build and write the clipped LV mesh

**Files:**
- Modify: `src/ukb/hexmesh.py`
- Test: `tests/test_hexmesh.py`

**Interfaces:**
- Consumes: `meridian.clipped_lv`, `meridian.frame`, `meridian.MeridianSurface`, `meridian.OUTER_GROUPS` (Task 3); `clip.read_plane` (Task 2); core `lv_surface_blocks` (Task 1).
- Produces:
  - `CLIPPED_LV_MARKERS = {"LV_ENDO": (2, 1), "EPI": (2, 2), "RV_SEPTUM": (2, 3), "SEPTAL_BRIDGE": (2, 4), "BASE": (2, 5), "Wall": (3, 6)}`
  - `cell_size(points: np.ndarray, refine: int) -> float` (median `LV_ENDO` triangle edge of the atlas / `2**refine`)
  - `build_clipped_lv(points, origin, normal, refine=0, layers=None, order=1, where="the shape") -> Mesh`
  - `create_clipped_hex_mesh(folder: Path, case: str, layers: int | None, order: int) -> Path` (geometry must be `lv`, else `ValueError` "only … lv"); writes `folder/f"{case}_clipped.msh"`.
- Relabel after `assemble(blocks, order, {"ENDO": (2, 1), "EPI": (2, 2), "BASE": (2, 5), "MYOCARDIUM": (3, 6)})`: `ENDO` → `LV_ENDO`, `MYOCARDIUM` → `Wall`; split `EPI` faces by the `"region"` of the outer-surface triangle nearest each face centroid (`find_closest_cell`) into `EPI`/`RV_SEPTUM`/`SEPTAL_BRIDGE`; a group left empty is still listed (empty entities) — keep the six groups and their tags always. Then `check_quality(mesh, where)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize(
    "mode,std", [(-1, 0.0), (0, -1.5), (0, 1.5), (1, -1.5), (1, 1.5), (2, -1.5), (2, 1.5)]
)
def test_clipped_lv_shapes(atlas_path, mode, std):
    pts = atlas.generate_points(atlas_path, mode=mode, std=std).ED
    o, n = np.array(clip.default_origin()), np.array(clip.default_normal())
    n = n / np.linalg.norm(n)
    mesh = hexmesh.build_clipped_lv(pts, o, n)
    assert scaled_jacobians(mesh).min() > 0.3
    assert {g.name: (g.dim, g.tag) for g in mesh.groups} == hexmesh.CLIPPED_LV_MARKERS
    base = np.unique(mesh.group("BASE").entities)
    assert np.abs((mesh.points[base] - o) @ n).max() < 1e-6
    assert len(mesh.group("RV_SEPTUM").entities) > 0


def test_clipped_lv_es(atlas_path):
    pts = atlas.generate_points(atlas_path).ES
    o, n = np.array(clip.default_origin()), np.array(clip.default_normal())
    n = n / np.linalg.norm(n)
    with pytest.raises(ValueError, match="toward the apex"):
        hexmesh.build_clipped_lv(pts, o, n, where="mean ES")
    mesh = hexmesh.build_clipped_lv(pts, o - 10 * n, n)
    assert scaled_jacobians(mesh).min() > 0.3
```

Also: surfaces on the atlas (every `LV_ENDO` node within 1e-6 of the clipped endocardium from `meridian.clipped_lv`); `order=2` builds and passes `check_quality`; `refine=1` gives more cells than `refine=0` and passes (time it; Review Focus 5); modes 0 and 1 at ±3 std build or raise `ValueError` containing the `where` string (Review Focus 3); `layers=6` gives 6 cells through the wall.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.** Surfaces: `level = max(2, refine + 1)`; maps `lambda t, th: cup.point(t, th)`; `lv_surface_blocks(endo, epi, cell_size(points, refine), layers=layers)`.
- [ ] **Step 4: Run** `tests/test_hexmesh.py` — pass; full suite still green.
- [ ] **Step 5: Commit** `hexmesh: clipped LV-only hexahedral mesh`.

---

### Task 5: CLI wiring

**Files:**
- Modify: `src/ukb/mesh.py`
- Test: `tests/test_hex_cli.py`

**Interfaces:**
- Consumes: `hexmesh.create_clipped_hex_mesh` (Task 4).
- `mesh.main` with `cell_type == "hex"` and `clipped`: `case == "both"` → `ValueError` (as the tet path's message); otherwise `create_clipped_hex_mesh(folder, case, layers, order)`. Remove the "not supported for hexahedra yet" error. Tet `--clipped` on a folder whose manifest has no `RV_ENDO` → `ValueError` matching `"--cell-type hex"`. Update the `--cell-type` help text (clipped: lv only).

- [ ] **Step 1: Write the failing tests**

```python
def test_clipped_lv_hex_cli(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    ukb.cli.main(["clip", str(tmp_path)])
    ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])
    path = tmp_path / "ED_clipped.msh"
    assert set(meshio.read(path).cells_dict) >= {"hexahedron"}
    assert field_data(path) == {
        "LV_ENDO": (1, 2),
        "EPI": (2, 2),
        "RV_SEPTUM": (3, 2),
        "SEPTAL_BRIDGE": (4, 2),
        "BASE": (5, 2),
        "Wall": (6, 3),
    }


def test_clipped_hex_without_clip(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    with pytest.raises(FileNotFoundError, match="ukb-atlas clip"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])


def test_clipped_hex_biv_raises(tmp_path, atlas_path):
    surf(tmp_path, atlas_path)
    ukb.cli.main(["clip", str(tmp_path)])
    with pytest.raises(ValueError, match="lv"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])


def test_clipped_tet_lv_raises(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    ukb.cli.main(["clip", str(tmp_path)])
    with pytest.raises(ValueError, match="--cell-type hex"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped"])
```

(`field_data` values are `(tag, dim)` as meshio stores them; check the existing helper's order and match it.) Remove or update any existing test asserting that `--clipped` with hex raises.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_hex_cli.py tests/test_ukb.py` — pass.
- [ ] **Step 5: Commit** `mesh: --clipped --cell-type hex for the lv geometry`.

---

### Task 6: dependency, docs

**Files:**
- Modify: `pyproject.toml` (`cardiac-geometries-core>=2.2`), `README.md`, `CLAUDE.md`, `docs/gallery/clipped.py`, `docs/gallery/index.md` (support table), `docs/gallery/gallery_helpers.py` if `build` needs a geometry/cell-type for clipped LV, `docs/api.rst` (`ukb.meridian`).

- [ ] **Step 1:** README: clipped LV hex workflow (`surf -g lv`, `clip`, `mesh --clipped --cell-type hex`), its groups, `clip.json`, the ES note (move the plane toward the apex); `clip` supports `lv`; remove "`--clipped` … not supported" for hex.
- [ ] **Step 2:** CLAUDE.md: `clip` writes `clip.json` and supports `lv`; the clipped hex path (`meridian.py` → core `lv_surface_blocks` → `hexmesh.build_clipped_lv`), and that it does not reuse the atlas hex grid.
- [ ] **Step 3:** Gallery: add an "LV, clipped, hexahedra" row to the clipped page; update the support table.
- [ ] **Step 4:** Verify: full test suite; `pre-commit run --all`; gallery build limited to the gallery ToC (`jupyter-book build -W --keep-going . --toc <gallery-only toc> --path-output <scratch>`) succeeds.
- [ ] **Step 5: Commit** `docs: clipped LV hexahedral mesh; require cardiac-geometries-core>=2.2`.
