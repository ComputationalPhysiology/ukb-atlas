# Clipped BiV Hexahedral Mesh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ukb-atlas mesh --clipped --cell-type hex` on a `biv` folder writes a hexahedral BiV with a flat base 10 mm below the clip plane.

**Architecture:** Core's `biv_surface_blocks` gets three keyword-only extensions, released as core 2.3.0: the ray turn height, ray bending near the cavity edge, and a clear error for a junction miss. ukb-atlas feeds it the UKB surfaces:
- the LV endocardium and outer wall as `MeridianSurface` maps;
- the two edges from template region boundaries;
- the RV surfaces as ray casts on vtk OBB trees.

**Tech Stack:** Python ≥ 3.11, numpy, scipy, pyvista/vtk (optional extra), cardiac-geometries-core `structured`.

**Spec:** `docs/superpowers/specs/2026-12-22-clipped-biv-hex-design.md` (ukb-atlas)

## Global Constraints

- Tetrahedra stay the default; hexahedra are opt-in (`--cell-type hex`).
- pyvista and gmsh stay optional and lazily imported in ukb-atlas (no module-scope import). The clipped hex paths need pyvista, not gmsh.
- Core: the new arguments are keyword-only and default to today's behaviour. `biv_ellipsoid`'s mesh must not change.
- Groups of the clipped BiV hex mesh: `LV_ENDO` (2, 1), `RV_ENDO` (2, 2), `EPI` (2, 3), `BASE` (2, 4), `Wall` (3, 5).
- Base plane: `origin - 10 * normal` (`BIV_HEX_BASE_OFFSET = 10.0` mm) of `clip.json`'s plane. `clip`'s own files are unchanged.
- Quality gate: `hexmesh.check_quality` (raise on non-positive, warn below 0.03). Write the file only after the gate passes.
- ruff line length 100, numpydoc docstrings (ukb-atlas), `from __future__ import annotations`.
- Core work goes on a new core branch `feat/biv-ray-options` from core `origin/main`. ukb-atlas work goes on `feat/clipped-biv-hex`.
- Test commands:
  - **Core** (from `/home/shared/third_party/.worktrees/core-mesh-backend`): `PYTHONPATH=$PWD/src:/usr/local/dolfinx-real/lib/python/dist-packages:/usr/local/lib: /dolfinx-env/bin/python -m pytest --no-cov <tests>`
  - **ukb-atlas** (from `/home/shared/third_party/ukb-atlas`), against the core branch: `PYTHONPATH=$PWD/src:/home/shared/third_party/.worktrees/core-mesh-backend/src:/usr/local/dolfinx-real/lib/python/dist-packages:/usr/local/lib: /dolfinx-env/bin/python -m pytest --no-cov <tests>`
- Pre-commit: run `/dolfinx-env/bin/pre-commit run --files <files>` twice, and commit only if the second run exits 0.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Rays from the base rim:** rays at `t = 1` lie in the base plane. They must hit the RV surfaces clipped 5 mm above the plane, and every resulting node must lie on or below the plane (tests check "no node above the plane").
2. **A shape whose region boundary is not one open curve** (e.g. the plane cuts the septal bridge in two): `region_edge` raises naming the shape, never builds.
3. **The mean ES shape and ±3 std shapes:** they build or raise naming the shape. A folded mesh is never written.
4. **`biv_ellipsoid` unchanged:** the defaults of the new core arguments reproduce today's nodes exactly (a checksum test taken before the change).
5. **Order 2:** the bent rays and the base turn are evaluated at mid-nodes too; order 2 must pass the gate on the mean shape.

---

## Part A — cardiac-geometries-core

### Task 1: `base_turn` and the `RaySurface` contract

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py`
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Produces: `biv_surface_blocks(..., *, lv_layers=None, rv_layers=None, names=None, base_turn=0.25)`. `base_turn` is the fraction of the height (base to the LV epi apex) over which the rays turn into the base plane; it replaces the fixed `0.25`.

- [ ] **Step 1: Create the core branch**

```bash
cd /home/shared/third_party/.worktrees/core-mesh-backend
git fetch origin && git switch -c feat/biv-ray-options origin/main
```

- [ ] **Step 2: Record `biv_ellipsoid`'s default nodes before any change**

Run: `PYTHONPATH=$PWD/src /dolfinx-env/bin/python -c "from cardiac_geometries_core import structured as s; import numpy as np; m = s.biv_ellipsoid(cell_type='hexahedron'); print(m.points.shape, repr(float(np.round(m.points, 9).sum())), repr(float(np.abs(np.round(m.points, 9)).sum())))"`

Expected: a shape and two floats. Paste them into the test of Step 3 as `DEFAULT_SHAPE`, `DEFAULT_SUM` and `DEFAULT_ABS_SUM`.

- [ ] **Step 3: Write the failing tests**

```python
def test_biv_ellipsoid_nodes_unchanged():
    mesh = structured.biv_ellipsoid(cell_type="hexahedron")
    p = np.round(mesh.points, 9)
    assert p.shape == DEFAULT_SHAPE
    assert float(p.sum()) == pytest.approx(DEFAULT_SUM, abs=1e-6)
    assert float(np.abs(p).sum()) == pytest.approx(DEFAULT_ABS_SUM, abs=1e-6)


def test_base_turn_default_is_quarter():
    a = build()
    b = build(base_turn=0.25)
    assert np.array_equal(a.points, b.points)


def test_base_turn_moves_free_wall_only():
    a, b = build(), build(base_turn=0.5)
    assert a.points.shape == b.points.shape
    assert not np.allclose(a.points, b.points)
    assert scaled_jacobians(b).min() >= 0.2
```

- [ ] **Step 4: Run them**

Run: core test command with `tests/structured/test_biv.py -k "unchanged or base_turn"`
Expected: `test_biv_ellipsoid_nodes_unchanged` passes. The two `base_turn` tests FAIL with `TypeError: unexpected keyword argument 'base_turn'`.

- [ ] **Step 5: Implement**

Add the keyword `base_turn: float = 0.25` and use `blend_height = base_turn * height`. Raise `ValueError` unless `0 < base_turn <= 1`. Change the `RaySurface` comment to: "the `lam` of the first crossing at or past the origin (about 0 for an origin on the surface); NaN for a ray that misses." Document `base_turn` in the docstring.

- [ ] **Step 6: Run `tests/structured/test_biv.py`**

Expected: all pass (5 xfailed, as before).

- [ ] **Step 7: Commit** `structured.biv: base_turn sets the height of the rays' turn into the base`

### Task 2: Bending the rays near the cavity edge

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py`
- Test: `tests/structured/test_biv.py`

**Interfaces:**
- Consumes: Task 1's `base_turn`.
- Produces: `biv_surface_blocks(..., rv_epi_nearest: Optional[Callable[[np.ndarray], np.ndarray]] = None, bend_distance: float = 0.0)`.
  - `rv_epi_nearest(points (..., 3)) -> points (..., 3)`: the nearest point on the RV epicardium.
  - A ray starting at 3D distance `r` from the cavity edge (sampled at 2001 points on `lv_epi`, queried with scipy `cKDTree`) has direction `normalise((1 - a) n + a g)`. Here `n` is today's normal, `g = normalise(rv_epi_nearest(s) - s)`, `x = clip(1 - r / bend_distance, 0, 1)` and `a = x * x * (3 - 2 * x)`. The base turn is applied after this.

- [ ] **Step 1: Write the failing tests**

Test helper: `ellipsoid_nearest(centre, radii)` returns a callable that projects points onto the ellipsoid. It takes the nearest of a dense sample (`ellipsoid_map`-style parametric grid, 400 × 800) via `cKDTree`; that is accurate enough for the test.

```python
def test_bend_requires_nearest():
    with pytest.raises(ValueError, match="rv_epi_nearest"):
        build(bend_distance=0.3)


def test_bend_changes_rays_near_the_cavity_edge_only():
    inputs = default_inputs()
    nearest = ellipsoid_nearest((1.0, 0, 0), (3.2, 2.3, 4.3))
    a = build()
    b = build(rv_epi_nearest=nearest, bend_distance=0.3)
    assert scaled_jacobians(b).min() >= 0.2
    moved = np.linalg.norm(a.points - b.points, axis=1) > 1e-9
    assert moved.any()
    # LV nodes never move; RV nodes far from the cavity edge do not move
    edge = biv._on(inputs["lv_epi"])(biv._on_edge(inputs["cavity_edge"])(np.linspace(0, 1, 2001)))
    far = cKDTree(edge).query(a.points)[0] > 0.3 + 1.0  # beyond bend_distance plus the RV wall
    assert not moved[far].any()
```

(`a` and `b` have the same node order, because only the maps change.)

- [ ] **Step 2: Run them**

Expected: FAIL, unexpected keyword `bend_distance`.

- [ ] **Step 3: Implement** in `ray_direction`, before the base turn. Raise `ValueError("bend_distance > 0 needs rv_epi_nearest")` and `ValueError` for `bend_distance < 0`. Document both arguments in the docstring.

- [ ] **Step 4: Run `tests/structured/test_biv.py`**

Expected: all pass, and `test_biv_ellipsoid_nodes_unchanged` still passes.

- [ ] **Step 5: Commit** `structured.biv: bend the free-wall rays toward the RV epicardium near the cavity edge`

### Task 3: A junction ray that misses raises

**Files:**
- Modify: `src/cardiac_geometries_core/structured/biv.py` (`cross_section.on_rv_epi`)
- Test: `tests/structured/test_biv.py`

**Interfaces:** none new. Raises the existing message "a free-wall ray misses the RV epicardium or the RV endocardium".

- [ ] **Step 1: Write the failing test**

```python
def test_junction_miss_raises():
    inputs = default_inputs()
    rv_epi, wall = inputs["rv_epi"], inputs["wall_edge"]
    wall_xyz = biv._on(inputs["lv_epi"])(biv._on_edge(wall)(np.linspace(0, 1, 2001)))
    tree = cKDTree(wall_xyz)

    def missing_at_the_wall_edge(origins, directions):
        lam = rv_epi(origins, directions)
        near = tree.query(np.asarray(origins).reshape(-1, 3))[0].reshape(lam.shape) < 1e-9
        return np.where(near, np.nan, lam)

    inputs["rv_epi"] = missing_at_the_wall_edge
    blocks = structured.biv_surface_blocks(**inputs, size=0.4)
    with pytest.raises(ValueError, match="misses the RV epicardium"):
        structured.assemble(blocks, 1, ROLE_MARKERS)
```

- [ ] **Step 2: Run it**

Expected: FAIL. It raises a fold message (`"folds over"`), or something other than "misses".

- [ ] **Step 3: Implement:** in `on_rv_epi`, if either `ends` entry is not finite, raise the "misses" `ValueError`.

- [ ] **Step 4: Run `tests/structured/test_biv.py`, then the full core suite.** Then run pre-commit on the changed files.

Expected: all pass.

- [ ] **Step 5: Commit** `structured.biv: a junction ray that misses the RV epicardium raises`

**Then stop for Henrik:** push `feat/biv-ray-options` (with his OK), write its PR body, and wait for him to say core 2.3.0 is released. Part B can be built meanwhile against the core branch (see the test command). Only Task 8's version floor needs the release.

---

## Part B — ukb-atlas

### Task 4: `ukb.raycast`

**Files:**
- Create: `src/ukb/raycast.py`
- Test: `tests/test_raycast.py` (`pytest.importorskip("pyvista")`)

**Interfaces:**
- Produces:
  - `ray_surface(surf: pv.PolyData) -> Callable[[np.ndarray, np.ndarray], np.ndarray]`, core's `RaySurface`: `(origins (..., 3), directions (..., 3)) -> lam (...)`, in units of the direction's length.
  - `nearest_point(surf: pv.PolyData) -> Callable[[np.ndarray], np.ndarray]`.
  - Constants `BEHIND = 10.0`, `REACH = 150.0`, `AHEAD_TOL = 0.05`, `GRAZE = 1.0` (mm).
  - Rule: on the segment from `BEHIND` before the origin to `REACH` past it (vtkOBBTree `IntersectWithLine`), return:
    - the smallest `lam` with `lam >= -AHEAD_TOL / |d|`; else
    - the largest `lam` behind the origin; else
    - if the nearest surface point is within `GRAZE`, its projection `(cp - o) @ d / |d|^2`; else NaN.

- [ ] **Step 1: Write the failing tests**

On `pv.Sphere(radius=10, theta_resolution=200, phi_resolution=200)`:
- a ray from the centre along `(1, 0, 0)` gives `10 ± 0.05`;
- the same along `(2, 0, 0)` gives `5 ± 0.025`, in units of the direction;
- a ray from `(10, 0, 0)` outward gives `0 ± 0.05`;
- a ray from `(10.5, 0, 0)` along `(0, 1, 0)`, grazing and outside, gives NaN;
- a ray from `(9.9, 0, 0)` along `(0, 0, 1)` gives about `sqrt(100 - 9.9**2)`, ±0.1 (the near crossing ahead);
- a ray from `(5, 0, 0)` along `(1, 0, 0)` gives `5 ± 0.05`: the near crossing, not the far one.

`nearest_point` of `(20, 0, 0)` is `(10, 0, 0)` ± 0.05. Shapes `(..., 3)` are kept: an input of shape `(2, 3, 3)` gives `(2, 3)`.

- [ ] **Step 2: Run them.** Expected: FAIL, `ModuleNotFoundError: ukb.raycast`.

- [ ] **Step 3: Implement** with lazy `import vtk` / `pyvista` inside the functions (`vtk` comes with pyvista).

- [ ] **Step 4: Run them.** Expected: PASS.

- [ ] **Step 5: Commit** `raycast: ray casts and nearest points on triangle surfaces`

### Task 5: Clipped BiV surfaces and region edges (`meridian`)

**Files:**
- Modify: `src/ukb/meridian.py`
- Test: `tests/test_meridian.py`

**Interfaces:**
- Produces:
  - `RAY_MARGIN = 5.0`.
  - `clipped_biv(points, level, origin, normal, where) -> ClippedBiV`, a NamedTuple with:
    - `endo`, `outer`: as `clipped_lv`, which it calls;
    - `rv_endo_rays`: `RV_FREEWALL` clipped `RAY_MARGIN` above the plane;
    - `rv_epi_rays`: `RV_EPI` clipped `RAY_MARGIN` above the plane;
    - `rv_epi`: `RV_EPI` clipped at the plane.
  - `region_edge(outer, region_a: str, region_b: str, surface: MeridianSurface, f: Frame, where: str) -> EdgeCurve`. Regions are names from `REGIONS_OUTER`. It returns core's `cardiac_geometries_core.structured.biv.EdgeCurve`, with the ends exactly at `t = 1` and oriented from the end with the larger theta. Each point's `t` comes from the nearest of 4001 samples on its meridian.

- [ ] **Step 1: Write the failing tests** (mean ED, default plane moved 10 mm toward the apex):
  - `clipped_biv` gives 5 surfaces of one component each.
  - The rims of `rv_*_rays` lie 5 mm above the plane: their highest point is `5 ± 1e-6` mm above it.
  - `region_edge(outer, "RV_SEPTUM", "SEPTAL_BRIDGE", ...)` (the cavity edge) and `region_edge(outer, "SEPTAL_BRIDGE", "LV_EPI", ...)` (the wall edge) have `edge([0, 1])[:, 0] == 1`.
  - Their lengths are 150–250 mm, and `ends[0] > ends[1]`.
  - Every `surface.point(*edge(s).T)` lies within 0.5 mm of the region boundary polyline.
  - The cavity edge's ends lie inside the wall edge's ends (`wall.ends[0] > cav.ends[0] > cav.ends[1] > wall.ends[1]`).
  - `region_edge` on a hand-made outer surface whose `RV_SEPTUM` is two patches raises `ValueError` matching "one open curve" and the `where` text.

- [ ] **Step 2: Run them.** Expected: FAIL (no `clipped_biv`).

- [ ] **Step 3: Implement.** Reuse `_polydata` and `template.extract` to clip the RV sheets with `surf.clip(normal, origin + RAY_MARGIN * normal, invert=True)`. `region_edge` follows the spike's `region_boundary` plus `edge_curve`: shared triangle edges of the two regions, chained, theta unwrapped.

- [ ] **Step 4: Run `tests/test_meridian.py`.** Expected: PASS.

- [ ] **Step 5: Commit** `meridian: clipped BiV surfaces and region edges as core edge curves`

### Task 6: `hexmesh.build_clipped_biv`

**Files:**
- Modify: `src/ukb/hexmesh.py`
- Test: `tests/test_hexmesh.py`

**Interfaces:**
- Consumes: Tasks 2–5.
- Produces:
  - `CLIPPED_BIV_MARKERS = {"LV_ENDO": (2, 1), "RV_ENDO": (2, 2), "EPI": (2, 3), "BASE": (2, 4), "Wall": (3, 5)}`.
  - `BIV_HEX_BASE_OFFSET = 10.0`, `BEND_DISTANCE = 10.0`, `BASE_TURN = 0.5`.
  - `build_clipped_biv(points, origin, normal, refine=0, layers=None, order=1, where="the shape") -> Mesh`.
    - `origin`/`normal` are the base plane itself: the caller applies the offset.
    - Role names passed to core: `{"LV_ENDO": "LV_ENDO", "SEPTUM": "RV_ENDO", "RV_FREEWALL": "RV_ENDO", "LV_EPI": "EPI", "RV_EPI": "EPI", "BASE": "BASE"}`.
    - Core's errors are re-raised as `ValueError(f"{where}: {e}; move the plane toward the apex (clip --origin-*)")`.
    - Then `check_quality(mesh, where)`.

- [ ] **Step 1: Write the failing tests.** Fixture `biv_plane` is the default plane moved 10 mm toward the apex.
  - `_assert_clipped_biv(mesh, plane)`:
    - worst scaled Jacobian > 0.1;
    - groups equal `CLIPPED_BIV_MARKERS`;
    - `BASE` nodes within 1e-6 of the plane, and no node above it;
    - `check_facets_outward`;
    - cell type `hexahedron`.
  - Mean ED, and modes 0–2 at ±1.5 std: `_assert_clipped_biv`.
  - Modes 0 and 1 at ±3 std, and the mean ES: build and pass `_assert_clipped_biv`, or raise a `ValueError` containing `where`.
  - `LV_ENDO`, `RV_ENDO` and `EPI` nodes lie within 0.1 mm of the clipped atlas surfaces (`LV_ENDO`; `RV_SEPTUM` ∪ `RV_FREEWALL`; `LV_EPI` ∪ `RV_EPI`).
  - Order 2 and `layers=4` build and pass the gate; `refine=1` builds.
  - With the default plane (no offset), the mean ED raises `ValueError` containing "toward the apex".

- [ ] **Step 2: Run them.** Expected: FAIL (`build_clipped_biv` missing).

- [ ] **Step 3: Implement**, mirroring `build_clipped_lv`. The refine level is `max(2, refine + 1)`, and `size` is `cell_size(points, refine)`. Pass `base_normal=normal`, `lv_layers=layers`, `base_turn=BASE_TURN`, `bend_distance=BEND_DISTANCE`, `rv_epi_nearest=raycast.nearest_point(c.rv_epi)`, and the ray surfaces on `rv_endo_rays` and `rv_epi_rays`. Assemble with `CLIPPED_BIV_MARKERS`.

- [ ] **Step 4: Run `tests/test_hexmesh.py`.** Expected: PASS. If a ±1.5 shape fails the 0.1 bar, investigate with systematic-debugging; the spike measured 0.14–0.16.

- [ ] **Step 5: Commit** `hexmesh: clipped BiV hexahedral mesh on core's BiV layout`

### Task 7: CLI dispatch

**Files:**
- Modify: `src/ukb/hexmesh.py` (`create_clipped_hex_mesh`), `src/ukb/mesh.py` (help text)
- Test: `tests/test_hex_cli.py`

**Interfaces:**
- `create_clipped_hex_mesh`:
  - `lv` → `build_clipped_lv`, as today.
  - `biv` → `build_clipped_biv` with `origin - BIV_HEX_BASE_OFFSET * normal`, logging "base plane {BIV_HEX_BASE_OFFSET} mm below the clip plane".
  - Other geometries raise `ValueError` naming `lv` and `biv`.
- `--cell-type` help: "…biv and lv geometries, also --clipped".

- [ ] **Step 1: Write the failing tests**
  - Replace `test_clipped_hex_biv_raises` with `test_clipped_biv_hex_cli`. It runs `surf` (biv) → `clip` → `mesh --clipped --cell-type hex`, then checks:
    - meshio reads `ED_clipped.msh` with cells `{"hexahedron", "quad"}`;
    - `field_data` equals `{"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2), "BASE": (4, 2), "Wall": (5, 3)}`;
    - the maximum signed distance of the nodes from `clip.json`'s plane is `-10 ± 1e-6` mm.
  - `biv-closed` with `--clipped --cell-type hex` raises a `ValueError` naming `lv` and `biv`.

- [ ] **Step 2: Run them.** Expected: FAIL (biv raises "only supported for the lv geometry").

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run `tests/test_hex_cli.py`, then the full ukb-atlas suite.** Expected: all pass.

- [ ] **Step 5: Commit** `mesh: --clipped --cell-type hex for the biv geometry`

### Task 8: Docs and the core floor

**Files:**
- Modify: `README.md`, `CLAUDE.md`, `docs/gallery/clipped.py`, `docs/api.rst` (add `ukb.raycast`), `pyproject.toml`

- [ ] **Step 1:** README, under "Clipped LV" (rename the section "Clipped hexahedral meshes"):
  - the biv workflow;
  - its groups;
  - the 10 mm offset and why: the RV wall at the insertion runs along the LV normal near the base.
- [ ] **Step 2:** CLAUDE.md: the clipped BiV hex path, `raycast`, and the offset, next to the clipped LV entry.
- [ ] **Step 3:** Gallery: add the clipped BiV hex mesh beside the clipped LV one in `docs/gallery/clipped.py`.
- [ ] **Step 4:** Build the docs with a cut-down ToC, or run the gallery script directly.

  Expected: it runs without errors.
- [ ] **Step 5:** After Henrik confirms core 2.3.0 is released, set `cardiac-geometries-core>=2.3` in `pyproject.toml`. Then run the full suite against the released core: a scratch worktree of tag `v2.3.0` on `PYTHONPATH`. Run `pre-commit run --all-files`.

  Expected: all pass.
- [ ] **Step 6: Commit** `docs: clipped BiV hexahedral mesh; require cardiac-geometries-core>=2.3`
