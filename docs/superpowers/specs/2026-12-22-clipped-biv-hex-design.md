# Clipped BiV hexahedral mesh — design

Date: 2026-12-22. Status: draft for review.

## Intent

`ukb-atlas mesh --clipped --cell-type hex` makes a hexahedral LV with a flat base, but refuses the
`biv` geometry. Simulations of both ventricles want the same: a hex mesh whose base is a plane,
so base boundary conditions apply as on the clipped tetrahedral BiV mesh. This design adds the
clipped hex mesh for the **biv** geometry. It uses the BiV block layout of
cardiac-geometries-core (`structured.biv_surface_blocks`, core 2.2), which needs three small
extensions in core (a core 2.3 release).

## Goals

- `ukb-atlas surf` → `ukb-atlas clip` → `ukb-atlas mesh --clipped --cell-type hex` on a `biv`
  folder writes `{case}_clipped.msh`: hexahedra only, the base flat.
- The base lies on the clip plane **moved 10 mm toward the apex** (`BIV_HEX_BASE_OFFSET`). The
  default plane cannot be meshed with this layout (see Approaches); Henrik accepted 10 mm.
- Physical groups as the clipped BiV tet mesh: `LV_ENDO` 1, `RV_ENDO` 2, `EPI` 3, `BASE` 4
  (surfaces), `Wall` 5 (volume).
- Same quality gate as the other hex meshes: raise on any non-positive scaled Jacobian, warn below
  `WARN_SCALED_JACOBIAN` (0.03).
- Order 1 and 2; cell size from `surf --refine` as for the clipped LV.

## Non-goals

- Meshing up to the default plane (needs a different layout at one end of the RV insertion; not
  planned).
- The closed geometries (`biv-closed`), and `--case both`.
- Making the offset or the ray bending configurable from the CLI.

## Anti-goals

- A base that is not flat, or mixed cell types.
- A mesh that silently changes the shape: the endo and epi faces lie on the clipped atlas surfaces.
- A folded mesh written to disk: every failure raises, naming the shape and suggesting to move
  the plane toward the apex.
- Changing `biv_ellipsoid`'s output in core: the new core arguments default to today's behaviour.

## Constraints

- Tetrahedra stay the default; hexahedra are opt-in (`--cell-type hex`).
- pyvista stays optional and lazily imported; the clipped hex paths need it (as `clip` does), not
  gmsh.
- cardiac-geometries-core stays a required dependency, raised to `>=2.3` once core 2.3.0 is out.

## Approaches considered

Spiked on the mean ED shape and PCA modes 0–2 at ±1.5 std, refine 0 (scripts in the conversation
of 2026-12-22).

What fits without change: the UKB outer LV wall has the layout's three regions, so the layout's
two edges are template region boundaries. The septum (inside the cavity edge) is `RV_SEPTUM`; the
band between the edges is `SEPTAL_BRIDGE`; the rest is `LV_EPI`. The cavity edge is the
`RV_SEPTUM`/`SEPTAL_BRIDGE` boundary (the RV insertion line), and the wall edge is the
`SEPTAL_BRIDGE`/`LV_EPI` boundary (the epicardial seam). On the clipped mean shape both are single
U-curves ending on the plane (193 and 209 mm long). The RV free wall is the rays from the septum
to `RV_FREEWALL` (RV endo) and `RV_EPI`.

What does not fit: for the top 10–15 mm the RV wall at the insertion runs out along the LV's
normal. The layout's rays from the cavity edge then travel 12–32 mm inside the wall instead of
crossing its ~3 mm, and the junction wedge folds. Also, the UKB RV cavity is 30–45 mm deep along
the rays, so the layout's turn of the rays into the base plane (over the top 25% of the height)
makes neighbouring rays cross.

1. **Clip lower, layout as is** (plus the turn over 50% of the height). Meshes all 7 shapes with
   the plane 15 mm lower; worst scaled Jacobian 0.05–0.16.
2. **Bend the rays near the cavity edge** toward the nearest point of the RV epicardium (chosen).
   With the plane 10 mm lower: all 7 shapes mesh, worst 0.14–0.16, median 0.83–0.86,
   7400–8100 hexes, ~5 s each, base flat to 2e-8 mm. 5 mm lower: 4 of 7.
3. **A different layout at the base end of the insertion**, to reach the default plane. There the
   nearest RV-epicardium point lies 90–97° from the LV normal (the wall leaves the septum
   edge-on), so no choice of ray direction works. Not spiked; a larger design.

Henrik picked 2 with the plane 10 mm lower.

## Core changes (cardiac-geometries-core 2.3.0)

All in `structured/biv.py`; all new arguments are keyword-only and default to today's behaviour.
`biv_ellipsoid`'s mesh must stay identical (a test compares node coordinates).

- `biv_surface_blocks(..., base_turn=0.25, rv_epi_nearest=None, bend_distance=0.0)`:
  - `base_turn`: the fraction of the height (base to LV apex) over which the free-wall rays turn
    into the base plane (today fixed at 0.25).
  - `rv_epi_nearest`: callable `points (..., 3) -> points (..., 3)`, the nearest point on the RV
    epicardium. With `bend_distance > 0`, a ray starting at distance `r` (3D) from the cavity edge
    on the LV epicardium is `(1 - a) n + a g` normalised, where `n` is today's LV-epicardium
    normal, `g` the unit vector toward `rv_epi_nearest` of the start, and `a` the smoothstep of
    `1 - r / bend_distance` clipped to [0, 1]. The turn into the base plane is applied after this.
    `bend_distance > 0` without `rv_epi_nearest` raises `ValueError`.
  - The distance to the cavity edge is measured against the cavity edge sampled on `lv_epi`
    (scipy's `cKDTree`; scipy is a core dependency since 2.2).
- `RaySurface` contract: today "the largest `lam` … where the ray leaves the surface". It becomes:
  the crossing the layout means is the **first one at or past the origin**, about 0 for an origin
  on the surface. That matches `ellipsoid_ray` for every origin the layout uses (inside, or on,
  the ellipsoid), so `ellipsoid_ray` is unchanged; only the docstring changes.
- The junction's snap onto the RV epicardium (`on_rv_epi`) must not turn a NaN into the mesh: if
  `rv_epi` misses at the junction's two ends, raise the existing "free-wall ray misses" error
  instead (today it produces NaN points that fail later with a fold message). This is the
  deferred minor from the core 2.2 review.

## ukb-atlas

### Inputs and the plane

- As the clipped LV: read the atlas nodes (`surface.read_hex_inputs`) and the plane (`clip.read_plane`).
  The base plane is `origin - BIV_HEX_BASE_OFFSET * normal` (10 mm), logged at info level with
  the offset. `clip` itself is unchanged: its PLY files and `clip.json` keep the default plane
  (they serve the tet mesh).

### Surfaces (`meridian`, extended)

- Refine (`smooth.refine(points, max(2, refine + 1))`) and clip with the base plane:
  - `LV_ENDO` (one cup);
  - the outer LV wall `LV_EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE` (one cup, `region` cell data), as for
    the clipped LV;
  - `RV_FREEWALL` and `RV_EPI`, each clipped `RAY_MARGIN` = 5 mm **above** the base plane, so that
    rays in the base plane still hit them; and `RV_EPI` clipped at the base plane, for
    `rv_epi_nearest`.
- Shared coordinates: `meridian.frame` on the clipped endocardium and a `MeridianSurface` for the
  endocardium and the outer wall, as today.
- Edges: `meridian.region_edge(outer, region_a, region_b, surface_map, frame) -> EdgeCurve`. The
  boundary between the two regions' triangles, ordered into one polyline; raise `ValueError`
  (naming the shape) unless it is one open curve with both ends on the plane. Each point is
  mapped to `(t, theta)` of the outer map (theta from the frame, unwrapped; t of the nearest point
  on that meridian), the ends set to `t = 1`, `sigma` by 3D arc length, oriented from the end with
  the larger theta (core's `EdgeCurve` contract).

### Ray casting (new module `ukb.raycast`)

- `ray_surface(surf: pv.PolyData) -> RaySurface`, on a `vtkOBBTree`. For each ray, search the
  segment from `BEHIND` = 10 mm before the origin to `REACH` = 150 mm past it, and return:
  - the nearest crossing with `lam >= -AHEAD_TOL` (0.05 mm), else
  - the nearest crossing behind the origin, else
  - for a ray that grazes the surface it starts on (the nearest surface point within `GRAZE` =
    1 mm), the projection of that point onto the ray, else NaN.
- `nearest_point(surf) -> callable`, pyvista's `find_closest_cell(..., return_closest_point=True)`.
- These constants come from the spike; the builder may tune them, keeping the tests.

### Blocks and assembly (`hexmesh.build_clipped_biv`)

- `build_clipped_biv(points, origin, normal, refine=0, layers=None, order=1, where=...) -> Mesh`,
  mirroring `build_clipped_lv`. It calls core's `biv_surface_blocks` with:
  - the two maps, the two ray surfaces, the two edges, `base_normal = normal`;
  - `size = cell_size(points, refine)`;
  - `base_turn = 0.5`, `bend_distance = 10` mm, `rv_epi_nearest` on the plane-clipped `RV_EPI`;
  - `lv_layers = layers`; `rv_layers` left to core (2 at refine 0).
- Role → group: `LV_ENDO` → `LV_ENDO`; `SEPTUM` and `RV_FREEWALL` → `RV_ENDO`; `LV_EPI` and
  `RV_EPI` → `EPI`; `BASE` → `BASE`; volume → `Wall`. Tags as in Goals
  (`hexmesh.CLIPPED_BIV_MARKERS`).
- Every `ValueError` from core is re-raised with `where` and the hint to move the plane toward
  the apex (`clip --origin-*`). Then `check_quality`, then `write_msh` to `{case}_clipped.msh`.
- `create_clipped_hex_mesh` dispatches on the geometry: `lv` → `build_clipped_lv` (unchanged),
  `biv` → `build_clipped_biv`, others raise as today.

### CLI

- `mesh --clipped --cell-type hex` accepts `biv` folders. `--layers` sets the LV wall's cells, as
  for the clipped LV. The help text and the existing "only supported for the lv geometry" error
  change accordingly.

## Testing

- Mean ED and PCA modes 0–2 at ±1.5 std, ED: builds; worst scaled Jacobian > 0.1 (spike:
  0.14–0.16); hexahedra only; all `BASE` nodes within 1e-6 mm of the base plane and no node above
  it; groups and tags as in Goals; outward facets; `LV_ENDO`, `RV_ENDO` and `EPI` nodes within
  0.1 mm of the clipped atlas surfaces.
- Modes 0 and 1 at ±3 std, and the mean ES: build, or raise a `ValueError` naming the shape;
  never a folded mesh.
- Order 2 builds and passes the gate; `--layers` and `--refine 1` build.
- `region_edge`: raises on a boundary that is not one open curve.
- `raycast`: on a sphere, rays from inside, from the surface, and grazing return the expected
  distances; a miss is NaN.
- CLI: `surf` → `clip` → `mesh --clipped --cell-type hex` on a biv folder writes `ED_clipped.msh`,
  readable by meshio, base 10 mm below `clip.json`'s plane.
- Core: `biv_ellipsoid` unchanged by the new defaults (node coordinates equal);
  `bend_distance > 0` without `rv_epi_nearest` raises; a junction miss raises the "misses" error.

## Docs

- README: the clipped BiV hex workflow, its groups, and the 10 mm offset with the reason.
- Gallery: add the clipped BiV hex mesh to the clipped page.
- CLAUDE.md: the clipped BiV hex path, `raycast`, and the offset.
- Core: changelog and docstrings for the three arguments.

## Order of work

1. Core: the three changes, released as 2.3.0 (Henrik's bump).
2. ukb-atlas: require `cardiac-geometries-core>=2.3`, then the rest.

## Left to the builder

- The constants of `raycast` (as long as the tests hold), and `N_THETA` / `N_T` as today.
- Exact error message wording.
- Whether `region_edge` lives in `meridian` or a new module.

## Calls made in this design (not discussed)

- The offset is a fixed constant (10 mm), not a CLI option, and `clip`'s files keep the default
  plane.
- The groups are the tet mesh's (`RV_ENDO` and `EPI` not split by region), so the hex and tet
  meshes are interchangeable for boundary conditions.
- `bend_distance` 10 mm and `base_turn` 0.5, measured in the spike (20 mm bent too far near
  the base at 5 mm offset).
- Ray casting lives in ukb-atlas; core only takes the callables.
- The junction-miss fix is folded into the core release.
- `--layers` sets the LV wall only; `rv_layers` stays core's default.
