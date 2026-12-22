# Clipped LV-only hexahedral mesh — design

Date: 2026-12-21. Status: draft for review.

## Intent

`ukb-atlas mesh --cell-type hex` builds structured hexahedral meshes of the `biv` and `lv`
geometries, but refuses `--clipped`. Simulations want a hex mesh of the LV with a **flat base**
(the clip plane), so that base boundary conditions (fixed base, springs or pressure on the base
plane, its normal) can be applied as on the clipped tetrahedral mesh. This design adds the
clipped hex mesh for the **LV-only** geometry. Clipped biv is a separate, later design.

## Goals

- `ukb-atlas surf --geometry lv` → `ukb-atlas clip` → `ukb-atlas mesh --clipped --cell-type hex`
  writes `{case}_clipped.msh`: hexahedra only, the base exactly on the clip plane.
- Physical groups `LV_ENDO` 1, `EPI` 2, `RV_SEPTUM` 3, `SEPTAL_BRIDGE` 4, `BASE` 5, `Wall` 6
  (the `lv` geometry's names, the valves replaced by `BASE`).
- Same quality gate as the unclipped hex mesh: raise on any non-positive scaled Jacobian, warn
  below `WARN_SCALED_JACOBIAN` (0.03).
- Order 1 and 2; `--layers` sets the cells through the wall.

## Non-goals

- Clipped biv hex (needs a two-cavity block layout; later design).
- Clipped LV tetrahedra (`mesh --clipped` with tets on an `lv` folder keeps raising, with a
  message pointing to `--cell-type hex`). Could follow cheaply; not asked for.
- Closed geometries (`lv-closed`).
- Sharing nodes or structure with the unclipped hex mesh: the clipped mesh is built afresh.

## Anti-goals

- A base that is only approximately flat, or stepped.
- Mixed cell types (no wedges, pyramids or tetrahedra at the cut).
- A mesh that silently changes the shape: the endocardium and epicardium of the clipped mesh
  must lie on the clipped atlas surfaces.

## Constraints

- Tetrahedra stay the default; hexahedra are opt-in (`--cell-type hex`), as today.
- pyvista and gmsh stay optional and lazily imported. The clipped hex path needs pyvista (as
  `clip` already does) but not gmsh.
- cardiac-geometries-core stays a required dependency; this needs a new public function there
  (a minor release, 2.2.0; ukb-atlas then requires `>=2.2`).

## Approaches considered

All were spiked on the mean shape and the PCA modes 0–2 at ±1.5 std (scripts and numbers in the
conversation of 2026-12-21).

1. **Cut the atlas hex mesh, flatten the stepped base** (drop cells or whole blocks past the
   plane, move the exposed faces onto the plane, with or without a pillow layer of new hexes).
   The plane is not aligned with the atlas grid, so the cut is a staircase; flattening it
   inverts cells at the steps (27–472 inverted cells, every variant). Rejected.
2. **Bend the atlas hex mesh** so its valve faces land on the plane (along grid lines, or a
   smooth squash along the plane normal). The template has no consistent apex-to-base grid
   lines (they end at its irregular corners); the smooth squash inverts cells and moves the
   epicardium up to 34 mm off the true clipped surface (the outflow tract is squashed instead of
   cut). Rejected.
3. **pyvista clip of the hex mesh**: an exact cut gives wedges, pyramids and tetrahedra at the
   base (760 for LV); `crinkle=True` keeps hexahedra but the base is stepped. Rejected (anti-goals).
4. **Clip the surfaces, then fill them with core's LV block layout** (chosen). Clip the LV
   endocardium and outer wall as the tet path does; give both cups shared coordinates around a
   long axis; build core's LV ellipsoid layout (4 wall blocks + O-grid apex cap) on these
   surfaces instead of ellipsoids. Spike: worst scaled Jacobian 0.47–0.53 (median ~0.91) over all
   shapes tried, base on the plane to 1e-8 mm, no inverted cells. The unclipped atlas hex mesh's
   worst is ~0.11.

Henrik picked 4.

## How it works (approach 4)

### Inputs and the plane

- `clip` accepts the `lv` geometry: it writes `lv_clipped.ply` and `epi_clipped.ply` (the outer
  wall: `EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE` merged) as today's biv path does, and for every
  geometry also `clip.json` = `{"case", "origin", "normal"}`. `rv_clipped.ply` is biv only.
- The clipped hex path reads the plane from `clip.json` (error if missing: "run `ukb-atlas clip`
  first"; error if its case differs from `--case`) and the atlas nodes `{case}_nodes.npy` via
  `surface.read_hex_inputs`. It does not read the PLY files: it re-clips the atlas surfaces
  itself so it can keep the region of each triangle and use finer surfaces.

### Clipped surfaces

- Refine the atlas nodes with `smooth.refine(points, max(2, refine + 1))` (`refine` from the
  manifest) and extract, per region, `LV_ENDO` and the outer wall `LV_EPI`, `RV_SEPTUM`,
  `SEPTAL_BRIDGE` (region kept as cell data).
- Clip each with the plane (pyvista `clip(..., invert=True).triangulate()`), orient its
  triangles consistently. Each must be one disc whose boundary lies on the plane.
- **Plane through the valves:** if any boundary node of a clipped surface is off the plane
  (> 1e-6 mm), raise `ValueError` naming the case and the depth of the lowest valve node, and
  suggesting to move the plane toward the apex. (The default plane is tuned for ED; at the
  mean ES it passes through the mitral and aortic valves, which reach 7.7 mm below it. With
  the plane 8–12 mm lower, ES meshes as well as ED.)

### Shared coordinates

- Long axis: from the centroid of the endocardial rim to the endocardial apex (the endocardial
  point farthest from the plane). In-plane frame `e1`, `e2` perpendicular to the axis; theta
  counter-clockwise seen from the base.
- For each of `N_THETA` angles, slice each surface with the half-plane through the axis at that
  angle; walk the slice polyline (by connectivity, not by height) from where it crosses the
  axis out to the rim; resample it at `N_T` points equally spaced in arc length. Surface point
  `(t, theta)`: bilinear in that grid (periodic in theta), `t = 0` the axis point, `t = 1` the rim.
- **Error, not a fold:** raise `ValueError` if a half-plane does not cut a surface in exactly one
  curve from the axis to the rim (a surface not star-shaped around the axis).

### Blocks (core)

- New public core function (in `cardiac_geometries_core.structured`):
  `lv_surface_blocks(endo, epi, size, *, cap_fraction=0.3, layers=None) -> list[Block]`.
  `endo`, `epi`: callables `(t, theta) -> (..., 3)` points, `t` in [0, 1] apex to base. Returns
  core's LV layout (the closed-apex case of `lv_blocks`): 4 wall blocks over theta quarters and
  the O-grid cap of disc radius `cap_fraction`, faces named `ENDO`, `EPI`, `BASE`. Through the
  wall: linear blend at equal `(t, theta)`. Cell counts from `size` as `lv_blocks` does (quarter
  of the epicardial rim, endocardial meridian from the cap, wall thickness at the base);
  `layers` overrides the cells through the wall.
- `cap_fraction` is a fixed fraction of `t`, not core's `cap_fraction(n_mu, n_quarter)`: that rule
  is tuned to ellipsoid angles and made the cap cover 97% of the atlas cup (folded). 0.3 was
  measured good (0.2: folds in some shapes; 0.4: equal).
- `lv_ellipsoid` may be refactored to use it; its output must not change.

### Assembly in ukb-atlas (`hexmesh`)

- `size`: the median edge length of the atlas `LV_ENDO` triangles divided by `2**refine` (the
  unclipped hex mesh's cell size at that refine; ~2.4 mm at refine 0).
- Assemble with core's `assemble(blocks, order, {"ENDO", "EPI", "BASE", "MYOCARDIUM"})`, then
  rename to the ukb groups: `ENDO` → `LV_ENDO`, `BASE` → `BASE`, volume → `Wall`, and split
  `EPI` by region: each face gets the region of the outer-wall triangle nearest its centre
  (`EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE`). Tags as in Goals.
- Quality gate (`check_quality`) as the unclipped mesh, then `write_msh` to
  `{case}_clipped.msh` (only after the gate passes).

### CLI

- `mesh --clipped --cell-type hex`: supported for `lv` folders; `biv` raises "clipped hex is only
  supported for the lv geometry". `--case both` raises as the tet path does (the clip is for one
  case). `--char_length_*` ignored with an info log, as for unclipped hex.
- `clip` on an `lv` folder: as above. `mesh --clipped` (tets) on an `lv` folder: raise, pointing
  to `--cell-type hex`.

## Testing

- Mean ED, PCA modes 0–2 at ±1.5: builds; no cell below 0.3; all `BASE` nodes on the plane
  (1e-6 mm); `LV_ENDO`/`EPI` nodes on the clipped atlas surfaces (distance < 1e-6 mm to the
  refined triangles); the six groups present with the tags above; outward facets.
- Mean ES with the default plane raises the "plane through the valves" error; with the plane
  10 mm toward the apex it builds.
- Order 2 builds and passes the gate.
- CLI: `surf --geometry lv` → `clip` → `mesh --clipped --cell-type hex` writes `ED_clipped.msh`,
  readable by meshio; missing `clip.json` and case mismatch raise; `biv` raises.
- core: `lv_surface_blocks` on two ellipsoid surfaces gives a valid mesh; `lv_ellipsoid` output
  unchanged.

## Docs

- README: the clipped LV hex workflow and groups; `clip` supports `lv`.
- Gallery: add the clipped LV hex mesh to the clipped page.
- CLAUDE.md: the clipped hex path and `clip.json`.

## Left to the builder

- `N_THETA` / `N_T` (spike: 360 / 201; must stay well above the cell counts).
- How the core function is split from `lv_blocks` internally.
- Exact error message wording.

## Calls made in this design (not discussed)

- `clip.json` records the plane; the hex path re-clips the atlas itself instead of reading the PLYs.
- Group names and tags (the `lv` names with `BASE` replacing the valves).
- Error, rather than a per-case automatic plane, when the plane cuts through the valves.
- Cell size from the surf `refine`; clipped surfaces refined to `max(2, refine + 1)`.
- `cap_fraction` 0.3, as a core argument.
- Region split of `EPI` by nearest triangle (the region boundaries follow cell edges, so they
  are slightly jagged).
