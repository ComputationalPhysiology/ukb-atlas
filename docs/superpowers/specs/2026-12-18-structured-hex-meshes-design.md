# Structured hexahedral UKB meshes — design

Date: 2026-12-18. Piece 4 of the hexahedral-mesh work across the cardiac toolchain (core → ukb-atlas →
cardiac-geometriesx → fenicsx-ldrb → cardiac-coordinates).

## Intent

Henrik is writing a paper that shows what the toolchain can do, and does not want "no hexahedral meshes"
to be a limitation; users ask for hexahedra too. cardiac-geometries-core 2.x makes structured hexahedra
for the idealised shapes. This piece does the same for the UK Biobank atlas shapes, so a
patient-like biventricular mesh can be hexahedral. cardiac-geometriesx (piece 1) will then pass a cell
type through `ukb()` to `ukb-atlas mesh`.

## Goals

- `ukb-atlas mesh FOLDER --cell-type hex` writes a conforming, all-hexahedral mesh to the same file the
  tetrahedral path writes (`{case}.msh`), for the `biv` and `lv` geometries, the `ED`, `ES` and `both`
  cases, every `surf --refine` level, and element orders 1 and 2.
- The physical groups have the same names as the tetrahedral mesh of the same geometry, so
  cardiac-geometriesx's `transform_markers` works unchanged.
- Hexahedra need neither gmsh nor pyvista: numpy and scipy (already dependencies) plus
  cardiac-geometries-core.
- No inverted element is ever written: a mesh that fails the quality checks raises a clear error and
  writes no file.

## Non-goals

- Clipped hex meshes (`--clipped`) — later, as their own piece (the likely route warps the basal layers onto
  the cutting plane). `--cell-type hex --clipped` raises a clear error now.
- Closed geometries (`biv-closed`, `lv-closed`): filling the cavities with hexahedra is not planned;
  hex raises a clear error for them.
- Tetrahedra by splitting hexahedra. The tetrahedral path stays gmsh, unchanged, and stays the default.
- Mixed hex/tet meshes.

## Anti-goals

- A hex path that needs gmsh, or that changes the tetrahedral path's output.
- New physical-group names that cardiac-geometriesx does not know.
- Silently writing a poor mesh: low quality must be visible (logged), invalid quality must be an error.

## Constraints

- Python ≥ 3.11, ruff (line 100, E/F), numpydoc, module loggers; lazy imports of optional extras.
- CLI convention (CLAUDE.md): argparse dest names must match `mesh.main`'s keyword arguments.
- The pipeline stays file-based: `mesh` reads only what `surf` wrote into the folder.
- New dependency: `cardiac-geometries-core>=3.0` (numpy-only; gmsh is its optional extra). Reuse its
  `structured` package — `Mesh`/`PhysicalGroup`, `write_msh` (MSH 2.2, also order 2), `scaled_jacobians`,
  `check_conforming` and the group checks — rather than copying them.
- Two checks this needs exist in core only as test helpers: outward boundary facets
  (`tests/structured/_helpers.py::assert_facets_outward`) and Jacobians at the Gauss points of order-2
  cells (`scaled_jacobians` checks corners only). **My call:** make both public functions of
  `cardiac_geometries_core.structured.quality` in a small core PR first, released with the
  `mesh_backend` rename as core 3.0.0; ukb-atlas then requires `>=3.0`.

## Approaches considered

- **A. Structured hexahedra from biv-me's control elements, numpy only (chosen by Henrik).** The atlas
  template is the subdivision of a coarse control mesh whose elements span the wall; map each element to a
  block of hexahedra and fill the RV insertion junctions with structured patches. Regular, high quality,
  no gmsh. Cost: new code; clipping later needs extra work.
- B. The same block layout through gmsh's transfinite meshing. Same result, but depends on gmsh's
  geometry kernel, which Henrik distrusts across gmsh upgrades. Rejected.
- C. Split each gmsh tetrahedron into four hexahedra. Works for every variant at once, but the hexahedra
  are distorted and unstructured — not what the paper should show. Rejected.

## What the spike established (mean shape and modes 0–5, 9 at ±3 std)

- 187 control elements. 167 span the wall, each with an inner face (xi3 = 0) and an outer face (xi3 = 1)
  among the 354 control faces that `smooth.face_grids` assembles (5 × 5 nodes each):
  44 septum (LV_ENDO → RV_SEPTUM), 52 LV free wall (LV_ENDO → LV_EPI), 71 RV free wall
  (RV_FREEWALL → RV_EPI). Their two faces share the (xi1, xi2) grid, so pairing node (i, j) of the inner
  face with node (i, j) of the outer face gives straight through-wall lines.
- 20 elements have one face only, on RV_EPI: a strip one element (4 cells) wide that forms **one closed
  ring** of 20 elements around the RV's attachment to the LV — down the anterior insertion, round the
  apical side, up the posterior insertion and back across the base between the valves (every strip
  element has exactly two strip neighbours along the ring).
- Mapping the 167 elements to 4 × 4 × L hexahedra gives one connected, conforming mesh: no inverted
  hexahedra; minimum scaled Jacobian 0.21 for the mean shape (L = 3), ≥ 0.08 over the modes tried at
  ±3 std (L = 4; worst mode 3, +3 std).
- The gap under the strip (the junction): its cross-section is a four-sided region with corners
  A (LV/RV epicardial seam, `tpl.epi_seam`), B (where the LV free wall and septum meet on LV_ENDO),
  C (the RV insertion line, `tpl.insertion`) and D (where the RV free wall meets the strip on RV_EPI).
  Sides: AB the LV free wall's end (L cells), BC the septum's end (L), CD the RV free wall's end (L),
  DA the strip (4 cells at refine 0). Along the ring the walls and the strip are conforming
  (80 columns). Since the strip is a closed ring the junction has no ends: its fill is one periodic
  sweep of the same cross-section layout around the ring.
- The template's `SEPTAL_BRIDGE` triangles are exactly the diagonal AC: their 160 nodes are the 80
  insertion nodes and the 80 seam nodes.
- Every other open side face is a through-wall face at the base on a valve rim: LV free wall on `MV`
  and `AV`, RV free wall on `TV` and `PV` (each rim's template triangles share the face's inner and outer
  edges). The septum has no open faces except those bordering the junction. (Mid-wall layers have no
  template nodes; label them by the column they belong to.)

## Decisions

Henrik's:

- Approach A; scope `biv` and `lv` now, clipped later, closed not planned.
- Reuse cardiac-geometries-core's structured mesh container, writer and quality checks.

Mine (Henrik can overrule while reading):

1. **Interface.** `mesh` gets `--cell-type {tet,hex}` (default `tet`, like core's CLI) and `--layers N`
   (hexahedra through the wall, hex only; default 4·2^refine, see 4). For hex, `--char_length_max/min` do not apply
   (log that they are ignored if given non-default); `--order` 1 or 2 (3+ is a clear error for hex).
   `mesh.main` gets matching keyword arguments (`cell_type="tet"`, `layers=4`).
2. **Inputs.** `surf` also writes the atlas node coordinates of each case (`{case}_nodes.npy`,
   5810 × 3) and records the file in `surfaces.json`, together with the geometry and refine level (already
   in the manifest or `parameters.json`). The hex path reads these, not the STL files. A folder written by
   an older `surf` (no node file) gets an error saying to rerun `surf`.
3. **In-plane resolution follows `surf --refine`.** Each control face gets n = 4·2^refine cells per side,
   with surface nodes placed on `smooth`'s per-face cubic splines (`smooth.evaluate`), so refine 0 uses
   the atlas nodes exactly and the hex surface matches the refined STL surfaces. One knob controls both
   meshes.
4. **Through the wall:** L layers, interior nodes linear between the paired inner and outer surface
   points (for order 2 also the mid-nodes). Default L = n = 4·2^refine, so refinement is uniform in all
   three directions and the junction patches are all (L/2) × (L/2). A given L must be even and satisfy
   3L ≥ n + 4 (the junction counts in 5); otherwise a clear error lists the smallest valid value
   (4 at refine 0, 4 at refine 1, 8 at refine 2, 12 at refine 3).
5. **Junction fill:** split each junction's cross-section along AC into triangles ABC and ACD, and mesh
   each triangle as three quadrilateral patches around an interior point (the standard
   triangle-to-three-quads split), the same in every cross-section, so the hexahedra are these patches
   swept along the junction. The diagonal AC gets m cells. A triangle with side counts (a, b, c) splits
   into patches of sizes (a+c−b)/2, (a+b−c)/2, (b+c−a)/2, so for ABC = (L, L, m) and ACD = (m, L, n):
   both sums must be even and every patch size ≥ 1, i.e. 2 ≤ m ≤ 2L − 2 and m ≥ n − L + 2, which is
   possible exactly when L is even and 3L ≥ n + 4. With the default L = n, m = L and every patch is
   (L/2) × (L/2). For other valid L the builder picks m within these bounds (closest to L).
   Why the diagonal: the `lv` geometry is the LV free wall + septum + triangle ABC, closed by the
   bridge faces on AC — the same `SEPTAL_BRIDGE` surface its tetrahedral mesh has.
6. **Physical groups**, same names as the tetrahedral meshes:
   - `biv`: `LV_ENDO`; `RV_ENDO` (RV_SEPTUM and RV_FREEWALL faces); `EPI` (LV_EPI, RV_EPI and the
     strip faces); `MV`, `AV`, `TV`, `PV` (the through-wall faces at the base, by the valve rim each lies
     on); volume `Wall`.
   - `lv`: `LV_ENDO`, `EPI` (LV_EPI), `RV_SEPTUM`, `SEPTAL_BRIDGE` (AC faces), `MV`, `AV`; volume `Wall`.
   - Physical ids: the same ids the tetrahedral mesh of that geometry gets (the builder reads how
     `generate_mesh` numbers them and matches it).
   - Every boundary face belongs to exactly one surface group; a face with no group is a build error.
   (The spike's census: the open faces are the junction-free walls' valve rims only, so this holds.)
7. **Quality gate:** build in memory; run core's conformity, outward-facet and group checks and the
   scaled Jacobian (at corners; for order 2 also at Gauss points). Any non-positive value raises a
   `ValueError` naming the shape (mode/std or score), the case and the worst element's position, and no
   file is written. Log the minimum and the 1st percentile of the scaled Jacobian; warn below 0.1.
8. **Version:** ukb-atlas minor release (2.2.0); README and CLAUDE.md (architecture section) describe the
   hex path.

## Testing (what must be shown, the builder picks the form)

- Conformity, orientation (outward boundary facets), every boundary face in exactly one group, group
  names per geometry, for `biv` and `lv`, refine 0 and 1, order 1 and 2.
- No inverted element over modes 0–5 at ±3 std (refine 0, L = 4); the mean shape at refine 0 with L = 6,
  and at refine 1 with the default L = 8 and the smallest valid L = 4.
- The `lv` hex mesh's wall is the `biv` hex mesh minus the RV free wall and triangle ACD (same nodes
  where they overlap).
- The hex surface nodes at refine 0 are the atlas nodes; at refine 1 they match the refined STL surface's
  nodes.
- The volume of the hex mesh is close to the volume the closed surfaces enclose (tet mesh volume within a
  small tolerance) — catches a missing or doubled region.
- Error paths: `--clipped`, closed geometries, odd `--layers`, `--layers` below the minimum for the refine
  level, order 3, missing node file.
- Reading the file with DOLFINx is checked in cardiac-geometriesx (piece 1); here, read it back with
  meshio and core's checks.

## Risks and open items for the builder

- The cross-section's shape varies around the ring (narrow along the insertions, different across the
  base between the valves); the spike checked only the walls' hexahedra. If the triangle-to-three-quads
  patches invert somewhere on the ring, smoothing the cross-section's interior nodes is the first remedy;
  a change of layout goes back to Henrik.
- The strip elements' local orientation flips around the ring (the seam side is i = 0 on some, i = 4 on
  others); orient each before sweeping.
- Quality at extreme shapes: the minimum scaled Jacobian reached 0.08 (mode 3, +3 std). Acceptable
  (positive); the warning threshold is the builder's to tune.

## Left to the builder

Module layout (e.g. a new `ukb/hexmesh.py`), how nodes are deduplicated, how interior nodes of the junction
patches are placed (transfinite interpolation is the natural choice; smoothing only if quality needs it),
performance, and the exact form of the tests above.
