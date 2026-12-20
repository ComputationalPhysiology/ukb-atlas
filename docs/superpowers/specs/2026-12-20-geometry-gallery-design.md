# Geometry gallery for ukb-atlas — short design

Date: 2026-12-20. Approved by Henrik in conversation ("yes, go ahead with the gallery").

## Intent

Show every mesh ukb-atlas can make, the way cardiac-geometries-core's gallery shows its generators
(`docs/gallery/` there): one row of linked, interactive 3D views per variant, surfaces coloured by
physical group, same colour for the same group across a row. The hexahedral meshes of
`mesh --cell-type hex` are new, so the gallery is also where users see them next to the tetrahedra.

## Goals

- Index page explaining the views, with a support table:

  | geometry | tet (gmsh) | hex (structured) |
  |---|---|---|
  | `biv` | ✓ | ✓ |
  | `lv` | ✓ | ✓ |
  | `biv-closed`, `lv-closed` | ✓ | – |
  | `biv` clipped | ✓ | – |

- One page per geometry: `biv`, `lv`, closed (`biv-closed` and `lv-closed`, one row each), clipped
  `biv`. Each shows the commands that make the mesh (CLI) and a row: tet next to hex where hex
  exists; mean ED shape, refine 0, default `char_length` (5).
- A shapes page: hex `biv`, one row mean / mode 0 at −1.5 std / mode 0 at +1.5 std, one row ED / ES.
- `demo_dolfinx.py` gets a short hex section: make a hex mesh and read it into DOLFINx.
- The gallery is in `_toc.yml`; the docs build stays `jupyter-book build -W --keep-going .`.

## Non-goals

- No change to the docs workflow (container, xvfb) beyond what the gallery needs.
- No order-2 or refine > 0 views (pages must stay light).
- No new API in `src/ukb` for the gallery.

## Approaches

1. **Adapt core's helper (chosen).** Copy core's `gallery_helpers.py` (meshio → pyvista grids,
   marker colours, vtk.js export in an iframe `srcdoc`, HTML titles and legend) and replace its
   generator call by running ukb-atlas's own `surface.main` / `clip.main` / `mesh.main` into a
   temporary folder. Same look as core; works on the static site without a kernel.
2. Static screenshots (`plotter.screenshot`). Lighter pages, but not interactive and not like core.
3. A shared gallery package used by both repos. Avoids the copy, but adds a dependency and a release
   for a docs helper; not worth it for ~200 lines.

## Decisions left to the builder (made here)

- Helper API: `build(geometry, cell_type="tet", case="ED", mode=-1, std=1.5, clipped=False) -> Path`
  and `show_row(cases: list[tuple[str, dict]])`, each case a panel title and `build` kwargs.
- The atlas is downloaded once into the default cache (`~/.ukb`); gmsh/meshio output is kept off
  the page; ukb log warnings (e.g. the 0.03 quality warning for extreme shapes) are silenced.
- Pages are jupytext `.py` files like core's (`remove-cell` imports, `remove-input` views).
- `docs` extra gains `meshio` and `matplotlib`, which the helper imports directly.
