# Geometry gallery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An interactive geometry gallery in the ukb-atlas docs, like cardiac-geometries-core's, plus a hex section in the DOLFINx demo.

**Architecture:** `docs/gallery/gallery_helpers.py` (adapted from core's) builds each mesh with ukb-atlas's own `surface.main`/`clip.main`/`mesh.main` in a temporary folder, reads it with meshio and embeds one row of linked pyvista views (vtk.js in an iframe) per variant. Jupytext pages call it.

**Tech Stack:** jupyter-book < 2, jupytext, pyvista, meshio, matplotlib, ukb-atlas, cardiac-geometries-core ≥ 2.1.

**Spec:** `docs/superpowers/specs/2026-12-20-geometry-gallery-design.md`

## Global Constraints

- Docs build: `jupyter-book build -W --keep-going .` must pass (warnings are errors).
- Meshes at refine 0, order 1, mean ED shape, default `char_length` 5 unless the page is about shape.
- No change to `src/ukb`; `docs/superpowers/*` stays excluded from the book.
- Local commands put the branch first: `PYTHONPATH=$PWD/src:$PYTHONPATH` (extend, never replace) and a `ukb-atlas` wrapper on `PATH` that runs the branch's CLI (the installed one is stale).
- Never apt-install packages that pull in OpenMPI.

## Review Focus

- A hex row for a shape that warns (mode 0 at ±1.5 std) must still render: warnings silenced, no exception.
- Closed geometries have interior facet groups (LV_ENDO between wall and cavity); the views show them coloured, hidden inside — acceptable, not an error.
- The clipped row needs `clip` before `mesh --clipped`; the helper runs it.
- A docs build on a machine without the atlas cached downloads it once (the first page), not per panel.
- The demo's hex section uses the same `dolfinx.io.gmshio` API as the rest of the demo (CI runs DOLFINx 0.9).

---

### Task 1: Gallery helper and pages

**Files:**
- Create: `docs/gallery/gallery_helpers.py`, `docs/gallery/index.md`, `docs/gallery/biv.py`, `docs/gallery/lv.py`, `docs/gallery/closed.py`, `docs/gallery/clipped.py`, `docs/gallery/shapes.py`
- Modify: `_toc.yml` (new part "Geometry gallery" first, index with the five pages as sections), `pyproject.toml` (`docs` extra: add `meshio`, `matplotlib`)

**Interfaces:**
- Produces: `build(geometry: str, folder: Path, *, cell_type="tet", case="ED", mode=-1, std=1.5, clipped=False) -> Path` and `show_row(cases: list[tuple[str, dict]]) -> None` (title, `build` kwargs per panel).

- [ ] **Step 1:** Write `gallery_helpers.py`: core's `_grid`, `_embed`, `_row_html`, `load_mesh` verbatim; `build` runs `surface.main(folder, geometry=..., case=..., mode=..., std=...)`, then `clip.main(folder, case=...)` if clipped, then `mesh.main(folder, case=..., clipped=..., cell_type=...)`, returning `folder / f"{case}{'_clipped' if clipped else ''}.msh"`; `show_row` builds each panel in its own temporary folder with stdout redirected and `logging` at ERROR, then lays out the row as core does.
- [ ] **Step 2:** Smoke-test the helper outside jupyter: `python -c` that calls `show_row` for a biv tet/hex row with IPython `display` patched to collect output. Expected: one HTML string containing `<iframe` and the legend names `LV_ENDO … Wall`.
- [ ] **Step 3:** Write the index and the five pages (spec's rows; each page shows the `ukb-atlas` commands in a ```bash block).
- [ ] **Step 4:** Add the gallery to `_toc.yml` and the extra to `pyproject.toml`.
- [ ] **Step 5:** Build the gallery pages: temporarily point a copy of `_toc.yml` at only the gallery (or build the whole book if the demo runs), `jupyter-book build -W --keep-going .`. Expected: build succeeds; open `_build/html/docs/gallery/biv.html` and check two panels and the legend.
- [ ] **Step 6:** Commit.

### Task 2: Hex section in the DOLFINx demo, README pointer

**Files:**
- Modify: `docs/demo_dolfinx.py` (after the first mesh: `ukb-atlas mesh data-mean --cell-type hex`, load with `gmshio.model_to_mesh`, print markers, plot facet tags), `README.md` (one line pointing to the gallery in the hex section), `docs/api.rst` (add `ukb.hexmesh`)

- [ ] **Step 1:** Add the section, using the demo's own load/plot code pattern.
- [ ] **Step 2:** Verify the same read with DOLFINx 0.12 locally (`dolfinx.io.gmsh.model_to_mesh`) in a scratch script: hexahedral cells, 8 physical groups.
- [ ] **Step 3:** Run pre-commit (`ruff`, `ruff format`; mypy's three `docs/demo_dolfinx.py` gmshio errors are pre-existing) and the ukb test suite.
- [ ] **Step 4:** Commit.
