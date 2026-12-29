---
name: ukb-atlas-meshing
description: Generate realistic heart surfaces, gmsh meshes and labelled point clouds from the UK Biobank statistical shape atlas with ukb-atlas (the ukb-atlas command line or Python) - biventricular or LV only, with open valves, closed cavities or a flat clipped base, tetrahedra or hexahedra, for the mean shape, a PCA mode or a set of PCA scores. Use when the user wants an anatomical (not idealised) heart mesh or STL surfaces, shape variations of a population, or help with the surf, clip, mesh and points commands. For dolfinx geometries with fibers, use cardiac-geometries instead.
---

# UK Biobank heart meshes with ukb-atlas

ukb-atlas evaluates the UK Biobank shape model (a mean heart and its PCA modes, at end diastole and
end systole), writes the surfaces as STL files and meshes the wall into a gmsh `.msh` file with
named surfaces. Lengths are in mm. It makes no fibers and no dolfinx objects: a dolfinx user should
start with the skill **cardiac-geometries**, whose `ukb` generator calls this package.

Work through the five steps in order. Ask one question at a time.

Reference files (read when a step needs them):
- [install.md](install.md): pip, conda, gmsh and pyvista, and the atlas download
- [meshes.md](meshes.md): shapes, geometries and their markers, resolution, hexahedra, point clouds
- [gotchas.md](gotchas.md): commands that fail or silently give something else than intended

## Step 1: Check the environment

```bash
ukb-atlas --help
python3 -c "import importlib.metadata as m; print(m.version('ukb-atlas'))"
```

This skill describes ukb-atlas 2.4. Tetrahedral meshes also need gmsh, and `clip` needs pyvista
([install.md](install.md)). The first run downloads the atlas. Ask before you install anything.

## Step 2: Interview the user

Skip a topic when the answer is clear or would not change what you build.

1. **What the mesh is for** and what reads it. For dolfinx, hand over to **cardiac-geometries**.
2. **The shape**: the mean, one PCA mode at some standard deviations, or a list of PCA scores; at
   ED, ES or both. For many shapes with the same mesh topology, see **mesh-warping**.
3. **The geometry**: BiV or LV; with valves, with closed cavities, or clipped to a flat base.
4. **The cell type, resolution and order.**

## Step 3: Propose alternatives

Propose options with trade-offs, recommend one, and wait for a yes. The choices that matter:

- **With valves or clipped.** The full geometry keeps the outflow tracts and four valve rims.
  Clipping gives one flat `BASE`, which is easier to constrain in mechanics.
- **Tetrahedra or hexahedra.** Tetrahedra take any element size. Hexahedra need no gmsh and are
  structured through the wall, but their size follows `surf --refine`, about 8 times the cells per
  level.
- **Linear or quadratic.** `--order 2` with `surf --refine 1` or more follows the curved surfaces
  with far fewer cells.

## Step 4: Build

Each step works in one folder and reads what the step before wrote. The mean heart at ED:

```bash
ukb-atlas surf heart --mode -1 --case ED
ukb-atlas mesh heart --case ED --char_length_max 5 --char_length_min 5
```

The same with a flat base:

```bash
ukb-atlas clip heart --case ED
ukb-atlas mesh heart --case ED --clipped --char_length_max 5 --char_length_min 5
```

They write `heart/ED.msh` and `heart/ED_clipped.msh`. In Python the same steps are functions:

```python
from pathlib import Path

import ukb.mesh
import ukb.surface

folder = Path("heart")
ukb.surface.main(folder=folder, mode=-1, case="ED")
ukb.mesh.main(folder=folder, case="ED", char_length_max=5.0, char_length_min=5.0)
```

## Step 5: Check, then hand over

1. Read the file (with `meshio.read`) and check that `field_data` lists the markers of the geometry
   in [meshes.md](meshes.md), and that the cell count is reasonable.
2. Check the bounding box: the mean BiV at ED spans about 120 x 90 x 110 mm.
3. For hexahedra or an extreme shape, look for a warning about the scaled Jacobian in the output.

Hand over the file, its unit (mm), the shape (mode and std, or scores, and ED or ES), the markers,
and the commands that remake it. Ask the user to cite the atlas and Pankewitz et al. (2024), as the
README describes.

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries-core-meshing** | `ComputationalPhysiology/cardiac-geometries-core` | an idealised shape is wanted as a gmsh `.msh` file, for a solver other than dolfinx; or what an ellipsoid or cylinder parameter means |
| **cardiac-geometries** | `ComputationalPhysiology/cardiac-geometriesx` | the task needs a dolfinx mesh with markers, fibers, regions or coordinates in one file; the place to start when several packages are involved |
| **ldrb-fibers** | `finsberg/fenicsx-ldrb` | fibers are needed on a dolfinx mesh that already exists, or with control over the method and all angles |
| **mesh-warping** | `ComputationalPhysiology/fenicsx-warp` | many shapes with the same mesh topology are wanted, or an extreme shape cannot be meshed directly |
| **ventricular-coordinates** | `ComputationalPhysiology/cardiac-coordinates` | apicobasal, transmural or rotational coordinates, or AHA and RV regions, are needed on a BiV or LV mesh |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

## Ground rules

- Take options from the installed command (`ukb-atlas mesh --help`): note the underscores in
  `--char_length_max`.
- Use a new folder for each shape: `mesh` meshes whatever `surf` last wrote there.
- State the case (ED or ES) in every command: they all default to ED.
