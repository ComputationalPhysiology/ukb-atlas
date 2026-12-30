[![DOI](https://zenodo.org/badge/846706235.svg)](https://doi.org/10.5281/zenodo.13927883)

# UK Biobank atlas - mesh generation

Generate meshes using the UK Biobank atlas (https://www.cardiacatlas.org/biventricular-modes/)

## Install
Install with `pip`
```
python3 -m pip install ukb-atlas
```
or (latest version)
```
python3 -m pip install git+https://github.com/ComputationalPhysiology/ukb-atlas
```
or similarly with [`pipx`](https://github.com/pypa/pipx)
```
pipx install ukb-atlas
```
or (latest version)
```
pipx install git+https://github.com/ComputationalPhysiology/ukb-atlas.git
```

### Docker
Releases after 2.4.0 are also published as a Docker image (amd64 and arm64), based on the DOLFINx image and
including gmsh and pyvista. Its entry point is the `ukb-atlas` command:
```
docker run --rm -v $PWD:/home/shared -w /home/shared -v $HOME/.ukb:/root/.ukb ghcr.io/computationalphysiology/ukb-atlas:latest surf data
```
The second volume keeps the downloaded atlas between runs. For a shell in the container, use
```
docker run --rm -it -v $PWD:/home/shared -w /home/shared --entrypoint /bin/bash ghcr.io/computationalphysiology/ukb-atlas:latest
```

### AI agent skill

ukb-atlas ships an [agent skill](https://agentskills.io) that helps you make meshes from
the atlas: it checks your environment, asks for the shape (mean, mode or PCA scores), the geometry,
the cell type and the resolution, proposes the commands, and runs them and checks the mesh. It also
points to the skills of the related packages, e.g. for fibers or dolfinx meshes.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/ukb-atlas` then
  `/plugin install ukb-atlas@ukb-atlas`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/ukb-atlas --skill ukb-atlas-meshing`
- **Manually:** copy [`plugins/ukb-atlas/skills/ukb-atlas-meshing`](https://github.com/ComputationalPhysiology/ukb-atlas/tree/main/plugins/ukb-atlas/skills/ukb-atlas-meshing)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

Then ask for what you want in plain words, for example

> Make a hexahedral mesh of the mean UK Biobank heart

and the agent loads the skill on its own; or invoke it explicitly (`/ukb-atlas:ukb-atlas-meshing` in Claude Code,
`/ukb-atlas-meshing` if you copied the folder). Update it with `/plugin marketplace update ukb-atlas` or
`npx skills update`.

## Quick start
To generate surfaces from the UK Biobank atlas, run the following command
```
$ ukb-atlas surf data --mode -1 --std 1.5 --case ED
INFO:ukb.atlas:Generating points from /root/.ukb/UKBRVLV.h5
INFO:ukb.atlas:Using mode -1 and std 1.5
INFO:ukb.surface:Saved data/LV_ENDO_ED.stl
INFO:ukb.surface:Saved data/RV_SEPTUM_ED.stl
INFO:ukb.surface:Saved data/RV_FREEWALL_ED.stl
INFO:ukb.surface:Saved data/LV_EPI_ED.stl
INFO:ukb.surface:Saved data/RV_EPI_ED.stl
INFO:ukb.surface:Saved data/MV_ED.stl
INFO:ukb.surface:Saved data/AV_ED.stl
INFO:ukb.surface:Saved data/TV_ED.stl
INFO:ukb.surface:Saved data/PV_ED.stl
```
Each STL file is one region of the biventricular template. The file `data/surfaces.json` records
which files make up each surface of the mesh: `LV_ENDO`, `RV_ENDO` (RV septum and free wall),
`EPI` (LV and RV epicardium), and the valve rims `MV`, `AV`, `TV` and `PV`.
Now we can generate a mesh from these surfaces
```
$ ukb-atlas mesh data
INFO:ukb.mesh:Creating mesh for ED with char_length_max=5.0, char_length_min=5.0, order=1
INFO:ukb.mesh:Created mesh data/ED.msh
```
The mesh has the physical surfaces `LV_ENDO`, `RV_ENDO`, `EPI`, `MV`, `AV`, `TV` and `PV`, and the
physical volume `Wall`.
![_](https://github.com/ComputationalPhysiology/ukb-atlas/blob/main/docs/_static/full.png)

Now we can also create a mesh without the outflow tracts using the `cilp` command
```
$ ukb-atlas clip data
ukb-atlas clip data
INFO:ukb.clip:Folder: data
INFO:ukb.clip:Case: ED
INFO:ukb.clip:Origin: [-13.612554383622273, 18.55767189380559, 15.135103714006394]
INFO:ukb.clip:Normal: [-0.7160843664428893, 0.544394641424108, 0.4368725838557541]
INFO:ukb.clip:Reading data/LV_ENDO_ED.stl
Warning: PLY writer doesn't support multidimensional point data yet. Skipping Normals.
Warning: PLY doesn't support 64-bit integers. Casting down to 32-bit.
INFO:ukb.clip:Saved data/lv_clipped.ply
INFO:ukb.clip:Reading data/RV_SEPTUM_ED.stl, data/RV_FREEWALL_ED.stl
INFO:ukb.clip:Saving data/rv_clipped.ply
Warning: PLY writer doesn't support multidimensional point data yet. Skipping Normals.
Warning: PLY doesn't support 64-bit integers. Casting down to 32-bit.
INFO:ukb.clip:Reading data/LV_EPI_ED.stl, data/RV_EPI_ED.stl
INFO:ukb.clip:Saving data/epi_clipped.ply
Warning: PLY writer doesn't support multidimensional point data yet. Skipping Normals.
Warning: PLY doesn't support 64-bit integers. Casting down to 32-bit.
```
and then create a mesh from the clipped surfaces
```
$ ukb-atlas mesh data --clipped
INFO:ukb.mesh:Creating clipped mesh for ED with char_length_max=5.0, char_length_min=5.0, order=1
INFO:ukb.mesh:Created mesh data/ED_clipped.msh
```
The clipped mesh has the physical surfaces `LV_ENDO`, `RV_ENDO`, `EPI` and `BASE`, and the physical
volume `Wall`.

![_](https://github.com/ComputationalPhysiology/ukb-atlas/blob/main/docs/_static/clipped.png)

### Geometries

`surf` takes a `--geometry` (`-g`) option, and `mesh` builds whichever geometry `surf` wrote:

| Geometry | Physical surfaces | Physical volumes |
|---|---|---|
| `biv` (default) | `LV_ENDO`, `RV_ENDO`, `EPI`, `MV`, `AV`, `TV`, `PV` | `Wall` |
| `biv-closed` | as `biv`, plus `MV_CAP`, `AV_CAP`, `TV_CAP`, `PV_CAP` | `Wall`, `LV_CAVITY`, `RV_CAVITY` |
| `lv` | `LV_ENDO`, `EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE`, `MV`, `AV` | `Wall` |
| `lv-closed` | as `lv`, plus `MV_CAP`, `AV_CAP` | `Wall`, `LV_CAVITY` |

`MV`, `AV`, `TV` and `PV` are the rims where the endocardium and epicardium meet at each valve. In
the closed geometries each valve opening is also closed by a cap (`*_CAP`), so the LV
(`LV_ENDO` + `MV_CAP` + `AV_CAP`) and RV (`RV_ENDO` + `TV_CAP` + `PV_CAP`) cavities are closed
surfaces. The cavities are meshed as their own volumes, sharing nodes with the wall at the
endocardium. The LV-only geometries keep the outflow tract; the LV wall is closed on the RV side by
the RV septal surface (`RV_SEPTUM`) and a surface through the wall along the RV insertion
(`SEPTAL_BRIDGE`), and its `EPI` is the LV epicardium only.
```
$ ukb-atlas surf data -g biv-closed
$ ukb-atlas mesh data
```
`clip` supports the `biv` and `lv` geometries; for `lv` it writes `lv_clipped.ply` and the outer
wall in its three regions, `epi_clipped.ply`, `rv_septum_clipped.ply` and
`septal_bridge_clipped.ply`. `clip` also saves its plane in `clip.json`. `mesh --clipped` makes
clipped meshes of both geometries, in tetrahedra and in hexahedra (see below). The clipped LV
has the physical surfaces `LV_ENDO` 1, `EPI` 2, `RV_SEPTUM` 3, `SEPTAL_BRIDGE` 4 and `BASE` 5,
and the volume `Wall` 6, in both cell types. A folder clipped by an older ukb-atlas lacks the
two new files: run `clip` again.

### Higher order meshes

`mesh` takes an `--order` option for elements of higher order, e.g. quadratic tetrahedra with
```
$ ukb-atlas mesh data --order 2
```
The nodes of the higher order elements are placed on the surfaces. Since the surfaces are
triangulations this can invert elements, so they are untangled with the high order optimizer of
gmsh. This is fast for order 2, but can take a few minutes for order 3. The optimizer sometimes
aborts the whole process, so meshes of higher order are created in a separate process and retried
if it fails.

The nodes of the higher order elements can only be as accurate as the surfaces they are placed on,
and the triangles of the atlas have sides of 3-4 mm. With `surf --refine N` each triangle is split
into four `N` times, and the new nodes are placed on a smooth surface through the nodes of the
atlas: the template is a subdivision of the faces of a coarse control mesh into 4 x 4 quads, so on
each face the atlas nodes are a regular grid, which we interpolate with a cubic spline (see
`ukb.smooth`). The valve rims and caps, and the septal bridge, are not on the control mesh and are
split at the midpoints of their edges. With quadratic elements this lets you use much coarser
meshes, e.g.
```
$ ukb-atlas surf data -g lv-closed --refine 2
$ ukb-atlas mesh data --order 2 --char_length_max 10 --char_length_min 10
```
gives a volume of the LV cavity within 0.01% of the smooth surface with fewer than 4000 cells in
the wall, while linear elements of size 2 mm (60000 cells in the wall) are 0.1% off.

### Hexahedral meshes

`mesh --cell-type hex` writes a structured mesh of hexahedra instead of tetrahedra, without gmsh
(the hex path imports neither gmsh nor pyvista):
```
$ ukb-atlas surf data
$ ukb-atlas mesh data --cell-type hex
```
The [geometry gallery](docs/gallery/index.md) shows the hexahedral and tetrahedral meshes side
by side.
Each of the 167 control elements of the template that span the wall becomes a block of
hexahedra, and the junction under the RV insertion is filled with blocks too, so the mesh is
conforming. The physical groups have the names and ids of the tetrahedral mesh of the same
geometry (for `biv`: `LV_ENDO` 1, `RV_ENDO` 2, `EPI` 3, `MV` 4, `AV` 5, `TV` 6, `PV` 7, `Wall` 8).
Supported are the `biv` and `lv` geometries, also with `--clipped`; the closed geometries are
not.
`--order 2` gives quadratic (27 node) hexahedra, `--char_length_*` are ignored.

#### Clipped hexahedral meshes

For the `lv` geometry, `mesh --clipped --cell-type hex` makes a hexahedral mesh with a flat base
on the plane of `clip`:
```
$ ukb-atlas surf data -g lv
$ ukb-atlas clip data
$ ukb-atlas mesh data --clipped --cell-type hex
```
It writes `ED_clipped.msh` with the physical surfaces `LV_ENDO` 1, `EPI` 2, `RV_SEPTUM` 3,
`SEPTAL_BRIDGE` 4 and `BASE` 5, and the volume `Wall` 6. This mesh does not reuse the blocks of the
atlas template (the plane is not aligned with them): the LV endocardium and outer wall are clipped
with the plane, given shared coordinates around the long axis (`ukb.meridian`), and filled with the
LV layout of cardiac-geometries-core (four wall blocks and an O-grid cap at the apex). The cells
are about the size of the unclipped hexahedral mesh at the same `surf --refine`, `--layers` sets
the cells through the wall (any number from 1), and `--order 2` gives quadratic cells. The plane
must lie below the valves: the default suits the mean ED shape, while at ES the valves reach below
it and `mesh` asks to move the plane toward the apex (e.g. 10 mm along the normal, with `clip`'s
`--origin-*` options).

For the `biv` geometry, `mesh --clipped --cell-type hex` makes a hexahedral BiV with a flat base:
```
$ ukb-atlas surf data
$ ukb-atlas clip data
$ ukb-atlas mesh data --clipped --cell-type hex
```
It writes `ED_clipped.msh` with the groups of the clipped tetrahedral BiV mesh: the surfaces
`LV_ENDO` 1, `RV_ENDO` 2, `EPI` 3 and `BASE` 4, and the volume `Wall` 5. The base lies **10 mm
below the plane of `clip`** (toward the apex): near the base the RV wall leaves the septum along
the LV's surface normal, which the block layout cannot follow, and 10 mm lower it can. The mesh uses
the BiV layout of cardiac-geometries-core: the LV wall blended from the endocardium to the outer
wall, the RV free wall as rays from the septum to the RV surfaces (`ukb.raycast`), and a junction
wedge along the septal bridge. Its two edges are the RV insertion (between `RV_SEPTUM` and
`SEPTAL_BRIDGE`) and the epicardial seam (between `SEPTAL_BRIDGE` and `LV_EPI`). `--layers` sets the
cells through the LV wall; the RV wall gets an even number from its thickness. `--order 2` gives
quadratic cells (the few that would fold where the rays bend sharply get straight sides).

The resolution is set by `surf --refine N`: each side of a control face gets `4 * 2**N` cells
in the surface, and by default as many layers through the wall. `--layers L` sets the layers
instead. `L` must be even with `3 L >= n + 4` for `n` cells per side, so the smallest valid values
for `--refine 0, 1, 2, 3` are 4, 4, 8, 12; other values raise an error that names it.
Hexahedral meshing needs the nodes of the atlas shape, which `surf` saves as `{case}_nodes.npy`;
folders from older versions must be surfed again. `surf` keeps the other case in
`surfaces.json` only if it was made with the same geometry and `--refine`; a manifest from an
older version has no refine level and counts as `--refine 0`, so after surfing one case of an
old folder at `--refine 1` or higher, surf the other case again too.

The cost grows by about 8 with each refine level (cells, memory and file size). For the `biv`
geometry with the default layers, order 1: `--refine 2` has 0.8 million cells and takes about
half a minute; `--refine 3` has 6.5 million cells, takes about 3 minutes, peaks at about
15 GB of memory and writes a `.msh` file of about 1 GB. `--order 2` costs about as
much as one more refine level (8 times the nodes), so `--refine 2 --order 2` is comparable to
`--refine 3`, and `--refine 3 --order 2` needs well over 32 GB of memory.

In the `biv` geometry the cross-sections of the junction under the RV insertion are smoothed and
untangled, so the diagonal surface inside the wall bends. The `lv` geometry keeps it straight, so
its `SEPTAL_BRIDGE` is the surface of the template. Every mesh is checked before it is written:
the scaled Jacobian at the corners (and for order 2 the Jacobian determinant at the Gauss points)
must be positive, otherwise an error names the shape and the position and no file is written. Only
non-positive values raise. For the mean ED shape the minimum scaled Jacobian of `biv` is about
0.035-0.07 (0.066, 0.057, 0.047 and 0.036 at `--refine 0` to `3`), and about 0.1 for `lv`.
Extreme shapes (e.g. a mode at 3 std) and ES shapes can fall below 0.03 (we have seen 0.025-0.03,
e.g. the mean ES shape at `--refine 2`), and then a warning is logged.

We can also export labelled point clouds directly from the atlas using the `points` command
```
$ ukb-atlas points data --mode -1 --std 1.5 --case both
INFO:ukb.atlas:Generating points from /root/.ukb/UKBRVLV.h5
INFO:ukb.atlas:Using mode -1 and std 1.5
INFO:ukb.pointcloud:Saved data/ED_pointcloud.tsv
INFO:ukb.pointcloud:Saved data/ES_pointcloud.tsv
```
This generates tab-separated files (`ED_pointcloud.tsv`, `ES_pointcloud.tsv`) with columns `x`, `y`, `z`, `label`, and `region` for every node of the biventricular template. The labels are `1`-`4` for the valve rims
(`MV`, `AV`, `TV`, `PV`), `5` `LV_ENDO`, `6` `RV_SEPTUM`, `7` `RV_FREEWALL`, `8` `LV_EPI`, `9`
`RV_EPI`, and `10`-`13` for the valve centre nodes (`MV_CAP`, `AV_CAP`, `TV_CAP`, `PV_CAP`).

The triangulation and region labels come from the
[biv-me](https://github.com/UOA-Heart-Mechanics-Research/biv-me) template (Apache-2.0), vendored in
`src/ukb/data/biv-me`.

## Usage
There are three main commands:
1. `surf` - Extract surfaces from the atlas and save them in the specified directory as STL files
2. `clip` - Clip the surfaces to remove e.g the outflow tracts
3. `mesh` - Generate mesh from the surfaces
```
usage: ukb-atlas [-h] {surf,clip,mesh} ...

UKB-atlas This is a command line interface for extracting surfaces and generating Bi-ventricular meshes from the UK Biobank atlas: https://www.cardiacatlas.org/biventricular-modes/

positional arguments:
  {surf,clip,mesh}
    surf            Extract surfaces from the atlas
    clip            Clip the surfaces
    mesh            Generate mesh from the surfaces

options:
  -h, --help        show this help message and exit
```

## Citing
If you use this tool to create meshes please cite
```
@software{Finsberg_fenics-beat_2024,
author = {Henrik Finsberg and Lisa R Pankewitz},
doi = {10.5281/zenodo.13927883},
title = {UK Biobank atlas - mesh generation},
url = {https://github.com/ComputationalPhysiology/ukb-atlas},
version = {0.1.0},
year = {2024}
}
```

The templates used to generate the meshes are described where developed as part of the following publication (so please cite this paper if you use the templates)
```
@article{PANKEWITZ2024103091,
title = {A universal biventricular coordinate system incorporating valve annuli: Validation in congenital heart disease},
journal = {Medical Image Analysis},
volume = {93},
pages = {103091},
year = {2024},
issn = {1361-8415},
doi = {https://doi.org/10.1016/j.media.2024.103091},
url = {https://www.sciencedirect.com/science/article/pii/S1361841524000161},
author = {Lisa R Pankewitz and Kristian G Hustad and Sachin Govil and James C Perry and Sanjeet Hegde and Renxiang Tang and Jeffrey H Omens and Alistair A Young and Andrew D McCulloch and Hermenegild J Arevalo},
keywords = {Cardiac geometry, Coordinates, Congenital Heart Disease, Mapping},
}
```

## License
MIT
