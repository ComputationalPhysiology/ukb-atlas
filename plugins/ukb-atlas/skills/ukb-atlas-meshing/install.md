# Installing ukb-atlas

Python 3.11 or newer with pip, 3.12 or newer with conda. Ask before installing anything.

```bash
python3 -m pip install "ukb-atlas[gmsh,pyvista]"
conda install -c conda-forge "ukb-atlas>=2.4"
```

| Task | Needs |
|---|---|
| `surf`, `points`, hexahedral meshes of unclipped geometries | the package alone |
| tetrahedral meshes | gmsh, older than version 5 |
| `clip` (also before a clipped hexahedral mesh) | pyvista |

There is no gmsh wheel on PyPI for Linux on ARM: use conda-forge's `python-gmsh`, or hexahedra.

## The atlas

The first run downloads the atlas into `~/.ukb`. On the command line, `--cache-dir`
or the environment variable `UKB_CACHE_DIR` chooses another folder. The Python functions ignore the
variable: pass `cache_dir=Path(...)` to `ukb.surface.main` and `ukb.pointcloud.main`. On a machine
without internet access, copy the file `UKBRVLV.h5` to that folder from another machine.
