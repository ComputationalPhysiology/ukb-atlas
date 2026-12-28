# Shapes, geometries and meshes

## The shape (`ukb-atlas surf`)

- `--mode -1` is the mean shape, whatever `--std` is. `--mode 0 --std 2` moves the first PCA mode by
  2 standard deviations.
- `--score 1.0 -0.5` gives one score per mode from mode 0, and replaces `--mode` and `--std`.
- `--case ED`, `--case ES` or `--case both`.
- `--refine 1` splits each surface triangle in four and puts the new points on smooth surfaces.

## The geometry (`ukb-atlas surf --geometry`)

| Geometry | Surfaces | Volumes | Clipped | Hexahedra |
|---|---|---|---|---|
| `biv` | `LV_ENDO`, `RV_ENDO`, `EPI`, `MV`, `AV`, `TV`, `PV` | `Wall` | yes | yes |
| `biv-closed` | as `biv`, and `MV_CAP`, `AV_CAP`, `TV_CAP`, `PV_CAP` | `Wall`, `LV_CAVITY`, `RV_CAVITY` | no | no |
| `lv` | `LV_ENDO`, `EPI`, `RV_SEPTUM`, `SEPTAL_BRIDGE`, `MV`, `AV` | `Wall` | yes | yes |
| `lv-closed` | as `lv`, and `MV_CAP`, `AV_CAP` | `Wall`, `LV_CAVITY` | no | no |

Clipping replaces the valves by `BASE`. The numbers of the markers differ between geometries, so
look them up by name.

## Clipping

`ukb-atlas clip` cuts with a plane whose default suits the mean ED shape. The `--origin-x`,
`--origin-y`, `--origin-z` and `--normal-x`, `--normal-y`, `--normal-z` options move it. At ES or for
an unusual shape, move the origin toward the apex if a valve still sticks out below the plane.

## Resolution

- **Tetrahedra:** `--char_length_max` and `--char_length_min`, in mm. The mean BiV has about 9,700
  cells at 8 mm.
- **Hexahedra:** set by `surf --refine`; `--char_length_max` is ignored. The mean BiV has about
  12,600 cells at `--refine 0` and 0.8 million at `--refine 2`. `--layers` sets the cells through
  the wall.

```bash
ukb-atlas surf hexheart --mode -1 --case ED
ukb-atlas mesh hexheart --case ED --cell-type hex
```

## Point clouds

`ukb-atlas points cloud --mode -1` writes `cloud/ED_pointcloud.tsv` with `x`, `y`, `z`, `label` and
`region` for each of the 5,810 points of the template. The points correspond between shapes, which
is what template warping needs:

```python
from pathlib import Path

import ukb.atlas

atlas = ukb.atlas.download_atlas(Path.home() / ".ukb")
mean = ukb.atlas.generate_points(filename=atlas, mode=-1).ED
target = ukb.atlas.generate_points(filename=atlas, mode=0, std=2.0).ED
```
