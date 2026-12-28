# Gotchas

Checked with ukb-atlas 2.4.0.

## The default shape is the mean

`--mode` defaults to -1, the mean shape, and then `--std` does nothing. Give `--mode 0` or higher, or
`--score`, for another shape.

## `clip` smooths only from Python

`ukb.clip.main` has `smooth=True`, while `ukb-atlas clip` smooths the RV only with `--smooth`. The two
give different clipped surfaces unless you set it.

## `mesh --clipped` raises FileNotFoundError

`clip` has not run for that case: `ukb-atlas clip` handles one case at a time, ED by default. After
`surf --case both`, run it with `--case ED` and with `--case ES`.

## The hexahedral clipped BiV is cut 10 mm lower

`mesh --clipped --cell-type hex` puts the base of a `biv` geometry 10 mm below the plane of `clip`,
toward the apex. The hexahedral and tetrahedral meshes are therefore different domains: do not
compare volumes or fibers between them near the base. The `lv` geometry uses the plane as it is.

## Closed geometries

`biv-closed` and `lv-closed` cannot be clipped or meshed with hexahedra. Their mesh includes the
cavities, so a volume over all cells is not the wall volume.

## Quadratic tetrahedra need finer surfaces

`--order 2` puts nodes on the surfaces `surf` wrote, which are flat triangles of 3 to 4 mm. Use
`surf --refine 1` or `--refine 2` to gain accuracy. `--order 3` can take minutes.

## `--all` is not supported

The atlas of all 4,329 subjects raises an error. The default atlas is of 630 healthy subjects.
