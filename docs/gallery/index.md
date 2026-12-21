# Geometry gallery

This gallery shows every mesh `ukb-atlas` can make. Each page has one or more rows of
interactive views: drag to rotate, scroll to zoom. The views in a row are linked, so rotating
one rotates the others. Surfaces are coloured by their physical group, and the same group has
the same colour across a row.

Each geometry is a recipe of `ukb-atlas surf --geometry`, and `ukb-atlas mesh` makes the volume
mesh. Tetrahedra are made with gmsh. Hexahedra (`mesh --cell-type hex`) are structured blocks
built from the control mesh of the template, without gmsh:

| Geometry | tetrahedra | hexahedra |
|---|---|---|
| `biv` | ✓ | ✓ |
| `lv` | ✓ | ✓ |
| `biv-closed`, `lv-closed` | ✓ | not supported |
| `biv` clipped (`clip`, then `mesh --clipped`) | ✓ | not supported |
| `lv` clipped (`clip`, then `mesh --clipped --cell-type hex`) | not supported | ✓ |

Unless a page says otherwise, the views show the mean shape at end-diastole (ED), with the
default resolution (`surf --refine 0`, `mesh --char_length_max 5 --char_length_min 5`, linear
cells).

- [BiV](biv.py)
- [LV](lv.py)
- [Closed geometries](closed.py)
- [Clipped BiV and LV](clipped.py)
- [Shapes](shapes.py)
