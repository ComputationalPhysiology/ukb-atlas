# # Clipped BiV and LV
#
# `clip` cuts the outflow tracts of the BiV off with a plane, and `mesh --clipped` closes the cut
# with a flat surface marked BASE. The other groups are LV_ENDO, RV_ENDO and EPI. The plane can be
# set with `clip`'s origin and normal options; the default suits the mean ED shape. The clipped BiV
# is made of tetrahedra by default; with `--cell-type hex` of hexahedra, its base 10 mm below the
# plane of `clip` (near the base the RV wall leaves the septum along the LV's normal, which the
# hexahedral block layout cannot follow).

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ```bash
# ukb-atlas surf data --geometry biv
# ukb-atlas clip data
# ukb-atlas mesh data --clipped                  # tetrahedra
# ukb-atlas mesh data --clipped --cell-type hex  # hexahedra
# ```

# + tags=["remove-input"]
show_row(
    [
        ("tet", dict(geometry="biv", clipped=True)),
        ("hex", dict(geometry="biv", clipped=True, cell_type="hex")),
    ]
)
# -

# ## Clipped LV
#
# The LV-only geometry is clipped by the same plane. Its groups are LV_ENDO, EPI, RV_SEPTUM,
# SEPTAL_BRIDGE and BASE, with the same ids in both cell types. With `--cell-type hex` the
# clipped LV surfaces are filled with the LV layout of cardiac-geometries-core (four wall blocks
# and an O-grid cap at the apex), so the base is exactly flat.

# ```bash
# ukb-atlas surf data --geometry lv
# ukb-atlas clip data
# ukb-atlas mesh data --clipped                  # tetrahedra
# ukb-atlas mesh data --clipped --cell-type hex  # hexahedra
# ```

# + tags=["remove-input"]
show_row(
    [
        ("tet", dict(geometry="lv", clipped=True)),
        ("hex", dict(geometry="lv", clipped=True, cell_type="hex")),
    ]
)
