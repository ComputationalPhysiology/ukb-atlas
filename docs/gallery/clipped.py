# # Clipped BiV
#
# `clip` cuts the outflow tracts of the BiV off with a plane, and `mesh --clipped` closes the cut
# with a flat surface marked BASE. The other groups are LV_ENDO, RV_ENDO and EPI. The plane can be
# set with `clip`'s origin and normal options; the default suits the mean ED shape. Clipped meshes
# are tetrahedra only.

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ```bash
# ukb-atlas surf data --geometry biv
# ukb-atlas clip data
# ukb-atlas mesh data --clipped
# ```

# + tags=["remove-input"]
show_row([("tet", dict(geometry="biv", clipped=True))])
