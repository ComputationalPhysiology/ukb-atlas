# # Closed geometries
#
# The closed geometries add a cap over each valve (MV_CAP, AV_CAP, and for the BiV TV_CAP and
# PV_CAP) and mesh the cavities as volumes of their own (LV_CAVITY, RV_CAVITY) next to the Wall.
# The mesh is conforming where the cavities meet the wall, so LV_ENDO and RV_ENDO lie inside it;
# the views show the outside. They are made as tetrahedra only.

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ## `biv-closed`
#
# ```bash
# ukb-atlas surf data --geometry biv-closed
# ukb-atlas mesh data
# ```

# + tags=["remove-input"]
show_row([("tet", dict(geometry="biv-closed"))])

# -

# ## `lv-closed`
#
# ```bash
# ukb-atlas surf data --geometry lv-closed
# ukb-atlas mesh data
# ```

# + tags=["remove-input"]
show_row([("tet", dict(geometry="lv-closed"))])
