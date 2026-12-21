# # BiV
#
# The biventricular geometry with open valves, the default of `surf`. The left and right
# ventricular cavity walls are marked LV_ENDO and RV_ENDO, the outer wall EPI, and the four valve
# rims MV, AV, TV and PV. The volume is Wall.

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ```bash
# ukb-atlas surf data --geometry biv
# ukb-atlas mesh data                    # tetrahedra
# ukb-atlas mesh data --cell-type hex    # hexahedra
# ```
#
# The hexahedra are blocks built from the control elements of the template, which span the wall;
# the junction under the RV insertion, where the RV free wall meets the septum, is filled with
# blocks of its own. Both meshes have the same physical groups with the same ids.

# + tags=["remove-input"]
show_row(
    [
        ("tet", dict(geometry="biv")),
        ("hex", dict(geometry="biv", cell_type="hex")),
    ]
)
