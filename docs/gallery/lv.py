# # LV
#
# The left ventricle only. Where the biventricular geometry continues into the RV, the LV is
# closed by the RV side of the septum (RV_SEPTUM) and the septal bridge (SEPTAL_BRIDGE), which
# joins the RV insertion to the epicardium. The other groups are LV_ENDO, EPI and the valve rims
# MV and AV.

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ```bash
# ukb-atlas surf data --geometry lv
# ukb-atlas mesh data                    # tetrahedra
# ukb-atlas mesh data --cell-type hex    # hexahedra
# ```

# + tags=["remove-input"]
show_row(
    [
        ("tet", dict(geometry="lv")),
        ("hex", dict(geometry="lv", cell_type="hex")),
    ]
)
