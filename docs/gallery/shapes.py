# # Shapes
#
# The atlas is a principal component analysis of the shapes of the UK Biobank cohort. `surf`
# makes the mean shape by default; `--mode N --std S` moves it `S` standard deviations along mode
# `N`, and `--case` picks end-diastole (ED) or end-systole (ES). These views show the BiV as
# hexahedra.

# + tags=["remove-cell"]
from gallery_helpers import show_row

# -

# ## Modes
#
# ```bash
# ukb-atlas surf data --mode 0 --std -1.5
# ukb-atlas mesh data --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    [
        ("mode 0, −1.5 std", dict(geometry="biv", cell_type="hex", mode=0, std=-1.5)),
        ("mean", dict(geometry="biv", cell_type="hex")),
        ("mode 0, +1.5 std", dict(geometry="biv", cell_type="hex", mode=0, std=1.5)),
    ]
)

# -

# ## End-diastole and end-systole
#
# ```bash
# ukb-atlas surf data --case ES
# ukb-atlas mesh data --case ES --cell-type hex
# ```

# + tags=["remove-input"]
show_row(
    [
        ("ED", dict(geometry="biv", cell_type="hex")),
        ("ES", dict(geometry="biv", cell_type="hex", case="ES")),
    ]
)
