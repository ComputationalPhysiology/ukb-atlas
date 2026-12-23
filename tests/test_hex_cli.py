import json
import sys

import numpy as np
import pytest
from cardiac_geometries_core.structured import Mesh, jacobian_determinants

import ukb.cli
from ukb import hexmesh

from test_ukb import tet_volumes

meshio = pytest.importorskip("meshio")


def surf(folder, atlas_path, *args):
    ukb.cli.main(["surf", str(folder), "--cache-dir", str(atlas_path.parent), *args])


def field_data(path):
    return {k: tuple(int(i) for i in v) for k, v in meshio.read(path).field_data.items()}


def hex_volume(path):
    mesh = meshio.read(path)
    cells = mesh.cells_dict["hexahedron"]
    m = Mesh(mesh.points, cells, "hexahedron", 1, groups=())
    dets, weights = jacobian_determinants(m)
    return float((dets * weights).sum())


@pytest.fixture(scope="module", params=["biv", "lv"])
def pair(request, tmp_path_factory, atlas_path):
    geometry = request.param
    hexdir = tmp_path_factory.mktemp(f"hex-{geometry}")
    tetdir = tmp_path_factory.mktemp(f"tet-{geometry}")
    for d in (hexdir, tetdir):
        surf(d, atlas_path, "-g", geometry)
    ukb.cli.main(["mesh", str(hexdir), "--cell-type", "hex"])
    ukb.cli.main(["mesh", str(tetdir)])
    return hexdir / "ED.msh", tetdir / "ED.msh"


def test_only_hexahedra(pair):
    mesh = meshio.read(pair[0])
    # The boundary facets are quadrilaterals
    assert set(mesh.cells_dict) == {"hexahedron", "quad"}


def test_field_data_as_tet(pair):
    assert field_data(pair[0]) == field_data(pair[1])


def test_volume_as_tet(pair):
    expected = tet_volumes(pair[1])["Wall"]
    assert hex_volume(pair[0]) == pytest.approx(expected, rel=0.01)


def test_order_2(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex", "--order", "2"])
    assert "hexahedron27" in meshio.read(tmp_path / "ED.msh").cells_dict


def test_case_both(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv", "--case", "both")
    ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex", "--case", "both"])
    assert (tmp_path / "ED.msh").exists() and (tmp_path / "ES.msh").exists()


def test_no_gmsh_no_pyvista(tmp_path, atlas_path, monkeypatch):
    surf(tmp_path, atlas_path, "-g", "lv")
    monkeypatch.setitem(sys.modules, "gmsh", None)
    monkeypatch.setitem(sys.modules, "pyvista", None)
    ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex"])
    assert (tmp_path / "ED.msh").exists()


@pytest.fixture(scope="module")
def biv_folder(tmp_path_factory, atlas_path):
    folder = tmp_path_factory.mktemp("biv-errors")
    surf(folder, atlas_path)
    return folder


@pytest.mark.parametrize(
    "args, error, message",
    [
        (["--cell-type", "hex", "--clipped"], FileNotFoundError, "run `ukb-atlas clip` first"),
        (["--cell-type", "hex", "--clipped", "--case", "both"], ValueError, "single case"),
        (["--cell-type", "hex", "--layers", "3"], ValueError, "even"),
        (["--cell-type", "hex", "--layers", "2"], ValueError, "smallest valid value is 4"),
        (["--cell-type", "hex", "--order", "3"], ValueError, "order 1 or 2"),
        (["--layers", "4"], ValueError, "--layers applies to --cell-type hex only"),
    ],
)
def test_errors(biv_folder, args, error, message):
    with pytest.raises(error, match=message):
        ukb.cli.main(["mesh", str(biv_folder), *args])
    assert not (biv_folder / "ED.msh").exists()


def test_closed_geometry(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "biv-closed")
    with pytest.raises(ValueError, match="closed"):
        ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex"])
    assert not (tmp_path / "ED.msh").exists()


def test_folder_without_nodes(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    path = tmp_path / "surfaces.json"
    manifest = json.loads(path.read_text())
    del manifest["nodes"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match="rerun `ukb-atlas surf`"):
        ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex"])
    assert not (tmp_path / "ED.msh").exists()


def test_existing_file_kept_on_error(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    (tmp_path / "ED.msh").write_text("old")
    with pytest.raises(ValueError):
        ukb.cli.main(["mesh", str(tmp_path), "--cell-type", "hex", "--layers", "3"])
    assert (tmp_path / "ED.msh").read_text() == "old"


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"mode": -1, "std": 1.5}, "the mean shape, case ED"),
        ({"mode": 2, "std": 1.5}, "mode 2 at 1.5 std, case ED"),
        ({"mode": -1, "score": [0.1]}, "a PCA score vector, case ED"),
        ({"mode": -1, "custom_points": "x"}, "custom points, case ED"),
    ],
)
def test_describe_shape(tmp_path, params, expected):
    (tmp_path / "parameters.json").write_text(
        json.dumps({"score": None, "custom_points": None, **params})
    )
    assert hexmesh.describe_shape(tmp_path, "ED") == expected


def test_describe_shape_without_parameters(tmp_path):
    assert hexmesh.describe_shape(tmp_path, "ES") == "the shape, case ES"


@pytest.fixture(scope="module")
def lv_clipped(tmp_path_factory, atlas_path):
    folder = tmp_path_factory.mktemp("lv-clipped")
    surf(folder, atlas_path, "-g", "lv")
    ukb.cli.main(["clip", str(folder)])
    return folder


def test_clipped_lv_hex_cli(lv_clipped):
    ukb.cli.main(["mesh", str(lv_clipped), "--clipped", "--cell-type", "hex"])
    path = lv_clipped / "ED_clipped.msh"
    assert set(meshio.read(path).cells_dict) == {"hexahedron", "quad"}
    assert field_data(path) == {
        "LV_ENDO": (1, 2),
        "EPI": (2, 2),
        "RV_SEPTUM": (3, 2),
        "SEPTAL_BRIDGE": (4, 2),
        "BASE": (5, 2),
        "Wall": (6, 3),
    }


def test_clipped_hex_without_clip(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv")
    with pytest.raises(FileNotFoundError, match="ukb-atlas clip"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])
    assert not (tmp_path / "ED_clipped.msh").exists()


def test_clipped_hex_other_case(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "lv", "--case", "both")
    ukb.cli.main(["clip", str(tmp_path), "--case", "ES"])
    with pytest.raises(ValueError, match="ukb-atlas clip --case ED"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])


def test_clipped_biv_hex_cli(tmp_path, atlas_path):
    import numpy as np

    surf(tmp_path, atlas_path)
    ukb.cli.main(["clip", str(tmp_path)])
    ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])
    path = tmp_path / "ED_clipped.msh"
    mesh = meshio.read(path)
    assert set(mesh.cells_dict) == {"hexahedron", "quad"}
    assert field_data(path) == {
        "LV_ENDO": (1, 2),
        "RV_ENDO": (2, 2),
        "EPI": (3, 2),
        "BASE": (4, 2),
        "Wall": (5, 3),
    }
    plane = json.loads((tmp_path / "clip.json").read_text())
    normal = np.array(plane["normal"]) / np.linalg.norm(plane["normal"])
    top = ((mesh.points - np.array(plane["origin"])) @ normal).max()
    assert top == pytest.approx(-hexmesh.BIV_HEX_BASE_OFFSET, abs=1e-6)


def test_clipped_hex_closed_raises(tmp_path, atlas_path):
    surf(tmp_path, atlas_path, "-g", "biv-closed")
    with pytest.raises(ValueError, match="lv.*biv|biv.*lv"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped", "--cell-type", "hex"])


def test_clipped_tet_lv(lv_clipped):
    """The clipped LV in tetrahedra: the clipped hex mesh's groups and ids, every boundary
    triangle in a group."""
    ukb.cli.main(["mesh", str(lv_clipped), "--clipped"])
    path = lv_clipped / "ED_clipped.msh"
    mesh = meshio.read(path)
    assert set(mesh.cells_dict) == {"tetra", "triangle"}
    assert field_data(path) == {
        "LV_ENDO": (1, 2),
        "EPI": (2, 2),
        "RV_SEPTUM": (3, 2),
        "SEPTAL_BRIDGE": (4, 2),
        "BASE": (5, 2),
        "Wall": (6, 3),
    }
    tets = mesh.cells_dict["tetra"]
    faces = np.sort(
        np.vstack([tets[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]), 1
    )
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    boundary = {tuple(f) for f in unique[counts == 1].tolist()}
    tagged = {tuple(f) for f in np.sort(mesh.cells_dict["triangle"], 1).tolist()}
    assert tagged == boundary
    groups = mesh.cell_data_dict["gmsh:physical"]["triangle"]
    assert set(groups.tolist()) == {1, 2, 3, 4, 5}


def test_clipped_lv_ids_match_hex():
    from ukb import mesh

    assert mesh.CLIPPED_LV_IDS == {k: tag for k, (_, tag) in hexmesh.CLIPPED_LV_MARKERS.items()}


def test_clipped_tet_lv_needs_new_clip(tmp_path, atlas_path):
    """A folder clipped by an older ukb-atlas (the outer wall in one file) says to clip again."""
    surf(tmp_path, atlas_path, "-g", "lv")
    ukb.cli.main(["clip", str(tmp_path)])
    (tmp_path / "rv_septum_clipped.ply").unlink()
    with pytest.raises(FileNotFoundError, match="rv_septum_clipped.ply.*ukb-atlas clip"):
        ukb.cli.main(["mesh", str(tmp_path), "--clipped"])
    assert not (tmp_path / "ED_clipped.msh").exists()
