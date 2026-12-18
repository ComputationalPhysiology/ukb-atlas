import json
import sys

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
        (["--cell-type", "hex", "--clipped"], ValueError, "--clipped is not supported"),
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


