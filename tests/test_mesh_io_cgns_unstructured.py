"""
utils/mesh_io_utils: unstructured mixed-element CGNS -> conforming tetrahedra.

A tiny mixed mesh (a hexahedron, two prisms, a pyramid and a tetrahedron, all
sharing faces) is written as an HDF5 CGNS file with one MIXED volume section,
a MIXED surface section of its boundary faces and two BC patches. The node
numbering is shuffled, so the lowest-index diagonals run every possible way.

    pytest tests/test_mesh_io_cgns_unstructured.py
    mpirun -n 2 python -m pytest tests/test_mesh_io_cgns_unstructured.py
"""
import os

import numpy as np
import pytest
import ufl
import dolfinx
from mpi4py import MPI

from dragonfly_sim.utils.mesh_io_utils import (
    read_cgns_unstructured, load_dolfinx_mesh, split_cells_to_tets, triangulate_quads,
    tet_signed_volumes, check_tet_conformity, _CGNS_CELL_FACES,
    CGNS_TRI_3, CGNS_QUAD_4, CGNS_TETRA_4, CGNS_PYRA_5, CGNS_PENTA_6, CGNS_HEXA_8, CGNS_MIXED)

h5py = pytest.importorskip("h5py")

pytestmark = [pytest.mark.unit_test]

_POINTS = np.array([
    # hexahedron [0,1]^3: 0-7
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    # prism block x in [1, 2]: 8-11
    [2, 0, 0], [2, 1, 0], [2, 0, 1], [2, 1, 1],
    # pyramid apex on top of the hexahedron: 12; tetrahedron tip beside the pyramid: 13
    [0.5, 0.5, 1.5], [0.5, -0.5, 1.2]], dtype=float)
_CELLS = [
    (CGNS_HEXA_8, [0, 1, 2, 3, 4, 5, 6, 7]),
    (CGNS_PENTA_6, [1, 8, 9, 5, 10, 11]),
    (CGNS_PENTA_6, [1, 9, 2, 5, 11, 6]),
    (CGNS_PYRA_5, [4, 5, 6, 7, 12]),
    (CGNS_TETRA_4, [4, 5, 12, 13]),
]
_VOLUME = 1.0 + 1.0 + 1.0 / 6.0 + 0.35 / 6.0
_TET_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))


def _boundary_faces(cells):
    """The faces of the cells that belong to one cell only, as (type, nodes)."""
    seen = {}
    for etype, nodes in cells:
        for face in (_TET_FACES if etype == CGNS_TETRA_4 else _CGNS_CELL_FACES[etype]):
            f = [nodes[i] for i in face]
            seen.setdefault(tuple(sorted(f)), []).append(f)
    return [(CGNS_TRI_3 if len(f[0]) == 3 else CGNS_QUAD_4, f[0]) for f in seen.values() if len(f) == 1]


def _node(parent, name, label, data=None, dtype="MT"):
    g = parent.create_group(name)
    g.attrs["name"] = np.bytes_(name)
    g.attrs["label"] = np.bytes_(label)
    g.attrs["type"] = np.bytes_(dtype)
    if data is not None:
        g.create_dataset(" data", data=data)
    return g


def _chars(text):
    return np.frombuffer(text.encode(), dtype=np.int8)


def _mixed_section(zone, name, elements, first):
    conn, offsets = [], [0]
    for etype, nodes in elements:
        conn += [etype] + [n + 1 for n in nodes]
        offsets.append(len(conn))
    sec = _node(zone, name, "Elements_t", np.array([CGNS_MIXED, 0], dtype=np.int32), "I4")
    _node(sec, "ElementRange", "IndexRange_t", np.array([first, first + len(elements) - 1]), "I8")
    _node(sec, "ElementConnectivity", "DataArray_t", np.array(conn, dtype=np.int64), "I8")
    _node(sec, "ElementStartOffset", "DataArray_t", np.array(offsets, dtype=np.int64), "I8")


def write_mixed_cgns(path, seed):
    """The test mesh with its node numbering shuffled; returns (perm, points, boundary faces,
    patch of each boundary face)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(_POINTS))          # old node i -> new node perm[i]
    points = np.empty_like(_POINTS)
    points[perm] = _POINTS
    cells = [(t, [int(perm[n]) for n in nodes]) for t, nodes in _CELLS]
    bfaces = _boundary_faces(cells)
    # patch "Left": the faces on x = 0; "Rest": the others
    left = [bool(np.all(points[f][:, 0] == 0.0)) for _, f in bfaces]
    order = np.argsort(~np.array(left), kind="stable")
    bfaces = [bfaces[i] for i in order]
    left = [left[i] for i in order]
    with h5py.File(path, "w") as f:
        base = _node(f, "Base", "CGNSBase_t", np.array([3, 3], dtype=np.int32), "I4")
        zone = _node(base, "fluid", "Zone_t", np.array([[len(points)], [len(cells)], [0]]), "I8")
        _node(zone, "ZoneType", "ZoneType_t", _chars("Unstructured"), "C1")
        gc = _node(zone, "GridCoordinates", "GridCoordinates_t")
        for i, c in enumerate("XYZ"):
            _node(gc, "Coordinate" + c, "DataArray_t", points[:, i], "R8")
        # surface elements first (numbers 1..), as in the 0_Baseline file
        _mixed_section(zone, "SurfaceElements", bfaces, 1)
        _mixed_section(zone, "VolumeElements", cells, len(bfaces) + 1)
        zbc = _node(zone, "ZoneBC", "ZoneBC_t")
        numbers = np.arange(1, len(bfaces) + 1)
        for name, sel in (("Left", np.array(left)), ("Rest", ~np.array(left))):
            bc = _node(zbc, name, "BC_t", _chars("BCWall"), "C1")
            _node(bc, "GridLocation", "GridLocation_t", _chars("FaceCenter"), "C1")
            _node(bc, "PointList", "IndexArray_t", numbers[sel].reshape(-1, 1), "I8")
    return perm, points, bfaces, left


@pytest.fixture(scope="module")
def mixed_files(tmp_path_factory):
    comm = MPI.COMM_WORLD
    paths = None
    if comm.rank == 0:
        d = tmp_path_factory.mktemp("cgns")
        paths = []
        for seed in range(6):
            p = str(d / "mixed_{}.cgns".format(seed))
            write_mixed_cgns(p, seed)
            paths.append(p)
    return comm.bcast(paths, root=0)


def test_triangulate_quads_lowest_diagonal():
    q = np.array([[5, 2, 7, 9], [3, 8, 4, 1]])
    tris = triangulate_quads(q)
    # quad 0: min 2 at position 1 -> diagonal 2-9; quad 1: min 1 at position 3 -> diagonal 8-1
    assert {frozenset(t) for t in tris[[0, 2]]} == {frozenset((2, 7, 9)), frozenset((2, 9, 5))}
    assert {frozenset(t) for t in tris[[1, 3]]} == {frozenset((8, 4, 1)), frozenset((8, 1, 3))}


@pytest.mark.parametrize("etype,n_tets", [(CGNS_HEXA_8, 6), (CGNS_PENTA_6, 3), (CGNS_PYRA_5, 2)])
def test_split_counts_and_volume_every_rotation(etype, n_tets):
    """Every choice of lowest node gives the cell's volume with positive tetrahedra."""
    cell = dict(_CELLS)[etype]
    pts = _POINTS[cell]
    vol = {CGNS_HEXA_8: 1.0, CGNS_PENTA_6: 0.5, CGNS_PYRA_5: 1.0 / 6.0}[etype]
    rng = np.random.default_rng(1)
    for _ in range(40):
        ids = rng.permutation(100)[:len(cell)]
        points = np.zeros((100, 3))
        points[ids] = pts
        tets = split_cells_to_tets(ids[None, :], etype)
        assert len(tets) == n_tets
        v = tet_signed_volumes(points, tets)
        assert np.all(v > 0)
        assert np.isclose(v.sum(), vol)


@pytest.mark.parametrize("seed", range(6))
def test_read_mixed_conforming(mixed_files, seed):
    data = read_cgns_unstructured(mixed_files[seed])
    assert {k: v for k, v in data["cell_counts"].items() if k not in ("TRI_3", "QUAD_4")} == \
        {"TETRA_4": 1, "PYRA_5": 1, "PENTA_6": 2, "HEXA_8": 1}
    assert len(data["tets"]) == 6 + 3 + 3 + 2 + 1
    assert data["volume_sign"] == 1
    v = tet_signed_volumes(data["points"], data["tets"])
    assert np.all(v > 0) and np.isclose(v.sum(), _VOLUME)
    c = data["conformity"]
    assert c["over_shared"] == 0 and c["missing_boundary"] == 0
    # the patches' triangles are exactly the boundary of the tetrahedral mesh
    n_tris = sum(len(t) for t in data["patches"].values())
    assert c["boundary"] == n_tris
    assert data["patch_faces"]["Left"] == 1        # the hexahedron's x = 0 face
    assert len(data["patches"]["Left"]) == 2
    assert np.all(data["points"][data["patches"]["Left"]][..., 0] == 0.0)


def test_conformity_check_detects_mismatch():
    # two tets sharing the quad-split diagonal wrongly: a hex split with the opposite
    # diagonal on one face does not close against its neighbour
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 5]])
    c = check_tet_conformity(tets, 6, boundary_tris=np.array([[0, 1, 2], [7, 8, 9]]))
    assert c["over_shared"] == 1 and c["missing_boundary"] == 1


@pytest.mark.parametrize("seed", [0, 3])
def test_load_mixed_distributed(mixed_files, seed):
    comm = MPI.COMM_WORLD
    msh, info = load_dolfinx_mesh(mixed_files[seed], comm, tdim=3)
    assert msh.topology.cell_type == dolfinx.mesh.CellType.tetrahedron
    assert msh.topology.index_map(3).size_global == info["n_cells"] == 15
    volume = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(msh))), MPI.SUM)
    assert np.isclose(volume, _VOLUME)
    assert msh.facet_tag_names == {"Left": 1, "Rest": 2}
    # every exterior facet is tagged, the x = 0 face with "Left", once across the ranks
    msh.topology.create_connectivity(2, 3)
    ext = dolfinx.mesh.exterior_facet_indices(msh.topology)
    n_owned = msh.topology.index_map(2).size_local
    tags = msh.facet_tags
    owned = tags.indices < n_owned
    assert np.all(np.isin(ext[ext < n_owned], tags.indices[owned]))
    n_left = comm.allreduce(int(np.sum(tags.values[owned] == 1)), MPI.SUM)
    n_all = comm.allreduce(int(np.sum(owned)), MPI.SUM)
    assert n_left == 2 and n_all == info["patches"]["Left"][2] + info["patches"]["Rest"][2]
    ds = ufl.Measure("ds", domain=msh, subdomain_data=tags)
    area_left = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds(1))), MPI.SUM)
    assert np.isclose(area_left, 1.0)


def test_centroid_resplit_conforms():
    """A cell coned from an added centroid node (the fallback for warped cells) still conforms
    to its neighbours split from their lowest nodes."""
    from dragonfly_sim.utils.mesh_io_utils import _cone_split
    rng = np.random.default_rng(7)
    for _ in range(10):
        perm = rng.permutation(len(_POINTS))
        points = np.empty_like(_POINTS)
        points[perm] = _POINTS
        cells = [(t, perm[np.array(n)]) for t, n in _CELLS]
        for k in range(len(cells)):
            pts, tets = points, []
            for i, (t, c) in enumerate(cells):
                if i == k:
                    pts = np.vstack([points, points[c].mean(axis=0)])
                    tets.append(_cone_split(c[None, :], t, apex_nodes=[len(points)])[0])
                else:
                    tets.append(_cone_split(c[None, :], t)[0])
            tets = np.concatenate(tets)
            v = tet_signed_volumes(pts, tets)
            assert np.all(v > 0) and np.isclose(v.sum(), _VOLUME)
            bt = np.concatenate([np.array([f]) if et == CGNS_TRI_3 else triangulate_quads([f])
                                 for et, f in _boundary_faces([(t, list(c)) for t, c in cells])])
            c = check_tet_conformity(tets, len(pts), bt)
            assert c["over_shared"] == 0 and c["missing_boundary"] == 0 and c["boundary"] == len(bt)


def test_warped_hex_is_resplit_with_overridden_diagonals():
    """A hexahedron of the 0_Baseline mesh (at the HTP root): valid (positive corner Jacobians)
    but so warped that, with its faces split by the lowest-index diagonals, it is star-shaped
    from no point at all. _resplit_warped_cells changes the diagonal of some of its faces and
    cones it from a kernel point: positive tetrahedra, and the same volume as any cone over the
    original surface up to the changed faces' tiny pillow."""
    from dragonfly_sim.utils.mesh_io_utils import (_cone_split, _kernel_point, _resplit_warped_cells,
                                                   _cell_triangles)
    ids = np.array([2553957, 2553910, 2553911, 2553958, 2557529, 2557482, 2557483, 2557530])
    X = np.array([[41.918784, 0.858487, 0.782161], [41.918804, 0.859125, 0.782615],
                  [41.930092, 0.869256, 0.779917], [41.927499, 0.866546, 0.780016],
                  [41.918172, 0.860738, 0.776550], [41.919940, 0.863364, 0.776759],
                  [41.929167, 0.869950, 0.773265], [41.925509, 0.866958, 0.773654]])
    cell = np.argsort(np.argsort(ids))      # same order of the node indices, 0..7
    X[cell] = X.copy()                      # row cell[k] holds local node k
    v_low = tet_signed_volumes(X, split_cells_to_tets(cell[None, :], CGNS_HEXA_8))
    assert np.any(v_low < 0)
    assert _kernel_point(X[_cell_triangles(cell, CGNS_HEXA_8, {})]) is None
    done, overrides = _resplit_warped_cells(X, {CGNS_HEXA_8: cell[None, :]}, {(CGNS_HEXA_8, 0)}, 1)
    assert 1 <= len(overrides) <= 6
    apex, tris = done[(CGNS_HEXA_8, 0)]
    pts = np.vstack([X, apex])
    tets = np.column_stack([np.full(len(tris), 8), tris])
    v = tet_signed_volumes(pts, tets)
    assert len(tets) == 12 and np.all(v > 0)
    # one face changed: the one whose pillow is smallest (+7 %; the other single change is +68 %)
    assert len(overrides) == 1
    assert np.isclose(v.sum(), v_low.sum(), rtol=0.1)


def test_override_propagates_to_the_neighbour():
    """When a face's diagonal is overridden, the cell across it is re-split with the same
    diagonal: the pair stays conforming."""
    from dragonfly_sim.utils.mesh_io_utils import _resplit_warped_cells, _cell_triangles
    # two unit hexes sharing the face x = 1; force an override on the left one by
    # pretending its min-rule split failed and asking for a specific diagonal set
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                    [0, 1, 1], [2, 0, 0], [2, 1, 0], [2, 0, 1], [2, 1, 1]], dtype=float)
    left = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    right = np.array([1, 8, 9, 2, 5, 10, 11, 6])
    shared = frozenset((1, 2, 6, 5))
    overrides = {shared: frozenset((2, 5))}      # the min rule would take 1-6
    tl = _cell_triangles(left, CGNS_HEXA_8, overrides)
    tr = _cell_triangles(right, CGNS_HEXA_8, overrides)
    common = {frozenset(t) for t in tl} & {frozenset(t) for t in tr}
    assert common == {frozenset((2, 6, 5)), frozenset((2, 5, 1))}
    done, _ = _resplit_warped_cells(pts, {CGNS_HEXA_8: np.array([left, right])},
                                    {(CGNS_HEXA_8, 0), (CGNS_HEXA_8, 1)}, 1)
    allp = np.vstack([pts, [done[k][0] for k in sorted(done)]])
    tets = np.concatenate([np.column_stack([np.full(len(done[k][1]), 12 + j), done[k][1]])
                           for j, k in enumerate(sorted(done))])
    assert np.all(tet_signed_volumes(allp, tets) > 0)
    c = check_tet_conformity(tets, len(allp))
    # 18 interior faces inside each 12-tetrahedron cone, and the 2 shared triangles
    assert c["over_shared"] == 0 and c["interior"] == 2 * 18 + 2


@pytest.mark.parametrize("seed", range(3))
def test_no_tetrahedron_with_all_nodes_on_the_wall(mixed_files, seed):
    """interior_node_patches: every node of the test mesh is on its boundary, so every cell
    is re-split from an added interior node; the mesh still conforms and keeps its volume."""
    data = read_cgns_unstructured(mixed_files[seed], interior_node_patches=["Left", "Rest"])
    assert data["n_wall_resplit"] == len(_CELLS) == data["n_resplit"]
    wall = np.zeros(len(data["points"]), dtype=bool)
    wall[:len(_POINTS)] = True
    assert not np.any(wall[data["tets"]].all(axis=1))
    v = tet_signed_volumes(data["points"], data["tets"])
    assert np.all(v > 0) and np.isclose(v.sum(), _VOLUME)
    assert data["conformity"]["over_shared"] == 0 and data["conformity"]["missing_boundary"] == 0
    # only the left patch: the cells touching it are re-split, the others are not
    left = read_cgns_unstructured(mixed_files[seed], interior_node_patches=["Left"])
    assert left["n_wall_resplit"] == 0      # one face only: no tetrahedron has 4 nodes on it
    with pytest.raises(ValueError, match="not BC patches"):
        read_cgns_unstructured(mixed_files[seed], interior_node_patches=["Nope"])
