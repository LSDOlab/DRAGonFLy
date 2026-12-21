"""
utils/mesh_io_utils: merging structured blocks into 2D quad and 3D hex meshes, and the CGNS -> dolfinx path on
a small two-block O-grid around an ellipse that tests/cgns_files.py writes at test time (no mesh files needed).
"""
import numpy as np
import pytest
import ufl
import basix.ufl
import dolfinx
from mpi4py import MPI

from dragonfly_sim.utils.mesh_io_utils import (merge_structured_blocks, read_cgns_planar,
                                               merge_structured_volume_blocks, read_cgns_volume,
                                               load_dolfinx_mesh, _signed_areas, _quad_edges,
                                               _center_jacobians, _hex_faces)

from cgns_files import write_ellipse_o_grid

pytestmark = [pytest.mark.unit_test]

# The O-grid of the CGNS tests: two blocks of 8 x 4 cells around a loop of 16 wall nodes (an ellipse with
# semi-axes 115 and 10, so the chord is 230), split at the two ends of the chord
N_LOOP, N_RADIAL, CHORD = 16, 5, 230.0


@pytest.fixture
def o_grid_files(tmp_path):
    """The planar (one cell thick) and the volume (two cells thick) CGNS file of the O-grid, written by rank 0
    into a directory every rank sees."""
    comm = MPI.COMM_WORLD
    root = comm.bcast(str(tmp_path) if comm.rank == 0 else None, root=0)
    paths = {"planar": root + "/o_grid_planar.cgns", "volume": root + "/o_grid_volume.cgns"}
    if comm.rank == 0:
        write_ellipse_o_grid(paths["planar"], planar=True, n_loop=N_LOOP, n_radial=N_RADIAL)
        write_ellipse_o_grid(paths["volume"], planar=False, n_loop=N_LOOP, n_radial=N_RADIAL)
    comm.Barrier()
    return paths


def two_blocks():
    """Node blocks on [0, 1] x [0, 1] (i along x) and [1, 2] x [0, 1] (i along
    y: left-handed), sharing their 3 nodes on x = 1."""
    ya = np.linspace(0.0, 1.0, 3)
    xa = np.linspace(0.0, 1.0, 4)
    A = np.stack(np.meshgrid(xa, ya), axis=-1)            # (nj=3, ni=4, 2), i along x
    yb = np.linspace(0.0, 1.0, 3)
    xb = np.linspace(1.0, 2.0, 4)
    B = np.stack(np.meshgrid(yb, xb)[::-1], axis=-1)      # (nj=4, ni=3, 2), i along y
    return A, B


def test_merge_structured_blocks():
    A, B = two_blocks()
    points, quads = merge_structured_blocks([A, B])
    # 12 + 12 nodes, the 3 on x = 1 shared
    assert len(points) == 21 and len(quads) == 6 + 6
    # the left-handed block was flipped: every cell counterclockwise, total area 2
    areas = _signed_areas(points, quads)
    assert np.all(areas > 0) and np.isclose(areas.sum(), 2.0)
    # conforming: the only one-cell edges are the perimeter of [0, 2] x [0, 1]
    edges, counts = np.unique(_quad_edges(quads), axis=0, return_counts=True)
    assert counts.max() == 2 and np.sum(counts == 1) == 2 * (3 + 3) + 2 * 2
    # dolfinx takes the ordering as is (a twisted cell would not give area 2)
    element = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    msh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, quads.astype(np.int64), element, points)
    area = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(msh)))
    assert np.isclose(area, 2.0)


def test_read_planar_cgns(o_grid_files):
    data = read_cgns_planar(o_grid_files["planar"])
    assert len(data["quads"]) == 2 * (N_LOOP // 2) * (N_RADIAL - 1)
    # the two blocks' cut lines (one radial node line each) are merged
    assert data["n_raw_points"] - len(data["points"]) == 2 * N_RADIAL
    assert len(data["wall_edges"]) == len(data["farfield_edges"]) == N_LOOP
    assert data["chord"] == CHORD
    # scaled by the chord, the leading edge at x = 0: the ellipse's thickness is 20 / 230
    wall = data["points"][np.unique(data["wall_edges"])]
    assert wall[:, 0].min() == 0.0 and wall[:, 0].max() == 1.0
    assert np.isclose(np.abs(wall[:, 1]).max(), 10.0 / CHORD)
    unscaled = read_cgns_planar(o_grid_files["planar"], scale_to_chord=False)
    assert np.isclose(unscaled["points"][np.unique(unscaled["wall_edges"]), 0].max(), CHORD / 2)


def test_load_planar_cgns_distributed(o_grid_files):
    comm = MPI.COMM_WORLD
    msh, info = load_dolfinx_mesh(o_grid_files["planar"], comm)
    assert msh.topology.index_map(2).size_global == info["n_cells"] == 2 * (N_LOOP // 2) * (N_RADIAL - 1)
    msh.topology.create_connectivity(1, 2)
    n_ext = comm.allreduce(len(dolfinx.mesh.exterior_facet_indices(msh.topology)), MPI.SUM)
    assert n_ext == info["n_wall_edges"] + info["n_farfield_edges"] == 2 * N_LOOP
    # the same mesh on any number of ranks: the total area
    area = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(msh))), MPI.SUM)
    serial = read_cgns_planar(o_grid_files["planar"])
    assert np.isclose(area, _signed_areas(serial["points"], serial["quads"]).sum(), rtol=1e-12)


def test_merge_structured_volume_blocks():
    """[0, 1]^3 (i along x) and [1, 2] x [0, 1]^2 with i and j swapped
    (left-handed), sharing their 3 x 3 nodes on x = 1."""
    t = np.linspace(0.0, 1.0, 3)
    z, y, x = np.meshgrid(t, t, np.linspace(0.0, 1.0, 4), indexing="ij")                # (k, j, i)
    A = np.stack([x, y, z], axis=-1)
    z, x, y = np.meshgrid(t, np.linspace(1.0, 2.0, 4), t, indexing="ij")
    B = np.stack([x, y, z], axis=-1)                                                     # i -> y, j -> x
    points, hexes = merge_structured_volume_blocks([A, B])
    assert len(points) == 36 + 36 - 9 and len(hexes) == 12 + 12
    jac = _center_jacobians(points, hexes)
    assert np.all(jac > 0)
    faces, counts = np.unique(_hex_faces(hexes), axis=0, return_counts=True)
    # [0, 2] x [0, 1]^2 in 6 x 2 x 2 cells: 2 x 20 interior faces per block plus
    # the 2 x 2 interface; the boundary is conforming too
    assert counts.max() == 2 and np.sum(counts == 2) == 44 and np.sum(counts == 1) == 56
    element = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
    msh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, hexes.astype(np.int64), element, points)
    volume = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(msh)))
    assert np.isclose(volume, 2.0)


def test_read_volume_cgns(o_grid_files):
    data = read_cgns_volume(o_grid_files["volume"])
    n_cells = 2 * (N_LOOP // 2) * (N_RADIAL - 1) * 2
    assert data["n_blocks"] == 2 and len(data["hexes"]) == n_cells
    # the cut faces (one radial node line per span plane and cut) are merged
    assert data["n_raw_points"] - len(data["points"]) == 2 * N_RADIAL * 3
    # wall and far field (two cells in span), and the two span ends
    assert len(data["boundary_faces"]) == 2 * N_LOOP * 2 + 2 * (n_cells // 2)


def test_load_volume_cgns_distributed(o_grid_files):
    comm = MPI.COMM_WORLD
    msh, info = load_dolfinx_mesh(o_grid_files["volume"], comm, tdim=3)
    assert msh.topology.index_map(3).size_global == info["n_cells"] == 2 * (N_LOOP // 2) * (N_RADIAL - 1) * 2
    msh.topology.create_connectivity(2, 3)
    n_ext = comm.allreduce(len(dolfinx.mesh.exterior_facet_indices(msh.topology)), MPI.SUM)
    assert n_ext == info["n_boundary_faces"]
    # the same mesh on any number of ranks: the total volume
    volume = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(msh))), MPI.SUM)
    serial = read_cgns_volume(o_grid_files["volume"])
    element = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
    serial_mesh = dolfinx.mesh.create_mesh(MPI.COMM_SELF, serial["hexes"].astype(np.int64), element,
                                           serial["points"])
    serial_volume = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ufl.dx(serial_mesh)))
    assert volume > 0 and np.isclose(volume, serial_volume, rtol=1e-12)


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_dolfinx_mesh("mesh.obj")
