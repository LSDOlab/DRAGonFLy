"""
Mesh.apply_node_motions remembers the design vector it was built for: an equal
design leaves the mesh (and its listeners and quality check) alone, a different
one warps again from the baseline. Its validity check compares the sign of each
cell's Jacobian determinant with the baseline mesh.
"""
import numpy as np
import pytest
import ufl
import dolfinx
from mpi4py import MPI

from dragonfly_sim.core.mesh_manager import Mesh
from cases import jittered_square


pytestmark = [pytest.mark.unit_test]


@pytest.fixture
def mesh_obj():
    mo = Mesh(jittered_square(6, MPI.COMM_WORLD), lambda pts: np.zeros(pts.shape[1], dtype=bool))
    mo.n_listener_calls = 0
    mo.n_quality_calls = 0
    quality = mo._update_quality

    def counted_quality():
        mo.n_quality_calls += 1
        quality()

    def listener():
        mo.n_listener_calls += 1

    mo._update_quality = counted_quality
    mo.add_geometry_listener(listener)
    return mo


def _motions(mo, scale):
    n, gdim = mo.n_owned_nodes, mo.mesh.geometry.dim
    # smooth in the position, so every rank moves a shared node identically
    x = mo.baseline_nodes[:n, :gdim]
    return scale * np.column_stack([np.sin(3.0 * x[:, 1]), np.cos(2.0 * x[:, 0])])


def _owned(mo):
    return mo.mesh.geometry.x[:mo.n_owned_nodes, :mo.mesh.geometry.dim].copy()


def test_equal_design_skips_the_warp(mesh_obj):
    mo = mesh_obj
    design = np.array([0.1, -0.2, 0.3])
    valid = mo.apply_node_motions(_motions(mo, 0.01), design=design)
    x_first = mo.mesh.geometry.x.copy()
    assert (mo.n_listener_calls, mo.n_quality_calls) == (1, 1)

    # same design (a copy, as the CSDL callbacks pass): nothing is redone
    assert mo.apply_node_motions(_motions(mo, 0.01), design=design.copy()) is valid
    assert (mo.n_listener_calls, mo.n_quality_calls) == (1, 1)
    assert np.array_equal(mo.mesh.geometry.x, x_first)
    assert np.array_equal(mo.deformation_design, design)


def test_changed_design_warps_from_the_baseline(mesh_obj):
    mo = mesh_obj
    mo.apply_node_motions(_motions(mo, 0.01), design=np.array([1.0]))
    mo.apply_node_motions(_motions(mo, 0.02), design=np.array([2.0]))
    assert (mo.n_listener_calls, mo.n_quality_calls) == (2, 2)
    n, gdim = mo.n_owned_nodes, mo.mesh.geometry.dim
    # baseline + new motions, not baseline + both
    assert np.allclose(_owned(mo), mo.baseline_nodes[:n, :gdim] + _motions(mo, 0.02), atol=1e-14)
    assert np.array_equal(mo.deformation_design, [2.0])


def test_no_design_always_warps(mesh_obj):
    mo = mesh_obj
    mo.apply_node_motions(_motions(mo, 0.01))
    mo.apply_node_motions(_motions(mo, 0.01))
    assert (mo.n_listener_calls, mo.n_quality_calls) == (2, 2)
    assert mo.deformation_design is None
    # an unkeyed warp never matches a later keyed call
    mo.apply_node_motions(_motions(mo, 0.01), design=np.array([1.0]))
    assert mo.n_quality_calls == 3


def test_reset_clears_the_key(mesh_obj):
    mo = mesh_obj
    design = np.array([1.0, 2.0])
    mo.apply_node_motions(_motions(mo, 0.01), design=design)
    mo.reset_nodes()
    assert mo.deformation_design is None
    assert np.array_equal(mo.mesh.geometry.x, mo.baseline_nodes)
    mo.apply_node_motions(_motions(mo, 0.01), design=design)
    assert mo.n_quality_calls == 2


def test_different_length_design_is_different(mesh_obj):
    mo = mesh_obj
    mo.apply_node_motions(_motions(mo, 0.01), design=np.array([1.0, 2.0]))
    mo.apply_node_motions(_motions(mo, 0.01), design=np.array([1.0, 2.0, 3.0]))
    assert mo.n_quality_calls == 2


def test_failed_warp_leaves_no_key(mesh_obj):
    mo = mesh_obj
    design = np.array([1.0])
    mo.apply_node_motions(_motions(mo, 0.01), design=design)
    with pytest.raises(Exception):
        mo.apply_node_motions(np.zeros((3, 2)), design=np.array([2.0]))
    assert mo.deformation_design is None


def test_validity_flag_survives_a_skipped_call(mesh_obj):
    mo = mesh_obj
    design = np.array([1.0])
    valid = mo.apply_node_motions(_mirror(mo), design=design)
    assert valid is False
    assert mo.apply_node_motions(_mirror(mo), design=design) is False
    assert mo.n_quality_calls == 1


def _mirror(mo):
    """The node motions that mirror the unit square, x -> 1 - x: every cell is inverted."""
    x = mo.baseline_nodes[:mo.n_owned_nodes, 0]
    return np.column_stack([1.0 - 2.0 * x, np.zeros_like(x)])


def _det_j_signs(msh):
    """The signs of the cells' Jacobian determinants, over all ranks."""
    V0 = dolfinx.fem.functionspace(msh, ("DG", 0))
    det_j = dolfinx.fem.Function(V0)
    det_j.interpolate(dolfinx.fem.Expression(ufl.JacobianDeterminant(msh), V0.element.interpolation_points))
    return sorted(set().union(*msh.comm.allgather(set(np.sign(det_j.x.array).tolist()))))


@pytest.mark.parametrize("mirrored", [False, True], ids=["det J < 0", "det J > 0"])
def test_a_cell_is_inverted_when_its_det_j_changes_sign(mirrored):
    """Validity compares the sign of each cell's det J with the baseline mesh. dolfinx numbers the
    unit square's quadrilaterals with det J < 0, and these used to count as inverted as soon as
    they moved; mirroring the square gives det J > 0."""
    msh = jittered_square(6, MPI.COMM_WORLD)
    if mirrored:
        msh.geometry.x[:, 0] = 1.0 - msh.geometry.x[:, 0]
    assert _det_j_signs(msh) == ([1.0] if mirrored else [-1.0])
    mo = Mesh(msh, lambda pts: np.zeros(pts.shape[1], dtype=bool))
    assert mo.apply_node_motions(_motions(mo, 0.01)) is True
    assert mo.apply_node_motions(_mirror(mo)) is False
    assert mo.apply_node_motions(np.zeros_like(_mirror(mo))) is True
