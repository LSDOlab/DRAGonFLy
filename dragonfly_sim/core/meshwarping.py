from mpi4py import MPI
import numpy as np
from petsc4py import PETSc

import resource
import datetime
import os
import shutil
import tempfile
from time import perf_counter

# These only take effect if jax's backend has not been initialised yet; export
# them before starting Python to be sure. Note that XLA:CPU sizes its own
# thread pool from NPROC (else the core count), which neither setting bounds:
# measured 2026-09-30 on jax 0.11.2, each rank uses ~3.4 cores in the warp
# kernels without NPROC. A one-worker pool (NPROC=1, or one-core pinning) is
# NOT set here: under one-core pinning, nested XLA executions from inside csdl
# host callbacks deadlocked.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import jax
import jax.numpy as jnp
# Mandatory, and before any idwarp_jax call: the kd-tree warper takes its host
# dtype from jnp.asarray(volume_points), so without x64 it silently runs in
# float32 -- which cannot difference O(300) coordinates against O(1e-5) motions.
jax.config.update("jax_enable_x64", True)

import inspect

from idwarp_jax.vol_warper import make_deformer
from idwarp_jax.warp import compute_idwarp_reference_length

import csdl_alpha as csdl

from dragonfly_sim.utils.solver_profiling import PROFILER as _PROF
from dragonfly_sim.core.meshwarping_rom import SurfaceFeatures, WarpROM, warp_rom_node_data, CornerQuality
from dragonfly_sim.core.idwarp_spmm import SpMMWarp
# ordered_callbacks needs csdl_alpha with ordered custom-operation callbacks (branch
# mpi_callback_issue); older versions ignore it, and MPI runs give wrong gradients.
assert hasattr(csdl.CustomExplicitOperation, "ordered_callbacks"), \
    "csdl_alpha is too old: custom-operation callbacks are not ordered under MPI"

# build_volume_warp applies a rigid pitch rotation to its output; pitch 0
# makes it an exact identity (cos 0 = 1, sin 0 = 0).
_NO_PITCH = {"pitch": 0.0}


def _rotate_pitch(xyz_flat, pitch_degrees):
    """idwarp_jax.build_volume_pts_func's rigid pitch rotation about the y axis."""
    xyz = xyz_flat.reshape((-1, 3))
    theta = pitch_degrees * jnp.pi / 180.0
    c, s = jnp.cos(theta), jnp.sin(theta)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return jnp.stack((c * x + s * z, y, -s * x + c * z), axis=1).reshape(xyz_flat.shape)


def build_volume_warp(mesh_dict, volume_points, device, **kwargs):
    """idwarp_jax.build_volume_pts_func(mesh_dict, volume_points, device, return_aux=True), built through the
    package's make_deformer, which also takes the IDW weight's exponents and blending factor (aExp, bExp,
    alpha; build_volume_pts_func does not pass them on). Returns (warp(Xs, {"pitch": deg}) -> volume points,
    warp_vjp(Xs, {"pitch": deg}, d_volume) -> (d_Xs, {"pitch": d}), aux with aux["kdtree"] the kd-tree
    implementation data). kwargs: make_deformer's keywords (print_timings is ignored); `volume_points` must
    be passed, as the same array, to every call of the deformer, which the returned functions do."""
    kwargs = dict(kwargs)
    kwargs.pop("print_timings", None)
    known = inspect.signature(make_deformer).parameters
    unknown = sorted(set(kwargs) - set(known))
    if unknown:
        raise TypeError("idwarp_jax's make_deformer takes no {}".format(", ".join(unknown)))
    wall_points, wall_ids, wall_faces, deform, deform_vjp = make_deformer(
        mesh_dict, device, _rotate_pitch, reference_volume_points=volume_points, **kwargs)

    def warp(surface_points, flow_condition):
        return deform(surface_points, volume_points, flow_condition["pitch"])

    def warp_vjp(surface_points, flow_condition, d_volume):
        d_surface, d_pitch = deform_vjp(surface_points, volume_points, flow_condition["pitch"], d_volume)
        return d_surface, {"pitch": d_pitch}

    aux = {"wall_points": wall_points, "wall_ids": wall_ids, "wall_faces": wall_faces,
           "kdtree": deform._kdtree_state["aux"]}
    return warp, warp_vjp, aux


def _make_deformer_default(name):
    return inspect.signature(make_deformer).parameters[name].default


# Propagate movement of the wall nodes to the volume nodes by inverse-distance weighting
class IDWarp_jax(csdl.CustomExplicitOperation):
    """IDW mesh deformation via the ``idwarp-jax`` package's kd-tree warper.

    Maps the replicated ``(M_global, dim)`` wall-node motions
    (``evaluate(bdry_motions, shape_parameters)``, usually
    ``shape_design.FFDShapeParameterization.wall_displacement``) to rank-local volume
    node motions, in geometry-node order. Because the map is closed form rather
    than a PDE solve, this is a ``CustomExplicitOperation`` -- CSDL calls
    ``compute`` and ``compute_jacvec_product``.

    Everything that is a property of the mesh rather than of the warp lives on
    the ``Mesh`` (mesh_manager): the wall and anchor node sets
    and their global numbering (``Mesh.boundary_node_set``), the tagged facets
    and their orientation, applying/resetting node motions, mesh quality, and
    the output files. The wall numbering here is the mesh's wall node set's.

    The warp itself is ``idwarp_jax.build_volume_pts_func`` (built here by build_volume_warp), a kd-tree IDWarp
    that batches its forward and reverse passes internally, so its memory stays
    bounded without any chunking here. ``err_tol`` is its pruning tolerance,
    relative to the IDW denominator; ``err_tol=0`` disables pruning and gives
    the exact dense IDW sum. This class only turns the mesh's wall and anchor
    node sets into the package's surface and moves arrays between CSDL and it.

    MPI
    ---
    Volume points are mutually independent and each one needs the *whole*
    surface -- which every rank already has, since ``bdry_motions`` is a
    replicated ``(M_global, dim)`` array. So each rank builds its own warper
    over its own interior nodes against the global surface. The forward pass
    needs no collectives at all; the reverse pass needs exactly one
    ``Allreduce``, in ``compute_jacvec_product``, to sum every rank's
    contribution to the gradient with respect to the replicated wall motions.

    Those collectives run inside csdl's JAX callbacks, so ``ordered_callbacks``
    must stay True: otherwise XLA may run two of them concurrently (e.g. the
    drag and lift reverse passes) and cross-pair the Allreduces across ranks.

    Anchor nodes
    ------------
    IDW is a *normalized* weighted average, so unlike an elasticity warp it
    has no farfield decay -- it reproduces rigid modes everywhere. A rigid wall
    translation of 0.1 moves a point 300 units away by 0.1. The non-moving
    boundaries are therefore made part of the prescribed surface, held at zero
    displacement; ``anchor_meshtag_vals`` selects them. Together with the
    package's mirror about y = 0 this gives the usual mesh-deformation
    boundary conditions:

        farfield  u = 0            ->  anchor nodes, prescribed zero
        symmetry  u_normal = 0     ->  mirror about y = 0
        wall      u = prescribed   ->  prescribed from bdry_motions

    Symmetry
    --------
    The package always mirrors the surface about y = 0, and pins surface nodes
    within ``symmetry_tolerance`` of that plane to it. In 3D that is the
    model's symmetry plane, which windtunnel_model also hard-codes at
    y = 0. The pin is applied to the wall motions here too (``_project``), so
    the wall nodes move exactly as the warp assumed they do.

    2D
    --
    The package is intrinsically three-dimensional (cross products, 3x3
    Rodrigues matrices) and gives zero area to faces with fewer than three
    nodes -- and a 2D boundary facet is a two-node line. So each boundary edge
    is extruded into a quad (``extrusion_width``). The 2D plane is embedded as
    the **x-z** plane -- not x-y, which the y = 0 mirror would reflect about the
    chord line -- with the ribbon spanning ``y = -w/2 .. +w/2`` and the volume
    nodes at y = 0. Every ribbon normal then has n_y = 0 exactly, so each
    rotation is about y, so every surface node contributes exactly zero y
    displacement; and each volume node is its own mirror image, so the mirrored
    contributions duplicate the real ones and change nothing but the cost.

    Parameters
    ----------
    mesh_obj : mesh_manager.Mesh, with its boundary facets
        tagged. Its ``output_suffix`` (Mesh.configure_output) names this
        class's memory logs.
    wall_meshtag_val : tag of the moving (design) surface.
    anchor_meshtag_vals : tags of the boundaries held at zero displacement.
        Pass ``()`` to disable anchoring -- but read the note above first.
    extrusion_width : 2D only; width of the extruded boundary ribbon. ``None``
        derives it from the smallest boundary edge. See
        ``_resolve_extrusion_width`` for why the default is what it is -- the
        choice trades IDW distance fidelity against the conditioning of Newell's
        method, and neither limit is safe.
    LdefFact : IDWarp's dimensionless deformation length:
        ``Ldef = LdefFact * Ldef0``, with ``Ldef0`` the largest distance from
        the wall nodes' centroid to a wall node. The package takes ``Ldef0``
        over every prescribed node, anchors included -- the farfield radius --
        so the factor is rescaled before it is passed on.
    reuse_tol : the forward warp is not repeated when the wall displacement is
        within this absolute tolerance (largest entry) of the one the last
        warp used; see ``compute``. Finite-difference steps must exceed it.
    err_tol : kd-tree pruning tolerance, see above. Measured against
        ``err_tol=0`` on the 2D NACA0012 mesh: 1e-6 gives 1.2e-3 relative
        motion error at half the cost; 1e-10 prunes almost nothing (cost of
        the exact sum). On the 3D wing mesh 1e-6 keeps ~25% of the dense
        interactions, with a ~47 GiB host route cache summed over all ranks.
    **idwarp_kwargs : forwarded to the package's ``make_deformer`` (build_volume_warp), including the IDW
        weight's ``aExp``, ``bExp`` and ``alpha`` (defaults 3, 5, 0.25), over these
        defaults:

        - ``normal_eps = warp_eps = 1e-30``. The package defaults (1e-6) are
          dimensional: ``normal_eps`` is added to |2A|^2 of every face, which
          is ~1e-14 for a 2D ribbon quad and ~1e-10 for a small 3D wall face,
          and ``warp_eps`` floors every IDW distance at 1e-3. Either would
          wreck the warp.
        - ``symmetry_tolerance``: 0 in 2D, where no ribbon node may be pinned
          to y = 0; 1e-6 in 3D, the tolerance the model tags symmetry facets
          with.
        - ``target_batch_interactions = 1_000_000`` (package: 6e6). Each rank
          holds one batch of volume-point x source interactions in flight,
          and the reverse pass's working arrays scale with it: on the 3D wing
          mesh at err_tol=1e-6 they add ~0.9 GiB/rank at 1e6 vs ~2.4 GiB/rank
          at 6e6, with identical results and no measurable slowdown.
        - ``progress = print_timings = False``; this class reports its own
          timings.

        Everything else (``zeroCornerRotations``, ``cornerAngle``,
        ``useRotations``, ``rotation_eps``, ``bucket_size``, ``route_cache``,
        ...) is the package's default.
    rom : turn on the reduced-order warp (core/meshwarping_rom.py; off by
        default). The warp is exactly linear in its surface features, so every
        full warp is a snapshot pair and a new design is warped by projecting
        its features onto the snapshot POD basis: no kd-tree pass, forward or
        reverse. Wall and anchor rows are exact either way (``_assemble_motions``).
        The reduced warp is not meant to reproduce the full one, only to give a
        valid mesh that meets the boundary motion exactly; it is accepted when
        (1) its mesh passes the quality test below and (2) every wall node is
        within ``rom_boundary_tol`` (default 1e-14, the length of its offset)
        of the prescribed motion and every anchor node within it of zero
        (checked, though the rows are written directly). Otherwise the design is warped in full and added to
        the basis, after which the reduced warp reproduces it. The ROM is
        inactive (full warp and VJP) until it holds a snapshot.
    rom_min_jacobian_ratio, rom_min_scaled_jacobian_ratio : the quality test
        (meshwarping_rom.CornerQuality): at every corner of every cell, det J
        over its baseline value at least ``rom_min_jacobian_ratio`` (default
        0.1: positive and not collapsed) and the scaled Jacobian over its
        baseline value at least ``rom_min_scaled_jacobian_ratio`` (default 0.5:
        not sheared to half its baseline quality).
    rom_tol : optional limit on the indicator eta (meshwarping_rom), an
        estimate of the largest interior motion error, relative to the full
        warp, as a fraction of the local node spacing; None (default) does not
        limit it. It is loose by orders of magnitude on anisotropic meshes (on
        the Simple Transonic Wing's L3 mesh the true error was 1e-4..6e-4 eta;
        on the OAT15A mesh 0.0002-0.05 eta), so it is a diagnostic, not the
        acceptance test.
    rom_options : dict forwarded to ``WarpROM``: ``basis_mode`` ('global' or
        'local_weighted'), ``rb_size``, ``weightfunction``,
        ``n_nonzero_weights``, ``cubic_cutoff``, ``centering``, ``max_rank``,
        ``qr_rank_tol``; and ``rotation_free_route_cache`` ('none' by default,
        or 'host'), the route cache of the rotation-free warper (with
        rotations), which only runs while seeding and enriching: 'none' keeps
        it from doubling the host cache of the full warper.
    rom_seed_fn : optional callable returning ``(wall_displacements,
        parameter_vectors)`` (lists of (M_global, dim) arrays and design
        vectors), the initial snapshots, or a dict that also gives wall fields
        spanning every wall displacement (``_rom_active``); called on the first
        ``compute``, on every rank (e.g. FFDShapeParameterization.warp_rom_seeds).
    """
    ordered_callbacks = True    # MPI collectives in compute and compute_jacvec_product

    def __init__(
        self,
        mesh_obj,
        wall_meshtag_val: int = 2,
        anchor_meshtag_vals=(6,),  # the windtunnel's FARFIELD_TAG
        extrusion_width: float = None,
        LdefFact: float = 1.0,
        err_tol: float = 1.0e-6,
        reuse_tol: float = 1.0e-12,
        rom: bool = False,
        rom_tol: float = None,
        rom_min_jacobian_ratio: float = 0.1,
        rom_min_scaled_jacobian_ratio: float = 0.5,
        rom_boundary_tol: float = 1.0e-14,
        rom_options: dict = None,
        rom_seed_fn=None,
        **idwarp_kwargs,
    ):
        super().__init__()
        # derivative_timer(phase, seconds), if set (DG_windtunnel_model sets it): told the wall time of every
        # derivative product, phase 'idwarp_jvp' or 'idwarp_vjp'
        self.derivative_timer = None

        self.mesh = mesh_obj
        comm = self.mesh.mesh.comm
        # the last forward warp: its input and output, reused when CSDL
        # re-evaluates the same design (see compute)
        self.reuse_tol = float(reuse_tol)
        self._last_bdry_motions = None
        self._last_motions = None
        # whether the last forward warp's motions came from the reduced warp (False: a full warp,
        # including a rejected reduced warp's enrichment), and the rom_enabled it was computed with
        self.last_warp_reduced = False
        self._last_rom_enabled = None

        self.dimensions = self.mesh.mesh.geometry.dim
        self.wall_meshtag_val = wall_meshtag_val
        self.anchor_meshtag_vals = tuple(anchor_meshtag_vals or ())
        self._extrusion_width_arg = extrusion_width
        self.LdefFact = float(LdefFact)
        self.err_tol = float(err_tol)
        self.N_local = self.mesh.n_owned_nodes

        # Columns of the package's 3D arrays that hold the physical coordinates.
        # In 2D, column 1 is the extrusion direction (see the class docstring).
        self._cols = [0, 2] if self.dimensions == 2 else [0, 1, 2]

        self._idwarp_kwargs = dict(
            normal_eps=1.0e-30, warp_eps=1.0e-30,
            symmetry_tolerance=0.0 if self.dimensions == 2 else 1.0e-6,
            target_batch_interactions=1_000_000,
            progress=False, print_timings=False)
        self._idwarp_kwargs.update(idwarp_kwargs)
        if self._idwarp_kwargs.get("weight_cache", "none") != "none":
            if "weight_cache" not in inspect.signature(make_deformer).parameters:
                PETSc.Sys.Print("[IDWarp_jax] WARNING: this idwarp_jax has no weight cache (it needs its weight-cache "
                                "version); warping without it")
                self._idwarp_kwargs.pop("weight_cache")

        # ---- the prescribed surface: the mesh's wall and anchor node sets ---
        # A node shared by the wall and an anchor boundary stays with the wall:
        # it has to move.
        self.wall = self.mesh.boundary_node_set((wall_meshtag_val,))
        self.anchors = self.mesh.boundary_node_set(self.anchor_meshtag_vals,
                                                   exclude=self.wall)
        self.M_global = self.wall.n_global
        prescribed = np.zeros(self.N_local, dtype=bool)
        prescribed[self.wall.local_idx] = True
        prescribed[self.anchors.local_idx] = True
        self._interior_local_idx = np.flatnonzero(~prescribed).astype(np.int64)
        self._n_interior = self._interior_local_idx.size
        # Surface node ids: the wall block first, so a wall node id equals its
        # wall global id, then the anchor block.
        self._n_surface_nodes = self.wall.n_global + self.anchors.n_global

        self._build_global_surface_topology()
        # With the reduced warp and rotations, a rotation-free warper over the same
        # volume points follows: it loads this warper's kd-tree routes (they do not
        # depend on the rotations) instead of recomputing them, whose transient
        # memory is several times the routes' own
        self._route_dir = None
        if rom and self._idwarp_kwargs.get("useRotations", True):
            self._route_dir = self._idwarp_kwargs.get("cached_routes") or \
                tempfile.mkdtemp(prefix="idwarp_routes_rank{}_".format(self.mesh.mesh.comm.rank))
            self._own_route_dir = "cached_routes" not in self._idwarp_kwargs
        self._build_warper()

        self.rom_enabled = bool(rom)
        self.rom = None
        self.rom_tol = np.inf if rom_tol is None else float(rom_tol)
        self.rom_min_jacobian_ratio = float(rom_min_jacobian_ratio)
        self.rom_min_scaled_jacobian_ratio = float(rom_min_scaled_jacobian_ratio)
        self.rom_boundary_tol = float(rom_boundary_tol)
        self._rom_seed_fn = rom_seed_fn
        self._rom_seeded = False
        self.rom_stats = dict(seed_warps=0, u_warps=0, full_forward=0, rom_forward=0, enrichments=0,
                              full_reverse=0, rom_reverse=0, reused=0, max_eta=0.0,
                              t_full_forward=0.0, t_rom_forward=0.0, t_full_reverse=0.0,
                              t_rom_reverse=0.0, t_seed=0.0, rejected_quality=0, rejected_boundary=0,
                              rejected_eta=0, min_jacobian_ratio=np.inf, min_scaled_jacobian_ratio=np.inf)
        if self.rom_enabled:
            self._build_rom(dict(rom_options or {}))

        PETSc.Sys.syncPrint(
            "[IDWarp_jax] rank {}: N_local={}, M_local={}, anchor_local={}, "
            "interior={}".format(
                comm.Get_rank(), self.N_local, self.wall.n_local,
                self.anchors.n_local, self._n_interior))
        PETSc.Sys.syncFlush()
        PETSc.Sys.Print(
            "[IDWarp_jax] M_global={}, anchor_global={}, n_surface_rows={}, "
            "n_faces={}, LdefFact={}, err_tol={:.1e}".format(
                self.M_global, self.anchors.n_global, self._n_surface_rows,
                len(self._mesh_dict["faces"]["type"]), self.LdefFact, self.err_tol))


    # ==================================================================
    # construction helpers
    # ==================================================================

    def _build_global_surface_topology(self):
        """Assemble the replicated prescribed surface as the package's mesh dict.

        ``self._mesh_dict`` holds ``points`` (the surface rows, ``self._Xs0``)
        and ``faces`` (every face with type 1, so wall and anchor faces are all
        prescribed). Every rank ends up with byte-identical arrays, because
        every rank has to evaluate the IDW sum against the whole surface.
        """
        comm = self.mesh.mesh.comm
        dim = self.dimensions

        node_coords = np.zeros((self._n_surface_nodes, 3), dtype=np.float64)
        node_coords[:self.M_global, self._cols] = self.wall.coords
        node_coords[self.M_global:, self._cols] = self.anchors.coords

        all_tags = (self.wall_meshtag_val,) + self.anchor_meshtag_vals
        local_faces, local_facet_idx = self.mesh.tagged_facets(
            all_tags, np.concatenate([self.wall.geom_gids, self.anchors.geom_gids]))

        if self.dimensions == 2:
            self._n_layers = 2
            self._extrusion_width = self._resolve_extrusion_width(node_coords, local_faces)
            half_w = 0.5 * self._extrusion_width
            # Layer-major row numbering: row = layer * n_nodes + node_id, so the
            # wall rows of layer 0 are [0, M_global) and _expand/_fold are plain
            # reshapes. The ribbon runs along y, out of the embedded x-z plane.
            Xs0 = np.vstack([node_coords, node_coords])
            Xs0[:self._n_surface_nodes, 1] = -half_w
            Xs0[self._n_surface_nodes:, 1] = +half_w
            if local_faces.size:
                a = local_faces[:, 0]
                b = local_faces[:, 1]
                conn = np.column_stack([
                    a, b,
                    b + self._n_surface_nodes,
                    a + self._n_surface_nodes,
                ])
            else:
                conn = np.zeros((0, 4), dtype=np.int64)
        else:
            self._n_layers = 1
            self._extrusion_width = None
            Xs0 = node_coords
            conn = local_faces      # quads already in cyclic order

        n_flipped = 0
        if conn.shape[0]:
            cell_mids = np.zeros((local_facet_idx.size, 3), dtype=np.float64)
            cell_mids[:, self._cols] = \
                self.mesh.facet_cell_midpoints(local_facet_idx)[:, :dim]
            conn, n_flipped = self.mesh.orient_facets(conn, Xs0, cell_mids)

        # Rank-order concatenation, so every rank sees the same face ordering.
        gathered = comm.allgather(np.ascontiguousarray(conn, dtype=np.int32))
        gathered = [g for g in gathered if g.size]
        if gathered:
            global_conn = np.concatenate(gathered, axis=0)
        else:
            raise RuntimeError(
                "IDWarp_jax: no tagged boundary facets found for tags {}.".format(
                    (self.wall_meshtag_val,) + self.anchor_meshtag_vals))

        self._n_surface_rows = Xs0.shape[0]
        self._Xs0 = np.ascontiguousarray(Xs0, dtype=np.float64)
        self._mesh_dict = {
            "points": self._Xs0,
            "faces": {
                "points": np.ascontiguousarray(global_conn, dtype=np.int32),
                "type": np.ones(global_conn.shape[0], dtype=np.int32),
            },
        }

        self._check_surface_topology(n_flipped)


    def _resolve_extrusion_width(self, node_coords, local_faces):
        """Pick the 2D ribbon width: a fraction of the shortest boundary edge.

        Two effects pull in opposite directions, and the factor below is where
        they balance.

        Smaller w is better for the IDW geometry: w enters the distance as
        sqrt(d_xy^2 + w^2/4), so a width comparable to the near-wall spacing
        would blunt exactly the weight concentration that makes the warp follow
        the surface. At w = 0.1 * h_min the nearest volume node sees its
        distance inflated by 0.125%, which is nothing.

        Larger w is better for conditioning. Newell's method in idwarp_jax's
        normal.py sums cross products of *absolute* coordinates, whose
        magnitudes are set by the farfield, and those terms have to cancel down to twice the face area --
        which for a ribbon quad is only edge_length * w. The relative error in
        the resulting normal therefore goes as 1/w. Measured on the 2D mesh, as
        the error in reproducing a rigid surface translation:

            w = 1e-5   ->  6.5e-08        w = 1e-2   ->  6.7e-11
            w = 1e-4   ->  6.7e-09        w = 1e-1   ->  6.7e-12
            w = 1e-3   ->  6.7e-10        w = 1e+0   ->  6.6e-13

        0.1 * h_min puts that error around 1e-9 for an O(1) displacement, four
        orders below the smallest cell, at a distance distortion of 0.1%.
        (3D is unaffected: real surface faces have areas many orders larger than
        an extruded ribbon's, so nothing cancels catastrophically.)

        The minimum is taken over every prescribed boundary edge, so in practice
        it is set by the wall, where the edges are finest.
        """
        if self._extrusion_width_arg is not None:
            return float(self._extrusion_width_arg)
        comm = self.mesh.mesh.comm
        if local_faces.size:
            p0 = node_coords[local_faces[:, 0]]
            p1 = node_coords[local_faces[:, 1]]
            local_min = float(np.linalg.norm(p1 - p0, axis=1).min())
        else:
            local_min = np.inf
        global_min = comm.allreduce(local_min, op=MPI.MIN)
        if not np.isfinite(global_min) or global_min <= 0.0:
            global_min = 1.0
        return 1.0e-1 * global_min

    def _check_surface_topology(self, n_flipped):
        """Fail loudly if the ranks assembled different surfaces.

        Identical on every rank, byte for byte: otherwise ranks evaluate
        different surfaces and the gradients they reduce are incoherent. A
        content hash rather than a sum, so a permutation cannot slip through.
        """
        comm = self.mesh.mesh.comm
        import hashlib
        faces = self._mesh_dict["faces"]["points"]
        digest = (hashlib.sha1(faces.tobytes()).hexdigest(),
                  hashlib.sha1(self._Xs0.tobytes()).hexdigest())
        digests = comm.allgather(digest)
        if any(d != digests[0] for d in digests):
            raise RuntimeError(
                "IDWarp_jax: the assembled prescribed surface differs between "
                "ranks. Per-rank (faces, Xs0) hashes: {}".format(digests))

        PETSc.Sys.Print(
            "[IDWarp_jax] surface: {} faces of {} nodes, {} rows, "
            "{} reversed for outward winding".format(
                faces.shape[0], faces.shape[1], self._n_surface_rows,
                comm.allreduce(n_flipped, op=MPI.SUM)))

    def _build_warper(self):
        """Build this rank's idwarp_jax warper over its own interior nodes.

        The volume points are the interior nodes only: wall motions are
        prescribed and anchors are held at zero, so neither needs warping. A
        rank that owns no interior node gets one dummy point, because the
        package cannot preprocess an empty volume.
        """
        msh = self.mesh.mesh
        comm = msh.comm
        t0 = perf_counter()

        n_vol = max(self._n_interior, 1)
        self._Xv0 = np.zeros((n_vol, 3), dtype=np.float64)
        if self._n_interior:
            self._Xv0[:, self._cols] = \
                msh.geometry.x[:self.N_local, :self.dimensions][self._interior_local_idx]
        else:
            self._Xv0[0] = self._Xs0.mean(axis=0)

        # The package takes Ldef0 over every prescribed row, anchors included;
        # rescale so that Ldef = LdefFact * Ldef0 over the wall rows, as in IDWarp.
        wall_rows = (np.arange(self._n_layers)[:, None] * self._n_surface_nodes
                     + np.arange(self.M_global)).reshape(-1)
        ldef0_wall = float(compute_idwarp_reference_length(self._Xs0[wall_rows]))
        ldef0_surface = float(compute_idwarp_reference_length(self._Xs0))
        ldef_fact = self.LdefFact * ldef0_wall / ldef0_surface
        self._pkg_ldef_fact = ldef_fact

        # Pinned by the package to y = 0, so pinned here too (see _project).
        tol = self._idwarp_kwargs["symmetry_tolerance"]
        self._on_symmetry = np.abs(self._Xs0[:self.M_global, 1]) < tol

        route_kw = {} if self._route_dir is None else {"cached_routes": self._route_dir}
        self._warp, self._warp_vjp, aux = build_volume_warp(
            self._mesh_dict, self._Xv0, jax.devices("cpu")[0],
            LdefFact=ldef_fact, err_tol=self.err_tol, **{**self._idwarp_kwargs, **route_kw})
        self.Ldef = float(aux["kdtree"]["ldef"])
        # the kd-tree data for the batched seeding (SpMMWarp, set up with the reduced warp: _build_rom). The
        # batched warps stand in for _warp only while it is still this package function (a wrapped or replaced
        # _warp is called one surface at a time)
        self._kdtree_aux = aux["kdtree"]
        self._warp_many_fn = None
        self._warp_pkg = self._warp
        # the surface-feature map and the batched warps (_build_batched_warp), for the reduced warp and the
        # forward derivative
        self._features = None
        self._spmm = None

        # The package numbers its surface by np.unique over the face nodes; our
        # row indexing only holds if that is every row, in order. An unreferenced
        # row would also carry zero area -- a silent hole in the IDW sum.
        if not np.array_equal(aux["wall_ids"], np.arange(self._n_surface_rows)):
            raise RuntimeError(
                "IDWarp_jax: {} of {} prescribed surface rows are not referenced "
                "by any face.".format(
                    self._n_surface_rows - len(aux["wall_ids"]), self._n_surface_rows))
        # Strictly positive area weights -- catches degenerate or bowtie faces
        # that survive the orientation pass.
        Ai = np.asarray(aux["kdtree"]["surface_area"])
        if not np.all(Ai > 0.0):
            raise RuntimeError(
                "IDWarp_jax: {} prescribed surface nodes have non-positive area "
                "weight (min {:.3e}); the surface faces are degenerate or wound "
                "inconsistently.".format(int((Ai <= 0.0).sum()), float(Ai.min())))

        # Compile every batch shape now, not inside csdl's jax.pure_callback:
        # compilation, with its thread spawning under a held GIL, is the risky
        # part of re-entering JAX from a callback.
        self._warp(self._Xs0, _NO_PITCH)
        self._warp_vjp(self._Xs0, _NO_PITCH, np.zeros_like(self._Xv0))

        routes_gib = aux["kdtree"]["routes"].nbytes / 2**30
        cache_gib = aux["kdtree"]["route_cache_nbytes"] / 2**30
        weights_gib = aux["kdtree"].get("weight_cache_nbytes", 0) / 2**30
        PETSc.Sys.Print(
            "[IDWarp_jax] warper: Ldef = {:.4e} (LdefFact {} x wall Ldef0 {:.4e}), "
            "Ai in [{:.3e}, {:.3e}], routes max {:.3f} GiB/rank + host cache max "
            "{:.3f} GiB/rank + weight cache max {:.3f} GiB/rank, setup incl. compilation {:.2f} s".format(
                aux["kdtree"]["ldef"], self.LdefFact, ldef0_wall,
                float(Ai.min()), float(Ai.max()),
                comm.allreduce(routes_gib, op=MPI.MAX),
                comm.allreduce(cache_gib, op=MPI.MAX),
                comm.allreduce(weights_gib, op=MPI.MAX),
                comm.allreduce(perf_counter() - t0, op=MPI.MAX)))

    def _build_rom(self, rom_options):
        """The surface-feature map, the indicator data, the rotation-free warper and an
        empty WarpROM (meshwarping_rom).

        The feature map takes this warper's own settings, so it reproduces the
        package's (M, b). With rotations, a second kd-tree warper over the same
        volume points without rotations gives the displacement part A_u u of the
        warp. Every jit is compiled here rather than inside a csdl callback (see
        _build_warper).
        """
        t0 = perf_counter()
        comm = self.mesh.mesh.comm
        kw = self._idwarp_kwargs
        rotations = bool(kw.get("useRotations", True))
        node_data = warp_rom_node_data(self.mesh, self._interior_local_idx, self.wall.coords)
        self.rom_h_min = node_data[2]
        # with the seeding's batched warps: many surfaces per pass over the kd-tree batches, as sparse-dense
        # products (core/idwarp_spmm.py). The weights do not depend on the rotations, so the rotation-free
        # warper's batched warps use the same weights with M = I
        self._build_batched_warp()
        z0 = self._features(self._Xs0)
        self._features.vjp(self._Xs0, np.zeros_like(z0))
        self._warp_u = None
        self._warp_u_many_fn = None
        self._warp_u_pkg = None
        u_route_cache = rom_options.pop("rotation_free_route_cache", "none")
        if rotations:
            u_kwargs = dict(kw)
            u_kwargs["useRotations"] = False
            u_kwargs["route_cache"] = u_route_cache
            u_kwargs["cached_routes"] = self._route_dir
            if u_route_cache != "host":
                # the weight cache lives with the host route cache (its default is off; an idwarp_jax without
                # it has no such argument)
                u_kwargs.pop("weight_cache", None)
            self._warp_u, _, u_aux = build_volume_warp(
                self._mesh_dict, self._Xv0, jax.devices("cpu")[0],
                LdefFact=self._pkg_ldef_fact, err_tol=self.err_tol, **u_kwargs)
            if self._own_route_dir:
                shutil.rmtree(self._route_dir, ignore_errors=True)
            self._warp_u_pkg = self._warp_u
            if not comm.allreduce(bool(u_aux["kdtree"]["routes_cache_hit"]), op=MPI.LAND):
                PETSc.Sys.Print("[IDWarp_jax] WARNING: the rotation-free warper recomputed its kd-tree "
                                "routes (not found in {})".format(self._route_dir))
            self._warp_u(self._Xs0, _NO_PITCH)
        self._warp_many_fn = lambda surfaces: self._spmm_displacements(surfaces, rotations)
        if rotations:
            self._warp_u_many_fn = lambda surfaces: self._spmm_displacements(surfaces, False)
        # a displacement residual below this (absolute) counts as in the span
        self.rom_u_tol = 1.0e-6 * self.rom_h_min
        self.rom_quality = CornerQuality(self.mesh)
        self.rom = WarpROM(comm, self._n_surface_rows, self._n_interior, self.dimensions, node_data,
                           rotations=rotations, **rom_options)
        PETSc.Sys.Print(
            "[IDWarp_jax] reduced-order warp on: smallest interior node spacing {:.3e}, rom_tol = {:.2e}, "
            "accepted if det J/det J0 >= {} and scaled J/baseline >= {}, "
            "rotations {}, options {}, setup {:.2f} s".format(
                self.rom_h_min, self.rom_tol, self.rom_min_jacobian_ratio,
                self.rom_min_scaled_jacobian_ratio, rotations, rom_options,
                comm.allreduce(perf_counter() - t0, op=MPI.MAX)))

    def _build_batched_warp(self):
        """The surface-feature map (SurfaceFeatures) with this warper's own settings, and the batched warps
        over its kd-tree data (SpMMWarp). Rank-local."""
        kw = self._idwarp_kwargs
        self._features = SurfaceFeatures(
            self._mesh_dict, useRotations=bool(kw.get("useRotations", True)),
            zeroCornerRotations=kw.get("zeroCornerRotations", True),
            cornerAngle=kw.get("cornerAngle", 30.0), normal_eps=kw["normal_eps"],
            rotation_eps=kw.get("rotation_eps", 1.0e-6), symmetry_tolerance=kw["symmetry_tolerance"])
        self._pinned_rows = np.abs(self._Xs0[:, 1]) < kw["symmetry_tolerance"]
        self._spmm = SpMMWarp(
            self._kdtree_aux, self._Xv0,
            **{k: kw.get(k, _make_deformer_default(k)) for k in ("aExp", "bExp", "alpha", "warp_eps")},
            target_batch_interactions=kw["target_batch_interactions"])

    def _surface_rows(self, wall):
        """Deformed surface rows for a (projected) (M_global, dim) wall motion."""
        return self._Xs0 + self._expand(wall)

    def _full_interior(self, Xs):
        """Full kd-tree warp of surface rows Xs: (n_vol, 3) interior displacements."""
        with _PROF.phase("mesh:warp"):
            return self._warp(Xs, _NO_PITCH) - self._Xv0

    def _interior_rows(self, interior_3d):
        """(n_interior, dim) physical columns of the warper's 3D interior output."""
        return interior_3d[:self._n_interior][:, self._cols]

    # seeding: surfaces per pass over the kd-tree batches (memory: ~100 B per source and surface for the
    # features, plus the (K, n_vol, 3) results)
    SEED_BATCH = 128

    def _spmm_displacements(self, surfaces, rotations):
        """(K, n_vol, 3) displacements of the warp, with or without rotations, of K surface-row arrays."""
        if rotations:
            mb = [self._features.mb(Xs) for Xs in surfaces]
            M, b = np.stack([m for m, _ in mb]), np.stack([v for _, v in mb])
        else:
            # M = I, b = Xs - Xs0 with the rows on y = 0 pinned there, as the package does
            M, b = None, np.stack([np.asarray(Xs, dtype=np.float64) - self._Xs0 for Xs in surfaces])
            b[:, self._pinned_rows, 1] = -self._Xs0[self._pinned_rows, 1]
        return self._spmm.displacements(M, b)

    def _batched(self, fn, many_fn, surfaces):
        """(n_vol, 3) interior displacements of the warp fn of each surface in the list: through many_fn
        (SpMMWarp: each kd-tree batch's weights once for SEED_BATCH surfaces) while fn is still the package's
        warp, else one by one."""
        out = []
        for start in range(0, len(surfaces), self.SEED_BATCH):
            chunk = surfaces[start:start + self.SEED_BATCH]
            with _PROF.phase("mesh:warp"):
                if many_fn is not None and fn is (self._warp_pkg if many_fn is self._warp_many_fn
                                                  else self._warp_u_pkg):
                    out.extend(np.asarray(many_fn(chunk)))
                else:
                    out.extend(np.asarray(fn(Xs, _NO_PITCH)) - self._Xv0 for Xs in chunk)
        return out

    def _add_rom_snapshot(self, Xs, z, p, interior_3d=None):
        """Full warp of Xs (or the given one, interior_3d), added to the ROM; returns the (n_vol, 3) interior
        motion.

        With rotations, the full warp is split into its displacement part A_u u --
        from the displacement snapshots when u is in their span, else from a
        rotation-free warp, which then becomes one -- and the rotation part.
        """
        if interior_3d is None:
            interior_3d = self._full_interior(Xs)
        v_full = self._interior_rows(interior_3d)
        rom = self.rom
        if rom.m is None:
            rom.add_displacement_snapshot(z, v_full, p)
            return interior_3d
        rom.add_rotation_snapshot(z, v_full - self._displacement_response(Xs, z, p), p)
        return interior_3d

    def _displacement_response(self, Xs, z, p):
        """A_u u of the features z (n_interior, dim): from the displacement snapshots when u is in their span,
        else from a rotation-free warp of Xs, which then becomes one."""
        rom = self.rom
        v_u, du = rom.displacement_part(z, p)
        if rom.u.n_snapshots == 0 or du > self.rom_u_tol:
            with _PROF.phase("mesh:warp"):
                v_u = self._interior_rows(self._warp_u(Xs, _NO_PITCH) - self._Xv0)
            rom.add_displacement_snapshot(z, v_u, p)
            self.rom_stats["u_warps"] += 1
        return v_u

    def seed_rom(self, wall_displacements, parameter_vectors):
        """Full warps of the given wall displacements, added as ROM snapshots.

        ``wall_displacements``: (M_global, dim) arrays (replicated);
        ``parameter_vectors``: the design vectors they belong to (the local
        weighting's distances are measured between those). Collective.
        """
        if self.rom is None:
            raise RuntimeError("seed_rom needs rom=True")
        t0 = perf_counter()
        surfaces = [self._surface_rows(self._project(np.asarray(disp, dtype=np.float64)))
                    for disp in wall_displacements]
        full = self._batched(self._warp, self._warp_many_fn, surfaces)
        if self.rom.m is None:
            for Xs, interior_3d, p in zip(surfaces, full, parameter_vectors):
                self._add_rom_snapshot(Xs, self._features(Xs), p, interior_3d=interior_3d)
                self.rom_stats["seed_warps"] += 1
        else:
            # every rotation snapshot in one batch append (one rotation of the basis instead of one per design)
            def rotation_snapshots():
                for Xs, interior_3d, p in zip(surfaces, full, parameter_vectors):
                    z = self._features(Xs)
                    v_full = self._interior_rows(interior_3d)
                    self.rom_stats["seed_warps"] += 1
                    yield z, v_full - self._displacement_response(Xs, z, p), p
            self.rom.add_rotation_snapshots(rotation_snapshots())
        self._rom_seeded = True
        dt = perf_counter() - t0
        self.rom_stats["t_seed"] += dt
        PETSc.Sys.Print("[IDWarp_jax] ROM seeded with {} full warps ({} rotation-free): {} snapshots, rank {} "
                        "(displacement rank {}), {:.2f} s".format(
                            len(wall_displacements), self.rom_stats["u_warps"], self.rom.n_snapshots, self.rom.rank,
                            self.rom.u_rank, dt))

    def seed_rom_displacement_fields(self, fields, parameter_vector):
        """Make the displacement part of the reduced warp exact on the span of
        the given scalar wall fields times every coordinate direction.

        ``fields`` (n, M_global): e.g. the FFD basis functions at the wall
        (FFDShapeParameterization.control_point_wall_fields), whose span holds
        every wall displacement of any shape layer. Without rotations the warp
        weights each surface displacement by one scalar per source, a mirrored
        (y = 0 symmetry) source flipping only the y component, so x and z share
        one scalar operator and y has its own. One rotation-free warp of the
        wall motion (phi, phi, 0) therefore gives the exact responses to phi in
        all three directions: n warps (plus one for the symmetry snap's offset)
        for 3n displacement snapshots. ``parameter_vector``: the design they
        are recorded at (the baseline). Collective.
        """
        if self.rom is None:
            raise RuntimeError("seed_rom_displacement_fields needs rom=True")
        t0 = perf_counter()
        rom = self.rom
        warp_u = self._warp_u if rom.m is not None else self._warp
        p = np.asarray(parameter_vector, dtype=np.float64).ravel()
        fields = np.atleast_2d(np.asarray(fields, dtype=np.float64))
        if fields.shape[1] != self.M_global:
            raise ValueError("fields of shape {}, expected (n, {})".format(fields.shape, self.M_global))

        warp_u_many = self._warp_u_many_fn if rom.m is not None else self._warp_many_fn
        n_rows = self._n_surface_rows
        probes = []
        for phi in fields:
            probe = np.zeros((self.M_global, self.dimensions))
            probe[:, 0] = phi
            if self.dimensions == 3:
                probe[:, 1] = phi
            probes.append(self._project(probe))
        # every field's rotation-free warp in one batched pass (the undeformed surface first)
        responses = self._batched(warp_u, warp_u_many, [self._Xs0] + [self._surface_rows(pr) for pr in probes])

        # the package pins symmetry rows to y = 0, so a design's features carry
        # u_y = -Xs0_y there (zero on an exact symmetry plane): its own snapshot
        r0 = responses[0]

        # every displacement snapshot in one batch append (one rotation of the basis instead of one per snapshot)
        def displacement_snapshots():
            yield self._features(self._Xs0), self._interior_rows(r0), p, ('field', 'offset')
            for k, (phi, probe, rk) in enumerate(zip(fields, probes, responses[1:])):
                r = (rk - r0)[:self._n_interior]
                for d, col in enumerate(self._cols):
                    wall = np.zeros((self.M_global, self.dimensions))
                    wall[:, d] = probe[:, 1] if col == 1 else phi
                    z = np.zeros((n_rows, 12))
                    z[:, :3] = self._expand(wall)
                    v = np.zeros((self._n_interior, self.dimensions))
                    v[:, d] = r[:, 1] if col == 1 else r[:, 0]
                    yield z.reshape(-1), v, p, ('field', k, d)
                self.rom_stats["u_warps"] += 1
        rom.add_displacement_snapshots(displacement_snapshots())
        self.rom_stats["u_warps"] += 1
        dt = perf_counter() - t0
        self.rom_stats["t_seed"] += dt
        PETSc.Sys.Print("[IDWarp_jax] ROM displacement part seeded from {} wall fields ({} rotation-free warps): "
                        "displacement rank {}, {:.2f} s".format(fields.shape[0], fields.shape[0] + 1,
                                                                rom.u_rank, dt))

    def _rom_active(self):
        """Seed lazily (collective), then: does the ROM hold a snapshot?

        ``rom_seed_fn`` returns ``(wall_displacements, parameter_vectors)`` or a
        dict (FFDShapeParameterization.warp_rom_seeds) with ``designs`` (that
        pair), ``displacement_fields`` (None, or wall fields for
        seed_rom_displacement_fields, seeded first) and ``baseline`` (their
        design vector).
        """
        if not self.rom_enabled:
            return False
        if not self._rom_seeded and self._rom_seed_fn is not None:
            seeds = self._rom_seed_fn()
            if isinstance(seeds, dict):
                if seeds.get('displacement_fields') is not None:
                    self.seed_rom_displacement_fields(seeds['displacement_fields'], seeds['baseline'])
                self.seed_rom(*seeds.get('designs', ([], [])))
            else:
                self.seed_rom(*seeds)
        return self.rom.n_snapshots > 0

    def rom_summary(self):
        """One line of warp counts and times (forward/reverse, full/reduced)."""
        st = self.rom_stats
        return ("[IDWarp_jax] warp summary: seeds {} + {} rotation-free ({:.1f} s); forward full {} ({:.1f} s) / "
                "reduced {} ({:.1f} s), {} enrichments, {} reused; reverse full {} ({:.1f} s) / reduced {} ({:.1f} s); "
                "rejected: {} quality, {} boundary, {} eta; accepted min det J/det J0 {:.3f}, scaled J/baseline "
                "{:.3f}; max eta {:.3e}; ROM snapshots {}, rank {}".format(
                    st["seed_warps"], st["u_warps"], st["t_seed"], st["full_forward"], st["t_full_forward"],
                    st["rom_forward"], st["t_rom_forward"], st["enrichments"], st["reused"],
                    st["full_reverse"], st["t_full_reverse"], st["rom_reverse"], st["t_rom_reverse"],
                    st["rejected_quality"], st["rejected_boundary"], st["rejected_eta"],
                    st["min_jacobian_ratio"], st["min_scaled_jacobian_ratio"],
                    st["max_eta"], self.rom.n_snapshots if self.rom is not None else 0,
                    self.rom.rank if self.rom is not None else 0))

    # ==================================================================
    # array plumbing between the CSDL variables and the idwarp_jax arrays
    # ==================================================================

    def _project(self, wall_vals):
        """Zero the y component of wall nodes on the symmetry plane.

        Takes and returns a full (M_global, dim) array. The package pins those
        nodes to y = 0 before warping, so this is the wall motion the warp
        actually assumed. A diagonal projection, hence its own adjoint.
        Identity in 2D, where no node is pinned.
        """
        if not self._on_symmetry.any():
            return wall_vals
        wall_vals = np.array(wall_vals, dtype=np.float64)
        wall_vals[self._on_symmetry, 1] = 0.0
        return wall_vals

    def _expand(self, wall_vals):
        """(M_global, dim) wall values -> (n_surface_rows, 3), in every layer.

        The anchor rows stay zero.
        """
        out = np.zeros((self._n_layers, self._n_surface_nodes, 3), dtype=np.float64)
        out[:, :self.M_global][..., self._cols] = wall_vals[:, :self.dimensions]
        return out.reshape(-1, 3)

    def _fold(self, rows):
        """Adjoint of ``_expand``: (n_surface_rows, 3) -> (M_global, dim).

        The layers are summed because the forward writes the same wall motion
        into every layer. The anchor rows are dropped: they are sensitivities
        with respect to a constant.
        """
        rows = np.asarray(rows).reshape(self._n_layers, self._n_surface_nodes, 3)
        return np.ascontiguousarray(
            rows[:, :self.M_global].sum(axis=0)[:, self._cols], dtype=np.float64)

    def _assert_planar(self, motion_3d):
        """In 2D the out-of-plane (y) motion must vanish identically.

        It does so exactly, per surface node: both nodal normals are in-plane, so
        the rotation is about y, so the y component of
        M (x_v - Xs0_i) + Xs_i - x_v is (+-w/2) + (-+w/2) = 0. A nonzero value
        here means the ribbon construction is wrong, not that a tolerance is
        tight.
        """
        if self.dimensions != 2 or motion_3d.size == 0:
            return
        max_dy = float(np.abs(motion_3d[:, 1]).max())
        scale = max(1.0, float(np.abs(motion_3d[:, self._cols]).max()))
        if max_dy > 1.0e-9 * scale:
            raise RuntimeError(
                "IDWarp_jax: 2D warp produced an out-of-plane motion of {:.3e} "
                "(in-plane scale {:.3e}). The extruded ribbon surface is not "
                "mirror-symmetric about y = 0.".format(max_dy, scale))

    def _boundary_error(self, motions, wall):
        """Largest per-node offset (Euclidean length), over all ranks, of the wall
        rows of ``motions`` from the (projected) prescribed wall motion and of
        the anchor rows from zero. Collective."""
        err = 0.0
        if self.wall.local_idx.size:
            err = float(np.linalg.norm(motions[self.wall.local_idx]
                                       - wall[self.wall.global_idx, :self.dimensions], axis=1).max())
        if self.anchors.local_idx.size:
            err = max(err, float(np.linalg.norm(motions[self.anchors.local_idx], axis=1).max()))
        return self.mesh.mesh.comm.allreduce(err, op=MPI.MAX)

    def _assemble_motions(self, wall_motions, interior_3d):
        """(N_local, dim) mesh-node motions in geometry-node order.

        Owned wall nodes take their rows of the replicated wall array, interior
        nodes the warp output; anchor nodes stay zero.
        """
        motions = np.zeros((self.N_local, self.dimensions), dtype=np.float64)
        motions[self.wall.local_idx] = \
            wall_motions[self.wall.global_idx, :self.dimensions]
        if self._n_interior:
            self._assert_planar(interior_3d)
            motions[self._interior_local_idx] = \
                interior_3d[:self._n_interior][:, self._cols]
        return motions


    # ==================================================================
    # CSDL interface
    # ==================================================================

    def evaluate(self, bdry_motions: "csdl.Variable", shape_parameters: "csdl.Variable"):
        """Register the operation.

        ``shape_parameters`` carries no derivative -- it is declared only to keep
        every rank's reverse chain attached to the design variables, including
        ranks that own no wall nodes.
        """
        self.name = "IDWarp_jax"

        self.declare_input("bdry_motions", bdry_motions)
        self.declare_input("shape_parameters", shape_parameters)

        mesh_node_motions = self.create_output(
            "mesh_node_motions", shape=(self.N_local, self.dimensions))

        self.declare_derivative_parameters(
            of="mesh_node_motions", wrt="shape_parameters", dependent=False)

        return mesh_node_motions

    def compute(self, input_vals, output_vals):
        """Forward warp. The only collective is the equality check and the log line:
        every rank already has the whole surface.

        CSDL runs the model again for each derivative evaluation of a design,
        so the same wall displacement arrives several times; the output of the
        last warp is returned when no entry of the wall displacement differs
        from the one that warp used by more than ``reuse_tol`` (absolute,
        default 1e-12). The reference stays the displacement actually warped,
        so small changes cannot add up unnoticed: once the displacement has
        moved more than ``reuse_tol`` from it, it is warped again.
        """
        t0 = perf_counter()
        bdry_motions = np.asarray(input_vals["bdry_motions"])

        # bdry_motions is replicated, but reduce the comparison anyway: the
        # ranks must agree on whether to warp
        last = self._last_bdry_motions
        # only within one mode: a full-warp query never gets a reduced warp's motions back
        same = (last is not None and last.shape == bdry_motions.shape
                and self._last_rom_enabled == self.rom_enabled
                and bool(np.all(np.abs(bdry_motions - last) <= self.reuse_tol)))
        if self.mesh.mesh.comm.allreduce(same, op=MPI.MIN):
            output_vals["mesh_node_motions"] = self._last_motions.copy()
            self.rom_stats["reused"] += 1
            PETSc.Sys.Print("[IDWarp_jax] forward warp: wall displacement within {:.0e} of the last "
                            "warp's, reusing it ({:.2f} s)".format(self.reuse_tol, perf_counter() - t0))
            return

        self._log_memory("before compute")
        # unknown until the new warp is complete
        self._last_bdry_motions = self._last_motions = None

        wall = self._project(bdry_motions)
        rom_active = self._rom_active()
        t0 = perf_counter()         # the seeding (first warp) has its own time, t_seed
        if rom_active:
            p = np.asarray(input_vals["shape_parameters"], dtype=np.float64).ravel()
            Xs = self._surface_rows(wall)
            with _PROF.phase("mesh:warp_rom"):
                z = self._features(Xs)
                v, eta = self.rom.forward(z, p)
            path = "reduced"
            reason = None
            if eta > self.rom_tol:
                reason, stat = "eta {:.3e} > {:.1e}".format(eta, self.rom_tol), "rejected_eta"
            else:
                interior_3d = np.zeros_like(self._Xv0)
                interior_3d[:self._n_interior][:, self._cols] = v
                motions = self._assemble_motions(wall, interior_3d)
                # the acceptance test: a valid mesh that meets the boundary motion
                bdry_err = self._boundary_error(motions, wall)
                with _PROF.phase("mesh:warp_rom_quality"):
                    jac, sj = self.rom_quality.evaluate(motions)
                if not bdry_err <= self.rom_boundary_tol:
                    reason, stat = "boundary rows off by {:.3e}".format(bdry_err), "rejected_boundary"
                elif jac < self.rom_min_jacobian_ratio or sj < self.rom_min_scaled_jacobian_ratio:
                    reason, stat = ("quality: det J/det J0 {:.3e}, scaled J/baseline {:.3e}".format(jac, sj),
                                    "rejected_quality")
                else:
                    path = "reduced (det J/det J0 {:.3f}, scaled J/baseline {:.3f})".format(jac, sj)
                    self.rom_stats["min_jacobian_ratio"] = min(self.rom_stats["min_jacobian_ratio"], jac)
                    self.rom_stats["min_scaled_jacobian_ratio"] = min(
                        self.rom_stats["min_scaled_jacobian_ratio"], sj)
            if reason is not None:
                # rejected: warp in full, use that, and add it as a snapshot. The
                # reduced warp then reproduces this design (to round-off, unless rb_size
                # truncates the basis), so the reduced VJP is that of the value returned
                interior_3d = self._add_rom_snapshot(Xs, z, p)
                motions = self._assemble_motions(wall, interior_3d)
                self.rom_stats["enrichments"] += 1
                self.rom_stats[stat] += 1
                path = "full + enrichment ({})".format(reason)
            self.rom_stats["max_eta"] = max(self.rom_stats["max_eta"], eta)
            dt = perf_counter() - t0
            if path.startswith("reduced"):
                self.rom_stats["rom_forward"] += 1
                self.rom_stats["t_rom_forward"] += dt
            else:
                self.rom_stats["full_forward"] += 1
                self.rom_stats["t_full_forward"] += dt
        else:
            path = "full"
            Xv_motion = self._full_interior(self._Xs0 + self._expand(wall))
            motions = self._assemble_motions(wall, Xv_motion)
            self.rom_stats["full_forward"] += 1
            self.rom_stats["t_full_forward"] += perf_counter() - t0
            eta = None
        output_vals["mesh_node_motions"] = motions
        self._last_bdry_motions = bdry_motions.copy()
        self._last_motions = motions.copy()
        self._last_rom_enabled = self.rom_enabled
        self.last_warp_reduced = path.startswith("reduced")

        local_max = float(np.abs(motions).max()) if motions.size else 0.0
        PETSc.Sys.Print(
            "[IDWarp_jax] forward warp{}: max |motion| = {:.6e}, {:.2f} s".format(
                "" if eta is None else " ({}, eta = {:.3e})".format(path, eta),
                self.mesh.mesh.comm.allreduce(local_max, op=MPI.MAX), perf_counter() - t0))
        self._log_memory("after compute")

    # ==================================================================
    # forward (tangent) derivative
    # ==================================================================

    def prepare_forward(self):
        """Build and compile what jacvec_forward needs now, outside csdl's callbacks (see _build_warper on
        why compilation must not happen inside one). Called by DG_windtunnel_model when it is set up for
        forward-mode derivatives; idempotent. Rank-local."""
        if self._spmm is None:
            self._build_batched_warp()
        self._features.jvp(self._Xs0, np.zeros_like(self._Xs0))

    def jacvec_forward(self, bdry_motions, d_bdry_motions, shape_parameters):
        """Tangents of the mesh node motions: (K, N_local, dim), the change of this rank's node motions for
        each of the K changes `d_bdry_motions` (K, M_global, dim) of the replicated wall motion, at the wall
        motion `bdry_motions` (and, for the reduced warp's basis, the design `shape_parameters`).

        The linearization of compute, and the transpose of compute_jacvec_product's reverse mode: owned wall
        nodes take their rows of the (projected) wall tangent, anchors stay zero, and interior nodes take the
        tangent of the warp in use. The warp is linear in the surface nodes' rotations and translations, so
        that of the full warp is the warp of their tangents: all K at once through the batched warps
        (SpMMWarp). Collective with the reduced warp, else rank-local."""
        self.prepare_forward()
        Xs = self._surface_rows(self._project(np.asarray(bdry_motions, dtype=np.float64)))
        d_walls = [self._project(np.asarray(d, dtype=np.float64)) for d in d_bdry_motions]
        dz = [self._features.jvp(Xs, self._expand(d)) for d in d_walls]
        out = np.empty((len(d_walls), self.N_local, self.dimensions))
        if self._rom_active():
            p = np.asarray(shape_parameters, dtype=np.float64).ravel()
            for k, (d_wall, dzk) in enumerate(zip(d_walls, dz)):
                with _PROF.phase("mesh:warp_rom_jvp"):
                    interior = np.zeros_like(self._Xv0)
                    interior[:self._n_interior][:, self._cols] = self.rom.tangent(dzk, p)
                out[k] = self._assemble_motions(d_wall, interior)
            return out
        rotations = bool(self._idwarp_kwargs.get("useRotations", True))
        for start in range(0, len(dz), self.SEED_BATCH):
            # the features are (u, M - I) per row; the warp takes (M, b), b = u - (M - I) Xs0
            rows = np.stack(dz[start:start + self.SEED_BATCH]).reshape(-1, self._n_surface_rows, 12)
            db, M = rows[..., :3], None
            if rotations:
                dM = rows[..., 3:].reshape(rows.shape[:2] + (3, 3))
                db = db - np.einsum("knij,nj->kni", dM, self._Xs0)
                M = np.eye(3) + dM
            with _PROF.phase("mesh:warp_jvp"):
                interior = self._spmm.displacements(M, db)
            for k, interior_k in enumerate(interior, start):
                out[k] = self._assemble_motions(d_walls[k], interior_k)
        return out

    def compute_jacvec_product(self, input_vals, output_vals, d_inputs, d_outputs, mode):
        """Matrix-free derivative products.

        mode 'fwd' (J v): d_inputs['bdry_motions'] -> d_outputs['mesh_node_motions'], see jacvec_forward.

        mode 'rev' (J^T v): each rank seeds only the
        rows it owns -- its own wall nodes for the identity block, its own
        interior nodes for the IDW block -- so the per-rank gradients are
        disjoint contributions to one (M_global, dim) array and summing them is
        exact.
        """
        t0 = perf_counter()
        self._log_memory("before compute_jacvec_product")

        if mode == "fwd":
            d_outputs["mesh_node_motions"] = self.jacvec_forward(
                input_vals["bdry_motions"], [d_inputs["bdry_motions"]], input_vals["shape_parameters"])[0]
            if self.derivative_timer is not None:
                self.derivative_timer("idwarp_jvp", perf_counter() - t0)
            self._log_memory("after compute_jacvec_product")
            return

        Xs = self._Xs0 + self._expand(self._project(input_vals["bdry_motions"]))

        if mode == "rev":
            d_out = d_outputs.get(
                "mesh_node_motions",
                np.zeros((self.N_local, self.dimensions), dtype=np.float64))

            use_rom = self._rom_active()
            if use_rom:
                # the transpose of the reduced warp: interior cotangent -> feature
                # cotangent (this rank's feature rows) -> surface rows
                p = np.asarray(input_vals["shape_parameters"], dtype=np.float64).ravel()
                with _PROF.phase("mesh:warp_rom_vjp"):
                    g_z = self.rom.reverse(d_out[self._interior_local_idx], p)
                    d_Xs = self._features.vjp(Xs, g_z)
            else:
                seed = np.zeros_like(self._Xv0)
                seed[:self._n_interior][:, self._cols] = d_out[self._interior_local_idx]
                with _PROF.phase("mesh:warp_vjp"):
                    d_Xs, _ = self._warp_vjp(Xs, _NO_PITCH, seed)

            # Identity block: the owned wall rows of the output are the wall
            # motions themselves.
            identity = np.zeros((self.M_global, self.dimensions), dtype=np.float64)
            identity[self.wall.global_idx] = d_out[self.wall.local_idx]
            grad = self._project(self._fold(d_Xs) + identity)

            # Reduce here, unconditionally, and with the buffer-mode collective.
            # Every rank reaches this with a real data dependence, which is what
            # keeps it from being scheduled out of step -- the reverse chain on a
            # rank owning no wall nodes would otherwise fold to a compile-time
            # constant and its collective could run at any point relative to the
            # others. See shape_parameterization.WallFFD's docstring for the
            # full account.
            # The lowercase (pickle) form is avoided because this array is
            # (M_global, dim) and that channel is shared by every lowercase
            # collective on the communicator.
            grad_combined = np.empty_like(grad)
            self.mesh.mesh.comm.Allreduce(grad, grad_combined, op=MPI.SUM)
            d_inputs["bdry_motions"] = grad_combined

            dt = perf_counter() - t0
            key = "rom_reverse" if use_rom else "full_reverse"
            self.rom_stats[key] += 1
            self.rom_stats["t_" + key] += dt
            PETSc.Sys.Print(
                "[IDWarp_jax] reverse{}: |grad| = {:.6e}, {:.2f} s".format(
                    " (reduced)" if use_rom else "", float(np.linalg.norm(grad_combined)), dt))
            if self.derivative_timer is not None:
                self.derivative_timer("idwarp_vjp", dt)

        else:
            raise ValueError("mode must be 'fwd' or 'rev', got {!r}".format(mode))

        self._log_memory("after compute_jacvec_product")

    # ==================================================================
    # diagnostics
    # ==================================================================

    def _log_memory(self, note):
        if self.mesh.output_suffix is None:
            return
        mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rank = MPI.COMM_WORLD.Get_rank()
        fname = 'memory_logs/r{}_{}.log'.format(rank, self.mesh.output_suffix)
        try:
            with open(fname, 'a') as f:
                f.write('    {}  {}  {}  {}\n'.format(
                    datetime.datetime.now(), os.getpid(), mem,
                    "IDWarp_jax, " + note))
        except OSError:
            pass

