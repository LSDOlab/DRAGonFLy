"""
Benchmark of the reduced-order IDW mesh warp against the full IDW warp on the Simple Transonic Wing's L3 mesh, in
wing_opt_rans_pod.py's shape parameter space (its wing_shape() and mesh-warp options, imported, so the two stay the
same), for several rotation bases. No flow solve.

1. Training, as the optimization does it on its first warp (IDWarp_jax._rom_active), with the batched SpMM warps
   (core/idwarp_spmm.py):
     - the displacement basis, once (it is exact for every design, and shared by every variant below): rotation-
       free warps of the FFD control-point wall fields (seed_rom_displacement_fields);
     - a rotation snapshot set per number of Latin-hypercube training designs N in --seed-random-list (default
       0 40 80): full warps at the seed designs of FFDShapeParameterization.warp_rom_seeds -- each shape
       variable at its bounds (both, or the upper with --warp-rom-seed-one-sided) plus N Latin-hypercube
       designs -- and their rotation parts (seed_rom). Each set is trained and timed on its own, as a run
       with --warp-rom-seed-random N would.
2. Variants: every rotation snapshot set with its global rotation basis of every snapshot direction (no
   truncation, the optimization's default; --warp-rom-basis and --warp-rom-rb-size must stay at theirs), plus
   'displacement_only' (the exact displacement part with no rotation part: what the rotation basis adds).
3. Test: --n-samples Latin-hypercube designs over the full bounds of the free shape variables (alpha does not move
   the mesh), each warped in full once and reduced with every variant (no acceptance test and no enrichment: the
   trained models stay fixed).

Errors per design and variant, with e = reduced - full node motions over all mesh nodes (each node once):
    rel_err       ||e|| / ||full motions||, all nodes
    rel_err_near  the same over the nodes within --near-wall-distance (default 0.5 m) of the wing surface (the
                  distance to the nearest undeformed wall node; the wall nodes themselves are included)
    abs_err_wall  ||e|| over the wall nodes (the reduced warp writes the wall rows directly: zero up to round-off)
The squared sums behind them (err2_*, ref2_*) are stored too, so other ratios can be formed afterwards.

IDW pruning tolerance: --warp-err-tol (default 5e-4, wing_opt_rans_pod's) sets the kd-tree pruning tolerance of every
full warp here -- the training warps (SpMM included) and the reference warp of each test design -- so the errors
above are against the full warp at that same tolerance. Each tolerance gets its own default --out-dir
(wing_warp_benchmark_warptol<tol>), so a sweep is one run per value:
    for tol in 1e-3 5e-4 1e-4; do mpirun -n 8 python wing_warp_benchmark.py --warp-err-tol $tol; done

Reduced wall times: the global basis does not depend on the design, so it is built before the timer (once, as in
the optimization; its build time is in training.json).

Outputs, in --out-dir:
    config.json    options, ranks, mesh and variable data (names, bounds, which are free), near-wall node count,
                   the variants
    samples.npy    (n_samples, n_shape) test designs (unscaled shape parameter vectors, wing_opt_rans_pod's order)
    training.json  wall times of the displacement step and of each rotation set (seed designs, SpMM warps, the
                   rest: feature maps and snapshot processing), warp counts and ranks, and each variant's basis
                   build at the baseline design
    points.jsonl   one line per test design, appended as it finishes: geometry and full-warp wall times, and per
                   variant the reduced wall time (the largest over the ranks), the errors above and the
                   indicator eta
    results.npz    the same per-design data as arrays ("<variant>__<field>"), written at the end

A killed run continues with --resume (same options and number of ranks): the training is redone (it is not
stored) and the designs already in points.jsonl are skipped.

    OMP_NUM_THREADS=1 mpirun -n 8 python wing_warp_benchmark.py --mesh ../meshes/wing_vol_L3.cgns
"""
import argparse
import json
import os
from time import perf_counter

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import cKDTree
from scipy.stats import qmc

import csdl_alpha as csdl

from dragonfly_sim.utils.mesh_manager_utils import wing_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.meshwarping_rom import WarpROM

from wing_opt_rans_pod import MESH_DIR, wing_shape, add_mesh_warp_arguments, make_mesh_warp_kwargs

COMM = MPI.COMM_WORLD


def tmax(t0):
    """Wall time since t0, the largest over the ranks. Collective."""
    return COMM.allreduce(perf_counter() - t0, op=MPI.MAX)


def gsum(x):
    return COMM.allreduce(float(x), op=MPI.SUM)


class Timed:
    """A function wrapper that adds up its own wall time (this rank's)."""

    def __init__(self, fn):
        self.fn, self.time, self.calls = fn, 0.0, 0

    def __call__(self, *a, **kw):
        t0 = perf_counter()
        out = self.fn(*a, **kw)
        self.time += perf_counter() - t0
        self.calls += 1
        return out


def rotation_rom(base):
    """An empty reduced warp sharing base's displacement block (trained once): a new rotation snapshot set, whose
    global basis keeps every direction (rb_size None, no max_rank)."""
    rom = WarpROM(base.comm, base.n_rows, base.n_interior_local, base.dim,
                  (base.nbr, base.weight, base.h_min, base.h), rotations=True, basis_mode='global',
                  rb_size=None, max_rank=None)
    rom.u.destroy()
    rom.u = base.u
    return rom


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh", default=os.path.join(MESH_DIR, "wing_vol_L3.cgns"))
    p.add_argument("--n-samples", type=int, default=500, help="Latin-hypercube test designs (default 500)")
    p.add_argument("--lhs-seed", type=int, default=12345,
                   help="seed of the test designs (default 12345; the training's own Latin-hypercube seeds use 0)")
    p.add_argument("--seed-random-list", type=int, nargs="+", default=[0, 40, 80],
                   help="numbers of Latin-hypercube training designs, one rotation snapshot set each, on top of "
                        "the bound designs (default 0 40 80; replaces --warp-rom-seed-random)")
    p.add_argument("--near-wall-distance", type=float, default=0.5,
                   help="the near-wall region of rel_err_near: nodes within this distance [m] of the wing surface")
    p.add_argument("--out-dir", default=None,
                   help="output directory (default wing_warp_benchmark_warptol<--warp-err-tol>, e.g. "
                        "wing_warp_benchmark_warptol5e-04)")
    p.add_argument("--resume", action="store_true", help="skip the designs already in <out-dir>/points.jsonl")
    add_mesh_warp_arguments(p)
    args = p.parse_args()
    args.mesh_warp = "rom"
    if args.warp_rom_basis != "global" or args.warp_rom_rb_size is not None:
        p.error("the benchmark uses the global rotation basis of every snapshot direction: leave --warp-rom-basis "
                "and --warp-rom-rb-size at their defaults")
    if args.out_dir is None:
        args.out_dir = "wing_warp_benchmark_warptol{:.0e}".format(args.warp_err_tol)
    t_start = perf_counter()
    if COMM.rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)

    # --- the warper, as the optimization builds it ------------------------------------------------------------
    mesh, info = load_dolfinx_mesh(args.mesh, COMM, tdim=3)
    PETSc.Sys.Print("{}: {n_cells} cells, {n_points} nodes".format(os.path.basename(args.mesh), **info))
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    shape, _ = wing_shape()
    warp_kwargs = make_mesh_warp_kwargs(args)
    wt = DG_windtunnel_model(mesh, {'rho': 1.0, 'M': 0.77, 'p': 1.0, 'alpha': np.radians(2.6)}, shape,
                             mesh_inner_bdry_function=wing_inner_bdry_function, poly_order=0,
                             filename_suffix="wing_warp_benchmark", **warp_kwargs)
    wt.write_mesh_deformation = False
    wt.set_up_sim()
    shape.declare_design_variables()
    mw = wt.mesh_warper
    t_setup = tmax(t_start)
    PETSc.Sys.Print("setup (mesh, model, full and rotation-free warpers, reduced-warp data) {:.1f} s; options {}"
                    .format(t_setup, warp_kwargs))

    dvs = shape.dvs
    p0 = np.concatenate([np.ravel(v.value) for v in dvs.variables]).astype(np.float64)
    lower = np.concatenate([np.broadcast_to(dv.lower, dv.shape).ravel() for dv in dvs.dvs]).astype(np.float64)
    upper = np.concatenate([np.broadcast_to(dv.upper, dv.shape).ravel() for dv in dvs.dvs]).astype(np.float64)
    names = ["{}[{}]".format(n, k) for n, dv in zip(dvs.names, dvs.dvs) for k in range(int(np.prod(dv.shape)))]
    free = upper > lower

    # node sets of the errors: every owned node once; the wall nodes; the nodes near the wing
    dim = mw.dimensions
    X0 = np.asarray(mw.mesh.baseline_nodes)[:mw.N_local, :dim]
    dist = cKDTree(np.asarray(mw.wall.coords)[:, :dim]).query(X0)[0] if mw.N_local else np.zeros(0)
    near = dist <= args.near_wall_distance
    wall_l = mw.wall.local_idx
    counts = dict(nodes=int(gsum(mw.N_local)), wall=int(gsum(wall_l.size)), near_wall=int(gsum(near.sum())),
                  interior=int(gsum(mw._n_interior)))
    PETSc.Sys.Print("{} shape variable entries ({} free); nodes: {nodes} total, {wall} wall, {interior} interior, "
                    "{near_wall} within {:g} m of the wall".format(p0.size, int(free.sum()), args.near_wall_distance,
                                                                  **counts))

    # the variants: (name, rotation set index or None)
    variants = [("displacement_only", None)] + [("lhs{}".format(n), k) for k, n in enumerate(args.seed_random_list)]
    variant_names = [v[0] for v in variants]

    # --- test designs -----------------------------------------------------------------------------------------
    samples = None
    if COMM.rank == 0:
        u = qmc.LatinHypercube(d=int(free.sum()), seed=args.lhs_seed).random(args.n_samples)
        samples = np.tile(p0, (args.n_samples, 1))
        samples[:, free] = lower[free] + u * (upper[free] - lower[free])
    samples = COMM.bcast(samples, root=0)
    samples_path = os.path.join(args.out_dir, "samples.npy")
    points_path = os.path.join(args.out_dir, "points.jsonl")
    config_path = os.path.join(args.out_dir, "config.json")
    done = set()
    if args.resume:
        ok = None
        if COMM.rank == 0:
            stored = np.load(samples_path) if os.path.exists(samples_path) else None
            old = json.load(open(config_path)) if os.path.exists(config_path) else {}
            ok = (stored is not None and stored.shape == samples.shape and np.array_equal(stored, samples)
                  and old.get("variants") == variant_names and old.get("err_tol") == mw.err_tol)
        if not COMM.bcast(ok, root=0):
            raise RuntimeError("--resume: {} holds no run with these designs, variants and "
                               "err_tol (other --n-samples, --lhs-seed, --seed-random-list or --warp-err-tol)"
                               .format(args.out_dir))
        if COMM.rank == 0 and os.path.exists(points_path):
            with open(points_path) as f:
                done = {json.loads(line)["i"] for line in f if line.strip()}
        done = COMM.bcast(done, root=0)
        PETSc.Sys.Print("--resume: {} of {} designs already done".format(len(done), args.n_samples))
    elif COMM.rank == 0:
        np.save(samples_path, samples)
        open(points_path, "w").close()
    if COMM.rank == 0:
        with open(config_path, "w") as f:
            json.dump(dict(options=vars(args), ranks=COMM.size, mesh=info, err_tol=mw.err_tol,
                           warp_kwargs=warp_kwargs, setup_time=t_setup, node_counts=counts, variants=variant_names,
                           variables=dict(names=names, baseline=p0.tolist(), lower=lower.tolist(),
                                          upper=upper.tolist(), free=free.tolist())), f, indent=1, default=str)

    # --- training ---------------------------------------------------------------------------------------------
    # the SpMM warps stand in for the package's warps only while those are unwrapped (IDWarp_jax._batched)
    if mw._warp_many_fn is None or mw._warp is not mw._warp_pkg:
        raise RuntimeError("the batched SpMM warps are not active on this warper")
    spmm_full, spmm_u = Timed(mw._warp_many_fn), Timed(mw._warp_u_many_fn)
    mw._warp_many_fn, mw._warp_u_many_fn = spmm_full, spmm_u
    st = mw.rom_stats
    base = mw.rom

    COMM.Barrier()
    t0 = perf_counter()
    fields = shape.control_point_wall_fields()
    mw.seed_rom_displacement_fields(fields, p0)
    t_disp = tmax(t0)
    spmm_disp = COMM.allreduce(spmm_u.time, op=MPI.MAX)
    training = dict(displacement=dict(time=t_disp, spmm_time=spmm_disp, other_time=t_disp - spmm_disp,
                                      n_fields=int(np.shape(fields)[0]), rotation_free_warps=st["u_warps"],
                                      rank=base.u_rank),
                    rotation=[], bases={})
    PETSc.Sys.Print("training, displacement: {:.1f} s (SpMM {:.1f} s, {} fields, rank {})".format(
        t_disp, spmm_disp, np.shape(fields)[0], base.u_rank))
    del fields

    rotation_sets = []
    for n_random in args.seed_random_list:
        rom = rotation_rom(base)
        mw.rom = rom
        spmm_before, u_before, seeds_before = spmm_full.time, st["u_warps"], st["seed_warps"]
        COMM.Barrier()
        t0 = perf_counter()
        designs = shape.warp_rom_seeds(scale=1.0, n_random=n_random, one_sided=args.warp_rom_seed_one_sided,
                                       rng_seed=0)['designs']
        t_designs = tmax(t0)
        t0 = perf_counter()
        mw.seed_rom(*designs)
        t_rot = tmax(t0)
        spmm_rot = COMM.allreduce(spmm_full.time - spmm_before, op=MPI.MAX)
        rec = dict(n_random=n_random, n_designs=len(designs[1]), seed_designs_time=t_designs, time=t_rot,
                   spmm_time=spmm_rot, other_time=t_rot - spmm_rot, full_warps=st["seed_warps"] - seeds_before,
                   extra_rotation_free_warps=st["u_warps"] - u_before, rank=rom.rank, snapshots=rom.n_snapshots)
        training["rotation"].append(rec)
        rotation_sets.append(rom)
        PETSc.Sys.Print("training, rotation set with {} Latin-hypercube designs: {:.1f} s (seed designs {:.1f} s, "
                        "SpMM {:.1f} s, {} designs, rank {})".format(n_random, t_rot, t_designs, spmm_rot,
                                                                     rec["n_designs"], rom.rank))
        del designs
    mw.rom = base

    def prepare(variant, pt):
        """Build the variant's rotation basis (once: it does not depend on the design, and the next calls find it
        built). Returns the build time."""
        k = variant[1]
        if k is None:
            return 0.0
        rom = rotation_sets[k]
        COMM.Barrier()
        t0 = perf_counter()
        rom.m.ensure_basis(pt, rom.rb_size, rom.basis_kwargs)
        return tmax(t0)

    # every variant's basis at the baseline (its features compiled; the displacement basis built once)
    COMM.Barrier()
    t0 = perf_counter()
    base.displacement_part(mw._features(mw._Xs0), p0)
    training["displacement"]["basis_time"] = tmax(t0)
    for v in variants[1:]:
        rom = rotation_sets[v[1]]
        training["bases"][v[0]] = dict(basis_time=prepare(v, p0), rank=rom.rank,
                                       width=rom.m.pod.basis.getSize()[1], snapshots=rom.n_snapshots)
        if training["bases"][v[0]]["width"] != rom.rank:
            raise RuntimeError("{}: the rotation basis has {} of {} directions".format(
                v[0], training["bases"][v[0]]["width"], rom.rank))
    PETSc.Sys.Print("bases at the baseline: " + ", ".join("{} {:.2f} s".format(k, r["basis_time"])
                                                         for k, r in training["bases"].items()))
    if COMM.rank == 0:
        with open(os.path.join(args.out_dir, "training.json"), "w") as f:
            json.dump(training, f, indent=1)

    # --- test ---------------------------------------------------------------------------------------------------
    n_int = mw._n_interior

    def errors(reduced, full):
        e2 = np.sum((reduced - full) ** 2, axis=1)
        r2 = np.sum(full ** 2, axis=1)
        rec = dict(err2_all=gsum(e2.sum()), ref2_all=gsum(r2.sum()), err2_near=gsum(e2[near].sum()),
                   ref2_near=gsum(r2[near].sum()), err2_wall=gsum(e2[wall_l].sum()))
        rec.update(rel_err=np.sqrt(rec["err2_all"] / rec["ref2_all"]) if rec["ref2_all"] > 0 else 0.0,
                   rel_err_near=np.sqrt(rec["err2_near"] / rec["ref2_near"]) if rec["ref2_near"] > 0 else 0.0,
                   abs_err_wall=np.sqrt(rec["err2_wall"]))
        return rec

    for i, pt in enumerate(samples):
        if i in done:
            continue
        COMM.Barrier()
        t0 = perf_counter()
        wall = mw._project(shape.wall_displacements_at([pt])[0])
        Xs = mw._surface_rows(wall)
        t_geom = tmax(t0)

        COMM.Barrier()
        t0 = perf_counter()
        full = mw._assemble_motions(wall, mw._full_interior(Xs))
        t_full = tmax(t0)

        rec = dict(i=i, t_geometry=t_geom, t_full=t_full, variants={})
        for v in variants:
            name, k = v[0], v[1]
            prepare(v, pt)
            COMM.Barrier()
            t0 = perf_counter()
            z = mw._features(Xs)
            if k is None:
                v_int, eta = base.displacement_part(z, pt)      # eta: the displacement residual here
            else:
                v_int, eta = rotation_sets[k].forward(z, pt)
            interior = np.zeros_like(mw._Xv0)
            interior[:n_int][:, mw._cols] = v_int
            reduced = mw._assemble_motions(wall, interior)
            t_red = tmax(t0)
            rec["variants"][name] = dict(t_reduced=t_red, eta=eta, **errors(reduced, full))
        if COMM.rank == 0:
            with open(points_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        PETSc.Sys.Print("design {}/{}: full {:.2f} s; ".format(i + 1, args.n_samples, t_full) + "; ".join(
            "{} {:.3f} s, rel err {:.2e} (near wall {:.2e})".format(
                name, r["t_reduced"], r["rel_err"], r["rel_err_near"]) for name, r in rec["variants"].items()))

    if COMM.rank == 0:
        with open(points_path) as f:
            recs = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["i"])
        arrays = dict(samples=samples[[r["i"] for r in recs]])
        if recs:
            for key in ("i", "t_geometry", "t_full"):
                arrays[key] = np.array([r[key] for r in recs])
            for name in variant_names:
                for field in recs[0]["variants"][name]:
                    arrays["{}__{}".format(name, field)] = np.array([r["variants"][name][field] for r in recs])
        np.savez(os.path.join(args.out_dir, "results.npz"), **arrays)
    PETSc.Sys.Print("total {:.1f} s".format(tmax(t_start)))
    recorder.stop()


if __name__ == "__main__":
    main()
