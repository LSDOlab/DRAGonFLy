"""
The reduced-order mesh warp on the Simple Transonic Wing's L3 mesh, with wing_opt_rans_pod.py's FFD block and
WingShape (planform, thickness and camber modes, twist) -- no flow solve.

The warper is seeded as the optimization seeds it (FFDShapeParameterization.warp_rom_seeds: the control-point
fields for the exact displacement part, full warps at the design-variable bounds and Latin-hypercube designs for
the rotation part). It then warps test designs -- Latin-hypercube designs within --test-scale times the bounds
about the baseline -- reduced (without enrichment) and in full, and reports per design:

  * the indicator eta and the true largest interior motion error over the local node spacing h(x);
  * the displacement part's projection residual (zero up to round-off: the fields span every wall motion);
  * the largest wall-row difference from the prescribed motion (zero: the wall rows are written directly);
  * the corner quality of the reduced and the full mesh (the reduced warp's acceptance test, CornerQuality);
  * the design gradient of two scalar functionals of the node motions (random interior seeds, and seeds
    concentrated at the wall like a force functional's) through the reduced and the full reverse warp, mapped to
    the design variables by finite differences of the wall map;
  * forward and reverse times.

--err-tol sets the kd-tree pruning tolerance of the IDW warp (default 1e-5, DG_windtunnel_model's). --full-only
builds the plain full warper (no reduced-order model, no rotation-free warper) and times its forward and reverse
warps at the same test designs and gradient seeds. Both modes compare each full (and reduced) warp with the
err_tol = 1e-5 full warp of the same design when that is in --reference-cache, and record, per phase (setup,
seeding, full/reduced forward, full/reduced reverse), every rank's peak resident memory (VmHWM, reset at the start
of each phase) and its resident memory after the phase.

Every full and rotation-free warp's output (seeds, enrichments, the test designs' references) is written to
--warp-cache (one file per rank and surface input), so a killed run resumes: rerun the same command (same mesh and
number of ranks) and the warps already done are read back instead of recomputed.

    OMP_NUM_THREADS=1 mpirun -n 4 python wing_warp_rom_check.py --mesh /path/to/wing_vol_L3.cgns
"""
import argparse
import hashlib
import json
import os
from time import perf_counter

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import csdl_alpha as csdl

from dragonfly_sim.utils.mesh_manager_utils import wing_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.shape_design import FFDShapeParameterization, WingShape
from dragonfly_sim.core.meshwarping import _NO_PITCH
from dragonfly_sim.core.meshwarping_rom import CornerQuality, warp_rom_node_data

COMM = MPI.COMM_WORLD


def wing_shape():
    """wing_opt_rans_pod.py's FFD block and wing layer."""
    ffd_shape = [5, 5, 2]
    corners = [[(-0.1, -1e-8, 0.32), (5.1, -1e-8, -0.3)], [(7.4, 14.1, 0.32), (9.1, 14.1, -0.3)]]
    twist_bound = np.radians(np.r_[0., np.full(ffd_shape[1] - 1, 3.)])
    wing = WingShape(
        planform={'sweep': np.radians((20., 30.)), 'aspect_ratio': (7.5, 12.), 'span': (22., 34.),
                  'taper_ratio': (0.2, 0.4)},
        sections={'thickness': {'bounds': 0.1, 'modes': 4}, 'camber': {'bounds': 0.1, 'modes': 3},
                  'twist': {'bounds': (-twist_bound, twist_bound)}},
        sweep_chord_fraction=0.25, semi_span=14.0)
    return FFDShapeParameterization(ffd_shape, [4, 4, 1], corners, layers=[wing])


class DiskCachedWarp:
    """A warper function (Xs, pitch) -> volume points whose outputs are kept on disk.

    The key is a hash of the surface input, the pitch and the warper's name, so a rerun of the same (deterministic)
    seeding finds every warp it already did. Each rank stores its own rows (the file name has the rank and the
    number of ranks; a hash of this rank's undeformed volume rows guards against another partition). Whether to read
    is decided collectively, so the ranks never split between a cached result and a (possibly collective) warp.
    Files are written to a temporary name and renamed, so a run killed mid-write leaves no partial file.
    """

    def __init__(self, fn, name, directory, Xv0, err_tol=1e-5):
        # err_tol 1e-5 keeps the plain name (the files of the runs before err_tol was part of the key)
        if err_tol != 1e-5:
            name = "{}_tol{:g}".format(name, err_tol)
        self.fn, self.name, self.dir = fn, name, directory
        self.part = hashlib.sha1(np.ascontiguousarray(Xv0, dtype=np.float64).tobytes()).hexdigest()[:12]
        self.hits = self.misses = 0
        os.makedirs(directory, exist_ok=True)

    def _path(self, Xs, pitch):
        h = hashlib.sha1(self.name.encode())
        h.update(np.ascontiguousarray(Xs, dtype=np.float64).tobytes())
        if isinstance(pitch, dict):                     # the warper's pitch argument, e.g. {"pitch": 0.0}
            h.update(repr(sorted((k, np.asarray(v).tolist()) for k, v in pitch.items())).encode())
        else:
            h.update(np.ascontiguousarray(pitch, dtype=np.float64).tobytes())
        return os.path.join(self.dir, "{}_{}_r{}of{}_{}.npy".format(
            self.name, h.hexdigest()[:20], COMM.rank, COMM.size, self.part))

    def load(self, Xs, pitch):
        """The stored output for (Xs, pitch), or None unless every rank has it. Collective."""
        path = self._path(np.asarray(Xs), pitch)
        return np.load(path) if COMM.allreduce(os.path.exists(path), op=MPI.LAND) else None

    def __call__(self, Xs, pitch):
        path = self._path(np.asarray(Xs), pitch)
        if COMM.allreduce(os.path.exists(path), op=MPI.LAND):
            self.hits += 1
            return np.load(path)
        out = np.asarray(self.fn(Xs, pitch))
        tmp = path + ".tmp.npy"
        np.save(tmp, out)
        os.replace(tmp, path)
        self.misses += 1
        return out


def _status_gib():
    """This process's (VmRSS, VmHWM) in GiB."""
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value = line.split(":")
                out[key] = int(value.split()[0]) / 2**20
    return out["VmRSS"], out["VmHWM"]


class PhaseMemory:
    """Per phase: the largest (over its calls) sum over the ranks of their peak resident memory, the largest
    single rank's peak, and the summed resident memory after the phase. The peak (VmHWM) is reset at the start
    of each phase (/proc/self/clear_refs); the first phase, setup, starts at the program start."""

    def __init__(self):
        self.phases = {}

    def start(self):
        COMM.Barrier()
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
        except OSError:
            pass

    def stop(self, name):
        rss, hwm = _status_gib()
        peak_sum, peak_max = COMM.allreduce(hwm, op=MPI.SUM), COMM.allreduce(hwm, op=MPI.MAX)
        rss_sum = COMM.allreduce(rss, op=MPI.SUM)
        rec = self.phases.setdefault(name, dict(calls=0, peak_sum_gib=0.0, peak_rank_max_gib=0.0))
        rec["calls"] += 1
        rec["peak_sum_gib"] = max(rec["peak_sum_gib"], peak_sum)
        rec["peak_rank_max_gib"] = max(rec["peak_rank_max_gib"], peak_max)
        rec["rss_after_sum_gib"] = rss_sum
        return peak_sum

    def report(self):
        return "\n".join("  {:<16s} {:3d} calls: peak {:6.2f} GiB summed over the ranks (largest rank {:5.2f}), "
                         "resident after {:6.2f} GiB".format(k, r["calls"], r["peak_sum_gib"],
                                                             r["peak_rank_max_gib"], r["rss_after_sum_gib"])
                         for k, r in self.phases.items())


def gmax(a):
    return COMM.allreduce(float(np.abs(a).max()) if np.size(a) else 0.0, op=MPI.MAX)


def gsum(a):
    return COMM.allreduce(float(np.sum(a)), op=MPI.SUM)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh", required=True)
    p.add_argument("--n-test", type=int, default=6)
    p.add_argument("--test-scale", type=float, nargs="+", default=[0.25, 1.0],
                   help="test designs within these fractions of the bounds about the baseline")
    p.add_argument("--n-gradient", type=int, default=2, help="test designs whose gradients are compared")
    p.add_argument("--seed-random", type=int, default=10)
    p.add_argument("--seed-one-sided", action="store_true")
    p.add_argument("--err-tol", type=float, default=1e-5, help="kd-tree pruning tolerance of the warp")
    p.add_argument("--full-only", action="store_true",
                   help="the plain full warper only (no reduced-order model): its times and memory")
    p.add_argument("--out", default="wing_warp_rom_check.json")
    p.add_argument("--warp-cache", default="wing_warp_rom_check_warps",
                   help="directory for the warp outputs (resume); 'none' to disable")
    p.add_argument("--reference-cache", default="wing_warp_rom_check_warps",
                   help="directory with the err_tol = 1e-5 full warps to compare with ('none': no comparison)")
    args = p.parse_args()
    rom_on = not args.full_only
    mem = PhaseMemory()
    t_start = perf_counter()

    mesh, info = load_dolfinx_mesh(args.mesh, COMM, tdim=3)
    PETSc.Sys.Print("{}: {n_cells} cells, {n_points} nodes".format(os.path.basename(args.mesh), **info))
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    shape = wing_shape()
    # no enrichment here (indicator and quality tests off): every design is compared reduced against full
    rom_kw = dict(mesh_warp_rom=True, mesh_warp_rom_options=dict(
        tol=1e30, min_jacobian_ratio=-np.inf, min_scaled_jacobian_ratio=-np.inf,
        seed_random=args.seed_random, seed_one_sided=args.seed_one_sided)) if rom_on else dict(mesh_warp_rom=False)
    wt = DG_windtunnel_model(mesh, {'rho': 1.0, 'M': 0.77, 'p': 1.0, 'alpha': np.radians(2.6)}, shape,
                             mesh_inner_bdry_function=wing_inner_bdry_function, poly_order=0,
                             filename_suffix="wing_warp_rom_check", mesh_warp_err_tol=args.err_tol, **rom_kw)
    wt.write_mesh_deformation = False
    wt.set_up_sim()
    shape.declare_design_variables()
    mw = wt.mesh_warper
    t_setup = COMM.allreduce(perf_counter() - t_start, op=MPI.MAX)
    mem.stop("setup")
    PETSc.Sys.Print("mode {}, err_tol {:g}; setup (mesh, model, warper{}) {:.1f} s".format(
        "full only" if args.full_only else "reduced + full", mw.err_tol, "s and ROM" if rom_on else "", t_setup))
    caches = []
    if args.warp_cache.lower() != "none":
        for attr, name in (("_warp", "full"), ("_warp_u", "rotation_free")):
            if getattr(mw, attr, None) is not None:
                c = DiskCachedWarp(getattr(mw, attr), name, args.warp_cache, mw._Xv0, err_tol=mw.err_tol)
                setattr(mw, attr, c)
                caches.append(c)
        n_files = COMM.allreduce(sum(1 for f in os.listdir(args.warp_cache) if f.startswith(caches[0].name + "_")
                                     and f.endswith("of{}_{}.npy".format(COMM.size, caches[0].part))
                                     and "_r{}of".format(COMM.rank) in f), op=MPI.MIN) if caches else 0
        PETSc.Sys.Print("warp cache {}: {} stored full warps at this err_tol".format(args.warp_cache, n_files))
    reference = None
    if args.reference_cache.lower() != "none" and os.path.isdir(args.reference_cache):
        reference = DiskCachedWarp(None, "full", args.reference_cache, mw._Xv0, err_tol=1e-5)
    p0 = np.concatenate([np.ravel(v.value) for v in shape.dvs.variables])
    lower = np.concatenate([np.broadcast_to(dv.lower, dv.shape).ravel() for dv in shape.dvs.dvs])
    upper = np.concatenate([np.broadcast_to(dv.upper, dv.shape).ravel() for dv in shape.dvs.dvs])
    free = upper > lower
    PETSc.Sys.Print("{} shape variable entries, {} free; wall nodes {}, interior nodes {} (this rank)".format(
        p0.size, int(free.sum()), mw.M_global, mw._n_interior))

    def warp(bdry, p, reduced=True):
        mw.rom_enabled = reduced and rom_on
        out = {}
        hits = sum(c.hits for c in caches)
        mem.start()
        t = perf_counter()
        mw._last_bdry_motions = None                    # no reuse between the reduced and the full warp
        mw.compute({"bdry_motions": bdry, "shape_parameters": p}, out)
        dt = COMM.allreduce(perf_counter() - t, op=MPI.MAX)
        cached = sum(c.hits for c in caches) > hits
        if not cached:
            mem.stop("forward reduced" if reduced and rom_on else "forward full")
        mw.rom_enabled = rom_on
        return out["mesh_node_motions"], dt, cached

    def reverse(bdry, p, seed, reduced=True):
        mw.rom_enabled = reduced and rom_on
        d_in = {}
        mem.start()
        t = perf_counter()
        mw.compute_jacvec_product({"bdry_motions": bdry, "shape_parameters": p}, {}, d_in,
                                  {"mesh_node_motions": seed}, "rev")
        dt = COMM.allreduce(perf_counter() - t, op=MPI.MAX)
        mem.stop("reverse reduced" if reduced and rom_on else "reverse full")
        mw.rom_enabled = rom_on
        return d_in["bdry_motions"], dt

    wall_l, wall_g, interior = mw.wall.local_idx, mw.wall.global_idx, mw._interior_local_idx
    if rom_on:
        quality, h, dist_wall = mw.rom_quality, mw.rom.h, mw.rom.weight[:, 0] * mw.rom.h
        # seeding, on the first warp (the baseline)
        mem.start()
        t0 = perf_counter()
        mw._last_bdry_motions = None
        mw.compute({"bdry_motions": np.zeros((mw.M_global, 3)), "shape_parameters": p0}, {})
        t_seed = COMM.allreduce(perf_counter() - t0, op=MPI.MAX)
        mem.stop("seeding")
        st = dict(mw.rom_stats)
        PETSc.Sys.Print("seeded: {} full + {} rotation-free warps, {:.1f} s; rotation rank {}, displacement rank {}"
                        .format(st["seed_warps"], st["u_warps"], t_seed, mw.rom.rank, mw.rom.u_rank))
    else:
        quality = CornerQuality(mw.mesh)
        _, weight, _, h = warp_rom_node_data(mw.mesh, interior, mw.wall.coords)
        dist_wall = weight[:, 0] * h if h.size else np.zeros(0)
        t_seed, st = 0.0, {}
    for c in caches:
        PETSc.Sys.Print("  {} warps: {} read from the cache, {} computed".format(c.name, c.hits, c.misses))
    PETSc.Sys.Print("memory so far:\n" + mem.report())

    def against_reference(motions, bdry):
        """err/h and the largest error of the interior motions against the err_tol = 1e-5 full warp."""
        if reference is None:
            return None
        Xs = mw._surface_rows(mw._project(bdry))
        ref = reference.load(Xs, _NO_PITCH)
        if ref is None:
            return None
        ref_motions = mw._assemble_motions(mw._project(bdry), ref - mw._Xv0)
        err = np.linalg.norm((motions - ref_motions)[interior], axis=1)
        return dict(err_over_h=COMM.allreduce(float((err / h).max()) if err.size else 0.0, op=MPI.MAX),
                    max_err=gmax(err))

    # the test designs must be the same on every rank (and in every run); the functionals' seeds are
    # rank-sized, so they draw from a per-rank generator, in the same order in both modes
    rng = np.random.default_rng(7)
    seed_rng = np.random.default_rng([7, COMM.rank])
    results = []
    for scale in args.test_scale:
        for i in range(args.n_test):
            pt = p0 + scale * (lower + rng.uniform(size=p0.size) * (upper - lower) - p0)
            if not np.array_equal(pt, COMM.bcast(pt, root=0)):
                raise RuntimeError("the ranks drew different test designs")
            bdry = shape.wall_displacements_at([pt])[0]
            row = dict(scale=scale)
            if rom_on:
                got, t_rom, _ = warp(bdry, pt, reduced=True)
                eta = mw.rom_stats["max_eta"]
                mw.rom_stats["max_eta"] = 0.0
            ref, t_full, cached = warp(bdry, pt, reduced=False)
            q_full = quality.evaluate(ref)
            row.update(jac_full=q_full[0], sj_full=q_full[1], max_motion=gmax(ref), t_full=t_full,
                       full_cached=cached, full_vs_1e5=against_reference(ref, bdry))
            line = "design {:.2f}/{}: forward full {:.1f} s{}, quality {:.3f}, {:.3f}".format(
                scale, i, t_full, " (cached)" if cached else "", *q_full)
            if row["full_vs_1e5"] is not None:
                line += "; full vs err_tol 1e-5: err/h {err_over_h:.3e}, max err {max_err:.2e}".format(
                    **row["full_vs_1e5"])
            PETSc.Sys.Print(line)
            if rom_on:
                err = np.linalg.norm((got - ref)[interior], axis=1)
                err_h = COMM.allreduce(float((err / h).max()) if err.size else 0.0, op=MPI.MAX)
                Xs = mw._surface_rows(mw._project(bdry))
                _, du = mw.rom.displacement_part(mw._features(Xs), pt)
                q_rom = quality.evaluate(got)
                row.update(eta=eta, jac_rom=q_rom[0], sj_rom=q_rom[1], err_over_h=err_h, max_err=gmax(err), du=du,
                           wall_row_diff=gmax(got[wall_l] - mw._project(bdry)[wall_g]), t_rom=t_rom,
                           rom_vs_1e5=against_reference(got, bdry))
                PETSc.Sys.Print("  reduced {:.2f} s: eta {:.3e}, vs full err/h {:.3e} (max err {:.2e} of motion "
                                "{:.3f}), du {:.1e}, wall rows {:.1e}, quality {:.3f}, {:.3f}{}".format(
                                    t_rom, eta, err_h, row["max_err"], row["max_motion"], du, row["wall_row_diff"],
                                    *q_rom, "" if row["rom_vs_1e5"] is None else
                                    "; vs err_tol 1e-5: err/h {err_over_h:.3e}".format(**row["rom_vs_1e5"])))
            if i < args.n_gradient:
                # the design-variable directions of the wall map, by central differences (surface only)
                eps = 1e-6 * np.maximum(upper - lower, 1e-3)
                cols = np.flatnonzero(free)
                plus = shape.wall_displacements_at([pt + eps[k] * np.eye(p0.size)[k] for k in cols])
                minus = shape.wall_displacements_at([pt - eps[k] * np.eye(p0.size)[k] for k in cols])
                dW = np.array([(a - b) / (2 * eps[k]) for a, b, k in zip(plus, minus, cols)]).reshape(len(cols), -1)
                # two functionals: random interior seeds, and seeds decaying away from the wall
                near = np.zeros((mw.N_local, 3))
                near[interior] = seed_rng.standard_normal((interior.size, 3)) * np.exp(-dist_wall / 0.05)[:, None]
                for name, seed in (("random", seed_rng.standard_normal((mw.N_local, 3))), ("near-wall", near)):
                    g_full, tf = reverse(bdry, pt, seed, reduced=False)
                    G_full = dW @ g_full.ravel()
                    rec = dict(t_full=tf, G_full=G_full.tolist())
                    msg = "  gradient ({}): reverse full {:.1f} s".format(name, tf)
                    if rom_on:
                        g_rom, tr = reverse(bdry, pt, seed, reduced=True)
                        G_rom = dW @ g_rom.ravel()
                        rec.update(t_rom=tr, G_rom=G_rom.tolist(),
                                   rel_err=float(np.linalg.norm(G_rom - G_full) / np.linalg.norm(G_full)),
                                   max_comp_rel=float(np.abs(G_rom - G_full).max() / np.abs(G_full).max()))
                        msg += ", reduced {:.2f} s; relative error {:.3e} (largest component {:.3e})".format(
                            tr, rec["rel_err"], rec["max_comp_rel"])
                    row["gradient_" + name] = rec
                    PETSc.Sys.Print(msg)
            results.append(row)
    if rom_on:
        PETSc.Sys.Print(mw.rom_summary())
    PETSc.Sys.Print("memory per phase:\n" + mem.report())
    t_total = COMM.allreduce(perf_counter() - t_start, op=MPI.MAX)
    PETSc.Sys.Print("total {:.1f} s".format(t_total))
    if COMM.rank == 0:
        with open(args.out, "w") as f:
            json.dump(dict(mode="full_only" if args.full_only else "reduced", err_tol=mw.err_tol, ranks=COMM.size,
                           setup_time=t_setup, seed_time=t_seed, total_time=t_total, seed_stats=st,
                           memory=mem.phases,
                           warp_cache={c.name: dict(hits=c.hits, misses=c.misses) for c in caches},
                           rotation_rank=mw.rom.rank if rom_on else None,
                           displacement_rank=mw.rom.u_rank if rom_on else None,
                           designs=results), f, indent=1)
    recorder.stop()


if __name__ == "__main__":
    main()
