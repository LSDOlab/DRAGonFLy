"""
Feasibility study of the reduced-order IDW mesh warp (core/meshwarping_rom.py) on the OAT15A RANS
optimization mesh (Rizzi grid 2 cut at 200 chords, the 15 FFD control-point motions of
airfoil_opt_rans_trmm.py) -- no flow solve.

The full warp (err_tol = 1e-5, as DG_windtunnel_model builds it) is seeded at the design-variable bounds
and its snapshots fed to several reduced-warp configurations (seed sets x basis modes). Every
configuration then warps a test set -- Latin-hypercube designs within the bounds and extremes at 1.5x
them -- and is compared with the full warp:

  * the interior motion error relative to the local node spacing h(x), against the indicator eta;
  * the cell validity of the warped mesh: the minimum corner scaled Jacobian, signed relative to the
    baseline orientation (> 0: no cell folded), for the reduced and the full warp;
  * the error the kd-tree pruning (err_tol = 1e-5) already makes against the exact sum (err_tol = 0),
    as the scale of "accurate enough";
  * the design gradient of two scalar functionals of the node motions -- random interior seeds, and
    seeds concentrated at the wall like a force functional's -- through the reduced and the full VJP;
  * forward and reverse timings.

Serial (the quality metrics use the whole mesh):

    OMP_NUM_THREADS=1 python warp_rom_study.py --mesh-dir /path/to/meshes
"""
import argparse
import json
import os
from time import perf_counter

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import cKDTree

import csdl_alpha as csdl

from dragonfly_sim.utils.mesh_manager_utils import airfoil_inner_bdry_function
from dragonfly_sim.utils.mesh_io_utils import load_dolfinx_mesh
from dragonfly_sim.core.windtunnel_model import DG_windtunnel_model
from dragonfly_sim.core.RANS_model import CompressibleRANSModel
from dragonfly_sim.core.shape_design import FFDShapeParameterization, ControlPointMotions
from dragonfly_sim.core.meshwarping import IDWarp_jax, _NO_PITCH
from dragonfly_sim.core.meshwarping_rom import WarpROM, node_spacing

GRID_FILE = os.path.join("ONERA-ONERA-OAT15A-Rizzi", "ONERA-ONERA-OAT15A-Rizzi", "grid{0}", "OAT15A_Rizzi_{0}.cgns")


def make_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                                                      os.pardir, "meshes"))
    p.add_argument("--grid", type=int, default=2)
    p.add_argument("--farfield-radius", type=float, default=200.0)
    p.add_argument("--n-test", type=int, default=20, help="Latin-hypercube test designs within the bounds")
    p.add_argument("--n-extreme", type=int, default=5, help="test designs at +-1.5x the bounds")
    p.add_argument("--n-gradient", type=int, default=4, help="test designs whose gradients are compared")
    p.add_argument("--out", default="warp_rom_study")
    return p


def corner_scaled_jacobians(x, cells):
    """(n_cells, n_corners) corner scaled Jacobians (2D quads in dolfinx order, or triangles)."""
    loop = cells[:, [0, 1, 3, 2]] if cells.shape[1] == 4 else cells
    P = x[loop]
    n = loop.shape[1]
    out = np.empty((loop.shape[0], n))
    for i in range(n):
        a = P[:, (i + 1) % n] - P[:, i]
        b = P[:, (i - 1) % n] - P[:, i]
        out[:, i] = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return out


def setup(args):
    mesh_path = os.path.join(args.mesh_dir, GRID_FILE.format(args.grid))
    msh, info = load_dolfinx_mesh(mesh_path, MPI.COMM_WORLD, farfield_radius=args.farfield_radius)
    PETSc.Sys.Print("Rizzi grid {} cut at {:g} chords: {} cells".format(args.grid, args.farfield_radius,
                                                                       info["n_cells"]))
    shape = FFDShapeParameterization([5, 3], [2, 2], layers=[ControlPointMotions({1: 0.01})])
    recorder = csdl.Recorder(inline=False)
    recorder.start()
    wt = DG_windtunnel_model(msh, {'rho': 1.0, 'M': 0.73, 'p': 1.0, 'alpha': np.radians(1.5)}, shape,
                             mesh_inner_bdry_function=airfoil_inner_bdry_function, poly_order=0,
                             filename_suffix="warp_rom_study", model_class=CompressibleRANSModel,
                             model_kwargs={'Re': 3e6, 'T_inf_dim': 271.0})
    wt.write_mesh_deformation = False
    wt.set_up_sim()
    shape.declare_design_variables()
    recorder.stop()
    return wt, shape


def main():
    args = make_parser().parse_args()
    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise SystemExit("run serially: the quality metrics use the whole mesh")
    os.makedirs(args.out, exist_ok=True)
    os.chdir(args.out)
    wt, shape = setup(args)
    mw = wt.mesh_warper                       # the optimization's warper, err_tol = 1e-5
    mw._build_rom({})                         # the feature map and indicator scales (no ROM switched on)
    feats = mw._features
    node_data = (mw.rom.nbr, mw.rom.weight, mw.rom.h_min, mw.rom.h)
    PETSc.Sys.Print("interior nodes {}, surface rows {}, smallest interior node spacing {:.3e}".format(
        mw._n_interior, mw._n_surface_rows, mw.rom_h_min))
    t0 = perf_counter()
    mw_exact = IDWarp_jax(wt.mesh, wall_meshtag_val=wt.WALL_TAG, anchor_meshtag_vals=(wt.FARFIELD_TAG,),
                          err_tol=0.0)
    PETSc.Sys.Print("exact (err_tol = 0) warper built in {:.1f} s".format(perf_counter() - t0))

    D = shape.layers[0].unit_wall_displacements()     # (15, M, 2) per unit design value
    lower = np.asarray(shape.layers[0].dv.lower).ravel()
    upper = np.asarray(shape.layers[0].dv.upper).ravel()
    n_dv = D.shape[0]

    # node data: spacing, wall distance, cells
    msh = wt.mesh.mesh
    x0 = msh.geometry.x[:, :2].copy()
    h = node_spacing(msh)
    cells = np.asarray(msh.geometry.dofmaps[0] if hasattr(msh.geometry, "dofmaps") else msh.geometry.dofmap)
    sj0 = corner_scaled_jacobians(x0, cells)
    orient = np.sign(sj0.sum(axis=1))
    PETSc.Sys.Print("baseline min corner scaled Jacobian {:.4f}".format((orient[:, None] * sj0).min()))
    idx = mw._interior_local_idx
    h_int = h[idx]
    d_wall, _ = cKDTree(mw.wall.coords).query(x0[idx])

    def surface(p):
        wall = mw._project(np.tensordot(p, D, axes=1))
        return wall, mw._surface_rows(wall)

    def full(p, warper=mw):
        wall, Xs = surface(p)
        t = perf_counter()
        v = warper._interior_rows(warper._warp(Xs, _NO_PITCH) - warper._Xv0)
        return v, perf_counter() - t

    # ---- snapshots -----------------------------------------------------------------------------
    seeds_two, params_two = shape.seed_wall_displacements()
    _, params_lhs = shape.seed_wall_displacements(n_random=10, rng_seed=7)
    params_all = list(params_two) + list(params_lhs[len(params_two):])
    snaps = []
    t_seed = perf_counter()
    for p in params_all:
        wall, Xs = surface(p)
        v, _ = full(p)
        v_u = mw._interior_rows(mw._warp_u(Xs, _NO_PITCH) - mw._Xv0)
        snaps.append((feats(Xs), v, v_u, p))
    t_seed = perf_counter() - t_seed
    PETSc.Sys.Print("{} snapshot warps in {:.1f} s".format(len(snaps), t_seed))
    n_two = len(params_two)
    one_sided = list(range(0, n_two, 2))            # +bound of each entry
    configs = {
        "global_onesided15": (dict(basis_mode="global"), one_sided),
        "global_twosided30": (dict(basis_mode="global"), list(range(n_two))),
        "global_twosided30+lhs10": (dict(basis_mode="global"), list(range(len(snaps)))),
        "local_rb10": (dict(basis_mode="local_weighted", rb_size=10), list(range(n_two))),
        "local_rb20": (dict(basis_mode="local_weighted", rb_size=20), list(range(n_two))),
    }
    roms = {}
    for name, (opts, ids) in configs.items():
        rom = WarpROM(comm, mw._n_surface_rows, mw._n_interior, mw.dimensions, node_data, **opts)
        n_u = 0
        for i in ids:
            z, v, v_u, p = snaps[i]
            _, du = rom.displacement_part(z, p)
            if rom.u.n_snapshots == 0 or du > mw.rom_u_tol:   # as IDWarp_jax._add_rom_snapshot
                rom.add_displacement_snapshot(z, v_u, p)
                n_u += 1
            rom.add_rotation_snapshot(z, v - v_u, p)
        roms[name] = rom
        PETSc.Sys.Print("{}: {} snapshots ({} rotation-free warps), rank {}, displacement rank {}".format(
            name, rom.n_snapshots, n_u, rom.rank, rom.u_rank))

    # ---- test designs ----------------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    strata = np.stack([rng.permutation(args.n_test) for _ in range(n_dv)], axis=1)
    u = (strata + rng.uniform(size=(args.n_test, n_dv))) / args.n_test
    tests = [("lhs", lower + u[i] * (upper - lower)) for i in range(args.n_test)]
    for i in range(args.n_extreme):
        s = rng.choice([-1.0, 1.0], n_dv)
        tests.append(("extreme1.5", 1.5 * np.where(s > 0, upper, -lower) * s))

    results = {name: [] for name in roms}
    reference = []
    for k, (kind, p) in enumerate(tests):
        wall, Xs = surface(p)
        v_full, t_full = full(p)
        v_exact, _ = full(p, mw_exact)
        motions = mw._assemble_motions(wall, _interior3d(mw, v_full))
        sj_full = (orient[:, None] * corner_scaled_jacobians(x0 + motions, cells)).min()
        prune = np.linalg.norm(v_full - v_exact, axis=1) / h_int
        reference.append(dict(kind=kind, max_motion=float(np.abs(v_full).max()), min_sj_full=float(sj_full),
                              pruning_err_over_h=float(prune.max()), t_full=t_full))
        z = feats(Xs)
        for name, rom in roms.items():
            t = perf_counter()
            v_rom, eta = rom.forward(z, p)
            t_rom = perf_counter() - t
            err = np.linalg.norm(v_rom - v_full, axis=1)
            m_rom = mw._assemble_motions(wall, _interior3d(mw, v_rom))
            sj = (orient[:, None] * corner_scaled_jacobians(x0 + m_rom, cells)).min()
            results[name].append(dict(kind=kind, eta=float(eta), err_over_h=float((err / h_int).max()),
                                      err_abs=float(err.max()), err_rel=float(err.max() / np.abs(v_full).max()),
                                      err_over_h_near_wall=float((err / h_int)[d_wall < 0.05].max()),
                                      min_sj=float(sj), t_forward=t_rom))
        PETSc.Sys.Print("test {} ({}): max motion {:.3e}, min SJ full {:.4f}, pruning err/h {:.2e} | ".format(
            k, kind, reference[-1]["max_motion"], sj_full, prune.max()) + "; ".join(
            "{} eta {:.2e} err/h {:.2e} SJ {:.4f}".format(n, r[-1]["eta"], r[-1]["err_over_h"], r[-1]["min_sj"])
            for n, r in results.items()))

    # ---- gradients ---------------------------------------------------------------------------------
    grad_results = {name: [] for name in roms}
    seeds = {"random": rng.standard_normal((mw._n_interior, 2)),
             "near_wall": rng.standard_normal((mw._n_interior, 2)) / (1.0 + d_wall / 0.01)[:, None]}
    timing = dict(full_vjp=[], rom_vjp={n: [] for n in roms})
    for k in range(min(args.n_gradient, len(tests))):
        kind, p = tests[k]
        wall, Xs = surface(p)
        for sname, s_int in seeds.items():
            seed = np.zeros_like(mw._Xv0)
            seed[:mw._n_interior][:, mw._cols] = s_int
            t = perf_counter()
            dXs, _ = mw._warp_vjp(Xs, _NO_PITCH, seed)
            timing["full_vjp"].append(perf_counter() - t)
            g_full = D.reshape(n_dv, -1) @ mw._fold(dXs).ravel()
            for name, rom in roms.items():
                rom.forward(feats(Xs), p)            # the basis of this design (local_weighted)
                t = perf_counter()
                g_z = rom.reverse(s_int, p)
                dXs_rom = feats.vjp(Xs, g_z)
                timing["rom_vjp"][name].append(perf_counter() - t)
                g_rom = D.reshape(n_dv, -1) @ mw._fold(dXs_rom).ravel()
                grad_results[name].append(dict(design=k, seed=sname, rel_err=float(
                    np.linalg.norm(g_rom - g_full) / np.linalg.norm(g_full))))

    # ---- summary -------------------------------------------------------------------------------------
    summary = dict(h_min=mw.rom_h_min, n_interior=int(mw._n_interior),
                   n_surface_rows=int(mw._n_surface_rows), seed_time=t_seed, n_snapshots=len(snaps),
                   reference=reference, configs={})
    PETSc.Sys.Print("\n{:<26} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>9} {:>15}".format(
        "configuration", "max eta", "err/h", "wall err/h", "err rel", "min SJ", "grad rnd", "grad wall",
        "fwd ms", "err/h / eta"))
    for name, rows in results.items():
        g = grad_results[name]
        s = dict(max_eta=max(r["eta"] for r in rows), max_err_over_h=max(r["err_over_h"] for r in rows),
                 max_err_over_h_near_wall=max(r["err_over_h_near_wall"] for r in rows),
                 max_err_rel=max(r["err_rel"] for r in rows), min_sj=min(r["min_sj"] for r in rows),
                 eta_bounds_error=all(r["err_over_h"] <= r["eta"] * (1 + 1e-9) + 1e-12 for r in rows),
                 max_err_over_eta=max(r["err_over_h"] / max(r["eta"], 1e-300) for r in rows),
                 min_err_over_eta=min(r["err_over_h"] / max(r["eta"], 1e-300) for r in rows),
                 max_grad_err_random=max((x["rel_err"] for x in g if x["seed"] == "random"), default=None),
                 max_grad_err_near_wall=max((x["rel_err"] for x in g if x["seed"] == "near_wall"), default=None),
                 mean_t_forward=float(np.mean([r["t_forward"] for r in rows])),
                 mean_t_reverse=float(np.mean(timing["rom_vjp"][name])) if timing["rom_vjp"][name] else None,
                 tests=rows, gradients=g)
        summary["configs"][name] = s
        PETSc.Sys.Print("{:<26} {:9.2e} {:9.2e} {:9.2e} {:9.2e} {:9.4f} {:10.2e} {:10.2e} {:9.2f} {:7.2f}-{:<7.2f}".format(
            name, s["max_eta"], s["max_err_over_h"], s["max_err_over_h_near_wall"], s["max_err_rel"], s["min_sj"],
            s["max_grad_err_random"], s["max_grad_err_near_wall"], 1e3 * s["mean_t_forward"],
            s["min_err_over_eta"], s["max_err_over_eta"]))
    summary["full"] = dict(min_sj=min(r["min_sj_full"] for r in reference),
                           max_pruning_err_over_h=max(r["pruning_err_over_h"] for r in reference),
                           mean_t_forward=float(np.mean([r["t_full"] for r in reference])),
                           mean_t_reverse=float(np.mean(timing["full_vjp"])))
    PETSc.Sys.Print("full warp: min SJ {:.4f}, pruning err/h (err_tol 1e-5 vs 0) {:.2e}, forward {:.2f} s, "
                    "reverse {:.2f} s".format(summary["full"]["min_sj"], summary["full"]["max_pruning_err_over_h"],
                                              summary["full"]["mean_t_forward"], summary["full"]["mean_t_reverse"]))
    with open("warp_rom_study.json", "w") as f:
        json.dump(summary, f, indent=1)
    PETSc.Sys.Print("written {}".format(os.path.abspath("warp_rom_study.json")))


def _interior3d(mw, v):
    """(n_vol, 3) warper-layout interior array from (n_interior, dim) physical columns."""
    out = np.zeros_like(mw._Xv0)
    out[:mw._n_interior][:, mw._cols] = v
    return out


if __name__ == "__main__":
    main()
