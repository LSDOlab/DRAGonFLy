# Examples

The `examples/` directory contains complete cases. They read their mesh from the repository's `meshes/`
directory and build the model as described in the [user guide](user_guide.md). The optimization scripts
(`airfoil_opt.py` and the `wing_opt*.py` scripts) run SLSQP from modOpt, with `--maxiter` as its iteration
limit. With `--check-only` they evaluate the model and its total derivatives once instead (a quick smoke run).
`airfoil_opt.py` and `wing_opt.py` also take `--check-totals`, which compares the adjoint derivatives with
finite differences (`sim.check_totals`); `rans_airfoil_opt.py` and `airfoil_analysis.py` do that by default.

Run them from any directory, for example
```sh
$ OMP_NUM_THREADS=1 mpirun -n 4 python examples/airfoil_opt.py
```

## `airfoil_opt.py`: 2D airfoil
| | |
|---|---|
| Mesh | `naca0012_euler_mesh_quad_v2`: quadrilaterals around a NACA 0012 airfoil |
| Flow | $M_\infty = 0.8$, $\alpha = 2^\circ$ |
| Design variables | vertical motion of 5 x 3 FFD control points (bounds $\pm 0.01$); $\alpha \in [1.75^\circ, 2.25^\circ]$ |
| Objective, constraint | minimize drag $D$ subject to lift $L \ge 0.225$ |
| Optional (commented out) | camber and thickness variables; area and thickness constraints |

## `rans_airfoil_opt.py`: turbulent 2D airfoil
| | |
|---|---|
| Mesh | `naca0012_cgrid_rans_coarse`: 9,480-cell wall-resolved C-grid (first cell $1.5\times10^{-5}$ chords) |
| Flow | SA-neg RANS, $M_\infty = 0.7$, $\alpha = 2^\circ$, $Re = 6\times10^6$ |
| Design variables | as `airfoil_opt.py` |
| Purpose | `check_totals` of the RANS adjoint (through the reconstructed gradient and the wall distance) |

## `airfoil_analysis.py`: forward analysis through the windtunnel model
`DG_windtunnel_model` without an FFD block or mesh warper (Euler at $M = 0.8$, or `--model rans` at $M = 0.7$):
one plain `solve_forward`, then a CSDL graph with the angle of attack as its only input and `check_totals` of
$dD/d\alpha$ and $dL/d\alpha$.

## `flow_analysis.py`: steady and unsteady analysis
Euler, laminar or SA-neg RANS from any XDMF or gmsh mesh or structured CGNS grid (`--mesh`; see [Meshes](meshes.md)), steady (PTC) or unsteady (`--unsteady`, BDF2, optional
`--dual-time`), with the `riemann` (default) or `riemann2` far field. Writes `result.csv` or `history.csv`, wall
$C_p$/$c_f$ files, optional VTX fields, and a checkpoint for `--restart`. See `--help`.

## `wing_opt.py`: 3D wing
| | |
|---|---|
| Mesh | `wing_vol_L3.cgns`: 12 structured blocks around the Simple Transonic Wing (half-wing, symmetry plane at $y = 0$), read with PyVista into 181,152 hexahedra; `wing_vol_L3_xdmf_wallmerged` is the same mesh with merged wall layers (fewer cells, lower aspect ratio) |
| Flow | $M_\infty = 0.8$, $\alpha = 2^\circ$ |
| Design variables | `WingShape` on a 5 x 3 x 2 swept, tapered FFD block (quartic Bezier chordwise): quarter-chord sweep $\in [20^\circ, 30^\circ]$, aspect ratio $\in [7.5, 10]$, span $\in [26, 30]$, taper ratio $\in [0.2, 0.4]$ (root chord follows); at each of the 3 spanwise sections, 4 thickness modes ($\pm 10\%$) and 3 camber modes ($\pm 0.01$ chord); $\alpha \in [1.5^\circ, 2.5^\circ]$ |
| Objective, constraint | minimize drag $D$ subject to lift $L \ge 10$ |
| Optional (commented out) | raw control-point motions; planform-area, volume and thickness constraints |

## `wing_opt_euler.py`: 3D wing, second-order Euler
| | |
|---|---|
| Mesh | as `wing_opt.py` |
| Flow | $M_\infty = 0.75$, $\alpha = 2^\circ$; MUSCL (Green-Gauss reconstruction) with pseudo-transient continuation, or the first-order scheme with `muscl = False` |
| Design variables | as `wing_opt.py` |
| Objective, constraint | minimize drag $D$ subject to lift $L \ge L_0$, the undeformed wing's lift; both are scaled by their undeformed-wing values, so SLSQP's `ftol` acts as a relative tolerance |
| Optional (commented out) | planform-area, volume and thickness constraints |

## `wing_opt_rans.py`: 3D wing, RANS
| | |
|---|---|
| Mesh | `wing_vol_L3.cgns`, which is wall-resolved (first cell $9\times10^{-6}$, root chord 5); the wall-merged variant is not meant for RANS |
| Flow | SA-neg RANS, $M_\infty = 0.75$, $\alpha = 2^\circ$, $Re = 5\times10^6$ on the baseline mean aerodynamic chord |
| Design variables | as `wing_opt.py` |
| Objective, constraints | minimize drag $D$ (including friction) subject to lift $L \ge L_0$; the root bending moment may not exceed, and the pitching moment about the root quarter chord may not fall below, its value on the undeformed wing (from a forward solve before the optimization) |
| Memory | on 4 ranks the flow solve peaks at about 22 GB in total, and one assembly of the exact condensed Jacobian, which the adjoint solves on, went past 33 GB |
| Optional (commented out) | planform-area, volume and thickness constraints |

## `wing_opt_rans_pod.py`: 3D wing, RANS with a reduced-order model
| | |
|---|---|
| Mesh, flow, objective, constraints | as `wing_opt_rans.py` |
| Design variables | `WingShape` on a 5 x 5 x 2 FFD block (5 spanwise sections): quarter-chord sweep $\in [20^\circ, 30^\circ]$, aspect ratio $\in [7.5, 12]$, span $\in [26, 32]$, taper ratio $\in [0.2, 0.4]$; at each section 4 thickness modes ($\pm 10\%$) and 3 camber modes ($\pm 0.025$ chord); $\alpha \in [1^\circ, 3^\circ]$ |
| Reduced-order model | POD with a `local_weighted` basis of 10 vectors; the snapshot distances are weighted by the total derivatives the optimizer computes (`attach_total_derivative_probe`), and the ROM adjoint errors are logged (`compute_all_adjoint_errors=True`). See [Reduced-order modeling](reduced_order_modeling.md) |

## Validation
Validation cases compare DRAGonFLy with experiments and other solvers, and test how the results depend on the
grid. They need meshes that are not in the repository; each page says where to get them.

- [ONERA OAT15A airfoil](validation_oat15a.md) (`examples/ONERA-OAT15A/`): mesh-sensitivity study of the OAT15A
  supercritical airfoil with SA-neg RANS at $M_\infty = 0.73$, $Re = 3\times10^6$, on the structured DPW8 Cadence
  grids.

```{toctree}
:maxdepth: 1

validation_oat15a
```
