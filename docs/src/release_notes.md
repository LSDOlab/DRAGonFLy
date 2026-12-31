# Release notes

## 0.2.0 (unreleased)
- Forward-mode derivatives: `DG_windtunnel_model(derivative_mode='forward')` computes the state's sensitivities to
  the design inputs once per design (iterative tangent solves on one KSP and preconditioner, warm-started from the
  previous design) and answers every reverse-mode request of CSDL from them, so the number of linear solves scales
  with the design inputs instead of the outputs. csdl_alpha is unchanged. The derivative products of the
  windtunnel model and `IDWarp_jax` also take `mode='fwd'`; `linearized_solver(matrix_free=True)` now also builds
  the non-transposed condensed operator (`CondensedOperator`); `FFDShapeParameterization.
  wall_displacement_jacobian_function()` gives the wall displacement's Jacobian outside the optimization graph.
  With a PETSc built with HPDDM (`--download-hpddm`), a design's tangent solves run as one block Krylov solve
  (`bgmres` by default, `forward_block_krylov`); without it they fall back to one solve per column
  (`utils.solver_utils.hpddm_available()` checks the build). The mesh tangents of
  all shape variables are taken at once through the batched warps (`core/idwarp_spmm.py`), or through the reduced
  mesh warp where a design used that. With a `reduced_order_model` the sensitivities replace the full-order adjoints;
  designs the ROM solves keep its reduced adjoint. `examples/wing_opt_rans.py --derivative-mode forward` uses it.
- `ReducedOrderModel(mode_derivatives=True)`: with forward-mode derivatives, the POD modes' (and the offset's)
  derivatives towards the current design are computed from the stored state sensitivities and appended to the
  `local_weighted` basis, and the reduced solve starts from the first-order prediction of the nearest snapshot.
  `examples/airfoil_opt_rans_pod.py --mode-derivatives` uses it. With `sensitivity_gradients=True` the output
  derivatives at the ROM's solutions come from the stored sensitivities of the nearest snapshot, with
  `sensitivity_gradients='reduced'` from the ROM's own tangent equations, with `sensitivity_gradients='full'` from
  full-order adjoints at the ROM's solution (also without `mode_derivatives`). With
  `derivative_directions='sensitivity_modes'` the leading modes of the trust-region center's sensitivities take the
  place of the modes' derivatives (`examples/airfoil_opt_rans_trmm.py --derivative-directions sensitivity_modes`).
- `StagedROMOptimization`: a run that restarts from a design whose gradients came from the ROM now gets the full-order
  ones there (before: the problem returned the ROM's from its cache). `restart_on_stall=False` ends a run only when
  SLSQP returns. `gradient_correction=True` adds the difference between the full-order and the ROM's gradients at the
  last design with full-order ones to the ROM's gradients (first-order consistency); the values stay the ROM's.
- `TrustRegionReducedBasis(constraints='sqp', estimate_mode='penalty')`: a term in the ROM's squared relative residual in
  the subproblem's objective, scaled by the calibrated effectivity, keeps the steps where the ROM is accurate. Without
  forward-mode derivatives `DG_windtunnel_model.record_rom_residual_gradient` has to be set before the graph is built. `examples/airfoil_opt_rans_trmm.py
  --error-estimate penalty --delta0 0.01 --delta-max 0.01` uses it.
- `TrustRegionReducedBasis(constraints='sqp', estimate_mode='constraint')`: the same estimate as a limit, a nonlinear
  constraint of the subproblem (after Zahr and Farhat, IJNME 2015); `--error-estimate constraint` in the example.
- `HyperReductionComparison(drive='mdeim')` also drives the plain LSPG ROM, whose basis is rebuilt at every design
  (before: only `test_space='frozen'`), and works in forward mode.
- ECSW for the frozen ROM: `HyperReductionComparison(methods=('ecsw',), drive='ecsw')` samples the ROM's equations on a few
  cells with nonnegative weights, fitted at every freeze (`core/hyper_reduction.py`: `ECSW`, `ECSWFrozenTestSolver`,
  `RestrictedJacobian.residual`). It stores no Jacobians, unlike MDEIM. `examples/airfoil_opt_rans_trmm.py
  --hyper-reduction ecsw` uses it, and `examples/wing_opt_rans_pod.py` by default (`--ecsw-tol 1e-3`; before: MDEIM,
  now `--hyper-reduction mdeim`).
- `mode_derivatives=True` with `test_space='frozen'`: the frozen basis holds the leading modes of the center's state
  sensitivities next to the state modes, or, with `derivative_directions='pod_modes'`, those of the derivatives of its POD
  modes along every parameter.
- `StagedROMOptimization` takes a ROM with `test_space='frozen'`, and with it ECSW: frozen at the last design with full-order
  gradients.
- Reduced-order mesh warp: its training appends each step's snapshots in one batch
  (`SnapshotMatrix.process_and_append_batch`) instead of one at a time. Every single append rotated the whole basis
  and its companion (the interior node motions) into the new singular vectors, so the training's appends cost
  grew with the square of the rank; now they are rotated once. Same directions, singular values and companions up
  to round-off (with `max_rank`, one truncation at the end). On the STW L3 mesh (3 ranks) the displacement step
  took 13 s instead of 64 s and the rotation step 30 s instead of 55 s, with identical warps; the batch holds its
  snapshots at once (+0.5 GiB at the peak). The MDEIM's snapshots of one full-order solve (the harvested
  Newton Jacobians and the converged one) are likewise added in one batch (`HyperReductionComparison.flush`,
  `DEIM.add_snapshot_batch`), in place, without a second copy of the solve's snapshots. At the MDEIM's size
  on the wing (2e7 entries per rank at rank 20) three snapshots take 2.5x less time; the wing fuel-burn run
  spent 45 min of its 14 h in these appends. At `mdeim_max_rank` the basis is now truncated once per solve,
  keeping the leading directions of all its snapshots, instead of after each one. `examples/wing_warp_benchmark.py` benchmarks the reduced warp
  against the full one at Latin-hypercube designs of `examples/wing_opt_rans_pod.py`'s shape space, for rotation
  snapshot sets of several numbers of Latin-hypercube training designs (on top of the bound designs), each
  with its untruncated global rotation basis, all sharing the exact displacement basis, whose
  geometry and mesh-warp options are now functions (`wing_shape`, `add_mesh_warp_arguments`,
  `make_mesh_warp_kwargs`) shared by both. The IDW pruning tolerance of its full warps is `--warp-err-tol`
  (default 5e-4); the default output directory carries it (`wing_warp_benchmark_warptol5e-04`) and `--resume`
  checks it, so a sweep over tolerances is one run per value.
- TR-RB (`TrustRegionReducedBasis`): every full-order solve now prints how it enriched the ROM (state and MDEIM
  snapshot counts before and after). A converged solve at a trial point is a snapshot of both bases whether its
  step is then accepted or rejected (as before; now stated in the log and tested); a failed one adds none.
  `examples/wing_opt_rans_pod.py` defaulted to 10 SLSQP iterations per subproblem (`--subproblem-maxiter`, was
  30; now 5, below).
  `examples/trrb_model_diagnostic.py` re-evaluates a TR-RB run's trial points to split the model error into its
  mesh-warp, MDEIM, basis and output-correction parts.
- Frozen ROM (`test_space='frozen'`): an adjoint right-hand side that is a combination of the outputs' state
  derivatives (fuel burn of D, L and the root bending moment) now gets its frozen dual. It used to need a multiple
  of a single output's, so in the wing fuel-burn runs only the root bending moment was corrected, the model's other
  gradients were off by about 3x at the center (first-order correction 5.07 against a gradient of 1.50), and
  the TR-RB trials were rejected. The windtunnel model fits each right-hand side onto the span of dD/du, dL/du
  and the moments' (`_match_outputs`), `ReducedOrderModel.record_full_order_adjoint` keeps the combination, and
  the freeze recovers each output's own dual from the rows (`frozen_duals`), so the outputs are corrected and
  the model's gradients are the full-order ones at the center again, as in the early-November runs whose
  objective and constraints were single outputs. The freeze log lists the recovered outputs and how many
  adjoints they came from.
- TR-RB: `radius_expand` sets the factor the SLSQP box radius grows by after a good step that reached it
  (default 2, as before). `examples/wing_opt_rans_pod.py` now starts with a box of 0.03 (`--radius0`, was 0.25)
  and grows it by 1.5 (`--radius-expand 1.5`) up to 0.1 (`--radius-max`, was 0.25): on the wing the
  few-snapshot model's fuel burn was 7-13% off at steps of 0.125-0.25, while a step of 0.002 had rho 0.98, and in
  the next run (x3 up to 0.25) half the rejections came right after a tripling.
- TR-RB: `trial_adjoints='accepted'` computes the full-order adjoints of a trial or restoration point only once it
  is accepted as the next center (the re-evaluation restarts from its converged solution, so it costs no solve);
  a rejected point gets values only. `'always'` (the class default) keeps the adjoints at every trial point.
  `examples/wing_opt_rans_pod.py` defaults to `--trial-adjoints accepted` (the adjoints of rejected trials took
  ~35% of a wing run) and to 5 SLSQP iterations per subproblem (`--subproblem-maxiter`, was 10): SLSQP reached
  the box within two iterations and had ~96% of an accepted step's final model decrease by the fifth.
- Reduced mesh warp: the seeding warps all its seed surfaces by sparse-dense products (`core/idwarp_spmm.py`,
  `SpMMWarp`), on `idwarp_jax`'s main branch: the source features `[b_k, M_k - I]` of up to 128 surfaces form one
  matrix, and each kd-tree batch's normalized weights two sparse matrices (real and mirrored sources) multiplied
  with it, instead of one warp, or one gather of `(M_k, b_k)` per interaction, per surface. Only the package's
  kd-tree, routes and aggregation topology are used; the weights and products are DRAGonFLy's
  (`tests/test_idwarp_spmm.py` checks them against the package's warps). On the STW L3 mesh (3 ranks) the seeding
  takes 54 s instead of 479 s one by one at `err_tol` 5e-4 (and, measured with the same algorithm, 80 s instead of
  974 s at 5e-5 and 178 s instead of 2400 s at 1e-5), with the same memory; the reduced warps agree with
  one-by-one seeding to 1e-11 relative. `IDWarp_jax` now builds the package warper through `make_deformer`
  (`build_volume_warp`), so the IDW weight's `aExp`, `bExp` and `alpha` (defaults 3, 5, 0.25) are warper options
  (e.g. `DG_windtunnel_model(mesh_warp_options={'alpha': 0.5})`); `build_volume_pts_func` does not pass them on.
- A full-order solve that follows a reduced-order solution, or starts from a trust region's center after a rejected
  step, now continues at the CFL number of the last full-order solve (`TimeIntegrator.continue_from`). Before, only a
  start from the exact end state of the last full-order solve did, and every other one ramped up from CFL 5.
- Full-order solve robustness. `model.ptc_warm_start_cfl_max` (default None: no cap) caps the initial CFL of a steady
  PTC solve that continues from the previous converged solve; the CFL then grows by the controller's usual rules,
  up to `cfl_max`, as in any other solve. A converged solve ends at
  CFL 1e8-1e10, so the warm start otherwise takes plain Newton steps, and on the STW (test3 FOM run) one at CFL 2e9
  stalled on a positivity-limited cell at the wing tip after a large planform step. A warm-started full-order
  solve that does not converge is now solved once more (`DG_windtunnel_model(fom_restart=...)`): `'warm'`, the
  default, from the same warm start with the PTC CFL starting at `fom_restart_cfl0` (10) instead of the previous
  solve's final CFL (PTC solves only); `'cold'` from the free stream; `None` not at all. The retry's step budget is
  `fom_restart_max_steps` (None: the flow model's). Retries are recorded in `DataStore.fom_restarts`, and a
  hyper-reduction harvest keeps only the retry's iterates. `examples/wing_opt_rans.py` and `wing_opt_rans_pod.py`
  set the initial-CFL cap to 1e4 (`--ptc-warm-cfl-max`), the retry to `warm` at CFL 10 (`--fom-restart`,
  `--fom-restart-cfl0`) and its budget to 400 steps (`--fom-restart-max-steps`).
- `TrustRegionReducedBasis(constraints='sqp')`: the merit weight now follows the least-squares multipliers of the
  first-order test at each full-order center (`merit_weight_update='center'`, the new default), up or down by at
  most `merit_weight_growth` (10) per update and up to `merit_weight_max` (now 100, was 1e4). SLSQP's own
  multipliers (`'multipliers'`, bounded the same way) were spurious on the STW (8.6e4, from near-dependent active
  constraints), which took the weight to 1e4 and stopped the run at a feasible design that was not stationary.
  `max_subproblem_evaluations` caps the ROM evaluations of a subproblem over its SLSQP runs and the cut-back;
  `examples/wing_opt_rans_pod.py` sets it to 100 (`--subproblem-max-evaluations`).
- Mesh warp: `DG_windtunnel_model(mesh_warp_weight_cache=True)` keeps the IDW interaction weights, which do not
  depend on the deformation, with the warper's host route cache (`idwarp_jax` `weight_cache='host'`, its
  weight-cache branch). On the STW L3 mesh at `err_tol` 5e-4 (3 ranks) a full forward warp then takes 2.5 s instead
  of 4.0-4.9 s; the reverse warp gains 13%. The cache costs about twice the route cache's memory (0.39 GiB per rank
  there). (The seeding's batched warps are DRAGonFLy's own now; see the sparse-product entry above.)
  `mesh_warp_options` passes further keyword arguments to `IDWarp_jax`. `examples/wing_opt_rans_pod.py` turns the
  cache on (`--warp-weight-cache`); an `idwarp_jax` without it warps as before, with a warning.
- `TrustRegionReducedBasis(constraints='sqp')` now stops on a first-order test of the full-order center: the
  gradient of the Lagrangian (least-squares multipliers of the active constraints) projected on the bounds,
  relative to `max(1, |grad f|)`, at most `tau_foc`, and the violation at most `feasibility_tol`. The earlier
  test (the model predicts no further merit decrease) could stop away from a first-order point, or never pass at
  one. Equality constraints go to SLSQP as equalities. The merit weight is raised from SLSQP's multipliers
  (`merit_weight_update='multipliers'`, the default; `None` keeps it fixed), since below the largest multiplier the
  L1 merit's minimum is infeasible. At an infeasible center without a step a restoration step is tried
  (`restoration`), and after `max_no_step` such iterations the run stops with the test's values; iterations
  without a step no longer shrink the box below `radius_min`. Runs with `constraints='sqp'` take different paths
  than before. Box scaling by the center's gradients is an option (`radius_scaling='gradient'`), off by default.
  `examples/wing_opt_rans_pod.py` now defaults to one box radius and 30 SLSQP iterations per subproblem.
- `TrustRegionReducedBasis(constraints='sqp')`: `estimate_mode='diagnostic'` keeps the calibrated error estimate as
  a report only, so that rho and the box alone set the step (`'bound'`, the default, cuts the step back to
  `q <= delta` as before). `trial_max_steps` limits the pseudo-transient steps of the full-order solves at trial
  and restoration points, and `radius_shrink_failed` sets the box after a failed one. `wing_opt_rans_pod.py`
  defaults to `--error-estimate diagnostic`, a box of at most 0.25 (`--radius-max`), `--trial-max-steps 60` and
  `--radius-shrink-failed 0.25`.
- Cheaper repeated evaluations, for full-order and reduced-order optimizations alike. `DG_postprocessor` compiles
  its forms once and assembles the derivatives once per forward pass, instead of in the reverse pass of every
  output. A forward pass skips Python's garbage collection if nothing was solved since the last one
  (`skip_idle_garbage_collection`, on by default).
- Fixed: `TrustRegionModelManagement(model='fom')` solved every trial design twice, the second time from the
  center's solution. The trial now resumes from the subproblem's solution, which also removes false
  "small trust region" stops caused by the difference between the two solves. Its iterates can differ slightly
  from earlier runs'.
- Reduced-order mesh warp: `DG_windtunnel_model(mesh_warp_rom=True, mesh_warp_rom_options=...)`
  (`IDWarp_jax(rom=True)`, `core/meshwarping_rom.py`). The IDW warp is exactly linear in its surface features
  (displacements and nodal rotations). A POD of full-warp snapshots therefore replaces the kd-tree warp, forward
  and reverse, with an exact displacement part and an approximated rotation part. Boundary displacements stay
  exact; a reduced warp is accepted when its mesh passes a corner-Jacobian quality test and its boundary rows
  hold (not by its distance to the full warp), and a rejected design is warped in full and enriches the basis. Off by default. `SnapshotMatrix`/`PODBasis`
  gained companion snapshots (`companion=`, `companion_basis`, `coordinates`, `lift_companion`), and
  `FFDShapeParameterization.warp_rom_seeds` gives the seeds. With nonlinear layers (`WingShape`, sectional
  variables) the displacement part is made exact by the FFD control-point fields (one packed rotation-free warp
  per control point), and the seed designs are evaluated outside the graph
  (`FFDShapeParameterization.wall_displacements_at`). `examples/wing_opt_rans_pod.py` uses the reduced warp by
  default (`--mesh-warp full` for the full one).
- ROM adjoint snapshots: `ReducedOrderModel(adjoint_snapshots='augment'|'separate'|'concatenate')` adds the
  optimizer's full-order adjoints to the snapshots: in the state snapshot matrix, in a separate adjoint basis, or
  (recommended) in an adjoint basis concatenated with the state basis, half of `rb_size` each. The reduced adjoint
  is selectable (`adjoint_solve='lspg'|'galerkin'|'least_squares'`, LSPG by default, consistent with the
  forward solve), and so is the test space of the forward solve (`test_space='hybrid'`: LSPG for the states,
  the adjoint basis itself for the adjoint directions, with its consistent adjoint), which gave derivatives
  100-10^4x closer to the full-order ones on the test cases. Snapshots can be tagged (`SnapshotMatrix`); centring uses state snapshots only.
  Derivative-contribution errors of the reduced adjoints (`data_store.adjoint_derivative_errors`).
  `adjoint_solve='dual_corrected'` (with `'separate'`): plain LSPG forward, a dual ROM on the adjoint basis, and
  the adjoint of the dual-weighted-residual corrected outputs (the non-conforming dual approach): on a
  transonic RANS case 6.5% from the full-order adjoint (paired hybrid 10%) with LSPG's forward residuals.
  Diagnostics: `data_store.output_corrections` (dual-weighted residual output corrections) and
  `data_store.first_order_corrections` (trust-region style first-order gradient corrections).
  `hybrid_trial='paired'` (recommended with `test_space='hybrid'`) uses $W^{-1} A^T \Psi$ as the trial
  directions of the adjoint part, paired with the adjoint test directions: with the adjoint basis itself the
  hybrid reduced system was nearly singular on a transonic RANS case, and its adjoint ~100x less accurate than
  its space allowed, and its DEIM/MDEIM solves diverged (paired, their residuals stay below 5e-3). Where a ROM adjoint's error comes from: `data_store.adjoint_space_errors`;
  `hybrid_state_test='orthonormal'`; examples/airfoil_opt_rans_pod.py (OAT15A on the Rizzi grids, which
  `load_dolfinx_mesh(..., farfield_radius=)` can cut).
- The incremental snapshot SVD rotates its basis in place (or straight into the new one): the transient memory of a
  snapshot update is a few vectors instead of three copies of the stored basis.
- Hyper-reduction comparison (`core/hyper_reduction.py`): `DG_windtunnel_model(hyper_reduction=
  HyperReductionComparison(...))` runs DEIM and/or MDEIM of the LSPG Jacobian beside the POD ROM, forward and
  adjoint, for every model including the condensed-gradient ones, and records their accuracy, timing and phases
  in the DataStore. The optimizer's solutions and adjoints are unchanged. Restricted (sampled-entity) assembly in
  `FormManager` (`restrict`, `entity_set_for_cells`, `cell_neighbours`).
- Output-sensitivity weights on the `local_weighted` POD snapshot distance: `utils/dv_sensitivity.py` reads the
  total derivatives of the objective and constraints from the optimizer (`attach_total_derivative_probe`) and
  `ReducedOrderModel(distance_weighting=...)` weights the distance with them. Unweighted unless a probe supplies
  them.
- Compressible RANS at p = 0 (`CompressibleRANSModel`): Spalart-Allmaras (SA-neg) or laminar Navier-Stokes,
  Green-Gauss gradient reconstruction eliminated exactly from Newton, MUSCL inviscid flux, adiabatic no-slip
  walls. The turbulence closure is a plug-in (`TurbulenceModel`).
- The RANS model is built on the Euler model by composition; `DG_windtunnel_model(model_class=...)` runs it
  through CSDL with exact adjoints, including the chain terms through the reconstructed gradient, the cell
  centres and the wall distance.
- One time-integration module for steady pseudo-transient continuation, unsteady BDF1/BDF2 and dual time
  (`core/time_integration.py`); opt-in for the Euler model, PTC by default for RANS.
- Characteristic far field (`define_farfield_bc`) and its unsteady transverse refinement (`TransverseFarfield`, 2D).
  It is the only far field of `DG_windtunnel_model` and the default of `examples/flow_analysis.py`. The inflow/outflow
  split is removed, and with it the 1 degree limit on changes of the angle of attack. Breaking changes: the
  boundary dictionary is the flat free-stream state `{'rho', 'p', 'M', 'alpha'}` (the `'inlet'`/`'outlet'` form
  raises); `DG_windtunnel_model(farfield=...)`, `define_subsonic_inflow_bc`, `define_subsonic_outflow_bc`,
  `subsonic_inflow_state`, `subsonic_outflow_state`, `INLET_TAG`/`OUTLET_TAG` and `alpha_tagging` are gone;
  `define_inlet_outlet_conditions`, `boundary_conditions['inlet'|'outlet']` and
  `compute_initial_conditions_from_inlet` became `define_farfield_conditions`, `farfield_conditions` (flat) and
  `compute_initial_conditions_from_farfield`. The far field is subsonic: `M >= 1` raises.
- Shape design variables as modular layers (`core/shape_design.py`): `DG_windtunnel_model` takes an
  `FFDShapeParameterization` (FFD block + layers) instead of `ffd_shape`, `ffd_degree`, `ffd_block_corner_list`
  and `cp_coord_opt_idxs`, and no longer depends on which variables exist; `model.deform_mesh()` gives the
  mesh motion. Layers: `ControlPointMotions`, `SectionalVariables`, and `WingShape`, which adds wing sweep,
  aspect ratio, root chord, span and taper ratio (absolute values with bounds), plus chordwise thickness and
  camber modes per spanwise station. `examples/wing_opt.py` uses `WingShape`. The model's and the warper's shape input is
  renamed from `cp_motion_inputs` to `shape_parameters`.
- `DG_windtunnel_model` without a shape parameterization or mesh warper: forward analysis on the fixed
  mesh, with `solve_forward()` outside CSDL or `evaluate(alpha=...)` in a graph; `DG_postprocessor` computes
  forces and coefficients without FFD definitions (`forces_and_coefficients`, `evaluate` without a mesh
  deformation).
- Moments about any number of points and directions: `DG_windtunnel_model(moments=[(name, point, direction), ...])`
  and `DG_postprocessor(moments=...)` give CSDL outputs `M_<name>` (differentiated) and `c_m_<name>`, e.g. a
  wing's root bending moment and pitching moment in one simulation. **Breaking:** `aero_center` and the outputs
  `M`, `c_m` and `c_m_alpha` (with `log_cm_alpha`) are removed; the old pitching moment is
  `("pitch", aero_center, "pitch")`. The FOM/ROM coefficient histories hold one $c_m$ per moment.
- Partition-independent checkpoints; `examples/flow_analysis.py`, `examples/airfoil_analysis.py` and
  `examples/rans_airfoil_opt.py`.
- Boundary tags of the mesh can define the wall and symmetry planes: `load_dolfinx_mesh` reads and stores the facet
  tags of XDMF ("Facet tags"), gmsh `.msh` (physical groups, now readable) and planar CGNS (Wall, Farfield) meshes, and
  `DG_windtunnel_model(wall_tags=..., symmetry_tags=...)` uses them in place of `mesh_inner_bdry_function`; every other
  boundary is far field. The function is used if given, with a warning that lists the mesh's tags. `examples/flow_analysis.py`
  takes `--wall-tags` and `--symmetry-tags`.
- Mesh input from structured multi-block CGNS grids one cell thick (`utils/mesh_io_utils.py`:
  `load_dolfinx_mesh`, `cgns_to_dolfinx_mesh`), reduced to a 2D quadrilateral mesh in memory;
  `examples/flow_analysis.py --mesh` accepts them. 3D structured grids are read as hexahedra (`tdim=3`);
  `examples/wing_opt.py` reads `wing_vol_L3.cgns` this way.
- ONERA OAT15A validation case (`examples/ONERA-OAT15A/`): SA-neg RANS mesh-sensitivity study on the Rizzi grids
  at $M = 0.73$, $Re = 3\times10^6$ (preliminary results on grids 1-4).
- `FileWriter` gathers piecewise-constant and continuous fields to rank 0, so VTX output shows no seams at the
  MPI partition boundaries; new `mesh_deformation` and `time_dependent` keywords. The solution and pressure
  files of a shape optimization are written on the deformed mesh of each evaluation.
- POD reduced-order model for the steady forward solves of the Euler and RANS models
  (`DG_windtunnel_model(reduced_order_model=ReducedOrderModel(...))`, `core/reduced_order_model.py`,
  `core/pod.py`): LSPG on a global or locally weighted POD basis of converged solutions in a state-scaled
  inner product (Euclidean by default, optionally with the mass matrix), with the original POD benchmark's
  convergence criterion; accepted below a residual threshold, with a fallback to the full-order solve that adds
  a snapshot. The host gains `positivity_step_length`, `steady_residual()`, `state_scales()` and the
  `extra_scales` plug-in.
- The default Euler path is unchanged (bit-identical residual, Jacobian, derivatives and Newton iterates).
- `utils.solver_profiling.log_evaluation_times(sim)`: a line at the end of every model evaluation of an optimization, with
  the date and time, the evaluation's own time and the time since the start, so that the wall time in none of the other
  timing lines shows up. `examples/wing_opt_rans.py` and `examples/wing_opt_rans_pod.py` use it.

## 0.1.0 (unreleased)
First release.
- Steady compressible Euler solver with piecewise-constant (p=0) DG elements in 2D and 3D.
- FFD shape parameterization with control-point and sectional design variables, and geometric constraints.
- IDWarp volume mesh deformation.
- Adjoint-based derivatives of lift, drag and pitching moment with respect to the shape variables and the angle
  of attack.
- Examples: 2D airfoil (`airfoil_opt.py`) and 3D wing (`wing_opt.py`).
