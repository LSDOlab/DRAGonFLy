# Release notes

## 0.2.0 (unreleased)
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

## 0.1.0 (unreleased)
First release.
- Steady compressible Euler solver with piecewise-constant (p=0) DG elements in 2D and 3D.
- FFD shape parameterization with control-point and sectional design variables, and geometric constraints.
- IDWarp volume mesh deformation.
- Adjoint-based derivatives of lift, drag and pitching moment with respect to the shape variables and the angle
  of attack.
- Examples: 2D airfoil (`airfoil_opt.py`) and 3D wing (`wing_opt.py`).
