import os
import numpy as np


class DataStore():
    def __init__(self):
        # Initialize arrays that store outputs

        # Relative residual norms eta = ||r||/||u||. These, not absolute norms,
        # are what to plot or threshold on: eta is free of the sqrt(n_dofs) and
        # state-magnitude factors that make absolute norms incomparable
        # between meshes.
        self.fom_relative_residuals = []

        # objective function histories
        self.FOM_force_coefficients = []

        # Wall times of the full-order model
        self.FOM_walltime = []

        # POD reduced-order model (core/reduced_order_model.py), per ROM solve:
        # wall time, eta, (eval_idx, c_d, c_l, c_m_1, ...) like
        # FOM_force_coefficients, whether eta met the acceptance threshold,
        # whether the LSPG solver itself is considered converged (ROM_lspg_converged),
        # and (eval_idx, dc_d, dc_l, dc_m_1, ...) ROM - FOM when the FOM also ran;
        # the snapshot singular values after every snapshot added
        self.ROM_walltime = []
        self.rom_relative_residuals = []
        self.ROM_force_coefficients = []
        self.ROM_meets_threshold = []
        self.ROM_lspg_converged = []
        self.rom_coefficient_errors = []
        self.global_snapshot_sing_vals_per_iteration = []

        # Per adjoint solve (one per output row of a derivative evaluation):
        # (eval_idx, 'rom' or 'fom', wall time). 'rom' is the reduced adjoint
        # of an accepted ROM solution, 'fom' the full-order adjoint.
        self.adjoint_solves = []

        # Per ROM adjoint, when DG_windtunnel_model's compute_all_adjoint_errors
        # is on: (eval_idx, output row, ||psi_rom - psi_fom||_2, relative to
        # ||psi_fom||_2, ||psi_fom||_2), psi_fom being the full-order adjoint at the
        # same state and right-hand side. The row numbers the adjoint solves of
        # one evaluation in CSDL's order (objective and constraint rows).
        self.adjoint_errors = []

        # ROM - FOM state errors at the evaluations where the FOM also ran:
        # (eval_idx, value), the L2 norm over the domain and over the wall of
        # u_FOM - u_ROM, absolute and relative to the L2 norm of u_FOM
        self.absolute_l2_errors_per_iteration = []
        self.relative_l2_errors_per_iteration = []
        self.absolute_l2_bdry_errors_per_iteration = []
        self.relative_l2_bdry_errors_per_iteration = []

        # Every output quantity of the postprocessor by name ("L", "D", "c_l",
        # "c_d", "M_<name>", "c_m_<name>"): {name: [(eval_idx, value), ...]}
        # for the full-order and the reduced-order solution of an evaluation.
        # ROM - FOM errors follow from output_errors().
        self.FOM_outputs = {}
        self.ROM_outputs = {}

    def record_outputs(self, kind, eval_idx, values):
        """Append the named output values of one evaluation; kind is 'FOM' or 'ROM'."""
        store = {"FOM": self.FOM_outputs, "ROM": self.ROM_outputs}[kind]
        for name, value in values.items():
            store.setdefault(name, []).append((eval_idx, float(value)))

    @property
    def output_names(self):
        return list(self.ROM_outputs) if self.ROM_outputs else list(self.FOM_outputs)

    def output_errors(self, name, relative=True):
        """(eval_idx, error) arrays of ROM - FOM (divided by |FOM| if relative)
        of the output `name`, for the evaluations that have both. A repeated
        eval_idx in the FOM record (the baseline solve) keeps its last entry."""
        fom = {int(i): v for i, v in self.FOM_outputs.get(name, [])}
        pairs = [(int(i), v, fom[int(i)]) for i, v in self.ROM_outputs.get(name, []) if int(i) in fom]
        if not pairs:
            return np.zeros(0, dtype=int), np.zeros(0)
        idx, rom, fom_vals = (np.array(c) for c in zip(*pairs))
        err = rom - fom_vals
        return idx.astype(int), (err / np.abs(fom_vals) if relative else err)

    def compile_store_in_dict(self):
        data_dict = {}
        for data in vars(self):
            # print(data)
            # print(self.__dict__[str(data)])
            data_dict[str(data)] = self.__dict__[str(data)]
        return data_dict

    def write_store_to_numpy_file(self, save_folder="Result_dicts", save_filename="POD_deployment.npy"):
        save_location = save_folder + "/" + save_filename
        os.makedirs(save_folder, exist_ok=True)
        # create dictionary with all data
        data_dict = self.compile_store_in_dict()
        # save data_dict to location
        np.save(save_location, data_dict)
        print("Saved data dictionary to {}".format(save_location))

    def open_dict_and_import_data(self, file_folder="Result_dicts", filename="POD_deployment.npy"):
        file_location = file_folder + "/" + filename
        data_dict = np.load(file_location, allow_pickle=True)
        data_dict = data_dict.item()
        for key, value in data_dict.items():
            setattr(self, key, value)
