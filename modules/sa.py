from __future__ import annotations

from numba import njit
import numpy as np
from numpy.typing import NDArray
from timeit import default_timer

from modules.compute_backend import get_backend, to_numpy


#############################
class Annealing:
    """Simulated annealing functions"""

    def __init__(self):
        # Populated by GPU batched runs (gpu_chains > 1).
        self.last_chain_results = None

    def simulated_annealing_modes_ho(
        self,
        starting_xyz: NDArray,
        displacements: NDArray,
        mode_indices: NDArray,
        target_function: NDArray,
        reference_iam: NDArray,
        qvector: NDArray,
        th: NDArray,
        ph: NDArray,
        compton: NDArray,
        atomic_total: NDArray,
        pre_molecular: NDArray,
        step_size_array: NDArray,
        bond_param_array: NDArray,
        angle_param_array: NDArray,
        torsion_param_array: NDArray,
        starting_temp=0.2,
        nsteps=10000,
        inelastic=True,
        pcd_mode=False,
        ewald_mode=False,
        bonds_bool=True,
        angles_bool=True,
        torsions_bool=True,
        f_start=1e10,
        f_xray_start=1e10,
        predicted_start=0,
        tuning_ratio_target=1,
        c_tuning_initial=1,
        n_tuning_update_freq: int = 0,
        print_c_tuning_updates: bool = False,
        verbose: bool = False,
        backend: str = "cpu",
        gpu_emulation: bool = False,
        gpu_chains: int = 1,
        keep_on_device: bool = False,
        correction_factor_q: NDArray | None = None,
        elastic_ab_initio_correction: bool = False,
        gpu_starting_xyz_batch: NDArray | None = None,
        gpu_per_chain_pool_picks: list[str] | None = None,
    ):
        """simulated annealing minimisation to target_function"""
        # Clear stale results from prior invocations.
        self.last_chain_results = None
        ######## READ BOND/ANGLE PARAMS #######
        # Reuse the derived arrays only when the very same parameter objects
        # are passed again. The cache holds references to them, so their ids
        # cannot be recycled for other arrays while cached (an id()-only key
        # could match a different, newer array).
        _param_key = (bond_param_array, angle_param_array, torsion_param_array)
        _param_prev = getattr(self, '_param_cache_key', None)
        if _param_prev is not None and all(
            a is b for a, b in zip(_param_prev, _param_key)
        ):
            (
                bond_atom1_idx_arr, bond_atom2_idx_arr, r0_arr, k_arr,
                angle_atom1_idx_arr, angle_atom2_idx_arr, angle_atom3_idx_arr,
                theta0_arr, k_theta_arr,
                torsion_atom1_idx_arr, torsion_atom2_idx_arr,
                torsion_atom3_idx_arr, torsion_atom4_idx_arr,
                delta0_arr, k_delta_arr, n_tors_arr,
            ) = self._param_arrays
            nbonds, nangles, ntorsions = (
                len(r0_arr), len(theta0_arr), len(delta0_arr),
            )
        else:
            # Bonds
            bond_atom1_idx_arr = bond_param_array[:, 0].astype(int)
            bond_atom2_idx_arr = bond_param_array[:, 1].astype(int)
            r0_arr = bond_param_array[:, 2]
            k_arr = bond_param_array[:, 3]
            nbonds = len(r0_arr)
            # Angles
            angle_atom1_idx_arr = angle_param_array[:, 0].astype(int)
            angle_atom2_idx_arr = angle_param_array[:, 1].astype(int)
            angle_atom3_idx_arr = angle_param_array[:, 2].astype(int)
            theta0_arr = angle_param_array[:, 3]
            k_theta_arr = angle_param_array[:, 4]
            nangles = len(theta0_arr)
            # Torsions
            torsion_atom1_idx_arr = torsion_param_array[:, 0].astype(int)
            torsion_atom2_idx_arr = torsion_param_array[:, 1].astype(int)
            torsion_atom3_idx_arr = torsion_param_array[:, 2].astype(int)
            torsion_atom4_idx_arr = torsion_param_array[:, 3].astype(int)
            delta0_arr = torsion_param_array[:, 4]
            k_delta_arr = torsion_param_array[:, 5]
            # Periodicity n (column 6) for k[1 + cos(n*phi - delta)];
            # arrays without the column (6 columns) use n = 1.
            if torsion_param_array.shape[1] > 6:
                n_tors_arr = np.ascontiguousarray(
                    torsion_param_array[:, 6], dtype=np.float64
                )
            else:
                n_tors_arr = np.ones(torsion_param_array.shape[0], dtype=np.float64)
            ntorsions = len(delta0_arr)
            self._param_cache_key = _param_key
            self._param_arrays = (
                bond_atom1_idx_arr, bond_atom2_idx_arr, r0_arr, k_arr,
                angle_atom1_idx_arr, angle_atom2_idx_arr, angle_atom3_idx_arr,
                theta0_arr, k_theta_arr,
                torsion_atom1_idx_arr, torsion_atom2_idx_arr,
                torsion_atom3_idx_arr, torsion_atom4_idx_arr,
                delta0_arr, k_delta_arr, n_tors_arr,
            )
        ##=#=#=# DEFINITIONS #=#=#=##
        natoms = starting_xyz.shape[0]  # number of atoms
        c_tuning = c_tuning_initial  # initialise C_tuning
        gpu_chains = max(1, int(gpu_chains))
        n_tuning_update_freq = int(n_tuning_update_freq) if n_tuning_update_freq is not None else 0
        if n_tuning_update_freq < 0:
            raise ValueError("n_tuning_update_freq must be >= 0")
        print_c_tuning_updates = bool(print_c_tuning_updates)

        def _as_backend_array(xp, arr, dtype=None):
            """Convert to a backend array (a fresh host->device copy each call).

            No cache: an earlier cache keyed on id(arr) returned stale device
            arrays whenever CPython reused the id of a freed array for a new
            array of the same shape (e.g. the per-call correction factor got the
            previous phase's target function), which corrupted chi^2 for a whole
            phase. This is called once per phase per array, so the copies cost
            nothing measurable.
            """
            xp_ndarray = getattr(xp, "ndarray", None)
            if xp_ndarray is not None and isinstance(arr, xp_ndarray):
                if dtype is None:
                    return arr
                return arr.astype(dtype, copy=False)
            return xp.asarray(arr, dtype=dtype)
        # nmodes = displacements.shape[0]  # number of displacement vectors
        # nmode_indices = len(mode_indices)
        # print((nmodes, nmode_indices))
        # modes = list(range(nmodes))  # all modes
        ## q-vector, atomic, and pre-molecular IAM contributions ##
        # print(qvector)
        qmin, qmax, qlen = qvector[0], qvector[-1], len(qvector)
        tmin, tmax, tlen = th[0], th[-1], len(th)
        pmin, pmax, plen = ph[0], ph[-1], len(ph)
        if correction_factor_q is None:
            _cfq = np.ones(qlen, dtype=np.float64)
        else:
            _cfq = np.asarray(correction_factor_q, dtype=np.float64).reshape(-1)
            if _cfq.size != qlen:
                raise ValueError(
                    f"correction_factor_q length ({_cfq.size}) must match qlen ({qlen})"
                )
        correction_factor_q = _cfq
        elastic_abi = bool(elastic_ab_initio_correction)
        if elastic_abi and ewald_mode:
            raise RuntimeError(
                "elastic_ab_initio_correction is only supported for isotropic q "
                "(disable ewald_mode)"
            )
        ##=#=#=# END DEFINITIONS #=#=#=#
        ##=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=##

        ##=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=##
        ##=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=##
        # Reuse the shifted target_function and its abs only when the very same
        # input objects (held by the cache, so their ids cannot be recycled)
        # and flags are passed again.
        _tf_objs = (target_function, atomic_total, compton, reference_iam,
                    correction_factor_q)
        _tf_key = (_tf_objs, (inelastic, pcd_mode, elastic_abi))
        _tf_prev = getattr(self, '_tf_cache_key', None)
        _tf_cached = (
            _tf_prev is not None
            and _tf_prev[1] == _tf_key[1]
            and all(a is b for a, b in zip(_tf_prev[0], _tf_objs))
        )
        if _tf_cached:
            abs_target_function = self._abs_target_function
        else:
            abs_target_function = np.abs(target_function)
        ### define qx, qy, qz for Ewald mode (CPU path)
        if ewald_mode:
            r_grid, th_grid, ph_grid = np.meshgrid(qvector, th, ph, indexing="ij")
            # Convert spherical coordinates to Cartesian coordinates
            qx = r_grid * np.sin(th_grid) * np.cos(ph_grid)
            qy = r_grid * np.sin(th_grid) * np.sin(ph_grid)
            qz = r_grid * np.cos(th_grid)
        # Shift target function to remove constant IAM terms outside the SA loop
        if _tf_cached:
            target_function = self._target_function_modified
        else:
            if elastic_abi:
                if pcd_mode:
                    pcd_offset = 100.0 * (
                        correction_factor_q * atomic_total / reference_iam - 1.0
                    )
                    target_function = target_function - pcd_offset
                else:
                    target_function = target_function - correction_factor_q * atomic_total
            else:
                if inelastic:
                    iam_offset = atomic_total + compton
                else:
                    iam_offset = atomic_total
                if pcd_mode:
                    pcd_offset = 100.0 * (iam_offset / reference_iam - 1.0)
                    target_function = target_function - pcd_offset
                else:
                    target_function = target_function - iam_offset
            self._tf_cache_key = _tf_key
            self._abs_target_function = abs_target_function
            self._target_function_modified = target_function
        ##=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=#=##
        # Ensure predicted_start has the right shape/type (avoid int sentinel inside njit)
        if isinstance(predicted_start, (int, float)) and predicted_start == 0:
            if ewald_mode:
                predicted_start = np.zeros((qlen, tlen, plen), dtype=np.float64)
            else:
                predicted_start = np.zeros(qlen, dtype=np.float64)

        @njit(nogil=True, fastmath=False)  # numba decorator to compile to machine code
        def run_annealing(nsteps):

            ##=#=#=# INITIATE LOOP VARIABLES #=#=#=#=#
            xyz = starting_xyz.copy()
            xyz_trial = np.empty_like(xyz)
            xyz_best = xyz.copy()
            f_best, f_xray_best = f_start, f_xray_start  # initialise on restart
            predicted_best = predicted_start.copy()  # initialise on restart
            f = 1e9  # high initial value so 1st step will be accepted
            c = 0  # count accepted steps
            c_tuning_local = c_tuning_initial
            mdisp = displacements
            n_mode_indices = len(mode_indices)
            (
                total_bonding_contrib,
                total_angular_contrib,
                total_torsional_contrib,
                total_xray_contrib,
            ) = (0, 0, 0, 0)
            # Windowed accumulators used to periodically retune c_tuning.
            win_bonding, win_angular, win_torsional, win_xray = (0.0, 0.0, 0.0, 0.0)
            ##=#=#=# END INITIATE LOOP VARIABLES #=#=#
            # Pre-compute inverse nsteps and constants to avoid division in loop
            inv_nsteps = 1.0 / nsteps
            HALF = 0.5
            # Reuse buffers to avoid per-step allocations
            summed_displacement = np.zeros((natoms, 3), dtype=np.float64)
            if ewald_mode:
                # 3D scattering in Ewald mode (q, theta, phi)
                molecular = np.zeros((qlen, tlen, plen), dtype=np.float64)
                predicted_function_ = np.empty((qlen, tlen, plen), dtype=np.float64)
            else:
                molecular = np.zeros(qlen, dtype=np.float64)
                iam = np.empty(qlen, dtype=np.float64)
                predicted_function_ = np.empty(qlen, dtype=np.float64)

            for i in range(nsteps):

                ##=#=#=#=# TEMPERATURE #=#=#=#=#=#=#=#=##
                tmp = 1.0 - i * inv_nsteps  # this is prop. to how far the molecule moves
                temp = starting_temp * tmp  # this is the probability of going uphill
                ##=#=#=# END TEMPERATURE #=#=#=#=#=#=#=##

                ##=#=#=# DISPLACE XYZ RANDOMLY ALONG ALL DISPLACEMENT VECTORS #=#=#=##
                # this is faster in numba than the vectorised version...
                # numba likes loops (not vectors apparently)
                summed_displacement[:, :] = 0.0
                for mi in range(n_mode_indices):
                    n = mode_indices[mi]
                    scale = step_size_array[n] * tmp * (2.0 * np.random.random() - 1.0)
                    # manual fused multiply-add into buffer
                    for a in range(natoms):
                        summed_displacement[a, 0] += mdisp[n, a, 0] * scale
                        summed_displacement[a, 1] += mdisp[n, a, 1] * scale
                        summed_displacement[a, 2] += mdisp[n, a, 2] * scale
                for a in range(natoms):
                    xyz_trial[a, 0] = xyz[a, 0] + summed_displacement[a, 0]
                    xyz_trial[a, 1] = xyz[a, 1] + summed_displacement[a, 1]
                    xyz_trial[a, 2] = xyz[a, 2] + summed_displacement[a, 2]
                ##=#=#=# END DISPLACE XYZ RANDOMLY ALONG ALL DISPLACEMENT VECTORS #=#=#=##

                ##=#=#=# TEMPERATURE ACCEPTANCE CRITERIA #=#=#=##
                if temp > np.random.random():
                    c += 1  # count acceptances
                    xyz, xyz_trial = xyz_trial, xyz  # accept trial (swap buffers)
                    continue  # go to next step in for loop
                ##=#=#=# END TEMPERATURE ACCEPTANCE CRITERIA #=#=#=##

                ##=#=#=# IAM CALCULATION #=#=#=##
                if (
                    ewald_mode
                ):  # x-ray signal in Ewald sphere, q = (q_radial, q_theta, q_phi)
                    # molecular
                    molecular[:, :, :] = 0.0  # total molecular factor
                    k = 0  # begin counter
                    for n in range(natoms - 1):
                        for m in range(n + 1, natoms):  # j > i
                            fnm = pre_molecular[k, :, :, :]
                            k += 1  # count iterations
                            xnm = xyz_trial[n, 0] - xyz_trial[m, 0]
                            ynm = xyz_trial[n, 1] - xyz_trial[m, 1]
                            znm = xyz_trial[n, 2] - xyz_trial[m, 2]
                            molecular += (
                                2 * fnm * np.cos((qx * xnm + qy * ynm + qz * znm))
                            )
                    ### end ewald_mode
                else:  # assumed to be isotropic 1D signal
                    molecular[:] = 0.0  # total molecular factor
                    k = 0
                    for ii in range(natoms):
                        for jj in range(ii + 1, natoms):  # j > i
                            # Manual distance calculation (faster than LA.norm in numba)
                            dx = xyz_trial[ii, 0] - xyz_trial[jj, 0]
                            dy = xyz_trial[ii, 1] - xyz_trial[jj, 1]
                            dz = xyz_trial[ii, 2] - xyz_trial[jj, 2]
                            r = np.sqrt(dx * dx + dy * dy + dz * dz)
                            for qi in range(qlen):
                                qd = qvector[qi] * r
                                # Stable sin(qd)/qd evaluation (limit is 1 at qd -> 0)
                                if qd == 0.0:
                                    sinc = 1.0
                                else:
                                    sinc = np.sin(qd) / qd
                                molecular[qi] += (
                                    2.0
                                    * pre_molecular[k, qi]
                                    * sinc
                                )
                            k += 1
                    for qi in range(qlen):
                        iam[qi] = molecular[qi]
                ##=#=#=# END IAM CALCULATION #=#=#=##

                ##=#=#=# PCD & DSIGNAL CALCULATIONS #=#=#=##
                if pcd_mode:
                    if ewald_mode:
                        # PCD mode currently only implemented for isotropic q.
                        # (PCD depends on a 1D reference I_ref(q) baseline.)
                        raise ValueError("PCD mode is not supported with ewald_mode")
                    inv_qlen = 1.0 / qlen
                    sse = 0.0
                    for qi in range(qlen):
                        cq = correction_factor_q[qi]
                        # Ab-initio path: c = I_abi_total / I_elastic_IAM(ref); predict c × I_elastic.
                        if elastic_abi:
                            I_elastic = atomic_total[qi] + iam[qi]
                            I_corr = cq * I_elastic
                            PCD_full = 100.0 * (I_corr / reference_iam[qi] - 1.0)
                            pcd_atom = 100.0 * (
                                (cq * atomic_total[qi]) / reference_iam[qi] - 1.0
                            )
                        else:
                            if inelastic:
                                offset = atomic_total[qi] + compton[qi]
                            else:
                                offset = atomic_total[qi]
                            I_tot = iam[qi] + offset
                            I_corr = cq * I_tot
                            PCD_full = 100.0 * (I_corr / reference_iam[qi] - 1.0)
                            pcd_atom = 100.0 * (offset / reference_iam[qi] - 1.0)
                        # Objective compares *molecular-only* contribution because
                        # `target_function` was pre-shifted outside the SA loop.
                        pred_mol = PCD_full - pcd_atom
                        diff = pred_mol - target_function[qi]
                        sse += diff * diff
                        predicted_function_[qi] = PCD_full
                    xray_contrib = sse * inv_qlen
                else:
                    ### x-ray part of objective function
                    if ewald_mode:
                        # 3D objective over (q, theta, phi)
                        n = qlen * tlen * plen
                        inv_n = 1.0 / n
                        sse = 0.0
                        for qi in range(qlen):
                            cq = correction_factor_q[qi]
                            for tj in range(tlen):
                                for pk in range(plen):
                                    # Objective compares molecular-only contribution because
                                    # `target_function` was pre-shifted outside the SA loop.
                                    pred_mol_c = molecular[qi, tj, pk] * cq
                                    diff = pred_mol_c - target_function[qi, tj, pk]
                                    denom = abs_target_function[qi, tj, pk]
                                    sse += (diff * diff) / denom
                                    if inelastic:
                                        predicted_function_[qi, tj, pk] = (
                                            molecular[qi, tj, pk]
                                            + atomic_total[qi, tj, pk]
                                            + compton[qi, tj, pk]
                                        ) * cq
                                    else:
                                        predicted_function_[qi, tj, pk] = (
                                            molecular[qi, tj, pk]
                                            + atomic_total[qi, tj, pk]
                                        ) * cq
                        xray_contrib = sse * inv_n
                    else:
                        n = qlen
                        inv_n = 1.0 / n
                        sse = 0.0
                        for qi in range(qlen):
                            cq = correction_factor_q[qi]
                            # Objective compares *molecular-only* contribution because
                            # `target_function` was pre-shifted outside the SA loop.
                            if elastic_abi:
                                pred_mol = iam[qi]
                                pred_mol_c = cq * pred_mol
                                diff = pred_mol_c - target_function[qi]
                                sse += (diff * diff) / abs_target_function[qi]
                                predicted_function_[qi] = cq * (
                                    atomic_total[qi] + iam[qi]
                                )
                            else:
                                pred_mol = iam[qi]
                                pred_mol_c = pred_mol * cq
                                diff = pred_mol_c - target_function[qi]
                                sse += (diff * diff) / abs_target_function[qi]
                                if inelastic:
                                    predicted_function_[qi] = (
                                        pred_mol + atomic_total[qi] + compton[qi]
                                    ) * cq
                                else:
                                    predicted_function_[qi] = (
                                        pred_mol + atomic_total[qi]
                                    ) * cq
                        xray_contrib = sse * inv_n

                ### harmonic oscillator part of f
                # somehow this is faster in numba than the vectorised version
                # New method: read from bond_param_array (OpenMM params)
                bonding_contrib = 0.0
                if bonds_bool:
                    for i_bond in range(nbonds):
                        # Manual distance calculation (faster than LA.norm in numba)
                        idx1 = bond_atom1_idx_arr[i_bond]
                        idx2 = bond_atom2_idx_arr[i_bond]
                        dx = xyz_trial[idx1, 0] - xyz_trial[idx2, 0]
                        dy = xyz_trial[idx1, 1] - xyz_trial[idx2, 1]
                        dz = xyz_trial[idx1, 2] - xyz_trial[idx2, 2]
                        r = np.sqrt(dx * dx + dy * dy + dz * dz)
                        bonding_contrib += k_arr[i_bond] * HALF * (r - r0_arr[i_bond]) ** 2

                angular_contrib = 0.0
                if angles_bool:
                    for i_ang in range(nangles):
                        """Return angle ABC (at B) given three positions A, B, C."""
                        """Faster to not call outside function. And works better with numba."""
                        # Direct indexing to avoid repeated slicing
                        idx1 = angle_atom1_idx_arr[i_ang]
                        idx2 = angle_atom2_idx_arr[i_ang]
                        idx3 = angle_atom3_idx_arr[i_ang]
                        BA_x = xyz_trial[idx1, 0] - xyz_trial[idx2, 0]
                        BA_y = xyz_trial[idx1, 1] - xyz_trial[idx2, 1]
                        BA_z = xyz_trial[idx1, 2] - xyz_trial[idx2, 2]
                        BC_x = xyz_trial[idx3, 0] - xyz_trial[idx2, 0]
                        BC_y = xyz_trial[idx3, 1] - xyz_trial[idx2, 1]
                        BC_z = xyz_trial[idx3, 2] - xyz_trial[idx2, 2]
                        norm_BA = np.sqrt(BA_x * BA_x + BA_y * BA_y + BA_z * BA_z)
                        norm_BC = np.sqrt(BC_x * BC_x + BC_y * BC_y + BC_z * BC_z)
                        inv_norm_BA_BC = 1.0 / (norm_BA * norm_BC)
                        cos_theta = (BA_x * BC_x + BA_y * BC_y + BA_z * BC_z) * inv_norm_BA_BC
                        cos_theta = min(
                            1.0, max(-1.0, cos_theta)
                        )  # stops cosine being out of range [-1, 1] due to slight numerical flucuations
                        theta = np.arccos(cos_theta)

                        angular_contrib += (
                            k_theta_arr[i_ang] * HALF * (theta - theta0_arr[i_ang]) ** 2
                        )

                torsion_contrib = 0.0
                if torsions_bool:
                    for i_tors in range(ntorsions):
                        # calculate the dihedrals
                        idx1 = torsion_atom1_idx_arr[i_tors]
                        idx2 = torsion_atom2_idx_arr[i_tors]
                        idx3 = torsion_atom3_idx_arr[i_tors]
                        idx4 = torsion_atom4_idx_arr[i_tors]
                        # Direct indexing instead of slicing
                        p0 = xyz_trial[idx1, :]
                        p1 = xyz_trial[idx2, :]
                        p2 = xyz_trial[idx3, :]
                        p3 = xyz_trial[idx4, :]

                        b0 = -1.0 * (p1 - p0)
                        b1 = p2 - p1
                        b2 = p3 - p2

                        # normalize b1 so that it does not influence magnitude of vector
                        # projections that come next
                        # Manual norm calculation (faster than np.linalg.norm in numba)
                        b1_norm = np.sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2])
                        b1 /= b1_norm

                        # vector projections
                        # v = projection of b0 onto plane perpendicular to b1
                        #   = b0 minus component that aligns with b1
                        # w = projection of b2 onto plane perpendicular to b1
                        #   = b2 minus component that aligns with b1
                        v = b0 - np.dot(b0, b1) * b1
                        w = b2 - np.dot(b2, b1) * b1

                        # angle between v and w in a plane is the torsion angle
                        # v and w may not be normalized but that's fine since tan is y/x
                        x = np.dot(v, w)
                        y = np.dot(np.cross(b1, v), w)
                        torsion = np.arctan2(y, x)

                        torsion_contrib += k_delta_arr[i_tors] * (
                            1 + np.cos(n_tors_arr[i_tors] * torsion - delta0_arr[i_tors])
                        )

                ### combine x-ray and bonding, angular contributions
                f_ = xray_contrib + c_tuning_local * (
                    bonding_contrib + angular_contrib + torsion_contrib
                )
                ##=#=#=# END PCD & DSIGNAL CALCULATIONS #=#=#=##

                ##=#=#=# ACCEPTANCE CRITERIA #=#=#=##
                # Use multiplication instead of division (faster)
                if f_ < f * 0.999:
                    c += 1  # count acceptances
                    f = f_
                    xyz, xyz_trial = xyz_trial, xyz  # accept trial (swap buffers)
                    if f < f_best:
                        # store values corresponding to f_best
                        f_best = f
                        xyz_best[:, :] = xyz[:, :]
                        predicted_best = predicted_function_.copy()
                        f_xray_best = xray_contrib
                    total_bonding_contrib += c_tuning_local * bonding_contrib
                    total_angular_contrib += c_tuning_local * angular_contrib
                    total_torsional_contrib += c_tuning_local * torsion_contrib
                    total_xray_contrib += xray_contrib
                    # Windowed sums for periodic retuning.
                    win_bonding += c_tuning_local * bonding_contrib
                    win_angular += c_tuning_local * angular_contrib
                    win_torsional += c_tuning_local * torsion_contrib
                    win_xray += xray_contrib
                ##=#=#=# END ACCEPTANCE CRITERIA #=#=#=##

                # Periodically retune c_tuning using accepted-step contribution ratios.
                if n_tuning_update_freq > 0 and ((i + 1) % n_tuning_update_freq == 0):
                    priors_w = win_bonding + win_angular + win_torsional
                    total_w = win_xray + priors_w
                    if total_w > 0.0 and priors_w > 0.0:
                        denom = 1.0 - (win_xray / total_w)
                        if denom != 0.0:
                            c_tuning_local = (1.0 - tuning_ratio_target) * c_tuning_local / denom
                            if print_c_tuning_updates:
                                print("c_tuning_update step", i + 1, "c_tuning", c_tuning_local)
                    win_bonding, win_angular, win_torsional, win_xray = (0.0, 0.0, 0.0, 0.0)
            # print ratio of contributions to f
            priors_contrib = (
                total_bonding_contrib + total_angular_contrib + total_torsional_contrib
            )
            total_contrib = total_xray_contrib + priors_contrib
            if total_contrib > 0 and priors_contrib > 0:
                xray_ratio = total_xray_contrib / total_contrib
                bonding_ratio = total_bonding_contrib / total_contrib
                angular_ratio = total_angular_contrib / total_contrib
                torsional_ratio = total_torsional_contrib / total_contrib
                # For backward compatibility: if we are not doing in-loop retuning,
                # compute the end-of-run adjustment; otherwise return the current c_tuning.
                if n_tuning_update_freq > 0:
                    c_tuning_adjusted = c_tuning_local
                else:
                    c_tuning_adjusted = (
                        (1 - tuning_ratio_target)
                        * c_tuning_local
                        / (1 - total_xray_contrib / total_contrib)
                    )
            else:
                (
                    xray_ratio,
                    bonding_ratio,
                    angular_ratio,
                    torsional_ratio,
                    c_tuning_adjusted,
                ) = (0, 0, 0, 0, 0)
            return (
                f_best,
                f_xray_best,
                predicted_best,
                xyz_best,
                xray_ratio,
                bonding_ratio,
                angular_ratio,
                torsional_ratio,
                c,
                c_tuning_adjusted,
            )

        ### END run_annealing() function ###

        def run_annealing_gpu_batched(nsteps, xp, n_chains):
            """
            Run multiple independent SA chains in parallel on GPU and
            return the best chain outcome.
            """
            prep_start = default_timer()
            # One c_tuning per chain. A shared scalar retuned from the *sum* of
            # all-chain windows lets closed, low-MM chains inflate c_tuning and
            # trap every chain (CPU is one chain, so it never sees this).
            c_tuning_local = xp.full(
                n_chains, float(c_tuning_initial), dtype=xp.float64
            )
            # Backend arrays with chain dimension
            if (
                gpu_starting_xyz_batch is not None
                and gpu_starting_xyz_batch.ndim == 3
                and gpu_starting_xyz_batch.shape[0] == n_chains
            ):
                print(
                    f"[GPU] Loading per-chain starting coordinates onto device "
                    f"(batch shape {tuple(gpu_starting_xyz_batch.shape)}); "
                    f"each chain continues from its own start geometry."
                )
                if gpu_per_chain_pool_picks is not None:
                    if len(gpu_per_chain_pool_picks) != n_chains:
                        print(
                            f"[GPU] WARNING: pool pick list length "
                            f"{len(gpu_per_chain_pool_picks)} != n_chains {n_chains}"
                        )
                    else:
                        for chain_idx, path in enumerate(gpu_per_chain_pool_picks):
                            print(
                                f"[GPU]   chain {chain_idx:4d} device init <= {path}"
                            )
                xyz = xp.asarray(gpu_starting_xyz_batch, dtype=xp.float64)
            else:
                xyz = xp.repeat(
                    xp.asarray(starting_xyz, dtype=xp.float64)[xp.newaxis, :, :],
                    n_chains,
                    axis=0,
                )
            xyz_trial = xp.empty_like(xyz)
            xyz_best = xyz.copy()

            predicted_start_xp = xp.asarray(predicted_start, dtype=xp.float64)
            if predicted_start_xp.ndim == 1:
                predicted_best = xp.repeat(
                    predicted_start_xp[xp.newaxis, :], n_chains, axis=0
                )
            elif predicted_start_xp.ndim == 2 and predicted_start_xp.shape[0] == n_chains:
                predicted_best = predicted_start_xp.copy()
            else:
                predicted_best = xp.repeat(
                    predicted_start_xp.reshape(1, -1), n_chains, axis=0
                )

            def _broadcast_chain_values(value, name: str):
                """Scalar or length-n_chains vector -> shape (n_chains,) on backend."""
                arr = xp.asarray(value, dtype=xp.float64)
                if arr.ndim == 0:
                    return xp.full(n_chains, float(to_numpy(arr, xp)), dtype=xp.float64)
                arr = arr.reshape(-1)
                if int(arr.shape[0]) != n_chains:
                    raise ValueError(
                        f"{name} must be scalar or length {n_chains}, "
                        f"got shape {tuple(xp.asarray(value).shape)}"
                    )
                return arr.copy()

            f_best = _broadcast_chain_values(f_start, "f_start")
            f_xray_best = _broadcast_chain_values(f_xray_start, "f_xray_start")
            f = xp.full(n_chains, 1e9, dtype=xp.float64)
            c = 0

            n_mode_indices = len(mode_indices)
            mdisp = _as_backend_array(xp, displacements, xp.float64)
            step_size_xp = _as_backend_array(xp, step_size_array, xp.float64)
            qvector_xp = _as_backend_array(xp, qvector, xp.float64)
            correction_factor_xp = _as_backend_array(
                xp, correction_factor_q, xp.float64
            )
            target_function_xp = _as_backend_array(xp, target_function, xp.float64)
            reference_iam_xp = _as_backend_array(xp, reference_iam, xp.float64)
            abs_target_function_xp = _as_backend_array(xp, abs_target_function, xp.float64)
            atomic_total_xp = _as_backend_array(xp, atomic_total, xp.float64)
            compton_xp = _as_backend_array(xp, compton, xp.float64)
            pre_molecular_xp = _as_backend_array(xp, pre_molecular, xp.float64)

            # Constraints arrays – keep on GPU for fancy indexing;
            # torsion indices stay numpy for scalar loop access.
            bond_atom1_idx = _as_backend_array(xp, bond_atom1_idx_arr, xp.int64)
            bond_atom2_idx = _as_backend_array(xp, bond_atom2_idx_arr, xp.int64)
            angle_atom1_idx = _as_backend_array(xp, angle_atom1_idx_arr, xp.int64)
            angle_atom2_idx = _as_backend_array(xp, angle_atom2_idx_arr, xp.int64)
            angle_atom3_idx = _as_backend_array(xp, angle_atom3_idx_arr, xp.int64)
            torsion_atom1_idx = torsion_atom1_idx_arr
            torsion_atom2_idx = torsion_atom2_idx_arr
            torsion_atom3_idx = torsion_atom3_idx_arr
            torsion_atom4_idx = torsion_atom4_idx_arr
            r0_xp = _as_backend_array(xp, r0_arr, xp.float64)
            k_xp = _as_backend_array(xp, k_arr, xp.float64)
            theta0_xp = _as_backend_array(xp, theta0_arr, xp.float64)
            k_theta_xp = _as_backend_array(xp, k_theta_arr, xp.float64)
            delta0_xp = _as_backend_array(xp, delta0_arr, xp.float64)
            k_delta_xp = _as_backend_array(xp, k_delta_arr, xp.float64)
            n_tors_xp = _as_backend_array(xp, n_tors_arr, xp.float64)

            inv_nsteps = 1.0 / nsteps
            inv_qlen = 1.0 / qlen
            HALF = 0.5

            # Batched path currently supports isotropic mode only.
            if ewald_mode:
                raise NotImplementedError(
                    "gpu_chains > 1 is not implemented for ewald_mode yet."
                )

            # Pre-compute pair indices for vectorized IAM
            pair_i_np, pair_j_np = np.triu_indices(natoms, k=1)
            pair_i_xp = xp.asarray(pair_i_np)
            pair_j_xp = xp.asarray(pair_j_np)

            # Pre-extract mode data for vectorized displacement (single matmul)
            mode_indices_xp = xp.asarray(np.asarray(mode_indices))
            mode_disps_xp = mdisp[mode_indices_xp]
            mode_disps_flat = mode_disps_xp.reshape(n_mode_indices, -1)
            mode_steps_xp = step_size_xp[mode_indices_xp]

            # Torsion indices on GPU for vectorized dihedral calc
            if torsions_bool and ntorsions > 0:
                torsion_a1_xp = _as_backend_array(xp, torsion_atom1_idx_arr, xp.int64)
                torsion_a2_xp = _as_backend_array(xp, torsion_atom2_idx_arr, xp.int64)
                torsion_a3_xp = _as_backend_array(xp, torsion_atom3_idx_arr, xp.int64)
                torsion_a4_xp = _as_backend_array(xp, torsion_atom4_idx_arr, xp.int64)

            # GPU accumulators – no per-step GPU→CPU sync
            c_xp = xp.zeros(n_chains, dtype=xp.int64)
            total_bonding_xp = xp.zeros(n_chains, dtype=xp.float64)
            total_angular_xp = xp.zeros(n_chains, dtype=xp.float64)
            total_torsional_xp = xp.zeros(n_chains, dtype=xp.float64)
            total_xray_xp = xp.zeros(n_chains, dtype=xp.float64)
            # Windowed accumulators for periodic per-chain retuning.
            win_bonding_xp = xp.zeros(n_chains, dtype=xp.float64)
            win_angular_xp = xp.zeros(n_chains, dtype=xp.float64)
            win_torsional_xp = xp.zeros(n_chains, dtype=xp.float64)
            win_xray_xp = xp.zeros(n_chains, dtype=xp.float64)

            if pcd_mode:
                if elastic_ab_initio_correction:
                    _cf_grid = correction_factor_xp[xp.newaxis, :]
                    _pcd_offset_correction = 100.0 * (
                        _cf_grid * atomic_total_xp[xp.newaxis, :]
                        / reference_iam_xp[xp.newaxis, :]
                        - 1.0
                    )
                else:
                    if inelastic:
                        _pcd_offset = atomic_total_xp + compton_xp
                    else:
                        _pcd_offset = atomic_total_xp
                    _pcd_offset_correction = 100.0 * (
                        _pcd_offset[xp.newaxis, :]
                        / reference_iam_xp[xp.newaxis, :]
                        - 1.0
                    )
            else:
                if not elastic_ab_initio_correction:
                    if inelastic:
                        _iam_offset = (
                            atomic_total_xp[xp.newaxis, :]
                            + compton_xp[xp.newaxis, :]
                        )
                    else:
                        _iam_offset = atomic_total_xp[xp.newaxis, :]

            prep_time_s = default_timer() - prep_start
            loop_start = default_timer()
            for i in range(nsteps):
                tmp = 1.0 - i * inv_nsteps
                temp = starting_temp * tmp

                # Vectorised displacement (one matmul replaces mode loop)
                rand = 2.0 * xp.random.random((n_chains, n_mode_indices)) - 1.0
                scales = mode_steps_xp[xp.newaxis, :] * tmp * rand
                summed_displacement = (scales @ mode_disps_flat).reshape(
                    n_chains, natoms, 3
                )
                xyz_trial = xyz + summed_displacement

                # Temperature acceptance – no GPU→CPU sync
                temp_accept = temp > xp.random.random(n_chains)
                xyz = xp.where(
                    temp_accept[:, xp.newaxis, xp.newaxis], xyz_trial, xyz
                )
                c_xp += temp_accept.astype(xp.int64)

                # Vectorised IAM (all atom pairs in one batch)
                dx = xyz_trial[:, pair_i_xp, 0] - xyz_trial[:, pair_j_xp, 0]
                dy = xyz_trial[:, pair_i_xp, 1] - xyz_trial[:, pair_j_xp, 1]
                dz = xyz_trial[:, pair_i_xp, 2] - xyz_trial[:, pair_j_xp, 2]
                r_pairs = xp.sqrt(dx * dx + dy * dy + dz * dz)
                qd = r_pairs[:, :, xp.newaxis] * qvector_xp[xp.newaxis, xp.newaxis, :]
                # Stable sin(qd)/qd: never divide by zero (CuPy where still evaluates both arms)
                qd_safe = xp.where(qd == 0.0, 1.0, qd)
                sinc = xp.sin(qd) / qd_safe
                sinc = xp.where(qd == 0.0, 1.0, sinc)
                iam = xp.sum(
                    2.0 * pre_molecular_xp[xp.newaxis, :, :] * sinc,
                    axis=1,
                )

                # Objective function (PCD or IAM)
                if pcd_mode:
                    if elastic_ab_initio_correction:
                        I_elastic = iam + atomic_total_xp[xp.newaxis, :]
                        I_corr = I_elastic * correction_factor_xp[xp.newaxis, :]
                    else:
                        I_tot = iam + _pcd_offset[xp.newaxis, :]
                        I_corr = I_tot * correction_factor_xp[xp.newaxis, :]
                    PCD_full = 100.0 * (
                        I_corr / reference_iam_xp[xp.newaxis, :] - 1.0
                    )
                    pred_mol = PCD_full - _pcd_offset_correction
                    diff = pred_mol - target_function_xp[xp.newaxis, :]
                    sse = xp.sum(diff * diff, axis=1)
                    predicted_function_ = PCD_full
                    xray_contrib = sse * inv_qlen
                else:
                    pred_mol_c = iam * correction_factor_xp[xp.newaxis, :]
                    diff = pred_mol_c - target_function_xp[xp.newaxis, :]
                    sse = xp.sum(
                        (diff * diff) / abs_target_function_xp[xp.newaxis, :], axis=1
                    )
                    if elastic_ab_initio_correction:
                        predicted_function_ = (
                            iam + atomic_total_xp[xp.newaxis, :]
                        ) * correction_factor_xp[xp.newaxis, :]
                    else:
                        predicted_function_ = (
                            iam + _iam_offset
                        ) * correction_factor_xp[xp.newaxis, :]
                    xray_contrib = sse * inv_qlen

                bonding_contrib = xp.zeros(n_chains, dtype=xp.float64)
                if bonds_bool and nbonds > 0:
                    vec = (
                        xyz_trial[:, bond_atom1_idx, :]
                        - xyz_trial[:, bond_atom2_idx, :]
                    )
                    r_b = xp.sqrt(xp.sum(vec * vec, axis=2))
                    bonding_contrib = xp.sum(
                        k_xp[xp.newaxis, :] * HALF * (r_b - r0_xp[xp.newaxis, :]) ** 2,
                        axis=1,
                    )

                angular_contrib = xp.zeros(n_chains, dtype=xp.float64)
                if angles_bool and nangles > 0:
                    ba = (
                        xyz_trial[:, angle_atom1_idx, :]
                        - xyz_trial[:, angle_atom2_idx, :]
                    )
                    bc = (
                        xyz_trial[:, angle_atom3_idx, :]
                        - xyz_trial[:, angle_atom2_idx, :]
                    )
                    norm_ba = xp.sqrt(xp.sum(ba * ba, axis=2))
                    norm_bc = xp.sqrt(xp.sum(bc * bc, axis=2))
                    cos_theta = xp.sum(ba * bc, axis=2) / (norm_ba * norm_bc)
                    cos_theta = xp.clip(cos_theta, -1.0, 1.0)
                    theta = xp.arccos(cos_theta)
                    angular_contrib = xp.sum(
                        k_theta_xp[xp.newaxis, :]
                        * HALF
                        * (theta - theta0_xp[xp.newaxis, :]) ** 2,
                        axis=1,
                    )

                # Vectorised torsion (all dihedrals in one batch)
                torsion_contrib = xp.zeros(n_chains, dtype=xp.float64)
                if torsions_bool and ntorsions > 0:
                    t_p0 = xyz_trial[:, torsion_a1_xp, :]
                    t_p1 = xyz_trial[:, torsion_a2_xp, :]
                    t_p2 = xyz_trial[:, torsion_a3_xp, :]
                    t_p3 = xyz_trial[:, torsion_a4_xp, :]
                    b0 = t_p0 - t_p1
                    b1 = t_p2 - t_p1
                    b2 = t_p3 - t_p2
                    b1_norm = xp.sqrt(xp.sum(b1 * b1, axis=2, keepdims=True))
                    b1 = b1 / b1_norm
                    v = b0 - xp.sum(b0 * b1, axis=2, keepdims=True) * b1
                    w = b2 - xp.sum(b2 * b1, axis=2, keepdims=True) * b1
                    x_t = xp.sum(v * w, axis=2)
                    y_t = xp.sum(xp.cross(b1, v) * w, axis=2)
                    torsion_angles = xp.arctan2(y_t, x_t)
                    torsion_contrib = xp.sum(
                        k_delta_xp[xp.newaxis, :]
                        * (
                            1
                            + xp.cos(
                                n_tors_xp[xp.newaxis, :] * torsion_angles
                                - delta0_xp[xp.newaxis, :]
                            )
                        ),
                        axis=1,
                    )

                f_ = xray_contrib + c_tuning_local * (
                    bonding_contrib + angular_contrib + torsion_contrib
                )
                improve = xp.logical_and(~temp_accept, f_ < f * 0.999)
                improve_f = improve.astype(xp.float64)
                c_xp += improve.astype(xp.int64)
                f = xp.where(improve, f_, f)
                xyz = xp.where(
                    improve[:, xp.newaxis, xp.newaxis], xyz_trial, xyz
                )

                # Beat the carried χ², not total f. Total f lets a closed
                # low-MM basin lock xyz_best; χ² lets a better fit replace it.
                is_new_best = xp.logical_and(improve, xray_contrib < f_xray_best)
                f_best = xp.where(is_new_best, f, f_best)
                f_xray_best = xp.where(is_new_best, xray_contrib, f_xray_best)
                xyz_best = xp.where(
                    is_new_best[:, xp.newaxis, xp.newaxis], xyz, xyz_best
                )
                predicted_best = xp.where(
                    is_new_best[:, xp.newaxis],
                    predicted_function_,
                    predicted_best,
                )

                total_bonding_xp += c_tuning_local * bonding_contrib * improve_f
                total_angular_xp += c_tuning_local * angular_contrib * improve_f
                total_torsional_xp += c_tuning_local * torsion_contrib * improve_f
                total_xray_xp += xray_contrib * improve_f

                win_bonding_xp += c_tuning_local * bonding_contrib * improve_f
                win_angular_xp += c_tuning_local * angular_contrib * improve_f
                win_torsional_xp += c_tuning_local * torsion_contrib * improve_f
                win_xray_xp += xray_contrib * improve_f

                # Periodic per-chain retuning (stays on device).
                if n_tuning_update_freq > 0 and ((i + 1) % n_tuning_update_freq == 0):
                    priors_w = win_bonding_xp + win_angular_xp + win_torsional_xp
                    total_w = win_xray_xp + priors_w
                    safe_total = xp.where(total_w > 0.0, total_w, 1.0)
                    denom = 1.0 - (win_xray_xp / safe_total)
                    safe_denom = xp.where(denom != 0.0, denom, 1.0)
                    c_new = (
                        (1.0 - tuning_ratio_target) * c_tuning_local / safe_denom
                    )
                    retune = (total_w > 0.0) & (priors_w > 0.0) & (denom != 0.0)
                    c_tuning_local = xp.where(retune, c_new, c_tuning_local)
                    win_bonding_xp *= 0.0
                    win_angular_xp *= 0.0
                    win_torsional_xp *= 0.0
                    win_xray_xp *= 0.0

            # Reduce GPU accumulators to host scalars (single sync)
            c = int(to_numpy(xp.sum(c_xp), xp))
            total_bonding_contrib = float(to_numpy(xp.sum(total_bonding_xp), xp))
            total_angular_contrib = float(to_numpy(xp.sum(total_angular_xp), xp))
            total_torsional_contrib = float(to_numpy(xp.sum(total_torsional_xp), xp))
            total_xray_contrib = float(to_numpy(xp.sum(total_xray_xp), xp))

            priors_contrib = (
                total_bonding_contrib + total_angular_contrib + total_torsional_contrib
            )
            total_contrib = total_xray_contrib + priors_contrib
            if total_contrib > 0 and priors_contrib > 0:
                xray_ratio = total_xray_contrib / total_contrib
                bonding_ratio = total_bonding_contrib / total_contrib
                angular_ratio = total_angular_contrib / total_contrib
                torsional_ratio = total_torsional_contrib / total_contrib
            else:
                xray_ratio = bonding_ratio = angular_ratio = torsional_ratio = 0.0

            # Report the chain with the best χ², not the best total f.
            # Total f includes MM; a closed low-MM chain can beat an open good
            # fit and become the GPU result while CPU (one chain) keeps the fit.
            best_chain_idx = int(to_numpy(xp.argmin(f_xray_best), xp))
            f_best_scalar = float(to_numpy(f_best[best_chain_idx], xp))
            f_xray_best_scalar = float(to_numpy(f_xray_best[best_chain_idx], xp))
            c_best = float(to_numpy(c_tuning_local[best_chain_idx], xp))
            if total_contrib > 0 and priors_contrib > 0:
                if n_tuning_update_freq > 0:
                    c_tuning_adjusted = c_best
                else:
                    c_tuning_adjusted = (
                        (1 - tuning_ratio_target)
                        * c_best
                        / (1 - total_xray_contrib / total_contrib)
                    )
            else:
                c_tuning_adjusted = 0.0
            predicted_best_chain = predicted_best[best_chain_idx]
            xyz_best_chain = xyz_best[best_chain_idx]
            loop_time_s = default_timer() - loop_start
            # #region agent log
            try:
                import json as _json
                import os as _os
                from time import time as _time
                _fx = np.asarray(to_numpy(f_xray_best, xp), dtype=np.float64)
                _ct = np.asarray(to_numpy(c_tuning_local, xp), dtype=np.float64)
                _xyzb = np.asarray(to_numpy(xyz_best, xp), dtype=np.float64)
                _c16 = None
                if _xyzb.ndim == 3 and _xyzb.shape[1] > 5:
                    _c16 = np.linalg.norm(_xyzb[:, 0, :] - _xyzb[:, 5, :], axis=1)
                _logp = _os.path.join(
                    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                    "debug-3d2523.log",
                )
                with open(_logp, "a", encoding="utf-8") as _lf:
                    _lf.write(_json.dumps({
                        "sessionId": "3d2523",
                        "hypothesisId": "D",
                        "location": "sa.py:gpu_phase_end",
                        "message": "GPU batched phase c_tuning and chi2",
                        "data": {
                            "n_chains": int(n_chains),
                            "nsteps": int(nsteps),
                            "starting_temp": float(starting_temp),
                            "n_tuning_update_freq": int(n_tuning_update_freq),
                            "c_tuning_initial": float(c_tuning_initial),
                            "c_min": float(np.min(_ct)),
                            "c_median": float(np.median(_ct)),
                            "c_max": float(np.max(_ct)),
                            "c_best_chain": float(c_best),
                            "best_chain_idx": int(best_chain_idx),
                            "fx_min": float(np.min(_fx)),
                            "fx_median": float(np.median(_fx)),
                            "fx_max": float(np.max(_fx)),
                            "c16_min": None if _c16 is None else float(np.min(_c16)),
                            "c16_median": None if _c16 is None else float(np.median(_c16)),
                            "c16_max": None if _c16 is None else float(np.max(_c16)),
                            "c16_best": None if _c16 is None else float(_c16[best_chain_idx]),
                        },
                        "timestamp": int(_time() * 1000),
                    }) + "\n")
            except Exception:
                pass
            # #endregion

            return (
                f_best_scalar,
                f_xray_best_scalar,
                predicted_best_chain,
                xyz_best_chain,
                xray_ratio,
                bonding_ratio,
                angular_ratio,
                torsional_ratio,
                c,
                c_tuning_adjusted,
                f_best,
                f_xray_best,
                predicted_best,
                xyz_best,
                best_chain_idx,
                prep_time_s,
                loop_time_s,
            )

        ### Call the run_annealing() function...
        start = default_timer()
        backend_name = str(backend).lower().strip()
        if backend_name == "cpu":
            (
                f_best,
                f_xray_best,
                predicted_best,
                xyz_best,
                xray_ratio,
                bonding_ratio,
                angular_ratio,
                torsional_ratio,
                c,
                c_tuning_adjusted,
            ) = run_annealing(nsteps)
        else:
            backend_info = get_backend(backend_name, emulate=gpu_emulation)
            gpu_d2h_time_s = 0.0
            if gpu_chains > 1:
                print(
                    f"[GPU] Multi-chain mode enabled: launching {gpu_chains} chains "
                    f"(nsteps={nsteps}, backend={backend_name})"
                )
                
            (
                f_best,
                f_xray_best,
                predicted_best,
                xyz_best,
                xray_ratio,
                bonding_ratio,
                angular_ratio,
                torsional_ratio,
                c,
                c_tuning_adjusted,
                f_best_all,
                f_xray_best_all,
                predicted_best_all,
                xyz_best_all,
                best_chain_idx,
                prep_time_s,
                loop_time_s,
            ) = run_annealing_gpu_batched(nsteps, backend_info.xp, gpu_chains)
            if gpu_chains > 1:
                if keep_on_device:
                    self.last_chain_results = {
                        "f_best_all": f_best_all,
                        "f_xray_best_all": f_xray_best_all,
                        "predicted_best_all": predicted_best_all,
                        "xyz_best_all": xyz_best_all,
                        "best_chain_idx": int(best_chain_idx),
                    }
                else:
                    self.last_chain_results = {
                        "f_best_all": to_numpy(f_best_all, backend_info.xp),
                        "f_xray_best_all": to_numpy(f_xray_best_all, backend_info.xp),
                        "predicted_best_all": to_numpy(
                            predicted_best_all, backend_info.xp
                        ),
                        "xyz_best_all": to_numpy(xyz_best_all, backend_info.xp),
                        "best_chain_idx": int(best_chain_idx),
                    }
                print(f"[GPU] All {gpu_chains} chains finished.")
            if not keep_on_device:
                d2h_start = default_timer()
                predicted_best = to_numpy(predicted_best, backend_info.xp)
                xyz_best = to_numpy(xyz_best, backend_info.xp)
                gpu_d2h_time_s = default_timer() - d2h_start
            gpu_total_time_s = float(default_timer() - start)
            print(
                "[GPU-TIMING] prep(H2D+init): "
                f"{prep_time_s:6.3f}s | compute(loop): {loop_time_s:6.3f}s | "
                f"copy-back(D2H): {gpu_d2h_time_s:6.3f}s | total: {gpu_total_time_s:6.3f}s"
            )
            if keep_on_device:
                print(
                    "[GPU-TIMING] D2H copy deferred (persistent GPU mode keeps arrays on device)."
                )
        if verbose:
            print("run_annealing() time: %3.2f s" % float(default_timer() - start))
            print("xray contrib ratio: %f" % xray_ratio)
            print("bonding contrib ratio: %f" % bonding_ratio)
            print("angular contrib ratio: %f" % angular_ratio)
            print("torsional contrib ratio: %f" % torsional_ratio)
            print("Accepted / Total steps: %i/%i" % (c, nsteps))
        # end function
        return (
            f_best,
            f_xray_best,
            predicted_best,
            xyz_best,
            c_tuning_adjusted,
        )

