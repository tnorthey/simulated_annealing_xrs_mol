"""Prior (MM) energy terms, evaluated exactly as the SA kernels in modules/sa.py do.

    V_bond    = sum_b 0.5 k_b (r_b - r0_b)^2              r in Angstrom, k in kcal/mol/A^2
    V_angle   = sum_a 0.5 k_a (theta_a - theta0_a)^2      theta in rad, k in kcal/mol/rad^2
    V_torsion = sum_t k_t [1 + cos(n_t phi_t - delta_t)]  phi in rad, k in kcal/mol

Parameter layouts match Wrapper.run_xyz_openff_mm_params:
    bonds    [i, j, r0, k]
    angles   [i, j, k, theta0, k]          (j is the central atom)
    torsions [i, j, k, l, delta, k, n]     (a 6-column array means n = 1)

Dihedrals use the SA-kernel sign convention (IUPAC, same as OpenMM and
analysis.new_dihedral).
"""

from __future__ import annotations

import numpy as np


def with_periodicity_column(torsion_param_array):
    """Return the torsion array with a periodicity column (n = 1 added if missing)."""
    arr = np.asarray(torsion_param_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 7), dtype=np.float64)
    if arr.shape[1] >= 7:
        return arr
    return np.column_stack((arr[:, :6], np.ones(arr.shape[0], dtype=np.float64)))


def torsion_periodicity(torsion_param_array):
    """Periodicity n of each torsion row (1 when the array has no n column)."""
    arr = np.asarray(torsion_param_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if arr.shape[1] > 6:
        return arr[:, 6]
    return np.ones(arr.shape[0], dtype=np.float64)


def dihedrals(xyz, idx):
    """Dihedral angles (rad) for index rows idx (M, 4); xyz is (N, 3) or (B, N, 3)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1, 4)
    p0 = xyz[..., idx[:, 0], :]
    p1 = xyz[..., idx[:, 1], :]
    p2 = xyz[..., idx[:, 2], :]
    p3 = xyz[..., idx[:, 3], :]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.arctan2(y, x)


def bond_energy(xyz, bond_param_array):
    xyz = np.asarray(xyz, dtype=np.float64)
    arr = np.asarray(bond_param_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(xyz.shape[:-2])
    i = arr[:, 0].astype(np.int64)
    j = arr[:, 1].astype(np.int64)
    r = np.linalg.norm(xyz[..., i, :] - xyz[..., j, :], axis=-1)
    return np.sum(0.5 * arr[:, 3] * (r - arr[:, 2]) ** 2, axis=-1)


def angle_energy(xyz, angle_param_array):
    xyz = np.asarray(xyz, dtype=np.float64)
    arr = np.asarray(angle_param_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(xyz.shape[:-2])
    i = arr[:, 0].astype(np.int64)
    j = arr[:, 1].astype(np.int64)
    k = arr[:, 2].astype(np.int64)
    ba = xyz[..., i, :] - xyz[..., j, :]
    bc = xyz[..., k, :] - xyz[..., j, :]
    cos_theta = np.sum(ba * bc, axis=-1) / (
        np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    )
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    return np.sum(0.5 * arr[:, 4] * (theta - arr[:, 3]) ** 2, axis=-1)


def torsion_energy(xyz, torsion_param_array):
    xyz = np.asarray(xyz, dtype=np.float64)
    arr = np.asarray(torsion_param_array, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(xyz.shape[:-2])
    phi = dihedrals(xyz, arr[:, :4].astype(np.int64))
    n = torsion_periodicity(arr)
    return np.sum(arr[:, 5] * (1.0 + np.cos(n * phi - arr[:, 4])), axis=-1)


def mm_energy_terms(xyz, bond_param_array, angle_param_array, torsion_param_array):
    """Return (V_bond, V_angle, V_torsion); floats for (N, 3), arrays for (B, N, 3)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    terms = (
        bond_energy(xyz, bond_param_array),
        angle_energy(xyz, angle_param_array),
        torsion_energy(xyz, torsion_param_array),
    )
    if xyz.ndim == 2:
        return tuple(float(t) for t in terms)
    return terms
