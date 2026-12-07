import os
import random
import shutil
import sys
import pprint
import numpy as np
from numpy import linalg as LA

try:
    # Handle the case when PySCF isn't there
    from pyscf import gto, scf

    HAVE_PYSCF = True
except ImportError:
    HAVE_PYSCF = False


# my modules
import modules.mol as mol
import modules.x as xray
import modules.sa as sa
import modules.analysis as analysis
import modules.trajectory_archive as trajectory_archive
import modules.mm_energy as mm_energy

# Optional heavy dependencies (OpenFF / sampling / PySCF wrapper)
try:
    import modules.openff_retreive_mm_params as openff_retreive_mm_params

    HAVE_OPENFF = True
except Exception:
    HAVE_OPENFF = False
    openff_retreive_mm_params = None

try:
    import modules.sample as sample_module

    HAVE_SAMPLE = True
except Exception:
    HAVE_SAMPLE = False
    sample_module = None

try:
    import modules.pyscf_wrapper as pyscf_wrapper

    HAVE_PYSCF_WRAPPER = True
except Exception:
    HAVE_PYSCF_WRAPPER = False
    pyscf_wrapper = None

# create class objects
m = mol.Xyz()
x = xray.Xray()
sa = sa.Annealing()

_MM_PARAMS = None
_PyscfW = None
_SAMPLE = None


def _mm_params():
    """Lazy singleton for OpenFF parameter retrieval."""
    global _MM_PARAMS
    if _MM_PARAMS is None:
        if not HAVE_OPENFF:
            raise ImportError("OpenFF dependencies are not available")
        _MM_PARAMS = openff_retreive_mm_params.Openff_retreive_mm_params()
    return _MM_PARAMS


def _pyscfw():
    """Lazy singleton for PySCF wrapper."""
    global _PyscfW
    if _PyscfW is None:
        if not HAVE_PYSCF_WRAPPER:
            raise ImportError("PySCF wrapper dependencies are not available")
        _PyscfW = pyscf_wrapper.Pyscf_wrapper()
    return _PyscfW


def _sample():
    """Lazy singleton for sampling utilities."""
    global _SAMPLE
    if _SAMPLE is None:
        if not HAVE_SAMPLE:
            raise ImportError("Sampling dependencies are not available")
        _SAMPLE = sample_module.Sample()
    return _SAMPLE


_COVALENT_RADII_ANGSTROM = {
    # A small set of common covalent radii (Å). Falls back to 0.77 Å if unknown.
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Si": 1.11,
}


def _infer_bonds_from_geometry(atomlist, xyz: np.ndarray, scale: float = 1.25):
    """
    Infer a simple bond list from interatomic distances using covalent radii.

    Returns:
        list[(i, j)] where i < j
    """
    natoms = xyz.shape[0]
    dist = m.distances_array(xyz)
    bonds = []
    for i in range(natoms - 1):
        ri = _COVALENT_RADII_ANGSTROM.get(str(atomlist[i]), 0.77)
        for j in range(i + 1, natoms):
            rj = _COVALENT_RADII_ANGSTROM.get(str(atomlist[j]), 0.77)
            cutoff = scale * (ri + rj)
            if dist[i, j] > 0.0 and dist[i, j] <= cutoff:
                bonds.append((i, j))
    return bonds


def _angle_rad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Return angle at p1 for points (p0-p1-p2) in radians."""
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    c = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.arccos(c))


def select_restart_batch(
    xyz_best_all: np.ndarray,
    f_best_all: np.ndarray,
    f_xray_best_all: np.ndarray,
    predicted_best_all: np.ndarray,
    restart_ratio: float,
    *,
    force_k: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Reseed multi-chain starts from the top fraction of previous-phase bests.

    Ranks by ascending ``f_xray`` (χ²), takes ``K = max(1, ceil(ratio * N))``
    (or ``force_k`` when set), then deterministically tiles
    ``thread i ← pool[i % K]``. Carries ``f_best`` / ``f_xray_best`` /
    ``predicted_best`` with each assigned geometry so tiled clones share
    the same score bar.

    Returns
    -------
    xyz_batch, f_start, f_xray_start, predicted_start, K
    """
    xyz_best_all = np.asarray(xyz_best_all, dtype=np.float64)
    f_best_all = np.asarray(f_best_all, dtype=np.float64).reshape(-1)
    f_xray_best_all = np.asarray(f_xray_best_all, dtype=np.float64).reshape(-1)
    predicted_best_all = np.asarray(predicted_best_all, dtype=np.float64)

    if xyz_best_all.ndim != 3:
        raise ValueError(
            f"xyz_best_all must have shape (n_chains, natoms, 3), "
            f"got {xyz_best_all.shape}"
        )
    n_chains = int(xyz_best_all.shape[0])
    if n_chains < 1:
        raise ValueError("n_chains must be >= 1")
    if f_best_all.shape[0] != n_chains:
        raise ValueError(
            f"f_best_all length {f_best_all.shape[0]} != n_chains {n_chains}"
        )
    if f_xray_best_all.shape[0] != n_chains:
        raise ValueError(
            f"f_xray_best_all length {f_xray_best_all.shape[0]} != n_chains {n_chains}"
        )
    if predicted_best_all.shape[0] != n_chains:
        raise ValueError(
            f"predicted_best_all leading dim {predicted_best_all.shape[0]} "
            f"!= n_chains {n_chains}"
        )

    ratio = float(restart_ratio)
    if not (ratio > 0.0 and ratio <= 1.0):
        raise ValueError(
            f"restart_ratio must be in (0, 1], got {restart_ratio}"
        )

    k = max(1, int(np.ceil(ratio * n_chains)))
    if force_k is not None:
        k = max(1, min(int(force_k), n_chains))
    k = min(k, n_chains)

    order = np.argsort(f_xray_best_all, kind="mergesort")
    pool_idx = order[:k]
    assign = pool_idx[np.arange(n_chains, dtype=np.int64) % k]

    xyz_batch = xyz_best_all[assign]
    f_start = f_best_all[assign]
    f_xray_start = f_xray_best_all[assign]
    predicted_start = predicted_best_all[assign]
    return xyz_batch, f_start, f_xray_start, predicted_start, k


def select_adaptive_restart_batch(
    xyz_best_all: np.ndarray,
    f_xray_best_all: np.ndarray,
    predicted_best_all: np.ndarray,
    restart_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float, float, str]:
    """
    Reseed from chains whose χ² is at least 2× better than the population median.

    No absolute χ² cutoff. A chain passes when ``f_xray <= median(f_xray) / 2``.
    The pool is the best ``min(n_pass, ceil(ratio * N))`` passers. Passers keep
    their own geometry. Chains that miss the cut are tiled from that pool.
    If nobody passes, every chain keeps its own geometry.

    Total ``f`` is not returned. Callers should leave that bar unset so a
    low-MM basin cannot lock the next phase. ``f_xray`` and ``predicted``
    are carried with the assigned geometry.

    Returns
    -------
    xyz_batch, f_xray_start, predicted_start, K, n_pass, median_fx, cutoff, mode
    """
    xyz_best_all = np.asarray(xyz_best_all, dtype=np.float64)
    f_xray_best_all = np.asarray(f_xray_best_all, dtype=np.float64).reshape(-1)
    predicted_best_all = np.asarray(predicted_best_all, dtype=np.float64)

    if xyz_best_all.ndim != 3:
        raise ValueError(
            f"xyz_best_all must have shape (n_chains, natoms, 3), "
            f"got {xyz_best_all.shape}"
        )
    n_chains = int(xyz_best_all.shape[0])
    if n_chains < 1:
        raise ValueError("n_chains must be >= 1")
    if f_xray_best_all.shape[0] != n_chains:
        raise ValueError(
            f"f_xray_best_all length {f_xray_best_all.shape[0]} != n_chains {n_chains}"
        )
    if predicted_best_all.shape[0] != n_chains:
        raise ValueError(
            f"predicted_best_all leading dim {predicted_best_all.shape[0]} "
            f"!= n_chains {n_chains}"
        )

    ratio = float(restart_ratio)
    if not (ratio > 0.0 and ratio <= 1.0):
        raise ValueError(
            f"restart_ratio must be in (0, 1], got {restart_ratio}"
        )

    median_fx = float(np.median(f_xray_best_all))
    cutoff = median_fx / 2.0
    order = np.argsort(f_xray_best_all, kind="mergesort")
    pass_sorted = order[f_xray_best_all[order] <= cutoff]
    n_pass = int(pass_sorted.size)

    assign = np.arange(n_chains, dtype=np.int64)
    if n_pass == 0:
        k = n_chains
        mode = "keep_all_no_separation"
    else:
        k_max = max(1, int(np.ceil(ratio * n_chains)))
        pool = pass_sorted[: min(n_pass, k_max)]
        k = int(pool.size)
        fail_idx = np.flatnonzero(f_xray_best_all > cutoff)
        if fail_idx.size:
            assign[fail_idx] = pool[fail_idx % k]
        mode = "adaptive"

    xyz_batch = xyz_best_all[assign]
    f_xray_start = f_xray_best_all[assign]
    predicted_start = predicted_best_all[assign]
    return (
        xyz_batch,
        f_xray_start,
        predicted_start,
        k,
        n_pass,
        median_fx,
        cutoff,
        mode,
    )


def build_gpu_per_chain_start_batch(
    pool_file: str,
    n_chains: int,
    mol_reader,
    seed: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Sample n_chains starting geometries from a manifest (one XYZ path per line).

    Returns (batch, picks) where batch has shape (n_chains, natoms, 3).
    """
    with open(pool_file, encoding="utf-8") as f:
        paths = [
            line.strip()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]
    if not paths:
        raise ValueError(f"GPU per-chain pool file is empty: {pool_file}")
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"GPU per-chain pool entry not found: {path} (from {pool_file})"
            )
    if seed is not None:
        random.seed(int(seed))
    picks = random.choices(paths, k=int(n_chains))
    frames = []
    natoms = None
    for path in picks:
        _, _, _, coords = mol_reader.read_xyz(path)
        coords = np.asarray(coords, dtype=np.float64)
        if natoms is None:
            natoms = coords.shape[0]
        elif coords.shape[0] != natoms:
            raise ValueError(
                f"Inconsistent atom count in pool: {path} has {coords.shape[0]}, "
                f"expected {natoms}"
            )
        frames.append(coords)
    batch = np.stack(frames, axis=0)
    return batch, picks


def apply_per_chain_boltzmann_displacement(
    batch: np.ndarray,
    displacements: np.ndarray,
    freqs_cm1: np.ndarray,
    temperature: float,
    *,
    atomic_numbers: np.ndarray | None = None,
    reduced_mass_amu: np.ndarray | None = None,
) -> np.ndarray:
    """
    Add an independent Boltzmann displacement to each chain in batch.

    Returns a new array with shape (n_chains, natoms, 3).
    """
    out = np.asarray(batch, dtype=np.float64).copy()
    sampler = _sample()
    for chain_idx in range(out.shape[0]):
        disp = sampler.generate_boltzmann_displacement(
            displacements,
            freqs_cm1,
            temperature,
            atomic_numbers=atomic_numbers,
            reduced_mass_amu=reduced_mass_amu,
        )
        out[chain_idx] += disp
    return out


def log_gpu_per_chain_random_starts(
    picks: list[str],
    *,
    pool_file: str,
    n_pool: int,
) -> None:
    """Print one line per CUDA chain confirming its random starting XYZ from the pool."""
    n_chains = len(picks)
    print(
        f"[GPU] Each of {n_chains} CUDA chains will start SA from a random XYZ "
        f"in the top-{n_pool} pool ({pool_file}):"
    )
    for chain_idx, path in enumerate(picks):
        print(f"[GPU]   chain {chain_idx:4d}: {path}")
    n_unique = len(set(picks))
    print(
        f"[GPU] Pool assignment summary: {n_unique} unique structure(s) used across "
        f"{n_chains} chains (random sampling with replacement)."
    )


def summarize_chain_diversity(
    xyz_best_all: np.ndarray,
    *,
    rmsd_indices,
    bond_indices=None,
    max_pairs: int = 64,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Compute pairwise centroid-aligned RMSD and optional bond-length spread across chains.

    Returns a dict with pairwise_rmsd stats and optional bond_length stats.
    Centroid alignment only (no Kabsch SVD) so bulk diversity logs stay robust.
    """
    xyz_best_all = np.asarray(xyz_best_all, dtype=np.float64)
    n_chains = int(xyz_best_all.shape[0])
    if n_chains < 2:
        return {
            "n_chains": n_chains,
            "n_pairs": 0,
            "rmsd_min": 0.0,
            "rmsd_median": 0.0,
            "rmsd_max": 0.0,
        }

    idx = np.asarray(rmsd_indices, dtype=np.int64)
    pairs = [(i, j) for i in range(n_chains) for j in range(i + 1, n_chains)]
    if len(pairs) > int(max_pairs):
        if rng is None:
            rng = np.random.default_rng(0)
        pick_idx = rng.choice(len(pairs), size=int(max_pairs), replace=False)
        pairs = [pairs[int(k)] for k in pick_idx]

    def _pair_rmsd(i: int, j: int) -> float:
        xa = np.array(xyz_best_all[i, idx, :], dtype=np.float64, copy=True)
        xb = np.array(xyz_best_all[j, idx, :], dtype=np.float64, copy=True)
        xa -= xa.mean(axis=0)
        xb -= xb.mean(axis=0)
        diff = xa - xb
        return float(np.sqrt(np.sum(diff * diff) / xa.shape[0]))

    rmsds = [_pair_rmsd(i, j) for i, j in pairs]
    rmsds_arr = np.asarray(rmsds, dtype=np.float64)

    out = {
        "n_chains": n_chains,
        "n_pairs": len(pairs),
        "rmsd_min": float(np.min(rmsds_arr)),
        "rmsd_median": float(np.median(rmsds_arr)),
        "rmsd_max": float(np.max(rmsds_arr)),
    }

    if bond_indices is not None and len(bond_indices) >= 2:
        a0, a1 = int(bond_indices[0]), int(bond_indices[1])
        bond_lens = np.linalg.norm(
            xyz_best_all[:, a0, :] - xyz_best_all[:, a1, :], axis=1
        )
        out["bond_n"] = int(bond_lens.size)
        out["bond_min"] = float(np.min(bond_lens))
        out["bond_median"] = float(np.median(bond_lens))
        out["bond_max"] = float(np.max(bond_lens))
        out["bond_std"] = float(np.std(bond_lens))

    return out


def print_chain_diversity_summary(stats: dict, *, bond_label: str = "bond") -> None:
    """Log multi-chain conformational diversity stats."""
    if int(stats.get("n_pairs", 0)) <= 0:
        print(
            f"[GPU] Diversity: only {stats.get('n_chains', 0)} chain(s); "
            "pairwise RMSD not computed."
        )
        return
    print(
        f"[GPU] Diversity (pairwise centroid-aligned RMSD over {stats['n_pairs']} pairs, "
        f"{stats['n_chains']} chains): "
        f"min={stats['rmsd_min']:.4f} Å  "
        f"median={stats['rmsd_median']:.4f} Å  "
        f"max={stats['rmsd_max']:.4f} Å"
    )
    if "bond_min" in stats:
        print(
            f"[GPU] Diversity ({bond_label} length across {stats['bond_n']} chains): "
            f"min={stats['bond_min']:.4f} Å  "
            f"median={stats['bond_median']:.4f} Å  "
            f"max={stats['bond_max']:.4f} Å  "
            f"std={stats['bond_std']:.4f} Å"
        )


def scale_hydrogen_force_constants(
    bond_param_array,
    angle_param_array,
    torsion_param_array,
    atomic_numbers,
    scale,
):
    """
    Multiply harmonic force constants for bonds/angles/torsions involving hydrogen.

    Returns (bond_param_array, angle_param_array, torsion_param_array) — copies when
    scale != 1.0, otherwise the same arrays unchanged.
    """
    if scale == 1.0:
        return bond_param_array, angle_param_array, torsion_param_array

    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)
    is_h = atomic_numbers == 1

    bond_param_array = np.array(bond_param_array, dtype=np.float64, copy=True)
    if bond_param_array.size > 0:
        i = bond_param_array[:, 0].astype(int)
        j = bond_param_array[:, 1].astype(int)
        h_mask = is_h[i] | is_h[j]
        bond_param_array[h_mask, 3] *= scale
        print(
            f"  Scaled {int(np.sum(h_mask))}/{len(bond_param_array)} bond k values "
            f"by hydrogen_force_constant_scale={scale:g}"
        )

    if angle_param_array is not None and len(angle_param_array) > 0:
        angle_param_array = np.array(angle_param_array, dtype=np.float64, copy=True)
        i = angle_param_array[:, 0].astype(int)
        j = angle_param_array[:, 1].astype(int)
        k = angle_param_array[:, 2].astype(int)
        h_mask = is_h[i] | is_h[j] | is_h[k]
        angle_param_array[h_mask, 4] *= scale
        print(
            f"  Scaled {int(np.sum(h_mask))}/{len(angle_param_array)} angle k values "
            f"by hydrogen_force_constant_scale={scale:g}"
        )

    if torsion_param_array is not None and len(torsion_param_array) > 0:
        torsion_param_array = np.array(torsion_param_array, dtype=np.float64, copy=True)
        i = torsion_param_array[:, 0].astype(int)
        j = torsion_param_array[:, 1].astype(int)
        k = torsion_param_array[:, 2].astype(int)
        l = torsion_param_array[:, 3].astype(int)
        h_mask = is_h[i] | is_h[j] | is_h[k] | is_h[l]
        torsion_param_array[h_mask, 5] *= scale
        print(
            f"  Scaled {int(np.sum(h_mask))}/{len(torsion_param_array)} torsion k values "
            f"by hydrogen_force_constant_scale={scale:g}"
        )

    return bond_param_array, angle_param_array, torsion_param_array


def _extract_params_from_geometry_light(atomlist, xyz: np.ndarray):
    """
    OpenFF-free parameter extraction from geometry.

    - Bonds inferred via covalent radii cutoff
    - Angles inferred from connectivity
    - Torsions inferred from connectivity
    - Equilibrium values taken from starting geometry
    - Force constants set to generic values (reasonable defaults)
    """
    natoms = xyz.shape[0]
    bonds = _infer_bonds_from_geometry(atomlist, xyz)

    # Generic force constants (units match what SA expects)
    K_BOND = 100.0  # kcal/mol/Å^2 (approx)
    K_ANGLE = 50.0  # kcal/mol/rad^2 (approx)
    K_TORSION = 1.0  # kcal/mol (amplitude in 1+cos term)

    neighbors = [[] for _ in range(natoms)]
    for i, j in bonds:
        neighbors[i].append(j)
        neighbors[j].append(i)

    bond_params = []
    for i, j in bonds:
        r0 = float(np.linalg.norm(xyz[i] - xyz[j]))
        bond_params.append((i, j, r0, K_BOND))
    bond_param_array = np.asarray(bond_params, dtype=np.float64).reshape((-1, 4))

    angle_set = set()
    angle_params = []
    for j in range(natoms):
        nbrs = neighbors[j]
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                i = nbrs[a_idx]
                k = nbrs[b_idx]
                key = (min(i, k), j, max(i, k))
                if key in angle_set:
                    continue
                angle_set.add(key)
                theta0 = _angle_rad(xyz[i], xyz[j], xyz[k])
                angle_params.append((i, j, k, theta0, K_ANGLE))
    angle_param_array = np.asarray(angle_params, dtype=np.float64).reshape((-1, 5))

    torsion_set = set()
    torsion_params = []
    for j, k in bonds:
        for i in neighbors[j]:
            if i == k:
                continue
            for l in neighbors[k]:
                if l == j:
                    continue
                key = (i, j, k, l)
                key_rev = (l, k, j, i)
                if key in torsion_set or key_rev in torsion_set:
                    continue
                torsion_set.add(key)
                # analysis.new_dihedral returns degrees in the SA-kernel sign convention.
                # The kernel evaluates k[1 + cos(n*phi - delta)]; with n = 1 its minimum
                # is at phi = delta + pi, so delta = phi_start + pi restrains to the start.
                phi0 = float(np.deg2rad(analysis.new_dihedral((xyz[i], xyz[j], xyz[k], xyz[l]))))
                delta0 = float(np.arctan2(np.sin(phi0 + np.pi), np.cos(phi0 + np.pi)))
                torsion_params.append((i, j, k, l, delta0, K_TORSION, 1.0))
    torsion_param_array = np.asarray(torsion_params, dtype=np.float64).reshape((-1, 7))

    return bond_param_array, angle_param_array, torsion_param_array


def _read_scattering_dat(path: str):
    """
    Read scattering data as either:
    - 1 column: I(q) only (q is index-based)
    - >=2 columns: first column q, second column I(q)

    Returns (q, intensity, has_explicit_q) where has_explicit_q is False
    when the file had only one column (q was synthesised from indices).
    """
    data = np.loadtxt(path)
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim == 1:
        q = np.arange(arr.size, dtype=np.float64)
        intensity = arr.astype(np.float64)
        has_explicit_q = False
    else:
        if arr.shape[1] >= 2:
            q = arr[:, 0].astype(np.float64)
            intensity = arr[:, 1].astype(np.float64)
            has_explicit_q = True
        else:
            q = np.arange(arr.shape[0], dtype=np.float64)
            intensity = arr[:, 0].astype(np.float64)
            has_explicit_q = False
    return q, intensity, has_explicit_q


def _safe_ab_initio_correction_ratio(
    I_abi: np.ndarray, iam_ref_elastic: np.ndarray, eps: float = 1e-30
) -> np.ndarray:
    """Compute c(q) = I_ab_initio_total / I_IAM_elastic_ref (ones where denominator tiny).

    The ab initio column is **total** scattering (includes inelastic). The IAM reference
    must be **elastic** only (atomic + molecular), matching the elastic part of IAM.
    """
    I_abi = np.asarray(I_abi, dtype=np.float64).ravel()
    iam_ref = np.asarray(iam_ref_elastic, dtype=np.float64).ravel()
    if I_abi.size != iam_ref.size:
        raise ValueError(
            f"ab initio intensity length {I_abi.size} != elastic IAM_ref length {iam_ref.size}"
        )
    ratio = np.ones_like(I_abi, dtype=np.float64)
    mask = iam_ref > eps
    ratio[mask] = I_abi[mask] / iam_ref[mask]
    n_bad = int(np.sum(~mask))
    if n_bad > 0:
        print(
            f"WARNING: {n_bad} q point(s) had IAM_ref <= {eps:g}; "
            "correction factor set to 1.0 at those points."
        )
    return ratio


def _as_signal_batch(predicted, *, ewald_mode, th, ph) -> np.ndarray:
    """Predicted I(q) as ``(n_chains, qlen)``, rotationally averaged in Ewald mode."""
    arr = np.asarray(predicted, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if ewald_mode and arr.ndim == 3:
        averaged = np.asarray(x.spherical_rotavg(arr, th, ph), dtype=np.float64)
        return averaged.reshape(1, -1)
    if ewald_mode and arr.ndim == 4:
        return np.stack(
            [
                np.asarray(x.spherical_rotavg(arr[i], th, ph), dtype=np.float64)
                for i in range(arr.shape[0])
            ],
            axis=0,
        )
    return arr


def _write_timestep_archive(p, run_id, atomlist, xyz_all, signal_all, f_xray_all) -> None:
    """Merge this timestep into ``<results_dir>/trajectory.npz`` and delete leftover chain files."""
    xyz_all = np.asarray(xyz_all, dtype=np.float64)
    if xyz_all.ndim == 2:
        xyz_all = xyz_all.reshape(1, *xyz_all.shape)
    f_xray_all = np.asarray(f_xray_all, dtype=np.float64).reshape(-1)
    signal_all = np.asarray(signal_all, dtype=np.float64)
    if signal_all.ndim == 1:
        signal_all = signal_all.reshape(1, -1)
    timestep = trajectory_archive.parse_timestep_id(run_id)
    path = trajectory_archive.merge_and_prune(
        p.results_dir,
        timestep=timestep,
        f_xray=f_xray_all,
        xyz=xyz_all,
        signal=signal_all,
        q=np.asarray(p.qvector, dtype=np.float64),
        atoms=np.asarray(list(atomlist)),
        top_m=int(getattr(p, "archive_top_m", 200)),
    )
    removed = trajectory_archive.delete_chain_files(p.results_dir, timestep)
    print(
        f"NPZ archive: timestep {timestep} -> {path} "
        f"(kept up to {int(getattr(p, 'archive_top_m', 200))} lowest f_xray)"
    )
    if removed:
        print(
            f"NPZ archive: removed {removed} chain file(s) for timestep {timestep}"
        )


#############################
class Wrapper:
    """wrapper functions for simulated annealing strategies"""

    def __init__(self):
        pass

    def run_xyz_openff_mm_params(self, p, start_xyz_file):
        """wrapper for going from xyz file to the bonding/angular OpenFF parameters"""
        if start_xyz_file == "START_XYZ_FILE" or start_xyz_file == 0:
            start_xyz_file = p.start_xyz_file
        else:
            print(
                f"VALUE OVERWRITTEN BY COMMAND LINE ARG: 'start_xyz_file' = {start_xyz_file}"
            )
        # read from the xyz file to get atom positions
        _, _, atomlist, xyz_start = m.read_xyz(start_xyz_file)
        atomic_numbers = np.array(
            [m.periodic_table(symbol) for symbol in atomlist], dtype=np.int64
        )

        # Determine which method to use based on input parameter
        mm_method = p.mm_param_method.lower()
        topology = None
        openmm_system = None

        def _postprocess_param_arrays(bond_param_array, angle_param_array, torsion_param_array):
            """
            Apply ignore masks (with the ignored-bond cascade) and hydrogen scaling.

            Torsion phases are used as parametrised: OpenFF (delta, n) on the SDF
            route, and delta = phi_start + pi with n = 1 on the geometry routes.

            This is shared by the "basic" geometry method and the SDF->geometry fallback.
            """
            # Bonds
            n_before = len(bond_param_array)
            mask = np.ones(n_before, dtype=bool)
            ignored_bonds = set()
            def _pair_kr(arr, a, b):
                if arr is None or len(arr) == 0:
                    return None
                hit = (
                    ((arr[:, 0] == a) & (arr[:, 1] == b))
                    | ((arr[:, 0] == b) & (arr[:, 1] == a))
                )
                rows = arr[hit]
                if len(rows) == 0:
                    return None
                return [float(rows[0, 2]), float(rows[0, 3])]
            _c16_before = _pair_kr(bond_param_array, 0, 5)
            _ignore_hits = []
            for i, j in p.bond_ignore_array:
                ii, jj = int(i), int(j)
                ignored_bonds.add((min(ii, jj), max(ii, jj)))
                remove = ((bond_param_array[:, 0] == i) & (bond_param_array[:, 1] == j)) | (
                    (bond_param_array[:, 0] == j) & (bond_param_array[:, 1] == i)
                )
                n_hit = int(np.sum(remove))
                _ignore_hits.append({"pair": [ii, jj], "n_hit": n_hit})
                if n_hit == 0:
                    print(f"  WARNING: bond_ignore [{ii}, {jj}] matched 0 rows in param array")
                mask &= ~remove
            bond_param_array = bond_param_array[mask]
            n_removed = n_before - len(bond_param_array)
            _nbonds_before = n_before
            _nbonds_after = len(bond_param_array)
            if len(p.bond_ignore_array) > 0:
                print(f"  Bonds: {n_before} -> {len(bond_param_array)} ({n_removed} removed by ignore list)")

            def _uses_ignored_bond(atom_u, atom_v):
                uu, vv = int(atom_u), int(atom_v)
                return (min(uu, vv), max(uu, vv)) in ignored_bonds

            # Angles
            if len(angle_param_array) > 0:
                n_before = len(angle_param_array)
                mask = np.ones(n_before, dtype=bool)
                for i, j, k in p.angle_ignore_array:
                    remove = (
                        (angle_param_array[:, 0] == i) & (angle_param_array[:, 1] == j)
                    ) & (angle_param_array[:, 2] == k) | (
                        (angle_param_array[:, 0] == k) & (angle_param_array[:, 1] == j)
                    ) & (
                        angle_param_array[:, 2] == i
                    )
                    n_hit = int(np.sum(remove))
                    if n_hit == 0:
                        print(f"  WARNING: angle_ignore [{int(i)}, {int(j)}, {int(k)}] matched 0 rows in param array")
                    mask &= ~remove
                if ignored_bonds:
                    # Valence angle a-b-c uses bonds a-b and b-c. Drop it if either
                    # leg is an ignored bond (e.g. open C1-C6 still had C2-C1-C6).
                    for idx, row in enumerate(angle_param_array):
                        if _uses_ignored_bond(row[0], row[1]) or _uses_ignored_bond(
                            row[1], row[2]
                        ):
                            mask[idx] = False
                angle_param_array = angle_param_array[mask]
                n_removed = n_before - len(angle_param_array)
                if n_removed > 0:
                    print(
                        f"  Angles: {n_before} -> {len(angle_param_array)} "
                        f"({n_removed} removed by ignore list / ignored-bond cascade)"
                    )

            # Torsions
            if len(torsion_param_array) > 0:
                # No re-anchoring to the starting structure: the old re-anchoring
                # dropped the periodicity and flipped the sign convention, which put
                # each torsion term's maximum near the starting torsion.
                torsion_param_array = mm_energy.with_periodicity_column(torsion_param_array)
                n_before = len(torsion_param_array)
                mask = np.ones(n_before, dtype=bool)
                for i, j, k, l in p.torsion_ignore_array:
                    remove = (
                        ((torsion_param_array[:, 0] == i) & (torsion_param_array[:, 1] == j))
                        & (torsion_param_array[:, 2] == k)
                    ) & (torsion_param_array[:, 3] == l) | (
                        ((torsion_param_array[:, 0] == l) & (torsion_param_array[:, 1] == k))
                        & (torsion_param_array[:, 2] == j)
                    ) & (
                        torsion_param_array[:, 3] == i
                    )
                    n_hit = int(np.sum(remove))
                    if n_hit == 0:
                        print(f"  WARNING: torsion_ignore [{int(i)}, {int(j)}, {int(k)}, {int(l)}] matched 0 rows in param array")
                    mask &= ~remove
                if ignored_bonds:
                    for idx, row in enumerate(torsion_param_array):
                        if (
                            _uses_ignored_bond(row[0], row[1])
                            or _uses_ignored_bond(row[1], row[2])
                            or _uses_ignored_bond(row[2], row[3])
                        ):
                            mask[idx] = False
                torsion_param_array = torsion_param_array[mask]
                n_removed = n_before - len(torsion_param_array)
                if n_removed > 0:
                    print(
                        f"  Torsions: {n_before} -> {len(torsion_param_array)} "
                        f"({n_removed} removed by ignore list / ignored-bond cascade)"
                    )

            h_scale = getattr(p, "hydrogen_force_constant_scale", 1.0)
            bond_param_array, angle_param_array, torsion_param_array = (
                scale_hydrogen_force_constants(
                    bond_param_array,
                    angle_param_array,
                    torsion_param_array,
                    atomic_numbers,
                    h_scale,
                )
            )
            # #region agent log
            try:
                import json as _json
                from time import time as _time
                _c16_after = _pair_kr(bond_param_array, 0, 5)
                _logp = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "debug-3d2523.log",
                )
                _payload = {
                    "sessionId": "3d2523",
                    "hypothesisId": "B-C",
                    "location": "wrap.py:_postprocess_param_arrays",
                    "message": "MM ignore applied",
                    "data": {
                        "mm_method": str(getattr(p, "mm_param_method", "")),
                        "bond_ignore": np.asarray(p.bond_ignore_array).tolist(),
                        "ignore_hits": _ignore_hits,
                        "n_bonds_before": int(_nbonds_before),
                        "n_bonds_after": int(len(bond_param_array)),
                        "n_angles": int(len(angle_param_array)),
                        "n_torsions": int(len(torsion_param_array)),
                        "c16_r0_k_before": _c16_before,
                        "c16_r0_k_after": _c16_after,
                        "c16_still_present": _c16_after is not None,
                    },
                    "timestamp": int(_time() * 1000),
                }
                with open(_logp, "a", encoding="utf-8") as _lf:
                    _lf.write(_json.dumps(_payload) + "\n")
                print(
                    "[BOND-IGNORE] hits=%s bonds %d->%d angles=%d torsions=%d "
                    "C1-C6 before=%s after=%s"
                    % (
                        _ignore_hits,
                        int(_nbonds_before),
                        int(len(bond_param_array)),
                        int(len(angle_param_array)),
                        int(len(torsion_param_array)),
                        _c16_before,
                        _c16_after,
                    )
                )
            except Exception:
                pass
            # #endregion
            return bond_param_array, angle_param_array, torsion_param_array

        if mm_method == "basic":
            # Go straight to basic method (geometry extraction)
            print("Using basic method: extracting parameters directly from geometry...")
            print("(This uses starting geometry as equilibrium values with generic force constants)")
            try:
                if HAVE_OPENFF:
                    bond_param_array, angle_param_array, torsion_param_array = _mm_params().extract_params_from_geometry(
                        start_xyz_file, xyz_coords=xyz_start
                    )
                else:
                    bond_param_array, angle_param_array, torsion_param_array = _extract_params_from_geometry_light(
                        atomlist, xyz_start
                    )
                print("Successfully extracted parameters from geometry!")
                print(f"Found {len(bond_param_array)} bonds, {len(angle_param_array)} angles, {len(torsion_param_array)} torsions")
                print("Note: Using generic force constants and starting geometry as equilibrium values.")

                bond_param_array, angle_param_array, torsion_param_array = _postprocess_param_arrays(
                    bond_param_array, angle_param_array, torsion_param_array
                )
                
                # Print and assign
                #print(bond_param_array)
                #print(angle_param_array)
                #print(torsion_param_array)
                p.bond_param_array = bond_param_array
                p.angle_param_array = angle_param_array
                p.torsion_param_array = torsion_param_array
                return p
                
            except Exception as e:
                import traceback
                print(f"\n{'='*60}")
                print("Basic method (geometry extraction) failed:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {e}")
                print(f"\nFull traceback:")
                traceback.print_exc()
                print(f"{'='*60}\n")
                print("\nTroubleshooting suggestions:")
                print("1. Check that your XYZ file has correct atom symbols and coordinates")
                print("2. Verify the molecule structure is chemically sensible")
                print(f"3. Check XYZ file: {start_xyz_file}")
                raise RuntimeError(
                    f"Failed to extract parameters from geometry: {type(e).__name__}: {e}\n"
                    f"Please check your XYZ file and molecule structure."
                ) from e
        
        elif mm_method == "sdf":
            if not HAVE_OPENFF:
                print("OpenFF dependencies are not available; falling back to basic geometry extraction.")
                bond_param_array, angle_param_array, torsion_param_array = _extract_params_from_geometry_light(
                    atomlist, xyz_start
                )
                bond_param_array, angle_param_array, torsion_param_array = _postprocess_param_arrays(
                    bond_param_array, angle_param_array, torsion_param_array
                )
                p.bond_param_array = bond_param_array
                p.angle_param_array = angle_param_array
                p.torsion_param_array = torsion_param_array
                return p
            # Try SDF method first (with fallback to basic geometry-based extraction)
            sdf_file = p.start_sdf_file

            # If SDF file doesn't exist, create one from the XYZ
            if os.path.exists(sdf_file):
                print(f"Using existing SDF file: {sdf_file}")
            else:
                print(f"SDF file not found. Creating SDF file from XYZ: {start_xyz_file}")
                try:
                    _mm_params().openbabel_xyz2sdf(start_xyz_file, sdf_file)
                except Exception as e_ob:
                    print(f"Warning: Failed to create SDF file with OpenBabel: {e_ob}")
                    print("Trying RDKit method instead...")
                    try:
                        _mm_params().rdkit_xyz2sdf(start_xyz_file, sdf_file)
                    except Exception as e_rd:
                        raise RuntimeError(
                            "Failed to create SDF file from XYZ (OpenBabel and RDKit both failed).\n"
                            f"OpenBabel error: {e_ob}\n"
                            f"RDKit error: {e_rd}\n"
                            f"XYZ: {start_xyz_file}"
                        ) from e_rd

            # Now build topology/system from SDF (robust -> basic) with final fallback
            try:
                print("Attempting robust SDF method (with radical fixing and bond simplification)...")
                try:
                    topology, openmm_system = _mm_params().create_topology_from_sdf_robust(
                        sdf_file, p.forcefield_file
                    )
                    print("Successfully created system using robust SDF method.")
                except Exception as e_robust:
                    print(f"Robust SDF method failed: {e_robust}")
                    print("Trying basic SDF method...")
                    topology, openmm_system = _mm_params().create_topology_from_sdf(
                        sdf_file, p.forcefield_file
                    )
                    print("Successfully created system using basic SDF method.")
            except Exception as e_sdf:
                import traceback

                print(f"\n{'='*60}")
                print("SDF method failed; falling back to geometry extraction.")
                print(f"Error type: {type(e_sdf).__name__}")
                print(f"Error message: {e_sdf}")
                print("\nFull traceback:")
                traceback.print_exc()
                print(f"{'='*60}\n")

                bond_param_array, angle_param_array, torsion_param_array = _mm_params().extract_params_from_geometry(
                    start_xyz_file, xyz_coords=xyz_start
                )
                bond_param_array, angle_param_array, torsion_param_array = _postprocess_param_arrays(
                    bond_param_array, angle_param_array, torsion_param_array
                )
                p.bond_param_array = bond_param_array
                p.angle_param_array = angle_param_array
                p.torsion_param_array = torsion_param_array
                return p
        else:
            raise ValueError(
                f"Invalid mm_param_method: {mm_method}. Must be 'sdf' or 'basic'."
            )
        
        # If we got here with SDF method, extract parameters from topology/system
        # Get the bonds and params
        (
            atom1_idx_array,
            atom2_idx_array,
            length_angstrom_array,
            k_kcal_per_ang2_array,
        ) = _mm_params().retreive_bonds_k_values(topology, openmm_system)
        bond_param_array = np.column_stack(
            (
                atom1_idx_array,
                atom2_idx_array,
                length_angstrom_array,
                k_kcal_per_ang2_array,
            )
        )

        # Get the angles and params
        (
            atom1_idx_array,
            atom2_idx_array,
            atom3_idx_array,
            angle_rad_array,
            k_kcal_per_rad2_array,
        ) = _mm_params().retreive_angles_k_values(topology, openmm_system)
        angle_param_array = np.column_stack(
            (
                atom1_idx_array,
                atom2_idx_array,
                atom3_idx_array,
                angle_rad_array,
                k_kcal_per_rad2_array,
            )
        )

        # Get the torsions and params: OpenFF phase, barrier and periodicity, used as is
        (
            atom1_idx_array,
            atom2_idx_array,
            atom3_idx_array,
            atom4_idx_array,
            torsion_rad_array,
            k_kcal_per_mol_array,
            periodicity_array,
        ) = _mm_params().extract_periodic_torsions(openmm_system)
        torsion_param_array = np.column_stack(
            (
                atom1_idx_array,
                atom2_idx_array,
                atom3_idx_array,
                atom4_idx_array,
                torsion_rad_array,
                k_kcal_per_mol_array,
                periodicity_array,
            )
        )

        bond_param_array, angle_param_array, torsion_param_array = _postprocess_param_arrays(
            bond_param_array, angle_param_array, torsion_param_array
        )

        # Print
        print(bond_param_array)
        print(angle_param_array)
        print(torsion_param_array)
        # add to parameter object
        p.bond_param_array = bond_param_array
        p.angle_param_array = angle_param_array
        p.torsion_param_array = torsion_param_array
        return p

    def run(
        self,
        p,
        run_id="RUN_ID",
        start_xyz_file="START_XYZ_FILE",
        target_file="TARGET_FILE",
    ):
        """
        wrapper function that handles restarts, test/normal modes, output files,
        and some analysis e.g. PySCF energy calculations, bond-distance and angle calculations.
        """
        #############################
        ######### Inputs ############
        # p: the parameters object from read_input
        ### Optional inputs:
        # run_id: the run ID (if given it overrides the one in p)
        # start_xyz_file: the starting xyz file (if given it overrides the one in p)
        # target_file: the target xyz or dat file (if given it overrides the one in p)
        #############################

        electron_mode = False

        if run_id == "RUN_ID" or run_id == 0:
            run_id = p.run_id
        else:
            print(f"VALUE OVERWRITTEN BY COMMAND LINE ARG: 'run_id' = {run_id}")
        if start_xyz_file == "START_XYZ_FILE" or start_xyz_file == 0:
            start_xyz_file = p.start_xyz_file
        else:
            print(
                f"VALUE OVERWRITTEN BY COMMAND LINE ARG: 'start_xyz_file' = {start_xyz_file}"
            )
        if target_file == "TARGET_FILE" or target_file == 0:
            target_file = p.target_file
        else:
            print(
                f"VALUE OVERWRITTEN BY COMMAND LINE ARG: 'target_file' = {target_file}"
            )

        # Create results directory if it doesn't exist
        os.makedirs(p.results_dir, exist_ok=True)
        # Keep a copy of the target geometry beside the run outputs from the start.
        # Later analysis may rewrite it; readers should not have to wait for that.
        if str(target_file).lower().endswith(".xyz"):
            target_copy = os.path.join(p.results_dir, f"{run_id}_target.xyz")
            if os.path.abspath(target_file) != os.path.abspath(target_copy):
                shutil.copy2(target_file, target_copy)
                print(f"Copied target xyz to {target_copy}")

        def xyz2iam(xyz, atomic_numbers, compton_array, ewald_mode, qvector=None):
            """Convert xyz to IAM signal. If qvector is None, use p.qvector (compton_array must match)."""
            ion_mode = getattr(p, "ion_mode", False)
            qv = p.qvector if qvector is None else np.asarray(qvector, dtype=np.float64)
            if ewald_mode:
                (
                    iam,
                    atomic,
                    molecular,
                    compton,
                    pre_molecular,
                    iam_total_rotavg,
                    atomic_rotavg,
                    molecular_rotavg,
                    compton_rotavg,
                ) = x.iam_calc_ewald(
                    atomic_numbers=atomic_numbers,
                    xyz=xyz,
                    qvector=qv,
                    th=p.th,
                    ph=p.ph,
                    ion=ion_mode,
                    inelastic=p.inelastic,
                    compton_array=compton_array,
                )
            else:
                iam, atomic, molecular, compton, pre_molecular = x.iam_calc(
                    atomic_numbers=atomic_numbers,
                    xyz=xyz,
                    qvector=qv,
                    ion=ion_mode,
                    electron_mode=electron_mode,
                    inelastic=p.inelastic,
                    compton_array=compton_array,
                )
            return iam, atomic, compton, pre_molecular

        #############################
        ### arguments             ###
        #############################
        _, _, atomlist, xyz_start = m.read_xyz(start_xyz_file)
        _, _, atomlist, reference_xyz = m.read_xyz(p.reference_xyz_file)
        atomic_numbers = [m.periodic_table(symbol) for symbol in atomlist]
        compton_array = x.compton_spline(atomic_numbers, p.qvector)
        starting_iam, atomic, compton, pre_molecular = xyz2iam(
            xyz_start, atomic_numbers, compton_array, p.ewald_mode
        )
        
        # PCD I_ref from a DAT file only when a real path is set (any mode).
        # Empty / None → compute IAM from reference_xyz instead.
        ref_dat_path = getattr(p, "reference_dat_file", None)
        if isinstance(ref_dat_path, str):
            ref_dat_path = ref_dat_path.strip()
            if ref_dat_path.lower() == "none":
                ref_dat_path = None
        if p.pcd_mode and ref_dat_path:
            # Load reference IAM from DAT file (used as-is; Compton is not added here)
            print(
                f"Loading reference IAM from DAT file: {ref_dat_path} "
                f"(PCD I_ref as tabulated; inelastic={bool(p.inelastic)} applies to "
                f"IAM(target/trial), not to this file)"
            )
            ref_q, ref_iam, ref_has_explicit_q = _read_scattering_dat(ref_dat_path)

            if not ref_has_explicit_q:
                if ref_iam.size != p.qvector.size:
                    raise ValueError(
                        f"Single-column reference DAT has {ref_iam.size} points "
                        f"but qvector has {p.qvector.size} points. They must match."
                    )
                reference_iam = ref_iam
                print(
                    f"Using single-column reference DAT directly "
                    f"({ref_iam.size} points, no interpolation)"
                )
            elif ref_q.size != p.qvector.size or not np.allclose(ref_q, p.qvector):
                reference_iam = np.interp(
                    p.qvector, ref_q, ref_iam, left=ref_iam[0], right=ref_iam[-1]
                )
                print(
                    f"Interpolated reference IAM from {len(ref_q)} points "
                    f"to {len(p.qvector)} points"
                )
            else:
                reference_iam = ref_iam
                print(f"Reference DAT q-grid matches qvector ({len(ref_q)} points)")
        else:
            # Calculate reference IAM from XYZ file (default behavior)
            print(
                f"Computing reference IAM from XYZ: {p.reference_xyz_file} "
                f"(inelastic={bool(p.inelastic)}, so Compton "
                f"{'is' if p.inelastic else 'is not'} included in I_ref)"
            )
            reference_iam, atomic, compton, pre_molecular = xyz2iam(
                reference_xyz, atomic_numbers, compton_array, p.ewald_mode
            )

        save_starting_reference_iams = False  # for debugging
        if save_starting_reference_iams:
            np.savetxt("starting_iam.dat", np.column_stack((p.qvector, starting_iam)))
            np.savetxt("reference_iam.dat", np.column_stack((p.qvector, reference_iam)))

        natoms = xyz_start.shape[0]
        ###### mode displacements ######
        if p.run_pyscf_modes_bool:
            print("Running PySCF normal modes calculation...")
            displacements, freq_cm1, reduced_mass = _pyscfw().xyz_calc_modes(
                p.reference_xyz_file, save_to_npy=True, basis=p.pyscf_basis
            )
        else:
            # check if npy file exists and read from that or error
            print(
                "Reading normal modes from data/modes.npy and frequencies from data/freqs.npy."
            )
            modes_npy_file = "data/modes.npy"
            freqs_npy_file = "data/freqs.npy"
            if os.path.exists(modes_npy_file) and os.path.exists(freqs_npy_file):
                displacements = np.load(modes_npy_file)
                freqs_cm1 = np.load(freqs_npy_file)
                rm_file = "data/reduced_mass.npy"
                reduced_mass = np.load(rm_file) if os.path.exists(rm_file) else None
            else:
                print(
                    'EITHER "data/modes.npy" or "data/freqs.npy" DOES NOT EXIST. CHANGE run_pyscf_modes TO True. EXITING...'
                )
                sys.exit()  # Exit program
        nmodes = displacements.shape[0]

        # hydrogen modes damped
        sa_h_mode_modification = np.ones(nmodes)
        for i in p.hydrogen_mode_indices:
            sa_h_mode_modification[i] = p.hydrogen_mode_damping_factor
        p.sa_step_size_array = p.sa_step_size * np.ones(nmodes) * sa_h_mode_modification

        #############################
        ### end arguments         ###
        #############################

        ### Rarely edit after this...

        #############################
        ### Initialise some stuff ###
        #############################

        print(f"Target: {target_file}")
        filename, target_file_ext = os.path.splitext(target_file)
        target_function_file = "%s/TARGET_FUNCTION_%s.dat" % (p.results_dir, run_id)

        ###########################################################
        ###########################################################
        ### Section: test or normal mode handling                   ###
        ###########################################################
        ###########################################################
        if p.mode == "test":
            # read from target xyz file
            _, _, atomlist, target_xyz = m.read_xyz(target_file)
            target_iam, atomic, compton, pre_molecular = xyz2iam(
                target_xyz, atomic_numbers, compton_array, p.ewald_mode
            )

            # target_iam_file = "%s/TARGET_IAM_%s.dat" % (p.results_dir, run_id)
            # save target IAM file before noise is added
            # print("Saving data to %s ..." % target_iam_file)
            # np.savetxt(target_iam_file, np.column_stack((p.qvector, target_iam)))

            ### ADDITION OF RANDOM NOISE
            noise_file_bool = True
            print(f"checking if {p.noise_data_file} exists...")
            if noise_file_bool and os.path.exists(p.noise_data_file):
                # read the noise from a file
                print(f"Yes. Reading noise data from {p.noise_data_file}")
                noise_array = np.loadtxt(p.noise_data_file)
                # resize to length of q and scale magnitude
                noise_array = p.noise_value * noise_array[0 : p.qlen]
            else:
                print(f"{p.noise_data_file} does not exist.")
                # generate random noise here instead of reading from file
                mu = 0  # normal distribution with mean of mu
                sigma = p.noise_value
                print(
                    "Randomly generating noise from normal dist... sigma = %3.2f"
                    % sigma
                )
                noise_array = sigma * np.random.randn(p.qlen) + mu
                # Save generated noise to data directory
                noise_dir = os.path.dirname(p.noise_data_file)
                if noise_dir and not os.path.exists(noise_dir):
                    os.makedirs(noise_dir, exist_ok=True)
                np.savetxt(p.noise_data_file, noise_array)
                print(f"Saved generated noise to {p.noise_data_file}")
            # if Ewald mode the noise_array has to be 3D
            if p.ewald_mode:
                noise_array_3d = np.zeros((p.qlen, p.tlen, p.plen))
                for i in range(p.plen):
                    for j in range(p.tlen):
                        noise_array_3d[:, j, i] = noise_array
                noise_array = noise_array_3d  # redefine as the 3D array
            ### define target_function, pcd_mode
            target_function = target_iam + noise_array  # define target_function
            if p.pcd_mode:
                target_function_ = 100 * (target_function / reference_iam - 1)
            else:
                target_function_ = target_function

        elif p.mode == "normal":
            # Scattering DAT (q, I) or single-column I; alternatively .xyz → IAM/PCD on q-grid
            if str(target_file).lower().endswith(".xyz"):
                print(
                    f"normal mode: target {target_file} is XYZ — computing "
                    "target IAM/PCD on the configured q grid (use a .dat file for raw data)."
                )
                _, _, _tl, target_xyz = m.read_xyz(target_file)
                target_iam, _ta, _tc, _tpm = xyz2iam(
                    target_xyz, atomic_numbers, compton_array, p.ewald_mode
                )
                if p.pcd_mode:
                    target_function_ = 100 * (target_iam / reference_iam - 1)
                else:
                    target_function_ = target_iam
                print(f"EXCITATION FACTOR = {p.excitation_factor}")
            else:
                target_q, target_iq, has_explicit_q = _read_scattering_dat(target_file)
                if p.pcd_mode and not has_explicit_q:
                    if target_iq.size != p.qvector.size:
                        raise ValueError(
                            f"Single-column PCD target has {target_iq.size} points "
                            f"but qvector has {p.qvector.size} points. They must match."
                        )
                    print(
                        f"PCD mode: using single-column target data directly "
                        f"({target_iq.size} points, no interpolation)"
                    )
                    target_function_ = target_iq
                elif target_q.size != p.qvector.size or not np.allclose(target_q, p.qvector):
                    print(
                        f"Interpolating target data from {target_q.size} points to {p.qvector.size} q-points"
                    )
                    target_function_ = np.interp(
                        p.qvector, target_q, target_iq, left=target_iq[0], right=target_iq[-1]
                    )
                else:
                    target_function_ = target_iq
                print(f"EXCITATION FACTOR = {p.excitation_factor}")
                target_xyz = xyz_start  # RMSD reference when target is data, not a geometry
        else:
            print('Error: mode value must be "test" or "normal"!')
        ###########################################################
        ###########################################################
        ### End Section: test or normal mode handling               ###
        ###########################################################
        ###########################################################

        # save target function to file if it doesn't exist
        # if not os.path.exists(target_function_file):
        print("Saving data to %s ..." % target_function_file)
        if p.ewald_mode:
            target_function_r = x.spherical_rotavg(target_function_, p.th, p.ph)
            np.savetxt(
                target_function_file, np.column_stack((p.qvector, target_function_r))
            )
            ### also save to npy file to results_dir
            npy_save = True
            if npy_save:
                np.save("%s/target_function.npy" % p.results_dir, target_function_)
        else:
            np.savetxt(
                target_function_file, np.column_stack((p.qvector, target_function_))
            )
        # Scale target for SA internally (keeps saved target_function_ unchanged)
        if p.mode == "normal":
            target_for_sa = target_function_ / p.excitation_factor
        else:
            target_for_sa = target_function_

        if p.pcd_mode and not p.ewald_mode:
            _ref = np.asarray(reference_iam, dtype=np.float64).ravel()
            _co = np.asarray(compton, dtype=np.float64).ravel()
            _tgt = np.asarray(target_for_sa, dtype=np.float64).ravel()
            _start_pcd = 100.0 * (
                np.asarray(starting_iam, dtype=np.float64).ravel() / _ref - 1.0
            )
            _co_qmax = float(_co[-1]) if _co.size == _ref.size else float("nan")
            print(
                "PCD I_ref: qmin=%.4f I=%.4f; qmax=%.4f I=%.4f Compton=%.4f "
                "(inelastic=%s)"
                % (
                    float(p.qvector[0]),
                    float(_ref[0]),
                    float(p.qvector[-1]),
                    float(_ref[-1]),
                    _co_qmax,
                    bool(p.inelastic),
                )
            )
            print(
                "PCD chi2 of starting XYZ vs target "
                "(expected initial f_xray) = %.6e"
                % float(np.mean((_start_pcd - _tgt) ** 2))
            )

        abi_file = getattr(p, "ab_initio_scattering_file", None)
        if p.ewald_mode and abi_file:
            raise ValueError(
                "ab_initio_scattering_file is only supported for isotropic (non-Ewald) q; "
                "disable ewald_mode or omit the ab initio scattering file."
            )

        if abi_file:
            ref_dat = getattr(p, "reference_dat_file", None)
            if p.pcd_mode and not (ref_dat and str(ref_dat).strip()):
                raise ValueError(
                    "ab_initio_scattering_file with pcd_mode requires files.reference_dat_file "
                    "(PCD baseline I_ref(q) must be read from a DAT file; set it in input.toml or "
                    "use --reference-dat-file on the CLI). IAM(reference_xyz) is not used as the "
                    "PCD denominator when ab-initio correction is enabled."
                )
            abi_corr_mode = str(
                getattr(p, "ab_initio_correction_mode", "elastic")
            ).lower()
            if abi_corr_mode not in ("elastic", "total"):
                raise ValueError(
                    'ab_initio_correction_mode must be "elastic" or "total", '
                    f"got {abi_corr_mode!r}"
                )
            print(
                f"Computing correction factor from ab initio scattering: {abi_file} "
                f"(mode={abi_corr_mode})"
            )
            q_abi, I_abi, abi_has_q = _read_scattering_dat(abi_file)
            if not abi_has_q:
                raise ValueError(
                    "ab_initio_scattering_file must have two columns (q and intensity). "
                    "Single-column files are not supported for this option."
                )
            ion_mode = getattr(p, "ion_mode", False)
            if abi_corr_mode == "elastic":
                iam_ref_denom_abi, _a, _m, _c, _pm = x.iam_calc(
                    atomic_numbers=atomic_numbers,
                    xyz=reference_xyz,
                    qvector=q_abi,
                    ion=ion_mode,
                    electron_mode=False,
                    inelastic=False,
                    compton_array=None,
                )
                ref_iam_path = os.path.join(
                    p.results_dir, "reference_iam_scattering.dat"
                )
                np.savetxt(
                    ref_iam_path,
                    np.column_stack((q_abi, iam_ref_denom_abi)),
                )
                print(
                    f"Wrote elastic IAM(ref) on ab initio q-grid to {ref_iam_path} "
                    "(denominator for c = I_ab_initio_total / I_elastic_IAM)"
                )
                corr_abi = _safe_ab_initio_correction_ratio(I_abi, iam_ref_denom_abi)
            else:
                compton_abi = None
                if p.inelastic:
                    compton_abi = x.compton_spline(atomic_numbers, q_abi)
                iam_ref_denom_abi, _a, _m, _c, _pm = x.iam_calc(
                    atomic_numbers=atomic_numbers,
                    xyz=reference_xyz,
                    qvector=q_abi,
                    ion=ion_mode,
                    electron_mode=False,
                    inelastic=p.inelastic,
                    compton_array=compton_abi,
                )
                ref_iam_path = os.path.join(
                    p.results_dir, "reference_iam_total_scattering.dat"
                )
                np.savetxt(
                    ref_iam_path,
                    np.column_stack((q_abi, iam_ref_denom_abi)),
                )
                print(
                    f"Wrote total IAM(ref) on ab initio q-grid to {ref_iam_path} "
                    "(denominator for c = I_ab_initio_total / I_total_IAM)"
                )
                corr_abi = _safe_ab_initio_correction_ratio(I_abi, iam_ref_denom_abi)
            if q_abi.size != p.qvector.size or not np.allclose(q_abi, p.qvector):
                correction_factor_q = np.interp(
                    p.qvector, q_abi, corr_abi, left=corr_abi[0], right=corr_abi[-1]
                )
                print(
                    f"Interpolated ab-initio correction ratio from {len(q_abi)} points "
                    f"to {len(p.qvector)} q-points"
                )
            else:
                correction_factor_q = np.asarray(corr_abi, dtype=np.float64)
                print(
                    f"Ab initio q-grid matches qvector ({len(q_abi)} points)"
                )
        else:
            correction_factor_q = np.ones(p.qlen, dtype=np.float64)
            abi_corr_mode = "elastic"

        # load target function from file
        # if os.path.exists(target_function_file):
        #    print("Loading data from %s ..." % target_function_file)
        #    target_function = np.loadtxt(target_function_file)[:, 1]
        #    print(target_function)
        # else:
        #    target_function = target_iam
        #    print("Saving data to %s ..." % target_function_file)
        #    np.savetxt(target_function_file, np.column_stack((p.qvector, target_function)))

        xyz_start_ = xyz_start  # save original xyz_start as xyz_start_
        # Tuning parameter
        c_tuning = p.c_tuning_initial  # initialise C_tuning
        signal_only_mode = bool(getattr(p, "signal_only_mode_bool", False))
        use_gpu_persistent = (
            getattr(p, "gpu_backend", "cpu") == "cuda"
            and not getattr(p, "gpu_emulation_bool", False)
        )
        if use_gpu_persistent:
            print("GPU persistent mode enabled: keeping SA/GA state on device across restarts.")
        gpu_start_batch = None
        gpu_start_batch_base = None
        pool_picks = None
        pool_file = getattr(p, "gpu_per_chain_random_pool_file", None)
        n_gpu_chains = int(getattr(p, "gpu_chains", 1))
        use_gpu_multi_chain = (
            n_gpu_chains > 1
            and str(getattr(p, "gpu_backend", "cpu")).lower().strip() != "cpu"
        )
        if pool_file and n_gpu_chains > 1:
            if not os.path.isfile(pool_file):
                raise FileNotFoundError(
                    f"gpu_per_chain_random_pool_file not found: {pool_file}"
                )
            gpu_start_batch_base, pool_picks = build_gpu_per_chain_start_batch(
                pool_file,
                n_gpu_chains,
                m,
                seed=getattr(p, "gpu_per_chain_random_seed", None),
            )
            with open(pool_file, encoding="utf-8") as _pf:
                n_pool = sum(
                    1
                    for ln in _pf
                    if ln.strip() and not ln.strip().startswith("#")
                )
            log_gpu_per_chain_random_starts(
                pool_picks, pool_file=pool_file, n_pool=n_pool
            )
        print("tuning_ratio_target = %3.2f" % p.tuning_ratio_target_input)
        for k in range(p.ntotalruns):
            #################################
            ### End Initialise some stuff ###
            #################################
            print(f"Starting run {k + 1} / {p.ntotalruns}...")
            # initialise starting "best" values
            xyz_start = xyz_start_  # use original start point
            xyz_best = xyz_start
            f_best, f_xray_best = 1e10, 1e10
            if p.ewald_mode:
                psize = (p.qlen, p.tlen, p.plen)
            else:
                psize = p.qlen
            predicted_best = np.zeros(psize)
            multi_chain_state = None  # previous phase per-chain results
            for i in range(p.nrestarts + 1):
                ### each restart starts at the previous xyz_best (scalar / best chain)
                xyz_start = xyz_best
                f_start = f_best
                f_xray_start = f_xray_best
                predicted_start = predicted_best
                gpu_start_batch = None
                ###
                if i == 0:
                    bond_param_array = p.bond_param_array
                    angle_param_array = p.angle_param_array
                    torsion_param_array = p.torsion_param_array
                    auto_boltzmann_starts = (
                        use_gpu_multi_chain
                        and not p.sampling_bool
                        and gpu_start_batch_base is None
                    )
                    if p.sampling_bool or auto_boltzmann_starts:
                        # Boltzmann sample only on first phase (explicit or
                        # auto for multi-chain without a pool / sampling flag).
                        if auto_boltzmann_starts:
                            print(
                                f"[GPU] multi-chain: per-chain Boltzmann starts "
                                f"(T={p.boltzmann_temperature} K) for conformational "
                                "diversity (sampling_bool=false, no random pool)."
                            )
                        else:
                            print("Boltzmann distribution sampling...")
                        if use_gpu_multi_chain:
                            if gpu_start_batch_base is not None:
                                gpu_start_batch = gpu_start_batch_base.copy()
                            else:
                                gpu_start_batch = np.repeat(
                                    np.asarray(xyz_start, dtype=np.float64)[
                                        np.newaxis, :, :
                                    ],
                                    n_gpu_chains,
                                    axis=0,
                                )
                            if not auto_boltzmann_starts:
                                print(
                                    f"[GPU] Applying independent Boltzmann displacements "
                                    f"to each of {n_gpu_chains} chains "
                                    f"(T={p.boltzmann_temperature} K)."
                                )
                            else:
                                print(
                                    f"[GPU] Applying independent Boltzmann displacements "
                                    f"to each of {n_gpu_chains} chains."
                                )
                            gpu_start_batch = apply_per_chain_boltzmann_displacement(
                                gpu_start_batch,
                                displacements,
                                freqs_cm1,
                                p.boltzmann_temperature,
                                atomic_numbers=atomic_numbers,
                                reduced_mass_amu=reduced_mass,
                            )
                            xyz_start = gpu_start_batch[0].copy()
                            # #region agent log
                            try:
                                import json as _json
                                from time import time as _time
                                _bi = list(getattr(p, "bond_indices", [0, 5]))
                                _c16 = np.linalg.norm(
                                    gpu_start_batch[:, _bi[0], :]
                                    - gpu_start_batch[:, _bi[1], :],
                                    axis=1,
                                )
                                _logp = os.path.join(
                                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "debug-3d2523.log",
                                )
                                with open(_logp, "a", encoding="utf-8") as _lf:
                                    _lf.write(_json.dumps({
                                        "sessionId": "3d2523",
                                        "hypothesisId": "E",
                                        "location": "wrap.py:boltzmann_starts",
                                        "message": "GPU per-chain Boltzmann starts",
                                        "data": {
                                            "n_chains": int(n_gpu_chains),
                                            "T_K": float(p.boltzmann_temperature),
                                            "c16_min": float(np.min(_c16)),
                                            "c16_median": float(np.median(_c16)),
                                            "c16_max": float(np.max(_c16)),
                                            "c16_chain0": float(_c16[0]),
                                        },
                                        "timestamp": int(_time() * 1000),
                                    }) + "\n")
                            except Exception:
                                pass
                            # #endregion
                        else:
                            sampling_displacements = (
                                _sample().generate_boltzmann_displacement(
                                    displacements,
                                    freqs_cm1,
                                    p.boltzmann_temperature,
                                    atomic_numbers=atomic_numbers,
                                    reduced_mass_amu=reduced_mass,
                                )
                            )
                            xyz_start += sampling_displacements
                        if False:
                            # save xyz with boltzmann sampling
                            m.write_xyz(
                                "%s/%s_start_sampled.xyz" % (p.results_dir, run_id),
                                "xyz_start + boltzmann displacements",
                                atomlist,
                                xyz_start,
                            )
                    elif use_gpu_multi_chain and gpu_start_batch_base is not None:
                        # Pool starts without Boltzmann (distinct XYZs already).
                        gpu_start_batch = gpu_start_batch_base.copy()
                        xyz_start = gpu_start_batch[0].copy()
                elif use_gpu_multi_chain and multi_chain_state is not None:
                    def _to_host(arr):
                        if hasattr(arr, "get"):
                            return arr.get()
                        return np.asarray(arr)

                    xyz_all = _to_host(multi_chain_state["xyz_best_all"])
                    f_all = _to_host(multi_chain_state["f_best_all"])
                    fx_all = _to_host(multi_chain_state["f_xray_best_all"])
                    pred_all = _to_host(multi_chain_state["predicted_best_all"])
                    restart_ratio = float(getattr(p, "restart_ratio", 1.0))
                    adaptive_restart = bool(
                        getattr(p, "adaptive_restart_bool", False)
                    )
                    fx_all = np.asarray(fx_all, dtype=np.float64).reshape(-1)
                    fx_min_prev = float(np.min(fx_all)) if fx_all.size else 1e10
                    if adaptive_restart:
                        # Copy a chain onto worse chains only when its χ² is
                        # at most half the median. Total f stays unset.
                        (
                            gpu_start_batch,
                            f_xray_start,
                            predicted_start,
                            restart_k,
                            n_pass,
                            median_fx,
                            cutoff_fx,
                            reseed_mode,
                        ) = select_adaptive_restart_batch(
                            xyz_all,
                            fx_all,
                            pred_all,
                            restart_ratio,
                        )
                        n_c = int(gpu_start_batch.shape[0])
                        f_start = np.full(n_c, 1e10, dtype=np.float64)
                        f_start_reset = True
                        print(
                            f"[GPU] reseed phase {i}: mode={reseed_mode} "
                            f"k={restart_k}/{n_gpu_chains} n_pass={n_pass} "
                            f"median_fx={median_fx:.4g} cutoff={cutoff_fx:.4g} "
                            f"prev_fx_min={fx_min_prev:.4g} "
                            f"(total f reset to 1e10; χ² bar carried)."
                        )
                    else:
                        # Best restart_ratio fraction, tiled onto every chain,
                        # with that geometry's scores carried forward.
                        (
                            gpu_start_batch,
                            f_start,
                            f_xray_start,
                            predicted_start,
                            restart_k,
                        ) = select_restart_batch(
                            xyz_all,
                            f_all,
                            fx_all,
                            pred_all,
                            restart_ratio,
                        )
                        reseed_mode = "restart_ratio"
                        n_pass = int(restart_k)
                        median_fx = float(np.median(fx_all)) if fx_all.size else 1e10
                        cutoff_fx = None
                        f_start_reset = False
                        print(
                            f"[GPU] reseed phase {i}: mode={reseed_mode} "
                            f"k={restart_k}/{n_gpu_chains} "
                            f"prev_fx_min={fx_min_prev:.4g} "
                            f"(best restart_ratio tiled; scores carried)."
                        )
                    xyz_start = gpu_start_batch[0].copy()
                    # #region agent log
                    try:
                        import json as _json
                        from time import time as _time
                        _bi = list(getattr(p, "bond_indices", [0, 5]))
                        _c16 = np.linalg.norm(
                            gpu_start_batch[:, _bi[0], :] - gpu_start_batch[:, _bi[1], :],
                            axis=1,
                        )
                        _logp = os.path.join(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "debug-3d2523.log",
                        )
                        with open(_logp, "a", encoding="utf-8") as _lf:
                            _lf.write(_json.dumps({
                                "sessionId": "3d2523",
                                "hypothesisId": "B",
                                "location": "wrap.py:select_restart_batch",
                                "message": "GPU restart_ratio reseed",
                                "data": {
                                    "phase_i": int(i),
                                    "reseed_mode": reseed_mode,
                                    "restart_ratio": float(restart_ratio),
                                    "restart_k": int(restart_k),
                                    "adaptive_restart": bool(adaptive_restart),
                                    "n_pass": int(n_pass),
                                    "median_fx": float(median_fx),
                                    "cutoff_fx": (
                                        None if cutoff_fx is None else float(cutoff_fx)
                                    ),
                                    "n_chains": int(n_gpu_chains),
                                    "prev_fx_min": fx_min_prev,
                                    "f_start_reset": bool(f_start_reset),
                                    "fx_pool_min": float(np.min(f_xray_start)),
                                    "fx_pool_median": float(np.median(f_xray_start)),
                                    "fx_pool_max": float(np.max(f_xray_start)),
                                    "c16_pool_min": float(np.min(_c16)),
                                    "c16_pool_median": float(np.median(_c16)),
                                    "c16_pool_max": float(np.max(_c16)),
                                },
                                "timestamp": int(_time() * 1000),
                            }) + "\n")
                    except Exception:
                        pass
                    # #endregion
                # else:
                # redefine angles and bond-distances based on xyz_best

                if i < p.nrestarts:  # annealing mode
                    print(f"Run {i}: SA")
                    nsteps = p.sa_nsteps
                    starting_temp = p.sa_starting_temp
                    mode_indices = p.sa_mode_indices
                else:  # handle the final greedy mode if chosen, or skip
                    if p.greedy_algorithm_bool:  # greedy algorithm mode
                        print(f"Run {i}: GA")
                        nsteps = p.ga_nsteps
                        starting_temp = 0
                        mode_indices = p.ga_mode_indices
                    else:
                        continue
                # Run simulated annealing
                # #region agent log
                if i == 0:
                    try:
                        import json as _json
                        from time import time as _time
                        _bpa = np.asarray(bond_param_array)
                        _hit = False
                        _c16 = None
                        if _bpa.ndim == 2 and _bpa.shape[0] > 0:
                            _m = (
                                ((_bpa[:, 0] == 0) & (_bpa[:, 1] == 5))
                                | ((_bpa[:, 0] == 5) & (_bpa[:, 1] == 0))
                            )
                            _hit = bool(np.any(_m))
                            if _hit:
                                _c16 = [float(_bpa[_m][0, 2]), float(_bpa[_m][0, 3])]
                        _logp = os.path.join(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "debug-3d2523.log",
                        )
                        with open(_logp, "a", encoding="utf-8") as _lf:
                            _lf.write(_json.dumps({
                                "sessionId": "3d2523",
                                "hypothesisId": "D",
                                "location": "wrap.py:sa_call",
                                "message": "bond array passed into SA",
                                "data": {
                                    "n_bonds": int(_bpa.shape[0]) if _bpa.ndim == 2 else -1,
                                    "c16_in_sa_bonds": _hit,
                                    "c16_r0_k": _c16,
                                    "bond_ignore": np.asarray(p.bond_ignore_array).tolist(),
                                },
                                "timestamp": int(_time() * 1000),
                            }) + "\n")
                    except Exception:
                        pass
                # #endregion
                (
                    f_best,
                    f_xray_best,
                    predicted_best,
                    xyz_best,
                    c_tuning_adjusted,
                ) = sa.simulated_annealing_modes_ho(
                    xyz_start,
                    displacements,
                    mode_indices,
                    target_for_sa,
                    reference_iam,
                    p.qvector,
                    p.th,
                    p.ph,
                    compton,
                    atomic,
                    pre_molecular,
                    p.sa_step_size_array,
                    bond_param_array,
                    angle_param_array,
                    torsion_param_array,
                    starting_temp,
                    nsteps,
                    p.inelastic,
                    p.pcd_mode,
                    p.ewald_mode,
                    p.bonds_bool,
                    p.angles_bool,
                    p.torsions_bool,
                    f_start,
                    f_xray_start,
                    predicted_start,
                    p.tuning_ratio_target,
                    p.c_tuning_initial,
                    n_tuning_update_freq=getattr(p, "n_tuning_update_freq", 0),
                    print_c_tuning_updates=(
                        getattr(p, "gpu_backend", "cpu") == "cpu"
                        and getattr(p, "verbose_bool", False)
                        and getattr(p, "n_tuning_update_freq", 0) > 0
                    ),
                    backend=getattr(p, "gpu_backend", "cpu"),
                    gpu_emulation=getattr(p, "gpu_emulation_bool", False),
                    gpu_chains=getattr(p, "gpu_chains", 1),
                    keep_on_device=use_gpu_persistent,
                    correction_factor_q=correction_factor_q,
                    elastic_ab_initio_correction=(
                        bool(abi_file) and abi_corr_mode == "elastic"
                    ),
                    gpu_starting_xyz_batch=gpu_start_batch,
                    gpu_per_chain_pool_picks=(
                        pool_picks if i == 0 and pool_picks is not None else None
                    ),
                )
                if use_gpu_multi_chain and getattr(sa, "last_chain_results", None):
                    multi_chain_state = sa.last_chain_results
                print("f_best (SA): %9.8f" % f_best)
                print("Updating tuning parameter...")
                print("c_tuning: %9.8f" % c_tuning)
                c_tuning = c_tuning_adjusted
                print("c_tuning_adjusted: %9.8f" % c_tuning_adjusted)
                # #region agent log
                try:
                    import json as _json
                    from time import time as _time
                    _bi = list(getattr(p, "bond_indices", [0, 5]))
                    _xyz = xyz_best
                    if hasattr(_xyz, "get"):
                        _xyz = _xyz.get()
                    _xyz = np.asarray(_xyz)
                    _c16_best = float(np.linalg.norm(_xyz[_bi[0]] - _xyz[_bi[1]]))
                    _chain = {}
                    _cr = getattr(sa, "last_chain_results", None)
                    if _cr is not None:
                        def _to_host(_a):
                            if hasattr(_a, "get"):
                                return _a.get()
                            return np.asarray(_a)
                        _fx = np.asarray(_to_host(_cr["f_xray_best_all"]), dtype=np.float64)
                        _fb = np.asarray(_to_host(_cr["f_best_all"]), dtype=np.float64)
                        _xyz_all = np.asarray(_to_host(_cr["xyz_best_all"]), dtype=np.float64)
                        _c16_all = np.linalg.norm(
                            _xyz_all[:, _bi[0], :] - _xyz_all[:, _bi[1], :], axis=1
                        )
                        _chain = {
                            "n_chains": int(_fx.size),
                            "fx_min": float(np.min(_fx)),
                            "fx_p10": float(np.percentile(_fx, 10)),
                            "fx_median": float(np.median(_fx)),
                            "fx_max": float(np.max(_fx)),
                            "n_fx_lt_0p01": int(np.sum(_fx < 0.01)),
                            "n_fx_still_1e10": int(np.sum(_fx >= 1e9)),
                            "c16_min": float(np.min(_c16_all)),
                            "c16_median": float(np.median(_c16_all)),
                            "c16_max": float(np.max(_c16_all)),
                            "c16_at_best_fx": float(_c16_all[int(np.argmin(_fx))]),
                            "f_at_best_fx": float(_fb[int(np.argmin(_fx))]),
                            "f_min": float(np.min(_fb)),
                        }
                        print(
                            "[GPU] chain χ² min/p10/med/max=%.4g/%.4g/%.4g/%.4g "
                            "n_lt_0.01=%d C1-C6 min/med/max=%.3f/%.3f/%.3f "
                            "returned_C1-C6=%.3f"
                            % (
                                _chain["fx_min"],
                                _chain["fx_p10"],
                                _chain["fx_median"],
                                _chain["fx_max"],
                                _chain["n_fx_lt_0p01"],
                                _chain["c16_min"],
                                _chain["c16_median"],
                                _chain["c16_max"],
                                _c16_best,
                            )
                        )
                    _logp = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "debug-3d2523.log",
                    )
                    with open(_logp, "a", encoding="utf-8") as _lf:
                        _lf.write(_json.dumps({
                            "sessionId": "3d2523",
                            "hypothesisId": "A-B-C-D",
                            "location": "wrap.py:post_phase",
                            "message": "phase finished",
                            "data": {
                                "backend": str(getattr(p, "gpu_backend", "cpu")),
                                "gpu_chains_cfg": int(getattr(p, "gpu_chains", 1)),
                                "use_gpu_multi_chain": bool(use_gpu_multi_chain),
                                "phase_i": int(i),
                                "nrestarts": int(p.nrestarts),
                                "kind": "SA" if i < p.nrestarts else "GA",
                                "nsteps": int(nsteps),
                                "starting_temp": float(starting_temp),
                                "c_tuning_passed_to_sa": float(p.c_tuning_initial),
                                "c_tuning_adjusted": float(c_tuning_adjusted),
                                "n_tuning_update_freq": int(getattr(p, "n_tuning_update_freq", 0)),
                                "f_best": float(f_best),
                                "f_xray_best": float(f_xray_best),
                                "c16_returned_xyz_best": _c16_best,
                                "chain_stats": _chain,
                            },
                            "timestamp": int(_time() * 1000),
                        }) + "\n")
                except Exception:
                    pass
                # #endregion

            if use_gpu_persistent:
                if hasattr(xyz_best, "get"):
                    xyz_best = xyz_best.get()
                if hasattr(predicted_best, "get"):
                    predicted_best = predicted_best.get()

            # Scale predicted output from 100% excitation level back to
            # the experimental excitation level so it matches the raw target.
            if p.mode == "normal":
                predicted_best = predicted_best * p.excitation_factor
                chain_results = getattr(sa, "last_chain_results", None)
                if (
                    chain_results is not None
                    and "predicted_best_all" in chain_results
                ):
                    chain_results["predicted_best_all"] = (
                        chain_results["predicted_best_all"] * p.excitation_factor
                    )

            ### analysis on xyz_best
            # In signal-only mode, skip geometry/HF analysis entirely.
            # Per-chain outputs (multi-chain block below) use this in every mode.
            rmsd_target_bool = True
            if signal_only_mode:
                bond_distance = 0.0
                angle_degrees = 0.0
                dihedral = 0.0
                rmsd = 0.0
                mapd = 0.0
                e_mol = 0.0
            else:
                # bond-length of interest
                bond_distance = np.linalg.norm(
                    xyz_best[p.bond_indices[0], :] - xyz_best[p.bond_indices[1], :]
                )
                # angle of interest
                p0 = np.array(xyz_best[p.angle_indices[0], :])
                p1 = np.array(xyz_best[p.angle_indices[1], :])  # central point
                p2 = np.array(xyz_best[p.angle_indices[2], :])
                angle_degrees = analysis.directional_angle_3d(p0, p1, p2, [0, 1, 0])
                # dihedral of interest
                p0 = np.array(xyz_best[p.dihedral_indices[0], :])
                p1 = np.array(xyz_best[p.dihedral_indices[1], :])
                p2 = np.array(xyz_best[p.dihedral_indices[2], :])
                p3 = np.array(xyz_best[p.dihedral_indices[3], :])
                dihedral = analysis.new_dihedral((p0, p1, p2, p3))
                if rmsd_target_bool:
                    # rmsd compared to target
                    # Kabsch rotation to target
                    rmsd, r = m.rmsd_kabsch(xyz_best, target_xyz, p.rmsd_indices)
                    # MAPD compared to target
                    mapd = m.mapd_function(xyz_best, target_xyz, p.rmsd_indices)
                    # save target xyz
                    m.write_xyz(
                        "%s/%s_target.xyz" % (p.results_dir, run_id),
                        ".dat file case: xyz_start (not target_xyz)",
                        atomlist,
                        target_xyz,
                    )
                else:
                    bond_distance, angle_degrees, dihedral = 0, 0, 0
                    rmsd, mapd, e_mol = 0, 0, 0
                # HF energy with PySCF
                if p.hf_energy and HAVE_PYSCF:
                    mol = gto.Mole()
                    arr = []
                    for i in range(len(atomlist)):
                        arr.append((atomlist[i], xyz_best[i]))
                    mol.atom = arr
                    mol.basis = "6-31g*"
                    mol.build()
                    rhf_mol = scf.RHF(mol)  # run RHF
                    e_mol = rhf_mol.kernel()
                else:
                    e_mol = 0
            # encode the analysis values into the xyz header
            header_str = "%12.8f %12.8f %12.8f %12.8f %12.8f %12.8f %12.8f %12.8f" % (
                f_xray_best,
                rmsd,
                bond_distance,
                angle_degrees,
                dihedral,
                e_mol,
                mapd,
                p.tuning_ratio_target_input,
            )
            chain_results = getattr(sa, "last_chain_results", None)
            multi_chain_mode = (
                chain_results is not None
                and "xyz_best_all" in chain_results
                and np.ndim(chain_results["xyz_best_all"]) == 3
                and chain_results["xyz_best_all"].shape[0] > 1
            )
            npz_mode = bool(getattr(p, "npz_mode_bool", False))

            def _assert_xyz_sane(xyz_arr: np.ndarray, label: str, max_abs_coord: float = 1e3):
                xyz_arr = np.asarray(xyz_arr, dtype=np.float64)
                if not np.isfinite(xyz_arr).all():
                    bad = np.argwhere(~np.isfinite(xyz_arr))
                    preview = bad[:10].tolist()
                    raise ValueError(
                        f"{label}: xyz contains non-finite values; "
                        f"{bad.shape[0]} non-finite entries (showing up to 10): {preview}"
                    )
                mabs = float(np.max(np.abs(xyz_arr))) if xyz_arr.size else 0.0
                if mabs > float(max_abs_coord):
                    raise ValueError(
                        f"{label}: xyz has an absurd coordinate magnitude: max(|coord|)={mabs:g} Å "
                        f"(threshold {max_abs_coord:g} Å). This usually indicates a numerical glitch."
                    )

            # In multi-chain mode, write all chains and do not emit a special
            # best-chain file; otherwise keep legacy single-output behavior.
            if multi_chain_mode:
                xyz_best_all = chain_results["xyz_best_all"]
                predicted_best_all = chain_results["predicted_best_all"]
                f_xray_best_all = chain_results["f_xray_best_all"]
                if hasattr(xyz_best_all, "get"):
                    xyz_best_all = xyz_best_all.get()
                else:
                    xyz_best_all = np.asarray(xyz_best_all)
                if hasattr(predicted_best_all, "get"):
                    predicted_best_all = predicted_best_all.get()
                else:
                    predicted_best_all = np.asarray(predicted_best_all)
                if hasattr(f_xray_best_all, "get"):
                    f_xray_best_all = f_xray_best_all.get()
                else:
                    f_xray_best_all = np.asarray(f_xray_best_all)
                f_best_all_np = chain_results.get("f_best_all", f_xray_best_all)
                if hasattr(f_best_all_np, "get"):
                    f_best_all_np = f_best_all_np.get()
                f_best_all_np = np.asarray(f_best_all_np, dtype=np.float64).reshape(-1)
                if not npz_mode:
                    print(
                        f"Writing outputs for {xyz_best_all.shape[0]} GPU chains "
                        "(no chain IDs in filenames)"
                    )
                diversity_stats = summarize_chain_diversity(
                    xyz_best_all,
                    rmsd_indices=p.rmsd_indices,
                    bond_indices=getattr(p, "bond_indices", None),
                )
                bond_label = "monitored bond"
                if (
                    getattr(p, "bond_indices", None) is not None
                    and len(p.bond_indices) >= 2
                ):
                    bond_label = (
                        f"bond atoms {int(p.bond_indices[0])}-"
                        f"{int(p.bond_indices[1])}"
                    )
                print_chain_diversity_summary(
                    diversity_stats, bond_label=bond_label
                )
                if npz_mode:
                    print(
                        f"Archiving outputs for {xyz_best_all.shape[0]} GPU chains "
                        f"(top {int(getattr(p, 'archive_top_m', 200))} per timestep)"
                    )
                    for chain_idx in range(xyz_best_all.shape[0]):
                        _assert_xyz_sane(
                            xyz_best_all[chain_idx],
                            f"chain[{chain_idx}] before archive",
                        )
                    signal_batch = _as_signal_batch(
                        predicted_best_all,
                        ewald_mode=bool(p.ewald_mode),
                        th=p.th,
                        ph=p.ph,
                    )
                    _write_timestep_archive(
                        p,
                        run_id,
                        atomlist,
                        xyz_best_all,
                        signal_batch,
                        f_xray_best_all,
                    )
                else:
                    filename_counts = {}
                    for chain_idx in range(xyz_best_all.shape[0]):
                        xyz_chain = xyz_best_all[chain_idx]
                        f_xray_chain = float(f_xray_best_all[chain_idx])
                        _assert_xyz_sane(xyz_chain, f"chain[{chain_idx}] before write_xyz")
    
                        # bond-length of interest
                        bond_distance_chain = np.linalg.norm(
                            xyz_chain[p.bond_indices[0], :] - xyz_chain[p.bond_indices[1], :]
                        )
                        # angle of interest
                        p0c = np.array(xyz_chain[p.angle_indices[0], :])
                        p1c = np.array(xyz_chain[p.angle_indices[1], :])  # central point
                        p2c = np.array(xyz_chain[p.angle_indices[2], :])
                        angle_degrees_chain = analysis.directional_angle_3d(
                            p0c, p1c, p2c, [0, 1, 0]
                        )
                        # dihedral of interest
                        p0c = np.array(xyz_chain[p.dihedral_indices[0], :])
                        p1c = np.array(xyz_chain[p.dihedral_indices[1], :])
                        p2c = np.array(xyz_chain[p.dihedral_indices[2], :])
                        p3c = np.array(xyz_chain[p.dihedral_indices[3], :])
                        dihedral_chain = analysis.new_dihedral((p0c, p1c, p2c, p3c))
                        if rmsd_target_bool:
                            rmsd_chain, _ = m.rmsd_kabsch(
                                xyz_chain, target_xyz, p.rmsd_indices
                            )
                            mapd_chain = m.mapd_function(
                                xyz_chain, target_xyz, p.rmsd_indices
                            )
                        else:
                            rmsd_chain, mapd_chain = 0.0, 0.0
                        e_mol_chain = 0.0  # per-chain HF not computed here
                        # Prior diagnostics at the reported structure (kernel formulas):
                        # f_best = chi2 + c * V_enabled, so c_eff = (f_best - chi2) / V_enabled.
                        v_bond_chain, v_angle_chain, v_tors_chain = mm_energy.mm_energy_terms(
                            xyz_chain, bond_param_array, angle_param_array, torsion_param_array
                        )
                        v_enabled_chain = (
                            (v_bond_chain if p.bonds_bool else 0.0)
                            + (v_angle_chain if p.angles_bool else 0.0)
                            + (v_tors_chain if p.torsions_bool else 0.0)
                        )
                        f_best_chain = float(f_best_all_np[chain_idx])
                        c_eff_chain = (
                            (f_best_chain - f_xray_chain) / v_enabled_chain
                            if v_enabled_chain > 0.0
                            else 0.0
                        )
    
                        header_str_chain = (
                            "%12.8f %12.8f %12.8f %12.8f %12.8f %12.8f %12.8f %12.8f"
                            " %.10e %.10e %.10e %.10e %.10e"
                            % (
                                f_xray_chain,
                                rmsd_chain,
                                bond_distance_chain,
                                angle_degrees_chain,
                                dihedral_chain,
                                e_mol_chain,
                                mapd_chain,
                                p.tuning_ratio_target_input,
                                f_best_chain,
                                v_bond_chain,
                                v_angle_chain,
                                v_tors_chain,
                                c_eff_chain,
                            )
                        )
                        f_chain_str = ("%10.8f" % f_xray_chain).zfill(12)
                        base_stub = "%s_%s" % (run_id, f_chain_str)
                        # Never overwrite: earlier passes may have written the same name.
                        count = filename_counts.get(base_stub, 0)
                        while True:
                            file_stub = (
                                base_stub if count == 0 else "%s_dup%d" % (base_stub, count)
                            )
                            count += 1
                            if not os.path.exists("%s/%s.xyz" % (p.results_dir, file_stub)):
                                break
                        filename_counts[base_stub] = count
                        m.write_xyz(
                            "%s/%s.xyz" % (p.results_dir, file_stub),
                            header_str_chain,
                            atomlist,
                            xyz_chain,
                        )
                        if p.write_dat_file_bool:
                            predicted_chain = predicted_best_all[chain_idx]
                            if p.ewald_mode:
                                predicted_chain = x.spherical_rotavg(
                                    predicted_chain, p.th, p.ph
                                )
                            np.savetxt(
                                "%s/%s.dat" % (p.results_dir, file_stub),
                                np.column_stack((p.qvector, predicted_chain)),
                            )
            else:
                ### write best structure to xyz file (single-chain/CPU behavior)
                f_best_str = ("%10.8f" % f_xray_best).zfill(12)
                _assert_xyz_sane(xyz_best, "best_structure before write_xyz")
                if npz_mode:
                    print("archiving best structure... (f: %10.8f)" % f_xray_best)
                else:
                    print("writing to xyz... (f: %10.8f)" % f_xray_best)
                    m.write_xyz(
                        "%s/%s_%s.xyz" % (p.results_dir, run_id, f_best_str),
                        header_str,
                        atomlist,
                        xyz_best,
                    )
            ### analysis values dictionary for final print out
            A = {
                "f_xray_best": "%10.8f" % f_xray_best,
                "rmsd": "%10.8f" % rmsd,
                "bond_distance": "%10.8f" % bond_distance,
                "angle_degrees": "%10.8f" % angle_degrees,
                "dihedral_degrees": "%10.8f" % dihedral,
                "energy_hf": "%10.8f" % e_mol,
                "mapd": "%10.8f" % mapd,
            }
            ### print analysis values
            print("################")
            print("Analysis values:")
            print("################")
            pprint.pprint(A)
            print("################")
            # also write final xyz as "result.xyz"
            # m.write_xyz("%s/%s_result.xyz" % (p.results_dir, run_id), "result", atomlist, xyz_best)
            # predicted data
            if p.ewald_mode:
                if npy_save:
                    np.save("%s/predicted_function.npy" % p.results_dir, predicted_best)
                predicted_best_r = x.spherical_rotavg(predicted_best, p.th, p.ph)
                predicted_best = predicted_best_r
            ### write predicted data to file, or into the NPZ archive
            if npz_mode and not multi_chain_mode:
                signal_batch = _as_signal_batch(
                    predicted_best,
                    ewald_mode=False,
                    th=p.th,
                    ph=p.ph,
                )
                _write_timestep_archive(
                    p,
                    run_id,
                    atomlist,
                    xyz_best,
                    signal_batch,
                    np.asarray([f_xray_best], dtype=np.float64),
                )
            elif p.write_dat_file_bool and not multi_chain_mode:
                np.savetxt(
                    "%s/%s_%s.dat" % (p.results_dir, run_id, f_best_str),
                    np.column_stack((p.qvector, predicted_best)),
                )
        return  # end function

    #####################################
    #####################################
    #####################################
    #####################################
    #####################################
    #####################################
