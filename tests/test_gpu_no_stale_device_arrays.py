"""
Regression test: GPU phases must not use stale device copies of host arrays.

modules/sa.py used to cache host->device copies keyed on id(host_array). CPython
recycles the id of a freed object, so a new array of the same shape could be handed
the device copy of an old one. In production runs the per-call correction factor
(a fresh np.ones each phase) received the previous phase's target function, which
corrupted chi^2 for the whole greedy phase: about one phase in five never improved
on the annealing result.

Needs CuPy and a CUDA device: the CPU emulation backend passes numpy arrays through
unchanged and never used the cache.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

cp = pytest.importorskip("cupy")
try:
    _HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - any CUDA runtime failure means no usable device
    _HAVE_GPU = False

from modules.sa import Annealing  # noqa: E402
from modules.x import Xray  # noqa: E402

pytestmark = pytest.mark.skipif(not _HAVE_GPU, reason="needs a CUDA device")


@pytest.mark.unit
def test_repeated_gpu_phases_score_against_the_current_arrays():
    x = Xray()
    atomic_numbers = [6, 6, 1]
    xyz = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.6, 0.9, 0.0]])
    ref_xyz = xyz + np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]])
    q = np.linspace(0.2, 4.0, 16)
    kw = dict(electron_mode=False, inelastic=False, compton_array=np.zeros((0,)))
    iam, atomic_total, _mol, compton, pre_molecular = x.iam_calc(atomic_numbers, xyz, q, **kw)
    reference_iam = x.iam_calc(atomic_numbers, ref_xyz, q, **kw)[0]
    pcd_start = 100.0 * (iam / reference_iam - 1.0)

    rng = np.random.default_rng(0)
    a = Annealing()  # one object for all calls, as wrap.py uses it for every phase
    churn = []
    for call in range(40):
        target = rng.normal(0.0, 5.0, q.size)  # a new target object every call
        expected = float(np.mean((pcd_start - target) ** 2))
        # nsteps=1, zero step size, T=0: the only trial is the start itself, so the
        # returned chi^2 is the start's chi^2 against this call's target.
        out = a.simulated_annealing_modes_ho(
            starting_xyz=xyz.copy(),
            displacements=np.zeros((1, 3, 3)),
            mode_indices=np.array([0], dtype=np.int64),
            target_function=target,
            reference_iam=reference_iam,
            qvector=q,
            th=np.array([0.0, np.pi]),
            ph=np.array([0.0, np.pi]),
            compton=np.asarray(compton, dtype=np.float64),
            atomic_total=np.asarray(atomic_total, dtype=np.float64),
            pre_molecular=np.asarray(pre_molecular, dtype=np.float64),
            step_size_array=np.array([0.0]),
            bond_param_array=np.zeros((0, 4)),
            angle_param_array=np.zeros((0, 5)),
            torsion_param_array=np.zeros((0, 6)),
            starting_temp=0.0,
            nsteps=1,
            inelastic=False,
            pcd_mode=True,
            ewald_mode=False,
            bonds_bool=False,
            angles_bool=False,
            torsions_bool=False,
            f_start=1e10,
            f_xray_start=1e10,
            predicted_start=0,
            backend="cuda",
            gpu_emulation=False,
            gpu_chains=2,
            correction_factor_q=None,  # a fresh np.ones every call, as in production
        )
        f_xray_best = float(out[1])
        assert f_xray_best == pytest.approx(expected, rel=1e-9), (
            f"call {call}: GPU chi^2 {f_xray_best} != {expected} "
            "(a stale device array was used)"
        )
        # Free and allocate same-shape arrays between calls so that ids get recycled,
        # as they are between phases of a real run.
        churn = [np.empty(q.size) for _ in range(int(rng.integers(0, 4)))]
    del churn
