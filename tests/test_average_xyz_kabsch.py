"""average_xyz.py must rotate each structure onto the reference, not away from it.

_kabsch_rotation used to return Vt.T @ U.T, the inverse of the optimal rotation for the
row-vector convention P @ R ~ Q, so "aligned" structures ended up further from the
reference and the Kabsch mean of a pool (the seed of each sequential time-step) was
built from misaligned copies.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "average_xyz", os.path.join(HERE, "..", "scripts", "python", "average_xyz.py")
)
average_xyz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(average_xyz)


def _rotation(axis, deg):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def test_kabsch_rotation_undoes_a_known_rotation():
    rng = np.random.default_rng(1)
    Q = rng.normal(size=(18, 3))
    Q -= Q.mean(axis=0)
    for deg in (2.0, 20.0, 120.0):
        P = Q @ _rotation([0.3, -0.5, 0.8], deg).T
        R = average_xyz._kabsch_rotation(P, Q)
        assert _rmsd(P @ R, Q) < 1e-10
        assert np.isclose(np.linalg.det(R), 1.0)


def test_align_to_reference_recovers_translated_rotated_copy():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(12, 3))
    moved = (ref - ref.mean(axis=0)) @ _rotation([1, 1, 0], 35.0).T + np.array([4.0, -2.0, 1.0])
    aligned = average_xyz.align_to_reference_kabsch(moved, ref)
    assert _rmsd(aligned, ref) < 1e-10
