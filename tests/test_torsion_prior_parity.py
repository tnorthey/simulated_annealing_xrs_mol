"""Prior-energy parity tests for the MM terms used by simulated annealing.

1. The parameter arrays built by Wrapper.run_xyz_openff_mm_params (SDF route), evaluated
   with modules.mm_energy, reproduce OpenMM's bond, angle and periodic-torsion energies
   for the same OpenFF system, at the starting structure and at a twisted, ring-opened
   target frame. This pins the torsion convention: k[1 + cos(n*phi - delta)] with the
   OpenFF periodicity n and phase delta, no re-anchoring to the start.
2. The SA kernels (numba CPU loop and the batched array path) give the same energies
   as modules.mm_energy, term by term.
3. Geometry-derived torsion restraints (basic route) have their minimum, zero, at the
   structure they were built from.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import modules.mm_energy as mm_energy  # noqa: E402
from modules.mol import Xyz  # noqa: E402

SDF = os.path.join(ROOT, "sdf", "chd_start.sdf")
FF = os.path.join(ROOT, "forcefields", "openff_unconstrained-2.0.0.offxml")
START_XYZ = os.path.join(ROOT, "xyz", "start.xyz")
OPEN_XYZ = os.path.join(ROOT, "xyz", "target_traj094", "target_60.xyz")
KCAL_PER_KJ = 1.0 / 4.184


def _read_xyz(path):
    _, _, atoms, xyz = Xyz().read_xyz(path)
    return list(atoms), np.asarray(xyz, dtype=np.float64)


def _params_object(mm_method="sdf", bond_ignore=None):
    class P:
        start_xyz_file = START_XYZ
        start_sdf_file = SDF
        forcefield_file = FF
        mm_param_method = mm_method
        bond_ignore_array = (
            np.array([], dtype=np.int64) if bond_ignore is None else np.asarray(bond_ignore)
        )
        angle_ignore_array = np.array([], dtype=np.int64)
        torsion_ignore_array = np.array([], dtype=np.int64)
        hydrogen_force_constant_scale = 1.0

    return P()


@pytest.fixture(scope="module")
def openff_system():
    pytest.importorskip("openff.toolkit")
    openmm = pytest.importorskip("openmm")
    import modules.wrap as wrap

    if not wrap.HAVE_OPENFF:
        pytest.skip("OpenFF stack not importable in this environment")
    topology, system = wrap._mm_params().create_topology_from_sdf_robust(SDF, FF)
    return openmm, topology, system


@pytest.fixture(scope="module")
def sdf_params(openff_system):
    import modules.wrap as wrap

    p = wrap.Wrapper().run_xyz_openff_mm_params(_params_object("sdf"), START_XYZ)
    return p.bond_param_array, p.angle_param_array, p.torsion_param_array


def _openmm_energies_kcal(openmm, system, xyz_angstrom):
    """Energy of each bonded force class (kcal/mol) from an OpenMM Reference context."""
    system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    groups = {}
    for idx, force in enumerate(system.getForces()):
        force.setForceGroup(idx)
        groups.setdefault(type(force).__name__, set()).add(idx)
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(openmm.unit.Quantity(xyz_angstrom * 0.1, openmm.unit.nanometer))
    out = {}
    for name in ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce"):
        if name not in groups:
            out[name] = 0.0
            continue
        state = context.getState(getEnergy=True, groups=groups[name])
        out[name] = state.getPotentialEnergy().value_in_unit(
            openmm.unit.kilojoule_per_mole
        ) * KCAL_PER_KJ
    return out


@pytest.mark.unit
def test_sdf_route_keeps_openff_torsion_phase_and_periodicity(openff_system, sdf_params):
    _, _, system = openff_system
    _, _, tors = sdf_params
    assert tors.shape[1] == 7
    from openmm import PeriodicTorsionForce

    force = next(f for f in system.getForces() if isinstance(f, PeriodicTorsionForce))
    ref = []
    for idx in range(force.getNumTorsions()):
        i, j, k, l, n, phase, kt = force.getTorsionParameters(idx)
        ref.append((i, j, k, l, phase.value_in_unit(phase.unit), float(n)))
    assert len(ref) == len(tors)
    # Phases are not overwritten by the starting geometry and n is OpenFF's.
    ref = np.array(ref, dtype=np.float64)
    np.testing.assert_array_equal(tors[:, :4], ref[:, :4])
    np.testing.assert_allclose(tors[:, 6], ref[:, 5])
    assert set(np.unique(tors[:, 6]).astype(int)) <= {1, 2, 3, 4, 6}
    assert np.any(tors[:, 6] > 1), "expected some n > 1 terms in OpenFF CHD torsions"


@pytest.mark.unit
@pytest.mark.parametrize("xyz_path", [START_XYZ, OPEN_XYZ], ids=["start", "traj094_t60"])
def test_mm_energy_matches_openmm(openff_system, sdf_params, xyz_path):
    openmm, _, system = openff_system
    bonds, angles, tors = sdf_params
    _, xyz = _read_xyz(xyz_path)
    v_bond, v_angle, v_tors = mm_energy.mm_energy_terms(xyz, bonds, angles, tors)
    ref = _openmm_energies_kcal(openmm, system, xyz)
    np.testing.assert_allclose(v_bond, ref["HarmonicBondForce"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_angle, ref["HarmonicAngleForce"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_tors, ref["PeriodicTorsionForce"], rtol=1e-6, atol=1e-6)


def _kernel_energy(xyz, bonds, angles, tors, term, backend, gpu_emulation):
    """Prior energy of one term type as evaluated inside the SA loop (c = 1, one step)."""
    from modules.sa import Annealing
    from modules.x import Xray

    atoms = ["C"] * 6 + ["H"] * 8
    atomic_numbers = [6] * 6 + [1] * 8
    assert xyz.shape[0] == len(atoms)
    qvector = np.linspace(0.1, 8.0, 32)
    _, atomic_total, _, compton_total, pre_molecular = Xray().iam_calc(
        atomic_numbers, xyz, qvector, electron_mode=False, inelastic=False,
        compton_array=np.zeros((0,)),
    )
    natoms = xyz.shape[0]
    f_best, f_xray_best, *_ = Annealing().simulated_annealing_modes_ho(
        starting_xyz=xyz.copy(),
        displacements=np.zeros((1, natoms, 3)),
        mode_indices=np.array([0], dtype=np.int64),
        target_function=np.ones(len(qvector)),
        reference_iam=np.ones(len(qvector)),
        qvector=qvector,
        th=np.array([0.0, np.pi]),
        ph=np.array([0.0, np.pi]),
        compton=compton_total,
        atomic_total=atomic_total,
        pre_molecular=pre_molecular,
        step_size_array=np.array([0.0]),
        bond_param_array=bonds,
        angle_param_array=angles,
        torsion_param_array=tors,
        starting_temp=0.0,
        nsteps=1,
        inelastic=False,
        pcd_mode=False,
        ewald_mode=False,
        bonds_bool=term == "bond",
        angles_bool=term == "angle",
        torsions_bool=term == "torsion",
        c_tuning_initial=1.0,
        n_tuning_update_freq=0,
        backend=backend,
        gpu_emulation=gpu_emulation,
    )
    return float(f_best) - float(f_xray_best)


@pytest.mark.unit
@pytest.mark.parametrize("xyz_path", [START_XYZ, OPEN_XYZ], ids=["start", "traj094_t60"])
@pytest.mark.parametrize(
    "backend,gpu_emulation", [("cpu", False), ("cuda", True)], ids=["numba", "batched"]
)
def test_sa_kernel_matches_mm_energy(sdf_params, xyz_path, backend, gpu_emulation):
    bonds, angles, tors = sdf_params
    _, xyz = _read_xyz(xyz_path)
    expected = dict(
        zip(("bond", "angle", "torsion"), mm_energy.mm_energy_terms(xyz, bonds, angles, tors))
    )
    for term, value in expected.items():
        got = _kernel_energy(xyz, bonds, angles, tors, term, backend, gpu_emulation)
        np.testing.assert_allclose(got, value, rtol=1e-7, atol=1e-7, err_msg=term)


@pytest.mark.unit
def test_six_column_torsions_default_to_n_equals_one():
    _, xyz = _read_xyz(START_XYZ)
    tors7 = np.array([[0, 1, 2, 3, 0.4, 1.5, 1.0], [1, 2, 3, 4, np.pi, 0.7, 1.0]])
    tors6 = tors7[:, :6]
    np.testing.assert_allclose(
        mm_energy.torsion_energy(xyz, tors6), mm_energy.torsion_energy(xyz, tors7)
    )
    got = _kernel_energy(
        xyz, np.zeros((0, 4)), np.zeros((0, 5)), tors6, "torsion", "cpu", False
    )
    np.testing.assert_allclose(got, mm_energy.torsion_energy(xyz, tors7), rtol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize("have_openff", [True, False], ids=["openff_geometry", "light_geometry"])
def test_geometry_torsion_restraints_are_minimal_at_reference(monkeypatch, have_openff):
    import modules.wrap as wrap

    if have_openff and not wrap.HAVE_OPENFF:
        pytest.skip("OpenFF stack not importable in this environment")
    if not have_openff:
        monkeypatch.setattr(wrap, "HAVE_OPENFF", False, raising=True)
        monkeypatch.setattr(wrap, "openff_retreive_mm_params", None, raising=True)
    p = wrap.Wrapper().run_xyz_openff_mm_params(_params_object("basic"), START_XYZ)
    tors = p.torsion_param_array
    assert tors.shape[1] == 7
    np.testing.assert_array_equal(tors[:, 6], 1.0)
    _, xyz = _read_xyz(START_XYZ)
    # Every term is zero at the reference, so the total is zero ...
    assert mm_energy.torsion_energy(xyz, tors) == pytest.approx(0.0, abs=1e-10)
    # ... and twisting the structure raises it.
    rng = np.random.default_rng(0)
    xyz_twisted = xyz + rng.normal(scale=0.1, size=xyz.shape)
    assert mm_energy.torsion_energy(xyz_twisted, tors) > 1e-3


@pytest.mark.unit
def test_update_torsion_deltas_recentres_on_given_structure(openff_system, sdf_params):
    import modules.wrap as wrap

    _, _, tors = sdf_params
    _, xyz = _read_xyz(OPEN_XYZ)
    recentred = wrap._mm_params().update_torsion_deltas(tors, xyz)
    assert recentred.shape == (len(tors), 7)
    np.testing.assert_array_equal(recentred[:, 6], 1.0)
    assert mm_energy.torsion_energy(xyz, recentred) == pytest.approx(0.0, abs=1e-10)
    # The input array is not modified in place.
    assert np.any(tors[:, 6] > 1)


@pytest.mark.unit
def test_bond_ignore_cascade_on_sdf_route(openff_system):
    import modules.wrap as wrap

    p = wrap.Wrapper().run_xyz_openff_mm_params(
        _params_object("sdf", bond_ignore=[[0, 5]]), START_XYZ
    )
    pairs = {tuple(sorted(map(int, r[:2]))) for r in p.bond_param_array}
    assert (0, 5) not in pairs
    for row in p.angle_param_array:
        legs = {tuple(sorted((int(row[0]), int(row[1])))), tuple(sorted((int(row[1]), int(row[2]))))}
        assert (0, 5) not in legs
    for row in p.torsion_param_array:
        a = [int(v) for v in row[:4]]
        legs = {tuple(sorted((a[m], a[m + 1]))) for m in range(3)}
        assert (0, 5) not in legs
