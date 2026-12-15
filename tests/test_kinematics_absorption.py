import numpy as np
import pytest

from src.kinematics.base_kinematics import NuclearRecoilKinematics
from src.kinematics.absorption_kinematics import AbsorptionKinematics
from src.kinematics.scattering_kinematics import ScatteringKinematics


@pytest.mark.parametrize("mX, mT", [
    (0.0, 40e9),
    (-1e6, 40e9),
    (40e6, 0.0),
    (40e6, -40e9),
])
def test_absorption_kinematics_mass_validation(mX, mT):
    with pytest.raises(ValueError):
        AbsorptionKinematics(mX=mX, mT=mT)

def test_absorption_kinematics_inheritance():
    kin = AbsorptionKinematics(mX=1e6, mT=1e12)
    assert isinstance(kin, NuclearRecoilKinematics)
    assert not isinstance(kin, ScatteringKinematics)

@pytest.mark.parametrize("mX, mT, expected_eV", [
    (10e6, 39.99e9, 1250.0),
    (40e6, 39.96e9, 20000.0),
    (40e6, 124.96e9, 6400.0),
])
def test_absorption_kinematics_recoil_energy(mX, mT, expected_eV):
    kin = AbsorptionKinematics(mX=mX, mT=mT)
    assert kin.ER == pytest.approx(expected_eV)

@pytest.mark.parametrize("mX, mT", [(10e6, 40e9),
                                    (40e6, 40e9),
                                    (40e6, 125e9)])
def test_absorption_kinematics_q_from_ER(mX, mT):
    """Verifies q(ER) in non-relativistic regime"""
    kin = AbsorptionKinematics(mX=mX, mT=mT)
    q_expected = mX * np.sqrt(1. / (1 + mX / mT))
    ratio = kin.q_from_ER(ER=kin.ER) / q_expected
    assert np.isclose(ratio, 1., rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("v", [0.0, np.array([0.0, 1e-4, 1e-3]),])
def test_absorption_kinematics_ER_bounds_are_identical(v):
    kin = AbsorptionKinematics(mX=40e6, mT=40e9)
    ER_min, ER_max = kin.ER_bounds(v)
    assert np.array_equiv(ER_min, ER_max)


@pytest.mark.parametrize("values", [
    0.0,
    np.array(0.0),
    [0.0, 1e-4, 1e-3],
    np.zeros(3, dtype=int),
])
@pytest.mark.parametrize("method", ["ER_min", "ER_max"])
def test_absorption_kinematics_array_inputs(values, method):
    kin = AbsorptionKinematics(mX=7e6, mT=122e9)

    result = getattr(kin, method)(values)
    expected = kin.ER

    assert np.shape(result) == np.shape(values)
    assert np.asarray(result).dtype.kind == "f"
    np.testing.assert_allclose(result, expected)

def test_absorption_recoil_independent_of_speed():
    kin = AbsorptionKinematics(40e6, 40e9)

    np.testing.assert_allclose(
        kin.ER_min(1e-5),
        kin.ER_min(1e-3),
    )

def test_absorption_kinematics_threshold_speed():
    kin = AbsorptionKinematics(mX=40e6, mT=40e9)
    assert kin.threshold_speed == 0.0

def test_absorption_q_from_ER_inverse_relation():
    """Verifies ER(q(ER)) in non-relativistic regime"""
    kin = AbsorptionKinematics(mX=40e6, mT=40e9)
    ER = kin.ER
    q = kin.q_from_ER(ER=ER)

    assert np.isclose(q**2/(2*kin.mT), ER)

def test_absorption_kinematic_equal_masses():
    """
    Check exact zero-velocity kinematics with a massless neutrino.
    """
    mass = 40e9 # eV
    kin = AbsorptionKinematics(mX=mass, mT=mass)

    recoil = kin.ER
    momentum = kin.q_from_ER(recoil)

    # Analytic results for mX == mT.
    assert np.isclose(recoil, mass / 4, rtol=1e-12, atol=1e-9)
    assert np.isclose(momentum, mass / np.sqrt(2), rtol=1e-12, atol=1e-9)
