"""Unit and physical-rate tests for coherent monochromatic NC absorption.

sigma_NC is Dror's target-independent per-nucleon input coefficient. Absolute
argon/xenon rates and cross-target matching use a common coefficient;
no target-specific conversion is made before checking the predictions.
Zero-speed rows are set to zero as a numerical convention.
"""

import numpy as np
import pytest

from src.detectors.detectors import IdealDetector
from src.halo.base_halo_distribution import IsotropicSpeedDistribution
from src.halo.shm import StandardHaloModel
from src.rates import RateCalculator
from scipy.constants import c, electron_volt
from src.analysis.experiment_matching import predict_counts_from_counts_match
from src.interactions.fermionic_absorption import (
    FermionicAbsorptionInteraction,
    VelocityBroadenedFermionicAbsorptionInteraction,
)
from src.interactions.particles import WIMP
from src.interactions.propagators import MassiveMediatorPropagator, PointLikePropagator
from src.kinematics.absorption_kinematics import (
    AbsorptionKinematics,
    VelocityBroadenedAbsorptionKinematics,
)
from src.kinematics.scattering_kinematics import ElasticKinematics, InelasticKinematics
from src.nuclei.base_nuclear_response import NuclearResponse, PointLikeNuclearResponse
from src.nuclei.form_factors import HelmFormFactor, TabulatedFormFactor
from src.nuclei.isotopes import Ar40, Xe131
from src.utils.constants import C_kmps


def make_interaction(nucleus=Ar40, sigma_NC=1e-40, **kwargs):
    wimp = WIMP(mass=40e6, spin=0.5)
    kin = AbsorptionKinematics(mX=wimp.mass, mT=nucleus.mass)
    return FermionicAbsorptionInteraction(
        wimp=wimp, nucleus=nucleus, kinematics=kin,
        sigma_NC=sigma_NC, **kwargs,
    )


@pytest.mark.parametrize("inelastic", [False, True])
def test_fermionic_absorption_scattering_kinematics_raises(inelastic):
    wimp = WIMP(mass=40e6, spin=0.5)
    if inelastic:
        kin = InelasticKinematics(mX=wimp.mass, mT=Ar40.mass, delta=1e3)
    else:
        kin = ElasticKinematics(mX=wimp.mass, mT=Ar40.mass)
    with pytest.raises(TypeError, match="AbsorptionKinematics"):
        FermionicAbsorptionInteraction(wimp=wimp, nucleus=Ar40, kinematics=kin)


@pytest.mark.parametrize("sigma", [-1e-40, np.nan, np.inf, -np.inf])
def test_fermionic_absorption_invalid_sigma_nc_raises(sigma):
    with pytest.raises(ValueError, match="Reference cross section"):
        make_interaction(sigma_NC=sigma)


@pytest.mark.parametrize("nucleus", [Ar40, Xe131])
def test_fermionic_absorption_sigma_reference_equals_sigma_nc(nucleus):
    interaction = make_interaction(nucleus=nucleus, sigma_NC=3e-40)
    assert interaction.sigma_reference == interaction.sigma_NC == 3e-40
    assert isinstance(interaction.nuclear_response, PointLikeNuclearResponse)
    assert isinstance(interaction.propagator, PointLikePropagator)


def test_fermionic_absorption_monochromatic_dsigma_shape_and_speeds():
    interaction = make_interaction()
    v = np.array([1e-4, 1e-3, 2e-3])
    ER = np.linspace(0.0, 2.0 * interaction.kin.ER, 1001)
    dsigma = interaction.dsigma_dER(v=v, ER=ER)
    assert dsigma.shape == (len(v), len(ER))
    assert np.count_nonzero(dsigma[0]) == 1
    assert np.argmax(dsigma[0]) == np.argmin(np.abs(ER - interaction.kin.ER))
    weighted = v[:, None] * dsigma
    np.testing.assert_allclose(
        weighted, np.broadcast_to(weighted[0], weighted.shape), rtol=1e-13, atol=0.0,
    )


@pytest.mark.parametrize("nucleus", [Ar40, Xe131])
@pytest.mark.parametrize("num", [2, 3, 17, 10000])
def test_fermionic_absorption_integrated_sigma_times_beta_recovers_coherent_coefficient(nucleus, num):
    interaction = make_interaction(nucleus=nucleus)
    v = np.array([1e-4, 1e-3, 2e-3])
    # ER_max defaults to E_abs: this explicitly tests the upper endpoint.
    np.testing.assert_allclose(
        v * interaction.integrate_sigma(v=v, num=num),
        nucleus.A**2 * interaction.sigma_NC, rtol=1e-13, atol=0.0,
    )


@pytest.mark.parametrize("relative_grid", [
    [0.0, 0.2, 0.9, 1.4, 2.0],  # Non-uniform; line between grid points.
    [1.0, 1.2, 1.5, 2.0],       # Line at the lower endpoint.
    [0.0, 0.1, 0.7, 1.0],       # Line at the upper endpoint.
])
def test_fermionic_absorption_delta_normalization_on_arbitrary_grids(relative_grid):
    interaction = make_interaction()
    ER = interaction.kin.ER * np.array(relative_grid)
    dsigma = interaction.dsigma_dER(v=np.array([1e-3]), ER=ER)
    np.testing.assert_allclose(
        1e-3 * np.trapezoid(dsigma, ER, axis=1),
        interaction.nucleus.A**2 * interaction.sigma_NC,
        rtol=1e-13, atol=0.0,
    )


@pytest.mark.parametrize("relative_grid", [[0.1, 0.5, 0.9], [1.1, 1.5, 2.0]])
def test_fermionic_absorption_line_outside_grid_returns_zero(relative_grid):
    interaction = make_interaction()
    ER = interaction.kin.ER * np.array(relative_grid)
    assert np.all(interaction.dsigma_dER(v=np.array([1e-3]), ER=ER) == 0.0)


def test_fermionic_absorption_nuclear_response_applied():
    # TabulatedFormFactor.response returns F^2; no extra squaring is needed.
    ff = TabulatedFormFactor(
        q=[0.0, 80e6], F=[0.5, 0.5], check_normalization=False,
    )
    interaction = make_interaction(nuclear_response=ff)
    np.testing.assert_allclose(
        1e-3 * interaction.integrate_sigma(v=np.array([1e-3])),
        interaction.nucleus.A**2 * interaction.sigma_NC / 4.0,
        rtol=1e-13, atol=0.0,
    )


def test_fermionic_absorption_arbitrary_nuclear_response_supported():
    class ConstantResponse(NuclearResponse):
        def response(self, q):
            return np.full_like(np.asarray(q), 0.3, dtype=float)

    interaction = make_interaction(nuclear_response=ConstantResponse())
    np.testing.assert_allclose(
        1e-3 * interaction.integrate_sigma(v=np.array([1e-3])),
        0.3 * interaction.nucleus.A**2 * interaction.sigma_NC,
        rtol=1e-13, atol=0.0,
    )


def test_fermionic_absorption_propagator_applied_at_true_line():
    inter_no_prop = make_interaction()
    ER = inter_no_prop.kin.ER
    q = inter_no_prop.kin.q_from_ER(ER=ER)
    # propagator with response = 1/4,
    # q_abs = m_chi = mediator_mass.
    inter_prop = make_interaction(
        propagator=MassiveMediatorPropagator(mediator_mass=q),
    )

    ER = inter_prop.kin.ER * np.array([0.0, 0.8, 1.4, 2.0])
    dsigma_nopr = inter_no_prop.dsigma_dER(v=np.array([1e-3]), ER=ER)
    dsigma_prop = inter_prop.dsigma_dER(v=np.array([1e-3]), ER=ER)
    # check ratio of dsigma_dER where non-zero
    ratio = dsigma_nopr[0][1] / dsigma_prop[0][1]
    assert np.allclose(ratio, 4., atol=1e-6, rtol=1e-6)
    # check total cross section
    np.testing.assert_allclose(
        1e-3 * np.trapezoid(dsigma_prop, ER, axis=1),
        inter_prop.nucleus.A**2 * inter_prop.sigma_NC / 4.0,
        rtol=1e-13, atol=0.0,
    )


def test_fermionic_absorption_scattering_mask_is_not_applied(monkeypatch):
    interaction = make_interaction()
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Scattering masking must not be called.")
    monkeypatch.setattr(interaction, "_apply_mask_to_dsigmadER", fail_if_called)
    ER = interaction.kin.ER * np.array([0.0, 0.8, 1.4, 2.0])
    dsigma = interaction.dsigma_dER(v=np.array([1e-3]), ER=ER)
    assert np.count_nonzero(dsigma) == 1


@pytest.mark.parametrize("v, ER", [
    ([], [0.0, 1.0]), ([1e-3], []), ([], []),
])
def test_fermionic_absorption_empty_inputs_raise(v, ER):
    with pytest.raises(ValueError, match="non-empty"):
        make_interaction().dsigma_dER(v=np.array(v), ER=np.array(ER))


@pytest.mark.parametrize("ER", [
    [0.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0, 1.0],
    [0.0, np.nan], [0.0, np.inf], [[0.0, 1.0], [2.0, 3.0]],
])
def test_fermionic_absorption_invalid_energy_grid_raises(ER):
    with pytest.raises(ValueError):
        make_interaction().dsigma_dER(v=np.array([1e-3]), ER=np.array(ER))


@pytest.mark.parametrize("v", [[-1e-3], [np.nan], [np.inf], 1e-3, [[1e-3]]])
def test_fermionic_absorption_invalid_speed_grid_raises(v):
    with pytest.raises(ValueError):
        make_interaction().dsigma_dER(v=np.array(v), ER=np.array([0.0, 1.0]))


@pytest.mark.parametrize("v", [[0.0], [0.0, 1e-4, 1e-3]])
def test_fermionic_absorption_zero_speed_returns_zero_without_warnings(v):
    """Zero-speed rows are finite and zero; positive-speed rows keep Dror normalization."""
    interaction = make_interaction()
    v = np.asarray(v, dtype=float)
    ER = np.linspace(0.0, 2.0 * interaction.kin.ER, 1001)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        dsigma = interaction.dsigma_dER(v=v, ER=ER)
    assert dsigma.shape == (v.size, ER.size)
    assert np.all(np.isfinite(dsigma))
    assert np.all(dsigma[v == 0.0] == 0.0)

    positive = v > 0.0
    if np.any(positive):
        np.testing.assert_allclose(
            v[positive] * np.trapezoid(dsigma[positive], ER, axis=1),
            interaction.nucleus.A**2 * interaction.sigma_NC,
            rtol=1e-13,
            atol=0.0,
        )


def test_fermionic_absorption_zero_sigma_nc():
    interaction = make_interaction(sigma_NC=0.0)
    assert np.all(interaction.integrate_sigma(v=np.array([1e-4, 1e-3])) == 0.0)

class TriangularSpeedHalo(IsotropicSpeedDistribution):
    """Normalized toy halo: g(v)=2*v/V^2 on (0,V], <v>=2*V/3."""
    def __init__(self, maximum_speed):
        self._maximum_speed = maximum_speed

    @property
    def maximum_speed(self):
        return self._maximum_speed

    def velocity_pdf(self, v):
        v = np.asarray(v, dtype=float)
        result = np.zeros_like(v)
        mask = (v > 0) & (v <= self.maximum_speed)
        result[mask] = 1.0 / (2.0 * np.pi * self.maximum_speed**2 * v[mask])
        return result


@pytest.mark.parametrize("nucleus", [Ar40, Xe131])
@pytest.mark.parametrize("maximum_speed, use_helm", [
    (300.0, False),
    (600.0, False),
    (600.0, True),
])
def test_fermionic_absorption_counts_recover_dror_rate(nucleus, maximum_speed, use_helm):
    sigma_NC = 2e-48  # Per-nucleon coefficient of Dror Eq. (3.7), in cm^2.
    response = HelmFormFactor(nucleus) if use_helm else None
    interaction = make_interaction(
        nucleus=nucleus, sigma_NC=sigma_NC, nuclear_response=response,
    )
    detector = IdealDetector(nucleus=nucleus, mass_kg=2.0, exposure_days=3.0)
    rate = RateCalculator(
        halo=TriangularSpeedHalo(maximum_speed), interaction=interaction,
        detector=detector, rho_dm=0.4e9,
    )
    # Compute the physical count independently of RateCalculator's density
    # and the detector's target-count and time-conversion properties.
    n_chi_cm3 = 0.4 / 0.040
    target_mass_kg = nucleus.mass * electron_volt / c**2
    n_targets = 2.0 / target_mass_kg
    exposure_s = 3.0 * 86400.0
    expected = (
        n_chi_cm3 * (100.0*c) * sigma_NC * nucleus.A**2
        * n_targets * exposure_s
    )
    if use_helm:
        # Use the same HelmFormFactor implementation as the interaction.
        helm = HelmFormFactor(nucleus=nucleus)
        mX = interaction.mass_wimp
        mT = nucleus.mass
        # The form factor is evaluated at q_abs from
        # exact absorption energy in the non-relativistic regime
        # q_abs = m_chi * sqrt(1 / (1 + mX/mT)).
        q = mX * np.sqrt(1. / (1 + mX / mT))
        expected *= helm.response(q=q)
    np.testing.assert_allclose(rate.expected_counts(num=501), expected,
                               rtol=1e-11, atol=0.0)


def test_fermionic_absorption_target_matching_transfers_one_nucleon_coefficient():
    """Infer sigma_NC in Ar and transfer that same coefficient to Xe."""
    detector_ar = IdealDetector(nucleus=Ar40, mass_kg=2.0, exposure_days=3.0)
    detector_xe = IdealDetector(nucleus=Xe131, mass_kg=4.0, exposure_days=5.0)
    rate_ar = RateCalculator(
        halo=TriangularSpeedHalo(600.0),
        interaction=make_interaction(nucleus=Ar40, sigma_NC=1e-48),
        detector=detector_ar, rho_dm=0.4e9,
    )
    # Different numerical reference values exercise the utility's inference
    # and scaling, rather than relying on identical initial normalizations.
    interaction_xe = make_interaction(nucleus=Xe131, sigma_NC=3e-48)
    counts_ar = 7.0
    prediction = predict_counts_from_counts_match(
        rate_calculator_a=rate_ar, counts_a=counts_ar,
        detector_b=detector_xe, interaction_b=interaction_xe,
    )
    expected = counts_ar * (4.0*5.0)/(2.0*3.0) * (
        Xe131.A**2 / Xe131.mass
    ) / (Ar40.A**2 / Ar40.mass)
    np.testing.assert_allclose(prediction, expected, rtol=1e-11, atol=0.0)


@pytest.mark.parametrize("threshold_factor", [0.9, 1.1])
def test_fermionic_absorption_detector_threshold_selects_the_line(threshold_factor):
    interaction = make_interaction(sigma_NC=2e-48)
    detector = IdealDetector(
        nucleus=Ar40, mass_kg=1.0, exposure_days=1.0,
        threshold_energy=threshold_factor*interaction.kin.ER,
    )
    rate = RateCalculator(
        halo=TriangularSpeedHalo(600.0), interaction=interaction,
        detector=detector, rho_dm=0.4e9,
    )
    counts = rate.expected_counts(num=501)
    if threshold_factor > 1.0:
        assert counts == 0.0
    else:
        expected = (
            (0.4/0.040) * (100.0*c) * 2e-48 * Ar40.A**2
            / (Ar40.mass*electron_volt/c**2) * 86400.0
        )
        np.testing.assert_allclose(counts, expected, rtol=1e-11, atol=0.0)


def test_fermionic_absorption_coefficient_recovers_same_rate_for_different_halos():
    interaction = make_interaction()
    detector = IdealDetector(nucleus=interaction.nucleus, mass_kg=1.0, exposure_days=1.0)
    counts = [RateCalculator(
        halo=TriangularSpeedHalo(vmax), interaction=interaction,
        detector=detector,
    ).expected_counts(num=501) for vmax in [200.0, 800.0]]
    np.testing.assert_allclose(counts[0], counts[1], rtol=1e-11, atol=0.0)


# ------------------------------------------------
# Velocity Broadened Fermionic Absorption Tests
# ------------------------------------------------

def test_velocity_broadened_absorption_rate_matches_dror_appendix_a6():
    """Compare RateCalculator to an independent evaluation of Dror Eq. (A.6)."""
    m_chi = 40.0e6  # eV
    sigma_NC = 2.0e-48  # cm^2
    rho_chi = 0.4e9  # eV/cm^3
    v_max = 600.0  # km/s
    kinematics = VelocityBroadenedAbsorptionKinematics(
        mX=m_chi, mT=Ar40.mass,
    )
    interaction = VelocityBroadenedFermionicAbsorptionInteraction(
        wimp=WIMP(mass=m_chi, spin=0.5),
        nucleus=Ar40,
        kinematics=kinematics,
        sigma_NC=sigma_NC,
    )
    halo = TriangularSpeedHalo(v_max)
    rate = RateCalculator(
        halo=halo, interaction=interaction, rho_dm=rho_chi,
    )

    # Resolve the full kinematic width around the zero-speed line.
    ER_line = kinematics.ER_min(0.0)
    ER = np.linspace(ER_line - 120.0, ER_line + 120.0, 25)
    actual = rate.dRdER(ER=ER, num=2001)

    # For g(v)=2v/v_max^2, eta(beta_min)=integral g_beta/beta d beta
    # is analytic. This evaluates Eq. (A.6) without using dsigma_dER.
    q = np.sqrt(2.0 * Ar40.mass * ER)
    p_nu_squared = 2.0 * m_chi * q - 2.0 * ER * (Ar40.mass + q)
    p_nu = np.sqrt(np.maximum(p_nu_squared, 0.0))
    # The interaction masks with the exact relativistic bounds, so the
    # reference uses the exact v_min. Eq. (A.3) agrees with it at O(v).
    beta_min = kinematics.vmin_from_ER(ER)
    beta_min_A3 = np.abs(ER + q - m_chi) / m_chi
    bulk = beta_min < 0.8 * v_max / C_kmps
    np.testing.assert_allclose(beta_min_A3[bulk], beta_min[bulk],
                               rtol=0.0, atol=1e-6)
    v_min_kmps = beta_min * C_kmps
    eta_beta = C_kmps * np.maximum(
        2.0 * (v_max - v_min_kmps) / v_max**2,
        0.0,
    )
    prefactor = (
        sigma_NC * Ar40.A**2 * Ar40.mass * q
        / (2.0 * m_chi**2 * np.where(p_nu > 0.0, p_nu, 1.0))
    )
    expected = (
        (rho_chi / m_chi) * (C_kmps * 1.0e5)
        * prefactor * eta_beta
    )
    expected = np.where(p_nu > 0.0, expected, 0.0)

    # Percent-level tolerance: the trapezoidal error on the step at v_min
    # scales as 1/num (about 3e-3 at num=2001).
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=0.0)


def test_velocity_broadened_absorption_integrated_rate_recovers_monochromatic_limit():
    """The broadened line area should approach Dror's leading-order rate."""
    m_chi = 40.0e6  # eV
    rho_chi = 0.4e9  # eV/cm^3
    kinematics = VelocityBroadenedAbsorptionKinematics(
        mX=m_chi, mT=Ar40.mass,
    )
    interaction = VelocityBroadenedFermionicAbsorptionInteraction(
        wimp=WIMP(mass=m_chi, spin=0.5),
        nucleus=Ar40,
        kinematics=kinematics,
        sigma_NC=2.0e-48,
    )
    v_max = 600.0  # km/s
    halo = TriangularSpeedHalo(v_max)
    rate = RateCalculator(
        halo=halo, interaction=interaction, rho_dm=rho_chi,
    )

    beta_max = v_max / C_kmps
    ER = np.linspace(
        kinematics.ER_min(beta_max),
        kinematics.ER_max(beta_max),
        1001,
    )
    broadened_rate = rate.dRdER(ER=ER, num=2001)
    integrated_rate = np.trapezoid(broadened_rate, ER)

    # Leading-order, point-like rate per target nucleus (Dror Eq. 3.7).
    leading_order_rate = (
        (rho_chi / m_chi) * (C_kmps * 1.0e5) * interaction.sigma_A
    )
    np.testing.assert_allclose(
        integrated_rate, leading_order_rate, rtol=3e-3, atol=0.0,
    )


def dror_p_nu(ER, m_chi, m_target):
    """Neutrino momentum of Dror et al., Eq. (A.4), in eV."""
    q = np.sqrt(2.0 * m_target * ER)
    return np.sqrt(np.maximum(2.0 * m_chi * q - 2.0 * ER * (m_target + q), 0.0))


def make_broadened_interaction(nucleus=Ar40, m_chi=40.0e6, sigma_NC=2.0e-48):
    kinematics = VelocityBroadenedAbsorptionKinematics(
        mX=m_chi, mT=nucleus.mass,
    )
    interaction = VelocityBroadenedFermionicAbsorptionInteraction(
        wimp=WIMP(mass=m_chi, spin=0.5),
        nucleus=nucleus,
        kinematics=kinematics,
        sigma_NC=sigma_NC,
    )
    return kinematics, interaction


def test_velocity_broadened_absorption_requires_broadened_kinematics():
    with pytest.raises(TypeError):
        VelocityBroadenedFermionicAbsorptionInteraction(
            wimp=WIMP(mass=40.0e6, spin=0.5),
            nucleus=Ar40,
            kinematics=AbsorptionKinematics(mX=40.0e6, mT=Ar40.mass),
        )


@pytest.mark.parametrize("sigma", [-1e-40, np.nan, np.inf, -np.inf])
def test_velocity_broadened_absorption_invalid_sigma_nc_raises(sigma):
    with pytest.raises(ValueError, match="Reference cross section"):
        make_broadened_interaction(sigma_NC=sigma)


def test_velocity_broadened_absorption_kinematics_line_and_effective_mass():
    """v=0 gives the monochromatic line; bounds do not depend on m_nu_eff.

    Checked for two targets and two DM masses, including m_chi = 200 MeV.
    """
    beta = np.array([0.0, 1.0e-4, 1.0e-3, 2.6e-3])
    for nucleus, m_chi in ((Ar40, 40.0e6), (Ar40, 200.0e6), (Xe131, 200.0e6)):
        monochromatic = AbsorptionKinematics(mX=m_chi, mT=nucleus.mass)
        bounds = []
        for m_nu_eff in (1.0e-3, 0.1, 10.0):
            kinematics = VelocityBroadenedAbsorptionKinematics(
                mX=m_chi, mT=nucleus.mass, m_nu_eff=m_nu_eff,
            )
            line = np.array([kinematics.ER_min(0.0), kinematics.ER_max(0.0)])
            np.testing.assert_allclose(line, monochromatic.ER, rtol=1e-12)
            assert kinematics.threshold_speed == 0.0
            bounds.append(np.concatenate(kinematics.ER_bounds(beta)))

        for other in bounds[1:]:
            np.testing.assert_allclose(other, bounds[0], rtol=0.0, atol=1e-6)


def test_velocity_broadened_absorption_dsigma_is_masked_outside_bounds():
    """dsigma_dER is the Eq. (A.6) kernel inside the bounds, zero outside."""
    kinematics, interaction = make_broadened_interaction()
    ER_line = kinematics.ER_min(0.0)
    ER = np.linspace(ER_line - 100.0, ER_line + 100.0, 81)
    beta = np.array([0.0, 1.0e-4, 1.0e-3, 2.0e-3])
    dsigma = interaction.dsigma_dER(v=beta, ER=ER)

    np.testing.assert_array_equal(dsigma[0], 0.0)

    q = np.sqrt(2.0 * Ar40.mass * ER)
    p_nu = dror_p_nu(ER, 40.0e6, Ar40.mass)
    kernel = interaction.sigma_A * Ar40.mass * q / (2.0 * 40.0e6**2 * p_nu)
    for row, b in zip(dsigma[1:], beta[1:]):
        inside = (ER >= kinematics.ER_min(b)) & (ER <= kinematics.ER_max(b))
        assert np.any(inside) and np.any(~inside)
        np.testing.assert_array_equal(row[~inside], 0.0)
        np.testing.assert_allclose(row[inside], kernel[inside] / b**2,
                                   rtol=1e-12, atol=0.0)


def test_velocity_broadened_absorption_finite_mass_correction_coefficient():
    """Regression test for the O(m_chi/m_A) integrated-rate correction.

    delta(m_chi) = R_broadened / R_mono - 1, with R_mono the leading-order
    point-like rate of Dror Eq. (3.7). Expanding the line area of
    Eq. (A.6) gives delta = -3/2 * x + O(x^2), with x = m_chi / m_A.
    A linear fit of delta/x in x must extrapolate to -3/2 at x -> 0.
    Residual O(v^2) terms (a few 1e-6 in delta) limit the accuracy at
    the smallest masses, hence the percent-level tolerance.
    """
    rho_chi = 0.4e9  # eV/cm^3
    v_max = 600.0  # km/s
    beta_max = v_max / C_kmps
    halo = TriangularSpeedHalo(v_max)

    m_chi_values = np.array([25.0e6, 50.0e6, 100.0e6, 200.0e6])  # eV
    x = m_chi_values / Ar40.mass
    delta = []
    for m_chi in m_chi_values:
        kinematics, interaction = make_broadened_interaction(m_chi=m_chi)
        rate = RateCalculator(
            halo=halo, interaction=interaction, rho_dm=rho_chi,
        )
        ER = np.linspace(
            kinematics.ER_min(beta_max), kinematics.ER_max(beta_max), 1001,
        )
        broadened_rate = np.trapezoid(rate.dRdER(ER=ER, num=2001), ER)
        monochromatic_rate = (
            (rho_chi / m_chi) * (C_kmps * 1.0e5) * interaction.sigma_A
        )
        delta.append(broadened_rate / monochromatic_rate - 1.0)
    delta = np.array(delta)

    assert np.all(delta < 0.0)
    slope, coefficient = np.polyfit(x, delta / x, 1)
    np.testing.assert_allclose(coefficient, -1.5, rtol=1e-2, atol=0.0)


def test_velocity_broadened_absorption_p_nu_positive_inside_exact_bounds():
    """The approximate p_nu^2 > 0 guard never excludes allowed recoils.

    dsigma_dER sets the kernel to zero where Dror's p_nu^2 (Eq. A.4)
    is not positive. For representative masses (40 and 200 MeV on Ar40,
    200 MeV on Xe131), p_nu^2 is evaluated throughout the exact recoil
    interval, up to beta = 0.01 (well above the galactic escape speed),
    on two recoil grids (2001 and 20001 points).
    No allowed recoil has p_nu^2 <= 0, so the extra cutoff removes no
    part of the spectrum and its contribution to the integrated rate is
    exactly zero; the minimum of p_nu^2 is stable under grid refinement.
    """
    beta = np.linspace(1.0e-5, 1.0e-2, 101)
    for nucleus, m_chi in ((Ar40, 40.0e6), (Ar40, 200.0e6), (Xe131, 200.0e6)):
        kinematics, interaction = make_broadened_interaction(
            nucleus=nucleus, m_chi=m_chi,
        )
        min_p_nu_squared = []
        for num_ER in (2001, 20001):
            ER = np.linspace(
                kinematics.ER_min(beta[-1]), kinematics.ER_max(beta[-1]),
                num_ER,
            )
            allowed = interaction.kinematic_mask(v=beta, ER=ER)
            assert np.any(allowed)

            p_nu_squared = np.broadcast_to(
                dror_p_nu(ER, m_chi, nucleus.mass)**2, allowed.shape,
            )
            excluded_by_guard = allowed & (p_nu_squared <= 0.0)
            assert not np.any(excluded_by_guard)
            min_p_nu_squared.append(np.min(p_nu_squared[allowed]))

            dsigma = interaction.dsigma_dER(v=beta, ER=ER)
            assert np.all(dsigma[allowed] > 0.0)
            np.testing.assert_array_equal(dsigma[~allowed], 0.0)

        assert min_p_nu_squared[0] > 0.99 * m_chi**2
        np.testing.assert_allclose(min_p_nu_squared[1], min_p_nu_squared[0],
                                   rtol=1e-3, atol=0.0)


def test_velocity_broadened_absorption_expected_counts_converged_at_num_5000():
    """expected_counts with the recommended num=5000 is converged.

    Compared with num=10000 for 40 and 200 MeV on Ar40, for the standard
    halo and the boosted halo of the DarkSide benchmark, with a Helm form
    factor. Measured differences are below 5e-4.
    """
    detector = IdealDetector(
        nucleus=Ar40, mass_kg=1.0, exposure_days=1.0,
        threshold_energy=0.6e3,  # eVnr
    )
    halos = (
        StandardHaloModel(),
        StandardHaloModel(v0=220.0, vesc=550.0).boost(vboost=240.0),
    )
    for m_chi in (40.0e6, 200.0e6):
        kinematics = VelocityBroadenedAbsorptionKinematics(
            mX=m_chi, mT=Ar40.mass,
        )
        interaction = VelocityBroadenedFermionicAbsorptionInteraction(
            wimp=WIMP(mass=m_chi, spin=0.5),
            nucleus=Ar40,
            kinematics=kinematics,
            sigma_NC=1.0e-48,
            nuclear_response=HelmFormFactor(Ar40),
        )
        for halo in halos:
            rate = RateCalculator(
                halo=halo, interaction=interaction, detector=detector,
                rho_dm=0.4e9,
            )
            counts_5000 = rate.expected_counts(num=5000)
            counts_10000 = rate.expected_counts(num=10000)
            np.testing.assert_allclose(counts_5000, counts_10000,
                                       rtol=1e-3, atol=0.0)


# ---------------------------------------------------
# Rate and total cross section literature benchmarks
# ---------------------------------------------------

def test_fermionic_absorption_dror_darkside_sigma_nc_at_40_mev():
    """Literature benchmark for NC absorption in DarkSide-50.

    Dror, Elor and McGehee, arXiv:1908.10861v2:
    Eq. (3.7), Fig. 4, and Table 3. The curve uses a ten-event criterion;
    it is not an experimental confidence-level limit. Count inference returns
    the per-nucleon sigma_NC directly, without a nuclear-mass conversion.
    The graph ordinate is an approximate reading, not a tabulated datum.
    """
    wimp = WIMP(mass=40.0e6, spin=0.5)  # eV
    kin = AbsorptionKinematics(mX=wimp.mass, mT=Ar40.mass)

    # Table 3 fixes the product M*T = 6786 kg day.
    # Only that product matters; the split below is bookkeeping.
    detector = IdealDetector(
        nucleus=Ar40,
        mass_kg=46.0,
        exposure_days=6786.0 / 46.0,
        threshold_energy=0.6e3,  # eVnr
    )
    assert kin.ER > detector.threshold_energy

    # Target-independent per-nucleon reference coefficient, in cm^2.
    sigma_NC_reference_cm2 = 1.0e-48
    interaction = FermionicAbsorptionInteraction(
        wimp=wimp,
        nucleus=Ar40,
        kinematics=kin,
        sigma_NC=sigma_NC_reference_cm2,
        nuclear_response=HelmFormFactor(Ar40),
    )
    halo = StandardHaloModel(v0=220.0, vesc=550.0).boost(vboost=240.0)
    calculator = RateCalculator(
        halo=halo,
        interaction=interaction,
        detector=detector,
        rho_dm=0.4e9,  # eV/cm^3 = 0.4 GeV/cm^3
    )

    sigma_nc_for_ten_events = calculator.expected_cross_section_from_counts(
        counts=10.0, num=1000,
    )

    # Approximate, independently read graph ordinate; not an exact datum.
    # Allow graph-reading and nuclear-parameterization differences.
    sigma_nc_fig4_cm2 = 2.8e-48
    np.testing.assert_allclose(
        sigma_nc_for_ten_events,
        sigma_nc_fig4_cm2,
        rtol=0.10,
        atol=0.0,
    )


def test_velocity_broadened_absorption_dror_darkside_sigma_nc_at_40_mev():
    """Literature benchmark for the velocity-broadened model in DarkSide-50.

    Same setup as the monochromatic benchmark above (Dror, Elor and
    McGehee, arXiv:1908.10861v2, Eq. (3.7), Fig. 4 and Table 3).
    Velocity broadening only redistributes the line over about 150 eV and
    changes its area by O(m_chi/m_A), so the ten-event sigma_NC must agree
    with the same Fig. 4 reading within the same tolerance.
    expected_counts uses num=5000, as recommended for this model.
    """
    wimp = WIMP(mass=40.0e6, spin=0.5)  # eV
    kin = VelocityBroadenedAbsorptionKinematics(mX=wimp.mass, mT=Ar40.mass)

    # Table 3 fixes the product M*T = 6786 kg day.
    detector = IdealDetector(
        nucleus=Ar40,
        mass_kg=46.0,
        exposure_days=6786.0 / 46.0,
        threshold_energy=0.6e3,  # eVnr
    )
    assert kin.ER_min(0.0) > detector.threshold_energy

    interaction = VelocityBroadenedFermionicAbsorptionInteraction(
        wimp=wimp,
        nucleus=Ar40,
        kinematics=kin,
        sigma_NC=1.0e-48,
        nuclear_response=HelmFormFactor(Ar40),
    )
    halo = StandardHaloModel(v0=220.0, vesc=550.0).boost(vboost=240.0)
    calculator = RateCalculator(
        halo=halo,
        interaction=interaction,
        detector=detector,
        rho_dm=0.4e9,  # eV/cm^3 = 0.4 GeV/cm^3
    )

    sigma_nc_for_ten_events = calculator.expected_cross_section_from_counts(
        counts=10.0, num=5000,
    )

    # Same approximate Fig. 4 reading as the monochromatic benchmark.
    sigma_nc_fig4_cm2 = 2.8e-48
    np.testing.assert_allclose(
        sigma_nc_for_ten_events,
        sigma_nc_fig4_cm2,
        rtol=0.10,
        atol=0.0,
    )
