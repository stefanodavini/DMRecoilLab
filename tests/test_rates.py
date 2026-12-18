from src.halo.shm import StandardHaloModel
from src.halo.mono_speed_distribution import MonoSpeedDistribution
from src.utils.factory import create_interaction_si
from src.utils.conversions import convert_from_kmps_to_beta
from src.utils.constants import KM_TO_M, CM_TO_M
from src.interactions.si import SIInteraction
from src.interactions.particles import WIMP
from src.nuclei.nucleus import Nucleus
from src.nuclei.isotopes import Ar40, Xe131
from src.detectors.detectors import IdealDetector
from src.rates import RateCalculator

import numpy as np
import pytest

def _initialize_si_elastic(wimp: WIMP,
                           target: Nucleus,
                           sigma_p=1e-45) -> SIInteraction:

    return create_interaction_si(wimp=wimp,
                                 nucleus=target,
                                 sigma_p=sigma_p)

def _initialize_halo_shm_boost():
    return StandardHaloModel().boost()

def _initialize_default_si_elastic_rate(target: Nucleus,
                                        sigma_p=1e-45,
                                        detector: IdealDetector = None
                                        ) -> RateCalculator:
    wimp = WIMP(mass=1e11, spin=0)
    si = _initialize_si_elastic(wimp=wimp, target=target, sigma_p=sigma_p)
    halo = _initialize_halo_shm_boost()
    return RateCalculator(halo=halo, interaction=si, detector=detector)

def test_rate_input_rhodm_negative():
    wimp = WIMP(mass=1e11, spin=0)
    si = _initialize_si_elastic(wimp=wimp, target=Ar40)
    halo = _initialize_halo_shm_boost()
    with pytest.raises(ValueError, match="negative"):
        return RateCalculator(halo=halo, interaction=si,
                              rho_dm=-1e9)
    
def test_rate_input_rhodm_finite():
    wimp = WIMP(mass=1e11, spin=0)
    si = _initialize_si_elastic(wimp=wimp, target=Ar40)
    halo = _initialize_halo_shm_boost()
    with pytest.raises(ValueError, match="finite"):
        return RateCalculator(halo=halo, interaction=si,
                              rho_dm=np.nan)

def test_rate_input_different_nuclei():
    wimp = WIMP(mass=1e11, spin=0)
    si = _initialize_si_elastic(wimp=wimp, target=Ar40)
    halo = _initialize_halo_shm_boost()
    detector = IdealDetector(nucleus=Xe131, mass_kg=50,
                             exposure_days=365)
    with pytest.raises(ValueError):
        return RateCalculator(halo=halo, interaction=si,
                              detector=detector)

def test_rate_ERmax_is_scalar():
    rate = _initialize_default_si_elastic_rate(target=Ar40)
    assert np.isscalar(rate.ER_max)

@pytest.mark.parametrize("num_v", [1, 2.5])
def test_rate_dRdE_invalid_num_v_raises(num_v):
    ratecalc = _initialize_default_si_elastic_rate(Ar40)
    ER_max = ratecalc.ER_max
    ER = np.linspace(0., ER_max, 100)
    with pytest.raises(ValueError, match="num_v must be an integer >= 2"):
        ratecalc.dRdER(ER=ER, num_v=num_v)

def test_rate_dRdE():
    ratecalc = _initialize_default_si_elastic_rate(target=Ar40)
    ER_max = ratecalc.ER_max
    ER = np.linspace(0, ER_max, 100)
    dRdE = ratecalc.dRdER(ER=ER) 

    assert dRdE.shape == ER.shape
    assert np.all(dRdE >= 0)

def test_rate_dRdE_above_ERmax():
    ratecalc = _initialize_default_si_elastic_rate(target=Xe131)
    ERmax = ratecalc.ER_max
    ER = np.array([1.2 * ERmax, 2.0 * ERmax])

    assert np.all(ratecalc.dRdER(ER=ER) == 0)

def test_rate_dRdE_Emax_suppression():
    ratecalc = _initialize_default_si_elastic_rate(target=Ar40)
    ERmax = ratecalc.ER_max
    ER = np.array([0.9 * ERmax, 1.1 * ERmax])
    dRdER = ratecalc.dRdER(ER=ER)

    assert dRdER[0] > 0
    assert dRdER[1] == 0

def test_rate_dRdE_empty_speed_integration():
    wimp = WIMP(mass=5e10)
    nucleus = Ar40

    si_endo = create_interaction_si(wimp=wimp,
                                    nucleus=nucleus,
                                    delta=250e3)

    bth = si_endo.scattering_kinematics.threshold_speed
    vth = bth * 3.e5

    # Halo with escape speed < kinematics threshold
    halo = StandardHaloModel(v0=vth/4, vesc=vth/2)
    assert halo.maximum_speed < vth
    
    rc = RateCalculator(halo=halo,
                        interaction=si_endo)

    ER = np.linspace(1e4, 1e5, 10)
    expected = np.zeros_like(ER)

    with pytest.warns(RuntimeWarning, match="Empty speed"):
        dsigma = rc.dRdER(ER=ER)

    assert np.array_equiv(dsigma, expected)


def test_rate_Emax_physically_valid():
    """
    Check that ER max is in the correct
    physics range (50 keV - 500 keV)
    """
    ratecalc = _initialize_default_si_elastic_rate(Xe131)

    assert 5e4 < ratecalc.ER_max < 5e5

def test_rate_density_zero():
    wimp = WIMP(mass=1e11, spin=0)
    target = Xe131
    si = _initialize_si_elastic(wimp=wimp, target=target)
    halo = _initialize_halo_shm_boost()

    ratecalc = RateCalculator(halo=halo, interaction=si,
                              rho_dm=0.)
    
    ER = np.linspace(0, 1e5, 100)
    dRdE = ratecalc.dRdER(ER)

    assert np.all(dRdE == 0)

def test_rate_sigma_linearity():
    target = Xe131
    r2 = _initialize_default_si_elastic_rate(target, sigma_p=2)
    r3 = _initialize_default_si_elastic_rate(target, sigma_p=3)

    ER = np.linspace(1, 1e5, 100)
    ratio = r2.dRdER(ER=ER) / r3.dRdER(ER=ER)

    assert np.allclose(ratio , 2./3, rtol=1e-6)

def test_rate_integrated_shape():
    ratecalc = _initialize_default_si_elastic_rate(Xe131)

    ER = np.linspace(1, 1e5, 100)
    intrate = ratecalc.integrated_rate_above_energy(ER=ER)

    assert intrate.shape == ER.shape
    assert len(intrate) == len(ER)
    assert np.all(intrate >= 0)
    assert np.all(np.diff(intrate) <= 0)

def test_rate_detector_mass_linearity():
    wimp=WIMP(mass=100e9, spin=0)
    nucleus = Xe131
    det_10 = IdealDetector(nucleus=nucleus, mass_kg=10)
    det_500 = IdealDetector(nucleus=nucleus, mass_kg=500)

    shm = _initialize_halo_shm_boost()
    si = _initialize_si_elastic(wimp=wimp, target=nucleus)

    rate_10 = RateCalculator(halo=shm,
                            interaction=si,
                            detector=det_10)
    rate_500 = RateCalculator(halo=shm,
                              interaction=si,
                              detector=det_500)

    ER = np.linspace(1, 1e5, 10)
    ratio =  rate_500.dRdER(ER=ER) / rate_10.dRdER(ER=ER)

    assert np.allclose(ratio, 50)

def test_rate_detector_exposure_linearity():
    wimp=WIMP(mass=100e9, spin=0)
    nucleus = Xe131
    det_1day = IdealDetector(nucleus=nucleus, mass_kg=100,
                             exposure_days=1)
    det_1year = IdealDetector(nucleus=nucleus, mass_kg=100,
                              exposure_days=365)

    shm = _initialize_halo_shm_boost()
    si = _initialize_si_elastic(wimp=wimp, target=nucleus)

    rate_1day = RateCalculator(halo=shm,
                               interaction=si,
                               detector=det_1day)
    rate_1year = RateCalculator(halo=shm,
                                interaction=si,
                                detector=det_1year)

    ER = np.linspace(1, 1e5, 10)
    ratio =  rate_1year.dRdER(ER=ER) / rate_1day.dRdER(ER=ER)

    assert np.allclose(ratio, 365)

def test_rate_integrated_above_energy_no_increasing_raise():
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=None)

    ER_decreasing = [0., -1.e-3, -2.e-3]
    with pytest.raises(ValueError):
        rc.integrated_rate_above_energy(ER=ER_decreasing)

    ER_no_incr = [0., 1.e3, 1.e-3]
    with pytest.raises(ValueError):
        rc.integrated_rate_above_energy(ER=ER_no_incr)

def test_rate_expected_count_no_detector():

    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=None)

    with pytest.raises(ValueError, match="detector"):
        rc.expected_counts()

@pytest.mark.parametrize("num_ER", [1, 2.5])
def test_rate_expected_count_invalid_num_ER_raises(num_ER):

    detector = IdealDetector(nucleus=Ar40,
                             mass_kg=1e3)
    ratecalc = _initialize_default_si_elastic_rate(target=Ar40,
                                                   detector=detector)

    with pytest.raises(ValueError, match="num_ER must be an integer >= 2"):
        ratecalc.expected_counts(num_ER=num_ER)

def test_rate_expected_count_nonnegative():

    detector = IdealDetector(nucleus=Xe131,
                             mass_kg=1e3,
                             exposure_days=365,
                             threshold_energy=2e3)

    rc = _initialize_default_si_elastic_rate(target=Xe131,
                                             detector=detector)
    counts = rc.expected_counts()
    assert np.isscalar(counts)
    assert counts >= 0

def test_rate_expected_count_linearity_sigma():

    detector = IdealDetector(nucleus=Ar40,
                             mass_kg=1e3,
                             exposure_days=365,
                             threshold_energy=20e3)

    sigmas = [0, 1, 2]
    counts = []

    for s in sigmas:
        xs = s * 1e-46
        rc = _initialize_default_si_elastic_rate(target=Ar40,
                                                 sigma_p=xs,
                                                 detector=detector)
        counts.append(rc.expected_counts())

    assert counts[0] == 0
    assert counts[1] > 0
    assert np.isclose(counts[2], 2 * counts[1], rtol=1e-12)

def test_rate_expected_count_linearity_mass():

    masses = [0, 1, 2]
    counts = []

    for m in masses:
        mkg = m * 1e3
        detector = IdealDetector(nucleus=Ar40,
                                 mass_kg=mkg,
                                 exposure_days=365,
                                 threshold_energy=20e3)

        rc = _initialize_default_si_elastic_rate(target=Ar40,
                                                 detector=detector)
        counts.append(rc.expected_counts())

    assert counts[0] == 0
    assert counts[1] > 0
    assert np.isclose(counts[2], 2 * counts[1], rtol=1e-12)

def test_rate_expected_count_linearity_exposure():

    expos = [0, 1, 2]
    counts = []

    for t in expos:
        td = t * 365
        detector = IdealDetector(nucleus=Xe131,
                                 mass_kg=1e3,
                                 exposure_days=td,
                                 threshold_energy=3e3)

        rc = _initialize_default_si_elastic_rate(target=Xe131,
                                                 detector=detector)
        counts.append(rc.expected_counts())

    assert counts[0] == 0
    assert counts[1] > 0
    assert np.isclose(counts[2], 2 * counts[1], rtol=1e-12)

def test_rate_expected_counts_thr_above_ERmax():
    """
    Check that the expected counts in Xe131
    with energy threshold 500 keV
    are zero
    """
    high_thr = 5e5 # eV
    detector = IdealDetector(nucleus=Xe131,
                             mass_kg=1e3,
                             exposure_days=365,
                             threshold_energy=high_thr)
    
    rc = _initialize_default_si_elastic_rate(target=Xe131,
                                             detector=detector)

    assert rc.expected_counts() == 0

def test_rate_target_nuclei():
    det = IdealDetector(nucleus=Xe131, mass_kg=100)
    rc = _initialize_default_si_elastic_rate(target=Xe131,
                                             detector=det)

    assert rc.target_nucleus == Xe131

def test_rate_sigma_reference():
    sigma_p = 1e-47
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             sigma_p=sigma_p)

    assert rc.sigma_reference == sigma_p

def test_rate_expect_cross_section_identity():
    sigma_p = 1e-40
    det = IdealDetector(nucleus=Ar40, mass_kg=20e3,
                        exposure_days=3650, threshold_energy=0)
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             sigma_p=sigma_p,
                                             detector=det)

    cnt = rc.expected_counts()
    sigma = rc.expected_cross_section_from_counts(counts=cnt)
    ratio = sigma / sigma_p

    assert np.isclose(ratio, 1., rtol=1e-6)

def test_rate_expected_cross_section_linearity():
    sigma_p = 1e-40
    det = IdealDetector(nucleus=Ar40, mass_kg=20e3,
                        exposure_days=3650, threshold_energy=0)
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             sigma_p=sigma_p,
                                             detector=det)

    cnt = rc.expected_counts()
    scale = 10.
    sigma = rc.expected_cross_section_from_counts(counts=scale*cnt)
    ratio = sigma / sigma_p

    assert np.isclose(ratio, scale, rtol=1e-6)

def test_rate_expected_cross_section_zero():
    det = IdealDetector(nucleus=Ar40, mass_kg=20e3)
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=det)
    sigma = rc.expected_cross_section_from_counts(counts=0)

    assert sigma == 0.

def test_rate_expected_cross_section_negative_counts():
    det = IdealDetector(nucleus=Ar40, mass_kg=20e3)

    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=det)

    with pytest.raises(ValueError, match="non-negative"):
        rc.expected_cross_section_from_counts(-1.)

def test_rate_expected_cross_section_zero_reference_counts():
    det = IdealDetector(nucleus=Ar40, mass_kg=0)
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=det)
    with pytest.warns(RuntimeWarning):
        sigma = rc.expected_cross_section_from_counts(1.)

    assert np.isnan(sigma)

def test_rate_expected_cross_section_round_trip():
    det = IdealDetector(nucleus=Ar40, mass_kg=20e3)
    rc = _initialize_default_si_elastic_rate(target=Ar40,
                                             detector=det)
    target_counts = 7.3
    sigma = rc.expected_cross_section_from_counts(target_counts)
    scale = sigma / rc.sigma_reference

    recovered_counts = scale * rc.expected_counts()

    assert np.isclose(recovered_counts, target_counts, rtol=1e-6)

def test_rate_normalized_spectrum_integral():
    det = IdealDetector(nucleus=Xe131, mass_kg=5e3,
                        threshold_energy=1e3)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)
    ER = np.linspace(0., 100e3, 100)

    norm_spectrum = rc.normalized_spectrum(ER=ER)
    assert np.all(norm_spectrum >= 0)
    norm = np.trapezoid(norm_spectrum, ER)

    assert np.isclose(norm, 1., 1e-3)

def test_rate_normalized_spectrum_zero_counts():
    high_thr = 200e3
    det = IdealDetector(nucleus=Xe131, mass_kg=5e3,
                        threshold_energy=high_thr)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)
    ER = np.linspace(0., high_thr / 2, 100)

    norm_spectrum = rc.normalized_spectrum(ER=ER)
    assert len(norm_spectrum) == len(ER)
    assert np.all(norm_spectrum == 0)

def test_rate_interpolate_normalized_spectrum_grid_values():
    det = IdealDetector(nucleus=Xe131, mass_kg=5e3,
                        threshold_energy=1e3)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)
    grid_size = 500
    ER = np.linspace(0., rc.ER_integration_max, grid_size)

    f = rc.normalized_spectrum(ER=ER)
    fp = rc.interpolate_normalized_spectrum(ER=ER, num_ER=grid_size)

    assert len(f) == len(fp)
    assert np.allclose(f, fp, atol=1e-6)

def test_rate_interpolate_normalized_spectrum_outside():
    det = IdealDetector(nucleus=Xe131, mass_kg=5e3,
                        threshold_energy=1e3)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)
    ER = [-1.e6, 1.01 * rc.ER_integration_max]
    fp = rc.interpolate_normalized_spectrum(ER=ER)

    assert np.all(fp == 0.)

def test_rate_sample_energies():
    thr = 20e3
    det = IdealDetector(nucleus=Ar40, mass_kg=5e3,
                        threshold_energy=thr)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)

    size = 100
    samples = rc.sample_recoil_energies(size=size, seed=42)
    assert len(samples) == size
    assert np.all(samples >= thr)
    assert np.all(samples <= rc.ER_max)

def test_rate_sample_energies_zero_counts():
    high_thr = 1e6
    det = IdealDetector(nucleus=Ar40, mass_kg=5e3,
                        threshold_energy=high_thr)
    rc = _initialize_default_si_elastic_rate(target=det.nucleus,
                                             detector=det)
    with pytest.raises(ValueError, match="Cannot sample"):
        rc.sample_recoil_energies()

#---------------------------------------------------
# Test rates with MonoSpeedDistribition (delta-like)
#---------------------------------------------------

@pytest.mark.parametrize("vc", [300.0, 400.0, 500.0]) # km/s
def test_rate_dRdE_mono_speed_reproduces_delta_limit(vc):
    """
    For a very narrow mono-speed population,
    dR/dER approaches the analytic delta-function result.
    """
    interaction = create_interaction_si(wimp=WIMP(mass=100e9),
                                        nucleus=Xe131)

    halo = MonoSpeedDistribution(vc=vc, full_width=1e-3)

    rate = RateCalculator(interaction=interaction, halo=halo)

    ER = np.geomspace(1e3, 3e4, 30)
    dRdE_numeric = rate.dRdER(ER)

    beta_c = convert_from_kmps_to_beta(vc)

    dsigma = interaction.dsigma_dER(v=np.array([beta_c]),
                                    ER=ER)[0]

    to_unit_s_eV = KM_TO_M / CM_TO_M

    flux = rate.wimp_number_density * vc
    dRdE_expected = flux * dsigma * to_unit_s_eV

    ratio = dRdE_expected / dRdE_numeric
    assert np.allclose(ratio, 1., rtol=1e-6, atol=1e-6)
