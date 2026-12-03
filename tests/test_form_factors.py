from src.nuclei.isotopes import Xe131, Na23
from src.nuclei.form_factors import (PointLikeFormFactor,
                                     HelmFormFactor,
                                     KleinNystrandFormFactor,
                                     SymmetrizedFermiFormFactor)
from src.utils.conversions import (convert_from_fm_to_momentum_eV,
                                   convert_qr_to_dimensionless)

import numpy as np
import pytest

FORM_FACTOR_CLASSES = [
    HelmFormFactor,
    KleinNystrandFormFactor,
    SymmetrizedFermiFormFactor,
]

EFFECTIVE_RADIUS_FORM_FACTORS = [
    HelmFormFactor,
    KleinNystrandFormFactor,
]

FERMI_FORM_FACTORS = [
    HelmFormFactor,
    SymmetrizedFermiFormFactor,
]

#------------------------
# Common methods
#------------------------

@pytest.mark.parametrize("form_factor_cls", FORM_FACTOR_CLASSES)
@pytest.mark.parametrize("nucleus", [Xe131, Na23])
def test_form_factor_common_properties(form_factor_cls, nucleus):
    """
    Check the common behaviour
    for F(q) and response = F^2(q)
    """
    ff = form_factor_cls(nucleus=nucleus)
    q = np.logspace(1, 8, 50)
    q[0] = 0
    F = ff.F(q=q)

    # checks on F(q)
    assert len(F) == len(q)
    assert np.all(np.isfinite(F))
    assert np.all(np.abs(F) <= 1.)

    # checks on response = F(q)^2
    F2 = ff.response(q=q)
    assert len(F2) == len(q)
    assert np.all(np.isfinite(F2))
    assert np.all(F2 >= 0)
    assert np.all(F2 <= 1)
    assert F2[0] == 1.
    assert np.allclose(F**2, F2, atol=1e-14, rtol=1e-14)

@pytest.mark.parametrize("form_factor_cls", FORM_FACTOR_CLASSES)
def test_form_factor_c_Fermi_half_density(form_factor_cls):
    """
    Check that c_fm is the Fermi half density radius.
    """
    nucleus = Xe131
    ff = form_factor_cls(nucleus=nucleus)
        
    assert np.isclose(nucleus.fermi_half_density_radius_fm,
                      ff.c_fm, atol=1e-14, rtol=1e-14)

@pytest.mark.parametrize("form_factor_cls", EFFECTIVE_RADIUS_FORM_FACTORS)
def test_form_factor_negative_R1_square_raise(form_factor_cls):
    """
    Check that a large s leading to negative R1 square
    raises error.
    """
    with pytest.raises(ValueError, match="R1"):
        form_factor_cls(nucleus=Xe131, s_fm=10.0)

@pytest.mark.parametrize('a_fm', [-0.52, np.nan, np.inf])
def test_form_factor_helm_unphysical_a_fm_raise(a_fm):
    with pytest.raises(ValueError,
                       match="Unphysical a_fm"):
        HelmFormFactor(nucleus=Xe131, a_fm=a_fm)

@pytest.mark.parametrize('s_fm', [-0.9, np.nan, np.inf])
def test_form_factor_helm_unphysical_s_fm_raise(s_fm):
    with pytest.raises(ValueError,
                       match="Unphysical s_fm"):
        HelmFormFactor(nucleus=Xe131, s_fm=s_fm)

#-----
# Helm
#-----

def test_form_factor_helm_symmetry():
    helm = HelmFormFactor(nucleus=Xe131)
    q = np.logspace(3, 9, 10)
    assert np.array_equiv(helm.F(q=q), helm.F(q=-1*q))

def test_helm_large_q_suppression():
    helm = HelmFormFactor(nucleus=Xe131)
    q = np.array([1e3, 1e8])
    F2 = helm.response(q)

    assert F2[1] < F2[0]

def test_helm_first_dip_position():
    """
    Check that the first Helm dip
    is at the first zero of j1
    """
    helm = HelmFormFactor(Xe131)
    # q grid with first minumum only
    q = np.linspace(0, 250e6, 10000)  # eV

    F = helm.F(q)
    q_dip = q[np.argmin(np.abs(F))]

    # expected first Helm zero
    x_zero = 4.493 
    q_expected = x_zero * convert_from_fm_to_momentum_eV(helm.R1_fm) 
    assert np.isclose(q_dip, q_expected, rtol=0.1)

def test_helm_xe131_dip_literature_value():
    """
    Check that the first Helm dip in Xe131
    is at about q = 151 MeV 
    """
    helm = HelmFormFactor(Xe131)
    # q grid with first minumum only
    q = np.linspace(0, 250e6, 1000)  # eV

    F = helm.F(q)
    q_dip = q[np.argmin(np.abs(F))]
    assert np.isclose(q_dip, 1.5e8, rtol=0.1)

def test_helm_na23_ER1MeV_literature_value():
    """
    Check that the value of F^2
    at ER = 1 MeV is close to the one
    in Fig 8 of Lewin and Smith
    """
    helm = HelmFormFactor(Na23)
    ER =  1e6 # ev
    q = np.sqrt(2 * Na23.mass * ER)

    F2 = helm.response(q)
    expected = 2e-2

    assert np.isclose(F2, expected, rtol=0.2)

def test_helm_na23_2ndmax_literature_value():
    """
    Check that the 2nd maximum for Na23
    is close to its position
    in Fig 6 of Lewin and Smith
    """
    helm = HelmFormFactor(Na23)
    # q grid for second oscillation
    q = np.linspace(2.7e8, 4.5e8, 100) # ev

    F2 = helm.response(q)
    F2max = max(F2)
    expected = 6e-4

    assert np.isclose(F2max, expected, rtol=0.15)

#----------
#Point-Like
#----------

def test_point_like_form_factor():
    ptff = PointLikeFormFactor()
    q = np.logspace(3, 8)

    assert np.array_equiv(ptff.F(q),
                          np.ones_like(q))

    assert np.array_equiv(ptff.response(q),
                          np.ones_like(q))

#---------------
# Klein Nystrand
#---------------

@pytest.mark.parametrize('a_k_fm', [-0.7, np.nan, np.inf])
def test_form_factor_kleyn_nystrand_unphysical_a_fm_raise(a_k_fm):
    with pytest.raises(ValueError,
                       match="Unphysical a_k_fm"):
        KleinNystrandFormFactor(nucleus=Xe131, a_k_fm=a_k_fm)

def test_form_factor_kleyn_nystrand_symmetry():
    knff = KleinNystrandFormFactor(nucleus=Xe131)
    q = np.logspace(3, 8, 10)
    assert np.array_equiv(knff.F(q=q), knff.F(q=-1*q))

#------------------
# Symmetrized Fermi
#------------------

@pytest.mark.parametrize('a_fm', [-0.52, 0., np.nan, np.inf])
def test_form_factor_symm_fermi_a_fm_raise(a_fm):
    with pytest.raises(ValueError,
                       match="Unphysical a_fm"):
        SymmetrizedFermiFormFactor(nucleus=Xe131, a_fm=a_fm)

def test_form_factor_symm_fermi_symmetry():
    sfff = SymmetrizedFermiFormFactor(nucleus=Xe131)
    q = np.logspace(3, 8, 10)
    assert np.array_equiv(sfff.F(q=q), sfff.F(q=-1*q))

def test_form_factor_symm_fermi_overflow_protection():
    sfff = SymmetrizedFermiFormFactor(nucleus=Xe131)
    assert np.isfinite(sfff.F(np.logspace(-3, 12))).all()

#-----------------------
# Physics approximations
#-----------------------

@pytest.mark.parametrize("form_factor_cls", EFFECTIVE_RADIUS_FORM_FACTORS)
@pytest.mark.parametrize("nucleus", [Xe131, Na23])
def test_form_factor_R1_approx(form_factor_cls, nucleus):
    """
    Check that R1 is close to the
    approximated value 1.14 A^(1/3) fm.
    """
    ff = form_factor_cls(nucleus=nucleus)
    r_approx = 1.14 * (nucleus.A)**(1/3)

    assert np.isclose(r_approx, ff.R1_fm, rtol=0.05)

@pytest.mark.parametrize("form_factor_cls", FERMI_FORM_FACTORS)
@pytest.mark.parametrize("nucleus", [Xe131, Na23])
def test_form_factor_low_q_matches_fermi_rms_radius(form_factor_cls, nucleus):
    """
    Recover the low-q form factor from Fermi mean-square radius.
    """
    c_fm = nucleus.fermi_half_density_radius_fm
    a_fm = 0.52
    r_rms = np.sqrt((3.0 / 5.0) * c_fm**2
        + (7.0 / 5.0) * (np.pi * a_fm)**2)

    q = np.array([5e4, 1e5])  # eV
    qr_nat = convert_qr_to_dimensionless(qr=q*r_rms)

    # F(q) = 1 - q^2 <r^2>/6 + O(q^4), with q in fm^-1.
    inferred_F = 1 - qr_nat**2/6

    form_factor = form_factor_cls(nucleus=nucleus)

    assert np.allclose(inferred_F, form_factor.F(q=q),
                       rtol=2e-6, atol=0.0)
