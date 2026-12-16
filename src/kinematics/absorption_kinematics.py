"""
Dark matter absorption kinematics: chi + N -> nu + N.

Implemented models
------------------
AbsorptionKinematics
    Monochromatic absorption without velocity broadening: a single
    recoil energy, for a non-relativistic target nucleus and a
    relativistic, massless outgoing neutrino (Dror et al., Eq. (3.4)).

VelocityBroadenedAbsorptionKinematics
    Absorption with velocity broadening: speed-dependent recoil bounds
    from the exact relativistic two-body kinematics of
    RelativisticInelasticKinematics, with a small effective neutrino mass
    (Dror et al., Appendix A, Eq. (A.3) at O(v)).

Units
-----
mass     -> eV
energy   -> eV
momentum -> eV
velocity -> c = 1
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.kinematics.base_kinematics import NuclearRecoilKinematics
from src.kinematics.relativistic_kinematics import RelativisticInelasticKinematics


class AbsorptionKinematics(NuclearRecoilKinematics):
    """
    Monochromatic chi + N -> nu + N
    neglecting velocity broadening.

    Parameters
    ----------
    mX : float
        Dark matter mass in eV.
    mT : float
        Target nucleus mass in eV.

    Notes
    -----
    Assumes a massless neutrino and neglects velocity broadening.

    The implementation uses the exact zero-velocity recoil energy
        ER = mX**2 / (2 * (mT + mX)).

    which reduces to Dror Eq. (3.4)
        ER ≈ mX**2 / (2 * mT) for mX << mT

    Reference
    _________
    J. A. Dror, G. Elor and R. McGehee,
    "Absorption of Fermionic Dark Matter by Nuclear Targets",
    Journal of High Energy Physics, JHEP 02 (2020) 134.
    DOI: 10.1007/JHEP02(2020)134.
    arXiv:1908.10861v2 [hep-ph], Eq. (3.4).
    """

    def __init__(self, mX: float, mT: float):
        super().__init__(mX=mX, mT=mT)

    @property
    def ER(self) -> float:
        """
        Return the monochromatic nuclear recoil energy in eV.
        """
        return self.mX**2 / (2.0 * (self.mT + self.mX))

    def q_from_ER(self, ER: ArrayLike) -> NDArray:
        """
        Momentum transfer inferred from the recoil energy in eV,
        using q = sqrt(2*mT*ER).

        For the absorption line,
        q_abs = mX * sqrt(1 / (1 + mX/mT)).
        """
        ER = np.asarray(ER, dtype=float)
        with np.errstate(invalid="ignore"):
            return np.sqrt(2 * self.mT * ER)

    def ER_min(self, v: ArrayLike) -> NDArray:
        """
        Return the monochromatic recoil in eV with the shape of v.
        """
        return np.full_like(np.asarray(v, dtype=float), self.ER)

    def ER_max(self, v: ArrayLike) -> NDArray:
        """
        Return the monochromatic recoil in eV with the shape of v.
        """
        return np.full_like(np.asarray(v, dtype=float), self.ER)

    @property
    def threshold_speed(self) -> float:
        """
        Minimum physically allowed incoming WIMP speed.
        """
        return 0.0


class VelocityBroadenedAbsorptionKinematics(RelativisticInelasticKinematics):
    """
    Velocity-broadened absorption kinematics, chi + N -> nu + N.

    Exact relativistic two-body kinematics for absorption with a
    non-zero incident DM speed, obtained from
    RelativisticInelasticKinematics with the outgoing neutrino as the
    final-state particle, m2 = m_nu_eff.

    For an incident speed v the recoil energy lies in

        ER_min(v) <= ER <= ER_max(v),

    and the inverse relation gives the minimum speed v_min(ER).
    At O(v), with a non-relativistic recoil, this reduces to

        v_min(ER) = |ER + q - mX| / mX,    q = sqrt(2 mT ER)   (Eq. A.3),

    of Dror et al., Appendix A. At v = 0 the interval collapses to the
    monochromatic line of AbsorptionKinematics,

        ER_min(0) = ER_max(0) = mX**2 / (2 * (mT + mX)).

    Parameters
    ----------
    mX : float
        Dark matter mass in eV.
    mT : float
        Target nucleus mass in eV.
    m_nu_eff : float, optional
        Effective neutrino mass in eV. Default 0.1 eV.

    Notes
    -----
    Effective neutrino mass. A non-zero neutrino mass is needed to reuse
    the existing RelativisticInelasticKinematics implementation,
    which requires a strictly positive final-state mass.
    For m_nu_eff << mX the ER bounds do not depend on the neutrino mass.
    ER bounds agree within 1e-6 eV for m_nu_eff in the range 1e-3 eV to 10 eV,
    at mX = 40 MeV on Ar40 (see tests).
    Keep m_nu_eff several orders of magnitude below mX
    in order to numerically preserve the massless neutrino approximation.

    Relation to Eq. (A.3). The exact bounds include relativistic and
    finite-recoil corrections beyond O(v). For mX = 40 MeV on Ar40 they
    differ from Eq. (A.3) by about 0.1 eV, on a line about 150 eV wide
    for the standard halo; the difference grows with mX/mT.

    Thresholds. The reaction is exothermic: threshold_speed is 0 and
    every speed 0 <= v < 1 is allowed. Inherited conventions apply:
    vmin_from_ER(0) is inf (zero transfer cannot absorb the DM mass),
    and q_from_ER uses the relativistic q = sqrt(ER (ER + 2 mT)).

    Reference
    _________
    J. A. Dror, G. Elor and R. McGehee,
    "Absorption of Fermionic Dark Matter by Nuclear Targets",
    Journal of High Energy Physics, JHEP 02 (2020) 134.
    DOI: 10.1007/JHEP02(2020)134.
    arXiv:1908.10861v2 [hep-ph], Appendix A, Eq. (A.3).
    """

    def __init__(self, mX: float, mT: float, m_nu_eff: float = 0.1):
        super().__init__(mX=mX, mT=mT, m2=m_nu_eff)
