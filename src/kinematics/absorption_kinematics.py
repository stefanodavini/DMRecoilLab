"""
Dark matter absorption kinematics: chi + N -> nu + N.

Assumes a non-relativistic target nucleus and a relativistic,
massless outgoing neutrino. Neglects DM velocity broadening.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.kinematics.base_kinematics import NuclearRecoilKinematics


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
