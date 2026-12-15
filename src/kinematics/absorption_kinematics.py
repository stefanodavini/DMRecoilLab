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


class VelocityBroadenedAbsorptionKinematics(AbsorptionKinematics):
    """Leading-order absorption kinematics with halo-velocity broadening.

    This class follows Dror et al., Appendix A, in the approximation
    ``mX << mT``. The recoil energy is no longer fixed: for a given incoming
    speed, the allowed recoil interval follows from

        v_min(ER) = abs(ER + sqrt(2*mT*ER) - mX) / mX.

    Speeds are dimensionless (``c = 1``), energies and masses are in eV.
    The outgoing neutrino is treated as massless and the target recoil as
    non-relativistic. This is intended for use with
    ``VelocityBroadenedFermionicAbsorptionInteraction``.
    """

    @property
    def ER(self) -> float:
        """Return the zero-speed line energy implied by Eq. (A.3), in eV.

        In the heavy-target limit this is ``mX**2 / (2*mT)``.
        """
        q0 = self._q_from_energy_release(self.mX, self.mT)
        return float(q0**2 / (2.0 * self.mT))

    def vmin_from_ER(self, ER: ArrayLike) -> NDArray:
        """Minimum incident speed required for recoil energy ``ER``.

        Implements Dror et al., Appendix A, Eq. (A.3), in units ``c = 1``.
        """
        ER = np.asarray(ER, dtype=float)
        with np.errstate(invalid="ignore"):
            q = np.sqrt(2.0 * self.mT * ER)
        return np.abs(ER + q - self.mX) / self.mX

    def p_nu_from_ER(self, ER: ArrayLike) -> NDArray:
        """Outgoing neutrino momentum at the angular solution, in eV.

        Implements the momentum appearing in Dror et al., Appendix A,
        Eq. (A.4). Values outside its real kinematic domain are returned as
        zero; the interaction model masks those recoils from the rate.
        """
        ER = np.asarray(ER, dtype=float)
        q = self.q_from_ER(ER)
        p_nu_squared = 2.0 * self.mX * q - 2.0 * ER * (self.mT + q)
        return np.sqrt(np.maximum(p_nu_squared, 0.0))

    @staticmethod
    def _q_from_energy_release(energy_release: NDArray,
                               mT: float) -> NDArray:
        """Solve q + q**2/(2*mT) = energy_release stably."""
        energy_release = np.asarray(energy_release, dtype=float)
        return (2.0 * energy_release /
                (1.0 + np.sqrt(1.0 + 2.0 * energy_release / mT)))

    def ER_min(self, v: ArrayLike) -> NDArray:
        """Lower recoil boundary allowed at incident speed ``v``."""
        v = np.asarray(v, dtype=float)
        q_min = self._q_from_energy_release(self.mX * (1.0 - v), self.mT)
        return q_min**2 / (2.0 * self.mT)

    def ER_max(self, v: ArrayLike) -> NDArray:
        """Upper recoil boundary allowed at incident speed ``v``."""
        v = np.asarray(v, dtype=float)
        q_max = self._q_from_energy_release(self.mX * (1.0 + v), self.mT)
        return q_max**2 / (2.0 * self.mT)
