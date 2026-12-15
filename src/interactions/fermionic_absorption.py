"""
Coherent neutral-current fermionic DM absorption.

For chi + A -> nu + A, this module provides a monochromatic leading-order
model and a velocity-broadened model following Appendix A of Dror et al.
The monochromatic model implements

    E_abs = m_chi^2 / (2 * (m_A + m_chi)),
    q_abs = m_chi * sqrt(1 / (1 + m_chi / m_A))
    d_sigma_A/d_ER = sigma_NC * A^2 * response(q_abs)
                    * delta(E_R - E_abs) / beta.

The input sigma_NC is Dror's target-independent per-nucleon coefficient
sigma_NC = m_chi^2 / (4*pi*Lambda**4), converted to cm^2.
It is the velocity-weighted coefficient beta*sigma_NC for a point-like nucleon,
not a velocity-independent physical cross section.
The sigma_reference property returns sigma_NC.
The coherent factor A**2 is applied once, inside this class;
there is no additional nuclear-mass rescaling.

response(q) is the product of the nuclear and propagator responses.
FormFactor.response already contains F(q)**2 and must not be squared again.
For the monochromatic model, multiplication by the physical flux in
RateCalculator gives an integrated rate per nucleus of

    (rho_chi/m_chi) * c * sigma_NC * A^2 * response(q_abs).

The detector supplies the number of target nuclei and exposure time.

Units
-----
Mass, recoil energy and momentum: eV (c=1). Speed input: beta=v/c.
sigma_NC: cm^2. Differential cross section: cm^2/eV.

References
----------
J. A. Dror, G. Elor and R. McGehee,
"Absorption of Fermionic Dark Matter by Nuclear Targets",
Journal of High Energy Physics, JHEP 02 (2020) 134.
DOI: 10.1007/JHEP02(2020)134.
arXiv:1908.10861v2 [hep-ph], Eqs. (3.4)-(3.8).
Both implementations assume coherent isoscalar absorption and a massless
neutrino. The monochromatic model neglects velocity broadening; the broadened
model includes the leading velocity-dependent kinematic correction in the
heavy-target approximation ``m_chi << m_A``. Incoherent absorption is excluded.
"""

import numpy as np
from numpy.typing import NDArray

from src.interactions.base_interaction_model import InteractionModel
from src.interactions.particles import WIMP
from src.interactions.propagators import Propagator
from src.kinematics.absorption_kinematics import (
    AbsorptionKinematics,
    VelocityBroadenedAbsorptionKinematics,
)
from src.nuclei.base_nuclear_response import NuclearResponse
from src.nuclei.nucleus import Nucleus


class FermionicAbsorptionInteraction(InteractionModel):
    """
    Monochromatic fermionic DM absorption, chi + N -> nu + N.

    Parameters
    ----------
    wimp : WIMP
        Incident DM particle; mass in eV.
    nucleus : Nucleus
        Recoiling target nucleus; mass in eV.
    kinematics : AbsorptionKinematics
        Leading-order absorption kinematics, with matching particle masses.
    sigma_NC : float, optional
        Finite, non-negative per-nucleon coefficient sigma_NC of Dror,
        in cm^2. Default is 1e-40 cm^2.
        Use the same value for all targets at fixed DM mass and microscopic coupling.
        The interaction applies A**2 internally.
    nuclear_response : NuclearResponse, optional
        Dimensionless cross-section response. Defaults to point-like.
        FormFactor instances already return F(q)^2 through response(q).
    propagator : Propagator, optional
        Dimensionless cross-section response. Defaults to point-like.

    Notes
    -----
    For beta > 0, each speed row contains the same recoil line,
    with height proportional to 1/beta.
    Multiplication by the physical incident speed in RateCalculator
    cancels this dependence, giving the velocity-independent
    leading-order rate.
    At beta=0, the row is set to zero as a numerical
    convention, not as the physical limit of the cross section.
    Nuclear and propagator responses are evaluated at the true absorption energy,
    even when its nearest grid point has a slightly different energy.

    For point-like responses and beta > 0, the total
    physical nuclear cross section is A^2 * sigma_NC / beta.
    """

    def __init__(
        self,
        *,
        wimp: WIMP,
        nucleus: Nucleus,
        kinematics: AbsorptionKinematics,
        sigma_NC: float = 1e-40,
        nuclear_response: NuclearResponse | None = None,
        propagator: Propagator | None = None,
    ) -> None:
        
        if not isinstance(kinematics, AbsorptionKinematics):
            raise TypeError("Fermionic Absorption requires AbsorptionKinematics.")

        if not np.isfinite(kinematics.ER) or kinematics.ER <= 0:
            raise ValueError("The absorption recoil energy must be finite and positive.")

        super().__init__(
            wimp=wimp,
            nucleus=nucleus,
            kinematics=kinematics,
            nuclear_response=nuclear_response,
            propagator=propagator,
        )
    
        self.sigma_NC = float(sigma_NC)
        self._validate_sigma_reference()


    def dsigma_dER(self, v: NDArray, ER: NDArray) -> NDArray:
        """
        Evaluate the discretized monochromatic differential cross section.

        Parameters
        ----------
        v : ndarray, shape (Nv,)
            Non-empty, finite, non-negative beta=v/c grid.
            Entries at beta=0 produce all-zero rows as a numerical convention.
        ER : ndarray, shape (NER,)
            Finite, non-negative, strictly increasing recoil-energy grid
            in eV. At least two points are required to define an area.

        Returns
        -------
        ndarray, shape (Nv, NER)
            Differential cross section in cm^2/eV. All entries are zero
            when the absorption energy lies outside the supplied grid.

        Raises
        ------
        ValueError
            If input grids are empty, not one-dimensional or invalid,
            or ER contains fewer than two points.

        Notes
        -----
        The single non-zero entry for each positive speed is divided by its
        trapezoidal weight: half the adjacent spacing at an endpoint, or half
        the distance between neighboring points in the interior.
        For beta > 0, integration over a grid containing the line returns
        A**2*sigma_NC/beta times the momentum-transfer response,
        including for non-uniform grids. The line must lie inside the grid;
        include its true energy explicitly when applying sharp cuts.
        """
        v, ER = self._convert_validate_v_ER(v=v, ER=ER)

        if ER.size < 2:
            raise ValueError("ER must contain at least two points.")

        dsigma = np.zeros((v.size, ER.size), dtype=float)
        ER_abs = self.kin.ER
        if ER_abs < ER[0] or ER_abs > ER[-1]:
            return dsigma

        idx = int(np.argmin(np.abs(ER - ER_abs)))
        if idx == 0:
            dER = 0.5 * (ER[1] - ER[0])
        elif idx == ER.size - 1:
            dER = 0.5 * (ER[-1] - ER[-2])
        else:
            dER = 0.5 * (ER[idx + 1] - ER[idx - 1])

        response = self.momentum_transfer_response(ER=np.array([ER_abs]))[0]
        safe_v = np.where(v > 0, v, np.inf)
        dsigma[:, idx] = self.sigma_A * response / (safe_v * dER)
        return dsigma

    @property
    def sigma_reference(self) -> float:
        """Return the target-independent per-nucleon coefficient, in cm^2."""
        return self.sigma_NC

    @property
    def sigma_A(self) -> float:
        """
        Return the coherent nuclear coefficient A**2*sigma_NC, in cm^2.

        Excludes nuclear and propagator responses and the 1/beta factor
        of the physical absorption cross section.
        """
        return self.nucleus.A**2 * self.sigma_NC


class VelocityBroadenedFermionicAbsorptionInteraction(
    FermionicAbsorptionInteraction
):
    """Velocity-broadened coherent fermionic DM absorption.

    Implements the angle-integrated, leading-velocity rate kernel used in
    Dror et al., Appendix A, Eq. (A.6), under ``m_chi << m_A``. The parent
    monochromatic interaction remains available as a separate model.

    The framework rate calculator integrates ``v * d_sigma/dER`` over its
    normalized speed distribution. Therefore this class supplies a
    differential cross section proportional to ``1/beta**2`` with the
    per-recoil kinematic prefactor and the ``v_min(ER)`` mask. After the
    speed integration, this gives the ``integral g(v)/v`` halo factor in
    Eq. (A.6).

    Parameters are the same as for ``FermionicAbsorptionInteraction``, but
    ``kinematics`` must be a ``VelocityBroadenedAbsorptionKinematics``.
    """

    def __init__(
        self,
        *,
        wimp: WIMP,
        nucleus: Nucleus,
        kinematics: VelocityBroadenedAbsorptionKinematics,
        sigma_NC: float = 1e-40,
        nuclear_response: NuclearResponse | None = None,
        propagator: Propagator | None = None,
    ) -> None:
        if not isinstance(kinematics, VelocityBroadenedAbsorptionKinematics):
            raise TypeError(
                "Velocity-broadened absorption requires "
                "VelocityBroadenedAbsorptionKinematics."
            )
        super().__init__(
            wimp=wimp,
            nucleus=nucleus,
            kinematics=kinematics,
            sigma_NC=sigma_NC,
            nuclear_response=nuclear_response,
            propagator=propagator,
        )

    def eta_kernel(self, ER: NDArray) -> tuple[NDArray, NDArray]:
        """Return the speed-independent factorization of ``dsigma_dER``.

        The broadened cross section factorizes as

            d_sigma/dER(beta, ER) = K(ER) * theta(beta - beta_min(ER)) / beta^2,

        so the speed integral performed by ``RateCalculator`` reduces to
        the halo integral ``eta(v_min)`` of Dror et al., Eq. (A.6).

        Parameters
        ----------
        ER : ndarray, shape (NER,)
            Finite, non-negative, strictly increasing recoil energies in eV.

        Returns
        -------
        K : ndarray, shape (NER,)
            ``sigma_A * response(q) * m_A*q / (2*m_chi^2*p_nu)``, in cm^2/eV.
            Zero where ``p_nu`` or ``ER`` is not positive.
        beta_min : ndarray, shape (NER,)
            Minimum incident speed, Eq. (A.3), in units of c.
        """
        _, ER = self._convert_validate_v_ER(v=np.array([0.0]), ER=ER)

        q = self.kin.q_from_ER(ER)
        p_nu = self.kin.p_nu_from_ER(ER)
        beta_min = self.kin.vmin_from_ER(ER)
        response = self.momentum_transfer_response(ER=ER)

        safe_p_nu = np.where(p_nu > 0.0, p_nu, 1.0)
        kernel = (
            self.sigma_A
            * response
            * self.nucleus.mass
            * q
            / (2.0 * self.wimp.mass**2 * safe_p_nu)
        )
        allowed = (p_nu > 0.0) & (ER > 0.0)
        kernel = np.nan_to_num(np.where(allowed, kernel, 0.0),
                               nan=0.0, posinf=0.0, neginf=0.0)
        return kernel, beta_min

    def dsigma_dER(self, v: NDArray, ER: NDArray) -> NDArray:
        """Evaluate the continuous differential cross section.

        Parameters
        ----------
        v : ndarray, shape (Nv,)
            Incoming speeds ``beta = v/c``.
        ER : ndarray, shape (NER,)
            Recoil energies in eV.

        Returns
        -------
        ndarray, shape (Nv, NER)
            Differential cross section in cm^2/eV. Recoils requiring a
            speed larger than the corresponding row speed are zeroed.

        Notes
        -----
        The kernel is

            d_sigma/dER = sigma_A * response(q) *
                [m_A*q/(2*m_chi^2*p_nu)] / beta^2,

        where ``q = sqrt(2*m_A*ER)`` and ``p_nu`` and ``v_min`` follow
        Dror et al., Appendix A. The halo average in ``RateCalculator`` then
        supplies ``integral_{v>v_min} g(v)/v dv``. ``RateCalculator`` uses
        ``eta_kernel`` instead, which evaluates that integral exactly;
        this method is kept for the generic speed-grid path and cross-checks.
        """
        v, ER = self._convert_validate_v_ER(v=v, ER=ER)
        kernel, beta_min = self.eta_kernel(ER)

        safe_beta = np.where(v > 0.0, v, np.inf)
        dsigma = kernel[None, :] / safe_beta[:, None]**2
        allowed = v[:, None] >= beta_min[None, :]
        return np.where(allowed, dsigma, 0.0)
