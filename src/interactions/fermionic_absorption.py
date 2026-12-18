"""
Coherent neutral-current fermionic DM absorption,

    chi + A -> nu + A.

Implemented models
------------------
FermionicAbsorptionInteraction
    Monochromatic fermionic DM absorption, without velocity broadening
    (Dror et al., Eqs. (3.4)-(3.8)).

VelocityBroadenedFermionicAbsorptionInteraction
    Fermionic DM absorption combining the O(v) differential cross section
    of Dror et al., Appendix A, with exact relativistic recoil bounds.
    Includes leading-order velocity broadening beyond the monochromatic
    approximation.

Common conventions
------------------
The input sigma_NC is Dror's target-independent per-nucleon coefficient
sigma_NC = m_chi^2 / (4*pi*Lambda**4), converted to cm^2.
sigma_NC is the velocity-independent per-nucleon normalization coefficient
defined by Dror et al. It is not the physical absorption cross section
at a specified incoming velocity.
The sigma_reference property returns sigma_NC.
The coherent factor A**2 is applied once, inside each class;
there is no additional nuclear-mass rescaling.

response(q) is the product of the nuclear and propagator responses.
FormFactor.response already contains F(q)**2 and must not be squared again.
The detector supplies the number of target nuclei and exposure time.

Both models neglect incoherent absorption on single nucleons and assume
non-relativistic DM and a massless neutrino.

Monochromatic model
-------------------
At leading order the recoil energy is fixed,

    E_abs = m_chi^2 / (2 * (m_A + m_chi)),
    q_abs = m_chi * sqrt(1 / (1 + m_chi / m_A)),
    d_sigma_A/d_ER = sigma_NC * A^2 * response(q_abs)
                    * delta(E_R - E_abs) / beta.

For a normalized halo, multiplication by the physical flux in RateCalculator
gives an integrated rate per nucleus of

    (rho_chi/m_chi) * c * sigma_NC * A^2 * response(q_abs).

Velocity-broadened model
------------------------
VelocityBroadenedFermionicAbsorptionInteraction retains the O(v) term of
energy conservation, following Dror et al., Appendix A, Eqs. (A.1)-(A.6).
At fixed incident speed the recoil energy spans a finite interval, and the
halo average broadens the monochromatic line into a continuous spectrum.
It uses the same sigma_NC normalization and the same nuclear and propagator
responses as the monochromatic model, with
VelocityBroadenedAbsorptionKinematics.

Units
-----
mass       -> eV
energy     -> eV
momentum   -> eV
velocity   -> c = 1
sigma_NC   -> cm^2
dsigma/dER -> cm^2/eV

References
----------
J. A. Dror, G. Elor and R. McGehee,
"Absorption of Fermionic Dark Matter by Nuclear Targets",
Journal of High Energy Physics, JHEP 02 (2020) 134.
DOI: 10.1007/JHEP02(2020)134.
arXiv:1908.10861v2 [hep-ph], Eqs. (3.4)-(3.8) and Appendix A.

Examples
--------
>>> from src.nuclei.isotopes import Ar40
>>> from src.interactions.particles import WIMP
>>> from src.kinematics.absorption_kinematics import (
...     VelocityBroadenedAbsorptionKinematics)

>>> wimp = WIMP(mass=40e6, spin=0.5)

>>> kin = VelocityBroadenedAbsorptionKinematics(mX=wimp.mass, mT=Ar40.mass)

>>> interaction = VelocityBroadenedFermionicAbsorptionInteraction(
...     wimp=wimp,
...     nucleus=Ar40,
...     kinematics=kin,
...     sigma_NC=1e-48,
... )

>>> v = np.linspace(1e-5, 2.6e-3, 2000)
>>> ER = np.linspace(kin.ER_min(v[-1]), kin.ER_max(v[-1]), 500)

>>> dsigma = interaction.dsigma_dER(v=v, ER=ER)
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


class VelocityBroadenedFermionicAbsorptionInteraction(InteractionModel):
    """
    Velocity-broadened fermionic DM absorption, chi + N -> nu + N.

    Coherent, isoscalar neutral-current absorption on a nucleus, including
    the leading velocity dependence of energy conservation
    (Dror et al., Appendix A).

    At O(v), energy conservation fixes the angle between q and the DM
    velocity (Eqs. A.1-A.2). The allowed range of that angle requires

        v >= v_min(ER) = |ER + q - m_chi| / m_chi            (Eq. A.3),

    and the differential rate per target nucleus is

        dR/dER = (rho_chi/m_chi) * sigma_NC * A^2 * response(q)
                 * m_A q / (2 m_chi^2 p_nu)
                 * integral_{v > v_min} g(v)/v dv           (Eq. A.6),

    where:
        q
            Momentum transfer, q = sqrt(2 m_A ER).
        p_nu
            Outgoing neutrino momentum (Eq. A.4),
            p_nu = sqrt(2 m_chi q - 2 ER (m_A + q)).
        sigma_NC
            Dror's per-nucleon coefficient,
            sigma_NC = m_chi^2 / (4 pi Lambda^4); see the module notes.
        A
            Mass number; A^2 is the coherent enhancement.
        response(q)
            Product of nuclear and propagator responses;
            for a form factor it equals F(q)^2.
        g(v)
            Normalized speed distribution in the detector frame.

    The interaction provides the differential cross section

        dsigma/dER (v) = sigma_NC A^2 response(q)
                         * m_A q / (2 m_chi^2 p_nu) / v^2

    inside the kinematically allowed region and zero elsewhere.
    RateCalculator integrates v * dsigma/dER * g(v) over v,
    which reproduces the halo integral of Eq. (A.6).

    Parameters
    ----------
    wimp : WIMP
        Incident DM particle; mass in eV.
    nucleus : Nucleus
        Recoiling target nucleus; mass in eV.
    kinematics : VelocityBroadenedAbsorptionKinematics
        Relativistic absorption kinematics with a small effective
        neutrino mass, with matching DM and target masses.
        It defines the allowed interval [ER_min(v), ER_max(v)].
    sigma_NC : float, optional
        Finite, non-negative per-nucleon coefficient sigma_NC of Dror,
        in cm^2. Default is 1e-40 cm^2.
        Same convention as FermionicAbsorptionInteraction:
        use the same value for all targets at fixed DM mass and
        microscopic coupling. The interaction applies A**2 internally.
    nuclear_response : NuclearResponse, optional
        Dimensionless cross-section response. Defaults to point-like.
        FormFactor instances already return F(q)^2 through response(q).
    propagator : Propagator, optional
        Dimensionless cross-section response. Defaults to point-like.

    Raises
    ------
    TypeError
        If kinematics is not a VelocityBroadenedAbsorptionKinematics.
    ValueError
        If sigma_NC is not finite or is negative.

    Notes
    -----
    Validity. The kernel follows Appendix A at O(v), for m_chi << m_A,
    a non-relativistic recoil and a massless neutrino.
    The recoil bounds used for masking are the exact relativistic ones of
    VelocityBroadenedAbsorptionKinematics; at O(v) they coincide with
    Eq. (A.3). The responses are evaluated at the relativistic
    q = sqrt(ER (ER + 2 m_A)) of the kinematics, which differs from
    sqrt(2 m_A ER) by a relative O(ER/m_A) ~ 1e-6.
    Grid validation and kinematic masking follow InteractionModel.
    At v=0 the differential cross section is assigned zero, as in SI.

    Approximate kernel and exact bounds. The kernel sets recoils with
    p_nu^2 <= 0 (Eq. A.4) to zero. This guard never acts inside the
    exact bounds, where p_nu is close to m_chi (p_nu^2 > 0.99 m_chi^2
    up to beta = 0.01 for m_chi = 40-200 MeV on Ar40 and Xe131; see
    tests), so it introduces no exclusion. The only difference between
    the exact bounds and those of Eq. (A.3) is at the spectral edges:
    about 0.06 eV on a 150 eV wide line (40 MeV, Ar40) and about 2 eV on
    a 3.8 keV wide line (200 MeV, Ar40), for the standard halo.

    Monochromatic limit. Integrating the rate over ER gives the
    leading-order rate of FermionicAbsorptionInteraction (Eq. 3.7),

        (rho_chi/m_chi) * c * sigma_NC * A^2 * response(q_abs),

    up to O(m_chi/m_A) corrections (about -1.5 m_chi/m_A for a
    point-like nucleus, e.g. -0.16% at 40 MeV on Ar40).
    This difference is a physical-model effect, not a numerical error:
    it is the accuracy of the leading-order monochromatic model.
    The velocity-broadened model is the more accurate of the two.

    Numerical integration. The line is narrow (about 150 eV wide at
    m_chi = 40 MeV on Ar40, for the standard halo) and dsigma/dER jumps
    from zero at v_min(ER). The speed grid (num_v in RateCalculator.dRdER)
    and the ER grid must resolve it.
    The trapezoidal error on the step scales as 1/num_v and is largest
    in the tails of the line, where the halo integral tends to zero.

    With this model, call RateCalculator.expected_counts with num_ER=5000.
    The default num_ER=500 puts only a few ER points on the line, and the
    counts depend on where the line falls on the grid: the bias reaches
    about 1.5% (standard halo, m_chi = 40 and 200 MeV on Ar40).
    With num_ER=5000 it stays below 1e-3.

    References
    ----------
    J. A. Dror, G. Elor and R. McGehee,
    "Absorption of Fermionic Dark Matter by Nuclear Targets",
    Journal of High Energy Physics, JHEP 02 (2020) 134.
    DOI: 10.1007/JHEP02(2020)134.
    arXiv:1908.10861v2 [hep-ph], Appendix A, Eqs. (A.1)-(A.6);
    monochromatic limit, Eq. (3.7).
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
            nuclear_response=nuclear_response,
            propagator=propagator,
        )

        self.sigma_NC = float(sigma_NC)
        self._validate_sigma_reference()

    def dsigma_dER(self, v: NDArray, ER: NDArray) -> NDArray:
        """
        Differential cross section, masked.

        Evaluates

        dsigma/dER = sigma_NC A^2 response(q)
                     * m_A q / (2 m_chi^2 p_nu) / v^2

        with q = sqrt(2 m_A ER) and p_nu from Dror et al., Eq. (A.4),
        and response(q) including the nuclear form factor and
        propagator response.

        Recoils outside [ER_min(v), ER_max(v)] of the kinematics,
        recoils with p_nu <= 0, and the row at v=0 are returned as zero.
        The p_nu guard never acts inside the exact bounds.

        Parameters
        ----------
        v : ndarray, shape (Nv,)
            Incoming WIMP-speed grid
            in unit c=1.
        ER : ndarray, shape (NER,)
            Recoil-energy grid in eV.

        Returns
        -------
        ndarray, shape (Nv, NER)

            Differential cross section evaluated
            on the speed-recoil-energy mesh,
            in cm^2/eV.

            Axis convention:
            axis 0 -> speed
            axis 1 -> recoil energy

        Both inputs must be non-empty, finite, strictly increasing 1D
        grids (singletons are allowed), with v >= 0 and ER >= 0.
        """
        v, ER = self._convert_validate_v_ER(v=v, ER=ER)
        ER_grid, v_grid = self._broadcast_grids(v=v, ER=ER)

        # q and p_nu as in Dror et al., Eq. (A.4) (non-relativistic recoil);
        # the kinematic mask uses the exact relativistic bounds.
        q = np.sqrt(2.0 * self.nucleus.mass * ER_grid)
        p_nu_squared = (2.0 * self.wimp.mass * q
                        - 2.0 * ER_grid * (self.nucleus.mass + q))
        p_nu = np.sqrt(np.maximum(p_nu_squared, 0.0))
        response = self.momentum_transfer_response(ER=ER_grid)

        kinematic_prefactor = np.where(
            (v_grid > 0) & (p_nu > 0),
            self.nucleus.mass * q
            / (2.0 * self.wimp.mass**2 * np.where(p_nu > 0, p_nu, 1.0)
               * np.where(v_grid > 0, v_grid, 1.0)**2),
            0.0,
        )

        dsigma_unmasked = self.sigma_A * response * kinematic_prefactor

        return self._apply_mask_to_dsigmadER(
            dsigmadER=dsigma_unmasked, v=v, ER=ER)

    @property
    def sigma_reference(self) -> float:
        """Target-independent per-nucleon coefficient sigma_NC, in cm^2."""
        return self.sigma_NC

    @property
    def sigma_A(self) -> float:
        """
        Coherent nuclear coefficient, in cm^2.

        Defined as

        sigma_A = A^2 * sigma_NC.

        It excludes the nuclear and propagator responses and the
        kinematic factor m_A q / (2 m_chi^2 p_nu v^2); it is a
        normalization, not an integrated physical cross section.
        """
        return self.nucleus.A**2 * self.sigma_NC
