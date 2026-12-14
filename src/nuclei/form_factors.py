"""
Nuclear form factors for dark-matter direct detection.

This module provides implementations of scalar nuclear
form factors, which account for the finite spatial extent
of the nucleus and suppress coherent scattering at large
momentum transfer.

The form factor F(q) modifies the scattering amplitude,
while the corresponding nuclear response is

    |F(q)|².

Implemented models
------------------
PointLikeFormFactor
    Idealized point-like nucleus with F(q) = 1.

TabulatedFormFactor
    Form Factor defined by tabulated values.
    The form factor is specified by arrays of momentum q
    and corresponding values of F(q).

HelmFormFactor
    Standard Helm parameterization based on a
    uniform spherical nuclear density profile
    convolved with a Gaussian surface thickness.

KleinNystrandFormFactor
    Klein-Nystrand parametrization,
    using the Lewin-Smith effective radius.

SymmetrizedFermiFormFactor
    Symmetrized Fermi distribution,
    with stable zero-momentum evaluation.

Notes
-----
Momentum transfers are expressed in eV.
Natural units (c = ħ = 1) are used throughout
the module.

References
----------
Lewin, J. D. and Smith, P. F.
"Review of mathematics, numerical factors, and
corrections for dark matter experiments",
Astroparticle Physics 6 (1996) 87-112.

Klein, S. R. and Nystrand, J. A.
"Exclusive vector meson production in relativistic heavy ion collisions"
Physical Review C 60, 014903 (1999).

Sprung, D. W. L. and Martorell, J.
"On the form factor of the symmetrized Fermi density"
Journal of Physics A: Mathematical and General 30 (1997) 6525.

The Helm, KN, and SF form factor parametrizations
for dark matter direct searches can be all found in Eqs. (11-13) of
Ge, S.-F. and Titov, O.,
"Incoherent fermionic dark matter absorption
with nucleon Fermi motion",
arXiv:2405.05728.
"""

from src.nuclei.base_nuclear_response import NuclearResponse
from src.nuclei.nucleus import Nucleus
from src.utils.conversions import convert_qr_to_dimensionless
from src.utils.tabulated_data import TabulatedData

from scipy.special import spherical_jn

from abc import abstractmethod
from typing import Self
from numpy.typing import NDArray, ArrayLike
import numpy as np

class FormFactor(NuclearResponse):
    """
    Scalar nuclear form factor.

    The form factor modifies the coherent
    scattering amplitude to account for the
    finite spatial extent of the nucleus.

    The corresponding nuclear response
    is |F(q)|^2.
    """

    @abstractmethod
    def F(self, q: NDArray) -> NDArray:
        """
        Form factor F(q).
        """
        pass

    def response(self, q: NDArray) -> NDArray:
        """
        Response for a scalar nuclear form factor.

        The response is evaluated as |F(q)|^2
        """
        return self.F(q)**2

    def to_file(self,
                filename: str,
                q_max: float,
                n_points: int = 1000):
        """
        Save the form factor to a two-column text file.

        The first column contains the momentum transfer q, 
        the second column contains the corresponding values of F(q).

        Parameters
        ----------
        filename: str
            Output filename.

        q_max: float
            Maximum tabulated momentum transfer q (in eV).

        n_points: int
            Number of sample points used to tabulate F(q).
        """
        q = np.linspace(0.0, q_max, n_points)
        data = TabulatedData(x=q,
                             y=self.F(q),
                             x_name="q", y_name="F(q)")

        data.to_file(filename=filename)


class PointLikeFormFactor(FormFactor):
    """
    Point like form factor.

    It can represent one of the physical limits:
    - zero momentum transfer
    - point-like nucleus

    The form factor is given by
    F(q) = 1
    """
    def __init__(self):
        pass

    def F(self, q: NDArray) -> NDArray:
        """
        Point Like form factor F(q) = 1.

        Parameters
        ----------
        q : ndarray
            Momentum transfer in eV.

        Returns
        -------
        ndarray of 1.
        """
        q = np.asarray(q)

        return np.ones_like(q, dtype=float)


class TabulatedFormFactor(FormFactor):
    """
    Form Factor defined by tabulated values.

    The form factor is specified by arrays of momentum q
    and corresponding values of F(q).

    The tabulated form factor must satisfy |F(q)| <= 1.

    Parameters
    ----------
    q : ArrayLike
        Monotonically increasing momentum grid q in eV.
    F : ArrayLike
        Tabulated values of F(q).
    check_normalization : bool, optional
        Check that F(q=0) = 1.
        Default is true.
    """
    def __init__(self,
                 q: ArrayLike,
                 F: ArrayLike,
                 check_normalization=True):

        self._data = TabulatedData(x=q, y=F,
                                   x_name="q",
                                   y_name="F(q)")

        self._data.check_x_non_negative()
        self._data.check_abs_y_less_equal_one()

        self._q = np.asarray(self._data.x)
        self._F = np.asarray(self._data.y)

        if check_normalization:
            if not np.isclose(self.F(q=0.), 1.):
                raise ValueError("F(q=0) must equal 1.")

    def F(self, q: NDArray) -> NDArray:
        """
        Form factor F(q) for tabulated values.

        Values between tabulated points are obtained by linear interpolation.
        Values outside the tabulated range are taken to be zero.

        Parameters
        ----------
        q : ndarray
            Momentum transfer in eV.

        Returns
        -------
        ndarray.
        """
        return np.interp(q, self._q, self._F,
                         left=0.0, right=0.0)

    @classmethod
    def from_file(cls,
                  filename: str,
                  check_normalization=True) -> Self:
        """
        Construct a tabulated form factor from a text file produced
        by to_file().

        The file must contain exactly two columns corresponding to
        momentum and F(q) values.

        Parameters
        ----------
        filename: str
            Input filename.
        check_normalization : bool, optional
            Check that F(q=0) = 1.
            Default is true.

        Returns
        -------
        TabulatedFormFactor
        """
        data = TabulatedData.from_file(filename)
        return cls(q=data.x, F=data.y,
                   check_normalization=check_normalization)

# Standard diffuseness parameter of the
# two-parameter Fermi density profile.
DEFAULT_FERMI_DIFFUSENESS_FM = 0.52
# Gaussian surface thickness used in the
# Lewin-Smith Helm parameterization.
DEFAULT_SURFACE_THICKNESS_FM = 0.9

class EffectiveRadiusFormFactor(FormFactor):
    """
    Base class for form factors that depend on the
    Lewin-Smith effective nuclear radius R1.

    The effective radius is defined as
        R1² = c² + 7π²a²/3 - 5s²

    where
        c : Fermi half-density radius
        a : Fermi surface diffuseness
        s : Gaussian surface thickness

    Parameters
    ----------
    nucleus : Nucleus
        Target nucleus.
    a_fm : float, optional
        Fermi diffuseness parameter in fm.
        Default is 0.52 fm.
    s_fm : float, optional
        Gaussian surface thickness in fm.
        Default is 0.9 fm.

    Raises
    ------
    ValueError
        If a_fm or s_fm are unphysical.
        If the supplied parameters lead to a
        non-positive value of R1².

    Notes
    -----
    This class is intended as a common base for
    Helm-like form factors that employ the
    Lewin-Smith effective radius prescription.
    """
    def __init__(self,
                 nucleus: Nucleus,
                 a_fm: float = DEFAULT_FERMI_DIFFUSENESS_FM,
                 s_fm: float = DEFAULT_SURFACE_THICKNESS_FM):
        self.c_fm = nucleus.fermi_half_density_radius_fm

        if not np.isfinite(a_fm) or a_fm < 0:
            raise ValueError("Unphysical a_fm")
        self.a_fm = a_fm

        if not np.isfinite(s_fm) or s_fm < 0:
            raise ValueError("Unphysical s_fm")
        self.s_fm = s_fm

        _ = self.R1_fm

    @property
    def R1_fm(self) -> float:
        """
        Lewin-Smith effective nuclear radius R1 (fm).

        Raises
        ------
        ValueError
        If the supplied parameters lead to a negative
        value of R1².

        Notes
        -----
        The effective radius is
        R1² = c² + 7π²a²/3 - 5s².
        Default parameters follow Lewin & Smith (1996).
        """
        R1_square = self.c_fm**2 + 7 / 3 * np.pi**2 * self.a_fm**2  - 5 * self.s_fm**2
        if R1_square <= 0:
            raise ValueError("Supplied parameters lead to a non-positive R1^2")
        return np.sqrt(R1_square)


class HelmFormFactor(EffectiveRadiusFormFactor):
    """
    Helm nuclear form factor.

    The form factor is given by

    F(q) = 3 j1(qR1)/(qR1) exp(-(qs)^2/2)

    using the Lewin-Smith parameterization.

    Parameters
    ----------
    nucleus : Nucleus
        Target nucleus.
    a_fm : float, optional
        Fermi diffuseness parameter in fm.
        Default is 0.52 fm.
    s_fm : float, optional
        Gaussian surface thickness in fm.
        Default is 0.9 fm.

    Notes
    -----
    Default values reproduce the Lewin-Smith
    Helm parameterization.
    """
    def __init__(self,
                 nucleus: Nucleus,
                 a_fm: float = DEFAULT_FERMI_DIFFUSENESS_FM,
                 s_fm: float = DEFAULT_SURFACE_THICKNESS_FM):
        super().__init__(nucleus=nucleus, a_fm=a_fm, s_fm=s_fm)

    def F(self, q: NDArray) -> NDArray:
        """
        Helm Form Factor

        Parameters
        ----------
        q : ndarray
            Momentum transfer in eV.

        Returns
        -------
        ndarray
            Helm form factor F(q).

        Notes
        -----
        The normalization satisfies F(0) = 1.
        Signed inputs are interpreted through their magnitude |q|.

        The implementation uses the
        Lewin-Smith parameterization.
        """
        q = np.asarray(q)

        qR1 = convert_qr_to_dimensionless(np.abs(q) * self.R1_fm)
        qs2 = convert_qr_to_dimensionless(np.abs(q) * self.s_fm) ** 2

        F = np.ones_like(qR1)
        mask = qR1 != 0

        F[mask] = 3 * spherical_jn(1, qR1[mask]) / qR1[mask] * np.exp(-qs2[mask] / 2)

        return F


class KleinNystrandFormFactor(EffectiveRadiusFormFactor):
    """
    Klein-Nystrand nuclear form factor.

    F(q) = 3 j1(x)/x / (1 + y**2),
    x = |q| R1 / (hbar*c), y = |q| a_k / (hbar*c).

    where a_k is the KN range parameter.

    Parameters
    ----------
    nucleus : Nucleus
        Target nucleus.
    a_fm : float, optional
        Fermi diffuseness parameter in fm.
        Default is 0.52 fm.
    s_fm : float, optional
        Gaussian surface thickness in fm.
        Default is 0.9 fm.
    a_k_fm : float, optional
        KN range parameter.
        Default is 0.7 fm.

    Notes
    -----
    F returns the amplitude;
    inherited response(q) returns F(q)**2.

    References
    ----------
    Klein, S. R. and Nystrand, J. A.,
    Phys. Rev. C 60, 014903 (1999).

    Ge, S.-F. and Titov, O.,
    arXiv:2405.05728v2, Eq. (12)
    """
    def __init__(self,
                 nucleus: Nucleus,
                 a_fm: float = DEFAULT_FERMI_DIFFUSENESS_FM,
                 s_fm: float = DEFAULT_SURFACE_THICKNESS_FM,
                 a_k_fm: float = 0.7):
        super().__init__(nucleus=nucleus, a_fm=a_fm, s_fm=s_fm)

        if not np.isfinite(a_k_fm) or a_k_fm < 0:
            raise ValueError("Unphysical a_k_fm")
        self.a_k_fm = a_k_fm

    def F(self, q: NDArray) -> NDArray:
        """
        Klein-Nystrand form Factor F(q).

        Parameters
        ----------
        q : ndarray
            Momentum transfer in eV.

        Returns
        -------
        ndarray
            KN form factor F(q).

        Notes
        -----
        The normalization satisfies F(0) = 1.
        Signed inputs are interpreted through their magnitude |q|.
        """
        q = np.asarray(q, dtype=float)

        qR1 = convert_qr_to_dimensionless(np.abs(q) * self.R1_fm)
        qa_k = convert_qr_to_dimensionless(np.abs(q) * self.a_k_fm)

        result = np.ones_like(qR1, dtype=float)
        mask = qR1 != 0
        result[mask] = (
            3 * spherical_jn(1, qR1[mask]) / qR1[mask]
            / (1 + qa_k[mask]**2)
        )
        return result


class SymmetrizedFermiFormFactor(FormFactor):
    """
    Symmetrized Fermi nuclear form factor.

    Define x = |q| c/(hbar*c_light),
    y = pi*|q| a/(hbar*c_light),
    and k = pi*a/c,

        F(q) = (3/x) * [sin(x)/x**2 * y/tanh(y) - cos(x)/x]
               * y/sinh(y) / (1 + k**2),

    where c is the Fermi half-density radius in fm and a = 0.52 fm.
    Here c is a nuclear length, not the speed of light.

    Parameters
    ----------
    nucleus : Nucleus
        Target nucleus.
    a_fm : float, optional
        Fermi diffuseness parameter in fm.
        Default is 0.52 fm.

    Notes
    -----
    F returns the amplitude;
    inherited response(q) returns F(q)**2.

    The computation of F(q) uses an algebraically equivalent expression,
    which is stable numerically for small momentum transfer.

    References
    ----------
    Sprung, D. W. L. and Martorell, J.,
    J. Phys. A 30 (1997) 6525.

    Ge, S.-F. and Titov, O.,
    arXiv:2405.05728v2, Eq. (13)
    """

    def __init__(self,
                 nucleus: Nucleus,
                 a_fm: float = DEFAULT_FERMI_DIFFUSENESS_FM):

        if not np.isfinite(a_fm) or a_fm <= 0:
            raise ValueError("Unphysical a_fm")
        self.a_fm = a_fm

        self.c_fm = nucleus.fermi_half_density_radius_fm

    @staticmethod
    def _j1_over_x(x: NDArray) -> NDArray:
        """
        Stable j1(x)/x, including the limit 1/3 at x=0.
        """
        result = np.empty_like(x, dtype=float)
        small = np.abs(x) < 0.1
        z = x[small]**2
        result[small] = (
            1/3 - z/30 + z**2/840 - z**3/45360 + z**4/3991680
        )
        other = ~small
        result[other] = spherical_jn(1, x[other]) / x[other]
        return result

    @staticmethod
    def _coth_correction(y: NDArray) -> NDArray:
        """
        Stable evaluation of (y coth(y) - 1) / y²
        including the limiting value 1/3 at y = 0.
        """
        result = np.empty_like(y, dtype=float)
        small = np.abs(y) < 0.1
        z = y[small]**2
        result[small] = (
            1/3 - z/45 + 2*z**2/945 - z**3/4725 + 2*z**4/93555
        )
        other = ~small
        result[other] = (
            y[other] / np.tanh(y[other]) - 1
        ) / y[other]**2
        return result

    @staticmethod
    def _y_over_sinh_y(y: NDArray) -> NDArray:
        """
        Stable evaluation of y / sinh(y)
        for nonnegative y.
        """
        result = np.ones_like(y, dtype=float)
        nonzero = y != 0
        z = y[nonzero]
        result[nonzero] = 2*z*np.exp(-z) / (-np.expm1(-2*z))
        return result

    def F(self, q: NDArray) -> NDArray:
        """
        Symmetrized Fermi Form Factor,
        stable form.

        Parameters
        ----------
        q : ndarray
            Momentum transfer in eV.

        Returns
        -------
        ndarray
            SF form factor F(q).

        Notes
        -----
        Direct evaluation subtracts nearly equal terms at q=0.
        This class uses the algebraically equivalent expression

        F = 3/(1+k**2) * [j1(x)/x + k**2*h(y)*sin(x)/x] * y/sinh(y),
        h(y) = (y/tanh(y) - 1)/y**2.

        Small-argument series remove cancellation.
        A decaying-exponential expression for y/sinh(y) avoids
        sinh overflow at large momentum.
        These are numerical evaluations, not additional physics.

        The normalization satisfies F(0) = 1.
        Signed inputs are interpreted through their magnitude |q|.
        """
        q = np.asarray(q, dtype=float)

        x = convert_qr_to_dimensionless(np.abs(q) * self.c_fm)
        y = convert_qr_to_dimensionless(np.pi * np.abs(q) * self.a_fm)
        k2 = (np.pi * self.a_fm / self.c_fm)**2

        # np.sinc(t) = sin(pi*t)/(pi*t), including its exact limit at zero.
        result = (
            3 / (1 + k2)
            * (self._j1_over_x(x)
               + k2 * self._coth_correction(y) * np.sinc(x / np.pi))
            * self._y_over_sinh_y(y)
        )
        result = np.asarray(result, dtype=float)
        result = np.where(x == 0, 1.0, result)
        return result
