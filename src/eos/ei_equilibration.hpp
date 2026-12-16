#ifndef EOS_EI_EQUILIBRATION_HPP_
#define EOS_EI_EQUILIBRATION_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ei_equilibration.hpp
//! \brief Electron-ion temperature equilibration (issue #234, 3T consistency 4/4).
//!
//! Collisional energy exchange between electrons and ions on the Spitzer timescale
//! (Braginskii 1965; NRL Plasma Formulary):
//!     Q_ei = K (T_e - T_i),   K = 3 (m_e/m_i) n_e k_B / tau_e        [W m^-3 K^-1],
//! with the electron collision time tau_e = braginskii::ElectronCollisionTime(n_e, T_e,
//! Z, lnL).  The electrons lose Q_ei and the ions gain it, so e_ele + e_ion is invariant
//! (the total energy E is untouched; e_ion = E - KE - ME - e_ele by subtraction).
//!
//! Coulomb logarithm: Lee & More (1984), as in the Ellison et al. (2025) model set,
//!     lnL = max(2, 0.5 ln(1 + b_max^2/b_min^2)),
//!     b_max = max(lambda_D, a_i),
//!     1/lambda_D^2 = e^2/(eps0 k_B) (n_e/T_e + Z^2 n_i/T_i),
//!     b_min = max(Z e^2/(4 pi eps0 3 k_B T_e), hbar/(2 sqrt(3 m_e k_B T_e))),
//!     a_i = (3/(4 pi n_i))^(1/3).
//! Fidelity note: the classical electron temperature is used in lambda_D and b_min
//! (Lee & More replace it by sqrt(T_e^2 + T_F^2) in degenerate matter); a fixed lnL can
//! be forced instead (`eiq_lnlam` > 0).
//!
//! Time integration: point-implicit (backward Euler in the temperature difference with K
//! and the heat capacities C_s = d e_s/d T_s frozen at the start of the step),
//!     X = dt K dT^n / (1 + dt K (1/C_e + 1/C_i)),   e_ele -= X,
//! which is unconditionally stable and never reverses the sign of T_e - T_i for a linear
//! closure.  For a tabulated closure a stiff step (dt K (1/C_e + 1/C_i) >= 1) is also
//! capped at the exchange that brings both species to the common temperature T*
//! (rho e_e(T*) + rho e_i(T*) = e_ele + e_ion); a non-stiff step moves at most half the
//! linearised gap.

#include <cmath>

#include "athena.hpp"
#include "diffusion/braginskii_transport.hpp"

namespace eiq {

constexpr Real kHbar = 1.054571817e-34;   // J s

//----------------------------------------------------------------------------------------
//! \struct EIQParams
//! \brief Physical + unit-conversion parameters (trivially copyable, captured by value).
struct EIQParams {
  Real zbar = 1.0;          //!< ideal EOS: mean ionization (tabulated: table Zbar)
  Real zbar_floor = 0.0;    //!< tabulated: floor on the table Zbar (cold valence Z*)
  Real mi_si = braginskii::kProtonMass;  //!< ion mass [kg]
  Real lnlam = 0.0;         //!< > 0: fixed Coulomb log; else Lee-More
  Real ni_per_rho = 1.0;    //!< code density -> n_i [m^-3]
  Real t_to_kelvin = 1.0;   //!< code (species) temperature -> K
  Real k_to_code = 1.0;     //!< K [W m^-3 K^-1] -> code energy density/time/code temp
};

//----------------------------------------------------------------------------------------
//! \fn Real LeeMoreCoulombLog
//! \brief Lee & More (1984) Coulomb logarithm (SI inputs: n [m^-3], T [K]); floor 2.
KOKKOS_INLINE_FUNCTION
Real LeeMoreCoulombLog(Real n_e, Real n_i, Real Z, Real te, Real ti) {
  using namespace braginskii;  // NOLINT(build/namespaces)
  const Real e2 = SQR(kElementaryCharge);
  Real inv_ld2 = e2/(kVacuumEps0*kBoltzmann)*(n_e/te + SQR(Z)*n_i/ti);
  Real ld = 1.0/Kokkos::sqrt(inv_ld2);
  Real ai = Kokkos::cbrt(3.0/(4.0*kPi*n_i));
  Real bmax = Kokkos::fmax(ld, ai);
  Real bcl = Z*e2/(4.0*kPi*kVacuumEps0*3.0*kBoltzmann*te);
  Real bqm = kHbar/(2.0*Kokkos::sqrt(3.0*kElectronMass*kBoltzmann*te));
  Real bmin = Kokkos::fmax(bcl, bqm);
  return Kokkos::fmax(2.0, 0.5*Kokkos::log(1.0 + SQR(bmax/bmin)));
}

//----------------------------------------------------------------------------------------
//! \fn Real ExchangeCoeffSI
//! \brief K = 3 (m_e/m_i) n_e k_B / tau_e [W m^-3 K^-1] (SI inputs).
KOKKOS_INLINE_FUNCTION
Real ExchangeCoeffSI(Real n_e, Real Z, Real te, Real mi, Real lnl) {
  using namespace braginskii;  // NOLINT(build/namespaces)
  Real tau_e = ElectronCollisionTime(n_e, te, Z, lnl);
  return 3.0*(kElectronMass/mi)*n_e*kBoltzmann/tau_e;
}

//----------------------------------------------------------------------------------------
//! \fn Real ExchangeCoeffCode
//! \brief K in code units at code density rho, ionization Z and code temperatures.
KOKKOS_INLINE_FUNCTION
Real ExchangeCoeffCode(const EIQParams &p, Real rho, Real Z, Real te, Real ti) {
  Real n_i = p.ni_per_rho*rho;
  Real n_e = Z*n_i;
  Real te_k = p.t_to_kelvin*te, ti_k = p.t_to_kelvin*ti;
  Real lnl = (p.lnlam > 0.0) ? p.lnlam : LeeMoreCoulombLog(n_e, n_i, Z, te_k, ti_k);
  return p.k_to_code*ExchangeCoeffSI(n_e, Z, te_k, p.mi_si, lnl);
}

//----------------------------------------------------------------------------------------
//! \fn Real PointImplicitExchange
//! \brief Energy the electrons give the ions over dt (backward Euler in T_e - T_i with
//! frozen K and heat capacities ce, ci).  Sign follows T_e - T_i.
KOKKOS_INLINE_FUNCTION
Real PointImplicitExchange(Real kcode, Real te, Real ti, Real ce, Real ci, Real dt) {
  if (!(kcode > 0.0) || !(ce > 0.0) || !(ci > 0.0) || !(dt > 0.0)) return 0.0;
  // = a dT/(1 + a (1/ce + 1/ci)), a = dt K, written so a -> inf stays finite
  Real x = (te - ti)/(1.0/(dt*kcode) + 1.0/ce + 1.0/ci);
  return Kokkos::isfinite(x) ? x : 0.0;
}

}  // namespace eiq

#endif  // EOS_EI_EQUILIBRATION_HPP_
