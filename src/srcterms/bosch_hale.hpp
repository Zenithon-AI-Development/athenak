#ifndef SRCTERMS_BOSCH_HALE_HPP_
#define SRCTERMS_BOSCH_HALE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file bosch_hale.hpp
//! \brief Maxwellian thermonuclear reactivities <sigma v> of H.-S. Bosch and G. M. Hale,
//!  "Improved formulas for fusion cross-sections and thermal reactivities",
//!  Nucl. Fusion 32, 611 (1992), Eqs. (12)-(14) with the Table VII coefficients:
//!
//!     theta = T / ( 1 - T (C2 + T (C4 + T C6)) / (1 + T (C3 + T (C5 + T C7))) )
//!     xi    = ( B_G^2 / (4 theta) )^(1/3)
//!     <sigma v> = C1 theta sqrt( xi / (m_r c^2 T^3) ) exp(-3 xi)        [cm^3/s]
//!
//!  with T the ion temperature in keV.  The fit is valid for 0.2 <= T <= 100 keV
//!  (Table VII); callers clamp to that range (below 0.2 keV the rates are negligible
//!  for MagLIF burn, above 100 keV the fit is held at its 100 keV value).  Used by the
//!  thermonuclear burn source (#239, srcterms/hed_sources.hpp) for the B5 (DD) and B6
//!  (DT) MagLIF benchmarks.  All functions are host + device.

#include "athena.hpp"

namespace bosch_hale {

//! Reaction channels.
enum class Reaction {dt_n,     //!< T(d,n)4He
                     dd_n,     //!< D(d,n)3He
                     dd_p,     //!< D(d,p)T
                     dhe3_p};  //!< 3He(d,p)4He (#285; fit valid 0.5-190 keV)

//! Validity range of the fits [keV] (Bosch & Hale Table VII).
constexpr Real kTminKeV = 0.2;
constexpr Real kTmaxKeV = 100.0;
//! Validity range of the 3He(d,p)4He fit (Table VII): 0.5-190 keV (#285).  The burn
//! package holds it at 190 keV (ClampedReactivityRange), not at the 100 keV of the
//! other channels.
constexpr Real kTminDHe3KeV = 0.5;
constexpr Real kTmaxDHe3KeV = 190.0;

//----------------------------------------------------------------------------------------
//! \fn Reactivity
//! \brief <sigma v> [cm^3/s] at ion temperature T [keV] (T > 0; no clamping here).
KOKKOS_INLINE_FUNCTION
Real Reactivity(Reaction r, Real t_kev) {
  Real bg, mrc2, c1, c2, c3, c4, c5, c6, c7;
  switch (r) {
    case Reaction::dt_n:
      bg = 34.3827; mrc2 = 1124656.0;
      c1 = 1.17302e-9; c2 = 1.51361e-2; c3 = 7.51886e-2; c4 = 4.60643e-3;
      c5 = 1.35000e-2; c6 = -1.06750e-4; c7 = 1.36600e-5;
      break;
    case Reaction::dd_n:
      bg = 31.3970; mrc2 = 937814.0;
      c1 = 5.43360e-12; c2 = 5.85778e-3; c3 = 7.68222e-3; c4 = 0.0;
      c5 = -2.96400e-6; c6 = 0.0; c7 = 0.0;
      break;
    case Reaction::dhe3_p:
      bg = 68.7508; mrc2 = 1124572.0;
      c1 = 5.51036e-10; c2 = 6.41918e-3; c3 = -2.02896e-3; c4 = -1.91080e-5;
      c5 = 1.35776e-4; c6 = 0.0; c7 = 0.0;
      break;
    case Reaction::dd_p:
    default:
      bg = 31.3970; mrc2 = 937814.0;
      c1 = 5.65718e-12; c2 = 3.41267e-3; c3 = 1.99167e-3; c4 = 0.0;
      c5 = 1.05060e-5; c6 = 0.0; c7 = 0.0;
      break;
  }
  const Real t = t_kev;
  const Real num = t*(c2 + t*(c4 + t*c6));
  const Real den = 1.0 + t*(c3 + t*(c5 + t*c7));
  const Real theta = t/(1.0 - num/den);
  const Real xi = Kokkos::cbrt(bg*bg/(4.0*theta));
  return c1*theta*Kokkos::sqrt(xi/(mrc2*t*t*t))*Kokkos::exp(-3.0*xi);
}

//----------------------------------------------------------------------------------------
//! \fn ClampedReactivity
//! \brief <sigma v> with the burn package's range policy: 0 below t_min_kev, the
//!  100 keV value above the fit's upper bound.
KOKKOS_INLINE_FUNCTION
Real ClampedReactivity(Reaction r, Real t_kev, Real t_min_kev) {
  if (!(t_kev >= t_min_kev)) { return 0.0; }
  return Reactivity(r, fmin(t_kev, kTmaxKeV));
}

//----------------------------------------------------------------------------------------
//! \fn ClampedReactivityRange
//! \brief <sigma v> with an explicit range: 0 below t_min_kev, held at t_max_kev above.
KOKKOS_INLINE_FUNCTION
Real ClampedReactivityRange(Reaction r, Real t_kev, Real t_min_kev, Real t_max_kev) {
  if (!(t_kev >= t_min_kev)) { return 0.0; }
  return Reactivity(r, fmin(t_kev, t_max_kev));
}

}  // namespace bosch_hale

#endif  // SRCTERMS_BOSCH_HALE_HPP_
