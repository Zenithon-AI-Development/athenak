#ifndef UTILS_TRBDF2_HPP_
#define UTILS_TRBDF2_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file trbdf2.hpp
//! \brief #397: one TR-BDF2 step for the point-implicit exchange sub-steps of the Strang
//! chain (grey and multigroup matter-radiation coupling, electron-ion exchange), built
//! from the backward-Euler (BE) stage solvers those couplings already have.
//!
//! WHY.  A Strang composition (1/2 B) A (1/2 B) is second order only when every
//! sub-step is solved to second order (Strang 1968, SIAM J. Numer. Anal. 5, 506; Hairer,
//! Lubich & Wanner 2006, sec. II.5).  The coupling half steps were one BE solve each
//! (first order), so the split MagLIF stack was first order in time (#287, ADR-0009
//! addendum).
//!
//! CHOICE.  The exchange terms are stiff relaxations (c chi_a dt and the e-i rate times
//! dt reach 1e3 and more in dense cells).  The trapezoidal rule (Crank-Nicolson) is
//! A-stable but not L-stable: its stability function R(z) = (1 + z/2)/(1 - z/2) tends to
//! -1 as z -> -inf, so a stiff exchange flips sign every step and is not damped (the
//! "ringing" of CN on stiff decay; Hairer & Wanner 1996, Solving ODEs II, sec. IV.3;
//! Hosea & Shampine 1996, Appl. Numer. Math. 20, 21).  TR-BDF2 (Bank, Coughran, Fichtner,
//! Grosse, Rose & Smith 1985, IEEE Trans. Electron Devices 32, 1992; Hosea & Shampine
//! 1996) is second order, L-stable (R(-inf) = 0) and needs only BE-type solves, so the
//! existing nonlinear, table-correct, energy-conserving BE kernels are reused unchanged.
//! With gamma = 2 - sqrt(2) both implicit solves have the same step gamma h/2.
//!
//! THE STEP (h = the sub-step, dt/2 in the Strang chain).  BE(r, tau) denotes the BE
//! solve  y - tau f(y) = r.
//!   1. TR stage to t + gamma h, as the implicit midpoint rule:
//!      y_m = BE(y_n, gamma h/2), y_g = 2 y_m - y_n  (so y_g = y_n + gamma h
//!      f((y_n + y_g)/2)).  For linear f this equals the trapezoidal stage of Bank et
//!      al.; for nonlinear f both are second-order accurate, so the composite keeps
//!      order 2 and the same linear stability function.
//!   2. BDF2 stage to t + h:  y_1 = BE(A y_g + B y_n, gamma h/2),
//!      A = 1/(gamma (2 - gamma)) = (1 + sqrt 2)/2,
//!      B = -(1 - gamma)^2/(gamma (2 - gamma)) = -(sqrt 2 - 1)/2,
//!      and the BDF2 step (1 - gamma)/(2 - gamma) h = gamma h/2 for this gamma.
//! Stability function R(z) = [A (1 + s z)/(1 - s z) + B]/(1 - s z) with s = gamma/2:
//! R(-inf) = 0 (L-stable); min R = -0.207 near z = -8.3 (a stiff exchange may cross
//! its equilibrium by at most 21% of the initial gap, then decays).
//!
//! CONSERVATION.  Each BE solve conserves the exchange total (sum of the components);
//! A + B = 1 and 2 - 1 = 1, so every stage state has the same total as y_n, and the
//! callers apply the net change once, equal and opposite, so the total is conserved to
//! round-off as before.
//!
//! POSITIVITY.  No linear method of order > 1 is positivity-preserving for every step
//! (Bolley & Crouzeix 1978, RAIRO Anal. Numer. 12, 237).  The extrapolated states y_g and
//! A y_g + B y_n can leave the admissible set (an energy <= 0) when the exchange is
//! stiff.  The caller checks every stage state and the result with `admissible`; if one
//! fails, Step returns false and the caller uses the BE step of the first-order path for
//! that cell and sub-step (positive and L-stable).  In the stiff limit the exchange is in
//! equilibrium, where BE and TR-BDF2 agree to O(1/z).  On the tabulated paths the
//! admissible set also requires the matter energy to stay above the table floor
//! rho e(rho, T_min), which the BE table solves never go below.  The fallback is not
//! counted or reported; the order legs of #397 measure order 2, so it is off there.
//!
//! STATE-DEPENDENT COEFFICIENTS.  A BE stage whose coefficients (opacity, heat capacity,
//! e-i rate) are frozen at the stage start is only a first-order solve (the coefficient
//! error O(h) acts over h).  The stage solvers therefore solve for the BE solution with
//! the coefficients evaluated at that solution, to the relative tolerance kCoefTol: the
//! grey opacity and the e-i exchange as a bracketed root (SolveBracketed; the e-i solve
//! tries Newton first), the 1T EOS-aware heat capacity by Picard from the coefficients
//! of a "coefficient state" (y_n for stage 1, y_g for stage 2).  Two Picard passes
//! would already be second order (coefficient error O(h^2)), but leave an O(h^2) term
//! that can cancel the method's own; that made the measured order on the tabulated,
//! opacity-local path erratic (#397 coupling_order_test).  A stage that does not
//! converge in kMaxPass iterations returns false (BE fallback for that cell).

#include "athena.hpp"

namespace trbdf2 {

constexpr Real kStage = 0.29289321881345248;   // gamma/2 = 1 - 1/sqrt(2)
constexpr Real kA = 1.2071067811865475;        // 1/(gamma (2-gamma)) = (1+sqrt 2)/2
constexpr Real kB = -0.20710678118654752;      // -(1-gamma)^2/(gamma (2-gamma))
constexpr int kMaxPass = 60;                   // coefficient iterations per stage
// relative convergence tolerance of those iterations: 10x the table's own temperature
// inversion tolerance (EosTable3T::kTempRTol = 1e-12), so table noise cannot stall them
constexpr Real kCoefTol = 1.0e-11;
constexpr Real kHugeDepth = 1.0e30;            // c chi tau standing for "chi -> inf"

//----------------------------------------------------------------------------------------
//! \fn bool SolveBracketed
//! \brief Root of g on the bracket [a, b] (g(a), g(b) of opposite sign or zero) by the
//! Illinois method (modified regula falsi; Dowell & Jarratt 1971, BIT 11, 168):
//! superlinear and never leaves the bracket.  `g(x, gx)` returns false on a failed
//! evaluation.  Converged when the bracket is below kCoefTol (|a| + |b|) or g = 0.
//! Returns false if g fails, [a, b] is not a bracket, or kMaxPass iterations do not
//! converge.
template <typename G>
KOKKOS_INLINE_FUNCTION
bool SolveBracketed(const G &g, Real a, Real b, Real &x) {
  Real ga, gb;
  if (!g(a, ga) || !g(b, gb)) { return false; }
  if (ga == 0.0) { x = a; return true; }
  if (gb == 0.0) { x = b; return true; }
  if (ga*gb > 0.0) { return false; }
  const Real tol = kCoefTol*(Kokkos::fabs(a) + Kokkos::fabs(b));
  for (int it = 0; it < kMaxPass; ++it) {
    Real c = b - gb*(b - a)/(gb - ga);
    Real gc;
    if (!g(c, gc)) { return false; }
    if (gc*gb < 0.0) {     // root between c and b: b becomes the retained end
      a = b; ga = gb;
    } else {               // same side as b: keep a, halve its weight (Illinois)
      ga *= 0.5;
    }
    b = c; gb = gc;
    if (gc == 0.0 || Kokkos::fabs(b - a) <= tol) { x = b; return true; }
  }
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn bool Step
//! \brief One TR-BDF2 step of size h for an n-component state (n <= NMAX).
//! `be(start, coef, tau, out)` is the BE stage solver: solves y - tau f(y) = start with
//! the state-dependent coefficients taken from `coef` (and refined from its own first
//! pass, see the file comment); returns false on a failed solve.  `admissible(y)`
//! returns false for a state that must not be used (an energy <= 0).  On success writes
//! y1 and returns true; on false y1 is undefined and the caller falls back to BE.
template <int NMAX, typename BEStage, typename Admissible>
KOKKOS_INLINE_FUNCTION
bool Step(const int n, const Real *y0, const Real h, const BEStage &be,
          const Admissible &admissible, Real *y1) {
  Real w[NMAX];
  // 1. implicit midpoint over gamma h: y_m = BE(y_n, gamma h/2), y_g = 2 y_m - y_n
  if (!be(y0, y0, kStage*h, w)) { return false; }
  for (int q = 0; q < n; ++q) { w[q] = 2.0*w[q] - y0[q]; }
  if (!admissible(w)) { return false; }
  // 2. BDF2 over the rest: y_1 = BE(A y_g + B y_n, gamma h/2); coefficients from y_g
  Real r[NMAX];
  for (int q = 0; q < n; ++q) { r[q] = kA*w[q] + kB*y0[q]; }
  if (!admissible(r)) { return false; }
  if (!be(r, w, kStage*h, y1)) { return false; }
  return admissible(y1);
}

}  // namespace trbdf2

#endif  // UTILS_TRBDF2_HPP_
