#ifndef DRIVER_PARABOLIC_OPERATOR_HPP_
#define DRIVER_PARABOLIC_OPERATOR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file parabolic_operator.hpp
//  \brief The ParabolicOperator interface: the operator-action contract shared by the
//  operator-split ParabolicIntegrator (RKL2 super-time-stepping, #9) and any future
//  matrix-free implicit backend (issue [4b]/#13, ADR-0001).
//
// ADR-0001 advances all stiff spatial diffusion (multigroup FLD radiation, electron/ion
// conduction, resistive B) by OPERATOR SPLITTING in the driver's once-per-step
// `before/after_timeintegrator` tasklist slot.  The integrator owns only the stepping
// recursion; the PHYSICS is supplied through this interface as the operator action
//
//     M(u) = du/dt|_parabolic = (flux divergence of the diffusive flux),
//
// shaped exactly like the existing `Conduction::AddHeatFlux` (a face-centred diffusive
// flux differenced into a conserved-variable source).  Concrete operators (#13 isotropic
// conduction; #18 Braginskii conduction; #17 multigroup FLD; resistive B) each implement
// `OperatorAction` and `ExplicitStableDt`; the integrator then advances them over a
// superstep without knowing which physics it is integrating.
//
// CONTRACT (the two methods):
//   OperatorAction(u_in, rhs_out): given a (trial) conserved state `u_in`, OVERWRITE
//     `rhs_out` with M(u_in).  The integrator evaluates this at intermediate RKL2 stages,
//     so `u_in` is a trial state, NOT necessarily the live `u0`.  Operators that evolve
//     only a subset of the conserved variables (conduction touches only energy) MUST
//     write 0 into the components they do not evolve, so the RKL2 recursion leaves those
//     components unchanged (the frozen-background operator splitting).  The stencil reads
//     ghost zones of `u_in`; it is the CALLER's responsibility to present a
//     boundary-consistent `u_in` (refresh ghost zones) before each evaluation -- see
//     `ApplyBoundary` below.  Geometry enters ONLY through the shared metric accessors
//     (coord_geometry.hpp), so the operator stays coordinate-agnostic (the FLASH lesson:
//     the r rides in via face area / cell volume).
//   ExplicitStableDt(): the forward-Euler stability limit dt_exp for this operator's
//     current state.  The integrator derives its adaptive RKL2 stage count from the ratio
//     dt_super/dt_exp (RKL2NumStages): the bridge between physics and integrator.
//
// BOUNDARY refresh (ApplyBoundary): the RKL2 substeps happen INSIDE the integrator (the
// driver does not re-enter the boundary tasklist between substages), so the operator
// exposes a hook to refresh the ghost zones of a trial state.  The operator-split task
// wraps `OperatorAction` in a closure that calls `ApplyBoundary` first, so every M(.)
// evaluation sees boundary-consistent ghosts.  The default is a no-op (interior-only or
// periodic-by-array operators need nothing); single-block physical BCs override it (#13);
// the multi-block MPI ghost exchange is the consuming physics issues' responsibility.

#include <vector>

#include "athena.hpp"   // Real, DvceArray5D

namespace parabolic {

//----------------------------------------------------------------------------------------
//! \struct ImplicitBC
//! \brief Physical-boundary description an operator hands the implicit backend (#330).
//! Per domain side (inner_x1, outer_x1, inner_x2, outer_x2, inner_x3, outer_x3):
//! `dirichlet[s]` false = zero-flux (zero-gradient ghost, the face carries no flux);
//! true = the FACE value is `value[s]` (ghost 2 value - E, as the explicit operators
//! fill).
//! Internal block faces and periodic faces are never physical: their ghosts come from the
//! neighbour exchange.
struct ImplicitBC {
  bool dirichlet[6] = {false, false, false, false, false, false};
  Real value[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

//----------------------------------------------------------------------------------------
//! \class ParabolicOperator
//! \brief Abstract operator-action interface consumed by the ParabolicIntegrator (#9) and
//! any future implicit backend.  See the file comment for the full contract.

class ParabolicOperator {
 public:
  virtual ~ParabolicOperator() = default;

  //! \brief Operator action M(u): OVERWRITE `rhs_out` with the parabolic time derivative
  //! du/dt of the (trial) conserved state `u_in`.  Components not evolved are set to 0.
  virtual void OperatorAction(const DvceArray5D<Real> &u_in,
                              DvceArray5D<Real> &rhs_out) = 0;

  //! \brief Forward-Euler stability timestep dt_exp for this operator's current state.
  //! The integrator picks its RKL2 stage count from dt_super/dt_exp.
  virtual Real ExplicitStableDt() = 0;

  //! \brief Refresh the ghost zones of a trial state so the next OperatorAction sees a
  //! boundary-consistent stencil.  Default: no-op (override for single-block BCs).
  virtual void ApplyBoundary(DvceArray5D<Real> &u) { (void)u; }

  //! \brief Project the committed field after a full RKL2 super-step (#194): a hook for
  //! an operator to enforce invariants (e.g. radiation-energy positivity) once the
  //! stepping is complete.  Default: no-op (conduction / resistive-B need nothing); the
  //! grey FLD operator overrides it to floor erad >= efloor (multigroup: follow-up).
  virtual void PostSuperstepProject(DvceArray5D<Real> &u) { (void)u; }

  //! \brief Discrete maximum principle (#255).  An operator whose exact solution obeys
  //! a maximum principle (a diffusion equation with D >= 0: no new extrema inside the
  //! domain; the bounds are set by the data and the Dirichlet boundary values) returns
  //! true and fills, per evolved component, the min (`lo`) and max (`hi`) over this
  //! rank's active cells of `u`, widened by its own boundary values when `with_bc`.
  //! OperatorSplitStep reduces them over ranks and rejects a super-step whose result
  //! leaves the pre-step bounds by more than round-off, redoing it as two halves.
  //! Default: false (no maximum principle claimed, e.g. anisotropic conduction).
  virtual bool MaximumPrincipleBounds(const DvceArray5D<Real> &u, bool with_bc,
                                      std::vector<Real> &lo, std::vector<Real> &hi) {
    (void)u; (void)with_bc; (void)lo; (void)hi;
    return false;
  }

  //! \brief Lagged linearisation for the implicit backend (#330, ADR-0001 addendum).  An
  //! operator whose action is a scalar face-flux divergence F_f = -K_f (u_R - u_L) with
  //! K_f >= 0 writes K_f (evaluated from the state `u`, whose ghosts the caller has
  //! refreshed with ApplyBoundary) on every face of the active cells into `kface`
  //! (component 0; same layout as a DvceFaceFld5D with one variable), fills `bc`, and
  //! returns true.  `ivar` receives the evolved component of `u`.  Default: false (the
  //! operator has no implicit form; it stays on RKL2).
  virtual bool ImplicitLinearisation(const DvceArray5D<Real> &u,
                                     DvceFaceFld5D<Real> &kface, ImplicitBC &bc,
                                     int &ivar) {
    (void)u; (void)kface; (void)bc; (void)ivar;
    return false;
  }
};

}  // namespace parabolic

#endif  // DRIVER_PARABOLIC_OPERATOR_HPP_
