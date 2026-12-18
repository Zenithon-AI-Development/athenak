#ifndef DRIVER_IMPLICIT_DIFFUSION_HPP_
#define DRIVER_IMPLICIT_DIFFUSION_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file implicit_diffusion.hpp
//  \brief Backward-Euler (implicit) step of a scalar parabolic operator with lagged face
//  conductances, solved by matrix-free preconditioned conjugate gradients (#330,
//  ADR-0001 addendum "implicit (backward-Euler) grey FLD backend").
//
// The operator supplies, through ParabolicOperator::ImplicitLinearisation, the face
// conductances K_f >= 0 of its flux F_f = -K_f (u_R - u_L), evaluated from the state at
// the start of the step, and its physical boundary conditions.  The step solves
//
//     V_i (x_i - u_i^n)/dt = -V_i FluxDiv(F(x))_i                                 (BE)
//
// written as the symmetric positive definite system (multiplied by the cell volume V)
//
//     A x = V (x/dt + FluxDiv(F_0(x))) = V u^n/dt - V FluxDiv(F_D) = b,
//
// where F_0 is the flux with homogeneous boundary ghosts and F_D the flux of the
// Dirichlet boundary data alone.  Each face enters the rows of its two cells with the
// same coefficient (A_f K_f), so A is symmetric (to round-off in cylindrical coordinates,
// where the coefficient is formed from the volume and the divergence); with K_f >= 0 and
// V/dt > 0 it is a strictly diagonally dominant M-matrix, so the EXACT solution x* is
// positive and obeys the discrete maximum principle for every dt (Varga 1962, ch. 3).
//
// Stopping test (scaled maximum norm): with W = diag(V/dt), every row of W^-1 A has
// diagonal excess >= 1, so ||(W^-1 A)^-1||_inf <= 1 (Varah 1975, Linear Algebra Appl. 11,
// 3) and |x - x*|_i <= eta = max_i |r_i|/W_i for the residual r = b - A x.  PCG stops
// when eta <= tol S with S = max(max_i |u^n_i|, max |g|) over the Dirichlet data g (by
// the maximum principle S >= |x*|, independent of dt), checked on the TRUE residual at
// exit.  The committed field is the flux-form update
// u^{n+1} = u^n - dt FluxDiv(F(x)) = x + r/W, so |u^{n+1} - x*|_inf <= 2 tol S per step:
// positivity and the maximum principle hold to that bound, and sum V E is conserved to
// round-off whatever the tolerance (before the operator's positivity floor, which then
// cannot fire while the bound is below the field).
//
// Stage 1 (this file): PCG with a Jacobi preconditioner on a uniform mesh, any number of
// MeshBlocks and MPI ranks (one SyncParabolicGhosts exchange per matrix-vector product,
// one MPI_Allreduce per dot product).  SMR/AMR is refused (stage 3).

#include <cstdint>
#include <string>

#include "athena.hpp"
#include "driver/parabolic_operator.hpp"
#include "driver/implicit_mg.hpp"

class MeshBlockPack;
class MeshBoundaryValuesCC;
class ParameterInput;

namespace parabolic {

//----------------------------------------------------------------------------------------
//! \class ImplicitDiffusionSolver
//! \brief Backward-Euler step of a ParabolicOperator that provides ImplicitLinearisation.

class ImplicitDiffusionSolver {
 public:
  //! `tol`: scaled residual max_i |r_i|/W_i <= tol S (see above); `maxit`: PCG iteration
  //! cap (fatal if reached); `npicard` >= 1: maximum number of linearisations per step
  //! (1 = linearly implicit, K from the start-of-step state); `picard_tol` > 0: stop the
  //! Picard passes once max|x_p - x_{p-1}| <= picard_tol S (fatal if npicard passes do
  //! not reach it); picard_tol = 0 runs exactly npicard passes.
  ImplicitDiffusionSolver(MeshBlockPack *pp, ParameterInput *pin, Real tol, int maxit,
                          int npicard, Real picard_tol = 0.0,
                          const std::string &precond = "jacobi", int mg_nu = 2);
  ~ImplicitDiffusionSolver();
  ImplicitDiffusionSolver(const ImplicitDiffusionSolver &) = delete;
  ImplicitDiffusionSolver &operator=(const ImplicitDiffusionSolver &) = delete;

  //! \brief Advance the evolved component of `u` (the operator's ivar) over `dt` by one
  //! backward-Euler step.  Ghosts of `u` are refreshed with op.ApplyBoundary first.
  //! Calls op.PostSuperstepProject(u) at the end (positivity floor, as on the RKL2 path).
  void Step(ParabolicOperator &op, DvceArray5D<Real> u, Real dt);

  // diagnostics of the last Step (summed over its Picard passes)
  int last_iterations() const { return last_iters_; }
  //! eta/S of the last PCG solve (true residual)
  Real last_relres() const { return last_relres_; }
  //! S = max(max|u^n|, max|g|) of the last PCG solve (the scale of the tolerance)
  Real last_scale() const { return last_scale_; }
  int last_picard_passes() const { return last_passes_; }
  //! multigrid levels and bottom-system size (0 with the Jacobi preconditioner)
  int mg_levels() const { return (pmg_ != nullptr) ? pmg_->nlevels() : 0; }
  int mg_bottom() const { return (pmg_ != nullptr) ? pmg_->bottom_size() : 0; }
  //! max|x_p - x_{p-1}|/S of the last Picard pass (0 with one pass)
  Real last_picard_change() const { return last_dpicard_; }
  int64_t total_iterations() const { return total_iters_; }
  Real tol() const { return tol_; }
  //! Gershgorin upper bound on the condition number of the last system solved.
  Real last_kappa_bound() const { return kappa_bound_; }

  // building blocks of Step; public only because CUDA extended lambdas may not sit in
  // private member functions
  void FillGhosts(DvceArray5D<Real> &v, bool homogeneous);
  void Fluxes(const DvceArray5D<Real> &v);
  // out = V (a v + c FluxDiv(flux)) on active cells (V -> 1 if !with_vol; v = nullptr
  // drops the first term)
  void VolumeDiv(const DvceArray5D<Real> *v, Real a, Real c, DvceArray5D<Real> &out,
                 bool with_vol);
  void MatVec(DvceArray5D<Real> &v, DvceArray5D<Real> &out, Real dt);
  void Diagonal(Real dt);
  Real Dot(const DvceArray5D<Real> &a, const DvceArray5D<Real> &b);
  //! global max over the active cells of |a|/W (W = V/dt from the last Diagonal call),
  //! or of |a|; +inf if any entry is non-finite
  Real ReduceMax(const DvceArray5D<Real> &a, bool scaled);
  Real MaxScaled(const DvceArray5D<Real> &a) { return ReduceMax(a, true); }
  Real MaxAbs(const DvceArray5D<Real> &a) { return ReduceMax(a, false); }
  void FatalNonFinite(const char *what);
  //! PCG from the current x_ for A x = b_, tolerance scale S = `scale` (see above)
  int SolvePCG(Real dt, Real scale, Real &relres);
  void SetupMG(Real dt);      // level-0 operator of the multigrid preconditioner
  void Precondition();        // z = M^-1 r (Jacobi, or one V-cycle)
  //! the preconditioner on its own, for tests: Setup once for dt (after Linearise),
  //! then z = M^-1 r
  void SetupPreconditioner(Real dt) {
    Diagonal(dt);
    if (pmg_ != nullptr) { SetupMG(dt); }
  }
  void ApplyPreconditioner(const DvceArray5D<Real> &r, DvceArray5D<Real> &z) {
    Kokkos::deep_copy(r_, r);
    Precondition();
    Kokkos::deep_copy(z, z_);
  }
  //! refresh u's ghosts and evaluate the operator's conductances and BCs from u (for
  //! tests of the assembled operator: MatVec and Diagonal then use them)
  void Linearise(ParabolicOperator &op, DvceArray5D<Real> u);
  const DvceArray5D<Real> &diagonal() const { return diag_; }

 private:
  MeshBlockPack *pmy_pack;
  Real tol_;
  int maxit_;
  int npicard_;
  Real picard_tol_;
  int last_iters_;
  Real last_relres_;
  Real last_scale_ = 0.0;
  Real scale_ = 0.0;
  int last_passes_ = 0;
  Real last_dpicard_ = 0.0;
  int64_t total_iters_;
  Real kappa_bound_ = 1.0;
  int ivar_;
  ImplicitBC bc_;
  // PCG vectors (nmb, 1, n3, n2, n1) with ghosts; kface = lagged conductances;
  // flux = scratch face fluxes; ulag = the state the conductances are evaluated from.
  DvceArray5D<Real> x_, r_, z_, p_, ap_, diag_, b_, ulag_, vdt_;
  DvceFaceFld5D<Real> kface_, flux_;
  MeshBoundaryValuesCC *pbval_;
  DvceArray5D<Real> coarse_;
  ImplicitMG *pmg_;           // multigrid preconditioner; nullptr = Jacobi
};

}  // namespace parabolic

#endif  // DRIVER_IMPLICIT_DIFFUSION_HPP_
