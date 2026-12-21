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
// one MPI_Allreduce per dot product).  Stage 2: geometric multigrid preconditioner
// (implicit_mg.hpp).  Stage 3: SMR/AMR composite meshes.  On every fine/coarse face the
// coarse cell's flux is the area-weighted sum of the fine sub-face fluxes (CorrectFlux in
// Fluxes), so sum V E is conserved across levels to round-off, in every matrix-vector
// product and in the commit.  The fine ghost next to a coarser block (cf_interp):
//  - quadratic (default; QuadraticCoarseGhosts): the quadratic interpolant of the
//    tangentially interpolated coarse value and two fine cells (Martin & Cartwright
//    1996; Johansen & Colella 1998, J. Comput. Phys. 147, 60): second-order accurate,
//    but A is neither symmetric nor an M-matrix, so the step uses BiCGStab and the
//    maximum-principle and max-norm error bounds above do not hold at the interface.
//    It is limited: a ghost outside the range of its data on the lagged state, or (after
//    the solve) on the solution, or built from a negative value at the solution, takes
//    the two-point value and the step is re-solved (MarkLimitedGhosts,
//    TightenLimitedGhosts).  quadratic_unlimited skips the limiter (for tests);
//  - two_point (InjectCoarseGhosts, CompositeConductances): the ghost is the coarse cell,
//    the fine K is scaled to the centre distance 3 dx_f/2 and the coarse K A is the sum
//    of the fine K A, so A stays a symmetric M-matrix (PCG, all the bounds above), but
//    the tangential offset of the coarse centre makes the scheme first order (measured,
//    docs/verification.md).
// Either way the preconditioner (Jacobi diagonal, multigrid) is built from the two_point
// matrix, which is symmetric positive definite.  The arrays and the multigrid hierarchy
// are rebuilt when MeshRefinement::mesh_generation changes (AMR regrid).

#include <algorithm>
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
  //! not reach it); picard_tol = 0 runs exactly npicard passes.  `precond`: jacobi | mg;
  //! `cf_interp`: coarse/fine closure on SMR/AMR meshes, quadratic | two_point |
  //! quadratic_unlimited (above; ignored on uniform meshes).
  ImplicitDiffusionSolver(MeshBlockPack *pp, ParameterInput *pin, Real tol, int maxit,
                          int npicard, Real picard_tol = 0.0,
                          const std::string &precond = "jacobi", int mg_nu = 2,
                          const std::string &cf_interp = "quadratic");
  ~ImplicitDiffusionSolver();
  ImplicitDiffusionSolver(const ImplicitDiffusionSolver &) = delete;
  ImplicitDiffusionSolver &operator=(const ImplicitDiffusionSolver &) = delete;

  //! \brief Advance the evolved component of `u` (the operator's ivar) over `dt` by one
  //! backward-Euler step.  Ghosts of `u` are refreshed with op.ApplyBoundary first.
  //! Calls op.PostSuperstepProject(u) at the end (positivity floor, as on the RKL2 path).
  bool Step(ParabolicOperator &op, DvceArray5D<Real> u, Real dt);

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
  // tolerance policy (#330 stage 4): the tolerance in force is max(tol, 64 eps
  // (kappa_row + 1)), kappa_row the row Gershgorin bound of W^-1 A (Diagonal)
  Real tol_eff() const { return tol_eff_; }
  // largest tolerance in force over the Picard passes of the last Step
  Real step_tol_eff() const { return step_tol_eff_; }
  Real kappa_row() const { return kappa_row_; }
  int64_t tol_raised() const { return tol_raised_; }      // solves with tol_eff > tol
  Real max_tol_eff() const { return max_tol_eff_; }
  // Picard stop: max(picard_tol, 20 tol_eff), a decade above the 2 tol_eff S noise of
  // the change between two passes (constructor)
  Real PicardTolerance() const { return std::max(picard_tol_, 20.0*tol_eff_); }
  // soft failure: Step returns false (u unchanged) instead of stopping the run when a
  // linear solve does not converge; ImplicitSplitStep then halves dt
  void set_soft_fail(bool on) { soft_fail_ = on; }
  // Picard not converged after npicard passes: keep the last pass (a lagged-K BE step)
  // and count it (accept = true), or stop the run (accept = false).  The bare solver
  // defaults to false; <mhd> fld_implicit defaults to accept (fld_implicit_picard_fail)
  void set_picard_accept(bool on) { picard_accept_ = on; }
  int64_t picard_unconverged() const { return picard_unconverged_; }
  Real max_unconverged_dpicard() const { return max_unconverged_dpicard_; }
  int64_t halvings = 0;       // ImplicitSplitStep: step halvings (counted there)
  //! Gershgorin upper bound on the condition number of the last system solved.
  Real last_kappa_bound() const { return kappa_bound_; }

  // building blocks of Step; public only because CUDA extended lambdas may not sit in
  // private member functions
  void FillGhosts(DvceArray5D<Real> &v, bool homogeneous);
  void InjectCoarseGhosts(DvceArray5D<Real> &v);
  // mode 0: apply the marks in cflim_; 1: set them from v; 2: tighten them on v (a
  // quadratic ghost out of range becomes two-point; never the reverse)
  void QuadraticCoarseGhosts(DvceArray5D<Real> &v, int mode = 0);
  void MarkLimitedGhosts(const DvceArray5D<Real> &u);
  int64_t TightenLimitedGhosts();
  int64_t CountSwitched();
  void CompositeConductances(DvceFaceFld5D<Real> &kf);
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
  // setup = false: reuse the preconditioner of the previous call (same K and dt)
  int SolveBiCGStab(Real dt, Real scale, Real &relres, bool setup = true);
  void SetupMG(Real dt);      // level-0 operator of the multigrid preconditioner
  void Precondition();        // z = M^-1 r (Jacobi, or one V-cycle)
  void Precondition(const DvceArray5D<Real> &rin, const DvceArray5D<Real> &zout);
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
  //! limited quadratic closure: fine ghosts at coarser faces, and how many of them took
  //! the two-point value, summed over all Linearise calls (all ranks)
  int64_t cf_ghosts() const { return cf_ghosts_; }
  int64_t cf_switched() const { return cf_switched_; }
  //! limiter re-solves (marks tightened on the solution), and steps that hit the cap
  int64_t cf_resolves() const { return cf_resolves_; }
  int64_t cf_unsettled() const { return cf_unsettled_; }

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
  Real kappa_row_ = 1.0;
  Real tol_eff_ = 0.0;        // set to tol_ in the constructor, then by Diagonal
  int64_t tol_raised_ = 0;
  Real max_tol_eff_ = 0.0;
  bool soft_fail_ = false;
  bool picard_accept_ = false;
  int64_t picard_unconverged_ = 0;
  Real max_unconverged_dpicard_ = 0.0;
  int64_t saved_tol_raised_ = 0;
  Real saved_max_tol_eff_ = 0.0;
  void RestoreCounters() {
    tol_raised_ = saved_tol_raised_;
    max_tol_eff_ = saved_max_tol_eff_;
    cf_resolves_ = saved_cf_resolves_;
    cf_unsettled_ = saved_cf_unsettled_;
  }
  int64_t saved_cf_resolves_ = 0, saved_cf_unsettled_ = 0;
  Real step_tol_eff_ = 0.0;   // largest tol_eff over the solves of the last Step
  int ivar_;
  ImplicitBC bc_;
  // PCG vectors (nmb, 1, n3, n2, n1) with ghosts; kface = lagged conductances;
  // flux = scratch face fluxes; ulag = the state the conductances are evaluated from.
  DvceArray5D<Real> x_, r_, z_, p_, ap_, diag_, b_, ulag_, vdt_;
  DvceFaceFld5D<Real> kface_, kpre_, flux_;   // kpre_: preconditioner's K (= kface_
                                              // unless cf_interp = quadratic)
  MeshBoundaryValuesCC *pbval_;
  DvceArray5D<Real> coarse_;
  MeshBoundaryValuesCC *pbflx_;   // flux correction (composite meshes only)
  ImplicitMG *pmg_;           // multigrid preconditioner; nullptr = Jacobi
  std::string precond_;
  int mg_nu_;
  int64_t mesh_gen_;          // MeshRefinement::mesh_generation the arrays were built for
  bool quad_cf_;              // multilevel mesh with a quadratic closure (BiCGStab)
  bool cf_limit_;             // cf_interp = quadratic: limited (per-ghost fallback)
  DvceArray5D<Real> cflim_;   // per fine ghost: 1 quadratic, 0 two-point, -1 not a ghost
  int64_t cf_ghosts_ = 0, cf_switched_ = 0;   // per step: ghosts, distinct switches
  int cf_mode_ = 0;           // FillGhosts: limiter mode of QuadraticCoarseGhosts
  Real cf_noise_ = 0.0;       // limiter: solver noise tol S of the tested field
  bool cf_keep_ = false;      // Picard pass > 0: keep the step's marks (only tighten)
  int64_t cf_resolves_ = 0, cf_unsettled_ = 0;   // limiter re-solves; steps at the cap
  DvceArray5D<Real> rh_, s_, t_, sh_;   // BiCGStab vectors (quad_cf_ only)
  void Allocate();
};

//----------------------------------------------------------------------------------------
//! \fn ImplicitSplitStep
//! \brief One operator-split backward-Euler step of `op` on `u` over `dt` (#330 stage 4,
//! the `fld_implicit` path).  If a solve or the Picard iteration does not converge, the
//! step is redone as two steps of dt/2 (recursively, at most kMaxHalvings deep; a
//! smaller dt lowers kappa and contracts the Picard map faster), as OperatorSplitStep
//! does for its maximum-principle guard.  Beyond that depth the run stops.
void ImplicitSplitStep(ImplicitDiffusionSolver &solver, ParabolicOperator &op,
                       DvceArray5D<Real> u, Real dt, int depth = 0);

}  // namespace parabolic

#endif  // DRIVER_IMPLICIT_DIFFUSION_HPP_
