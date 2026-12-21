//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file fld_implicit_test.cpp
//  \brief Unit test of the implicit (backward-Euler, PCG) grey FLD step (#330 stage 1,
//  ADR-0001 addendum).  One battery per run, chosen by <problem> battery:
//
//   mode     Cartesian 1D/2D/3D insulated cosine product mode in the optically thick
//            limit (Larsen lambda -> 1/3, D = c/(3 chi), the LF term gated off).  The
//            mode is an exact eigenvector of the discrete zero-gradient Laplacian
//            (DCT-II; Strang 1999, SIAM Rev. 41, 135), eigenvalue
//            lambda_h = -D sum_d (4/dx_d^2) sin^2(k_d dx_d/2), so N backward-Euler
//            steps give exactly the amplitude
//            (1 - lambda_h dt)^-N.  Binding here: the solution equals that closed form
//            within the bound the solver tolerance implies, and sum V E is conserved to
//            round-off.  Reported for the wrapper's order fits: the error against the
//            semi-discrete exp(lambda_h T) (temporal) and the continuum exp(-D k^2 T).
//   rz       Cylindrical (r,z) insulated Bessel-cosine mode J0(j11 r/R) cos(kz (z-z0))
//            (J0'(j11) = -J1(j11) = 0, so zero flux at r = R; Abramowitz & Stegun 1964,
//            9.1.10, table 9.5), continuum decay D (j11^2/R^2 + kz^2).  Binding here:
//            conservation; reported: the error against the continuum.
//   front    Nonlinear steep front (Larsen limiter in the streaming band, LF on, per-cell
//            chi over three decades) at dt >> dt_exp.  Binding: conservation (insulated)
//            or positivity; the discrete maximum principle of the M-matrix system (Varga
//            1962, ch. 3), to the tolerance bound.
//   explicit The same front with a Dirichlet wall, BE with nsteps steps against an RKL2
//            reference with steps <= ref_dtfac dt_exp; reports the L1 difference (the
//            wrapper fits the first-order convergence in dt).
//   operator The assembled operator on a small mesh (any geometry, block layout, rank
//            count; LF term and per-cell chi on, nonuniform E): every column A e_c from
//            MatVec.  Binding: the Jacobi diagonal equals A_cc; A is symmetric; the
//            off-diagonals are <= 0; the row sums are V/dt without Dirichlet faces and
//            >= V/dt with them (a strictly diagonally dominant M-matrix, Varga 1962,
//            ch. 3); the dense A has a Cholesky factor (positive definite; Golub & Van
//            Loan 2013, thm 4.2.7).  Then a uniform state E = g with Dirichlet data g is
//            a fixed point of the exact step, so nsteps steps must keep max|E - g| within
//            the per-step bound below (binds the Dirichlet right-hand side).
//
//  Per-step bound used by every binding check (see implicit_diffusion.hpp): the committed
//  field is within 2 tol_eff S of the exact BE solution (S = max(|u^n|, |g|)), plus
//  round-off; tol_eff = max(tol, 64 eps (kappa_row + 1)) is the tolerance in force
//  (#330 stage 4, Diagonal), read after every step.
//  Round-off (Higham 2002, Accuracy and Stability of Numerical Algorithms, lemma 3.1,
//  gamma_n = n eps/(1 - n eps)), per cell and scaled by W = V/dt, with |x| <= S and
//  |A||x|/W <= (2 diag - W)/W S <= kappa S:
//   - b = W u^n + Dirichlet terms: its rounding is <= gamma_8 |b|/W, and in a wall cell
//     |b|/W <= (kappa + 1)/2 S;
//   - the computed residual b - A x (<= 8 terms, <= 4 roundings each) is off by
//     <= gamma_12 (|b| + |A||x|)/W <= gamma_12 (1.5 kappa + 0.5) S; it enters twice,
//     in the stopping test (|x - x*| <= tol S + error) and in the commit, which equals
//     x + r/W with the exact r;
//   - the commit u^n - dt FluxDiv(F(x)) itself rounds by <= gamma_12 kappa S.
//  Sum: 2 [gamma_12 (1.5 kappa + 0.5) + gamma_8 (kappa + 1)/2] + gamma_12 kappa
//  <= 56 eps (kappa + 1) S; we use 64 eps.  BE is non-expansive in the max norm (the
//  same Varah bound), so the bounds add over the steps.
//
//  Every battery writes "key value" lines to fld_implicit_<battery>.out (rank 0) and,
//  with <problem> dump = true, the final field to fld_implicit_field.<rank>.dat.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "radiation_fld/fld_grey_operator.hpp"
#include "driver/parabolic_integrator.hpp"
#include "driver/implicit_diffusion.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {

// First zero of J1 (Abramowitz & Stegun 1964, Table 9.5).
constexpr Real kJ11 = 3.8317059702075123156;

//! Power series of J0 (Abramowitz & Stegun 1964, 9.1.10).
Real BesselJ0(Real x) {
  const Real q = 0.25*x*x;
  Real term = 1.0, sum = 1.0;
  for (int m = 1; m < 60; ++m) {
    term *= -q/(static_cast<Real>(m)*static_cast<Real>(m));
    sum += term;
    if (std::fabs(term) < 1.0e-18*std::fabs(sum)) break;
  }
  return sum;
}

Real GSum(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return v;
}
Real GMax(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return v;
}
Real GMin(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
  return v;
}

//! Cell geometry of active cell (m,k,j,i) on the host.
struct Cell { Real x1, x2, x3, vol; };

class Geom {
 public:
  explicit Geom(MeshBlockPack *pp) : pp_(pp) {
    auto &indcs = pp->pmesh->mb_indcs;
    is = indcs.is; ie = indcs.ie; js = indcs.js; je = indcs.je; ks = indcs.ks;
    ke = indcs.ke; nx1 = indcs.nx1; nx2 = indcs.nx2; nx3 = indcs.nx3;
    nmb = pp->nmb_thispack;
    cyl = (pp->pcoord->coord_system == CoordSystem::cylindrical);
    x2on = pp->pmesh->multi_d;
    x3on = pp->pmesh->three_d;
  }
  Cell At(int m, int k, int j, int i) const {
    auto &s = pp_->pmb->mb_size.h_view(m);
    Cell c;
    c.x1 = CellCenterX(i-is, nx1, s.x1min, s.x1max);
    c.x2 = CellCenterX(j-js, nx2, s.x2min, s.x2max);
    c.x3 = CellCenterX(k-ks, nx3, s.x3min, s.x3max);
    const Real dx2 = x2on ? s.dx2 : 1.0, dx3 = x3on ? s.dx3 : 1.0;
    if (cyl) {
      const Real rm = LeftEdgeX(i-is, nx1, s.x1min, s.x1max);
      const Real rp = LeftEdgeX(i+1-is, nx1, s.x1min, s.x1max);
      c.vol = 0.5*(rp*rp - rm*rm)*dx2*dx3;
    } else {
      c.vol = s.dx1*dx2*dx3;
    }
    return c;
  }
  MeshBlockPack *pp_;
  int is, ie, js, je, ks, ke, nx1, nx2, nx3, nmb;
  bool cyl, x2on, x3on;
};

//! sum V E over the active cells (global)
Real Energy(const Geom &g, const HostArray5D<Real> &h) {
  Real s = 0.0;
  for (int m = 0; m < g.nmb; ++m)
    for (int k = g.ks; k <= g.ke; ++k)
      for (int j = g.js; j <= g.je; ++j)
        for (int i = g.is; i <= g.ie; ++i) s += g.At(m, k, j, i).vol*h(m, 0, k, j, i);
  return GSum(s);
}

void Dump(const Geom &g, const HostArray5D<Real> &h) {
  std::ostringstream fn;
  fn << "fld_implicit_field." << global_variable::my_rank << ".dat";
  std::ofstream f(fn.str());
  f << std::setprecision(17);
  for (int m = 0; m < g.nmb; ++m)
    for (int k = g.ks; k <= g.ke; ++k)
      for (int j = g.js; j <= g.je; ++j)
        for (int i = g.is; i <= g.ie; ++i) {
          Cell c = g.At(m, k, j, i);
          f << c.x1 << " " << c.x2 << " " << c.x3 << " " << h(m, 0, k, j, i) << "\n";
        }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Implicit grey FLD unit test.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("fld_implicit_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  Geom g(pmbp);
  auto &indcs = pmy_mesh_->mb_indcs;
  const int nmb = pmbp->nmb_thispack;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  const std::string battery = pin->GetOrAddString("problem", "battery", "mode");
  const Real cl = pin->GetOrAddReal("problem", "c_light", 1.0);
  const Real nl = pin->GetOrAddReal("problem", "n_larsen", 2.0);
  const Real tol = pin->GetOrAddReal("problem", "tol", 1.0e-12);
  const int maxit = pin->GetOrAddInteger("problem", "maxit", 100000);
  const int npicard = pin->GetOrAddInteger("problem", "npicard", 1);
  const Real picard_tol = pin->GetOrAddReal("problem", "picard_tol", 0.0);
  const bool dump = pin->GetOrAddBoolean("problem", "dump", false);
  const Real eps_m = std::numeric_limits<Real>::epsilon();
  const Real ncell = GSum(static_cast<Real>(nmb*indcs.nx1*indcs.nx2*indcs.nx3));

  std::ostringstream out;
  out << std::setprecision(17);
  DvceArray5D<Real> erad("erad", nmb, 1, n3, n2, n1);
  auto h = Kokkos::create_mirror_view(erad);
  const std::string precond = pin->GetOrAddString("problem", "precond", "jacobi");
  const int mg_nu = pin->GetOrAddInteger("problem", "mg_nu", 2);
  const std::string cf_interp = pin->GetOrAddString("problem", "cf_interp", "quadratic");
  // quadratic (limited) and quadratic_unlimited: the non-symmetric closure (BiCGStab)
  const bool quad_cf = pmy_mesh_->multilevel &&
                       (cf_interp == "quadratic" || cf_interp == "quadratic_unlimited");
  parabolic::ImplicitDiffusionSolver solver(pmbp, pin, tol, maxit, npicard, picard_tol,
                                            precond, mg_nu, cf_interp);
  // #330 stage 4: keep an unconverged Picard step (counted) instead of stopping
  solver.set_picard_accept(pin->GetOrAddBoolean("problem", "picard_accept", false));
  // accumulated per-step bound (header comment), updated after every step
  Real sum_bound = 0.0, kmax = 1.0;
  auto step = [&](FLDGreyOperator &op, DvceArray5D<Real> &u, Real dt) {
    solver.Step(op, u, dt);
    kmax = std::max(kmax, solver.last_kappa_bound());
    // step_tol_eff: the largest tolerance in force over the step's Picard passes (tol,
    // raised to the solver's round-off floor)
    const Real k1 = solver.last_kappa_bound() + 1.0;
    sum_bound += (2.0*solver.step_tol_eff() + 64.0*eps_m*k1)*solver.last_scale();
  };

  if (battery == "mode" || battery == "rz") {
    const bool rz = (battery == "rz");
    const Real chi = pin->GetOrAddReal("problem", "chi", 1.0e6);
    const Real e0 = pin->GetOrAddReal("problem", "e0", 1.0);
    const Real eps = pin->GetOrAddReal("problem", "eps", 0.5);
    const Real tlim = pin->GetOrAddReal("problem", "t_end", 1.0);
    const int nsteps = pin->GetOrAddInteger("problem", "nsteps", 10);
    const int mx = pin->GetOrAddInteger("problem", "mode_x1", 1);
    const int my = pin->GetOrAddInteger("problem", "mode_x2", 1);
    const int mz = pin->GetOrAddInteger("problem", "mode_x3", 1);
    auto &ms = pmy_mesh_->mesh_size;
    const Real L1 = ms.x1max - ms.x1min, L2 = ms.x2max - ms.x2min;
    const Real L3 = ms.x3max - ms.x3min;
    // wavenumbers: rz uses j11/R radially
    const Real k1 = rz ? kJ11/ms.x1max : M_PI*mx/L1;
    const Real k2 = g.x2on ? M_PI*my/L2 : 0.0;
    const Real k3 = g.x3on ? M_PI*mz/L3 : 0.0;
    const Real D = cl/(3.0*chi);
    // field shape phi at cell centres
    auto phi = [&](const Cell &c) {
      Real f = rz ? BesselJ0(k1*c.x1) : std::cos(k1*(c.x1 - ms.x1min));
      if (g.x2on) f *= std::cos(k2*(c.x2 - ms.x2min));
      if (g.x3on) f *= std::cos(k3*(c.x3 - ms.x3min));
      return f;
    };
    for (int m = 0; m < nmb; ++m)
      for (int k = 0; k < n3; ++k)
        for (int j = 0; j < n2; ++j)
          for (int i = 0; i < n1; ++i) h(m, 0, k, j, i) = e0;
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i)
            h(m, 0, k, j, i) = e0 + eps*phi(g.At(m, k, j, i));
    Kokkos::deep_copy(erad, h);
    const Real en0 = Energy(g, h);
    FLDGreyOperator op(pmbp, pin, erad, cl, chi, nl, -1.0, 1.0e-30, 1.0);
    op.ApplyBoundary(erad);
    const Real dt_exp = GMin(op.ExplicitStableDt());
    const Real dt = tlim/nsteps;
    // richardson: also run 2N steps of dt/2 from the same start and report the
    // extrapolation 2 E(dt/2) - E(dt), which removes backward Euler's O(dt) error and
    // leaves the spatial error plus O(dt^2) (Richardson 1911), so the spatial order can
    // be measured at large dt/dt_exp
    const bool rich = pin->GetOrAddBoolean("problem", "richardson", false);
    DvceArray5D<Real> e_start;
    if (rich) {
      Kokkos::realloc(e_start, erad.extent(0), 1, n3, n2, n1);
      Kokkos::deep_copy(e_start, erad);
    }
    for (int n = 0; n < nsteps; ++n) { step(op, erad, dt); }
    Kokkos::deep_copy(h, erad);
    if (rich) {
      // create_mirror (not _view): a separate host copy also on host-only builds, where
      // a mirror view would alias erad and be overwritten by the second run
      auto h1 = Kokkos::create_mirror(erad);
      Kokkos::deep_copy(h1, erad);
      Kokkos::deep_copy(erad, e_start);
      for (int n = 0; n < 2*nsteps; ++n) { step(op, erad, 0.5*dt); }
      Kokkos::deep_copy(h, erad);
      for (int m = 0; m < nmb; ++m)
        for (int k = g.ks; k <= g.ke; ++k)
          for (int j = g.js; j <= g.je; ++j)
            for (int i = g.is; i <= g.ie; ++i)
              h(m, 0, k, j, i) = 2.0*h(m, 0, k, j, i) - h1(m, 0, k, j, i);
    }
    const Real en1 = Energy(g, h);
    // eigenvalues (uniform mesh: dx from block 0, identical on every block)
    auto &s0 = pmbp->pmb->mb_size.h_view(0);
    Real lam_h = -D*4.0/(s0.dx1*s0.dx1)*std::pow(std::sin(0.5*k1*s0.dx1), 2);
    if (g.x2on) lam_h += -D*4.0/(s0.dx2*s0.dx2)*std::pow(std::sin(0.5*k2*s0.dx2), 2);
    if (g.x3on) lam_h += -D*4.0/(s0.dx3*s0.dx3)*std::pow(std::sin(0.5*k3*s0.dx3), 2);
    const Real lam_c = -D*(k1*k1 + k2*k2 + k3*k3);
    const Real a_be = std::pow(1.0 - lam_h*dt, -nsteps);
    const Real a_semi = std::exp(lam_h*tlim);
    const Real a_cont = std::exp(lam_c*tlim);
    Real e_be = 0.0, e_semi = 0.0, e_cont = 0.0, l1c = 0.0, l1n = 0.0, emax = 0.0;
    // position of the largest continuum error (diagnostic; over rank 0's cells only)
    Real xmax[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i) {
            Cell c = g.At(m, k, j, i);
            const Real p = phi(c), e = h(m, 0, k, j, i);
            e_be = std::max(e_be, std::fabs(e - e0 - eps*a_be*p));
            e_semi = std::max(e_semi, std::fabs(e - e0 - eps*a_semi*p));
            if (std::fabs(e - e0 - eps*a_cont*p) > e_cont) {
              e_cont = std::fabs(e - e0 - eps*a_cont*p);
              xmax[0] = c.x1; xmax[1] = c.x2; xmax[2] = c.x3;
            }
            l1c += c.vol*std::fabs(e - e0 - eps*a_cont*p);
            l1n += c.vol*std::fabs(eps*a_cont*p);
            emax = std::max(emax, std::fabs(e));
          }
    e_be = GMax(e_be)/(eps*a_cont);
    e_semi = GMax(e_semi)/(eps*a_cont);
    e_cont = GMax(e_cont)/(eps*a_cont);
    const Real l1rel = GSum(l1c)/GSum(l1n);
    emax = GMax(emax);
    const Real cons = std::fabs(en1 - en0)/std::fabs(en0);
    // accumulated per-step bound (header comment), relative to the amplitude
    const Real bound = sum_bound/(eps*a_cont);
    // round-off bound on the conservation identity (all E > 0 here): each step rounds
    // every cell at ~eps |E| (sum: ~eps sum V E per step), and the two energy sums each
    // carry ~ncell eps; factor 8 for the few flops per update
    const Real cbound = 8.0*(nsteps + ncell)*eps_m;
    out << "battery " << battery << "\n" << "nsteps " << nsteps << "\n"
        << "dt_over_dtexp " << dt/dt_exp << "\n" << "err_be " << e_be << "\n"
        << "be_bound " << bound << "\n" << "err_semi " << e_semi << "\n"
        << "err_cont " << e_cont << "\n" << "l1_cont " << l1rel << "\n"
        << "err_cont_x1 " << xmax[0] << "\nerr_cont_x2 " << xmax[1] << "\nerr_cont_x3 "
        << xmax[2] << "\n"
        << "cons " << cons << "\n" << "kappa_bound " << kmax << "\n"
        << "sum_bound " << sum_bound << "\n" << "emax " << emax << "\n"
        << "iters " << solver.total_iterations() << "\n";
    // the closed form needs a uniform mesh (one discrete eigenvalue); on a composite
    // (SMR) mesh the mode is not an eigenvector, and the wrapper checks err_cont instead
    out << "multilevel " << (pmy_mesh_->multilevel ? 1 : 0) << "\n";
    out << "richardson " << (rich ? 1 : 0) << "\n";
    if (!rz && !pmy_mesh_->multilevel && !rich) {
      test.CheckTrue(e_be <= bound, "BE solution == closed form (1 - lambda_h dt)^-N "
                     "within the solver-tolerance bound");
    }
    out << "cons_bound " << cbound << "\n";
    test.CheckTrue(cons <= cbound, "insulated implicit step conserves sum V E to "
                   "round-off");
  } else if (battery == "front" || battery == "explicit") {
    // nonlinear steep front: hot left part, cold right part, per-cell chi
    const Real chi0 = pin->GetOrAddReal("problem", "chi_front", 8.0);
    const Real chi_dec = pin->GetOrAddReal("problem", "chi_decades", 3.0);
    const Real e_hi = pin->GetOrAddReal("problem", "e_hi", 1.0);
    const Real e_lo = pin->GetOrAddReal("problem", "e_lo", 1.0e-6);
    const Real x_front = pin->GetOrAddReal("problem", "x_front", 0.3);
    const Real esrc = pin->GetOrAddReal("problem", "esrc_front", -1.0);
    const Real upwind = pin->GetOrAddReal("problem", "upwind", 1.0);
    const Real efloor = pin->GetOrAddReal("problem", "fld_efloor", 1.0e-10);
    auto &ms = pmy_mesh_->mesh_size;
    DvceArray5D<Real> chic("chic", nmb, 1, n3, n2, n1);
    auto hc = Kokkos::create_mirror_view(chic);
    for (int m = 0; m < nmb; ++m) {
      auto &s = pmbp->pmb->mb_size.h_view(m);
      for (int k = 0; k < n3; ++k)
        for (int j = 0; j < n2; ++j)
          for (int i = 0; i < n1; ++i) {
            const Real x = CellCenterX(i-g.is, g.nx1, s.x1min, s.x1max);
            const Real xi = (x - ms.x1min)/(ms.x1max - ms.x1min);
            hc(m, 0, k, j, i) = chi0*std::pow(10.0, -chi_dec*xi);
            h(m, 0, k, j, i) = (x < x_front) ? e_hi : e_lo;
          }
    }
    Kokkos::deep_copy(chic, hc);
    Kokkos::deep_copy(erad, h);
    const Real en0 = Energy(g, h);
    Real lo0 = e_lo, hi0 = e_hi;
    if (esrc >= 0.0) { lo0 = std::min(lo0, esrc); hi0 = std::max(hi0, esrc); }
    FLDGreyOperator op(pmbp, pin, erad, cl, chi0, nl, esrc, efloor, upwind);
    op.EnableLocalChi(chic);
    op.ApplyBoundary(erad);
    const Real dt_exp = GMin(op.ExplicitStableDt());
    if (battery == "front") {
      const Real dt_fac = pin->GetOrAddReal("problem", "dt_fac", 1.0e4);
      const int nsteps = pin->GetOrAddInteger("problem", "nsteps", 20);
      Real emin = 1.0e300, emaxv = -1.0e300;
      bool finite = true, mp_step = true;
      // per-step maximum principle: min/max of the new state within those of the old
      // state and the wall value, to that step's bound
      Real pmin = lo0, pmax = hi0, slack_lo = 1.0e300, slack_hi = 1.0e300;
      int nfloor = 0;
      std::ostringstream floor_at;
      for (int n = 0; n < nsteps; ++n) {
        const Real sb0 = sum_bound;
        step(op, erad, dt_fac*dt_exp);
        const Real bstep = sum_bound - sb0;
        Kokkos::deep_copy(h, erad);
        Real smin = 1.0e300, smax = -1.0e300;
        for (int m = 0; m < nmb; ++m)
          for (int k = g.ks; k <= g.ke; ++k)
            for (int j = g.js; j <= g.je; ++j)
              for (int i = g.is; i <= g.ie; ++i) {
                smin = std::min(smin, h(m, 0, k, j, i));
                smax = std::max(smax, h(m, 0, k, j, i));
              }
        smin = GMin(smin);
        smax = GMax(smax);
        Real lo = pmin, hi = pmax;
        if (esrc >= 0.0) { lo = std::min(lo, esrc); hi = std::max(hi, esrc); }
        if (smin < lo - bstep || smax > hi + bstep) { mp_step = false; }
        slack_lo = std::min(slack_lo, smin - lo);
        slack_hi = std::min(slack_hi, hi - smax);
        pmin = smin;
        pmax = smax;
        for (int m = 0; m < nmb; ++m)
          for (int k = g.ks; k <= g.ke; ++k)
            for (int j = g.js; j <= g.je; ++j)
              for (int i = g.is; i <= g.ie; ++i) {
                const Real e = h(m, 0, k, j, i);
                if (!std::isfinite(e)) finite = false;
                emin = std::min(emin, e);
                emaxv = std::max(emaxv, e);
                if (e <= efloor && nfloor++ < 8) {   // where the floor holds the field
                  auto &sz = pmbp->pmb->mb_size.h_view(m);
                  floor_at << "(" << CellCenterX(i-g.is, g.nx1, sz.x1min, sz.x1max)
                           << "," << CellCenterX(j-g.js, g.nx2, sz.x2min, sz.x2max)
                           << "," << CellCenterX(k-g.ks, g.nx3, sz.x3min, sz.x3max)
                           << ",n" << n << ")";
                }
              }
      }
      emin = GMin(emin);
      emaxv = GMax(emaxv);
      const Real en1 = Energy(g, h);
      // the positivity floor (PostSuperstepProject) adds sum V max(efloor - E, 0) and
      // records it: the energy budget closes to round-off with it included
      const Real inj = op.injected_energy();
      const Real cons = std::fabs(en1 - en0 - inj)/en0;
      // max-principle tolerance: the accumulated per-step bound (header comment)
      const Real mbound = sum_bound;
      const Real cbound = 8.0*(nsteps + ncell)*eps_m;
      out << "battery front\nnsteps " << nsteps << "\ndt_over_dtexp " << dt_fac << "\n"
          << "dt_exp " << dt_exp << "\n"
          << "emin " << emin << "\nemax " << emaxv << "\nlo0 " << lo0 << "\nhi0 " << hi0
          << "\nmp_bound " << mbound << "\ncons " << cons << "\ncons_bound " << cbound
          << "\nkappa_bound " << kmax << "\niters " << solver.total_iterations()
          << "\npicard_passes " << solver.last_picard_passes()
          << "\npicard_unconverged " << solver.picard_unconverged()
          << "\nmax_unconverged_dpicard " << solver.max_unconverged_dpicard()
          << "\nslack_lo "
          << slack_lo << "\nslack_hi " << slack_hi << "\nfloor_injected "
          << inj/en0 << "\nefloor " << efloor << "\nfloor_at "
          << (nfloor > 0 ? floor_at.str() : std::string("none"))
          << "\nmp_step " << (mp_step ? 1 : 0)
          << "\n";
      test.CheckTrue(finite, "implicit front stays finite");
      // positivity is guaranteed for both closures by the floor: E >= efloor after every
      // step (the projection is a max, exact)
      test.CheckTrue(emin >= efloor, "E >= efloor after the positivity projection");
      if (!quad_cf) {
        // M-matrix (two_point, uniform meshes): the discrete maximum principle holds to
        // the tolerance bound, so the floor never fires while efloor < lo0 - mbound
        test.CheckTrue(mp_step, "per-step discrete maximum principle to the step bound");
        test.CheckTrue(mbound < lo0, "the max-principle bound binds (below the cold "
                       "state)");
        test.CheckTrue(emin >= lo0 - mbound && emaxv <= hi0 + mbound,
                       "discrete maximum principle (M-matrix) to the tolerance bound");
        if (efloor < lo0 - mbound) {
          test.CheckTrue(inj == 0.0, "the positivity floor never fires (M-matrix)");
        }
      }
      if (esrc < 0.0) {
        test.CheckTrue(cons <= cbound, "insulated nonlinear front conserves sum V E "
                       "(with the floor energy) to round-off");
      }
    } else {
      const Real tlim = pin->GetOrAddReal("problem", "t_front", 0.05);
      const int nsteps = pin->GetOrAddInteger("problem", "nsteps", 8);
      const Real ref_dtfac = pin->GetOrAddReal("problem", "ref_dtfac", 20.0);
      const bool ref_check = pin->GetOrAddBoolean("problem", "ref_check", false);
      // RKL2 reference (the explicit operator, #255 guard on)
      DvceArray5D<Real> eref("eref", nmb, 1, n3, n2, n1);
      Kokkos::deep_copy(eref, h);
      FLDGreyOperator opr(pmbp, pin, eref, cl, chi0, nl, esrc, efloor, upwind);
      opr.EnableLocalChi(chic);
      parabolic::ParabolicIntegrator integ(parabolic::ParabolicMethod::sts);
      const int nref = static_cast<int>(std::ceil(tlim/(ref_dtfac*dt_exp)));
      for (int n = 0; n < nref; ++n) {
        parabolic::OperatorSplitStep(integ, opr, eref, tlim/nref);
      }
      // ref_check: a second reference with half the step, to measure the reference's own
      // error (the wrapper requires it far below the BE differences)
      DvceArray5D<Real> eref2;
      if (ref_check) {
        eref2 = DvceArray5D<Real>("eref2", nmb, 1, n3, n2, n1);
        Kokkos::deep_copy(eref2, h);
        FLDGreyOperator opr2(pmbp, pin, eref2, cl, chi0, nl, esrc, efloor, upwind);
        opr2.EnableLocalChi(chic);
        for (int n = 0; n < 2*nref; ++n) {
          parabolic::OperatorSplitStep(integ, opr2, eref2, tlim/(2*nref));
        }
      }
      const Real dt = tlim/nsteps;
      int maxpass = 0;
      for (int n = 0; n < nsteps; ++n) {
        step(op, erad, dt);
        maxpass = std::max(maxpass, solver.last_picard_passes());
      }
      Kokkos::deep_copy(h, erad);
      auto hr = Kokkos::create_mirror_view(eref);
      Kokkos::deep_copy(hr, eref);
      Real l1 = 0.0, l1n = 0.0;
      for (int m = 0; m < nmb; ++m)
        for (int k = g.ks; k <= g.ke; ++k)
          for (int j = g.js; j <= g.je; ++j)
            for (int i = g.is; i <= g.ie; ++i) {
              Cell c = g.At(m, k, j, i);
              l1 += c.vol*std::fabs(h(m, 0, k, j, i) - hr(m, 0, k, j, i));
              l1n += c.vol*std::fabs(hr(m, 0, k, j, i));
            }
      const Real l1rel = GSum(l1)/GSum(l1n);
      Real l1ref = -1.0;
      if (ref_check) {
        auto hr2 = Kokkos::create_mirror_view(eref2);
        Kokkos::deep_copy(hr2, eref2);
        Real s2 = 0.0;
        for (int m = 0; m < nmb; ++m)
          for (int k = g.ks; k <= g.ke; ++k)
            for (int j = g.js; j <= g.je; ++j)
              for (int i = g.is; i <= g.ie; ++i)
                s2 += g.At(m, k, j, i).vol
                      *std::fabs(hr2(m, 0, k, j, i) - hr(m, 0, k, j, i));
        l1ref = GSum(s2)/GSum(l1n);
      }
      out << "l1_ref_halfstep " << l1ref << "\n";
      out << "battery explicit\nnsteps " << nsteps << "\ndt_over_dtexp " << dt/dt_exp
          << "\nnref " << nref << "\nl1_vs_rkl2 " << l1rel << "\niters "
          << solver.total_iterations() << "\nmax_picard_passes " << maxpass
          << "\npicard_unconverged " << solver.picard_unconverged() << "\n";
      test.CheckTrue(std::isfinite(l1rel), "explicit comparison finite");
    }
  } else if (battery == "operator") {
    const Real chi0 = pin->GetOrAddReal("problem", "chi_front", 8.0);
    const Real chi_dec = pin->GetOrAddReal("problem", "chi_decades", 3.0);
    const Real esrc = pin->GetOrAddReal("problem", "esrc_front", -1.0);
    const Real upwind = pin->GetOrAddReal("problem", "upwind", 1.0);
    const Real efloor = pin->GetOrAddReal("problem", "fld_efloor", 1.0e-10);
    const Real dt_fac = pin->GetOrAddReal("problem", "dt_fac", 1.0e4);
    const int nsteps = pin->GetOrAddInteger("problem", "nsteps", 20);
    auto &ms = pmy_mesh_->mesh_size;
    // smooth but nonuniform chi and E, functions of position only (so the matrix does
    // not depend on the block layout or rank count; the ghost values of chi, set here by
    // position, then equal the neighbour's); E spans [1e-3, 1] so the Larsen
    // limiter and the gated LF term vary across the mesh
    auto xi = [&](Real x, Real lo, Real hi) { return (x - lo)/(hi - lo); };
    DvceArray5D<Real> chic("chic", nmb, 1, n3, n2, n1);
    auto hc = Kokkos::create_mirror_view(chic);
    for (int m = 0; m < nmb; ++m) {
      auto &sz = pmbp->pmb->mb_size.h_view(m);
      for (int k = 0; k < n3; ++k)
        for (int j = 0; j < n2; ++j)
          for (int i = 0; i < n1; ++i) {
            const Real a = xi(CellCenterX(i-g.is, g.nx1, sz.x1min, sz.x1max), ms.x1min,
                              ms.x1max);
            const Real b = g.x2on ? xi(CellCenterX(j-g.js, g.nx2, sz.x2min, sz.x2max),
                                       ms.x2min, ms.x2max) : 0.0;
            const Real c = g.x3on ? xi(CellCenterX(k-g.ks, g.nx3, sz.x3min, sz.x3max),
                                       ms.x3min, ms.x3max) : 0.0;
            // x2 enters through cos/sin(2 pi b) only: periodic over the x2 range, so the
            // positional ghost values equal the periodic neighbour's (x2 is periodic in
            // the cylindrical decks)
            const Real cb = std::cos(2.0*M_PI*b), sb = std::sin(2.0*M_PI*b);
            hc(m, 0, k, j, i) = chi0*std::pow(10.0, -chi_dec*(0.5*a + 0.15*(1.0 + cb)
                                                               + 0.2*c));
            const Real w = 0.5 + 0.5*std::sin(7.3*a + 0.9*sb + 5.7*c + 0.4);
            h(m, 0, k, j, i) = std::pow(10.0, -3.0*w);
          }
    }
    Kokkos::deep_copy(chic, hc);
    Kokkos::deep_copy(erad, h);
    FLDGreyOperator op(pmbp, pin, erad, cl, chi0, nl, esrc, efloor, upwind);
    op.EnableLocalChi(chic);
    op.ApplyBoundary(erad);
    const Real dt = dt_fac*GMin(op.ExplicitStableDt());
    solver.Linearise(op, erad);
    solver.Diagonal(dt);
    auto hd = Kokkos::create_mirror_view(solver.diagonal());
    Kokkos::deep_copy(hd, solver.diagonal());
    // global numbering: gid-major, then (k, j, i) inside the block
    auto *pm = pmy_mesh_;
    const int me = global_variable::my_rank;
    const int ncb = indcs.nx1*indcs.nx2*indcs.nx3;
    const int N = pm->nmb_total*ncb;
    const int gid0 = pm->gids_eachrank[me];
    if (N > 1024) {
      std::cout << "operator battery: mesh too large (" << N << " > 1024 cells)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    std::vector<Real> A(static_cast<size_t>(N)*N, 0.0), wv(N, 0.0), dg(N, 0.0);
    auto loc = [&](int k, int j, int i) {
      return ((k-g.ks)*indcs.nx2 + (j-g.js))*indcs.nx1 + (i-g.is);
    };
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i) {
            const int row = (gid0 + m)*ncb + loc(k, j, i);
            wv[row] = g.At(m, k, j, i).vol/dt;
            dg[row] = hd(m, 0, k, j, i);
          }
    DvceArray5D<Real> v("opv", nmb, 1, n3, n2, n1), av("opav", nmb, 1, n3, n2, n1);
    auto hv = Kokkos::create_mirror_view(v);
    auto hav = Kokkos::create_mirror_view(av);
    for (int col = 0; col < N; ++col) {
      Kokkos::deep_copy(hv, 0.0);
      const int cg = col/ncb, cq = col - cg*ncb;
      const int cm = cg - gid0;
      if (cm >= 0 && cm < nmb) {
        const int ci = cq % indcs.nx1, cj = (cq/indcs.nx1) % indcs.nx2;
        const int ck = cq/(indcs.nx1*indcs.nx2);
        hv(cm, 0, ck+g.ks, cj+g.js, ci+g.is) = 1.0;
      }
      Kokkos::deep_copy(v, hv);
      solver.MatVec(v, av, dt);
      Kokkos::deep_copy(hav, av);
      for (int m = 0; m < nmb; ++m)
        for (int k = g.ks; k <= g.ke; ++k)
          for (int j = g.js; j <= g.je; ++j)
            for (int i = g.is; i <= g.ie; ++i) {
              const int row = (gid0 + m)*ncb + loc(k, j, i);
              A[static_cast<size_t>(row)*N + col] = hav(m, 0, k, j, i);
            }
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, A.data(), N*N, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, wv.data(), N, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, dg.data(), N, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    auto a = [&](int r, int c) { return A[static_cast<size_t>(r)*N + c]; };
    // round-off allowance: the two evaluations compared (MatVec and Diagonal, or the
    // entries (r,c) and (c,r)) share the computed geometric factors (volume, rp, rm,
    // x1v, the FluxDiv denominator) and K_f, so they differ only in how <= 7 terms
    // (V/dt and two faces per active direction) are scaled and summed, <= 4 roundings
    // each: |error| <= gamma_11 times the sum of the term magnitudes (Higham 2002, lemma
    // 3.1), which is <= A_ii for row i (the diagonal terms are all positive and every
    // off-diagonal entry is one of them); 2 gamma_11 for a difference, < 23 eps; we use
    // 56 eps (= 2 x 7 terms x 4 roundings)
    const Real rtol = 56.0*eps_m;
    Real diag_err = 0.0, sym_err = 0.0, offpos = 0.0, rs_err = 0.0, rs_min = 1.0e300;
    int ndir = 0;
    for (int r = 0; r < N; ++r) {
      const Real arr = a(r, r);
      diag_err = std::max(diag_err, std::fabs(arr - dg[r])/arr);
      Real rs = 0.0;
      for (int c = 0; c < N; ++c) {
        rs += a(r, c);
        if (c == r) continue;
        const Real sc = std::max(arr, a(c, c));
        sym_err = std::max(sym_err, std::fabs(a(r, c) - a(c, r))/sc);
        offpos = std::max(offpos, a(r, c)/sc);
      }
      const Real ex = (rs - wv[r])/arr;       // Dirichlet term of row r (0 elsewhere)
      if (ex > rtol) { ++ndir; } else { rs_err = std::max(rs_err, std::fabs(ex)); }
      rs_min = std::min(rs_min, ex);
    }
    // Cholesky of the symmetric part (Golub & Van Loan 2013, alg. 4.2.1)
    std::vector<Real> Lc(static_cast<size_t>(N)*N, 0.0);
    bool spd = true;
    for (int jc = 0; jc < N && spd; ++jc) {
      Real sd = a(jc, jc);
      for (int kc = 0; kc < jc; ++kc) sd -= Lc[jc*N + kc]*Lc[jc*N + kc];
      if (!(sd > 0.0)) { spd = false; break; }
      const Real ljj = std::sqrt(sd);
      Lc[jc*N + jc] = ljj;
      for (int ic = jc + 1; ic < N; ++ic) {
        Real t = 0.5*(a(ic, jc) + a(jc, ic));
        for (int kc = 0; kc < jc; ++kc) t -= Lc[ic*N + kc]*Lc[jc*N + kc];
        Lc[ic*N + jc] = t/ljj;
      }
    }
    // Dirichlet rows from geometry: the cells on the inner-x1 domain face, when the wall
    // is on and the face is not the cylindrical axis (zero area there)
    const bool on_axis = g.cyl && std::fabs(ms.x1min) == 0.0;
    const int ndir_expect = (esrc >= 0.0 && !on_axis)
                            ? pm->mesh_indcs.nx2*pm->mesh_indcs.nx3 : 0;
    int wall_mismatch = 0;   // rows whose Dirichlet excess disagrees with the geometry
    {
      std::vector<Real> wall(N, 0.0);
      if (ndir_expect > 0) {
        for (int m = 0; m < nmb; ++m) {
          if (pmbp->pmb->mb_size.h_view(m).x1min != ms.x1min) continue;
          for (int k = g.ks; k <= g.ke; ++k)
            for (int j = g.js; j <= g.je; ++j) {
              wall[(gid0 + m)*ncb + loc(k, j, g.is)] = 1.0;
            }
        }
      }
#if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, wall.data(), N, MPI_ATHENA_REAL, MPI_SUM,
                    MPI_COMM_WORLD);
#endif
      for (int r = 0; r < N; ++r) {
        Real rs = 0.0;
        for (int c = 0; c < N; ++c) rs += a(r, c);
        const bool isdir = ((rs - wv[r])/a(r, r) > rtol);
        if (isdir != (wall[r] > 0.5)) ++wall_mismatch;
      }
    }
    // consistency with the explicit operator: at the lag state E, V FluxDiv(F_K(E)) from
    // the solver's fluxes (inhomogeneous ghosts) must equal -V M(E) from
    // OperatorAction.  Each side forms a face flux with <= 8 roundings and the
    // divergence with <= 8 more, so the difference is <= 2 gamma_16 (< 33 eps; we use
    // 64 eps) times sum_f A_f K_f |dE_f| <= (diag - V/dt) 2 max(|E|, |g|) per cell
    // (Dirichlet faces: |ghost - E| = 2|g - E|, weight 2 in diag)
    DvceArray5D<Real> vc("opvc", nmb, 1, n3, n2, n1), mc("opmc", nmb, 1, n3, n2, n1);
    Kokkos::deep_copy(vc, erad);
    solver.FillGhosts(vc, false);
    solver.Fluxes(vc);
    solver.VolumeDiv(nullptr, 0.0, 1.0, av, true);
    op.OperatorAction(erad, mc);
    auto hmc = Kokkos::create_mirror_view(mc);
    Kokkos::deep_copy(hmc, mc);
    Kokkos::deep_copy(hav, av);
    // local scale: max |E| over the cell and its face neighbours (ghosts filled by
    // Linearise's ApplyBoundary) and the wall value, so cold cells are checked against
    // their own flux scale
    auto he = Kokkos::create_mirror_view(erad);
    Kokkos::deep_copy(he, erad);
    auto ulocal = [&](int m, int k, int j, int i) {
      Real u = std::max({std::fabs(he(m, 0, k, j, i)), std::fabs(he(m, 0, k, j, i-1)),
                         std::fabs(he(m, 0, k, j, i+1))});
      if (g.x2on) {
        u = std::max({u, std::fabs(he(m, 0, k, j-1, i)), std::fabs(he(m, 0, k, j+1, i))});
      }
      if (g.x3on) {
        u = std::max({u, std::fabs(he(m, 0, k-1, j, i)), std::fabs(he(m, 0, k+1, j, i))});
      }
      return (esrc >= 0.0) ? std::max(u, esrc) : u;
    };
    const Real ctol = 64.0*eps_m;
    Real cons_err = 0.0;
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i) {
            const int row = (gid0 + m)*ncb + loc(k, j, i);
            const Real vol = g.At(m, k, j, i).vol;
            const Real d = std::fabs(vol*hmc(m, 0, k, j, i) + hav(m, 0, k, j, i));
            const Real sc = (dg[row] - wv[row])*2.0*ulocal(m, k, j, i);
            cons_err = std::max(cons_err, (sc > 0.0) ? d/sc : (d > 0.0 ? 1.0e300 : 0.0));
          }
    cons_err = GMax(cons_err);
    out << "battery operator\nncell " << N << "\ndt_over_dtexp " << dt_fac
        << "\ndiag_err " << diag_err << "\nsym_err " << sym_err << "\noffdiag_max "
        << offpos << "\nrowsum_err " << rs_err << "\nrowsum_min " << rs_min
        << "\ndirichlet_rows " << ndir << "\ndirichlet_rows_expect " << ndir_expect
        << "\nwall_mismatch " << wall_mismatch
        << "\nexplicit_consistency " << cons_err << "\nctol " << ctol << "\nspd "
        << (spd ? 1 : 0) << "\nrtol " << rtol
        << "\n";
    // column sums: the flux form makes 1^T (A - W) = 0 on an insulated mesh (every face
    // flux enters its two cells with opposite signs; on a composite mesh the coarse cell
    // takes the fine fluxes), i.e. conservation as a matrix identity; allowance 56 eps of
    // the column's absolute sum (the operator battery's rtol argument per entry)
    Real colsum_err = 0.0;
    if (esrc < 0.0) {
      for (int c = 0; c < N; ++c) {
        Real cs = -wv[c], ca = wv[c];
        for (int r = 0; r < N; ++r) { cs += a(r, c); ca += std::fabs(a(r, c)); }
        colsum_err = std::max(colsum_err, std::fabs(cs)/ca);
      }
    }
    // ||A^-1 W||_inf, the factor between the solver's stopping test (max_i |r_i|/W_i <=
    // tol S) and the max-norm error of the solution.  For an M-matrix A^-1 >= 0 (Varga
    // 1962, thm 3.18), so with row sums A 1 >= W: ||A^-1 W||_inf = max(A^-1 W 1) <=
    // max(A^-1 A 1) = 1 (the argument of Varah 1975).  For the quadratic closure no bound
    // is proven, so it is measured here.  LU with partial
    // pivoting (Golub & Van Loan 2013, alg. 3.4.1), then A G = W column by column.
    Real inv_w = 0.0;
    {
      std::vector<Real> L(A);
      std::vector<int> piv(N);
      for (int kc = 0; kc < N; ++kc) {
        int pr = kc;
        for (int r = kc + 1; r < N; ++r) {
          if (std::fabs(L[static_cast<size_t>(r)*N + kc]) >
              std::fabs(L[static_cast<size_t>(pr)*N + kc])) { pr = r; }
        }
        piv[kc] = pr;
        if (pr != kc) {
          for (int c = 0; c < N; ++c) {
            std::swap(L[static_cast<size_t>(kc)*N + c],
                      L[static_cast<size_t>(pr)*N + c]);
          }
        }
        const Real pv = L[static_cast<size_t>(kc)*N + kc];
        for (int r = kc + 1; r < N; ++r) {
          const Real f = L[static_cast<size_t>(r)*N + kc]/pv;
          L[static_cast<size_t>(r)*N + kc] = f;
          if (f == 0.0) continue;
          for (int c = kc + 1; c < N; ++c) {
            L[static_cast<size_t>(r)*N + c] -= f*L[static_cast<size_t>(kc)*N + c];
          }
        }
      }
      std::vector<Real> rowsum(N, 0.0), y(N);
      for (int c = 0; c < N; ++c) {
        std::fill(y.begin(), y.end(), 0.0);
        y[c] = wv[c];
        for (int kc = 0; kc < N; ++kc) { std::swap(y[kc], y[piv[kc]]); }
        for (int r = 0; r < N; ++r) {
          for (int q = 0; q < r; ++q) { y[r] -= L[static_cast<size_t>(r)*N + q]*y[q]; }
        }
        for (int r = N - 1; r >= 0; --r) {
          for (int q = r + 1; q < N; ++q) {
            y[r] -= L[static_cast<size_t>(r)*N + q]*y[q];
          }
          y[r] /= L[static_cast<size_t>(r)*N + r];
        }
        for (int r = 0; r < N; ++r) { rowsum[r] += std::fabs(y[r]); }
      }
      for (int r = 0; r < N; ++r) { inv_w = std::max(inv_w, rowsum[r]); }
    }
    out << "colsum_err " << colsum_err << "\nquad_cf " << (quad_cf ? 1 : 0)
        << "\ninv_w " << inv_w << "\n";
    if (dump && global_variable::my_rank == 0) {   // full A, for exact rank comparisons
      std::ofstream fa("fld_implicit_matrix.dat");
      fa << std::setprecision(17);
      for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) fa << a(r, c) << ((c + 1 < N) ? " " : "\n");
      }
    }
    test.CheckTrue(colsum_err <= rtol, "column sums of A - W vanish (conservation)");
    test.CheckTrue(rs_err <= rtol && rs_min >= -rtol,
                   "row sums == V/dt (zero-flux/internal) and >= V/dt (Dirichlet)");
    // the quadratic coarse/fine closure (cf_interp = quadratic) is neither symmetric nor
    // an M-matrix (negative interpolation weights) and the Jacobi diagonal is the
    // symmetric approximation's; these three checks and positive definiteness apply to
    // the symmetric operators only
    if (!quad_cf) {
      test.CheckTrue(diag_err <= rtol, "Jacobi diagonal == A_cc of the assembled "
                     "operator");
      test.CheckTrue(sym_err <= rtol, "assembled operator symmetric");
      test.CheckTrue(offpos <= rtol, "off-diagonal entries <= 0 (M-matrix)");
      test.CheckTrue(spd, "assembled operator positive definite (Cholesky)");
      // Varah's bound, with the rounding of the dense solve (Higham 2002, thm 9.4:
      // backward error ~ N eps per entry, here N rtol)
      test.CheckTrue(inv_w <= 1.0 + N*rtol, "||A^-1 W||_inf <= 1 (M-matrix)");
    }
    test.CheckTrue(ndir == ndir_expect && wall_mismatch == 0, "Dirichlet rows are "
                   "exactly the inner-x1 wall cells (none without the wall)");
    // on a composite mesh the fine/coarse ghosts differ on purpose (the solver's linear
    // closures against the explicit operator's limited prolongation), so the identity
    // holds on uniform meshes only
    if (!pmy_mesh_->multilevel) {
      test.CheckTrue(cons_err <= ctol, "V FluxDiv of the solver's fluxes == -V M(E) of "
                     "the explicit operator at the lag state (same K_f, same ghosts)");
    }
    // the preconditioner as a dense matrix B = M^-1 (column by column): PCG needs B
    // symmetric positive definite (Saad 2003, Iterative Methods for Sparse Linear
    // Systems, sec. 9.2).  In exact arithmetic the V-cycle is symmetric (R = P^T, the
    // same smoother before and after, an exact symmetric bottom solve), so any asymmetry
    // is round-off.  Round-off allowance (a path count, not a proven bound: it omits the
    // cancellation in r - A x and the bottom solve): one application passes, per level,
    // through <= 2 nu + 3 stencil operations (smoothing sweeps, residual, restriction,
    // prolongation), each a sum of <= 64 terms (the 4^3 trilinear stencil) with <= 2
    // roundings per term, so <= n = 128 (2 nu + 3) L roundings along any path; we allow 2
    // gamma_n (after Higham 2002, lemma 3.1) relative to the scale sqrt(B_rr B_cc) of a
    // positive definite B, 3-4 orders above the measured 1e-16 level and far below the
    // O(1) of a coding error.  A coding error (R != P^T, unequal pre/post smoothing)
    // gives O(1) (a manual mutation of the restriction weights gave 0.12).  B's symmetric
    // part must also pass Cholesky.
    solver.SetupPreconditioner(dt);
    std::vector<Real> B(static_cast<size_t>(N)*N, 0.0);
    for (int col = 0; col < N; ++col) {
      Kokkos::deep_copy(hv, 0.0);
      const int cg = col/ncb, cq = col - cg*ncb;
      const int cm = cg - gid0;
      if (cm >= 0 && cm < nmb) {
        const int ci = cq % indcs.nx1, cj = (cq/indcs.nx1) % indcs.nx2;
        const int ck = cq/(indcs.nx1*indcs.nx2);
        hv(cm, 0, ck+g.ks, cj+g.js, ci+g.is) = 1.0;
      }
      Kokkos::deep_copy(v, hv);
      solver.ApplyPreconditioner(v, av);
      Kokkos::deep_copy(hav, av);
      for (int m = 0; m < nmb; ++m)
        for (int k = g.ks; k <= g.ke; ++k)
          for (int j = g.js; j <= g.je; ++j)
            for (int i = g.is; i <= g.ie; ++i) {
              B[static_cast<size_t>((gid0 + m)*ncb + loc(k, j, i))*N + col] =
                  hav(m, 0, k, j, i);
            }
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, B.data(), N*N, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    auto bb = [&](int r, int c) { return B[static_cast<size_t>(r)*N + c]; };
    Real psym = 0.0;
    for (int r = 0; r < N; ++r)
      for (int c = r + 1; c < N; ++c) {
        const Real sc = std::sqrt(std::fabs(bb(r, r)*bb(c, c)));
        psym = std::max(psym, (sc > 0.0) ? std::fabs(bb(r, c) - bb(c, r))/sc : 1.0e300);
      }
    bool pspd = true;
    std::fill(Lc.begin(), Lc.end(), 0.0);
    for (int jc = 0; jc < N && pspd; ++jc) {
      Real sd = bb(jc, jc);
      for (int kc = 0; kc < jc; ++kc) sd -= Lc[jc*N + kc]*Lc[jc*N + kc];
      if (!(sd > 0.0)) { pspd = false; break; }
      const Real ljj = std::sqrt(sd);
      Lc[jc*N + jc] = ljj;
      for (int ic = jc + 1; ic < N; ++ic) {
        Real t = 0.5*(bb(ic, jc) + bb(jc, ic));
        for (int kc = 0; kc < jc; ++kc) t -= Lc[ic*N + kc]*Lc[jc*N + kc];
        Lc[ic*N + jc] = t/ljj;
      }
    }
    const int nround = 128*(2*mg_nu + 3)*std::max(1, solver.mg_levels());
    const Real ptol = 2.0*nround*eps_m/(1.0 - nround*eps_m);
    if (dump && global_variable::my_rank == 0) {   // full B, for exact rank comparisons
      std::ofstream fb("fld_implicit_precond.dat");
      fb << std::setprecision(17);
      for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) fb << bb(r, c) << ((c + 1 < N) ? " " : "\n");
      }
    }
    out << "precond_sym_err " << psym << "\nprecond_sym_tol " << ptol << "\nprecond_spd "
        << (pspd ? 1 : 0) << "\n";
    test.CheckTrue(psym <= ptol, "preconditioner symmetric (round-off level)");
    test.CheckTrue(pspd, "preconditioner positive definite (Cholesky)");
    // uniform state with matching Dirichlet data: a fixed point of the exact step
    const Real gval = (esrc >= 0.0) ? esrc : 0.5;
    Kokkos::deep_copy(erad, gval);
    sum_bound = 0.0;
    for (int n = 0; n < nsteps; ++n) { step(op, erad, dt); }
    Kokkos::deep_copy(h, erad);
    Real dev = 0.0;
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i)
            dev = std::max(dev, std::fabs(h(m, 0, k, j, i) - gval));
    dev = GMax(dev);
    out << "uniform_dev " << dev << "\nuniform_bound " << sum_bound << "\n";
    test.CheckTrue(dev <= sum_bound, "uniform state with matching Dirichlet data is kept "
                   "to the per-step bound");
  } else if (battery == "patch") {
    // patch test of the composite (SMR/AMR) face coupling: in a uniform state (E = 1,
    // uniform chi) K_f is the same on every face of a level, and a field linear in the
    // direction d (x1 or x3) has zero discrete flux divergence at every cell whose
    // d-faces are internal, provided the fine/coarse faces are all normal to d (a strip
    // refinement) and the fine/coarse coupling uses the true centre distance 3 dx_f / 2
    // (a fine face cell sees its coarse neighbour's centre at 1.5 fine widths): the flux
    // through a fine sub-face is then K_f/(1.5 dx_f) * 1.5 dx_f * s = the same as on
    // every other face (Ewing, Lazarov & Vassilevski 1991, Math. Comp. 56, 437; the
    // patch-test idea is Irons & Razzaque 1972).  A mismatch in the distance factor or in
    // the flux correction of K leaves an O(dx) residual at the interface rows.
    const int pdir = pin->GetOrAddInteger("problem", "patch_dir", 1);
    const Real dt_fac = pin->GetOrAddReal("problem", "dt_fac", 1.0e3);
    Kokkos::deep_copy(h, 1.0);
    Kokkos::deep_copy(erad, h);
    const Real chi0 = pin->GetOrAddReal("problem", "chi", 1.0);
    FLDGreyOperator op(pmbp, pin, erad, cl, chi0, nl, -1.0, 1.0e-30, 1.0);
    op.ApplyBoundary(erad);
    const Real dt = dt_fac*GMin(op.ExplicitStableDt());
    solver.Linearise(op, erad);
    solver.Diagonal(dt);
    auto hd = Kokkos::create_mirror_view(solver.diagonal());
    Kokkos::deep_copy(hd, solver.diagonal());
    auto &ms = pmy_mesh_->mesh_size;
    if (pdir < 1 || pdir > 3) {
      std::cout << "patch battery: patch_dir must be 1, 2 or 3" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const Real lo = (pdir == 1) ? ms.x1min : ((pdir == 2) ? ms.x2min : ms.x3min);
    const Real hi = (pdir == 1) ? ms.x1max : ((pdir == 2) ? ms.x2max : ms.x3max);
    const Real mid = 0.5*(lo + hi);
    DvceArray5D<Real> v("pv", nmb, 1, n3, n2, n1), av("pav", nmb, 1, n3, n2, n1);
    auto hv = Kokkos::create_mirror_view(v);
    Kokkos::deep_copy(hv, 0.0);
    for (int m = 0; m < nmb; ++m)
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i) {
            Cell c = g.At(m, k, j, i);
            hv(m, 0, k, j, i) = ((pdir == 1) ? c.x1 : ((pdir == 2) ? c.x2 : c.x3)) - mid;
          }
    Kokkos::deep_copy(v, hv);
    solver.MatVec(v, av, dt);
    auto hav = Kokkos::create_mirror_view_and_copy(HostMemSpace(), av);
    // residual A v - W v over the rows with no physical d-face, relative to the row's
    // term scale A_cc |v|max; the evaluations share K_f and the geometric factors, so the
    // round-off allowance is the operator battery's 56 eps
    Real perr = 0.0, vmax = 0.0;
    int nrow = 0, nfc = 0;
    for (int m = 0; m < nmb; ++m) {
      auto &sz = pmbp->pmb->mb_size.h_view(m);
      const Real dxd = (pdir == 1) ? (sz.x1max - sz.x1min)/indcs.nx1
                     : ((pdir == 2) ? (sz.x2max - sz.x2min)/indcs.nx2
                                    : (sz.x3max - sz.x3min)/indcs.nx3);
      for (int k = g.ks; k <= g.ke; ++k)
        for (int j = g.js; j <= g.je; ++j)
          for (int i = g.is; i <= g.ie; ++i) {
            Cell c = g.At(m, k, j, i);
            const Real x = (pdir == 1) ? c.x1 : ((pdir == 2) ? c.x2 : c.x3);
            vmax = std::max(vmax, std::fabs(x - mid));
            if (x - lo < dxd || hi - x < dxd) continue;
            const Real w = c.vol/dt;
            const Real res = hav(m, 0, k, j, i) - w*hv(m, 0, k, j, i);
            perr = std::max(perr, std::fabs(res)/hd(m, 0, k, j, i));
            ++nrow;
          }
    }
    perr = GMax(perr)/GMax(vmax);
    nfc = static_cast<int>(GSum(static_cast<Real>(nrow)));
    const Real ptol = 56.0*eps_m;
    out << "battery patch\npatch_dir " << pdir << "\npatch_rows " << nfc
        << "\npatch_err " << perr << "\npatch_tol " << ptol << "\nmultilevel "
        << (pmy_mesh_->multilevel ? 1 : 0) << "\n";
    test.CheckTrue(perr <= ptol, "a field linear in x_d has zero flux divergence away "
                   "from the physical d-faces (composite patch test)");
  } else if (battery == "nan") {
    // one NaN cell (block 0 of rank 0, mid-block) in a uniform state: the step must stop
    // with the solver's fatal "non-finite" error on every backend (a NaN partial can be
    // lost in a threaded/GPU max reduction); reaching the end of this battery is a
    // failure
    // (1) the max reductions themselves: on a finite state set up W (Linearise,
    // Diagonal), then reduce an array with one NaN cell on rank 0; every rank must get
    // +inf from both MaxAbs and MaxScaled
    Kokkos::deep_copy(h, 1.0);
    Kokkos::deep_copy(erad, h);
    FLDGreyOperator op(pmbp, pin, erad, cl, 1.0e6, nl, -1.0, 1.0e-10, 1.0);
    solver.Linearise(op, erad);
    solver.Diagonal(1.0);
    if (global_variable::my_rank == 0) {
      h(0, 0, (g.ks + g.ke)/2, (g.js + g.je)/2, (g.is + g.ie)/2) =
          std::numeric_limits<Real>::quiet_NaN();
    }
    Kokkos::deep_copy(erad, h);
    const Real ra = solver.MaxAbs(erad), rs = solver.MaxScaled(erad);
    const bool inf_ok = std::isinf(ra) && ra > 0.0 && std::isinf(rs) && rs > 0.0;
    int bad = inf_ok ? 0 : 1;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      std::cout << (bad ? "MAXREDUCE_NAN_LOST" : "MAXREDUCE_NAN_INF") << std::endl;
    }
    // (2) the step on the NaN state: fatal at the conductance check
    op.ApplyBoundary(erad);
    solver.Step(op, erad, 1.0);
    out << "battery nan\nnan_not_caught 1\n";
    test.CheckTrue(false, "a NaN in the state stops the implicit step");
  } else {
    std::cout << "unknown battery " << battery << std::endl;
    std::exit(EXIT_FAILURE);
  }

  out << "precond " << precond << "\nmg_levels " << solver.mg_levels() << "\nmg_bottom "
      << solver.mg_bottom() << "\ntotal_iters " << solver.total_iterations()
      << "\ncf_ghosts " << solver.cf_ghosts() << "\ncf_switched "
      << solver.cf_switched() << "\ncf_resolves " << solver.cf_resolves()
      << "\ncf_unsettled " << solver.cf_unsettled() << "\n";
  if (dump) { Dump(g, h); }
  if (global_variable::my_rank == 0) {
    std::ofstream f("fld_implicit_" + battery + ".out");
    f << out.str();
    std::cout << out.str();
  }
  test.Finish();
}
