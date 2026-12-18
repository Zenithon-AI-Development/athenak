//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file implicit_diffusion.cpp
//! \brief Implements ImplicitDiffusionSolver (#330): backward-Euler step of a scalar
//! parabolic operator with lagged face conductances, matrix-free PCG (Jacobi).  See
//! implicit_diffusion.hpp and the ADR-0001 addendum for the method.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "bvals/bvals.hpp"
#include "driver/implicit_diffusion.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace parabolic {

namespace {
//! a block side is a PHYSICAL domain boundary (no neighbour fills its ghosts)
KOKKOS_INLINE_FUNCTION
bool PhysicalSide(BoundaryFlag f) {
  return !(f == BoundaryFlag::block || f == BoundaryFlag::periodic ||
           f == BoundaryFlag::shear_periodic);
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \brief Constructor: allocate the PCG vectors and the solver's own ghost-exchange
//! object (one variable).  SMR/AMR is refused until the composite-level solve (stage 3).

ImplicitDiffusionSolver::ImplicitDiffusionSolver(MeshBlockPack *pp, ParameterInput *pin,
    Real tol, int maxit, int npicard, Real picard_tol, const std::string &precond,
    int mg_nu) :
    pmy_pack(pp), tol_(tol), maxit_(maxit), npicard_((npicard < 1) ? 1 : npicard),
    picard_tol_(picard_tol), last_iters_(0), last_relres_(0.0), total_iters_(0), ivar_(0),
    kface_("imp_kface", 1, 1, 1, 1, 1), flux_("imp_flux", 1, 1, 1, 1, 1),
    pbval_(nullptr), coarse_("imp_coarse", 1, 1, 1, 1, 1), pmg_(nullptr) {
  if (pp->pmesh->multilevel) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "The implicit diffusion solver (#330) does not support SMR/AMR yet "
              << "(composite levels are stage 3 of #330)." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // picard_tol: each pass's x is within tol S of its own exact solution, so the change
  // between passes has a noise floor of 2 tol S; require a decade above it, and
  // npicard > 1 for it to mean anything
  if (!(tol > 0.0) || maxit < 1 || !(picard_tol >= 0.0) ||
      (picard_tol > 0.0 && (picard_tol < 20.0*tol || npicard < 2))) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion solver needs tol > 0, maxit >= 1, and "
              << "picard_tol = 0 "
              << "or (picard_tol >= 20 tol and npicard >= 2)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &indcs = pp->pmesh->mb_indcs;
  const int nmb = pp->nmb_thispack;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*indcs.ng) : 1;
  Kokkos::realloc(x_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(r_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(z_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(p_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(ap_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(diag_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(b_, nmb, 1, n3, n2, n1);
  Kokkos::realloc(vdt_, nmb, 1, n3, n2, n1);
  kface_ = DvceFaceFld5D<Real>("imp_kface", nmb, 1, n3, n2, n1);
  flux_ = DvceFaceFld5D<Real>("imp_flux", nmb, 1, n3, n2, n1);
  pbval_ = new MeshBoundaryValuesCC(pp, pin, false);
  pbval_->InitializeBuffers(1);
  if (precond == "mg") {
    pmg_ = new ImplicitMG(pp, (mg_nu < 1) ? 1 : mg_nu);
  } else if (precond != "jacobi") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion preconditioner '" << precond << "' unknown "
              << "(jacobi | mg)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

ImplicitDiffusionSolver::~ImplicitDiffusionSolver() {
  if (pbval_ != nullptr) { delete pbval_; }
  if (pmg_ != nullptr) { delete pmg_; }
}

//----------------------------------------------------------------------------------------
//! \fn FillGhosts
//! \brief Physical-face ghosts of the one-variable vector `v` from the operator's BC
//! (zero-gradient: ghost = v_active; Dirichlet: ghost = 2 g - v_active, or -v_active when
//! `homogeneous`), then the neighbour exchange for internal and periodic faces.

void ImplicitDiffusionSolver::FillGhosts(DvceArray5D<Real> &v, bool homogeneous) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, ng = indcs.ng;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n1 = v.extent_int(4), n2 = v.extent_int(3), n3 = v.extent_int(2);
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  auto bcs = pmy_pack->pmb->mb_bcs;
  const Real h = homogeneous ? 0.0 : 1.0;
  const bool d0 = bc_.dirichlet[0], d1 = bc_.dirichlet[1], d2 = bc_.dirichlet[2];
  const bool d3 = bc_.dirichlet[3], d4 = bc_.dirichlet[4], d5 = bc_.dirichlet[5];
  const Real g0 = h*bc_.value[0], g1 = h*bc_.value[1], g2 = h*bc_.value[2];
  const Real g3 = h*bc_.value[3], g4 = h*bc_.value[4], g5 = h*bc_.value[5];
  par_for("imp_bcx1", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int g) {
    if (PhysicalSide(bcs.d_view(m,0))) {
      v(m,0,k,j,is-1-g) = d0 ? (2.0*g0 - v(m,0,k,j,is)) : v(m,0,k,j,is);
    }
    if (PhysicalSide(bcs.d_view(m,1))) {
      v(m,0,k,j,ie+1+g) = d1 ? (2.0*g1 - v(m,0,k,j,ie)) : v(m,0,k,j,ie);
    }
  });
  if (x2on) {
    par_for("imp_bcx2", DevExeSpace(), 0, nmb1, 0, n3-1, 0, ng-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int g, const int i) {
      if (PhysicalSide(bcs.d_view(m,2))) {
        v(m,0,k,js-1-g,i) = d2 ? (2.0*g2 - v(m,0,k,js,i)) : v(m,0,k,js,i);
      }
      if (PhysicalSide(bcs.d_view(m,3))) {
        v(m,0,k,je+1+g,i) = d3 ? (2.0*g3 - v(m,0,k,je,i)) : v(m,0,k,je,i);
      }
    });
  }
  if (x3on) {
    par_for("imp_bcx3", DevExeSpace(), 0, nmb1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int g, const int j, const int i) {
      if (PhysicalSide(bcs.d_view(m,4))) {
        v(m,0,ks-1-g,j,i) = d4 ? (2.0*g4 - v(m,0,ks,j,i)) : v(m,0,ks,j,i);
      }
      if (PhysicalSide(bcs.d_view(m,5))) {
        v(m,0,ke+1+g,j,i) = d5 ? (2.0*g5 - v(m,0,ke,j,i)) : v(m,0,ke,j,i);
      }
    });
  }
  pbval_->SyncParabolicGhosts(v, coarse_);
}

//----------------------------------------------------------------------------------------
//! \fn Fluxes
//! \brief Face fluxes F_f = -K_f (v_R - v_L) on every face of the active cells (ghosts
//! of v must be filled).

void ImplicitDiffusionSolver::Fluxes(const DvceArray5D<Real> &v) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  auto &k1 = kface_.x1f, &k2 = kface_.x2f, &k3 = kface_.x3f;
  auto &f1 = flux_.x1f, &f2 = flux_.x2f, &f3 = flux_.x3f;
  par_for("imp_f1", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    f1(m,0,k,j,i) = -k1(m,0,k,j,i)*(v(m,0,k,j,i) - v(m,0,k,j,i-1));
  });
  if (x2on) {
    par_for("imp_f2", DevExeSpace(), 0, nmb1, ks, ke, js, je+1, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      f2(m,0,k,j,i) = -k2(m,0,k,j,i)*(v(m,0,k,j,i) - v(m,0,k,j-1,i));
    });
  }
  if (x3on) {
    par_for("imp_f3", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      f3(m,0,k,j,i) = -k3(m,0,k,j,i)*(v(m,0,k,j,i) - v(m,0,k-1,j,i));
    });
  }
}

//----------------------------------------------------------------------------------------
//! \fn VolumeDiv
//! \brief out = a V v + c V FluxDiv(flux_) over the active cells (V the cell volume with
//! inactive directions set to 1; FluxDiv through the shared geometry accessors, exactly
//! as the explicit operators difference their fluxes).  v == nullptr drops the first
//! term; with_vol = false omits the factor V.

void ImplicitDiffusionSolver::VolumeDiv(const DvceArray5D<Real> *v, Real a, Real c,
                                        DvceArray5D<Real> &out, bool with_vol) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto &f1 = flux_.x1f, &f2 = flux_.x2f, &f3 = flux_.x3f;
  const bool usev = (v != nullptr);
  DvceArray5D<Real> vv = usev ? *v : out;
  par_for("imp_vdiv", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    const Real dx1 = size.d_view(m).dx1;
    const Real dx2 = x2on ? size.d_view(m).dx2 : 1.0;
    const Real dx3 = x3on ? size.d_view(m).dx3 : 1.0;
    if (csys == CoordSystem::cylindrical) {
      const Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is, nx1, x1min, x1max);
    }
    const Real vol = with_vol ? CellVolume(csys, dx1, dx2, dx3, rm, rp) : 1.0;
    Real divf = FluxDivX1(csys, f1(m,0,k,j,i), f1(m,0,k,j,i+1), dx1, rm, rp);
    if (x2on) { divf += FluxDivX2(csys, f2(m,0,k,j,i), f2(m,0,k,j+1,i), dx2, x1v); }
    if (x3on) { divf += FluxDivX3(csys, f3(m,0,k,j,i), f3(m,0,k+1,j,i), dx3); }
    const Real first = usev ? a*vv(m,0,k,j,i) : 0.0;
    out(m,0,k,j,i) = vol*(first + c*divf);
  });
}

//----------------------------------------------------------------------------------------
//! \fn MatVec
//! \brief out = A v = V (v/dt + FluxDiv(F_0(v))), homogeneous boundary ghosts.

void ImplicitDiffusionSolver::MatVec(DvceArray5D<Real> &v, DvceArray5D<Real> &out,
                                     Real dt) {
  FillGhosts(v, true);
  Fluxes(v);
  VolumeDiv(&v, 1.0/dt, 1.0, out, true);
}

//----------------------------------------------------------------------------------------
//! \fn Diagonal
//! \brief Jacobi diagonal of A: V (1/dt + dFluxDiv/dv_i).  FluxDiv is linear in the two
//! face fluxes of each direction, so its derivative is FluxDiv of the flux derivatives
//! dF_L/dv_i = -c_L K_L and dF_R/dv_i = +c_R K_R, with c = 1 on internal/periodic faces,
//! 0 on zero-flux physical faces (ghost = v_i) and 2 on Dirichlet ones (ghost = -v_i).

void ImplicitDiffusionSolver::Diagonal(Real dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto bcs = pmy_pack->pmb->mb_bcs;
  auto &k1 = kface_.x1f, &k2 = kface_.x2f, &k3 = kface_.x3f;
  Real cb[6];
  for (int s = 0; s < 6; ++s) { cb[s] = bc_.dirichlet[s] ? 2.0 : 0.0; }
  const Real cb0 = cb[0], cb1 = cb[1], cb2 = cb[2], cb3 = cb[3], cb4 = cb[4], cb5 = cb[5];
  const Real idt = 1.0/dt;
  auto d = diag_;
  auto vdt = vdt_;
  par_for("imp_diag", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    const Real dx1 = size.d_view(m).dx1;
    const Real dx2 = x2on ? size.d_view(m).dx2 : 1.0;
    const Real dx3 = x3on ? size.d_view(m).dx3 : 1.0;
    if (csys == CoordSystem::cylindrical) {
      const Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is, nx1, x1min, x1max);
    }
    const Real vol = CellVolume(csys, dx1, dx2, dx3, rm, rp);
    Real cl = 1.0, cr = 1.0;
    if (i == is && PhysicalSide(bcs.d_view(m,0))) { cl = cb0; }
    if (i == ie && PhysicalSide(bcs.d_view(m,1))) { cr = cb1; }
    Real dd = FluxDivX1(csys, -cl*k1(m,0,k,j,i), cr*k1(m,0,k,j,i+1), dx1, rm, rp);
    if (x2on) {
      cl = 1.0; cr = 1.0;
      if (j == js && PhysicalSide(bcs.d_view(m,2))) { cl = cb2; }
      if (j == je && PhysicalSide(bcs.d_view(m,3))) { cr = cb3; }
      dd += FluxDivX2(csys, -cl*k2(m,0,k,j,i), cr*k2(m,0,k,j+1,i), dx2, x1v);
    }
    if (x3on) {
      cl = 1.0; cr = 1.0;
      if (k == ks && PhysicalSide(bcs.d_view(m,4))) { cl = cb4; }
      if (k == ke && PhysicalSide(bcs.d_view(m,5))) { cr = cb5; }
      dd += FluxDivX3(csys, -cl*k3(m,0,k,j,i), cr*k3(m,0,k+1,j,i), dx3);
    }
    d(m,0,k,j,i) = vol*(idt + dd);
    vdt(m,0,k,j,i) = vol*idt;
  });
  // Gershgorin bound on the condition number (Golub & Van Loan 2013, thm 7.2.1): every
  // off-diagonal row sum is <= diag - V/dt, so lambda_max <= max(2 diag - V/dt) and
  // lambda_min >= min(V/dt).
  const int nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  Real lmax = 0.0, lmin = std::numeric_limits<Real>::max();
  const Real big = std::numeric_limits<Real>::infinity();
  const Real fin = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce("imp_gersh", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &mx, Real &mn) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    const Real dg = d(m,0,k+ks,j+js,i), vv = vdt(m,0,k+ks,j+js,i);
    Real hi = 2.0*dg - vv;
    // non-finite diagonal or volume -> +inf (kept by every Max join; see MaxScaled)
    if (!(hi <= fin) ||
        !(vv <= fin)) { hi = big; }
    mx = (hi > mx) ? hi : mx;
    mn = (vv < mn) ? vv : mn;
  }, Kokkos::Max<Real>(lmax), Kokkos::Min<Real>(lmin));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &lmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &lmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
  kappa_bound_ = lmax/lmin;
}

//----------------------------------------------------------------------------------------
//! \fn Dot
//! \brief Global sum over the active cells of a*b (component 0); one MPI_Allreduce.

Real ImplicitDiffusionSolver::Dot(const DvceArray5D<Real> &a,
                                  const DvceArray5D<Real> &b) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  Real sum = 0.0;
  Kokkos::parallel_reduce("imp_dot", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &s) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    s += a(m,0,k+ks,j+js,i)*b(m,0,k+ks,j+js,i);
  }, Kokkos::Sum<Real>(sum));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return sum;
}

//----------------------------------------------------------------------------------------
//! \fn MaxScaled
//! \brief Global max over the active cells of |a|/W (scaled, W = V/dt) or of |a|.  A
//! non-finite entry gives +inf, so the caller's finiteness check sees it on every
//! backend and rank.

Real ImplicitDiffusionSolver::ReduceMax(const DvceArray5D<Real> &a, bool scaled) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  auto w = vdt_;
  const Real big = std::numeric_limits<Real>::infinity();
  const Real fin = std::numeric_limits<Real>::max();
  Real mx = 0.0;
  // a non-finite entry maps to +inf, which every Max join keeps (a NaN partial can be
  // dropped by the join of a threaded/GPU reduction, and NaN is unordered under MPI_MAX)
  Kokkos::parallel_reduce("imp_maxs", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &s) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    Real q = Kokkos::fabs(a(m,0,k+ks,j+js,i));
    if (scaled) { q /= w(m,0,k+ks,j+js,i); }
    if (!(q <= fin)) { q = big; }
    s = (q > s) ? q : s;
  }, Kokkos::Max<Real>(mx));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return mx;
}

void ImplicitDiffusionSolver::FatalNonFinite(const char *what) {
  if (global_variable::my_rank == 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion: non-finite " << what << std::endl;
  }
  std::exit(EXIT_FAILURE);
}

//----------------------------------------------------------------------------------------
//! \fn SolvePCG
//! \brief Preconditioned CG (Saad 2003, alg. 9.1) for A x = b, starting from the x_
//! already set.  Stops when the scaled residual eta = max|r|/W <= tol S (see the header);
//! at exit the TRUE residual b - A x is recomputed and, if the recurrence residual had
//! drifted below it, CG restarts from x (at most kRestart times).  Returns the iteration
//! count; relres = eta_true/S.  Non-finite input (b, K, or a breakdown into NaN) is
//! fatal.

int ImplicitDiffusionSolver::SolvePCG(Real dt, Real scale, Real &relres) {
  constexpr int kRestart = 5;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto x = x_, r = r_, z = z_, p = p_, ap = ap_, b = b_;
  auto fatal = [&](const char *what) {
    if (global_variable::my_rank == 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "implicit diffusion solve: " << what << std::endl;
    }
    std::exit(EXIT_FAILURE);
  };

  Diagonal(dt);
  if (!std::isfinite(kappa_bound_)) { fatal("non-finite conductance or volume"); }
  if (pmg_ != nullptr) { SetupMG(dt); }
  const Real bmax = MaxScaled(b_);
  if (!std::isfinite(bmax)) { fatal("non-finite right-hand side (state or BC data)"); }
  // scale S = max(|u^n|, |g|) (from Step): by the maximum principle it bounds |x*| and
  // does not grow with dt (b/W does, in Dirichlet cells)
  if (!(scale >= 0.0) || !std::isfinite(scale)) { fatal("tolerance scale S"); }
  last_scale_ = scale;
  if (bmax == 0.0) {   // b = 0 exactly (u^n = 0, no Dirichlet input): x = 0
    Kokkos::deep_copy(x_, 0.0);
    relres = 0.0;
    return 0;
  }
  const Real target = tol_*scale;
  int it = 0;
  for (int restart = 0; restart <= kRestart; ++restart) {
    MatVec(x_, ap_, dt);
    par_for("imp_r0", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      r(m,0,k,j,i) = b(m,0,k,j,i) - ap(m,0,k,j,i);
    });
    Precondition();
    par_for("imp_p0", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      p(m,0,k,j,i) = z(m,0,k,j,i);
    });
    Real eta = MaxScaled(r_);
    if (!std::isfinite(eta)) { fatal("non-finite residual"); }
    if (eta <= target) { relres = eta/scale; return it; }
    if (it >= maxit_) { break; }
    Real rz = Dot(r_, z_);
    while (eta > target && it < maxit_) {
      MatVec(p_, ap_, dt);
      const Real pap = Dot(p_, ap_);
      if (!std::isfinite(pap)) { fatal("non-finite A p"); }
      if (!(pap > 0.0)) { break; }   // round-off breakdown at convergence: restart
      const Real alpha = rz/pap;
      par_for("imp_xr", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        x(m,0,k,j,i) += alpha*p(m,0,k,j,i);
        r(m,0,k,j,i) -= alpha*ap(m,0,k,j,i);
      });
      Precondition();
      const Real rz_new = Dot(r_, z_);
      const Real beta = rz_new/rz;
      rz = rz_new;
      par_for("imp_p", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        p(m,0,k,j,i) = z(m,0,k,j,i) + beta*p(m,0,k,j,i);
      });
      eta = MaxScaled(r_);
      if (!std::isfinite(eta)) { fatal("non-finite residual"); }
      ++it;
    }
  }
  // true residual of the final x
  MatVec(x_, ap_, dt);
  par_for("imp_rt", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    r(m,0,k,j,i) = b(m,0,k,j,i) - ap(m,0,k,j,i);
  });
  relres = MaxScaled(r_)/scale;
  return it;
}

//----------------------------------------------------------------------------------------
//! \fn Step
//! \brief One backward-Euler step of the evolved component of `u` over dt.

void ImplicitDiffusionSolver::Linearise(ParabolicOperator &op, DvceArray5D<Real> u) {
  op.ApplyBoundary(u);
  if (!op.ImplicitLinearisation(u, kface_, bc_, ivar_)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "operator has no implicit linearisation (#330)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // the M-matrix, SPD and max-norm arguments need every K_f finite and >= 0 (a negative
  // upwind weight, for example, breaks them): count the violations over all faces
  // (the views are zero-initialised, so faces the operator does not fill count as 0)
  int bad = 0;
  const Real fin = std::numeric_limits<Real>::max();
  const int ndir = pmy_pack->pmesh->three_d ? 3 : (pmy_pack->pmesh->multi_d ? 2 : 1);
  for (int dir = 0; dir < ndir; ++dir) {
    const DvceArray5D<Real> &k = (dir == 0) ? kface_.x1f
                                 : ((dir == 1) ? kface_.x2f : kface_.x3f);
    const int64_t n = static_cast<int64_t>(k.size());
    const Real *ptr = k.data();
    int c = 0;
    Kokkos::parallel_reduce("imp_kchk",
    Kokkos::RangePolicy<DevExeSpace, Kokkos::IndexType<int64_t>>(0, n),
    KOKKOS_LAMBDA(const int64_t &q, int &cc) {
      const Real v = ptr[q];
      if (!(v >= 0.0 && v <= fin)) { ++cc; }
    }, Kokkos::Sum<int>(c));
    bad += c;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (bad > 0) {
    if (global_variable::my_rank == 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "implicit diffusion: " << bad << " face conductances are "
                << "negative or non-finite (need K_f >= 0)" << std::endl;
    }
    std::exit(EXIT_FAILURE);
  }
}

void ImplicitDiffusionSolver::Step(ParabolicOperator &op, DvceArray5D<Real> u, Real dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "implicit diffusion step needs a finite dt > 0, got " << dt
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  bool same = true;
  for (int e = 0; e < 5; ++e) { same = same && (ulag_.extent_int(e) == u.extent_int(e)); }
  if (!same) {
    Kokkos::realloc(ulag_, u.extent_int(0), u.extent_int(1), u.extent_int(2),
                    u.extent_int(3), u.extent_int(4));
  }
  op.ApplyBoundary(u);
  Kokkos::deep_copy(ulag_, u);
  last_iters_ = 0;
  last_relres_ = 0.0;
  last_dpicard_ = 0.0;
  auto x = x_, b = b_, ul = ulag_, z = z_;
  int pass = 0;
  for (pass = 0; pass < npicard_; ++pass) {
    const int iv0 = ivar_;
    if (pass > 0) {   // Picard: re-linearise about the latest iterate (kept in z_)
      par_for("imp_relag", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        ul(m,iv0,k,j,i) = x(m,0,k,j,i);
      });
    }
    Linearise(op, ulag_);
    const int iv = ivar_;
    // b = V u^n/dt - V FluxDiv(F_D): the Dirichlet data enter through the fluxes of the
    // zero vector with inhomogeneous ghosts (2 g at Dirichlet faces, 0 elsewhere)
    Kokkos::deep_copy(x_, 0.0);
    FillGhosts(x_, false);
    Fluxes(x_);
    par_for("imp_un", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      x(m,0,k,j,i) = u(m,iv,k,j,i);
    });
    VolumeDiv(&x_, 1.0/dt, -1.0, b_, true);
    // tolerance scale S = max(max|u^n|, max |g| over the Dirichlet sides) (x_ = u^n here)
    scale_ = MaxAbs(x_);
    if (!std::isfinite(scale_)) { FatalNonFinite("state u^n"); }
    for (int s = 0; s < 6; ++s) {
      if (bc_.dirichlet[s]) { scale_ = std::max(scale_, std::fabs(bc_.value[s])); }
    }
    // initial guess: u^n on the first pass, the previous iterate after
    if (pass > 0) {
      par_for("imp_x0", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        x(m,0,k,j,i) = ul(m,iv,k,j,i);
      });
    }
    Real relres = 0.0;
    const int its = SolvePCG(dt, scale_, relres);
    last_iters_ += its;
    total_iters_ += its;
    last_relres_ = relres;
    if (!(relres <= tol_)) {
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "implicit diffusion PCG did not converge: scaled "
                  << "residual " << relres << " > tol " << tol_ << " after " << its
                  << " iterations (maxit " << maxit_ << "; Gershgorin kappa <= "
                  << kappa_bound_ << "; the round-off floor is ~ eps kappa, so tol must "
                  << "be well above it: raise tol or shorten dt)" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
    if (pass > 0) {   // Picard change against the previous iterate, scaled like tol
      par_for("imp_dpic", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        z(m,0,k,j,i) = x(m,0,k,j,i) - ul(m,iv,k,j,i);
      });
      last_dpicard_ = (last_scale_ > 0.0) ? MaxAbs(z_)/last_scale_ : 0.0;
      if (picard_tol_ > 0.0 && last_dpicard_ <= picard_tol_) { ++pass; break; }
    }
  }
  last_passes_ = pass;
  if (picard_tol_ > 0.0 && npicard_ > 1 && !(last_dpicard_ <= picard_tol_)) {
    if (global_variable::my_rank == 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "implicit diffusion Picard iteration did not converge: "
                << "change " << last_dpicard_ << " > picard_tol " << picard_tol_
                << " after " << npicard_ << " passes" << std::endl;
    }
    std::exit(EXIT_FAILURE);
  }
  // conservative flux-form commit: u^{n+1} = u^n - dt FluxDiv(F(x)), inhomogeneous ghosts
  FillGhosts(x_, false);
  Fluxes(x_);
  VolumeDiv(nullptr, 0.0, 1.0, r_, false);   // r = FluxDiv(F(x))
  auto r = r_;
  const int iv = ivar_;
  par_for("imp_commit", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u(m,iv,k,j,i) -= dt*r(m,0,k,j,i);
  });
  op.PostSuperstepProject(u);
}


//----------------------------------------------------------------------------------------
//! \fn Precondition
//! \brief z = M^-1 r: Jacobi (r/diag) or one multigrid V-cycle.

void ImplicitDiffusionSolver::Precondition() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto r = r_, z = z_, d = diag_;
  if (pmg_ == nullptr) {
    par_for("imp_jac", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      z(m,0,k,j,i) = r(m,0,k,j,i)/d(m,0,k,j,i);
    });
    return;
  }
  MGLevel &L = pmg_->Fine();
  const int g1 = L.g1, g2 = L.g2, g3 = L.g3;
  auto lr = L.r, lx = L.x;
  par_for("imp_mgin", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    lr(m, k-ks+g3, j-js+g2, i-is+g1) = r(m,0,k,j,i);
  });
  pmg_->Apply();
  par_for("imp_mgout", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    z(m,0,k,j,i) = lx(m, k-ks+g3, j-js+g2, i-is+g1);
  });
}

//----------------------------------------------------------------------------------------
//! \fn SetupMG
//! \brief Level-0 operator of the multigrid preconditioner from the lagged conductances:
//! a_f = K_f A_f (the coefficient of the face in V FluxDiv, so the same matrix as MatVec;
//! zero on physical faces), mb = 2 a_f on Dirichlet faces, mv = V/dt.

void ImplicitDiffusionSolver::SetupMG(Real dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto bcs = pmy_pack->pmb->mb_bcs;
  auto &k1 = kface_.x1f, &k2 = kface_.x2f, &k3 = kface_.x3f;
  pmg_->SetSigns(bc_.dirichlet);
  MGLevel &L = pmg_->Fine();
  auto mv = L.mv, mb = L.mb, a1 = L.a1, a2 = L.a2, a3 = L.a3;
  const bool d0 = bc_.dirichlet[0], d1 = bc_.dirichlet[1], d2 = bc_.dirichlet[2];
  const bool d3 = bc_.dirichlet[3], d4 = bc_.dirichlet[4], d5 = bc_.dirichlet[5];
  const Real idt = 1.0/dt;
  const bool cyl = (csys == CoordSystem::cylindrical);
  // x1 faces i = 0..nx1 (face i lies at the left of active cell i)
  par_for("imp_mga1", DevExeSpace(), 0, nmb1, 0, nx3-1, 0, nx2-1, 0, nx1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real dx2 = x2on ? size.d_view(m).dx2 : 1.0;
    const Real dx3 = x3on ? size.d_view(m).dx3 : 1.0;
    Real area = dx2*dx3;
    if (cyl) {
      area *= LeftEdgeX(i, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    }
    Real a = k1(m,0,k+ks,j+js,i+is)*area;
    if ((i == 0 && PhysicalSide(bcs.d_view(m,0))) ||
        (i == nx1 && PhysicalSide(bcs.d_view(m,1)))) { a = 0.0; }
    a1(m,k,j,i) = a;
  });
  if (x2on) {
    par_for("imp_mga2", DevExeSpace(), 0, nmb1, 0, nx3-1, 0, nx2, 0, nx1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real dx3 = x3on ? size.d_view(m).dx3 : 1.0;
      Real area = size.d_view(m).dx1*dx3;
      if (cyl) {
        const Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
        const Real rm = LeftEdgeX(i, nx1, x1min, x1max);
        const Real rp = LeftEdgeX(i+1, nx1, x1min, x1max);
        area = 0.5*(rp*rp - rm*rm)*dx3/CellCenterX(i, nx1, x1min, x1max);
      }
      Real a = k2(m,0,k+ks,j+js,i+is)*area;
      if ((j == 0 && PhysicalSide(bcs.d_view(m,2))) ||
          (j == nx2 && PhysicalSide(bcs.d_view(m,3)))) { a = 0.0; }
      a2(m,k,j,i) = a;
    });
  }
  if (x3on) {
    par_for("imp_mga3", DevExeSpace(), 0, nmb1, 0, nx3, 0, nx2-1, 0, nx1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real dx2 = x2on ? size.d_view(m).dx2 : 1.0;
      Real area = size.d_view(m).dx1*dx2;
      if (cyl) {
        const Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
        const Real rm = LeftEdgeX(i, nx1, x1min, x1max);
        const Real rp = LeftEdgeX(i+1, nx1, x1min, x1max);
        area = 0.5*(rp*rp - rm*rm)*dx2;
      }
      Real a = k3(m,0,k+ks,j+js,i+is)*area;
      if ((k == 0 && PhysicalSide(bcs.d_view(m,4))) ||
          (k == nx3 && PhysicalSide(bcs.d_view(m,5)))) { a = 0.0; }
      a3(m,k,j,i) = a;
    });
  }
  // mass term and Dirichlet boundary terms (2 K A on a Dirichlet face)
  par_for("imp_mgm", DevExeSpace(), 0, nmb1, 0, nx3-1, 0, nx2-1, 0, nx1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real dx1 = size.d_view(m).dx1;
    const Real dx2 = x2on ? size.d_view(m).dx2 : 1.0;
    const Real dx3 = x3on ? size.d_view(m).dx3 : 1.0;
    const Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
    const Real rm = cyl ? LeftEdgeX(i, nx1, x1min, x1max) : 0.0;
    const Real rp = cyl ? LeftEdgeX(i+1, nx1, x1min, x1max) : 0.0;
    mv(m,k,j,i) = CellVolume(csys, dx1, dx2, dx3, rm, rp)*idt;
    Real b = 0.0;
    const int K = k+ks, J = j+js, I = i+is;
    if (i == 0 && d0 && PhysicalSide(bcs.d_view(m,0))) {
      b += 2.0*k1(m,0,K,J,I)*dx2*dx3*(cyl ? rm : 1.0);
    }
    if (i == nx1-1 && d1 && PhysicalSide(bcs.d_view(m,1))) {
      b += 2.0*k1(m,0,K,J,I+1)*dx2*dx3*(cyl ? rp : 1.0);
    }
    if (x2on) {
      Real area = dx1*dx3;
      if (cyl) area = 0.5*(rp*rp - rm*rm)*dx3/CellCenterX(i, nx1, x1min, x1max);
      if (j == 0 && d2 && PhysicalSide(bcs.d_view(m,2))) b += 2.0*k2(m,0,K,J,I)*area;
      if (j == nx2-1 && d3 && PhysicalSide(bcs.d_view(m,3))) {
        b += 2.0*k2(m,0,K,J+1,I)*area;
      }
    }
    if (x3on) {
      Real area = cyl ? 0.5*(rp*rp - rm*rm)*dx2 : dx1*dx2;
      if (k == 0 && d4 && PhysicalSide(bcs.d_view(m,4))) b += 2.0*k3(m,0,K,J,I)*area;
      if (k == nx3-1 && d5 && PhysicalSide(bcs.d_view(m,5))) {
        b += 2.0*k3(m,0,K+1,J,I)*area;
      }
    }
    mb(m,k,j,i) = b;
  });
  pmg_->Setup();
}

}  // namespace parabolic
