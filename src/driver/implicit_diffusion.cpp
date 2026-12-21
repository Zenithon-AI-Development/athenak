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
#include "mesh/mesh_refinement.hpp"
#include "mesh/nghbr_index.hpp"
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
//! object (one variable); on SMR/AMR meshes also the flux-correction exchange.

ImplicitDiffusionSolver::ImplicitDiffusionSolver(MeshBlockPack *pp, ParameterInput *pin,
    Real tol, int maxit, int npicard, Real picard_tol, const std::string &precond,
    int mg_nu, const std::string &cf_interp) :
    pmy_pack(pp), tol_(tol), maxit_(maxit), npicard_((npicard < 1) ? 1 : npicard),
    picard_tol_(picard_tol), last_iters_(0), last_relres_(0.0), total_iters_(0), ivar_(0),
    kface_("imp_kface", 1, 1, 1, 1, 1), kpre_("imp_kpre", 1, 1, 1, 1, 1),
    flux_("imp_flux", 1, 1, 1, 1, 1),
    pbval_(nullptr), coarse_("imp_coarse", 1, 1, 1, 1, 1), pbflx_(nullptr),
    pmg_(nullptr), precond_(precond), mg_nu_((mg_nu < 1) ? 1 : mg_nu), mesh_gen_(0),
    quad_cf_(pp->pmesh->multilevel &&
             (cf_interp == "quadratic" || cf_interp == "quadratic_unlimited")),
    cf_limit_(cf_interp == "quadratic"), cflim_("imp_cflim", 1, 1, 1, 1, 1) {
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
  tol_eff_ = tol_;
  if (cf_interp != "two_point" && cf_interp != "quadratic" &&
      cf_interp != "quadratic_unlimited") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion coarse/fine closure '" << cf_interp << "' unknown "
              << "(quadratic | quadratic_unlimited | two_point)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pp->pmesh->multilevel && pp->pmesh->three_d && !pp->pmesh->rz_d &&
      pp->pcoord->coord_system == CoordSystem::cylindrical) {
    // CorrectFlux restricts x3 fluxes with a plain mean in 3D cylindrical coordinates
    // (flux_correct_cc.cpp), but the four fine x3 sub-faces are annuli of different area:
    // the composite operator would be neither conservative nor (two_point) symmetric
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion on SMR/AMR meshes supports Cartesian and 2D "
              << "cylindrical meshes, not 3D cylindrical (r,phi,z)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (precond != "mg" && precond != "jacobi") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion preconditioner '" << precond << "' unknown "
              << "(jacobi | mg)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // the exchange objects size their buffers by max(nmb_thispack, nmb_maxperrank) and
  // read the neighbour lists at every call, so they survive a regrid (as the physics
  // modules' own do); the per-block arrays and the multigrid hierarchy do not
  pbval_ = new MeshBoundaryValuesCC(pp, pin, false);
  pbval_->InitializeBuffers(1);
  if (pp->pmesh->multilevel) {
    pbflx_ = new MeshBoundaryValuesCC(pp, nullptr, false);
    pbflx_->InitializeBuffers(1);
  }
  Allocate();
}

//----------------------------------------------------------------------------------------
//! \fn ImplicitDiffusionSolver::Allocate
//! \brief (Re)allocate the per-MeshBlock arrays and the multigrid hierarchy for the
//! current mesh; called by the constructor and, on an AMR mesh, by Linearise when the
//! mesh has been regridded since (MeshRefinement::mesh_generation changed).

void ImplicitDiffusionSolver::Allocate() {
  auto *pmr = pmy_pack->pmesh->pmr;
  mesh_gen_ = (pmr != nullptr) ? pmr->mesh_generation : 0;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int nmb = pmy_pack->nmb_thispack;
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
  if (quad_cf_) {
    kpre_ = DvceFaceFld5D<Real>("imp_kpre", nmb, 1, n3, n2, n1);
    Kokkos::realloc(rh_, nmb, 1, n3, n2, n1);
    Kokkos::realloc(cflim_, nmb, 1, n3, n2, n1);
    Kokkos::deep_copy(cflim_, 1.0);   // until the first Linearise: unlimited
    Kokkos::realloc(s_, nmb, 1, n3, n2, n1);
    Kokkos::realloc(t_, nmb, 1, n3, n2, n1);
    Kokkos::realloc(sh_, nmb, 1, n3, n2, n1);
  } else {
    kpre_ = kface_;
  }
  if (pmy_pack->pmesh->multilevel) {
    // composite (SMR/AMR) operator, #330 stage 3: the coarse copy that the exchange
    // sends to coarser neighbours (and receives from them)
    const int c1 = indcs.cnx1 + 2*indcs.ng;
    const int c2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*indcs.ng) : 1;
    const int c3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*indcs.ng) : 1;
    Kokkos::realloc(coarse_, nmb, 1, c3, c2, c1);
  }
  if (pmg_ != nullptr) { delete pmg_; pmg_ = nullptr; }
  if (precond_ == "mg") { pmg_ = new ImplicitMG(pmy_pack, mg_nu_); }
}

ImplicitDiffusionSolver::~ImplicitDiffusionSolver() {
  if (pbval_ != nullptr) { delete pbval_; }
  if (pbflx_ != nullptr) { delete pbflx_; }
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
  if (!pmy_pack->pmesh->multilevel) {
    pbval_->SyncParabolicGhosts(v, coarse_);   // uniform mesh: a plain exchange
    return;
  }
  // composite mesh: the exchange of SyncParabolicGhosts without its limited linear
  // prolongation; the fine ghosts at a coarser neighbour are filled by injection instead
  // (the coarse parent cell's value), which with the flux correction in Fluxes and the
  // distance factor in Linearise makes the composite operator symmetric and conservative
  pmy_pack->pmesh->pmr->RestrictCC(v, coarse_);
  pbval_->InitRecv(1);
  pbval_->PackAndSendCC(v, coarse_);
  while (pbval_->RecvAndUnpackCC(v, coarse_) == TaskStatus::incomplete) {}
  pbval_->ClearRecv();
  pbval_->ClearSend();
  if (quad_cf_) {
    // coarse copies of the same-level neighbours' cells next to this block, so the
    // tangential stencil can read them (as SyncParabolicGhosts before ProlongateCC)
    pbval_->FillCoarseInBndryCC(v, coarse_);
    QuadraticCoarseGhosts(v, cf_mode_);
  } else {
    InjectCoarseGhosts(v);
  }
}

//----------------------------------------------------------------------------------------
//! \fn CompositeConductances
//! \brief Fine/coarse faces of a composite mesh (#330 stage 3).  The operator's K_f uses
//! the block's own cell width as the gradient distance; across a fine/coarse face the
//! fine and coarse centres are (dx_f + dx_c)/2 = 1.5 dx_f apart (2:1 refinement), so the
//! fine side's K_f is scaled by dx_f/(1.5 dx_f) = 2/3: the two-point flux between the
//! fine cell and the coarse cell (the cell-centred local-refinement schemes of Ewing,
//! Lazarov & Vassilevski 1991, Math. Comp. 56, 437).  The coarse side's K_f is then
//! replaced by the area-weighted mean of the fine sub-face values (the flux correction
//! applied to K), so the coarse cell's coupling to each fine cell equals the fine cell's
//! to it: the composite matrix is symmetric, and its diagonal (Jacobi, multigrid) is
//! right.

void ImplicitDiffusionSolver::CompositeConductances(DvceFaceFld5D<Real> &kf) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  const bool x2on = pmy_pack->pmesh->multi_d, x3on = pmy_pack->pmesh->three_d;
  // which faces of each block have a coarser neighbour (any sub-slot of the face)
  DvceArray2D<int> crs("imp_crs", nmb, 6);
  auto hc = Kokkos::create_mirror_view(crs);
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  for (int m = 0; m < nmb; ++m) {
    for (int s = 0; s < 6; ++s) {
      hc(m, s) = 0;
      const int dir = s/2, sgn = (s % 2 == 0) ? -1 : 1;
      if ((dir == 1 && !x2on) || (dir == 2 && !x3on)) continue;
      const int base = NeighborIndex(dir == 0 ? sgn : 0, dir == 1 ? sgn : 0,
                                     dir == 2 ? sgn : 0, 0, 0);
      for (int q = 0; q < 4; ++q) {
        const NeighborBlock &nb = nghbr.h_view(m, base + q);
        if (nb.gid >= 0 && nb.lev < mblev.h_view(m)) { hc(m, s) = 1; }
      }
    }
  }
  Kokkos::deep_copy(crs, hc);
  constexpr Real kDist = 2.0/3.0;
  auto &k1 = kf.x1f, &k2 = kf.x2f, &k3 = kf.x3f;
  par_for("imp_cmp1", DevExeSpace(), 0, nmb-1, ks, ke, js, je,
  KOKKOS_LAMBDA(const int m, const int k, const int j) {
    if (crs(m, 0)) { k1(m,0,k,j,is) *= kDist; }
    if (crs(m, 1)) { k1(m,0,k,j,ie+1) *= kDist; }
  });
  if (x2on) {
    par_for("imp_cmp2", DevExeSpace(), 0, nmb-1, ks, ke, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int i) {
      if (crs(m, 2)) { k2(m,0,k,js,i) *= kDist; }
      if (crs(m, 3)) { k2(m,0,k,je+1,i) *= kDist; }
    });
  }
  if (x3on) {
    par_for("imp_cmp3", DevExeSpace(), 0, nmb-1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int j, const int i) {
      if (crs(m, 4)) { k3(m,0,ks,j,i) *= kDist; }
      if (crs(m, 5)) { k3(m,0,ke+1,j,i) *= kDist; }
    });
  }
  pbflx_->CorrectFlux(kf);
}

//----------------------------------------------------------------------------------------
//! \fn InjectCoarseGhosts
//! \brief Fine ghosts next to a coarser neighbour = the coarse cell containing them (the
//! coarse data the exchange left in coarse_), over the buffers' prolongation ranges.

void ImplicitDiffusionSolver::InjectCoarseGhosts(DvceArray5D<Real> &v) {
  const int nmb = pmy_pack->nmb_thispack;
  const int nnghbr = pmy_pack->pmb->nnghbr;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &rbuf = pbval_->recvbuf;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int cis = indcs.cis, cjs = indcs.cjs, cks = indcs.cks;
  const int cie = indcs.cie, cje = indcs.cje, cke = indcs.cke;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const bool multi_d = pmy_pack->pmesh->multi_d, three_d = pmy_pack->pmesh->three_d;
  auto ca = coarse_;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmb*nnghbr, Kokkos::AUTO);
  Kokkos::parallel_for("imp_inject", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = tmember.league_rank()/nnghbr;
    const int n = tmember.league_rank() - m*nnghbr;
    if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev < mblev.d_view(m))) {
      const int il = rbuf[n].iprol[0].bis, iu = rbuf[n].iprol[0].bie;
      const int jl = rbuf[n].iprol[0].bjs, ju = rbuf[n].iprol[0].bje;
      const int kl = rbuf[n].iprol[0].bks, ku = rbuf[n].iprol[0].bke;
      const int ni = iu - il + 1, nj = ju - jl + 1, nk = ku - kl + 1;
      const int nji = nj*ni;
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nk*nji),
                           [&](const int idx) {
        const int k = idx/nji + kl;
        const int j = (idx - (k - kl)*nji)/ni + jl;
        const int i = idx - (k - kl)*nji - (j - jl)*ni + il;
        // face ghosts only (one coordinate outside the coarse interior): the operator
        // never reads edge/corner ghosts, whose coarse values are not filled here
        const int nout = ((i < cis || i > cie) ? 1 : 0)
                       + ((multi_d && (j < cjs || j > cje)) ? 1 : 0)
                       + ((three_d && (k < cks || k > cke)) ? 1 : 0);
        if (nout != 1) return;
        const int fi = (i - cis)*2 + is;
        const int fj = multi_d ? ((j - cjs)*2 + js) : j;
        const int fk = three_d ? ((k - cks)*2 + ks) : k;
        const Real c = ca(m,0,k,j,i);
        for (int dk = 0; dk <= (three_d ? 1 : 0); ++dk) {
          for (int dj = 0; dj <= (multi_d ? 1 : 0); ++dj) {
            v(m,0,fk+dk,fj+dj,fi) = c;
            v(m,0,fk+dk,fj+dj,fi+1) = c;
          }
        }
      });
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn QuadraticCoarseGhosts
//! \brief Second-order coarse/fine closure (cf_interp = quadratic): the first fine ghost
//! layer next to a coarser face neighbour is the quadratic interpolant of
//!  (1) the coarse values, interpolated tangentially (quadratic, tensor product in 3D)
//!      to the ghost's tangential position on the line of coarse cell centres, and
//!  (2) the two fine cells inside the block on the same normal line,
//! evaluated at the ghost centre: with the interface at 0 and the fine width as unit, the
//! nodes are -3/2, -1/2 (fine) and +1 (coarse centre) and the ghost is at +1/2, so
//! g = (8/15) c + (2/3) f1 - (1/5) f2 (Lagrange).  This is the coarse/fine interpolation
//! of Martin & Cartwright 1996 (LBNL-38800, "Solving Poisson's equation using adaptive
//! mesh refinement") and Johansen & Colella 1998 (J. Comput. Phys. 147, 60, sec. 3):
//! O(h^3) ghosts, an O(h) truncation error on the interface cells, and second-order
//! solutions.  The coarse cell's flux through the face is the sum of the fine fluxes
//! (Fluxes: CorrectFlux), so the operator is conservative; it is not symmetric and not
//! an M-matrix (negative weights), so the step uses BiCGStab and the maximum principle
//! is not guaranteed at the interface.  Next to a physical boundary in a tangential
//! direction the 3-point stencil is shifted inwards (one-sided quadratic), so no
//! coarse physical ghost is read.  Needs coarse_ filled by RestrictCC, the exchange and
//! FillCoarseInBndryCC.
//!
//! Limiter (cf_interp = quadratic; quadratic_unlimited skips it): the -1/5 weight lets a
//! steep front put the quadratic ghost far outside its data (f2 hot, f1 and c cold give
//! g ~ -e_hot/5, a negative E after the step), and the negative tangential weights let a
//! hot coarse neighbour drain a cold coarse cell along the interface.  So a ghost is
//! marked in cflim_ to take the two-point value g = (2/3) c + (1/3) f1 (c the coarse
//! cell itself) if its quadratic value lies outside [min, max] of the values it is built
//! from (f1, f2 and the coarse nodes), beyond a round-off allowance, or if one of those
//! values is negative.  mode 1 (MarkLimitedGhosts, in Linearise) sets the marks on the
//! lagged state; mode 2 (TightenLimitedGhosts, after each solve) applies the same test to
//! the solution and only switches ghosts to two-point, and Step re-solves until no ghost
//! switches.  With the unscaled K the two-point value gives exactly the flux of
//! cf_interp = two_point, an M-matrix row with positive weights.  The range test is the
//! min/max (no new extremum) limiter of Barth & Jespersen 1989 (AIAA 89-0366), applied
//! to the coarse/fine interpolation as a limited prolongation is in Berger & Colella 1989
//! (J. Comput. Phys. 82, 64).  The marks are fixed within each solve, so the operator is
//! linear (Krylov) and conservative; smooth data keep the quadratic ghost.  At the
//! committed solution every quadratic ghost is non-negative, within its data range (to
//! round-off and tol S) and built from non-negative values, unless the re-solve cap was
//! reached (warned once, counted); this is not a proof of E >= 0 (the matrix is still
//! not an M-matrix), so the operator's floor stays as the backstop, with its energy
//! accounted.  In later Picard passes the marks only tighten.  The marks are tested on a
//! solver iterate, so a ghost at the threshold can switch on one decomposition and not
//! on another: the fields then differ by that switch, not by round-off.

void ImplicitDiffusionSolver::QuadraticCoarseGhosts(DvceArray5D<Real> &v, int mode) {
  const int nmb = pmy_pack->nmb_thispack;
  const int nnghbr = pmy_pack->pmb->nnghbr;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &rbuf = pbval_->recvbuf;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int cs[3] = {indcs.cis, indcs.cjs, indcs.cks};
  const int ce[3] = {indcs.cie, indcs.cje, indcs.cke};
  const int fs[3] = {indcs.is, indcs.js, indcs.ks};
  const int fe[3] = {indcs.ie, indcs.je, indcs.ke};
  const int cs0 = cs[0], cs1 = cs[1], cs2 = cs[2], ce0 = ce[0], ce1 = ce[1], ce2 = ce[2];
  const int fs0 = fs[0], fs1 = fs[1], fs2 = fs[2], fe0 = fe[0], fe1 = fe[1], fe2 = fe[2];
  const bool on[3] = {true, pmy_pack->pmesh->multi_d, pmy_pack->pmesh->three_d};
  const bool on1 = on[1], on2 = on[2];
  auto bcs = pmy_pack->pmb->mb_bcs;
  auto ca = coarse_;
  auto lim = cflim_;
  const bool limit = cf_limit_;
  // allowance of the range test: the ghost is a weighted sum of at most 11 values with
  // sum |w| < 4, so its rounding error is below 16 eps max|value| (the inner-product
  // bound, Higham 2002, sec. 3.1, with margin); and the tested field is a solver
  // iterate, whose residual is below tol S W per cell, i.e. an error below
  // ||A^-1 W|| tol S (measured ~1, operator battery), so an excess below tol S is solver
  // noise, not an overshoot (never below 0: see the lower end)
  const Real rtol = 16.0*std::numeric_limits<Real>::epsilon();
  const Real anoise = cf_noise_;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmb*nnghbr, Kokkos::AUTO);
  Kokkos::parallel_for("imp_quadcf", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = tmember.league_rank()/nnghbr;
    const int n = tmember.league_rank() - m*nnghbr;
    if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev < mblev.d_view(m))) {
      const int il = rbuf[n].iprol[0].bis, iu = rbuf[n].iprol[0].bie;
      const int jl = rbuf[n].iprol[0].bjs, ju = rbuf[n].iprol[0].bje;
      const int kl = rbuf[n].iprol[0].bks, ku = rbuf[n].iprol[0].bke;
      const int ni = iu - il + 1, nj = ju - jl + 1, nk = ku - kl + 1;
      const int nji = nj*ni;
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nk*nji),
                           [&](const int idx) {
        const int k = idx/nji + kl;
        const int j = (idx - (k - kl)*nji)/ni + jl;
        const int i = idx - (k - kl)*nji - (j - jl)*ni + il;
        const int c[3] = {i, j, k};
        const int lcs[3] = {cs0, cs1, cs2}, lce[3] = {ce0, ce1, ce2};
        const int lfs[3] = {fs0, fs1, fs2}, lfe[3] = {fe0, fe1, fe2};
        const bool lon[3] = {true, on1, on2};
        // a face ghost: exactly one active coordinate outside the coarse interior
        int nout = 0, d = 0, side = 0;
        for (int q = 0; q < 3; ++q) {
          if (!lon[q]) continue;
          if (c[q] < lcs[q]) { ++nout; d = q; side = 0; }
          if (c[q] > lce[q]) { ++nout; d = q; side = 1; }
        }
        if (nout != 1) return;
        // only the coarse layer next to the face (the range may hold a second one)
        if (c[d] != ((side == 0) ? lcs[d] - 1 : lce[d] + 1)) return;
        // tangential directions and their 3-point stencils (base node, weights per child)
        int t[2] = {-1, -1}, nt = 0;
        for (int q = 0; q < 3; ++q) {
          if (q != d && lon[q]) { t[nt++] = q; }
        }
        Real w[2][2][3];   // [tangential dir][child][node]
        int b0[2] = {0, 0};
        for (int a = 0; a < nt; ++a) {
          const int q = t[a];
          int base = -1;
          if (c[q] + 1 > lce[q] && PhysicalSide(bcs.d_view(m, 2*q+1))) base = -2;
          if (c[q] - 1 < lcs[q] && PhysicalSide(bcs.d_view(m, 2*q))) base = 0;
          b0[a] = base;
          for (int ch = 0; ch < 2; ++ch) {
            const Real x = (ch == 0) ? -0.25 : 0.25;
            const Real x0 = base, x1 = base + 1, x2 = base + 2;
            w[a][ch][0] = (x - x1)*(x - x2)/((x0 - x1)*(x0 - x2));
            w[a][ch][1] = (x - x0)*(x - x2)/((x1 - x0)*(x1 - x2));
            w[a][ch][2] = (x - x0)*(x - x1)/((x2 - x0)*(x2 - x1));
          }
        }
        // fine normal indices: first ghost layer, first and second interior cells
        const int gq = (side == 0) ? lfs[d] - 1 : lfe[d] + 1;
        const int f1q = (side == 0) ? lfs[d] : lfe[d];
        const int f2q = (side == 0) ? lfs[d] + 1 : lfe[d] - 1;
        const int nch0 = (nt > 0) ? 2 : 1, nch1 = (nt > 1) ? 2 : 1;
        for (int c0 = 0; c0 < nch0; ++c0) {
          for (int c1 = 0; c1 < nch1; ++c1) {
            // coarse tangential interpolant on the coarse-centre line, and the range
            // of the coarse nodes (limiter)
            Real ct = 0.0, mn = ca(m,0,c[2],c[1],c[0]), mx = mn;
            const int na = (nt > 0) ? 3 : 1, nb = (nt > 1) ? 3 : 1;
            for (int p0 = 0; p0 < na; ++p0) {
              for (int p1 = 0; p1 < nb; ++p1) {
                int cc[3] = {c[0], c[1], c[2]};
                Real ww = 1.0;
                if (nt > 0) { cc[t[0]] += b0[0] + p0; ww *= w[0][c0][p0]; }
                if (nt > 1) { cc[t[1]] += b0[1] + p1; ww *= w[1][c1][p1]; }
                const Real cv = ca(m,0,cc[2],cc[1],cc[0]);
                ct += ww*cv;
                mn = Kokkos::fmin(mn, cv);
                mx = Kokkos::fmax(mx, cv);
              }
            }
            // fine indices of this child on the normal line
            int f[3];
            for (int q = 0; q < 3; ++q) {
              f[q] = lon[q] ? ((c[q] - lcs[q])*2 + lfs[q]) : c[q];
            }
            if (nt > 0) { f[t[0]] += c0; }
            if (nt > 1) { f[t[1]] += c1; }
            int g[3] = {f[0], f[1], f[2]}, a1[3] = {f[0], f[1], f[2]};
            int a2[3] = {f[0], f[1], f[2]};
            g[d] = gq; a1[d] = f1q; a2[d] = f2q;
            const Real vf1 = v(m,0,a1[2],a1[1],a1[0]), vf2 = v(m,0,a2[2],a2[1],a2[0]);
            const Real gquad = (8.0/15.0)*ct + (2.0/3.0)*vf1 - 0.2*vf2;
            Real use = 1.0;
            if (limit) {
              use = (mode == 1) ? 1.0 : lim(m,0,g[2],g[1],g[0]);
              if (mode > 0 && use > 0.5) {
                mn = Kokkos::fmin(mn, Kokkos::fmin(vf1, vf2));
                mx = Kokkos::fmax(mx, Kokkos::fmax(vf1, vf2));
                const Real al = rtol*Kokkos::fmax(Kokkos::fabs(mn), Kokkos::fabs(mx))
                                + anoise;
                // out of range, or built from a negative value (a negative cell at
                // the solution: there the two-point rows, an M-matrix, restore E >= 0)
                // the lower end is never below 0: the allowance must not admit a
                // negative ghost next to cold cells (E_cold < tol S)
                use = (gquad >= Kokkos::fmax(mn - al, 0.0) && gquad <= mx + al &&
                       mn >= 0.0) ? 1.0 : 0.0;
              }
              if (mode > 0) { lim(m,0,g[2],g[1],g[0]) = use; }
            }
            v(m,0,g[2],g[1],g[0]) = (use > 0.5) ? gquad
                : (2.0/3.0)*ca(m,0,c[2],c[1],c[0]) + (1.0/3.0)*vf1;
          }
        }
      });
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn MarkLimitedGhosts
//! \brief Limiter marks of the quadratic closure (QuadraticCoarseGhosts) for this step,
//! from the lagged state u (its evolved component): the field is copied into x_ (free
//! until Step's right-hand side) and its ghosts filled in decide mode.  Counts the fine
//! ghosts at coarser faces and those that take the two-point value (all ranks).

void ImplicitDiffusionSolver::MarkLimitedGhosts(const DvceArray5D<Real> &u) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int iv = ivar_;
  auto x = x_, ua = u;
  par_for("imp_cflim_cp", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    x(m,0,k,j,i) = ua(m,iv,k,j,i);
  });
  cf_noise_ = tol_*MaxAbs(x_);   // tol_, not tol_eff_: set before this pass's Diagonal
  if (cf_keep_) {
    // a later Picard pass: the marks of this step only tighten (no ghost returns to
    // quadratic within the step), so the passes cannot alternate between mark sets
    const int64_t before = CountSwitched();
    cf_mode_ = 2;
    FillGhosts(x_, false);
    cf_mode_ = 0;
    cf_switched_ += CountSwitched() - before;
    return;
  }
  Kokkos::deep_copy(cflim_, -1.0);
  cf_mode_ = 1;
  FillGhosts(x_, false);
  cf_mode_ = 0;
  const Real *ptr = cflim_.data();
  const int64_t n = static_cast<int64_t>(cflim_.size());
  int64_t cnt[2] = {0, 0};
  Kokkos::parallel_reduce("imp_cflim_cnt",
  Kokkos::RangePolicy<DevExeSpace, Kokkos::IndexType<int64_t>>(0, n),
  KOKKOS_LAMBDA(const int64_t &q, int64_t &ng, int64_t &ns) {
    if (ptr[q] >= 0.0) { ++ng; }
    if (ptr[q] == 0.0) { ++ns; }
  }, Kokkos::Sum<int64_t>(cnt[0]), Kokkos::Sum<int64_t>(cnt[1]));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, cnt, 2, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  cf_ghosts_ += cnt[0];
  cf_switched_ += cnt[1];
}

//----------------------------------------------------------------------------------------
//! \fn CountSwitched / TightenLimitedGhosts
//! \brief Ghosts marked two-point (all ranks); tighten the marks on the solution x_ and
//! return how many ghosts switched (0: every quadratic ghost is within its data range at
//! the solution, so the step is consistent with the limiter).

int64_t ImplicitDiffusionSolver::CountSwitched() {
  const Real *ptr = cflim_.data();
  const int64_t n = static_cast<int64_t>(cflim_.size());
  int64_t ns = 0;
  Kokkos::parallel_reduce("imp_cflim_sw",
  Kokkos::RangePolicy<DevExeSpace, Kokkos::IndexType<int64_t>>(0, n),
  KOKKOS_LAMBDA(const int64_t &q, int64_t &c) {
    if (ptr[q] == 0.0) { ++c; }
  }, Kokkos::Sum<int64_t>(ns));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &ns, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  return ns;
}

int64_t ImplicitDiffusionSolver::TightenLimitedGhosts() {
  const int64_t before = CountSwitched();
  cf_noise_ = tol_eff_*scale_;   // after this solve's Diagonal: the level it reached
  cf_mode_ = 2;
  FillGhosts(x_, false);
  cf_mode_ = 0;
  const int64_t flips = CountSwitched() - before;
  cf_switched_ += flips;
  return flips;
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
  // composite mesh: the coarse face flux becomes the area-weighted sum of the fine
  // sub-face fluxes (conservation across levels; with the fine-side conductances it also
  // makes the coarse row the transpose of the fine rows)
  if (pmy_pack->pmesh->multilevel) { pbflx_->CorrectFlux(flux_); }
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
  auto &k1 = kpre_.x1f, &k2 = kpre_.x2f, &k3 = kpre_.x3f;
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
  // Gershgorin bound on the condition number (Golub & Van Loan 2013, thm 7.2.1) of the
  // symmetric M-matrix (A itself, or with cf_interp = quadratic the two_point matrix the
  // preconditioner is built from): every off-diagonal row sum is <= diag - V/dt, so
  // lambda_max <= max(2 diag - V/dt) and lambda_min >= min(V/dt).
  const int nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  Real lmax = 0.0, lmin = std::numeric_limits<Real>::max(), krow = 0.0;
  const Real big = std::numeric_limits<Real>::infinity();
  const Real fin = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce("imp_gersh", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &mx, Real &mn, Real &kr) {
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
    const Real q = hi/vv;   // row Gershgorin bound of W^-1 A (+inf if not finite)
    kr = (q > kr || !(q <= fin)) ? ((q <= fin) ? q : big) : kr;
  }, Kokkos::Max<Real>(lmax), Kokkos::Min<Real>(lmin), Kokkos::Max<Real>(krow));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &lmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &lmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &krow, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  kappa_bound_ = lmax/lmin;
  kappa_row_ = krow;
  // tolerance policy (#330 stage 4): the stopping test is on the true residual of the
  // scaled system W^-1 A x = W^-1 b.  Computed in floating point, its error in row i is
  // at most gamma_{n+1} (|W^-1 b|_i + (|W^-1 A| |x|)_i) (Higham 2002, sec. 3.5; n <= 15
  // stencil terms, u = eps/2, so gamma_16 <= 8.1 eps).  With b = A x* both terms are at
  // most kappa_row S, kappa_row = max_i (2 d_i/W_i - 1) the row Gershgorin bound of
  // W^-1 A, so the residual cannot be resolved below 2 gamma_16 kappa_row S, about
  // 16 eps kappa_row S; a stopping tolerance below that level is not reachable and the
  // solve stalls (measured: the B1 first step stalls at tol 1e-8 when kappa_row is
  // 1.3e6).  The tolerance in force is therefore raised to kFloor eps (kappa_row + 1)
  // with kFloor = 64: the 16 eps rounding level times a safety factor 4.  The factor 4
  // is a heuristic margin (the iterates' own rounding and the recursive/true residual
  // gap, Greenbaum 1997, SIAM J. Matrix Anal. Appl. 18, 535, are not bounded by a
  // constant), chosen once and not tuned to a test.  On a composite mesh with the
  // quadratic closure, d comes from the two-point preconditioner rows (kpre_), so there
  // kappa_row bounds the preconditioner matrix and is an approximation for the operator.
  // Counted and reported (tol_raised).
  constexpr Real kFloor = 64.0;
  const Real floor = kFloor*std::numeric_limits<Real>::epsilon()*(kappa_row_ + 1.0);
  tol_eff_ = std::max(tol_, floor);
  step_tol_eff_ = std::max(step_tol_eff_, tol_eff_);
  if (tol_eff_ > tol_) {
    ++tol_raised_;
    max_tol_eff_ = std::max(max_tol_eff_, tol_eff_);
  }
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
  const Real target = tol_eff_*scale;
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
//! \fn SolveBiCGStab
//! \brief Right-preconditioned BiCGStab (van der Vorst 1992, SIAM J. Sci. Stat. Comput.
//! 13, 631; Saad 2003, Iterative Methods for Sparse Linear Systems, alg. 7.7 with right
//! preconditioning) for the non-symmetric composite operator of cf_interp = quadratic.
//! The preconditioner M^-1 is the one PCG uses (Jacobi or the multigrid V-cycle), built
//! from the symmetric two-point composite matrix, a close approximation of A.  The
//! stopping test is PCG's: the scaled max norm max_i |r_i|/W_i <= tol S of the TRUE
//! residual: every exit of the recurrence (converged, or a near-breakdown) restarts from
//! r = b - A x with a fresh shadow residual, and only that r ends the solve.  Unlike the
//! M-matrix case, |x - x*| <= max|r|/W is not proven for this operator (Varah's bound
//! needs diagonal dominance), so tol is a residual
//! tolerance here.

int ImplicitDiffusionSolver::SolveBiCGStab(Real dt, Real scale, Real &relres,
                                           bool setup) {
  constexpr int kRestart = 20;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto x = x_, r = r_, rh = rh_, p = p_, ph = z_, v = ap_, s = s_, sh = sh_, t = t_;
  auto b = b_;
  auto fatal = [&](const char *what) {
    if (global_variable::my_rank == 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "implicit diffusion solve: " << what << std::endl;
    }
    std::exit(EXIT_FAILURE);
  };
  if (setup) {
    Diagonal(dt);
    if (!std::isfinite(kappa_bound_)) { fatal("non-finite conductance or volume"); }
    if (pmg_ != nullptr) { SetupMG(dt); }
  }
  const Real bmax = MaxScaled(b_);
  if (!std::isfinite(bmax)) { fatal("non-finite right-hand side (state or BC data)"); }
  if (!(scale >= 0.0) || !std::isfinite(scale)) { fatal("tolerance scale S"); }
  last_scale_ = scale;
  if (bmax == 0.0) {
    Kokkos::deep_copy(x_, 0.0);
    relres = 0.0;
    return 0;
  }
  const Real target = tol_eff_*scale;
  int it = 0;
  for (int restart = 0; restart <= kRestart; ++restart) {
    MatVec(x_, v, dt);
    par_for("imp_b_r0", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      r(m,0,k,j,i) = b(m,0,k,j,i) - v(m,0,k,j,i);
      rh(m,0,k,j,i) = r(m,0,k,j,i);
      p(m,0,k,j,i) = 0.0;
      v(m,0,k,j,i) = 0.0;
    });
    Real eta = MaxScaled(r_);
    if (!std::isfinite(eta)) { fatal("non-finite residual"); }
    if (eta <= target) { relres = eta/scale; return it; }
    if (it >= maxit_) { break; }
    Real rho = 1.0, alpha = 1.0, omega = 1.0;
    // near-breakdown test: an inner product below 64 eps of its Cauchy-Schwarz scale
    // |u||v| is round-off noise (Higham 2002, sec. 3.1), so the recurrence is restarted
    const Real brk = 64.0*std::numeric_limits<Real>::epsilon();
    const Real rhn = std::sqrt(Dot(rh_, rh_));
    while (eta > target && it < maxit_) {
      const Real rho1 = Dot(rh_, r_);
      if (!std::isfinite(rho1)) { fatal("non-finite BiCGStab inner product"); }
      if (std::fabs(rho1) <= brk*rhn*std::sqrt(Dot(r_, r_)) || omega == 0.0) break;
      const Real beta = (rho1/rho)*(alpha/omega);
      rho = rho1;
      const Real om = omega;
      par_for("imp_b_p", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        p(m,0,k,j,i) = r(m,0,k,j,i) + beta*(p(m,0,k,j,i) - om*v(m,0,k,j,i));
      });
      Precondition(p_, z_);                 // ph = M^-1 p
      MatVec(z_, v, dt);                    // v = A ph
      const Real rhv = Dot(rh_, ap_);
      if (!std::isfinite(rhv)) { fatal("non-finite A p"); }
      if (std::fabs(rhv) <= brk*rhn*std::sqrt(Dot(ap_, ap_))) break;
      alpha = rho/rhv;
      const Real al = alpha;
      par_for("imp_b_s", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        s(m,0,k,j,i) = r(m,0,k,j,i) - al*v(m,0,k,j,i);
      });
      ++it;
      if (MaxScaled(s_) <= target) {        // converged at the half step
        par_for("imp_b_xh", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
          x(m,0,k,j,i) += al*ph(m,0,k,j,i);
          r(m,0,k,j,i) = s(m,0,k,j,i);
        });
        break;
      }
      Precondition(s_, sh_);                // sh = M^-1 s
      MatVec(sh_, t_, dt);                  // t = A sh
      const Real tt = Dot(t_, t_);
      if (!std::isfinite(tt)) { fatal("non-finite A s"); }
      if (tt == 0.0) {   // A sh = 0, so s = 0: keep the half step, then restart
        par_for("imp_b_xt", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
          x(m,0,k,j,i) += al*ph(m,0,k,j,i);
        });
        break;
      }
      omega = Dot(t_, s_)/tt;
      const Real w = omega;
      par_for("imp_b_x", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        x(m,0,k,j,i) += al*ph(m,0,k,j,i) + w*sh(m,0,k,j,i);
        r(m,0,k,j,i) = s(m,0,k,j,i) - w*t(m,0,k,j,i);
      });
      eta = MaxScaled(r_);
      if (!std::isfinite(eta)) { fatal("non-finite residual"); }
    }
    // converged on the recurrence residual (or broke down): the restart's true
    // residual r = b - A x decides; restarting also cures a residual gap
  }
  // true residual of the final x
  MatVec(x_, ap_, dt);
  auto ap = ap_;
  par_for("imp_b_rt", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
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
  auto *pmr = pmy_pack->pmesh->pmr;
  if (pmr != nullptr && pmr->mesh_generation != mesh_gen_) { Allocate(); }
  op.ApplyBoundary(u);
  if (!op.ImplicitLinearisation(u, kface_, bc_, ivar_)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "operator has no implicit linearisation (#330)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmy_pack->pmesh->multilevel) {
    if (quad_cf_) {
      // the operator keeps the operator's K (the quadratic ghost sits one fine width
      // away); the symmetric two-point composite matrix built from a corrected copy is
      // the preconditioner (Jacobi diagonal, multigrid levels)
      Kokkos::deep_copy(kpre_.x1f, kface_.x1f);
      Kokkos::deep_copy(kpre_.x2f, kface_.x2f);
      Kokkos::deep_copy(kpre_.x3f, kface_.x3f);
      CompositeConductances(kpre_);
      if (cf_limit_) { MarkLimitedGhosts(u); }
    } else {
      CompositeConductances(kface_);
    }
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

bool ImplicitDiffusionSolver::Step(ParabolicOperator &op, DvceArray5D<Real> u, Real dt) {
  // a regrid since the last step: rebuild before any view below is captured
  auto *pmr = pmy_pack->pmesh->pmr;
  if (pmr != nullptr && pmr->mesh_generation != mesh_gen_) { Allocate(); }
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
  // the solver counters of an attempt that soft-fails are restored (it is redone as two
  // dt/2 steps); total_iters_ keeps counting, as it measures the work done
  saved_tol_raised_ = tol_raised_;
  saved_max_tol_eff_ = max_tol_eff_;
  saved_cf_resolves_ = cf_resolves_;
  saved_cf_unsettled_ = cf_unsettled_;
  step_tol_eff_ = 0.0;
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
    cf_keep_ = (pass > 0);
    Linearise(op, ulag_);
    cf_keep_ = false;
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
    const int its = quad_cf_ ? SolveBiCGStab(dt, scale_, relres)
                             : SolvePCG(dt, scale_, relres);
    last_iters_ += its;
    total_iters_ += its;
    last_relres_ = relres;
    if (!(relres <= tol_eff_)) {
      if (soft_fail_) { RestoreCounters(); return false; }   // caller halves dt
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "implicit diffusion " << (quad_cf_ ? "BiCGStab" : "PCG")
                  << " did not converge: scaled "
                  << "residual " << relres << " > tol " << tol_eff_ << " after " << its
                  << " iterations (maxit " << maxit_ << "; Gershgorin kappa <= "
                  << kappa_bound_ << "; the round-off floor is ~ eps kappa, so tol must "
                  << "be well above it: raise tol or shorten dt)" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
    if (quad_cf_ && cf_limit_) {
      // the marks came from the lagged state; a front that reaches a fine/coarse face
      // within the step can still put a quadratic ghost out of range at the solution:
      // switch those to two-point and re-solve (warm start; b does not depend on the
      // marks, the coarse/fine ghosts of the zero vector being zero).  Marks only go
      // quadratic -> two-point, so this ends; kTighten bounds the cost, and a step that
      // reaches it is counted (cf_unsettled) and keeps the floor as its backstop.
      constexpr int kTighten = 10;
      int rep = 0;
      for (rep = 0; rep < kTighten; ++rep) {
        if (TightenLimitedGhosts() == 0) break;
        ++cf_resolves_;
        Real rr = 0.0;
        const int its2 = SolveBiCGStab(dt, scale_, rr, false);   // same K, dt
        last_iters_ += its2;
        total_iters_ += its2;
        last_relres_ = rr;
        if (!(rr <= tol_eff_)) {
          if (soft_fail_) { RestoreCounters(); return false; }
          if (global_variable::my_rank == 0) {
            std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                      << std::endl << "implicit diffusion BiCGStab did not "
                      << "converge after the coarse/fine limiter re-solve: scaled "
                      << "residual " << rr
                      << " > tol " << tol_eff_ << std::endl;
          }
          std::exit(EXIT_FAILURE);
        }
      }
      if (rep == kTighten) {
        // the last solve's marks were not re-checked: say so once
        if (cf_unsettled_ == 0 && global_variable::my_rank == 0) {
          std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "implicit diffusion: the coarse/fine limiter did "
                    << "not settle in " << kTighten << " re-solves; this step keeps the "
                    << "last marks (positivity floor as backstop; further cases are "
                    << "counted, not printed)" << std::endl;
        }
        ++cf_unsettled_;
      }
    }
    if (pass > 0) {   // Picard change against the previous iterate, scaled like tol
      par_for("imp_dpic", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        z(m,0,k,j,i) = x(m,0,k,j,i) - ul(m,iv,k,j,i);
      });
      last_dpicard_ = (last_scale_ > 0.0) ? MaxAbs(z_)/last_scale_ : 0.0;
      if (picard_tol_ > 0.0 && last_dpicard_ <= PicardTolerance()) { ++pass; break; }
    }
  }
  last_passes_ = pass;
  if (picard_tol_ > 0.0 && npicard_ > 1 && !(last_dpicard_ <= PicardTolerance())) {
    if (picard_accept_) {
      // every pass is itself a linearly implicit (lagged-K) backward-Euler step, first
      // order and conservative in flux form, so the last pass is a valid step: keep it,
      // and count it (the lagged iteration contracts slowly where the flux limiter
      // saturates; halving dt does not speed it up, measured on MagLIF B1)
      ++picard_unconverged_;
      max_unconverged_dpicard_ = std::max(max_unconverged_dpicard_, last_dpicard_);
    } else {
      // fatal: stop at once (halving dt does not make the lagged iteration converge
      // where the limiter saturates, so the soft-fail/halving path is not used here)
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "implicit diffusion Picard iteration did not converge: "
                  << "change " << last_dpicard_ << " > picard_tol " << PicardTolerance()
                  << " after " << npicard_ << " passes" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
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
  return true;
}


//----------------------------------------------------------------------------------------
//! \fn Precondition
//! \brief z = M^-1 r: Jacobi (r/diag) or one multigrid V-cycle.

void ImplicitDiffusionSolver::Precondition() { Precondition(r_, z_); }

void ImplicitDiffusionSolver::Precondition(const DvceArray5D<Real> &rin,
                                           const DvceArray5D<Real> &zout) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto r = rin, z = zout, d = diag_;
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
  auto &k1 = kpre_.x1f, &k2 = kpre_.x2f, &k3 = kpre_.x3f;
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

//----------------------------------------------------------------------------------------
//! \fn ImplicitSplitStep
//! \brief See implicit_diffusion.hpp.

void ImplicitSplitStep(ImplicitDiffusionSolver &solver, ParabolicOperator &op,
                       DvceArray5D<Real> u, Real dt, int depth) {
  constexpr int kMaxHalvings = 10;   // 1024 substeps
  solver.set_soft_fail(depth < kMaxHalvings);
  const bool ok = solver.Step(op, u, dt);
  solver.set_soft_fail(false);
  if (ok) return;
  if (solver.halvings == 0 && global_variable::my_rank == 0) {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "implicit diffusion: a step did not converge (scaled residual "
              << solver.last_relres() << ", tol " << solver.tol_eff()
              << ", Picard change " << solver.last_picard_change() << "); redone as two "
              << "half steps (further halvings are counted, not printed)" << std::endl;
  }
  ++solver.halvings;
  ImplicitSplitStep(solver, op, u, 0.5*dt, depth + 1);
  ImplicitSplitStep(solver, op, u, 0.5*dt, depth + 1);
}

}  // namespace parabolic
