//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file alpha_operator.cpp
//! \brief Implements hed::AlphaDiffusionOperator (#240).  See alpha_operator.hpp.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "bvals/bvals.hpp"
#include "mesh/meshblock.hpp"
#include "driver/parabolic_integrator.hpp"
#include "srcterms/alpha_operator.hpp"

namespace hed {

AlphaDiffusionOperator::AlphaDiffusionOperator(MeshBlockPack *pp, ParameterInput *pin,
    const DvceArray5D<Real> &cons, int ia, const DvceArray5D<Real> &dcoef,
    Real v_alpha, bool axisym, int max_stages, Real v_out) :
  pmy_pack(pp),
  ia_(ia),
  dcoef_(dcoef),
  v_alpha_(v_alpha),
  axisym_(axisym),
  max_stages_(max_stages),
  v_out_(v_out),
  flx_("alpha_op_flx", cons.extent_int(0), 1, cons.extent_int(2), cons.extent_int(3),
       cons.extent_int(4)),
  pbval_(nullptr),
  coarse_("alpha_op_coarse", 1, 1, 1, 1, 1),
  pbval_flux_(nullptr) {
  const int nvar = cons.extent_int(1);
  pbval_ = new MeshBoundaryValuesCC(pp, pin, false);
  pbval_->InitializeBuffers(nvar);
  if (pp->pmesh->multilevel) {
    auto &indcs = pp->pmesh->mb_indcs;
    int n_ccells1 = indcs.cnx1 + 2*(indcs.ng);
    int n_ccells2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int n_ccells3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_, cons.extent_int(0), nvar, n_ccells3, n_ccells2, n_ccells1);
    pbval_flux_ = new MeshBoundaryValuesCC(pp, nullptr, false);
    pbval_flux_->InitializeBuffers(1);
    // #396: the c/f prolongation inside SyncParabolicGhosts reads the coarse ghosts at
    // physical faces, which no neighbour sends: fill them with the coarse-level copy of
    // this operator's zero-gradient (insulated) fill.
    {
      MeshBoundaryValuesCC *pb = pbval_;
      pbval_->coarse_physical_bcs = [pb](DvceArray5D<Real> &ca) {
        pb->FillCoarsePhysicalZeroGradient(ca);
      };
    }
  }
}

AlphaDiffusionOperator::~AlphaDiffusionOperator() {
  if (pbval_ != nullptr) { delete pbval_; }
  if (pbval_flux_ != nullptr) { delete pbval_flux_; }
}

//----------------------------------------------------------------------------------------
//! \brief Face flux F = -D_face dE/dn, optionally sum-limited to free streaming.
KOKKOS_INLINE_FUNCTION
Real AlphaFlux(Real el, Real er, Real dl, Real dr, Real dx, Real va) {
  Real f = -0.5*(dl + dr)*(er - el)/dx;
  if (va > 0.0) {
    Real ef = fmax(0.5*(el + er), 0.0);
    Real fs = va*ef;                                   // free-streaming flux
    f = (fs > 0.0) ? f/(1.0 + fabs(f)/fs) : 0.0;
  }
  return f;
}

//! \brief #293: a block face whose alphas leave under `boundary = outflow`: an open
//! physical wall (reflect stays insulated: it is often a symmetry plane).
KOKKOS_INLINE_FUNCTION
bool OutflowFace(BoundaryFlag b) {
  return (b == BoundaryFlag::outflow || b == BoundaryFlag::inflow ||
          b == BoundaryFlag::diode || b == BoundaryFlag::vacuum ||
          b == BoundaryFlag::user);
}

//! \brief #293: outward Marshak flux through an open wall from the boundary cell (energy
//! e, diffusivity d, width h normal to the wall).  The wall value E_w follows from
//! -d (E_w - e)/(h/2) = (v/2) E_w, so F = (v/2) e / (1 + v h/(4 d)): (v/2) e when the
//! cell is optically thin, 2 d e/h (diffusion-limited) when it is thick, 0 for d = 0.
KOKKOS_INLINE_FUNCTION
Real MarshakFlux(Real e, Real d, Real h, Real vq) {
  if (!(d > 0.0)) { return 0.0; }
  return vq*fmax(e, 0.0)/(1.0 + vq*h/(2.0*d));
}

void AlphaDiffusionOperator::OperatorAction(const DvceArray5D<Real> &u_in,
                                            DvceArray5D<Real> &rhs_out) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  // #427: gate each direction on whether it is ACTIVE (x2 on multi_d, x3 on three_d),
  // not on one_d/two_d: in the (r,z) mode of ADR-0016 one_d = two_d = false while x2 is
  // inactive (nx2 = 1, js = je, no x2 ghosts), so an x2 pass would index j = js-1 and
  // je+1 outside the array.  Identical to the old gates in 1D, 2D and 3D.
  const bool x2on = pmy_pack->pmesh->multi_d;
  const bool x3on = pmy_pack->pmesh->three_d;
  const int ia = ia_;
  const Real va = v_alpha_;
  auto dc = dcoef_;
  auto &f1 = flx_.x1f;
  auto &f2 = flx_.x2f;
  auto &f3 = flx_.x3f;

  Kokkos::deep_copy(rhs_out, 0.0);

  par_for("alpha_flx1", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    f1(m,0,k,j,i) = AlphaFlux(u_in(m,ia,k,j,i-1), u_in(m,ia,k,j,i), dc(m,0,k,j,i-1),
                              dc(m,0,k,j,i), size.d_view(m).dx1, va);
  });
  const bool do2 = x2on && !axisym_;
  if (x2on) { Kokkos::deep_copy(f2, 0.0); }
  if (do2) {
    par_for("alpha_flx2", DevExeSpace(), 0, nmb1, ks, ke, js, je+1, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      // physical azimuthal length r dphi in cylindrical
      Real dl = size.d_view(m).dx2;
      if (csys == CoordSystem::cylindrical) {
        dl *= CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      }
      f2(m,0,k,j,i) = AlphaFlux(u_in(m,ia,k,j-1,i), u_in(m,ia,k,j,i), dc(m,0,k,j-1,i),
                                dc(m,0,k,j,i), dl, va);
    });
  }
  if (x3on) {
    par_for("alpha_flx3", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      f3(m,0,k,j,i) = AlphaFlux(u_in(m,ia,k-1,j,i), u_in(m,ia,k,j,i), dc(m,0,k-1,j,i),
                                dc(m,0,k,j,i), size.d_view(m).dx3, va);
    });
  }

  // #293 outflow: at open physical faces the flux is the Marshak vacuum flux, with the
  // wall value of E from a half-cell diffusive link (MarshakFlux), out of the domain
  if (v_out_ > 0.0) {
    const Real vq = 0.5*v_out_;
    auto bcs = pmy_pack->pmb->mb_bcs;
    par_for("alpha_out1", DevExeSpace(), 0, nmb1, ks, ke, js, je,
    KOKKOS_LAMBDA(const int m, const int k, const int j) {
      if (OutflowFace(bcs.d_view(m, BoundaryFace::inner_x1))) {
        f1(m,0,k,j,is) = -MarshakFlux(u_in(m,ia,k,j,is), dc(m,0,k,j,is),
                                       size.d_view(m).dx1, vq);
      }
      if (OutflowFace(bcs.d_view(m, BoundaryFace::outer_x1))) {
        f1(m,0,k,j,ie+1) = MarshakFlux(u_in(m,ia,k,j,ie), dc(m,0,k,j,ie),
                                        size.d_view(m).dx1, vq);
      }
    });
    if (do2 && csys == CoordSystem::cartesian) {   // never on cylindrical phi faces
      par_for("alpha_out2", DevExeSpace(), 0, nmb1, ks, ke, is, ie,
      KOKKOS_LAMBDA(const int m, const int k, const int i) {
        if (OutflowFace(bcs.d_view(m, BoundaryFace::inner_x2))) {
          f2(m,0,k,js,i) = -MarshakFlux(u_in(m,ia,k,js,i), dc(m,0,k,js,i),
                                       size.d_view(m).dx2, vq);
        }
        if (OutflowFace(bcs.d_view(m, BoundaryFace::outer_x2))) {
          f2(m,0,k,je+1,i) = MarshakFlux(u_in(m,ia,k,je,i), dc(m,0,k,je,i),
                                        size.d_view(m).dx2, vq);
        }
      });
    }
    if (x3on) {
      par_for("alpha_out3", DevExeSpace(), 0, nmb1, js, je, is, ie,
      KOKKOS_LAMBDA(const int m, const int j, const int i) {
        if (OutflowFace(bcs.d_view(m, BoundaryFace::inner_x3))) {
          f3(m,0,ks,j,i) = -MarshakFlux(u_in(m,ia,ks,j,i), dc(m,0,ks,j,i),
                                       size.d_view(m).dx3, vq);
        }
        if (OutflowFace(bcs.d_view(m, BoundaryFace::outer_x3))) {
          f3(m,0,ke+1,j,i) = MarshakFlux(u_in(m,ia,ke,j,i), dc(m,0,ke,j,i),
                                        size.d_view(m).dx3, vq);
        }
      });
    }
  }

  if (pbval_flux_ != nullptr) { pbval_flux_->CorrectFlux(flx_); }

  par_for("alpha_div", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is,  nx1, x1min, x1max);
    }
    Real divf = FluxDivX1(csys, f1(m,0,k,j,i), f1(m,0,k,j,i+1), size.d_view(m).dx1,
                          rm, rp);
    if (x2on) {
      divf += FluxDivX2(csys, f2(m,0,k,j,i), f2(m,0,k,j+1,i), size.d_view(m).dx2, x1v);
    }
    if (x3on) {
      divf += FluxDivX3(csys, f3(m,0,k,j,i), f3(m,0,k+1,j,i), size.d_view(m).dx3);
    }
    rhs_out(m,ia,k,j,i) = -divf;
  });
}

//----------------------------------------------------------------------------------------
//! \brief Forward-Euler limit fac*min(dx^2/D) with the UNLIMITED D (the limiter only
//! lowers the effective D), fac = 1/2, 1/4, 1/6 in 1/2/3-D.

Real AlphaDiffusionOperator::ExplicitStableDt() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  const int nmkji = pmy_pack->nmb_thispack*nkji;
  const bool multi_d = pmy_pack->pmesh->multi_d && !axisym_;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto csys = pmy_pack->pcoord->coord_system;
  auto size = pmy_pack->pmb->mb_size;
  auto dc = dcoef_;
  const Real fac = three_d ? (1.0/6.0) : (multi_d ? 0.25 : 0.5);
  Real dtmin = static_cast<Real>(std::numeric_limits<float>::max());
  Kokkos::parallel_reduce("alpha_newdt", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int idx, Real &mdt) {
    int m = idx/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real d = dc(m,0,k,j,i);
    if (!(d > 0.0)) { return; }
    Real h = size.d_view(m).dx1;
    if (multi_d) {
      Real h2 = size.d_view(m).dx2;
      if (csys == CoordSystem::cylindrical) {
        h2 *= CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      }
      h = fmin(h, h2);
    }
    if (three_d) { h = fmin(h, size.d_view(m).dx3); }
    mdt = fmin(mdt, h*h/d);
  }, Kokkos::Min<Real>(dtmin));
  // #293 outflow: a boundary cell loses at most (v_out/2) E through a face of its width
  // h (MarshakFlux), a decay rate up to v_out/(2h); with fac = 1/2, 1/4, 1/6 the bound
  // fac*(4h/v_out) keeps the forward-Euler factor of that loss, added to the diffusion
  // one, at most 2.  The
  // cylindrical azimuthal faces never leak, so only x1, x3 (and Cartesian x2) count.
  if (v_out_ > 0.0) {
    Real hmin = static_cast<Real>(std::numeric_limits<float>::max());
    const Real vo = v_out_;
    Kokkos::parallel_reduce("alpha_newdt_out",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, pmy_pack->nmb_thispack),
    KOKKOS_LAMBDA(const int m, Real &mh) {
      Real h = size.d_view(m).dx1;
      if (multi_d && csys == CoordSystem::cartesian) { h = fmin(h, size.d_view(m).dx2); }
      if (three_d) { h = fmin(h, size.d_view(m).dx3); }
      mh = fmin(mh, 4.0*h/vo);
    }, Kokkos::Min<Real>(hmin));
    dtmin = fmin(dtmin, hmin);
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &dtmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
  const Real dt_exp = fac*dtmin;
  if (!(dt_exp > 0.0) || !std::isfinite(dt_exp)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<alpha> diffusion: invalid explicit time step " << dt_exp
              << " (D not finite or not positive)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const Real dt = pmy_pack->pmesh->dt;
  if (dt > 0.0 && (dt/dt_exp > 1.0e15 ||
      parabolic::RKL2NumStages(dt, dt_exp) > max_stages_)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<alpha> diffusion needs more than max_stages=" << max_stages_
              << " RKL2 stages (dt/dt_exp=" << dt/dt_exp << "): lower <alpha> mfp_max "
              << "or tau_cap, or raise max_stages" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  return dt_exp;
}

//----------------------------------------------------------------------------------------
//! \brief Zero-gradient fill of the coefficient's ghosts, then the neighbour exchange, so
//! a block face sees the same D from both sides.

void AlphaDiffusionOperator::SyncCoefficient(DvceArray5D<Real> &d) {
  const int ia = ia_;
  ia_ = 0;
  ApplyBoundary(d);
  ia_ = ia;
}

//----------------------------------------------------------------------------------------
//! \brief Insulated fill of every ghost zone, then the neighbour exchange (see header).

void AlphaDiffusionOperator::ApplyBoundary(DvceArray5D<Real> &u) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int ng = indcs.ng;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n3 = u.extent_int(2), n2 = u.extent_int(3), n1 = u.extent_int(4);
  // #427: x2 fill only where x2 is active (multi_d), x3 where x3 is (three_d); in the
  // (r,z) mode one_d = two_d = false but nx2 = 1 has no x2 ghosts (see OperatorAction)
  const bool x2on = pmy_pack->pmesh->multi_d;
  const bool x3on = pmy_pack->pmesh->three_d;
  const int ia = ia_;
  par_for("alpha_bcx1", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int g) {
    u(m,ia,k,j,is-1-g) = u(m,ia,k,j,is);
    u(m,ia,k,j,ie+1+g) = u(m,ia,k,j,ie);
  });
  if (x2on) {
    par_for("alpha_bcx2", DevExeSpace(), 0, nmb1, 0, n3-1, 0, ng-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int g, const int i) {
      u(m,ia,k,js-1-g,i) = u(m,ia,k,js,i);
      u(m,ia,k,je+1+g,i) = u(m,ia,k,je,i);
    });
  }
  if (x3on) {
    par_for("alpha_bcx3", DevExeSpace(), 0, nmb1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int g, const int j, const int i) {
      u(m,ia,ks-1-g,j,i) = u(m,ia,ks,j,i);
      u(m,ia,ke+1+g,j,i) = u(m,ia,ke,j,i);
    });
  }
  pbval_->SyncParabolicGhosts(u, coarse_);
  // #411: re-apply the physical fill after the exchange, so corner/edge ghosts where a
  // physical face meets a block face copy the exchanged ghost next to them.
  pbval_->FillPhysicalZeroGradient(u, false, -1.0, 0, -1, ia, ia);
}

}  // namespace hed
