//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_bphi_operator.cpp
//! \brief Implements ResistiveBphiOperator: the special cylindrical resistive B_phi
//! diffusion (the -eta B_phi/r^2 curl-curl operator, conservative (1/r)d_r(r*flux) radial
//! form, antisymmetric axis ghost) as a parabolic::ParabolicOperator advanced operator-
//! split by RKL2 super-time-stepping (issue [7b]/#27, ADR-0004/ADR-0001).  See
//! resistive_bphi_operator.hpp for the model and the axis treatment.

#include <float.h>
#include <limits>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "bvals/bvals.hpp"
#include "diffusion/resistive_bphi_operator.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif


//----------------------------------------------------------------------------------------
//! \brief ResistiveBphiOperator constructor.

ResistiveBphiOperator::ResistiveBphiOperator(MeshBlockPack *pp, ParameterInput *pin,
  const DvceArray5D<Real> &bphi, const DvceArray4D<Real> &eta) :
  pmy_pack(pp),
  bphi_(bphi),
  eta_(eta),
  bflx_("resb_bflx", bphi.extent_int(0), bphi.extent_int(1),
        bphi.extent_int(2), bphi.extent_int(3), bphi.extent_int(4)),
  pbval_(nullptr),
  coarse_("resb_coarse", 1, 1, 1, 1, 1),
  pbval_flux_(nullptr),
  outer_ghost_("resb_outer_ghost", 1, 1, 1, 1, 1),
  inner_ghost_("resb_inner_ghost", 1, 1, 1, 1, 1) {
  const int nvar = bphi.extent_int(1);   // single B_phi component
  // own boundary-values object for the per-substage neighbour ghost exchange: unique MPI
  // communicator for this operator's exchange (avoids tag collision with the MHD field's
  // pbval), buffers sized to the single diffused B_phi variable (#108/[A1], #113/[A6]).
  // Only built when `pin` is supplied (the production wiring); legacy single-block-only
  // callers pass nullptr to skip it (then ApplyBoundary applies only the physical fill).
  if (pin != nullptr) {
    pbval_ = new MeshBoundaryValuesCC(pp, pin, false);
    pbval_->InitializeBuffers(nvar);
    pbval_->axis_odd_mask = 1u;  // #309: B_phi (variable 0) is odd across the r=0 axis
  }
  // coarse-mesh scratch (only meaningful with SMR/AMR; left 1^5 on a uniform grid, where
  // SyncParabolicGhosts never touches it)
  if (pp->pmesh->multilevel) {
    auto &indcs = pp->pmesh->mb_indcs;
    int n_ccells1 = indcs.cnx1 + 2*(indcs.ng);
    int n_ccells2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int n_ccells3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_, bphi.extent_int(0), nvar, n_ccells3, n_ccells2, n_ccells1);
    // On a multilevel (SMR/AMR) mesh, register the resistive flux for the conservative
    // fine->coarse flux correction (#33), so the diffused B_phi (and the area-weighted
    // poloidal flux it carries) is conserved across refinement boundaries.  (pin is
    // unused by the boundary-values constructor.)
    pbval_flux_ = new MeshBoundaryValuesCC(pp, nullptr, false);
    pbval_flux_->InitializeBuffers(bflx_.x1f.extent_int(1));
    // #371: the c/f prolongation inside SyncParabolicGhosts reads the coarse ghosts at
    // physical faces, which no neighbour sends; fill them with this operator's rule.
    if (pbval_ != nullptr) {
      pbval_->coarse_physical_bcs = [this](DvceArray5D<Real> &ca) {
        ApplyCoarseBoundary(ca);
      };
    }
  }
}

//----------------------------------------------------------------------------------------
//! \brief ResistiveBphiOperator destructor.

ResistiveBphiOperator::~ResistiveBphiOperator() {
  if (pbval_ != nullptr) { delete pbval_; }
  if (pbval_flux_ != nullptr) { delete pbval_flux_; }
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::OperatorAction()
//! \brief M(u): write the cylindrical resistive B_phi diffusion into rhs_out(IBPHI), 0
//! elsewhere.  Radial part = conservative (1/r)d_r(r*flux) (FluxDivX1) MINUS the
//! curl-curl -eta B_phi/r^2 term at cell centres; axial (z) part = plain diffusion; the
//! azimuthal (phi) part = cylindrical scalar phi-Laplacian via the r-weighted accessors.

void ResistiveBphiOperator::OperatorAction(const DvceArray5D<Real> &u_in,
  DvceArray5D<Real> &rhs_out) {
  // rhs_out is fully overwritten: zero every component first, so any component this
  // operator does not evolve carries M = 0 and the RKL2 recursion leaves it frozen.
  Kokkos::deep_copy(rhs_out, 0.0);

  // face fluxes of u_in into bflx_ (incl. the SMR/AMR flux correction)
  ComputeFluxes(u_in);

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nx1 = indcs.nx1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto eta = eta_;
  const bool harm = variable_eta_;   // #207: variable-eta (curl-form) mode
  const int ib = IBPHI;
  auto &flx1 = bflx_.x1f;
  auto &flx2 = bflx_.x2f;
  auto &flx3 = bflx_.x3f;
  bool x2on = pmy_pack->pmesh->multi_d;  // x2 active (not in the (r,z) mode)
  bool x3on = pmy_pack->pmesh->three_d;  // x3 active

  // dB_phi/dt = -div(F) + the curl-curl -eta B_phi/r^2 term.  The radial divergence is
  // the conservative (1/r)d_r(r F) form (FluxDivX1 with the face radii rm/rp); the rm=0
  // axis face carries zero radial flux automatically.  The -eta B_phi/r^2 term (the
  // genuine cylindrical exception, ADR-0004) is added at the cell centre (r = x1v); it is
  // absent in flat Cartesian space.
  par_for("resb_div", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is,  nx1, x1min, x1max);
    }
    // #207 variable-eta mode: the radial face flux is -E_z, and dB_phi/dt = d_r E_z is a
    // PLAIN difference (no r-weighting, no separate -eta B/r^2 source term).
    const bool curl = harm && (csys == CoordSystem::cylindrical);
    Real divf = curl ? (flx1(m,ib,k,j,i+1) - flx1(m,ib,k,j,i))/size.d_view(m).dx1
                     : FluxDivX1(csys, flx1(m,ib,k,j,i), flx1(m,ib,k,j,i+1),
                                 size.d_view(m).dx1, rm, rp);
    if (x2on) {
      divf += FluxDivX2(csys, flx2(m,ib,k,j,i), flx2(m,ib,k,j+1,i),
                        size.d_view(m).dx2, x1v);
    }
    if (x3on) {
      divf += FluxDivX3(csys, flx3(m,ib,k,j,i), flx3(m,ib,k+1,j,i),
                        size.d_view(m).dx3);
    }
    Real rhs = -divf;
    if (csys == CoordSystem::cylindrical && !curl) {
      rhs -= eta(m,k,j,i)*u_in(m,ib,k,j,i)/(x1v*x1v);   // -eta B_phi/r^2 (curl-curl)
    }
    rhs_out(m,ib,k,j,i) = rhs;
  });
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::ComputeFluxes()
//! \brief The resistive face fluxes of u_in (reads its ghost zones) into bflx_, followed
//! by the SMR/AMR fine->coarse flux correction.  Shared by OperatorAction and OhmicHeat
//! (#280), so the heat is built from exactly the fluxes that moved the field.

void ResistiveBphiOperator::ComputeFluxes(const DvceArray5D<Real> &u_in) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nx1 = indcs.nx1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto eta = eta_;
  const bool harm = variable_eta_;   // #207: variable-eta (curl-form) mode
  const int ib = IBPHI;
  auto &flx1 = bflx_.x1f;
  auto &flx2 = bflx_.x2f;
  auto &flx3 = bflx_.x3f;
  bool x2on = pmy_pack->pmesh->multi_d;  // x2 active (not in the (r,z) mode)
  bool x3on = pmy_pack->pmesh->three_d;  // x3 active

  // x1 resistive flux F1 = -eta dB_phi/dr on the i-face (radial; the (1/r)d_r(r*flux)
  // conservative form is applied by FluxDivX1 in the divergence below).
  par_for("resb_flx1", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real eta_f = ResbFaceEta(eta(m,k,j,i-1), eta(m,k,j,i), harm);
    Real dx1 = size.d_view(m).dx1;
    if (harm && csys == CoordSystem::cylindrical) {
      // #207 variable-eta mode: the face carries E_z = eta_f J_z with
      // J_z = (1/r) d(r B_phi)/dr evaluated at the face radius r_f, so the update
      // dB_phi/dt = d/dr[eta (1/r) d(r B_phi)/dr] (Faraday + Ohm) holds for ANY eta(r).
      // The constant-eta form (1/r)d_r(r eta d_r B) - eta B/r^2 below drops the
      // (d_r eta) B/r term and so does not keep a current-free B ~ 1/r field fixed.
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      Real rf = LeftEdgeX(i-is, nx1, x1min, x1max);
      Real rl = CellCenterX(i-1-is, nx1, x1min, x1max);
      Real rr = CellCenterX(i-is,   nx1, x1min, x1max);
      Real jz;
      if (Kokkos::fabs(rf) > 1.0e-12*dx1) {
        jz = (rr*u_in(m,ib,k,j,i) - rl*u_in(m,ib,k,j,i-1))/(rf*dx1);
      } else {
        // r = 0 axis face: B_phi ~ B'(0) r, so J_z(0) = 2 B'(0) ~ 2 B_phi(r1)/r1.
        jz = 2.0*u_in(m,ib,k,j,i)/rr;
      }
      flx1(m,ib,k,j,i) = -eta_f*jz;
    } else {
      Real dbdx1 = (u_in(m,ib,k,j,i) - u_in(m,ib,k,j,i-1))/dx1;
      flx1(m,ib,k,j,i) = -eta_f*dbdx1;
    }
  });

  // x2 resistive flux F2 = -eta (1/r) dB_phi/dphi on the j-face (the physical azimuthal
  // gradient uses the arc length CenterWidth2 = x1v*dx2 at the cell-centre radius).
  if (x2on) {
    par_for("resb_flx2", DevExeSpace(), 0, nmb1, ks, ke, js, je+1, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real x1v = 0.0;
      if (csys != CoordSystem::cartesian) {
        x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      }
      Real eta_f = ResbFaceEta(eta(m,k,j-1,i), eta(m,k,j,i), harm);
      Real dbdx2 = (u_in(m,ib,k,j,i) - u_in(m,ib,k,j-1,i))
                 /CenterWidth2(csys, size.d_view(m).dx2, x1v);
      flx2(m,ib,k,j,i) = -eta_f*dbdx2;
    });
  }

  // x3 resistive flux F3 = -eta dB_phi/dz on the k-face (axial; z is flat -> plain).
  if (x3on) {
    par_for("resb_flx3", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real eta_f = ResbFaceEta(eta(m,k-1,j,i), eta(m,k,j,i), harm);
      Real dbdx3 = (u_in(m,ib,k,j,i) - u_in(m,ib,k-1,j,i))/size.d_view(m).dx3;
      flx3(m,ib,k,j,i) = -eta_f*dbdx3;
    });
  }

  // conservative fine->coarse flux correction at SMR/AMR level boundaries (#33): replace
  // the coarse-side boundary face flux with the restricted (area-averaged) fine flux.
  // No-op on a uniform mesh.  A radial (x1) refinement face sits at a fixed radius, so
  // the coarse and fine faces share rface and the bare-flux average matches the r-weight
  // area ratio FluxDivX1 applies below; full curvilinear-face refinement (Balsara
  // prolongation) is ADR-0004's deferred #38.
  if (pbval_flux_ != nullptr) { pbval_flux_->CorrectFlux(bflx_); }
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::OhmicHeat()
//! \brief Local Ohmic heat of one RKL2 super-step (#280).  Inputs: the field before
//! (b_old) and after (b_new) the step, and the stage-weighted mean state ybar returned by
//! OperatorSplitStep (so b_new - b_old = dt M(ybar) for the frozen-eta linear operator).
//! Output q(m,k,j,i): heat per unit volume over the step, >= 0 after RepairOhmicHeat.
//!
//! Exact energy split.  With Bbar = (b_old + b_new)/2, the per-cell field-energy change
//! is Bbar*dB = (b_new^2 - b_old^2)/2.  Writing dB = dt M(ybar) as face fluxes F(ybar),
//! every face f between cells L and R moves energy c_L, c_R into its two cells; the sum
//! -(c_L + c_R) = L_f is what the face removes from the field, i.e. the time-integrated
//! face Ohmic loss eta_f J_f(ybar) J_f(Bbar) (dt, area weights): the RKL2-stage-weighted
//! E_f = sum_k w_k eta_f J_f(Y_k) times the mid-step current.  Each cell receives half of
//! the loss of each of its faces, and the cell-centred curl-curl term eta B/r^2 of the
//! constant-eta form is deposited in its own cell.  The remainder c_L + L_f/2 =
//! -(c_R + L_f/2) is the face Poynting flux, so sum_cells V (dE_B + q) = boundary
//! Poynting flux to round-off: total energy is conserved exactly, while the heat now
//! sits where eta J^2 is (cells the field diffuses INTO are no longer cooled).
//! Special faces: the r = 0 axis face of the curl form has no partner cell and no
//! Poynting flux (r S_r = 0), so its whole loss goes to the axis cell; a true domain
//! face gives its interior cell half the loss like any face (the other half is the
//! ghost's).  Under SMR/AMR the two sides of a coarse/fine face see restricted/prolonged
//! ghosts, so conservation there holds to truncation, not round-off.

void ResistiveBphiOperator::OhmicHeat(const DvceArray5D<Real> &b_old,
  DvceArray5D<Real> &b_new, DvceArray5D<Real> &ybar, const Real dt,
  DvceArray4D<Real> &q) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nx1 = indcs.nx1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto eta = eta_;
  const bool curl = variable_eta_ && (csys == CoordSystem::cylindrical);
  const int ib = IBPHI;
  bool x2on = pmy_pack->pmesh->multi_d;
  bool x3on = pmy_pack->pmesh->three_d;

  // Exact increment: the RKL2 identity B_new - B_old = dt M(ybar) holds only to about
  // s^2 eps for s stages (the recursion's round-off).  Rewrite B_new := B_old +
  // dt M(ybar) so the energy closure below is exact to round-off for any stage count;
  // the field changes by O(s^2 eps).  OperatorAction leaves the ybar face fluxes (the
  // time-integrated fluxes of the super-step) in bflx_ for the heat kernel.
  const int n0 = b_new.extent_int(0), n1c = b_new.extent_int(1);
  const int n3 = b_new.extent_int(2), n2 = b_new.extent_int(3), n1 = b_new.extent_int(4);
  ApplyBoundary(ybar);
  DvceArray5D<Real> bbar("resb_bbar", n0, n1c, n3, n2, n1);
  OperatorAction(ybar, bbar);   // bbar holds M(ybar) for now
  par_for("resb_bnew", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    b_new(m,ib,k,j,i) = b_old(m,ib,k,j,i) + dt*bbar(m,ib,k,j,i);
    // mid-step field Bbar (active cells)
    bbar(m,ib,k,j,i) = 0.5*(b_old(m,ib,k,j,i) + b_new(m,ib,k,j,i));
  });
  // linear ghost refresh of Bbar with the operator's own boundary
  ApplyBoundary(bbar);

  auto &flx1 = bflx_.x1f;
  auto &flx2 = bflx_.x2f;
  auto &flx3 = bflx_.x3f;
  par_for("resb_ohmic", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real dx1 = size.d_view(m).dx1;
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is, nx1, x1min, x1max);
    }
    const Real bc = bbar(m,ib,k,j,i);
    const Real fm = flx1(m,ib,k,j,i), fp = flx1(m,ib,k,j,i+1);
    Real heat = 0.0;
    if (curl) {
      // curl form dB_i = -dt (F_+ - F_-)/dx1, energy weight W_i = r_i dx1: the face loss
      // L_f = dt F_f (r_L Bbar_L - r_R Bbar_R) = dt r_f dx1 eta_f J_f(ybar) J_f(Bbar)
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      Real rl = CellCenterX(i-1-is, nx1, x1min, x1max);
      Real rr = CellCenterX(i+1-is, nx1, x1min, x1max);
      heat += 0.5*dt*fp*(x1v*bc - rr*bbar(m,ib,k,j,i+1))/(x1v*dx1);
      if (Kokkos::fabs(rm) > 1.0e-12*dx1) {
        heat += 0.5*dt*fm*(rl*bbar(m,ib,k,j,i-1) - x1v*bc)/(x1v*dx1);
      } else {
        heat += -dt*fm*bc/dx1;   // axis face: the whole loss stays in the axis cell
      }
    } else {
      // finite-volume form: equal face area on both sides, L_f = dt A_f F_f (B_L - B_R)
      heat += 0.5*dt*(FluxDivX1(csys, 0.0, fp, dx1, rm, rp)*(bc - bbar(m,ib,k,j,i+1))
                    + FluxDivX1(csys, fm, 0.0, dx1, rm, rp)*(bc - bbar(m,ib,k,j,i-1)));
      if (csys == CoordSystem::cylindrical) {
        // the face/centre split above is eta (B'^2 + B^2/r^2); the physical Ohmic heat
        // is eta J_z^2 = eta (B' + B/r)^2, which differs by the cylindrical divergence
        // (1/r) d_r(r X), X = eta B^2/r.  Add that divergence in flux form (face value
        // r_f X_f = eta_f Ybar_f Bbar_f with arithmetic face means): it only moves heat
        // between cells (the Poynting flux changes by -X), vanishes on the axis and on
        // the antisymmetric B = 0 wall, and so leaves sum V q unchanged to round-off
        // there.  At a driven face (#276 outer, #295 annulus inner) B != 0, so the
        // boundary term changes sum V q by the face value of X (the local eta J^2 is
        // still deposited; only the domain total differs from the old wall case).
        const Real ec = eta(m,k,j,i), yc = ybar(m,ib,k,j,i);
        heat += dt*ec*yc*bc/(x1v*x1v);                           // eta B/r^2 term
        const Real ep = 0.5*(ec + eta(m,k,j,i+1));
        const Real em = 0.5*(eta(m,k,j,i-1) + ec);
        const Real xp = ep*0.25*(yc + ybar(m,ib,k,j,i+1))*(bc + bbar(m,ib,k,j,i+1));
        const Real xm = em*0.25*(ybar(m,ib,k,j,i-1) + yc)*(bbar(m,ib,k,j,i-1) + bc);
        heat += dt*(xp - xm)/(0.5*(rp*rp - rm*rm));
      }
    }
    if (x2on) {
      const Real dx2 = size.d_view(m).dx2;
      heat += 0.5*dt*(FluxDivX2(csys, 0.0, flx2(m,ib,k,j+1,i), dx2, x1v)
                        *(bc - bbar(m,ib,k,j+1,i))
                    + FluxDivX2(csys, flx2(m,ib,k,j,i), 0.0, dx2, x1v)
                        *(bc - bbar(m,ib,k,j-1,i)));
    }
    if (x3on) {
      const Real dx3 = size.d_view(m).dx3;
      heat += 0.5*dt*(FluxDivX3(csys, 0.0, flx3(m,ib,k+1,j,i), dx3)
                        *(bc - bbar(m,ib,k+1,j,i))
                    + FluxDivX3(csys, flx3(m,ib,k,j,i), 0.0, dx3)
                        *(bc - bbar(m,ib,k-1,j,i)));
    }
    q(m,k,j,i) = heat;
  });

  RepairOhmicHeat(q);
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::RepairOhmicHeat()
//! \brief Conservative positivity repair of the face-split Ohmic heat (#280).
//!
//! The exact face loss L_f = dt eta_f J_f(ybar) J_f(Bbar) is the product of the
//! stage-weighted (time-integrated) current and the mid-step current.  They agree to
//! O(dt^2) when the step resolves the local diffusion time.  When the super-step is many
//! local diffusion times long (the STS regime, e.g. at a steep eta contrast), RKL2's
//! stiff modes do not decay (it is not L-stable) and the two currents can differ in sign
//! at some faces, so cells can get q < 0 although the total is right.  Within one step
//! the Ohmic/Poynting split is only defined to the time error, so moving heat changes the
//! discrete Poynting flux, not the total.  The repair: set q = 0 in deficit cells and
//! scale every positive cell by (P - D)/P (P, D = global positive heat and deficit), so
//! q >= 0 and sum V q is unchanged to round-off.  It keeps the shape of the positive heat
//! and needs no ghost exchange; on the stiff test legs it is closer to a time-resolved
//! run than a local neighbour-transfer repair (ADR-0015 addendum 3).  The share moved,
//! D/P, is recorded (repair_fraction).  A no-op when q >= 0 everywhere.  If P <= D (net
//! non-positive heat, which a closed resistive step cannot give) q is left unchanged and
//! repair_fraction is set to -1 so the caller can report it.

void ResistiveBphiOperator::RepairOhmicHeat(DvceArray4D<Real> &q) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nx1 = indcs.nx1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  const int nmkji = (nmb1 + 1)*(ke - ks + 1)*(je - js + 1)*(ie - is + 1);
  const int nkji = (ke - ks + 1)*(je - js + 1)*(ie - is + 1);
  const int nji  = (je - js + 1)*(ie - is + 1);
  const int ni   = ie - is + 1;
  last_repair_fraction_ = 0.0;

  // global positive heat P and deficit D of the extensive heat Q = q V
  // (V = cell volume per unit dphi: cylindrical r dr dz, Cartesian dV)
  Real pos = 0.0, def = 0.0;
  Kokkos::parallel_reduce("resb_qsum", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int idx, Real &lp, Real &ld) {
    int m = idx/nkji, k = (idx - m*nkji)/nji + ks;
    int j = (idx - m*nkji - (k-ks)*nji)/ni + js;
    int i = idx - m*nkji - (k-ks)*nji - (j-js)*ni + is;
    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    if (csys == CoordSystem::cylindrical) {
      vol *= CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    }
    const Real x = q(m,k,j,i)*vol;
    if (x > 0.0) { lp += x; } else { ld -= x; }
  }, Kokkos::Sum<Real>(pos), Kokkos::Sum<Real>(def));
#if MPI_PARALLEL_ENABLED
  Real buf[2] = {pos, def};
  MPI_Allreduce(MPI_IN_PLACE, buf, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  pos = buf[0]; def = buf[1];
#endif
  if (!(def > 0.0)) { return; }                          // q >= 0: nothing to repair
  if (!(pos > def)) { last_repair_fraction_ = -1.0; return; }   // caller reports
  const Real fac = (pos - def)/pos;
  par_for("resb_qscale", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real x = q(m,k,j,i);
    q(m,k,j,i) = (x > 0.0) ? x*fac : 0.0;
  });
  last_repair_fraction_ = def/pos;
}

//----------------------------------------------------------------------------------------
//! \fn Real ResistiveBphiOperator::ExplicitStableDt()
//! \brief Forward-Euler resistive stability dt.  The decay rate at a cell is bounded by
//! eta*(2/w1^2 [+2/w2^2] [+2/w3^2]) from the diffusion stencil PLUS eta/r^2 from the
//! curl-curl term (which tightens dt near the axis); dt_exp = min_cell 1/rate (a factor
//! ~2 below the FE limit 2/rate, so the RKL2 stage count is conservative -> stable).

Real ResistiveBphiOperator::ExplicitStableDt() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  auto &multi_d = pmy_pack->pmesh->multi_d;
  auto &three_d = pmy_pack->pmesh->three_d;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto eta = eta_;
  const bool var = variable_eta_;

  Real dtnew = static_cast<Real>(std::numeric_limits<float>::max());
  Kokkos::parallel_reduce("resb_newdt", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real eta_c = eta(m,k,j,i);
    Real x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    }
    Real w1 = CenterWidth1(csys, size.d_view(m).dx1);
    Real rate = 0.0;
    if (!var) {
      rate = 2.0*eta_c/(w1*w1);
      if (multi_d) {
        Real w2 = CenterWidth2(csys, size.d_view(m).dx2, x1v);
        rate += 2.0*eta_c/(w2*w2);
      }
      if (three_d) {
        Real w3 = CenterWidth3(csys, size.d_view(m).dx3);
        rate += 2.0*eta_c/(w3*w3);
      }
      if (csys == CoordSystem::cylindrical) {
        rate += eta_c/(x1v*x1v);
      }
    } else {
      // #207 variable-eta mode: Gershgorin row sum of the face-based stencil (the same
      // harmonic face eta the flux kernels use).  Radially, sum_j |A_ij| =
      // (eta_- (r_{i-1}+r_i)/r_- + eta_+ (r_i+r_{i+1})/r_+)/dr^2 = 2(eta_- + eta_+)/dr^2
      // (uniform dr; r_-=0 axis face: 2 eta_-/dr^2 * 4 bounds the 2 B/r1 axis closure).
      Real em = ResbFaceEta(eta(m,k,j,i-1), eta_c, true);
      Real ep = ResbFaceEta(eta_c, eta(m,k,j,i+1), true);
      Real ax = 1.0;
      if (csys == CoordSystem::cylindrical) {
        Real rm = LeftEdgeX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        if (Kokkos::fabs(rm) <= 1.0e-12*size.d_view(m).dx1) { ax = 4.0; }
      }
      rate = (ax*em + ep)*2.0/(w1*w1);
      if (multi_d) {
        Real w2 = CenterWidth2(csys, size.d_view(m).dx2, x1v);
        rate += 2.0*(ResbFaceEta(eta(m,k,j-1,i), eta_c, true)
                     + ResbFaceEta(eta_c, eta(m,k,j+1,i), true))/(w2*w2);
      }
      if (three_d) {
        Real w3 = CenterWidth3(csys, size.d_view(m).dx3);
        rate += 2.0*(ResbFaceEta(eta(m,k-1,j,i), eta_c, true)
                     + ResbFaceEta(eta_c, eta(m,k+1,j,i), true))/(w3*w3);
      }
    }
    if (rate > 0.0) {
      min_dt = fmin(min_dt, 1.0/rate);
    }
  }, Kokkos::Min<Real>(dtnew));

  return dtnew;
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::EnableDrivenOuterGhosts()
//! \brief #276: allocate the fixed outer-x1 ghost store (nmb, 1, n3, n2, ng) and switch
//! ApplyBoundary's outer fill from the antisymmetric B_phi=0 ghost to it.  #295: also
//! the inner-x1 store, used on an annulus (inner face not at r = 0).  Re-callable (e.g.
//! after an AMR regrid grows nmb): reallocates only when it must grow/reshape.

void ResistiveBphiOperator::EnableDrivenOuterGhosts(int nmb) {
  driven_outer_ = true;
  const int ng = pmy_pack->pmesh->mb_indcs.ng;
  const int n3 = bphi_.extent_int(2), n2 = bphi_.extent_int(3);
  if (outer_ghost_.extent_int(0) < nmb || outer_ghost_.extent_int(2) != n3 ||
      outer_ghost_.extent_int(3) != n2 || outer_ghost_.extent_int(4) != ng) {
    Kokkos::realloc(outer_ghost_, nmb, 1, n3, n2, ng);
  }
  if (inner_ghost_.extent_int(0) < nmb || inner_ghost_.extent_int(2) != n3 ||
      inner_ghost_.extent_int(3) != n2 || inner_ghost_.extent_int(4) != ng) {
    Kokkos::realloc(inner_ghost_, nmb, 1, n3, n2, ng);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::ApplyBoundary()
//! \brief Antisymmetric ghost B_phi(i-1) = -B_phi(i) at the inner radial end: the r=0
//! axisymmetric axis ghost (B_phi is odd across the axis).  At outer_x1 the default is
//! the same antisymmetric fill, a Dirichlet B_phi=0 at the outer face (the node of the
//! J_1 verification mode).  In a circuit-driven run that would remove the drive field
//! through the outer face every step (#276), so when driven outer ghosts are enabled the
//! outer ghosts are instead the fixed values in outer_ghost_ (the live b0's driven
//! ghost, refreshed by MHD::CoupleResbBphiFromB0).  #295: with driven ghosts on, a user
//! (driven) inner face on an annulus (x1min > 0) likewise takes b0's inner ghost
//! (inner_ghost_).  x2/x3 use a zero-gradient (copy nearest).

void ResistiveBphiOperator::ApplyBoundary(DvceArray5D<Real> &u) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int ng = indcs.ng;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nvar = u.extent_int(1);
  int n3 = u.extent_int(2);
  int n2 = u.extent_int(3);
  bool x2on = pmy_pack->pmesh->multi_d;  // x2 active (not in the (r,z) mode)
  bool x3on = pmy_pack->pmesh->three_d;  // x3 active

  // x1 ghosts: antisymmetric at the axis (inner).  Outer: the Dirichlet-0 node by
  // default; when driven outer ghosts are on (#276), blocks whose outer_x1 face is a user
  // (circuit) boundary take either the fixed driven value copied from b0 (driven and
  // circuit modes) or, in vacuum mode (nocurrent), the current-free 1/r extension of the
  // live interior, B_g = B(ie) r_ie/r_g, refreshed every substage.  Other outer faces
  // keep the old fill.  Inner (#295): the antisymmetric ghost is the r = 0 axis ghost.
  // When driven ghosts are on and a block's inner_x1 face is a user (driven) boundary
  // on an annulus (x1min > 0), the antisymmetric fill would pin B_phi = 0 at r_min and
  // drain the field through it; take b0's inner ghost (stored in inner_ghost_) instead.
  // As at the outer face, other inner faces keep the old fill.
  const bool driven = driven_outer_;
  const bool vacuum = outer_vacuum_;
  auto og = outer_ghost_;
  auto ig = inner_ghost_;
  auto &mbbcs = pmy_pack->pmb->mb_bcs;
  auto size = pmy_pack->pmb->mb_size;
  const int nx1 = indcs.nx1;
  par_for("resb_bcx1", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, n3-1, 0, n2-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int g) {
    if (driven && mbbcs.d_view(m,BoundaryFace::inner_x1) == BoundaryFlag::user &&
        size.d_view(m).x1min > 0.0) {
      u(m,n,k,j,is-1-g) = ig(m,0,k,j,g);
    } else {
      u(m,n,k,j,is-1-g) = -u(m,n,k,j,is+g);
    }
    if (driven && mbbcs.d_view(m,BoundaryFace::outer_x1) == BoundaryFlag::user) {
      if (vacuum) {
        Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
        Real r_ie = CellCenterX(nx1-1, nx1, x1min, x1max);
        Real r_g  = CellCenterX(nx1+g, nx1, x1min, x1max);
        u(m,n,k,j,ie+1+g) = u(m,n,k,j,ie)*r_ie/r_g;
      } else {
        u(m,n,k,j,ie+1+g) = og(m,0,k,j,g);
      }
    } else {
      u(m,n,k,j,ie+1+g) = -u(m,n,k,j,ie-g);
    }
  });
  if (x2on) {
    int n1 = u.extent_int(4);
    par_for("resb_bcx2", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, n3-1, 0, ng-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int g, const int i) {
      u(m,n,k,js-1-g,i) = u(m,n,k,js,i);
      u(m,n,k,je+1+g,i) = u(m,n,k,je,i);
    });
  }
  if (x3on) {
    int n1 = u.extent_int(4);
    par_for("resb_bcx3", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int g, const int j, const int i) {
      u(m,n,ks-1-g,j,i) = u(m,n,ks,j,i);
      u(m,n,ke+1+g,j,i) = u(m,n,ke,j,i);
    });
  }

  // After the PHYSICAL fill above, OVERWRITE the ghosts on every INTERNAL block face (and
  // the coarse/fine boundary ghosts under SMR/AMR) with the neighbour's real B_phi via
  // the shared synchronous exchange (#108/[A1], wired by #113/[A6]).  Untouched at true
  // radial domain faces (no neighbour), so the axis keeps its antisymmetric ghost and the
  // outer radius its physical (Dirichlet-0, or driven/vacuum #276) ghost -- a radially
  // decomposed column behaves as one global cylinder.  Skipped (no-op) with pin==nullptr
  // (legacy single-block run).
  if (pbval_ != nullptr) { pbval_->SyncParabolicGhosts(u, coarse_); }
}

namespace {
//! #371: a MeshBlock face with no neighbour (block faces and periodic wraps are filled
//! by the exchange)
KOKKOS_INLINE_FUNCTION
bool PhysicalFace(BoundaryFlag f) {
  return f != BoundaryFlag::block && f != BoundaryFlag::periodic &&
         f != BoundaryFlag::shear_periodic;
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ResistiveBphiOperator::ApplyCoarseBoundary()
//! \brief #371: the coarse-level copy of ApplyBoundary's physical fill, for the coarse
//! scratch `ca` of an SMR/AMR mesh.  SyncParabolicGhosts calls it (through the
//! coarse_physical_bcs hook) after the coarse exchange and before ProlongateCC.  The
//! exchange fills coarse ghosts only where a neighbour exists, but the piecewise-linear
//! prolongation of a fine ghost at a coarse/fine face that ends on a physical face takes
//! its min-mod slope from the coarse ghost across that physical face (ProlongCC reads
//! ca(i+-1)).  Before this fill that ghost was never written (zero, or left over from a
//! regrid), so for example a driven outer field lost its radial slope there.
//!
//! The rules are those of ApplyBoundary, applied at the coarse level as Athena++ does
//! for physical boundaries on its coarse buffer before prolongation (Stone et al. 2020,
//! ApJS 249, 4; BoundaryValues::ApplyPhysicalBoundariesOnCoarseLevel), only on faces
//! with no neighbour (PhysicalFace below):
//!  * x1 driven face (user flag, driven ghosts on): the coarse ghost is the mean of the
//!    2^d fine driven ghost values it covers (outer_ghost_ / inner_ghost_, b0's ghosts).
//!    The mean is the linear interpolation of the fine samples to the coarse ghost
//!    centre, i.e. the point value a coarse-level circuit BC would set, exact for a
//!    driven field linear in r and z.  The coarse neighbour data in the same ghost row
//!    are point values too.
//!  * x1 vacuum outer face (nocurrent): B(cie) r_cie/r_g at coarse cell centres.
//!  * other x1 faces: the antisymmetric fill (r = 0 axis; Dirichlet B_phi = 0 outside).
//!  * x2/x3 faces: zero-gradient, after the x1 fill so the corners copy the x1 ghosts.
//! Only the first ng/2 coarse ghost layers are filled: the prolongation reads one layer
//! across a physical face, and ng/2 is the depth the fine ghost stores cover.

void ResistiveBphiOperator::ApplyCoarseBoundary(DvceArray5D<Real> &ca) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int ng = indcs.ng, cn = ng/2;
  const int cis = indcs.cis, cie = indcs.cie;
  const int cjs = indcs.cjs, cje = indcs.cje;
  const int cks = indcs.cks, cke = indcs.cke;
  const int js = indcs.js, ks = indcs.ks;
  const int cnx1 = indcs.cnx1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nvar = ca.extent_int(1);
  const bool x2on = pmy_pack->pmesh->multi_d;
  const bool x3on = pmy_pack->pmesh->three_d;
  // coarse rows/columns whose fine children lie inside the fine arrays (all of them for
  // the first cn ghost layers), so the driven-store means below stay in bounds
  const int ckl = x3on ? cks - cn : cks, cku = x3on ? cke + cn : cke;
  const int cjl = x2on ? cjs - cn : cjs, cju = x2on ? cje + cn : cje;
  const bool driven = driven_outer_;
  const bool vacuum = outer_vacuum_;
  auto og = outer_ghost_;
  auto ig = inner_ghost_;
  auto &mbbcs = pmy_pack->pmb->mb_bcs;
  auto size = pmy_pack->pmb->mb_size;
  par_for("resb_cbcx1", DevExeSpace(), 0, nmb1, 0, nvar-1, ckl, cku, cjl, cju, 0, cn-1,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int g) {
    const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x1);
    const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x1);
    // fine children of coarse (k,j): rows fk..fk+dk; the stores are phi-uniform
    // (CoupleResbBphiFromB0 writes the phi mean to every slice), so column js is used
    const int fk = (k - cks)*2 + ks, dk = x3on ? 1 : 0;
    if (PhysicalFace(fin)) {
      if (driven && fin == BoundaryFlag::user && size.d_view(m).x1min > 0.0) {
        ca(m,n,k,j,cis-1-g) = 0.25*(ig(m,0,fk,js,2*g) + ig(m,0,fk,js,2*g+1)
                                    + ig(m,0,fk+dk,js,2*g) + ig(m,0,fk+dk,js,2*g+1));
      } else {
        ca(m,n,k,j,cis-1-g) = -ca(m,n,k,j,cis+g);
      }
    }
    if (PhysicalFace(fout)) {
      if (driven && fout == BoundaryFlag::user) {
        if (vacuum) {
          Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
          Real r_ie = CellCenterX(cnx1-1, cnx1, x1min, x1max);
          Real r_g  = CellCenterX(cnx1+g, cnx1, x1min, x1max);
          ca(m,n,k,j,cie+1+g) = ca(m,n,k,j,cie)*r_ie/r_g;
        } else {
          ca(m,n,k,j,cie+1+g) = 0.25*(og(m,0,fk,js,2*g) + og(m,0,fk,js,2*g+1)
                                      + og(m,0,fk+dk,js,2*g) + og(m,0,fk+dk,js,2*g+1));
        }
      } else {
        ca(m,n,k,j,cie+1+g) = -ca(m,n,k,j,cie-g);
      }
    }
  });
  const int cil = cis - cn, ciu = cie + cn;
  if (x2on) {
    par_for("resb_cbcx2", DevExeSpace(), 0, nmb1, 0, nvar-1, ckl, cku, 0, cn-1, cil, ciu,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int g, const int i) {
      const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x2);
      const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x2);
      if (PhysicalFace(fin)) {
        ca(m,n,k,cjs-1-g,i) = ca(m,n,k,cjs,i);
      }
      if (PhysicalFace(fout)) {
        ca(m,n,k,cje+1+g,i) = ca(m,n,k,cje,i);
      }
    });
  }
  if (x3on) {
    par_for("resb_cbcx3", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, cn-1, cjl, cju, cil, ciu,
    KOKKOS_LAMBDA(const int m, const int n, const int g, const int j, const int i) {
      const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x3);
      const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x3);
      if (PhysicalFace(fin)) {
        ca(m,n,cks-1-g,j,i) = ca(m,n,cks,j,i);
      }
      if (PhysicalFace(fout)) {
        ca(m,n,cke+1+g,j,i) = ca(m,n,cke,j,i);
      }
    });
  }
}
