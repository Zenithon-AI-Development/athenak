//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file aniso_conduction_operator.cpp
//! \brief Implements AnisotropicConductionOperator: field-aligned Braginskii electron+ion
//! thermal conduction as a parabolic::ParabolicOperator advanced operator-split by RKL2
//! (issue [6a]/#18, ADR-0006/ADR-0001).  See aniso_conduction_operator.hpp for the model,
//! limiters (Sharma-Hammett + Larsen) and unit convention.

#include <float.h>
#include <cstdint>
#include <iostream>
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
#include "diffusion/aniso_conduction_operator.hpp"
#include "globals.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

//----------------------------------------------------------------------------------------
//! \fn bool InsulatingBdry()
//! \brief True iff a MeshBlock face is an INSULATING domain boundary -- i.e. it has no
//! neighbour (not a `block` internal face) and is not connected to one across the domain
//! (not `periodic`/`shear_periodic`).  At such faces the anisotropic boundary flux is
//! zeroed (insulated box); at internal/periodic faces it is left intact so heat conducts
//! across the block boundary after the SyncParabolicGhosts exchange (#112/[A5]).
KOKKOS_INLINE_FUNCTION
bool InsulatingBdry(BoundaryFlag flag) {
  return (flag != BoundaryFlag::block && flag != BoundaryFlag::periodic
          && flag != BoundaryFlag::shear_periodic && flag != BoundaryFlag::undef);
}

//----------------------------------------------------------------------------------------
//! \fn Real SpeciesFaceFlux()
//! \brief #232 two-temperature conduction: the normal heat flux of ONE species (s=0
//! electrons, s=1 ions) on the lower face of cell (k,j,i) in direction `dir` (0=x1,
//! 1=x2, 2=x3), built exactly like the single-T flux -- two-point normal derivative,
//! Sharma-Hammett (VL4) limited transverse derivatives, Larsen-capped parallel flux --
//! but on that species' own temperature TempS(s) and coefficients kappa_s(T_s).
//! `len[d]` is the physical length dividing the d-difference (face-normal spacing for
//! d==dir, the transverse widths otherwise); `act[d]` marks the active dimensions.
//! `ts(m,s,k,j,i)` holds TempS(s) per cell, filled once per OperatorAction (#281).
KOKKOS_INLINE_FUNCTION
Real SpeciesFaceFlux(const anisocond::AnisoCondParams &par, int s,
                     const DvceArray5D<Real> &ts,
                     int m, int k, int j, int i, int dir, const Real len[3],
                     const bool act[3], const Real bh[3], Real bmag, Real rho_f) {
  const Real tiny = 1.0e-30;
  // unit offsets (dk,dj,di) per direction
  const int ok[3] = {0, 0, 1}, oj[3] = {0, 1, 0}, oi[3] = {1, 0, 0};
  const int kl = k - ok[dir], jl = j - oj[dir], il = i - oi[dir];
  Real tr = ts(m,s,k,j,i);
  Real tl = ts(m,s,kl,jl,il);
  Real g[3] = {0.0, 0.0, 0.0};
  g[dir] = (tr - tl)/len[dir];
  for (int d = 0; d < 3; ++d) {
    if (d == dir || !act[d]) continue;
    Real fr = ts(m,s,k+ok[d],j+oj[d],i+oi[d]) - tr;
    Real br = tr - ts(m,s,k-ok[d],j-oj[d],i-oi[d]);
    Real fl = ts(m,s,kl+ok[d],jl+oj[d],il+oi[d]) - tl;
    Real bl = tl - ts(m,s,kl-ok[d],jl-oj[d],il-oi[d]);
    g[d] = anisocond::VL4(fr, br, fl, bl)/len[d];
  }
  Real t_f = 0.5*(tl + tr);
  Real kpar, kperp;
  anisocond::SpeciesConductivities(par, s, rho_f, t_f, bmag, kpar, kperp);
  Real bdg = bh[0]*g[0] + bh[1]*g[1] + bh[2]*g[2];
  Real kpar_eff = kpar;
  const Real vfs = (s == 0) ? par.vfs : par.vfs_i;   // #281: species Larsen speed
  if (vfs > 0.0) {
    Real R = 3.0*kpar*Kokkos::fabs(bdg)/(vfs*Kokkos::fmax(t_f, tiny));
    kpar_eff = 3.0*kpar*anisocond::LarsenLimiter(R, par.nlarsen);
  }
  return -(kperp*g[dir] + (kpar_eff - kperp)*bh[dir]*bdg);
}

//----------------------------------------------------------------------------------------
//! \brief AnisotropicConductionOperator constructor.

AnisotropicConductionOperator::AnisotropicConductionOperator(MeshBlockPack *pp,
  ParameterInput *pin, const DvceArray5D<Real> &cons, const DvceArray5D<Real> &bcc,
  Real gamma, const anisocond::AnisoCondParams &par,
  const anisocond::EosAwareTemp &etemp) :
  pmy_pack(pp),
  cons_(cons),
  bcc_(bcc),
  gamma_(gamma),
  par_(par),
  etemp_(etemp),
  hflx_("aniso_cond_hflx", cons.extent_int(0), cons.extent_int(1),
        cons.extent_int(2), cons.extent_int(3), cons.extent_int(4)),
  pbval_(nullptr),
  coarse_("aniso_cond_coarse", 1, 1, 1, 1, 1),
  pbval_flux_(nullptr),
  tsp_("aniso_cond_tsp", 1, 1, 1, 1, 1) {
  // The ideal-gamma temperature fallback always uses THIS operator's gamma, so a caller
  // that constructs the operator with the default EosAwareTemp() (no eos-aware override,
  // gm1 unset) still recovers the correct T=(gamma-1)eint/rho -- byte-identical to the
  // pre-#183 TempMHD.  An EOS-aware caller (maglif, #183) leaves eos_aware=true and the
  // tabulated closure is used instead; gm1 is then irrelevant but kept consistent.
  etemp_.gm1 = gamma - 1.0;
  const int nvar = cons.extent_int(1);
  // #281 per-cell species-temperature scratch (two-temperature conduction only)
  if (etemp_.two_temp) {
    Kokkos::realloc(tsp_, cons.extent_int(0), 2, cons.extent_int(2), cons.extent_int(3),
                    cons.extent_int(4));
  }
  // own boundary-values object for the per-substage neighbour ghost exchange: unique MPI
  // communicator for this operator's exchange, buffers sized to the diffused field's
  // variable width (#112/[A5]).  Only built when `pin` is supplied (the production
  // wiring); legacy single-block-only callers may pass nullptr to skip it.
  if (pin != nullptr) {
    pbval_ = new MeshBoundaryValuesCC(pp, pin, false);
    pbval_->InitializeBuffers(nvar);
  }
  // coarse-mesh scratch (only meaningful with SMR/AMR; left 1^5 on a uniform grid, where
  // SyncParabolicGhosts never touches it)
  if (pp->pmesh->multilevel) {
    auto &indcs = pp->pmesh->mb_indcs;
    int n_ccells1 = indcs.cnx1 + 2*(indcs.ng);
    int n_ccells2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int n_ccells3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_, cons.extent_int(0), nvar, n_ccells3, n_ccells2, n_ccells1);
    // On a multilevel (SMR/AMR) mesh, register the heat flux for the conservative
    // fine->coarse flux correction (#33), so conducted energy conserves across refinement
    // boundaries.  (pin is unused by the boundary-values constructor.)
    pbval_flux_ = new MeshBoundaryValuesCC(pp, nullptr, false);
    pbval_flux_->InitializeBuffers(hflx_.x1f.extent_int(1));
    if (pbval_ != nullptr) {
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
}

//----------------------------------------------------------------------------------------
//! \brief AnisotropicConductionOperator destructor.

AnisotropicConductionOperator::~AnisotropicConductionOperator() {
  if (pbval_ != nullptr) { delete pbval_; }
  if (pbval_flux_ != nullptr) { delete pbval_flux_; }
}

//----------------------------------------------------------------------------------------
//! \fn void AnisotropicConductionOperator::OperatorAction()
//! \brief M(u): write anisotropic heat-flux divergence into rhs_out(IEN), 0 elsewhere.
//! With the #232 two_temp gate the flux is the sum of an electron flux (on grad T_e,
//! kappa_e(T_e)) and an ion flux (on grad T_i, kappa_i(T_i)); the electron flux is also
//! differenced into rhs_out(e_ele), so e_ion (by subtraction) gets exactly the ion flux.
//! Per face: the face-normal dT is the direct two-point difference; the transverse dT are
//! Sharma-Hammett van-Leer-limited (VL4) so heat cannot leak across field lines; the
//! field-aligned flux is capped at the free-streaming limit by the Larsen limiter.

void AnisotropicConductionOperator::OperatorAction(const DvceArray5D<Real> &u_in,
  DvceArray5D<Real> &rhs_out) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nx1 = indcs.nx1;
  auto size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto par = par_;
  auto etemp = etemp_;
  auto bcc = bcc_;
  auto &flx1 = hflx_.x1f;
  auto &flx2 = hflx_.x2f;
  auto &flx3 = hflx_.x3f;
  bool x2on = pmy_pack->pmesh->multi_d;  // x2 active (not in the (r,z) mode)
  bool x3on = pmy_pack->pmesh->three_d;  // x3 active
  const Real tiny = 1.0e-30;
  // #232 two-temperature conduction: per-species fluxes, electron flux also into e_ele.
  const bool two_t = etemp_.two_temp;
  const int eidx = etemp_.eele_idx;
  const bool act[3] = {true, x2on, x3on};
  // #281: species temperatures once per cell (TempS is a table inversion on the
  // tabulated path; the face kernels read each cell's T_s up to ~10 times).  Filled over
  // the active cells plus one ghost layer in each active direction (a superset of the
  // cells the face stencils read).  The values are the ones TempS returns, so the fluxes
  // agree with the inline evaluation (bit-identical on the CPU legs checked; at most
  // round-off where a compiler contracts the two code paths differently).
  // ExplicitStableDt keeps its own per-cell TempS: it runs on the live cons_, not on the
  // RKL2 stage state this scratch holds.
  auto tsp = tsp_;
  if (two_t) {
    const int il = is - 1, iu = ie + 1;
    const int jl = act[1] ? js - 1 : js, ju = act[1] ? je + 1 : je;
    const int kl = act[2] ? ks - 1 : ks, ku = act[2] ? ke + 1 : ke;
    par_for("aniso_tsp", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      tsp(m,0,k,j,i) = etemp.TempS(0, u_in, bcc, m, k, j, i);
      tsp(m,1,k,j,i) = etemp.TempS(1, u_in, bcc, m, k, j, i);
    });
  }

  // rhs_out is fully overwritten: zero every conserved component first, so the components
  // this operator does not evolve (everything but IEN) carry M = 0 and the RKL2 recursion
  // leaves them frozen (operator-split frozen background).
  Kokkos::deep_copy(rhs_out, 0.0);

  // device closure: field-aligned flux component along direction `dir` (1,2,3) at a face,
  // given the face-normal derivative `dndir` and the two transverse derivatives, the
  // face-averaged state (rho_f,T_f) and the face-averaged B components.
  // x1 heat flux on the i-face.
  par_for("aniso_flx1", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // physical phi-gradient at the i-face uses the arc length at the FACE radius rface
    // (Edge2Length = rface*dx2 in cylindrical; = dx2 in Cartesian -> byte-identical).
    Real rface = 0.0;
    if (csys != CoordSystem::cartesian) {
      rface = LeftEdgeX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    }
    if (two_t) {   // #232: per-species fluxes (gate off => the single-T path below)
      Real b[3] = {0.5*(bcc(m,IBX,k,j,i-1) + bcc(m,IBX,k,j,i)),
                   0.5*(bcc(m,IBY,k,j,i-1) + bcc(m,IBY,k,j,i)),
                   0.5*(bcc(m,IBZ,k,j,i-1) + bcc(m,IBZ,k,j,i))};
      Real bm = Kokkos::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]);
      Real ib = (bm > tiny) ? 1.0/bm : 0.0;
      Real bh[3] = {b[0]*ib, b[1]*ib, b[2]*ib};
      Real rho_f = 0.5*(u_in(m,IDN,k,j,i-1) + u_in(m,IDN,k,j,i));
      Real len[3] = {size.d_view(m).dx1, Edge2Length(csys, size.d_view(m).dx2, rface),
                     size.d_view(m).dx3};
      Real fe = SpeciesFaceFlux(par, 0, tsp, m, k, j, i, 0, len, act, bh, bm,
                                rho_f);
      Real fi = SpeciesFaceFlux(par, 1, tsp, m, k, j, i, 0, len, act, bh, bm,
                                rho_f);
      flx1(m,IEN,k,j,i)  = fe + fi;
      flx1(m,eidx,k,j,i) = fe;
      return;
    }
    Real tl = etemp.Temp(u_in, bcc, m, k, j, i-1);
    Real tr = etemp.Temp(u_in, bcc, m, k, j, i);
    Real dtdx1 = (tr - tl)/size.d_view(m).dx1;
    Real dtdx2 = 0.0, dtdx3 = 0.0;
    if (x2on) {
      Real fr = etemp.Temp(u_in,bcc,m,k,j+1,i)   - tr;
      Real br = tr - etemp.Temp(u_in,bcc,m,k,j-1,i);
      Real fl = etemp.Temp(u_in,bcc,m,k,j+1,i-1) - tl;
      Real bl = tl - etemp.Temp(u_in,bcc,m,k,j-1,i-1);
      dtdx2 = anisocond::VL4(fr, br, fl, bl)/Edge2Length(csys, size.d_view(m).dx2, rface);
    }
    if (x3on) {
      Real fr = etemp.Temp(u_in,bcc,m,k+1,j,i)   - tr;
      Real br = tr - etemp.Temp(u_in,bcc,m,k-1,j,i);
      Real fl = etemp.Temp(u_in,bcc,m,k+1,j,i-1) - tl;
      Real bl = tl - etemp.Temp(u_in,bcc,m,k-1,j,i-1);
      dtdx3 = anisocond::VL4(fr, br, fl, bl)/size.d_view(m).dx3;
    }
    Real bx = 0.5*(bcc(m,IBX,k,j,i-1) + bcc(m,IBX,k,j,i));
    Real by = 0.5*(bcc(m,IBY,k,j,i-1) + bcc(m,IBY,k,j,i));
    Real bz = 0.5*(bcc(m,IBZ,k,j,i-1) + bcc(m,IBZ,k,j,i));
    Real bmag = Kokkos::sqrt(bx*bx + by*by + bz*bz);
    Real rho_f = 0.5*(u_in(m,IDN,k,j,i-1) + u_in(m,IDN,k,j,i));
    Real t_f = 0.5*(tl + tr);
    Real kpar, kperp;
    anisocond::Conductivities(par, rho_f, t_f, bmag, kpar, kperp);
    Real ib = (bmag > tiny) ? 1.0/bmag : 0.0;
    Real hx = bx*ib, hy = by*ib, hz = bz*ib;
    Real bdg = hx*dtdx1 + hy*dtdx2 + hz*dtdx3;          // bhat . grad T
    Real kpar_eff = kpar;
    if (par.vfs > 0.0) {
      Real R = 3.0*kpar*Kokkos::fabs(bdg)/(par.vfs*Kokkos::fmax(t_f, tiny));
      kpar_eff = 3.0*kpar*anisocond::LarsenLimiter(R, par.nlarsen);
    }
    flx1(m,IEN,k,j,i) = -(kperp*dtdx1 + (kpar_eff - kperp)*hx*bdg);
  });

  if (x2on) {
    par_for("aniso_flx2", DevExeSpace(), 0, nmb1, ks, ke, js, je+1, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      // physical phi-gradient on the j-face uses the arc length at the cell-center radius
      // x1v (CenterWidth2 = x1v*dx2 in cylindrical; = dx2 in Cartesian -> bit-identical).
      Real x1v = 0.0;
      if (csys != CoordSystem::cartesian) {
        x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      }
      if (two_t) {   // #232: per-species fluxes (gate off => the single-T path below)
        Real b[3] = {0.5*(bcc(m,IBX,k,j-1,i) + bcc(m,IBX,k,j,i)),
                     0.5*(bcc(m,IBY,k,j-1,i) + bcc(m,IBY,k,j,i)),
                     0.5*(bcc(m,IBZ,k,j-1,i) + bcc(m,IBZ,k,j,i))};
        Real bm = Kokkos::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]);
        Real ib = (bm > tiny) ? 1.0/bm : 0.0;
        Real bh[3] = {b[0]*ib, b[1]*ib, b[2]*ib};
        Real rho_f = 0.5*(u_in(m,IDN,k,j-1,i) + u_in(m,IDN,k,j,i));
        Real len[3] = {size.d_view(m).dx1, CenterWidth2(csys, size.d_view(m).dx2, x1v),
                       size.d_view(m).dx3};
        Real fe = SpeciesFaceFlux(par, 0, tsp, m, k, j, i, 1, len, act, bh, bm,
                                  rho_f);
        Real fi = SpeciesFaceFlux(par, 1, tsp, m, k, j, i, 1, len, act, bh, bm,
                                  rho_f);
        flx2(m,IEN,k,j,i)  = fe + fi;
        flx2(m,eidx,k,j,i) = fe;
        return;
      }
      Real tl = etemp.Temp(u_in, bcc, m, k, j-1, i);
      Real tr = etemp.Temp(u_in, bcc, m, k, j, i);
      Real dtdx2 = (tr - tl)/CenterWidth2(csys, size.d_view(m).dx2, x1v);
      Real fr = etemp.Temp(u_in,bcc,m,k,j,i+1)   - tr;
      Real br = tr - etemp.Temp(u_in,bcc,m,k,j,i-1);
      Real fl = etemp.Temp(u_in,bcc,m,k,j-1,i+1) - tl;
      Real bl = tl - etemp.Temp(u_in,bcc,m,k,j-1,i-1);
      Real dtdx1 = anisocond::VL4(fr, br, fl, bl)/size.d_view(m).dx1;
      Real dtdx3 = 0.0;
      if (x3on) {
        Real fr3 = etemp.Temp(u_in,bcc,m,k+1,j,i)   - tr;
        Real br3 = tr - etemp.Temp(u_in,bcc,m,k-1,j,i);
        Real fl3 = etemp.Temp(u_in,bcc,m,k+1,j-1,i) - tl;
        Real bl3 = tl - etemp.Temp(u_in,bcc,m,k-1,j-1,i);
        dtdx3 = anisocond::VL4(fr3, br3, fl3, bl3)/size.d_view(m).dx3;
      }
      Real bx = 0.5*(bcc(m,IBX,k,j-1,i) + bcc(m,IBX,k,j,i));
      Real by = 0.5*(bcc(m,IBY,k,j-1,i) + bcc(m,IBY,k,j,i));
      Real bz = 0.5*(bcc(m,IBZ,k,j-1,i) + bcc(m,IBZ,k,j,i));
      Real bmag = Kokkos::sqrt(bx*bx + by*by + bz*bz);
      Real rho_f = 0.5*(u_in(m,IDN,k,j-1,i) + u_in(m,IDN,k,j,i));
      Real t_f = 0.5*(tl + tr);
      Real kpar, kperp;
      anisocond::Conductivities(par, rho_f, t_f, bmag, kpar, kperp);
      Real ib = (bmag > tiny) ? 1.0/bmag : 0.0;
      Real hx = bx*ib, hy = by*ib, hz = bz*ib;
      Real bdg = hx*dtdx1 + hy*dtdx2 + hz*dtdx3;
      Real kpar_eff = kpar;
      if (par.vfs > 0.0) {
        Real R = 3.0*kpar*Kokkos::fabs(bdg)/(par.vfs*Kokkos::fmax(t_f, tiny));
        kpar_eff = 3.0*kpar*anisocond::LarsenLimiter(R, par.nlarsen);
      }
      flx2(m,IEN,k,j,i) = -(kperp*dtdx2 + (kpar_eff - kperp)*hy*bdg);
    });
  }
  if (x3on) {
    par_for("aniso_flx3", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      // physical phi-gradient on the k-face uses the arc length at the cell-center radius
      // x1v (CenterWidth2 = x1v*dx2 in cylindrical; = dx2 in Cartesian -> bit-identical).
      Real x1v = 0.0;
      if (csys != CoordSystem::cartesian) {
        x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      }
      if (two_t) {   // #232: per-species fluxes (gate off => the single-T path below)
        Real b[3] = {0.5*(bcc(m,IBX,k-1,j,i) + bcc(m,IBX,k,j,i)),
                     0.5*(bcc(m,IBY,k-1,j,i) + bcc(m,IBY,k,j,i)),
                     0.5*(bcc(m,IBZ,k-1,j,i) + bcc(m,IBZ,k,j,i))};
        Real bm = Kokkos::sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]);
        Real ib = (bm > tiny) ? 1.0/bm : 0.0;
        Real bh[3] = {b[0]*ib, b[1]*ib, b[2]*ib};
        Real rho_f = 0.5*(u_in(m,IDN,k-1,j,i) + u_in(m,IDN,k,j,i));
        Real len[3] = {size.d_view(m).dx1, CenterWidth2(csys, size.d_view(m).dx2, x1v),
                       size.d_view(m).dx3};
        Real fe = SpeciesFaceFlux(par, 0, tsp, m, k, j, i, 2, len, act, bh, bm,
                                  rho_f);
        Real fi = SpeciesFaceFlux(par, 1, tsp, m, k, j, i, 2, len, act, bh, bm,
                                  rho_f);
        flx3(m,IEN,k,j,i)  = fe + fi;
        flx3(m,eidx,k,j,i) = fe;
        return;
      }
      Real tl = etemp.Temp(u_in, bcc, m, k-1, j, i);
      Real tr = etemp.Temp(u_in, bcc, m, k, j, i);
      Real dtdx3 = (tr - tl)/size.d_view(m).dx3;
      Real fr1 = etemp.Temp(u_in,bcc,m,k,j,i+1)   - tr;
      Real br1 = tr - etemp.Temp(u_in,bcc,m,k,j,i-1);
      Real fl1 = etemp.Temp(u_in,bcc,m,k-1,j,i+1) - tl;
      Real bl1 = tl - etemp.Temp(u_in,bcc,m,k-1,j,i-1);
      Real dtdx1 = anisocond::VL4(fr1, br1, fl1, bl1)/size.d_view(m).dx1;
      Real dtdx2 = 0.0;  // no phi-gradient in the 2D (r,z) mode (x2 inactive)
      if (x2on) {
        Real fr2 = etemp.Temp(u_in,bcc,m,k,j+1,i)   - tr;
        Real br2 = tr - etemp.Temp(u_in,bcc,m,k,j-1,i);
        Real fl2 = etemp.Temp(u_in,bcc,m,k-1,j+1,i) - tl;
        Real bl2 = tl - etemp.Temp(u_in,bcc,m,k-1,j-1,i);
        dtdx2 = anisocond::VL4(fr2, br2, fl2, bl2)
              /CenterWidth2(csys, size.d_view(m).dx2, x1v);
      }
      Real bx = 0.5*(bcc(m,IBX,k-1,j,i) + bcc(m,IBX,k,j,i));
      Real by = 0.5*(bcc(m,IBY,k-1,j,i) + bcc(m,IBY,k,j,i));
      Real bz = 0.5*(bcc(m,IBZ,k-1,j,i) + bcc(m,IBZ,k,j,i));
      Real bmag = Kokkos::sqrt(bx*bx + by*by + bz*bz);
      Real rho_f = 0.5*(u_in(m,IDN,k-1,j,i) + u_in(m,IDN,k,j,i));
      Real t_f = 0.5*(tl + tr);
      Real kpar, kperp;
      anisocond::Conductivities(par, rho_f, t_f, bmag, kpar, kperp);
      Real ib = (bmag > tiny) ? 1.0/bmag : 0.0;
      Real hx = bx*ib, hy = by*ib, hz = bz*ib;
      Real bdg = hx*dtdx1 + hy*dtdx2 + hz*dtdx3;
      Real kpar_eff = kpar;
      if (par.vfs > 0.0) {
        Real R = 3.0*kpar*Kokkos::fabs(bdg)/(par.vfs*Kokkos::fmax(t_f, tiny));
        kpar_eff = 3.0*kpar*anisocond::LarsenLimiter(R, par.nlarsen);
      }
      flx3(m,IEN,k,j,i) = -(kperp*dtdx3 + (kpar_eff - kperp)*hz*bdg);
    });
  }

  // INSULATED boundary: zero out the heat flux on the true domain-boundary faces ONLY.
  // For anisotropic conduction the parallel flux has a normal component (b_normal != 0)
  // even when the temperature gradient normal to the boundary vanishes (zero-gradient
  // ghost fill), so the ConductionOperator-style ghost-only BC does NOT close the box.
  // Setting the boundary face flux to 0 makes the operator energy-conserving at an
  // insulated outer edge (the "insulated box" the ring run + cosine-eigenmode oracle
  // assume).  On a multi-block / AMR / MPI run only TRUE domain faces are zeroed
  // (InsulatingBdry); internal block faces (`block`) and periodic faces keep the computed
  // flux, so heat conducts across them after the SyncParabolicGhosts neighbour exchange
  // refreshes their ghosts (#112/[A5]).  On a single block every face is a domain
  // boundary, so the behaviour is byte-identical to the previous unconditional zeroing.
  auto mbbcs = pmy_pack->pmb->mb_bcs;
  par_for("aniso_zerobflx1", DevExeSpace(), 0, nmb1, ks, ke, js, je,
  KOKKOS_LAMBDA(const int m, const int k, const int j) {
    if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::inner_x1))) {
      flx1(m,IEN,k,j,is)   = 0.0;
      if (two_t) { flx1(m,eidx,k,j,is)   = 0.0; }
    }
    if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::outer_x1))) {
      flx1(m,IEN,k,j,ie+1) = 0.0;
      if (two_t) { flx1(m,eidx,k,j,ie+1) = 0.0; }
    }
  });
  if (x2on) {
    par_for("aniso_zerobflx2", DevExeSpace(), 0, nmb1, ks, ke, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int i) {
      if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::inner_x2))) {
        flx2(m,IEN,k,js,i)   = 0.0;
        if (two_t) { flx2(m,eidx,k,js,i)   = 0.0; }
      }
      if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::outer_x2))) {
        flx2(m,IEN,k,je+1,i) = 0.0;
        if (two_t) { flx2(m,eidx,k,je+1,i) = 0.0; }
      }
    });
  }
  if (x3on) {
    par_for("aniso_zerobflx3", DevExeSpace(), 0, nmb1, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int j, const int i) {
      if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::inner_x3))) {
        flx3(m,IEN,ks,j,i)   = 0.0;
        if (two_t) { flx3(m,eidx,ks,j,i)   = 0.0; }
      }
      if (InsulatingBdry(mbbcs.d_view(m,BoundaryFace::outer_x3))) {
        flx3(m,IEN,ke+1,j,i) = 0.0;
        if (two_t) { flx3(m,eidx,ke+1,j,i) = 0.0; }
      }
    });
  }

  // conservative fine->coarse flux correction at SMR/AMR level boundaries (#33): replace
  // the coarse-side boundary face flux with the restricted (area-averaged) fine flux.
  // No-op on a uniform mesh.
  if (pbval_flux_ != nullptr) { pbval_flux_->CorrectFlux(hflx_); }

  // dE/dt = -div(F): difference the face heat fluxes through the geometry accessors,
  // exactly as the hydro/MHD RKUpdate and ConductionOperator do.
  par_for("aniso_div", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // cylindrical radial face radii / cell-center radius weight the conservative flux
    // divergence; computed off the Cartesian path so Cartesian stays byte-identical.
    Real rm = 0.0, rp = 0.0, x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      rm  = LeftEdgeX(i-is,   nx1, x1min, x1max);
      rp  = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      x1v = CellCenterX(i-is,  nx1, x1min, x1max);
    }
    Real divf = FluxDivX1(csys, flx1(m,IEN,k,j,i), flx1(m,IEN,k,j,i+1),
                          size.d_view(m).dx1, rm, rp);
    if (x2on) {
      divf += FluxDivX2(csys, flx2(m,IEN,k,j,i), flx2(m,IEN,k,j+1,i),
                        size.d_view(m).dx2, x1v);
    }
    if (x3on) {
      divf += FluxDivX3(csys, flx3(m,IEN,k,j,i), flx3(m,IEN,k+1,j,i),
                        size.d_view(m).dx3);
    }
    rhs_out(m,IEN,k,j,i) = -divf;
    // #232: electron flux divergence onto the e_ele scalar (same geometry).
    if (two_t) {
      Real divf_e = FluxDivX1(csys, flx1(m,eidx,k,j,i), flx1(m,eidx,k,j,i+1),
                              size.d_view(m).dx1, rm, rp);
      if (x2on) {
        divf_e += FluxDivX2(csys, flx2(m,eidx,k,j,i), flx2(m,eidx,k,j+1,i),
                            size.d_view(m).dx2, x1v);
      }
      if (x3on) {
        divf_e += FluxDivX3(csys, flx3(m,eidx,k,j,i), flx3(m,eidx,k+1,j,i),
                            size.d_view(m).dx3);
      }
      rhs_out(m,eidx,k,j,i) = -divf_e;
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn Real AnisotropicConductionOperator::ExplicitStableDt()
//! \brief Forward-Euler stability dt = fac * min(dx^2 rho/(kappa_par (gamma-1))); the
//! parallel conductivity is the most restrictive coefficient for anisotropic diffusion.
//! With #232 two-temperature conduction: fac * min over species of
//! dx^2 (d e_s/d T_s)/kappa_par,s(T_s).

Real AnisotropicConductionOperator::ExplicitStableDt() {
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
  auto &u = cons_;
  auto bcc = bcc_;
  auto par = par_;
  auto etemp = etemp_;
  Real gm1 = gamma_ - 1.0;
  // 1/(2*number of active directions); the 2D (r,z) mode (three_d && !multi_d) is 2D
  Real fac = (three_d && multi_d) ? (1.0/6.0) : ((multi_d || three_d) ? 0.25 : 0.5);
  const Real tiny = 1.0e-30;
  const bool two_t = etemp.two_temp;   // #232

  Real dtnew = static_cast<Real>(std::numeric_limits<float>::max());
  Kokkos::parallel_reduce("aniso_newdt", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &min_dt) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real rho = u(m,IDN,k,j,i);
    Real bmag = Kokkos::sqrt(SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i))
                           + SQR(bcc(m,IBZ,k,j,i)));
    // physical cell-center widths (cylindrical x2 width = x1v*dx2); reduce to dx in
    // Cartesian -> byte-identical there.
    Real x1v = 0.0;
    if (csys != CoordSystem::cartesian) {
      x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    }
    Real w1 = CenterWidth1(csys, size.d_view(m).dx1);
    Real w2 = CenterWidth2(csys, size.d_view(m).dx2, x1v);
    Real w3 = CenterWidth3(csys, size.d_view(m).dx3);
    if (two_t) {
      // #232: each species diffuses its own energy, diffusivity kappa_s/(d e_s/d T_s),
      // with the heat capacity of its closure (tabulated c_v,s carries a 0.5 safety
      // factor: the table's c_v and the slope of its interpolated e(T) differ between
      // nodes, and c_v is frozen at the start-of-step state).
      Real wmin2 = SQR(w1);
      if (multi_d) { wmin2 = fmin(wmin2, SQR(w2)); }
      if (three_d) { wmin2 = fmin(wmin2, SQR(w3)); }
      for (int s = 0; s < 2; ++s) {
        Real ts = etemp.TempS(s, u, bcc, m, k, j, i);
        Real kps, kts;
        anisocond::SpeciesConductivities(par, s, rho, ts, bmag, kps, kts);
        if (kps <= 0.0) continue;
        Real cvs = etemp.HeatCapS(s, rho, ts);
        if (etemp.eos_aware) { cvs *= 0.5; }
        min_dt = fmin(min_dt, wmin2*Kokkos::fmax(cvs, tiny)/kps);
      }
      return;
    }
    Real tcode = etemp.Temp(u, bcc, m, k, j, i);
    Real kpar, kperp;
    anisocond::Conductivities(par, rho, tcode, bmag, kpar, kperp);
    Real kuse = Kokkos::fmax(kpar, tiny);
    min_dt = fmin(min_dt, SQR(w1)*rho/(kuse*gm1));
    if (multi_d) {
      min_dt = fmin(min_dt, SQR(w2)*rho/(kuse*gm1));
    }
    if (three_d) {
      min_dt = fmin(min_dt, SQR(w3)*rho/(kuse*gm1));
    }
  }, Kokkos::Min<Real>(dtnew));

  return fac*dtnew;
}

//----------------------------------------------------------------------------------------
//! \fn std::int64_t AnisotropicConductionOperator::WarnColdTwoTempStart()
//! \brief #395: warn at start-up when two-temperature conduction on a tabulated EOS
//! starts in cells that are both below kColdEdgeTeV (1 eV) and below Zbar = 1.
//!
//! Basis (numbers on #395, Be-006-imx.cn4, n_i = 1e23 /cc).  The electron conductivity is
//! Spitzer-Braginskii (Braginskii 1965), kappa_e = gamma0 n_e k^2 T_e tau_e / m_e with
//! tau_e ~ T_e^{3/2}/(n_e Z lnL); n_e cancels, so kappa_e ~ gamma0 T_e^{5/2}/(Z lnL). The
//! operator evaluates it at the fixed calibration Z (acond_zbar / si_calib_zbar), while
//! the stability bound uses the table c_v,e, which vanishes with the table Zbar (Zbar =
//! 2.1e-14, c_v,e = 5.3e-7 J/g/eV at the 0.2 eV edge; 6.0e-3 and 2.6e3 J/g/eV at 1.12
//! eV).  The two disagree wherever Zbar < 1 (on Be up to ~10 eV at solid density), but
//! the stiffness blows up below ~1 eV: the electron diffusivity at 0.2 eV is ~7e7 times
//! its 1.12 eV value and the B2 Stage-2 deck ran 30-150x slower than at 1 eV. Using the
//! table Zbar in kappa_e would make it worse (~1/Zbar^2): the physical kappa_e -> 0 needs
//! electron-neutral collisions (e.g. Lee & More 1984, Desjarlais 2001), a material model
//! the owner has ruled out for now.  The owner therefore set 1 eV as the operating floor
//! for decks with two-T conduction (a cost limit, not a validity boundary).  The 1e-6
//! relative margin on the floor only absorbs the e -> T_e table inversion error (relative
//! tolerance kTempRTol = 1e-12, eos_table_3t.hpp), so a cell seeded at exactly 1 eV is
//! not flagged.

std::int64_t AnisotropicConductionOperator::WarnColdTwoTempStart() {
  if (!(etemp_.two_temp && etemp_.eos_aware)) { return 0; }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  const int nmkji = (pmy_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  auto &u = cons_;
  auto bcc = bcc_;
  auto etemp = etemp_;
  const Real t_flag = kColdEdgeTeV*(1.0 - 1.0e-6);

  std::int64_t ncold = 0;
  Real te_min = std::numeric_limits<Real>::max();
  Real zb_min = std::numeric_limits<Real>::max();
  Kokkos::parallel_reduce("aniso_cold_2t", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, std::int64_t &lcold, Real &lte, Real &lzb) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real rho = u(m,IDN,k,j,i);
    Real te = etemp.TempS(0, u, bcc, m, k, j, i);
    Real zb = etemp.table.Zbar(rho, te);
    lte = fmin(lte, te);
    lzb = fmin(lzb, zb);
    if (te < t_flag && zb < 1.0) { lcold += 1; }
  }, Kokkos::Sum<std::int64_t>(ncold), Kokkos::Min<Real>(te_min),
     Kokkos::Min<Real>(zb_min));
  std::int64_t ntot = static_cast<std::int64_t>(nmkji);
#if MPI_PARALLEL_ENABLED
  std::int64_t ibuf[2] = {ncold, ntot};
  MPI_Allreduce(MPI_IN_PLACE, ibuf, 2, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  ncold = ibuf[0]; ntot = ibuf[1];
  Real rbuf[2] = {te_min, zb_min};
  MPI_Allreduce(MPI_IN_PLACE, rbuf, 2, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  te_min = rbuf[0]; zb_min = rbuf[1];
#endif
  if (ncold > 0 && global_variable::my_rank == 0) {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "#395: two-temperature anisotropic conduction (acond_ele_energy) starts"
              << " with " << ncold << " of " << ntot << " cells below "
              << kColdEdgeTeV << " eV with table Zbar < 1 (min T_e = " << te_min
              << " eV, min Zbar = " << zb_min << ")." << std::endl
              << "  Below this operating floor kappa_e (Spitzer-Braginskii at the fixed"
              << " calibration Z) and the table c_v,e -> 0 disagree, there is no"
              << " electron-neutral collision model, and the conduction cost explodes"
              << " (30-150x measured on #395)." << std::endl
              << "  Start every cell of decks with two-T conduction at T >= "
              << kColdEdgeTeV << " eV, including the minimum of a temperature seed"
              << " (docs/verification.md, ADR-0006 Limits, issue #395)." << std::endl;
  }
  return ncold;
}

//----------------------------------------------------------------------------------------
//! \fn void AnisotropicConductionOperator::ApplyBoundary()
//! \brief Refresh the trial state's ghost zones before every M(.) evaluation.  Two steps,
//! in order (mirrors ConductionOperator #108/[A1] and FLDGreyOperator #110/[A3]):
//!  (1) Zero-gradient (insulated) PHYSICAL fill of all ghost zones: ghost cells copy the
//!      nearest active cell.  Combined with OperatorAction's flux zeroing, this is
//!      the insulated-box BC at a true domain edge (zero heat flux out of the box).
//!  (2) The shared multi-block/MPI/AMR neighbour exchange (SyncParabolicGhosts) then
//!      OVERWRITES the ghosts on every INTERNAL block (and coarse/fine) face with the
//!      neighbour's real data, leaving only the true domain ghosts insulated -- so
//!      a block-decomposed run is a single insulated global box and heat conducts across
//!      the internal block boundaries.  On a lone block with no neighbours (or when built
//!      with pin==nullptr) step (2) is a no-op and the behaviour is the original fill.

void AnisotropicConductionOperator::ApplyBoundary(DvceArray5D<Real> &u) {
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

  par_for("aniso_bcx1", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, n3-1, 0, n2-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int g) {
    u(m,n,k,j,is-1-g) = u(m,n,k,j,is);
    u(m,n,k,j,ie+1+g) = u(m,n,k,j,ie);
  });
  if (x2on) {
    int n1 = u.extent_int(4);
    par_for("aniso_bcx2", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, n3-1, 0, ng-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int g, const int i) {
      u(m,n,k,js-1-g,i) = u(m,n,k,js,i);
      u(m,n,k,je+1+g,i) = u(m,n,k,je,i);
    });
  }
  if (x3on) {
    int n1 = u.extent_int(4);
    par_for("aniso_bcx3", DevExeSpace(), 0, nmb1, 0, nvar-1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int g, const int j, const int i) {
      u(m,n,ks-1-g,j,i) = u(m,n,ks,j,i);
      u(m,n,ke+1+g,j,i) = u(m,n,ke,j,i);
    });
  }

  // (2) overwrite internal block-face ghosts (and coarse/fine boundary ghosts under
  // SMR/AMR) with neighbour data via the shared synchronous exchange.  Untouched at true
  // physical boundaries (no neighbour), so those keep the insulated fill from step (1).
  // Skipped only when built with pin==nullptr (legacy single-block-only construction).
  if (pbval_ != nullptr) {
    pbval_->SyncParabolicGhosts(u, coarse_);
    // #411: re-apply the physical fill after the exchange, so corner/edge ghosts where a
    // physical face meets a block face copy the exchanged ghost next to them.
    pbval_->FillPhysicalZeroGradient(u, false);
  }
}
