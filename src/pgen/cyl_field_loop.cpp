//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cyl_field_loop.cpp
//! \brief Advected cylindrical field loop in the (r,phi) plane (ADR-0004 verification,
//!  issue [3b]/#22 -- the field-loop div(B) slice).
//!
//! A weak magnetic field loop, a circle in PHYSICAL (x,y) space centred off the axis, is
//! laid down from a z-directed vector potential A_z(r,phi) and advected by a rigid
//! azimuthal rotation v_phi = Omega*r.  The verification
//! (test_verify_cyl_field_loop_cpu.py) checks that the constrained-transport scheme keeps
//! div(B) at round-off as the loop is advected -- i.e. the cylindrical CT / r-weighted
//! EMF (issue #16) is divergence-preserving.
//!
//! KEY (cylindrical CT consistency): the face field must be the *cylindrical* discrete
//! curl of A so that the finite-volume div(B) operator annihilates it identically.  For a
//! loop in the r-phi plane (only A_z != 0) the only term that differs from the Cartesian
//! curl is the radial face field, which is the azimuthal derivative of A_z divided by the
//! ARC LENGTH r_face*dphi (Edge2Length at the face radius), not dphi:
//!     B_r   (x1f) = [A_z(j+1) - A_z(j)] / (r_face * dphi)      <-- r-weighted
//!     B_phi (x2f) = -[A_z(i+1) - A_z(i)] / dr                  <-- same as Cartesian
//! This mirrors mhd_ct.cpp's cylindrical B1-from-E3 term (divide the azimuthal E_z
//! difference by Edge2Length at the face radius).  With this div(B)=0 to round-off and CT
//! preserves it.  Run 2-D (r,phi): nx1>1, nx2>1, nx3=1.
//!
//! USER pgen: build with -D PROBLEM=cyl_field_loop (not the default suite binary).

#include <cmath>
#include <cstdlib>   // std::exit
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coord_geometry.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "outputs/outputs.hpp"
#include "pgen.hpp"

//----------------------------------------------------------------------------------------
//! \fn void CylFieldLoopDivBHistory()
//! \brief User history output: max|div(B)| (cylindrical finite-volume divergence) over
//! all ACTIVE cells of all local MeshBlocks, plus the local MeshBlock count.  Enrolled
//! only when <problem> hist_divb=true (the AMR run inputs/cyl_field_loop_amr.athinput);
//! the plain advected-loop input leaves it off, so the #22 verification is unchanged.
//!
//! This is the AMR div(B) probe for issue #38: history output is divergence/AMR-safe (a
//! reduction, unlike the gridded derived-variable dump), so it reports div(B) cleanly
//! after AMR creates a fine block via RefineFC's prolongation.  "max-divb", the (r,z)
//! "bphi-copy"/"divb-ghost" and "divb-gface" (both modes) are marked SetMax, so
//! history.cpp takes the global maximum across ranks (#357, #410); "nmb" and "mass" are
//! summed (total block count / mass).  The div(B) formula mirrors the cyl mhd_divb
//! derived variable (src/outputs/derived_variables.cpp), an independent oracle.

namespace {
bool hist_gface_ = false;   // face-ghost div(B) column (#363, (r,z) #375), default off
}  // namespace

void CylFieldLoopDivBHistory(HistoryData *pdata, Mesh *pm) {
  pdata->nhist = 2;
  pdata->label[0] = "max-divb";
  pdata->label[1] = "nmb";

  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nx1 = indcs.nx1;
  bool multi_d = pm->multi_d;
  bool three_d = pm->three_d;
  int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto b0 = pmbp->pmhd->b0;
  auto csys = pmbp->pcoord->coord_system;

  const int ni  = (ie - is + 1);
  const int nji = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real maxdivb = 0.0;
  Kokkos::parallel_reduce("cylfl_divb_hist",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &lmax) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;
    Real x1min = size.d_view(m).x1min;
    Real x1max = size.d_view(m).x1max;
    Real rm = LeftEdgeX(i  -is, nx1, x1min, x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
    Real vol = CellVolume(csys, dx1, dx2, dx3, rm, rp);
    Real divb = (Face1Area(csys, dx2, dx3, rp)*b0.x1f(m,k,j,i+1)
               - Face1Area(csys, dx2, dx3, rm)*b0.x1f(m,k,j,i))/vol;
    if (multi_d) {
      divb += Face2Area(csys, dx1, dx3)*(b0.x2f(m,k,j+1,i) - b0.x2f(m,k,j,i))/vol;
    }
    if (three_d) {
      divb += Face3Area(csys, dx1, dx2, rm, rp)
              *(b0.x3f(m,k+1,j,i) - b0.x3f(m,k,j,i))/vol;
    }
    lmax = fmax(lmax, fabs(divb));
  }, Kokkos::Max<Real>(maxdivb));

  pdata->hdata[0] = maxdivb;
  pdata->hdata[1] = static_cast<Real>(nmb);
  pdata->SetMax(0);  // #357: global max across ranks (nmb stays a SUM)

  // 2D (r,z) mode (ADR-0016): also the total mass sum(rho*V) with the cylindrical cell
  // volume, a conservation probe of the (r,z) restriction and flux correction under AMR
  // (summed over ranks by the history reduction).  Off in the (r,phi) runs (unchanged).
  if (pm->rz_d) {
    auto u0 = pmbp->pmhd->u0;
    Real mass = 0.0;
    Kokkos::parallel_reduce("cylfl_mass_hist",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
    KOKKOS_LAMBDA(const int idx, Real &lsum) {
      int m = idx/nkji;
      int kji = idx - m*nkji;
      int k = kji/nji;
      int ji = kji - k*nji;
      int j = ji/ni;
      int i = (ji - j*ni) + is;
      j += js;
      k += ks;
      Real x1min = size.d_view(m).x1min;
      Real x1max = size.d_view(m).x1max;
      Real rm = LeftEdgeX(i  -is, nx1, x1min, x1max);
      Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      lsum += u0(m,IDN,k,j,i)*CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                         size.d_view(m).dx3, rm, rp);
    }, Kokkos::Sum<Real>(mass));
    pdata->nhist = 3;
    pdata->label[2] = "mass";
    pdata->hdata[2] = mass;

    // #309 item 8 (#346): in (r,z) the one azimuthal face is stored twice, b0.x2f(j=js)
    // and b0.x2f(j = je+1) (the phi-periodic copy).  Max |difference| over the active
    // cells: any regrid or update path that writes one copy and not the other shows up.
    auto bx2f = b0.x2f;
    Real bphi_copy = 0.0;
    Kokkos::parallel_reduce("cylfl_bphi_copy",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
    KOKKOS_LAMBDA(const int idx, Real &lmax) {
      int m = idx/nkji;
      int kji = idx - m*nkji;
      int k = kji/nji;
      int ji = kji - k*nji;
      int i = (ji - (ji/ni)*ni) + is;
      k += ks;
      lmax = fmax(lmax, fabs(bx2f(m,k,js,i) - bx2f(m,k,je+1,i)));
    }, Kokkos::Max<Real>(bphi_copy));

    // #309 item 7 (#346): max |div(B)| over the GHOST cells inside the domain (r_min <=
    // r_-, r_+ <= r_max; z periodic: every z ghost is interior).  At a fine/coarse
    // boundary these are filled by the (r,z) divergence-preserving prolongation
    // (ProlongFC*RZ) with its r-weights; between same-level blocks by copies.  Either
    // way the cylindrical FV div(B) of a ghost cell is zero to round-off (Toth & Roe
    // 2002, JCP 180, 736, the property the prolongation is built to keep), so a wrong
    // ghost weight shows up here even though the active-cell div(B) cannot see it.
    const int ng = indcs.ng;
    const int n1 = nx1 + 2*ng;
    const int n3 = (ke - ks + 1) + 2*ng;
    const Real rmin_mesh = pm->mesh_size.x1min, rmax_mesh = pm->mesh_size.x1max;
    // With <problem> hist_gface = true (#375) also the maximum over the FACE ghost cells
    // only (out of range in r or in z, not both): the face ghosts measure the copies of
    // the shared faces.  (divb-ghost also covers the edge/corner ghosts, which are
    // div-free next to a coarser face neighbour since #393.)
    Real divb_ghost = 0.0, divb_gface = 0.0;
    Kokkos::parallel_reduce("cylfl_divb_ghost",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*n3*n1),
    KOKKOS_LAMBDA(const int idx, Real &lmax, Real &lfmax) {
      int m = idx/(n3*n1);
      int k = (idx - m*n3*n1)/n1;
      int i = idx - m*n3*n1 - k*n1;
      const bool active = (i >= is && i <= ie && k >= ks && k <= ke);
      Real dx1 = size.d_view(m).dx1;
      Real x1min = size.d_view(m).x1min;
      Real rm = x1min + static_cast<Real>(i - is)*dx1;
      Real rp = rm + dx1;
      const Real eps = 1.0e-12*dx1;
      if (active || rm < rmin_mesh - eps || rp > rmax_mesh + eps) { return; }
      Real dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;
      Real vol = CellVolume(csys, dx1, dx2, dx3, rm, rp);
      Real divb = (Face1Area(csys, dx2, dx3, rp)*b0.x1f(m,k,js,i+1)
                 - Face1Area(csys, dx2, dx3, rm)*b0.x1f(m,k,js,i))/vol
                + Face3Area(csys, dx1, dx2, rm, rp)
                  *(b0.x3f(m,k+1,js,i) - b0.x3f(m,k,js,i))/vol;
      lmax = fmax(lmax, fabs(divb));
      if (!((i < is || i > ie) && (k < ks || k > ke))) {
        lfmax = fmax(lfmax, fabs(divb));
      }
    }, Kokkos::Max<Real>(divb_ghost), Kokkos::Max<Real>(divb_gface));
    pdata->nhist = 5;
    pdata->label[3] = "bphi-copy";
    pdata->hdata[3] = bphi_copy;
    pdata->label[4] = "divb-ghost";
    pdata->hdata[4] = divb_ghost;
    pdata->SetMax(3);  // #357: both are maxima -> MPI_MAX across ranks
    pdata->SetMax(4);
    if (hist_gface_) {
      pdata->label[5] = "divb-gface";
      pdata->hdata[5] = divb_gface;
      pdata->SetMax(5);
      pdata->nhist = 6;
    }
  }
  // (r,phi) mode with <problem> hist_gface = true (#363): also max|div(B)| over the FACE
  // ghost cells inside the domain (out of the active range in r or in phi, not both;
  // r_min <= r_-, r_+ <= r_max; phi is periodic).  Next to a same-level neighbour such a
  // cell is the neighbour's copy closed by this block's copy of the shared face, so its
  // div(B) is the difference of the two copies over the cell width.  #393: and over the
  // CORNER ghost cells (out of range in both r and phi), column divb-gedge.
  if (!pm->rz_d && hist_gface_) {
    const int ng = indcs.ng;
    const int n1 = nx1 + 2*ng, n2 = indcs.nx2 + 2*ng;
    const Real rmin_mesh = pm->mesh_size.x1min, rmax_mesh = pm->mesh_size.x1max;
    Real divb_gface = 0.0, divb_gedge = 0.0;
    Kokkos::parallel_reduce("cylfl_divb_gface",
    Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*n2*n1),
    KOKKOS_LAMBDA(const int idx, Real &lmax, Real &lemax) {
      int m = idx/(n2*n1);
      int j = (idx - m*n2*n1)/n1;
      int i = idx - m*n2*n1 - j*n1;
      const bool out1 = (i < is || i > ie), out2 = (j < js || j > je);
      if (!out1 && !out2) { return; }   // active cell
      Real dx1 = size.d_view(m).dx1, dx2 = size.d_view(m).dx2;
      Real dx3 = size.d_view(m).dx3;
      Real rm = size.d_view(m).x1min + static_cast<Real>(i - is)*dx1;
      Real rp = rm + dx1;
      const Real eps = 1.0e-12*dx1;
      if (rm < rmin_mesh - eps || rp > rmax_mesh + eps) { return; }
      Real vol = CellVolume(csys, dx1, dx2, dx3, rm, rp);
      Real divb = (Face1Area(csys, dx2, dx3, rp)*b0.x1f(m,ks,j,i+1)
                 - Face1Area(csys, dx2, dx3, rm)*b0.x1f(m,ks,j,i))/vol
                + Face2Area(csys, dx1, dx3)*(b0.x2f(m,ks,j+1,i) - b0.x2f(m,ks,j,i))/vol;
      if (out1 && out2) {
        lemax = fmax(lemax, fabs(divb));
      } else {
        lmax = fmax(lmax, fabs(divb));
      }
    }, Kokkos::Max<Real>(divb_gface), Kokkos::Max<Real>(divb_gedge));
    pdata->label[pdata->nhist] = "divb-gface";
    pdata->hdata[pdata->nhist] = divb_gface;
    pdata->SetMax(pdata->nhist);  // a maximum -> MPI_MAX across ranks (#357), not a SUM
    pdata->nhist += 1;
    pdata->label[pdata->nhist] = "divb-gedge";
    pdata->hdata[pdata->nhist] = divb_gedge;
    pdata->SetMax(pdata->nhist);
    pdata->nhist += 1;
  }
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) { pdata->hdata[n] = 0.0; }
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Initialize the advected cylindrical (r,phi) field loop.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "cyl_field_loop requires an <mhd> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (pmbp->pcoord->coord_system == CoordSystem::cartesian) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "cyl_field_loop requires <coord> system = cylindrical" << std::endl;
    exit(EXIT_FAILURE);
  }

  // Optional: enroll the div(B) history output (used by the AMR verification, issue #38).
  // Default off, so the plain advected-loop run (#22) is unchanged.
  if (pin->GetOrAddBoolean("problem", "hist_divb", false)) {
    user_hist = true;
    user_hist_func = CylFieldLoopDivBHistory;
    hist_gface_ = pin->GetOrAddBoolean("problem", "hist_gface", false);   // #363
    // the (r,z) divb-ghost column counts every z ghost as interior (periodic z only)
    if (pmy_mesh_->rz_d &&
        (pin->GetString("mesh", "ix3_bc") != "periodic" ||
         pin->GetString("mesh", "ox3_bc") != "periodic")) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "cyl_field_loop hist_divb in (r,z) needs periodic z "
                << "(the divb-ghost column treats every z ghost as interior)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // problem parameters (<problem> block)
  Real d0    = pin->GetOrAddReal("problem", "d0", 1.0);      // uniform density
  Real press = pin->GetOrAddReal("problem", "press", 1.0);   // uniform gas pressure
  Real amp   = pin->GetOrAddReal("problem", "amp", 1.0e-3);  // vector-potential amplitude
  Real rad   = pin->GetOrAddReal("problem", "rad", 0.3);     // loop radius (physical)
  Real rc    = pin->GetOrAddReal("problem", "rc", 1.0);      // loop centre radius
  Real phic  = pin->GetOrAddReal("problem", "phic", 0.0);    // loop centre azimuth
  Real omega = pin->GetOrAddReal("problem", "omega", 0.5);   // rigid rotation rate

  Real xc = rc*std::cos(phic);
  Real yc = rc*std::sin(phic);

  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;

  // 2D axisymmetric (r,z) mode (ADR-0016, issues #246/#247): the loop is a circle in the
  // (r,z) plane centred at (rc, zc), laid down from an AZIMUTHAL vector potential
  // A_phi on the x2-directed cell edges (corners (r_f, z_f)).  The face fields are the
  // cylindrical discrete curl (Stokes on each face), which the FV div(B) annihilates
  // identically:
  //   B_r (x1f) = -[A_phi(k+1) - A_phi(k)]/dz
  //   B_z (x3f) = [r_p A_phi(i+1) - r_m A_phi(i)] / [1/2 (r_p^2 - r_m^2)]
  // i.e. exactly the E_phi terms of the cylindrical CT update (mhd_ct.cpp).  The loop is
  // advected axially at v_z = vz (default 0: a static loop).
  if (pmy_mesh_->rz_d) {
    Real zc = pin->GetOrAddReal("problem", "zc", 0.0);       // loop centre z
    Real vz  = pin->GetOrAddReal("problem", "vz", 0.0);      // uniform axial velocity
    // optional radial structure (default 0: uniform, the #246 deck unchanged): density
    // d0*(1 + drho_dr*r) and a radial velocity vr*sin(pi r/x1max), zero at the axis and
    // at the outer wall, so refinement/restriction see real radial slopes and r-weights
    Real drho_dr = pin->GetOrAddReal("problem", "drho_dr", 0.0);
    Real vr = pin->GetOrAddReal("problem", "vr", 0.0);
    // optional density blob (default 0: none, #309 item 6, #346): a Gaussian of relative
    // amplitude blob_amp and width blob_w centred on the loop, advected with it at vz, so
    // a density-slope AMR criterion refines ahead of it and DE-refines behind it
    Real blob_amp = pin->GetOrAddReal("problem", "blob_amp", 0.0);
    Real blob_w = pin->GetOrAddReal("problem", "blob_w", 0.1);
    // optional z-uniform axial field B_z(r) = bz0 (1 + bz_r2 r^2) (default 0: none,
    // #346): even about the axis with a radial slope next to it, for the B_z axis-parity
    // check of the coarse ghost prolongation.  Set via A_phi = bz0 (r/2 + bz_r2 r^3/4)
    // on the same edges, so the face fields stay the discrete curl (div(B) = 0).
    Real bz0 = pin->GetOrAddReal("problem", "bz0", 0.0);
    Real bz_r2 = pin->GetOrAddReal("problem", "bz_r2", 0.0);
    Real rmax = pmy_mesh_->mesh_size.x1max;
    DvceArray4D<Real> aphi;
    int nc1 = indcs.nx1 + 2*indcs.ng;
    int nc3 = indcs.nx3 + 2*indcs.ng;
    Kokkos::realloc(aphi, nmb, nc3, 1, nc1);
    par_for("cylfl_aphi", DevExeSpace(), 0,(nmb-1),ks,ke+1,is,ie+1,
    KOKKOS_LAMBDA(int m, int k, int i) {
      Real x1f = LeftEdgeX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real x3f = LeftEdgeX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      Real dist = std::sqrt((x1f-rc)*(x1f-rc) + (x3f-zc)*(x3f-zc));
      aphi(m,k,0,i) = (dist < rad) ? amp*(rad - dist) : 0.0;
      if (bz0 != 0.0) { aphi(m,k,0,i) += bz0*(0.5*x1f + 0.25*bz_r2*x1f*x1f*x1f); }
    });
    auto &b0 = pmbp->pmhd->b0;
    par_for("cylfl_b_rz", DevExeSpace(), 0,(nmb-1),ks,ke,is,ie,
    KOKKOS_LAMBDA(int m, int k, int i) {
      Real x1min = size.d_view(m).x1min, x1max = size.d_view(m).x1max;
      Real dx3 = size.d_view(m).dx3;
      Real rm = LeftEdgeX(i-is,   nx1, x1min, x1max);
      Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
      b0.x1f(m,k,js,i) = -(aphi(m,k+1,0,i) - aphi(m,k,0,i))/dx3;
      b0.x2f(m,k,js,i) = 0.0;
      b0.x2f(m,k,je+1,i) = 0.0;
      b0.x3f(m,k,js,i) = (rp*aphi(m,k,0,i+1) - rm*aphi(m,k,0,i))/(0.5*(rp*rp - rm*rm));
      if (i==ie) {
        b0.x1f(m,k,js,i+1) = -(aphi(m,k+1,0,i+1) - aphi(m,k,0,i+1))/dx3;
      }
      if (k==ke) {
        b0.x3f(m,k+1,js,i) = (rp*aphi(m,k+1,0,i+1) - rm*aphi(m,k+1,0,i))
                             /(0.5*(rp*rp - rm*rm));
      }
    });
    EOS_Data &eos = pmbp->pmhd->peos->eos_data;
    Real gm1 = eos.gamma - 1.0;
    bool is_ideal = eos.is_ideal;
    auto &u0 = pmbp->pmhd->u0;
    par_for("cylfl_cons_rz", DevExeSpace(), 0,(nmb-1),ks,ke,is,ie,
    KOKKOS_LAMBDA(int m, int k, int i) {
      Real x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real bcc1 = 0.5*(b0.x1f(m,k,js,i) + b0.x1f(m,k,js,i+1));
      Real bcc3 = 0.5*(b0.x3f(m,k,js,i) + b0.x3f(m,k+1,js,i));
      Real rho = d0*(1.0 + drho_dr*x1v);
      if (blob_amp != 0.0) {
        Real x3v = CellCenterX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
        rho += d0*blob_amp*std::exp(-(SQR(x1v - rc) + SQR(x3v - zc))/SQR(blob_w));
      }
      u0(m,IDN,k,js,i) = rho;
      u0(m,IM1,k,js,i) = rho*vr*std::sin(M_PI*x1v/rmax);
      u0(m,IM2,k,js,i) = rho*omega*x1v;   // rho * v_phi, v_phi = omega*r
      u0(m,IM3,k,js,i) = rho*vz;
      if (is_ideal) {
        u0(m,IEN,k,js,i) = press/gm1
                         + 0.5*(SQR(u0(m,IM1,k,js,i)) + SQR(u0(m,IM2,k,js,i))
                                + SQR(u0(m,IM3,k,js,i)))/rho
                         + 0.5*(bcc1*bcc1 + bcc3*bcc3);
      }
    });
    return;
  }

  // (r,phi) density blob (#363), default off
  Real blob_amp = pin->GetOrAddReal("problem", "blob_amp", 0.0);
  Real blob_w = pin->GetOrAddReal("problem", "blob_w", 0.1);

  // z-directed vector potential A_z at cell corners (x1f, x2f).
  DvceArray4D<Real> az;
  int ncells1 = indcs.nx1 + 2*indcs.ng;
  int ncells2 = indcs.nx2 + 2*indcs.ng;
  int ncells3 = indcs.nx3 + 2*indcs.ng;
  Kokkos::realloc(az, nmb, ncells3, ncells2, ncells1);

  par_for("cylfl_az", DevExeSpace(), 0,(nmb-1),ks,ke+1,js,je+1,is,ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1f = LeftEdgeX(i-is, nx1, x1min, x1max);
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2f = LeftEdgeX(j-js, nx2, x2min, x2max);
    // physical (x,y) of the (r,phi) corner; distance from the loop centre.
    Real xx = x1f*std::cos(x2f);
    Real yy = x1f*std::sin(x2f);
    Real dist = std::sqrt((xx-xc)*(xx-xc) + (yy-yc)*(yy-yc));
    az(m,k,j,i) = (dist < rad) ? amp*(rad - dist) : 0.0;
  });

  // cylindrical discrete curl -> face fields (div(B)=0 to round-off by construction).
  auto &b0 = pmbp->pmhd->b0;
  par_for("cylfl_b", DevExeSpace(), 0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real rf  = LeftEdgeX(i-is,   nx1, x1min, x1max);   // radius of the x1-face i
    Real rfp = LeftEdgeX(i+1-is, nx1, x1min, x1max);   // radius of the x1-face i+1

    // B_r = (1/r) dA_z/dphi : divide the azimuthal A_z difference by the arc length.
    b0.x1f(m,k,j,i) = (az(m,k,j+1,i) - az(m,k,j,i))/Edge2Length(csys, dx2, rf);
    // B_phi = -dA_z/dr (no r-weighting).
    b0.x2f(m,k,j,i) = -(az(m,k,j,i+1) - az(m,k,j,i))/Edge1Length(csys, dx1);
    b0.x3f(m,k,j,i) = 0.0;

    if (i==ie) {
      b0.x1f(m,k,j,i+1) = (az(m,k,j+1,i+1) - az(m,k,j,i+1))/Edge2Length(csys, dx2, rfp);
    }
    if (j==je) {
      b0.x2f(m,k,j+1,i) = -(az(m,k,j+1,i+1) - az(m,k,j+1,i))/Edge1Length(csys, dx1);
    }
    if (k==ke) {
      b0.x3f(m,k+1,j,i) = 0.0;
    }
  });

  // conserved variables: uniform rho/p, rigid azimuthal rotation v_phi = omega*r.
  EOS_Data &eos = pmbp->pmhd->peos->eos_data;
  Real gm1 = eos.gamma - 1.0;
  bool is_ideal = eos.is_ideal;
  auto &u0 = pmbp->pmhd->u0;
  par_for("cylfl_cons", DevExeSpace(), 0,(nmb-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

    Real bcc1 = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    Real bcc2 = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    Real bcc3 = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));

    // optional density blob (default 0: none; #363): a Gaussian centred on the loop in
    // physical (x,y), carried round by the rotation so a density-slope criterion
    // refines ahead of it and de-refines behind it
    Real rho = d0;
    if (blob_amp != 0.0) {
      Real x2v = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      Real dxx = x1v*std::cos(x2v) - xc, dyy = x1v*std::sin(x2v) - yc;
      rho += d0*blob_amp*std::exp(-(dxx*dxx + dyy*dyy)/SQR(blob_w));
    }
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = rho*omega*x1v;   // rho * v_phi, v_phi = omega*r
    u0(m,IM3,k,j,i) = 0.0;
    if (is_ideal) {
      u0(m,IEN,k,j,i) = press/gm1
                      + 0.5*(SQR(u0(m,IM1,k,j,i)) + SQR(u0(m,IM2,k,j,i))
                             + SQR(u0(m,IM3,k,j,i)))/rho
                      + 0.5*(bcc1*bcc1 + bcc2*bcc2 + bcc3*bcc3);
    }
  });

  return;
}
