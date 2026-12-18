//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file amr_field_loop.cpp
//! \brief Cartesian AMR probe of the face-centred field across regrids (issue #363).
//!
//! A weak field loop (Gardiner & Stone 2005, JCP 205, 509) with a Gaussian density blob
//! on it, advected diagonally through a fully periodic box in 2D (x1,x2) or 3D.  With a
//! density-slope refinement criterion the MeshBlocks ahead of the blob refine and the
//! blocks behind it de-refine, so blocks are created next to fine blocks of the same
//! level that already exist (the #363 case).  The field is the discrete curl of an
//! edge-centred vector potential, so div(B) = 0 to round-off at t = 0:
//!   2D: A_z(x,y) = amp*max(rad - |(x,y) - (xc,yc)|, 0)
//!   3D: also A_x(y,z) = amp*max(rad - |(y,z) - (yc,zc)|, 0), so all three components of
//!       B are nonzero and the faces normal to x3 carry flux.
//!
//! History (user_hist_only): max|div(B)| over the active cells, the MeshBlock count, the
//! total mass sum(rho dV), and max|div(B)| over two kinds of GHOST cells (all ghost cells
//! are inside the domain, since the box is periodic):
//!   divb-gface: face ghosts (out of the active range in exactly one direction).
//!     Next to a same-level face neighbour the cell is the neighbour's copy of the
//!     cell, closed by THIS block's copy of the shared face, so its div(B) is the
//!     difference of the two copies of the shared face over dx (#363).
//!   divb-gedge: edge and corner ghosts (out of range in two or three directions).
//!     Overlapping edge/corner buffers write some of their faces (buffs_fc.cpp); next
//!     to a coarser face neighbour these are div-free since #393 (ProlongateFC keeps a
//!     face copied from a same-level neighbour).
//! Across MPI ranks nmb and mass are summed; the three div(B) columns are maxima and are
//! reduced with MPI_MAX (HistoryData::SetMax, #357), so they are rank-count independent.
//!
//! USER pgen: build with -D PROBLEM=amr_field_loop.

#include <cmath>
#include <cstdlib>   // std::exit
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "outputs/outputs.hpp"
#include "pgen.hpp"

namespace {

//----------------------------------------------------------------------------------------
//! \fn void AmrFieldLoopHistory()
//! \brief max|div(B)| (active, face ghosts, edge/corner ghosts), MeshBlock count, mass.

void AmrFieldLoopHistory(HistoryData *pdata, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, ng = indcs.ng;
  const bool three_d = pm->three_d;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto b0 = pmbp->pmhd->b0;
  auto u0 = pmbp->pmhd->u0;
  // all cells incl. ghosts (2D: one k plane)
  const int n1 = indcs.nx1 + 2*ng, n2 = indcs.nx2 + 2*ng;
  const int n3 = three_d ? indcs.nx3 + 2*ng : 1;
  const int k0 = three_d ? 0 : ks;
  const int ncell = n3*n2*n1;

  Real dmax[3] = {0.0, 0.0, 0.0};   // active, face ghosts, edge/corner ghosts
  Real mass = 0.0;
  Kokkos::parallel_reduce("amrfl_hist", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                          nmb*ncell),
  KOKKOS_LAMBDA(const int idx, Real &la, Real &lf, Real &le, Real &lm) {
    const int m = idx/ncell;
    const int k = (idx - m*ncell)/(n2*n1) + k0;
    const int j = (idx - m*ncell - (k - k0)*n2*n1)/n1;
    const int i = idx - m*ncell - (k - k0)*n2*n1 - j*n1;
    const int nout = (i < is || i > ie) + (j < js || j > je)
                   + (three_d ? (k < ks || k > ke) : 0);
    const Real dx1 = size.d_view(m).dx1, dx2 = size.d_view(m).dx2;
    const Real dx3 = size.d_view(m).dx3;
    Real divb = (b0.x1f(m,k,j,i+1) - b0.x1f(m,k,j,i))/dx1
              + (b0.x2f(m,k,j+1,i) - b0.x2f(m,k,j,i))/dx2;
    if (three_d) { divb += (b0.x3f(m,k+1,j,i) - b0.x3f(m,k,j,i))/dx3; }
    divb = fabs(divb);
    if (nout == 0) {
      la = fmax(la, divb);
      lm += u0(m,IDN,k,j,i)*dx1*dx2*(three_d ? dx3 : 1.0);
    } else if (nout == 1) {
      lf = fmax(lf, divb);
    } else {
      le = fmax(le, divb);
    }
  }, Kokkos::Max<Real>(dmax[0]), Kokkos::Max<Real>(dmax[1]), Kokkos::Max<Real>(dmax[2]),
     Kokkos::Sum<Real>(mass));

  pdata->nhist = 5;
  pdata->label[0] = "max-divb";
  pdata->hdata[0] = dmax[0];
  pdata->label[1] = "nmb";
  pdata->hdata[1] = static_cast<Real>(nmb);
  pdata->label[2] = "mass";
  pdata->hdata[2] = mass;
  pdata->label[3] = "divb-gface";
  pdata->hdata[3] = dmax[1];
  pdata->label[4] = "divb-gedge";
  pdata->hdata[4] = dmax[2];
  // the div(B) columns are maxima -> MPI_MAX across ranks (#357); nmb and mass stay SUMs
  pdata->SetMax(0);
  pdata->SetMax(3);
  pdata->SetMax(4);
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) { pdata->hdata[n] = 0.0; }
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//! \brief Field loop + density blob, uniform velocity, Cartesian 2D or 3D.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr ||
      pmbp->pcoord->coord_system != CoordSystem::cartesian || !pmy_mesh_->multi_d) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_field_loop needs <mhd>, Cartesian coordinates and 2D or 3D"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  user_hist = true;
  user_hist_func = AmrFieldLoopHistory;

  const Real d0 = pin->GetOrAddReal("problem", "d0", 1.0);
  const Real press = pin->GetOrAddReal("problem", "press", 1.0);
  const Real amp = pin->GetOrAddReal("problem", "amp", 1.0e-3);
  const Real rad = pin->GetOrAddReal("problem", "rad", 0.3);
  const Real xc = pin->GetOrAddReal("problem", "xc", 0.0);
  const Real yc = pin->GetOrAddReal("problem", "yc", 0.0);
  const Real zc = pin->GetOrAddReal("problem", "zc", 0.0);
  const Real vx = pin->GetOrAddReal("problem", "vx", 1.0);
  const Real vy = pin->GetOrAddReal("problem", "vy", 0.5);
  const Real vz = pin->GetOrAddReal("problem", "vz", 0.0);
  const Real blob_amp = pin->GetOrAddReal("problem", "blob_amp", 0.5);
  const Real blob_w = pin->GetOrAddReal("problem", "blob_w", 0.1);

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const bool three_d = pmy_mesh_->three_d;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  // edge-centred vector potential: A_z on x3-edges (x1f,x2f), A_x on x1-edges (x2f,x3f)
  const int nc1 = nx1 + 2*indcs.ng, nc2 = nx2 + 2*indcs.ng;
  const int nc3 = three_d ? nx3 + 2*indcs.ng : 1;
  DvceArray4D<Real> az("amrfl_az", nmb, nc3+1, nc2+1, nc1+1);
  DvceArray4D<Real> ax("amrfl_ax", nmb, nc3+1, nc2+1, nc1+1);
  const int kp = three_d ? ke+1 : ks;
  par_for("amrfl_a", DevExeSpace(), 0, nmb-1, ks, kp, js, je+1, is, ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x1f = LeftEdgeX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real x2f = LeftEdgeX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real dz = std::sqrt(SQR(x1f - xc) + SQR(x2f - yc));
    az(m,k,j,i) = (dz < rad) ? amp*(rad - dz) : 0.0;
    if (three_d) {
      const Real x3f = LeftEdgeX(k-ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
      const Real dx = std::sqrt(SQR(x2f - yc) + SQR(x3f - zc));
      ax(m,k,j,i) = (dx < rad) ? amp*(rad - dx) : 0.0;
    } else {
      ax(m,k,j,i) = 0.0;
    }
  });

  // B = curl A on the faces (Stokes on each face; A_x does not depend on x, so one value
  // per (j,k) edge position serves every x1-edge).  The discrete div of a discrete curl
  // vanishes identically, so div(B) = 0 to round-off.
  auto &b0 = pmbp->pmhd->b0;
  par_for("amrfl_b", DevExeSpace(), 0, nmb-1, ks, kp, js, je+1, is, ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real dx1 = size.d_view(m).dx1, dx2 = size.d_view(m).dx2;
    const Real dx3 = size.d_view(m).dx3;
    // x1f: dAz/dy - dAy/dz (A_y = 0)
    if (j <= je && (k <= ke || !three_d)) {
      b0.x1f(m,k,j,i) = (az(m,k,j+1,i) - az(m,k,j,i))/dx2;
    }
    // x2f: dAx/dz - dAz/dx
    if (i <= ie && (k <= ke || !three_d)) {
      Real v = -(az(m,k,j,i+1) - az(m,k,j,i))/dx1;
      if (three_d) { v += (ax(m,k+1,j,i) - ax(m,k,j,i))/dx3; }
      b0.x2f(m,k,j,i) = v;
    }
    // x3f: dAy/dx - dAx/dy
    if (i <= ie && j <= je) {
      b0.x3f(m,k,j,i) = three_d ? -(ax(m,k,j+1,i) - ax(m,k,j,i))/dx2 : 0.0;
      if (!three_d) { b0.x3f(m,k+1,j,i) = 0.0; }
    }
  });

  EOS_Data &eos = pmbp->pmhd->peos->eos_data;
  const Real gm1 = eos.gamma - 1.0;
  auto &u0 = pmbp->pmhd->u0;
  par_for("amrfl_u", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x1v = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real x2v = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    Real r2 = SQR(x1v - xc) + SQR(x2v - yc);
    if (three_d) {
      const Real x3v = CellCenterX(k-ks, nx3, size.d_view(m).x3min,
                                   size.d_view(m).x3max);
      r2 += SQR(x3v - zc);
    }
    const Real rho = d0*(1.0 + blob_amp*std::exp(-r2/SQR(blob_w)));
    const Real bc1 = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    const Real bc2 = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    const Real bc3 = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    u0(m,IDN,k,j,i) = rho;
    u0(m,IM1,k,j,i) = rho*vx;
    u0(m,IM2,k,j,i) = rho*vy;
    u0(m,IM3,k,j,i) = rho*vz;
    u0(m,IEN,k,j,i) = press/gm1 + 0.5*rho*(vx*vx + vy*vy + vz*vz)
                    + 0.5*(bc1*bc1 + bc2*bc2 + bc3*bc3);
  });
  return;
}
