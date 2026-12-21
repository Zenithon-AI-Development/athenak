//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cell_volume_weight_test.cpp
//  \brief #405: OutputErrors L1 norms and the pdf output weight cells by the true cell
//  volume (cylindrical 1/2(r_+^2 - r_-^2) dphi dz, ADR-0004).
//
// Sets a radial two-state field with closed-form volume integrals and calls the generic
// ProblemGenerator::OutputErrors directly; the python wrapper
// (test_unit_cell_volume_weight_cpu.py) checks the <basename>-errs.dat row and the pdf
// files written by the normal output machinery at t = 0 (the deck sets nlim = 0).
//
// State (hydro or MHD, whichever block the deck has), with r = x1 cell centre:
//   u0: rho = rho_in (r < r_s), rho_out (r > r_s); momenta 0; E = e0 (+ B_z^2/2);
//       MHD: uniform B_z = bz0 on the x3 faces, B_r = B_phi = 0.
//   u1 (the "reference" OutputErrors subtracts): u0 with
//       rho -= drho      where r < r_s,
//       M3  += dm3       everywhere,
//       E   += de       everywhere (when there is an energy equation; #445),
//       MHD: B_z += dbz  on both x3 faces of the cells with r < r_s,
//            B_r += dbr  on every x1 face (so |dB_r| = dbr in every cell; #423).
//   With an isothermal EOS there is no energy: E is not set and has no column.  The
//   energy column exists whenever the fluid has an energy equation (nhydro/nmhd = 5),
//   which includes eos = tabulated_3t (is_ideal = false, nmhd = 5; #445).
// So |u0 - u1| is drho [r < r_s], dm3 [all], de [all], dbr [all], dbz [r < r_s], 0
// otherwise; with V(a,b) = 1/2 (b^2 - a^2) dphi Lz the exact L1 norms are
//   d_L1 = drho V(r1,r_s)/V(r1,r2),  M3_L1 = dm3,  E_L1 = de,  B1_L1 = dbr,
//   B3_L1 = dbz V(r1,r_s)/V(r1,r2),
// and every other column 0 (Cartesian: the same with V(a,b) = (b-a) Ly Lz).
// r_s must lie on a cell face for these to be exact (the deck puts it there).

#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Two-state radial field in u0 and the offset copy in u1; writes the L1 errors.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  const Real r_s     = pin->GetReal("problem", "r_s");
  const Real rho_in  = pin->GetReal("problem", "rho_in");
  const Real rho_out = pin->GetReal("problem", "rho_out");
  const Real e0      = pin->GetReal("problem", "e0");
  const Real bz0     = pin->GetOrAddReal("problem", "bz0", 0.0);
  const Real drho    = pin->GetReal("problem", "drho");
  const Real dm3     = pin->GetReal("problem", "dm3");
  const Real dbz     = pin->GetOrAddReal("problem", "dbz", 0.0);
  const Real dbr     = pin->GetOrAddReal("problem", "dbr", 0.0);
  const Real de      = pin->GetOrAddReal("problem", "de", 0.0);

  const bool is_mhd = (pmbp->pmhd != nullptr);
  if (!is_mhd && pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "cell_volume_weight_test needs a <hydro> or <mhd> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  // energy equation present: nmhd/nhydro = 5 (ideal and tabulated_3t; not isothermal)
  const bool has_e = is_mhd ? (pmbp->pmhd->nmhd == 5) : (pmbp->phydro->nhydro == 5);
  auto u0 = is_mhd ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  auto u1 = is_mhd ? pmbp->pmhd->u1 : pmbp->phydro->u1;
  Kokkos::deep_copy(u0, 0.0);

  auto &indcs = pmy_mesh_->mb_indcs;
  int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  auto &size = pmbp->pmb->mb_size;
  int nmb1 = pmbp->nmb_thispack - 1;

  par_for("cvw_u", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real r = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    bool inner = (r < r_s);
    u0(m,IDN,k,j,i) = inner ? rho_in : rho_out;
    if (has_e) u0(m,IEN,k,j,i) = e0 + 0.5*bz0*bz0;
    u1(m,IDN,k,j,i) = u0(m,IDN,k,j,i) - (inner ? drho : 0.0);
    u1(m,IM1,k,j,i) = 0.0;
    u1(m,IM2,k,j,i) = 0.0;
    u1(m,IM3,k,j,i) = dm3;
    if (has_e) u1(m,IEN,k,j,i) = u0(m,IEN,k,j,i) + de;
  });

  if (is_mhd) {
    auto b0 = pmbp->pmhd->b0;
    auto b1 = pmbp->pmhd->b1;
    Kokkos::deep_copy(b0.x1f, 0.0);
    Kokkos::deep_copy(b0.x2f, 0.0);
    Kokkos::deep_copy(b0.x3f, bz0);
    Kokkos::deep_copy(b1.x1f, dbr);
    Kokkos::deep_copy(b1.x2f, 0.0);
    par_for("cvw_b", DevExeSpace(), 0, nmb1, ks, ke+1, js, je, is, ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real r = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      b1.x3f(m,k,j,i) = bz0 + ((r < r_s) ? dbz : 0.0);
    });
  }

  OutputErrors(pin, pmy_mesh_);
}
