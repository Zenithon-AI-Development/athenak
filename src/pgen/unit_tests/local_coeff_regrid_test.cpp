//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file local_coeff_regrid_test.cpp
//  \brief Unit test (#266): the per-cell operator COEFFICIENT fields -- the resb
//  diffusivity `eta_resb` (#207, resb_eta_local) and the grey FLD extinction
//  `fld_chi_cell` (#204, fld_opacity_local) -- are never stale across a dynamic AMR
//  regrid.
//
//  These two arrays are DERIVED from the conserved state (eta(rho,Te), chi(rho,Te)); they
//  are not packed through the regrid (mesh_refinement.cpp / load_balance.cpp) on
//  purpose.  Instead each is rebuilt from u0 -- ghosts included -- immediately before
//  every operator super-step (MHD::RefreshResbEtaLocal / RefreshFldLocalChi at both
//  operator-split call sites and in every Strang half), and the regrid itself refreshes
//  u0's ghosts (Driver::InitBoundaryValuesAndPrimitives right after
//  RedistAndRefineMeshBlocks).  Recomputing a derived coefficient from the regridded
//  state is more correct than prolonging/restricting it (an interpolated eta is not
//  eta of the interpolated state), and it cannot go stale.  This test guards that
//  invariant on a real dynamic regrid.
//
//  DESIGN (mirrors grey_resb_regrid_test): tabulated_3t (real Al IONMIX table) gas with
//  smooth density AND electron-temperature variation along x1, resb + grey FLD with the
//  local coefficients on, Strang-split (so the last write of both fields in a step is
//  the "after" half super-step, after which u0 is unchanged until the AMR check), and a
//  user refinement hook that refines the central x1 blocks for the first half of the
//  run and de-refines them for the second half (both prolongation and restriction).
//
//  ORACLE (Layer 1, identity).  At EVERY AMR check -- including the checks right after
//  a refine and a de-refine -- on every active MeshBlock and every cell INCLUDING ghosts,
//  the stored eta_resb and fld_chi_cell must equal the coefficient recomputed from the
//  CURRENT u0 through the same closure to round-off (relative 1e-12).  A coefficient that
//  was carried over from the pre-regrid block layout (or not refreshed on a new block,
//  or computed from stale ghosts) differs at O(1) on the refined blocks, because both
//  rho and Te vary across them.  The hook tracks the running maximum deviation; a
//  separate check asserts the mesh actually refined.
//
//  Built/run by tst/test_suite/unit_tests/test_verify_local_coeff_regrid_cpu.py (single
//  rank) and ..._mpicpu.py (4 ranks: blocks migrate across ranks).

#include <cstdlib>
#include <cmath>
#include <limits>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mesh/mesh_refinement.hpp"
#include "mhd/mhd.hpp"
#include "diffusion/local_resistivity.hpp"
#include "radiation_fld/local_grey_opacity.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
Real g_maxdev_eta = 0.0;   //!< running max relative deviation of eta_resb (all checks)
Real g_maxdev_chi = 0.0;   //!< running max relative deviation of fld_chi_cell
int  g_checks = 0;         //!< number of AMR checks that compared
int  g_root_nmb = 0, g_peak_nmb = 0, g_refine_until = 0;
Real g_xlo = 0.0, g_xhi = 0.0;

Real GlobalMax(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return global;
}

//! Max relative deviation |a-b|/|b| over active blocks, ACTIVE cells only (a
//! coefficient's internal-face ghosts are the neighbour's active values after the
//! ghost exchange, so they need not equal the value from this block's u0 ghosts).
Real MaxRelDev4(const DvceArray4D<Real> &a, const DvceArray4D<Real> &b, int nmb,
                const RegionIndcs &ind) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
  Real d = 0.0;
  for (int m = 0; m < nmb; ++m)
    for (int k = ind.ks; k <= ind.ke; ++k)
      for (int j = ind.js; j <= ind.je; ++j)
        for (int i = ind.is; i <= ind.ie; ++i) {
          Real den = std::fabs(hb(m, k, j, i));
          Real r = std::fabs(ha(m, k, j, i) - hb(m, k, j, i))/((den > 0.0) ? den : 1.0);
          if (!(r <= d)) { d = r; }   // NaN-propagating max
        }
  return d;
}
Real MaxRelDev5(const DvceArray5D<Real> &a, const DvceArray5D<Real> &b, int nmb,
                const RegionIndcs &ind) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
  Real d = 0.0;
  for (int m = 0; m < nmb; ++m)
    for (int k = ind.ks; k <= ind.ke; ++k)
      for (int j = ind.js; j <= ind.je; ++j)
        for (int i = ind.is; i <= ind.ie; ++i) {
          Real den = std::fabs(hb(m, 0, k, j, i));
          Real r = std::fabs(ha(m, 0, k, j, i) - hb(m, 0, k, j, i))
                 /((den > 0.0) ? den : 1.0);
          if (!(r <= d)) { d = r; }
        }
  return d;
}

//! Refinement hook: compare the stored coefficient fields with a fresh recomputation
//! from the current u0, then flag central blocks to refine (1st half) / derefine.
void LocalCoeffRegridRefine(MeshBlockPack *pmbp) {
  auto *pmhd = pmbp->pmhd;
  const int nmb = pmbp->nmb_thispack;
  int nmb_now = pmbp->pmesh->nmb_total;
  g_peak_nmb = (nmb_now > g_peak_nmb) ? nmb_now : g_peak_nmb;
  if (pmbp->pmesh->ncycle > 0) {   // fields are first written by the first super-step
    DvceArray4D<Real> eta_x("eta_x", pmhd->eta_resb.extent_int(0),
                            pmhd->eta_resb.extent_int(1), pmhd->eta_resb.extent_int(2),
                            pmhd->eta_resb.extent_int(3));
    resistivity::RefreshResbEtaField(pmhd->u0, pmhd->nmhd, pmhd->eos_tbl,
                                     pmhd->resb_eta_params, nmb, eta_x);
    DvceArray5D<Real> chi_x("chi_x", pmhd->fld_chi_cell.extent_int(0), 1,
                            pmhd->fld_chi_cell.extent_int(2),
                            pmhd->fld_chi_cell.extent_int(3),
                            pmhd->fld_chi_cell.extent_int(4));
    radiationfld::RefreshGreyChiField(pmhd->u0, pmhd->nmhd, pmhd->eos_tbl,
                                      pmhd->fld_opac_tbl, pmhd->fld_opac_dens_cgs,
                                      pmhd->fld_opac_len_cgs, pmhd->fld_chi_floor, chi_x);
    Real de = GlobalMax(MaxRelDev4(pmhd->eta_resb, eta_x, nmb, pmbp->pmesh->mb_indcs));
    Real dc = GlobalMax(MaxRelDev5(pmhd->fld_chi_cell, chi_x, nmb,
                                   pmbp->pmesh->mb_indcs));
    if (!(de <= g_maxdev_eta)) { g_maxdev_eta = de; }
    if (!(dc <= g_maxdev_chi)) { g_maxdev_chi = dc; }
    ++g_checks;
  }
  // POISON both coefficient fields (every slot, ghosts included) with NaN.  This is
  // what an unpacked regrid could leave behind (moved / new / recycled block slots hold
  // stale or garbage values).  The design claim of #266 is that every reader refreshes
  // the field from the live state first, so the poison must never reach B_phi, Erad or
  // u0: the finalize step checks all of them are finite.  Removing ANY pre-read
  // refresh (e.g. the before-half refresh in StrangParabolicHalf, the first read after
  // a regrid) turns B_phi / Erad into NaN and fails this test (RED).
  Kokkos::deep_copy(pmhd->eta_resb, std::numeric_limits<Real>::quiet_NaN());
  Kokkos::deep_copy(pmhd->fld_chi_cell, std::numeric_limits<Real>::quiet_NaN());
  auto &refine_flag = pmbp->pmesh->pmr->refine_flag;
  int mbs = pmbp->pmesh->gids_eachrank[global_variable::my_rank];
  auto &size = pmbp->pmb->mb_size;
  const bool refine_phase = (pmbp->pmesh->ncycle <= g_refine_until);
  for (int m = 0; m < nmb; ++m) {
    int level = pmbp->pmesh->lloc_eachmb[m+mbs].level;
    Real xc = 0.5*(size.h_view(m).x1min + size.h_view(m).x1max);
    bool central = (xc > g_xlo && xc < g_xhi);
    int flag = 0;
    if (refine_phase) {
      if (central && level < pmbp->pmesh->max_level) { flag = 1; }
    } else {
      if (level > pmbp->pmesh->root_level) { flag = -1; }
    }
    refine_flag.h_view(m+mbs) = flag;
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

void LocalCoeffRegridFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("local_coeff_regrid_test");
  int peak = g_peak_nmb;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
  test.CheckTrue(peak > g_root_nmb, "the mesh refined at least once (dynamic regrid)");
  {
    // the NaN poison laid in the refinement hook never reached the evolved fields
    MeshBlockPack *pmbp = pm->pmb_pack;
    auto *pmhd = pmbp->pmhd;
    auto &ind = pm->mb_indcs;
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->bphi);
    auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->erad);
    auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->u0);
    int bad = 0;
    Real bmax = 0.0;
    for (int m = 0; m < pmbp->nmb_thispack; ++m)
      for (int k = ind.ks; k <= ind.ke; ++k)
        for (int j = ind.js; j <= ind.je; ++j)
          for (int i = ind.is; i <= ind.ie; ++i) {
            if (!std::isfinite(hb(m,0,k,j,i)) || !std::isfinite(he(m,0,k,j,i))) { ++bad; }
            for (int n = 0; n < hu.extent_int(1); ++n) {
              if (!std::isfinite(hu(m,n,k,j,i))) { ++bad; }
            }
            bmax = std::fmax(bmax, std::fabs(hb(m,0,k,j,i)));
          }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    bmax = GlobalMax(bmax);
    test.CheckTrue(bad == 0 && bmax > 0.0, "B_phi, Erad and u0 finite (and B_phi live) "
                   "after NaN-poisoning eta_resb + fld_chi_cell at every AMR check ("
                   + std::to_string(bad) + " non-finite values)");
  }
  test.CheckTrue(g_checks >= 4, "coefficients compared at several AMR checks");
  test.CheckTrue(g_maxdev_eta < 1.0e-12, "eta_resb == eta(rho,Te) of the CURRENT state "
                 "on every block/cell at every AMR check (max rel dev "
                 + std::to_string(g_maxdev_eta) + ")");
  test.CheckTrue(g_maxdev_chi < 1.0e-12, "fld_chi_cell == chi(rho,Te) of the CURRENT "
                 "state on every block/cell at every AMR check (max rel dev "
                 + std::to_string(g_maxdev_chi) + ")");
  if (global_variable::my_rank == 0) {
    std::cout << "### local_coeff_regrid_test: root_nmb=" << g_root_nmb
              << " peak_nmb=" << peak << " checks=" << g_checks
              << " maxdev_eta=" << g_maxdev_eta << " maxdev_chi=" << g_maxdev_chi
              << std::endl;
  }
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Smoothly varying tabulated_3t gas + erad seed; enroll the hooks.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || pmhd->presb_op == nullptr || pmhd->pfld_op == nullptr
      || !pmhd->resb_eta_local || !pmhd->fld_opacity_local || !pmhd->strang_split) {
    std::cout << "### local_coeff_regrid_test FAILED: needs resb + grey FLD operators "
              << "with resb_eta_local, fld_opacity_local and strang_split" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is;
  auto u0 = pmhd->u0;
  auto b0 = pmhd->b0;
  auto erad = pmhd->erad;
  auto bphi = pmhd->bphi;
  auto eos = pmhd->eos_tbl;
  const int eidx = pmhd->nmhd;
  const int nvaru = u0.extent_int(1);
  auto size = pmbp->pmb->mb_size;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const Real x1min = pin->GetReal("mesh", "x1min");
  const Real x1max = pin->GetReal("mesh", "x1max");
  const Real L = x1max - x1min;
  const Real kx = 2.0*std::acos(-1.0)/L;
  par_for("lcr_ic", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real x1 = size.d_view(m).x1min + (static_cast<Real>(i - is) + 0.5)*size.d_view(m).dx1;
    Real ph = kx*(x1 - x1min);
    Real rho = 0.5 + 0.4*Kokkos::cos(ph);          // 0.1 .. 0.9 code (solid Al = 1)
    Real te  = 20.0*Kokkos::exp(1.5*Kokkos::sin(ph));   // ~4.5 .. 90 eV
    for (int n = 0; n < nvaru; ++n) { u0(m,n,k,j,i) = 0.0; }
    u0(m,IDN,k,j,i) = rho;
    Real e_ele = rho*eos.EnergyEle(rho, te);
    u0(m,eidx,k,j,i) = e_ele;
    u0(m,IEN,k,j,i) = e_ele + rho*eos.EnergyIon(rho, te);
    erad(m,0,k,j,i) = 1.0e-3*(1.0 + 0.5*Kokkos::cos(ph));
    bphi(m,0,k,j,i) = 1.0e-2*Kokkos::sin(ph);   // live field: NaN eta would show
    b0.x1f(m,k,j,i) = 0.0;
    b0.x2f(m,k,j,i) = 1.0e-2*Kokkos::sin(ph);   // B_y(x): div B = 0; seeds bphi
    b0.x3f(m,k,j,i) = 0.0;
    if (i==n1-1) { b0.x1f(m,k,j,i+1) = 0.0; }
    if (j==n2-1) { b0.x2f(m,k,j+1,i) = 1.0e-2*Kokkos::sin(ph); }
    if (k==n3-1) { b0.x3f(m,k+1,j,i) = 0.0; }
  });
  g_root_nmb = pmy_mesh_->nmb_total;
  g_peak_nmb = g_root_nmb;
  g_refine_until = pin->GetInteger("time", "nlim")/2;
  g_xlo = x1min + 0.30*L;
  g_xhi = x1min + 0.70*L;
  // enroll on `this` (pmy_mesh_->pgen is assigned only after this ctor returns)
  user_ref_func  = LocalCoeffRegridRefine;
  pgen_final_func = LocalCoeffRegridFinalize;
}
