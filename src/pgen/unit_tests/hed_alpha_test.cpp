//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_alpha_test.cpp
//  \brief Driver-integrated unit test for the alpha-particle energy transport (issue
//  #240; srcterms/hed_sources.hpp, alpha_operator.hpp).
//
//  The pgen seeds a static, uniform, field-free gas (problem/rho0, p0; e_ele = fele0 of
//  e_int on the 3T track) and an alpha energy density E_a in passive scalar
//  <alpha>/alpha_scalar with a chosen profile (problem/profile):
//    uniform : E_a = A
//    cos     : E_a = A + B cos(2 pi x1/L)            (Cartesian; periodic or insulated)
//    j0      : E_a = A + B J0(j11 r/R)               (cylindrical; zero flux at r = R)
//    step    : E_a = A for x1 < L/2, 0 beyond         (limiter / positivity stress)
//    cos2    : E_a = A + B cos(2 pi x2/L2)           (Cartesian 2-D, x2 transport)
//  then runs with <burn> + <alpha> on.  The finalize hook checks the closed-box energy
//  identity  sum(IEN + E_a) dV  rises by exactly the burn's charged-product tally (zero
//  for a cold gas), that E_a stays >= 0, and that the deposited-alpha tally equals the
//  plasma energy gain when nothing burns; it writes the final radial/x1 profile to
//  hed_alpha_profile.txt (single rank) and the global cos-mode projection to
//  hed_alpha_modes.txt (any rank count) for the Python wrapper, which compares them with
//  the analytic diffusion + exponential-deposition solution.
//
//  #293: with <alpha> boundary = outflow the identity becomes  d sum(IEN + E_a) dV =
//  burn - (alpha energy out through the walls, HEDSources::eout_alpha); problem/
//  amr_until > 0 (with a <mesh_refinement> adaptive deck and a user criterion) refines
//  the blocks in x1 in (amr_xlo, amr_xhi) up to cycle amr_until and de-refines them
//  after, so the alpha operator runs through prolongation / restriction and its
//  fine->coarse flux correction; the finalize then also checks that the mesh refined.
//  The modes file always carries the global mean of E_a (amplitude 0 unless cos/cos2).
//
//  ORACLE (ADR-0008): manufactured analytic modes of dE/dt = D lap E - E/tau.
//  Built/run by tst/test_suite/unit_tests/test_unit_hed_alpha_cpu.py.

#include <cmath>
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mesh/mesh_refinement.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "outputs/outputs.hpp"
#include "srcterms/hed_sources.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
Real g_etot0 = 0.0;   //!< initial sum (IEN + E_a) dV
Real g_ien0 = 0.0;    //!< initial sum IEN dV
int g_amr_until = 0;  //!< #293: refine until this cycle, then de-refine (0: no AMR hook)
Real g_amr_xlo = 0.0, g_amr_xhi = 0.0;
int g_nmb0 = 0, g_peak_nmb = 0;
int g_rank_nmb0 = 0, g_rank_peak = 0;   //!< this rank's MeshBlocks: start, peak

Real GlobalSum(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return global;
}

Real VolumeIntegral(MeshBlockPack *pmbp, int n) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  auto u0 = pmbp->pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Real s = 0.0;
  Kokkos::parallel_reduce("alpha_integral",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &ls) {
      Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      ls += u0(m,n,k,j,i)*CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                     size.d_view(m).dx3, rm, rp);
    }, Kokkos::Sum<Real>(s));
  return GlobalSum(s);
}

//! \brief Bessel J0 by its power series (|x| <= ~4 here: converges to round-off).
KOKKOS_INLINE_FUNCTION
Real BesselJ0(Real x) {
  Real term = 1.0, sum = 1.0, q = 0.25*x*x;
  for (int m = 1; m < 40; ++m) {
    term *= -q/(static_cast<Real>(m)*static_cast<Real>(m));
    sum += term;
  }
  return sum;
}

void AlphaHistory(HistoryData *pdata, Mesh *pm) {
  pdata->nhist = 0;
  pm->pmb_pack->pmhd->phed->AppendBurnHistory(pdata);
}

//! \brief #293 user refinement hook: refine the blocks centred in (amr_xlo, amr_xhi) up
//! to cycle amr_until, de-refine every refined block afterwards.
void AlphaRefine(MeshBlockPack *pmbp) {
  auto &refine_flag = pmbp->pmesh->pmr->refine_flag;
  int mbs = pmbp->pmesh->gids_eachrank[global_variable::my_rank];
  int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  const bool refine_phase = (pmbp->pmesh->ncycle <= g_amr_until);
  g_peak_nmb = std::max(g_peak_nmb, pmbp->pmesh->nmb_total);
  g_rank_peak = std::max(g_rank_peak, nmb);
  for (int m = 0; m < nmb; ++m) {
    int level = pmbp->pmesh->lloc_eachmb[m+mbs].level;
    Real xc = 0.5*(size.h_view(m).x1min + size.h_view(m).x1max);
    bool central = (xc > g_amr_xlo && xc < g_amr_xhi);
    int flag = 0;
    if (refine_phase) {
      if (central && level < pmbp->pmesh->max_level) { flag = 1; }
    } else if (level > pmbp->pmesh->root_level) {
      flag = -1;
    }
    refine_flag.h_view(m+mbs) = flag;
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
}

void AlphaFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("hed_alpha_test");
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  auto *phed = pmhd->phed;
  test.CheckTrue(phed != nullptr && phed->alpha_on, "<alpha> builds the alpha transport");
  if (phed == nullptr || !phed->alpha_on) { test.Finish(); return; }
  const int ia = pmhd->nmhd + phed->alpha.scalar;
  const Real etot = VolumeIntegral(pmbp, IEN) + VolumeIntegral(pmbp, ia);
  const Real dien = VolumeIntegral(pmbp, IEN) - g_ien0;
  const Real burn = GlobalSum(phed->burn_tally.edep);
  const Real dep = GlobalSum(phed->edep_alpha);
  const Real eout = GlobalSum(phed->eout_alpha);
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(15) << "### hed_alpha_test: d(IEN+E_a)="
              << (etot - g_etot0) << " burn=" << burn << " edep_alpha=" << dep
              << " dIEN=" << dien << " eout_alpha=" << eout << std::endl;
  }
  test.CheckNear(etot - g_etot0, burn - eout, 1.0e-9, 1.0e-12*std::fabs(g_etot0),
                 "sum(IEN + E_a) changes only by the burn energy minus the alpha "
                 "energy out through outflow walls");
  if (global_variable::my_rank == 0) {   // #293: for the wrapper's outflow check
    FILE *fo = std::fopen("hed_alpha_eout.txt", "w");
    std::fprintf(fo, "%.17e\n", eout);
    std::fclose(fo);
  }
  if (g_amr_until > 0) {
    if (global_variable::my_rank == 0) {
      std::cout << "### hed_alpha_test AMR: MeshBlocks " << g_nmb0 << " -> peak "
                << g_peak_nmb << " -> final " << pm->nmb_total << std::endl;
    }
    test.CheckTrue(g_peak_nmb > g_nmb0, "AMR leg: the mesh refined during the run");
    test.CheckTrue(pm->nmb_total == g_nmb0, "AMR leg: the mesh de-refined back to the "
                                            "root blocks");
    // some rank must have gained MeshBlocks (its work arrays must cover them)
    int gain = g_rank_peak - g_rank_nmb0;
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &gain, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    test.CheckTrue(gain > 0, "AMR leg: a rank gained MeshBlocks in the regrid");
  }
  if (burn == 0.0) {
    test.CheckNear(dep, dien, 1.0e-10, 1.0e-13*std::fabs(g_ien0),
                   "deposited-alpha tally == plasma energy gain (no burn)");
  }
  // positivity of the alpha energy (diffusion + exponential deposition)
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto u0 = pmhd->u0;
  Real amin = 0.0;
  Kokkos::parallel_reduce("alpha_min",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &l) {
      l = fmin(l, u0(m,ia,k,j,i));
    }, Kokkos::Min<Real>(amin));
  test.CheckTrue(amin >= -1.0e-14, "alpha energy stays non-negative");

  // global cos-mode projection (profiles cos / cos2), MPI-reduced, written by rank 0:
  // mean = <E_a>, amp = 2 <(E_a - mean) cos(k s)>, volume-weighted (uniform Cartesian)
  const std::string prof = pin->GetOrAddString("problem", "profile", "uniform");
  {
    const bool ydir = (prof == "cos2");
    const bool cosmode = (prof == "cos" || prof == "cos2");
    const Real smin = ydir ? pm->mesh_size.x2min : pm->mesh_size.x1min;
    const Real ls = ydir ? (pm->mesh_size.x2max - smin) : (pm->mesh_size.x1max - smin);
    const int nx1 = indcs.nx1, nx2 = indcs.nx2;
    auto sz = pmbp->pmb->mb_size;
    Real sums[3] = {0.0, 0.0, 0.0};
    Kokkos::parallel_reduce("alpha_modes",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                    Real &l0, Real &l1, Real &l2) {
        Real x = ydir ? CellCenterX(j-js, nx2, sz.d_view(m).x2min, sz.d_view(m).x2max)
                      : CellCenterX(i-is, nx1, sz.d_view(m).x1min, sz.d_view(m).x1max);
        Real v = sz.d_view(m).dx1*sz.d_view(m).dx2*sz.d_view(m).dx3;
        l0 += v;
        l1 += v*u0(m,ia,k,j,i);
        l2 += cosmode ? v*u0(m,ia,k,j,i)*cos(2.0*M_PI*(x - smin)/ls) : 0.0;
      }, Kokkos::Sum<Real>(sums[0]), Kokkos::Sum<Real>(sums[1]),
         Kokkos::Sum<Real>(sums[2]));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      FILE *fm = std::fopen("hed_alpha_modes.txt", "w");
      std::fprintf(fm, "%.17e %.17e\n", sums[1]/sums[0], 2.0*sums[2]/sums[0]);
      std::fclose(fm);
    }
  }

  // profile dump along x1 at (k,j) = (ks,js) (single rank, for the wrapper's oracle)
  if (global_variable::nranks == 1) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u0);
    auto &size = pmbp->pmb->mb_size;
    FILE *fp = std::fopen("hed_alpha_profile.txt", "w");
    std::fprintf(fp, "# x1v E_alpha e_int e_ele rho\n");
    const int nx1 = indcs.nx1;
    for (int m = 0; m <= nmb1; ++m) {
      if (size.h_view(m).x2min > pm->mesh_size.x2min ||
          size.h_view(m).x3min > pm->mesh_size.x3min) { continue; }
      for (int i = is; i <= ie; ++i) {
        Real x = CellCenterX(i-is, nx1, size.h_view(m).x1min, size.h_view(m).x1max);
        Real rho = h(m,IDN,ks,js,i);
        Real kin = 0.5*(h(m,IM1,ks,js,i)*h(m,IM1,ks,js,i) + h(m,IM2,ks,js,i)*
                        h(m,IM2,ks,js,i) + h(m,IM3,ks,js,i)*h(m,IM3,ks,js,i))/rho;
        Real eele = (pmhd->nscalars > 0) ? h(m,pmhd->nmhd,ks,js,i) : 0.0;
        std::fprintf(fp, "%.17e %.17e %.17e %.17e %.17e\n", x, h(m,ia,ks,js,i),
                     h(m,IEN,ks,js,i) - kin, eele, rho);
      }
    }
    std::fclose(fp);
  }
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr || pmbp->pmhd->phed == nullptr ||
      !pmbp->pmhd->phed->alpha_on) {
    std::cout << "### hed_alpha_test FAILED: needs <mhd>, <burn> and <alpha>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *pmhd = pmbp->pmhd;
  g_amr_until = pin->GetOrAddInteger("problem", "amr_until", 0);
  g_amr_xlo = pin->GetOrAddReal("problem", "amr_xlo", 0.25);
  g_amr_xhi = pin->GetOrAddReal("problem", "amr_xhi", 0.75);
  if (g_amr_until > 0) { user_ref_func = AlphaRefine; }
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd;
  const int nscal = pmhd->nscalars;
  const int ia = nmhd + pmhd->phed->alpha.scalar;
  const Real rho0 = pin->GetReal("problem", "rho0");
  const Real p0 = pin->GetReal("problem", "p0");
  const Real fele = pin->GetOrAddReal("problem", "fele0", 0.0);
  const Real amean = pin->GetReal("problem", "a_mean");
  const Real aamp = pin->GetOrAddReal("problem", "a_amp", 0.0);
  const std::string prof = pin->GetOrAddString("problem", "profile", "uniform");
  const int iprof = (prof == "cos") ? 1 : (prof == "j0") ? 2 : (prof == "step") ? 3 :
                    (prof == "cos2") ? 4 : 0;
  const Real x1min = pmy_mesh_->mesh_size.x1min, x1max = pmy_mesh_->mesh_size.x1max;
  const Real lx = x1max - x1min;
  const Real x2min = pmy_mesh_->mesh_size.x2min;
  const Real ly = pmy_mesh_->mesh_size.x2max - x2min;
  const int nx2 = indcs.nx2;
  const Real kx = (iprof == 2) ? 3.8317059702075123/x1max : 2.0*M_PI/lx;
  const bool ele = (pmhd->ele_pdv || pmhd->peos->eos_data.is_tabulated) && nscal > 0;
  const Real eint0 = p0/(pmhd->peos->eos_data.gamma - 1.0);
  auto size = pmbp->pmb->mb_size;

  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  par_for("alpha_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint0;
    for (int n = 0; n < nscal; ++n) { u0(m,nmhd+n,k,j,i) = 0.0; }
    if (ele) { u0(m,nmhd,k,j,i) = fele*eint0; }
    Real ea = amean;
    if (iprof == 1) { ea += aamp*cos(kx*(x - x1min)); }
    if (iprof == 2) { ea += aamp*BesselJ0(kx*x); }
    if (iprof == 3) { ea = (x < x1min + 0.5*lx) ? amean : 0.0; }
    if (iprof == 4) {
      Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      ea += aamp*cos(2.0*M_PI*(y - x2min)/ly);
    }
    u0(m,ia,k,j,i) = ea;
  });
  g_ien0 = VolumeIntegral(pmbp, IEN);
  g_etot0 = g_ien0 + VolumeIntegral(pmbp, ia);
  g_nmb0 = pmy_mesh_->nmb_total;
  g_peak_nmb = g_nmb0;
  g_rank_nmb0 = pmbp->nmb_thispack;
  g_rank_peak = g_rank_nmb0;
  user_hist_func = AlphaHistory;
  pgen_final_func = AlphaFinalize;
}
