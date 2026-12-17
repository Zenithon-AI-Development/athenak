//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file split_prim_refresh_test.cpp
//  \brief Unit test (#287 item 1): stage-1 Fluxes must see the state left by the
//  operator-split tasks of "before_timeintegrator" (HED preheat, the Strang e-i exchange
//  half step, ...).
//
//  THE BUG.  Those tasks change u0 in active cells after the last ConsToPrim of the
//  previous step.  Nothing refreshed w0 (or the ghost zones) before stage-1 Fluxes, so
//  the hydro step reconstructed from primitives that saw none of the split update: a
//  preheated cell's pressure lagged by one step of heating.
//
//  ORACLE (exact identity).  At stage 1, CopyCons has saved the stage-start state in u1,
//  and the user source (called after Fluxes, before the end-of-stage ConsToPrim) still
//  sees the w0 that Fluxes used.  So w0 must equal ConsToPrim(u1) on every active cell,
//  bit for bit (same function, same input).  The check runs at every stage-1 call
//  (integrator rk2: even-numbered calls) and records the largest relative difference of
//  density, pressure and the electron scalar.  On main this difference is the size of one
//  step of the split update (RED).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_split_prim_refresh_cpu.py with a
//  preheat (Lie) legs, Strang and Lie e-i exchange legs without HED sources
//  (split_prim_refresh_nohed_test.athinput), radially decomposed legs (which also check
//  the internal ghost zones) and an MPI leg.

#include <cmath>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
int g_calls = 0;          //!< user-source calls so far (rk2: even = stage 1)
int g_checked = 0;        //!< stage-1 calls checked
Real g_maxdev = 0.0;      //!< largest relative |w0 - ConsToPrim(u1)| over all checks
Real g_ghostdev = 0.0;    //!< largest rel |internal ghost - neighbour's active cell|
int g_ghostpairs = 0;     //!< internal block faces checked (rank-local)
Real g_maxchange = 0.0;   //!< largest relative change of stage-start p or e_ele
DvceArray5D<Real> g_u, g_w, g_bcc;
DvceArray5D<Real> g_wprev;   //!< w0 at the previous stage-1 call (initially: the IC)

Real GlobalMax(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return global;
}

void CheckStage1(Mesh *pm, const Real /*bdt*/) {
  const int call = g_calls++;
  if (call % 2 != 0) { return; }   // rk2: only the stage-1 call
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd;
  Kokkos::deep_copy(g_u, pmhd->u1);   // ConsToPrim may floor its input: use a copy
  pmhd->peos->ConsToPrim(g_u, pmhd->b1, g_w, g_bcc, false, is, ie, js, je, ks, ke);
  auto w0 = pmhd->w0;
  auto w = g_w;
  auto wp = g_wprev;
  Real dev = 0.0, chg = 0.0;
  Kokkos::parallel_reduce("refresh_check",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &ldev, Real &lchg) {
      const int vars[3] = {IDN, IEN, nmhd};
      for (int v = 0; v < 3; ++v) {
        const int n = vars[v];
        Real ref = Kokkos::fabs(w(m,n,k,j,i)) + 1.0e-300;
        Real d = Kokkos::fabs(w0(m,n,k,j,i) - w(m,n,k,j,i))/ref;
        if (!(d < 1.0e30)) { d = 1.0e30; }
        if (d > ldev) { ldev = d; }
      }
      {
        for (int v = 1; v < 3; ++v) {   // pressure and electron scalar
          const int n = vars[v];
          Real c = Kokkos::fabs(w(m,n,k,j,i) - wp(m,n,k,j,i))
                   /(Kokkos::fabs(wp(m,n,k,j,i)) + 1.0e-300);
          if (c > lchg) { lchg = c; }
        }
      }
    }, Kokkos::Max<Real>(dev), Kokkos::Max<Real>(chg));
  Kokkos::deep_copy(g_wprev, w0);

  // internal ghost zones: the stage-1 u1 and w0 ghosts of block m at its outer x1 face
  // must equal the active cells of the radial neighbour (and the mirror at the inner
  // face), i.e. the refresh really exchanged ghosts.  1-D radial tiling, rank-local.
  {
    const int ng = indcs.ng;
    auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->u1);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), w0);
    auto &size = pmbp->pmb->mb_size;
    Real gdev = 0.0;
    for (int m = 0; m <= nmb1; ++m) {
      for (int m2 = 0; m2 <= nmb1; ++m2) {
        if (size.h_view(m).x1max != size.h_view(m2).x1min) { continue; }
        ++g_ghostpairs;
        for (int g = 0; g < ng; ++g) {
          for (int n : {static_cast<int>(IDN), static_cast<int>(IEN), nmhd}) {
            Real a = hu(m,n,ks,js,ie+1+g), b = hu(m2,n,ks,js,is+g);
            Real c = hw(m,n,ks,js,ie+1+g), d = hw(m2,n,ks,js,is+g);
            Real e = hu(m2,n,ks,js,is-1-g), f = hu(m,n,ks,js,ie-g);
            gdev = std::fmax(gdev, std::fabs(a - b)/(std::fabs(b) + 1.0e-300));
            gdev = std::fmax(gdev, std::fabs(c - d)/(std::fabs(d) + 1.0e-300));
            gdev = std::fmax(gdev, std::fabs(e - f)/(std::fabs(f) + 1.0e-300));
          }
        }
      }
    }
    g_ghostdev = std::fmax(g_ghostdev, gdev);
  }
  g_maxdev = std::fmax(g_maxdev, GlobalMax(dev));
  g_maxchange = std::fmax(g_maxchange, GlobalMax(chg));
  ++g_checked;
}

void RefreshFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("split_prim_refresh_test");
  if (global_variable::my_rank == 0) {
    std::cout << "### split_prim_refresh_test: " << g_checked << " stage-1 checks;"
              << " max rel |w0 - ConsToPrim(u1)| = " << g_maxdev
              << "; max rel change of p or e_ele per step = "
              << g_maxchange << std::endl;
  }
  test.CheckTrue(g_checked >= 3, "at least 3 stage-1 checks ran");
  test.CheckTrue(g_maxchange > 1.0e-6,
                 "the split update changes p or e_ele (the check is not vacuous)");
  if (g_ghostpairs > 0) {
    std::cout << "### split_prim_refresh_test: internal ghosts vs neighbour, max rel = "
              << g_ghostdev << " (" << g_ghostpairs << " face checks)" << std::endl;
    test.CheckNear(g_ghostdev, 0.0, 0.0, 1.0e-14,
                   "internal ghost zones of u1/w0 equal the neighbour's active cells");
  }
  test.CheckNear(g_maxdev, 0.0, 0.0, 1.0e-14,
                 "stage-1 Fluxes see the split-updated state: w0 == ConsToPrim(u1)");
  // release the file-scope Views before Kokkos::finalize
  g_u = DvceArray5D<Real>();
  g_w = DvceArray5D<Real>();
  g_bcc = DvceArray5D<Real>();
  g_wprev = DvceArray5D<Real>();
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Static field-free ideal gas with an electron scalar; enroll the stage-1 check.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) { return; }
  if (pin->GetString("time", "integrator") != "rk2") {
    std::cout << "### split_prim_refresh_test FAILED: needs integrator = rk2 (the check"
              << " counts two user-source calls per step)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr || pmbp->pmhd->nscalars < 1) {
    std::cout << "### split_prim_refresh_test FAILED: needs <mhd> with nscalars>=1"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *pmhd = pmbp->pmhd;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd;
  const Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  const Real p0   = pin->GetOrAddReal("problem", "p0", 0.1);
  const Real fele = pin->GetOrAddReal("problem", "fele0", 0.5);
  const Real eint0 = p0/(pmhd->peos->eos_data.gamma - 1.0);

  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  par_for("refresh_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint0;
    u0(m,nmhd,k,j,i) = fele*eint0;   // e_ele rides scalar 0
  });
  Kokkos::realloc(g_u, pmhd->u1.extent(0), pmhd->u1.extent(1), pmhd->u1.extent(2),
                  pmhd->u1.extent(3), pmhd->u1.extent(4));
  Kokkos::realloc(g_w, pmhd->w0.extent(0), pmhd->w0.extent(1), pmhd->w0.extent(2),
                  pmhd->w0.extent(3), pmhd->w0.extent(4));
  Kokkos::realloc(g_wprev, pmhd->w0.extent(0), pmhd->w0.extent(1), pmhd->w0.extent(2),
                  pmhd->w0.extent(3), pmhd->w0.extent(4));
  Kokkos::realloc(g_bcc, pmhd->bcc0.extent(0), pmhd->bcc0.extent(1),
                  pmhd->bcc0.extent(2), pmhd->bcc0.extent(3), pmhd->bcc0.extent(4));
  // the reference for the first "the split acts" comparison: primitives of the IC
  pmhd->peos->ConsToPrim(u0, pmhd->b0, g_wprev, g_bcc, false, is, ie, js, je, ks, ke);
  user_srcs = true;
  user_srcs_func = CheckStage1;
  pgen_final_func = RefreshFinalize;
}
