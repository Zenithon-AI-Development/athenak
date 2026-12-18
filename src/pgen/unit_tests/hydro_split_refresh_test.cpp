//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hydro_split_refresh_test.cpp
//  \brief Unit test (#366, the pure-Hydro side of #287 item 1): stage-1 Fluxes must see
//  the state left by the operator-split conduction task (OperatorSplitConduction).
//
//  THE BUG.  The RKL2 super-step changes u0 in "before_timeintegrator".  The task then
//  ran ConsToPrim, so active-cell primitives were current, but the ghost zones of u0 were
//  left as the RKL2 recursion made them (a mix of the substage ghost fills, not the
//  neighbour's final state).  Stage-1 Fluxes at every block face then reconstructed
//  from ghost primitives that did not match the neighbour.
//
//  ORACLE (exact identity).  At stage 1, CopyCons has saved the stage-start state in u1,
//  and the user source (called after Fluxes, before the end-of-stage ConsToPrim) still
//  sees the w0 that Fluxes used.  So (a) w0 == ConsToPrim(u1) on every active cell, bit
//  for bit, and (b) the ghost zones of u1 and w0 equal the x1 neighbour's active cells
//  (internal faces, also across MPI ranks) or the edge cell (outflow domain faces).
//  Check (a) already held on main (the task ran ConsToPrim); (b) is the discriminator:
//  on main it fails by the size of one step of conduction (RED, 6.2e-3).  A third check
//  (the stage-start pressure changes from step to step) shows the identity is not
//  vacuous, and the face counts are asserted so the ghost check cannot be skipped.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_hydro_split_refresh_cpu.py and
//  test_unit_hydro_split_refresh_mpicpu.py.

#include <cmath>
#include <iostream>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "hydro/hydro.hpp"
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
int g_ghostpairs = 0;     //!< internal block faces found (all ranks)
int g_ghostends = 0;      //!< domain faces found (expected: 2)
Real g_maxchange = 0.0;   //!< largest relative change of the stage-start pressure
DvceArray5D<Real> g_u, g_w;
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
  auto *phyd = pmbp->phydro;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Kokkos::deep_copy(g_u, phyd->u1);   // ConsToPrim may floor its input: use a copy
  phyd->peos->ConsToPrim(g_u, g_w, false, is, ie, js, je, ks, ke);
  auto w0 = phyd->w0;
  auto w = g_w;
  auto wp = g_wprev;
  Real dev = 0.0, chg = 0.0;
  Kokkos::parallel_reduce("hyd_refresh_check",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &ldev, Real &lchg) {
      const int vars[2] = {IDN, IEN};
      for (int v = 0; v < 2; ++v) {
        const int n = vars[v];
        Real ref = Kokkos::fabs(w(m,n,k,j,i)) + 1.0e-300;
        Real d = Kokkos::fabs(w0(m,n,k,j,i) - w(m,n,k,j,i))/ref;
        if (!(d < 1.0e30)) { d = 1.0e30; }
        if (d > ldev) { ldev = d; }
      }
      Real c = Kokkos::fabs(w(m,IEN,k,j,i) - wp(m,IEN,k,j,i))
               /(Kokkos::fabs(wp(m,IEN,k,j,i)) + 1.0e-300);
      if (c > lchg) { lchg = c; }
    }, Kokkos::Max<Real>(dev), Kokkos::Max<Real>(chg));
  Kokkos::deep_copy(g_wprev, w0);

  // ghost zones: the stage-1 u1 and w0 ghosts of every block must equal the active
  // cells of its x1 neighbour (internal faces, also across MPI ranks) or, at the two
  // outflow domain faces, the edge cell.  Each rank packs its blocks' edge data by
  // global id; a sum-reduce gives every rank all blocks (1-D x1 tiling).
  {
    const int ng = indcs.ng;
    auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), phyd->u1);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), w0);
    auto &size = pmbp->pmb->mb_size;
    auto &gid = pmbp->pmb->mb_gid;
    const int ntot = pm->nmb_total;
    // per block: x1min, x1max, then for a in {u1,w0}, n in {IDN,IEN}, g < ng:
    // inner ghost (is-1-g), inner active (is+g), outer active (ie-g), outer ghost
    // (ie+1+g)
    const int nper = 2 + 2*2*ng*4;
    std::vector<Real> buf(static_cast<size_t>(ntot)*nper, 0.0);
    auto at = [&](int b, int a, int v, int g, int slot) -> Real & {
      return buf[static_cast<size_t>(b)*nper + 2 + ((a*2 + v)*ng + g)*4 + slot];
    };
    for (int m = 0; m <= nmb1; ++m) {
      const int b = gid.h_view(m);
      buf[static_cast<size_t>(b)*nper] = size.h_view(m).x1min;
      buf[static_cast<size_t>(b)*nper + 1] = size.h_view(m).x1max;
      for (int v = 0; v < 2; ++v) {
        const int n = (v == 0) ? static_cast<int>(IDN) : static_cast<int>(IEN);
        for (int g = 0; g < ng; ++g) {
          at(b,0,v,g,0) = hu(m,n,ks,js,is-1-g);  at(b,1,v,g,0) = hw(m,n,ks,js,is-1-g);
          at(b,0,v,g,1) = hu(m,n,ks,js,is+g);    at(b,1,v,g,1) = hw(m,n,ks,js,is+g);
          at(b,0,v,g,2) = hu(m,n,ks,js,ie-g);    at(b,1,v,g,2) = hw(m,n,ks,js,ie-g);
          at(b,0,v,g,3) = hu(m,n,ks,js,ie+1+g);  at(b,1,v,g,3) = hw(m,n,ks,js,ie+1+g);
        }
      }
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(buf.size()),
                  MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    auto rel = [](Real a, Real b) { return std::fabs(a - b)/(std::fabs(b) + 1.0e-300); };
    const Real xlo = pm->mesh_size.x1min, xhi = pm->mesh_size.x1max;
    Real gdev = 0.0;
    int pairs = 0, ends = 0;
    for (int b = 0; b < ntot; ++b) {
      const Real bmin = buf[static_cast<size_t>(b)*nper];
      const Real bmax = buf[static_cast<size_t>(b)*nper + 1];
      for (int a = 0; a < 2; ++a) {
        for (int v = 0; v < 2; ++v) {
          for (int g = 0; g < ng; ++g) {
            if (bmin == xlo) {   // outflow inner domain face: ghost = edge cell
              gdev = std::fmax(gdev, rel(at(b,a,v,g,0), at(b,a,v,0,1)));
            }
            if (bmax == xhi) {   // outflow outer domain face
              gdev = std::fmax(gdev, rel(at(b,a,v,g,3), at(b,a,v,0,2)));
            }
          }
        }
      }
      if (bmin == xlo) { ++ends; }
      if (bmax == xhi) { ++ends; }
      for (int b2 = 0; b2 < ntot; ++b2) {
        if (bmax != buf[static_cast<size_t>(b2)*nper]) { continue; }
        ++pairs;
        for (int a = 0; a < 2; ++a) {
          for (int v = 0; v < 2; ++v) {
            for (int g = 0; g < ng; ++g) {
              gdev = std::fmax(gdev, rel(at(b,a,v,g,3), at(b2,a,v,g,1)));
              gdev = std::fmax(gdev, rel(at(b2,a,v,g,0), at(b,a,v,g,2)));
            }
          }
        }
      }
    }
    g_ghostdev = std::fmax(g_ghostdev, gdev);
    g_ghostpairs = pairs;
    g_ghostends = ends;
  }
  g_maxdev = std::fmax(g_maxdev, GlobalMax(dev));
  g_maxchange = std::fmax(g_maxchange, GlobalMax(chg));
  ++g_checked;
}

void RefreshFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("hydro_split_refresh_test");
  if (global_variable::my_rank == 0) {
    std::cout << "### hydro_split_refresh_test: " << g_checked << " stage-1 checks;"
              << " max rel |w0 - ConsToPrim(u1)| = " << g_maxdev
              << "; max rel change of p per step = " << g_maxchange
              << "; ghosts vs neighbour / edge cell, max rel = " << g_ghostdev
              << " (" << g_ghostpairs << " internal faces, " << g_ghostends
              << " domain faces)" << std::endl;
  }
  test.CheckTrue(g_checked >= 3, "at least 3 stage-1 checks ran");
  test.CheckTrue(g_maxchange > 1.0e-6,
                 "p changes between steps (the check is not vacuous)");
  test.CheckTrue(g_ghostpairs == pm->nmb_total - 1 && g_ghostends == 2,
                 "every internal x1 face (nmb_total - 1) and both domain faces checked");
  test.CheckNear(g_ghostdev, 0.0, 0.0, 1.0e-14,
                 "ghost zones of u1/w0 equal the neighbour's active cells (internal, "
                 "across ranks) and the edge cell (outflow domain faces)");
  test.CheckNear(g_maxdev, 0.0, 0.0, 1.0e-14,
                 "stage-1 Fluxes see the split-updated state: w0 == ConsToPrim(u1)");
  // release the file-scope Views before Kokkos::finalize
  g_u = DvceArray5D<Real>();
  g_w = DvceArray5D<Real>();
  g_wprev = DvceArray5D<Real>();
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Uniform-density ideal gas at rest with a Gaussian pressure (temperature) bump;
//! enroll the stage-1 check.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) { return; }
  if (pin->GetString("time", "integrator") != "rk2") {
    std::cout << "### hydro_split_refresh_test FAILED: needs integrator = rk2 (the check"
              << " counts two user-source calls per step)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr || pmbp->pmhd != nullptr) {
    std::cout << "### hydro_split_refresh_test FAILED: needs <hydro> and no <mhd>"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *phyd = pmbp->phydro;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto &size = pmbp->pmb->mb_size;
  const Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  const Real p0   = pin->GetOrAddReal("problem", "p0", 0.1);
  const Real amp  = pin->GetOrAddReal("problem", "amp", 1.0);
  const Real x0   = pin->GetOrAddReal("problem", "x0", 0.5);
  const Real wid  = pin->GetOrAddReal("problem", "width", 0.1);
  const Real gm1  = phyd->peos->eos_data.gamma - 1.0;

  auto u0 = phyd->u0;
  par_for("hyd_refresh_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real p = p0*(1.0 + amp*Kokkos::exp(-SQR((x1v - x0)/wid)));
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = p/gm1;
  });
  Kokkos::realloc(g_u, phyd->u1.extent(0), phyd->u1.extent(1), phyd->u1.extent(2),
                  phyd->u1.extent(3), phyd->u1.extent(4));
  Kokkos::realloc(g_w, phyd->w0.extent(0), phyd->w0.extent(1), phyd->w0.extent(2),
                  phyd->w0.extent(3), phyd->w0.extent(4));
  Kokkos::realloc(g_wprev, phyd->w0.extent(0), phyd->w0.extent(1), phyd->w0.extent(2),
                  phyd->w0.extent(3), phyd->w0.extent(4));
  // the reference for the first "the split acts" comparison: primitives of the IC
  phyd->peos->ConsToPrim(u0, g_wprev, false, is, ie, js, je, ks, ke);
  user_srcs = true;
  user_srcs_func = CheckStage1;
  pgen_final_func = RefreshFinalize;
}
