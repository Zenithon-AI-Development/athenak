//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_prim_refresh_test.cpp
//  \brief Unit test (#368): stage-1 Fluxes must see the state left by the turbulence
//  forcing of "before_timeintegrator".
//
//  THE BUG.  TurbulenceDriver::AddForcing runs in "before_timeintegrator" (after
//  InitializeModes) and kicks the momentum of the active cells of u0 after the last
//  ConsToPrim of the previous step.  Nothing refreshed w0 or the ghost zones, so stage-1
//  Fluxes reconstructed from velocities and pressures that did not include the kick, and
//  from ghost zones that did not match the neighbour (same class as #287 item 1).
//
//  ORACLE (exact identity, as in the #287 test of PR #339).  At stage 1, CopyCons has
//  saved the stage-start state in u1, and the user source (called by HydroSrcTerms after
//  the stage update, before the end-of-stage ConsToPrim) still sees the w0 that Fluxes
//  used.  So w0 must equal ConsToPrim(u1) on every active cell, bit for bit (same
//  function, same input), for density, the three velocities and the pressure.  With
//  more than one MeshBlock in x1 the ghost zones of u1 and w0 at each internal x1 face
//  must also equal the neighbour's active cells (a refresh without the exchange fails
//  this); under MPI all blocks are gathered, so faces between ranks are checked
//  too.  On main both differences are the size of one forcing kick (RED).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_turb_prim_refresh_{cpu,mpicpu}.py.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "hydro/hydro.hpp"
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
Real g_maxdev = 0.0;      //!< largest |w0 - ConsToPrim(u1)| (scaled, see below)
Real g_ghostdev = 0.0;    //!< largest |internal ghost - neighbour's active cell|
int g_ghostpairs = 0;     //!< internal block faces checked (all ranks' blocks)
Real g_maxkick = 0.0;     //!< largest |v| reached (the forcing is not vacuous)
DvceArray5D<Real> g_u, g_w, g_bcc;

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
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  // hydro or MHD (the MHD leg: the user source runs in MHDSrcTerms, before CT, so b1 is
  // the stage-start field; the forcing does not change B)
  const bool mhd = (pmbp->pmhd != nullptr);
  DvceArray5D<Real> u1 = mhd ? pmbp->pmhd->u1 : pmbp->phydro->u1;
  DvceArray5D<Real> w0 = mhd ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  Kokkos::deep_copy(g_u, u1);   // ConsToPrim may floor its input: use a copy
  if (mhd) {
    pmbp->pmhd->peos->ConsToPrim(g_u, pmbp->pmhd->b1, g_w, g_bcc, false,
                                 is, ie, js, je, ks, ke);
  } else {
    pmbp->phydro->peos->ConsToPrim(g_u, g_w, false, is, ie, js, je, ks, ke);
  }
  auto w = g_w;
  // density and pressure relative to themselves; velocities relative to the sound
  // speed scale sqrt(p/rho) of the cell (they start at zero)
  Real dev = 0.0, vmax = 0.0;
  Kokkos::parallel_reduce("turb_refresh_check",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &ldev, Real &lv) {
      const Real cs = Kokkos::sqrt(Kokkos::fabs(w(m,IPR,k,j,i)/w(m,IDN,k,j,i)));
      const int vars[5] = {IDN, IVX, IVY, IVZ, IPR};
      for (int v = 0; v < 5; ++v) {
        const int n = vars[v];
        Real ref = (n == IDN || n == IPR) ? Kokkos::fabs(w(m,n,k,j,i)) : cs;
        Real d = Kokkos::fabs(w0(m,n,k,j,i) - w(m,n,k,j,i))/(ref + 1.0e-300);
        if (!(d < 1.0e30)) { d = 1.0e30; }
        if (d > ldev) { ldev = d; }
      }
      for (int n = IVX; n <= IVZ; ++n) {
        lv = Kokkos::fmax(lv, Kokkos::fabs(w(m,n,k,j,i))/(cs + 1.0e-300));
      }
    }, Kokkos::Max<Real>(dev), Kokkos::Max<Real>(vmax));

  // internal ghost zones at x1 faces: block m's outer x1 ghosts of u1 and w0 must equal
  // the active cells of the block m2 that starts where m ends (same j,k range: the
  // blocks tile x1 only), and m2's inner ghosts must equal m's last active cells.  Under
  // MPI the blocks of every rank are gathered first, so faces between ranks are checked
  // too (they are the faces the refresh's MPI exchange fills).
  {
    const int ng = indcs.ng;
    auto hu = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u1);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), w0);
    auto &size = pmbp->pmb->mb_size;
    const int nmbt = pm->nmb_total;
    const int nloc = pmbp->nmb_thispack;
    const std::size_t per = hu.size()/nloc;          // Reals per block (LayoutRight)
    std::vector<Real> gu(per*nmbt), gw(per*nmbt), gsz(4*nmbt);
    std::vector<Real> lsz(4*nloc);
    for (int m = 0; m < nloc; ++m) {
      lsz[4*m+0] = size.h_view(m).x1min;
      lsz[4*m+1] = size.h_view(m).x1max;
      lsz[4*m+2] = size.h_view(m).x2min;
      lsz[4*m+3] = size.h_view(m).x3min;
    }
#if MPI_PARALLEL_ENABLED
    const int nr = global_variable::nranks;
    std::vector<int> cnt(nr), dsp(nr), cnt4(nr), dsp4(nr);
    for (int r = 0; r < nr; ++r) {
      cnt[r] = static_cast<int>(per)*pm->nmb_eachrank[r];
      dsp[r] = static_cast<int>(per)*pm->gids_eachrank[r];
      cnt4[r] = 4*pm->nmb_eachrank[r];
      dsp4[r] = 4*pm->gids_eachrank[r];
    }
    MPI_Allgatherv(hu.data(), cnt[global_variable::my_rank], MPI_ATHENA_REAL,
                   gu.data(), cnt.data(), dsp.data(), MPI_ATHENA_REAL, MPI_COMM_WORLD);
    MPI_Allgatherv(hw.data(), cnt[global_variable::my_rank], MPI_ATHENA_REAL,
                   gw.data(), cnt.data(), dsp.data(), MPI_ATHENA_REAL, MPI_COMM_WORLD);
    MPI_Allgatherv(lsz.data(), cnt4[global_variable::my_rank], MPI_ATHENA_REAL,
                   gsz.data(), cnt4.data(), dsp4.data(), MPI_ATHENA_REAL,
                   MPI_COMM_WORLD);
#else
    std::copy(hu.data(), hu.data() + per*nloc, gu.begin());
    std::copy(hw.data(), hw.data() + per*nloc, gw.begin());
    gsz = lsz;
#endif
    const int nn = static_cast<int>(hu.extent(1)), n3 = static_cast<int>(hu.extent(2));
    const int n2 = static_cast<int>(hu.extent(3)), n1 = static_cast<int>(hu.extent(4));
    auto at = [&](const std::vector<Real> &a, int m, int n, int k, int j, int i) {
      return a[(((static_cast<std::size_t>(m)*nn + n)*n3 + k)*n2 + j)*n1 + i];
    };
    Real gdev = 0.0;
    int pairs = 0;
    for (int m = 0; m < nmbt; ++m) {
      for (int m2 = 0; m2 < nmbt; ++m2) {
        if (gsz[4*m+1] != gsz[4*m2+0]) { continue; }
        if (gsz[4*m+2] != gsz[4*m2+2] || gsz[4*m+3] != gsz[4*m2+3]) { continue; }
        ++pairs;
        for (int k = ks; k <= ke; ++k) {
          for (int j = js; j <= je; ++j) {
            for (int g = 0; g < ng; ++g) {
              const Real sc = std::fabs(at(gu,m2,IDN,k,j,is+g))
                            + std::fabs(at(gu,m2,IEN,k,j,is+g));
              const Real sw = std::fabs(at(gw,m2,IDN,k,j,is+g))
                            + std::fabs(at(gw,m2,IPR,k,j,is+g));
              for (int n = 0; n < 5; ++n) {
                gdev = std::fmax(gdev, std::fabs(at(gu,m,n,k,j,ie+1+g)
                                                 - at(gu,m2,n,k,j,is+g))/sc);
                gdev = std::fmax(gdev, std::fabs(at(gu,m2,n,k,j,is-1-g)
                                                 - at(gu,m,n,k,j,ie-g))/sc);
                gdev = std::fmax(gdev, std::fabs(at(gw,m,n,k,j,ie+1+g)
                                                 - at(gw,m2,n,k,j,is+g))/sw);
              }
            }
          }
        }
      }
    }
    g_ghostpairs += pairs;   // the same on every rank (global data)
    g_ghostdev = std::fmax(g_ghostdev, gdev);
  }
  g_maxdev = std::fmax(g_maxdev, GlobalMax(dev));
  g_maxkick = std::fmax(g_maxkick, GlobalMax(vmax));
  ++g_checked;
}

void RefreshFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("turb_prim_refresh_test");
  const Real gdev = GlobalMax(g_ghostdev);
  const int pairs = g_ghostpairs;   // computed from the gathered blocks of all ranks
  if (global_variable::my_rank == 0) {
    std::cout << "### turb_prim_refresh_test: " << g_checked << " stage-1 checks;"
              << " max |w0 - ConsToPrim(u1)| (rel) = " << g_maxdev
              << "; internal ghosts vs neighbour (rel) = " << gdev << " ("
              << pairs << " face checks); max |v|/c_s = " << g_maxkick << std::endl;
  }
  test.CheckTrue(g_checked >= 3, "at least 3 stage-1 checks ran");
  test.CheckTrue(g_maxkick > 1.0e-6, "the forcing moves the gas (check not vacuous)");
  test.CheckNear(g_maxdev, 0.0, 0.0, 0.0,
                 "stage-1 w0 equals ConsToPrim(u1) bit for bit (rho, v, p)");
  if (pairs > 0) {
    test.CheckNear(gdev, 0.0, 0.0, 0.0,
                   "internal ghost zones of u1/w0 equal the neighbour's active cells");
  }
  // release the file-scope Views before Kokkos::finalize
  g_u = DvceArray5D<Real>();
  g_w = DvceArray5D<Real>();
  g_bcc = DvceArray5D<Real>();
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Uniform gas at rest (rho = 1, p = 1; MHD: plus a uniform oblique field) with
//! turbulence driving; the user source checks the stage-1 identity.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = CheckStage1;
  pgen_final_func = RefreshFinalize;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  const bool mhd = (pmbp->pmhd != nullptr);
  if (pmbp->pturb == nullptr || (pmbp->phydro != nullptr) == mhd ||
      pmbp->pionn != nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_prim_refresh_test needs a pure <hydro> or pure <mhd> run with "
              << "<turb_driving>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::string integ = pin->GetString("time", "integrator");
  if (integ != "rk2") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_prim_refresh_test counts stages for rk2 only" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  DvceArray5D<Real> u0 = mhd ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  DvceArray5D<Real> w0 = mhd ? pmbp->pmhd->w0 : pmbp->phydro->w0;
  Kokkos::realloc(g_u, u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3),
                  u0.extent(4));
  Kokkos::realloc(g_w, w0.extent(0), w0.extent(1), w0.extent(2), w0.extent(3),
                  w0.extent(4));
  if (mhd) {
    Kokkos::realloc(g_bcc, u0.extent(0), 3, u0.extent(2), u0.extent(3), u0.extent(4));
  }
  if (restart) return;

  const Real gm1 = (mhd ? pmbp->pmhd->peos->eos_data.gamma
                        : pmbp->phydro->peos->eos_data.gamma) - 1.0;
  // MHD leg: a uniform oblique field B = b0 (1, 1, 1)/sqrt(3) (beta = 2 p/B^2 = 2 for
  // b0 = 1), so the MHD fluxes and the bcc output of ConsToPrim are not trivial
  const Real b0 = pin->GetOrAddReal("problem", "b0", 1.0)/std::sqrt(3.0);
  Real emag = 0.0;
  if (mhd) {
    Kokkos::deep_copy(pmbp->pmhd->b0.x1f, b0);
    Kokkos::deep_copy(pmbp->pmhd->b0.x2f, b0);
    Kokkos::deep_copy(pmbp->pmhd->b0.x3f, b0);
    emag = 1.5*b0*b0;
  }
  Kokkos::deep_copy(u0, 0.0);
  auto &indcs = pmy_mesh_->mb_indcs;
  par_for("turb_refresh_ic", DevExeSpace(), 0, pmbp->nmb_thispack-1, indcs.ks, indcs.ke,
          indcs.js, indcs.je, indcs.is, indcs.ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u0(m,IDN,k,j,i) = 1.0;
    u0(m,IEN,k,j,i) = 1.0/gm1 + emag;
  });
}
