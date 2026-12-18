//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_restart_test.cpp
//  \brief HED source tallies across a restart (#356) and late-arriving fuel (#355).
//
//  problem/mode = restart: a static cylinder of hot DT fuel (isobaric radial profile, a
//  fuel tracer that is 1 inside r_fuel and 0 outside) with <preheat>, <burn> (depletion
//  on) and <alpha> (local deposition) all on.  At the end it writes a checksum file
//  hed_restart_<problem/tag>.txt: time, cycle, the nine cumulative HED tallies summed
//  over ranks (preheat, burn yield / energy / weights / ndot, alpha deposited / out),
//  the time step, and the sums over active cells of the total energy, the alpha energy
//  and the three species, all with 17 digits.  Before #356 the tallies were not in
//  restart files, so a restarted run counted them from zero.
//
//  problem/mode = plain: the same state without HED blocks (no checks): a restart file
//  without the HED record, which a restart that adds the HED blocks must accept with
//  the tallies at 0.
//
//  problem/mode = inject: cold fuel (below <burn> t_min_kev: nothing burns) with
//  depletion on; the fuel tracer is 1 inside r_fuel and 0 outside.  From time t_inject
//  a user source turns cells with r > r_inject (which held no fuel and so no species)
//  into fuel (tracer = rho).  Before #355 the species were seeded only on the first
//  step, so this fuel never got species and could never burn.  The finalize hook
//  checks that every active cell holds the seeded composition u_s = rho f x_s
//  m_u/m_ion (f the tracer fraction), the injected cells included.  With
//  problem/inject_hot = true the gas is hot, there is no fuel at t = 0 and the
//  injection starts at once: the yield must be positive (before #355 the injected
//  fuel never got species and never burned).
//
//  ORACLE (ADR-0008).  restart: identity with the uninterrupted run (the wrapper compares
//  the checksum files).  inject: the closed-form seeded composition.
//  Built/run by tst/test_suite/unit_tests/test_unit_hed_restart_{cpu,mpicpu}.py.

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "srcterms/hed_sources.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
char g_tag[64] = "run";     // problem/tag, names the checksum file
bool g_inject = false;      // mode = inject
Real g_t_inject = 0.0;      // inject: time from which the outer cells become fuel
Real g_r_inject = 0.0;      // inject: cells with centre r > r_inject become fuel
int g_fs = 0;               // fuel-tracer scalar
bool g_hot = false;         // inject: hot leg (checks the late fuel burns)

Real GlobalSum(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return global;
}

//! volume integral of conserved component n over active cells, summed over ranks
Real VolumeIntegral(MeshBlockPack *pmbp, int n) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  auto u0 = pmbp->pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Real s = 0.0;
  Kokkos::parallel_reduce("hed_rst_integral",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &ls) {
      Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                            size.d_view(m).dx3, rm, rp);
      ls += u0(m,n,k,j,i)*vol;
    }, Kokkos::Sum<Real>(s));
  return GlobalSum(s);
}

//! inject mode: from t_inject on, the cells with centre r > r_inject hold fuel (f = 1)
void InjectFuel(Mesh *pm, const Real bdt) {
  if (pm->time < g_t_inject) { return; }
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int ifs = pmbp->pmhd->nmhd + g_fs;
  const Real rinj = g_r_inject;
  auto u0 = pmbp->pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  par_for("hed_inject", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    if (r > rinj) { u0(m,ifs,k,j,i) = u0(m,IDN,k,j,i); }
  });
}

void RestartFinal(ParameterInput *pin, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  auto *phed = pmhd->phed;
  Real t[hed::HEDSources::kNumRestartTallies];
  phed->GetRestartTallies(t, true);   // collective: the sums over ranks
  // the depletion time-step limit binds when dt is below the CFL value: report it
  const Real dt_burn = phed->dtnew;
  const int isp = pmhd->nmhd + phed->burn.species_scalar;
  const Real e = VolumeIntegral(pmbp, IEN);
  const Real ea = VolumeIntegral(pmbp, pmhd->nmhd + phed->alpha.scalar);
  const Real sd = VolumeIntegral(pmbp, isp);
  const Real st = VolumeIntegral(pmbp, isp + 1);
  const Real sh = VolumeIntegral(pmbp, isp + 2);
  if (global_variable::my_rank == 0) {
    char line[1024];
    std::snprintf(line, sizeof(line),
      "time=%.17e ncycle=%d preheat=%.17e yield=%.17e edep=%.17e w_ti=%.17e "
      "w_p=%.17e w_rho=%.17e ndot=%.17e edep_a=%.17e eout_a=%.17e dt=%.17e "
      "dt_burn_rank0=%.17e E=%.17e E_alpha=%.17e D=%.17e T=%.17e He3=%.17e\n",
      pm->time, pm->ncycle, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8],
      pm->dt, dt_burn, e, ea, sd, st, sh);
    std::string fname = std::string("hed_restart_") + g_tag + ".txt";
    FILE *f = std::fopen(fname.c_str(), "w");
    std::fputs(line, f);
    std::fclose(f);
    std::cout << "### hed_restart_test [" << g_tag << "] " << line;
  }
}

void InjectFinal(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("hed_restart_test inject");
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  const auto &bq = pmhd->phed->burn;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmhd = pmhd->nmhd;
  const int isp = nmhd + bq.species_scalar, ifs = nmhd + g_fs;
  const Real per_ion = 1.66053907e-24/bq.mass_per_ion;
  const Real x[3] = {bq.x_d, std::fmax(1.0 - bq.x_d - bq.x_he3, 0.0), bq.x_he3};
  const Real x0 = x[0], x1 = x[1], x2 = x[2];
  const Real rinj = g_r_inject;
  auto u0 = pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  Real dev = 0.0, dmin_inj = 1.0e300, ninj = 0.0;
  Kokkos::parallel_reduce("hed_inject_check",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},
                                           {pmbp->nmb_thispack,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &ld, Real &lmin, Real &ln) {
      const Real rho = u0(m,IDN,k,j,i);
      const Real f = fmin(fmax(u0(m,ifs,k,j,i)/rho, 0.0), 1.0);
      const Real xs[3] = {x0, x1, x2};
      for (int s = 0; s < 3; ++s) {
        const Real want = rho*f*xs[s]*per_ion;
        const Real got = u0(m,isp+s,k,j,i);
        // relative to the D density of pure fuel (a zero target is matched absolutely)
        ld = fmax(ld, fabs(got - want)/(rho*x0*per_ion));
      }
      Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      if (r > rinj) {
        lmin = fmin(lmin, u0(m,isp,k,j,i)/(rho*x0*per_ion));
        ln += 1.0;
      }
    }, Kokkos::Max<Real>(dev), Kokkos::Min<Real>(dmin_inj), Kokkos::Sum<Real>(ninj));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &dev, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &dmin_inj, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &ninj, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  const Real yield = GlobalSum(pmhd->phed->burn_tally.yield_n);
  if (global_variable::my_rank == 0) {
    std::cout << "### hed_restart_test inject: t=" << pm->time << " (t_inject="
              << g_t_inject << "), " << ninj << " injected cells, min D/(rho x_d "
              << "m_u/m_ion) there = " << dmin_inj << ", max |species - seeded| (rel) = "
              << dev << ", yield = " << yield << std::endl;
  }
  test.CheckTrue(pm->time > g_t_inject, "the run passes t_inject");
  test.CheckTrue(ninj > 0.0, "some cells are injected");
  if (g_hot) {
    // hot leg: no fuel at t = 0 (r_fuel = 0), so all the burn comes from the injected
    // fuel; before #355 it never got species and the yield stayed exactly 0
    test.CheckTrue(yield > 0.0, "the injected hot fuel burns (#355)");
    test.Finish();
    return;
  }
  test.CheckTrue(yield == 0.0, "the cold fuel does not burn");
  // the injected cells are pure fuel (f = 1): D = rho x_d m_u/m_ion, from the closed form
  test.CheckNear(dmin_inj, 1.0, 1.0e-14, 0.0,
                 "late-arriving fuel is seeded with species (#355)");
  test.CheckTrue(dev < 1.0e-14, "every cell holds the seeded composition rho f x_s "
                 "m_u/m_ion");
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Seed the static fuel cylinder (fresh runs only) and enroll the hooks.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  const bool plain = (pin->GetString("problem", "mode") == "plain");
  if (pmbp->pmhd == nullptr || (!plain && (pmbp->pmhd->phed == nullptr ||
      !pmbp->pmhd->phed->burn_on || !pmbp->pmhd->phed->burn.deplete))) {
    std::cout << "### hed_restart_test FAILED: needs <mhd> and <burn> depletion = true"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::snprintf(g_tag, sizeof(g_tag), "%s",
                pin->GetOrAddString("problem", "tag", "run").c_str());
  const std::string mode = pin->GetString("problem", "mode");
  g_inject = (mode == "inject");
  if (!g_inject && mode != "restart" && mode != "plain") {
    std::cout << "### hed_restart_test FAILED: problem/mode must be restart, inject or "
              << "plain" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  g_hot = pin->GetOrAddBoolean("problem", "inject_hot", false);
  auto *pmhd = pmbp->pmhd;
  // plain mode (no HED blocks): the same state, fuel tracer in scalar 0
  g_fs = plain ? pin->GetInteger("problem", "fuel_scalar") : pmhd->phed->burn.fuel_scalar;
  if (g_fs < 0) {
    std::cout << "### hed_restart_test FAILED: needs <burn> fuel_scalar" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  g_t_inject = pin->GetOrAddReal("problem", "t_inject", 0.0);
  g_r_inject = pin->GetOrAddReal("problem", "r_inject", 0.0);
  if (g_inject) {
    user_srcs_func = InjectFuel;
    pgen_final_func = InjectFinal;
  } else if (!plain) {
    pgen_final_func = RestartFinal;
  }
  if (restart) return;

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd, nscal = pmhd->nscalars;
  const Real rho0 = pin->GetReal("problem", "rho0");
  const Real p0 = pin->GetReal("problem", "p0");
  const Real slope = pin->GetOrAddReal("problem", "rho_slope", 0.0);
  const Real rfuel = pin->GetReal("problem", "r_fuel");
  const Real eint0 = p0/(pmhd->peos->eos_data.gamma - 1.0);
  const int fs = g_fs;
  auto size = pmbp->pmb->mb_size;
  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  par_for("hed_rst_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    u0(m,IDN,k,j,i) = rho0*(1.0 + slope*r*r);   // isobaric: T_i falls with r
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint0;
    for (int n = 0; n < nscal; ++n) { u0(m,nmhd+n,k,j,i) = 0.0; }
    if (r < rfuel) { u0(m,nmhd+fs,k,j,i) = u0(m,IDN,k,j,i); }
  });
}
