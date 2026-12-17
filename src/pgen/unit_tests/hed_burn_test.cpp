//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_burn_test.cpp
//  \brief Driver-integrated unit test for the thermonuclear burn source (issue #239,
//  Ellison et al. 2025 sec. 2.1.1/3.5/3.6; srcterms/hed_sources.hpp, bosch_hale.hpp).
//
//  The pgen seeds a static, field-free, uniform ideal-gas cylinder of hot fuel (rho0,
//  p0, optional fuel-tracer fraction and e_ele scalar), enrolls the burn history columns
//  (yield_n, ndot, edep_tn, bw_Ti, bw_p, bw_rho) and a finalize hook.  The Python wrapper
//  checks the history against an INDEPENDENT ODE integration of the 0-D burn (its own
//  transcription of Bosch-Hale, itself checked against the published table).  The
//  finalize hook checks:
//
//   (1) bosch_hale::Reactivity against the Bosch-Hale (1992) Table VIII values as
//       reproduced in UWFDM-1268 (Table 6), 1-100 keV, all three channels, to 0.5%
//       (the table carries 3 significant figures), and against the independent NRL
//       Plasma Formulary (Duane) values to 30% (a different fit);
//   (2) the closed box's total energy rises by exactly the deposited tally (the burn is
//       the only energy source; the neutrons leave);
//   (3) the state stays static and uniform (every cell burns identically), except on
//       the isobaric radial-profile leg (problem/rho_slope), which the wrapper checks
//       against a cell quadrature of the Eq. 24 weighting.
//
//  A tabulated_3t leg (problem/t0_ev) seeds the fuel from the IONMIX D table at
//  T_e = T_i = t0 and runs briefly, so the wrapper checks the yield against the closed
//  form n^2/2 <sv>(t0) V t: this pins the eV->keV handling of the cached T_i.
//
//  ORACLE (ADR-0008): published reactivity tables + an independent 0-D ODE.
//  Built/run by tst/test_suite/unit_tests/test_unit_hed_burn_cpu.py.

#include <cmath>
#include <iomanip>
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
#include "outputs/outputs.hpp"
#include "srcterms/bosch_hale.hpp"
#include "srcterms/hed_sources.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
Real g_e0 = 0.0;          //!< initial volume-integrated total energy
Real g_ffuel = 1.0;       //!< fuel-tracer mass fraction (1 without a tracer, #285)
Real g_v0 = 0.0;          //!< #347 flow leg: uniform x1 velocity (0: static legs)

Real GlobalSum(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return global;
}

//! \brief Cylindrical-volume integral of conserved component `n` over active cells.
Real VolumeIntegral(MeshBlockPack *pmbp, int n) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  auto u0 = pmbp->pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Real s = 0.0;
  Kokkos::parallel_reduce("burn_integral",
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

void BurnHistory(HistoryData *pdata, Mesh *pm) {
  pdata->nhist = 0;
  pm->pmb_pack->pmhd->phed->AppendBurnHistory(pdata);
}

//! \brief Bosch-Hale (1992) reactivities as tabulated in UWFDM-1268 Table 6 [cm^3/s].
void CheckReactivityTable(unit_test::UnitTest *test) {
  using bosch_hale::Reaction;
  const Real tk[7] = {1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0};
  const Real dt[7]  = {6.86e-21, 2.98e-19, 1.37e-17, 1.14e-16, 4.33e-16, 8.65e-16,
                       8.45e-16};
  const Real ddn[7] = {9.93e-23, 3.11e-21, 9.13e-20, 6.02e-19, 2.60e-18, 1.13e-17,
                       2.68e-17};
  const Real ddp[7] = {1.02e-22, 3.15e-21, 9.02e-20, 5.78e-19, 2.40e-18, 9.84e-18,
                       2.24e-17};
  // NRL Plasma Formulary (2019) p. 45, from the Duane fits (independent of Bosch-Hale)
  const Real nrl_dt[7] = {5.5e-21, 2.6e-19, 1.3e-17, 1.1e-16, 4.2e-16, 8.7e-16, 8.5e-16};
  const Real nrl_dd[7] = {1.5e-22, 5.4e-21, 1.8e-19, 1.2e-18, 5.2e-18, 2.1e-17, 4.5e-17};
  Real worst = 0.0, worst_nrl = 0.0;
  for (int n = 0; n < 7; ++n) {
    Real a = bosch_hale::Reactivity(Reaction::dt_n, tk[n]);
    Real b = bosch_hale::Reactivity(Reaction::dd_n, tk[n]);
    Real c = bosch_hale::Reactivity(Reaction::dd_p, tk[n]);
    worst = std::fmax(worst, std::fabs(a/dt[n] - 1.0));
    worst = std::fmax(worst, std::fabs(b/ddn[n] - 1.0));
    worst = std::fmax(worst, std::fabs(c/ddp[n] - 1.0));
    worst_nrl = std::fmax(worst_nrl, std::fabs(a/nrl_dt[n] - 1.0));
    // the NRL "DD" entry is the sum of both branches; skip 1 keV where Duane's fit is
    // known to be poor (45% off Bosch-Hale)
    if (n > 0) worst_nrl = std::fmax(worst_nrl, std::fabs((b + c)/nrl_dd[n] - 1.0));
  }
  if (global_variable::my_rank == 0) {
    std::cout << "### hed_burn_test: Bosch-Hale vs UWFDM-1268 table max rel dev="
              << worst << ", vs NRL formulary (2-100 keV DD, 1-100 keV DT)="
              << worst_nrl << std::endl;
  }
  test->CheckTrue(worst < 5.0e-3, "Bosch-Hale <sigma v> matches the published table "
                                  "(3 significant figures)");
  test->CheckTrue(worst_nrl < 0.3, "Bosch-Hale <sigma v> within 30% of the NRL "
                                   "formulary (independent fit)");
  // range policy: zero below t_min, held at the 100 keV value above the fit range
  // #285: 3He(d,p)4He vs the same table (UWFDM-1268 Table 6), and its 0.5-190 keV range
  const Real dhe[7] = {3.05e-26, 1.40e-23, 6.36e-21, 2.12e-19, 3.48e-18, 5.55e-17,
                       1.72e-16};
  Real worst_dhe = 0.0;
  for (int n = 0; n < 7; ++n) {
    Real v = bosch_hale::Reactivity(Reaction::dhe3_p, tk[n]);
    worst_dhe = std::fmax(worst_dhe, std::fabs(v/dhe[n] - 1.0));
  }
  test->CheckTrue(worst_dhe < 5.0e-3, "Bosch-Hale 3He(d,p)4He <sigma v> matches the "
                                      "published table");
  test->CheckTrue(bosch_hale::ClampedReactivityRange(Reaction::dhe3_p, 0.4,
                  bosch_hale::kTminDHe3KeV, bosch_hale::kTmaxDHe3KeV) == 0.0,
                  "no D-3He burn below its 0.5 keV fit range");
  test->CheckTrue(bosch_hale::ClampedReactivityRange(Reaction::dhe3_p, 150.0,
                  bosch_hale::kTminDHe3KeV, bosch_hale::kTmaxDHe3KeV) ==
                  bosch_hale::Reactivity(Reaction::dhe3_p, 150.0) &&
                  bosch_hale::Reactivity(Reaction::dhe3_p, 150.0) >
                  1.2*bosch_hale::Reactivity(Reaction::dhe3_p, 100.0),
                  "D-3He reactivity not held at 100 keV (150 keV is inside its fit)");
  test->CheckTrue(bosch_hale::ClampedReactivityRange(Reaction::dhe3_p, 500.0,
                  bosch_hale::kTminDHe3KeV, bosch_hale::kTmaxDHe3KeV) ==
                  bosch_hale::Reactivity(Reaction::dhe3_p, 190.0),
                  "D-3He reactivity held at 190 keV above its fit range");
  test->CheckTrue(bosch_hale::ClampedReactivity(Reaction::dt_n, 0.1, 0.2) == 0.0,
                  "no burn below t_min");
  test->CheckTrue(bosch_hale::ClampedReactivity(Reaction::dt_n, 300.0, 0.2) ==
                  bosch_hale::Reactivity(Reaction::dt_n, 100.0),
                  "reactivity held at 100 keV above the fit range");
}

void BurnFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("hed_burn_test");
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  CheckReactivityTable(&test);
  test.CheckTrue(pmhd->phed != nullptr && pmhd->phed->burn_on,
                 "<burn> block builds the HED source object");
  if (pmhd->phed == nullptr) { test.Finish(); return; }

  const Real tally = GlobalSum(pmhd->phed->burn_tally.edep);
  const Real yield = GlobalSum(pmhd->phed->burn_tally.yield_n);
  const Real e_fin = VolumeIntegral(pmbp, IEN);
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(15) << "### hed_burn_test: edep=" << tally
              << " dE_tot=" << (e_fin - g_e0) << " yield(mesh)=" << yield << std::endl;
  }
  if (g_v0 != 0.0) {
    // #347 flow leg: cold (below t_min, nothing burns) depleting fuel with a density
    // sinusoid advected through periodic MeshBlocks.  The species were seeded as
    // rho x_s m_u/m_ion and are advected with the same mass flux as rho, so
    // species_s/rho must keep its seeded value x_s m_u/m_ion in every cell to round-off
    // (a species that misses its stage-1 flux, e.g. w0 not seeded, departs at O(v dt
    // grad rho/rho)).
    const auto &bq = pmhd->phed->burn;
    test.CheckTrue(bq.deplete, "flow leg runs with depletion on");
    test.CheckTrue(tally == 0.0 && yield == 0.0, "flow leg: the cold fuel does not burn");
    const Real per_ion = 1.66053907e-24/bq.mass_per_ion;
    const Real xs0 = bq.x_d*per_ion;
    const Real xs1 = std::fmax(1.0 - bq.x_d - bq.x_he3, 0.0)*per_ion;
    auto &ind = pm->mb_indcs;
    const int isp = pmhd->nmhd + bq.species_scalar;
    auto u0 = pmhd->u0;
    Real dev = 0.0, rmin = 1.0e300, rmax = 0.0;
    Kokkos::parallel_reduce("burn_flow_ratio",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0, ind.ks, ind.js, ind.is},
          {pmbp->nmb_thispack, ind.ke+1, ind.je+1, ind.ie+1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                    Real &ld, Real &lmn, Real &lmx) {
        const Real rho = u0(m,IDN,k,j,i);
        ld = fmax(ld, fabs(u0(m,isp,k,j,i)/rho/xs0 - 1.0));
        ld = fmax(ld, fabs(u0(m,isp+1,k,j,i)/rho/xs1 - 1.0));
        lmn = fmin(lmn, rho);
        lmx = fmax(lmx, rho);
      }, Kokkos::Max<Real>(dev), Kokkos::Min<Real>(rmin), Kokkos::Max<Real>(rmax));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &dev, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &rmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &rmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (global_variable::my_rank == 0) {
      std::cout << std::setprecision(6) << "### hed_burn_test #347 flow: max |species/"
                << "rho / seeded - 1| = " << dev << ", rho in [" << rmin << ", " << rmax
                << "]" << std::endl;
    }
    test.CheckTrue(rmax > 1.05*rmin, "flow leg: the density profile is non-uniform");
    test.CheckTrue(dev < 1.0e-12, "flow leg: species/rho stays at its seeded value "
                   "while the fuel is advected across MeshBlocks");
    test.CheckNear(e_fin - g_e0, 0.0, 0.0, 1.0e-12*std::fabs(g_e0),
                   "flow leg: total energy conserved in the periodic box");
    test.Finish();
    return;
  }
  test.CheckTrue(tally > 0.0 && yield > 0.0, "the hot fuel burns");

  // #285 depletion bookkeeping: the species lost/gained must be exactly what the tallied
  // reactions consumed/made.  Without the secondary reaction the three species changes
  // fix the three reaction counts (D(d,n)3He = d3He; D(d,p)T and D-T from dD and dT),
  // so the neutron yield (D-T + D(d,n)3He) and the deposited energy follow from the
  // species alone.  With D(3He,p)4He the four counts are not fixed by the three species
  // changes plus the yield (the system is singular), so only the D loss is checked.
  const auto &bp = pmhd->phed->burn;
  if (bp.deplete) {
    const Real amu = 1.66053907e-24, mev = 1.602176634e-6;
    const Real len3 = bp.len_cgs*bp.len_cgs*bp.len_cgs;
    const Real to_n = bp.rho_cgs/amu*len3;                  // code species x vol -> ions
    const Real nfuel = VolumeIntegral(pmbp, IDN)*g_ffuel*bp.rho_cgs*len3/bp.mass_per_ion;
    const int isp = pmhd->nmhd + bp.species_scalar;
    Real dsp[3];
    const Real x0[3] = {bp.x_d, std::fmax(1.0 - bp.x_d - bp.x_he3, 0.0), bp.x_he3};
    for (int s = 0; s < 3; ++s) {
      dsp[s] = VolumeIntegral(pmbp, isp + s)*to_n - x0[s]*nfuel;
    }
    test.CheckTrue(dsp[0] < 0.0, "depletion: deuterium is consumed");
    if (!bp.secondary) {
      const Real c_ddn = dsp[2];
      const Real c_ddp = (-dsp[0] - 2.0*dsp[2] + dsp[1])/3.0;
      const Real c_dt = c_ddp - dsp[1];
      const Real y_sp = c_dt + c_ddn;
      const Real e_sp = (c_dt*3.52 + c_ddn*0.82 + c_ddp*4.03)*mev/(bp.prs_cgs*len3);
      if (global_variable::my_rank == 0) {
        std::cout << std::setprecision(15) << "### hed_burn_test #285: D burn-up "
                  << -dsp[0]/(bp.x_d*nfuel) << ", yield from species " << y_sp
                  << " (tally " << yield << "), edep from species " << e_sp
                  << std::endl;
      }
      test.CheckNear(y_sp, yield, 1.0e-9, 0.0,
                     "depletion: neutron yield == D-T + D(d,n)3He from the species");
      test.CheckNear(e_sp, tally, 1.0e-9, 0.0,
                     "depletion: deposited energy == reactions x Q from the species");
    }
  }
  test.CheckNear(e_fin - g_e0, tally, 1.0e-10, 1.0e-13*std::fabs(g_e0),
                 "total energy rises by exactly the deposited charged-product energy");

  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto u0 = pmhd->u0;
  Real emin = 1.0e300, emax = -1.0e300, vmax = 0.0;
  Kokkos::parallel_reduce("burn_uniform",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &lmin, Real &lmax, Real &lv) {
      lmin = fmin(lmin, u0(m,IEN,k,j,i));
      lmax = fmax(lmax, u0(m,IEN,k,j,i));
      lv = fmax(lv, fabs(u0(m,IM1,k,j,i)/u0(m,IDN,k,j,i)));
    }, Kokkos::Min<Real>(emin), Kokkos::Max<Real>(emax), Kokkos::Max<Real>(vmax));
  if (pin->GetOrAddReal("problem", "rho_slope", 0.0) == 0.0) {
    test.CheckTrue((emax - emin) < 1.0e-12*emax, "every cell burns identically");
    test.CheckTrue(vmax < 1.0e-8, "the uniform burning gas stays static");
  }
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Seed a static uniform hot fuel cylinder; enroll the burn history and checks.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr || pmbp->pmhd->phed == nullptr) {
    std::cout << "### hed_burn_test FAILED: needs <mhd> and a <burn> block" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *pmhd = pmbp->pmhd;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd;
  const int nscal = pmhd->nscalars;
  const Real rho0 = pin->GetReal("problem", "rho0");
  const Real p0   = pin->GetReal("problem", "p0");
  const Real fele = pin->GetOrAddReal("problem", "fele0", 0.0);   // e_ele/e_int (scal 0)
  const Real ffuel = pin->GetOrAddReal("problem", "fuel_frac", 1.0);
  // isobaric radial profile rho = rho0 (1 + rho_slope r^2), p = p0 (static, ideal EOS):
  // T_i varies with r, so the burn weighting of Eq. 24 is exercised
  const Real slope = pin->GetOrAddReal("problem", "rho_slope", 0.0);
  // #347 flow leg (Cartesian, periodic x1): uniform velocity v0 and an isobaric density
  // sinusoid rho0 (1 + rho_amp sin(2 pi (x1 - x1min)/L1))
  const Real v0 = pin->GetOrAddReal("problem", "v0", 0.0);
  const Real ramp = pin->GetOrAddReal("problem", "rho_amp", 0.0);
  const Real x1lo = pmy_mesh_->mesh_size.x1min;
  const Real len1 = pmy_mesh_->mesh_size.x1max - x1lo;
  const Real twopi = 2.0*M_PI;
  const int nx1 = indcs.nx1;
  auto size = pmbp->pmb->mb_size;
  const int fs = pmhd->phed->burn.fuel_scalar;
  const bool ele = ((pmhd->ele_pdv || pmhd->peos->eos_data.is_tabulated) && nscal > 0);
  // tabulated_3t leg: seed the state from the table at T_e = T_i = problem/t0_ev
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  Real eint0 = p0/(pmhd->peos->eos_data.gamma - 1.0);
  Real eele0 = fele*eint0;
  if (tab) {
    const Real t0 = pin->GetReal("problem", "t0_ev");
    // the table lives in device memory: evaluate it in a one-element device reduction
    auto tbl = pmhd->eos_tbl;
    Real ee = 0.0, ei = 0.0;
    Kokkos::parallel_reduce("burn_tab_seed", Kokkos::RangePolicy<>(DevExeSpace(), 0, 1),
    KOKKOS_LAMBDA(const int, Real &se, Real &si) {
      se += tbl.EnergyEle(rho0, t0);
      si += tbl.EnergyIon(rho0, t0);
    }, Kokkos::Sum<Real>(ee), Kokkos::Sum<Real>(ei));
    eele0 = rho0*ee;
    eint0 = eele0 + rho0*ei;
  }

  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  par_for("burn_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    u0(m,IDN,k,j,i) = rho0*(1.0 + slope*r*r)*(1.0 + ramp*sin(twopi*(r - x1lo)/len1));
    u0(m,IM1,k,j,i) = u0(m,IDN,k,j,i)*v0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint0 + 0.5*u0(m,IDN,k,j,i)*v0*v0;
    for (int n = 0; n < nscal; ++n) { u0(m,nmhd+n,k,j,i) = 0.0; }
    if (ele) { u0(m,nmhd,k,j,i) = eele0; }
    if (fs >= 0) { u0(m,nmhd+fs,k,j,i) = ffuel*u0(m,IDN,k,j,i); }
  });
  g_e0 = VolumeIntegral(pmbp, IEN);
  g_ffuel = (fs >= 0) ? ffuel : 1.0;
  g_v0 = v0;
  user_hist_func = BurnHistory;
  pgen_final_func = BurnFinalize;
}
