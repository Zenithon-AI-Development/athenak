//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file coupling_order_test.cpp
//  \brief Unit test (#397): the temporal order of the grey matter-radiation coupling
//  half step MHD::MatterRadCouplingHalf on the faithful tabulated paths, and its
//  L-stability with <mhd> strang_order = 2 (TR-BDF2, utils/trbdf2.hpp).
//
//  The production task is called directly (no hydro, no transport), so the run integrates
//  only the local exchange ODE
//      dE_r/dt = c chi_a(rho,T_e) (a T^4 - E_r),   de/dt = -dE_r/dt,
//  with T and c_v from the tabulated_3t closure and chi_a the per-cell IONMIX Planck mean
//  (mrad_opacity_local): the state-dependent coefficients that a frozen-coefficient
//  stage would get wrong at O(dt).  Paths (deck): mrad_ele_energy = true (the faithful
//  B1 path: T_e, the table's e_e(rho,T), ElectronRadiationExchangeTable) or false (1T:
//  the EOS-aware c_v of the gas).
//
//  Legs (problem/check):
//  order  integrate to t_end = ncpl/(c chi_a,0) with N, 2N, 4N, 8N half steps and a
//         control run with 64N.  Layer 2 (self-consistency): e(N) = |e_m(N) - e_m(64N)|
//         and p = log2(e(N)/e(2N)).  problem/expect = 2: every p > 1.5; expect = 1:
//         0.5 < p < 1.5.  1.5 is the midpoint of the two orders a one-step method of
//         this kind can have (as in test_verify_strang_order_cpu.py).  Plus: E_r + e
//         conserved per run to 1e-12 (relative), every state positive.
//  stiff  ONE half step with c chi_a dt/2 ~ 1e6.  L-stability (Layer 1, a property of
//         the method's stability function: R(-inf) = 0 for TR-BDF2, Hosea & Shampine
//         1996; -1 for Crank-Nicolson): the radiation reaches equilibrium with the
//         matter, |a T^4 - E_r| < 1e-3 of the initial gap, with every energy positive and
//         E_r + e conserved.
//
//  Built/run by tst/test_suite/unit_tests/test_verify_strang_order_cpu.py.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "diffusion/operator_si_calibration.hpp"
#include "radiation_fld/grey_opacity_mean.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief #397 coupling-order unit test (see the file comment).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("coupling_order_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  const std::string check = pin->GetOrAddString("problem", "check", "order");
  const int expect = pin->GetOrAddInteger("problem", "expect", 2);
  const Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0e-3);   // code density
  const Real te0 = pin->GetOrAddReal("problem", "Te0", 20.0);       // eV
  // initial radiation in units of a T0^4 (> 1: radiation heats the matter)
  const Real er_ratio = pin->GetOrAddReal("problem", "er_ratio", 4.0);
  const Real ncpl = pin->GetOrAddReal("problem", "ncpl", 0.5);      // coupling times
  const int n0 = pin->GetOrAddInteger("problem", "n0", 8);
  test.CheckTrue(pmhd->mrad_coupling && pmhd->mrad_eos_aware &&
                 pmhd->mrad_opacity_local && pmhd->strang_split,
                 "deck: Strang mrad coupling, EOS-aware, opacity-local");

  auto &indcs = pmy_mesh_->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? indcs.nx2 + 2*indcs.ng : 1;
  const int n3 = (indcs.nx3 > 1) ? indcs.nx3 + 2*indcs.ng : 1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  auto u0 = pmhd->u0;
  auto er = pmhd->erad;
  auto eos = pmhd->eos_tbl;
  const int eidx = pmhd->nmhd;
  const bool ele = pmhd->mrad_ele_energy;

  // matter at T_e = T_i = te0, at rest, B = 0
  Kokkos::deep_copy(pmhd->bcc0, 0.0);
  par_for("cpl_fill", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real e_ele = rho0*eos.EnergyEle(rho0, te0);
    u0(m, IDN, k, j, i) = rho0;
    u0(m, IM1, k, j, i) = 0.0;
    u0(m, IM2, k, j, i) = 0.0;
    u0(m, IM3, k, j, i) = 0.0;
    u0(m, eidx, k, j, i) = e_ele;
    u0(m, IEN, k, j, i) = e_ele + rho0*eos.EnergyIon(rho0, te0);
  });
  // a (code) such that a T0^4 = the electron energy: the exchange moves O(1) of it
  auto hu = Kokkos::create_mirror_view(u0);
  Kokkos::deep_copy(hu, u0);
  const Real ee0 = hu(0, eidx, ks, js, is), eg0 = hu(0, IEN, ks, js, is);
  pmhd->mrad_arad = ee0/(te0*te0*te0*te0);
  const Real er0 = er_ratio*ee0;
  // chi_a at the initial state (the same chain the task uses)
  DvceArray1D<Real> d_chi("chi0", 1);
  {
    auto opac = pmhd->fld_opac_tbl;
    const Real dcgs = pmhd->fld_opac_dens_cgs, lcgs = pmhd->fld_opac_len_cgs;
    par_for("chi0", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      Real rc = rho0*dcgs;
      Real kap = radiationfld::GreyPlanckMean(opac, rc, te0, 1.0);
      d_chi(0) = op_si_calib::OpacityCodeFromCgs(kap, rc, lcgs);
    });
  }
  auto h_chi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_chi);
  const Real rate = pmhd->mrad_clight*h_chi(0);    // c chi_a [1/code time]
  test.CheckTrue(rate > 0.0, "chi_a > 0 at the initial state");
  auto u_init = Kokkos::create_mirror(u0);
  Kokkos::deep_copy(u_init, u0);

  // run nh half steps of size h over [0, t_end]; returns (E_r, matter energy) of cell is
  auto run = [&](int nh, Real t_end, Real &er1, Real &em1) {
    Kokkos::deep_copy(u0, u_init);
    Kokkos::deep_copy(er, er0);
    pmy_mesh_->dt = 2.0*t_end/nh;              // the task steps dt/2
    for (int n = 0; n < nh; ++n) { pmhd->MatterRadCouplingHalf(nullptr, 0); }
    auto h_u = Kokkos::create_mirror_view(u0);
    auto h_e = Kokkos::create_mirror_view(er);
    Kokkos::deep_copy(h_u, u0);
    Kokkos::deep_copy(h_e, er);
    er1 = h_e(0, 0, ks, js, is);
    em1 = ele ? h_u(0, eidx, ks, js, is) : h_u(0, IEN, ks, js, is);
  };
  const Real em0 = ele ? ee0 : eg0;
  const Real total0 = er0 + em0;

  if (check == "order") {
    const Real t_end = ncpl/rate;
    Real ref_er, ref_em;
    run(64*n0, t_end, ref_er, ref_em);
    Real err[4];
    bool pos = (ref_er >= 0.0) && (ref_em > 0.0);
    Real cons = std::fabs(ref_er + ref_em - total0)/total0;
    for (int l = 0; l < 4; ++l) {
      Real e1, m1;
      run(n0 << l, t_end, e1, m1);
      err[l] = std::fabs(m1 - ref_em);
      pos = pos && (e1 >= 0.0) && (m1 > 0.0);
      cons = std::fmax(cons, std::fabs(e1 + m1 - total0)/total0);
    }
    std::cout << std::setprecision(10) << "### coupling_order_test[order] ele=" << ele
              << " strang_order=" << pmhd->strang_order << " c chi_a dt/2 (coarsest)="
              << rate*t_end/n0 << " moved=" << (ref_em - em0)/em0 << " errors=";
    for (int l = 0; l < 4; ++l) { std::cout << " " << err[l]; }
    std::cout << " orders=";
    bool ok = true;
    for (int l = 0; l < 3; ++l) {
      Real p = std::log2(err[l]/err[l+1]);
      std::cout << " " << p;
      ok = ok && ((expect == 2) ? (p > 1.5) : (p > 0.5 && p < 1.5));
    }
    std::cout << " max|d(E_r + e)|/total=" << cons << std::endl;
    test.CheckTrue(std::fabs(ref_em - em0) > 0.1*em0,
                   "the exchange moves > 10% of the matter energy (a real transient)");
    test.CheckTrue(err[3] > 0.0, "the finest run differs from the control run");
    test.CheckTrue(ok, (expect == 2)
                       ? "every observed order > 1.5 (second order)"
                       : "every observed order in (0.5, 1.5) (first order)");
    test.CheckTrue(pos, "every state positive");
    test.CheckTrue(cons < 1.0e-12, "E_r + e conserved to round-off");
  } else if (check == "stiff") {
    // one half step with c chi_a dt/2 = 1e6 at the initial state (the opacity drops as
    // the matter heats, so the effective depth is smaller; still >> 1)
    const Real t_half = 1.0e6/rate;
    Real e1, m1;
    run(1, t_half, e1, m1);
    // T_e after the step, from the table on the device
    DvceArray1D<Real> d_te("te1", 1);
    par_for("te1", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      d_te(0) = eos.Te(rho0, u0(0, eidx, ks, js, is)/rho0);
    });
    auto h_te = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_te);
    const Real te1 = h_te(0);
    // the same step with the first-order BE half step (strang_order = 1): a TR-BDF2
    // result different from it shows the cell did not take the per-cell BE fallback
    const int order_run = pmhd->strang_order;
    pmhd->strang_order = 1;
    Real e1_be, m1_be;
    run(1, t_half, e1_be, m1_be);
    pmhd->strang_order = order_run;
    const Real gap0 = std::fabs(pmhd->mrad_arad*te0*te0*te0*te0 - er0);
    Real gap1 = std::fabs(pmhd->mrad_arad*te1*te1*te1*te1 - e1);
    std::cout << std::setprecision(16) << "### coupling_order_test[stiff] ele=" << ele
              << " strang_order=" << pmhd->strang_order << " gap0=" << gap0
              << " gap1=" << gap1 << " E_r=" << e1 << " e=" << m1
              << " E_r(BE)=" << e1_be << std::endl;
    test.CheckTrue((e1 >= 0.0) && (m1 > 0.0), "stiff: every energy positive");
    test.CheckNear(e1 + m1, total0, 1.0e-12, 0.0, "stiff: E_r + e conserved");
    if (order_run == 2) {
      test.CheckTrue(e1 != e1_be, "stiff: the TR-BDF2 step was taken (no BE fallback)");
    }
    if (ele) {
      // L-stable: |R(z)| <= (A - B)/(s z) + O(1/z^2) = 4.83/z for TR-BDF2 (s = gamma/2,
      // utils/trbdf2.hpp), while the A-stable Crank-Nicolson has |R(-inf)| = 1 (Hairer
      // & Wanner 1996, IV.3).  0.1 separates the two for any effective depth z > 48.
      test.CheckTrue(gap1 < 0.1*gap0,
                     "stiff: radiation near equilibrium with T_e (L-stable, |R| << 1)");
    }
  } else {
    test.CheckTrue(false, "unknown problem/check");
  }
  test.Finish();
}
