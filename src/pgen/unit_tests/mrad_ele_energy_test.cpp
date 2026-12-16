//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mrad_ele_energy_test.cpp
//  \brief Unit test: the grey matter-radiation exchange heats/cools the ELECTRONS
//  (issue #233, 3T consistency 3/4).
//
//  WHY.  MHD::MatterRadCouplingHalf exchanged erad <-> u0(IEN) only; the evolved electron
//  energy e_ele was untouched, so with e_ion = E - KE - ME - e_ele (ADR-0002) all
//  radiative heating/cooling landed on the IONS and never reached T_e.  #233 adds
//  <mhd> mrad_ele_energy (default off => byte-identical): the exchange is solved on T_e
//  with the electron heat capacity C_e and applied to e_ele and E.
//
//  Legs (problem/check):
//  direct  calls the production task MatterRadCouplingHalf once on a row of cells with
//          different T_e, T_i and E_r (some cells heat the radiation, some cool it).
//          Oracle (Layer 1, closed form): the backward-Euler electron-radiation exchange
//              C_e (T - T_e^n) = -X,   X = beta/(1+beta) (a T^4 - E_r^n),
//              beta = (dt/2) c chi_a,
//          solved here by an independent Newton iteration (the code uses the closed-form
//          quartic root).  Checks per cell: d(E_r) = X, d(e_ele) = -X, d(E) = -X,
//          e_ion unchanged, E_gas + E_rad conserved.  T_e^n and C_e are the model
//          definitions: ideal EOS -- the constant placeholder c_v (T_e = e_ele/c_v);
//          tabulated_3t -- T_e = Te(rho, e_ele/rho), C_e = rho c_v,e(rho, T_e).
//          On tabulated_3t the oracle is the same balance on the table's own electron
//          energy, rho e_e(rho,T) - e_ele + b (a T^4 - E_r) = 0, solved by plain
//          bisection;
//          the new e_ele must sit on the table at the solved T.
//          RED before #233: e_ele never changes (d(e_ele) = 0 != -X).
//  stiff   tabulated, low T_e, strong emission, E_r ~ 0: the regime where an update
//          linearised in C_e T_e would push e_ele negative; e_ele stays positive and on
//          the table.
//  floor   tabulated, the first cell exactly at the table floor Tmin (as the maglif liner
//          seed) under E_r > a T^4: every cell, the floor cell included, absorbs.
//  legacy  gate off: erad and E equal the legacy PointImplicitGreyCoupling(E_r, e_gas,
//          c_v) result bit for bit and e_ele is untouched (byte-identical default).
//  driver  runs the real driver (strang_split, grey FLD, mrad) for a few cycles on a
//          uniform quiescent box, then a finalize hook checks per cell that
//          e_ele + E_r is conserved and e_ion unchanged (round-off), with a real
//          exchange.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_mrad_ele_energy_cpu.py.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "eos/eos.hpp"
#include "eos/eos_table_3t.hpp"
#include "mhd/mhd.hpp"
#include "radiation_fld/matter_radiation_coupling.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {

using HostU = decltype(Kokkos::create_mirror_view(DvceArray5D<Real>()));

//! \brief A deep host COPY (never an alias, even when the device is the host).
HostU Snapshot(const DvceArray5D<Real> &u) {
  auto h = Kokkos::create_mirror(u);
  Kokkos::deep_copy(h, u);
  return h;
}

//! \brief Independent Newton solve of C (T - T0) + b (a T^4 - Er) = 0 for T > 0,
//! b = beta/(1+beta).  The residual is monotone increasing in T, so Newton from the
//! larger of T0 and (Er/a)^(1/4) converges from above.
Real NewtonT(Real C, Real T0, Real b, Real a, Real Er) {
  Real t = std::fmax(T0, std::pow(std::fmax(Er, 0.0)/a, 0.25));
  for (int it = 0; it < 200; ++it) {
    Real f  = C*(t - T0) + b*(a*t*t*t*t - Er);
    Real fp = C + 4.0*b*a*t*t*t;
    Real dt = f/fp;
    t -= dt;
    if (std::fabs(dt) <= 1.0e-15*std::fabs(t)) break;
  }
  return t;
}

// driver leg baselines
Real g_me = 0.0;
HostU g_u0;
HostU g_er0;

void DriverFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("mrad_ele_energy_test[driver]");
  auto *pmhd = pm->pmb_pack->pmhd;
  auto &indcs = pm->mb_indcs;
  const int nmhd = pmhd->nmhd;
  auto h1 = Snapshot(pmhd->u0);
  auto e1 = Snapshot(pmhd->erad);
  Real max_sum = 0.0, max_ion = 0.0, max_x = 0.0;
  bool finite = true;
  for (int m = 0; m < pm->pmb_pack->nmb_thispack; ++m) {
    for (int k = indcs.ks; k <= indcs.ke; ++k) {
      for (int j = indcs.js; j <= indcs.je; ++j) {
        for (int i = indcs.is; i <= indcs.ie; ++i) {
          Real ee0 = g_u0(m,nmhd,k,j,i), ee1 = h1(m,nmhd,k,j,i);
          Real r0 = g_er0(m,0,k,j,i), r1 = e1(m,0,k,j,i);
          Real ei0 = g_u0(m,IEN,k,j,i) - g_me - ee0, ei1 = h1(m,IEN,k,j,i) - g_me - ee1;
          finite = finite && std::isfinite(ee1) && std::isfinite(r1);
          Real sc = std::fabs(ee0) + std::fabs(r0);
          max_sum = std::fmax(max_sum, std::fabs((ee1 + r1) - (ee0 + r0))/sc);
          max_ion = std::fmax(max_ion, std::fabs(ei1 - ei0)/std::fabs(ei0));
          max_x   = std::fmax(max_x, std::fabs(r1 - r0)/sc);
        }
      }
    }
  }
  std::cout << std::setprecision(10) << "### mrad_ele_energy_test[driver] cycles="
            << pm->ncycle << " max|d(e_ele+E_r)|=" << max_sum << " max|de_ion|="
            << max_ion << " max|dE_r|=" << max_x << std::endl;
  test.CheckTrue(finite, "driver run stays finite");
  test.CheckTrue(pm->ncycle > 0, "the driver took steps");
  test.CheckTrue(max_x > 1.0e-3, "a real exchange happened (E_r changed)");
  test.CheckTrue(max_sum < 1.0e-12, "e_ele + E_r conserved per cell (electron exchange)");
  test.CheckTrue(max_ion < 1.0e-12, "e_ion unchanged per cell");
  g_u0 = HostU();    // release the host baselines before Kokkos finalizes
  g_er0 = HostU();
  test.Finish();
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  const std::string check = pin->GetOrAddString("problem","check","direct");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || !pmhd->mrad_coupling || pmhd->nscalars < 1) {
    std::cout << "### mrad_ele_energy_test FAILED: needs <mhd> mrad_coupling with "
              << "nscalars>=1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const bool gate = pmhd->mrad_ele_energy;
  const bool tab  = pmhd->peos->eos_data.is_tabulated;
  const int nmhd  = pmhd->nmhd;
  const Real cv   = pmhd->mrad_cv, chia = pmhd->mrad_chi_a;
  const Real arad = pmhd->mrad_arad, cl = pmhd->mrad_clight;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto u0 = pmhd->u0;
  auto er = pmhd->erad;
  auto bcc = pmhd->bcc0;
  auto tbl = pmhd->eos_tbl;
  const Real B0 = pin->GetOrAddReal("problem","B0",0.3);
  const Real me = 0.5*B0*B0;
  const bool uniform = (check == "driver");
  const Real Te0 = pin->GetOrAddReal("problem","Te0",1.0);
  const Real tifr = pin->GetOrAddReal("problem","Ti_frac",0.6);
  const Real erfr = pin->GetOrAddReal("problem","er_frac",0.3);
  const Real ersl = pin->GetOrAddReal("problem","er_slope",0.4);
  const Real rho0 = pin->GetOrAddReal("problem","rho0",1.0);
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);

  // ---- seed: per-cell T_e, T_i, E_r (row of different states; uniform for driver) ----
  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, B0);
  par_for("mrad_ele_seed", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real f  = uniform ? 0.0 : static_cast<Real>(i - is);
    Real te = Te0*(1.0 + 0.25*f);
    Real ti = tifr*te;
    Real e_ele = tab ? rho0*tbl.EnergyEle(rho0, te) : cv*te;
    Real e_ion = tab ? rho0*tbl.EnergyIon(rho0, ti) : cv*ti;
    // E_r spans below and above a T_e^4 across the row (heating and cooling cells)
    er(m,0,k,j,i) = arad*te*te*te*te*(erfr + ersl*f);
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = e_ele + e_ion + 0.5*B0*B0;
    u0(m,nmhd,k,j,i) = e_ele;
    bcc(m,IBX,k,j,i) = 0.0;
    bcc(m,IBY,k,j,i) = 0.0;
    bcc(m,IBZ,k,j,i) = B0;
  });

  if (check == "driver") {
    g_me  = me;
    g_u0  = Snapshot(u0);
    g_er0 = Snapshot(er);
    pgen_final_func = DriverFinalize;
    return;
  }

  unit_test::UnitTest test("mrad_ele_energy_test[" + check + "]");
  const Real dt = pin->GetOrAddReal("problem","dt",0.2);
  pmy_mesh_->dt = dt;
  const Real beta = 0.5*dt*cl*chia;

  // model definitions of T_e^n and C_e per cell (device: tabulated lookups), and the
  // legacy (gate-off) result for the byte-identity leg
  DvceArray5D<Real> ref("mrad_ele_ref", u0.extent_int(0), 7, n3, n2, n1);
  const Real bb = beta/(1.0 + beta);
  par_for("mrad_ele_ref", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u0(m,IDN,k,j,i);
    Real ee = u0(m,nmhd,k,j,i);
    Real te = tab ? tbl.Te(rho, ee/rho) : ee/cv;
    ref(m,0,k,j,i) = te;
    ref(m,1,k,j,i) = tab ? rho*tbl.CvEle(rho, te) : cv;
    // tabulated oracle: the backward-Euler balance on the table's own electron energy,
    //   g(T) = rho e_e(rho,T) - e_ele + b (a T^4 - E_r) = 0,
    // by plain bisection over the table range (independent of the code's Newton solver);
    // X = e_ele - rho e_e(rho,T).  Edges: cool to Tmin / heat to Tmax.
    if (tab) {
      Real erv = er(m,0,k,j,i);
      Real lo = tbl.TempMin(), hi = tbl.TempMax();
      auto g = [&](Real t) {
        return rho*tbl.EnergyEle(rho, t) - ee + bb*(arad*t*t*t*t - erv);
      };
      Real tr;
      if (g(lo) >= 0.0) {
        tr = lo;
      } else if (g(hi) <= 0.0) {
        tr = hi;
      } else {
        for (int it = 0; it < 300; ++it) {
          Real mid = 0.5*(lo + hi);
          if (g(mid) < 0.0) { lo = mid; } else { hi = mid; }
        }
        tr = 0.5*(lo + hi);
      }
      ref(m,4,k,j,i) = tr;
      ref(m,5,k,j,i) = ee - rho*tbl.EnergyEle(rho, tr);
    }
    // legacy exchange on the gas energy with the legacy heat capacity
    Real e_gas = u0(m,IEN,k,j,i) - 0.5*(SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i))
                                        + SQR(bcc(m,IBZ,k,j,i)));
    Real cvl = cv;
    if (tab) {
      Real ti = tbl.Ti(rho, (e_gas - ee)/rho);
      cvl = rho*(tbl.CvEle(rho, te) + tbl.CvIon(rho, ti));
    }
    Real ern, egn;
    radiationfld::PointImplicitGreyCoupling(er(m,0,k,j,i), e_gas, cvl, chia, cl, arad,
                                            0.5*dt, ern, egn);
    ref(m,2,k,j,i) = ern;
    ref(m,3,k,j,i) = egn + 0.5*(SQR(bcc(m,IBX,k,j,i)) + SQR(bcc(m,IBY,k,j,i))
                                + SQR(bcc(m,IBZ,k,j,i)));
  });
  auto h0 = Snapshot(u0);
  auto r0 = Snapshot(er);
  auto hr = Snapshot(ref);

  // ---- code under test: one production half-step of the coupling ----
  pmhd->MatterRadCouplingHalf(nullptr, 0);

  // table temperature of the updated electron energy (consistency with the solve)
  if (tab) {
    par_for("mrad_ele_te1", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real rho = u0(m,IDN,k,j,i);
      ref(m,6,k,j,i) = tbl.Te(rho, u0(m,nmhd,k,j,i)/rho);
    });
    hr = Snapshot(ref);
  }
  auto h1 = Snapshot(u0);
  auto r1 = Snapshot(er);
  Real max_tcons = 0.0, min_ele = 1.0e300;
  int nneg_lin = 0;
  Real max_ct = 0.0;
  Real max_x = 0.0, max_err_r = 0.0, max_err_e = 0.0, max_err_E = 0.0, max_ion = 0.0;
  Real max_cons = 0.0, max_leg = 0.0, max_ele = 0.0;
  int nheat = 0, ncool = 0;
  for (int m = 0; m <= nmb1; ++m) {
    for (int k = indcs.ks; k <= indcs.ke; ++k) {
      for (int j = indcs.js; j <= indcs.je; ++j) {
        for (int i = indcs.is; i <= indcs.ie; ++i) {
          Real ee0 = h0(m,nmhd,k,j,i), ee1 = h1(m,nmhd,k,j,i);
          Real E0 = h0(m,IEN,k,j,i), E1 = h1(m,IEN,k,j,i);
          Real er0 = r0(m,0,k,j,i), er1 = r1(m,0,k,j,i);
          Real sc = std::fabs(E0) + std::fabs(er0);
          // independent oracle: Newton on the backward-Euler electron exchange
          Real b = beta/(1.0 + beta);
          Real C = hr(m,1,k,j,i), T0 = hr(m,0,k,j,i);
          Real T = NewtonT(C, T0, b, arad, er0);
          Real X = b*(arad*T*T*T*T - er0);
          // a linearised (C_e T_e) update would drive e_ele negative here (stiff regime)
          if (ee0 - X < 0.0) { ++nneg_lin; }
          max_ct = std::fmax(max_ct, C*T0/ee0);
          if (tab) {
            T = hr(m,4,k,j,i);
            X = hr(m,5,k,j,i);
            max_tcons = std::fmax(max_tcons, std::fabs(hr(m,6,k,j,i) - T)/T);
          }
          min_ele = std::fmin(min_ele, ee1);
          if (X > 0.0) { ++nheat; } else { ++ncool; }
          max_x = std::fmax(max_x, std::fabs(X)/sc);
          max_err_r = std::fmax(max_err_r, std::fabs((er1 - er0) - X)/sc);
          max_err_e = std::fmax(max_err_e, std::fabs((ee1 - ee0) + X)/sc);
          max_err_E = std::fmax(max_err_E, std::fabs((E1 - E0) + X)/sc);
          max_ion = std::fmax(max_ion, std::fabs((E1 - ee1) - (E0 - ee0))/sc);
          max_cons = std::fmax(max_cons, std::fabs((E1 + er1) - (E0 + er0))/sc);
          max_ele = std::fmax(max_ele, std::fabs(ee1 - ee0));
          max_leg = std::fmax(max_leg, std::fabs(er1 - hr(m,2,k,j,i))
                                       + std::fabs(E1 - hr(m,3,k,j,i)));
        }
      }
    }
  }
  std::cout << std::setprecision(10) << "### mrad_ele_energy_test[" << check << "]"
            << " gate=" << gate << " tab=" << tab << " beta=" << beta
            << " max|X|=" << max_x << " err_Er=" << max_err_r << " err_eele=" << max_err_e
            << " err_E=" << max_err_E << " d_eion=" << max_ion << " cons=" << max_cons
            << " heat/cool=" << nheat << "/" << ncool << " legacy_diff=" << max_leg
            << " min_eele=" << min_ele << " lin_neg=" << nneg_lin
            << " max(C_eT_e/e_ele)=" << max_ct
            << " Te(e_new)_vs_T=" << max_tcons << std::endl;
  test.CheckTrue(max_cons < 1.0e-13, "E_gas + E_rad conserved per cell");
  if (check == "legacy") {
    test.CheckTrue(!gate, "legacy leg runs with the gate off");
    test.CheckTrue(max_leg == 0.0,
                   "gate OFF: bit-identical to the legacy e_gas exchange");
    test.CheckTrue(max_ele == 0.0, "gate OFF: e_ele untouched");
  } else {
    // tabulated: the oracle root is a bisection to round-off in T, so X agrees to the
    // conditioning of e_e(T) (looser than the ideal closed form)
    const Real tol = tab ? 1.0e-10 : 1.0e-12;
    test.CheckTrue(gate, "leg runs with mrad_ele_energy=true");
    if (check == "stiff") {
      test.CheckTrue(tab && nneg_lin > 0,
                     "stiff leg: a linearised C_e T_e update would make e_ele negative");
    } else if (check == "floor") {
      // first cell seeded exactly at the table floor Tmin, all cells under E_r > a T^4
      // (X < 0: the electrons take energy from the radiation)
      test.CheckTrue(tab && nheat == 0, "floor leg: every cell absorbs");
      test.CheckTrue(std::fabs(Te0 - tbl.TempMin()) <= 1.0e-12*Te0,
                     "floor leg: first cell at the table floor");
    } else {
      test.CheckTrue(nheat > 0 && ncool > 0, "row has heating and cooling cells");
    }
    test.CheckTrue(max_x > 1.0e-3, "a real exchange (|X| not negligible)");
    test.CheckTrue(max_err_r < tol, "d(E_r) = X (backward-Euler electron exchange)");
    test.CheckTrue(max_err_e < tol, "d(e_ele) = -X (radiative heat reaches T_e)");
    test.CheckTrue(max_err_E < tol, "d(E) = -X");
    test.CheckTrue(min_ele > 0.0, "e_ele stays positive");
    if (tab) {
      test.CheckTrue(max_tcons < 1.0e-8, "table T_e of the new e_ele == solved T");
    }
    test.CheckTrue(max_ion < 1.0e-13, "e_ion unchanged");
  }
  test.Finish();
}
