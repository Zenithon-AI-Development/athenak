//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ei_equil_test.cpp
//  \brief Unit/driver test: electron-ion temperature equilibration (issue #234, 3T 4/4).
//
//  WHY.  T_e and T_i exchanged energy only through numerics: no driver task relaxed them
//  on the Spitzer time.  #234 adds <mhd> eiq_coupling (default off): a point-implicit
//  e-i exchange in the Strang wrap (half steps around the coupling) or once per step on
//  the Lie path, moving energy between e_ele and e_ion with E unchanged.
//
//  Legs (problem/check):
//  relax   ideal EOS, uniform quiescent box, T_e = 2 T_i, the REAL driver (strang_split)
//          for ~one equilibration time.  Oracle (Layer 1, closed form + RK4): the ODE
//            dT_e/dt = -nu (T_e - T_i),  dT_i/dt = +nu (C_e/C_i)(T_e - T_i),
//            nu = 2 (m_e/m_i)/tau_e(T_e),
//            tau_e = 3.44e5 T_e[eV]^1.5/(n_e[cm^-3] Z lnL) s
//          (NRL Formulary; C_e/C_i = Z for ideal species), integrated by RK4 with 20000
//          steps to the run's final time.  Checks T_e and T_i against it (rtol 1e-2:
//          the point-implicit step is first order with dt ~ 1e-2 tau_eq), e_ele + e_ion
//          invariant per cell, E unchanged.  RED before #234: nothing relaxes.
//  lie     same on the Lie (non-Strang) path.
//  tab     tabulated_3t Al at solid density, T_e >> T_i (stiff: dt >> tau_eq): E
//          unchanged, T_e - T_i shrinks and never changes sign (cap at the table's
//          common temperature).
//  tabrate tabulated_3t Al at 2.7e-6 g/cc, keV, dt ~ 1e-2 tau_eq: T_e - T_i against a
//          device RK4 of the relaxation ODE with the table's c_v,s and Zbar and the NRL
//          tau_e (units as literals), rtol 2e-2.
//  off     gate off: e_ele unchanged (baseline).
//  lnl     the Lee-More Coulomb log against reference values computed independently
//          (Python, CODATA constants) for the three branches: quantum b_min with Debye
//          b_max, the floor 2, and classical b_min with ion-sphere b_max.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_ei_equil_cpu.py.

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
#include "eos/ei_equilibration.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {

using HostU = decltype(Kokkos::create_mirror_view(DvceArray5D<Real>()));

HostU Snapshot(const DvceArray5D<Real> &u) {
  auto h = Kokkos::create_mirror(u);
  Kokkos::deep_copy(h, u);
  return h;
}

std::string g_check;  // NOLINT(runtime/string)
HostU g_u0;
Real g_te0 = 0.0, g_ti0 = 0.0;
Real g_ke = 0.0, g_me = 0.0;   // uniform kinetic / magnetic energy density of the seed

// ---- independent oracle constants (NRL Formulary / CODATA) ----
constexpr Real kMe = 9.1093837015e-31, kEV = 11604.518;

//! NRL electron collision time [s]: 3.44e5 T_e[eV]^1.5 / (n_e[cm^-3] Z lnL)
Real TauNRL(Real ne_m3, Real te_k, Real Z, Real lnl) {
  return 3.44e5*std::pow(te_k/kEV, 1.5)/(1.0e-6*ne_m3*Z*lnl);
}

void Finalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("ei_equil_test[" + g_check + "]");
  auto *pmhd = pm->pmb_pack->pmhd;
  auto &indcs = pm->mb_indcs;
  const int nmhd = pmhd->nmhd;
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  auto h1 = Snapshot(pmhd->u0);
  Real max_dE = 0.0, max_de = 0.0;
  Real e_ele1 = 0.0, e_ion1 = 0.0, rho = 0.0;
  bool finite = true;
  for (int m = 0; m < pm->pmb_pack->nmb_thispack; ++m) {
    for (int k = indcs.ks; k <= indcs.ke; ++k) {
      for (int j = indcs.js; j <= indcs.je; ++j) {
        for (int i = indcs.is; i <= indcs.ie; ++i) {
          Real ee0 = g_u0(m,nmhd,k,j,i), ee1 = h1(m,nmhd,k,j,i);
          Real E0 = g_u0(m,IEN,k,j,i), E1 = h1(m,IEN,k,j,i);
          finite = finite && std::isfinite(ee1);
          // uniform state: KE and ME stay at their seed values, so
          // e_ion = E - KE - ME - e_ele and e_ele + e_ion = E - KE - ME
          max_dE = std::fmax(max_dE, std::fabs(E1 - E0)/E0);
          max_de = std::fmax(max_de, std::fabs(ee1 - ee0)/ee0);
          e_ele1 = ee1; e_ion1 = E1 - g_ke - g_me - ee1; rho = h1(m,IDN,k,j,i);
        }
      }
    }
  }
  test.CheckTrue(finite, "state stays finite");
  test.CheckTrue(pm->ncycle > 0, "the driver took steps");
  // the exchange is internal to the gas: E unchanged (structural -- the kernel never
  // writes IEN -- but also guards the hydro on this uniform box)
  test.CheckTrue(max_dE < 1.0e-13, "E unchanged per cell");
  const Real tend = pm->time;
  if (g_check == "off") {
    test.CheckTrue(max_de == 0.0, "gate OFF: e_ele unchanged");
  } else if (tab) {
    auto tbl = pmhd->eos_tbl;
    const bool rate = (g_check == "tabrate");
    // Oracle for the rate leg (device, single thread: the table lives on the device).
    // RK4 of  C_e dT_e/dt = -K (T_e - T_i),  C_i dT_i/dt = +K (T_e - T_i)  in eV and ns,
    // C_s = rho c_v,s(rho,T_s) from the table, K = 3 (m_e/m_i) n_e k_B/tau_e with the NRL
    // closed-form tau_e, n_e = Zbar(rho,T_e) n_i, and the deck's units written as
    // literals: n_i = 6.0262e28 m^-3 per code density (2.7 g/cc / 4.4804e-23 g), code
    // time 1 ns, code energy density 2.7e15 J/m^3, 11604.518 K/eV, lnL = 10.
    // eiq_lnlam > 0: fixed; else the oracle's own Lee & More (1984) log, literal CODATA
    const Real lnl_fix = pin->GetReal("mhd","eiq_lnlam");
    const Real te0 = g_te0, ti0 = g_ti0, rho_c = rho, tns = tend;
    DvceArray1D<Real> tt("ei_tt", 4);
    par_for("ei_tab_t", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      tt(0) = tbl.Te(rho_c, e_ele1/rho_c);
      tt(1) = tbl.Ti(rho_c, e_ion1/rho_c);
      tt(2) = 0.0;
      tt(3) = 0.0;
      if (rate) {
        const Real ni = 6.0262e28*rho_c, mi = 4.4804e-26;
        const Real me = 9.1093837015e-31, kb = 1.380649e-23, kev = 11604.518;
        const Real kconv = kev*1.0e-9/2.7e15;   // W/m^3/K -> code e/ns/eV
        auto lee_more = [&](Real ne, Real z, Real te_ev, Real ti_ev) {
          const Real qe = 1.602176634e-19, e0 = 8.8541878128e-12, hb = 1.054571817e-34;
          const Real pi = 3.141592653589793;
          Real tek = te_ev*kev, tik = ti_ev*kev;
          Real ld = 1.0/Kokkos::sqrt(qe*qe/(e0*kb)*(ne/tek + z*z*ni/tik));
          Real ai = Kokkos::cbrt(3.0/(4.0*pi*ni));
          Real bmax = (ld > ai) ? ld : ai;
          Real bc = z*qe*qe/(4.0*pi*e0*3.0*kb*tek);
          Real bq = hb/(2.0*Kokkos::sqrt(3.0*me*kb*tek));
          Real bmin = (bc > bq) ? bc : bq;
          Real l = 0.5*Kokkos::log(1.0 + (bmax/bmin)*(bmax/bmin));
          return (l > 2.0) ? l : 2.0;
        };
        auto f = [&](Real te, Real ti, Real &dte, Real &dti) {
          Real ne = tbl.Zbar(rho_c, te)*ni;
          Real z = ne/ni;
          Real lnl = (lnl_fix > 0.0) ? lnl_fix : lee_more(ne, z, te, ti);
          Real tau = 3.44e5*Kokkos::pow(te, 1.5)/(1.0e-6*ne*z*lnl);
          Real k = 3.0*(me/mi)*ne*kb/tau*kconv;
          dte = -k*(te - ti)/(rho_c*tbl.CvEle(rho_c, te));
          dti =  k*(te - ti)/(rho_c*tbl.CvIon(rho_c, ti));
        };
        Real a = te0, b = ti0;
        const int n = 20000;
        const Real h = tns/n;
        for (int s = 0; s < n; ++s) {
          Real k1a, k1b, k2a, k2b, k3a, k3b, k4a, k4b;
          f(a, b, k1a, k1b);
          f(a + 0.5*h*k1a, b + 0.5*h*k1b, k2a, k2b);
          f(a + 0.5*h*k2a, b + 0.5*h*k2b, k3a, k3b);
          f(a + h*k3a, b + h*k3b, k4a, k4b);
          a += h*(k1a + 2.0*k2a + 2.0*k3a + k4a)/6.0;
          b += h*(k1b + 2.0*k2b + 2.0*k3b + k4b)/6.0;
        }
        tt(2) = a;
        tt(3) = b;
      }
    });
    auto ht = Kokkos::create_mirror(tt);
    Kokkos::deep_copy(ht, tt);
    std::cout << std::setprecision(16) << "### ei_equil_test[" << g_check << "] cycles="
              << pm->ncycle << " t=" << tend << " Te0=" << g_te0 << " Ti0=" << g_ti0
              << " Te=" << ht(0) << " Ti=" << ht(1) << " oracle Te=" << ht(2)
              << " Ti=" << ht(3) << " de/e=" << max_de << std::endl;
    test.CheckTrue(max_de > 1.0e-3, "tabulated: a real exchange happened");
    test.CheckTrue(ht(0) - ht(1) < g_te0 - g_ti0, "tabulated: T_e - T_i shrinks");
    test.CheckTrue(ht(0) - ht(1) >= -1.0e-9*ht(0),
                   "tabulated: no overshoot (T_e - T_i keeps its sign)");
    if (!rate) {
      // one stiff step (dt >> tau_eq): the cap lands both species on the common T*
      // (an uncapped backward-Euler step overshoots here: T_e < T_i)
      test.CheckTrue(std::fabs(ht(0) - ht(1)) <= 1.0e-6*ht(0),
                     "tab: the stiff step is capped at the common temperature");
    }
    if (rate) {
      const Real d0 = g_te0 - g_ti0;
      test.CheckTrue((ht(2) - ht(3))/d0 < 0.7 && (ht(2) - ht(3))/d0 > 0.05,
                     "tabrate: oracle in the partly relaxed (rate-sensitive) regime");
      test.CheckNear((ht(0) - ht(1))/d0, (ht(2) - ht(3))/d0, 5.0e-3, 0.0,
                     "tabrate: T_e - T_i follows the table RK4 oracle");
    }
  } else {
    // ideal: the deck's physical state written as literals (computed once from the
    // deck in Python): code temperature 1 = 1161940.938 K (velocity 1.385e5 m/s,
    // proton mass, Z = 1: T = v^2 m_p/(2 k_B)), n_e = 1e20 m^-3 per code density,
    // code time = 1/1.385e7 s.  Not re-derived from <units>.
    const Real Z = 1.0, mi = 1.67262192369e-27, lnl = 10.0;
    const Real tk = 1161940.9384898879;
    const Real fe = 2.0, fi = 2.0;
    const Real te = fe*gm1*e_ele1/rho*tk, ti = fi*gm1*e_ion1/rho*tk;
    const Real ne = 1.0e20*rho;
    const Real tsec = tend/1.385e7;
    // RK4 oracle in seconds and Kelvin
    auto rhs = [&](Real a, Real b, Real &da, Real &db) {
      Real nu = 2.0*(kMe/mi)/TauNRL(ne, a, Z, lnl);
      da = -nu*(a - b);
      db = nu*Z*(a - b);
    };
    Real a = g_te0*tk, b = g_ti0*tk;
    const int nrk = 20000;
    const Real h = tsec/nrk;
    for (int n = 0; n < nrk; ++n) {
      Real k1a, k1b, k2a, k2b, k3a, k3b, k4a, k4b;
      rhs(a, b, k1a, k1b);
      rhs(a + 0.5*h*k1a, b + 0.5*h*k1b, k2a, k2b);
      rhs(a + 0.5*h*k2a, b + 0.5*h*k2b, k3a, k3b);
      rhs(a + h*k3a, b + h*k3b, k4a, k4b);
      a += h*(k1a + 2.0*k2a + 2.0*k3a + k4a)/6.0;
      b += h*(k1b + 2.0*k2b + 2.0*k3b + k4b)/6.0;
    }
    const Real d0 = (g_te0 - g_ti0)*tk;
    // 16 digits: the #397 order study reads the error to the oracle from this line
    std::cout << std::setprecision(16) << "### ei_equil_test[" << g_check << "] cycles="
              << pm->ncycle << " t_s=" << tsec << " Te=" << te << " Ti=" << ti
              << " oracle Te=" << a << " Ti=" << b << " dT/dT0=" << (te - ti)/d0
              << " oracle=" << (a - b)/d0 << std::endl;
    test.CheckTrue((a - b)/d0 < 0.6, "oracle: about one equilibration time elapsed");
    test.CheckNear((te - ti)/d0, (a - b)/d0, 1.0e-2, 0.0,
                   "T_e - T_i relaxes as the Spitzer RK4 oracle");
    test.CheckNear(te, a, 2.0e-3, 0.0, "T_e matches the oracle");
    test.CheckNear(ti, b, 2.0e-3, 0.0, "T_i matches the oracle");
  }
  g_u0 = HostU();
  test.Finish();
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  g_check = pin->GetOrAddString("problem","check","relax");
  if (g_check == "lnl") {
    unit_test::UnitTest test("ei_equil_test[lnl]");
    // reference values: Python + CODATA (see the file comment)
    test.CheckNear(eiq::LeeMoreCoulombLog(1.0e20, 1.0e20, 1.0, 1.16e6, 0.58e6),
                   13.19635366, 1.0e-8, 0.0, "Lee-More: quantum b_min, Debye b_max");
    test.CheckNear(eiq::LeeMoreCoulombLog(1.8e29, 6.0e28, 3.0, 116045.0, 11604.5),
                   2.0, 1.0e-12, 0.0, "Lee-More: floor 2");
    test.CheckNear(eiq::LeeMoreCoulombLog(1.3e30, 1.0e29, 13.0, 1.16e7, 1.16e7),
                   3.06497245429, 1.0e-8, 0.0, "Lee-More: classical b_min, a_i b_max");
    test.Finish();    // exits nonzero on failure; the deck runs nlim=0 for this leg
    return;
  }
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || pmhd->nscalars < 1) {
    std::cout << "### ei_equil_test FAILED: needs <mhd> with nscalars>=1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const int nmhd = pmhd->nmhd;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  const Real rho0 = pin->GetOrAddReal("problem","rho0",1.0);
  const Real te0 = pin->GetOrAddReal("problem","Te0",1.0);
  const Real ti0 = pin->GetOrAddReal("problem","Ti0",0.5);
  const Real Z = pin->GetOrAddReal("mhd","eiq_zbar",1.0);
  const Real fe = (1.0 + Z)/Z, fi = 1.0 + Z;
  // optional uniform flow and field (the exchange must use e_ion = E - KE - ME - e_ele)
  const Real v0 = pin->GetOrAddReal("problem","v0",0.0);
  const Real B0 = pin->GetOrAddReal("problem","B0",0.0);
  auto tbl = pmhd->eos_tbl;
  auto u0 = pmhd->u0;
  auto bcc = pmhd->bcc0;
  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, B0);
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  par_for("ei_seed", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real e_ele = tab ? rho0*tbl.EnergyEle(rho0, te0) : rho0*te0/(gm1*fe);
    Real e_ion = tab ? rho0*tbl.EnergyIon(rho0, ti0) : rho0*ti0/(gm1*fi);
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = rho0*v0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = e_ele + e_ion + 0.5*rho0*v0*v0 + 0.5*B0*B0;
    u0(m,nmhd,k,j,i) = e_ele;
    bcc(m,IBX,k,j,i) = 0.0;
    bcc(m,IBY,k,j,i) = 0.0;
    bcc(m,IBZ,k,j,i) = B0;
  });
  g_te0 = te0;
  g_ke = 0.5*rho0*v0*v0;
  g_me = 0.5*B0*B0;
  g_ti0 = ti0;
  g_u0 = Snapshot(u0);
  pgen_final_func = Finalize;
}
