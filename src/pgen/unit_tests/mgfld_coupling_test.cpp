//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mgfld_coupling_test.cpp
//  \brief Unit test: the multigroup matter-radiation coupling runs in the MHD driver
//  (issue #230).
//
//  WHY.  The multigroup arrowhead coupling (radiation_fld/multigroup_coupling.hpp) was
//  called only by a verification pgen; the MHD driver ran the multigroup FLD operator
//  transport-only (no emission/absorption against the gas).  #230 adds the gated
//  Strang-branch task MHD::MatterRadCouplingMGHalf (<mhd> mgfld_coupling, default off).
//
//  Legs (problem/check), all on a uniform, quiescent box (FLD transport is a no-op on a
//  flat field, so the run isolates the local exchange) through the real driver
//  (strang_split, mgfld_operator_split, mgfld_coupling):
//  relax   T_e (matter temperature) and every E_g at the final time against an RK4
//          integration of
//              dE_g/dt = c chi_P,g (B_g(T) - E_g),   de/dt = -sum_g dE_g/dt,
//              B_g(T) = a T^4 [F(eps_{g+1}/(kT)) - F(eps_g/(kT))],
//          with each band of F (the fractional Planck integral) computed HERE by
//          Simpson quadrature of (15/pi^4) t^3/(e^t - 1) over the band (the code uses
//          series), chi_P,g read from the opacity table in the test, and T(e) from
//          e = c_v T (ideal) or by bisection on the table's rho e_e(rho,T) (tabulated).
//          The RK4 runs on the device in one thread (the table lives there).  Plus:
//          sum_g E_g + E conserved per cell (drift < 1e-9), e_ion unchanged when the
//          electrons are the target, e_ele unchanged when the gas is.
//  lock    the same box run for many relaxation times: every E_g equals the Planck slice
//          a T_eq^4 [F_{g+1} - F_g] at the T_eq solved here (bisection) from energy
//          conservation, e(T_eq) + a T_eq^4 sum_g [F_{g+1} - F_g] = e_0 + sum_g E_g,0.
//  edge    (tabulated) one production half step on a row of cells at the table floor:
//          a floor cell with no radiation does nothing; a cell just above the floor
//          under very strong emission cools exactly to the floor (capped), with every
//          E_g >= 0 and sum_g E_g + e_ele conserved; a floor cell under hot radiation
//          absorbs, with the new e_ele on the table at the T solved here by bisection;
//          a cell just below the ceiling under strong radiation is capped at Tmax, every
//          group taking the same share of its backward-Euler change.
//  step    one driver step with a large dt (beta_g ~ 1): T and every E_g equal two
//          backward-Euler half steps of dt/2 (the Strang wrap), solved here by bisection
//          with the band quadrature, to 1e-9 (a single full step differs at O(beta^2)).
//  off     mgfld_coupling=false: erad_mg and u0 bit-identical after the run.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_mgfld_coupling_cpu.py.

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
#include "opacity/multigroup_opacity.hpp"
#include "opacity/ionmix_opacity_reader.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"
#include "radiation_fld/multigroup_coupling.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {

using HostU = decltype(Kokkos::create_mirror_view(DvceArray5D<Real>()));
constexpr int kNG = 16;   // the oracle's group scratch (the fixtures have 3 groups)

HostU Snapshot(const DvceArray5D<Real> &u) {
  auto h = Kokkos::create_mirror(u);
  Kokkos::deep_copy(h, u);
  return h;
}

//! \brief Planck band fraction F(x_hi) - F(x_lo) by composite Simpson over the band
//! itself (accurate in the Wien tail, where the difference of two full integrals is not).
//! The integrand past x_lo + 60 is below e^-60 of its value at x_lo and is dropped.
KOKKOS_INLINE_FUNCTION
Real QuadBand(Real xlo, Real xhi, int n = 400) {   // n even
  Real a = (xlo > 0.0) ? xlo : 0.0;
  Real b = (xhi < a + 60.0) ? xhi : a + 60.0;
  if (!(b > a)) return 0.0;
  auto f = [](Real t) { return (t > 0.0) ? t*t*t/Kokkos::expm1(t) : 0.0; };
  Real h = (b - a)/n, s = f(a) + f(b);
  for (int i = 1; i < n; ++i) s += ((i % 2) ? 4.0 : 2.0)*f(a + i*h);
  return 0.15398973382026614*s*h/3.0;
}

std::string g_check;  // NOLINT(runtime/string)
HostU g_u0, g_er0;
Real g_t0 = 0.0;

}  // namespace

namespace {

void Finalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("mgfld_coupling_test[" + g_check + "]");
  auto *pmhd = pm->pmb_pack->pmhd;
  auto &indcs = pm->mb_indcs;
  const int nmhd = pmhd->nmhd;
  const int ng = pmhd->erad_mg.extent_int(1);
  auto h1 = Snapshot(pmhd->u0);
  auto r1 = Snapshot(pmhd->erad_mg);
  const bool on = pmhd->mgfld_coupling;
  const bool ele = on && pmhd->mgfld_ele_energy;
  const bool tab = on && pmhd->mgfld_eos_aware;

  // per-cell invariants
  Real max_cons = 0.0, max_side = 0.0, max_diff = 0.0, max_dr = 0.0;
  bool finite = true;
  for (int m = 0; m < pm->pmb_pack->nmb_thispack; ++m) {
    for (int k = indcs.ks; k <= indcs.ke; ++k) {
      for (int j = indcs.js; j <= indcs.je; ++j) {
        for (int i = indcs.is; i <= indcs.ie; ++i) {
          Real s0 = g_u0(m,IEN,k,j,i), s1 = h1(m,IEN,k,j,i);
          Real sc = std::fabs(s0);
          for (int g = 0; g < ng; ++g) {
            s0 += g_er0(m,g,k,j,i);
            s1 += r1(m,g,k,j,i);
            sc += std::fabs(g_er0(m,g,k,j,i));
            finite = finite && std::isfinite(r1(m,g,k,j,i));
            max_dr = std::fmax(max_dr, std::fabs(r1(m,g,k,j,i) - g_er0(m,g,k,j,i)));
            max_diff = std::fmax(max_diff, std::fabs(r1(m,g,k,j,i) - g_er0(m,g,k,j,i)));
          }
          max_cons = std::fmax(max_cons, std::fabs(s1 - s0)/sc);
          // the energy that must not move: e_ion (electron target) or e_ele (gas target)
          Real ee0 = g_u0(m,nmhd,k,j,i), ee1 = h1(m,nmhd,k,j,i);
          Real side = ele ? std::fabs((h1(m,IEN,k,j,i) - ee1) - (g_u0(m,IEN,k,j,i) - ee0))
                          : std::fabs(ee1 - ee0);
          max_side = std::fmax(max_side, side/sc);
          for (int n = 0; n < h1.extent_int(1); ++n) {
            max_diff = std::fmax(max_diff, std::fabs(h1(m,n,k,j,i) - g_u0(m,n,k,j,i)));
          }
          finite = finite && std::isfinite(s1);
        }
      }
    }
  }
  const int is = indcs.is, ks = indcs.ks, js = indcs.js;
  std::cout << std::setprecision(10) << "### mgfld_coupling_test[" << g_check
            << "] cycles=" << pm->ncycle << " t=" << pm->time << " ele=" << ele
            << " tab=" << tab << " max|d(sum E_g + E)|=" << max_cons
            << " max|d(untouched)|=" << max_side << " max|dE_g|=" << max_dr << std::endl;
  test.CheckTrue(finite, "run stays finite");
  test.CheckTrue(pm->ncycle > 0, "the driver took steps");
  if (g_check == "step") {
    test.CheckTrue(pm->ncycle == 1, "step leg: exactly one driver step");
  }
  if (g_check == "off") {
    test.CheckTrue(!on, "off leg runs with mgfld_coupling=false");
    test.CheckTrue(max_diff == 0.0, "gate off: erad_mg and u0 bit-identical");
    g_u0 = HostU();
    g_er0 = HostU();
    test.Finish();
    return;
  }
  test.CheckTrue(max_cons < 1.0e-9, "sum_g E_g + E conserved per cell (< 1e-9)");
  test.CheckTrue(max_side < 1.0e-12, ele ? "e_ion unchanged" : "e_ele unchanged");

  // ---- oracle (device, one thread): RK4 trajectory or the equilibrium ----
  const Real cl = pmhd->pmg_op->c_light(), arad = pmhd->mgfld_arad;
  const Real kb = pmhd->mgfld_kboltz, cv = pmhd->mgfld_cv;
  const Real rho = g_u0(0,IDN,ks,js,is);
  Real e_m0 = ele ? g_u0(0,nmhd,ks,js,is) : g_u0(0,IEN,ks,js,is);
  Real e_m1 = ele ? h1(0,nmhd,ks,js,is) : h1(0,IEN,ks,js,is);
  // chi_P,g from the table at the operator background, read here
  std::string fname = pin->GetString("mhd","mgfld_opacity_file");
  opacity::MultigroupOpacity otab;
  opacity::ReadIonmixOpacity(fname, otab);
  const Real rbg = pin->GetOrAddReal("mhd","mgfld_rho_bg",1.0);
  const Real tbg = pin->GetOrAddReal("mhd","mgfld_te_bg",1.0);
  // #287 item 3: the table chi is 1/cm; the code converts it to 1/code-length
  const Real lcgs = pin->DoesParameterExist("units","length_cgs")
                    ? pin->GetReal("units","length_cgs") : 1.0;
  auto tbl = pmhd->eos_tbl;
  const bool lock = (g_check == "lock");
  const bool step = (g_check == "step");
  const int nq = step ? 4000 : 400;
  const Real tend = pm->time - g_t0;
  DvceArray1D<Real> in("mg_in", 1 + ng), out("mg_out", 2 + ng);
  {
    auto hin = Kokkos::create_mirror_view(in);
    hin(0) = e_m0;
    for (int g = 0; g < ng; ++g) hin(1 + g) = g_er0(0,g,ks,js,is);
    Kokkos::deep_copy(in, hin);
  }
  par_for("mg_oracle", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
    Real chi[kNG], eps[kNG + 1];
    for (int g = 0; g < ng; ++g) chi[g] = rbg*otab.PlanckAbsorption(g, rbg, tbg)*lcgs;
    for (int g = 0; g <= ng; ++g) eps[g] = otab.GroupBound(g);
    auto emat = [&](Real t) { return tab ? rho*tbl.EnergyEle(rho, t) : cv*t; };
    auto slice = [&](int g, Real t) {
      return arad*t*t*t*t*QuadBand(eps[g]/(kb*t), eps[g+1]/(kb*t), nq);
    };
    // matter temperature of the initial state
    auto temp_of = [&](Real e) {
      if (!tab) return e/cv;
      Real lo = tbl.TempMin(), hi = tbl.TempMax();
      for (int it = 0; it < 80; ++it) {
        Real mid = Kokkos::sqrt(lo*hi);
        if (emat(mid) < e) { lo = mid; } else { hi = mid; }
      }
      return Kokkos::sqrt(lo*hi);
    };
    Real T = temp_of(in(0));
    Real E[kNG];
    Real etot = in(0);
    for (int g = 0; g < ng; ++g) { E[g] = in(1 + g); etot += E[g]; }
    if (step) {
      // the discrete scheme of one Strang step: two backward-Euler half steps of dt/2
      // (dt = the run's single step), each solved here by bisection on
      //   e(T) - e^n + sum_g b_g (B_g(T) - E_g^n) = 0,  b_g = beta_g/(1+beta_g),
      // then E_g = (E_g^n + beta_g B_g(T))/(1 + beta_g), e = e^n - sum_g dE_g
      Real em = in(0);
      for (int half = 0; half < 2; ++half) {
        Real bb[kNG];
        for (int g = 0; g < ng; ++g) {
          Real beta = 0.5*tend*cl*chi[g];
          bb[g] = beta/(1.0 + beta);
        }
        auto gfun = [&](Real t) {
          Real f = emat(t) - em;
          for (int g = 0; g < ng; ++g) f += bb[g]*(slice(g, t) - E[g]);
          return f;
        };
        Real lo = 1.0e-6*T, hi = 1.0e3*T;
        if (tab) { lo = tbl.TempMin(); hi = tbl.TempMax(); }
        for (int it = 0; it < 200; ++it) {
          Real mid = 0.5*(lo + hi);
          if (gfun(mid) < 0.0) { lo = mid; } else { hi = mid; }
        }
        T = 0.5*(lo + hi);
        for (int g = 0; g < ng; ++g) {
          Real beta = 0.5*tend*cl*chi[g];
          Real eg = (E[g] + beta*slice(g, T))/(1.0 + beta);
          em -= eg - E[g];
          E[g] = eg;
        }
      }
      T = temp_of(em);
    } else if (lock) {
      // equilibrium: e(T) + sum_g slice_g(T) = e_0 + sum_g E_g,0 (monotone in T)
      Real lo = 1.0e-6*T, hi = 1.0e3*T;
      if (tab) { lo = tbl.TempMin(); hi = tbl.TempMax(); }
      for (int it = 0; it < 200; ++it) {
        Real mid = Kokkos::sqrt(lo*hi), f = emat(mid) - etot;
        for (int g = 0; g < ng; ++g) f += slice(g, mid);
        if (f < 0.0) { lo = mid; } else { hi = mid; }
      }
      T = Kokkos::sqrt(lo*hi);
      for (int g = 0; g < ng; ++g) E[g] = slice(g, T);
    } else {
      // RK4 in (e, E_g), T = T(e) by bisection on the closure: integrating the energy
      // (not T with c_v) keeps the oracle on the table's own e_e(rho,T) (the tabulated
      // c_v,e is an independent table column, not the derivative of e_e)
      auto rhs = [&](Real e_m, const Real *e, Real &de_m, Real *de) {
        Real t = temp_of(e_m);
        Real s = 0.0;
        for (int g = 0; g < ng; ++g) {
          de[g] = cl*chi[g]*(slice(g, t) - e[g]);
          s += de[g];
        }
        de_m = -s;
      };
      Real em = in(0);
      const int n = 4000;
      const Real h = tend/n;
      for (int st = 0; st < n; ++st) {
        Real k1t, k2t, k3t, k4t, k1[kNG], k2[kNG], k3[kNG], k4[kNG], tmp[kNG];
        rhs(em, E, k1t, k1);
        for (int g = 0; g < ng; ++g) tmp[g] = E[g] + 0.5*h*k1[g];
        rhs(em + 0.5*h*k1t, tmp, k2t, k2);
        for (int g = 0; g < ng; ++g) tmp[g] = E[g] + 0.5*h*k2[g];
        rhs(em + 0.5*h*k2t, tmp, k3t, k3);
        for (int g = 0; g < ng; ++g) tmp[g] = E[g] + h*k3[g];
        rhs(em + h*k3t, tmp, k4t, k4);
        em += h*(k1t + 2.0*k2t + 2.0*k3t + k4t)/6.0;
        for (int g = 0; g < ng; ++g) {
          E[g] += h*(k1[g] + 2.0*k2[g] + 2.0*k3[g] + k4[g])/6.0;
        }
      }
      T = temp_of(em);
    }
    out(0) = T;                       // oracle final temperature
    for (int g = 0; g < ng; ++g) out(1 + g) = E[g];
    out(1 + ng) = temp_of(in(0));     // initial temperature
  });
  // code temperature from the final matter energy (device: table inversion)
  DvceArray1D<Real> tc("mg_tc", 1);
  par_for("mg_tcode", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
    if (!tab) { tc(0) = e_m1/cv; return; }
    Real lo = tbl.TempMin(), hi = tbl.TempMax();
    for (int it = 0; it < 200; ++it) {
      Real mid = Kokkos::sqrt(lo*hi);
      if (rho*tbl.EnergyEle(rho, mid) < e_m1) { lo = mid; } else { hi = mid; }
    }
    tc(0) = Kokkos::sqrt(lo*hi);
  });
  auto ho = Kokkos::create_mirror_view(out);
  Kokkos::deep_copy(ho, out);
  auto htc = Kokkos::create_mirror_view(tc);
  Kokkos::deep_copy(htc, tc);
  Real etot = 0.0, max_eg = 0.0;
  // 16 digits: the #397 order study reads the error to the oracle from this line
  std::cout << std::setprecision(16) << "### mgfld_coupling_test[" << g_check
            << "] e0=" << e_m0 << " T0=" << ho(1 + ng) << " T=" << htc(0)
            << " oracle T=" << ho(0);
  for (int g = 0; g < ng; ++g) etot += std::fabs(ho(1 + g));
  for (int g = 0; g < ng; ++g) {
    Real eg = r1(0,g,ks,js,is), oe = ho(1 + g);
    std::cout << " E" << g << "=" << eg << "/" << oe;
    // per group, relative to the group's own energy (floored at 1e-4 of the total)
    max_eg = std::fmax(max_eg, std::fabs(eg - oe)/std::fmax(std::fabs(oe), 1.0e-4*etot));
  }
  std::cout << std::endl;
  // relax: the RK4 ODE solution; the scheme is first order per half step, observed
  // error <~1e-3 per group at dt/tau ~ 1e-3.  step: the scheme itself (round-off).
  // lock: the equilibrium (the residual is the unrelaxed e^-t/tau tail).
  const Real tol = lock ? 1.0e-6 : (step ? 1.0e-9 : 2.0e-3);
  test.CheckTrue(std::fabs(ho(1 + ng) - ho(0)) > 0.05*ho(1 + ng),
                 "the matter temperature changes materially (not a trivial pass)");
  test.CheckNear(htc(0), ho(0), tol, 0.0, lock ?
                 "lock: T = T_eq from energy conservation" : (step ?
                 "step: T = two backward-Euler half steps (Strang wrap)" :
                 "relax: T follows the RK4 oracle"));
  test.CheckTrue(max_eg < tol, lock ?
                 "lock: every E_g = a T_eq^4 [F_{g+1} - F_g] (Planck spectrum)" : (step ?
                 "step: every E_g = two backward-Euler half steps" :
                 "relax: every E_g follows the RK4 oracle"));
  g_u0 = HostU();
  g_er0 = HostU();
  test.Finish();
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  g_check = pin->GetOrAddString("problem","check","relax");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || pmhd->pmg_op == nullptr || pmhd->nscalars < 1) {
    std::cout << "### mgfld_coupling_test FAILED: needs <mhd> mgfld_operator_split with "
              << "nscalars>=1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const int ng = pmhd->erad_mg.extent_int(1);
  if (ng > kNG) {
    std::cout << "### mgfld_coupling_test FAILED: > " << kNG << " groups" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const int nmhd = pmhd->nmhd;
  const Real cv = pmhd->mgfld_cv;
  const Real rho0 = pin->GetOrAddReal("problem","rho0",1.0);
  const Real te0 = pin->GetOrAddReal("problem","Te0",0.5);
  const Real ti0 = pin->GetOrAddReal("problem","Ti0",0.5);
  // E_g,0 = er0 * er_shape[g] (problem/er_g<N>; default: everything in group 0)
  const Real er0 = pin->GetOrAddReal("problem","er0",2.0);
  Real shape[kNG];
  for (int g = 0; g < ng; ++g) {
    shape[g] = pin->GetOrAddReal("problem", "er_g" + std::to_string(g),
                                 (g == 0) ? 1.0 : 0.0);
  }
  DvceArray1D<Real> dshape("mg_shape", ng);
  {
    auto h = Kokkos::create_mirror_view(dshape);
    for (int g = 0; g < ng; ++g) h(g) = shape[g];
    Kokkos::deep_copy(dshape, h);
  }
  const Real efl = 1.0e-30;
  auto u0 = pmhd->u0;
  auto er = pmhd->erad_mg;
  auto tbl = pmhd->eos_tbl;
  const Real gm1 = tab ? 0.0 : pmhd->peos->eos_data.gamma - 1.0;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const bool edge = (g_check == "edge");
  // edge leg variant: every cell is the near-ceiling cell (run with a small a, so the
  // ceiling cap is well conditioned against E_g)
  const bool ceil = pin->GetOrAddBoolean("problem","ceil",false);
  // edge leg cell 3: just below the table ceiling under radiation strong enough that the
  // backward-Euler balance has no root below Tmax (the electrons are capped at Tmax).
  // E_0 = 4 (sum_g B_g(Tmax) + rho e_e(Tmax))/b_0 guarantees sum_g b_g (B_g - E_g) <
  // -(rho e_e(Tmax) - e_ele).  (Set up with the code's PlanckFraction: seed, not oracle.)
  const Real arad_s = pmhd->mgfld_arad, kb_s = pmhd->mgfld_kboltz;
  const Real cl_s = pmhd->pmg_op->c_light();
  const Real dt_s = pin->GetOrAddReal("problem","dt",1.0);
  auto chi_s = pmhd->mg_cpl_chi;
  auto gb_s = pmhd->mg_cpl_bounds;
  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  Kokkos::deep_copy(pmhd->bcc0, 0.0);
  par_for("mg_seed", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real te = te0, ti = ti0, ers = er0;
    if (edge) {
      // cell 0: floor, no radiation; cell 1: just above the floor, no radiation (the
      // strong emission is capped at the floor); cell 2+: floor under hot radiation
      int c = ceil ? 3 : i - is;
      te = (c == 1) ? 1.001*tbl.TempMin() : tbl.TempMin();
      ti = tbl.TempMin();
      ers = (c <= 1) ? 0.0 : er0;
      if (c == 3) {
        Real tx = tbl.TempMax();
        te = 0.999*tx;
        Real sb = 0.0;
        for (int g = 0; g < ng; ++g) {
          sb += arad_s*tx*tx*tx*tx*(radiationfld::PlanckFraction(gb_s(g+1)/(kb_s*tx))
                                    - radiationfld::PlanckFraction(gb_s(g)/(kb_s*tx)));
        }
        Real beta0 = 0.5*dt_s*cl_s*chi_s(0);
        ers = 4.0*(sb + rho0*tbl.EnergyEle(rho0, tx))*(1.0 + beta0)/beta0;
      }
    }
    Real e_ele = tab ? rho0*tbl.EnergyEle(rho0, te) : cv*te;
    Real e_ion = tab ? rho0*tbl.EnergyIon(rho0, ti) : rho0*ti/gm1;
    for (int g = 0; g < ng; ++g) er(m,g,k,j,i) = Kokkos::fmax(ers*dshape(g), efl);
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = e_ele + e_ion;
    u0(m,nmhd,k,j,i) = e_ele;
  });
  g_u0 = Snapshot(u0);
  g_er0 = Snapshot(er);
  g_t0 = pmy_mesh_->time;
  if (!edge) {
    pgen_final_func = Finalize;
    return;
  }

  // ---- edge leg: one production half step, checked per cell ----
  unit_test::UnitTest test("mgfld_coupling_test[edge]");
  if (!(tab && pmhd->mgfld_coupling && pmhd->mgfld_ele_energy)) {
    test.CheckTrue(false, "edge leg needs tabulated_3t + mgfld_coupling + ele_energy");
    test.Finish();
  }
  const Real dt = pin->GetOrAddReal("problem","dt",1.0);
  pmy_mesh_->dt = dt;
  pmhd->MatterRadCouplingMGHalf(nullptr, 0);
  auto h1 = Snapshot(u0);
  auto r1 = Snapshot(er);
  // oracle for the absorbing cell: bisection on g(T) with the quadrature F; and the
  // floor energy / table temperature of the new e_ele
  std::string fname = pin->GetString("mhd","mgfld_opacity_file");
  opacity::MultigroupOpacity otab;
  opacity::ReadIonmixOpacity(fname, otab);
  const Real rbg = pin->GetOrAddReal("mhd","mgfld_rho_bg",1.0);
  const Real tbg = pin->GetOrAddReal("mhd","mgfld_te_bg",1.0);
  // #287 item 3: the table chi is 1/cm; the code converts it to 1/code-length
  const Real lcgs = pin->DoesParameterExist("units","length_cgs")
                    ? pin->GetReal("units","length_cgs") : 1.0;
  const Real cl = pmhd->pmg_op->c_light(), arad = pmhd->mgfld_arad;
  const Real kb = pmhd->mgfld_kboltz;
  const Real ee_abs0 = g_u0(0,nmhd,indcs.ks,indcs.js,is + 2);
  const Real ee_abs1 = h1(0,nmhd,indcs.ks,indcs.js,is + 2);
  DvceArray1D<Real> ein("mg_ein", ng), o("mg_edge_o", 4 + ng);
  DvceArray1D<Real> c3("mg_c3", 2*ng);   // ceiling cell: E_g before / after
  {
    auto h = Kokkos::create_mirror_view(c3);
    for (int g = 0; g < ng; ++g) {
      h(g) = g_er0(0,g,indcs.ks,indcs.js,is + 3);
      h(ng + g) = r1(0,g,indcs.ks,indcs.js,is + 3);
    }
    Kokkos::deep_copy(c3, h);
  }
  {
    auto h = Kokkos::create_mirror_view(ein);
    for (int g = 0; g < ng; ++g) h(g) = g_er0(0,g,indcs.ks,indcs.js,is + 2);
    Kokkos::deep_copy(ein, h);
  }
  par_for("mg_edge_oracle", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
    Real b[kNG], eps[kNG + 1];
    for (int g = 0; g < ng; ++g) {
      Real beta = 0.5*dt*cl*rbg*otab.PlanckAbsorption(g, rbg, tbg)*lcgs;
      b[g] = beta/(1.0 + beta);
    }
    for (int g = 0; g <= ng; ++g) eps[g] = otab.GroupBound(g);
    auto gfun = [&](Real t) {
      Real f = rho0*tbl.EnergyEle(rho0, t) - ee_abs0;
      for (int g = 0; g < ng; ++g) {
        Real sl = arad*t*t*t*t*QuadBand(eps[g]/(kb*t), eps[g+1]/(kb*t), 4000);
        f += b[g]*(sl - ein(g));
      }
      return f;
    };
    Real lo = tbl.TempMin(), hi = tbl.TempMax();
    for (int it = 0; it < 200; ++it) {
      Real mid = Kokkos::sqrt(lo*hi);
      if (gfun(mid) < 0.0) { lo = mid; } else { hi = mid; }
    }
    o(0) = Kokkos::sqrt(lo*hi);
    o(1) = rho0*tbl.EnergyEle(rho0, tbl.TempMin());          // floor energy
    // table temperature of the code's new e_ele in the absorbing cell
    Real l2 = tbl.TempMin(), h2 = tbl.TempMax();
    for (int it = 0; it < 200; ++it) {
      Real mid = Kokkos::sqrt(l2*h2);
      if (rho0*tbl.EnergyEle(rho0, mid) < ee_abs1) { l2 = mid; } else { h2 = mid; }
    }
    o(2) = Kokkos::sqrt(l2*h2);
    // ceiling cell: the electron energy at Tmax, and per group the share
    // s_g = dE_g / (full backward-Euler change at Tmax) -- one common s expected
    Real tx = tbl.TempMax();
    o(3) = rho0*tbl.EnergyEle(rho0, tx);
    for (int g = 0; g < ng; ++g) {
      Real beta = 0.5*dt*cl*rbg*otab.PlanckAbsorption(g, rbg, tbg)*lcgs;
      Real bg = arad*tx*tx*tx*tx*QuadBand(eps[g]/(kb*tx), eps[g+1]/(kb*tx), 4000);
      Real full = (c3(g) + beta*bg)/(1.0 + beta) - c3(g);
      o(4 + g) = (c3(ng + g) - c3(g))/full;
    }
  });
  auto ho = Kokkos::create_mirror_view(o);
  Kokkos::deep_copy(ho, o);
  Real tbl_tmax = 0.0;
  {
    DvceArray1D<Real> tm("mg_tmax", 1);
    par_for("mg_tmax", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      tm(0) = tbl.TempMax();
    });
    auto h = Kokkos::create_mirror_view(tm);
    Kokkos::deep_copy(h, tm);
    tbl_tmax = h(0);
  }
  Real max_cons = 0.0, min_eg = 1.0e300;
  auto cell = [&](int c, int n) { return h1(0,n,indcs.ks,indcs.js,is + c); };
  auto cell0 = [&](int c, int n) { return g_u0(0,n,indcs.ks,indcs.js,is + c); };
  for (int c = 0; c < 4; ++c) {
    Real s0 = cell0(c,nmhd), s1 = cell(c,nmhd), sc = std::fabs(s0);
    for (int g = 0; g < ng; ++g) {
      s0 += g_er0(0,g,indcs.ks,indcs.js,is + c);
      s1 += r1(0,g,indcs.ks,indcs.js,is + c);
      sc += std::fabs(g_er0(0,g,indcs.ks,indcs.js,is + c));
      min_eg = std::fmin(min_eg, r1(0,g,indcs.ks,indcs.js,is + c));
    }
    max_cons = std::fmax(max_cons, std::fabs(s1 - s0)/sc);
  }
  std::cout << std::setprecision(12) << "### mgfld_coupling_test[edge] e0: "
            << cell0(0,nmhd) << "->" << cell(0,nmhd) << " e1: " << cell0(1,nmhd) << "->"
            << cell(1,nmhd) << " (floor " << ho(1) << ") e2: " << ee_abs0 << "->"
            << ee_abs1 << " T2=" << ho(2) << " oracle T=" << ho(0) << " cons="
            << max_cons << " min E_g=" << min_eg << " e3: " << cell0(3,nmhd) << "->"
            << cell(3,nmhd) << " (ceiling " << ho(3) << ", Tmax " << tbl_tmax
            << ") s_g:";
  Real smin = 1.0e300, smax = -1.0e300;
  for (int g = 0; g < ng; ++g) {
    std::cout << " " << ho(4 + g);
    smin = std::fmin(smin, ho(4 + g));
    smax = std::fmax(smax, ho(4 + g));
  }
  std::cout << std::endl;
  test.CheckTrue(min_eg >= 0.0, "every E_g >= 0");
  if (!ceil) {
    test.CheckTrue(cell(0,nmhd) == cell0(0,nmhd), "floor cell, no radiation: no change");
    test.CheckTrue(cell(1,nmhd) < cell0(1,nmhd), "near-floor cell emits");
    test.CheckNear(cell(1,nmhd), ho(1), 1.0e-12, 0.0,
                   "strong emission is capped at the floor energy");
    test.CheckTrue(ee_abs1 > ee_abs0, "floor cell under hot radiation absorbs");
    test.CheckNear(ho(2), ho(0), 1.0e-8, 0.0,
                   "absorbing cell: e_ele on the table at the oracle's solved T");
  } else {
    test.CheckTrue(cell(3,nmhd) > cell0(3,nmhd), "near-ceiling cell absorbs");
    test.CheckNear(cell(3,nmhd), ho(3), 1.0e-12, 0.0,
                   "strong absorption is capped at the ceiling energy");
    test.CheckTrue(smin > 0.0 && smax < 1.0 && (smax - smin) <= 1.0e-8*smax,
                   "ceiling: every group takes the same share s in (0,1) of its change");
  }
  test.CheckTrue(max_cons < 1.0e-13, "sum_g E_g + e_ele conserved per cell");
  g_u0 = HostU();
  g_er0 = HostU();
  test.Finish();
}
