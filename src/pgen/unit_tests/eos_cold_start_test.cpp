//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_cold_start_test.cpp
//  \brief Unit test: the opt-in tabulated-EOS cold-start correction (issue #377,
//  <mhd> eos_cold_start, EosTable3T::EnableColdStart).  Run on a fully-initialized
//  tabulated_3t MHD package (any IONMIX cn4 table; the wrapper runs Al and Be) with the
//  knob on, it checks, each against an oracle computed outside the closed form:
//   (a) wiring: BOTH table copies (cons->prim and the Riemann/newdt eos_data) carry it;
//   (b) the floor isotherm p_e(rho,T_min) + p_i(rho,T_min) == (1 - w) p_f at on-node,
//       mid-node and off-axis densities, with the smoothstep taper w recomputed here
//       from the deck's eos_cold_rho_full/zero (pressure-free in condensed matter, the
//       full table pressure in vapour); the electron p_e, e_e are bitwise untouched;
//   (c) thermodynamic consistency of the added free-energy term phi(rho):
//       p_c == rho^2 dphi/drho by a centred finite difference (the Gibbs relation for a
//       T-independent F term); phi(r1) - phi(r2) == a composite-Simpson quadrature of
//       w p_f(r)/r^2 on a fine log grid (independent of the closed-form/Gauss segment
//       sum), including windows across the taper; phi >= 0 up to rho_max, phi(rho_max)
//       = 0, and phi is constant (finite) below rho_zero;
//   (d) e <-> T round trip: Ti(rho, EnergyIon(rho, T)) == T, and the full ConsToPrim2T
//       closure returns T_e = T_i = T and p_gas = p_e(T) + p_i(T) + p_c (with deg floor);
//   (e) the isentropic sound speed c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho of the
//       corrected EOS is real and positive over the table interior above T_min
//       (including the taper), and no larger than the uncorrected one (so the LLF/newdt
//       estimate that keeps the uncorrected pressure is not reduced below c); this needs
//       d(w p_f)/drho >= 0, and dp_f/drho >= 0 is checked node by node.
//
//  Built/run by
//    cmake -D PROBLEM=unit_tests/eos_cold_start_test -B build_unit
//  Auto-run by tst/test_suite/unit_tests/test_unit_eos_cold_start_cpu.py.

#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "eos/eos_table_3t.hpp"
#include "eos/cons_to_prim_2t.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {
// worst-case reductions written by the single-thread device kernel
enum Slot {
  kFloorP = 0,     // max |p_e + p_i| at T_min, relative to p_f
  kGibbs,          // max |p_c - rho^2 phi'| / p_f
  kQuad,           // max |dphi_closed - dphi_simpson| / |dphi_simpson|
  kPhiMin,         // min phi over the probe densities (must be >= 0)
  kPhiMaxEdge,     // |phi(rho_max)|
  kTRound,         // max |Ti(EnergyIon(T)) - T| / T
  kC2PRound,       // max ConsToPrim2T relative error (T_e, T_i, p_gas)
  kC2Min,          // min c^2 / c_ref^2 (corrected, interior)
  kC2Excess,       // max (c^2 - c_unc^2)/c_unc^2 (corrected minus uncorrected)
  kDpfMin,         // min node-to-node d ln p_f / d ln rho
  kFlat,           // |phi(rho_zero/1000) - phi(rho_zero)| / phi(rho_min)
  kEleDiff,        // max |p_e, e_e (corrected) - (uncorrected)|: electrons untouched
  kNSlot
};
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief <mhd> eos_cold_start unit test (#377).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("eos_cold_start_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  test.CheckTrue(pmhd != nullptr, "MHD package constructed");

  // (a) wiring
  test.CheckTrue(pmhd->eos_tbl.cold_start, "package eos_tbl has the cold start on");
  test.CheckTrue(pmhd->peos->eos_data.eos_tbl.cold_start,
                 "Riemann-path eos_data.eos_tbl has the cold start on");

  auto tbl = pmhd->eos_tbl;
  auto unc = tbl;               // by-value copy with the correction switched off
  unc.cold_start = false;
  auto eosd = pmhd->peos->eos_data;
  // the taper, recomputed here from the deck values (independent of the implementation)
  const Real rho_ref = pin->GetOrAddReal("mhd", "eos_deg_rho0", 1.0);
  const Real rho_full = pin->DoesParameterExist("mhd", "eos_cold_rho_full")
                      ? pin->GetReal("mhd", "eos_cold_rho_full") : 0.1*rho_ref;
  const Real rho_zero = pin->DoesParameterExist("mhd", "eos_cold_rho_zero")
                      ? pin->GetReal("mhd", "eos_cold_rho_zero") : 0.01*rho_full;
  test.CheckTrue(rho_zero > 0.0 && rho_full > rho_zero, "test deck uses the taper");
  const Real l10z = std::log10(rho_zero), l10f = std::log10(rho_full);
  DvceArray1D<Real> d_v("coldstart_vals", kNSlot);
  auto h_v = Kokkos::create_mirror_view(d_v);

  par_for("coldstart", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
    using eos_table_3t::kElectron;
    using eos_table_3t::kIon;
    for (int s = 0; s < kNSlot; ++s) { d_v(s) = 0.0; }
    d_v(kPhiMin) = 1.0e300;
    d_v(kC2Min) = 1.0e300;
    d_v(kDpfMin) = 1.0e300;
    const Real tmin = tbl.TempMin();
    const Real lrmin = tbl.log_rho_min;
    const Real lrmax = tbl.LogRhoAt(tbl.nrho - 1);
    const Real span = lrmax - lrmin;
    // smoothstep taper in log10 rho (same s whatever the log base)
    auto wt = [=](Real lr) {
      Real x = (lr - l10z)/(l10f - l10z);
      x = (x < 0.0) ? 0.0 : ((x > 1.0) ? 1.0 : x);
      return x*x*(3.0 - 2.0*x);
    };
    const Real phi_scale = tbl.ColdEnergy(tbl.RhoMin());
    // probe densities: nodes, mid-nodes, and 1 decade outside each end of the axis
    const int nprobe = 4*tbl.nrho + 8;
    for (int ip = 0; ip <= nprobe; ++ip) {
      Real lr = (lrmin - 1.0) + (span + 2.0)*static_cast<Real>(ip)/nprobe;
      Real rho = Kokkos::pow(10.0, lr);
      Real pf = tbl.FloorPressure(rho);
      // (b) floor isotherm (raw species pressures, no deg floor): (1 - w) p_f, i.e.
      // pressure-free at and above rho_full, the full table p_f at and below rho_zero
      Real p0 = tbl.PressureEle(rho, tmin) + tbl.PressureIon(rho, tmin);
      d_v(kFloorP) = Kokkos::fmax(d_v(kFloorP),
                                  Kokkos::fabs(p0 - (1.0 - wt(lr))*pf)/pf);
      // the term rides the ION channel only
      Real tq = 3.7*tmin;
      d_v(kEleDiff) = Kokkos::fmax(d_v(kEleDiff),
          Kokkos::fabs(tbl.PressureEle(rho, tq) - unc.PressureEle(rho, tq))
          + Kokkos::fabs(tbl.EnergyEle(rho, tq) - unc.EnergyEle(rho, tq)));
      // (c) Gibbs: p_c = rho^2 dphi/drho (centred difference in ln rho)
      const Real h = 1.0e-5;
      Real rp = rho*Kokkos::exp(h), rm = rho*Kokkos::exp(-h);
      Real dphi = (tbl.ColdEnergy(rp) - tbl.ColdEnergy(rm))/(rp - rm);
      d_v(kGibbs) = Kokkos::fmax(d_v(kGibbs),
                                 Kokkos::fabs(tbl.ColdPressure(rho) - rho*rho*dphi)/pf);
      // phi >= 0 at and below rho_max (above it phi = -p_f(rho_max)(1/rho_max - 1/rho))
      if (lr <= lrmax) { d_v(kPhiMin) = Kokkos::fmin(d_v(kPhiMin), tbl.ColdEnergy(rho)); }
    }
    d_v(kPhiMaxEdge) = Kokkos::fabs(tbl.ColdEnergy(tbl.RhoMax()));
    // (c) independent quadrature over several density windows (incl. off-axis ends)
    d_v(kFlat) = Kokkos::fabs(tbl.ColdEnergy(1.0e-3*rho_zero)
                              - tbl.ColdEnergy(rho_zero))/phi_scale;
    const Real wlo[6] = {lrmin - 0.5, lrmin + 0.21*span, lrmin + 0.6*span,
                         lrmin + 0.013, l10z - 0.3, l10z + 0.1};
    const Real whi[6] = {lrmin + 0.37*span, lrmin + 0.83*span, lrmax + 0.5,
                         lrmin + 0.019, l10f + 0.3, l10f - 0.1};
    for (int w = 0; w < 6; ++w) {
      const Real a = Kokkos::log(10.0)*wlo[w], b = Kokkos::log(10.0)*whi[w];
      const int n = 200000;   // even; composite Simpson in x = ln r: int w p_f e^{-x} dx
      const Real dx = (b - a)/n;
      Real sum = 0.0;
      for (int k = 0; k <= n; ++k) {
        Real x = a + k*dx;
        Real f = wt(x/Kokkos::log(10.0))*tbl.FloorPressure(Kokkos::exp(x))
               *Kokkos::exp(-x);
        Real wgt = (k == 0 || k == n) ? 1.0 : ((k % 2) ? 4.0 : 2.0);
        sum += wgt*f;
      }
      Real quad = sum*dx/3.0;   // int_{r_a}^{r_b} w p_f/r^2 dr = phi(r_a) - phi(r_b)
      Real closed = tbl.ColdEnergy(Kokkos::exp(a)) - tbl.ColdEnergy(Kokkos::exp(b));
      // relative to the window's own integral, or to phi's total scale when the window
      // lies where w = 0 (both sides must then be 0)
      Real scale = Kokkos::fmax(Kokkos::fabs(quad), 1.0e-6*phi_scale);
      d_v(kQuad) = Kokkos::fmax(d_v(kQuad), Kokkos::fabs(closed - quad)/scale);
    }
    // (d) round trips and (e) sound speed on an interior (rho, T) grid
    const Real lTmin = tbl.log_temp_min;
    const Real lTmax = tbl.log_temp_min + (tbl.ntemp - 1)*tbl.dlog_temp;
    const int nr = 61, nt = 41;
    for (int ir = 0; ir < nr; ++ir) {
      Real lr = lrmin + 0.02*span + 0.96*span*ir/(nr - 1.0);
      Real rho = Kokkos::pow(10.0, lr);
      for (int it = 0; it < nt; ++it) {
        // from just above the floor (1.02 T_min) to 1 decade below T_max
        Real lT = lTmin + 0.0086 + (lTmax - 1.0 - lTmin - 0.0086)*it/(nt - 1.0);
        Real T = Kokkos::pow(10.0, lT);
        Real ei = tbl.EnergyIon(rho, T), ee = tbl.EnergyEle(rho, T);
        Real ti = tbl.Ti(rho, ei);
        d_v(kTRound) = Kokkos::fmax(d_v(kTRound), Kokkos::fabs(ti - T)/T);
        eos_table_3t::GasState2T st =
            eos_table_3t::ConsToPrim2T(tbl, rho, rho*ee, rho*ei);
        Real pref = Kokkos::fmax(tbl.PressureEle(rho, T),
                                 tbl.DegeneracyPressureFloor(rho))
                  + tbl.PressureIon(rho, T);
        Real pscale = Kokkos::fmax(Kokkos::fabs(pref), tbl.FloorPressure(rho));
        Real err = Kokkos::fmax(Kokkos::fabs(st.te - T)/T, Kokkos::fabs(st.ti - T)/T);
        err = Kokkos::fmax(err, Kokkos::fabs(st.p_gas - pref)/pscale);
        d_v(kC2PRound) = Kokkos::fmax(d_v(kC2PRound), err);
        // (e) c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho, e = total specific energy, with
        // species split held at T_e = T_i: perturb the state through ConsToPrim2T (the
        // closure eos_data.TabulatedGasPressure calls) at a fixed electron share of the
        // thermal energy (an LTE-like perturbation).
        const Real eps = 1.0e-4;
        Real e = ee + ei, fe = ee/e;
        auto P = [&](const eos_table_3t::EosTable3T &t, Real r, Real es, Real cold) {
          Real e_s = es + cold;
          return eos_table_3t::ConsToPrim2T(t, r, r*fe*es, r*(e_s - fe*es)).p_gas;
        };
        // corrected: total specific e includes phi; uncorrected: same thermal state
        Real phi = tbl.ColdEnergy(rho);
        Real eth = e - phi;   // thermal part, shared by both EOSs
        Real rp = rho*(1.0 + eps), rm = rho*(1.0 - eps);
        Real p_c = P(tbl, rho, eth, phi);
        Real dpdr = (P(tbl, rp, eth + (phi - tbl.ColdEnergy(rp)), tbl.ColdEnergy(rp))
                   - P(tbl, rm, eth + (phi - tbl.ColdEnergy(rm)), tbl.ColdEnergy(rm)))
                  /(rp - rm);
        Real de = eps*eth;
        Real dpde = (P(tbl, rho, eth + de, phi) - P(tbl, rho, eth - de, phi))/(2.0*de);
        Real c2 = dpdr + (p_c/(rho*rho))*dpde;
        Real p_u = P(unc, rho, eth, 0.0);
        Real dpdr_u = (P(unc, rp, eth, 0.0) - P(unc, rm, eth, 0.0))/(rp - rm);
        Real dpde_u = (P(unc, rho, eth + de, 0.0) - P(unc, rho, eth - de, 0.0))/(2.0*de);
        Real c2u = dpdr_u + (p_u/(rho*rho))*dpde_u;
        Real cref = eth;     // specific thermal energy ~ c^2 scale
        d_v(kC2Min) = Kokkos::fmin(d_v(kC2Min), c2/cref);
        d_v(kC2Excess) = Kokkos::fmax(d_v(kC2Excess), (c2 - c2u)/c2u);
      }
    }
    for (int ir = 0; ir + 1 < tbl.nrho; ++ir) {
      Real pa = tbl.p_ion(0, ir) + tbl.p_ele(0, ir);
      Real pb = tbl.p_ion(0, ir + 1) + tbl.p_ele(0, ir + 1);
      d_v(kDpfMin) = Kokkos::fmin(d_v(kDpfMin),
                                  Kokkos::log(pb/pa)/(Kokkos::log(10.0)*tbl.dlog_rho));
    }
    (void) eosd;
  });
  Kokkos::deep_copy(h_v, d_v);

  std::cout << "  cold-start diagnostics: floorP " << h_v(kFloorP)
            << "  gibbs " << h_v(kGibbs) << "  quad " << h_v(kQuad)
            << "  phi_min " << h_v(kPhiMin) << "  phi(rho_max) " << h_v(kPhiMaxEdge)
            << "  T-round " << h_v(kTRound) << "  c2p " << h_v(kC2PRound)
            << "  c2min/e " << h_v(kC2Min) << "  c2 excess " << h_v(kC2Excess)
            << "  dlnpf/dlnrho min " << h_v(kDpfMin) << "  flat " << h_v(kFlat)
            << "  ele " << h_v(kEleDiff) << std::endl;

  test.CheckTrue(h_v(kFloorP) < 1.0e-10,
                 "(b) floor isotherm p_e+p_i(T_min) == (1-w) p_f (< 1e-10 p_f)");
  test.CheckTrue(h_v(kEleDiff) == 0.0, "(b) electron p_e, e_e bitwise untouched");
  test.CheckTrue(h_v(kFlat) < 1.0e-12,
                 "(c) phi constant (finite) below rho_zero: no cold term in vapour");
  test.CheckTrue(h_v(kGibbs) < 1.0e-6,
                 "(c) Gibbs: |p_c - rho^2 dphi/drho| < 1e-6 p_f (centred FD)");
  test.CheckTrue(h_v(kQuad) < 1.0e-8,
                 "(c) phi differences == Simpson quadrature of p_f/r^2 (< 1e-8 rel)");
  test.CheckTrue(h_v(kPhiMin) >= 0.0, "(c) phi(rho) >= 0 for rho <= rho_max");
  test.CheckTrue(h_v(kPhiMaxEdge) == 0.0, "(c) phi(rho_max) == 0 (energy reference)");
  test.CheckTrue(h_v(kTRound) < 1.0e-8, "(d) Ti(EnergyIon(rho,T)) == T (< 1e-8 rel)");
  test.CheckTrue(h_v(kC2PRound) < 1.0e-7,
                 "(d) ConsToPrim2T round trip: T_e, T_i, p_gas (< 1e-7 rel)");
  test.CheckTrue(h_v(kC2Min) > 0.0, "(e) isentropic c^2 > 0 over the interior grid");
  test.CheckTrue(h_v(kC2Excess) < 1.0e-3,
                 "(e) c^2 <= c^2(uncorrected): wave-speed estimate stays an upper bound");
  test.CheckTrue(h_v(kDpfMin) >= 0.0, "(e) p_f(rho) non-decreasing (dp_f/drho >= 0)");

  test.Finish();
}
