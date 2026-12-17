//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resb_eta_local_test.cpp
//  \brief Unit test: per-cell resb magnetic diffusivity eta(rho,Te) (issue #207).
//
//  Before #207 the resb operator diffused B_phi with ONE constant eta everywhere (the
//  Spitzer value at a fixed 100 eV reference).  `<mhd> resb_eta_local=true` re-fills
//  `eta_resb` per cell from the live state (tabulated_3t Te + Zbar) through the
//  variable-resistivity module with a Lee-More dense-matter bridge and a vacuum floor,
//  and switches the operator's face mean to harmonic.  This pgen runs on the REAL
//  aluminum IONMIX table at the B1 deck <units> (L = 1 mm, rho_u = 2.7 g/cc, 1 ns).
//
//  Batteries (each oracle is written out here from its closed form, with its own
//  constants, not by calling the code under test):
//   (A) HOT DILUTE PLASMA == SPITZER.  At (rho = 1e-3 code, Te = 100 eV, Z = 6.65,
//       lnL = 5) the refreshed eta equals the NRL practical Spitzer value
//       eta_par = 5.2e-5 Z lnL Te[eV]^-1.5 Ohm m (NRL Plasma Formulary; Braginskii 1965),
//       converted to code diffusivity eta/mu0/(L V), within 3 % (NRL rounds 5.2e-5).
//   (B) UNIFORM-STATE EQUIVALENCE.  At the SI-calibration reference node (rho = 1 code,
//       Te = 100 eV, Z = si_calib_zbar, lnL = si_calib_lnlam) the refreshed eta equals
//       the calibrated constant op_si_calib::CalibrateSiOperators(...).resb_eta (the
//       pre-#207 value, itself anchored by operator_si_calibration_test).
//   (C) LEE-MORE SATURATION (the metallic bridge).  At the shocked-liner state (rho = 1
//       code = 2.7 g/cc, Te = 1 eV, Z = 3) raw Spitzer (~8e-4 Ohm m) is unphysical; the
//       bridged eta equals the minimum-mean-free-path closed form
//       alpha0 m_e v_e / (n_e e^2 R0), R0 = (3/(4 pi n_i))^(1/3),
//       v_e = sqrt(3 kT/m_e + v_F^2) (Lee & More 1984), lies in the ~1e-6 Ohm m warm-
//       dense-Al band, and is >= 1e2 x below raw Spitzer.
//   (D) SOLID BRANCH.  Below melt (Te = 0.03 eV < T_melt = 0.0804 eV) eta follows the
//       Bloch-Grueneisen line eta_melt*T/T_melt exactly, and a cold solid liner is
//       >= 1e2 x less diffusive than a hot corona (rho = 1e-3 code, Te = 30 eV).
//   (E) VACUUM FLOOR.  rho < rho_floor and rho <= 0 both take eta_vac.
//   (F) WIRING.  The production member path (<mhd> resb_eta_local, table Zbar floored at
//       resb_eta_zbar_min, NRL-free fixed lnL default) parses, turns on the harmonic face
//       mean, and RefreshResbEtaLocal() fills eta_resb (ghosts included) with
//       eta(rho, Te, max(Zbar, zmin)) evaluated from the table independently.
//   (G) HARMONIC FACE MEAN.  For piecewise-constant eta1 | eta2 with an interface on a
//       cell face, the exact steady profile is piecewise linear with eta1 s1 = eta2 s2
//       (continuous E = eta J).  With the harmonic face mean the discrete operator gives
//       M(B) = 0 to round-off in the two interface cells; with the arithmetic mean it
//       does not (RED for the old mean).
//
//  Built/run by
//    cmake -D PROBLEM=unit_tests/resb_eta_local_test -B build_unit
//  Auto-run by tst/test_suite/unit_tests/test_unit_resb_eta_local_cpu.py.

#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "diffusion/local_resistivity.hpp"
#include "diffusion/operator_si_calibration.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {
// Independent SI constants for the oracles (CODATA 2018).
constexpr double kMe   = 9.1093837015e-31;   // kg
constexpr double kQe   = 1.602176634e-19;    // C
constexpr double kKb   = 1.380649e-23;       // J/K
constexpr double kHb   = 1.054571817e-34;    // J s
constexpr double kMu0  = 1.25663706212e-6;   // H/m
constexpr double kEvK  = 1.602176634e-19/1.380649e-23;   // K per eV
constexpr double kPiD  = 3.14159265358979323846;
constexpr double kAlp0 = 0.5129;             // Braginskii alpha0 (Z = 1)

//! Ohm m -> code magnetic diffusivity at the B1 units (eta/mu0 over L*V [m^2/s]).
double OhmToCode(double eta_ohm, double len_cgs, double vel_cgs) {
  return (eta_ohm/kMu0)/(len_cgs*1.0e-2*vel_cgs*1.0e-2);
}

//! Lee-More saturated parallel resistivity [Ohm m]: alpha0 m_e v_e/(n_e e^2 R0).
double LeeMoreEtaOhm(double n_i, double z, double te_ev) {
  double n_e = z*n_i;
  double r0  = std::cbrt(3.0/(4.0*kPiD*n_i));
  double vf  = (kHb/kMe)*std::cbrt(3.0*kPiD*kPiD*n_e);
  double ve  = std::sqrt(3.0*kKb*te_ev*kEvK/kMe + vf*vf);
  return kAlp0*kMe*ve/(n_e*kQe*kQe*r0);
}
//! Evaluate the model at device points (named function: nvcc forbids an extended lambda
//! inside a host lambda).
void EvalPoints(const resistivity::LocalEtaParams lp, DvceArray1D<Real> d_rho,
                DvceArray1D<Real> d_te, DvceArray1D<Real> d_z, DvceArray1D<Real> d_out) {
  const int np = d_out.extent_int(0);
  par_for("eta_eval", DevExeSpace(), 0, np-1, KOKKOS_LAMBDA(const int n) {
    d_out(n) = resistivity::LocalMagneticDiffusivity(lp, d_rho(n), d_te(n), d_z(n));
  });
}

//! Two-zone conserved state (left / right half in x1, ghosts included) through the
//! package's code-scaled EOS closure.
void FillTwoZone(DvceArray5D<Real> u0, const eos_table_3t::EosTable3T eos,
                 const int eidx, Real rho_l, Real te_l, Real rho_r, Real te_r) {
  const int nmb1 = u0.extent_int(0) - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const int imid = n1/2;
  par_for("fill_u0", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = (i < imid) ? rho_l : rho_r;
    Real te = (i < imid) ? te_l : te_r;
    u0(m, IDN, k, j, i) = rho;
    u0(m, IM1, k, j, i) = 0.0;
    u0(m, IM2, k, j, i) = 0.0;
    u0(m, IM3, k, j, i) = 0.0;
    Real e_ele = rho*eos.EnergyEle(rho, te);
    u0(m, eidx, k, j, i) = e_ele;
    u0(m, IEN, k, j, i) = e_ele + rho*eos.EnergyIon(rho, te);
  });
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Per-cell resb eta(rho,Te) unit test (#207).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("resb_eta_local_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  test.CheckTrue(pmhd != nullptr && pmhd->presb_op != nullptr,
                 "MHD package + resb operator constructed");
  if (pmhd == nullptr || pmhd->presb_op == nullptr) { test.Finish(); }

  const Real u_len = pin->GetReal("units", "length_cgs");
  const Real u_rho = pin->GetReal("units", "density_cgs");
  const Real u_vel = pin->GetReal("units", "velocity_cgs");
  const Real m_i_g = pin->GetReal("mhd", "eos_mass_per_ion");
  const double m_i_kg = m_i_g*1.0e-3;
  auto eos = pmhd->eos_tbl;
  const int eidx = pmhd->nmhd;

  // ---- model-level parameter set shared by batteries A-E (fixed Z / lnL per battery)
  resistivity::LocalEtaParams base;
  base.var.dens_si = u_rho*1.0e3;
  base.var.temp_si = op_si_calib::kEvToKelvin;
  base.var.eta_si  = op_si_calib::EtaCodeFromSI(1.0, u_len, u_vel);
  base.var.m_i     = m_i_kg;
  base.var.ln_lambda = 5.0;
  base.var.ln_lambda_min = 2.0;
  base.var.lee_more = true;

  // A small device scratch: evaluate the model at a list of (rho, Te, Z) points.
  const int NP = 8;
  DvceArray1D<Real> d_rho("rho", NP), d_te("te", NP), d_z("z", NP), d_out("out", NP);
  auto h_rho = Kokkos::create_mirror_view(d_rho);
  auto h_te = Kokkos::create_mirror_view(d_te);
  auto h_z = Kokkos::create_mirror_view(d_z);
  auto eval = [&](const resistivity::LocalEtaParams &lp) {
    Kokkos::deep_copy(d_rho, h_rho);
    Kokkos::deep_copy(d_te, h_te);
    Kokkos::deep_copy(d_z, h_z);
    EvalPoints(lp, d_rho, d_te, d_z, d_out);
    // create_mirror (not _view) always allocates: on a host backend a mirror VIEW would
    // alias d_out and be overwritten by the next eval.
    auto h = Kokkos::create_mirror(Kokkos::HostSpace(), d_out);
    Kokkos::deep_copy(h, d_out);
    return h;
  };
  for (int n = 0; n < NP; ++n) { h_rho(n) = 1.0; h_te(n) = 1.0; h_z(n) = 1.0; }

  // point 0: hot dilute (A); 1: liner Lee-More (C); 2: cold solid (D); 3: corona (D)
  h_rho(0) = 1.0e-3; h_te(0) = 100.0; h_z(0) = 6.65;
  h_rho(1) = 1.0;    h_te(1) = 1.0;   h_z(1) = 3.0;
  h_rho(2) = 1.0;    h_te(2) = 0.03;  h_z(2) = 3.0;
  h_rho(3) = 1.0e-3; h_te(3) = 30.0;  h_z(3) = 3.0;
  resistivity::LocalEtaParams lp_d = base;
  lp_d.var.t_melt_k = 0.0804*op_si_calib::kEvToKelvin;   // Al melt, 933 K
  lp_d.var.eta_melt_si = 1.09e-7;                        // solid Al at melt [Ohm m]
  auto h_out = eval(lp_d);
  resistivity::LocalEtaParams lp_raw = base;   // raw Spitzer (no bridge) for contrast
  lp_raw.var.lee_more = false;
  auto h_raw = eval(lp_raw);

  // (A) hot dilute plasma == NRL Spitzer (5.2e-5 Z lnL T^-1.5 Ohm m), 3 %.
  double eta_nrl = 5.2e-5*6.65*5.0*std::pow(100.0, -1.5);
  test.CheckNear(h_out(0), OhmToCode(eta_nrl, u_len, u_vel), 3.0e-2, 0.0,
                 "(A) hot dilute plasma: eta == NRL Spitzer eta_par");
  test.CheckNear(h_out(0), h_raw(0), 1.0e-14, 0.0,
                 "(A) the bridge is inactive in hot dilute plasma");

  // (C) Lee-More saturation at the shocked-liner state.
  double n_i_liner = 1.0*u_rho*1.0e3/m_i_kg;
  double eta_lm = LeeMoreEtaOhm(n_i_liner, 3.0, 1.0);
  test.CheckNear(h_out(1), OhmToCode(eta_lm, u_len, u_vel), 1.0e-10, 0.0,
                 "(C) liner eta == Lee-More alpha0 m_e v_e/(n_e e^2 R0)");
  test.CheckTrue(eta_lm > 5.0e-7 && eta_lm < 5.0e-6,
                 "(C) bridged liner eta in the ~1e-6 Ohm m warm-dense-Al band");
  test.CheckTrue(h_raw(1) >= 1.0e2*h_out(1),
                 "(C) bridge lowers the cold-dense eta >= 1e2 x below raw Spitzer");

  // (D) solid branch + cold-solid / corona contrast.
  double eta_bg = 1.09e-7*0.03/0.0804;
  test.CheckNear(h_out(2), OhmToCode(eta_bg, u_len, u_vel), 1.0e-10, 0.0,
                 "(D) solid eta == Bloch-Grueneisen eta_melt*T/T_melt");
  test.CheckTrue(h_out(3) >= 1.0e2*h_out(2),
                 "(D) hot corona >= 1e2 x more diffusive than the cold solid liner");

  // (H) #277 opt-in Z-dependent alpha0(Z): hot dilute Spitzer scales by
  //     alpha0(Z)/alpha0(1) (Braginskii Table 2: 0.3965/0.5129 at Z = 3); the solid
  //     branch still returns the measured eta_melt*T/T_melt (alpha0 cancels in it).
  {
    resistivity::LocalEtaParams lp_z = lp_d;
    lp_z.var.alpha0_z = true;
    h_z(0) = 3.0;
    auto h_z1 = eval(lp_d);
    auto h_zz = eval(lp_z);
    test.CheckNear(h_zz(0), h_z1(0)*0.3965/0.5129, 1.0e-4, 0.0,
                   "(H) alpha0_z: hot dilute eta(Z=3) == Z=1 eta x 0.3965/0.5129");
    test.CheckNear(h_zz(2), h_z1(2), 1.0e-12, 0.0,
                   "(H) alpha0_z leaves the solid-branch eta_melt*T/T_melt unchanged");
    test.CheckNear(h_zz(1), h_z1(1), 1.0e-12, 0.0,
                   "(H) alpha0_z leaves the Lee-More saturated liner eta unchanged");
    h_z(0) = 6.65;
  }

  // (E) vacuum floor.
  resistivity::LocalEtaParams lp_v = base;
  lp_v.var.rho_floor = 1.0e-6;
  lp_v.var.eta_vac = OhmToCode(1.0e-3, u_len, u_vel);
  h_rho(4) = 1.0e-8; h_te(4) = 10.0; h_z(4) = 1.0;
  auto h_vac = eval(lp_v);
  test.CheckNear(h_vac(4), lp_v.var.eta_vac, 1.0e-14, 0.0,
                 "(E) rho < rho_floor takes the vacuum diffusivity");
  test.CheckNear(h_vac(1), h_out(1), 1.0e-14, 0.0,
                 "(E) the vacuum floor leaves dense cells untouched");

  // ---- grid batteries: fill u0 through the package's own code-scaled EOS closure ----
  auto &indcs = pmy_mesh_->mb_indcs;
  const int ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng;
  const int n2 = (indcs.nx2 > 1) ? indcs.nx2 + 2*ng : 1;
  const int n3 = (indcs.nx3 > 1) ? indcs.nx3 + 2*ng : 1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto u0 = pmhd->u0;
  auto fill = [&](Real rho_l, Real te_l, Real rho_r, Real te_r) {
    FillTwoZone(u0, eos, eidx, rho_l, te_l, rho_r, te_r);
  };

  // (B) uniform-state equivalence with the SI-calibrated constant (and again with the
  //     #277 alpha0(Z) option on in both: resb_eta_alpha0_z follows si_calib_alpha0_z).
  for (int ia = 0; ia < 2; ++ia) {
    const Real z_ref = pin->GetReal("mhd", "si_calib_zbar");
    const Real lnl_ref = pin->GetReal("mhd", "si_calib_lnlam");
    op_si_calib::OperatorReferenceState s;
    s.t_e_ev = 100.0; s.z_bar = z_ref; s.ln_lambda = lnl_ref; s.m_i_kg = m_i_kg;
    s.n_e_m3 = z_ref*(u_rho*1.0e3)/m_i_kg; s.rho_gcc = u_rho;
    s.kappa_planck_cm2g = 1.0; s.kappa_ross_cm2g = 1.0;
    s.alpha0_z = (ia == 1);
    Real eta_const = op_si_calib::CalibrateSiOperators(u_len, u_rho, u_vel, s).resb_eta;
    fill(1.0, 100.0, 1.0, 100.0);
    resistivity::LocalEtaParams lp_b = base;
    lp_b.zbar_fixed = z_ref;
    lp_b.var.ln_lambda = lnl_ref;
    lp_b.var.alpha0_z = (ia == 1);
    DvceArray4D<Real> eta_b("eta_b", nmb1+1, n3, n2, n1);
    resistivity::RefreshResbEtaField(u0, eidx, eos, lp_b, nmb1+1, eta_b);
    auto h_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), eta_b);
    Real maxrel = 0.0;
    for (int k = 0; k < n3; ++k) for (int j = 0; j < n2; ++j)
      for (int i = 0; i < n1; ++i) {
      maxrel = std::fmax(maxrel, std::fabs(h_b(0, k, j, i)/eta_const - 1.0));
    }
    test.CheckTrue(maxrel < 1.0e-6,
                   "(B) uniform reference state reproduces the calibrated constant "
                   + std::string(ia ? "with alpha0(Z) " : "")
                   + "(max rel dev " + std::to_string(maxrel) + ")");
  }

  // (F) wiring through the production member path.
  test.CheckTrue(pmhd->resb_eta_local, "(F) resb_eta_local knob parsed true");
  // #277: the wrapper's second run sets si_calib_alpha0_z=true (and expect_alpha0_z);
  // resb_eta_alpha0_z must follow it.
  const bool expect_a0 = pin->GetOrAddBoolean("problem", "expect_alpha0_z", false);
  test.CheckTrue(pmhd->resb_eta_params.var.alpha0_z == expect_a0,
                 "(F) resb_eta_alpha0_z read from the deck (default si_calib_alpha0_z)");
  test.CheckTrue(pmhd->presb_op->VariableEta(),
                 "(F) local eta turns on the variable-eta operator mode");
  {
    fill(1.0, 2.0, 1.0e-4, 50.0);   // liner | corona two-zone state, ghosts included
    pmhd->RefreshResbEtaLocal();
    auto lp = pmhd->resb_eta_params;
    DvceArray4D<Real> eta_x("eta_x", nmb1+1, n3, n2, n1);
    par_for("oracle", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real rho = u0(m, IDN, k, j, i);
      Real te = eos.Te(rho, u0(m, eidx, k, j, i)/rho);
      Real z = Kokkos::fmax(eos.Zbar(rho, te), lp.zbar_min);
      eta_x(m, k, j, i) = resistivity::LocalMagneticDiffusivity(lp, rho, te, z);
    });
    auto h_e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->eta_resb);
    auto h_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), eta_x);
    bool all_ok = true;
    for (int k = 0; k < n3; ++k) for (int j = 0; j < n2; ++j)
      for (int i = 0; i < n1; ++i) {
      Real a = h_e(0, k, j, i), b = h_x(0, k, j, i);
      if (!(std::fabs(a - b) <= 1.0e-13*std::fabs(b)) || !(b > 0.0)) { all_ok = false; }
    }
    test.CheckTrue(all_ok, "(F) RefreshResbEtaLocal fills eta_resb (ghosts included) "
                           "with eta(rho, Te, max(Zbar, zmin))");
    test.CheckTrue(h_e(0, 0, 0, 0) != h_e(0, 0, 0, n1-1),
                   "(F) refreshed eta varies cell to cell (not a constant fill)");
  }

  // (G) harmonic face mean: exact steady two-layer profile has M(B) = 0 at the interface.
  {
    auto eta = pmhd->eta_resb;
    auto bphi = pmhd->bphi;
    auto size = pmbp->pmb->mb_size;
    const int is = indcs.is;
    const int imid = is + indcs.nx1/2;   // interface on the face at i = imid
    const Real eta1 = 1.0, eta2 = 40.0, s1 = 1.0, s2 = eta1*s1/eta2;
    par_for("two_layer", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real x0 = size.d_view(m).x1min + (imid - is)*size.d_view(m).dx1;   // interface
      Real x = size.d_view(m).x1min + (i - is + 0.5)*size.d_view(m).dx1;
      eta(m, k, j, i) = (i < imid) ? eta1 : eta2;
      bphi(m, 0, k, j, i) = (i < imid) ? s1*(x - x0) : s2*(x - x0);
    });
    DvceArray5D<Real> rhs("rhs", nmb1+1, 1, n3, n2, n1);
    const Real dx = size.h_view(0).dx1;
    const Real scale = eta1*s1/dx;
    const int jm = indcs.js, km = indcs.ks;
    auto run = [&](bool harm) {
      pmhd->presb_op->EnableVariableEta(harm);
      pmhd->presb_op->OperatorAction(bphi, rhs);
      auto h_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs);
      return std::fmax(std::fabs(h_r(0, 0, km, jm, imid-1)),
                       std::fabs(h_r(0, 0, km, jm, imid)))/scale;
    };
    Real res_h = run(true);
    Real res_a = run(false);
    pmhd->presb_op->EnableVariableEta(true);
    test.CheckTrue(res_h < 1.0e-12, "(G) harmonic face mean: exact two-layer steady "
                   "state, |M(B)| at interface = " + std::to_string(res_h));
    test.CheckTrue(res_a > 1.0e-2, "(G) arithmetic face mean violates it (RED for the "
                   "old mean), |M(B)| = " + std::to_string(res_a));
  }

  test.Finish();
}
