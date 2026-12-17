//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file braginskii_transport_test.cpp
//  \brief Unit test: the magnetized Braginskii transport coefficients
//  (diffusion/braginskii_transport.hpp) evaluated on the device reproduce the Braginskii
//  reference values and the correct unmagnetized / strongly-magnetized limits, and the
//  Bohm-like anomalous term + vacuum-resistivity floor activate as specified (issue [5],
//  ADR-0003/0006).
//
// Built/run by
//   cmake -D PROBLEM=unit_tests/braginskii_transport_test -B build_unit
//   (cd build_unit/src && make) && ./build_unit/src/athena \
//       -i inputs/unit_tests/braginskii_transport_test.athinput
// Auto-run by tst/test_suite/unit_tests/test_unit_braginskii_transport_cpu.py.

#include <cmath>     // std::log, std::sqrt, std::pow
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "diffusion/braginskii_transport.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace bt = braginskii;

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Braginskii transport-coefficient unit test.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("braginskii_transport_test");

  // Reference dense-plasma state (SI): n_e = 1e26 m^-3 (1e20 cm^-3), T = 100 eV, Z = 1,
  // ln(Lambda) = 5, hydrogenic ions (m_i = m_p), B = 100 T for the gyro/Bohm checks.
  const Real n_e   = 1.0e26;
  const Real Zbar  = 1.0;
  const Real lnL   = 5.0;
  const Real T_eV  = 100.0;
  const Real T_K   = T_eV * bt::kElectronVolt / bt::kBoltzmann;   // 100 eV in Kelvin
  const Real m_i   = bt::kProtonMass;
  const Real b_mag = 100.0;
  // Vacuum-floor parameters.
  const Real rho_floor = 1.0e-3, eta_vac = 1.0e10, eta_in = 5.0;
  // Cold state for the Coulomb-log floor branch (1 eV).
  const Real T_cold_K = 1.0 * bt::kElectronVolt / bt::kBoltzmann;

  enum {
    ITAU_E=0, ITAU_I, IKPAR_E, IKPERP_E0, IKPERP_E100, IKPERP_E200, IKPAR_I, IKPERP_I0,
    IETA_PAR, IETA_PERP0, IETA_PERP1000, IBASE_E, IBASE_I, IETA0, IBOHM_D, IBOHM_NU,
    IOMEGA_CE, IMAGDIFF, IFLOOR_BELOW, IFLOOR_ABOVE, ICLOG_HOT, ICLOG_COLD, NVAL
  };
  DvceArray1D<Real> d_vals("brag_vals", NVAL);
  auto h_vals = Kokkos::create_mirror_view(d_vals);

  // Evaluate every coefficient inside a real device kernel and copy results to the host.
  par_for("brag_fill", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
    Real tau_e = bt::ElectronCollisionTime(n_e, T_K, Zbar, lnL);
    Real tau_i = bt::IonCollisionTime(n_e, T_K, Zbar, m_i, lnL);
    d_vals(ITAU_E) = tau_e;
    d_vals(ITAU_I) = tau_i;

    d_vals(IKPAR_E)     = bt::ConductivityParElectron(n_e, T_K, tau_e);
    d_vals(IKPERP_E0)   = bt::ConductivityPerpElectron(n_e, T_K, tau_e, 0.0);
    d_vals(IKPERP_E100) = bt::ConductivityPerpElectron(n_e, T_K, tau_e, 100.0);
    d_vals(IKPERP_E200) = bt::ConductivityPerpElectron(n_e, T_K, tau_e, 200.0);
    d_vals(IKPAR_I)     = bt::ConductivityParIon(n_e, T_K, tau_i, m_i);
    d_vals(IKPERP_I0)   = bt::ConductivityPerpIon(n_e, T_K, tau_i, m_i, 0.0);

    d_vals(IETA_PAR)      = bt::ResistivityParElectron(n_e, tau_e);
    d_vals(IETA_PERP0)    = bt::ResistivityPerpElectron(n_e, tau_e, 0.0);
    d_vals(IETA_PERP1000) = bt::ResistivityPerpElectron(n_e, tau_e, 1000.0);

    // Base scales for the dimensionless-coefficient checks.
    d_vals(IBASE_E) = n_e * SQR(bt::kBoltzmann) * T_K * tau_e / bt::kElectronMass;
    d_vals(IBASE_I) = n_e * SQR(bt::kBoltzmann) * T_K * tau_i / m_i;
    d_vals(IETA0)   = bt::kElectronMass / (n_e * SQR(bt::kElementaryCharge) * tau_e);

    Real omega_ce = bt::ElectronGyroFrequency(b_mag);
    d_vals(IBOHM_D)   = bt::BohmDiffusivity(T_K, b_mag);
    d_vals(IBOHM_NU)  = bt::BohmCollisionFrequency(omega_ce);
    d_vals(IOMEGA_CE) = omega_ce;
    d_vals(IMAGDIFF)  = bt::MagneticDiffusivity(d_vals(IETA_PAR));

    d_vals(IFLOOR_BELOW) = bt::ApplyVacuumResistivityFloor(eta_in, 0.999*rho_floor,
                                                           rho_floor, eta_vac);
    d_vals(IFLOOR_ABOVE) = bt::ApplyVacuumResistivityFloor(eta_in, 1.001*rho_floor,
                                                           rho_floor, eta_vac);
    d_vals(ICLOG_HOT)  = bt::CoulombLog(n_e, T_K, Zbar);
    d_vals(ICLOG_COLD) = bt::CoulombLog(n_e, T_cold_K, Zbar);
  });
  Kokkos::deep_copy(h_vals, d_vals);

  // (1) Collision times vs the NRL practical Braginskii values:
  //     tau_e = 3.44e5 T[eV]^1.5/(n_e[cm^-3] Z lnL), tau_i = 2.09e7 T^1.5 sqrt(mu)/(...).
  Real n_e_cm3 = n_e * 1.0e-6;
  Real tau_e_ref = 3.44e5 * std::pow(T_eV, 1.5) / (n_e_cm3 * Zbar * lnL);
  Real mu = m_i / bt::kProtonMass;
  Real tau_i_ref = 2.09e7 * std::pow(T_eV, 1.5) * std::sqrt(mu) /
                   (n_e_cm3 * std::pow(Zbar, 4.0) * lnL);
  test.CheckNear(h_vals(ITAU_E), tau_e_ref, 2.0e-2, 0.0, "tau_e == NRL Braginskii value");
  test.CheckNear(h_vals(ITAU_I), tau_i_ref, 2.0e-2, 0.0, "tau_i == NRL Braginskii value");

  // (2) Parallel coefficients equal the Braginskii Z=1 dimensionless constants * base.
  test.CheckNear(h_vals(IKPAR_E), 3.1616*h_vals(IBASE_E), 1.0e-10, 0.0,
                 "kappa_par_e == gamma0_e (3.1616) * base");
  test.CheckNear(h_vals(IKPAR_I), 3.906*h_vals(IBASE_I), 1.0e-10, 0.0,
                 "kappa_par_i == gamma0_i (3.906) * base");
  test.CheckNear(h_vals(IETA_PAR), 0.5129*h_vals(IETA0), 1.0e-10, 0.0,
                 "eta_par == alpha0 (0.5129) * eta0");

  // (3) Parallel resistivity vs the practical Spitzer value 0.51*1.03e-4 Z lnL/T[eV]^1.5.
  Real eta_par_ref = 0.5129 * 1.03e-4 * Zbar * lnL / std::pow(T_eV, 1.5);
  test.CheckNear(h_vals(IETA_PAR), eta_par_ref, 2.0e-2, 0.0,
                 "eta_par == Spitzer parallel resistivity");

  // (4) Unmagnetized limit (x->0): the perpendicular fit reduces to the parallel value.
  //     The agreement is to ~2.5e-4, not machine precision, because the published
  //     Braginskii parallel constant (e.g. gamma0_e=3.1616) and the perpendicular fit's
  //     x->0 limit (gamma0'_e/delta0_e = 11.92/3.7703 = 3.16155) are rounded apart.
  test.CheckNear(h_vals(IKPERP_E0), h_vals(IKPAR_E), 1.0e-3, 0.0,
                 "kappa_perp_e(x=0) -> kappa_par_e");
  test.CheckNear(h_vals(IKPERP_I0), h_vals(IKPAR_I), 1.0e-3, 0.0,
                 "kappa_perp_i(x=0) -> kappa_par_i");
  test.CheckNear(h_vals(IETA_PERP0), h_vals(IETA_PAR), 1.0e-3, 0.0,
                 "eta_perp(x=0) -> eta_par");

  // (5) Strongly-magnetized conduction: kappa_par/kappa_perp ~ x^2, so doubling x
  //     (100->200) quadruples the ratio; and kappa_perp << kappa_par.
  Real ratio100 = h_vals(IKPAR_E)/h_vals(IKPERP_E100);
  Real ratio200 = h_vals(IKPAR_E)/h_vals(IKPERP_E200);
  test.CheckNear(ratio200/ratio100, 4.0, 1.0e-2, 0.0,
                 "kappa_par/kappa_perp scales as (omega_c tau)^2");
  test.CheckTrue(h_vals(IKPERP_E100) < 1.0e-2*h_vals(IKPAR_E),
                 "kappa_perp_e strongly suppressed at x=100");

  // (6) Strongly-magnetized resistivity: eta_perp -> eta0, so eta_perp/eta_par->1/alpha0.
  test.CheckNear(h_vals(IETA_PERP1000)/h_vals(IETA_PAR), 1.0/0.5129, 5.0e-3, 0.0,
                 "eta_perp/eta_par -> 1/alpha0 (~1.95) at large x");

  // (7) Magnetic diffusivity is the electrical resistivity divided by mu0.
  test.CheckNear(h_vals(IMAGDIFF), h_vals(IETA_PAR)/bt::kVacuumMu0, 1.0e-12, 0.0,
                 "MagneticDiffusivity == eta/mu0");

  // (8) Bohm-like anomalous term: D = (1/16) k_B T/(e B), nu = omega_ce/16.
  Real bohm_d_ref = bt::kBoltzmann*T_K/(16.0*bt::kElementaryCharge*b_mag);
  test.CheckNear(h_vals(IBOHM_D), bohm_d_ref, 1.0e-12, 0.0,
                 "BohmDiffusivity == k_B T/(16 e B)");
  test.CheckNear(h_vals(IBOHM_NU), h_vals(IOMEGA_CE)/16.0, 1.0e-12, 0.0,
                 "BohmCollisionFrequency == omega_ce/16");

  // (9) Vacuum-resistivity floor activates below rho_floor and is inert above it.
  test.CheckNear(h_vals(IFLOOR_BELOW), eta_vac, 0.0, 0.0,
                 "vacuum floor: rho<rho_floor -> eta_vac");
  test.CheckNear(h_vals(IFLOOR_ABOVE), eta_in, 0.0, 0.0,
                 "vacuum floor: rho>rho_floor -> classical eta");

  // (10) Coulomb log: NRL high-T branch value, and the >=1 floor in the cold/dense limit.
  Real clog_ref = 24.0 - std::log(std::sqrt(n_e_cm3) / T_eV);
  test.CheckNear(h_vals(ICLOG_HOT), clog_ref, 1.0e-2, 0.0,
                 "CoulombLog matches NRL high-T branch");
  test.CheckNear(h_vals(ICLOG_COLD), 1.0, 1.0e-12, 0.0,
                 "CoulombLog floored at 1 in cold/dense limit");

  // (11) #277/#329: Z-dependent parallel resistivity coefficient alpha0(Z).
  //      Oracle 1: Braginskii (1965) Table II with the two entries Hunana et al. (2022,
  //      ApJS 260, 26, Sec. 3.3 after Eq. 60) identify as misprints
  //      corrected (Z = 2: 0.4408 -> 0.4309, Z = 3: 0.3965 -> 0.3954; Z = 4 is 0.3751
  //      there, printed 0.3752), typed here.  Tolerance: 1.5 units of the last digit, as
  //      in (12).
  //      Oracle 2 (independent of Braginskii's table): the exact Spitzer & Haerm (1953,
  //      Phys. Rev. 89, 977) parallel resistivity, alpha0_SH(Z) = (3 pi/32)/gamma_E(Z)
  //      with gamma_E = 0.5816, 0.6833, 0.7849, 0.9225 at Z = 1, 2, 4, 16 (also in
  //      Spitzer 1962, Physics of Fully Ionized Gases, ch. 5).  Braginskii's two-
  //      polynomial expansion is least accurate at Z = 1, where electron-electron
  //      collisions matter most (1.27 % here; 0.04 %, 0.03 %, 0.008 % at Z = 2, 4, 16;
  //      0.13 % at Z = inf, where it gives 0.2949 vs 3 pi/32 = 0.2945).  The gate is
  //      that at Z = 2, 4, 16 the error is no larger than the expansion's own Z = 1
  //      error (computed below, not typed): a loose bound that the misprinted 0.4408
  //      (2.3 % off at Z = 2) fails.  Z = 3 has no Spitzer-Haerm value; it is covered by
  //      Oracle 1.
  {
    const double zs[]  = {0.5, 1.0, 2.0, 3.0, 4.0, 1.0e8, 6.65, 1.5, 2.5, 3.5, 13.0,
                          16.0};
    const double tab[] = {0.5129, 0.5129, 0.4309, 0.3954, 0.3751, 0.2949};
    constexpr int NZ = 12;
    DvceArray1D<Real> d_a("alpha0z", NZ + 2);
    auto h_a = Kokkos::create_mirror_view(d_a);
    DvceArray1D<Real> d_z("zs", NZ);
    auto h_z = Kokkos::create_mirror_view(d_z);
    for (int n = 0; n < NZ; ++n) { h_z(n) = zs[n]; }
    Kokkos::deep_copy(d_z, h_z);
    par_for("alpha0z_fill", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      for (int n = 0; n < NZ; ++n) { d_a(n) = bt::Alpha0Electron(d_z(n)); }
      Real tau_e = bt::ElectronCollisionTime(n_e, T_K, 3.0, lnL);
      d_a(NZ)     = bt::ResistivityParElectronZ(n_e, tau_e, 3.0);
      d_a(NZ + 1) = bt::kElectronMass/(n_e*SQR(bt::kElementaryCharge)*tau_e);
    });
    Kokkos::deep_copy(h_a, d_a);
    for (int n = 0; n < 6; ++n) {
      test.CheckNear(h_a(n), tab[n], 0.0, 1.5e-4,
                     "alpha0(Z=" + std::to_string(zs[n]) + ") == Braginskii Table II "
                     "(Hunana et al. 2022 corrected)");
    }
    test.CheckTrue(h_a(6) > tab[5] && h_a(6) < tab[4],
                   "alpha0(Z=6.65) lies between the Z=4 and Z=inf values");
    test.CheckTrue(h_a(7) < tab[1] && h_a(7) > tab[2] && h_a(8) < tab[2] &&
                   h_a(8) > tab[3] && h_a(9) < tab[3] && h_a(9) > tab[4] &&
                   h_a(10) < h_a(6) && h_a(11) < h_a(10),
                   "alpha0(Z) strictly decreasing between the tabulated charges");
    test.CheckNear(h_a(NZ), 0.3954*h_a(NZ + 1), 0.0, 1.5e-4*h_a(NZ + 1),
                   "ResistivityParElectronZ(Z=3) == 0.3954 * eta0");
    // Spitzer-Haerm: indices into zs of Z = 1, 2, 4, 16
    const double l0 = 3.0*bt::kPi/32.0;   // Lorentz-gas alpha0
    const int    iz[4] = {1, 2, 4, 11};
    const double gE[4] = {0.5816, 0.6833, 0.7849, 0.9225};
    const double err1 = std::fabs(h_a(1)/(l0/gE[0]) - 1.0);
    std::cout << "### #329 alpha0 vs Spitzer-Haerm: Z=1 err " << err1;
    for (int k = 1; k < 4; ++k) {
      const double e = std::fabs(h_a(iz[k])/(l0/gE[k]) - 1.0);
      std::cout << ", Z=" << zs[iz[k]] << " err " << e;
      test.CheckTrue(e <= err1, "alpha0(Z=" + std::to_string(zs[iz[k]]) + ") within the "
                     "Z=1 error of the exact Spitzer-Haerm value");
    }
    std::cout << std::endl;
  }

  // (11b) #328: the default (Z = 1) perpendicular resistivity at moderate and strong
  //      magnetization.  Oracle: Braginskii (1965) Table II, Z = 1 column, typed here:
  //      alpha1' = 6.416, alpha0' = 1.837, delta1 = 14.79, delta0 = 3.7703 (Hunana et
  //      al. 2022 Eq. 58 re-derive alpha1' = 6.4157).  The old default (alpha1' = 0.7796,
  //      Braginskii's alpha0'') was 1.50x high at x = 1.  Tolerance 1e-12: the code
  //      and the oracle are the same four numbers; rounding is not involved.  The
  //      strong-field asymptote (1 - eta_perp/eta0) x^2 -> alpha1' is checked to 1e-3
  //      (the O(1/x^2) correction at x = 1e3 is delta1/x^2 ~ 1.5e-5).
  {
    const double xs[3] = {0.3, 1.0, 2.0};
    DvceArray1D<Real> d_p("perp328", 5);
    auto h_p = Kokkos::create_mirror_view(d_p);
    par_for("perp328_fill", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      Real tau_e = bt::ElectronCollisionTime(n_e, T_K, Zbar, lnL);
      Real eta0 = bt::kElectronMass/(n_e*SQR(bt::kElementaryCharge)*tau_e);
      d_p(0) = bt::ResistivityPerpElectron(n_e, tau_e, 0.3)/eta0;
      d_p(1) = bt::ResistivityPerpElectron(n_e, tau_e, 1.0)/eta0;
      d_p(2) = bt::ResistivityPerpElectron(n_e, tau_e, 2.0)/eta0;
      const Real xb = 1.0e3;
      d_p(3) = (1.0 - bt::ResistivityCoeffPerpElectron(xb))*xb*xb;
      d_p(4) = bt::ResistivityCoeffPerpElectronZ(1.0, 1.0);
    });
    Kokkos::deep_copy(h_p, d_p);
    for (int k = 0; k < 3; ++k) {
      const double x2 = xs[k]*xs[k];
      const double expect = 1.0 - (6.416*x2 + 1.837)/(x2*x2 + 14.79*x2 + 3.7703);
      test.CheckNear(h_p(k), expect, 1.0e-12, 0.0,
                     "default eta_perp/eta0 at x=" + std::to_string(xs[k]) +
                     " == Braginskii Table II Z=1 fit");
    }
    test.CheckNear(h_p(3), 6.416, 1.0e-3, 0.0,
                   "default (1 - eta_perp/eta0) x^2 -> alpha1' = 6.416 (strong field)");
    // the default and the opt-in Z form agree at Z = 1 to the printed rounding of
    // Table II (the closed forms give 6.41568, 1.83661, 14.7898, 3.77017)
    test.CheckNear(h_p(1), h_p(4), 2.0e-4, 0.0,
                   "default eta_perp(x=1) == ResistivityCoeffPerpElectronZ(x=1, Z=1)");
  }

  // (12) #311: Z-dependent electron conduction + perpendicular coefficients.  Oracle:
  //      Braginskii (1965) Table II as printed (columns Z = 1, 2, 3, 4, inf), typed here
  //      independently of the closed forms in the source; Hunana et al. (2022, Tables
  //      I3/I5 and Sec. 3.3) re-derived the table and confirm these rows.  Tolerance:
  //      1.5 units in the last printed digit of each entry (Braginskii's own rounding
  //      is up to 1.3 units: delta0(Z=1) is printed 3.7703, the closed form gives
  //      3.77017).  Z = inf is evaluated at Z = 1e6 (corrections are O(1/Z)).  The
  //      printed alpha0 at Z = 2, 3 (0.4408, 0.3965) contradict the same table's
  //      1 - alpha0'/delta0 (0.4309, 0.3954) and are misprints (Hunana et al. 2022,
  //      Sec. 3.3); the closed-form alpha0 is checked against the latter (#329).
  {
    constexpr int NT = 5;
    const double zs[NT]    = {1.0, 2.0, 3.0, 4.0, 1.0e6};
    const double g0[NT]    = {3.1616, 4.890, 6.064, 6.920, 12.471};
    const double g1p[NT]   = {4.664, 3.957, 3.721, 3.604, 3.25};
    const double g0p[NT]   = {11.92, 5.118, 3.525, 2.841, 1.20};
    const double d0[NT]    = {3.7703, 1.0465, 0.5814, 0.4106, 0.0961};
    const double d1[NT]    = {14.79, 10.80, 9.618, 9.055, 7.482};
    const double a1p[NT]   = {6.416, 5.523, 5.226, 5.077, 4.63};
    const double a0p[NT]   = {1.837, 0.5956, 0.3515, 0.2566, 0.0678};
    // last printed digit of each entry (the tolerance unit)
    const double u_g0[NT]  = {1e-4, 1e-3, 1e-3, 1e-3, 1e-3};
    const double u_g1p[NT] = {1e-3, 1e-3, 1e-3, 1e-3, 1e-2};
    const double u_g0p[NT] = {1e-2, 1e-3, 1e-3, 1e-3, 1e-2};
    const double u_d0[NT]  = {1e-4, 1e-4, 1e-4, 1e-4, 1e-4};
    const double u_d1[NT]  = {1e-2, 1e-2, 1e-3, 1e-3, 1e-3};
    const double u_a1p[NT] = {1e-3, 1e-3, 1e-3, 1e-3, 1e-2};
    const double u_a0p[NT] = {1e-3, 1e-4, 1e-4, 1e-4, 1e-4};
    // per Z: gamma0, gamma1p, gamma0p, delta0, delta1, alpha1p, alpha0p, and the
    // perpendicular multipliers at x = 0 (conduction, resistivity) and x = 1e4
    // (conduction*x^2, (1 - resistivity)*x^2: the strong-field asymptotes gamma1p,
    // alpha1p), the Z-function parallel kappa / Z=1 kappa at a fixed tau
    constexpr int NQ = 14;
    DvceArray1D<Real> d_q("brag_z", NT*NQ);
    auto h_q = Kokkos::create_mirror_view(d_q);
    DvceArray1D<Real> d_z("zs_t", NT);
    auto h_z = Kokkos::create_mirror_view(d_z);
    for (int n = 0; n < NT; ++n) { h_z(n) = zs[n]; }
    Kokkos::deep_copy(d_z, h_z);
    par_for("bragz_fill", DevExeSpace(), 0, NT-1, KOKKOS_LAMBDA(const int n) {
      const Real z = d_z(n);
      const bt::ElectronCoeffs c = bt::ElectronCoefficientsZ(z);
      const Real xb = 1.0e4;
      d_q(NQ*n + 0) = c.gamma0;
      d_q(NQ*n + 1) = c.gamma1p;
      d_q(NQ*n + 2) = c.gamma0p;
      d_q(NQ*n + 3) = c.delta0;
      d_q(NQ*n + 4) = c.delta1;
      d_q(NQ*n + 5) = c.alpha1p;
      d_q(NQ*n + 6) = bt::ConductionCoeffPerpElectronZ(0.0, z);
      d_q(NQ*n + 7) = bt::ResistivityCoeffPerpElectronZ(0.0, z);
      d_q(NQ*n + 8) = bt::ConductionCoeffPerpElectronZ(xb, z)*xb*xb;
      d_q(NQ*n + 9) = (1.0 - bt::ResistivityCoeffPerpElectronZ(xb, z))*xb*xb;
      Real tau_e = bt::ElectronCollisionTime(n_e, T_K, z, lnL);
      d_q(NQ*n + 10) = bt::ConductivityParElectronZ(n_e, T_K, tau_e, z)
                       / bt::ConductivityParElectron(n_e, T_K, tau_e);
      Real x_e = 2.0;
      d_q(NQ*n + 11) = bt::ResistivityPerpElectronZ(n_e, tau_e, x_e, z)
                       / (bt::kElectronMass/(n_e*SQR(bt::kElementaryCharge)*tau_e));
      d_q(NQ*n + 12) = c.alpha0p;
      d_q(NQ*n + 13) = c.alpha0;
    });
    Kokkos::deep_copy(h_q, d_q);
    auto rel = [](double a, double b) { return std::fabs(a/b - 1.0); };
    const double tol = 1.5e-3;   // relative, for the derived ratios below
    const double ulp = 1.5;      // units of the last printed digit, for Table II entries
    double worst = 0.0;
    for (int n = 0; n < NT; ++n) {
      const std::string zl = (n < 4) ? std::to_string(n + 1) : std::string("inf");
      const Real *q = &h_q(NQ*n);
      worst = std::fmax(worst, std::fmax(rel(q[0], g0[n]), rel(q[1], g1p[n])));
      test.CheckNear(q[0], g0[n], 0.0, ulp*u_g0[n], "gamma0(Z=" + zl + ") == Table II");
      test.CheckNear(q[1], g1p[n], 0.0, ulp*u_g1p[n],
                     "gamma1'(Z=" + zl + ") == Table II");
      test.CheckNear(q[2], g0p[n], 0.0, ulp*u_g0p[n],
                     "gamma0'(Z=" + zl + ") == Table II");
      test.CheckNear(q[3], d0[n], 0.0, ulp*u_d0[n], "delta0(Z=" + zl + ") == Table II");
      test.CheckNear(q[4], d1[n], 0.0, ulp*u_d1[n], "delta1(Z=" + zl + ") == Table II");
      test.CheckNear(q[5], a1p[n], 0.0, ulp*u_a1p[n],
                     "alpha1'(Z=" + zl + ") == Table II");
      test.CheckNear(q[12], a0p[n], 0.0, ulp*u_a0p[n],
                     "alpha0'(Z=" + zl + ") == Table II");
      // tolerance: the rounding of the two printed entries carried through the ratio
      const double tol_a0 = ulp*(u_a0p[n] + a0p[n]*u_d0[n]/d0[n])/d0[n];
      test.CheckNear(q[13], 1.0 - a0p[n]/d0[n], 0.0, tol_a0,
                     "closed-form alpha0(Z=" + zl + ") == 1 - alpha0'/delta0 (Table II)");
      // identities: the perpendicular multipliers reduce to the parallel ones at x = 0
      test.CheckNear(q[6], q[0], 1.0e-12, 0.0,
                     "kappa_perp,e(x=0) == kappa_par,e at Z=" + zl);
      const double a0z = (n == 0) ? 0.5129 : (n == 1) ? 0.4309 : (n == 2) ? 0.3954
                       : (n == 3) ? 0.3751 : 0.2949;   // Table II, corrected (#329)
      test.CheckNear(q[7], a0z, 0.0, 1.5e-4,
                     "eta_perp(x=0)/eta0 == alpha0(Z) (corrected Table II) at Z=" + zl);
      test.CheckNear(q[7], q[13], 1.0e-12, 0.0,
                     "eta_perp(x=0)/eta0 == closed-form alpha0(Z) (parallel) at Z=" + zl);
      // strong-field asymptotes: kappa_perp ~ gamma1'/x^2, eta_perp ~ (1 - alpha1'/x^2)
      test.CheckNear(q[8], g1p[n], 2.0e-3, 0.0,
                     "kappa_perp,e x^2 -> gamma1' (strong field) at Z=" + zl);
      test.CheckNear(q[9], a1p[n], 2.0e-3, 0.0,
                     "(1 - eta_perp/eta0) x^2 -> alpha1' (strong field) at Z=" + zl);
      // the wrappers: parallel kappa scales by gamma0(Z)/gamma0(1) at fixed tau
      test.CheckNear(q[10], g0[n]/3.1616, tol, 0.0,
                     "ConductivityParElectronZ/ConductivityParElectron == "
                     "gamma0(Z)/3.1616 at Z=" + zl);
      // eta_perp/eta0 at x = 2 from the typed Table II rows (printed-digit rounding of
      // the four entries carried through the fit is < 1e-4 here)
      const double x2 = 4.0;
      const double den = x2*x2 + d1[n]*x2 + d0[n];
      const double expect = 1.0 - (a1p[n]*x2 + a0p[n])/den;
      test.CheckNear(q[11], expect, 3.0e-4, 0.0,
                     "ResistivityPerpElectronZ(x=2)/eta0 == Table II fit at Z=" + zl);
    }
    std::cout << "### #311 worst rel err vs Table II (gamma0, gamma1') = " << worst
              << std::endl;
    // Z = 1 conduction defaults agree with the closed form (the opt-in at Z = 1 changes
    // only round-off in the conduction coefficients)
    test.CheckNear(h_q(0), bt::kGamma0e, 1.0e-4, 0.0, "gamma0(Z=1) == kGamma0e");
    test.CheckNear(h_q(1), bt::kGamma1pe, 1.0e-4, 0.0, "gamma1'(Z=1) == kGamma1pe");
    test.CheckNear(h_q(2), bt::kGamma0pe, 1.0e-4, 0.0, "gamma0'(Z=1) == kGamma0pe");
    test.CheckNear(h_q(3), bt::kDelta0e, 1.0e-4, 0.0, "delta0(Z=1) == kDelta0e");
    test.CheckNear(h_q(4), bt::kDelta1e, 1.0e-4, 0.0, "delta1(Z=1) == kDelta1e");
  }

  test.Finish();
  return;
}
