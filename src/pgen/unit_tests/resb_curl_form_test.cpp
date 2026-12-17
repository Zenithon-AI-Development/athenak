//========================================================================================
// AthenaK astrophysical fluid dynamics code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resb_curl_form_test.cpp
//! \brief Unit test (#207): the cylindrical resb operator in VARIABLE-eta mode is the
//!  full curl-curl form dB_phi/dt = d_r[ eta (1/r) d_r(r B_phi) ] (Faraday + Ohm,
//!  E_z = eta J_z), correct for ANY eta(r).
//!
//!  The constant-eta form (1/r)d_r(r eta d_r B) - eta B/r^2 equals it only for uniform
//!  eta; with a varying eta it drops (d_r eta) B/r, so a current-free vacuum field
//!  B = c/r (J_z = 0) is wrongly diffused.  Independent oracles (analytic / exact
//!  discrete identities), single radial MeshBlock on [0, 2], cylindrical:
//!   (H1) B = c/r (J_z = 0) with a smooth exp(3r) eta times a 1e3 step: M(B) = 0 to
//!        round-off in variable mode; the constant-eta form is O(1) wrong (RED).
//!   (H2) B = r (uniform J_z = 2) and uniform eta: M(B) = 0 in every cell INCLUDING the
//!        axis cell (the r = 0 face closure J_z(0) = 2 B(r_1)/r_1).
//!   (H3) eta = eta0 r, B = r^2: analytic dB/dt = d_r(eta0 r * 3 r) = 6 eta0 r.
//!   (H4) Discrete energy law: sum_i r_i B_i M_i = -sum_f eta_f r_f J_f^2 (summation by
//!        parts; Ohmic dissipation >= 0) for a compact bump and a 1e3-contrast eta.
//!   (H5) Stability dt: the largest eigenvalue of M (power iteration) times
//!        ExplicitStableDt() is <= 2 (forward-Euler bound) for a 1e3-contrast eta.
//!   (H6) The harmonic face mean propagates a NaN eta; a zero neighbour gives 0.

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "hydro/hydro.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  (void)restart;
  unit_test::UnitTest test("resb_curl_form_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "### resb_curl_form_test needs <hydro> for grid sizing" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, ks = indcs.ks;
  const int N1 = indcs.nx1;
  const Real x1min = pin->GetReal("mesh", "x1min");
  const Real x1max = pin->GetReal("mesh", "x1max");
  const Real dr = (x1max - x1min)/static_cast<Real>(N1);
  auto rc = [&](int i) { return x1min + (static_cast<Real>(i - is) + 0.5)*dr; };
  auto rf = [&](int i) { return x1min + static_cast<Real>(i - is)*dr; };  // left face

  const int n3 = pmbp->phydro->u0.extent_int(2);
  const int n2 = pmbp->phydro->u0.extent_int(3);
  const int n1 = pmbp->phydro->u0.extent_int(4);
  DvceArray5D<Real> bphi("bphi", 1, 1, n3, n2, n1);
  DvceArray5D<Real> rhs("rhs", 1, 1, n3, n2, n1);
  DvceArray4D<Real> eta("eta", 1, n3, n2, n1);
  auto hb = Kokkos::create_mirror(bphi);
  auto he = Kokkos::create_mirror(eta);
  auto hr = Kokkos::create_mirror(rhs);
  ResistiveBphiOperator op(pmbp, nullptr, bphi, eta);
  op.EnableVariableEta(true);

  // set fields from host functions on every cell (ghosts too), apply M, return host rhs
  auto apply = [&](auto bfun, auto efun) {
    for (int k = 0; k < n3; ++k) {
      for (int j = 0; j < n2; ++j) {
        for (int i = 0; i < n1; ++i) {
          hb(0, 0, k, j, i) = bfun(rc(i));
          he(0, k, j, i) = efun(rc(i));
        }
      }
    }
    Kokkos::deep_copy(bphi, hb);
    Kokkos::deep_copy(eta, he);
    op.OperatorAction(bphi, rhs);   // no ApplyBoundary: ghosts keep the analytic field
    Kokkos::deep_copy(hr, rhs);
  };
  auto hf = [](Real a, Real b) { return (a + b > 0.0) ? 2.0*a*b/(a + b) : 0.0; };

  // (H1) current-free 1/r field under a strongly varying eta
  {
    auto bfun = [](Real r) { return 1.0/r; };
    auto efun = [](Real r) { return std::exp(3.0*r)*((r < 1.03) ? 1.0 : 1.0e3); };
    Real res_v = 0.0, res_c = 0.0;
    apply(bfun, efun);
    for (int i = is + 2; i <= ie - 2; ++i) {
      Real r = rc(i), scale = efun(r)/(r*r*r);
      res_v = std::fmax(res_v, std::fabs(hr(0, 0, ks, js, i))/scale);
    }
    op.EnableVariableEta(false);
    apply(bfun, efun);
    for (int i = is + 2; i <= ie - 2; ++i) {
      Real r = rc(i), scale = efun(r)/(r*r*r);
      res_c = std::fmax(res_c, std::fabs(hr(0, 0, ks, js, i))/scale);
    }
    op.EnableVariableEta(true);
    test.CheckTrue(res_v < 1.0e-10, "(H1) variable-eta mode keeps B = c/r (J = 0) fixed, "
                   "max |M B|/(eta B/r^2) = " + std::to_string(res_v));
    test.CheckTrue(res_c > 1.0e-1, "(H1) the constant-eta form does not (RED), max = "
                   + std::to_string(res_c));
  }

  // (H2) uniform current, uniform eta, including the axis cell
  {
    apply([](Real r) { return r; }, [](Real) { return 0.7; });
    Real res = 0.0;
    for (int i = is; i <= ie - 2; ++i) {
      res = std::fmax(res, std::fabs(hr(0, 0, ks, js, i)));
    }
    test.CheckTrue(res < 1.0e-11, "(H2) B = r with uniform eta: M B = 0 incl. axis cell, "
                   "max |M B| = " + std::to_string(res));
  }

  // (H3) analytic variable-eta rate: eta = eta0 r, B = r^2 -> dB/dt = 6 eta0 r
  {
    const Real eta0 = 0.3;
    apply([](Real r) { return r*r; }, [&](Real r) { return eta0*r; });
    Real err = 0.0;
    for (int i = is + 4; i <= ie - 2; ++i) {
      Real ex = 6.0*eta0*rc(i);
      err = std::fmax(err, std::fabs(hr(0, 0, ks, js, i) - ex)/ex);
    }
    test.CheckTrue(err < 1.0e-3, "(H3) eta = eta0 r, B = r^2: M B = 6 eta0 r (Faraday + "
                   "Ohm), max rel err = " + std::to_string(err));
  }

  // (H4) discrete energy law with a compact bump and a 1e3 eta contrast
  {
    auto bfun = [](Real r) {
      Real s = (r - 1.0)/0.3;
      return (std::fabs(s) < 1.0) ? std::pow(1.0 - s*s, 3) : 0.0;
    };
    auto efun = [](Real r) {
      return (r < 0.93) ? 2.0e-3 : 2.0*(1.0 + 0.5*std::sin(7.0*r));
    };
    apply(bfun, efun);
    Real lhs = 0.0, ohm = 0.0;
    for (int i = is; i <= ie; ++i) {
      lhs += rc(i)*hb(0, 0, ks, js, i)*hr(0, 0, ks, js, i);
    }
    for (int i = is + 1; i <= ie; ++i) {   // interior faces (bump vanishes at the ends)
      Real ef = hf(he(0, ks, js, i - 1), he(0, ks, js, i));
      Real jf = (rc(i)*hb(0, 0, ks, js, i) - rc(i - 1)*hb(0, 0, ks, js, i - 1))
              /(rf(i)*dr);
      ohm += ef*rf(i)*jf*jf;
    }
    test.CheckTrue(ohm > 0.0 && std::fabs(lhs + ohm) <= 1.0e-12*ohm,
                   "(H4) sum r B M B = -sum eta_f r_f J_f^2 (Ohmic, <= 0): lhs=" +
                   std::to_string(lhs) + " ohm=" + std::to_string(ohm));
  }

  // (H5) stability dt vs the largest eigenvalue of M (power iteration on -M)
  {
    auto efun = [](Real r) { return (r < 1.0) ? 1.0 : 1.0e3; };
    apply([](Real r) { return std::sin(9.0*r) + 0.1*r; }, efun);
    const Real dt_exp = op.ExplicitStableDt();
    Real lam = 0.0;
    for (int it = 0; it < 3000; ++it) {
      op.ApplyBoundary(bphi);
      op.OperatorAction(bphi, rhs);
      Kokkos::deep_copy(hr, rhs);
      Real nrm = 0.0;
      for (int i = is; i <= ie; ++i) {
        nrm = std::fmax(nrm, std::fabs(hr(0, 0, ks, js, i)));
      }
      lam = nrm;
      for (int i = is; i <= ie; ++i) { hb(0, 0, ks, js, i) = -hr(0, 0, ks, js, i)/nrm; }
      Kokkos::deep_copy(bphi, hb);
    }
    test.CheckTrue(lam*dt_exp <= 2.0 && lam*dt_exp > 0.1,
                   "(H5) lambda_max * dt_exp = " + std::to_string(lam*dt_exp) +
                   " in (0.1, 2] (FE-stable, not over-tight)");
  }
  // (H6) a NaN eta reaches the result (no silent perfect conductor); 0|0 face -> 0
  {
    Real nan = std::numeric_limits<Real>::quiet_NaN();
    test.CheckTrue(std::isnan(ResbFaceEta(nan, 1.0, true)) &&
                   ResbFaceEta(0.0, 0.0, true) == 0.0 &&
                   ResbFaceEta(0.0, 5.0, true) == 0.0,
                   "(H6) harmonic face eta: NaN propagates, zero neighbour -> 0");
  }
  test.Finish();
}
