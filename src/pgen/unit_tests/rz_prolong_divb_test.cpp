//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rz_prolong_divb_test.cpp
//  \brief Unit test: the 2D axisymmetric (r,z) prolongation operators of ADR-0016 / #247
//  (ProlongFCInternalRZ, ProlongFCSharedX3FaceRZ in src/mesh/prolongation.hpp).
//
// (1) Internal faces (Toth & Roe / Balsara).  One coarse (r,z) cell is split into 2x2
//     fine cells.  The 8 OUTER fine faces carry arbitrary (pseudo-random) values, with
//     one face adjusted so the coarse cell is div-free under the cylindrical FV operator
//       sum_faces A*B = 0,  A1 = r*dz (x1-face at radius r),  A3 = (r_p^2 - r_m^2)/2,
//     (per unit dphi, exactly Face1Area / Face3Area).  ProlongFCInternalRZ fills the 4
//     internal faces; every fine cell must then be div-free to round-off.  The outer
//     faces must be left untouched.  Run for several radial positions INCLUDING a cell on
//     the r = 0 axis (r_m = 0, zero-area inner face).
// (2) Uniform B_z and the 1/r radial field B_r = c/r (both div-free in (r,z)) are
//     reproduced EXACTLY on the internal faces (the operator is exact for these states).
// (3) Shared x3-faces.  The two fine faces tiling a coarse annular x3-face conserve the
//     coarse magnetic flux: A_in*b_in + A_out*b_out = (A_in + A_out)*b_c.
//
// Oracle: Layer 1 -- analytic.  The finite-volume identity sum(A*B) = 0 per fine cell,
// flux conservation, and exact reproduction of the analytic div-free states above.
//
// Auto-run by tst/test_suite/unit_tests/test_unit_rz_prolong_divb_cpu.py.

#include <algorithm>  // std::max
#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/prolongation.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {
// deterministic O(1) pseudo-random numbers in [-1,1] (no <random> on device needed)
Real Pseudo(int n) {
  Real x = std::sin(12.9898*static_cast<Real>(n) + 78.233)*43758.5453;
  return 2.0*(x - std::floor(x)) - 1.0;
}

// max |div B| * V over the 2x2 fine cells, from host copies of the fine faces.
Real FineDiv(const HostArray4D<Real> &b1, const HostArray4D<Real> &b3,
             Real rm, Real rmid, Real rp, Real dz) {
  Real r[3] = {rm, rmid, rp};
  Real worst = 0.0;
  for (int k=0; k<2; ++k) {
    for (int i=0; i<2; ++i) {
      Real a3 = 0.5*(r[i+1]*r[i+1] - r[i]*r[i]);
      Real d = r[i+1]*dz*b1(0,k,0,i+1) - r[i]*dz*b1(0,k,0,i)
             + a3*(b3(0,k+1,0,i) - b3(0,k,0,i));
      worst = std::max(worst, std::fabs(d));
    }
  }
  return worst;
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief (r,z) divergence-preserving prolongation unit test.

void ProblemGenerator::UserProblem(ParameterInput * /*pin*/, const bool /*restart*/) {
  unit_test::UnitTest test("rz_prolong_divb_test");

  // fine face field of ONE coarse cell = 2x2 fine cells (n3=2, n2=1, n1=2)
  DvceFaceFld4D<Real> b("b", 1, 2, 1, 2);
  auto hb1 = Kokkos::create_mirror_view(b.x1f);
  auto hb3 = Kokkos::create_mirror_view(b.x3f);

  const Real rms[4] = {0.0, 0.05, 0.7, 3.0};   // coarse cell inner radius (incl. axis)
  const Real drc = 0.2, dzc = 0.3;             // coarse cell size
  int seed = 1;
  for (Real rm : rms) {
    const Real rp = rm + drc, rmid = rm + 0.5*drc, dzf = 0.5*dzc;
    const std::string where = " (coarse r_m = " + std::to_string(rm) + ")";
    // ---- (1) random coarse-div-free outer faces ----
    Kokkos::deep_copy(hb1, 0.0);
    Kokkos::deep_copy(hb3, 0.0);
    for (int k=0; k<2; ++k) {
      hb1(0,k,0,0) = Pseudo(seed++);
      hb1(0,k,0,2) = Pseudo(seed++);
    }
    for (int i=0; i<2; ++i) {
      hb3(0,0,0,i) = Pseudo(seed++);
      hb3(0,2,0,i) = Pseudo(seed++);
    }
    // internal faces get garbage: the operator must overwrite them
    hb1(0,0,0,1) = 99.0; hb1(0,1,0,1) = -99.0;
    hb3(0,1,0,0) = 77.0; hb3(0,1,0,1) = -77.0;
    // enforce coarse div B = 0 by adjusting the top outer-column x3 face
    {
      Real a30 = 0.5*(rmid*rmid - rm*rm), a31 = 0.5*(rp*rp - rmid*rmid);
      Real net = rp*dzf*(hb1(0,0,0,2) + hb1(0,1,0,2))
               - rm*dzf*(hb1(0,0,0,0) + hb1(0,1,0,0))
               + a30*(hb3(0,2,0,0) - hb3(0,0,0,0)) + a31*(hb3(0,2,0,1) - hb3(0,0,0,1));
      hb3(0,2,0,1) -= net/a31;
    }
    Real outer[8] = {hb1(0,0,0,0), hb1(0,1,0,0), hb1(0,0,0,2), hb1(0,1,0,2),
                     hb3(0,0,0,0), hb3(0,0,0,1), hb3(0,2,0,0), hb3(0,2,0,1)};
    Kokkos::deep_copy(b.x1f, hb1);
    Kokkos::deep_copy(b.x3f, hb3);
    par_for("rz_prol", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(int) {
      ProlongFCInternalRZ(0, 0, 0, 0, b, rm, rmid, rp, dzf);
    });
    Kokkos::deep_copy(hb1, b.x1f);
    Kokkos::deep_copy(hb3, b.x3f);
    test.CheckNear(FineDiv(hb1, hb3, rm, rmid, rp, dzf), 0.0, 0.0, 1.0e-14,
                   "random coarse-div-free field: every fine cell div-free" + where);
    Real after[8] = {hb1(0,0,0,0), hb1(0,1,0,0), hb1(0,0,0,2), hb1(0,1,0,2),
                     hb3(0,0,0,0), hb3(0,0,0,1), hb3(0,2,0,0), hb3(0,2,0,1)};
    bool same = true;
    for (int n=0; n<8; ++n) { same = same && (after[n] == outer[n]); }
    test.CheckTrue(same, "outer (shared) fine faces are not modified" + where);

    // ---- (2a) uniform B_z = 1.3, B_r = 0: internal faces reproduce it exactly ----
    Kokkos::deep_copy(hb1, 0.0);
    Kokkos::deep_copy(hb3, 1.3);
    hb3(0,1,0,0) = 0.0; hb3(0,1,0,1) = 0.0;
    Kokkos::deep_copy(b.x1f, hb1);
    Kokkos::deep_copy(b.x3f, hb3);
    par_for("rz_prol_bz", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(int) {
      ProlongFCInternalRZ(0, 0, 0, 0, b, rm, rmid, rp, dzf);
    });
    Kokkos::deep_copy(hb1, b.x1f);
    Kokkos::deep_copy(hb3, b.x3f);
    test.CheckNear(hb3(0,1,0,0), 1.3, 1.0e-14, 0.0, "uniform B_z, inner column" + where);
    test.CheckNear(hb3(0,1,0,1), 1.3, 1.0e-14, 0.0, "uniform B_z, outer column" + where);
    test.CheckNear(hb1(0,0,0,1), 0.0, 0.0, 1.0e-14, "uniform B_z, B_r stays 0" + where);
    test.CheckNear(hb1(0,1,0,1), 0.0, 0.0, 1.0e-14, "uniform B_z, B_r stays 0 (top)"
                   + where);

    // ---- (2b) B_r = c/r (r*B_r const, div-free), B_z = 0 (skip the axis cell) ----
    if (rm > 0.0) {
      const Real c = 0.8;
      Kokkos::deep_copy(hb3, 0.0);
      for (int k=0; k<2; ++k) {
        hb1(0,k,0,0) = c/rm; hb1(0,k,0,1) = 0.0; hb1(0,k,0,2) = c/rp;
      }
      Kokkos::deep_copy(b.x1f, hb1);
      Kokkos::deep_copy(b.x3f, hb3);
      par_for("rz_prol_br", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(int) {
        ProlongFCInternalRZ(0, 0, 0, 0, b, rm, rmid, rp, dzf);
      });
      Kokkos::deep_copy(hb1, b.x1f);
      Kokkos::deep_copy(hb3, b.x3f);
      test.CheckNear(hb1(0,0,0,1), c/rmid, 1.0e-13, 0.0, "B_r = c/r reproduced" + where);
      test.CheckNear(hb1(0,1,0,1), c/rmid, 1.0e-13, 0.0, "B_r = c/r reproduced (top)"
                     + where);
      test.CheckNear(hb3(0,1,0,0), 0.0, 0.0, 1.0e-13, "B_r = c/r: B_z stays 0" + where);
    }

    // ---- (3) shared x3-face: flux conservation of ProlongFCSharedX3FaceRZ ----
    DvceArray4D<Real> cb3("cb3", 1, 1, 1, 3), fb3("fb3", 1, 1, 1, 2);
    auto hcb3 = Kokkos::create_mirror_view(cb3);
    hcb3(0,0,0,0) = Pseudo(seed++);
    hcb3(0,0,0,1) = Pseudo(seed++);
    hcb3(0,0,0,2) = Pseudo(seed++);
    Kokkos::deep_copy(cb3, hcb3);
    const Real ain = 0.5*(rmid*rmid - rm*rm), aout = 0.5*(rp*rp - rmid*rmid);
    const Real win = ain/(ain + aout);
    par_for("rz_shared", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(int) {
      ProlongFCSharedX3FaceRZ(0, 0, 0, 1, 0, 0, 0, win, cb3, fb3);
    });
    auto hfb3 = Kokkos::create_mirror_view(fb3);
    Kokkos::deep_copy(hfb3, fb3);
    test.CheckNear(ain*hfb3(0,0,0,0) + aout*hfb3(0,0,0,1), (ain + aout)*hcb3(0,0,0,1),
                   0.0, 1.0e-14, "shared x3-face conserves the coarse flux" + where);
  }

  test.Finish();
  return;
}
