//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cart_prolong_divb_test.cpp
//  \brief Unit test: the Cartesian Toth & Roe internal-face prolongation
//  (ProlongFCInternal in src/mesh/prolongation.hpp) for cells of ANY aspect ratio (#374).
//
// One coarse cell is split into 2x2 (2D) or 2x2x2 (3D) fine cells of widths
// (dx1, dx2, dx3), for cubic and for strongly non-cubic cells.
// (1) The OUTER fine faces carry arbitrary (pseudo-random) values, with one face adjusted
//     so the coarse cell is div-free under the FV operator sum_faces A*B = 0
//     (A1 = dx2*dx3, A2 = dx1*dx3, A3 = dx1*dx2).  ProlongFCInternal fills the internal
//     faces; every fine cell must be div-free to round-off, and the outer faces must be
//     left untouched.
// (2) Exact reproduction of smooth div-free fields.  B = curl(A) with A a random cubic
//     polynomial (2D: A = A_z(x,y) only) is div-free and quadratic.  The outer fine faces
//     get the exact face AVERAGES of B (2-point Gauss-Legendre in each transverse
//     direction, exact for cubics), and the internal faces must equal the exact face
//     averages too.  Toth & Roe (2002, JCP 180, 736) build the prolongation from a
//     divergence-free polynomial reconstruction written in physical coordinates, so it
//     is exact for these fields for any (dx1, dx2, dx3).  The pre-#374 formula (no
//     aspect-ratio factors) misses them by O(|B''| dx^2) whenever the cells
//     are not cubic, and leaves the fine cells of a non-cubic coarse cell with
//     div(B) != 0 (check 1).
//
// Oracle: Layer 1 -- analytic.  The finite-volume identity sum(A*B) = 0 per fine cell,
// and the exact face averages of an analytic div-free field.
//
// Auto-run by tst/test_suite/unit_tests/test_unit_cart_prolong_divb_cpu.py.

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
// deterministic O(1) pseudo-random numbers in [-1,1]
Real Pseudo(int n) {
  Real x = std::sin(12.9898*static_cast<Real>(n) + 78.233)*43758.5453;
  return 2.0*(x - std::floor(x)) - 1.0;
}

// random cubic polynomial vector potential A_c = sum_q C[c][q] x^p y^q z^r (p+q+r <= 3)
struct Cubic {
  static constexpr int nmon = 20;
  int px[nmon], py[nmon], pz[nmon];
  Real c[3][nmon];
  Cubic(int &seed, bool two_d) {
    int n = 0;
    for (int p=0; p<=3; ++p) {
      for (int q=0; q<=3-p; ++q) {
        for (int r=0; r<=3-p-q; ++r) {
          px[n] = p; py[n] = q; pz[n] = r;
          for (int a=0; a<3; ++a) {
            // 2D: A = A_z(x,y) only, so B = (dAz/dy, -dAz/dx, 0) lies in the plane
            bool keep = !two_d || (a == 2 && r == 0);
            c[a][n] = keep ? Pseudo(seed++) : 0.0;
          }
          ++n;
        }
      }
    }
  }
  static Real Pw(Real x, int e) { return (e <= 0) ? 1.0 : std::pow(x, e); }
  // d A_a / d x_d at (x,y,z)
  Real dA(int a, int d, Real x, Real y, Real z) const {
    Real s = 0.0;
    for (int n=0; n<nmon; ++n) {
      int e[3] = {px[n], py[n], pz[n]};
      if (e[d] == 0) {continue;}
      Real f = static_cast<Real>(e[d]);
      e[d] -= 1;
      s += c[a][n]*f*Pw(x, e[0])*Pw(y, e[1])*Pw(z, e[2]);
    }
    return s;
  }
  // component d of B = curl A
  Real B(int d, Real x, Real y, Real z) const {
    if (d == 0) {return dA(2, 1, x, y, z) - dA(1, 2, x, y, z);}
    if (d == 1) {return dA(0, 2, x, y, z) - dA(2, 0, x, y, z);}
    return dA(1, 0, x, y, z) - dA(0, 1, x, y, z);
  }
  // average of B_d over the face normal to d at x0 (lower corner), widths w[3]
  Real FaceAvg(int d, const Real x0[3], const Real w[3], bool two_d) const {
    const Real g[2] = {0.5 - 0.5/std::sqrt(3.0), 0.5 + 0.5/std::sqrt(3.0)};
    int t1 = (d == 0) ? 1 : 0, t2 = (d == 2) ? 1 : 2;
    int n2 = (two_d && t2 == 2) ? 1 : 2;
    Real s = 0.0;
    for (int a=0; a<2; ++a) {
      for (int b=0; b<n2; ++b) {
        Real x[3] = {x0[0], x0[1], x0[2]};
        x[t1] += g[a]*w[t1];
        if (n2 == 2) {x[t2] += g[b]*w[t2];}
        s += B(d, x[0], x[1], x[2]);
      }
    }
    return s/static_cast<Real>(2*n2);
  }
};
}  // namespace

// apply the operator on the device (a named function: CUDA extended lambdas may not be
// defined inside another lambda)
void CartProlongApply(const DvceFaceFld4D<Real> &b, const bool three_d, const Real d1,
                      const Real d2, const Real d3) {
  par_for("cart_prol", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(int) {
    ProlongFCInternal(0, 0, 0, 0, three_d, b, d1, d2, d3);
  });
}

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Cartesian divergence-preserving prolongation unit test (any aspect ratio).

void ProblemGenerator::UserProblem(ParameterInput * /*pin*/, const bool /*restart*/) {
  unit_test::UnitTest test("cart_prolong_divb_test");

  // fine cell widths (dx1, dx2, dx3): cubic, and four non-cubic shapes
  const Real shapes[5][3] = {{1.0, 1.0, 1.0}, {1.0, 2.0, 1.0}, {0.3, 1.0, 2.5},
                             {1.0, 1.0, 4.0}, {2.0, 0.5, 1.0}
  };
  int seed = 1;
  for (int dim=2; dim<=3; ++dim) {
    const bool three_d = (dim == 3);
    const int n3 = three_d ? 2 : 1;
    // fine face field of ONE coarse cell (n3 x 2 x 2 fine cells)
    DvceFaceFld4D<Real> b("b", 1, n3, 2, 2);
    auto h1 = Kokkos::create_mirror_view(b.x1f);
    auto h2 = Kokkos::create_mirror_view(b.x2f);
    auto h3 = Kokkos::create_mirror_view(b.x3f);
    for (const auto &sh : shapes) {
      const Real d1 = sh[0], d2 = sh[1], d3 = three_d ? sh[2] : 1.0;
      if (!three_d && sh[2] != 1.0) {continue;}   // 2D: dx3 is not used
      const Real a1 = d2*d3, a2 = d1*d3, a3 = d1*d2;   // fine face areas
      const std::string where = " (" + std::to_string(dim) + "D, dx = "
          + std::to_string(d1) + "," + std::to_string(d2) + ","
          + std::to_string(d3) + ")";
      // fine-cell FV divergence sum(A*B) per cell, scaled by the largest |A*B| term
      auto fine_div = [&]() {
        Real worst = 0.0, scale = 0.0;
        for (int k=0; k<n3; ++k) {
          for (int j=0; j<2; ++j) {
            for (int i=0; i<2; ++i) {
              Real d = a1*(h1(0,k,j,i+1) - h1(0,k,j,i))
                     + a2*(h2(0,k,j+1,i) - h2(0,k,j,i));
              if (three_d) {
                d += a3*(h3(0,k+1,j,i) - h3(0,k,j,i));
                scale = std::max(scale, std::fabs(a3*h3(0,k,j,i)));
              }
              worst = std::max(worst, std::fabs(d));
              scale = std::max(scale, std::max(std::fabs(a1*h1(0,k,j,i)),
                                               std::fabs(a2*h2(0,k,j,i))));
            }
          }
        }
        return worst/scale;
      };
      auto run = [&]() {
        Kokkos::deep_copy(b.x1f, h1);
        Kokkos::deep_copy(b.x2f, h2);
        Kokkos::deep_copy(b.x3f, h3);
        CartProlongApply(b, three_d, d1, d2, d3);
        Kokkos::deep_copy(h1, b.x1f);
        Kokkos::deep_copy(h2, b.x2f);
        Kokkos::deep_copy(h3, b.x3f);
      };
      // internal faces: x1f at i = 1, x2f at j = 1, x3f at k = 1 (3D)
      auto internal = [&](int d, int k, int j, int i) {
        return (d == 0 && i == 1) || (d == 1 && j == 1) || (d == 2 && three_d && k == 1);
      };

      // ---- (1) random coarse-div-free outer faces ----
      Kokkos::deep_copy(h1, 0.0);
      Kokkos::deep_copy(h2, 0.0);
      Kokkos::deep_copy(h3, 0.0);
      for (int k=0; k<n3; ++k) {
        for (int j=0; j<2; ++j) {
          h1(0,k,j,0) = Pseudo(seed++);
          h1(0,k,j,2) = Pseudo(seed++);
          h1(0,k,j,1) = 99.0;   // internal faces get garbage: the operator overwrites
        }
        for (int i=0; i<2; ++i) {
          h2(0,k,0,i) = Pseudo(seed++);
          h2(0,k,2,i) = Pseudo(seed++);
          h2(0,k,1,i) = -99.0;
        }
      }
      if (three_d) {
        for (int j=0; j<2; ++j) {
          for (int i=0; i<2; ++i) {
            h3(0,0,j,i) = Pseudo(seed++);
            h3(0,2,j,i) = Pseudo(seed++);
            h3(0,1,j,i) = 77.0;
          }
        }
      }
      // enforce coarse div B = 0 by adjusting one outer x1 face
      Real net = 0.0;
      for (int k=0; k<n3; ++k) {
        for (int j=0; j<2; ++j) {net += a1*(h1(0,k,j,2) - h1(0,k,j,0));}
        for (int i=0; i<2; ++i) {net += a2*(h2(0,k,2,i) - h2(0,k,0,i));}
      }
      if (three_d) {
        for (int j=0; j<2; ++j) {
          for (int i=0; i<2; ++i) {net += a3*(h3(0,2,j,i) - h3(0,0,j,i));}
        }
      }
      h1(0,0,0,2) -= net/a1;
      auto c1 = Kokkos::create_mirror(b.x1f), c2 = Kokkos::create_mirror(b.x2f);
      auto c3 = Kokkos::create_mirror(b.x3f);
      Kokkos::deep_copy(c1, h1);
      Kokkos::deep_copy(c2, h2);
      Kokkos::deep_copy(c3, h3);
      run();
      test.CheckNear(fine_div(), 0.0, 0.0, 1.0e-14,
                     "random coarse-div-free field: every fine cell div-free" + where);
      bool same = true;
      for (int k=0; k<n3; ++k) {
        for (int j=0; j<2; ++j) {
          for (int i=0; i<3; ++i) {
            if (!internal(0,k,j,i)) {same = same && (h1(0,k,j,i) == c1(0,k,j,i));}
          }
        }
        for (int j=0; j<3; ++j) {
          for (int i=0; i<2; ++i) {
            if (!internal(1,k,j,i)) {same = same && (h2(0,k,j,i) == c2(0,k,j,i));}
          }
        }
      }
      if (three_d) {
        for (int k=0; k<3; ++k) {
          for (int j=0; j<2; ++j) {
            for (int i=0; i<2; ++i) {
              if (!internal(2,k,j,i)) {same = same && (h3(0,k,j,i) == c3(0,k,j,i));}
            }
          }
        }
      }
      test.CheckTrue(same, "outer (shared) fine faces are not modified" + where);

      // ---- (2) exact face averages of B = curl(A), A a random cubic ----
      const Cubic pot(seed, !three_d);
      const Real w[3] = {d1, d2, d3};
      Real bscale = 0.0;
      for (int k=0; k<n3; ++k) {
        for (int j=0; j<2; ++j) {
          for (int i=0; i<3; ++i) {
            const Real x0[3] = {i*d1, j*d2, k*d3};
            h1(0,k,j,i) = internal(0,k,j,i) ? 0.0 : pot.FaceAvg(0, x0, w, !three_d);
            bscale = std::max(bscale, std::fabs(pot.FaceAvg(0, x0, w, !three_d)));
          }
        }
        for (int j=0; j<3; ++j) {
          for (int i=0; i<2; ++i) {
            const Real x0[3] = {i*d1, j*d2, k*d3};
            h2(0,k,j,i) = internal(1,k,j,i) ? 0.0 : pot.FaceAvg(1, x0, w, !three_d);
            bscale = std::max(bscale, std::fabs(pot.FaceAvg(1, x0, w, !three_d)));
          }
        }
      }
      if (three_d) {
        for (int k=0; k<3; ++k) {
          for (int j=0; j<2; ++j) {
            for (int i=0; i<2; ++i) {
              const Real x0[3] = {i*d1, j*d2, k*d3};
              h3(0,k,j,i) = internal(2,k,j,i) ? 0.0 : pot.FaceAvg(2, x0, w, false);
              bscale = std::max(bscale, std::fabs(pot.FaceAvg(2, x0, w, false)));
            }
          }
        }
      }
      run();
      Real err = 0.0;
      for (int k=0; k<n3; ++k) {
        for (int j=0; j<2; ++j) {
          const Real x0[3] = {1*d1, j*d2, k*d3};
          err = std::max(err, std::fabs(h1(0,k,j,1) - pot.FaceAvg(0, x0, w, !three_d)));
        }
        for (int i=0; i<2; ++i) {
          const Real x0[3] = {i*d1, 1*d2, k*d3};
          err = std::max(err, std::fabs(h2(0,k,1,i) - pot.FaceAvg(1, x0, w, !three_d)));
        }
      }
      if (three_d) {
        for (int j=0; j<2; ++j) {
          for (int i=0; i<2; ++i) {
            const Real x0[3] = {i*d1, j*d2, 1*d3};
            err = std::max(err, std::fabs(h3(0,1,j,i) - pot.FaceAvg(2, x0, w, false)));
          }
        }
      }
      test.CheckNear(err/bscale, 0.0, 0.0, 1.0e-12,
                     "quadratic div-free B = curl(cubic A) reproduced exactly" + where);
    }
  }

  test.Finish();
  return;
}
