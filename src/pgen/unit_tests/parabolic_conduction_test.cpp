//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file parabolic_conduction_test.cpp
//  \brief Unit test: AthenaK's isotropic thermal conduction, re-expressed as a
//  parabolic::ParabolicOperator (ConductionOperator) and advanced operator-split by the
//  RKL2 super-time-stepping integrator, matches the explicit-conduction result and the
//  analytic diffusion decay (issue [4b]/#13, ADR-0001).
//
//  This exercises the WHOLE operator-split parabolic path end-to-end on real device
//  kernels: the ParabolicOperator interface, the 5D ParabolicIntegrator superstep, the
//  ConductionOperator (the existing isotropic heat-flux divergence), and the
//  parabolic::OperatorSplitStep tasklist-task body (the same call the production
//  Hydro::OperatorSplitConduction task makes).
//
//  ORACLE.  A static (v = 0), uniform-density (rho = 1) gas carries a temperature profile
//  T = (gamma-1) E.  Isotropic conduction then diffuses the total energy with diffusivity
//  D = kappa (gamma-1).  On the insulated box realized by ConductionOperator::ApplyBound-
//  ary (zero heat flux through the domain boundary), the cosine mode
//      E_i = E0 + A cos(theta (i+1/2)),   theta = m pi / N
//  is an EXACT eigenvector of the discrete conduction operator with eigenvalue
//      lambda = -(2 D / dx^2)(1 - cos theta),
//  so the semi-discrete solution is E_i(t) = E0 + A cos(theta(i+1/2)) exp(lambda t).  It
//  isolates the temporal integration error, exactly as the RKL2 (#9) test does, but now
//  through the real conduction operator.
//
//  Batteries:
//   (A) Operator action: one M(u) on the eigenmode IC returns lambda*(E_i - E0) to
//       machine precision -- pins the conduction flux divergence AND coeff D=k(g-1).
//   (B) STS vs analytic: an eigenmode advanced a fixed time by STS matches exp(lambda T).
//   (C) STS vs EXPLICIT conduction: STS matches forward-Euler sub-cycling of the SAME
//       operator (the existing explicit-conduction result) -- the literal acceptance.
//   (D) 2nd-order temporal convergence of STS vs analytic under superstep refinement.
//   (E) Conservation: the insulated operator conserves total energy to machine precision.
//   (F) STS stability beyond the explicit limit (dt_super = 256 dt_exp, many substages).
//   (G) Selector: <time> parabolic_integrator parses to sts.
//   (H,I) Cylindrical legs (#284, <coord> system = cylindrical): see CylindricalBattery.
//
//  Built/run by
//    cmake -D PROBLEM=unit_tests/parabolic_conduction_test -B build_unit
//    (cd build_unit/src && make) then run ./athena on the athinput below.
//  Auto-run by tst/test_suite/unit_tests/test_unit_parabolic_conduction_cpu.py.

#include <cstdlib>   // std::exit, EXIT_SUCCESS
#include <cmath>     // std::cos, std::exp, std::log2, std::fabs, std::acos
#include <algorithm>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "eos/eos.hpp"
#include "diffusion/conduction.hpp"
#include "diffusion/conduction_operator.hpp"
#include "driver/parabolic_integrator.hpp"
#include "coordinates/coordinates.hpp"
#include "units/units.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {
//----------------------------------------------------------------------------------------
//! \fn Real BesselJ0()
//! \brief J0(x) by its power series sum_k (-1)^k (x/2)^{2k}/(k!)^2 (independent of the
//! code under test; converges to machine precision for the x <= 4 used here).
Real BesselJ0(Real x) {
  Real term = 1.0, sum = 1.0, q = 0.25*x*x;
  for (int k = 1; k < 40; ++k) {
    term *= -q/(static_cast<Real>(k)*static_cast<Real>(k));
    sum += term;
  }
  return sum;
}

//----------------------------------------------------------------------------------------
//! \fn void CylindricalBattery()
//! \brief #284: ConductionOperator in cylindrical (r,phi) coordinates.
//!  (H) 2D annulus, E = E0 + A cos(n phi) (no r dependence).  The radial heat flux is
//!      zero and cos(n phi_j) is an exact eigenvector of the 3-point phi Laplacian, so
//!      M(u) = -(2 D/(r_i dphi)^2)(1 - cos(n dphi)) A cos(n phi_j) to machine precision
//!      (pins the arc-length gradient width r*dphi and the 1/r phi divergence).  The
//!      explicit dt must be fac*rho*min_i(r_i dphi)^2/(kappa (gamma-1)).
//!  (I) 1D radial disk r in [0,R], E = E0 + A J0(k r), k = j_{1,1}/R (J0'(kR) = 0:
//!      insulated wall).  Continuous eigenvalue lambda = -D k^2.  Checks: M(u) finite
//!      (the 0/0 of the bug); the Rayleigh quotient <phi,M phi>/<phi,phi> (volume
//!      weights r dr) = lambda to O(dx^2); STS-advanced mode amplitude decays as
//!      exp(lambda T); the volume integral sum r_i dr E_i is conserved to round-off.
void CylindricalBattery(unit_test::UnitTest &test, MeshBlockPack *pmbp, Mesh *pm,
                        ParameterInput *pin, hydro::Hydro *phydro,
                        parabolic::ParabolicIntegrator &integ) {
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const Real gamma = phydro->peos->eos_data.gamma;
  const Real gm1 = gamma - 1.0;
  const Real kappa = phydro->pcond->kappa;
  const Real rho0 = 1.0, E0 = 1.0, amp = 1.0e-2;
  const Real D = kappa*gm1/rho0;
  // per-MeshBlock geometry (host view): blocks may split the mesh in r and phi.
  auto size = pmbp->pmb->mb_size;
  const Real x1min_mesh = pin->GetReal("mesh", "x1min");
  const Real R = pin->GetReal("mesh", "x1max") - x1min_mesh;
  const Real dr = size.h_view(0).dx1;
  const Real dphi = size.h_view(0).dx2;
  const bool annulus = !pm->one_d;
  auto rc = [&](int m, int i) -> Real {
    return size.h_view(m).x1min + (static_cast<Real>(i - is) + 0.5)*dr;
  };
  auto pc = [&](int m, int j) -> Real {
    return size.h_view(m).x2min + (static_cast<Real>(j - js) + 0.5)*dphi;
  };
  const int n_mode = 3;
  const Real kr = 3.8317059702075123/R;   // first zero of J1 over the disk radius
  auto mode = [&](int m, int i, int j) -> Real {
    return annulus ? std::cos(n_mode*pc(m, j)) : BesselJ0(kr*rc(m, i));
  };

  const int nmb  = phydro->u0.extent_int(0);
  const int nvar = phydro->u0.extent_int(1);
  const int n3   = phydro->u0.extent_int(2);
  const int n2   = phydro->u0.extent_int(3);
  const int n1   = phydro->u0.extent_int(4);
  DvceArray5D<Real> u_ic("u_ic", nmb, nvar, n3, n2, n1);
  DvceArray5D<Real> u_work("u_work", nmb, nvar, n3, n2, n1);
  DvceArray5D<Real> rhs("rhs", nmb, nvar, n3, n2, n1);
  auto h_ic = Kokkos::create_mirror_view(u_ic);
  for (int m = 0; m < nmb; ++m) {
    for (int k = 0; k < n3; ++k) {
      for (int j = 0; j < n2; ++j) {
        for (int i = 0; i < n1; ++i) {
          h_ic(m, IDN, k, j, i) = rho0;
          h_ic(m, IM1, k, j, i) = 0.0;
          h_ic(m, IM2, k, j, i) = 0.0;
          h_ic(m, IM3, k, j, i) = 0.0;
          // ghosts carry a valid state too; ApplyBoundary overwrites them
          int ii = std::min(std::max(i, is), ie), jj = std::min(std::max(j, js), je);
          h_ic(m, IEN, k, j, i) = E0 + amp*mode(m, ii, jj);
        }
      }
    }
  }
  Kokkos::deep_copy(u_ic, h_ic);
  Kokkos::deep_copy(phydro->u0, u_ic);

  ConductionOperator op(pmbp, pin, u_ic, kappa, gamma);
  Kokkos::deep_copy(u_work, u_ic);
  op.ApplyBoundary(u_work);
  op.OperatorAction(u_work, rhs);
  auto h_rhs = Kokkos::create_mirror_view(rhs);
  Kokkos::deep_copy(h_rhs, rhs);

  bool finite = true;
  for (int m = 0; m < nmb; ++m) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        if (!(std::fabs(h_rhs(m, IEN, 0, j, i)) < 1.0e30)) { finite = false; }
      }
    }
  }
  test.CheckTrue(finite, "cylindrical M(u) is finite (no 0/0 in the radial divergence)");

  const Real dt_exp = op.ExplicitStableDt();
  if (annulus) {
    // ===== (H) exact azimuthal eigenmode =====
    Real maxerr = 0.0, scale = 0.0, rmin = 1.0e300;
    for (int m = 0; m < nmb; ++m) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          Real w = rc(m, i)*dphi;
          Real expected = -(2.0*D/(w*w))*(1.0 - std::cos(n_mode*dphi))*amp*mode(m, i, j);
          maxerr = std::fmax(maxerr, std::fabs(h_rhs(m, IEN, 0, j, i) - expected));
          scale = std::fmax(scale, std::fabs(expected));
          rmin = std::fmin(rmin, rc(m, i));
        }
      }
    }
    test.CheckNear(maxerr, 0.0, 0.0, 1.0e-10*scale,
                   "cyl M(u) == -(2D/(r dphi)^2)(1-cos(n dphi)) A cos(n phi)");
    const Real wmin = rmin*dphi;
    const Real dt_expect = 0.25*std::fmin(dr*dr, wmin*wmin)*rho0/(kappa*gm1);
    // the deck puts r_min*dphi below dr (and below dx2), so only the arc width passes
    test.CheckTrue(wmin < dr && wmin < dphi,
                   "annulus deck makes the inner arc width the binding dt width");
    test.CheckNear(dt_exp, dt_expect, 1.0e-12, 0.0,
                   "cyl explicit dt uses the arc width r*dphi near the inner radius");

    // ===== (J) #294: the UNSPLIT explicit Conduction (the default path,
    // conduction_operator_split = false) on the same exact azimuthal eigenmode.  Its
    // face heat flux F2 = -kappa dT/(r dphi) enters the update through the finite-volume
    // phi divergence (1/(r dphi)) (F2_{j+1} - F2_j); with T = (gamma-1) e/rho and rho = 1
    // the energy tendency -div F must equal the same closed form as (H).  Before #294 the
    // flux divided by dphi (not r dphi), so the tendency was r times too large.  The
    // explicit Conduction dt must also use the arc width.  Ghost cells in phi carry the
    // periodic mode value cos(n phi_j) (the formula is periodic for any j).
    {
      auto &w0 = phydro->w0;
      auto h_w = Kokkos::create_mirror_view(w0);
      for (int m = 0; m < nmb; ++m) {
        for (int k = 0; k < n3; ++k) {
          for (int j = 0; j < n2; ++j) {
            for (int i = 0; i < n1; ++i) {
              h_w(m, IDN, k, j, i) = rho0;
              h_w(m, IVX, k, j, i) = 0.0;
              h_w(m, IVY, k, j, i) = 0.0;
              h_w(m, IVZ, k, j, i) = 0.0;
              // use_e: w0(IEN) is the internal energy density (= E at rest)
              h_w(m, IEN, k, j, i) = E0 + amp*std::cos(n_mode*pc(m, j));
            }
          }
        }
      }
      Kokkos::deep_copy(w0, h_w);
      auto &uflx = phydro->uflx;
      Kokkos::deep_copy(uflx.x1f, 0.0);
      Kokkos::deep_copy(uflx.x2f, 0.0);
      Kokkos::deep_copy(uflx.x3f, 0.0);
      phydro->pcond->AddHeatFlux(w0, phydro->peos->eos_data, uflx);
      auto h_f1 = Kokkos::create_mirror_view(uflx.x1f);
      auto h_f2 = Kokkos::create_mirror_view(uflx.x2f);
      Kokkos::deep_copy(h_f1, uflx.x1f);
      Kokkos::deep_copy(h_f2, uflx.x2f);
      Real errj = 0.0, scalej = 0.0, f1max = 0.0;
      for (int m = 0; m < nmb; ++m) {
        for (int j = js; j <= je; ++j) {
          for (int i = is; i <= ie; ++i) {
            Real w = rc(m, i)*dphi;
            Real tend = -(h_f2(m, IEN, 0, j+1, i) - h_f2(m, IEN, 0, j, i))/w;
            Real expected = -(2.0*D/(w*w))*(1.0 - std::cos(n_mode*dphi))
                            *amp*mode(m, i, j);
            errj = std::fmax(errj, std::fabs(tend - expected));
            scalej = std::fmax(scalej, std::fabs(expected));
            f1max = std::fmax(f1max, std::fabs(h_f1(m, IEN, 0, j, i)));
          }
        }
      }
      std::cout << "### cyl unsplit conduction: max |tend - exact| / max|exact| = "
                << errj/scalej << std::endl;
      test.CheckNear(errj, 0.0, 0.0, 1.0e-10*scalej,
                     "unsplit Conduction phi flux: -(1/(r dphi)) dF2 == "
                     "-(2D/(r dphi)^2)(1-cos(n dphi)) A cos(n phi)");
      test.CheckNear(f1max, 0.0, 0.0, 1.0e-14,
                     "unsplit Conduction radial flux is zero for an r-independent mode");
      phydro->pcond->NewTimeStep(w0, phydro->peos->eos_data);
      test.CheckNear(phydro->pcond->dtnew, dt_expect, 1.0e-12, 0.0,
                     "unsplit Conduction dt uses the arc width r*dphi near r_min");

      // (J2) the temperature-dependent path (tdep_conductivity, TempDependentHeatFlux)
      // on the same r-independent mode: kappa(T) at a phi face depends only on the T
      // values either side, which are the same at every radius, so the only radius
      // dependence of F2 is the arc width: r_i F2(i,j) must be the same for every i.
      // Before #294 F2 did not depend on r at all.  Units: a default <units> object is
      // attached for the leg (the deck has none) and detached afterwards.
      units::Units leg_units(pin);
      units::Units *saved_units = pmbp->punit;
      pmbp->punit = &leg_units;
      phydro->pcond->tdep_kappa = true;
      Kokkos::deep_copy(uflx.x1f, 0.0);
      Kokkos::deep_copy(uflx.x2f, 0.0);
      phydro->pcond->AddHeatFlux(w0, phydro->peos->eos_data, uflx);
      phydro->pcond->tdep_kappa = false;
      pmbp->punit = saved_units;
      Kokkos::deep_copy(h_f1, uflx.x1f);
      Kokkos::deep_copy(h_f2, uflx.x2f);
      Real errt = 0.0, scalet = 0.0, f1t = 0.0;
      for (int m = 0; m < nmb; ++m) {
        for (int j = js; j <= je + 1; ++j) {
          Real ref = rc(m, is)*h_f2(m, IEN, 0, j, is);
          for (int i = is; i <= ie; ++i) {
            errt = std::fmax(errt, std::fabs(rc(m, i)*h_f2(m, IEN, 0, j, i) - ref));
            scalet = std::fmax(scalet, std::fabs(ref));
            f1t = std::fmax(f1t, std::fabs(h_f1(m, IEN, 0, j, i)));
          }
        }
      }
      std::cout << "### cyl tdep conduction: max |r F2 - r_0 F2_0| / max|r F2| = "
                << errt/scalet << std::endl;
      test.CheckTrue(scalet > 0.0, "tdep Conduction makes a phi heat flux");
      test.CheckNear(errt, 0.0, 0.0, 1.0e-12*scalet,
                     "tdep Conduction phi flux scales as 1/r (arc width r*dphi)");
      test.CheckNear(f1t, 0.0, 0.0, 1.0e-14*scalet,
                     "tdep Conduction radial flux is zero for an r-independent mode");
    }
    // STS super-steps far beyond dt_exp: must stay bounded, decay the mode and conserve
    // the volume integral sum r dr dphi E (insulated radial walls, periodic phi).
    auto energy_peak = [&](DvceArray5D<Real> u, Real &peak) -> Real {
      auto hu = Kokkos::create_mirror_view(u);
      Kokkos::deep_copy(hu, u);
      Real e = 0.0;
      peak = 0.0;
      for (int m = 0; m < nmb; ++m) {
        for (int j = js; j <= je; ++j) {
          for (int i = is; i <= ie; ++i) {
            Real v = hu(m, IEN, 0, j, i);
            if (!(std::fabs(v) < 1.0e30)) { peak = 1.0e300; }
            e += rc(m, i)*dr*dphi*v;
            peak = std::fmax(peak, std::fabs(v - E0));
          }
        }
      }
      return e;
    };
    Real peak0, peak1;
    const Real e0 = energy_peak(u_ic, peak0);
    Kokkos::deep_copy(u_work, u_ic);
    const Real dt_big = 64.0*dt_exp;
    for (int n = 0; n < 4; ++n) {
      parabolic::OperatorSplitStep(integ, op, u_work, dt_big);
    }
    const Real e1 = energy_peak(u_work, peak1);
    test.CheckTrue(peak1 < peak0, "cyl annulus STS (64 dt_exp) stays bounded and decays");
    test.CheckNear(e1, e0, 1.0e-12, 0.0,
                   "cyl annulus STS conserves sum r dr dphi E");
    return;
  }

  // the J0 mode below is an eigenmode only of the full disk (insulated wall at R, axis)
  test.CheckTrue(x1min_mesh == 0.0, "disk leg runs on r in [0,R]");

  // ===== (I) radial J0 mode on a disk =====
  const Real lambda = -D*kr*kr;
  auto vol = [&](int m, int i) -> Real { return rc(m, i)*dr; };   // = 1/2(rp^2-rm^2)
  Real num = 0.0, den = 0.0;
  for (int m = 0; m < nmb; ++m) {
    for (int i = is; i <= ie; ++i) {
      Real phi = amp*mode(m, i, js);
      num += vol(m, i)*phi*h_rhs(m, IEN, 0, js, i);
      den += vol(m, i)*phi*phi;
    }
  }
  const Real rq = num/den;
  // pointwise: the axis cell and every cell where the mode is not near a node
  Real maxrel = 0.0, axisrel = 0.0;
  for (int m = 0; m < nmb; ++m) {
    for (int i = is; i <= ie; ++i) {
      Real phi = amp*mode(m, i, js);
      if (std::fabs(phi) < 0.2*amp) { continue; }
      Real rel = std::fabs(h_rhs(m, IEN, 0, js, i)/(lambda*phi) - 1.0);
      maxrel = std::fmax(maxrel, rel);
      if (size.h_view(m).x1min == 0.0 && i == is) { axisrel = rel; }
    }
  }
  std::cout << "### cyl disk pointwise: axis rel err=" << axisrel << " max rel err="
            << maxrel << std::endl;
  test.CheckNear(axisrel, 0.0, 0.0, 0.25*SQR(kr*dr),
                 "cyl axis cell M(phi) == -D k^2 phi to O(dr^2)");
  test.CheckNear(maxrel, 0.0, 0.0, 1.0*SQR(kr*dr),
                 "cyl M(phi) == -D k^2 phi pointwise to O(dr^2) away from nodes");
  test.CheckNear(rq, lambda, 0.25*SQR(kr*dr), 0.0,
                 "cyl Rayleigh quotient <phi,M phi>/<phi,phi> == -D k^2 (O(dr^2))");

  auto project = [&](DvceArray5D<Real> u, Real &etot) -> Real {
    auto hu = Kokkos::create_mirror_view(u);
    Kokkos::deep_copy(hu, u);
    Real a = 0.0, nrm = 0.0;
    etot = 0.0;
    for (int m = 0; m < nmb; ++m) {
      for (int i = is; i <= ie; ++i) {
        Real phi = mode(m, i, js);
        a += vol(m, i)*(hu(m, IEN, 0, js, i) - E0)*phi;
        nrm += vol(m, i)*phi*phi;
        etot += vol(m, i)*hu(m, IEN, 0, js, i);
      }
    }
    return a/nrm;
  };
  Real etot0, etot1;
  const Real a0 = project(u_ic, etot0);
  const Real Tfinal = 0.7/std::fabs(lambda);
  const int nsuper = 8;
  const Real dt_super = Tfinal/static_cast<Real>(nsuper);
  test.CheckTrue(integ.NumStages(dt_super, dt_exp) > 2,
                 "cyl STS superstep uses >2 RKL2 substages");
  Kokkos::deep_copy(u_work, u_ic);
  for (int n = 0; n < nsuper; ++n) {
    parabolic::OperatorSplitStep(integ, op, u_work, dt_super);
  }
  const Real a1 = project(u_work, etot1);
  const Real decay = std::exp(lambda*Tfinal);
  std::cout << "### cyl disk: (kr dr)^2=" << SQR(kr*dr) << " rel err Rayleigh="
            << std::fabs(rq/lambda - 1.0) << " rel err decay="
            << std::fabs(a1/a0/decay - 1.0) << std::endl;
  test.CheckNear(a1/a0, decay, 2.0e-3, 0.0,
                 "cyl STS J0-mode amplitude decays as exp(-D k^2 T)");
  test.CheckNear(etot1, etot0, 1.0e-12, 0.0,
                 "cyl STS conserves the volume integral sum r dr E (insulated disk)");
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Operator-split conduction (ConductionOperator + RKL2 STS) unit test.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("parabolic_conduction_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // require the conduction-enabled hydro block this test drives
  test.CheckTrue(pmbp->phydro != nullptr, "hydro block constructed");
  test.CheckTrue(pmbp->phydro->pcond != nullptr,
                 "conduction enabled (<hydro> conductivity set)");
  if (pmbp->phydro == nullptr || pmbp->phydro->pcond == nullptr) {
    test.Finish();
    return;
  }
  auto *phydro = pmbp->phydro;

  // (G) selector wiring: <time> parabolic_integrator parses to the sts enum.
  parabolic::ParabolicIntegrator integ;
  integ.SetFromInput(pin);
  test.CheckTrue(integ.method() == parabolic::ParabolicMethod::sts,
                 "<time> parabolic_integrator selector parsed as sts");

  // #284: the cylindrical legs (selected by <coord> system) run their own battery.
  if (pmbp->pcoord->coord_system == CoordSystem::cylindrical) {
    CylindricalBattery(test, pmbp, pmy_mesh_, pin, phydro, integ);
    test.Finish();
    std::exit(EXIT_SUCCESS);
  }

  // ---- problem constants ----
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int N = indcs.nx1;
  const Real gamma = phydro->peos->eos_data.gamma;
  const Real gm1 = gamma - 1.0;
  const Real kappa = phydro->pcond->kappa;
  const Real x1min = pin->GetReal("mesh", "x1min");
  const Real x1max = pin->GetReal("mesh", "x1max");
  const Real dx = (x1max - x1min)/static_cast<Real>(N);

  const Real rho0 = 1.0;
  const Real E0 = 1.0;                       // background energy (so T0 = gm1 E0 > 0)
  const Real amp = 1.0e-2;                   // eigenmode amplitude (small => positive E)
  const int m_mode = 4;                      // moderate cosine mode
  const Real PI = std::acos(-1.0);
  const Real theta = m_mode*PI/static_cast<Real>(N);
  const Real D = kappa*gm1/rho0;             // energy diffusivity
  const Real lambda = -(2.0*D/(dx*dx))*(1.0 - std::cos(theta));   // discrete eigenvalue

  // ---- conserved-field work arrays (shaped like hydro u0) ----
  const int nmb  = phydro->u0.extent_int(0);
  const int nvar = phydro->u0.extent_int(1);
  const int n3   = phydro->u0.extent_int(2);
  const int n2   = phydro->u0.extent_int(3);
  const int n1   = phydro->u0.extent_int(4);
  DvceArray5D<Real> u_ic("u_ic", nmb, nvar, n3, n2, n1);
  DvceArray5D<Real> u_work("u_work", nmb, nvar, n3, n2, n1);
  DvceArray5D<Real> rhs("rhs", nmb, nvar, n3, n2, n1);
  auto h_ic = Kokkos::create_mirror_view(u_ic);
  auto h_w  = Kokkos::create_mirror_view(u_work);

  // analytic eigenmode IC (full array incl. ghosts; all states valid for later C2P)
  auto cosmode = [&](int i) -> Real {
    return std::cos(theta*(static_cast<Real>(i - is) + 0.5));
  };
  for (int m = 0; m < nmb; ++m) {
    for (int k = 0; k < n3; ++k) {
      for (int j = 0; j < n2; ++j) {
        for (int i = 0; i < n1; ++i) {
          h_ic(m, IDN, k, j, i) = rho0;
          h_ic(m, IM1, k, j, i) = 0.0;
          h_ic(m, IM2, k, j, i) = 0.0;
          h_ic(m, IM3, k, j, i) = 0.0;
          h_ic(m, IEN, k, j, i) = E0 + amp*cosmode(i);
        }
      }
    }
  }
  Kokkos::deep_copy(u_ic, h_ic);
  // also seed the live hydro state with this valid static medium, so the trivial driver
  // run after UserProblem (ConsToPrim over the mesh, nlim=0) does not touch uninitialized
  // memory.  The test itself works only on the local copies above.
  Kokkos::deep_copy(phydro->u0, u_ic);

  // the operator under test (diffuses u_work; density read from u_ic)
  ConductionOperator op(pmbp, pin, u_ic, kappa, gamma);
  const Real dt_exp = op.ExplicitStableDt();
  test.CheckTrue(dt_exp > 0.0, "explicit conduction dt is positive");

  // ===== (A) operator action == discrete eigenvalue * perturbation (machine prec.) =====
  Kokkos::deep_copy(u_work, u_ic);
  op.ApplyBoundary(u_work);
  op.OperatorAction(u_work, rhs);
  auto h_rhs = Kokkos::create_mirror_view(rhs);
  Kokkos::deep_copy(h_rhs, rhs);
  Real maxerrA = 0.0;
  for (int i = is; i <= ie; ++i) {
    Real expected = lambda*(amp*cosmode(i));    // lambda*(E_i - E0)
    maxerrA = std::fmax(maxerrA, std::fabs(h_rhs(0, IEN, 0, 0, i) - expected));
  }
  test.CheckNear(maxerrA, 0.0, 0.0, 1.0e-10*std::fabs(lambda)*amp + 1.0e-14,
                 "M(u) == lambda*(E-E0): operator IS isotropic conduction (D=k(g-1))");
  // the non-evolved components carry M = 0 (frozen background)
  Real maxrho_rhs = 0.0;
  for (int i = is; i <= ie; ++i) {
    maxrho_rhs = std::fmax(maxrho_rhs, std::fabs(h_rhs(0, IDN, 0, 0, i)));
    maxrho_rhs = std::fmax(maxrho_rhs, std::fabs(h_rhs(0, IM1, 0, 0, i)));
  }
  test.CheckNear(maxrho_rhs, 0.0, 0.0, 1.0e-30,
                 "M(u) writes 0 into non-energy components (frozen background)");

  // ===== shared: total interior energy of a conserved field (host) =====
  auto total_energy = [&](DvceArray5D<Real> u) -> Real {
    auto hu = Kokkos::create_mirror_view(u);
    Kokkos::deep_copy(hu, u);
    Real s = 0.0;
    for (int i = is; i <= ie; ++i) { s += hu(0, IEN, 0, 0, i); }
    return s;
  };
  const Real e_init = total_energy(u_ic);

  // ===== (B,C,E) advance a fixed time by STS and by explicit conduction; compare =====
  const Real Tfinal = 0.7/std::fabs(lambda);     // mode decays to ~exp(-0.7) ~ 0.5
  const Real decay = std::exp(lambda*Tfinal);

  // -- STS: nsuper adaptive supersteps via the production task body OperatorSplitStep --
  const int nsuper = 4;
  const Real dt_super = Tfinal/static_cast<Real>(nsuper);
  Kokkos::deep_copy(u_work, u_ic);
  for (int n = 0; n < nsuper; ++n) {
    parabolic::OperatorSplitStep(integ, op, u_work, dt_super);
  }
  Kokkos::deep_copy(h_w, u_work);
  const Real e_sts = total_energy(u_work);
  // STS uses many substages (super-time-stepping, not plain RK)
  test.CheckTrue(integ.NumStages(dt_super, dt_exp) > 2,
                 "STS superstep uses >2 RKL2 substages (dt_super >> dt_exp)");

  // -- explicit conduction: forward-Euler sub-cycling of the SAME operator --
  const Real dt_fe = 0.25*dt_exp;                // accurate explicit reference
  const int nfe = static_cast<int>(std::ceil(Tfinal/dt_fe));
  const Real dt_fe_use = Tfinal/static_cast<Real>(nfe);
  DvceArray5D<Real> u_ref("u_ref", nmb, nvar, n3, n2, n1);
  Kokkos::deep_copy(u_ref, u_ic);
  for (int n = 0; n < nfe; ++n) {
    op.ApplyBoundary(u_ref);
    op.OperatorAction(u_ref, rhs);
    const Real dt_fe_l = dt_fe_use;
    par_for("cond_fe_step", DevExeSpace(), 0, nmb-1, 0, nvar-1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int v, const int k, const int j, const int i) {
      u_ref(m, v, k, j, i) += dt_fe_l*rhs(m, v, k, j, i);
    });
  }
  auto h_ref = Kokkos::create_mirror_view(u_ref);
  Kokkos::deep_copy(h_ref, u_ref);

  // (B) STS vs analytic decay; (C) STS vs explicit conduction
  Real maxerr_sts_an = 0.0, maxerr_sts_fe = 0.0, maxerr_fe_an = 0.0;
  for (int i = is; i <= ie; ++i) {
    Real analytic = E0 + amp*cosmode(i)*decay;
    maxerr_sts_an = std::fmax(maxerr_sts_an, std::fabs(h_w(0, IEN, 0, 0, i) - analytic));
    maxerr_fe_an  = std::fmax(maxerr_fe_an, std::fabs(h_ref(0, IEN, 0, 0, i) - analytic));
    maxerr_sts_fe = std::fmax(maxerr_sts_fe,
                              std::fabs(h_w(0, IEN, 0, 0, i) - h_ref(0, IEN, 0, 0, i)));
  }
  test.CheckTrue(maxerr_sts_an < 1.0e-2*amp,
                 "STS conduction matches analytic exp(lambda T) decay");
  test.CheckTrue(maxerr_fe_an < 1.0e-2*amp,
                 "explicit (forward-Euler) conduction matches analytic decay");
  test.CheckTrue(maxerr_sts_fe < 2.0e-2*amp,
                 "STS conduction matches the explicit-conduction result (acceptance)");

  // diffusion actually happened (perturbation decayed toward the mean)
  Real peak_ic = amp, peak_sts = 0.0;
  for (int i = is; i <= ie; ++i) {
    peak_sts = std::fmax(peak_sts, std::fabs(h_w(0, IEN, 0, 0, i) - E0));
  }
  test.CheckTrue(peak_sts < 0.9*peak_ic, "STS conduction diffuses (perturbation decays)");

  // (E) the insulated operator conserves total energy to machine precision
  test.CheckNear(e_sts, e_init, 0.0, 1.0e-12*std::fabs(e_init),
                 "STS conduction conserves total energy (insulated box)");
  test.CheckNear(total_energy(u_ref), e_init, 0.0, 1.0e-10*std::fabs(e_init),
                 "explicit conduction conserves total energy (insulated box)");

  // ===== (D) 2nd-order temporal convergence of STS vs analytic =====
  Real errD[3];
  const int ns_list[3] = {2, 4, 8};
  for (int r = 0; r < 3; ++r) {
    const int ns = ns_list[r];
    const Real tau = Tfinal/static_cast<Real>(ns);
    Kokkos::deep_copy(u_work, u_ic);
    for (int n = 0; n < ns; ++n) {
      parabolic::OperatorSplitStep(integ, op, u_work, tau);
    }
    Kokkos::deep_copy(h_w, u_work);
    Real linf = 0.0;
    for (int i = is; i <= ie; ++i) {
      Real analytic = E0 + amp*cosmode(i)*decay;
      linf = std::fmax(linf, std::fabs(h_w(0, IEN, 0, 0, i) - analytic));
    }
    errD[r] = linf;
  }
  test.CheckTrue(errD[0] > errD[1] && errD[1] > errD[2],
                 "STS temporal error decreases monotonically under superstep refinement");
  const Real order1 = std::log2(errD[0]/errD[1]);
  const Real order2 = std::log2(errD[1]/errD[2]);
  test.CheckTrue(order1 > 1.6 && order1 < 2.6,
                 "STS temporal convergence order ~2 (coarse->mid)");
  test.CheckTrue(order2 > 1.6 && order2 < 2.6,
                 "STS temporal convergence order ~2 (mid->fine)");

  // ===== (F) stability far beyond the explicit limit =====
  const Real ratio_big = 256.0;
  const Real tau_big = ratio_big*dt_exp;
  const int s_big = integ.NumStages(tau_big, dt_exp);
  test.CheckTrue(s_big > 20, "large dt ratio -> many RKL2 substages");
  Kokkos::deep_copy(u_work, u_ic);
  parabolic::OperatorSplitStep(integ, op, u_work, tau_big);
  Kokkos::deep_copy(h_w, u_work);
  bool finite = true;
  Real peak_big = 0.0;
  for (int i = is; i <= ie; ++i) {
    Real e = h_w(0, IEN, 0, 0, i);
    if (!(std::fabs(e) < 1.0e30)) { finite = false; }   // catches NaN/Inf
    peak_big = std::fmax(peak_big, std::fabs(e - E0));
  }
  test.CheckTrue(finite, "STS stays finite at dt = 256 dt_exp (no blow-up)");
  test.CheckTrue(peak_big < peak_ic,
                 "STS decays the mode at dt = 256 dt_exp (forward Euler would diverge)");
  test.CheckNear(total_energy(u_work), e_init, 0.0, 1.0e-12*std::fabs(e_init),
                 "STS conserves total energy even at dt = 256 dt_exp");

  test.Finish();
  // All checks live in UserProblem on local arrays; this is a pure test harness with no
  // meaningful time integration (nlim = tlim = 0).  Exit cleanly on success rather than
  // proceed into the trivial driver run, which would needlessly drive the full hydro
  // setup/boundary machinery on the static seed state.
  std::exit(EXIT_SUCCESS);
  return;
}
