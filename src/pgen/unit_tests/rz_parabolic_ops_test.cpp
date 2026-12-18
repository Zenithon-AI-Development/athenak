//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rz_parabolic_ops_test.cpp
//  \brief Unit test: the grey FLD operator and the anisotropic conduction operator on the
//  2-D axisymmetric (r,z) mesh (ADR-0016; issue #309 item 10, #346), against closed-form
//  Bessel-cosine eigenfunctions of the cylindrical Laplacian.  #427 adds the
//  alpha-particle diffusion operator (battery L, see its comment) with a memory-safety
//  sentinel.
//
//  MESH.  Cylindrical, nx2 = 1 (x2 = phi inactive), nx3 > 1 (x3 = z active): multi_d =
//  false, three_d = true, rz_d = true.  r in [0, R] (axis at r = 0), z in [z0, z0 + L].
//  One MeshBlock, so the operators' own ApplyBoundary fill sets every ghost.
//
//  FIELD.  u = u0 + eps phi, phi = J0(k r) cos(kz (z - z0)), k = j_{1,1}/R,
//  kz = nz pi/L, sampled at cell centres.  J0'' + J0'/r = -J0 (Abramowitz & Stegun 1964,
//  9.1.1), so lap phi = (1/r) d/dr(r dphi/dr) + d2phi/dz2 = -(k^2 + kz^2) phi.
//  J0'(kR) = -J1(j_{1,1}) = 0 and d/dz cos vanishes at z0 and z0 + L, so the exact flux
//  is zero on every domain face; the operators' copy (zero-gradient) ghosts and the
//  conduction operator's insulated-face zeroing give zero face flux there too.  The
//  axis face has zero area (FluxDivX1 with rm = 0), so no axis flux enters.
//
//  LINEAR RESPONSE.  Both operators are nonlinear (Larsen lambda(R); Braginskii
//  kappa(T)).  The test evaluates the ODD part of the action in the amplitude,
//      Mo = [M(u0 + eps phi) - M(u0 - eps phi)]/2,
//  which cancels every even power of eps exactly, so Mo is the operator linearised at
//  the uniform state u0, times eps, up to a relative O(eps^2) cubic term.  That term
//  has an a-priori bound (below) that is printed and required to sit far below the
//  truncation error.
//
//  BATTERIES (each evaluates the operator ACTION: ApplyBoundary, then OperatorAction):
//   (F) grey FLD, optically thick (chi large, eps << E0, so R << 1): lambda -> 1/3 and
//       the gated Lax-Friedrichs term (1 - 3 lambda)_+ -> 0, so Mo = D lap(eps phi),
//       D = c/(3 chi).
//   (A) anisotropic conduction, b = z-hat (uniform B_z): the radial flux is
//       -kappa_perp dT/dr and the axial flux -kappa_par dT/dz, so
//       Mo = -(kappa_perp k^2 + kappa_par kz^2) eps phi.  kappa_par/kappa_perp ~ 34 here,
//       so the radial part is ~9% of the rate and a swapped projection triples it.
//   (P) anisotropic conduction, b = phi-hat (uniform B_phi): grad T has no phi component
//       in (r,z), so all conduction is perpendicular: Mo = -kappa_perp (k^2 + kz^2) eps
//       phi.  Pins the radial (cylindrical) flux geometry at full weight.
//   (L) alpha-particle energy diffusion (hed::AlphaDiffusionOperator), constant D, no
//       flux limiter: linear, Mo = D lap(eps phi) (#427; see the battery's comment).
//  For the conduction operator dE/dt = -div q, q = -kappa grad T, T = (gamma-1)
//  (E - B^2/2)/rho (EosAwareTemp ideal path), so M(E) = div(kappa grad T) in energy
//  units: no T <-> E factor enters.  kappa_par and kappa_perp are the operator's own
//  Conductivities() at (rho0, T0, B0): this test pins the GEOMETRY and the PROJECTION,
//  not the Braginskii coefficients (test_unit_braginskii_transport pins those).
//
//  SINGLE-RUN EXACT CHECKS (binding here).  A pure axial mode phi = cos(kz (z - z0)) is
//  the DCT-II vector, an exact eigenvector of the three-point Neumann (copy-ghost)
//  Laplacian with eigenvalue -(4/dz^2) sin^2(kz dz/2) (Strang 1999, SIAM Rev. 41, 135).
//  It is uniform in r, so the radial flux is identically zero.  So (F0) and (A0, b =
//  z-hat) must equal that discrete eigenvalue times D and times kappa_par to the stated
//  linearisation + round-off bound (kappa_perp in place of kappa_par is off ~34x).
//
//  CONVERGENCE (binding in the Python wrapper).  The Bessel-cosine modes are NOT discrete
//  eigenvectors in r, so the error is the local truncation error of the scheme on the
//  sampled exact field.  Interior and axis cells are O(h^2) (centred stencil; the axis
//  cell is the same stencil with a zero-area face).  The outer radial ring i = ie is not:
//  its copy ghost forces the r = R face flux to zero, while the centred difference of the
//  exact field across r = R is (u(R + h/2) - u(R - h/2))/h = (h^2/24) u'''(R) != 0
//  (J0'''(j11) = J0(j11)/j11 != 0).  The resulting first-order closure error is exactly
//      dM_ie = -(R/(r_ie h)) d_r eps (phi(R + h/2) - phi(R - h/2))/h
//  (d_r = radial diffusivity: D, or kappa_perp), an identity of the scheme rather than a
//  fit.  It is added to the ring's closed form, so every cell is then O(h^2).  The z ends
//  need no such term: phi(z0 - h/2) = phi(z0 + h/2) for the cosine, so the copy ghost is
//  the exact ghost.  Printed per battery, relative to max|exact|: `maxint` (max over all
//  cells but the ring; axis and z-end cells included), `ring` (max over i = ie, with
//  dM_ie), `ringraw` (without dM_ie; O(h), reported only) and `l1` (r dr dz weighted).
//  The wrapper runs nx = 32, 64, 128 and gates the ratios (see its docstring).
//
//  LIMITERS.  FLD: Larsen is always on; lambda = (1/3)(1 + R^2/9)^(-1/2), so its relative
//  deviation from 1/3 is <= R^2/18, and the LF flux is <= (R^2/18) R chi w/2 of the
//  diffusive one.  Conduction: the Larsen cap is ON here (vfs > 0) so its code path runs;
//  kappa_par_eff/kappa_par - 1 is again <= R^2/18, R = 3 kappa_par |b.grad T|/(vfs T).
//  Both are odd in eps in the flux, so they survive the odd-part cancellation and are in
//  the bound.  Sharma-Hammett: with b = z-hat the limited transverse slope is multiplied
//  by h_x = 0 on x1 faces and is never used on x3 faces (b.grad T = dT/dz, the two-point
//  normal difference); with b = phi-hat b.grad T = 0.  So the van Leer limiter cannot act
//  in any battery here (it is exercised by test_unit_aniso_conduction).
//
//  Built/run by
//    cmake -D PROBLEM=unit_tests/rz_parabolic_ops_test -B build_unit
//  Auto-run by tst/test_suite/unit_tests/test_unit_rz_parabolic_ops_cpu.py.

#include <cfloat>    // DBL_EPSILON
#include <cmath>     // std::cos, std::sin, std::fabs, std::acos, std::isfinite
#include <iomanip>   // std::setprecision
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "diffusion/aniso_conduction_operator.hpp"
#include "radiation_fld/fld_grey_operator.hpp"
#include "srcterms/alpha_operator.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {

// First zero of J1 (Abramowitz & Stegun 1964, Table 9.5: j_{1,1} = 3.83170 59702 ...).
constexpr Real kJ11 = 3.8317059702075123156;

//! Power series of J_n, n = 0, 1 (Abramowitz & Stegun 1964, 9.1.10): converges for all x;
//! for x <= 4 the terms fall below 1e-18 of the sum well before m = 30.
Real BesselJ(int n, Real x) {
  const Real q = 0.25*x*x;
  Real term = (n == 0) ? 1.0 : 0.5*x;
  Real sum = term;
  for (int m = 1; m < 40; ++m) {
    term *= -q/(static_cast<Real>(m)*static_cast<Real>(m + n));
    sum += term;
    if (std::fabs(term) < 1.0e-18*std::fabs(sum)) break;
  }
  return sum;
}

//! Error norms of Mo against the closed form, relative to max|exact| (l1: sum|exact|).
struct Norms {
  Real maxint = 0.0;   // max over all active cells except the outer radial ring
  Real ring = 0.0;     // max over the outer radial ring i = ie (closure term included)
  Real ringraw = 0.0;  // the same without the closure term (O(h), reported only)
  Real l1 = 0.0;       // sum |Mo - exact| r dr dz / sum |exact| r dr dz
  bool finite = true;
};

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief (r,z) verification of the grey FLD and anisotropic conduction operators.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("rz_parabolic_ops_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // ---- the mesh must be the (r,z) mode on one MeshBlock, or the test is vacuous ----
  test.CheckTrue(pmbp->pcoord->coord_system == CoordSystem::cylindrical,
                 "mesh is cylindrical");
  test.CheckTrue(pmy_mesh_->rz_d && pmy_mesh_->three_d && !pmy_mesh_->multi_d,
                 "mesh is the (r,z) mode: rz_d, three_d, !multi_d (ADR-0016)");
  test.CheckTrue(pmbp->nmb_thispack == 1 && pmy_mesh_->nmb_total == 1,
                 "single MeshBlock (ghosts set by the operators' own physical fill)");
  test.CheckTrue(pmbp->pmhd != nullptr, "mhd block constructed (array sizing, gamma)");
  if (pmbp->pmhd == nullptr || !pmy_mesh_->rz_d || pmbp->nmb_thispack != 1) {
    test.Finish();
    return;
  }

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx3 = indcs.nx3;
  const int nmb = pmbp->pmhd->u0.extent_int(0);
  const int n3 = pmbp->pmhd->u0.extent_int(2);
  const int n2 = pmbp->pmhd->u0.extent_int(3);
  const int n1 = pmbp->pmhd->u0.extent_int(4);

  const Real x1min = pin->GetReal("mesh", "x1min");
  const Real x1max = pin->GetReal("mesh", "x1max");
  const Real z0 = pin->GetReal("mesh", "x3min");
  const Real zl = pin->GetReal("mesh", "x3max");
  test.CheckTrue(x1min == 0.0, "r starts on the axis (x1min = 0)");
  const Real rmax = x1max;
  const Real len = zl - z0;
  const Real dr = rmax/static_cast<Real>(nx1);
  const Real dz = len/static_cast<Real>(nx3);
  const Real pi = std::acos(-1.0);
  const int nz = pin->GetOrAddInteger("problem", "nz_mode", 1);
  const Real kr = kJ11/rmax;
  const Real kz = static_cast<Real>(nz)*pi/len;
  const Real lam_c = kr*kr + kz*kz;              // continuous -lap eigenvalue
  const Real s2 = SQR(std::sin(0.5*kz*dz));
  const Real lam_dz = (4.0/(dz*dz))*s2;          // DCT-II eigenvalue of -d2/dz2

  // The oracle's boundary assumption: J0'(kR) = -J1(j11) = 0 to round-off.
  test.CheckTrue(std::fabs(BesselJ(1, kJ11)) < 1.0e-14,
                 "J1(j_{1,1}) = 0: zero radial flux of the exact field at r = R");
  // and the series satisfies J0'' + J0'/r = -J0 (spot check at x = 1.7, A&S 9.1.1);
  // the bound is the O(h^2) = O(1e-6) error of the second difference with h = 1e-3
  {
    const Real x = 1.7, h = 1.0e-3;
    const Real j0 = BesselJ(0, x);
    const Real d2 = (BesselJ(0, x + h) - 2.0*j0 + BesselJ(0, x - h))/(h*h);
    const Real d1 = -BesselJ(1, x);
    test.CheckTrue(std::fabs(d2 + d1/x + j0) < 1.0e-6,
                   "series J0 satisfies Bessel's equation (A&S 9.1.1)");
  }

  auto rc = [&](int i) -> Real { return (static_cast<Real>(i - is) + 0.5)*dr; };
  auto zc = [&](int k) -> Real { return z0 + (static_cast<Real>(k - ks) + 0.5)*dz; };
  // phi at cell (k,i) (ghosts included: the operators overwrite them)
  auto shape = [&](int k, int i, bool radial) -> Real {
    const Real fz = std::cos(kz*(zc(k) - z0));
    return radial ? BesselJ(0, kr*rc(i))*fz : fz;
  };

  // Norms of Mo - (-lambda eps phi); `dcoef_r` = radial diffusivity for the ring closure
  using HostArr = DvceArray5D<Real>::HostMirror;
  auto norms = [&](const HostArr &mo, int n, Real lambda, Real eps, bool radial,
                   Real dcoef_r) {
    Norms out;
    Real emax = 0.0, sum_err = 0.0, sum_ex = 0.0;
    for (int k = ks; k <= ke; ++k) {
      for (int i = is; i <= ie; ++i) {
        emax = std::fmax(emax, std::fabs(lambda*eps*shape(k, i, radial)));
      }
    }
    // first-order closure of the copy ghost at r = R (see the file comment)
    const Real dphi_r = radial ? (BesselJ(0, kr*(rmax + 0.5*dr))
                                  - BesselJ(0, kr*(rmax - 0.5*dr))) : 0.0;
    for (int k = ks; k <= ke; ++k) {
      for (int i = is; i <= ie; ++i) {
        const Real ex = -lambda*eps*shape(k, i, radial);
        const Real got = mo(0, n, k, js, i);
        if (!std::isfinite(got)) { out.finite = false; continue; }
        Real err = std::fabs(got - ex);
        if (i == ie) {
          const Real dm = -(rmax/(rc(ie)*dr))*dcoef_r*eps*(dphi_r/dr)
                          *std::cos(kz*(zc(k) - z0));
          out.ringraw = std::fmax(out.ringraw, err/emax);
          err = std::fabs(got - (ex + dm));
          out.ring = std::fmax(out.ring, err/emax);
        } else {
          out.maxint = std::fmax(out.maxint, err/emax);
        }
        sum_err += err*rc(i);
        sum_ex += std::fabs(ex)*rc(i);
      }
    }
    out.l1 = sum_err/sum_ex;
    return out;
  };
  auto report = [&](const std::string &name, const Norms &e) {
    std::cout << std::setprecision(10) << "[rz_parabolic_ops_test] RESULT case=" << name
              << " nx1=" << nx1 << " nx3=" << nx3 << " maxint=" << e.maxint
              << " ring=" << e.ring << " ringraw=" << e.ringraw << " l1=" << e.l1
              << " finite=" << e.finite << std::endl;
  };

  // =============================== (F) grey FLD ======================================
  {
    const Real c_light = pin->GetOrAddReal("problem", "c_light", 1.0);
    const Real chi = pin->GetOrAddReal("problem", "chi_thick", 1.0e3);
    const Real nl = pin->GetOrAddReal("problem", "n_larsen", 2.0);
    const Real e0 = 1.0;
    const Real eps = pin->GetOrAddReal("problem", "eps_fld", 1.0e-3)*e0;
    const Real dco = c_light/(3.0*chi);
    // a-priori Larsen argument bound: |grad phi| <= k max|J1| + kz <= k + kz
    const Real rbound = eps*(kr + kz)/(chi*(e0 - eps));
    const Real lin = SQR(rbound)/18.0
                   + 0.5*chi*std::fmax(dr, dz)*rbound*SQR(rbound)/18.0;
    std::cout << "[rz_parabolic_ops_test] FLD: D=" << dco << " R_max<=" << rbound
              << " cubic (limiter+LF) relative bound=" << lin << std::endl;

    DvceArray5D<Real> e("erad", nmb, 1, n3, n2, n1);
    DvceArray5D<Real> r("rhs", nmb, 1, n3, n2, n1);
    auto h_e = Kokkos::create_mirror_view(e);
    auto h_p = Kokkos::create_mirror(r);   // copies: on a host build a mirror VIEW
    auto h_m = Kokkos::create_mirror(r);   // would alias r itself
    FLDGreyOperator op(pmbp, pin, e, c_light, chi, nl, -1.0, 1.0e-30);
    // odd part of the action in the amplitude: (M(E0 + eps phi) - M(E0 - eps phi))/2
    auto odd_action = [&](bool radial) {
      for (int sgn = 1; sgn >= -1; sgn -= 2) {
        for (int k = 0; k < n3; ++k) {
          for (int j = 0; j < n2; ++j) {
            for (int i = 0; i < n1; ++i) {
              h_e(0, 0, k, j, i) = e0 + sgn*eps*shape(k, i, radial);
            }
          }
        }
        Kokkos::deep_copy(e, h_e);
        op.ApplyBoundary(e);
        op.OperatorAction(e, r);
        Kokkos::deep_copy((sgn > 0) ? h_p : h_m, r);
      }
      for (int k = ks; k <= ke; ++k) {
        for (int i = is; i <= ie; ++i) {
          h_p(0, 0, k, js, i) = 0.5*(h_p(0, 0, k, js, i) - h_m(0, 0, k, js, i));
        }
      }
      return h_p;
    };

    // (F0) pure axial mode: exact DCT-II eigenvalue.  Bound = cubic linearisation +
    // round-off of the face differences (4 ulps of E0 per cell against the smallest
    // signal eps*4 sin^2(kz dz/2)), times a safety factor 10 for the operation count.
    Norms e_f0 = norms(odd_action(false), 0, dco*lam_dz, eps, false, dco);
    const Real tol_f0 = 10.0*(lin + 4.0*DBL_EPSILON*e0/(eps*4.0*s2));
    report("fld_axial_exact", e_f0);
    std::cout << "[rz_parabolic_ops_test] fld_axial_exact bound=" << tol_f0 << std::endl;
    test.CheckTrue(e_f0.finite, "FLD (r,z) axial mode: finite");
    test.CheckTrue(std::fmax(e_f0.maxint, e_f0.ring) < tol_f0,
                   "FLD (r,z): pure axial mode = D x DCT-II eigenvalue (x3 flux + dx3)");

    // (F) Bessel-cosine mode: closed form -D (k^2 + kz^2) eps phi
    Norms e_f = norms(odd_action(true), 0, dco*lam_c, eps, true, dco);
    report("fld", e_f);
    test.CheckTrue(e_f.finite, "FLD (r,z) Bessel-cosine mode: finite");
    // the cubic term must sit far below the truncation error it would contaminate
    test.CheckTrue(lin < 1.0e-3*e_f.l1, "FLD: limiter/LF cubic term << truncation");
  }

  // ======================= (A, P) anisotropic conduction ============================
  {
    const Real gamma = pmbp->pmhd->peos->eos_data.gamma;
    const Real gm1 = gamma - 1.0;
    const Real rho0 = 1.0, t0 = 1.0;
    const Real eps = pin->GetOrAddReal("problem", "eps_cond", 1.0e-5)*t0;
    const Real b0 = pin->GetOrAddReal("problem", "b0", 3.0e-6);
    anisocond::AnisoCondParams par;   // the aniso_conduction_test HED unit set
    par.zbar = 1.0;
    par.mi_si = braginskii::kProtonMass;
    par.lnlam = 10.0;
    par.dens_conv = 1.0e20;
    par.temp_conv = 1.0e6;
    par.bmag_conv = 1.0e2;
    par.kappa_conv = 1.0e-4;
    par.nlarsen = 2.0;
    par.vfs = pin->GetOrAddReal("problem", "vfs", 1.0);   // Larsen cap ON (inactive)
    Real kpar, kperp;
    anisocond::Conductivities(par, rho0, t0, b0, kpar, kperp);
    // Cubic term of the odd part: kappa(T0 + d) = kappa0 (1 + a1 d/T0 + a2 (d/T0)^2 ..);
    // the odd part keeps div(a2 (eps/T0)^2 phi^2 kappa0 eps grad phi) = a2 (eps/T0)^2
    // kappa0 eps (phi^2 lap phi + 2 phi |grad phi|^2).  With |phi| <= 1 and |grad phi|^2
    // <= k^2 + kz^2 = max|lap phi|, that is <= 3 |a2| (eps/T0)^2 of max|exact|.
    // a2 = kappa'' T0^2/(2 kappa) is measured from the operator's own Conductivities()
    // by a second difference (max over kappa_par and kappa_perp).
    Real a2 = 0.0;
    {
      const Real dt = 1.0e-2*t0;
      Real kp_p, kt_p, kp_m, kt_m;
      anisocond::Conductivities(par, rho0, t0 + dt, b0, kp_p, kt_p);
      anisocond::Conductivities(par, rho0, t0 - dt, b0, kp_m, kt_m);
      const Real a2p = std::fabs(kp_p - 2.0*kpar + kp_m)/(2.0*kpar)*SQR(t0/dt);
      const Real a2t = std::fabs(kt_p - 2.0*kperp + kt_m)/(2.0*kperp)*SQR(t0/dt);
      a2 = std::fmax(a2p, a2t);
    }
    // Larsen argument bound on the parallel flux: R = 3 kpar |b.grad T|/(vfs T)
    const Real rbound = 3.0*kpar*eps*(kr + kz)/(par.vfs*(t0 - eps));
    const Real lin = SQR(rbound)/18.0 + 3.0*a2*SQR(eps/t0);
    std::cout << "[rz_parabolic_ops_test] ACOND: kpar=" << kpar << " kperp=" << kperp
              << " kpar/kperp=" << kpar/kperp << " a2=" << a2 << " R_max<=" << rbound
              << " cubic relative bound=" << lin << std::endl;
    // a swapped projection must move the (A) rate by O(1): with kappa_par/kappa_perp >=
    // 10 and k^2 > 3 kz^2 here, kpar k^2 + kperp kz^2 > 2 (kperp k^2 + kpar kz^2)
    test.CheckTrue(kpar > 10.0*kperp && kr*kr > 3.0*kz*kz,
                   "kappa_par >> kappa_perp and k^2 > 3 kz^2 (a swap moves the rate)");

    const int nvar = 5;
    DvceArray5D<Real> cons("cons", nmb, nvar, n3, n2, n1);
    DvceArray5D<Real> bcc("bcc", nmb, 3, n3, n2, n1);
    DvceArray5D<Real> work("work", nmb, nvar, n3, n2, n1);
    DvceArray5D<Real> rhs("rhs", nmb, nvar, n3, n2, n1);
    auto h_c = Kokkos::create_mirror_view(cons);
    auto h_b = Kokkos::create_mirror_view(bcc);
    auto h_p = Kokkos::create_mirror(rhs);   // copies, not aliases of rhs
    auto h_m = Kokkos::create_mirror(rhs);
    AnisotropicConductionOperator op(pmbp, pin, cons, bcc, gamma, par);
    // odd part of the action; bdir: 2 = b along z-hat (B_z), 1 = b along phi-hat (B_phi)
    auto odd_action = [&](int bdir, bool radial) {
      for (int sgn = 1; sgn >= -1; sgn -= 2) {
        for (int k = 0; k < n3; ++k) {
          for (int j = 0; j < n2; ++j) {
            for (int i = 0; i < n1; ++i) {
              h_b(0, IBX, k, j, i) = 0.0;
              h_b(0, IBY, k, j, i) = (bdir == 1) ? b0 : 0.0;
              h_b(0, IBZ, k, j, i) = (bdir == 2) ? b0 : 0.0;
              const Real tc = t0 + sgn*eps*shape(k, i, radial);
              h_c(0, IDN, k, j, i) = rho0;
              h_c(0, IM1, k, j, i) = 0.0;
              h_c(0, IM2, k, j, i) = 0.0;
              h_c(0, IM3, k, j, i) = 0.0;
              h_c(0, IEN, k, j, i) = rho0*tc/gm1 + 0.5*b0*b0;
            }
          }
        }
        Kokkos::deep_copy(cons, h_c);
        Kokkos::deep_copy(bcc, h_b);
        Kokkos::deep_copy(work, cons);
        op.ApplyBoundary(work);
        op.OperatorAction(work, rhs);
        Kokkos::deep_copy((sgn > 0) ? h_p : h_m, rhs);
      }
      // the operator evolves IEN only: every other component of M is exactly zero
      Real other = 0.0;
      for (int n = 0; n < nvar; ++n) {
        for (int k = ks; k <= ke; ++k) {
          for (int i = is; i <= ie; ++i) {
            if (n != IEN) {
              other = std::fmax(other, std::fabs(h_p(0, n, k, js, i)));
            } else {
              h_p(0, n, k, js, i) = 0.5*(h_p(0, n, k, js, i) - h_m(0, n, k, js, i));
            }
          }
        }
      }
      test.CheckTrue(other == 0.0, "ACOND: M = 0 in every component but IEN");
      return h_p;
    };
    // round-off of T = gm1 (E - B^2/2)/rho: ~ulps of E per cell, in T units
    const Real tround = 4.0*DBL_EPSILON*gm1*(rho0*t0/gm1 + 0.5*b0*b0)/rho0;

    // (A0) b = z-hat, pure axial mode: exact kappa_par x DCT-II eigenvalue
    Norms e_a0 = norms(odd_action(2, false), IEN, kpar*lam_dz, eps, false, kperp);
    const Real tol_a0 = 10.0*(lin + tround/(eps*4.0*s2));
    report("acond_bz_axial_exact", e_a0);
    std::cout << "[rz_parabolic_ops_test] acond_bz_axial_exact bound=" << tol_a0
              << std::endl;
    test.CheckTrue(e_a0.finite, "ACOND b=z axial mode: finite");
    test.CheckTrue(std::fmax(e_a0.maxint, e_a0.ring) < tol_a0,
                   "ACOND (r,z) b=z: axial mode = kappa_par x DCT-II eigenvalue");

    // (A) b = z-hat, Bessel-cosine mode: -(kperp k^2 + kpar kz^2) eps phi
    Norms e_a = norms(odd_action(2, true), IEN, kperp*kr*kr + kpar*kz*kz, eps, true,
                      kperp);
    report("acond_bz", e_a);
    test.CheckTrue(e_a.finite, "ACOND b=z Bessel-cosine mode: finite");
    test.CheckTrue(lin < 1.0e-3*e_a.l1, "ACOND b=z: cubic term << truncation");

    // (P) b = phi-hat, Bessel-cosine mode: -kperp (k^2 + kz^2) eps phi
    Norms e_p = norms(odd_action(1, true), IEN, kperp*lam_c, eps, true, kperp);
    report("acond_bphi", e_p);
    test.CheckTrue(e_p.finite, "ACOND b=phi Bessel-cosine mode: finite");
    test.CheckTrue(lin < 1.0e-3*e_p.l1, "ACOND b=phi: cubic term << truncation");
  }

  // ===================== (L) alpha-particle energy diffusion (#427) ====================
  // hed::AlphaDiffusionOperator with a constant D and the free-streaming limiter off
  // (v_alpha = 0) is the linear operator M(E) = div(D grad E) on the same three-point
  // finite-volume stencil, so the closed forms are those of (F): D x DCT-II eigenvalue
  // for the pure axial mode (exact up to round-off; no linearisation term) and
  // -D (k^2 + kz^2) eps phi for the Bessel-cosine mode (O(h^2), gated in the wrapper).
  //
  // #427: before the fix ApplyBoundary ran its x2 pass whenever !one_d, i.e. also in the
  // (r,z) mode, where nx2 = 1 has no x2 ghosts: it wrote u(m,ia,k,js-1-g,i) and
  // u(m,ia,k,je+1+g,i), which with LayoutRight are the neighbouring k rows of component
  // ia (and, at k = 0 / n3-1, the last / first rows of components ia-1 / ia+1).  The
  // field here is a 3-component array with E in component ia = 1 and the other two
  // filled with a sentinel; the sentinel must survive bit for bit (memory safety), and
  // the axial-mode check fails if the k rows are overwritten.  With axisymmetric = false
  // the old OperatorAction also took the x2 flux pass (reading u(j = js-1)); in (r,z) the
  // flag has nothing to act on, so both settings must give bit-identical actions.
  {
    const Real e0 = 1.0;
    const Real eps = pin->GetOrAddReal("problem", "eps_alpha", 1.0e-3)*e0;
    const Real dco = pin->GetOrAddReal("problem", "d_alpha", 2.5e-2);
    const Real sentinel = -7.25;   // exactly representable, never produced by the op
    const int nva = 3, ia = 1;
    DvceArray5D<Real> ea("ealpha", nmb, nva, n3, n2, n1);
    DvceArray5D<Real> ra("rhs_alpha", nmb, nva, n3, n2, n1);
    DvceArray5D<Real> da("dalpha", nmb, 1, n3, n2, n1);
    Kokkos::deep_copy(da, dco);    // ghosts included: no coefficient sync needed
    auto h_e = Kokkos::create_mirror(ea);
    auto h_p = Kokkos::create_mirror(ra);   // copies, not aliases
    auto h_m = Kokkos::create_mirror(ra);
    // odd part of the action for axisymmetric = axi; also checks the sentinels
    auto odd_action = [&](bool axi, bool radial, bool &sentinel_ok) {
      hed::AlphaDiffusionOperator op(pmbp, pin, ea, ia, da, 0.0, axi, 20000, 0.0);
      sentinel_ok = true;
      for (int sgn = 1; sgn >= -1; sgn -= 2) {
        for (int n = 0; n < nva; ++n) {
          for (int k = 0; k < n3; ++k) {
            for (int j = 0; j < n2; ++j) {
              for (int i = 0; i < n1; ++i) {
                h_e(0, n, k, j, i) = (n == ia) ? e0 + sgn*eps*shape(k, i, radial)
                                               : sentinel;
              }
            }
          }
        }
        Kokkos::deep_copy(ea, h_e);
        op.ApplyBoundary(ea);
        op.OperatorAction(ea, ra);
        Kokkos::deep_copy(h_e, ea);
        for (int n = 0; n < nva; ++n) {
          if (n == ia) continue;
          for (int k = 0; k < n3; ++k) {
            for (int j = 0; j < n2; ++j) {
              for (int i = 0; i < n1; ++i) {
                if (h_e(0, n, k, j, i) != sentinel) { sentinel_ok = false; }
              }
            }
          }
        }
        Kokkos::deep_copy((sgn > 0) ? h_p : h_m, ra);
      }
      // the operator acts on component ia only: every other component of M is 0
      for (int n = 0; n < nva; ++n) {
        for (int k = ks; k <= ke; ++k) {
          for (int i = is; i <= ie; ++i) {
            if (n != ia && h_p(0, n, k, js, i) != 0.0) { sentinel_ok = false; }
          }
        }
      }
      auto out = Kokkos::create_mirror(ra);
      for (int k = ks; k <= ke; ++k) {
        for (int i = is; i <= ie; ++i) {
          out(0, ia, k, js, i) = 0.5*(h_p(0, ia, k, js, i) - h_m(0, ia, k, js, i));
        }
      }
      return out;
    };

    // (L0) pure axial mode: exact; round-off bound as (F0) with no linearisation term
    bool sent_a0 = false, sent_n0 = false;
    auto mo_a0 = odd_action(true, false, sent_a0);
    auto mo_n0 = odd_action(false, false, sent_n0);
    Norms e_l0 = norms(mo_a0, ia, dco*lam_dz, eps, false, dco);
    const Real tol_l0 = 10.0*(4.0*DBL_EPSILON*e0/(eps*4.0*s2));
    report("alpha_axial_exact", e_l0);
    std::cout << "[rz_parabolic_ops_test] alpha_axial_exact bound=" << tol_l0
              << std::endl;
    test.CheckTrue(sent_a0 && sent_n0, "ALPHA (r,z): ApplyBoundary/OperatorAction leave "
                   "the other components untouched (no j out of range, #427)");
    test.CheckTrue(e_l0.finite, "ALPHA (r,z) axial mode: finite");
    test.CheckTrue(std::fmax(e_l0.maxint, e_l0.ring) < tol_l0,
                   "ALPHA (r,z): pure axial mode = D x DCT-II eigenvalue "
                   "(x3 flux + dx3)");

    // (L) Bessel-cosine mode: closed form -D (k^2 + kz^2) eps phi
    bool sent_a = false, sent_n = false;
    auto mo_a = odd_action(true, true, sent_a);
    auto mo_n = odd_action(false, true, sent_n);
    Norms e_l = norms(mo_a, ia, dco*lam_c, eps, true, dco);
    report("alpha", e_l);
    test.CheckTrue(sent_a && sent_n, "ALPHA (r,z) Bessel-cosine: other components "
                   "untouched (#427)");
    test.CheckTrue(e_l.finite, "ALPHA (r,z) Bessel-cosine mode: finite");
    // axisymmetric = false has no azimuthal direction to act on in (r,z)
    bool same = true;
    for (int k = ks; k <= ke; ++k) {
      for (int i = is; i <= ie; ++i) {
        if (mo_a(0, ia, k, js, i) != mo_n(0, ia, k, js, i) ||
            mo_a0(0, ia, k, js, i) != mo_n0(0, ia, k, js, i)) { same = false; }
      }
    }
    test.CheckTrue(same, "ALPHA (r,z): axisymmetric = true/false give bit-identical "
                   "actions (x2 inactive, no x2 flux pass, #427)");
  }

  test.Finish();
}
