//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resb_driven_outer_test.cpp
//  \brief Unit test (#276): in the coupled resb path (resb_couple_b0) the resistive B_phi
//  operator takes its outer-x1 ghost from the live b0's driven boundary, so resistivity
//  does not drain a circuit-held field out through the outer face.
//
//  THE BUG.  ResistiveBphiOperator::ApplyBoundary filled the outer-x1 ghost with
//  -B_phi(ie), i.e. B_phi = 0 at the outer face, in every run.  In a circuit-driven run
//  the outer value is mu0 I/(2 pi R), not 0, so the operator carried E_z = 2 eta B/dx out
//  of the outer face and removed the drive field (tau = dx^2/eta per step).
//
//  ORACLE (analytic, exact discrete null mode).  With uniform eta the field B_phi = C r
//  (uniform axial current density J_z = 2C) is a steady state of
//      dB/dt = (1/r) d_r(r eta d_r B) - eta B/r^2,
//  and also of the DISCRETE operator: the face gradient of a linear profile is exactly C,
//  so the conservative radial divergence gives -eta C/x1v, which the -eta B/r^2 term
//  cancels to round-off; the r=0 antisymmetric ghost -C x1v(is) is the same linear
//  extension.  So when the outer ghost carries the driven boundary value C r_g (seeded
//  into b0.x2f's outer ghost cells by the user BC this test enrolls, as the circuit BC
//  would), the coupled step
//  (CoupleResbBphiFromB0 -> RKL2 super-step -> CoupleResbBphiToB0) must leave b0.x2f
//  unchanged to round-off, however large eta*dt/dx^2 is.  With the old B_phi=0 ghost the
//  outer cells lose O(1) of their field in one super-step (the RED discriminator).
//
//  ANNULUS (#295 item 3).  With x1min > 0 and a user inner-x1 BC (an inner conductor
//  carrying current), the same user BC also fills b0's INNER ghost with the profile.
//  The coupled operator must take that ghost too: the antisymmetric fill (B_phi = 0 at
//  r_min) is the axis ghost and only right at r = 0.  The same B = C r and core +
//  vacuum legs must then hold to round-off at both radial faces.  (Only the B = C r leg
//  tests the inner face: in the core + vacuum leg the inner face lies in the eta = 0
//  core, so its E_z is 0 whatever the ghost holds.)
//
//  Runs all checks in UserProblem (nlim = 0) and exits.  Built/run by
//  tst/test_suite/unit_tests/test_unit_resb_driven_outer_cpu.py (single block and a
//  radially decomposed mesh, so internal block faces keep the neighbour exchange).

#include <cmath>
#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "mhd/mhd.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "driver/parabolic_integrator.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

namespace {
// outer ghost profile of the user BC below: g_core_a <= 0 -> B_phi = C r_g (C = 1);
// g_core_a > 0 -> the vacuum field outside a current core of radius a, B_phi = a^2/r_g.
Real g_core_a = -1.0;

//! user outer-x1 BC standing in for the circuit drive: cell-centred ghosts by outflow,
//! the B_phi ghost at the driven value C r_g (uniform-current field), B_r/B_z outflow.
//! On an annulus (#295) a user inner-x1 face is filled the same way (an inner conductor
//! whose current sets B_phi at r_min).
void DrivenLinearBphiBC(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int ng = indcs.ng, ie = indcs.ie, is = indcs.is, nx1 = indcs.nx1;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  const int nmb = pmbp->nmb_thispack;
  const int nvar = pmbp->pmhd->nmhd + pmbp->pmhd->nscalars;
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  auto &size = pmbp->pmb->mb_size;
  auto u0 = pmbp->pmhd->u0;
  auto b0 = pmbp->pmhd->b0;
  const Real a = g_core_a;
  par_for("rdo_bc", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1,
  KOKKOS_LAMBDA(int m, int k, int j) {
    if (mb_bcs.d_view(m,BoundaryFace::outer_x1) != BoundaryFlag::user) { return; }
    for (int g = 0; g < ng; ++g) {
      for (int n = 0; n < nvar; ++n) { u0(m,n,k,j,ie+1+g) = u0(m,n,k,j,ie); }
      Real r_g = CellCenterX(ie+1+g-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real bg = (a > 0.0) ? a*a/r_g : r_g;               // C = 1
      b0.x2f(m,k,j,ie+1+g) = bg;
      if (j == n2-1) { b0.x2f(m,k,j+1,ie+1+g) = bg; }
      b0.x1f(m,k,j,ie+2+g) = b0.x1f(m,k,j,ie+1);
      b0.x3f(m,k,j,ie+1+g) = b0.x3f(m,k,j,ie);
      if (k == n3-1) { b0.x3f(m,k+1,j,ie+1+g) = b0.x3f(m,k+1,j,ie); }
    }
  });
  par_for("rdo_bc_in", DevExeSpace(), 0, nmb-1, 0, n3-1, 0, n2-1,
  KOKKOS_LAMBDA(int m, int k, int j) {
    if (mb_bcs.d_view(m,BoundaryFace::inner_x1) != BoundaryFlag::user) { return; }
    for (int g = 0; g < ng; ++g) {
      for (int n = 0; n < nvar; ++n) { u0(m,n,k,j,is-1-g) = u0(m,n,k,j,is); }
      Real r_g = CellCenterX(-1-g, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real bg = (a > 0.0) ? ((r_g < a) ? r_g : a*a/r_g) : r_g;   // C = 1
      b0.x2f(m,k,j,is-1-g) = bg;
      if (j == n2-1) { b0.x2f(m,k,j+1,is-1-g) = bg; }
      b0.x1f(m,k,j,is-1-g) = b0.x1f(m,k,j,is);
      b0.x3f(m,k,j,is-1-g) = b0.x3f(m,k,j,is);
      if (k == n3-1) { b0.x3f(m,k+1,j,is-1-g) = b0.x3f(m,k+1,j,is); }
    }
  });
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief #276 coupled resb outer-ghost unit test.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_bcs_func = DrivenLinearBphiBC;
  unit_test::UnitTest test("resb_driven_outer_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  test.CheckTrue(pmhd != nullptr, "MHD package constructed");
  if (pmhd == nullptr) { test.Finish(); return; }
  test.CheckTrue(pmbp->pcoord->coord_system == CoordSystem::cylindrical,
                 "cylindrical coordinate system");
  test.CheckTrue(pmhd->presb_op != nullptr && pmhd->resb_couple_b0,
                 "resb operator split + resb_couple_b0 on (the coupled path under test)");
  if (pmhd->presb_op == nullptr || !pmhd->resb_couple_b0) { test.Finish(); return; }
  test.CheckTrue(pmhd->presb_op->driven_outer_ghosts(),
                 "coupled resb uses the driven outer ghost (not the B_phi=0 node)");

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto size = pmbp->pmb->mb_size;
  const Real C = 1.0;                       // B_phi = C r  (J_z = 2C uniform)
  const Real R = pin->GetReal("mesh", "x1max");

  // ---- seed: B_r = B_z = 0, B_phi = C r on EVERY x2 face incl. the radial ghosts (the
  // outer ghosts are the "driven" boundary value a circuit BC would impose); a static,
  // hot, uniform gas so the energy bookkeeping of the write-back stays positive.
  auto b2f = pmhd->b0.x2f;
  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  {
    const int n3 = b2f.extent_int(1), n2 = b2f.extent_int(2), n1 = b2f.extent_int(3);
    // active faces: C r.  Radial ghosts: junk (999 / -777), so the test proves internal
    // block faces come from the neighbour exchange and the outer face from the user BC.
    par_for("seed_b2f", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      b2f(m,k,j,i) = (i < is) ? 999.0 : ((i > ie) ? -777.0 : C*r);
    });
  }
  DrivenLinearBphiBC(pmy_mesh_);   // the user (circuit) BC fills the true outer ghosts
  auto u = pmhd->u0;
  Kokkos::deep_copy(u, 0.0);
  const int nsc = pmhd->nscalars;
  const int nmhd = pmhd->nmhd;
  par_for("seed_u", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u(m,IDN,k,j,i) = 1.0;
    u(m,IEN,k,j,i) = 100.0;
    for (int n = 0; n < nsc; ++n) { u(m,nmhd+n,k,j,i) = 10.0; }
  });

  // ---- the coupled resb step, exactly as MHD::ResistiveBphi runs it, with a super-step
  // far longer than the outer-cell resistive time dx^2/eta.
  parabolic::ParabolicIntegrator integ;
  integ.SetFromInput(pin);
  const Real dt_exp = pmhd->presb_op->ExplicitStableDt();
  const Real dt = 50.0*dt_exp;
  const int nsteps = 4;
  for (int n = 0; n < nsteps; ++n) {
    pmhd->ResbSuperstep(integ, *pmhd->presb_op, dt);   // copy-in, step, write-back
  }

  // ---- check: b0.x2f still C r on every active face; the outer cell most of all.
  const Real R0 = pin->GetReal("mesh", "x1min");
  Real maxerr = 0.0, outer_err = 0.0, inner_err = 0.0;
  Kokkos::parallel_reduce("resb_outer_check",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &lmax, Real &lout, Real &lin) {
      Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real e = Kokkos::fabs(b2f(m,k,j,i) - C*r);
      if (!(e < 1.0e30)) { e = 1.0e30; }           // NaN/Inf -> fail loudly
      if (e > lmax) { lmax = e; }
      if (i == ie && size.d_view(m).x1max == R && e > lout) { lout = e; }
      if (i == is && size.d_view(m).x1min == R0 && e > lin) { lin = e; }
    }, Kokkos::Max<Real>(maxerr), Kokkos::Max<Real>(outer_err),
       Kokkos::Max<Real>(inner_err));
  std::cout << "### resb_driven_outer_test: eta*dt/dx^2 ~ " << dt/dt_exp
            << "x explicit; max|dB|/(C R) = " << maxerr/(C*R)
            << ", outer cell |dB|/(C R) = " << outer_err/(C*R)
            << ", inner cell |dB|/(C R) = " << inner_err/(C*R) << std::endl;
  test.CheckTrue(integ.NumStages(dt, dt_exp) > 2, "super-step spans many RKL2 stages");
  test.CheckNear(outer_err, 0.0, 0.0, 1.0e-10*C*R,
                 "outer cell keeps its driven B_phi (no drain through the outer face)");
  test.CheckNear(inner_err, 0.0, 0.0, 1.0e-10*C*R,
                 "inner cell keeps its B_phi (axis ghost at r=0, b0 ghost on annulus)");
  test.CheckNear(maxerr, 0.0, 0.0, 1.0e-10*C*R,
                 "B_phi = C r (uniform J_z) is held to round-off on every active face");

  // ---- nocurrent (vacuum) mode: the outer ghost is the live 1/r extension of B(ie) ----
  pmhd->presb_op->SetOuterVacuumGhosts(true);
  pmhd->CoupleResbBphiFromB0();
  pmhd->presb_op->ApplyBoundary(pmhd->bphi);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->bphi);
  Real vac_err = 0.0;
  for (int m = 0; m <= nmb1; ++m) {
    if (size.h_view(m).x1max != R) { continue; }
    Real r_ie = CellCenterX(nx1-1, nx1, size.h_view(m).x1min, size.h_view(m).x1max);
    for (int g = 0; g < indcs.ng; ++g) {
      Real r_g = CellCenterX(nx1+g, nx1, size.h_view(m).x1min, size.h_view(m).x1max);
      vac_err = std::fmax(vac_err, std::fabs(hb(m,0,ks,js,ie+1+g)
                                             - hb(m,0,ks,js,ie)*r_ie/r_g));
    }
  }
  pmhd->presb_op->SetOuterVacuumGhosts(false);
  test.CheckNear(vac_err, 0.0, 0.0, 1.0e-14*C*R,
                 "nocurrent mode: outer ghost = B(ie) r_ie/r_g (live 1/r extension)");

  // ---- variable-eta leg (the #276 issue's acceptance test, with the #207 curl form):
  // a current core B = C r (r < a, eta = 0) inside a vacuum field B = C a^2/r (J_z = 0)
  // whose eta is large and steps by 1e3 at r = 0.75 R.  In the variable-eta (curl) form
  // the face E_z = eta_f (r_i B_i - r_{i-1} B_{i-1})/(r_f dr) is 0 on every face: r B is
  // constant in the vacuum, and the harmonic face eta is 0 next to the core.  With the
  // driven outer ghost C a^2/r_g the outer face carries E_z = 0 too, so the field must
  // stay fixed to round-off; the old B_phi = 0 ghost drains the outer cell at the large
  // eta.  a = 0.5 R and 0.75 R are cell faces of the 64-cell grid.
  {
    const Real a = 0.5*R, eta0 = pin->GetReal("mhd", "resb_eta");
    g_core_a = a;
    auto bprof = KOKKOS_LAMBDA(Real r) { return (r < a) ? C*r : C*a*a/r; };
    {
      const int n3 = b2f.extent_int(1), n2 = b2f.extent_int(2), n1 = b2f.extent_int(3);
      par_for("seed_b2f_vac", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        b2f(m,k,j,i) = (i < is) ? 999.0 : ((i > ie) ? -777.0 : bprof(r));
      });
    }
    DrivenLinearBphiBC(pmy_mesh_);
    auto eta = pmhd->eta_resb;
    const int e3 = eta.extent_int(1), e2 = eta.extent_int(2), e1 = eta.extent_int(3);
    par_for("seed_eta_vac", DevExeSpace(), 0, nmb1, 0, e3-1, 0, e2-1, 0, e1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      eta(m,k,j,i) = (r < a) ? 0.0 : ((r < 0.75*R) ? eta0 : 1.0e3*eta0);
    });
    pmhd->presb_op->EnableVariableEta(true);
    const Real dtv_exp = pmhd->presb_op->ExplicitStableDt();
    const Real dtv = 50.0*dtv_exp;
    for (int n = 0; n < nsteps; ++n) {
      pmhd->ResbSuperstep(integ, *pmhd->presb_op, dtv);
    }
    pmhd->presb_op->EnableVariableEta(false);
    g_core_a = -1.0;
    Real verr = 0.0, vout = 0.0;
    Kokkos::parallel_reduce("resb_vac_check",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                    Real &lmax, Real &lout) {
        Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real e = Kokkos::fabs(b2f(m,k,j,i) - bprof(r));
        if (!(e < 1.0e30)) { e = 1.0e30; }
        if (e > lmax) { lmax = e; }
        if (i == ie && size.d_view(m).x1max == R && e > lout) { lout = e; }
      }, Kokkos::Max<Real>(verr), Kokkos::Max<Real>(vout));
    const Real bR = C*a*a/R;
    std::cout << "### resb_driven_outer_test (variable eta, vacuum 1/r): max|dB|/B(R) = "
              << verr/bR << ", outer cell |dB|/B(R) = " << vout/bR << std::endl;
    test.CheckNear(vout, 0.0, 0.0, 1.0e-10*bR,
                   "variable eta: vacuum 1/r field keeps its outer cell under eta x1e3");
    test.CheckNear(verr, 0.0, 0.0, 1.0e-10*bR,
                   "variable eta: core + vacuum 1/r field held on every active face");
  }

  test.Finish();
  std::exit(EXIT_SUCCESS);
}
