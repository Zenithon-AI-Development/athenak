//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resb_ohmic_split_test.cpp
//! \brief Unit test (#280): the resb Ohmic heat deposit is the LOCAL eta J^2, not the
//!  per-cell field-energy drop, and total energy is still conserved to round-off.
//!
//!  The pgen seeds an axisymmetric B_phi(r) on b0.x2f (phi-uniform, z-uniform), a
//!  uniform gas and electron energy, a chosen eta(r), then runs ONE real coupled resb
//!  super-step through MHD::ResbSuperstep (copy-in, RKL2 step, write-back + deposit; the
//!  same function the Lie task and the Strang half call) with an explicit dt.  The heat
//!  per cell is the electron-energy gain.  In-binary checks (exact identities):
//!   (C1) ions unchanged: dIEN - d(B^2/2) - de_ele = 0 per cell;
//!   (C2) energy closure: sum V (d(B^2/2) + q) = 0 to round-off when no field reaches
//!        the outer wall (problem/check_closure; the compact-bump leg);
//!   (C3) problem/require_positive: q >= -1e-12 max q in every cell.
//!  Each rank writes its active cells of the first (phi, z) row to
//!  resb_ohmic_profile.<rank>.txt: r, q, q_legacy = 1/2(b_old^2 - b_new^2), b_old,
//!  b_new.  The Python wrapper (test_unit_resb_ohmic_split_cpu.py) compares q with the
//!  analytic time-integrated eta J_z^2 of the Bessel-mode solution.
//!
//!  problem/profile: bessel2 -> B = J1(k1 r) - a J1(k2 r) (B = 0 at r = R; two decaying
//!  modes, so |B| GROWS where the faster mode cancelled the slower one);
//!  bump -> compact (1 - s^2)^3 bump at r0 (field never reaches the walls).
//!  problem/eta_contrast: eta = eta0 for r < r_eta, eta0*contrast beyond.
//!  problem/curl: the variable-eta curl form (EnableVariableEta, as resb_eta_local does).

#include <math.h>   // POSIX j1 (Bessel J_1)
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "driver/parabolic_integrator.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
Real GlobalSum(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return v;
}
Real GlobalMax(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return v;
}
Real GlobalMin(Real v) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
  return v;
}
}  // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  (void)restart;
  unit_test::UnitTest test("resb_ohmic_split_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  test.CheckTrue(pmhd != nullptr && pmhd->presb_op != nullptr && pmhd->resb_couple_b0
                 && pmhd->resb_deposit_heat, "coupled resb with heat deposit enabled");
  if (pmhd == nullptr || pmhd->presb_op == nullptr) { test.Finish(); return; }
  test.CheckTrue(pmbp->pcoord->coord_system == CoordSystem::cylindrical, "cylindrical");

  const std::string prof = pin->GetOrAddString("problem", "profile", "bessel2");
  const Real amp2 = pin->GetOrAddReal("problem", "a2", 0.6);
  const Real r0 = pin->GetOrAddReal("problem", "r0", 0.5);
  const Real w0 = pin->GetOrAddReal("problem", "w0", 0.2);
  const Real eta0 = pin->GetOrAddReal("problem", "eta0", 1.0e-2);
  const Real contrast = pin->GetOrAddReal("problem", "eta_contrast", 1.0);
  const Real r_eta = pin->GetOrAddReal("problem", "r_eta", 0.45);
  // eta = eta0*contrast on r_eta <= r < r_eta2 (a resistive shell), eta0 elsewhere
  const Real r_eta2 = pin->GetOrAddReal("problem", "r_eta2", 1.0e30);
  const bool curl = pin->GetOrAddBoolean("problem", "curl", false);
  const Real dt = pin->GetReal("problem", "dt_super");
  // n_steps > 1: cover the same time dt with n_steps equal super-steps (the resolved
  // reference of the stiff leg); the heat q is then the total over all of them.
  const int n_steps = pin->GetOrAddInteger("problem", "n_steps", 1);
  const bool check_closure = pin->GetOrAddBoolean("problem", "check_closure", false);
  const bool require_pos = pin->GetOrAddBoolean("problem", "require_positive", false);
  const Real x1max_g = pin->GetReal("mesh", "x1max");
  const Real k1 = 3.8317059702075123/x1max_g, k2 = 7.0155866698156188/x1max_g;
  const int iprof = (prof == "bump") ? 1 : 0;

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  const int nmb = pmbp->nmb_thispack, nmb1 = nmb - 1;
  const int eele = pmhd->nmhd;
  auto size = pmbp->pmb->mb_size;
  auto b1f = pmhd->b0.x1f;
  auto b2f = pmhd->b0.x2f;
  auto b3f = pmhd->b0.x3f;
  auto u = pmhd->u0;
  auto eta = pmhd->eta_resb;

  // ---- seed: B_phi(r) on every x2-face (incl. ghosts), uniform gas, eta(r) everywhere
  Kokkos::deep_copy(b1f, 0.0);
  Kokkos::deep_copy(b3f, 0.0);
  {  // host fill (POSIX ::j1, the order-1 Bessel function J_1)
    auto hb2 = Kokkos::create_mirror_view(b2f);
    for (int m = 0; m < nmb; ++m) {
      for (int k = 0; k < b2f.extent_int(1); ++k) {
        for (int j = 0; j < b2f.extent_int(2); ++j) {
          for (int i = 0; i < b2f.extent_int(3); ++i) {
            Real r = CellCenterX(i-is, nx1, size.h_view(m).x1min, size.h_view(m).x1max);
            Real b;
            if (iprof == 1) {
              Real s = (r - r0)/w0;
              b = (std::fabs(s) < 1.0) ? (1.0 - s*s)*(1.0 - s*s)*(1.0 - s*s) : 0.0;
            } else {
              Real ar = std::fabs(r);
              b = ::j1(k1*ar) - amp2*::j1(k2*ar);
              if (r < 0.0) { b = -b; }
            }
            hb2(m,k,j,i) = b;
          }
        }
      }
    }
    Kokkos::deep_copy(b2f, hb2);
  }
  par_for("seed_eta", DevExeSpace(), 0, nmb1, 0, eta.extent_int(1)-1,
          0, eta.extent_int(2)-1, 0, eta.extent_int(3)-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real r = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real ar = Kokkos::fabs(r);
    eta(m,k,j,i) = (ar < r_eta || ar >= r_eta2) ? eta0 : eta0*contrast;
  });
  Kokkos::deep_copy(u, 0.0);
  par_for("seed_u", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u(m,IDN,k,j,i) = 1.0;
    u(m,IEN,k,j,i) = 10.0;
    u(m,eele,k,j,i) = 1.0;
  });
  if (curl) { pmhd->presb_op->EnableVariableEta(true); }

  // ---- snapshot, one real coupled super-step, compare
  DvceArray5D<Real> u_old("u_old", u.extent_int(0), u.extent_int(1), u.extent_int(2),
                          u.extent_int(3), u.extent_int(4));
  DvceArray4D<Real> b_old("b_old", b2f.extent_int(0), b2f.extent_int(1),
                          b2f.extent_int(2), b2f.extent_int(3));
  Kokkos::deep_copy(u_old, u);
  Kokkos::deep_copy(b_old, b2f);
  parabolic::ParabolicIntegrator integ(parabolic::ParabolicMethod::sts);
  Real frac_rep = 0.0;
  for (int n = 0; n < n_steps; ++n) {
    pmhd->ResbSuperstep(integ, *pmhd->presb_op, dt/static_cast<Real>(n_steps));
    const Real fr = pmhd->presb_op->repair_fraction();
    frac_rep = (fr < 0.0 || frac_rep < 0.0) ? -1.0 : std::fmax(frac_rep, fr);
  }

  auto hu = Kokkos::create_mirror_view_and_copy(HostMemSpace(), u);
  auto huo = Kokkos::create_mirror_view_and_copy(HostMemSpace(), u_old);
  auto hb = Kokkos::create_mirror_view_and_copy(HostMemSpace(), b2f);
  auto hbo = Kokkos::create_mirror_view_and_copy(HostMemSpace(), b_old);
  auto hsize = size.h_view;

  Real ion_res = 0.0, sum_close = 0.0, sum_q = 0.0, qmax = 0.0, qmin = 1.0e300;
  Real qlegmin = 1.0e300;
  for (int m = 0; m < nmb; ++m) {
    Real dx1 = hsize(m).dx1, dx2 = hsize(m).dx2, dx3 = hsize(m).dx3;
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          Real r = CellCenterX(i-is, nx1, hsize(m).x1min, hsize(m).x1max);
          Real vol = r*dx1*dx2*dx3;
          Real deb = 0.5*(hb(m,k,j,i)*hb(m,k,j,i) - hbo(m,k,j,i)*hbo(m,k,j,i));
          Real q = hu(m,eele,k,j,i) - huo(m,eele,k,j,i);
          Real dien = hu(m,IEN,k,j,i) - huo(m,IEN,k,j,i);
          ion_res = std::fmax(ion_res, std::fabs(dien - deb - q));
          sum_close += vol*(deb + q);
          sum_q += vol*q;
          qmax = std::fmax(qmax, q);
          qmin = std::fmin(qmin, q);
          qlegmin = std::fmin(qlegmin, -deb);
        }
      }
    }
  }
  ion_res = GlobalMax(ion_res);
  sum_close = GlobalSum(sum_close);
  sum_q = GlobalSum(sum_q);
  qmax = GlobalMax(qmax);
  qmin = GlobalMin(qmin);
  qlegmin = GlobalMin(qlegmin);

  // profile of the first (phi, z) row of every local block
  {
    char fname[64];
    std::snprintf(fname, sizeof(fname), "resb_ohmic_profile.%d.txt",
                  global_variable::my_rank);
    FILE *fp = std::fopen(fname, "w");
    for (int m = 0; m < nmb; ++m) {
      for (int i = is; i <= ie; ++i) {
        Real r = CellCenterX(i-is, nx1, hsize(m).x1min, hsize(m).x1max);
        Real bo = hbo(m,ks,js,i), bn = hb(m,ks,js,i);
        Real q = hu(m,eele,ks,js,i) - huo(m,eele,ks,js,i);
        std::fprintf(fp, "%.17e %.17e %.17e %.17e %.17e\n", r, q,
                     0.5*(bo*bo - bn*bn), bo, bn);
      }
    }
    std::fclose(fp);
  }
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(10) << "### resb_ohmic: sum_q=" << sum_q
              << " closure=" << sum_close << " qmin=" << qmin << " qmax=" << qmax
              << " legacy_qmin=" << qlegmin << " ion_res=" << ion_res
              << " repair_fraction=" << frac_rep
              << std::endl;
  }

  test.CheckTrue(sum_q > 0.0, "positive total Ohmic heat");
  // round-off per super-step, accumulated over n_steps steps
  test.CheckTrue(ion_res <= 1.0e-13*(1.0 + qmax)*n_steps,
                 "(C1) ions unchanged: dIEN = d(B^2/2) + de_ele per cell");
  if (check_closure) {
    test.CheckTrue(std::fabs(sum_close) <= 1.0e-12*sum_q,
                   "(C2) sum V (dE_B + q) = 0 to round-off, |closure|/sum_q = "
                   + std::to_string(std::fabs(sum_close)/sum_q));
  }
  if (require_pos) {
    test.CheckTrue(qmin >= -1.0e-12*qmax, "(C3) q >= 0 in every cell, qmin/qmax = "
                   + std::to_string(qmin/qmax));
  }
  test.Finish();
}
