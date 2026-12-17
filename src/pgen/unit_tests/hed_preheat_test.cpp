//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_preheat_test.cpp
//  \brief Driver-integrated unit test for the constant-rate laser preheat deposition
//  (issue #235, Ellison et al. 2025 sec. 2.1.3; srcterms/hed_sources.hpp).
//
//  The pgen seeds a static, field-free, uniform ideal-gas cylinder (rho0, p0) with an
//  electron-energy scalar e_ele = fele0*e_int, enrolls a finalize hook, and lets the
//  driver integrate with the <preheat> block active (deposition rate q over a radius,
//  axial extent and time window).  The finalize hook checks, against values the Python
//  wrapper computes INDEPENDENTLY from the deck parameters (problem/expect_*):
//
//   (1) the deposited-energy tally equals the analytic rate x window x overlap volume,
//       q * Delta_t * pi R^2 H * (Delta_phi/2 pi)  (problem/expect_edep);
//   (2) the conserved total energy rises by exactly that amount (round-off): the box is
//       closed (axis + reflecting outer wall + periodic phi/z), so the preheat is the
//       only energy change;
//   (3) uniform leg (problem/uniform=true, R beyond the box): the state stays static and
//       uniform and EVERY cell reaches the analytic internal energy e0 + q Delta_t, i.e.
//       the analytic temperature T = (gamma-1) e/rho; the electron scalar rises by
//       exactly f_ele q Delta_t (problem/expect_eint, problem/expect_eele).
//
//  ORACLE (ADR-0008): closed-form deposition integrals and the energy identity.
//  Built/run by tst/test_suite/unit_tests/test_unit_hed_preheat_cpu.py.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/cell_locations.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "srcterms/hed_sources.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
Real g_e0 = 0.0;          //!< initial volume-integrated total energy
Real g_s0 = 0.0;          //!< initial volume-integrated electron energy e_ele

Real GlobalSum(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return global;
}

//! \brief Cylindrical-volume integral of conserved component `n` over active cells.
Real VolumeIntegral(MeshBlockPack *pmbp, int n) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
  auto u0 = pmbp->pmhd->u0;
  auto size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Real s = 0.0;
  Kokkos::parallel_reduce("preheat_integral",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &ls) {
      Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                            size.d_view(m).dx3, rm, rp);
      ls += u0(m,n,k,j,i)*vol;
    }, Kokkos::Sum<Real>(s));
  return GlobalSum(s);
}

void PreheatFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("hed_preheat_test");
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  test.CheckTrue(pmhd->phed != nullptr && pmhd->phed->preheat_on,
                 "<preheat> block builds the HED source object");
  if (pmhd->phed == nullptr) { test.Finish(); return; }

  const Real expect = pin->GetReal("problem", "expect_edep");
  const Real tally = GlobalSum(pmhd->phed->edep_preheat);
  const Real e_fin = VolumeIntegral(pmbp, IEN);
  if (global_variable::my_rank == 0) {
    std::cout << std::setprecision(15) << "### hed_preheat_test: tally=" << tally
              << " expect=" << expect << " dE_tot=" << (e_fin - g_e0) << std::endl;
  }
  test.CheckTrue(expect > 0.0, "a non-trivial deposition is expected");
  // (1) deposited energy == q * Delta_t * (overlap volume), analytic
  test.CheckNear(tally, expect, 1.0e-12, 0.0,
                 "deposited energy == rate x window x volume (analytic)");
  // (2) the closed box gains exactly the deposited energy
  test.CheckNear(e_fin - g_e0, tally, 1.0e-10, 1.0e-12*std::fabs(g_e0),
                 "total energy rises by exactly the deposited energy");

  // (2b) with no electron PdV source (problem/check_eele_int, ele_pdv off) the volume
  // integral of e_ele changes only by the deposited electron share (closed box, the
  // scalar flux is conservative): Delta int e_ele dV == f_ele * tally.
  if (pin->GetOrAddBoolean("problem", "check_eele_int", false)) {
    const Real dsele = VolumeIntegral(pmbp, pmhd->nmhd) - g_s0;
    const Real fele = pmhd->phed->preheat.f_ele;
    if (global_variable::my_rank == 0) {
      std::cout << "### hed_preheat_test: d(int e_ele)=" << dsele << " f_ele*tally="
                << fele*tally << std::endl;
    }
    test.CheckNear(dsele, fele*tally, 1.0e-9, 1.0e-12*std::fabs(g_s0),
                   "integrated e_ele rises by exactly f_ele x deposited energy");
  }

  // (3) uniform leg: every cell reaches the analytic internal and electron energy
  if (pin->GetOrAddBoolean("problem", "uniform", false)) {
    const Real eint_x = pin->GetReal("problem", "expect_eint");
    const Real eele_x = pin->GetReal("problem", "expect_eele");
    auto &indcs = pm->mb_indcs;
    const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
    const int ks = indcs.ks, ke = indcs.ke;
    const int nmb1 = pmbp->nmb_thispack - 1;
    const int nmhd = pmhd->nmhd;
    auto u0 = pmhd->u0;
    Real dev_e = 0.0, dev_s = 0.0, vmax = 0.0;
    Kokkos::parallel_reduce("preheat_uniform",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                    Real &le, Real &ls, Real &lv) {
        Real rho = u0(m,IDN,k,j,i);
        Real ke_ = 0.5*(u0(m,IM1,k,j,i)*u0(m,IM1,k,j,i) + u0(m,IM2,k,j,i)*u0(m,IM2,k,j,i)
                        + u0(m,IM3,k,j,i)*u0(m,IM3,k,j,i))/rho;
        Real eint = u0(m,IEN,k,j,i) - ke_;
        le = fmax(le, fabs(eint/eint_x - 1.0));
        ls = fmax(ls, fabs(u0(m,nmhd,k,j,i)/eele_x - 1.0));
        lv = fmax(lv, fabs(u0(m,IM1,k,j,i)/rho));
      }, Kokkos::Max<Real>(dev_e), Kokkos::Max<Real>(dev_s), Kokkos::Max<Real>(vmax));
    if (global_variable::my_rank == 0) {
      std::cout << "### hed_preheat_test uniform: max|eint/eint_x-1|=" << dev_e
                << " max|eele/eele_x-1|=" << dev_s << " max|v|=" << vmax << std::endl;
    }
    test.CheckTrue(dev_e < 1.0e-11,
                   "uniform heating: every cell at the analytic e_int (temperature)");
    test.CheckTrue(dev_s < 1.0e-11,
                   "uniform heating: electron scalar gains exactly f_ele q Delta_t");
    test.CheckTrue(vmax < 1.0e-10, "uniform heating keeps the gas static");
  }
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Seed a static uniform field-free ideal gas + electron scalar; enroll the check.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr || pmbp->pmhd->nscalars < 1) {
    std::cout << "### hed_preheat_test FAILED: needs <mhd> with nscalars>=1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *pmhd = pmbp->pmhd;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const int nmhd = pmhd->nmhd;
  const Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  const Real p0   = pin->GetOrAddReal("problem", "p0", 0.1);
  const Real fele = pin->GetOrAddReal("problem", "fele0", 0.5);
  const Real eint0 = p0/(pmhd->peos->eos_data.gamma - 1.0);

  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  par_for("preheat_seed", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = eint0;
    u0(m,nmhd,k,j,i) = fele*eint0;   // e_ele rides scalar 0
  });
  g_e0 = VolumeIntegral(pmbp, IEN);
  g_s0 = VolumeIntegral(pmbp, nmhd);
  pgen_final_func = PreheatFinalize;
}
