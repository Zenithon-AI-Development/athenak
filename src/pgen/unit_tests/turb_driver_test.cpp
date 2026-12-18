//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_driver_test.cpp
//  \brief Unit test (#378, #381): the turbulence driver injects energy at the rate dedt
//  and its force is an Ornstein-Uhlenbeck process with correlation time tcorr.
//
//  THE SCHEME (Athena++ TurbulenceDriver::Driving = Generate + Perturb, once per cycle
//  before the integrator; Stone et al. 2020, ApJS 249, 4).  Each step: a new random
//  field G; the OU state F <- f F + sqrt(1-f^2) G with f = exp(-dt/tcorr) (Eswaran &
//  Pope 1988, Comput. Fluids 16, 257, Eq. 4.4; Uhlenbeck & Ornstein 1930); the kick
//  field is F minus its density-weighted mean, scaled by s so that the kinetic energy it
//  adds is dedt*dt per unit volume; the kick dM = rho s f dt, dE = the exact change of
//  rho v^2/2.
//
//  ORACLES.
//  (1) Energy (Layer 1, conserved-quantity identity).  On a periodic box the fluxes
//      conserve the total energy, and the only source is the kick, which adds dedt*dt
//      per unit volume per step.  So <E>(t) = <E>(0) + dedt t (volume mean), to the
//      round-off of the updates and the sums: |error| <= (8 n_upd + N) u <|E|>, with
//      n_upd = cycles x stages (each cell update is ~8 additions in 3D: the old value,
//      six face fluxes, the source; Higham 2002, Accuracy and Stability of Numerical
//      Algorithms, 2nd ed., eq. 4.4, (n-1)u sum|x| per sum) and N the cell count (the
//      final volume mean).  Mass: <rho> constant, same bound with 7 n_upd.
//      Before #381 the Newtonian kick did not change E: <E> stayed at <E>(0).
//  (2) OU correlation (Layer 1, the defining property of the process).  With G_n
//      independent of F_{n-1}, E[<F_{n-1}.F_n>] = f_n E[<|F_{n-1}|^2>] exactly, for any
//      start.  So D = sum_n d_n, d_n = <F_{n-1}.F_n> - f_n <|F_{n-1}|^2>, has mean 0,
//      and the d_n are martingale differences: Var(D) = sum E[d_n^2], estimated by
//      sum d_n^2.  Gate: |D| <= 5 sqrt(sum d_n^2) (a 5-sigma two-sided z test).
//      Before #378 F advanced 1 + nstages times per step: E[d_n] = (f^(1+ns) - f) b_n.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_turb_driver_{cpu,mpicpu}.py.

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "srcterms/turb_driver.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
int g_last_cycle = -1;
int g_steps = 0;            //!< steps with a nonzero previous force (OU terms)
int g_nstages = 1;
Real g_sum_d = 0.0, g_sum_d2 = 0.0, g_sum_a = 0.0, g_sum_fb = 0.0;
Real g_e0 = 0.0, g_eabs0 = 0.0, g_rho0 = 0.0;
DvceArray5D<Real> g_fprev;

void GlobalSum(Real *v, int n) {
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
}

DvceArray5D<Real> Cons(MeshBlockPack *pmbp) {
  return (pmbp->pmhd != nullptr) ? pmbp->pmhd->u0 : pmbp->phydro->u0;
}

// volume means over the active cells: <rho>, <E>, <|E|>
void Means(Mesh *pm, Real out[3]) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto u = Cons(pmbp);
  auto &size = pmbp->pmb->mb_size;
  const Real vol = (pm->mesh_size.x1max - pm->mesh_size.x1min)*
                   (pm->mesh_size.x2max - pm->mesh_size.x2min)*
                   (pm->mesh_size.x3max - pm->mesh_size.x3min);
  Real r = 0.0, e = 0.0, ea = 0.0;
  Kokkos::parallel_reduce("turb_test_means",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},
                                           {pmbp->nmb_thispack,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &lr, Real &le, Real &lea) {
      Real w = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;
      lr += w*u(m,IDN,k,j,i);
      le += w*u(m,IEN,k,j,i);
      lea += w*Kokkos::fabs(u(m,IEN,k,j,i));
    }, Kokkos::Sum<Real>(r), Kokkos::Sum<Real>(e), Kokkos::Sum<Real>(ea));
  out[0] = r; out[1] = e; out[2] = ea;
  GlobalSum(out, 3);
}

// once per step (first stage): the OU terms from F_{n-1} (saved) and F_n (pturb->force)
void OUCheck(Mesh *pm, const Real /*bdt*/) {
  if (pm->ncycle == g_last_cycle) { return; }
  g_last_cycle = pm->ncycle;
  MeshBlockPack *pmbp = pm->pmb_pack;
  TurbulenceDriver *pt = pmbp->pturb;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto f = pt->force;
  auto fp = g_fprev;
  auto &size = pmbp->pmb->mb_size;
  const Real vol = (pm->mesh_size.x1max - pm->mesh_size.x1min)*
                   (pm->mesh_size.x2max - pm->mesh_size.x2min)*
                   (pm->mesh_size.x3max - pm->mesh_size.x3min);
  Real ab[2] = {0.0, 0.0};
  Kokkos::parallel_reduce("turb_test_ou",
    Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},
                                           {pmbp->nmb_thispack,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i,
                  Real &la, Real &lb) {
      Real w = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;
      for (int n = 0; n < 3; ++n) {
        la += w*fp(m,n,k,j,i)*f(m,n,k,j,i);
        lb += w*fp(m,n,k,j,i)*fp(m,n,k,j,i);
      }
    }, Kokkos::Sum<Real>(ab[0]), Kokkos::Sum<Real>(ab[1]));
  GlobalSum(ab, 2);
  if (ab[1] > 0.0) {
    const Real fc = (pt->tcorr > 1.0e-6) ? std::exp(-pm->dt/pt->tcorr) : 0.0;
    const Real d = ab[0] - fc*ab[1];
    g_sum_d += d;
    g_sum_d2 += d*d;
    g_sum_a += ab[0];
    g_sum_fb += fc*ab[1];
    ++g_steps;
  }
  Kokkos::deep_copy(g_fprev, f);
}

void TurbFinalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("turb_driver_test");
  MeshBlockPack *pmbp = pm->pmb_pack;
  TurbulenceDriver *pt = pmbp->pturb;
  Real mf[3];
  Means(pm, mf);
  const Real u = 0.5*std::numeric_limits<Real>::epsilon();
  const auto &ind = pm->mb_indcs;
  const Real ncell = static_cast<Real>(pm->nmb_total)*ind.nx1*ind.nx2*ind.nx3;
  const Real nupd = static_cast<Real>(pm->ncycle)*g_nstages;
  const Real inject = pt->dedt*pm->time;
  const Real de = mf[1] - g_e0;
  const Real tol_e = (8.0*nupd + ncell)*u*std::fmax(g_eabs0, mf[2]);
  const Real tol_m = (7.0*nupd + ncell)*u*g_rho0;
  const std::string mode = pin->GetOrAddString("problem", "check", "energy");
  if (global_variable::my_rank == 0) {
    std::cout << "### turb_driver_test: cycles=" << pm->ncycle << " stages=" << g_nstages
              << " t=" << pm->time << " d<E>=" << de << " dedt*t=" << inject
              << " err=" << de - inject << " tol=" << tol_e
              << " d<rho>=" << mf[0] - g_rho0 << " tol_m=" << tol_m
              << " | OU steps=" << g_steps << " sum<F'.F>=" << g_sum_a
              << " sum f<F'^2>=" << g_sum_fb << " D=" << g_sum_d
              << " 5sigma=" << 5.0*std::sqrt(g_sum_d2) << std::endl;
  }
  test.CheckTrue(pm->ncycle >= 10, "at least 10 cycles ran");
  test.CheckTrue(inject > 1.0e3*tol_e, "the injected energy is well above round-off");
  test.CheckTrue(std::fabs(de - inject) <= tol_e,
                 "<E>(t) - <E>(0) = dedt t to round-off (energy identity)");
  test.CheckTrue(std::fabs(mf[0] - g_rho0) <= tol_m, "<rho> conserved to round-off");
  if (mode == "ou") {
    test.CheckTrue(pt->tcorr > 1.0e-6, "the OU leg has a finite tcorr");
    test.CheckTrue(g_steps >= 20, "at least 20 OU steps were measured");
    test.CheckTrue(g_sum_fb > 0.0, "the force is correlated in time (check not vacuous)");
    test.CheckTrue(std::fabs(g_sum_d) <= 5.0*std::sqrt(g_sum_d2),
                   "OU: sum <F_{n-1}.F_n> - f <F_{n-1}^2> within 5 sigma of 0");
  }
  g_fprev = DvceArray5D<Real>();
  test.Finish();
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Uniform gas at rest (rho = 1, p = 1; MHD: a uniform oblique field) in a
//! periodic box with turbulence driving.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_srcs_func = OUCheck;
  pgen_final_func = TurbFinalize;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  const bool mhd = (pmbp->pmhd != nullptr);
  if (pmbp->pturb == nullptr || (pmbp->phydro != nullptr) == mhd ||
      pmbp->pionn != nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "turb_driver_test needs a pure <hydro> or pure <mhd> run with "
              << "<turb_driving>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const std::string integ = pin->GetString("time", "integrator");
  g_nstages = (integ == "rk1") ? 1 : (integ == "rk2") ? 2 : (integ == "rk3") ? 3 : 4;
  auto f = pmbp->pturb->force;
  Kokkos::realloc(g_fprev, f.extent(0), f.extent(1), f.extent(2), f.extent(3),
                  f.extent(4));
  Kokkos::deep_copy(g_fprev, 0.0);
  if (restart) return;

  DvceArray5D<Real> u0 = Cons(pmbp);
  const Real gm1 = (mhd ? pmbp->pmhd->peos->eos_data.gamma
                        : pmbp->phydro->peos->eos_data.gamma) - 1.0;
  const Real b0 = pin->GetOrAddReal("problem", "b0", 1.0)/std::sqrt(3.0);
  Real emag = 0.0;
  if (mhd) {
    Kokkos::deep_copy(pmbp->pmhd->b0.x1f, b0);
    Kokkos::deep_copy(pmbp->pmhd->b0.x2f, b0);
    Kokkos::deep_copy(pmbp->pmhd->b0.x3f, b0);
    emag = 1.5*b0*b0;
  }
  Kokkos::deep_copy(u0, 0.0);
  auto &indcs = pmy_mesh_->mb_indcs;
  par_for("turb_test_ic", DevExeSpace(), 0, pmbp->nmb_thispack-1, indcs.ks, indcs.ke,
          indcs.js, indcs.je, indcs.is, indcs.ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u0(m,IDN,k,j,i) = 1.0;
    u0(m,IEN,k,j,i) = 1.0/gm1 + emag;
  });
  Real m0[3];
  Means(pmy_mesh_, m0);
  g_rho0 = m0[0];
  g_e0 = m0[1];
  g_eabs0 = m0[2];
}
