//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file user_src_exchange_test.cpp
//  \brief Unit test: the contract of the user source-term hook (<problem> user_srcs).
//
//  THE CONTRACT.  ProblemGenerator::user_srcs_func(pm, beta_dt) is called exactly once
//  per explicit RK stage, from one SrcTerms task (Hydro::HydroSrcTerms, MHD::MHDSrcTerms,
//  or Radiation::RadSrcTerms for radiation alone).  That task runs after the RK updates
//  of every module in the task list and BEFORE the stage's conserved-variable boundary
//  exchange (SendU/RecvU, then ApplyPhysicalBCs and ConToPrim), so a change the hook
//  makes to u0 in the active cells reaches the neighbouring MeshBlocks' ghost zones in
//  the same stage.  A hook that wrote u0 after the exchange would leave stale ghost
//  zones: the next stage's fluxes at every internal block face would use the pre-source
//  state, and a multi-block run would differ from a single-block run.
//
//  THE BUG (fixed with this test).  The radiation + fluid task lists called the hook from
//  both RadSrcTerms and the fluid's SrcTerms, and the two-fluid ion-neutral list from
//  both MHDSrcTerms and HydroSrcTerms: two calls per stage, so a user source was applied
//  twice (RED: calls == 2 ncycle nstages).  Each module now has a call_user_srcs flag,
//  cleared by the combined task-list assemblers on all but the last SrcTerms task.
//
//  THE TEST.  A smooth, periodic, 2-D flow (hydro or MHD) is driven by a state-dependent
//  body force applied by the user hook (momentum += bdt rho f, energy += bdt m.f, with
//  f = g (sin 2 pi y, cos 2 pi x)).  The pgen_final_func writes a decomposition-
//  independent fingerprint of the final state (volume integrals of each conserved
//  variable against four fixed weights, the integral of |u|, and the max and min) and
//  counts the hook calls.  The Python wrapper runs the same problem on 1, 4 and 16
//  MeshBlocks (serial and under MPI) and compares the fingerprints.
//
//  ORACLE (decomposition invariance).  The discrete solution of a periodic problem on a
//  uniform mesh does not depend on how the mesh is cut into MeshBlocks: every cell sees
//  the same stencil values, so the cell values agree to round-off (only cell-centre
//  coordinates and the order of the global sums change).  The 1-block run, where every
//  neighbour is the block itself through the periodic exchange, is the reference.
//  In-process check: hook calls == ncycle * nstages (once per stage).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_user_src_exchange_cpu.py and
//  test_unit_user_src_exchange_mpicpu.py.

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
int g_calls = 0;         //!< user-source calls so far
int g_nstages = 0;       //!< explicit RK stages per cycle (from <time> integrator)
Real g_grav = 0.0;       //!< body-force amplitude g
Real g_g0 = 0.0;         //!< uniform x-force g0 (momentum-budget legs)
Real g_mass0 = 0.0;      //!< initial total mass (sum over fluids)
Real g_mom0 = 0.0;       //!< initial total x-momentum (sum over fluids)
char g_fpfile[4096] = "user_src_exchange.fp";  //!< fingerprint output file

constexpr int kNWeight = 4;   //!< weights 0..3 used in the fingerprint

//! \brief The conserved arrays of the fluids present (MHD first, then hydro; both for
//! the two-fluid ion-neutral task list).
std::vector<DvceArray5D<Real>> FluidCons(MeshBlockPack *pmbp) {
  std::vector<DvceArray5D<Real>> v;
  if (pmbp->pmhd != nullptr) { v.push_back(pmbp->pmhd->u0); }
  if (pmbp->phydro != nullptr) { v.push_back(pmbp->phydro->u0); }
  return v;
}
std::vector<int> FluidNCons(MeshBlockPack *pmbp) {
  std::vector<int> v;
  if (pmbp->pmhd != nullptr) { v.push_back(pmbp->pmhd->nmhd); }
  if (pmbp->phydro != nullptr) { v.push_back(pmbp->phydro->nhydro); }
  return v;
}

//! \brief Fixed weight functions; |w_k| <= 1 on the unit square.
KOKKOS_INLINE_FUNCTION
Real Weight(const int k, const Real x, const Real y) {
  const Real tp = 2.0*M_PI;
  switch (k) {
    case 0: return 1.0;
    case 1: return sin(tp*x + 0.3)*cos(2.0*tp*y + 0.7);
    case 2: return cos(3.0*tp*x + 1.1)*sin(tp*y + 0.2);
    default: return x*y;
  }
}

//----------------------------------------------------------------------------------------
//! \fn Real TotalOf
//! \brief Volume integral of conserved variable n over the active cells, summed over the
//! fluids present and over all ranks.

Real TotalOf(MeshBlockPack *pmbp, const int n) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  auto size = pmbp->pmb->mb_size;
  Real total = 0.0;
  for (auto &u0 : FluidCons(pmbp)) {
    Real sum = 0.0;
    Kokkos::parallel_reduce("user_src_total", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                            nmb*nkji),
    KOKKOS_LAMBDA(const int idx, Real &acc) {
      const int m = idx/nkji;
      const int k = (idx - m*nkji)/nji + ks;
      const int j = (idx - m*nkji - (k-ks)*nji)/nx1 + js;
      const int i = (idx - m*nkji - (k-ks)*nji - (j-js)*nx1) + is;
      const Real dv = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      acc += u0(m,n,k,j,i)*dv;
    }, Kokkos::Sum<Real>(sum));
    total += sum;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return total;
}

//----------------------------------------------------------------------------------------
//! \fn void BodyForce
//! \brief The user source: a state-dependent body force on the active cells of u0.

void BodyForce(Mesh *pm, const Real bdt) {
  ++g_calls;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto size = pmbp->pmb->mb_size;
  const Real g = g_grav, g0 = g_g0;
  for (auto &u0 : FluidCons(pmbp)) {
    par_for("user_src_body_force", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      const Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
      const Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
      const Real f1 = g*sin(2.0*M_PI*y) + g0;
      const Real f2 = g*cos(2.0*M_PI*x);
      const Real rho = u0(m,IDN,k,j,i);
      const Real m1 = u0(m,IM1,k,j,i);
      const Real m2 = u0(m,IM2,k,j,i);
      u0(m,IM1,k,j,i) = m1 + bdt*rho*f1;
      u0(m,IM2,k,j,i) = m2 + bdt*rho*f2;
      u0(m,IEN,k,j,i) += bdt*(m1*f1 + m2*f2);
    });
  }
}

//----------------------------------------------------------------------------------------
//! \fn void Finalize
//! \brief Check the call count and write the fingerprint of the final state.

void Finalize(ParameterInput *pin, Mesh *pm) {
  unit_test::UnitTest test("user_src_exchange_test");
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const auto fluids = FluidCons(pmbp);
  const auto nvars = FluidNCons(pmbp);
  int ncons = 0;
  for (int nv : nvars) { ncons += nv; }
  auto size = pmbp->pmb->mb_size;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;

  // per variable: kNWeight weighted integrals, integral of |u|, max, min
  const int nq = kNWeight + 3;
  HostArray1D<Real> res("fp", ncons*nq);
  for (int row = 0, f = 0; f < static_cast<int>(fluids.size()); ++f) {
  for (int n = 0; n < nvars[f]; ++n, ++row) {
    auto u0 = fluids[f];
    Real s[kNWeight + 1];
    for (int w = 0; w <= kNWeight; ++w) {
      Real sum = 0.0;
      const bool absval = (w == kNWeight);
      Kokkos::parallel_reduce("user_src_fp", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                              nmb*nkji),
      KOKKOS_LAMBDA(const int idx, Real &acc) {
        const int m = idx/nkji;
        const int k = (idx - m*nkji)/nji + ks;
        const int j = (idx - m*nkji - (k-ks)*nji)/nx1 + js;
        const int i = (idx - m*nkji - (k-ks)*nji - (j-js)*nx1) + is;
        const Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        const Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
        const Real dv = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
        const Real q = u0(m,n,k,j,i);
        acc += (absval ? fabs(q) : q*Weight(w, x, y))*dv;
      }, Kokkos::Sum<Real>(sum));
      s[w] = sum;
    }
    Real vmax = 0.0, vmin = 0.0;
    Kokkos::parallel_reduce("user_src_max", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                            nmb*nkji),
    KOKKOS_LAMBDA(const int idx, Real &mx) {
      const int m = idx/nkji;
      const int k = (idx - m*nkji)/nji + ks;
      const int j = (idx - m*nkji - (k-ks)*nji)/nx1 + js;
      const int i = (idx - m*nkji - (k-ks)*nji - (j-js)*nx1) + is;
      mx = fmax(mx, u0(m,n,k,j,i));
    }, Kokkos::Max<Real>(vmax));
    Kokkos::parallel_reduce("user_src_min", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                            nmb*nkji),
    KOKKOS_LAMBDA(const int idx, Real &mn) {
      const int m = idx/nkji;
      const int k = (idx - m*nkji)/nji + ks;
      const int j = (idx - m*nkji - (k-ks)*nji)/nx1 + js;
      const int i = (idx - m*nkji - (k-ks)*nji - (j-js)*nx1) + is;
      mn = fmin(mn, u0(m,n,k,j,i));
    }, Kokkos::Min<Real>(vmin));
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, s, kNWeight + 1, MPI_ATHENA_REAL, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &vmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &vmin, 1, MPI_ATHENA_REAL, MPI_MIN, MPI_COMM_WORLD);
#endif
    for (int w = 0; w <= kNWeight; ++w) { res(row*nq + w) = s[w]; }
    res(row*nq + kNWeight + 1) = vmax;
    res(row*nq + kNWeight + 2) = vmin;
  }
  }

  // once-per-stage contract: the hook runs exactly nstages times per cycle (every rank
  // calls the hook for its own pack, so the local count is checked on every rank)
  const int expect = pm->ncycle*g_nstages;
  test.CheckTrue(pm->ncycle > 0, "the run took at least one cycle");
  test.CheckTrue(g_calls == expect, "user source called once per RK stage: "
                 + std::to_string(g_calls) + " calls, expected ncycle*nstages = "
                 + std::to_string(expect));

  // momentum budget (legs with grav = 0, g0 != 0): mass is conserved and the periodic
  // flux divergence sums to zero, so the only change of the total x-momentum is the
  // uniform force: P_x(T) - P_x(0) = g0 M T exactly (the RK stage weights sum to one).
  // A hook called twice per stage gives 2, one called before an RK update that rescales
  // u0 (gam0 < 1) gives less than 1.  Gate: one unit roundoff per cell per stage update
  // (an engineering round-off bound, see user_src_exchange_common.py).
  if (g_g0 != 0.0) {
    const auto &mi = pm->mesh_indcs;
    const Real gate = static_cast<Real>(mi.nx1)*mi.nx2*mi.nx3*expect*
                      std::numeric_limits<Real>::epsilon();
    const Real mass = TotalOf(pmbp, IDN);
    const Real ratio = (TotalOf(pmbp, IM1) - g_mom0)/(g_g0*g_mass0*pm->time);
    if (global_variable::my_rank == 0) {
      std::cout << std::setprecision(17) << "momentum budget: (P(T)-P(0))/(g0 M T) = "
                << ratio << " (gate " << gate << "); M(T)/M(0) - 1 = "
                << mass/g_mass0 - 1.0 << std::endl;
    }
    test.CheckNear(mass, g_mass0, gate, 0.0, "total mass is conserved");
    test.CheckNear(ratio, 1.0, gate, 0.0,
                   "x-momentum budget: P(T) - P(0) == g0 M T (hook applied once, after "
                   "the RK updates)");
  }

  if (global_variable::my_rank == 0) {
    FILE *fp = std::fopen(g_fpfile, "w");
    test.CheckTrue(fp != nullptr, std::string("open fingerprint file ") + g_fpfile);
    if (fp != nullptr) {
      std::fprintf(fp, "# ncycle %d nstages %d calls %d nmb_total %d\n", pm->ncycle,
                   g_nstages, g_calls, pm->nmb_total);
      std::fprintf(fp, "# per variable: w0 w1 w2 w3 int|u| max min\n");
      for (int row = 0; row < ncons; ++row) {
        for (int q = 0; q < nq; ++q) {
          std::fprintf(fp, "%.17e%s", res(row*nq + q), (q == nq-1) ? "\n" : " ");
        }
      }
      std::fclose(fp);
    }
  }
  test.Finish();
}

//----------------------------------------------------------------------------------------
//! \fn void SetPrim
//! \brief Primitives: rho = 1 + amp sin(2 pi x) sin(2 pi y), uniform velocity, pressure.

void SetPrim(MeshBlockPack *pmbp, DvceArray5D<Real> w0, const Real gm1, const Real amp,
             const Real vx, const Real vy, const Real p0) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto size = pmbp->pmb->mb_size;
  par_for("user_src_ic", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    w0(m,IDN,k,j,i) = 1.0 + amp*sin(2.0*M_PI*x)*sin(2.0*M_PI*y);
    w0(m,IVX,k,j,i) = vx;
    w0(m,IVY,k,j,i) = vy;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = p0/gm1;
  });
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Smooth periodic 2-D flow driven by a user body force.  Works with <hydro>,
//! <mhd>, both (<ion-neutral>), and with <radiation> (the radiation field starts at zero;
//! radiation needs a relativistic <coord>, where the body-force formula is not a
//! physical force but still a local, state-dependent change of u0, which is all the
//! ordering and call-count checks need; those legs use a small grav = 0.1).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) { return; }
  // explicit stages per cycle, as set in Driver::Driver (src/driver/driver.cpp)
  const std::string integ = pin->GetString("time", "integrator");
  if (integ == "rk1") {
    g_nstages = 1;
  } else if (integ == "rk2" || integ == "imex2") {
    g_nstages = 2;
  } else if (integ == "rk3" || integ == "imex3") {
    g_nstages = 3;
  } else if (integ == "rk4") {
    g_nstages = 4;
  } else {
    std::cout << "### user_src_exchange_test FAILED: unsupported integrator " << integ
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pmhd == nullptr && pmbp->phydro == nullptr) {
    std::cout << "### user_src_exchange_test FAILED: needs <hydro> or <mhd>" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  g_grav = pin->GetOrAddReal("problem", "grav", 1.0);
  g_g0 = pin->GetOrAddReal("problem", "g0", 0.0);
  const std::string fpfile = pin->GetOrAddString("problem", "fp_file",
                                                 "user_src_exchange.fp");
  std::snprintf(g_fpfile, sizeof(g_fpfile), "%s", fpfile.c_str());
  const Real amp = pin->GetOrAddReal("problem", "amp", 0.3);
  const Real vx = pin->GetOrAddReal("problem", "vx", 0.5);
  const Real vy = pin->GetOrAddReal("problem", "vy", 0.25);
  const Real p0 = pin->GetOrAddReal("problem", "p0", 1.0);
  const Real bx = pin->GetOrAddReal("problem", "bx", 0.3);
  const Real by = pin->GetOrAddReal("problem", "by", 0.2);

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;

  if (pmbp->pmhd != nullptr) {
    auto *pmhd = pmbp->pmhd;
    Kokkos::deep_copy(pmhd->b0.x1f, bx);
    Kokkos::deep_copy(pmhd->b0.x2f, by);
    Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
    auto bcc0 = pmhd->bcc0;
    par_for("user_src_bcc", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      bcc0(m,IBX,k,j,i) = bx;
      bcc0(m,IBY,k,j,i) = by;
      bcc0(m,IBZ,k,j,i) = 0.0;
    });
    SetPrim(pmbp, pmhd->w0, pmhd->peos->eos_data.gamma - 1.0, amp, vx, vy, p0);
    pmhd->peos->PrimToCons(pmhd->w0, pmhd->bcc0, pmhd->u0, is, ie, js, je, ks, ke);
  }
  if (pmbp->phydro != nullptr) {
    auto *phyd = pmbp->phydro;
    SetPrim(pmbp, phyd->w0, phyd->peos->eos_data.gamma - 1.0, amp, vx, vy, p0);
    phyd->peos->PrimToCons(phyd->w0, phyd->u0, is, ie, js, je, ks, ke);
  }
  g_mass0 = TotalOf(pmbp, IDN);
  g_mom0 = TotalOf(pmbp, IM1);
  user_srcs = true;
  user_srcs_func = BodyForce;
  pgen_final_func = Finalize;
}
