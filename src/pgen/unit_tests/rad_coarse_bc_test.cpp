//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_coarse_bc_test.cpp
//  \brief Unit test (#432): the radiation intensity ghost refresh on an SMR mesh fills
//  the COARSE ghosts of i0 at physical faces before the coarse/fine prolongation reads
//  them, and the FINE ghosts where a physical face meets a coarse/fine face after it.
//
//  The production refresh of Driver::InitBoundaryValuesAndPrimitives and of each stage
//  of the radiation-transport task list (RestrictI, Send/RecvI, ApplyPhysicalBCs,
//  Prolongate) is run once on i0.  Before #432
//   - the coarse ghost of i0 across a physical face (coarse_i0), read by the min-mod
//     slope of the coarse cell next to that face, was written by nothing (after a regrid
//     it held reused memory, so results could depend on the MPI layout);
//   - the fine ghosts where a physical face meets a coarse/fine face were filled by
//     ApplyPhysicalBCs from the fine ghost next to them BEFORE Prolongate wrote that one.
//  Mesh (deck): flat space-time in Cartesian Kerr-Schild form (<coord> general_rel,
//  minkowski), radiation only, outflow faces everywhere and two refined bands, one across
//  the whole box in x1 and one in x2, so coarse/fine faces end on physical faces.
//  i0 gets a linear field per angle n,
//      f_n(x,y,z) = a + s_n [ b (x - x1min) + c y + d z ],   s_n = 1 + n/2,
//  in the active cells and a sentinel in every ghost; coarse_i0 a stale value.  Checks,
//  on every rank (failures MPI-summed):
//   (A) every coarse ghost across a physical face that the prolongation can read holds
//       the coarse-level outflow value: f at the coarse centre of the cell clamped into
//       the active range along each physical direction (zero gradient);
//   (B) every fine ghost prolonged from a coarser neighbour equals the min-mod
//       prolongation of the linear field with those coarse ghosts (slope 0 in a
//       direction where the parent coarse cell touches the outflow face, exact
//       elsewhere);
//   (C) every fine ghost across a physical face, corner and edge ghosts included, holds
//       the zero-gradient copy of the cell next to it along the physical direction(s).
//       The ghosts where a physical face meets a block face are counted on their own
//       ("mixed").
//  The intensity is cell-centred and restricted / prolonged by the same RestrictCC /
//  ProlongateCC as the fluid state, so the checks are those of the #409 test
//  (state_coarse_bc_test.cpp on the #409 branch), applied to i0.
//  Oracle: Layer 1 -- analytic (closed-form linear field; the outflow BC on the coarse
//  level before the prolongation and on the fine level after it, the order of Athena++
//  BoundaryValues::ProlongateBoundaries / ApplyPhysicalBoundariesOnCoarseLevel, Stone et
//  al. 2020, ApJS 249, 4; min-mod prolongation, van Leer 1979, JCP 32, 101).
//  Red before #432: (A) holds the stale value, (B) takes its slope, (C) fails at the
//  mixed ghosts (sentinel copied).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_rad_coarse_bc_cpu.py (2D and 3D)
//  and ..._mpicpu.py (4 ranks).

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mesh/nghbr_index.hpp"
#include "radiation/radiation.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {

Real GlobalSum(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return global;
}

Real GlobalMax(Real local) {
  Real global = local;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(&local, &global, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return global;
}

bool Physical(BoundaryFlag f) {
  return f != BoundaryFlag::block && f != BoundaryFlag::periodic &&
         f != BoundaryFlag::shear_periodic;
}

int Off(int i, int s, int e) { return (i < s) ? -1 : ((i > e) ? 1 : 0); }

//! the linear field of one leg
struct Linear {
  Real a, b, c, d, x1min;
  Real F(int n, Real x, Real y, Real z) const {
    return a + (1.0 + 0.5*n)*(b*(x - x1min) + c*y + d*z);
  }
};

//! one leg: name and linear field
struct Leg {
  std::string name;
  Linear f;
};

//----------------------------------------------------------------------------------------
//! Fill u (active cells: f; ghosts: a sentinel) and the coarse array (stale), run the
//! refresh (op.ApplyBoundary), then check (A), (B) and (C); failures MPI-reduced.

template <typename Op>
void RunLeg(unit_test::UnitTest &test, MeshBlockPack *pmbp, Op &op, DvceArray5D<Real> &u,
            DvceArray5D<Real> &ca, const Leg &leg) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int ng = indcs.ng, cn = ng/2;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int cis = indcs.cis, cie = indcs.cie, cjs = indcs.cjs, cje = indcs.cje;
  const int cks = indcs.cks, cke = indcs.cke;
  const bool x2on = pmbp->pmesh->multi_d, x3on = pmbp->pmesh->three_d;
  const int nmb = pmbp->nmb_thispack, nvar = u.extent_int(1);
  const int nnghbr = pmbp->pmb->nnghbr;
  auto &size = pmbp->pmb->mb_size;
  auto &nghbr = pmbp->pmb->nghbr;
  auto &mblev = pmbp->pmb->mb_lev;
  auto &mbbcs = pmbp->pmb->mb_bcs;
  const Real STALE = -7.0, SENT = 1.0e30;

  auto hu = Kokkos::create_mirror_view(u);
  for (int m = 0; m < nmb; ++m) {
    const Real dx1 = size.h_view(m).dx1, dx2 = size.h_view(m).dx2;
    const Real dx3 = size.h_view(m).dx3;
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < u.extent_int(2); ++k)
    for (int j = 0; j < u.extent_int(3); ++j)
    for (int i = 0; i < u.extent_int(4); ++i) {
      bool act = (i >= is && i <= ie) && (j >= js && j <= je) && (k >= ks && k <= ke);
      Real x = size.h_view(m).x1min + (i - is + 0.5)*dx1;
      Real y = x2on ? size.h_view(m).x2min + (j - js + 0.5)*dx2 : 0.0;
      Real z = x3on ? size.h_view(m).x3min + (k - ks + 0.5)*dx3 : 0.0;
      hu(m,n,k,j,i) = act ? leg.f.F(n, x, y, z) : SENT;
    }
  }
  Kokkos::deep_copy(u, hu);
  Kokkos::deep_copy(ca, STALE);

  op.ApplyBoundary(u);

  Kokkos::deep_copy(hu, u);
  auto hc = Kokkos::create_mirror_view(ca);
  Kokkos::deep_copy(hc, ca);

  // level of the neighbour at offset (o1,o2,o3); -1 if none.  NeighborIndex uses both
  // sub-block indices for a face, only n1 for an edge and neither for a corner.
  auto level_at = [&](int m, int o1, int o2, int o3) {
    const int nzero = (o1 == 0) + (o2 == 0) + (o3 == 0);
    const int nf1 = (nzero >= 1) ? 2 : 1, nf2 = (nzero == 2) ? 2 : 1;
    for (int f2 = 0; f2 < nf2; ++f2) {
      for (int f1 = 0; f1 < nf1; ++f1) {
        int nn = NeighborIndex(o1, o2, o3, f1, f2);
        if (nn >= 0 && nn < nnghbr && nghbr.h_view(m,nn).gid >= 0) {
          return nghbr.h_view(m,nn).lev;
        }
      }
    }
    return -1;
  };

  Real errA = 0.0, errB = 0.0, errC = 0.0, errM = 0.0;
  // mesh extent and periodicity (to wrap the position of a periodic image)
  const auto &msz = pmbp->pmesh->mesh_size;
  const auto &mbc = pmbp->pmesh->mesh_bcs;
  const Real mmin[3] = {msz.x1min, msz.x2min, msz.x3min};
  const Real mmax[3] = {msz.x1max, msz.x2max, msz.x3max};
  const bool mper[3] = {mbc[BoundaryFace::inner_x1] == BoundaryFlag::periodic,
                        mbc[BoundaryFace::inner_x2] == BoundaryFlag::periodic,
                        mbc[BoundaryFace::inner_x3] == BoundaryFlag::periodic};
  Real scale = std::fabs(leg.f.a) + 1.0;
  Real nA = 0.0, nB = 0.0, nC = 0.0, nM = 0.0;
  const bool multilevel = pmbp->pmesh->multilevel;
  for (int m = 0; m < nmb; ++m) {
    const int mylev = mblev.h_view(m);
    const Real dx1 = size.h_view(m).dx1, dx2 = size.h_view(m).dx2;
    const Real dx3 = size.h_view(m).dx3;
    const Real x0 = size.h_view(m).x1min, y0 = size.h_view(m).x2min;
    const Real z0 = size.h_view(m).x3min;
    bool phys[3][2];
    phys[0][0] = Physical(mbbcs.h_view(m,BoundaryFace::inner_x1));
    phys[0][1] = Physical(mbbcs.h_view(m,BoundaryFace::outer_x1));
    phys[1][0] = x2on && Physical(mbbcs.h_view(m,BoundaryFace::inner_x2));
    phys[1][1] = x2on && Physical(mbbcs.h_view(m,BoundaryFace::outer_x2));
    phys[2][0] = x3on && Physical(mbbcs.h_view(m,BoundaryFace::inner_x3));
    phys[2][1] = x3on && Physical(mbbcs.h_view(m,BoundaryFace::outer_x3));
    const int cs[3] = {cis, cjs, cks}, ce[3] = {cie, cje, cke};
    const bool on[3] = {true, x2on, x3on};

    // ---- (A) coarse ghost read-back
    for (int n = 0; n < (multilevel ? nvar : 0); ++n)
    for (int ck = 0; ck < hc.extent_int(2); ++ck)
    for (int cj = 0; cj < hc.extent_int(3); ++cj)
    for (int ci = 0; ci < hc.extent_int(4); ++ci) {
      int c[3] = {ci, cj, ck};
      int o[3], cl[3];
      bool any_phys = false, skip = false;
      for (int d = 0; d < 3; ++d) {
        o[d] = on[d] ? Off(c[d], cs[d], ce[d]) : 0;
        cl[d] = c[d];
        if (o[d] != 0) {
          if (phys[d][(o[d] + 1)/2]) {
            any_phys = true;
            cl[d] = (o[d] < 0) ? cs[d] : ce[d];
          } else if (c[d] < cs[d] - cn || c[d] > ce[d] + cn) {
            skip = true;   // deeper than the exchange fills / the prolongation reads
          }
        }
      }
      if (!any_phys || skip) { continue; }
      int ol[3];
      for (int d = 0; d < 3; ++d) { ol[d] = on[d] ? Off(cl[d], cs[d], ce[d]) : 0; }
      if (ol[0] != 0 || ol[1] != 0 || ol[2] != 0) {
        int lv = level_at(m, ol[0], ol[1], ol[2]);
        if (lv < 0 || lv > mylev) { continue; }   // finer neighbour: never read
      }
      Real xc = x0 + (cl[0] - cis + 0.5)*2.0*dx1;
      Real yc = x2on ? y0 + (cl[1] - cjs + 0.5)*2.0*dx2 : 0.0;
      Real zc = x3on ? z0 + (cl[2] - cks + 0.5)*2.0*dx3 : 0.0;
      Real ex = leg.f.F(n, xc, yc, zc);
      errA = std::fmax(errA, std::fabs(hc(m,n,ck,cj,ci) - ex)/scale);
      nA += 1.0;
    }

    // value of the fine ghost cell f[] prolonged from a coarser neighbour: in a
    // direction where the parent coarse cell touches a zero-gradient physical face the
    // min-mod slope is 0 (f at the coarse centre in that direction), elsewhere the slope
    // is exact (f at the fine centre)
    const int fs[3] = {is, js, ks}, fe[3] = {ie, je, ke};
    const Real dxs[3] = {dx1, dx2, dx3}, org[3] = {x0, y0, z0};
    auto prolonged = [&](int n, const int f[3]) {
      Real pos[3];
      for (int d = 0; d < 3; ++d) {
        if (!on[d]) { pos[d] = 0.0; continue; }
        // parent coarse index (floor division)
        int rel = f[d] - fs[d];
        int pc = cs[d] + ((rel >= 0) ? rel/2 : -((1 - rel)/2));
        bool lo = (pc == cs[d]) && phys[d][0];
        bool hi = (pc == ce[d]) && phys[d][1];
        if (lo || hi) {
          pos[d] = org[d] + (pc - cs[d] + 0.5)*2.0*dxs[d];   // min-mod slope 0
        } else {
          pos[d] = org[d] + (f[d] - fs[d] + 0.5)*dxs[d];      // exact linear slope
        }
      }
      return leg.f.F(n, pos[0], pos[1], pos[2]);
    };

    // f at the fine centre of cell c[], wrapped into the mesh across periodic faces (an
    // exchanged ghost across a periodic face holds the periodic image)
    auto fpos = [&](int n, const int c[3]) {
      Real p[3];
      for (int d = 0; d < 3; ++d) {
        if (!on[d]) { p[d] = 0.0; continue; }
        p[d] = org[d] + (c[d] - fs[d] + 0.5)*dxs[d];
        if (mper[d]) {
          if (p[d] < mmin[d]) { p[d] += mmax[d] - mmin[d]; }
          if (p[d] > mmax[d]) { p[d] -= mmax[d] - mmin[d]; }
        }
      }
      return leg.f.F(n, p[0], p[1], p[2]);
    };

    // ---- (B) prolonged fine ghosts in coarser-neighbour regions
    if (multilevel) {
      for (int n = 0; n < nvar; ++n)
      for (int k = 0; k < hu.extent_int(2); ++k)
      for (int j = 0; j < hu.extent_int(3); ++j)
      for (int i = 0; i < hu.extent_int(4); ++i) {
        int f[3] = {i, j, k};
        int o[3];
        for (int d = 0; d < 3; ++d) { o[d] = on[d] ? Off(f[d], fs[d], fe[d]) : 0; }
        if (o[0] == 0 && o[1] == 0 && o[2] == 0) { continue; }
        int lv = level_at(m, o[0], o[1], o[2]);
        if (lv < 0 || lv >= mylev) { continue; }   // not prolonged from a coarser block
        errB = std::fmax(errB, std::fabs(hu(m,n,k,j,i) - prolonged(n, f))/scale);
        nB += 1.0;
      }
    }

    // ---- (C) every FINE ghost across a physical face (all ng layers, corners and edges
    // included) holds the outflow (zero-gradient) copy of the cell next to it along the
    // physical direction(s): the clamped cell cl[] (physical directions clamped into
    // the active range).  If cl[] is active that is f there; if cl[] is a ghost on a
    // block face it is the exchanged value: f at the fine centre from a same-level
    // neighbour, the restriction from a finer one (exact for a linear field in
    // Cartesian coordinates: f at the fine centre), the min-mod prolongation above from
    // a coarser one.  Before #432 a corner where a physical face meets a coarse/fine
    // face ("mixed") was copied from the fine ghost before the prolongation wrote it.
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < hu.extent_int(2); ++k)
    for (int j = 0; j < hu.extent_int(3); ++j)
    for (int i = 0; i < hu.extent_int(4); ++i) {
      int f[3] = {i, j, k};
      int o[3], cl[3];
      bool any_phys = false, any_blk = false;
      for (int d = 0; d < 3; ++d) {
        o[d] = on[d] ? Off(f[d], fs[d], fe[d]) : 0;
        cl[d] = f[d];
        if (o[d] != 0) {
          if (phys[d][(o[d] + 1)/2]) {
            any_phys = true;
            cl[d] = (o[d] < 0) ? fs[d] : fe[d];
          } else {
            any_blk = true;
          }
        }
      }
      if (!any_phys) { continue; }
      int ol[3];
      for (int d = 0; d < 3; ++d) { ol[d] = on[d] ? Off(cl[d], fs[d], fe[d]) : 0; }
      Real ex;
      if (ol[0] == 0 && ol[1] == 0 && ol[2] == 0) {
        ex = fpos(n, cl);
      } else {
        int lv = level_at(m, ol[0], ol[1], ol[2]);
        if (lv < 0) { continue; }   // (no such cell in a box: guard only)
        if (lv < mylev) {
          ex = prolonged(n, cl);
        } else {
          ex = fpos(n, cl);
        }
      }
      Real e = std::fabs(hu(m,n,k,j,i) - ex)/scale;
      errC = std::fmax(errC, e);
      nC += 1.0;
      if (any_blk) {
        errM = std::fmax(errM, e);
        nM += 1.0;
      }
    }
  }
  errA = GlobalMax(errA);
  errB = GlobalMax(errB);
  errC = GlobalMax(errC);
  errM = GlobalMax(errM);
  nA = GlobalSum(nA);
  nB = GlobalSum(nB);
  nC = GlobalSum(nC);
  nM = GlobalSum(nM);
  if (global_variable::my_rank == 0) {
    std::cout << "### " << leg.name << ": " << nA << " coarse ghost cells, max err "
              << errA << "; " << nB << " prolonged fine ghosts, max err " << errB
              << "; " << nC << " fine ghosts at physical faces, max err " << errC
              << " (" << nM << " where a physical face meets a block face, max err "
              << errM << ")" << std::endl;
  }
  test.CheckTrue(nC > 0.0, leg.name + ": fine ghosts at physical faces checked");
  test.CheckTrue(nM > 0.0, leg.name + ": fine corner/edge ghosts where a physical face "
                 "meets a block face checked (#432)");
  test.CheckTrue(errC < 1.0e-13, leg.name + ": fine ghosts at physical faces, corners "
                 "and edges included, hold the physical fill of the exchanged or active "
                 "cell next to them (#432)");
  if (!multilevel) { return; }
  test.CheckTrue(nA > 0.0, leg.name + ": coarse ghost cells at physical faces checked");
  test.CheckTrue(errA < 1.0e-13, leg.name + ": coarse ghosts at physical faces hold the "
                 "coarse-level BC value (#432)");
  test.CheckTrue(nB > 0.0, leg.name + ": prolonged fine ghost cells checked");
  test.CheckTrue(errB < 1.0e-13, leg.name + ": prolonged fine ghosts next to physical "
                 "faces match the min-mod prolongation with the coarse BC (#432)");
}

//----------------------------------------------------------------------------------------
//! the production ghost refresh of the intensity (radiation part of
//! Driver::InitBoundaryValuesAndPrimitives); the task functions do not read the Driver
struct RadRefresh {
  radiation::Radiation *prad;
  void ApplyBoundary(DvceArray5D<Real> & /*u*/) {
    Driver *pd = nullptr;
    (void) prad->RestrictI(pd, 0);
    (void) prad->InitRecv(pd, -1);
    (void) prad->SendI(pd, 0);
    (void) prad->ClearSend(pd, -1);
    (void) prad->ClearRecv(pd, -1);
    (void) prad->RecvI(pd, 0);
    (void) prad->ApplyPhysicalBCs(pd, 0);
    (void) prad->Prolongate(pd, 0);
  }
};

void RadCoarseBCChecks(ParameterInput *pin, Mesh *pm);
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem
//! \brief run the checks; no time integration (nlim = 0)

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  // the checks run from the finalize hook: Radiation::ApplyPhysicalBCs reads Mesh::pgen,
  // which is set only after this constructor returns
  pgen_final_func = RadCoarseBCChecks;
}

namespace {
void RadCoarseBCChecks(ParameterInput * /*pin*/, Mesh *pmy_mesh_) {
  unit_test::UnitTest test("rad_coarse_bc_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  radiation::Radiation *prad = pmbp->prad;
  test.CheckTrue(prad != nullptr, "radiation is on");
  test.CheckTrue(pmbp->phydro == nullptr && pmbp->pmhd == nullptr, "no fluid");
  test.CheckTrue(pmy_mesh_->multilevel, "the mesh is multilevel (SMR)");
  test.CheckTrue(pmy_mesh_->nmb_total > pmy_mesh_->nmb_rootx1*pmy_mesh_->nmb_rootx2*
                 pmy_mesh_->nmb_rootx3, "the refined bands were built");
  if (prad == nullptr || !pmy_mesh_->multilevel) {
    test.Finish();
    return;
  }
  test.CheckTrue(prad->i0.extent_int(1) > 1, "more than one angle");
  const Linear lin{2.0, 0.5, 0.25, 0.125, pmy_mesh_->mesh_size.x1min};
  RadRefresh op{prad};
  RunLeg(test, pmbp, op, prad->i0, prad->coarse_i0, Leg{"rad_i0", lin});
  test.Finish();
}
}  // namespace
