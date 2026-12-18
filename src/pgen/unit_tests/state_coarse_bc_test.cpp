//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file state_coarse_bc_test.cpp
//  \brief Unit test (#409): the MHD state ghost refresh on an SMR mesh fills the COARSE
//  ghosts at physical faces before the coarse/fine prolongation reads them, and the FINE
//  ghosts where a physical face meets a coarse/fine face after it.
//
//  The production refresh (the sequence of Driver::InitBoundaryValuesAndPrimitives and of
//  each stage: RestrictU/B, Send/RecvU/B, ApplyPhysicalBCs, Prolongate) is run once on
//  u0/b0 of the MHD module.  Before #409
//   - the coarse ghost across a physical face (coarse_u0/coarse_b0), read by the min-mod
//     slope of the coarse cell next to that face, was written by nothing: it held what
//     the memory held (zero after allocation; after a regrid whatever the reused or
//     received block left there, so the result depended on the MPI layout: #409);
//   - the fine ghosts where a physical face meets a coarse/fine face were filled by
//     ApplyPhysicalBCs from the fine ghost next to them BEFORE Prolongate wrote that one.
//  The same for Hydro (u0 only, checks A-C) with the deck's <mhd> block renamed <hydro>
//  (state_coarse_bc_hydro_test.athinput).
//  Mesh (deck): outflow faces everywhere and two refined bands, one across the whole box
//  in x1 and one across the whole box in x2, so coarse/fine faces end on physical faces.
//  u0 gets a linear field per variable n,
//      f_n(x,y,z) = a + s_n [ b (x - x1min) + c y + d z ],   s_n = 1 + n/2,
//  in the active cells and a sentinel in every ghost; b0 a uniform field on the active
//  faces and a sentinel on every ghost face; coarse_u0/coarse_b0 a stale value.  Checks,
//  on every rank (failures MPI-summed):
//   (A) every coarse ghost of u0 across a physical face that the prolongation can read
//       holds the coarse-level outflow value: f at the coarse centre of the cell clamped
//       into the active range along each physical direction (zero gradient);
//   (B) every fine ghost prolonged from a coarser neighbour equals the min-mod
//       prolongation of the linear field with those coarse ghosts (slope 0 in a
//       direction where the parent coarse cell touches the outflow face, exact
//       elsewhere);
//   (C) every fine ghost across a physical face, corner and edge ghosts included, holds
//       the zero-gradient copy of the cell next to it along the physical direction(s):
//       f there if it is active, else the value the exchange or the prolongation put
//       there.  The ghosts where a physical face meets a block face are counted on
//       their own ("mixed").
//   (E) every face of b0 (active and ghost, all three components) holds the uniform
//       field: restriction, exchange, the face-centred prolongation and the outflow BC
//       all reproduce a uniform field exactly, so a stale coarse ghost or an unfilled
//       fine ghost face shows up as a difference.
//  Oracle: Layer 1 -- analytic (closed-form linear and uniform fields; the outflow BC on
//  the coarse level before the prolongation and on the fine level after it, the order
//  of Athena++ BoundaryValues::ProlongateBoundaries / ApplyPhysicalBoundariesOnCoarse
//  Level, Stone et al. 2020, ApJS 249, 4; min-mod prolongation, van Leer 1979).
//  Decomposition invariance (Layer 2) is checked separately by
//  test_verify_amr_hist_max_mpicpu.py: the (r,phi) AMR run is bit-identical on 1 and 4
//  ranks over the whole run, de-refinements included.
//  Red before #409: (A) holds the stale value, (B) takes its slope, (C) fails at the
//  mixed ghosts (sentinel copied), (E) fails near the corners.
//
//  Built/run by tst/test_suite/unit_tests/test_unit_state_coarse_bc_cpu.py (2D and 3D)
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
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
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
    // a coarser one.  Before #409 a corner where a physical face meets a coarse/fine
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
                 "meets a block face checked (#409)");
  test.CheckTrue(errC < 1.0e-13, leg.name + ": fine ghosts at physical faces, corners "
                 "and edges included, hold the physical fill of the exchanged or active "
                 "cell next to them (#409)");
  if (!multilevel) { return; }
  test.CheckTrue(nA > 0.0, leg.name + ": coarse ghost cells at physical faces checked");
  test.CheckTrue(errA < 1.0e-13, leg.name + ": coarse ghosts at physical faces hold the "
                 "coarse-level BC value (#409)");
  test.CheckTrue(nB > 0.0, leg.name + ": prolonged fine ghost cells checked");
  test.CheckTrue(errB < 1.0e-13, leg.name + ": prolonged fine ghosts next to physical "
                 "faces match the min-mod prolongation with the coarse BC (#409)");
}

//----------------------------------------------------------------------------------------
//! the production ghost refresh of the MHD state (Driver::InitBoundaryValuesAndPrimitives
//! without the primitive recovery); the task functions read the Driver only for orbital
//! advection / shearing box, absent here
struct StateRefresh {
  mhd::MHD *pmhd;
  hydro::Hydro *phyd;
  void ApplyBoundary(DvceArray5D<Real> & /*u*/) {
    Driver *pd = nullptr;
    if (pmhd == nullptr) {   // Hydro (the same sequence without B)
      (void) phyd->RestrictU(pd, 0);
      (void) phyd->InitRecv(pd, -1);
      (void) phyd->SendU(pd, 0);
      (void) phyd->ClearSend(pd, -1);
      (void) phyd->ClearRecv(pd, -1);
      (void) phyd->RecvU(pd, 0);
      (void) phyd->ApplyPhysicalBCs(pd, 0);
      (void) phyd->Prolongate(pd, 0);
      return;
    }
    (void) pmhd->RestrictU(pd, 0);
    (void) pmhd->RestrictB(pd, 0);
    (void) pmhd->InitRecv(pd, -1);
    (void) pmhd->SendU(pd, 0);
    (void) pmhd->SendB(pd, 0);
    (void) pmhd->ClearSend(pd, -1);
    (void) pmhd->ClearRecv(pd, -1);
    (void) pmhd->RecvU(pd, 0);
    (void) pmhd->RecvB(pd, 0);
    (void) pmhd->ApplyPhysicalBCs(pd, 0);
    (void) pmhd->Prolongate(pd, 0);
  }
};

//! (E): every face of b0 holds the uniform field b[]
void CheckUniformB(unit_test::UnitTest &test, mhd::MHD *pmhd, const Real b[3]) {
  auto h1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmhd->b0.x1f);
  auto h2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmhd->b0.x2f);
  auto h3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), pmhd->b0.x3f);
  Real err = 0.0, n = 0.0;
  auto scan = [&](const auto &h, Real v) {
    for (int m = 0; m < h.extent_int(0); ++m)
    for (int k = 0; k < h.extent_int(1); ++k)
    for (int j = 0; j < h.extent_int(2); ++j)
    for (int i = 0; i < h.extent_int(3); ++i) {
      err = std::fmax(err, std::fabs(h(m,k,j,i) - v));
      n += 1.0;
    }
  };
  scan(h1, b[0]);
  scan(h2, b[1]);
  scan(h3, b[2]);
  err = GlobalMax(err);
  n = GlobalSum(n);
  if (global_variable::my_rank == 0) {
    std::cout << "### b0: " << n << " faces, max err " << err << std::endl;
  }
  test.CheckTrue(err < 1.0e-13, "every face of b0 (ghosts included) holds the uniform "
                 "field after the refresh (#409)");
}

}  // namespace

namespace {
void StateCoarseBCChecks(ParameterInput *pin, Mesh *pm);
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem
//! \brief run the checks; no time integration (nlim = 0)

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  // the checks run from the finalize hook: MHD::ApplyPhysicalBCs reads Mesh::pgen, which
  // is set only after this constructor returns
  pgen_final_func = StateCoarseBCChecks;
}

namespace {
void StateCoarseBCChecks(ParameterInput * /*pin*/, Mesh *pmy_mesh_) {
  unit_test::UnitTest test("state_coarse_bc_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;
  hydro::Hydro *phyd = pmbp->phydro;
  test.CheckTrue((pmhd != nullptr) != (phyd != nullptr), "one of MHD or Hydro is on");
  test.CheckTrue(pmy_mesh_->multilevel, "the mesh is multilevel (SMR)");
  test.CheckTrue(pmy_mesh_->nmb_total > pmy_mesh_->nmb_rootx1*pmy_mesh_->nmb_rootx2*
                 pmy_mesh_->nmb_rootx3, "the refined bands were built");
  if ((pmhd == nullptr && phyd == nullptr) || !pmy_mesh_->multilevel) {
    test.Finish();
    return;
  }
  const Linear lin{2.0, 0.5, 0.25, 0.125, pmy_mesh_->mesh_size.x1min};
  if (pmhd == nullptr) {   // Hydro: u0 only
    StateRefresh op{nullptr, phyd};
    RunLeg(test, pmbp, op, phyd->u0, phyd->coarse_u0, Leg{"hydro_u0", lin});
    test.Finish();
    return;
  }

  const Real bu[3] = {0.3, -0.2, 0.1};
  const Real SENT = 1.0e30, STALE = -7.0;
  // b0: the uniform field on the active faces, the sentinel on every ghost face
  {
    auto &indcs = pmy_mesh_->mb_indcs;
    const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
    const int ks = indcs.ks, ke = indcs.ke;
    const bool x2on = pmy_mesh_->multi_d, x3on = pmy_mesh_->three_d;
    auto h1 = Kokkos::create_mirror_view(pmhd->b0.x1f);
    auto h2 = Kokkos::create_mirror_view(pmhd->b0.x2f);
    auto h3 = Kokkos::create_mirror_view(pmhd->b0.x3f);
    // a face is active if it bounds an active cell: i in [is, ie+1] for x1f etc.
    auto in = [](int i, int s, int e, bool on) { return !on || (i >= s && i <= e); };
    for (int m = 0; m < h1.extent_int(0); ++m)
    for (int k = 0; k < h1.extent_int(1); ++k)
    for (int j = 0; j < h1.extent_int(2); ++j)
    for (int i = 0; i < h1.extent_int(3); ++i) {
      h1(m,k,j,i) = (in(i, is, ie+1, true) && in(j, js, je, x2on) && in(k, ks, ke, x3on))
                    ? bu[0] : SENT;
    }
    for (int m = 0; m < h2.extent_int(0); ++m)
    for (int k = 0; k < h2.extent_int(1); ++k)
    for (int j = 0; j < h2.extent_int(2); ++j)
    for (int i = 0; i < h2.extent_int(3); ++i) {
      h2(m,k,j,i) = (in(i, is, ie, true) && in(j, js, je+1, x2on) && in(k, ks, ke, x3on))
                    ? bu[1] : SENT;
    }
    for (int m = 0; m < h3.extent_int(0); ++m)
    for (int k = 0; k < h3.extent_int(1); ++k)
    for (int j = 0; j < h3.extent_int(2); ++j)
    for (int i = 0; i < h3.extent_int(3); ++i) {
      h3(m,k,j,i) = (in(i, is, ie, true) && in(j, js, je, x2on) && in(k, ks, ke+1, x3on))
                    ? bu[2] : SENT;
    }
    Kokkos::deep_copy(pmhd->b0.x1f, h1);
    Kokkos::deep_copy(pmhd->b0.x2f, h2);
    Kokkos::deep_copy(pmhd->b0.x3f, h3);
    Kokkos::deep_copy(pmhd->coarse_b0.x1f, STALE);
    Kokkos::deep_copy(pmhd->coarse_b0.x2f, STALE);
    Kokkos::deep_copy(pmhd->coarse_b0.x3f, STALE);
  }
  // u0 (sentinel ghosts, linear active cells) and coarse_u0 (stale) are set by RunLeg,
  // which then runs the refresh and checks (A)-(C)
  StateRefresh op{pmhd, nullptr};
  RunLeg(test, pmbp, op, pmhd->u0, pmhd->coarse_u0, Leg{"mhd_u0", lin});
  CheckUniformB(test, pmhd, bu);
  test.Finish();
}
}  // namespace
