//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file parabolic_coarse_bc_test.cpp
//  \brief Unit test (#396): the explicit parabolic operators fill the COARSE ghost cells
//  at physical faces before the coarse/fine prolongation of SyncParabolicGhosts reads
//  them, on an SMR mesh.
//
//  On a multilevel mesh SyncParabolicGhosts prolongates the fine ghosts of a block next
//  to a coarser neighbour from the coarse scratch array; the min-mod slope of a coarse
//  cell next to a physical face reads the coarse ghost across that face, which no
//  neighbour sends.  #371 added the coarse_physical_bcs hook for resb; #396 installs the
//  coarse-level copy of each operator's own physical fill
//  (MeshBoundaryValuesCC::FillCoarsePhysicalZeroGradient) for
//    isotropic conduction, anisotropic conduction, alpha diffusion (zero-gradient),
//    grey FLD (zero-gradient, and with e_source >= 0 the inner-x1 Dirichlet source on
//    E_r) and multigroup FLD (Dirichlet on every group).
//
//  Mesh (deck): a box with physical (outflow) faces everywhere and two refined bands, one
//  across the whole box in x1 and one across the whole box in x2, so coarse/fine faces
//  normal to x2 end on the physical x1 faces, those normal to x1 end on the physical x2
//  (and x3) faces.  Each operator gets a fresh state with a linear field per variable n
//      f_n(x,y,z) = a + s_n [ b (x - x1min) + c y + d z ],   s_n = 1 + n/2,
//  in the active cells, its coarse scratch is set to a "stale" value (as left by an
//  earlier regrid or a fresh allocation), and ApplyBoundary (the production ghost
//  refresh: fine physical fill + SyncParabolicGhosts) is called once.  Checks, on every
//  rank (failures MPI-summed):
//   (A) coarse read-back: every coarse ghost cell across a physical face (all ng layers,
//       every row and column within ng/2 of the active range, i.e. every cell the
//       prolongation can read) holds the coarse-level BC value: f at the coarse centre of
//       the cell clamped into the active range along each physical direction
//       (zero-gradient), or 2 e_src - f(clamped) across the inner-x1 face for Dirichlet
//       variables.  The source cell (the clamped cell) is active or filled by the
//       exchange from a same-level or coarser neighbour; cells next to a finer
//       neighbour are skipped (the prolongation never reads them).
//   (B) the prolonged fine ghosts (every fine ghost cell in a coarser neighbour's region)
//       equal the min-mod prolongation of the linear field with those coarse ghosts: in a
//       direction where the parent coarse cell touches a zero-gradient physical face the
//       one-sided difference is 0, the min-mod slope is 0 and the value is f at the
//       coarse centre in that direction; elsewhere the slope is exact and the value is
//       f at the fine centre.  For the Dirichlet legs a = e_src, c = d = 0, so
//       f(x1min) = e_src and the Dirichlet coarse ghost is the linear extension: the fine
//       ghosts are the linear field exactly (a closed-form check of the source face).
//  Corners where a physical x1 face meets a block face: the coarse fill copies the
//  neighbour's coarse ghost (x1 pass after the exchange), so the x1 min-mod slope there
//  is 0, the insulated-face value (as Athena++); the fine fill runs before the exchange
//  and leaves u(is,js) in that fine corner (#411).  The test encodes the coarse rule.
//  Oracle: Layer 1 -- analytic (closed-form linear field; the BC rules of each operator's
//  ApplyBoundary at the coarse level, as Athena++ ApplyPhysicalBoundariesOnCoarseLevel,
//  Stone et al. 2020, ApJS 249, 4; min-mod prolongation, van Leer 1979).
//  Red before #396: the coarse ghosts keep the stale value (A fails everywhere) and the
//  fine ghosts next to the inner x1 face take the slope of the stale ghost (B fails).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_parabolic_coarse_bc_cpu.py (2D and
//  3D) and ..._mpicpu.py (4 ranks).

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
#include "diffusion/conduction_operator.hpp"
#include "diffusion/aniso_conduction_operator.hpp"
#include "radiation_fld/fld_grey_operator.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"
#include "opacity/multigroup_opacity.hpp"
#include "srcterms/alpha_operator.hpp"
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

//! one operator leg: field, Dirichlet variables (dlo..dhi, esrc < 0 => none)
struct Leg {
  std::string name;
  Linear f;
  Real esrc;
  int dlo, dhi;
};

//----------------------------------------------------------------------------------------
//! Fill u (active cells: f; ghosts: a sentinel) and the coarse scratch (stale), run
//! ApplyBoundary, then check (A) and (B).  Returns the number of failed cells (global).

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

  Real errA = 0.0, errB = 0.0, scale = std::fabs(leg.f.a) + 1.0;
  Real nA = 0.0, nB = 0.0;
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
    for (int n = 0; n < nvar; ++n)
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
      if (o[0] < 0 && phys[0][0] && leg.esrc >= 0.0 && n >= leg.dlo &&
          n <= leg.dhi) {
        ex = 2.0*leg.esrc - ex;
      }
      errA = std::fmax(errA, std::fabs(hc(m,n,ck,cj,ci) - ex)/scale);
      nA += 1.0;
    }

    // ---- (B) prolonged fine ghosts in coarser-neighbour regions
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < hu.extent_int(2); ++k)
    for (int j = 0; j < hu.extent_int(3); ++j)
    for (int i = 0; i < hu.extent_int(4); ++i) {
      int f[3] = {i, j, k};
      const int fs[3] = {is, js, ks}, fe[3] = {ie, je, ke};
      int o[3];
      for (int d = 0; d < 3; ++d) { o[d] = on[d] ? Off(f[d], fs[d], fe[d]) : 0; }
      if (o[0] == 0 && o[1] == 0 && o[2] == 0) { continue; }
      int lv = level_at(m, o[0], o[1], o[2]);
      if (lv < 0 || lv >= mylev) { continue; }   // not prolonged from a coarser block
      Real pos[3];
      const Real dxs[3] = {dx1, dx2, dx3}, org[3] = {x0, y0, z0};
      for (int d = 0; d < 3; ++d) {
        if (!on[d]) { pos[d] = 0.0; continue; }
        // parent coarse index (floor division)
        int rel = f[d] - fs[d];
        int pc = cs[d] + ((rel >= 0) ? rel/2 : -((1 - rel)/2));
        bool lo = (pc == cs[d]) && phys[d][0];
        bool hi = (pc == ce[d]) && phys[d][1];
        bool dir = (d == 0) && lo && leg.esrc >= 0.0 && n >= leg.dlo && n <= leg.dhi;
        if ((lo || hi) && !dir) {
          pos[d] = org[d] + (pc - cs[d] + 0.5)*2.0*dxs[d];   // min-mod slope 0
        } else {
          pos[d] = org[d] + (f[d] - fs[d] + 0.5)*dxs[d];      // exact linear slope
        }
      }
      Real ex = leg.f.F(n, pos[0], pos[1], pos[2]);
      errB = std::fmax(errB, std::fabs(hu(m,n,k,j,i) - ex)/scale);
      nB += 1.0;
    }
  }
  errA = GlobalMax(errA);
  errB = GlobalMax(errB);
  nA = GlobalSum(nA);
  nB = GlobalSum(nB);
  if (global_variable::my_rank == 0) {
    std::cout << "### " << leg.name << ": " << nA << " coarse ghost cells, max err "
              << errA << "; " << nB << " prolonged fine ghosts, max err " << errB
              << std::endl;
  }
  test.CheckTrue(nA > 0.0, leg.name + ": coarse ghost cells at physical faces checked");
  test.CheckTrue(nB > 0.0, leg.name + ": prolonged fine ghost cells checked");
  test.CheckTrue(errA < 1.0e-13, leg.name + ": coarse ghosts at physical faces hold the "
                 "coarse-level BC value (#396)");
  test.CheckTrue(errB < 1.0e-13, leg.name + ": prolonged fine ghosts next to physical "
                 "faces match the min-mod prolongation with the coarse BC (#396)");
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  unit_test::UnitTest test("parabolic_coarse_bc_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  test.CheckTrue(pmy_mesh_->multilevel, "the mesh is multilevel (SMR)");
  test.CheckTrue(pmy_mesh_->nmb_total > pmy_mesh_->nmb_rootx1*pmy_mesh_->nmb_rootx2*
                 pmy_mesh_->nmb_rootx3, "the refined bands were built");
  if (!pmy_mesh_->multilevel) { test.Finish(); return; }

  auto &indcs = pmy_mesh_->mb_indcs;
  const int nmb = pmbp->nmb_thispack;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? indcs.nx2 + 2*indcs.ng : 1;
  const int n3 = (indcs.nx3 > 1) ? indcs.nx3 + 2*indcs.ng : 1;
  const Real x1min = pmy_mesh_->mesh_size.x1min;
  // zero-gradient legs: a general linear field; Dirichlet legs: f(x1min) = e_src (x only)
  const Linear zg{2.0, 0.5, 0.25, 0.125, x1min};
  const Real esrc = 1.5;
  const Linear dl{esrc, 0.5, 0.0, 0.0, x1min};

  // isotropic conduction (5 conserved variables)
  {
    DvceArray5D<Real> u("pcb_cond_u", nmb, 5, n3, n2, n1);
    ConductionOperator op(pmbp, pin, u, 1.0, 5.0/3.0);
    RunLeg(test, pmbp, op, u, op.coarse(), Leg{"conduction", zg, -1.0, 0, -1});
  }
  // anisotropic conduction
  {
    DvceArray5D<Real> u("pcb_aniso_u", nmb, 5, n3, n2, n1);
    DvceArray5D<Real> bcc("pcb_aniso_bcc", nmb, 3, n3, n2, n1);
    anisocond::AnisoCondParams par;
    AnisotropicConductionOperator op(pmbp, pin, u, bcc, 5.0/3.0, par);
    RunLeg(test, pmbp, op, u, op.coarse(), Leg{"aniso_conduction", zg, -1.0, 0, -1});
  }
  // grey FLD: insulated, and with the inner-x1 Dirichlet source
  {
    DvceArray5D<Real> e("pcb_grey_e", nmb, 1, n3, n2, n1);
    FLDGreyOperator op(pmbp, pin, e, 1.0, 1.0, 2.0, -1.0);
    RunLeg(test, pmbp, op, e, op.coarse(), Leg{"fld_grey", zg, -1.0, 0, -1});
  }
  {
    DvceArray5D<Real> e("pcb_greyd_e", nmb, 1, n3, n2, n1);
    FLDGreyOperator op(pmbp, pin, e, 1.0, 1.0, 2.0, esrc);
    RunLeg(test, pmbp, op, e, op.coarse(), Leg{"fld_grey_source", dl, esrc, 0, 0});
  }
  // multigroup FLD (3 groups, Dirichlet source on every group)
  {
    const int ng = 3;
    opacity::MultigroupOpacity tab;
    tab.Allocate(ng, 2, 2, 1.0, 1.0e3, 1.0e-4, 1.0e0);
    auto hk = Kokkos::create_mirror_view(tab.rosseland);
    Kokkos::deep_copy(hk, 1.0);
    Kokkos::deep_copy(tab.rosseland, hk);
    DvceArray5D<Real> e("pcb_mg_e", nmb, ng, n3, n2, n1);
    FLDMultigroupOperator op(pmbp, pin, e, tab, 1.0, 1.0, 1.0, 2.0, esrc);
    RunLeg(test, pmbp, op, e, op.coarse(), Leg{"fld_multigroup_source", dl, esrc, 0,
                                                ng - 1});
  }
  // alpha diffusion (one variable)
  {
    DvceArray5D<Real> u("pcb_alpha_u", nmb, 1, n3, n2, n1);
    DvceArray5D<Real> dc("pcb_alpha_d", nmb, 1, n3, n2, n1);
    hed::AlphaDiffusionOperator op(pmbp, pin, u, 0, dc, 0.0, false, 10);
    RunLeg(test, pmbp, op, u, op.coarse(), Leg{"alpha_diffusion", zg, -1.0, 0, -1});
  }
  test.Finish();
}
