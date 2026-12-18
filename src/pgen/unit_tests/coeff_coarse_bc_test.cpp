//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file coeff_coarse_bc_test.cpp
//  \brief Unit test (#413): the per-cell coefficient fields of the parabolic operators
//  (grey FLD chi, multigroup FLD chi_g, resb eta) fill the COARSE ghost cells at
//  physical faces before the coarse/fine prolongation of their ghost exchange reads
//  them, on an SMR mesh.
//
//  Each field is refreshed pointwise from u0 on every cell, ghosts included
//  (MHD::RefreshFldLocalChi / RefreshMgfldLocalChi / RefreshResbEtaLocal), then
//  exchanged with SyncParabolicGhosts.  On a multilevel mesh the exchange prolongs the
//  fine ghosts next to a coarser neighbour from the coarse scratch, and the min-mod
//  slope of a coarse cell next to a physical face reads the coarse ghost across that
//  face, which no neighbour sends (#371/#396 class).  #413 installs, for these three
//  fields, the restriction of the fine physical ghosts into those coarse ghosts
//  (MeshBoundaryValuesCC::RestrictPhysicalGhostsCC): the coarse ghost is the cell
//  average of the fine coefficient, as next to a same-level neighbour
//  (FillCoarseInBndryCC) and in the coarse active cells (RestrictCC).
//
//  Mesh (deck): the two-band SMR box of parabolic_coarse_bc_test (physical faces on
//  every side, refined bands across the whole box in x1 and in x2), with a tabulated_3t
//  (Al IONMIX) gas and the grey FLD, multigroup FLD and resb operators built with their
//  local coefficients on.
//  Part 1 (Layer 1, analytic).  For each field, a linear field per variable n
//      f_n(x,y,z) = a + s_n [ b (x - x1min) + c y + d z ],   s_n = 1 + n/2,
//  is written in EVERY cell (active and ghost; this is what a pointwise refresh of a
//  linear state gives), the coarse scratch is set to a stale value, and the production
//  exchange of that field (its own MeshBoundaryValuesCC with the hook installed by the
//  MHD constructor) runs once.  Checks (MPI-reduced):
//   (A) every coarse ghost across a physical face that the prolongation can read (one
//       coarse layer across the face, transverse within ng/2 of the active range) holds
//       f at the coarse cell centre: the restriction of a linear field (Cartesian 2^d
//       mean) is exact there;
//   (B) every fine ghost prolonged from a coarser neighbour holds f at the fine cell
//       centre: with every coarse cell the restriction of the linear field, the min-mod
//       slopes are exact (van Leer 1979, JCP 32, 101).  A zero-gradient coarse ghost
//       would clip the slope to 0 next to the face and fail this; a stale ghost fails it.
//  Part 2 (Layer 2 self-consistency of the production wiring; Part 1 (B) is the
//  binding analytic gate).  u0 is set to a smooth state with rho and
//  Te varying in every direction (ghosts included), the three production refreshes run,
//  and every coarse ghost of (A)'s set must equal the mean of the 2^d fine physical
//  ghosts it covers, read back from the refreshed field, to 1e-13 relative; the fields
//  must be finite and positive.  This checks the hook is installed on the production
//  path.
//  Red before #413: the coarse ghosts keep the stale value (A, Part 2 fail) and the fine
//  ghosts next to the outer physical faces take a clipped or stale slope (B fails).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_coeff_coarse_bc_cpu.py (2D and 3D)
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
#include "bvals/bvals.hpp"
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

struct Linear {
  Real a, b, c, d, x1min;
  Real F(int n, Real x, Real y, Real z) const {
    return a + (1.0 + 0.5*n)*(b*(x - x1min) + c*y + d*z);
  }
};

//! geometry of one MeshBlock on the host
struct Blk {
  Real x0, y0, z0, dx[3];
  bool phys[3][2];
  int lev;
};

Blk GetBlk(MeshBlockPack *pmbp, int m) {
  auto &size = pmbp->pmb->mb_size;
  auto &mbbcs = pmbp->pmb->mb_bcs;
  const bool x2on = pmbp->pmesh->multi_d, x3on = pmbp->pmesh->three_d;
  Blk b;
  b.x0 = size.h_view(m).x1min;
  b.y0 = size.h_view(m).x2min;
  b.z0 = size.h_view(m).x3min;
  b.dx[0] = size.h_view(m).dx1;
  b.dx[1] = size.h_view(m).dx2;
  b.dx[2] = size.h_view(m).dx3;
  b.phys[0][0] = Physical(mbbcs.h_view(m,BoundaryFace::inner_x1));
  b.phys[0][1] = Physical(mbbcs.h_view(m,BoundaryFace::outer_x1));
  b.phys[1][0] = x2on && Physical(mbbcs.h_view(m,BoundaryFace::inner_x2));
  b.phys[1][1] = x2on && Physical(mbbcs.h_view(m,BoundaryFace::outer_x2));
  b.phys[2][0] = x3on && Physical(mbbcs.h_view(m,BoundaryFace::inner_x3));
  b.phys[2][1] = x3on && Physical(mbbcs.h_view(m,BoundaryFace::outer_x3));
  b.lev = pmbp->pmb->mb_lev.h_view(m);
  return b;
}

//! true if coarse cell c[] is across a physical face in some direction and within ng/2
//! of the coarse active range in every direction (the cells the hook fills)
bool HookCell(const int c[3], const int cs[3], const int ce[3], const bool on[3],
              const Blk &b, int cn) {
  bool across = false;
  for (int d = 0; d < 3; ++d) {
    if (!on[d]) { continue; }
    if (c[d] < cs[d] - cn || c[d] > ce[d] + cn) { return false; }
    const int o = Off(c[d], cs[d], ce[d]);
    if (o != 0 && b.phys[d][(o + 1)/2]) { across = true; }
  }
  return across;
}

//----------------------------------------------------------------------------------------
//! Part 1: linear field in every cell, stale coarse scratch, one production exchange.

void LinearLeg(unit_test::UnitTest &test, MeshBlockPack *pmbp, const std::string &name,
               MeshBoundaryValuesCC *pbval, DvceArray5D<Real> &a, DvceArray5D<Real> &ca,
               const Linear &lf) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int cn = indcs.ng/2;
  const int fs[3] = {indcs.is, indcs.js, indcs.ks};
  const int fe[3] = {indcs.ie, indcs.je, indcs.ke};
  const int cs[3] = {indcs.cis, indcs.cjs, indcs.cks};
  const int ce[3] = {indcs.cie, indcs.cje, indcs.cke};
  const bool on[3] = {true, pmbp->pmesh->multi_d, pmbp->pmesh->three_d};
  const int nmb = pmbp->nmb_thispack, nvar = a.extent_int(1);
  const int nnghbr = pmbp->pmb->nnghbr;
  auto &nghbr = pmbp->pmb->nghbr;
  const Real STALE = -7.0;

  auto ha = Kokkos::create_mirror_view(a);
  for (int m = 0; m < nmb; ++m) {
    const Blk b = GetBlk(pmbp, m);
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < a.extent_int(2); ++k)
    for (int j = 0; j < a.extent_int(3); ++j)
    for (int i = 0; i < a.extent_int(4); ++i) {
      Real x = b.x0 + (i - fs[0] + 0.5)*b.dx[0];
      Real y = on[1] ? b.y0 + (j - fs[1] + 0.5)*b.dx[1] : 0.0;
      Real z = on[2] ? b.z0 + (k - fs[2] + 0.5)*b.dx[2] : 0.0;
      ha(m,n,k,j,i) = lf.F(n, x, y, z);
    }
  }
  Kokkos::deep_copy(a, ha);
  Kokkos::deep_copy(ca, STALE);

  pbval->SyncParabolicGhosts(a, ca);

  Kokkos::deep_copy(ha, a);
  auto hc = Kokkos::create_mirror_view(ca);
  Kokkos::deep_copy(hc, ca);

  // level of the neighbour at offset (o1,o2,o3); -1 if none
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

  const Real scale = std::fabs(lf.a) + 1.0;
  Real errA = 0.0, errB = 0.0, nA = 0.0, nB = 0.0;
  for (int m = 0; m < nmb; ++m) {
    const Blk b = GetBlk(pmbp, m);
    const Real org[3] = {b.x0, b.y0, b.z0};
    // (A) coarse ghosts across physical faces
    for (int n = 0; n < nvar; ++n)
    for (int ck = 0; ck < hc.extent_int(2); ++ck)
    for (int cj = 0; cj < hc.extent_int(3); ++cj)
    for (int ci = 0; ci < hc.extent_int(4); ++ci) {
      const int c[3] = {ci, cj, ck};
      if (!HookCell(c, cs, ce, on, b, cn)) { continue; }
      Real p[3];
      for (int d = 0; d < 3; ++d) {
        p[d] = on[d] ? org[d] + (c[d] - cs[d] + 0.5)*2.0*b.dx[d] : 0.0;
      }
      errA = std::fmax(errA, std::fabs(hc(m,n,ck,cj,ci) - lf.F(n, p[0], p[1], p[2]))
                             /scale);
      nA += 1.0;
    }
    // (B) fine ghosts prolonged from a coarser neighbour
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < ha.extent_int(2); ++k)
    for (int j = 0; j < ha.extent_int(3); ++j)
    for (int i = 0; i < ha.extent_int(4); ++i) {
      const int f[3] = {i, j, k};
      int o[3];
      for (int d = 0; d < 3; ++d) { o[d] = on[d] ? Off(f[d], fs[d], fe[d]) : 0; }
      if (o[0] == 0 && o[1] == 0 && o[2] == 0) { continue; }
      int lv = level_at(m, o[0], o[1], o[2]);
      if (lv < 0 || lv >= b.lev) { continue; }   // not prolonged from a coarser block
      Real p[3];
      for (int d = 0; d < 3; ++d) {
        p[d] = on[d] ? org[d] + (f[d] - fs[d] + 0.5)*b.dx[d] : 0.0;
      }
      errB = std::fmax(errB, std::fabs(ha(m,n,k,j,i) - lf.F(n, p[0], p[1], p[2]))/scale);
      nB += 1.0;
    }
  }
  errA = GlobalMax(errA);
  errB = GlobalMax(errB);
  nA = GlobalSum(nA);
  nB = GlobalSum(nB);
  if (global_variable::my_rank == 0) {
    std::cout << "### " << name << " (linear): " << nA << " coarse ghost cells, max err "
              << errA << "; " << nB << " prolonged fine ghosts, max err " << errB
              << std::endl;
  }
  test.CheckTrue(nA > 0.0, name + ": coarse ghosts at physical faces checked");
  test.CheckTrue(nB > 0.0, name + ": prolonged fine ghosts checked");
  test.CheckTrue(errA < 1.0e-13, name + ": coarse ghosts at physical faces hold the "
                 "restriction of the linear field (#413)");
  test.CheckTrue(errB < 1.0e-13, name + ": prolonged fine ghosts reproduce the linear "
                 "field exactly (#413)");
}

//----------------------------------------------------------------------------------------
//! Part 2: after the production refresh, every coarse ghost of (A)'s set is the mean of
//! the fine physical ghosts it covers (Cartesian 2^d mean).

void RefreshLeg(unit_test::UnitTest &test, MeshBlockPack *pmbp, const std::string &name,
                DvceArray5D<Real> &a, DvceArray5D<Real> &ca) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int cn = indcs.ng/2;
  const int fs[3] = {indcs.is, indcs.js, indcs.ks};
  const int cs[3] = {indcs.cis, indcs.cjs, indcs.cks};
  const int ce[3] = {indcs.cie, indcs.cje, indcs.cke};
  const bool on[3] = {true, pmbp->pmesh->multi_d, pmbp->pmesh->three_d};
  const int nmb = pmbp->nmb_thispack, nvar = a.extent_int(1);
  auto ha = Kokkos::create_mirror_view(a);
  Kokkos::deep_copy(ha, a);
  auto hc = Kokkos::create_mirror_view(ca);
  Kokkos::deep_copy(hc, ca);
  Real err = 0.0, cnt = 0.0, bad = 0.0;
  for (int m = 0; m < nmb; ++m) {
    const Blk b = GetBlk(pmbp, m);
    for (int n = 0; n < nvar; ++n)
    for (int k = 0; k < ha.extent_int(2); ++k)
    for (int j = 0; j < ha.extent_int(3); ++j)
    for (int i = 0; i < ha.extent_int(4); ++i) {
      if (!(std::isfinite(ha(m,n,k,j,i)) && ha(m,n,k,j,i) > 0.0)) { bad += 1.0; }
    }
    for (int n = 0; n < nvar; ++n)
    for (int ck = 0; ck < hc.extent_int(2); ++ck)
    for (int cj = 0; cj < hc.extent_int(3); ++cj)
    for (int ci = 0; ci < hc.extent_int(4); ++ci) {
      const int c[3] = {ci, cj, ck};
      if (!HookCell(c, cs, ce, on, b, cn)) { continue; }
      const int f0 = (ci - cs[0])*2 + fs[0];
      const int f1 = on[1] ? (cj - cs[1])*2 + fs[1] : cj;
      const int f2 = on[2] ? (ck - cs[2])*2 + fs[2] : ck;
      Real sum = 0.0, w = 0.0;
      for (int dk = 0; dk < (on[2] ? 2 : 1); ++dk)
      for (int dj = 0; dj < (on[1] ? 2 : 1); ++dj)
      for (int di = 0; di < 2; ++di) {
        sum += ha(m,n,f2+dk,f1+dj,f0+di);
        w += 1.0;
      }
      const Real ex = sum/w;
      err = std::fmax(err, std::fabs(hc(m,n,ck,cj,ci) - ex)/std::fabs(ex));
      cnt += 1.0;
    }
  }
  err = GlobalMax(err);
  cnt = GlobalSum(cnt);
  bad = GlobalSum(bad);
  if (global_variable::my_rank == 0) {
    std::cout << "### " << name << " (refresh): " << cnt << " coarse ghost cells, max "
              << "rel err " << err << "; " << bad << " non-finite or non-positive values"
              << std::endl;
  }
  test.CheckTrue(cnt > 0.0, name + ": refreshed coarse ghosts at physical faces checked");
  test.CheckTrue(bad == 0.0, name + ": refreshed field finite and positive");
  test.CheckTrue(err < 1.0e-13, name + ": after the production refresh the coarse ghosts "
                 "at physical faces are the mean of the fine physical ghosts (#413)");
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  if (restart) return;
  unit_test::UnitTest test("coeff_coarse_bc_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  test.CheckTrue(pmy_mesh_->multilevel, "the mesh is multilevel (SMR)");
  test.CheckTrue(pmy_mesh_->nmb_total > pmy_mesh_->nmb_rootx1*pmy_mesh_->nmb_rootx2*
                 pmy_mesh_->nmb_rootx3, "the refined bands were built");
  const bool built = (pmhd != nullptr && pmhd->pbval_fld_chi != nullptr &&
                      pmhd->pbval_mgfld_chi != nullptr &&
                      pmhd->pbval_resb_eta != nullptr);
  test.CheckTrue(built, "grey FLD, multigroup FLD and resb local coefficients built");
  if (!pmy_mesh_->multilevel || !built) { test.Finish(); return; }

  const Real x1min = pmy_mesh_->mesh_size.x1min;
  const Linear lf{2.0, 0.5, 0.25, 0.125, x1min};

  // ---- Part 1: linear fields through the production exchanges
  LinearLeg(test, pmbp, "fld_chi", pmhd->pbval_fld_chi, pmhd->fld_chi_cell,
            pmhd->fld_chi_coarse, lf);
  LinearLeg(test, pmbp, "mgfld_chi", pmhd->pbval_mgfld_chi, pmhd->mgfld_chi_cell,
            pmhd->mgfld_chi_coarse, lf);
  LinearLeg(test, pmbp, "resb_eta", pmhd->pbval_resb_eta, pmhd->resb_eta5,
            pmhd->resb_eta5_coarse, lf);

  // ---- Part 2: a smooth tabulated_3t state (ghosts included), production refreshes
  {
    auto &indcs = pmy_mesh_->mb_indcs;
    const int is = indcs.is, js = indcs.js, ks = indcs.ks;
    auto u0 = pmhd->u0;
    auto eos = pmhd->eos_tbl;
    const int eidx = pmhd->nmhd;
    const int nvaru = u0.extent_int(1);
    auto size = pmbp->pmb->mb_size;
    const int nmb1 = pmbp->nmb_thispack - 1;
    const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
    const bool x2on = pmy_mesh_->multi_d, x3on = pmy_mesh_->three_d;
    const Real pi = std::acos(-1.0);
    par_for("ccb_ic", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real x = size.d_view(m).x1min + (i - is + 0.5)*size.d_view(m).dx1;
      Real y = x2on ? size.d_view(m).x2min + (j - js + 0.5)*size.d_view(m).dx2 : 0.0;
      Real z = x3on ? size.d_view(m).x3min + (k - ks + 0.5)*size.d_view(m).dx3 : 0.0;
      Real ph = 2.0*pi*(x + 0.7*y + 0.4*z);
      Real rho = 0.5 + 0.3*Kokkos::cos(ph);            // 0.2 .. 0.8 code density
      Real te  = 20.0*Kokkos::exp(1.0*Kokkos::sin(ph));   // ~7 .. 54 eV
      for (int n = 0; n < nvaru; ++n) { u0(m,n,k,j,i) = 0.0; }
      u0(m,IDN,k,j,i) = rho;
      Real e_ele = rho*eos.EnergyEle(rho, te);
      u0(m,eidx,k,j,i) = e_ele;
      u0(m,IEN,k,j,i) = e_ele + rho*eos.EnergyIon(rho, te);
    });
    pmhd->RefreshFldLocalChi();
    pmhd->RefreshMgfldLocalChi();
    pmhd->RefreshResbEtaLocal();
    RefreshLeg(test, pmbp, "fld_chi", pmhd->fld_chi_cell, pmhd->fld_chi_coarse);
    RefreshLeg(test, pmbp, "mgfld_chi", pmhd->mgfld_chi_cell, pmhd->mgfld_chi_coarse);
    RefreshLeg(test, pmbp, "resb_eta", pmhd->resb_eta5, pmhd->resb_eta5_coarse);
  }
  test.Finish();
}
