//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file prolongation.cpp
//! \brief functions to prolongate data at boundaries for cell-centered and face-centered
//! variables. Functions are members of MeshBoundaryValuesCC or MeshBoundaryValuesFC
//! classes.

#include <cstdlib>
#include <iostream>
#include <iomanip>    // std::setprecision()

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "bvals.hpp"
#include "mesh/prolongation.hpp" // implements prolongation operators
#include "mesh/restriction.hpp" // implements restriction operators

#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "mesh/nghbr_index.hpp"

namespace {
//----------------------------------------------------------------------------------------
//! \fn bool FineGhostOnEitherSide()
//! \brief #393: true if one of the two fine cells (lo, lo+1 along the face normal, at the
//! transverse fine indices t1/t2) next to a ghost face lies in a ghost region that was
//! filled from a neighbour at the SAME or a FINER level.  Such a face is a copy (or
//! restriction) of that neighbour's own face, i.e. the fine value, and the coarse/fine
//! prolongation must not overwrite it: otherwise the ghost cell on the neighbour's side
//! holds the copied faces plus one interpolated face and is not div-free (the overlapping
//! edge/corner buffers of buffs_fc.cpp).  This is the rule of Athena++
//! BoundaryValues::ProlongateGhostCells (nblevel >= mylevel -> skip the shared face;
//! Stone et al. 2020, ApJS 249, 4), written per face because here a prolongation region
//! can span more than one neighbour offset in the transverse directions.  With 2:1
//! balance over all 26 neighbours a finer region never touches a region prolonged from a
//! coarser neighbour, so in practice only the same-level case occurs; there the coarse
//! face cb is the restriction of exactly these copied faces (ProlFCSame), so the Toth &
//! Roe internal faces close the prolonged cells as before.  The active-cell return below
//! is a guard only (the prolongation ranges never reach a face next to an active cell).
//! Arguments: n = 0/1/2 face normal direction; fi/fj/fk = fine index of the face
//! (fi along x1 etc., the normal index is the face index); is..ke the active range.

KOKKOS_INLINE_FUNCTION
int GhostOffset(const int f, const int s, const int e) {
  return (f < s) ? -1 : ((f > e) ? 1 : 0);
}

KOKKOS_INLINE_FUNCTION
bool FineGhostOnEitherSide(const int n, const int fi, const int fj, const int fk,
                           const int is, const int ie, const int js, const int je,
                           const int ks, const int ke, const bool multi_d,
                           const bool three_d, const int mylev, const int nnghbr,
                           const DualArray2D<NeighborBlock> &nghbr, const int m) {
  for (int side = -1; side <= 0; ++side) {
    // the cell on the low (side = -1) or high (side = 0) side of the face
    const int ci = fi + ((n == 0) ? side : 0);
    const int cj = fj + ((n == 1) ? side : 0);
    const int ck = fk + ((n == 2) ? side : 0);
    const int o1 = GhostOffset(ci, is, ie);
    const int o2 = multi_d ? GhostOffset(cj, js, je) : 0;
    const int o3 = three_d ? GhostOffset(ck, ks, ke) : 0;
    if (o1 == 0 && o2 == 0 && o3 == 0) { return true; }   // an active cell: never write
    // same-level and finer neighbours always occupy sub-block (0,0) of their offset
    const int nn = NeighborIndex(o1, o2, o3, 0, 0);
    if (nn >= 0 && nn < nnghbr && nghbr.d_view(m,nn).gid >= 0 &&
        nghbr.d_view(m,nn).lev >= mylev) {
      return true;
    }
  }
  return false;
}
}  // namespace
//----------------------------------------------------------------------------------------
//! \fn void FillCoarseInBndryCC()
//! \brief To ensure that the coarse array is up-to-date in all neighboring cells touched
//! by the prolongation interpolation stencil, data is restricted to coarse array in
//! boundaries between MeshBlocks at the same level.

void MeshBoundaryValuesCC::FillCoarseInBndryCC(DvceArray5D<Real> &a,
                                               DvceArray5D<Real> &ca,
                                               bool is_z4c) {
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;
  //bool not_z4c = (pmbp->pz4c == nullptr)? true : false;

  int nvar = a.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  int nmnv = nmb*nnghbr*nvar;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &rbuf = recvbuf;
  auto &indcs  = pmy_pack->pmesh->mb_indcs;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto &nx1 = pmy_pack->pmesh->mb_indcs.nx1;
  auto &nx2 = pmy_pack->pmesh->mb_indcs.nx2;
  auto &nx3 = pmy_pack->pmesh->mb_indcs.nx3;
  auto& restrict_2nd = pmy_pack->pmesh->pmr->weights.restrict_2nd;
  auto& restrict_4th = pmy_pack->pmesh->pmr->weights.restrict_4th;
  auto& restrict_4th_edge = pmy_pack->pmesh->pmr->weights.restrict_4th_edge;

  // Restrict data into coarse array in any boundary filled with data from the same
  // level.  This ensures data in the coarse array at corners where one direction is a
  // coarser level and the other the same level is filled properly.
  // (Only needed in multidimensions)

  // (also needed in the 2D axisymmetric (r,z) mode of ADR-0016, where multi_d is false)
  const bool rz_d = pmy_pack->pmesh->rz_d;
  if (multi_d || rz_d) {
    auto &cis = indcs.cis;
    auto &cjs = indcs.cjs;
    auto &cks = indcs.cks;
    auto &mbsize = pmy_pack->pmb->mb_size;
    // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
    Kokkos::TeamPolicy<> policy(DevExeSpace(), nmnv, Kokkos::AUTO);
    Kokkos::parallel_for("ProlCCSame", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
      const int m = (tmember.league_rank())/(nnghbr*nvar);
      const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
      const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);

      // only restrict when neighbor exists and is at SAME level
      if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev == mblev.d_view(m))) {
        // loop over indices for receives at same level, but convert loop limits to
        // coarse array
        int il = (rbuf[n].isame[0].bis + cis)/2;
        int iu = (rbuf[n].isame[0].bie + cis)/2;
        int jl = (rbuf[n].isame[0].bjs + cjs)/2;
        int ju = (rbuf[n].isame[0].bje + cjs)/2;
        int kl = (rbuf[n].isame[0].bks + cks)/2;
        int ku = (rbuf[n].isame[0].bke + cks)/2;

        const int ni = iu - il + 1;
        const int nj = ju - jl + 1;
        const int nk = ku - kl + 1;
        const int nkji = nk*nj*ni;
        const int nji  = nj*ni;

        // Middle loop over k,j,i
        Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkji),[&](const int idx) {
          int k = idx/nji;
          int j = (idx - k*nji)/ni;
          int i = (idx - k*nji - j*ni) + il;
          j += jl;
          k += kl;

          // indices refer to coarse array.  So must compute indices for fine array
          int finei = (i - indcs.cis)*2 + indcs.is;
          int finej = (j - indcs.cjs)*2 + indcs.js;
          int finek = (k - indcs.cks)*2 + indcs.ks;

          // restrict in the 2D (r,z) plane: volume-weighted (see RestrictCC)
          if (rz_d) {
            Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
            Real rm   = LeftEdgeX(finei  -indcs.is, nx1, x1mn, x1mx);
            Real rmid = LeftEdgeX(finei+1-indcs.is, nx1, x1mn, x1mx);
            Real rp   = LeftEdgeX(finei+2-indcs.is, nx1, x1mn, x1mx);
            Real v0 = 0.5*(rmid*rmid - rm*rm), v1 = 0.5*(rp*rp - rmid*rmid);
            ca(m,v,k,j,i) = (v0*(a(m,v,finek,finej,finei  )
                                 + a(m,v,finek+1,finej,finei  ))
                           + v1*(a(m,v,finek,finej,finei+1)
                                 + a(m,v,finek+1,finej,finei+1)))
                           /(2.0*(v0 + v1));
          // restrict in 2D
          } else if (!(three_d)) {
            ca(m,v,kl,j,i) = 0.25*(a(m,v,kl,finej  ,finei) + a(m,v,kl,finej  ,finei+1)
                                 + a(m,v,kl,finej+1,finei) + a(m,v,kl,finej+1,finei+1));
          // restrict in 3D
          } else {
            if (!is_z4c) {
              ca(m,v,k,j,i) = 0.125*(
                  a(m,v,finek  ,finej  ,finei) + a(m,v,finek  ,finej  ,finei+1)
                + a(m,v,finek  ,finej+1,finei) + a(m,v,finek  ,finej+1,finei+1)
                + a(m,v,finek+1,finej,  finei) + a(m,v,finek+1,finej,  finei+1)
                + a(m,v,finek+1,finej+1,finei) + a(m,v,finek+1,finej+1,finei+1));
            } else {
                switch (indcs.ng) {
                  case 2: ca(m,v,k,j,i) = RestrictInterpolation<2>(m,v,finek,finej,finei,
                              nx1,nx2,nx3,a,restrict_2nd,restrict_4th,restrict_4th_edge);
                          break;
                  case 4: ca(m,v,k,j,i) = RestrictInterpolation<4>(m,v,finek,finej,finei,
                              nx1,nx2,nx3,a,restrict_2nd,restrict_4th,restrict_4th_edge);
                          break;
                }
            }
          }
        });
      }
      tmember.team_barrier();
    });
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ProlongateCC()
//! \brief Prolongate data at boundaries for cell-centered data.
//! Code here is based on MeshRefinement::ProlongateCellCenteredValues() in C++ version

void MeshBoundaryValuesCC::ProlongateCC(DvceArray5D<Real> &a, DvceArray5D<Real> &ca,
    bool is_z4c) {
  if (!is_z4c) {AxisParityCoarseCC(ca);}
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;

  // ptr to z4c, which requires different prolongation/restriction scheme
  //bool not_z4c = (pmbp->pz4c == nullptr)? true : false;

  int nvar = a.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  int nmnv = nmb*nnghbr*nvar;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &rbuf = recvbuf;
  auto &indcs  = pmy_pack->pmesh->mb_indcs;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  auto &nx1 = indcs.nx1;
  auto &nx2 = indcs.nx2;
  auto &nx3 = indcs.nx3;
  auto& prolong_2nd = pmy_pack->pmesh->pmr->weights.prolong_2nd;
  auto& prolong_4th = pmy_pack->pmesh->pmr->weights.prolong_4th;

  // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmnv, Kokkos::AUTO);
  Kokkos::parallel_for("ProlCC", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr*nvar);
    const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
    const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);

    // only prolongate when neighbor exists and is at coarser level
    if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev < mblev.d_view(m))) {
      // loop over indices for prolongation on this buffer
      int il = rbuf[n].iprol[0].bis;
      int iu = rbuf[n].iprol[0].bie;
      int jl = rbuf[n].iprol[0].bjs;
      int ju = rbuf[n].iprol[0].bje;
      int kl = rbuf[n].iprol[0].bks;
      int ku = rbuf[n].iprol[0].bke;
      const int ni = iu - il + 1;
      const int nj = ju - jl + 1;
      const int nk = ku - kl + 1;
      const int nkji = nk*nj*ni;
      const int nji  = nj*ni;

      // Middle loop over k,j,i
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkji), [&](const int idx) {
        int k = idx/nji;
        int j = (idx - k*nji)/ni;
        int i = (idx - k*nji - j*ni) + il;
        j += jl;
        k += kl;

        // indices for prolongation refer to coarse array.  So must compute
        // indices for fine array
        int fi = (i - indcs.cis)*2 + indcs.is;
        int fj = (j - indcs.cjs)*2 + indcs.js;
        int fk = (k - indcs.cks)*2 + indcs.ks;
        // call inlined prolongation operator for CC variables
        if (!is_z4c) {
          ProlongCC(m,v,k,j,i,fk,fj,fi,multi_d,three_d,ca,a);
        } else {
          switch (indcs.ng) {
            case 2: HighOrderProlongCC<2>(m,v,k,j,i,fk,fj,fi,nx1,nx2,nx3,
                                          ca,a,prolong_2nd);
                    break;
            case 4: HighOrderProlongCC<4>(m,v,k,j,i,fk,fj,fi,nx1,nx2,nx3,
                                          ca,a,prolong_4th);
                    break;
          }
        }
      });
    }
    tmember.team_barrier();
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void FillCoarseInBndryFC()
//! \brief As in the case of cell-centered variables, to ensure that the coarse field is
//! up-to-date in all neighboring cells touched by the prolongation interpolation stencil,
//! data is also restricted to coarse array in boundaries between MeshBlocks at the same
//! level.

void MeshBoundaryValuesFC::FillCoarseInBndryFC(DvceFaceFld4D<Real> &b,
                                           DvceFaceFld4D<Real> &cb) {
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;

  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &indcs  = pmy_pack->pmesh->mb_indcs;
  auto &mblev = pmy_pack->pmb->mb_lev;
  bool &multi_d = pmy_pack->pmesh->multi_d;
  bool &three_d = pmy_pack->pmesh->three_d;

  // Restrict data into coarse array in any boundary filled with data from the same
  // level. (Only needed in multidimensions)

  // (also needed in the 2D axisymmetric (r,z) mode of ADR-0016, where multi_d is false)
  const bool rz_d = pmy_pack->pmesh->rz_d;
  if (multi_d || rz_d) {
    int nmnv = 3*nmb*nnghbr;
    auto &rbuf = recvbuf;
    auto &cis = indcs.cis;
    auto &cjs = indcs.cjs;
    auto &cks = indcs.cks;
    auto &mbsize = pmy_pack->pmb->mb_size;
    auto &nx1 = indcs.nx1;
    // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
    Kokkos::TeamPolicy<> policy(DevExeSpace(), nmnv, Kokkos::AUTO);
    Kokkos::parallel_for("ProlFCSame", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
      const int m = (tmember.league_rank())/(3*nnghbr);
      const int n = (tmember.league_rank() - m*(3*nnghbr))/3;
      const int v = (tmember.league_rank() - m*(3*nnghbr) - 3*n);

      // only restrict when neighbor exists and is at SAME level
      if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev == mblev.d_view(m))) {
        // loop over indices for receives at same level, but convert loop limits to
        // coarse array
        int il = (rbuf[n].isame[v].bis + cis)/2;
        int iu = (rbuf[n].isame[v].bie + cis)/2;
        int jl = (rbuf[n].isame[v].bjs + cjs)/2;
        int ju = (rbuf[n].isame[v].bje + cjs)/2;
        int kl = (rbuf[n].isame[v].bks + cks)/2;
        int ku = (rbuf[n].isame[v].bke + cks)/2;

        const int ni = iu - il + 1;
        const int nj = ju - jl + 1;
        const int nk = ku - kl + 1;
        const int nkji = nk*nj*ni;
        const int nji  = nj*ni;

        // Middle loop over k,j,i
        Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkji),[&](const int idx) {
          int k = idx/nji;
          int j = (idx - k*nji)/ni;
          int i = (idx - k*nji - j*ni) + il;
          j += jl;
          k += kl;

          // indices refer to coarse array.  So must compute indices for fine array
          int fk = (k - indcs.cks)*2 + indcs.ks;
          int fj = (j - indcs.cjs)*2 + indcs.js;
          int fi = (i - indcs.cis)*2 + indcs.is;

          // restrict in the 2D (r,z) plane: flux-weighted (see RestrictFC)
          if (rz_d) {
            if (v==0) {
              cb.x1f(m,k,j,i) = 0.5*(b.x1f(m,fk,fj,fi) + b.x1f(m,fk+1,fj,fi));
            } else if (v==1) {
              // B_phi lives on both x2-faces (j=cjs, cjs+1) of the single phi cell
              Real b2c = 0.25*(b.x2f(m,fk  ,fj,fi) + b.x2f(m,fk  ,fj,fi+1)
                             + b.x2f(m,fk+1,fj,fi) + b.x2f(m,fk+1,fj,fi+1));
              cb.x2f(m,k,cjs  ,i) = b2c;
              cb.x2f(m,k,cjs+1,i) = b2c;
            } else {
              Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
              Real rm   = LeftEdgeX(fi  -indcs.is, nx1, x1mn, x1mx);
              Real rmid = LeftEdgeX(fi+1-indcs.is, nx1, x1mn, x1mx);
              Real rp   = LeftEdgeX(fi+2-indcs.is, nx1, x1mn, x1mx);
              Real a0 = 0.5*(rmid*rmid - rm*rm), a1 = 0.5*(rp*rp - rmid*rmid);
              cb.x3f(m,k,j,i) = (a0*b.x3f(m,fk,fj,fi) + a1*b.x3f(m,fk,fj,fi+1))/(a0 + a1);
            }
          // restrict in 2D
          } else if (!(three_d)) {
            if (v==0) {
              cb.x1f(m,kl,j,i) = 0.5*(b.x1f(m,kl,fj,fi) + b.x1f(m,kl,fj+1,fi));
            } else if (v==1) {
              cb.x2f(m,kl,j,i) = 0.5*(b.x2f(m,kl,fj,fi) + b.x2f(m,kl,fj,fi+1));
            } else {
              Real b3c = 0.25*(b.x3f(m,kl,fj  ,fi) + b.x3f(m,kl,fj  ,fi+1)
                             + b.x3f(m,kl,fj+1,fi) + b.x3f(m,kl,fj+1,fi+1));
              cb.x3f(m,kl  ,j,i) = b3c;
              cb.x3f(m,kl+1,j,i) = b3c;
            }

          // restrict in 3D
          } else {
            if (v==0) {
              cb.x1f(m,k,j,i) = 0.25*(b.x1f(m,fk  ,fj,fi) + b.x1f(m,fk  ,fj+1,fi)
                                    + b.x1f(m,fk+1,fj,fi) + b.x1f(m,fk+1,fj+1,fi));
            } else if (v==1) {
              cb.x2f(m,k,j,i) = 0.25*(b.x2f(m,fk  ,fj,fi) + b.x2f(m,fk  ,fj,fi+1)
                                    + b.x2f(m,fk+1,fj,fi) + b.x2f(m,fk+1,fj,fi+1));
            } else {
              cb.x3f(m,k,j,i) = 0.25*(b.x3f(m,fk,fj  ,fi) + b.x3f(m,fk,fj  ,fi+1)
                                    + b.x3f(m,fk,fj+1,fi) + b.x3f(m,fk,fj+1,fi+1));
            }
          }
        });
      }
      tmember.team_barrier();
    });
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ProlongateFC()
//! \brief Prolongate data at boundaries for face-centered data (e.g. magnetic fields).

void MeshBoundaryValuesFC::ProlongateFC(DvceFaceFld4D<Real> &b, DvceFaceFld4D<Real> &cb) {
  AxisParityCoarseFC(cb);
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;

  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &indcs  = pmy_pack->pmesh->mb_indcs;
  auto &mblev = pmy_pack->pmb->mb_lev;
  bool &multi_d = pmy_pack->pmesh->multi_d;
  bool &three_d = pmy_pack->pmesh->three_d;
  // 2D axisymmetric (r,z) mode (ADR-0016, #247): flux-conservative shared B_z faces and
  // the (x1,x3) Balsara internal faces need the fine-block radii and dz
  const bool rz_d = pmy_pack->pmesh->rz_d;
  auto &mbsize = pmy_pack->pmb->mb_size;
  auto &nx1 = indcs.nx1;
  // (r,phi) internal faces need the flux-form branch too
  const auto csys = pmy_pack->pcoord->coord_system;

  // Prolongate b.x1f/b.x2f/b.x3f at all shared coarse/fine cell edges
  // Code here is based on MeshRefinement::ProlongateSharedFieldX1/2/3() and
  // MeshRefinement::ProlongateInternalField() in C++ version

  // Outer loop over (# of MeshBlocks)*(# of buffers)*(three field components)
  {int nmnv = 3*nmb*nnghbr;
  auto &rbuf = recvbuf;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmnv, Kokkos::AUTO);
  Kokkos::parallel_for("ProFC-2d-shared", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(3*nnghbr);
    const int n = (tmember.league_rank() - m*(3*nnghbr))/3;
    const int v = (tmember.league_rank() - m*(3*nnghbr) - 3*n);

    // only prolongate when neighbor exists and is at coarser level
    if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev < mblev.d_view(m))) {
      int il = rbuf[n].iprol[v].bis;
      int iu = rbuf[n].iprol[v].bie;
      int jl = rbuf[n].iprol[v].bjs;
      int ju = rbuf[n].iprol[v].bje;
      int kl = rbuf[n].iprol[v].bks;
      int ku = rbuf[n].iprol[v].bke;
      const int ni = iu - il + 1;
      const int nj = ju - jl + 1;
      const int nk = ku - kl + 1;
      const int nkji = nk*nj*ni;
      const int nji  = nj*ni;

      // Middle loop over k,j,i
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember,nkji),[&](const int idx) {
        int k = idx/nji;
        int j = (idx - k*nji)/ni;
        int i = (idx - k*nji - j*ni) + il;
        j += jl;
        k += kl;

        int fi = (i - indcs.cis)*2 + indcs.is;                   // fine i
        int fj = (multi_d)? ((j - indcs.cjs)*2 + indcs.js) : j;  // fine j
        int fk = (three_d)? ((k - indcs.cks)*2 + indcs.ks) : k;  // fine k

        // #393: keep a face whose other side is a ghost cell filled at the same or a
        // finer level (copied/restricted fine value; the internal faces below then close
        // this region's fine cells against it)
        if (FineGhostOnEitherSide(v, fi, fj, fk, indcs.is, indcs.ie, indcs.js, indcs.je,
                                  indcs.ks, indcs.ke, multi_d, three_d,
                                  mblev.d_view(m), nnghbr, nghbr, m)) {
          return;
        }

        // Prolongate face-centered fields at shared faces betwen fine and coarse cells
        // by calling inlined prolongation operator for FC variables
        if (v==0) {
          ProlongFCSharedX1Face(m,k,j,i,fk,fj,fi,multi_d,three_d,cb.x1f,b.x1f);
        } else if (v==1) {
          ProlongFCSharedX2Face(m,k,j,i,fk,fj,fi,three_d,cb.x2f,b.x2f);
        } else if (rz_d) {
          Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
          Real rm   = LeftEdgeX(fi  -indcs.is, nx1, x1mn, x1mx);
          Real rmid = LeftEdgeX(fi+1-indcs.is, nx1, x1mn, x1mx);
          Real rp   = LeftEdgeX(fi+2-indcs.is, nx1, x1mn, x1mx);
          Real ain  = 0.5*(rmid*rmid - rm*rm);
          Real aout = 0.5*(rp*rp - rmid*rmid);
          ProlongFCSharedX3FaceRZ(m,k,j,i,fk,fj,fi,ain/(ain + aout),cb.x3f,b.x3f);
        } else {
          ProlongFCSharedX3Face(m,k,j,i,fk,fj,fi,multi_d,cb.x3f,b.x3f);
        }
      });
    }
    tmember.team_barrier();
  });}

  // Now prolongate b.x1f/b.x2f/b.x3f at interior fine cells using the 2nd-order
  // divergence-preserving interpolation scheme of Toth & Roe, JCP 180, 736 (2002).
  // Note prolongation at shared coarse/fine cell edges must be completed first as
  // interpolation formulae use these values.

  // Outer loop over (# of MeshBlocks)*(# of buffers)
  {int nmn = nmb*nnghbr;
  bool &one_d = pmy_pack->pmesh->one_d;
  auto &rbuf = recvbuf;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmn, Kokkos::AUTO);
  Kokkos::parallel_for("ProFC-2d-int", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr);
    const int n = (tmember.league_rank() - m*(nnghbr));

    // only prolongate when neighbor exists and is at coarser level
    if ((nghbr.d_view(m,n).gid >= 0) && (nghbr.d_view(m,n).lev < mblev.d_view(m))) {
      // use prolongation indices of different field components for interior fine cells
      int il = rbuf[n].iprol[2].bis;
      int iu = rbuf[n].iprol[2].bie;
      int jl = rbuf[n].iprol[0].bjs;
      int ju = rbuf[n].iprol[0].bje;
      int kl = rbuf[n].iprol[1].bks;
      int ku = rbuf[n].iprol[1].bke;
      const int ni = iu - il + 1;
      const int nj = ju - jl + 1;
      const int nk = ku - kl + 1;
      const int nkji = nk*nj*ni;
      const int nji  = nj*ni;

      // Middle loop over k,j,i
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember,nkji),[&](const int idx) {
        int k = idx/nji;
        int j = (idx - k*nji)/ni;
        int i = (idx - k*nji - j*ni) + il;
        j += jl;
        k += kl;

        int fi = (i - indcs.cis)*2 + indcs.is;   // fine i
        int fj = (j - indcs.cjs)*2 + indcs.js;   // fine j
        int fk = (k - indcs.cks)*2 + indcs.ks;   // fine k

        if (one_d) {
          // In 1D, interior face field is trivial
          b.x1f(m,fk,fj,fi+1) = 0.5*(b.x1f(m,fk,fj,fi) + b.x1f(m,fk,fj,fi+2));
        } else if (rz_d) {
          // 2D (r,z): flux-form Balsara prolongation in the (x1,x3) plane
          Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
          Real rm   = LeftEdgeX(fi  -indcs.is, nx1, x1mn, x1mx);
          Real rmid = LeftEdgeX(fi+1-indcs.is, nx1, x1mn, x1mx);
          Real rp   = LeftEdgeX(fi+2-indcs.is, nx1, x1mn, x1mx);
          ProlongFCInternalRZ(m,fk,fj,fi,b, rm, rmid, rp, mbsize.d_view(m).dx3);
        } else if (csys == CoordSystem::cartesian) {
          // in multi-D call inlined prolongation operator for FC fields at internal
          // faces, with the fine cell widths for the aspect-ratio terms (#374)
          ProlongFCInternal(m,fk,fj,fi,three_d,b, mbsize.d_view(m).dx1,
                            mbsize.d_view(m).dx2, mbsize.d_view(m).dx3);
        } else {
          // 2D (r,phi): the flux-form Balsara branch, as RefineFC uses for new blocks
          // (#38).  The Cartesian formula leaves div(B) = O(B dr/r) in the fine ghost
          // cells next to a coarser neighbour (#373).
          Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
          Real rm   = LeftEdgeX(fi  -indcs.is, nx1, x1mn, x1mx);
          Real rmid = LeftEdgeX(fi+1-indcs.is, nx1, x1mn, x1mx);
          Real rp   = LeftEdgeX(fi+2-indcs.is, nx1, x1mn, x1mx);
          ProlongFCInternal(m,fk,fj,fi,three_d,b, mbsize.d_view(m).dx1,
                            mbsize.d_view(m).dx2, mbsize.d_view(m).dx3, csys,
                            rm, rmid, rp);
        }
      });
    }
    tmember.team_barrier();
  });}

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AxisParityCoarseCC()
//! \brief #309: on MeshBlocks whose inner x1 face is the cylindrical r=0 axis, fill the
//! coarse-array ghost cells cis-1..cis-ng with the axis parity of the fine-level axis BC
//! (hydro_bcs.cpp / the resb operator: the variables flagged in axis_odd_mask odd, the
//! rest even) before the ghost
//! prolongation reads coarse(cis-1) in its min-mod x1 slope.  Nothing else fills these
//! cells (restriction covers cis..cie and physical BCs act on the fine arrays only), so
//! without this the slope of the coarse cell next to the axis used a stale value.  The
//! filled values are the restriction of the fine-level axis ghosts, so the prolonged
//! ghost slope is the one a uniform grid at the coarse level would use.

void MeshBoundaryValuesCC::AxisParityCoarseCC(DvceArray5D<Real> &ca) {
  if (pmy_pack->pmesh->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::axis) {return;}
  auto &mb_bcs = pmy_pack->pmb->mb_bcs;
  int nmb = pmy_pack->nmb_thispack;
  int nvar = ca.extent_int(1);
  int n3 = ca.extent_int(2), n2 = ca.extent_int(3);
  int cis = pmy_pack->pmesh->mb_indcs.cis;
  int ng = pmy_pack->pmesh->mb_indcs.ng;
  unsigned odd = axis_odd_mask;
  par_for("axis_cc_coarse", DevExeSpace(), 0, (nmb-1), 0, (nvar-1), 0, (n3-1), 0, (n2-1),
  KOKKOS_LAMBDA(int m, int v, int k, int j) {
    if (mb_bcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::axis) {
      Real s = ((v < 32) && ((odd >> v) & 1u)) ? -1.0 : 1.0;
      for (int i=0; i<ng; ++i) {ca(m,v,k,j,cis-i-1) = s*ca(m,v,k,j,cis+i);}
    }
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void AxisParityCoarseFC()
//! \brief #309: as AxisParityCoarseCC for the coarse face field, with the parity of the
//! fine-level axis BC (bfield_bcs.cpp): B_r odd about the axis face cis, B_phi odd and
//! B_z even about the axis.  Read by the shared-face prolongation's x1 slopes.

void MeshBoundaryValuesFC::AxisParityCoarseFC(DvceFaceFld4D<Real> &cb) {
  if (pmy_pack->pmesh->mesh_bcs[BoundaryFace::inner_x1] != BoundaryFlag::axis) {return;}
  auto &mb_bcs = pmy_pack->pmb->mb_bcs;
  int nmb = pmy_pack->nmb_thispack;
  int cis = pmy_pack->pmesh->mb_indcs.cis;
  int ng = pmy_pack->pmesh->mb_indcs.ng;
  int n3 = cb.x1f.extent_int(1), n2 = cb.x1f.extent_int(2);
  par_for("axis_fc_coarse", DevExeSpace(), 0, (nmb-1), 0, (n3-1), 0, (n2-1),
  KOKKOS_LAMBDA(int m, int k, int j) {
    if (mb_bcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::axis) {
      for (int i=0; i<ng; ++i) {
        cb.x1f(m,k,j,cis-i-1) = -cb.x1f(m,k,j,cis+i+1);
        cb.x2f(m,k,j,cis-i-1) = -cb.x2f(m,k,j,cis+i);
        cb.x3f(m,k,j,cis-i-1) =  cb.x3f(m,k,j,cis+i);
      }
    }
  });
  // the extra face row of x2f (j = n2) and x3f (k = n3)
  int n2f = cb.x2f.extent_int(2), n3f = cb.x3f.extent_int(1);
  par_for("axis_fc_coarse_x3", DevExeSpace(), 0, (nmb-1), 0, (n2-1),
  KOKKOS_LAMBDA(int m, int j) {
    if (mb_bcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::axis) {
      for (int i=0; i<ng; ++i) {cb.x3f(m,n3f-1,j,cis-i-1) = cb.x3f(m,n3f-1,j,cis+i);}
    }
  });
  par_for("axis_fc_coarse_x2", DevExeSpace(), 0, (nmb-1), 0, (n3-1),
  KOKKOS_LAMBDA(int m, int k) {
    if (mb_bcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::axis) {
      for (int i=0; i<ng; ++i) {cb.x2f(m,k,n2f-1,cis-i-1) = -cb.x2f(m,k,n2f-1,cis+i);}
    }
  });
  return;
}
