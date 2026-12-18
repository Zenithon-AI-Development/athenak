//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file bvals_cc.cpp
//! \brief functions to pack/send and recv/unpack boundary values for cell-centered (CC)
//! Mesh variables.
//! Prolongation of CC variables  occurs in ProlongateCC() function called from task list

#include <cstdlib>
#include <iostream>
#include <utility>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"   // MeshRefinement::RestrictCC (SyncParabolicGhosts)
#include "coordinates/cell_locations.hpp"   // LeftEdgeX (RestrictPhysicalGhostsCC, rz)
#include "bvals.hpp"

//----------------------------------------------------------------------------------------
// BValCC constructor:

MeshBoundaryValuesCC::MeshBoundaryValuesCC(MeshBlockPack *pp, ParameterInput *pin,
                                           bool z4c) :
  MeshBoundaryValues(pp, pin, z4c) {
}

//----------------------------------------------------------------------------------------
//! \fn void MeshBoundaryValuesCC::PackAndSendCC()
//! \brief Pack cell-centered variables into boundary buffers and send to neighbors.
//!
//! This routine packs ALL the buffers on ALL the faces, edges, and corners simultaneously
//! for ALL the MeshBlocks. This reduces the number of kernel launches when there are a
//! large number of MeshBlocks per MPI rank. Buffer data are then sent (via MPI) or copied
//! directly for periodic or block boundaries.
//!
//! Input arrays must be 5D Kokkos View dimensioned (nmb, nvar, nx3, nx2, nx1)
//! 5D Kokkos View of coarsened (restricted) array data also required with SMR/AMR

TaskStatus MeshBoundaryValuesCC::PackAndSendCC(DvceArray5D<Real> &a,
                                               DvceArray5D<Real> &ca) {
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;
  int nvar = a.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR

  {int my_rank = global_variable::my_rank;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &mbgid = pmy_pack->pmb->mb_gid;
  auto &mblev = pmy_pack->pmb->mb_lev;
  auto &sbuf = sendbuf;
  auto &rbuf = recvbuf;
  auto &is_z4c = is_z4c_;
  auto &multilevel = pmy_pack->pmesh->multilevel;
  // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
  int nmnv = nmb*nnghbr*nvar;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmnv, Kokkos::AUTO);
  Kokkos::parallel_for("SendBuff", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr*nvar);
    const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
    const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);

    // only load buffers when neighbor exists
    if (nghbr.d_view(m,n).gid >= 0) {
      // if neighbor is at coarser level, use coar indices to pack buffer
      int il, iu, jl, ju, kl, ku;
      if (nghbr.d_view(m,n).lev < mblev.d_view(m)) {
        il = sbuf[n].icoar[0].bis;
        iu = sbuf[n].icoar[0].bie;
        jl = sbuf[n].icoar[0].bjs;
        ju = sbuf[n].icoar[0].bje;
        kl = sbuf[n].icoar[0].bks;
        ku = sbuf[n].icoar[0].bke;
      // if neighbor is at same level, use same indices to pack buffer
      } else if (nghbr.d_view(m,n).lev == mblev.d_view(m)) {
        il = sbuf[n].isame[0].bis;
        iu = sbuf[n].isame[0].bie;
        jl = sbuf[n].isame[0].bjs;
        ju = sbuf[n].isame[0].bje;
        kl = sbuf[n].isame[0].bks;
        ku = sbuf[n].isame[0].bke;
      // if neighbor is at finer level, use fine indices to pack buffer
      } else {
        il = sbuf[n].ifine[0].bis;
        iu = sbuf[n].ifine[0].bie;
        jl = sbuf[n].ifine[0].bjs;
        ju = sbuf[n].ifine[0].bje;
        kl = sbuf[n].ifine[0].bks;
        ku = sbuf[n].ifine[0].bke;
      }
      int ni = iu - il + 1;
      int nj = ju - jl + 1;
      int nk = ku - kl + 1;
      int nkj  = nk*nj;

      // indices of recv'ing (destination) MB and buffer: MB IDs are stored sequentially
      // in MeshBlockPacks, so array index equals (target_id - first_id)
      int dm = nghbr.d_view(m,n).gid - mbgid.d_view(0);
      int dn = nghbr.d_view(m,n).dest;

      // Middle loop over k,j
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkj), [&](const int idx) {
        int k = idx / nj;
        int j = (idx - k * nj) + jl;
        k += kl;

        // Inner (vector) loop over i
        // copy directly into recv buffer if MeshBlocks on same rank

        if (nghbr.d_view(m,n).rank == my_rank) {
          // if neighbor is at same or finer level, load data from u0
          if (nghbr.d_view(m,n).lev >= mblev.d_view(m)) {
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              rbuf[dn].vars(dm, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) ) = a(m,v,k,j,i);
            });
          // if neighbor is at coarser level, load data from coarse_u0
          } else {
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              rbuf[dn].vars(dm, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) ) = ca(m,v,k,j,i);
            });
          }

        // else copy into send buffer for MPI communication below

        } else {
          // if neighbor is at same or finer level, load data from u0
          if (nghbr.d_view(m,n).lev >= mblev.d_view(m)) {
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              sbuf[n].vars(m, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) ) = a(m,v,k,j,i);
            });
          // if neighbor is at coarser level, load data from coarse_u0
          } else {
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              sbuf[n].vars(m, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) ) = ca(m,v,k,j,i);
            });
          }
        }
      });
    } // end if-neighbor-exists block
    tmember.team_barrier();
  }); // end par_for_outer

  Kokkos::parallel_for("SendBuff", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr*nvar);
    const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
    const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);

    // only load buffers when neighbor exists
    if (nghbr.d_view(m,n).gid >= 0) {
      int il, iu, jl, ju, kl, ku;
      // If neighbor is at same level and data is for Z4c module, append data from coarse
      // array for higher-order prolongation
      if ((nghbr.d_view(m,n).lev == mblev.d_view(m)) && (is_z4c) && (multilevel)) {
        il = sbuf[n].isame_z4c.bis;
        iu = sbuf[n].isame_z4c.bie;
        jl = sbuf[n].isame_z4c.bjs;
        ju = sbuf[n].isame_z4c.bje;
        kl = sbuf[n].isame_z4c.bks;
        ku = sbuf[n].isame_z4c.bke;
        int ni = iu - il + 1;
        int nj = ju - jl + 1;
        int nk = ku - kl + 1;
        int nkj  = nk*nj;
        int ndat = nvar*sbuf[n].isame_ndat; // size of same level data already in buff

        // indices of recv'ing (destination) MB and buffer: MB IDs are stored sequentially
        // in MeshBlockPacks, so array index equals (target_id - first_id)
        int dm = nghbr.d_view(m,n).gid - mbgid.d_view(0);
        int dn = nghbr.d_view(m,n).dest;

        // Middle loop over k,j
        Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkj), [&](const int idx) {
          int k = idx / nj;
          int j = (idx - k * nj) + jl;
          k += kl;

          // Inner (vector) loop over i
          // copy directly into recv buffer if MeshBlocks on same rank
          if (nghbr.d_view(m,n).rank == my_rank) {
            // load data from coarse_u0
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              rbuf[dn].vars(dm,ndat+ (i-il + ni*(j-jl + nj*(k-kl + nk*v))))=ca(m,v,k,j,i);
            });

          // else copy into send buffer for MPI communication below
          } else {
            // load data from coarse_u0
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
            [&](const int i) {
              sbuf[n].vars(m,ndat+ (i-il + ni*(j-jl + nj*(k-kl + nk*v))) )=ca(m,v,k,j,i);
            });
          }
        });
      }
    } // end if-neighbor-exists block
    tmember.team_barrier();
  }); // end par_for_outer
  }

#if MPI_PARALLEL_ENABLED
  // Send boundary buffer to neighboring MeshBlocks using MPI
  Kokkos::fence();
  auto &is_z4c = is_z4c_;
  int my_rank = global_variable::my_rank;
  auto &nghbr = pmy_pack->pmb->nghbr;
  bool no_errors=true;
  for (int m=0; m<nmb; ++m) {
    for (int n=0; n<nnghbr; ++n) {
      if (nghbr.h_view(m,n).gid >= 0) {  // neighbor exists and not a physical boundary
        // index and rank of destination Neighbor
        int dn = nghbr.h_view(m,n).dest;
        int drank = nghbr.h_view(m,n).rank;
        if (drank != my_rank) {
          // create tag using local ID and buffer index of *receiving* MeshBlock
          int lid = nghbr.h_view(m,n).gid - pmy_pack->pmesh->gids_eachrank[drank];
          int tag = CreateBvals_MPI_Tag(lid, dn);

          // get ptr to send buffer when neighbor is at coarser/same/fine level
          int data_size = nvar;
          if ( nghbr.h_view(m,n).lev < pmy_pack->pmb->mb_lev.h_view(m) ) {
            data_size *= sendbuf[n].icoar_ndat;
          } else if ( nghbr.h_view(m,n).lev == pmy_pack->pmb->mb_lev.h_view(m) ) {
            if (is_z4c) {
              data_size *= sendbuf[n].isame_z4c_ndat;
            } else {
              data_size *= sendbuf[n].isame_ndat;
            }
          } else {
            data_size *= sendbuf[n].ifine_ndat;
          }
          auto send_ptr = Kokkos::subview(sendbuf[n].vars, m, Kokkos::ALL);

          int ierr = MPI_Isend(send_ptr.data(), data_size, MPI_ATHENA_REAL, drank, tag,
                               comm_vars, &(sendbuf[n].vars_req[m]));
          if (ierr != MPI_SUCCESS) {no_errors=false;}
        }
      }
    }
  }
  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
       << std::endl << "MPI error in posting sends" << std::endl;
    std::exit(EXIT_FAILURE);
  }
#endif
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
// \!fn void RecvBuffers()
// \brief Unpack boundary buffers

TaskStatus MeshBoundaryValuesCC::RecvAndUnpackCC(DvceArray5D<Real> &a,
                                                 DvceArray5D<Real> &ca) {
  // create local references for variables in kernel
  int nmb = pmy_pack->nmb_thispack;
  int nnghbr = pmy_pack->pmb->nnghbr;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto &rbuf = recvbuf;
  auto &is_z4c = is_z4c_;
  auto &multilevel = pmy_pack->pmesh->multilevel;
#if MPI_PARALLEL_ENABLED
  //----- STEP 1: check that recv boundary buffer communications have all completed

  bool bflag = false;
  bool no_errors=true;
  for (int m=0; m<nmb; ++m) {
    for (int n=0; n<nnghbr; ++n) {
      if (nghbr.h_view(m,n).gid >= 0) { // neighbor exists and not a physical boundary
        if (nghbr.h_view(m,n).rank != global_variable::my_rank) {
          int test;
          int ierr = MPI_Test(&(rbuf[n].vars_req[m]), &test, MPI_STATUS_IGNORE);
          if (ierr != MPI_SUCCESS) {no_errors=false;}
          if (!(static_cast<bool>(test))) {
            bflag = true;
          }
        }
      }
    }
  }
  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "MPI error in testing non-blocking receives"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // exit if recv boundary buffer communications have not completed
  if (bflag) {return TaskStatus::incomplete;}
#endif

  //----- STEP 2: buffers have all completed, so unpack

  int nvar = a.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  auto &mblev = pmy_pack->pmb->mb_lev;

  // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
  Kokkos::TeamPolicy<> policy(DevExeSpace(), (nmb*nnghbr*nvar), Kokkos::AUTO);
  Kokkos::parallel_for("RecvBuff", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr*nvar);
    const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
    const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);

    // only unpack buffers when neighbor exists
    if (nghbr.d_view(m,n).gid >= 0) {
      int il, iu, jl, ju, kl, ku;
      // if neighbor is at coarser level, use coar indices to unpack buffer
      if (nghbr.d_view(m,n).lev < mblev.d_view(m)) {
        il = rbuf[n].icoar[0].bis;
        iu = rbuf[n].icoar[0].bie;
        jl = rbuf[n].icoar[0].bjs;
        ju = rbuf[n].icoar[0].bje;
        kl = rbuf[n].icoar[0].bks;
        ku = rbuf[n].icoar[0].bke;
      // if neighbor is at same level, use same indices to unpack buffer
      } else if (nghbr.d_view(m,n).lev == mblev.d_view(m)) {
        il = rbuf[n].isame[0].bis;
        iu = rbuf[n].isame[0].bie;
        jl = rbuf[n].isame[0].bjs;
        ju = rbuf[n].isame[0].bje;
        kl = rbuf[n].isame[0].bks;
        ku = rbuf[n].isame[0].bke;
      // if neighbor is at finer level, use fine indices to unpack buffer
      } else {
        il = rbuf[n].ifine[0].bis;
        iu = rbuf[n].ifine[0].bie;
        jl = rbuf[n].ifine[0].bjs;
        ju = rbuf[n].ifine[0].bje;
        kl = rbuf[n].ifine[0].bks;
        ku = rbuf[n].ifine[0].bke;
      }
      int ni = iu - il + 1;
      int nj = ju - jl + 1;
      int nk = ku - kl + 1;
      int nkj  = nk*nj;

      // Middle loop over k,j
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkj), [&](const int idx) {
        int k = idx / nj;
        int j = (idx - k * nj) + jl;
        k += kl;

        // if neighbor is at same or finer level, load data directly into u0
        if (nghbr.d_view(m,n).lev >= mblev.d_view(m)) {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
          [&](const int i) {
            a(m,v,k,j,i) = rbuf[n].vars(m, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) );
          });

        // if neighbor is at coarser level, load data into coarse_u0
        } else {
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
          [&](const int i) {
            ca(m,v,k,j,i) = rbuf[n].vars(m, (i-il + ni*(j-jl + nj*(k-kl + nk*v))) );
          });
        }
      });
    }  // end if-neighbor-exists block
    tmember.team_barrier();
  });  // end par_for_outer

  // Outer loop over (# of MeshBlocks)*(# of buffers)*(# of variables)
  Kokkos::parallel_for("RecvBuff", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/(nnghbr*nvar);
    const int n = (tmember.league_rank() - m*(nnghbr*nvar))/nvar;
    const int v = (tmember.league_rank() - m*(nnghbr*nvar) - n*nvar);
    // only unpack buffers when neighbor exists
    if (nghbr.d_view(m,n).gid >= 0) {
      int il, iu, jl, ju, kl, ku;
      // If neighbor is at same level and data is for Z4c module, unpack data from coarse
      // array for higher-order prolongation
      if ((nghbr.d_view(m,n).lev == mblev.d_view(m)) && (is_z4c) && (multilevel)) {
        il = rbuf[n].isame_z4c.bis;
        iu = rbuf[n].isame_z4c.bie;
        jl = rbuf[n].isame_z4c.bjs;
        ju = rbuf[n].isame_z4c.bje;
        kl = rbuf[n].isame_z4c.bks;
        ku = rbuf[n].isame_z4c.bke;
        int ni = iu - il + 1;
        int nj = ju - jl + 1;
        int nk = ku - kl + 1;
        int nkj  = nk*nj;
        int ndat = nvar*rbuf[n].isame_ndat; // size of same level data packed in buff

        // Middle loop over k,j
        Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkj), [&](const int idx) {
          int k = idx / nj;
          int j = (idx - k * nj) + jl;
          k += kl;

          // load data into coarse_u0
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(tmember,il,iu+1),
          [&](const int i) {
            ca(m,v,k,j,i) = rbuf[n].vars(m,ndat + (i-il + ni*(j-jl + nj*(k-kl + nk*v))) );
          });
        });
      }
    }  // end if-neighbor-exists block
    tmember.team_barrier();
  });  // end par_for_outer

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MeshBoundaryValuesCC::SyncParabolicGhosts()
//! \brief Synchronous (blocking) per-substage neighbor ghost-zone refresh for an
//! operator-split parabolic operator (RKL2 super-time-stepping; ADR-0001, ADR-0009).
//!
//! The RKL2 substeps run INSIDE the integrator -- between the driver's normal boundary
//! task points -- so each substage needs a neighbor ghost-zone refresh of the diffused
//! field, across MeshBlocks and across MPI ranks (and, on a refined mesh, the
//! restriction/prolongation that fills coarse/fine boundary ghosts).  The driver tasklist
//! splits the cell-centered exchange (RestrictU -> InitRecv -> SendU -> RecvU ->
//! ClearSend/ClearRecv -> Prolongate) across tasks so async MPI overlaps; an
//! operator-split operator instead recomputes its flux every substage and so needs the
//! exchange to complete in ONE call.  This bundles the SAME existing routines
//! synchronously -- the variable-side analog of CorrectFlux -- adding NO new comms code:
//!   1. restrict the field into the coarse buffer (so coarser neighbors get restricted
//!      data) -- multilevel only;
//!   2. post receives, pack+send (direct copy into the neighbor's recv buffer on the same
//!      rank, MPI_Isend otherwise), busy-wait the receives, then clear sends/receives;
//!   3. fill the coarse boundary array from same-level neighbors and prolongate into the
//!      fine ghost zones -- multilevel only.
//! PHYSICAL domain boundaries (no neighbor: nghbr.gid < 0) are untouched here -- those
//! are the operator's own ApplyBoundary job (e.g. the insulated conduction fill).  The
//! coarse ghosts at physical faces are filled only through the optional
//! coarse_physical_bcs hook (#371), which runs just before the prolongation reads them.
//! Buffer width = a's 2nd extent (this object's InitializeBuffers(nvar)); the multigroup
//! FLD operator batches all groups into one exchange by sizing that width to all groups.
//! On a single MeshBlock with no refinement this is a no-op, so a single-block run is
//! byte-identical to the pre-#108 local-only path.

TaskStatus MeshBoundaryValuesCC::SyncParabolicGhosts(DvceArray5D<Real> &a,
                                                     DvceArray5D<Real> &ca) {
  int nvar = a.extent_int(1);
  auto &multilevel = pmy_pack->pmesh->multilevel;

  // (1) restrict interior into coarse buffer so coarser neighbors get restricted data
  if (multilevel) {
    pmy_pack->pmesh->pmr->RestrictCC(a, ca);
  }

  // (2) post receives, send, busy-wait receives to completion, clear (serial completes at
  // once; under MPI the non-blocking sends/recvs complete within this call)
  InitRecv(nvar);
  PackAndSendCC(a, ca);
  while (RecvAndUnpackCC(a, ca) == TaskStatus::incomplete) {}
  ClearRecv();
  ClearSend();

  // (3) fill coarse boundary array + prolongate into fine ghost zones at c/f faces.
  // #371: between the two, the operator's physical-face rule fills the coarse ghosts
  // that no neighbour sends (no-op unless the operator set coarse_physical_bcs).
  if (multilevel) {
    FillCoarseInBndryCC(a, ca);
    if (coarse_physical_bcs) { coarse_physical_bcs(ca); }
    ProlongateCC(a, ca);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshBoundaryValuesCC::FillCoarsePhysicalZeroGradient()
//! \brief #396: fill the COARSE ghost cells at physical domain faces of the coarse
//! scratch `ca` with the coarse-level copy of the fine physical fill that the explicit
//! parabolic operators apply in ApplyBoundary (FillPhysicalZeroGradient below with
//! coarse = true).  Run through the coarse_physical_bcs hook of SyncParabolicGhosts,
//! after the coarse exchange and FillCoarseInBndryCC and before ProlongateCC, as Athena++
//! applies its physical BCs to the coarse buffer before prolongation
//! (BoundaryValues::ApplyPhysicalBoundariesOnCoarseLevel; Stone et al. 2020, ApJS 249,
//! 4).  Without it the min-mod slope of a fine ghost at a coarse/fine face that ends on a
//! physical face reads a coarse ghost no neighbour sends (zero, or stale from a regrid;
//! same class as #371).

void MeshBoundaryValuesCC::FillCoarsePhysicalZeroGradient(DvceArray5D<Real> &ca,
                                                          Real ix1_value, int dlo,
                                                          int dhi) {
  FillPhysicalZeroGradient(ca, true, ix1_value, dlo, dhi);
}

//----------------------------------------------------------------------------------------
//! \fn void MeshBoundaryValuesCC::FillPhysicalZeroGradient()
//! \brief Physical-face ghost fill of the explicit parabolic operators, on the fine array
//! (coarse = false) or on the coarse scratch (coarse = true): zero-gradient (the ghost
//! copies the nearest active cell) on every physical face, and, if ix1_value >= 0, for
//! variables dlo..dhi the inner-x1 Dirichlet ghost 2*ix1_value - a(is) (face value
//! ix1_value, the FLD radiation source).  Only variables vlo..vhi are written (vhi < 0 =>
//! all).  Only faces with no neighbour are filled (block and periodic faces come from the
//! exchange).  All ng ghost layers are filled; x1 first over all rows, then x2 and x3
//! over all columns, so a corner or edge ghost next to a physical face and a neighbour
//! copies the neighbour's ghost (x1 physical) or the filled x1 ghost (x2/x3 physical):
//! the insulated-face value of the exchanged ghost, as Athena++ applies its physical BCs
//! after the exchange (x1, then x2, then x3, each over the ghost-extended transverse
//! range; BoundaryValues::ApplyPhysicalBoundaries, Stone et al. 2020, ApJS 249, 4).
//! #411: the operators' fine fill runs BEFORE the exchange (so the exchange can
//! overwrite every internal face), and the exchange does not reach a corner ghost whose
//! diagonal neighbour is outside the domain: that corner kept u(is,js) instead of the
//! zero-gradient copy u(is,js-1) of the exchanged ghost.  The operators therefore call
//! this once more on the fine array after SyncParabolicGhosts.  On a physical face the
//! repeat is idempotent away from those corners (it rewrites the same values).

void MeshBoundaryValuesCC::FillPhysicalZeroGradient(DvceArray5D<Real> &ca, bool coarse,
                                                    Real ix1_value, int dlo, int dhi,
                                                    int vlo, int vhi) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int ng = indcs.ng;
  const int cis = coarse ? indcs.cis : indcs.is, cie = coarse ? indcs.cie : indcs.ie;
  const int cjs = coarse ? indcs.cjs : indcs.js, cje = coarse ? indcs.cje : indcs.je;
  const int cks = coarse ? indcs.cks : indcs.ks, cke = coarse ? indcs.cke : indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int v0 = vlo, v1 = (vhi < 0) ? ca.extent_int(1) - 1 : vhi;
  const int n3 = ca.extent_int(2), n2 = ca.extent_int(3), n1 = ca.extent_int(4);
  const bool x2on = pmy_pack->pmesh->multi_d;
  const bool x3on = pmy_pack->pmesh->three_d;
  const bool dirichlet = (ix1_value >= 0.0);
  auto &mbbcs = pmy_pack->pmb->mb_bcs;
  par_for("cbc_zg_x1", DevExeSpace(), 0, nmb1, v0, v1, 0, n3-1, 0, n2-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int g) {
    const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x1);
    const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x1);
    if (fin != BoundaryFlag::block && fin != BoundaryFlag::periodic &&
        fin != BoundaryFlag::shear_periodic) {
      if (dirichlet && n >= dlo && n <= dhi) {
        ca(m,n,k,j,cis-1-g) = 2.0*ix1_value - ca(m,n,k,j,cis);
      } else {
        ca(m,n,k,j,cis-1-g) = ca(m,n,k,j,cis);
      }
    }
    if (fout != BoundaryFlag::block && fout != BoundaryFlag::periodic &&
        fout != BoundaryFlag::shear_periodic) {
      ca(m,n,k,j,cie+1+g) = ca(m,n,k,j,cie);
    }
  });
  if (x2on) {
    par_for("cbc_zg_x2", DevExeSpace(), 0, nmb1, v0, v1, 0, n3-1, 0, ng-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int g, const int i) {
      const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x2);
      const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x2);
      if (fin != BoundaryFlag::block && fin != BoundaryFlag::periodic &&
          fin != BoundaryFlag::shear_periodic) {
        ca(m,n,k,cjs-1-g,i) = ca(m,n,k,cjs,i);
      }
      if (fout != BoundaryFlag::block && fout != BoundaryFlag::periodic &&
          fout != BoundaryFlag::shear_periodic) {
        ca(m,n,k,cje+1+g,i) = ca(m,n,k,cje,i);
      }
    });
  }
  if (x3on) {
    par_for("cbc_zg_x3", DevExeSpace(), 0, nmb1, v0, v1, 0, ng-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int n, const int g, const int j, const int i) {
      const BoundaryFlag fin = mbbcs.d_view(m,BoundaryFace::inner_x3);
      const BoundaryFlag fout = mbbcs.d_view(m,BoundaryFace::outer_x3);
      if (fin != BoundaryFlag::block && fin != BoundaryFlag::periodic &&
          fin != BoundaryFlag::shear_periodic) {
        ca(m,n,cks-1-g,j,i) = ca(m,n,cks,j,i);
      }
      if (fout != BoundaryFlag::block && fout != BoundaryFlag::periodic &&
          fout != BoundaryFlag::shear_periodic) {
        ca(m,n,cke+1+g,j,i) = ca(m,n,cke,j,i);
      }
    });
  }
}

namespace {
//! a face with no neighbour (the exchange does not fill its ghosts)
KOKKOS_INLINE_FUNCTION
bool PhysicalFace(const BoundaryFlag b) {
  return (b != BoundaryFlag::block && b != BoundaryFlag::periodic &&
          b != BoundaryFlag::shear_periodic);
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn void MeshBoundaryValuesCC::RestrictPhysicalGhostsCC()
//! \brief #413: fill the COARSE ghost cells at physical domain faces of the coarse
//! scratch `ca` with the restriction of the FINE ghost cells of `a` that they cover.
//! Meant to be installed as coarse_physical_bcs for a field whose fine physical ghosts
//! are already set before SyncParabolicGhosts and are not a copy rule: the per-cell
//! coefficient fields (grey FLD chi, multigroup FLD chi_g, resb eta), which their
//! refresh computes pointwise from u0 on every cell, ghosts included.
//! A coarse cell is filled if, in at least one active direction, it lies across a face
//! with no neighbour (not block, periodic or shear_periodic), and it is within ng/2
//! coarse cells of the active range in every active direction, i.e. it is covered by
//! the fine array (ng fine ghost layers = ng/2 coarse layers).  That is every coarse
//! ghost across a physical face that ProlongateCC reads (its min-mod slopes read one
//! coarse cell across the face).  Deeper coarse layers are not read and are not set.
//! The restriction is the one FillCoarseInBndryCC uses for the ghosts next to a
//! same-level neighbour: the mean of the 2^d fine cells, volume-weighted in r in the
//! (r,z) mode (ADR-0016).  So every coarse ghost of a coefficient field, next to a
//! neighbour or a physical face, is the cell average of the fine coefficient, as are the
//! coarse active cells (RestrictCC), which the prolongation slopes difference it with.
//! The fine ghosts it averages are never written by the exchange (no neighbour), so the
//! order relative to the exchange does not matter; it runs before ProlongateCC.

void MeshBoundaryValuesCC::RestrictPhysicalGhostsCC(DvceArray5D<Real> &a,
                                                    DvceArray5D<Real> &ca) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int cn = indcs.ng/2;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int cis = indcs.cis, cie = indcs.cie;
  const int cjs = indcs.cjs, cje = indcs.cje;
  const int cks = indcs.cks, cke = indcs.cke;
  const int nx1 = indcs.nx1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int nvar1 = ca.extent_int(1) - 1;
  const bool x2on = pmy_pack->pmesh->multi_d;
  const bool x3on = pmy_pack->pmesh->three_d;
  const bool rz_d = pmy_pack->pmesh->rz_d;
  // coarse index ranges covered by the fine array (inactive directions: the one cell)
  const int il = cis - cn, iu = cie + cn;
  const int jl = x2on ? cjs - cn : cjs, ju = x2on ? cje + cn : cje;
  const int kl = x3on ? cks - cn : cks, ku = x3on ? cke + cn : cke;
  auto &mbbcs = pmy_pack->pmb->mb_bcs;
  auto &mbsize = pmy_pack->pmb->mb_size;
  par_for("cbc_restrict_phys", DevExeSpace(), 0, nmb1, 0, nvar1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int i) {
    // is this coarse cell across a physical face in some direction?
    bool across = (i < cis && PhysicalFace(mbbcs.d_view(m,BoundaryFace::inner_x1))) ||
                  (i > cie && PhysicalFace(mbbcs.d_view(m,BoundaryFace::outer_x1)));
    if (x2on) {
      across = across ||
               (j < cjs && PhysicalFace(mbbcs.d_view(m,BoundaryFace::inner_x2))) ||
               (j > cje && PhysicalFace(mbbcs.d_view(m,BoundaryFace::outer_x2)));
    }
    if (x3on) {
      across = across ||
               (k < cks && PhysicalFace(mbbcs.d_view(m,BoundaryFace::inner_x3))) ||
               (k > cke && PhysicalFace(mbbcs.d_view(m,BoundaryFace::outer_x3)));
    }
    if (!across) { return; }
    // the 2^d fine cells under coarse cell (k,j,i)
    const int fi = (i - cis)*2 + is;
    const int fj = x2on ? (j - cjs)*2 + js : j;
    const int fk = x3on ? (k - cks)*2 + ks : k;
    const int nj = x2on ? 2 : 1, nk = x3on ? 2 : 1;
    Real w[2] = {1.0, 1.0};
    if (rz_d) {
      // V = 1/2 (rp^2 - rm^2) as FillCoarseInBndryCC / RestrictCC; written with |r| so a
      // ghost at r < 0 (across the axis, or an annulus with x1min < ng dx) gets the
      // positive volume of its mirror cell and the weights never cancel.  On the axis
      // AxisParityCoarseCC overwrites these coarse ghosts afterwards (#309).
      Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
      Real rm   = LeftEdgeX(fi  -is, nx1, x1mn, x1mx);
      Real rmid = LeftEdgeX(fi+1-is, nx1, x1mn, x1mx);
      Real rp   = LeftEdgeX(fi+2-is, nx1, x1mn, x1mx);
      w[0] = 0.5*(rmid*Kokkos::fabs(rmid) - rm*Kokkos::fabs(rm));
      w[1] = 0.5*(rp*Kokkos::fabs(rp) - rmid*Kokkos::fabs(rmid));
    }
    Real sum = 0.0, wsum = 0.0;
    for (int dk = 0; dk < nk; ++dk) {
      for (int dj = 0; dj < nj; ++dj) {
        for (int di = 0; di < 2; ++di) {
          sum  += w[di]*a(m,n,fk+dk,fj+dj,fi+di);
          wsum += w[di];
        }
      }
    }
    ca(m,n,k,j,i) = sum/wsum;
  });
}
