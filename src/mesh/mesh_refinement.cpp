//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mesh_refinement.cpp
//! \brief Implements constructor and functions in MeshRefinement class.
//! Note while restriction functions for CC and FC data are implemented in this file,
//! prolongation operators are implemented as INLINE functions in prolongation.hpp (and
//! are used both here for AMR and in the BVals class at fine/coarse boundaries).

#include <cstdint>   // int32_t
#include <iostream>
#include <cmath>     // abs
#include <algorithm> // sort
#include <utility>   // pair
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh.hpp"
#include "mesh_refinement.hpp"
#include "refinement_criteria.hpp"

#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "radiation/radiation.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"  // erad_mg regrid restrict/prolong
#include "radiation_fld/fld_grey_operator.hpp"        // erad regrid restrict/prolong
#include "diffusion/resistive_bphi_operator.hpp"      // bphi regrid restrict/prolong
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/adm.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_amr.hpp"
#include "prolongation.hpp"
#include "nghbr_index.hpp"
#include "driver/driver.hpp"
#include "pgen/pgen.hpp"
#include "restriction.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

//----------------------------------------------------------------------------------------
//! \fn ProlongFCInternalCell()
//! \brief Divergence-preserving prolongation of the internal faces of the fine cells of
//! one coarse cell (fine corner index fk,fj,fi) in a multi-D block, for every geometry:
//! Cartesian (Toth & Roe 2002, JCP 180, 736), 2D cylindrical (r,phi) (flux-form Balsara
//! 2001, JCP 174, 614; issue #38) and 2D axisymmetric (r,z) (ADR-0016, issue #247).  It
//! reads only the fine faces that lie on the faces of the coarse cell and writes only the
//! faces inside it.  sz is the geometry of the fine block (dx1/dx2/dx3 for the cell
//! aspect ratios in Cartesian (#374) and (r,phi), x1min/x1max for the radii, dx3 in
//! (r,z)).  Used by RefineFC and by
//! SyncSharedFacesOfNewBlocks (#363).

KOKKOS_INLINE_FUNCTION
static void ProlongFCInternalCell(const int m, const int fk, const int fj, const int fi,
                                  const int is, const int nx1, const bool three_d,
                                  const bool rz_d, const CoordSystem csys,
                                  const RegionSize &sz, const DvceFaceFld4D<Real> &b) {
  if (csys == CoordSystem::cartesian) {
    // in multi-D call inlined prolongation operator for FC fields at internal faces,
    // with the fine cell widths for the aspect-ratio terms (#374)
    ProlongFCInternal(m,fk,fj,fi,three_d,b, sz.dx1, sz.dx2, sz.dx3);
  } else if (rz_d) {
    // 2D axisymmetric (r,z): flux-form Balsara prolongation in the (x1,x3) plane
    // (ADR-0016, issue #247).  x2 is not refined: fj = js is the single phi cell.
    Real rm   = LeftEdgeX(fi  -is, nx1, sz.x1min, sz.x1max);
    Real rmid = LeftEdgeX(fi+1-is, nx1, sz.x1min, sz.x1max);
    Real rp   = LeftEdgeX(fi+2-is, nx1, sz.x1min, sz.x1max);
    ProlongFCInternalRZ(m,fk,fj,fi,b, rm, rmid, rp, sz.dx3);
  } else {
    // 2D cylindrical (r,phi): pass fine-block radial geometry to the flux-form
    // Balsara prolongation (3D cylindrical SMR/AMR is gated off in Coordinates ctor).
    Real rm   = LeftEdgeX(fi  -is, nx1, sz.x1min, sz.x1max);
    Real rmid = LeftEdgeX(fi+1-is, nx1, sz.x1min, sz.x1max);
    Real rp   = LeftEdgeX(fi+2-is, nx1, sz.x1min, sz.x1max);
    ProlongFCInternal(m,fk,fj,fi,three_d,b, sz.dx1, sz.dx2, sz.dx3, csys, rm, rmid, rp);
  }
  return;
}

//----------------------------------------------------------------------------------------
// MeshRefinement constructor:
// called from Mesh::BuildTree (before physics modules are enrolled)

MeshRefinement::MeshRefinement(Mesh *pm, ParameterInput *pin) :
  pmy_mesh(pm),
  refine_flag("rflag",pm->nmb_total),
  ncyc_since_ref("cyc_since_ref",pm->nmb_total),
  nmb_created(0),
  nmb_deleted(0),
  nmb_sent_thisrank(0),
  ncyc_check_amr(1),
  refinement_interval(5),
#if MPI_PARALLEL_ENABLED
  sendbuf("lb send buff",1),
  recvbuf("lb recv buff",1),
  send_data("lb send data",1),
  recv_data("lb recv data",1),
#endif
  prolong_prims(false),
  refine_initial(false) {
  if (pin->DoesBlockExist("mesh_refinement")) {
    // read interval (in cycles) between check of AMR and derefinement
    ncyc_check_amr = pin->GetOrAddReal("mesh_refinement", "ncycle_check", 1);
    refinement_interval = pin->GetOrAddReal("mesh_refinement", "refinement_interval", 5);
    // read prolongate primitives flag
    if (pin->DoesParameterExist("mesh_refinement", "prolong_primitives")) {
      prolong_prims = pin->GetBoolean("mesh_refinement", "prolong_primitives");
    }
    // #343: adapt the mesh to the initial condition before the first step (AMR only).
    // Read only if present (no GetOrAdd), so existing decks, their runs and the
    // parameter dump embedded in their output headers stay byte-identical.
    if (pm->adaptive && pin->DoesParameterExist("mesh_refinement", "refine_initial")) {
      refine_initial = pin->GetBoolean("mesh_refinement", "refine_initial");
    }
  }

  // allocate arrays for AMR
  // NOTE: RefinementCriteria object cannot be allocated until Physics modules are defined
  // This is done in Mesh::AddCoordinatesAndPhysics and not in this constructor
  if (pm->adaptive) {
    nref_eachrank = new int[global_variable::nranks];
    nderef_eachrank = new int[global_variable::nranks];
    nref_rsum = new int[global_variable::nranks];
    nderef_rsum = new int[global_variable::nranks];
  }

  // be sure Views are initialized to zero
  for (int m=0; m<(pm->nmb_total); ++m) {
    refine_flag.h_view(m) = 0;
    ncyc_since_ref(m) = 0;
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();

  // initialize interpolation weights for prolongation and restriction
  InitInterpWghts();

#if MPI_PARALLEL_ENABLED
  // create unique communicators for AMR
  MPI_Comm_dup(MPI_COMM_WORLD, &amr_comm);
#endif
}

//----------------------------------------------------------------------------------------
// destructor

MeshRefinement::~MeshRefinement() {
  if (pmy_mesh->adaptive) { // deallocate arrays for AMR
    delete [] nref_eachrank;
    delete [] nderef_eachrank;
    delete [] nref_rsum;
    delete [] nderef_rsum;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::AdaptiveMeshRefinement()
//! \brief Simple driver function for adaptive mesh refinement

void MeshRefinement::AdaptiveMeshRefinement(Driver *pdriver, ParameterInput *pin) {
  pmy_mesh->ncycle_amr_check = pmy_mesh->ncycle;   // #447 (restart step record)
  // first check refinement criteria
  CheckForRefinement(pmy_mesh->pmb_pack);

  // then update mesh tree if MeshBlock anywhere (on any rank) is flagged for refinement
  // indicated by the refine_flag[m] value being true (1) for any m.
  int nnew = 0, ndel = 0;
  UpdateMeshBlockTree(nnew, ndel);

  // Refine/derefine mesh and evolved data, set boundary conditions/timestep on new mesh
  if (nnew != 0 || ndel != 0) { // at least one (de)refinement flagged
    RedistAndRefineMeshBlocks(pin, nnew, ndel);
    pdriver->InitBoundaryValuesAndPrimitives(pmy_mesh);

    MeshBlockPack* pmbp = pmy_mesh->pmb_pack;
    if (pmbp->phydro != nullptr) {
      (void) pmbp->phydro->NewTimeStep(pdriver, pdriver->nexp_stages);
    }
    if (pmbp->pmhd != nullptr) {
      (void) pmbp->pmhd->NewTimeStep(pdriver, pdriver->nexp_stages);
    }
    if (pmbp->prad != nullptr) {
      (void) pmbp->prad->NewTimeStep(pdriver, pdriver->nexp_stages);
    }
    if (pmbp->pz4c != nullptr) {
      (void) pmbp->pz4c->NewTimeStep(pdriver, pdriver->nexp_stages);
    }

    nmb_created += nnew;
    nmb_deleted += ndel;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::InitialRefinement()
//! \brief Adapt the mesh to the initial condition before the first step (#343).
//!
//! Without this pass an AMR run starts on the root grid (plus any <refined_region>), so
//! the problem generator samples the IC at root resolution, and the first regrid (at
//! cycle ncycle_check) fills the new fine blocks by PROLONGING that coarse IC.  Every
//! sharp feature of the IC (a seeded interface, a step) then starts with the root-grid
//! staircase and its root-grid spectrum, not the fine-grid one, and an AMR run cannot
//! reproduce a uniform run at its finest resolution.  The standard remedy (Berger &
//! Colella 1989, J. Comput. Phys. 82, 64, sec. 4; Athena++ Mesh::Initialize, Stone et al.
//! 2020, ApJS 249, 4) is applied here: flag blocks on the IC with the run's own
//! refinement criteria, refine, and RE-EVALUATE the problem generator on the new mesh,
//! repeating until no block is flagged or the finest level is reached (at most
//! max_level - root_level passes).  Each pass evaluates the criteria on the IC as sampled
//! on the current mesh, so a feature that the criterion cannot see at the coarser level
//! (thinner than a cell there, or a gradient below the threshold) is not refined; this is
//! the same limit the criterion has during the run.  The problem generator is called
//! again on the whole mesh, so it must set the full state from its inputs every call
//! (idempotent: no accumulating side effects).  The maglif pgen is; check others before
//! enabling refine_initial for them.

void MeshRefinement::InitialRefinement(Driver *pdriver, ParameterInput *pin) {
  initial_pass_ = true;
  int npass = pmy_mesh->max_level - pmy_mesh->root_level;
  int nmb0 = pmy_mesh->nmb_total, ndone = 0;
  for (int pass=0; pass<npass; ++pass) {
    CheckForRefinement(pmy_mesh->pmb_pack);
    int nnew = 0, ndel = 0;
    UpdateMeshBlockTree(nnew, ndel);
    if (nnew == 0 && ndel == 0) {break;}
    RedistAndRefineMeshBlocks(pin, nnew, ndel);
    // (not counted in nmb_created: those statistics describe the evolution)
    // re-sample the analytic IC on the refined mesh (overwrites the prolonged data)
    pmy_mesh->pgen->CallProblemGenerator(pin, false);
    pdriver->InitBoundaryValuesAndPrimitives(pmy_mesh);
    ++ndone;
  }
  initial_pass_ = false;
  if (global_variable::my_rank == 0) {
    std::cout << "Initial refinement (refine_initial): " << ndone << " pass(es), "
              << nmb0 << " -> " << pmy_mesh->nmb_total << " MeshBlocks" << std::endl;
  }
  // the run's own cadence starts at cycle 0: no block may derefine before
  // refinement_interval cycles, exactly as for a block refined during the run
  for (int m=0; m<(pmy_mesh->nmb_total); ++m) {ncyc_since_ref(m) = 0;}
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void RefinementCriteria::CheckForRefinement()
//! \brief Checks for refinement/de-refinement and sets refine_flag(m) for all
//! MeshBlocks within a MeshBlockPack.  Increments number of cycles since last refinement
//! counter for all MeshBlocks

void MeshRefinement::CheckForRefinement(MeshBlockPack* pmbp) {
  // reallocate and zero refine_flag in host space and sync with device
  Kokkos::realloc(refine_flag, pmy_mesh->nmb_total);
  for (int m=0; m<(pmy_mesh->nmb_total); ++m) {
    refine_flag.h_view(m) = 0;
  }
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();

  // increment cycle counter for each MB
  for (int m=0; m<(pmy_mesh->nmb_total); ++m) {
    ncyc_since_ref(m) += 1;
  }
  // not cycle to check (the initial-refinement passes always check)
  if (!initial_pass_ && (pmy_mesh->ncycle)%(ncyc_check_amr) != 0) {return;}

  // calculate derived refinement variables
  if (pmrc->nderived > 0) {
    pmrc->SetRefinementData(pmbp, false, true);
  }

  // iterate through list of refinement criteria and apply methods
  for (auto it = pmrc->rcrit.begin(); it != pmrc->rcrit.end(); ++it) {
    switch (it->rmethod) {
      case RefCritMethod::min_max:
        pmrc->CheckMinMax(pmbp, *it);
        break;
      case RefCritMethod::slope:
        pmrc->CheckSlope(pmbp, *it);
        break;
      case RefCritMethod::second_deriv:
        pmrc->CheckSecondDeriv(pmbp, *it);
        break;
      case RefCritMethod::location:
        pmrc->CheckLocation(pmbp, *it);
        break;
      case RefCritMethod::user:
        pmy_mesh->pgen->user_ref_func(pmbp);
        break;
      default:
        std::cout<<"### FATAL ERROR in "<<__FILE__<<" at line "<<__LINE__<<std::endl;
        Kokkos::abort("Unknown refinement method requested in a <refinement_criteria>");
        break;
    }
  }

  // Turn off (on host) refine/derefine flag for MeshBlocks at max/root level
  int nmb = pmbp->nmb_thispack;
  int mbs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  for (int m=0; m<nmb; ++m) {
    if (pmy_mesh->lloc_eachmb[m+mbs].level == pmy_mesh->max_level) {
      if (refine_flag.h_view(m+mbs) > 0) {refine_flag.h_view(m+mbs) = 0;}
    }
    if (pmy_mesh->lloc_eachmb[m+mbs].level == pmy_mesh->root_level) {
      if (refine_flag.h_view(m+mbs) < 0) {refine_flag.h_view(m+mbs) = 0;}
    }
  }
  // Turn off (on host) refine/derefine flag for any MB that has been recently refined.
  // In the initial-refinement passes (#343) a block refined in the previous pass must
  // be allowed to refine again, and nothing derefines: the passes only add resolution
  // where the criterion flags the IC.
  for (int m=0; m<nmb; ++m) {
    if (initial_pass_) {
      if (refine_flag.h_view(m+mbs) < 0) {refine_flag.h_view(m+mbs) = 0;}
    } else if (ncyc_since_ref(m+mbs) < refinement_interval) {
      refine_flag.h_view(m+mbs) = 0;
    }
  }

#if MPI_PARALLEL_ENABLED
  // Pass (host) refine_flag between all ranks
    MPI_Allgatherv(MPI_IN_PLACE, pmy_mesh->nmb_eachrank[global_variable::my_rank],
                   MPI_INT, refine_flag.h_view.data(), pmy_mesh->nmb_eachrank,
                   pmy_mesh->gids_eachrank, MPI_INT, MPI_COMM_WORLD);
#endif
  // sync host array with device
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::UpdateMeshBlockTree(int &nnew, int &ndel)
//! \brief collect refinement flags and manipulate the MeshBlockTree with AMR
//! Returns total number of MBs refined/derefined in arguments.

void MeshRefinement::UpdateMeshBlockTree(int &nnew, int &ndel) {
  // compute nleaf= number of leaf MeshBlocks per refined block
  // (per active direction: 2/4/8 in 1D/2D/3D, 4 in the 2D (r,z) mode of ADR-0016)
  int nleaf = 2;
  if (pmy_mesh->multi_d) {nleaf *= 2;}
  if (pmy_mesh->three_d) {nleaf *= 2;}

  // count the number of the blocks to be (de)refined on this rank
  nref_eachrank[global_variable::my_rank] = 0;
  nderef_eachrank[global_variable::my_rank] = 0;
  int mbs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  for (int i=0; i<(pmy_mesh->nmb_thisrank); ++i) {
    if (refine_flag.h_view(i+mbs) ==  1) nref_eachrank[global_variable::my_rank]++;
    if (refine_flag.h_view(i+mbs) == -1) nderef_eachrank[global_variable::my_rank]++;
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allgather(MPI_IN_PLACE, 1, MPI_INT, nref_eachrank,   1, MPI_INT, MPI_COMM_WORLD);
  MPI_Allgather(MPI_IN_PLACE, 1, MPI_INT, nderef_eachrank, 1, MPI_INT, MPI_COMM_WORLD);
#endif

  // count the number of the blocks to be (de)refined over all ranks
  int tnref = 0, tnderef = 0;
  for (int n=0; n<global_variable::nranks; n++) {
    tnref  += nref_eachrank[n];
    tnderef += nderef_eachrank[n];
  }
  // nothing to do (only derefine if all MeshBlocks within a leaf are flagged)
  if (tnref == 0 && tnderef < nleaf) {
    return;
  }

  // allocate memory for logical location arrays over total number MBs refined/derefined
  LogicalLocation *llref, *llderef, *cllderef;
  if (tnref > 0) {
    llref = new LogicalLocation[tnref];
  }
  if (tnderef >= nleaf) {
    llderef = new LogicalLocation[tnderef];
    cllderef = new LogicalLocation[tnderef/nleaf];
  }

  // calculate running sum of number of MBs to be refined/de-refined
  nref_rsum[0] = 0;
  nderef_rsum[0] = 0;
  for (int n=1; n<global_variable::nranks; n++) {
    nref_rsum[n] = nref_rsum[n-1] + nref_eachrank[n-1];
    nderef_rsum[n] = nderef_rsum[n-1] + nderef_eachrank[n-1];
  }

  // collect logical locations of MBs to be refined/derefined into arrays
  {
    int iref = nref_rsum[global_variable::my_rank];
    int ideref = nderef_rsum[global_variable::my_rank];
    for (int i=0; i<(pmy_mesh->nmb_thisrank); ++i) {
      int gid = pmy_mesh->pmb_pack->pmb->mb_gid.h_view(i);
      if (refine_flag.h_view(i+mbs) ==  1) {
        llref[iref++] = pmy_mesh->lloc_eachmb[gid];;
      } else if (refine_flag.h_view(i+mbs) == -1 && tnderef >= nleaf) {
        llderef[ideref++] = pmy_mesh->lloc_eachmb[gid];
      }
    }
  }
#if MPI_PARALLEL_ENABLED
  // Now pass Logical Locations of MBs updated between all ranks.
  MPI_Datatype lloc_type;
  MPI_Type_contiguous(4, MPI_INT32_T, &lloc_type);
  MPI_Type_commit(&lloc_type);
  if (tnref > 0) {
    MPI_Allgatherv(MPI_IN_PLACE, nref_eachrank[global_variable::my_rank], lloc_type,
                   llref, nref_eachrank, nref_rsum, lloc_type, MPI_COMM_WORLD);
  }
  if (tnderef >= nleaf) {
    MPI_Allgatherv(MPI_IN_PLACE, nderef_eachrank[global_variable::my_rank], lloc_type,
                   llderef, nderef_eachrank, nderef_rsum, lloc_type, MPI_COMM_WORLD);
  }
  MPI_Type_free(&lloc_type);
#endif

  // Each rank now has a complete list of the LLs of MBs refined/derefined on other ranks
  // calculate the list of the newly derefined blocks
  int ctnd = 0;
  if (tnderef >= nleaf) {
    int lk = 0, lj = 0;
    if (pmy_mesh->multi_d) lj = 1;
    if (pmy_mesh->three_d) lk = 1;
    for (int n=0; n<tnderef; n++) {
      if ((llderef[n].lx1 & 1) == 0 &&
          (llderef[n].lx2 & 1) == 0 &&
          (llderef[n].lx3 & 1) == 0) {
        int r = n, rr = 0;
        for (std::int32_t k=0; k<=lk; k++) {
          for (std::int32_t j=0; j<=lj; j++) {
            for (std::int32_t i=0; i<=1; i++) {
              if (r < tnderef) {
                if ((llderef[n].lx1+i) == llderef[r].lx1 &&
                    (llderef[n].lx2+j) == llderef[r].lx2 &&
                    (llderef[n].lx3+k) == llderef[r].lx3 &&
                     llderef[n].level  == llderef[r].level) {
                  rr++;
                }
                r++;
              }
            }
          }
        }
        if (rr == nleaf) {
          cllderef[ctnd].lx1   = llderef[n].lx1 >> 1;
          cllderef[ctnd].lx2   = llderef[n].lx2 >> 1;
          cllderef[ctnd].lx3   = llderef[n].lx3 >> 1;
          cllderef[ctnd].level = llderef[n].level - 1;
          ctnd++;
        }
      }
    }
  }
  // sort the lists by level
  if (ctnd > 1) {
    std::sort(cllderef, &(cllderef[ctnd-1]), Mesh::GreaterLevel);
  }

  if (tnderef >= nleaf) {
    delete [] llderef;
  }

  // Now the lists of the blocks to be refined and derefined are completed
  // Start tree manipulation.  Note all ranks manipulate entire tree, so each rank has
  // a complete and updated copy of the entire tree.
  // Step 1. perform refinement
  for (int n=0; n<tnref; n++) {
    MeshBlockTree *bt = pmy_mesh->ptree->FindMeshBlock(llref[n]);
    bt->Refine(nnew);
  }
  if (tnref != 0) {
    delete [] llref;
  }

  // Step 2. perform derefinement
  for (int n=0; n<ctnd; n++) {
    MeshBlockTree *bt = pmy_mesh->ptree->FindMeshBlock(cllderef[n]);
    bt->Derefine(ndel);
  }

  if (tnderef >= nleaf) {
    delete [] cllderef;
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RedistAndRefineMeshBlocks()
//! \brief redistribute MeshBlocks according to the new load balance
//! This requires moving data within the evolved variable arrays for each Physics (e.g.,
//! hydro, mhd, radiation) both within a rank (using deep copies) and potentially between
//! ranks (using MPI calls), and applying restriction and prolongation operators as
//! required. It also requires rebuilding the MB data arrays, coordinates, and neighbors.
//! Boundary values and primitives are set in calling function: AdaptiveMeshRefinement()

void MeshRefinement::RedistAndRefineMeshBlocks(ParameterInput *pin, int nnew, int ndel) {
  Mesh* pm = pmy_mesh;
  ++mesh_generation;
  // Keep the multigroup-radiation coarse companion current before ANY pack/derefine reads
  // it (#111/[A4]).  (Hydro/MHD coarse_u0/coarse_b0: see the #451 block below.)
  // erad_mg's coarse scratch is only refreshed mid-substage by the operator, so it is
  // stale at AMR time; restrict the CURRENT field here (on the old mesh) so both the
  // MPI fine->coarse pack and the same-rank de-refinement are conservative.
  if (pm->pmb_pack->pmhd != nullptr && pm->pmb_pack->pmhd->pmg_op != nullptr) {
    RestrictCC(pm->pmb_pack->pmhd->erad_mg, pm->pmb_pack->pmhd->pmg_op->coarse());
  }
  // ... and the same for the grey erad and resb bphi coarse companions (#248): they too
  // are only refreshed mid-substage by their operators, so restrict the CURRENT fields
  // here (on the old mesh) before any pack/derefine reads them.
  if (pm->pmb_pack->pmhd != nullptr && pm->pmb_pack->pmhd->pfld_op != nullptr) {
    RestrictCC(pm->pmb_pack->pmhd->erad, pm->pmb_pack->pmhd->pfld_op->coarse());
  }
  if (pm->pmb_pack->pmhd != nullptr && pm->pmb_pack->pmhd->presb_op != nullptr) {
    RestrictCC(pm->pmb_pack->pmhd->bphi, pm->pmb_pack->pmhd->presb_op->coarse());
  }
  // ... and the same for the hydro/MHD state itself (#451).  The RestrictU / RestrictB
  // tasks fill coarse_u0/coarse_b0 inside the last stage, but u0 (and b0) change after
  // them in the same step: ConsToPrim writes the density/energy floors back into u0, and
  // the after-side operator-split tasks (Strang second halves, HED sources) update u0;
  // the Strang resb half writes B_phi back into b0 when resb_couple_b0 is on.  A parent
  // made from those coarse arrays (same-rank DerefineCC/FCSameRank, or the MPI pack of
  // PackAMRBuffersCC/FC) dropped that part of the step, so the derefinement was not
  // conservative.  Restrict the CURRENT state here.
  // u0: the RecvU task writes only coarse ghost cells, so where nothing changed u0 after
  // the last RestrictU this rewrites the same values (bitwise).  b0: the RecvB task also
  // writes the coarse face shared with a coarser neighbour, where the neighbour's copy
  // and the restriction of the fine faces agree only to round-off; so b0 is restricted
  // only when an after-side task can change it (else the old faces are kept, bitwise).
  if (pm->pmb_pack->phydro != nullptr) {
    RestrictCC(pm->pmb_pack->phydro->u0, pm->pmb_pack->phydro->coarse_u0);
  }
  if (pm->pmb_pack->pmhd != nullptr) {
    mhd::MHD *pmhd = pm->pmb_pack->pmhd;
    RestrictCC(pmhd->u0, pmhd->coarse_u0);
    if (pmhd->strang_split && pmhd->presb_op != nullptr && pmhd->resb_couple_b0) {
      RestrictFC(pmhd->b0, pmhd->coarse_b0);
    }
  }
  int old_nmb = pm->nmb_total;
  int new_nmb = old_nmb + nnew - ndel;
  // compute nleaf = number of leaf MeshBlocks per refined block
  // (per active direction: 2/4/8 in 1D/2D/3D, 4 in the 2D (r,z) mode of ADR-0016)
  int nleaf = 2;
  if (pm->multi_d) {nleaf *= 2;}
  if (pm->three_d) {nleaf *= 2;}

  // Step 1. Create Z-ordered list of logical locations for new MBs, and newtoold list
  // mapping (new MB gid [n])-->(old gid) for all MBs. Index of array [n] is new gid,
  // value is old gid.
  new_lloc_eachmb = new LogicalLocation[new_nmb];
  newtoold = new int[new_nmb];
  int new_nmb_total;
  pm->ptree->CreateZOrderedLLList(new_lloc_eachmb, newtoold, new_nmb_total);
  if (new_nmb_total != new_nmb) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "Number of MeshBlocks in new tree = " << new_nmb_total << " but expected "
        << "value = " << new_nmb << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // Step 2.  Create oldtonew list mapping the previous gid to the current one for all MBs
  // Index of array is old gid, value is new gid.
  oldtonew = new int[old_nmb];
  oldtonew[0] = 0;
  int mb_idx = 1;
  for (int n=1; n<new_nmb; n++) {
    if (newtoold[n] == newtoold[n-1] + 1) { // normal
      oldtonew[mb_idx++] = n;
    } else if (newtoold[n] == newtoold[n-1] + nleaf) { // derefined
      for (int j=0; j<nleaf-1; j++) {
        oldtonew[mb_idx++] = n-1;
      }
      oldtonew[mb_idx++] = n;
    }
  }
  // fill the last block
  while (mb_idx < old_nmb) {
    oldtonew[mb_idx] = new_nmb-1;
    mb_idx++;
  }

  // Step 3.
  // Calculate new load balance. Initialize new cost array with the simplest estimate
  // possible: all the blocks are equal
  // TODO(@user): implement variable cost per MeshBlock as needed
  new_cost_eachmb = new float[new_nmb];
  new_rank_eachmb = new int[new_nmb];
  new_gids_eachrank = new int[global_variable::nranks];
  new_nmb_eachrank = new int[global_variable::nranks];

  for (int i=0; i<new_nmb; i++) {new_cost_eachmb[i] = 1.0;}
  pm->LoadBalance(new_cost_eachmb, new_rank_eachmb, new_gids_eachrank, new_nmb_eachrank,
                  new_nmb_total);
  if (new_nmb_eachrank[global_variable::my_rank] > pm->nmb_maxperrank) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "Number of MeshBlocks in this rank on new tree = "
        << new_nmb_eachrank[global_variable::my_rank] << " on rank = "
        << global_variable::my_rank <<" exceeds <mesh_refinement>/max_nmb_per_rank = "
        << pm->nmb_maxperrank << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // UpdateMeshBlockTree function can refine/de-refine MBs to ensure resolution jump is
  // no more than 2x at boundaries, even if refine flag not set in these MBs.  So loop
  // over entire list of MBs on all ranks, reset refine_flag
  for (int oldm=0; oldm<old_nmb; oldm++) {
    int newm = oldtonew[oldm];
    LogicalLocation &old_lloc = pmy_mesh->lloc_eachmb[oldm];
    LogicalLocation &new_lloc = new_lloc_eachmb[newm];
    if (old_lloc.level > new_lloc.level) {          // old MB was de-refined
      refine_flag.h_view(oldm) = -nleaf;
    } else if (old_lloc.level < new_lloc.level) {   // old MB was refined
      refine_flag.h_view(oldm) = 1;
    } else {
      refine_flag.h_view(oldm) = 0;
    }
  }
  //  All ranks have copy of refine_flag over all MBs. So just sync host view with device
  refine_flag.template modify<HostMemSpace>();
  refine_flag.template sync<DevExeSpace>();

  // Step 4.
  // Allocate send/recv buffers for load balancing, post receives.
  // Pack send buffers for load blancing and send data
#if MPI_PARALLEL_ENABLED
  InitRecvAMR(nleaf);
  PackAndSendAMR(nleaf);
  nmb_sent_thisrank += nmb_send;
#endif

  // Step 5.
  // De-refine (restrict) evolved physics variables for MeshBlocks within this rank.
  // Simply copies data from coarse arrays in source MBs to appropriate octant of fine
  // array in target MB.
  hydro::Hydro* phydro = pm->pmb_pack->phydro;
  mhd::MHD* pmhd = pm->pmb_pack->pmhd;
  radiation::Radiation* prad = pm->pmb_pack->prad;
  z4c::Z4c* pz4c = pm->pmb_pack->pz4c;
  adm::ADM* padm = pm->pmb_pack->padm;
  // derefine (if needed)
  if (ndel > 0) {
    if (phydro != nullptr) {
      DerefineCCSameRank(phydro->u0, phydro->coarse_u0);
    }
    if (pmhd != nullptr) {
      DerefineCCSameRank(pmhd->u0, pmhd->coarse_u0);
      DerefineFCSameRank(pmhd->b0, pmhd->coarse_b0);
      // standalone multigroup radiation group-energy array (#111/[A4]); its coarse
      // companion was refreshed at the top of this function so the fine->coarse
      // de-refinement (and the MPI pack above) is conservative.
      if (pmhd->pmg_op != nullptr) {
        DerefineCCSameRank(pmhd->erad_mg, pmhd->pmg_op->coarse());
      }
      // standalone grey radiation energy + resb B_phi (#248), same treatment
      if (pmhd->pfld_op != nullptr) {
        DerefineCCSameRank(pmhd->erad, pmhd->pfld_op->coarse());
      }
      if (pmhd->presb_op != nullptr) {
        DerefineCCSameRank(pmhd->bphi, pmhd->presb_op->coarse());
      }
    }
    if (prad != nullptr) {
      DerefineCCSameRank(prad->i0, prad->coarse_i0);
    }
    if (pz4c != nullptr) {
      DerefineCCSameRank(pz4c->u0, pz4c->coarse_u0);
    }
  }

  // Step 6.
  // Copy evolved physics variables to new MB index within View for MeshBlocks that stay
  // within this rank
  if (phydro != nullptr) {
    CopyCC(phydro->u0);
  }
  if (pmhd != nullptr) {
    CopyCC(pmhd->u0);
    CopyFC(pmhd->b0);
    if (pmhd->pmg_op != nullptr) { CopyCC(pmhd->erad_mg); }  // #111/[A4]
    if (pmhd->pfld_op != nullptr) { CopyCC(pmhd->erad); }    // #248
    if (pmhd->presb_op != nullptr) { CopyCC(pmhd->bphi); }   // #248
  }
  if (prad != nullptr) {
    CopyCC(prad->i0);
  }
  if (pz4c != nullptr) {
    CopyCC(pz4c->u0);
  } else if (padm != nullptr) {
    CopyCC(padm->u_adm);
  }
  // Step 7.
  // Copy evolved physics variables for MBs flagged for refinement from source fine array
  // to target coarse array, when both are on same rank.
  if (nnew > 0) {
    if (phydro != nullptr) {
      CopyForRefinementCC(phydro->u0, phydro->coarse_u0);
    }
    if (pmhd != nullptr) {
      CopyForRefinementCC(pmhd->u0, pmhd->coarse_u0);
      CopyForRefinementFC(pmhd->b0, pmhd->coarse_b0);
      if (pmhd->pmg_op != nullptr) {
        CopyForRefinementCC(pmhd->erad_mg, pmhd->pmg_op->coarse());  // #111/[A4]
      }
      if (pmhd->pfld_op != nullptr) {
        CopyForRefinementCC(pmhd->erad, pmhd->pfld_op->coarse());    // #248
      }
      if (pmhd->presb_op != nullptr) {
        CopyForRefinementCC(pmhd->bphi, pmhd->presb_op->coarse());   // #248
      }
    }
    if (prad != nullptr) {
      CopyForRefinementCC(prad->i0, prad->coarse_i0);
    }
    if (pz4c != nullptr) {
      CopyForRefinementCC(pz4c->u0, pz4c->coarse_u0);
    }
  }

  // Step 8.
  // Wait for all MPI load balancing communications to finish.  Unpack data.
#if MPI_PARALLEL_ENABLED
  if (nmb_send > 0) {ClearSendAMR();}
  if (nmb_recv > 0) {ClearRecvAndUnpackAMR();}
#endif

  // copy newtoold array to DualView so that it can be accessed in kernel
  DualArray1D<int> new_to_old("newtoold",new_nmb_total);
  for (int m=0; m<new_nmb_total; ++m) {
    new_to_old.h_view(m) = newtoold[m];
  }
  new_to_old.template modify<HostMemSpace>();
  new_to_old.template sync<DevExeSpace>();

  // Step 9.
  // Coarse arrays are now up-to-date, either through copies on same rank or MPI calls
  // So prolongate (refine) evolved physics variables for all MBs flagged for refinement.

  if (nnew > 0) {
    if (phydro != nullptr) {
      RefineCC(new_to_old, phydro->u0, phydro->coarse_u0);
    }
    if (pmhd != nullptr) {
      RefineCC(new_to_old, pmhd->u0, pmhd->coarse_u0);
      RefineFC(new_to_old, pmhd->b0, pmhd->coarse_b0);
      if (pmhd->pmg_op != nullptr) {
        RefineCC(new_to_old, pmhd->erad_mg, pmhd->pmg_op->coarse());  // #111/[A4]
      }
      if (pmhd->pfld_op != nullptr) {
        RefineCC(new_to_old, pmhd->erad, pmhd->pfld_op->coarse());    // #248
      }
      if (pmhd->presb_op != nullptr) {
        RefineCC(new_to_old, pmhd->bphi, pmhd->presb_op->coarse());   // #248
      }
    }
    if (prad != nullptr) {
      RefineCC(new_to_old, prad->i0, prad->coarse_i0);
    }
    if (pz4c != nullptr) {
      RefineCC(new_to_old, pz4c->u0, pz4c->coarse_u0, true);
    }
  }

  // Step 10.
  // General housekeeping
  // Update new number of cycles since refinement
  HostArray1D<int> new_ncyc_since_ref("nnref",new_nmb_total);
  for (int m=0; m<(new_nmb_total); ++m) {
    int oldm = newtoold[m];
    if (refine_flag.h_view(oldm) != 0) {
      new_ncyc_since_ref(m) = 0;
    } else {
      new_ncyc_since_ref(m) = ncyc_since_ref(oldm);
    }
  }
  Kokkos::realloc(ncyc_since_ref, new_nmb_total);
  Kokkos::deep_copy(ncyc_since_ref, new_ncyc_since_ref);

  // Update data in Mesh/MeshBlockPack/MeshBlock classes with new grid properties
  delete [] pm->lloc_eachmb;
  delete [] pm->rank_eachmb;
  delete [] pm->cost_eachmb;
  delete [] pm->gids_eachrank;
  delete [] pm->nmb_eachrank;
  pm->lloc_eachmb = new_lloc_eachmb;
  pm->rank_eachmb = new_rank_eachmb;
  pm->cost_eachmb = new_cost_eachmb;
  pm->gids_eachrank = new_gids_eachrank;
  pm->nmb_eachrank  = new_nmb_eachrank;
  pm->nmb_total = new_nmb_total;
  pm->nmb_thisrank = pm->nmb_eachrank[global_variable::my_rank];

  pm->pmb_pack->gids = pm->gids_eachrank[global_variable::my_rank];
  pm->pmb_pack->gide = pm->pmb_pack->gids + pm->nmb_eachrank[global_variable::my_rank]-1;
  pm->pmb_pack->nmb_thispack = pm->pmb_pack->gide - pm->pmb_pack->gids + 1;

  // Delete old then allocate new MeshBlocks and Coordinates (latter includes masks in GR)
  delete (pm->pmb_pack->pmb);
  delete (pm->pmb_pack->pcoord);
  pm->pmb_pack->AddMeshBlocks(pin);
  pm->pmb_pack->AddCoordinates(pin);
  pm->pmb_pack->pmb->SetNeighbors(pm->ptree, pm->rank_eachmb);

  // Step 10b (#363).  A block created by refinement next to a same-level block that
  // already existed took its block-boundary faces from RefineFC's prolongation of the
  // parent; the neighbour holds the real fine values of the same faces.  Give the new
  // block the neighbour's copy (any rank) and rebuild its internal faces next to it.
  if (nnew > 0 && pmhd != nullptr) {
    SyncSharedFacesOfNewBlocks(pmhd->b0);
  }

  // clean-up
  delete [] newtoold;
  delete [] oldtonew;

  // Step 11.
  // Initialize quantities stored on the mesh associated with each physics, if necessary
  if ((nnew > 0) || (ndel > 0)) {
    // With dynGRMHD, recalculate ADM variables
    if ((pz4c == nullptr) && (padm != nullptr)) {
      padm->SetADMVariables(pm->pmb_pack);
    }
    // With radiation, compute tetrads and associated mesh arrays
    if (prad != nullptr) {
      prad->SetOrthonormalTetrad();
    }
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::DerefineCCSameRank
//! \brief For any MeshBlock m flagged for derefinment (refine_flag = -nleaf), copies
//! cell-centered variables in input coarse array for the nleaf MeshBlock indices that are
//! immediately following to the appropriate quadrant of the MeshBlock m in the input
//! fine array,overwriting any data located there.  Only operates on MBs on the same rank

void MeshRefinement::DerefineCCSameRank(DvceArray5D<Real> &a, DvceArray5D<Real> &ca) {
  // nleaf = number of leaf MeshBlocks per refined block
  // (per active direction: 2/4/8 in 1D/2D/3D, 4 in the 2D (r,z) mode of ADR-0016)
  int nleaf = 2;
  if (pmy_mesh->multi_d) {nleaf *= 2;}
  if (pmy_mesh->three_d) {nleaf *= 2;}

  auto &indcs = pmy_mesh->mb_indcs;
  auto &is  = indcs.is,  &js  = indcs.js,  &ks  = indcs.ks;
  auto &cis = indcs.cis, &cjs = indcs.cjs, &cks = indcs.cks;
  auto &cie = indcs.cie, &cje = indcs.cje, &cke = indcs.cke;
  auto &cnx1 = indcs.cnx1, &cnx2 = indcs.cnx2, &cnx3 = indcs.cnx3;

  // Set indices of source (coarse) array
  std::pair<int,int> isrc = std::make_pair(cis,cie+1);
  std::pair<int,int> jsrc = std::make_pair(cjs,cje+1);
  std::pair<int,int> ksrc = std::make_pair(cks,cke+1);

  // loop over old MBs
  int ombs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  int ombe = ombs + pmy_mesh->nmb_eachrank[global_variable::my_rank] - 1;
  for (int oldm=ombs; oldm<=ombe; ++oldm) {
    if (refine_flag.h_view(oldm) < -1) {  // only derefine if nleaf blocks flagged
      int newm = oldtonew[oldm];
      // only copy data if target MB stays on this rank
      if (new_rank_eachmb[newm] == global_variable::my_rank) {
        for (int l=0; l<nleaf; l++) {
          // only move if source array on this rank
          if ((oldm+l) <= ombe) {
            LogicalLocation &lloc = pmy_mesh->lloc_eachmb[oldm+l];
            int ox1 = ((lloc.lx1 & 1) == 1);
            int ox2 = ((lloc.lx2 & 1) == 1);
            int ox3 = ((lloc.lx3 & 1) == 1);
            std::pair<int,int> idst = std::make_pair((is+ox1*cnx1),(is+(ox1+1)*cnx1));
            std::pair<int,int> jdst = std::make_pair((js+ox2*cnx2),(js+(ox2+1)*cnx2));
            std::pair<int,int> kdst = std::make_pair((ks+ox3*cnx3),(ks+(ox3+1)*cnx3));

            // Copy data directly from coarse arrays in MBs to fine array in target MB
            // use indices of old MBs since this function called before CopyL/R
            auto src = Kokkos::subview(ca,(oldm-ombs+l),Kokkos::ALL,ksrc,jsrc,isrc);
            auto dst = Kokkos::subview( a,(oldm-ombs  ),Kokkos::ALL,kdst,jdst,idst);
            Kokkos::deep_copy(DevExeSpace(), dst, src);
          }
        }
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::DerefineFCSameRank
//! \brief Same as DerefineCCSameRank, except for face-centered variables

void MeshRefinement::DerefineFCSameRank(DvceFaceFld4D<Real> &b, DvceFaceFld4D<Real> &cb) {
  // nleaf = number of leaf MeshBlocks per refined block
  // (per active direction: 2/4/8 in 1D/2D/3D, 4 in the 2D (r,z) mode of ADR-0016)
  int nleaf = 2;
  if (pmy_mesh->multi_d) {nleaf *= 2;}
  if (pmy_mesh->three_d) {nleaf *= 2;}

  auto &indcs = pmy_mesh->mb_indcs;
  auto &is  = indcs.is,  &js  = indcs.js,  &ks  = indcs.ks;
  auto &cis = indcs.cis, &cjs = indcs.cjs, &cks = indcs.cks;
  auto &cie = indcs.cie, &cje = indcs.cje, &cke = indcs.cke;
  auto &cnx1 = indcs.cnx1, &cnx2 = indcs.cnx2, &cnx3 = indcs.cnx3;

  // Set indices of source (coarse) array
  std::pair<int,int> isrc  = std::make_pair(cis,cie+1);
  std::pair<int,int> isrc1 = std::make_pair(cis,cie+2);
  std::pair<int,int> jsrc  = std::make_pair(cjs,cje+1);
  std::pair<int,int> jsrc1 = std::make_pair(cjs,cje+2);
  std::pair<int,int> ksrc  = std::make_pair(cks,cke+1);
  std::pair<int,int> ksrc1 = std::make_pair(cks,cke+2);

  // loop over old MBs
  int ombs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  int ombe = ombs + pmy_mesh->nmb_eachrank[global_variable::my_rank] - 1;
  for (int oldm=ombs; oldm<=ombe; ++oldm) {
    if (refine_flag.h_view(oldm) < -1) {  // only derefine if nleaf blocks flagged
      int newm = oldtonew[oldm];
      // only copy data if target MB stays on this rank
      if (new_rank_eachmb[newm] == global_variable::my_rank) {
        for (int l=0; l<nleaf; l++) {
          // only move if source array on this rank
          if ((oldm+l) <= ombe) {
            LogicalLocation &lloc = pmy_mesh->lloc_eachmb[oldm+l];
            int ox1 = ((lloc.lx1 & 1) == 1);
            int ox2 = ((lloc.lx2 & 1) == 1);
            int ox3 = ((lloc.lx3 & 1) == 1);
            std::pair<int,int> idst  = std::make_pair((is+ox1*cnx1),(is+(ox1+1)*cnx1  ));
            std::pair<int,int> idst1 = std::make_pair((is+ox1*cnx1),(is+(ox1+1)*cnx1+1));
            std::pair<int,int> jdst  = std::make_pair((js+ox2*cnx2),(js+(ox2+1)*cnx2  ));
            std::pair<int,int> jdst1 = std::make_pair((js+ox2*cnx2),(js+(ox2+1)*cnx2+1));
            std::pair<int,int> kdst  = std::make_pair((ks+ox3*cnx3),(ks+(ox3+1)*cnx3  ));
            std::pair<int,int> kdst1 = std::make_pair((ks+ox3*cnx3),(ks+(ox3+1)*cnx3+1));

            // Copy data directly from coarse arrays in MBs to fine array in target MB
            // use indices of old MBs since this function called before CopyL/R
            auto src1 = Kokkos::subview(cb.x1f,(oldm-ombs+l),ksrc,jsrc,isrc1);
            auto dst1 = Kokkos::subview( b.x1f,(oldm-ombs  ),kdst,jdst,idst1);
            Kokkos::deep_copy(DevExeSpace(), dst1, src1);
            auto src2 = Kokkos::subview(cb.x2f,(oldm-ombs+l),ksrc,jsrc1,isrc);
            auto dst2 = Kokkos::subview( b.x2f,(oldm-ombs  ),kdst,jdst1,idst);
            Kokkos::deep_copy(DevExeSpace(), dst2, src2);
            auto src3 = Kokkos::subview(cb.x3f,(oldm-ombs+l),ksrc1,jsrc,isrc);
            auto dst3 = Kokkos::subview( b.x3f,(oldm-ombs  ),kdst1,jdst,idst);
            Kokkos::deep_copy(DevExeSpace(), dst3, src3);
          }
        }
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::CopyCC
//! \brief Copy cell-centered variables to new MB index within View for MeshBlocks that
//! stay within this rank

void MeshRefinement::CopyCC(DvceArray5D<Real> &a) {
  int ombs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  int ombe = ombs + pmy_mesh->nmb_eachrank[global_variable::my_rank] - 1;

  // Copy MBs for which (new gid) < (old gid) [Move L]
  // loop over old MBs (note m=mbs cannot be moved)
  for (int oldm=ombs+1; oldm<=ombe; ++oldm) {
    int newm  = oldtonew[oldm];
    int newm1 = oldtonew[oldm-1];
    // only move data if target array on this rank
    if (new_rank_eachmb[newm] != global_variable::my_rank) continue;
    int msrc = oldm - ombs;
    int mdst = newm - new_gids_eachrank[global_variable::my_rank];
    // Only move MBs whose location in View moves L (mdst < msrc)
    // Do not move MBs that have been de-refined (for which new[m] = new[m-1]).
    if ( ((mdst - msrc) < 0) && (newm != newm1) ) {
      auto src = Kokkos::subview(a,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst = Kokkos::subview(a,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst, src);
    }
  }

  // Copy MBs for which (new gid) > (old gid) [Move R]
  for (int oldm=ombe; oldm>=ombs; --oldm) {
    int newm  = oldtonew[oldm];
    // only move data if target array on this rank
    if (new_rank_eachmb[newm] != global_variable::my_rank) continue;
    int msrc = oldm - ombs;
    int mdst = newm - new_gids_eachrank[global_variable::my_rank];
    // Only move MBs whose location in View moves R (mdst > msrc)
    if ((mdst - msrc) > 0) {
      auto src = Kokkos::subview(a,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst = Kokkos::subview(a,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst, src);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::CopyFC
//! \brief Copy face-centered variables to new MB index within View for MeshBlocks that
//! stay within this rank

void MeshRefinement::CopyFC(DvceFaceFld4D<Real> &b) {
  int ombs = pmy_mesh->gids_eachrank[global_variable::my_rank];
  int ombe = ombs + pmy_mesh->nmb_eachrank[global_variable::my_rank] - 1;

  // Copy MBs for which (new gid) < (old gid) [Move L]
  // loop over old MBs (note m=mbs cannot be moved)
  for (int oldm=ombs+1; oldm<=ombe; ++oldm) {
    int newm  = oldtonew[oldm];
    int newm1 = oldtonew[oldm-1];
    // only move data if target array on this rank
    if (new_rank_eachmb[newm] != global_variable::my_rank) continue;
    int msrc = oldm - ombs;
    int mdst = newm - new_gids_eachrank[global_variable::my_rank];
    // Only move MBs whose location in View moves L (mdst < msrc)
    // Do not move MBs that have been de-refined (for which new[m] = new[m-1]).
    if ( ((mdst - msrc) < 0) && (newm != newm1) ) {
      auto src1 = Kokkos::subview(b.x1f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst1 = Kokkos::subview(b.x1f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst1, src1);
      auto src2 = Kokkos::subview(b.x2f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst2 = Kokkos::subview(b.x2f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst2, src2);
      auto src3 = Kokkos::subview(b.x3f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst3 = Kokkos::subview(b.x3f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst3, src3);
    }
  }

  // Copy MBs for which (new gid) > (old gid) [Move R]
  for (int oldm=ombe; oldm>=ombs; --oldm) {
    int newm  = oldtonew[oldm];
    // only move data if target array on this rank
    if (new_rank_eachmb[newm] != global_variable::my_rank) continue;
    int msrc = oldm - ombs;
    int mdst = newm - new_gids_eachrank[global_variable::my_rank];
    // Only move MBs whose location in View moves R (mdst > msrc)
    if ((mdst - msrc) > 0) {
      auto src1 = Kokkos::subview(b.x1f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst1 = Kokkos::subview(b.x1f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst1, src1);
      auto src2 = Kokkos::subview(b.x2f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst2 = Kokkos::subview(b.x2f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst2, src2);
      auto src3 = Kokkos::subview(b.x3f,msrc,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      auto dst3 = Kokkos::subview(b.x3f,mdst,Kokkos::ALL,Kokkos::ALL,Kokkos::ALL);
      Kokkos::deep_copy(DevExeSpace(), dst3, src3);
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::CopyForRefinementCC
//! \brief For any MeshBlock m flagged for refinment (refine_flag = 1), copies
//! cell-centered variables in octants of input fine array to the input coarse arrays at
//! the nleaf-index locations that are immediately following (overwriting any data located
//! there).  Only operates on MBs on the same rank.

void MeshRefinement::CopyForRefinementCC(DvceArray5D<Real> &a, DvceArray5D<Real> &ca) {
  auto &indcs = pmy_mesh->mb_indcs;
  auto &ng = indcs.ng;
  int il = indcs.cis - ng, iu = indcs.cie + ng;
  int jl = indcs.cjs,      ju = indcs.cje;
  int kl = indcs.cks,      ku = indcs.cke;
  if (pmy_mesh->multi_d) {
    jl -= ng; ju += ng;
  }
  if (pmy_mesh->three_d) {
    kl -= ng; ku += ng;
  }
  auto &cnx1 = indcs.cnx1, &cnx2 = indcs.cnx2, &cnx3 = indcs.cnx3;

  // Set indices of destination (coarse) array
  std::pair<int,int> idst = std::make_pair(il,iu+1);
  std::pair<int,int> jdst = std::make_pair(jl,ju+1);
  std::pair<int,int> kdst = std::make_pair(kl,ku+1);

  // loop over new MBs on this rank
  int nmbs = new_gids_eachrank[global_variable::my_rank];
  int nmbe = nmbs + new_nmb_eachrank[global_variable::my_rank] - 1;
  for (int newm=nmbs; newm<=nmbe; ++newm) {
    int oldm = newtoold[newm];
    if (refine_flag.h_view(oldm) > 0) {
      // only copy if old and new location of MB on this rank
      if ((new_rank_eachmb[oldtonew[oldm]] == global_variable::my_rank) &&
          (new_rank_eachmb[newm] == global_variable::my_rank)) {
        int msrc = oldtonew[oldm] - nmbs;
        int mdst = newm - nmbs;
        LogicalLocation &lloc = new_lloc_eachmb[newm];
        int ox1 = ((lloc.lx1 & 1) == 1);
        int ox2 = ((lloc.lx2 & 1) == 1);
        int ox3 = ((lloc.lx3 & 1) == 1);
        std::pair<int,int> isrc = std::make_pair((il + ox1*cnx1),(iu+1 + ox1*cnx1));
        std::pair<int,int> jsrc = std::make_pair((jl + ox2*cnx2),(ju+1 + ox2*cnx2));
        std::pair<int,int> ksrc = std::make_pair((kl + ox3*cnx3),(ku+1 + ox3*cnx3));

        // copy data in MBs to be refined to coarse arrays in target MBs
        auto src = Kokkos::subview( a,msrc,Kokkos::ALL,ksrc,jsrc,isrc);
        auto dst = Kokkos::subview(ca,mdst,Kokkos::ALL,kdst,jdst,idst);
        Kokkos::deep_copy(DevExeSpace(), dst, src);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::CopyForRefinementFC
//! \brief Same as CopyForRefinementCC, but for face-centered arrays

void MeshRefinement::CopyForRefinementFC(DvceFaceFld4D<Real> &b,DvceFaceFld4D<Real> &cb) {
  auto &indcs = pmy_mesh->mb_indcs;
  auto &ng = indcs.ng;
  int il = indcs.cis - ng, iu = indcs.cie + ng;
  int jl = indcs.cjs,      ju = indcs.cje;
  int kl = indcs.cks,      ku = indcs.cke;
  if (pmy_mesh->multi_d) {
    jl -= ng; ju += ng;
  }
  if (pmy_mesh->three_d) {
    kl -= ng; ku += ng;
  }
  auto &cnx1 = indcs.cnx1, &cnx2 = indcs.cnx2, &cnx3 = indcs.cnx3;

  // Set indices of destination (coarse) array
  std::pair<int,int> idst  = std::make_pair(il,iu+1);
  std::pair<int,int> idst1 = std::make_pair(il,iu+2);
  std::pair<int,int> jdst  = std::make_pair(jl,ju+1);
  std::pair<int,int> jdst1 = std::make_pair(jl,ju+2);
  std::pair<int,int> kdst  = std::make_pair(kl,ku+1);
  std::pair<int,int> kdst1 = std::make_pair(kl,ku+2);

  // loop over new MBs on this rank
  int nmbs = new_gids_eachrank[global_variable::my_rank];
  int nmbe = nmbs + new_nmb_eachrank[global_variable::my_rank] - 1;
  for (int newm=nmbs; newm<=nmbe; ++newm) {
    int oldm = newtoold[newm];
    if (refine_flag.h_view(oldm) > 0) {
      // only copy if old and new location of MB on this rank
      if ((new_rank_eachmb[oldtonew[oldm]] == global_variable::my_rank) &&
          (new_rank_eachmb[newm] == global_variable::my_rank)) {
        int msrc = oldtonew[oldm] - nmbs;
        int mdst = newm - nmbs;
        LogicalLocation &lloc = new_lloc_eachmb[newm];
        int ox1 = ((lloc.lx1 & 1) == 1);
        int ox2 = ((lloc.lx2 & 1) == 1);
        int ox3 = ((lloc.lx3 & 1) == 1);
        std::pair<int,int> isrc  = std::make_pair((il + ox1*cnx1),(iu+1 + ox1*cnx1  ));
        std::pair<int,int> isrc1 = std::make_pair((il + ox1*cnx1),(iu+1 + ox1*cnx1+1));
        std::pair<int,int> jsrc  = std::make_pair((jl + ox2*cnx2),(ju+1 + ox2*cnx2  ));
        std::pair<int,int> jsrc1 = std::make_pair((jl + ox2*cnx2),(ju+1 + ox2*cnx2+1));
        std::pair<int,int> ksrc  = std::make_pair((kl + ox3*cnx3),(ku+1 + ox3*cnx3  ));
        std::pair<int,int> ksrc1 = std::make_pair((kl + ox3*cnx3),(ku+1 + ox3*cnx3+1));

        // copy data in MBs to be refined to coarse arrays in target MBs
        auto src1 = Kokkos::subview( b.x1f,msrc,ksrc,jsrc,isrc1);
        auto dst1 = Kokkos::subview(cb.x1f,mdst,kdst,jdst,idst1);
        Kokkos::deep_copy(DevExeSpace(), dst1, src1);
        auto src2 = Kokkos::subview( b.x2f,msrc,ksrc,jsrc1,isrc);
        auto dst2 = Kokkos::subview(cb.x2f,mdst,kdst,jdst1,idst);
        Kokkos::deep_copy(DevExeSpace(), dst2, src2);
        auto src3 = Kokkos::subview( b.x3f,msrc,ksrc1,jsrc,isrc);
        auto dst3 = Kokkos::subview(cb.x3f,mdst,kdst1,jdst,idst);
        Kokkos::deep_copy(DevExeSpace(), dst3, src3);
      }
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RefineCC
//! \brief Refines cell-centered variables in input view at any MeshBlock index m that is
//! flagged for refinement to the m-index locations which are immediately following,
//! overwriting any data located there. The data in these locations must already have been
//! copied to another location or sent to another rank via MPI.

void MeshRefinement::RefineCC(DualArray1D<int> &n2o, DvceArray5D<Real> &a,
                              DvceArray5D<Real> &ca, bool is_z4c) {
  int nvar = a.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR
  auto &new_nmb = new_nmb_eachrank[global_variable::my_rank];
  auto &indcs = pmy_mesh->mb_indcs;
  auto &cis = indcs.cis, &cie = indcs.cie;
  auto &cjs = indcs.cjs, &cje = indcs.cje;
  auto &cks = indcs.cks, &cke = indcs.cke;
  auto &nx1 = indcs.nx1;
  auto &nx2 = indcs.nx2;
  auto &nx3 = indcs.nx3;
  auto& prolong_2nd = weights.prolong_2nd;
  auto& prolong_4th = weights.prolong_4th;

  auto &refine_flag_ = refine_flag;
  bool &multi_d = pmy_mesh->multi_d;
  bool &three_d = pmy_mesh->three_d;
  auto &ngids_ = new_gids_eachrank[global_variable::my_rank];
  // 2D axisymmetric (r,z) mode (ADR-0016): the two radial fine cells under a coarse cell
  // have different volumes (V = 1/2(rp^2-rm^2) dphi dz), so the Cartesian +/- slope split
  // of ProlongCC does not conserve the coarse cell's total.  Re-split the radial pair
  // with the volume weights (as ProlongFCSharedX3FaceRZ does for the B_z flux) so
  // refinement is exactly conservative.  Needs the new fine MeshBlocks' radial extents.
  const bool rz_cons = pmy_mesh->rz_d && !is_z4c;
  DualArray1D<Real> new_x1("ref_newx1", rz_cons ? 2*new_nmb : 1);
  if (rz_cons) {
    auto &ms = pmy_mesh->mesh_size;
    for (int m=0; m<new_nmb; ++m) {
      LogicalLocation &ll = new_lloc_eachmb[m+ngids_];
      std::int32_t nmbx1 = pmy_mesh->nmb_rootx1 << (ll.level - pmy_mesh->root_level);
      new_x1.h_view(2*m) = (ll.lx1==0) ? ms.x1min
                                       : LeftEdgeX(ll.lx1, nmbx1, ms.x1min, ms.x1max);
      new_x1.h_view(2*m+1) = (ll.lx1==(nmbx1-1)) ? ms.x1max
                             : LeftEdgeX(ll.lx1+1, nmbx1, ms.x1min, ms.x1max);
    }
    new_x1.template modify<HostMemSpace>();
    new_x1.template sync<DevExeSpace>();
  }
  auto &is = indcs.is;
  // Outer loop over (# of MeshBlocks sent)*(# of variables)
  int nmv = new_nmb*nvar;
  Kokkos::TeamPolicy<> policy(DevExeSpace(), nmv, Kokkos::AUTO);
  Kokkos::parallel_for("SendBuff", policy, KOKKOS_LAMBDA(TeamMember_t tmember) {
    const int m = (tmember.league_rank())/nvar;
    const int v = (tmember.league_rank() - m*nvar);

    if (refine_flag_.d_view(n2o.d_view(m+ngids_)) > 0) {
      const int ni = cie - cis + 1;
      const int nj = cje - cjs + 1;
      const int nk = cke - cks + 1;
      const int nkji = nk*nj*ni;
      const int nji  = nj*ni;

      // Middle loop over k,j,i
      Kokkos::parallel_for(Kokkos::TeamThreadRange<>(tmember, nkji), [&](const int idx) {
        int k = (idx)/nji;
        int j = (idx - k*nji)/ni;
        int i = (idx - k*nji - j*ni) + cis;
        k += cks;
        j += cjs;

        // fine indices refer to target array
        int fi = 2*i - cis;  // correct when cis=is
        int fj = 2*j - cjs;  // correct when cjs=js
        int fk = 2*k - cks;  // correct when cks=ks

        // call inlined prolongation operator for CC variables
        if (!is_z4c) {
          ProlongCC(m,v,k,j,i,fk,fj,fi,multi_d,three_d,ca,a);
          if (rz_cons) {
            Real x1mn = new_x1.d_view(2*m), x1mx = new_x1.d_view(2*m+1);
            Real rm   = LeftEdgeX(fi  -is, nx1, x1mn, x1mx);
            Real rmid = LeftEdgeX(fi+1-is, nx1, x1mn, x1mx);
            Real rp   = LeftEdgeX(fi+2-is, nx1, x1mn, x1mx);
            Real win = (rmid*rmid - rm*rm)/(rp*rp - rm*rm);   // V_in/(V_in+V_out)
            for (int kk=fk; kk<=fk+1; ++kk) {
              Real mean = 0.5*(a(m,v,kk,fj,fi) + a(m,v,kk,fj,fi+1));
              Real d1   = 0.5*(a(m,v,kk,fj,fi+1) - a(m,v,kk,fj,fi));
              a(m,v,kk,fj,fi  ) = mean - 2.0*d1*(1.0 - win);
              a(m,v,kk,fj,fi+1) = mean + 2.0*d1*win;
            }
          }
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
  });

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RefineFC
//! \brief Same as RefineCC, except for face-centered arrays

void MeshRefinement::RefineFC(DualArray1D<int> &n2o, DvceFaceFld4D<Real> &b,
                              DvceFaceFld4D<Real> &cb) {
  auto &new_nmb = new_nmb_eachrank[global_variable::my_rank];;
  auto &indcs = pmy_mesh->mb_indcs;
  auto &is = indcs.is;
  auto &js = indcs.js;
  auto &ks = indcs.ks;
  auto &cis = indcs.cis, &cie = indcs.cie;
  auto &cjs = indcs.cjs, &cje = indcs.cje;
  auto &cks = indcs.cks, &cke = indcs.cke;

  // First prolongate face-centered fields at shared faces betwen fine and coarse cells
  auto &refine_flag_ = refine_flag;
  bool &multi_d = pmy_mesh->multi_d;
  bool &three_d = pmy_mesh->three_d;
  auto &ngids_ = new_gids_eachrank[global_variable::my_rank];

  // Prolongate x1f
  par_for("RefineFC1",DevExeSpace(), 0,(new_nmb-1), cks,cke, cjs,cje, cis,cie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (refine_flag_.d_view(n2o.d_view(m+ngids_)) > 0) {
      // fine indices refer to target array
      int fi = (i - cis)*2 + is;                   // fine i
      int fj = (multi_d)? ((j - cjs)*2 + js) : j;  // fine j
      int fk = (three_d)? ((k - cks)*2 + ks) : k;  // fine k
      ProlongFCSharedX1Face(m,k,j,i,fk,fj,fi,multi_d,three_d,cb.x1f,b.x1f);
    }
  });

  // Prolongate x2f
  par_for("RefineFC2",DevExeSpace(), 0,(new_nmb-1), cks,cke, cjs,cje+1, cis,cie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (refine_flag_.d_view(n2o.d_view(m+ngids_)) > 0) {
      // fine indices refer to target array
      int fi = (i - cis)*2 + is;                   // fine i
      int fj = (multi_d)? ((j - cjs)*2 + js) : j;  // fine j
      int fk = (three_d)? ((k - cks)*2 + ks) : k;  // fine k
      ProlongFCSharedX2Face(m,k,j,i,fk,fj,fi,three_d,cb.x2f,b.x2f);
    }
  });

  // Second prolongate face-centered fields at internal faces of fine cells using
  // divergence-preserving operator of Toth & Roe (2002).  It needs the fine cell widths
  // (aspect-ratio terms, #374) and, in cylindrical geometry where the construction is
  // carried out on the magnetic fluxes (Balsara JCP 174, 614 (2001); see
  // ProlongFCInternal), the inner/mid/outer fine radial face radii.  Both are derived
  // here from the *new* MeshBlock LogicalLocations (the new mb_size is not yet installed
  // -- it is set only after all RefineCC/RefineFC calls complete).
  auto csys = pmy_mesh->pmb_pack->pcoord->coord_system;
  auto &nx1 = indcs.nx1;
  DualArray1D<RegionSize> new_size("ref_newsize", new_nmb);
  {
    auto &ms = pmy_mesh->mesh_size;
    for (int m=0; m<new_nmb; ++m) {
      LogicalLocation &ll = new_lloc_eachmb[m+ngids_];
      std::int32_t nmbx1 = pmy_mesh->nmb_rootx1 << (ll.level - pmy_mesh->root_level);
      Real x1mn = (ll.lx1==0) ? ms.x1min : LeftEdgeX(ll.lx1, nmbx1, ms.x1min, ms.x1max);
      Real x1mx = (ll.lx1==(nmbx1-1)) ? ms.x1max
                                      : LeftEdgeX(ll.lx1+1, nmbx1, ms.x1min, ms.x1max);
      // an unrefined direction spans the whole domain (as mb_size)
      Real x2mn = ms.x2min, x2mx = ms.x2max;
      if (pmy_mesh->multi_d) {
        std::int32_t nmbx2 = pmy_mesh->nmb_rootx2 << (ll.level - pmy_mesh->root_level);
        x2mn = (ll.lx2==0) ? ms.x2min : LeftEdgeX(ll.lx2, nmbx2, ms.x2min, ms.x2max);
        x2mx = (ll.lx2==(nmbx2-1)) ? ms.x2max
                                   : LeftEdgeX(ll.lx2+1, nmbx2, ms.x2min, ms.x2max);
      }
      Real x3mn = ms.x3min, x3mx = ms.x3max;
      if (pmy_mesh->three_d) {
        std::int32_t nmbx3 = pmy_mesh->nmb_rootx3 << (ll.level - pmy_mesh->root_level);
        x3mn = (ll.lx3==0) ? ms.x3min : LeftEdgeX(ll.lx3, nmbx3, ms.x3min, ms.x3max);
        x3mx = (ll.lx3==(nmbx3-1)) ? ms.x3max
                                   : LeftEdgeX(ll.lx3+1, nmbx3, ms.x3min, ms.x3max);
      }
      new_size.h_view(m).x1min = x1mn;
      new_size.h_view(m).x1max = x1mx;
      new_size.h_view(m).dx1 = (x1mx - x1mn)/static_cast<Real>(nx1);
      new_size.h_view(m).dx2 = (x2mx - x2mn)/static_cast<Real>(indcs.nx2);
      new_size.h_view(m).dx3 = (x3mx - x3mn)/static_cast<Real>(indcs.nx3);
    }
    new_size.template modify<HostMemSpace>();
    new_size.template sync<DevExeSpace>();
  }
  const bool rz_d = pmy_mesh->rz_d;

  // Prolongate x3f.  In the (r,z) mode the two fine x3-faces under a coarse face are
  // annuli of different area, so use the flux-conservative operator (ADR-0016, #247).
  par_for("RefineFC3",DevExeSpace(), 0,(new_nmb-1), cks,cke+1, cjs,cje, cis,cie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (refine_flag_.d_view(n2o.d_view(m+ngids_)) > 0) {
      // fine indices refer to target array
      int fi = (i - cis)*2 + is;                   // fine i
      int fj = (multi_d)? ((j - cjs)*2 + js) : j;  // fine j
      int fk = (three_d)? ((k - cks)*2 + ks) : k;  // fine k
      if (rz_d) {
        Real x1mn = new_size.d_view(m).x1min;
        Real x1mx = new_size.d_view(m).x1max;
        Real rm   = LeftEdgeX(fi  -is, nx1, x1mn, x1mx);
        Real rmid = LeftEdgeX(fi+1-is, nx1, x1mn, x1mx);
        Real rp   = LeftEdgeX(fi+2-is, nx1, x1mn, x1mx);
        Real ain  = 0.5*(rmid*rmid - rm*rm);
        Real aout = 0.5*(rp*rp - rmid*rmid);
        ProlongFCSharedX3FaceRZ(m,k,j,i,fk,fj,fi,ain/(ain + aout),cb.x3f,b.x3f);
      } else {
        ProlongFCSharedX3Face(m,k,j,i,fk,fj,fi,multi_d,cb.x3f,b.x3f);
      }
    }
  });

  // Then prolongate the internal faces (the new_size geometry above is shared).
  bool &one_d = pmy_mesh->one_d;
  par_for("RefineFC-int",DevExeSpace(), 0,(new_nmb-1), cks,cke, cjs,cje, cis,cie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (refine_flag_.d_view(n2o.d_view(m+ngids_)) > 0) {
      // fine indices refer to target array
      int fi = (i - cis)*2 + is;   // fine i
      int fj = (j - cjs)*2 + js;   // fine j
      int fk = (k - cks)*2 + ks;   // fine k

      if (one_d) {
        if (csys == CoordSystem::cartesian) {
          // In 1D, interior face field is trivial
          b.x1f(m,fk,fj,fi+1) = 0.5*(b.x1f(m,fk,fj,fi) + b.x1f(m,fk,fj,fi+2));
        } else {
          // 1D cylindrical: divide the radial-flux (r*B_r) average by the mid radius so
          // r*B_r stays constant (div-free) across the refinement.
          Real x1mn = new_size.d_view(m).x1min;
          Real x1mx = new_size.d_view(m).x1max;
          Real rm   = LeftEdgeX(fi  -is, nx1, x1mn, x1mx);
          Real rmid = LeftEdgeX(fi+1-is, nx1, x1mn, x1mx);
          Real rp   = LeftEdgeX(fi+2-is, nx1, x1mn, x1mx);
          b.x1f(m,fk,fj,fi+1) =
              0.5*(rm*b.x1f(m,fk,fj,fi) + rp*b.x1f(m,fk,fj,fi+2))/rmid;
        }
      } else {
        // multi-D: divergence-preserving prolongation of the internal faces
        ProlongFCInternalCell(m, fk, fj, fi, is, nx1, three_d, rz_d, csys,
                              new_size.d_view(m), b);
      }
    }
  });

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::SyncSharedFacesOfNewBlocks()
//! \brief Make the two same-level copies of every block-boundary face of a newly refined
//! MeshBlock identical, then rebuild the internal faces next to it (issue #363).
//!
//! RefineFC fills the boundary faces of a new fine block C from the coarse data of its
//! parent (ProlongFCShared*Face: the coarse face value plus a min-mod slope).  If C has a
//! face neighbour N at the SAME level that already existed before this regrid, N holds
//! its own fine values of the same faces, evolved by CT.  The two copies carry the same
//! total flux per coarse face (N's fine faces sum to the parent's coarse face: the EMF
//! flux correction at the old fine/coarse boundary keeps them equal) but split it
//! differently.  Same-level CT then adds the same averaged EMF to both copies
//! (flux_correct_fc.cpp), so the difference never decays: the ghost cells across the face
//! see div(B) = (difference)/dx, and the two blocks compute different Riemann fluxes of
//! the conserved variables on one face, which same-level flux correction does not
//! reconcile (mass is not conserved).
//!
//! Fix: C takes N's copy of the shared faces (the evolved fine solution, not an
//! interpolation), sent over MPI when N is on another rank, and the internal faces of
//! C's coarse cells along that face are rebuilt with the same divergence-preserving
//! operator RefineFC uses (ProlongFCInternalCell).  The copied values of the fine faces
//! of each coarse face get one common shift that keeps the flux the prolongation gave
//! them (the parent's coarse-face flux), so the rebuilt fine cells are div-free even if
//! the neighbour's fine faces do not sum to the parent's face (a mesh or restart that
//! broke that match); with the match the shift is round-off.  The shift and the number
//! of faces taken are reported at the end of the run (Driver::Finalize).  If both
//! blocks are new and have different parents, both copies are
//! interpolations; the block with the lower gid keeps its copy.  Siblings (same parent)
//! already hold identical copies (both are prolonged from the same coarse data) and are
//! skipped.  A de-refined block is not touched: restriction gives the area-weighted sum
//! of the old fine faces, which equals the neighbour's face to round-off.
//!
//! #375 (three or more levels): one regrid can create a level-L block X (parent P at
//! level L-1) next to a level-(L+1) block F (parent Q at level L, the old neighbour of P;
//! F must be new, as the 2:1 rule forbids level L+1 next to P).  X's faces on that face
//! are interpolated from P; F's fine faces sum exactly to Q's evolved level-L faces.  The
//! two disagree, the fine/coarse ghost cells are not div-free, and a later
//! de-refinement of F's family joins the copies inside one block (active div(B) ~2e-3).
//! Fix: X takes the restriction (area-weighted, as RestrictFC) of F's faces, i.e. Q's
//! faces, with the same per-coarse-face flux-matching shift (round-off: Q's faces sum to
//! P's face by the EMF flux correction) and the same rebuild of the internal faces.  A
//! new block next to a coarser block needs nothing: its faces are a conservative
//! prolongation of P's faces, which match the coarser neighbour.

void MeshRefinement::SyncSharedFacesOfNewBlocks(DvceFaceFld4D<Real> &b) {
  Mesh *pm = pmy_mesh;
  if (pm->one_d) {return;}   // one value per face in 1D: prolongation copies it exactly
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pm->nmb_thisrank;
  const int gids = pm->gids_eachrank[global_variable::my_rank];
  const int my_rank = global_variable::my_rank;
  const bool multi_d = pm->multi_d, three_d = pm->three_d, rz_d = pm->rz_d;

  // which new MeshBlocks were created by refinement in this regrid (newtoold still holds
  // the map new gid -> old gid; refine_flag the old flags)
  auto created = [&](int gid) -> bool {
    return refine_flag.h_view(newtoold[gid]) > 0;
  };
  auto siblings = [&](int ga, int gb) -> bool {
    const LogicalLocation &a = pm->lloc_eachmb[ga], &c = pm->lloc_eachmb[gb];
    return (a.level == c.level) && ((a.lx1 >> 1) == (c.lx1 >> 1)) &&
           ((a.lx2 >> 1) == (c.lx2 >> 1)) && ((a.lx3 >> 1) == (c.lx3 >> 1));
  };
  // block ga must take block gb's copy of their shared faces
  auto takes = [&](int ga, int gb) -> bool {
    if (!created(ga) || siblings(ga, gb)) {return false;}
    return (!created(gb) || ga > gb);
  };

  // the 6 faces, f = 2*dir + (side>0), and the neighbour index of the same-level slot
  const int fnidx[6] = {NeighborIndex(-1,0,0,0,0), NeighborIndex(1,0,0,0,0),
                        NeighborIndex(0,-1,0,0,0), NeighborIndex(0,1,0,0,0),
                        NeighborIndex(0,0,-1,0,0), NeighborIndex(0,0,1,0,0)};
  const bool factive[6] = {true, true, multi_d, multi_d, three_d, three_d};
  // number of face values on a face normal to x1, x2, x3 (inactive directions have nx=1)
  const int nface[3] = {nx2*nx3, nx1*nx3, nx1*nx2};
  const int nmax = std::max(nface[0], std::max(nface[1], nface[2]));

  struct FaceXfer { int lid, face, rank, plid; };  // plid = partner's local id
  std::vector<FaceXfer> sends, recvs;
  // #375: a new block X with a FINER face neighbour F (necessarily new as well: the 2:1
  // rule forbids a level-(L+1) block next to X's level-(L-1) parent) takes the
  // restriction of F's faces.  F's fine faces sum exactly to the faces of F's parent Q,
  // the evolved level-L solution; X's own copy is an interpolation of the level-(L-1)
  // parent P.  sub = o1 + 2*o2 is the quarter (half in 2D) of X's face that F covers.
  struct FineXfer { int lid, face, rank, plid, sub; };
  std::vector<FineXfer> fsends, frecvs;
  auto &nghbr = pm->pmb_pack->pmb->nghbr;
  // transverse directions of a face normal to dir, and whether each is refined
  const int tdir[3][2] = {{1, 2}, {0, 2}, {0, 1}
  };
  const bool dact[3] = {true, multi_d, three_d};
  // quarter (half in 2D) of the coarser neighbour's face that block gid covers
  auto subface = [&](int gid, int dir) -> int {
    const LogicalLocation &l = pm->lloc_eachmb[gid];
    const std::int32_t lx[3] = {l.lx1, l.lx2, l.lx3};
    const int t1 = tdir[dir][0], t2 = tdir[dir][1];
    const int o1 = dact[t1] ? static_cast<int>(lx[t1] & 1) : 0;
    const int o2 = dact[t2] ? static_cast<int>(lx[t2] & 1) : 0;
    return o1 + 2*o2;
  };
  for (int m=0; m<nmb; ++m) {
    const int gid = gids + m;
    const int lev = pm->lloc_eachmb[gid].level;
    for (int f=0; f<6; ++f) {
      if (!factive[f]) {continue;}
      const NeighborBlock &nb = nghbr.h_view(m, fnidx[f]);
      if (nb.gid >= 0 && nb.lev == lev) {
        const int plid = nb.gid - pm->gids_eachrank[nb.rank];
        if (takes(gid, nb.gid)) {recvs.push_back({m, f, nb.rank, plid});}
        if (takes(nb.gid, gid)) {sends.push_back({m, f, nb.rank, plid});}
      }
      // finer (receiver side) or coarser (sender side) neighbours sit in the 4 sub-slots
      for (int s=0; s<4; ++s) {
        const NeighborBlock &nf = nghbr.h_view(m, fnidx[f] + s);
        if (nf.gid < 0) {continue;}
        const int plid = nf.gid - pm->gids_eachrank[nf.rank];
        if (nf.lev == lev + 1 && created(gid)) {
          frecvs.push_back({m, f, nf.rank, plid, subface(nf.gid, f/2)});
        } else if (nf.lev == lev - 1 && created(nf.gid)) {
          fsends.push_back({m, f, nf.rank, plid, subface(gid, f/2)});
        }
      }
    }
  }
  const int nsend = static_cast<int>(sends.size());
  const int nrecv = static_cast<int>(recvs.size());
  const int nfsend = static_cast<int>(fsends.size());
  const int nfrecv = static_cast<int>(frecvs.size());
  if (nsend == 0 && nrecv == 0 && nfsend == 0 && nfrecv == 0) {return;}

  // rows of the unpack: the same-level faces, then one row per (block, face) taken from
  // finer neighbours (2 or 4 of them fill one row)
  std::vector<std::pair<int,int>> frows;   // (lid, face)
  std::vector<int> frow_of(nfrecv);
  for (int n=0; n<nfrecv; ++n) {
    int r = -1;
    for (int q=0; q<static_cast<int>(frows.size()); ++q) {
      if (frows[q].first == frecvs[n].lid && frows[q].second == frecvs[n].face) {r = q;}
    }
    if (r < 0) {
      r = static_cast<int>(frows.size());
      frows.push_back({frecvs[n].lid, frecvs[n].face});
    }
    frow_of[n] = r;
  }
  const int nfrow = static_cast<int>(frows.size());
  const int nrow = nrecv + nfrow;
  {
    // a face of X with a finer neighbour is covered by 2 (2D, (r,z)) or 4 (3D) of them
    const int nsub = (multi_d && three_d) ? 4 : 2;
    std::vector<int> cnt(nfrow, 0);
    for (int n=0; n<nfrecv; ++n) {cnt[frow_of[n]]++;}
    for (int q=0; q<nfrow; ++q) {
      if (cnt[q] != nsub) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "a block face has " << cnt[q] << " finer neighbours, "
                  << "expected " << nsub << " (#375)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
  }

  // device copies of the lists: {lid, face}; rows of the unpack and of the fine scatter
  DualArray2D<int> slist("sync_slist", std::max(nsend,1), 2);
  DualArray2D<int> rlist("sync_rlist", std::max(nrow,1), 2);
  DualArray2D<int> fslist("sync_fslist", std::max(nfsend,1), 2);
  DualArray2D<int> frlist("sync_frlist", std::max(nfrecv,1), 2);   // {row, sub}
  for (int n=0; n<nsend; ++n) {
    slist.h_view(n,0) = sends[n].lid;
    slist.h_view(n,1) = sends[n].face;
  }
  for (int n=0; n<nrecv; ++n) {
    rlist.h_view(n,0) = recvs[n].lid;
    rlist.h_view(n,1) = recvs[n].face;
  }
  for (int q=0; q<nfrow; ++q) {
    rlist.h_view(nrecv+q,0) = frows[q].first;
    rlist.h_view(nrecv+q,1) = frows[q].second;
  }
  for (int n=0; n<nfsend; ++n) {
    fslist.h_view(n,0) = fsends[n].lid;
    fslist.h_view(n,1) = fsends[n].face;
  }
  for (int n=0; n<nfrecv; ++n) {
    frlist.h_view(n,0) = nrecv + frow_of[n];
    frlist.h_view(n,1) = frecvs[n].sub;
  }
  slist.template modify<HostMemSpace>(); slist.template sync<DevExeSpace>();
  rlist.template modify<HostMemSpace>(); rlist.template sync<DevExeSpace>();
  fslist.template modify<HostMemSpace>(); fslist.template sync<DevExeSpace>();
  frlist.template modify<HostMemSpace>(); frlist.template sync<DevExeSpace>();

  // Index (k,j,i) of value n on face f.  Faces normal to x1 store x1f at i = is (inner)
  // or ie+1 (outer), ordered (k,j); likewise for x2 and x3.  Both blocks are at the same
  // level and aligned, so value n of the sender's face f is value n of the receiver's
  // opposite face.
  DvceArray1D<Real> sbuf("sync_sbuf", std::max(nsend,1)*nmax);
  DvceArray1D<Real> rbuf("sync_rbuf", std::max(nrow,1)*nmax);
  auto &bx1f = b.x1f, &bx2f = b.x2f, &bx3f = b.x3f;
  if (nsend > 0) {
    auto sl = slist.d_view;
    par_for("sync_pack", DevExeSpace(), 0, nsend-1, 0, nmax-1,
    KOKKOS_LAMBDA(const int n, const int v) {
      const int m = sl(n,0), f = sl(n,1), dir = f/2;
      const bool outer = (f % 2) == 1;
      if (dir == 0) {
        if (v >= nx2*nx3) {return;}
        const int k = ks + v/nx2, j = js + v%nx2;
        sbuf(n*nmax + v) = bx1f(m, k, j, outer ? ie+1 : is);
      } else if (dir == 1) {
        if (v >= nx1*nx3) {return;}
        const int k = ks + v/nx1, i = is + v%nx1;
        sbuf(n*nmax + v) = bx2f(m, k, outer ? je+1 : js, i);
      } else {
        if (v >= nx1*nx2) {return;}
        const int j = js + v/nx1, i = is + v%nx1;
        sbuf(n*nmax + v) = bx3f(m, outer ? ke+1 : ks, j, i);
      }
    });
    Kokkos::fence();
  }

  // #375 fine side: restrict the face toward the coarser new neighbour, flux-weighted
  // as RestrictFC (face areas; they differ between the fine faces of one coarse face only
  // for B_z in (r,z)).  Compact layout: coarse transverse index c2*cn_t1 + c1.
  auto &mbsz = pm->pmb_pack->pmb->mb_size;
  // number of coarse faces along the transverse directions of a face normal to dir
  const int cnt1d[3] = {multi_d ? nx2/2 : 1, nx1/2, nx1/2};
  const int cnt2d[3] = {three_d ? nx3/2 : 1, three_d ? nx3/2 : 1, multi_d ? nx2/2 : 1};
  const int ntf1[3] = {multi_d ? 2 : 1, 2, 2};
  const int ntf2[3] = {three_d ? 2 : 1, three_d ? 2 : 1, multi_d ? 2 : 1};
  const int cmaxf = std::max(cnt1d[0]*cnt2d[0],
                             std::max(cnt1d[1]*cnt2d[1], cnt1d[2]*cnt2d[2]));
  DvceArray1D<Real> fsbuf("sync_fsbuf", std::max(nfsend,1)*cmaxf);
  DvceArray1D<Real> frbuf("sync_frbuf", std::max(nfrecv,1)*cmaxf);
  if (nfsend > 0) {
    auto fsl = fslist.d_view;
    par_for("sync_fpack", DevExeSpace(), 0, nfsend-1, 0, cmaxf-1,
    KOKKOS_LAMBDA(const int n, const int c) {
      const int m = fsl(n,0), f = fsl(n,1), dir = f/2;
      const bool outer = (f % 2) == 1;
      const int c1n = (dir == 0) ? cnt1d[0] : ((dir == 1) ? cnt1d[1] : cnt1d[2]);
      const int c2n = (dir == 0) ? cnt2d[0] : ((dir == 1) ? cnt2d[1] : cnt2d[2]);
      const int n1 = (dir == 0) ? ntf1[0] : ((dir == 1) ? ntf1[1] : ntf1[2]);
      const int n2 = (dir == 0) ? ntf2[0] : ((dir == 1) ? ntf2[1] : ntf2[2]);
      if (c >= c1n*c2n) {return;}
      const int c2 = c/c1n, c1 = c - c2*c1n;
      Real wsum = 0.0, flux = 0.0;
      for (int t2=0; t2<n2; ++t2) {
        for (int t1=0; t1<n1; ++t1) {
          const int a1 = n1*c1 + t1, a2 = n2*c2 + t2;
          Real w = 1.0, bv;
          if (dir == 0) {
            bv = bx1f(m, ks+a2, js+a1, outer ? ie+1 : is);
          } else if (dir == 1) {
            bv = bx2f(m, ks+a2, outer ? je+1 : js, is+a1);
          } else {
            bv = bx3f(m, outer ? ke+1 : ks, js+a2, is+a1);
            if (rz_d) {
              const Real r0 = mbsz.d_view(m).x1min, r1 = mbsz.d_view(m).x1max;
              const Real rm = LeftEdgeX(a1, nx1, r0, r1);
              const Real rp = LeftEdgeX(a1+1, nx1, r0, r1);
              w = 0.5*(rp*rp - rm*rm);
            }
          }
          wsum += w;
          flux += w*bv;
        }
      }
      fsbuf(n*cmaxf + c) = flux/wsum;
    });
    Kokkos::fence();
  }

  // same-rank pairs: copy buffer to buffer; other ranks: MPI (device pointers, as the
  // load-balancing transfer in load_balance.cpp).  Tag = receiver's face and local id;
  // for the faces from finer neighbours 6 + 4*face + sub (at most 29 < 2^6, the buffer-id
  // bits of athena.hpp).
  for (int r=0; r<nrecv; ++r) {
    if (recvs[r].rank != my_rank) {continue;}
    int s = -1;
    for (int n=0; n<nsend; ++n) {
      if (sends[n].lid == recvs[r].plid && sends[n].plid == recvs[r].lid &&
          sends[n].face == (recvs[r].face ^ 1) && sends[n].rank == my_rank) {
        s = n;
        break;
      }
    }
    if (s < 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "no same-rank sender for a shared face (#363)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    Kokkos::deep_copy(Kokkos::subview(rbuf, std::make_pair(r*nmax, (r+1)*nmax)),
                      Kokkos::subview(sbuf, std::make_pair(s*nmax, (s+1)*nmax)));
  }
  for (int r=0; r<nfrecv; ++r) {
    if (frecvs[r].rank != my_rank) {continue;}
    int s = -1;
    for (int n=0; n<nfsend; ++n) {
      if (fsends[n].lid == frecvs[r].plid && fsends[n].plid == frecvs[r].lid &&
          fsends[n].face == (frecvs[r].face ^ 1) && fsends[n].sub == frecvs[r].sub &&
          fsends[n].rank == my_rank) {
        s = n;
        break;
      }
    }
    if (s < 0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "no same-rank finer sender for a block face (#375)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    Kokkos::deep_copy(Kokkos::subview(frbuf, std::make_pair(r*cmaxf, (r+1)*cmaxf)),
                      Kokkos::subview(fsbuf, std::make_pair(s*cmaxf, (s+1)*cmaxf)));
  }
#if MPI_PARALLEL_ENABLED
  std::vector<MPI_Request> req;
  bool no_errors = true;
  for (int r=0; r<nrecv; ++r) {
    if (recvs[r].rank == my_rank) {continue;}
    const int cnt = nface[recvs[r].face/2];
    const int tag = (recvs[r].face << NUM_BITS_LID) | recvs[r].lid;
    req.push_back(MPI_REQUEST_NULL);
    if (MPI_Irecv(rbuf.data() + r*nmax, cnt, MPI_ATHENA_REAL, recvs[r].rank, tag,
                  amr_comm, &req.back()) != MPI_SUCCESS) {no_errors = false;}
  }
  for (int r=0; r<nfrecv; ++r) {
    if (frecvs[r].rank == my_rank) {continue;}
    const int dir = frecvs[r].face/2;
    const int cnt = cnt1d[dir]*cnt2d[dir];
    const int tag = ((6 + 4*frecvs[r].face + frecvs[r].sub) << NUM_BITS_LID)
                    | frecvs[r].lid;
    req.push_back(MPI_REQUEST_NULL);
    if (MPI_Irecv(frbuf.data() + r*cmaxf, cnt, MPI_ATHENA_REAL, frecvs[r].rank, tag,
                  amr_comm, &req.back()) != MPI_SUCCESS) {no_errors = false;}
  }
  for (int n=0; n<nsend; ++n) {
    if (sends[n].rank == my_rank) {continue;}
    const int cnt = nface[sends[n].face/2];
    const int tag = ((sends[n].face ^ 1) << NUM_BITS_LID) | sends[n].plid;
    req.push_back(MPI_REQUEST_NULL);
    if (MPI_Isend(sbuf.data() + n*nmax, cnt, MPI_ATHENA_REAL, sends[n].rank, tag,
                  amr_comm, &req.back()) != MPI_SUCCESS) {no_errors = false;}
  }
  for (int n=0; n<nfsend; ++n) {
    if (fsends[n].rank == my_rank) {continue;}
    const int dir = fsends[n].face/2;
    const int cnt = cnt1d[dir]*cnt2d[dir];
    const int tag = ((6 + 4*(fsends[n].face ^ 1) + fsends[n].sub) << NUM_BITS_LID)
                    | fsends[n].plid;
    req.push_back(MPI_REQUEST_NULL);
    if (MPI_Isend(fsbuf.data() + n*cmaxf, cnt, MPI_ATHENA_REAL, fsends[n].rank, tag,
                  amr_comm, &req.back()) != MPI_SUCCESS) {no_errors = false;}
  }
  if (!req.empty() && MPI_Waitall(static_cast<int>(req.size()), req.data(),
                                  MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
    no_errors = false;
  }
  if (!no_errors) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "MPI error in the shared-face exchange of new MeshBlocks (#363/#375)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
#endif
  if (nrow == 0) {return;}

  // scatter the restricted faces of the finer neighbours into their rows, at the
  // receiver's face index of the quarter (half) each covers
  auto rl = rlist.d_view;
  if (nfrecv > 0) {
    auto frl = frlist.d_view;
    par_for("sync_fscatter", DevExeSpace(), 0, nfrecv-1, 0, cmaxf-1,
    KOKKOS_LAMBDA(const int n, const int c) {
      const int r = frl(n,0), sub = frl(n,1);
      const int dir = rl(r,1)/2;
      const int c1n = (dir == 0) ? cnt1d[0] : ((dir == 1) ? cnt1d[1] : cnt1d[2]);
      const int c2n = (dir == 0) ? cnt2d[0] : ((dir == 1) ? cnt2d[1] : cnt2d[2]);
      if (c >= c1n*c2n) {return;}
      const int c2 = c/c1n, c1 = c - c2*c1n;
      const int a1 = (sub & 1)*c1n + c1, a2 = (sub >> 1)*c2n + c2;
      const int nt1 = (dir == 0) ? nx2 : nx1;
      rbuf(r*nmax + a2*nt1 + a1) = frbuf(n*cmaxf + c);
    });
    Kokkos::fence();
  }

  // Unpack into the receiving faces, one coarse face (2 fine faces in 2D, 4 in 3D) at a
  // time.  The neighbour's values are shifted by one constant so the fine faces keep the
  // magnetic flux the prolongation gave them (= the parent's coarse-face flux): the
  // coarse cells of the new block then stay exactly div-free even if the neighbour's
  // fine faces did not sum to the parent's face (a mesh or restart that broke the
  // fine/coarse flux match).  With the match the shift is round-off and the two copies
  // are identical to round-off.  Weights are the face areas; they differ between the
  // fine faces of one coarse face only for B_z in (r,z) (annuli).
  const int cn1 = (nx1 > 1) ? nx1/2 : 1, cn2 = multi_d ? nx2/2 : 1;
  const int cn3 = three_d ? nx3/2 : 1;
  const int cmax = std::max(cn2*cn3, std::max(cn1*cn3, cn1*cn2));
  Real dflux = 0.0, dfluxf = 0.0;   // largest |shift| (field units): same level, finer
  Kokkos::parallel_reduce("sync_unpack", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                          nrow*cmax),
  KOKKOS_LAMBDA(const int idx, Real &lmax, Real &lmaxf) {
    const int n = idx/cmax, c = idx - n*cmax;
    const int m = rl(n,0), f = rl(n,1), dir = f/2;
    const bool outer = (f % 2) == 1;
    // the (up to) 4 fine faces of coarse face c: transverse offsets (t1,t2)
    const int nt1 = (dir == 0) ? (multi_d ? 2 : 1) : 2;
    const int nt2 = (dir == 2) ? (multi_d ? 2 : 1) : (three_d ? 2 : 1);
    const int cnt1 = (dir == 0) ? cn2 : cn1;
    if (c >= cnt1*((dir == 2) ? cn2 : cn3)) {return;}
    const int c2 = c/cnt1, c1 = c - c2*cnt1;
    Real wsum = 0.0, fold = 0.0, fnew = 0.0;
    for (int t2=0; t2<nt2; ++t2) {
      for (int t1=0; t1<nt1; ++t1) {
        const int a1 = 2*c1 + t1, a2 = 2*c2 + t2;   // fine transverse offsets
        Real w = 1.0, bo, bn;
        if (dir == 0) {
          bo = bx1f(m, ks+a2, js+a1, outer ? ie+1 : is);
          bn = rbuf(n*nmax + a2*nx2 + a1);
        } else if (dir == 1) {
          bo = bx2f(m, ks+a2, outer ? je+1 : js, is+a1);
          bn = rbuf(n*nmax + a2*nx1 + a1);
        } else {
          bo = bx3f(m, outer ? ke+1 : ks, js+a2, is+a1);
          bn = rbuf(n*nmax + a2*nx1 + a1);
          if (rz_d) {
            const Real r0 = mbsz.d_view(m).x1min, r1 = mbsz.d_view(m).x1max;
            const Real rm = LeftEdgeX(a1, nx1, r0, r1);
            const Real rp = LeftEdgeX(a1+1, nx1, r0, r1);
            w = 0.5*(rp*rp - rm*rm);
          }
        }
        wsum += w;
        fold += w*bo;
        fnew += w*bn;
      }
    }
    const Real shift = (fold - fnew)/wsum;
    if (n < nrecv) {
      lmax = fmax(lmax, fabs(shift));
    } else {
      lmaxf = fmax(lmaxf, fabs(shift));
    }
    for (int t2=0; t2<nt2; ++t2) {
      for (int t1=0; t1<nt1; ++t1) {
        const int a1 = 2*c1 + t1, a2 = 2*c2 + t2;
        if (dir == 0) {
          bx1f(m, ks+a2, js+a1, outer ? ie+1 : is) = rbuf(n*nmax + a2*nx2 + a1) + shift;
        } else if (dir == 1) {
          bx2f(m, ks+a2, outer ? je+1 : js, is+a1) = rbuf(n*nmax + a2*nx1 + a1) + shift;
        } else {
          bx3f(m, outer ? ke+1 : ks, js+a2, is+a1) = rbuf(n*nmax + a2*nx1 + a1) + shift;
        }
      }
    }
  }, Kokkos::Max<Real>(dflux), Kokkos::Max<Real>(dfluxf));
  nface_synced += nrecv;
  for (int r=0; r<nrecv; ++r) {
    if (recvs[r].rank != my_rank) {++nface_synced_mpi;}
  }
  face_sync_maxshift = std::max(face_sync_maxshift, dflux);
  nface_fine_synced += nfrow;
  for (int r=0; r<nfrecv; ++r) {
    if (frecvs[r].rank != my_rank) {++nface_fine_synced_mpi;}
  }
  face_fine_maxshift = std::max(face_fine_maxshift, dfluxf);
  DualArray1D<int> fmask("sync_fmask", nmb);
  for (int m=0; m<nmb; ++m) {fmask.h_view(m) = 0;}
  for (int r=0; r<nrow; ++r) {
    fmask.h_view(rlist.h_view(r,0)) |= (1 << rlist.h_view(r,1));
  }
  fmask.template modify<HostMemSpace>(); fmask.template sync<DevExeSpace>();

  // rebuild the internal faces of every coarse cell that touches a taken face (a corner
  // cell touching two is rebuilt once, from all its new outer faces)
  auto &cis = indcs.cis, &cie = indcs.cie, &cjs = indcs.cjs, &cje = indcs.cje;
  auto &cks = indcs.cks, &cke = indcs.cke;
  auto csys = pm->pmb_pack->pcoord->coord_system;
  auto &mbsize = pm->pmb_pack->pmb->mb_size;
  auto fm = fmask.d_view;
  par_for("sync_internal", DevExeSpace(), 0, nmb-1, cks, cke, cjs, cje, cis, cie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int mask = fm(m);
    if (mask == 0) {return;}
    const bool touch = ((mask & 1) && i == cis) || ((mask & 2) && i == cie) ||
                       ((mask & 4) && j == cjs) || ((mask & 8) && j == cje) ||
                       ((mask & 16) && k == cks) || ((mask & 32) && k == cke);
    if (!touch) {return;}
    const int fi = (i - cis)*2 + is;
    const int fj = (multi_d) ? ((j - cjs)*2 + js) : js;
    const int fk = (three_d) ? ((k - cks)*2 + ks) : ks;
    ProlongFCInternalCell(m, fk, fj, fi, is, nx1, three_d, rz_d, csys,
                          mbsize.d_view(m), b);
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictCC
//!  \brief Restricts cell-centered variables to coarse mesh

void MeshRefinement::RestrictCC(DvceArray5D<Real> &u, DvceArray5D<Real> &cu,
    bool is_z4c) {
  int nmb  = u.extent_int(0);  // TODO(@user): 1st index from L of in array must be NMB
  int nvar = u.extent_int(1);  // TODO(@user): 2nd index from L of in array must be NVAR

  auto &indcs = pmy_mesh->mb_indcs;
  auto &cis = indcs.cis, &cie = indcs.cie;
  auto &cjs = indcs.cjs, &cje = indcs.cje;
  auto &cks = indcs.cks, &cke = indcs.cke;
  auto &nx1 = indcs.nx1;
  auto &nx2 = indcs.nx2;
  auto &nx3 = indcs.nx3;
  auto& restrict_2nd = weights.restrict_2nd;
  auto& restrict_4th = weights.restrict_4th;
  auto& restrict_4th_edge = weights.restrict_4th_edge;
  // restrict in 1D
  if (pmy_mesh->one_d) {
    par_for("restrictCC-1D",DevExeSpace(), 0,nmb-1, 0,nvar-1, cis,cie,
    KOKKOS_LAMBDA(const int m, const int n, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      cu(m,n,cks,cjs,i) = 0.5*(u(m,n,cks,cjs,finei) + u(m,n,cks,cjs,finei+1));
    });
  // restrict in the 2D axisymmetric (r,z) plane (ADR-0016): volume-weighted average of
  // the 2x2 fine cells, V = 1/2(rp^2 - rm^2)*dphi*dz (the dphi*dz factor cancels), so a
  // conserved density keeps its total.  Only the (r,z) mode takes this branch.
  } else if (pmy_mesh->rz_d) {
    auto &mbsize = pmy_mesh->pmb_pack->pmb->mb_size;
    auto &is = indcs.is;
    // the evolved arrays may be allocated beyond the live MeshBlocks (AMR headroom); the
    // r-weights need mb_size, which covers only the live ones
    int nmb_live = std::min(nmb, static_cast<int>(mbsize.d_view.extent(0)));
    par_for("restrictCC-RZ",DevExeSpace(), 0,nmb_live-1, 0,nvar-1, cks,cke, cis,cie,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finek = 2*k - cks;  // correct when cks=ks
      Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
      Real rm   = LeftEdgeX(finei  -is, nx1, x1mn, x1mx);
      Real rmid = LeftEdgeX(finei+1-is, nx1, x1mn, x1mx);
      Real rp   = LeftEdgeX(finei+2-is, nx1, x1mn, x1mx);
      Real v0 = 0.5*(rmid*rmid - rm*rm), v1 = 0.5*(rp*rp - rmid*rmid);
      cu(m,n,k,cjs,i) = (v0*(u(m,n,finek,cjs,finei  ) + u(m,n,finek+1,cjs,finei  ))
                       + v1*(u(m,n,finek,cjs,finei+1) + u(m,n,finek+1,cjs,finei+1)))
                       /(2.0*(v0 + v1));
    });
  // restrict in 2D
  } else if (pmy_mesh->two_d) {
    par_for("restrictCC-2D",DevExeSpace(), 0,nmb-1, 0,nvar-1, cjs,cje, cis,cie,
    KOKKOS_LAMBDA(const int m, const int n, const int j, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finej = 2*j - cjs;  // correct when cjs=js
      cu(m,n,cks,j,i) = 0.25*(u(m,n,cks,finej  ,finei) + u(m,n,cks,finej  ,finei+1)
                            + u(m,n,cks,finej+1,finei) + u(m,n,cks,finej+1,finei+1));
    });

  // restrict in 3D
  } else {
    par_for("restrictCC-3D",DevExeSpace(), 0,nmb-1, 0,nvar-1, cks,cke, cjs,cje, cis,cie,
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finej = 2*j - cjs;  // correct when cjs=js
      int finek = 2*k - cks;  // correct when cks=ks
      if (!is_z4c) {
        cu(m,n,k,j,i) =
            0.125*(u(m,n,finek  ,finej  ,finei) + u(m,n,finek  ,finej  ,finei+1)
                + u(m,n,finek  ,finej+1,finei) + u(m,n,finek  ,finej+1,finei+1)
                + u(m,n,finek+1,finej,  finei) + u(m,n,finek+1,finej,  finei+1)
                + u(m,n,finek+1,finej+1,finei) + u(m,n,finek+1,finej+1,finei+1));
      } else {
        switch (indcs.ng) {
          case 2: cu(m,n,k,j,i) = RestrictInterpolation<2>(m,n,finek,finej,finei,
                          nx1,nx2,nx3,u,restrict_2nd,restrict_4th,restrict_4th_edge);
                  break;
          case 4: cu(m,n,k,j,i) = RestrictInterpolation<4>(m,n,finek,finej,finei,
                          nx1,nx2,nx3,u,restrict_2nd,restrict_4th,restrict_4th_edge);
                  break;
        }
      }
    });
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::RestrictFC
//! \brief Restricts face-centered variables to coarse mesh

void MeshRefinement::RestrictFC(DvceFaceFld4D<Real> &b, DvceFaceFld4D<Real> &cb) {
  int nmb  = b.x1f.extent_int(0);  // TODO(@user): 1st idx from L of in array must be NMB

  auto &cis = pmy_mesh->mb_indcs.cis;
  auto &cie = pmy_mesh->mb_indcs.cie;
  auto &cjs = pmy_mesh->mb_indcs.cjs;
  auto &cje = pmy_mesh->mb_indcs.cje;
  auto &cks = pmy_mesh->mb_indcs.cks;
  auto &cke = pmy_mesh->mb_indcs.cke;

  // restrict in 1D
  if (pmy_mesh->one_d) {
    par_for("restrictFC-1D",DevExeSpace(), 0,nmb-1, cis,cie,
    KOKKOS_LAMBDA(const int m, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      // restrict B1
      cb.x1f(m,cks,cjs,i) = b.x1f(m,cks,cjs,finei);
      if (i==cie) {
        cb.x1f(m,cks,cjs,i+1) = b.x1f(m,cks,cjs,finei+2);
      }
      // restrict B2
      Real b2coarse = 0.5*(b.x2f(m,cks,cjs,finei) + b.x2f(m,cks,cjs,finei+1));
      cb.x2f(m,cks,cjs  ,i) = b2coarse;
      cb.x2f(m,cks,cjs+1,i) = b2coarse;
      // restrict B3
      Real b3coarse = 0.5*(b.x3f(m,cks,cjs,finei) + b.x3f(m,cks,cjs,finei+1));
      cb.x3f(m,cks  ,cjs,i) = b3coarse;
      cb.x3f(m,cks+1,cjs,i) = b3coarse;
    });

  // restrict in the 2D axisymmetric (r,z) plane (ADR-0016, #247): coarse face field =
  // fine magnetic flux summed over the coarse face / coarse face area.  B_r (x1-face,
  // area r*dphi*dz) and B_phi (x2-face, area dr*dz) tile the coarse face with equal-area
  // fine faces (plain averages); B_z (x3-face, annulus 1/2(rp^2-rm^2)*dphi) is
  // r-weighted.
  // B_phi is stored on both x2-faces (j=cjs, cjs+1) of the single phi cell, kept equal.
  } else if (pmy_mesh->rz_d) {
    auto &mbsize = pmy_mesh->pmb_pack->pmb->mb_size;
    auto &is = pmy_mesh->mb_indcs.is;
    auto &nx1 = pmy_mesh->mb_indcs.nx1;
    // the evolved arrays may be allocated beyond the live MeshBlocks (AMR headroom); the
    // r-weights need mb_size, which covers only the live ones
    int nmb_live = std::min(nmb, static_cast<int>(mbsize.d_view.extent(0)));
    par_for("restrictFC-RZ",DevExeSpace(), 0,nmb_live-1, cks,cke, cis,cie,
    KOKKOS_LAMBDA(const int m, const int k, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finek = 2*k - cks;  // correct when cks=ks
      // restrict B1
      cb.x1f(m,k,cjs,i) = 0.5*(b.x1f(m,finek,cjs,finei) + b.x1f(m,finek+1,cjs,finei));
      if (i==cie) {
        cb.x1f(m,k,cjs,i+1) =
          0.5*(b.x1f(m,finek,cjs,finei+2) + b.x1f(m,finek+1,cjs,finei+2));
      }
      // restrict B2
      Real b2coarse = 0.25*(b.x2f(m,finek  ,cjs,finei) + b.x2f(m,finek  ,cjs,finei+1)
                          + b.x2f(m,finek+1,cjs,finei) + b.x2f(m,finek+1,cjs,finei+1));
      cb.x2f(m,k,cjs  ,i) = b2coarse;
      cb.x2f(m,k,cjs+1,i) = b2coarse;
      // restrict B3 (area-weighted)
      Real x1mn = mbsize.d_view(m).x1min, x1mx = mbsize.d_view(m).x1max;
      Real rm   = LeftEdgeX(finei  -is, nx1, x1mn, x1mx);
      Real rmid = LeftEdgeX(finei+1-is, nx1, x1mn, x1mx);
      Real rp   = LeftEdgeX(finei+2-is, nx1, x1mn, x1mx);
      Real a0 = 0.5*(rmid*rmid - rm*rm), a1 = 0.5*(rp*rp - rmid*rmid);
      cb.x3f(m,k,cjs,i) = (a0*b.x3f(m,finek,cjs,finei) + a1*b.x3f(m,finek,cjs,finei+1))
                          /(a0 + a1);
      if (k==cke) {
        cb.x3f(m,k+1,cjs,i) = (a0*b.x3f(m,finek+2,cjs,finei)
                             + a1*b.x3f(m,finek+2,cjs,finei+1))/(a0 + a1);
      }
    });

  // restrict in 2D
  } else if (pmy_mesh->two_d) {
    par_for("restrictFC-2D",DevExeSpace(), 0,nmb-1, cjs,cje, cis,cie,
    KOKKOS_LAMBDA(const int m, const int j, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finej = 2*j - cjs;  // correct when cjs=js
      // restrict B1
      cb.x1f(m,cks,j,i) = 0.5*(b.x1f(m,cks,finej,finei) + b.x1f(m,cks,finej+1,finei));
      if (i==cie) {
        cb.x1f(m,cks,j,i+1) =
          0.5*(b.x1f(m,cks,finej,finei+2) + b.x1f(m,cks,finej+1,finei+2));
      }
      // restrict B2
      cb.x2f(m,cks,j,i) = 0.5*(b.x2f(m,cks,finej,finei) + b.x2f(m,cks,finej,finei+1));
      if (j==cje) {
        cb.x2f(m,cks,j+1,i) =
          0.5*(b.x2f(m,cks,finej+2,finei) + b.x2f(m,cks,finej+2,finei+1));
      }
      // restrict B3
      Real b3coarse = 0.25*(b.x3f(m,cks,finej  ,finei) + b.x3f(m,cks,finej  ,finei+1)
                          + b.x3f(m,cks,finej+1,finei) + b.x3f(m,cks,finej+1,finei+1));
      cb.x3f(m,cks  ,j,i) = b3coarse;
      cb.x3f(m,cks+1,j,i) = b3coarse;
    });

  // restrict in 3D
  } else {
    par_for("restrictFC-3D",DevExeSpace(), 0,nmb-1, cks,cke, cjs,cje, cis,cie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      int finei = 2*i - cis;  // correct when cis=is
      int finej = 2*j - cjs;  // correct when cjs=js
      int finek = 2*k - cks;  // correct when cks=ks
      // restrict B1
      cb.x1f(m,k,j,i) =
        0.25*(b.x1f(m,finek  ,finej,finei) + b.x1f(m,finek  ,finej+1,finei)
            + b.x1f(m,finek+1,finej,finei) + b.x1f(m,finek+1,finej+1,finei));
      if (i==cie) {
        cb.x1f(m,k,j,i+1) =
          0.25*(b.x1f(m,finek  ,finej,finei+2) + b.x1f(m,finek  ,finej+1,finei+2)
              + b.x1f(m,finek+1,finej,finei+2) + b.x1f(m,finek+1,finej+1,finei+2));
      }
      // restrict B2
      cb.x2f(m,k,j,i) =
        0.25*(b.x2f(m,finek  ,finej,finei) + b.x2f(m,finek  ,finej,finei+1)
            + b.x2f(m,finek+1,finej,finei) + b.x2f(m,finek+1,finej,finei+1));
      if (j==cje) {
        cb.x2f(m,k,j+1,i) =
          0.25*(b.x2f(m,finek  ,finej+2,finei) + b.x2f(m,finek  ,finej+2,finei+1)
              + b.x2f(m,finek+1,finej+2,finei) + b.x2f(m,finek+1,finej+2,finei+1));
      }
      // restrict B3
      cb.x3f(m,k,j,i) =
        0.25*(b.x3f(m,finek,finej  ,finei) + b.x3f(m,finek,finej  ,finei+1)
            + b.x3f(m,finek,finej+1,finei) + b.x3f(m,finek,finej+1,finei+1));
      if (k==cke) {
        cb.x3f(m,k+1,j,i) =
          0.25*(b.x3f(m,finek+2,finej  ,finei) + b.x3f(m,finek+2,finej  ,finei+1)
              + b.x3f(m,finek+2,finej+1,finei) + b.x3f(m,finek+2,finej+1,finei+1));
      }
    });
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void MeshRefinement::InitInterpWghts()
//! \brief interpolation weights for prolongation and restriction
//
void MeshRefinement::InitInterpWghts() {
  auto &pro_2nd = weights.prolong_2nd;
  auto &res_2nd = weights.restrict_2nd;
  auto &pro_4th = weights.prolong_4th;
  auto &res_4th = weights.restrict_4th;
  auto &res_4th_e = weights.restrict_4th_edge;

  // Allocate memory for the arrays
  Kokkos::realloc(pro_2nd,3,3,3);
  Kokkos::realloc(res_2nd,3);
  Kokkos::realloc(pro_4th,5,5,5);
  Kokkos::realloc(res_4th,5);
  Kokkos::realloc(res_4th_e,5);

  // 2nd order prolongation weights
  const Real wght2[3] = {0.15625, 0.9375, -0.09375};
  for (int k = 0; k < 3; k++) {
    for (int j = 0; j < 3; j++) {
      for (int i = 0; i < 3; i++) {
        pro_2nd.h_view(k,j,i) = wght2[k]*wght2[j]*wght2[i];
      }
    }
  }
  /*pro_2nd.h_view(0) = 0.15625;
  pro_2nd.h_view(1) = 0.9375;
  pro_2nd.h_view(2) = -0.09375;*/

  // 2nd order restriction weights
  res_2nd.h_view(0) = 0.375;
  res_2nd.h_view(1) = 0.75;
  res_2nd.h_view(2) = -0.125;

  // 4th order prolongation weights
  const Real wght4[5] = {-0.02197265625, 0.205078125, 0.9228515625,
                         -0.123046875, 0.01708984375};
  for (int k = 0; k < 5; k++) {
    for (int j = 0; j < 5; j++) {
      for (int i = 0; i < 5; i++) {
        pro_4th.h_view(k,j,i) = wght4[k]*wght4[j]*wght4[i];
      }
    }
  }
  /*pro_4th.h_view(0) = -0.02197265625;
  pro_4th.h_view(1) = 0.205078125;
  pro_4th.h_view(2) = 0.9228515625;
  pro_4th.h_view(3) = -0.123046875;
  pro_4th.h_view(4) = 0.01708984375;*/

  // 4th order restriction weights
  res_4th.h_view(0) = -0.0390625;
  res_4th.h_view(1) = 0.46875;
  res_4th.h_view(2) = 0.703125;
  res_4th.h_view(3) = -0.15625;
  res_4th.h_view(4) = 0.0234375;

  // 4th order restriction weights at edge
  res_4th_e.h_view(0) = 0.2734375;
  res_4th_e.h_view(1) = 1.09375;
  res_4th_e.h_view(2) = -0.546875;
  res_4th_e.h_view(3) = 0.21875;
  res_4th_e.h_view(4) = -0.0390625;

  // sync dual arrays
  pro_2nd.template modify<HostMemSpace>();
  pro_2nd.template sync<DevExeSpace>();
  res_2nd.template modify<HostMemSpace>();
  res_2nd.template sync<DevExeSpace>();
  pro_4th.template modify<HostMemSpace>();
  pro_4th.template sync<DevExeSpace>();
  res_4th.template modify<HostMemSpace>();
  res_4th.template sync<DevExeSpace>();
  res_4th_e.template modify<HostMemSpace>();
  res_4th_e.template sync<DevExeSpace>();
}
