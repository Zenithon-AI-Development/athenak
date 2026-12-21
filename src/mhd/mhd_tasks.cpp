//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mhd_tasks.cpp
//! \brief functions that control MHD tasks stored in tasklists in MeshBlockPack

#include <map>
#include <memory>
#include <string>
#include <iostream>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "eos/three_temperature.hpp"
#include "diffusion/viscosity.hpp"
#include "diffusion/resistivity.hpp"
#include "diffusion/conduction.hpp"
#include "srcterms/srcterms.hpp"
#include "srcterms/hed_sources.hpp"
#include "bvals/bvals.hpp"
#include "shearing_box/shearing_box.hpp"
#include "shearing_box/orbital_advection.hpp"
#include "driver/driver.hpp"
#include "driver/implicit_diffusion.hpp"
#include "driver/parabolic_integrator.hpp"
#include "diffusion/operator_si_calibration.hpp"
#include "radiation_fld/grey_opacity_mean.hpp"
#include "driver/composite_parabolic_operator.hpp"
#include "radiation_fld/matter_radiation_coupling.hpp"
#include "radiation_fld/fld_grey_operator.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"
#include "radiation_fld/multigroup_coupling.hpp"
#include "utils/trbdf2.hpp"
#include "diffusion/aniso_conduction_operator.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"

namespace mhd {
//----------------------------------------------------------------------------------------
//! \fn void MHD::AssembleMHDTasks
//! \brief Adds mhd tasks to appropriate task lists used by time integrators.
//! Called by MeshBlockPack::AddPhysics() function directly after MHD constructor
//! See comments Hydro::AssembleHydroTasks() function for more details.

void MHD::AssembleMHDTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);

  // assemble "before_timeintegrator" task list
  id.savest = tl["before_timeintegrator"]->AddTask(&MHD::SaveMHDState, this, none);

  if (!strang_split) {
    // ---- DEFAULT (Lie-split) path: each operator advances a FULL super-step once per
    // step in "before_timeintegrator" (#110-#113).  Unchanged from before #115; default
    // runs add no task and are byte-identical. ----

    // operator-split grey FLD radiation (RKL2 STS), once per step.  pfld_op is built
    // in the MHD constructor (needs `pin` for its own ghost-exchange object, #108);
    // non-null only when grey FLD operator-split is enabled, so default runs add no
    // task and are byte-identical (ADR-0001, #110/[A3]).
    if (pfld_op != nullptr) {
      id.opsfld = tl["before_timeintegrator"]->AddTask(&MHD::OperatorSplitFLD, this,
                                                       none);
    }

    // operator-split MULTIGROUP FLD radiation (RKL2 STS), once per step.  pmg_op is built
    // in the MHD ctor (it needs `pin` for its ghost-exchange object + opacity table);
    // non-null only when multigroup FLD operator-split is enabled, so default runs add no
    // task and are byte-identical (ADR-0001/ADR-0007, #111/[A4]).
    if (pmg_op != nullptr) {
      id.opsmgfld = tl["before_timeintegrator"]->AddTask(&MHD::OperatorSplitMultigroupFLD,
                                                         this, none);
    }

    // operator-split ANISOTROPIC Braginskii conduction (RKL2 STS), once per step.
    // pacond_op is built in the MHD ctor (needs `pin` for its own ghost-exchange boundary
    // object, #108); non-null only when aniso conduction operator-split is enabled, so
    // default runs add no task and are byte-identical (ADR-0006/ADR-0001, #112/[A5]).
    if (pacond_op != nullptr) {
      id.opsacond = tl["before_timeintegrator"]->AddTask(
                        &MHD::OperatorSplitAnisoConduction, this, none);
    }

    // operator-split CYLINDRICAL resistive B_phi diffusion (RKL2 STS), once per step.
    // presb_op is built in the MHD ctor (needs `pin` for its own ghost-exchange boundary
    // object, #108); non-null only when resistive-B_phi operator-split is enabled, so
    // default runs add no task and are byte-identical (ADR-0004/ADR-0001, #113/[A6]).
    if (presb_op != nullptr) {
      id.opsresb = tl["before_timeintegrator"]->AddTask(&MHD::OperatorSplitResistiveBphi,
                                                        this, none);
    }

    // #234: point-implicit e-i equilibration, one full step per cycle (only when on, so
    // default runs add no task).
    if (eiq_coupling) {
      id.opseiq = tl["before_timeintegrator"]->AddTask(&MHD::EIEquilibrationFull, this,
                                                       none);
    }
  } else {
    // ---- STRANG-split path (#115/[B2], ADR-0009): the parabolic composite block is
    // Strang-wrapped around the hyperbolic update as  (1/2 STS) . hydro . (1/2 STS),
    // with the per-cell point-implicit matter-radiation coupling wrapped OUTSIDE the
    // super-step on each side (a half coupling step each), so it is NOT inflated
    // by the RKL2 substage count.  "before_timeintegrator": (1/2 coupling) -> (1/2 STS);
    // "after_timeintegrator": (1/2 STS) -> (1/2 coupling).  Symmetric => globally 2nd
    // order.  The half-step tasks are no-ops unless their physics is active. ----
    // #234: the e-i equilibration half steps wrap the coupling symmetrically:
    // before = eiq -> cpl -> sts, after = sts -> cpl -> eiq (no-ops unless eiq_coupling).
    id.eiqb    = tl["before_timeintegrator"]->AddTask(&MHD::EIEquilibrationHalf, this,
                                                      id.savest);
    id.cplb    = tl["before_timeintegrator"]->AddTask(&MHD::MatterRadCouplingHalf, this,
                                                      id.eiqb);
    // #230: the multigroup coupling sits next to the grey one, mirrored on the after side
    // (before = cpl -> cplmg -> sts, after = sts -> cplmg -> cpl); no-op unless on.
    id.cplmgb  = tl["before_timeintegrator"]->AddTask(&MHD::MatterRadCouplingMGHalf, this,
                                                      id.cplb);
    id.strangb = tl["before_timeintegrator"]->AddTask(&MHD::StrangParabolicHalf, this,
                                                      id.cplmgb);
    // #397: with strang_order = 2 the HED sources are split symmetrically: their
    // second half [t+dt/2, t+dt] opens the after-side chain, mirroring the before half
    // that closes the before-side chain (hed -> sts -> cplmg -> cpl -> eiq).
    TaskID dep_a = none;
    if ((phed != nullptr) && (strang_order == 2)) {
      id.hedsa = tl["after_timeintegrator"]->AddTask(&MHD::HEDSourceHalfAfter, this,
                                                     none);
      dep_a = id.hedsa;
    }
    id.stranga = tl["after_timeintegrator"]->AddTask(&MHD::StrangParabolicHalf, this,
                                                     dep_a);
    id.cplmga  = tl["after_timeintegrator"]->AddTask(&MHD::MatterRadCouplingMGHalf, this,
                                                     id.stranga);
    id.cpla    = tl["after_timeintegrator"]->AddTask(&MHD::MatterRadCouplingHalf, this,
                                                     id.cplmga);
    id.eiqa    = tl["after_timeintegrator"]->AddTask(&MHD::EIEquilibrationHalf, this,
                                                     id.cpla);
  }

  // operator-split HED energy sources (laser preheat, #235), once per step BEFORE the
  // hyperbolic update (after the Strang before-half, when on), so the end-of-step
  // ConsToPrim, NewTimeStep and outputs see the heated state.  phed is non-null only
  // when a source block exists, so default runs add no task (byte-identical).  With
  // strang_order = 2 (#397) this task applies only [t, t+dt/2]; HEDSourceHalfAfter
  // applies the rest at the start of the after-side chain.
  if (phed != nullptr) {
    TaskID dep = strang_split ? id.strangb : id.savest;
    id.hedsrc = tl["before_timeintegrator"]->AddTask(&MHD::HEDSourceStep, this, dep);
  }

  // #287: the split tasks above change u0/b0 (active cells) after the last ConsToPrim,
  // so stage-1 Fluxes would reconstruct from w0 (and ghost u0) that saw none of them.
  // When a split task can change u0/b0, refresh ghosts + primitives once after the
  // before-side chain.  After the Strang after-side chain only ConsToPrim is needed (the
  // next step's refresh does the exchange): it lets outputs see the final state.  No
  // such task => no refresh => byte-identical default runs.  (Lie FLD/MG FLD change only
  // erad/erad_mg, and an uncoupled resb only its own bphi.)
  const bool split_mod_u = (pacond_op != nullptr) ||
                           ((presb_op != nullptr) && resb_couple_b0) || eiq_coupling ||
                           (phed != nullptr) ||
                           (strang_split && (mrad_coupling || mgfld_coupling));
  if (split_mod_u && (pmy_pack->pdyngr == nullptr)) {
    TaskID dep = id.savest;
    if (strang_split) {
      dep = dep | id.strangb;
    } else {
      if (pfld_op != nullptr)   { dep = dep | id.opsfld; }
      if (pmg_op != nullptr)    { dep = dep | id.opsmgfld; }
      if (pacond_op != nullptr) { dep = dep | id.opsacond; }
      if (presb_op != nullptr)  { dep = dep | id.opsresb; }
      if (eiq_coupling)         { dep = dep | id.opseiq; }
    }
    if (phed != nullptr) { dep = dep | id.hedsrc; }
    id.prefb = tl["before_timeintegrator"]->AddTask(&MHD::RefreshPrimAfterSplit, this,
                                                    dep);
    if (strang_split) {
      id.prefa = tl["after_timeintegrator"]->AddTask(&MHD::ConToPrim, this, id.eiqa);
    }
  }

  // assemble "before_stagen" task list
  id.irecv = tl["before_stagen"]->AddTask(&MHD::InitRecv, this, none);

  // assemble "stagen" task list
  id.copyu     = tl["stagen"]->AddTask(&MHD::CopyCons, this, none);
  id.flux      = tl["stagen"]->AddTask(&MHD::Fluxes, this, id.copyu);
  id.sendf     = tl["stagen"]->AddTask(&MHD::SendFlux, this, id.flux);
  id.recvf     = tl["stagen"]->AddTask(&MHD::RecvFlux, this, id.sendf);
  id.rkupdt    = tl["stagen"]->AddTask(&MHD::RKUpdate, this, id.recvf);
  id.srctrms   = tl["stagen"]->AddTask(&MHD::MHDSrcTerms, this, id.rkupdt);
  id.sendu_oa  = tl["stagen"]->AddTask(&MHD::SendU_OA, this, id.srctrms);
  id.recvu_oa  = tl["stagen"]->AddTask(&MHD::RecvU_OA, this, id.sendu_oa);
  id.restu     = tl["stagen"]->AddTask(&MHD::RestrictU, this, id.recvu_oa);
  id.sendu     = tl["stagen"]->AddTask(&MHD::SendU, this, id.restu);
  id.recvu     = tl["stagen"]->AddTask(&MHD::RecvU, this, id.sendu);
  id.sendu_shr = tl["stagen"]->AddTask(&MHD::SendU_Shr, this, id.recvu);
  id.recvu_shr = tl["stagen"]->AddTask(&MHD::RecvU_Shr, this, id.sendu_shr);
  id.efld      = tl["stagen"]->AddTask(&MHD::CornerE, this, id.recvu_shr);
  id.efldsrc   = tl["stagen"]->AddTask(&MHD::EFieldSrc, this, id.efld);
  id.sende     = tl["stagen"]->AddTask(&MHD::SendE, this, id.efldsrc);
  id.recve     = tl["stagen"]->AddTask(&MHD::RecvE, this, id.sende);
  id.ct        = tl["stagen"]->AddTask(&MHD::CT, this, id.recve);
  id.sendb_oa  = tl["stagen"]->AddTask(&MHD::SendB_OA, this, id.ct);
  id.recvb_oa  = tl["stagen"]->AddTask(&MHD::RecvB_OA, this, id.sendb_oa);
  id.restb     = tl["stagen"]->AddTask(&MHD::RestrictB, this, id.recvb_oa);
  id.sendb     = tl["stagen"]->AddTask(&MHD::SendB, this, id.restb);
  id.recvb     = tl["stagen"]->AddTask(&MHD::RecvB, this, id.sendb);
  id.sendb_shr = tl["stagen"]->AddTask(&MHD::SendB_Shr, this, id.recvb);
  id.recvb_shr = tl["stagen"]->AddTask(&MHD::RecvB_Shr, this, id.sendb_shr);
  id.bcs       = tl["stagen"]->AddTask(&MHD::ApplyPhysicalBCs, this, id.recvb_shr);
  id.prol      = tl["stagen"]->AddTask(&MHD::Prolongate, this, id.bcs);
  id.c2p       = tl["stagen"]->AddTask(&MHD::ConToPrim, this, id.prol);
  id.newdt     = tl["stagen"]->AddTask(&MHD::NewTimeStep, this, id.c2p);

  // assemble "after_stagen" task list
  id.csend = tl["after_stagen"]->AddTask(&MHD::ClearSend, this, none);
  // although RecvFlux/U/E/B functions check that all recvs complete, add ClearRecv to
  // task list anyways to catch potential bugs in MPI communication logic
  id.crecv = tl["after_stagen"]->AddTask(&MHD::ClearRecv, this, id.csend);

  return;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::SaveMHDState
//! \brief Copy primitives and bcc before step to enable computation of time derivatives,
//! for example to compute jcon in GRMHD.

TaskStatus MHD::SaveMHDState(Driver *pdrive, int stage) {
  if (wbcc_saved) {
    Kokkos::deep_copy(DevExeSpace(), wsaved, w0);
    Kokkos::deep_copy(DevExeSpace(), bccsaved, bcc0);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::OperatorSplitFLD
//! \brief Advance the grey FLD radiation energy `erad` one operator-split RKL2 super-step
//! over the full hyperbolic dt (#110/[A3]).  This is the radiation analog of hydro's
//! OperatorSplitConduction: parabolic::OperatorSplitStep wraps the FLDGreyOperator, whose
//! per-substage ApplyBoundary delegates the cross-block/rank (and AMR coarse/fine) ghost
//! refresh to MeshBoundaryValuesCC::SyncParabolicGhosts (#108/[A1]), so it runs on >1
//! MeshBlock, >1 MPI rank, and under block-AMR.  Registered once per step in the
//! "before_timeintegrator" list, so it runs coupled with the hyperbolic MHD update.

TaskStatus MHD::OperatorSplitFLD(Driver *pdrive, int stage) {
  if (pfld_op == nullptr) { return TaskStatus::complete; }
  // #204: refresh the per-cell chi(rho,Te) from the live state once per super-step.
  if (fld_opacity_local) { RefreshFldLocalChi(); }
  AdvanceFLD(pdrive, pmy_pack->pmesh->dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::AdvanceFLD
//! \brief Advance erad over dt: the RKL2 super-step (default) or, with `<mhd>
//! fld_implicit` (#330 stage 4), one backward-Euler step (ImplicitSplitStep).  The one
//! call site of the Lie task, the Strang halves and the unit pgens.

void MHD::AdvanceFLD(Driver *pdrive, Real dt) {
  if (pfld_imp != nullptr) {
    const Real dmax0 = pfld_imp->max_unconverged_dpicard();
    parabolic::ImplicitSplitStep(*pfld_imp, *pfld_op, erad, dt);
    if (pfld_imp->max_unconverged_dpicard() > dmax0) {
      fld_implicit_tmax_unconv = pmy_pack->pmesh->time;
    }
    ++fld_implicit_steps;
    if (fld_implicit_report > 0 && fld_implicit_steps % fld_implicit_report == 0) {
      // the floor energy is this rank's sum (one rank in the GPU runs it is read from)
      const auto &s = *pfld_imp;
      if (global_variable::my_rank == 0) {
        std::cout << "fld_implicit: steps=" << fld_implicit_steps << " time="
                  << pmy_pack->pmesh->time << " dt=" << dt << " iters_total="
                  << s.total_iterations() << " last_iters=" << s.last_iterations()
                  << " last_passes=" << s.last_picard_passes() << " last_dpicard="
                  << s.last_picard_change() << " kappa_row=" << s.kappa_row()
                  << " tol_eff=" << s.tol_eff() << " tol_raised=" << s.tol_raised()
                  << " halvings=" << s.halvings << " picard_unconverged="
                  << s.picard_unconverged() << " max_unconv_dpicard="
                  << s.max_unconverged_dpicard() << " floor_energy_rank0="
                  << pfld_op->injected_energy() << std::endl;
      }
    }
  } else {
    parabolic::OperatorSplitStep(pdrive->pparabolic, *pfld_op, erad, dt);
  }
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::OperatorSplitMultigroupFLD
//! \brief Advance the MULTIGROUP FLD per-group radiation energy `erad_mg` one
//! operator-split RKL2 super-step over the full hyperbolic dt (#111/[A4]).  Identical
//! structure to OperatorSplitFLD: parabolic::OperatorSplitStep wraps the
//! FLDMultigroupOperator, whose per-substage ApplyBoundary delegates the cross-block/rank
//! (and AMR coarse/fine) ghost refresh of ALL groups (one batched exchange) to
//! SyncParabolicGhosts, and whose OperatorAction runs the conservative refine-boundary
//! flux correction, so it runs on >1 MeshBlock, >1 MPI rank, and under block-AMR
//! (incl. dynamic regrid, #111/[A4]).

TaskStatus MHD::OperatorSplitMultigroupFLD(Driver *pdrive, int stage) {
  if (pmg_op == nullptr) { return TaskStatus::complete; }
  // #217: refresh the per-cell per-group chi_g(rho,Te) once per super-step.
  if (mgfld_opacity_local) { RefreshMgfldLocalChi(); }
  parabolic::OperatorSplitStep(pdrive->pparabolic, *pmg_op, erad_mg,
                               pmy_pack->pmesh->dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::OperatorSplitAnisoConduction
//! \brief Advance the LIVE conserved field `u0` one operator-split RKL2 super-step under
//! anisotropic (magnetized) Braginskii thermal conduction over the full hyperbolic dt
//! (#112/[A5]).  Like the FLD operators, parabolic::OperatorSplitStep wraps the
//! AnisotropicConductionOperator, whose per-substage ApplyBoundary delegates the
//! cross-block/rank (and AMR c/f) ghost refresh to SyncParabolicGhosts (#108/[A1])
//! and whose OperatorAction runs the conservative refine-boundary flux correction, so it
//! runs on >1 MeshBlock, >1 MPI rank, and under block-AMR.  The flux is aligned to the
//! frozen cell-centred B (bcc0) captured at construction; u0 is already AMR-regrid-
//! registered as the MHD conserved field, so no standalone-array registration is needed.

TaskStatus MHD::OperatorSplitAnisoConduction(Driver *pdrive, int stage) {
  if (pacond_op == nullptr) { return TaskStatus::complete; }
  parabolic::OperatorSplitStep(pdrive->pparabolic, *pacond_op, u0,
                               pmy_pack->pmesh->dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::OperatorSplitResistiveBphi
//! \brief Advance the standalone B_phi field `bphi` one operator-split RKL2 super-step
//! under the cylindrical resistive B_phi diffusion (the -eta B_phi/r^2 curl-curl op) over
//! the full hyperbolic dt (#113/[A6]).  Like the FLD operators, OperatorSplitStep wraps
//! the ResistiveBphiOperator, whose per-substage ApplyBoundary delegates the cross-block/
//! rank (and AMR c/f) ghost refresh to SyncParabolicGhosts (#108/[A1]) -- keeping the
//! antisymmetric axis ghost only at the true r=0 domain face -- and whose OperatorAction
//! runs the conservative refine-boundary flux correction, so it runs on >1 MeshBlock,
//! >1 MPI rank, and under block-AMR.

TaskStatus MHD::OperatorSplitResistiveBphi(Driver *pdrive, int stage) {
  if (presb_op == nullptr) { return TaskStatus::complete; }
  ResbSuperstep(pdrive->pparabolic, *presb_op, pmy_pack->pmesh->dt);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::ResbSuperstep
//! \brief One resb super-step of `op` over `dt` (the Lie task passes presb_op and the
//! full dt, StrangParabolicHalf the SF_BPHI composite and dt/2).
//! #181/[P7a], ADR-0012 gap a: when coupled, bracket the super-step with the copy-in /
//! write-back so resistivity diffuses the *live driven* B_phi (b0.x2f) rather than a
//! decoupled scratch field; off by default => byte-identical (the standalone bphi path).
//! #280: with resb_heat_face_split the step also returns the RKL2 stage-weighted mean
//! state, from which OhmicHeat builds the local face Ohmic heat the write-back deposits.

void MHD::ResbSuperstep(const parabolic::ParabolicIntegrator &integ,
                        parabolic::ParabolicOperator &op, Real dt) {
  if (resb_couple_b0) { CoupleResbBphiFromB0(); }
  // #207: refresh the per-cell eta(rho,Te) from the live state once per super-step.
  if (resb_eta_local) { RefreshResbEtaLocal(); }
  if (!resb_heat_face_split) {
    parabolic::OperatorSplitStep(integ, op, bphi, dt);
    if (resb_couple_b0) { CoupleResbBphiToB0(); }
    return;
  }
  // #280 (only reachable with resb_couple_b0 + resb_deposit_heat, see mhd.cpp)
  const int nmb = bphi.extent_int(0);
  const int n3 = bphi.extent_int(2), n2 = bphi.extent_int(3), n1 = bphi.extent_int(4);
  DvceArray5D<Real> bold("resb_bold", nmb, 1, n3, n2, n1);
  DvceArray5D<Real> ybar("resb_ybar", nmb, 1, n3, n2, n1);
  DvceArray4D<Real> qheat("resb_qheat", nmb, n3, n2, n1);
  Kokkos::deep_copy(bold, bphi);
  // step with presb_op itself (the SF_BPHI Strang composite holds only presb_op), so
  // OhmicHeat's M(ybar) is the operator that took the step
  (void)op;
  parabolic::OperatorSplitStep(integ, *presb_op, bphi, dt, &ybar);
  presb_op->OhmicHeat(bold, bphi, ybar, dt, qheat);
  // report the positivity repair (non-local placement of part of the heat) once
  static bool warned = false, warned_neg = false;
  const Real frac = presb_op->repair_fraction();
  if (global_variable::my_rank == 0) {
    if (frac > 1.0e-10 && !warned) {   // beyond round-off
      std::cout << "### WARNING: resb_heat_face_split: the super-step is many local "
                << "diffusion times long; the positivity repair rescaled " << frac
                << " of the step's Ohmic heat (reported once)." << std::endl;
      warned = true;
    }
    if (frac < 0.0 && !warned_neg) {
      std::cout << "### WARNING: resb_heat_face_split: net face Ohmic heat <= 0 in a "
                << "super-step; heat left unrepaired (reported once)." << std::endl;
      warned_neg = true;
    }
  }
  CoupleResbBphiToB0(qheat);
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::CoupleResbBphiFromB0
//! \brief Copy the live driven azimuthal face field `b0.x2f` into the resb operator's
//! standalone `bphi` (component 0) over the active cells (#181/[P7a], ADR-0012 gap a).
//! In the cylindrical (r,phi,z) maglif column B_phi is the x2-face field and is
//! axisymmetric (uniform in phi -- the axisymmetric drive), so the value the operator
//! diffuses is the per-(r,z)-column phi-AVERAGE of the lower x2-faces.  Seeding the
//! phi-mean (rather than each phi slice's own face) makes the diffused field exactly
//! phi-uniform, so no sub-machine phi asymmetry can enter the operator and leak back into
//! div(B) on write-back (#192; CoupleResbBphiToB0).  For an already-phi-uniform column
//! the phi-mean equals every slice, so this reduces to a per-slice copy (paper-res leg
//! and the maglif IC are unchanged to round-off).  Ghost zones of `bphi` are refilled by
//! the operator's per-substage ApplyBoundary (antisymmetric axis + SyncParabolicGhosts);
//! the outer-x1 ghost at a user (circuit) face is the b0 ghost stored below (#276), so
//! only the active cells and that boundary value are seeded here.

void MHD::CoupleResbBphiFromB0() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  Real inv_nphi = 1.0/static_cast<Real>(je - js + 1);
  auto bph = bphi;
  auto b2f = b0.x2f;
  // Seed every phi slice of the column with the phi-AVERAGE of b0.x2f so the field the
  // operator diffuses is exactly axisymmetric (#192).
  par_for("resb_b0_in", DevExeSpace(), 0, nmb1, ks, ke, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int i) {
    Real avg = 0.0;
    for (int j = js; j <= je; ++j) { avg += b2f(m,k,j,i); }
    avg *= inv_nphi;
    for (int j = js; j <= je; ++j) { bph(m,0,k,j,i) = avg; }
  });

  // #276: the operator's outer-x1 ghost is b0.x2f's outer ghost (filled by the physical
  // BC -- the circuit-driven mu0 I/(2 pi r) in a maglif run), phi-averaged like the
  // active cells.  Without this the default antisymmetric ghost pins B_phi = 0 at the
  // outer face and resistivity drains the drive field out through it every step.  On
  // internal block faces SyncParabolicGhosts overwrites these with neighbour data.
  // #371: every k row, ghost rows included, so the coarse-level fill on an SMR/AMR mesh
  // (ApplyCoarseBoundary) can average the driven ghosts at the corner where a c/f face
  // in z meets the driven face; the fine stencil never reads those corner rows.  This
  // needs the b0 x2f ghosts on the k ghost rows to be valid: the user x1 BC of a driven
  // pgen must fill every k row (maglif, driven_pinch and coupled_liner do).
  presb_op->EnableDrivenOuterGhosts(nmb1 + 1);   // re-sizes after an AMR regrid
  auto og = presb_op->outer_ghost();
  const int ng = indcs.ng;
  const int nk = og.extent_int(2);
  par_for("resb_b0_ghost_in", DevExeSpace(), 0, nmb1, 0, nk-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int k, const int g) {
    Real avg = 0.0;
    for (int j = js; j <= je; ++j) { avg += b2f(m,k,j,ie+1+g); }
    avg *= inv_nphi;
    for (int j = js; j <= je; ++j) { og(m,0,k,j,g) = avg; }
  });
  // #295: the same for the inner-x1 ghost, used by ApplyBoundary only on a user
  // (driven) inner face of an annulus (x1min > 0).  Note: both stores hold
  // b0's ghost as the MHD BC left it at the end of the previous step, so the driven
  // boundary value lags the drive by about one step (first order in time through the
  // boundary only; relative size ~ dt dI/dt / I).
  auto ig = presb_op->inner_ghost();
  par_for("resb_b0_ghost_in_inner", DevExeSpace(), 0, nmb1, 0, nk-1, 0, ng-1,
  KOKKOS_LAMBDA(const int m, const int k, const int g) {
    Real avg = 0.0;
    for (int j = js; j <= je; ++j) { avg += b2f(m,k,j,is-1-g); }
    avg *= inv_nphi;
    for (int j = js; j <= je; ++j) { ig(m,0,k,j,g) = avg; }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::CoupleResbBphiToB0
//! \brief Write the resistively-diffused `bphi` (component 0) back into the live driven
//! face field `b0.x2f` (#181/[P7a], ADR-0012 gap a) as a PHI-UNIFORM increment.
//!
//! DIV(B) (#192): the write touches ONLY the x2 (phi) faces, OUTSIDE the constrained-
//! transport curl that holds div(B)=0.  In the cylindrical finite-volume divergence the
//! x2-faces enter as (Face2Area/Vol)*(B_phi(j+1) - B_phi(j)), so the write changes div(B)
//! by exactly the change in that phi difference -- it is divergence-free IFF the APPLIED
//! dB_phi is uniform in phi.  The pre-fix per-slice write `b2f(j)=bphi(j)` was div-free
//! only while `bphi` stayed exactly phi-uniform; at the 1.5x-refined grid a sub-machine
//! phi asymmetry crept into the diffused `bphi`, per-slice write seeded div(B)!=0, and
//! constrained transport then faithfully PRESERVED and grew it into a density runaway ->
//! NaN (the refined leg of test_verify_maglif_b1_coupled_gpu; ADR-0015).  So apply the
//! per-(r,z)-column phi-AVERAGED increment delta = mean_j(bphi) - mean_j(b0.x2f) to EVERY
//! x2-face of the column (the active lower faces js..je plus the je+1 top face): the phi
//! difference of B_phi is unchanged, so div(B) is preserved by construction, while the
//! physical (phi-mean) resistive diffusion is kept -- only the spurious phi noise is
//! dropped.  For a phi-uniform column delta equals each slice's own (bphi - b2f),
//! so the paper-res leg and the IC are unchanged to round-off.
//!
//! ENERGY (#192/[P8]): the total energy u0(IEN) is updated by the per-cell magnetic-
//! energy change of the swap, 0.5*(b_new^2 - b_old^2) with b_new = b_old + delta, so the
//! gas internal energy ConsToPrim yields (e_int = E - KE - B^2/2) is INVARIANT under the
//! write-back.  Leaving IEN unchanged (the pre-#192 behaviour) silently fed the field-
//! energy change into e_int with the WRONG SIGN -- cells the field diffuses INTO are
//! cooled by -dB^2/2, and in the cold liner skin / tenuous vacuum gap (B^2/2 >> e_int)
//! that drove e_int negative each step, so the pressure floor refilled it and FABRICATED
//! energy: on the paper-resolution faithful B1 deck this floor pump injected ~4 orders of
//! magnitude more energy than the drive had delivered by t=24 ns and ended in the
//! exponential mass/density runaway documented on #192 (the A100 bisect attributes the
//! runaway to resb alone; fld+mrad and acond stay bounded).  With the swap made
//! energy-consistent the field energy a cell gains arrives via the operator's transport
//! (sourced at the driven boundary, i.e. the circuit does the work) instead of being
//! billed to the local gas.  The net field energy the super-step DISSIPATES is dropped
//! (not deposited as heat): Ohmic/Joule heating of the skin is a one-signed, stabilising
//! omission deferred to a follow-up (it needs the eta J^2 split the RKL2 composite does
//! not expose); see ADR-0015.  #193 adds that heat back -- gated on `resb_deposit_heat`
//! (default off => this #192 behaviour byte-identical): when on, the per-cell field-
//! energy decrease 0.5*(b_old^2 - b_new^2) the resb write removed is deposited as Ohmic
//! heat on BOTH u0(IEN) (so E_tot is conserved) and the electron scalar u0(nmhd) (so the
//! electrons, not the ions, are heated).  Depositing the operator's own magnetic-energy
//! decrease keeps the heat centring-matched to the field-energy drop, so no energy leaks
//! and the #192 pump is not re-introduced.

void MHD::CoupleResbBphiToB0() {
  CoupleResbBphiToB0(DvceArray4D<Real>());
}

//! #280 overload: a non-empty `qheat` (per-cell Ohmic heat from
//! ResistiveBphiOperator::OhmicHeat) replaces the field-energy-drop deposit when
//! resb_deposit_heat is on.  The column's phi-mean of qheat is deposited in every phi
//! cell (the operator acts on the phi-mean field, as for the increment delta).
void MHD::CoupleResbBphiToB0(const DvceArray4D<Real> &qheat) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  Real inv_nphi = 1.0/static_cast<Real>(je - js + 1);
  auto bph = bphi;
  auto b2f = b0.x2f;
  auto u = u0;
  // #193: when on, deposit the resistively-dissipated field energy as Ohmic heat on the
  // electron internal-energy scalar (rides u0(nmhd), ADR-0002); off => #192 byte-ident.
  const bool deposit = resb_deposit_heat;
  const int eele_idx = nmhd;
  const bool face = (qheat.size() > 0);   // #280 local Ohmic heat supplied
  auto qh = qheat;
  par_for("resb_b0_out", DevExeSpace(), 0, nmb1, ks, ke, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int i) {
    // phi-averaged old face value and diffused new value over the active phi cells: the
    // increment applied is phi-uniform, so the write cannot change (1/r) dB_phi/dphi and
    // div(B) is preserved by construction (#192).
    Real old_sum = 0.0, new_sum = 0.0;
    for (int j = js; j <= je; ++j) {
      old_sum += b2f(m,k,j,i);
      new_sum += bph(m,0,k,j,i);
    }
    const Real delta = (new_sum - old_sum)*inv_nphi;
    Real qface = 0.0;
    if (face) {
      for (int j = js; j <= je; ++j) { qface += qh(m,k,j,i); }
      qface *= inv_nphi;
    }
    // shift every x2-face of the column by the same delta (active lower faces js..je plus
    // the je+1 top face), billing each cell the magnetic-energy change of its own face.
    for (int j = js; j <= je; ++j) {
      const Real b_old = b2f(m,k,j,i);
      const Real b_new = b_old + delta;
      u(m,IEN,k,j,i) += 0.5*(b_new*b_new - b_old*b_old);
      b2f(m,k,j,i) = b_new;
      // #193 (default): deposit the magnetic-energy DECREASE of this cell's own face,
      // q = 0.5*(b_old^2 - b_new^2) (the exact negative of the swap bill just applied).
      // #280: this is Ohmic heat MINUS the Poynting-flux divergence, so it is right in
      // total but not per cell, and negative where the field diffuses in; the opt-in
      // resb_heat_face_split deposits the local face Ohmic heat instead.  Depositing the
      // operator's OWN field-energy decrease (rather than an independently discretised
      // eta*J^2) makes the heat match the field-energy
      // drop by construction -- so total energy is conserved exactly and the #192 PUMP is
      // not re-introduced.  Add to BOTH total energy (restores E_tot) and the electron
      // scalar (heats electrons); ions, recovered by subtraction, are unchanged.
      if (deposit) {
        // #280: the local face Ohmic heat when supplied (see the overload note above)
        const Real q = face ? qface : 0.5*(b_old*b_old - b_new*b_new);
        u(m,IEN,k,j,i)      += q;
        u(m,eele_idx,k,j,i) += q;
      }
    }
    b2f(m,k,je+1,i) += delta;
  });
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::StrangParabolicHalf
//! \brief Advance every per-field composite parabolic operator (#114) by ONE RKL2 super-
//! step over HALF the hyperbolic dt (#115/[B2], ADR-0009).  Registered in BOTH the
//! "before_timeintegrator" and "after_timeintegrator" slots, so the halves Strang-wrap
//! the hyperbolic update: (1/2 STS) . hydro . (1/2 STS).  Each composite owns the global
//! min-dt MPI all-reduce, so every rank derives the same stage count per field.  Runs
//! only when `<mhd> strang_split` is on (else the individual full-step operator tasks
//! run instead); a no-op when no composite is registered.

TaskStatus MHD::StrangParabolicHalf(Driver *pdrive, int stage) {
  const Real half_dt = 0.5*pmy_pack->pmesh->dt;
  const int ncomp = static_cast<int>(strang_comps.size());
  for (int n = 0; n < ncomp; ++n) {
    DvceArray5D<Real> *field = nullptr;
    switch (strang_field_ids[n]) {
      case SF_ERAD:   field = &erad;    break;
      case SF_ERADMG: field = &erad_mg; break;
      case SF_U0:     field = &u0;      break;
      case SF_BPHI:   field = &bphi;    break;
      default: break;
    }
    if (field != nullptr) {
      // #181/[P7a], ADR-0012 gap a: the resb B_phi composite optionally diffuses the live
      // driven b0.x2f (copy-in before / write-back after this HALF super-step), so each
      // Strang half acts on the *driving* field.  Off by default => byte-identical.  It
      // runs through the shared ResbSuperstep (copy-in, eta refresh, step, write-back,
      // #280 Ohmic split), exactly as the Lie task does.
      if (strang_field_ids[n] == SF_BPHI) {
        ResbSuperstep(pdrive->pparabolic, *strang_comps[n], half_dt);
        continue;
      }
      // #204: refresh the per-cell grey chi(rho,Te) from the live state once per
      // Strang half super-step (the erad composite wraps pfld_op).
      if (strang_field_ids[n] == SF_ERAD && fld_opacity_local) { RefreshFldLocalChi(); }
      // #330: the implicit grey FLD replaces this composite's RKL2 half (the erad
      // composite holds pfld_op alone)
      if (strang_field_ids[n] == SF_ERAD && pfld_imp != nullptr) {
        AdvanceFLD(pdrive, half_dt);
        continue;
      }
      // #217: refresh the per-cell multigroup chi_g(rho,Te) once per Strang half.
      if (strang_field_ids[n] == SF_ERADMG && mgfld_opacity_local) {
        RefreshMgfldLocalChi();
      }
      parabolic::OperatorSplitStep(pdrive->pparabolic, *strang_comps[n], *field, half_dt);
    }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::MatterRadCouplingHalf
//! \brief One per-cell point-implicit (backward-Euler) matter-radiation coupling step
//! over HALF the hyperbolic dt (#115/[B2], reusing the #23 kernel).  Exchanges energy
//! between the grey radiation field `erad` and the gas internal energy (u0 IEN), driving
//! each cell toward radiative equilibrium a*T^4 = E_r, conserving E_r + e_gas exactly
//! (the "species split").  This is the local, point-stiff partner of the FLD spatial
//! diffusion; it is wrapped OUTSIDE the RKL2 super-step (half a step each Strang side),
//! so it is applied exactly twice per timestep -- NOT inflated by the substage count `s`.
//! No-op unless `<mhd> mrad_coupling` is on (and grey FLD is active).
//! With `<mhd> mrad_ele_energy` (#233) the exchange is with the ELECTRONS: solved on T_e
//! with the electron heat capacity and applied to e_ele as well as E (e_ion untouched).

TaskStatus MHD::MatterRadCouplingHalf(Driver *pdrive, int stage) {
  if (!mrad_coupling || pfld_op == nullptr) { return TaskStatus::complete; }
  const Real half_dt = 0.5*pmy_pack->pmesh->dt;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto u   = u0;
  auto er  = erad;
  auto bcc = bcc0;
  const Real chia = mrad_chi_a, cv = mrad_cv, arad = mrad_arad, cl = mrad_clight;
  // EOS-aware heat capacity (#183/[P7c], ADR-0012 gap c): on the faithful tabulated path
  // read c_v from the same tabulated closure ConsToPrim2T uses, instead of the constant
  // placeholder.  The electron internal energy density rides scalar 0 (index nmhd).
  const bool eos_aware = mrad_eos_aware;
  // #204: per-cell Planck chi_a(rho,Te) (grey Planck mean of the shared opacity table)
  // in place of the frozen constant -- the vacuum gap stops exchanging at solid opacity.
  const bool opac_local = mrad_opacity_local;
  const Real dens_cgs = fld_opac_dens_cgs, len_cgs = fld_opac_len_cgs;
  auto opac = fld_opac_tbl;
  const int eele_idx = nmhd;
  auto tbl = pmy_pack->pmhd->eos_tbl;
  // #233: exchange with the ELECTRONS (T_e, C_e) and apply it to e_ele as well as E.
  const bool to_ele = mrad_ele_energy;
  // #397: strang_order = 2 -> TR-BDF2 over the half step (utils/trbdf2.hpp), falling
  // back per cell to the backward-Euler step below when a stage state is not positive
  const bool order2 = (strang_order == 2);
  par_for("mrad_cpl", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // per-cell Planck chi_a at the electron energy density ee (opac_local => table)
    auto chi_at = [&](const Real rho_c, const Real ee) {
      Real te = tbl.Te(rho_c, ee/rho_c);
      Real rho_cgs = rho_c*dens_cgs;
      Real kap = radiationfld::GreyPlanckMean(opac, rho_cgs, te, 1.0);
      Real ch = op_si_calib::OpacityCodeFromCgs(kap, rho_cgs, len_cgs);
      return (ch > 0.0) ? ch : 0.0;
    };
    // stage states y = (E_r, matter energy): E_r >= 0 and the matter energy above
    // e_min (0, or the table floor rho e_e(rho, T_min) on the tabulated electron path,
    // which the BE table solve never goes below)
    Real e_min = 0.0;
    auto admissible = [&](const Real *y) {
      return Kokkos::isfinite(y[0]) && Kokkos::isfinite(y[1]) && (y[0] >= 0.0) &&
             (y[1] > e_min);
    };
    if (to_ele) {
      Real rho = u(m,IDN,k,j,i);
      Real e_ele = u(m,eele_idx,k,j,i);
      // no gas or no electron energy (vacuum floor): no exchange
      if (!(rho > 0.0) || !(e_ele > 0.0)) { return; }
      if (order2) {
        if (eos_aware) { e_min = rho*tbl.EnergyEle(rho, tbl.TempMin()); }
        // BE stage on y = (E_r, e_ele) from `st`: X = Phi(X), Phi(X) = the BE exchange
        // with chi_a at the solution, chi_a(e_ele - X) (opac_local).  Phi is monotone in
        // chi_a and lies between 0 (chi_a = 0) and X_eq (chi_a -> inf, full relaxation),
        // so X - Phi(X) changes sign on [0, X_eq]: solved there by the Illinois method
        // (bracketed, utils/trbdf2.hpp).  Without opac_local chi_a is fixed: one solve.
        auto exch = [&](const Real *st, const Real ch, const Real tau, Real &x) {
          if (eos_aware) {
            x = radiationfld::ElectronRadiationExchangeTable(tbl, rho, st[1], st[0], ch,
                                                             cl, arad, tau);
            return true;
          }
          Real ern, emn;
          bool ok = radiationfld::PointImplicitElectronRadiationCoupling(st[0], st[1],
                        cv, ch, cl, arad, tau, ern, emn);
          x = ern - st[0];
          return ok;
        };
        auto be = [&](const Real *st, const Real *, const Real tau, Real *out) {
          Real x;
          if (!opac_local) {
            if (!exch(st, chia, tau, x)) { return false; }
          } else {
            Real xeq;
            if (!exch(st, trbdf2::kHugeDepth/(tau*cl), tau, xeq)) { return false; }
            auto gfun = [&](const Real xx, Real &gx) {
              Real ee = st[1] - xx;
              if (!(ee > 0.0)) { return false; }
              Real ph;
              if (!exch(st, chi_at(rho, ee), tau, ph)) { return false; }
              gx = xx - ph;
              return true;
            };
            if (!trbdf2::SolveBracketed(gfun, 0.0, xeq, x)) { return false; }
          }
          out[0] = st[0] + x;
          out[1] = st[1] - x;
          return true;
        };
        Real y0[2] = {er(m,0,k,j,i), e_ele}, y1[2];
        if (trbdf2::Step<2>(2, y0, half_dt, be, admissible, y1)) {
          Real exch = y1[0] - y0[0];   // applied once, equal and opposite
          er(m,0,k,j,i)       += exch;
          u(m,eele_idx,k,j,i) -= exch;
          u(m,IEN,k,j,i)      -= exch;
          return;
        }
        // not admissible: the first-order backward-Euler step below for this cell
      }
      Real chia_cell = chia;
      if (opac_local) {   // per-cell Planck mean at the table T_e (opac_local => table)
        Real te = tbl.Te(rho, e_ele/rho);
        Real rho_cgs = rho*dens_cgs;
        Real kap = radiationfld::GreyPlanckMean(opac, rho_cgs, te, 1.0);
        Real ch = op_si_calib::OpacityCodeFromCgs(kap, rho_cgs, len_cgs);
        chia_cell = (ch > 0.0) ? ch : 0.0;       // no exchange for degenerate lookups
      }
      // energy the electrons give to the radiation over the half step.  Tabulated: the
      // backward-Euler balance solved on the table's own e_e(rho,T) (no linearisation,
      // e_ele stays on the table).  Ideal: the linear closure e_ele = c_v T_e with the
      // constant placeholder c_v, where the closed-form quartic is exact.
      Real exch;
      if (eos_aware) {
        exch = radiationfld::ElectronRadiationExchangeTable(tbl, rho, e_ele,
                   er(m,0,k,j,i), chia_cell, cl, arad, half_dt);
      } else {
        Real e_rad_new, e_mat_new;
        radiationfld::PointImplicitElectronRadiationCoupling(er(m,0,k,j,i), e_ele, cv,
            chia_cell, cl, arad, half_dt, e_rad_new, e_mat_new);
        exch = e_rad_new - er(m,0,k,j,i);
      }
      // the same amount leaves e_ele and E and enters E_r: E_gas + E_rad conserved
      er(m,0,k,j,i)       += exch;
      u(m,eele_idx,k,j,i) -= exch;
      u(m,IEN,k,j,i)      -= exch;
      return;
    }
    // recover the gas INTERNAL energy density (subtract kinetic + magnetic) so coupling
    // exchanges only thermal energy; momentum/B are untouched by the local exchange.
    Real rho = u(m,IDN,k,j,i);
    Real mx = u(m,IM1,k,j,i), my = u(m,IM2,k,j,i), mz = u(m,IM3,k,j,i);
    Real ke_d = (rho > 0.0) ? 0.5*(mx*mx + my*my + mz*mz)/rho : 0.0;
    Real bx = bcc(m,IBX,k,j,i), by = bcc(m,IBY,k,j,i), bz = bcc(m,IBZ,k,j,i);
    Real me_d = 0.5*(bx*bx + by*by + bz*bz);
    Real e_gas = u(m,IEN,k,j,i) - ke_d - me_d;
    // per-cell heat capacity: tabulated closure (volumetric c_v = rho*(c_v,e + c_v,i) at
    // inverted electron/ion temperatures) when EOS-aware, else the constant placeholder.
    // Per-cell Planck chi_a(rho,Te) when opacity-local (#204), else the constant.
    Real cv_cell = cv;
    Real chia_cell = chia;
    if ((eos_aware || opac_local) && rho > 0.0) {
      Real e_ele = u(m,eele_idx,k,j,i);          // electron internal energy density
      Real te = tbl.Te(rho, e_ele/rho);
      if (eos_aware) {
        Real e_ion = e_gas - e_ele;              // ion energy by subtraction (ADR-0002)
        Real ti = tbl.Ti(rho, e_ion/rho);
        cv_cell = rho*(tbl.CvEle(rho, te) + tbl.CvIon(rho, ti));  // specific->volumetric
      }
      if (opac_local) {
        Real rho_cgs = rho*dens_cgs;
        Real kap = radiationfld::GreyPlanckMean(opac, rho_cgs, te, 1.0);
        Real ch = op_si_calib::OpacityCodeFromCgs(kap, rho_cgs, len_cgs);
        chia_cell = (ch > 0.0) ? ch : 0.0;       // no exchange for degenerate lookups
      }
    }
    // #377: the grey closure is e = c_v T, so exchange only the THERMAL part: the
    // density-only cold energy rho*phi(rho) (0 unless eos_cold_start) is set aside, on
    // both the TR-BDF2 (#397) and the backward-Euler path below.
    Real e_cold = (eos_aware && rho > 0.0) ? rho*tbl.ColdEnergy(rho) : 0.0;
    if (order2 && (e_gas > 0.0)) {
      // #397: TR-BDF2 on y = (E_r, e_gas).  e_ele is untouched on this path, so T_e and
      // chi_a stay fixed; the EOS-aware c_v depends on e_ion = e_gas - e_ele and is taken
      // from `cf`, then iterated to c_v(result).  y[1] is the THERMAL e_gas - e_cold
      // (#377); the ion energy is y[1] + e_cold - e_ele.
      const Real e_ele_c = u(m,eele_idx,k,j,i);
      auto cv_at = [&](const Real eg) {
        Real te = tbl.Te(rho, e_ele_c/rho);
        Real ti = tbl.Ti(rho, (eg + e_cold - e_ele_c)/rho);
        return rho*(tbl.CvEle(rho, te) + tbl.CvIon(rho, ti));
      };
      // EOS-aware: the ion energy e_gas - e_ele must stay positive in every stage
      if (eos_aware) { e_min = e_ele_c - e_cold; }
      // Picard on c_v (no monotone bracket here: the 1T EOS-aware closure e = c_v T is
      // the #183 placeholder); a stage that does not converge falls back to BE
      auto be = [&](const Real *st, const Real *cf, const Real tau, Real *out) {
        const int npass = eos_aware ? trbdf2::kMaxPass : 1;
        Real ecf = cf[1], cv_last = -1.0;
        for (int p = 0; p < npass; ++p) {
          Real cvp = eos_aware ? cv_at(ecf) : cv;
          if (p > 0 && Kokkos::fabs(cvp - cv_last) <= trbdf2::kCoefTol*cvp) {
            return true;
          }
          cv_last = cvp;
          if (!radiationfld::PointImplicitGreyCoupling(st[0], st[1], cvp, chia_cell, cl,
                  arad, tau, out[0], out[1])) { return false; }
          if (!(out[1] > 0.0)) { return false; }
          ecf = out[1];
        }
        return !eos_aware;
      };
      Real y0[2] = {er(m,0,k,j,i), e_gas - e_cold}, y1[2];
      if (trbdf2::Step<2>(2, y0, half_dt, be, admissible, y1)) {
        Real exch = y1[0] - y0[0];
        er(m,0,k,j,i) += exch;
        u(m,IEN,k,j,i) = (e_gas - exch) + ke_d + me_d;
        return;
      }
    }
    Real e_rad_new, e_gas_new;
    radiationfld::PointImplicitGreyCoupling(er(m,0,k,j,i), e_gas - e_cold, cv_cell,
                                            chia_cell, cl, arad, half_dt, e_rad_new,
                                            e_gas_new);
    if (e_cold != 0.0) { e_gas_new += e_cold; }
    er(m,0,k,j,i) = e_rad_new;
    u(m,IEN,k,j,i) = e_gas_new + ke_d + me_d;
  });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::MatterRadCouplingMGHalf
//! \brief #230: one per-cell backward-Euler MULTIGROUP matter-radiation coupling step
//! over HALF the hyperbolic dt, the multigroup partner of MatterRadCouplingHalf.  Each
//! group relaxes toward its slice of the Planck spectrum at the matter temperature,
//!     dE_g/dt = c chi_P,g (B_g(T) - E_g),  B_g = a T^4 [F(x_{g+1}) - F(x_g)],
//! with the matter losing what the groups gain, so sum_g E_g + E is conserved per cell.
//! Matter target: e_gas = E - KE - ME (1T), or with `mgfld_ele_energy` the electrons
//! (e_ele and E; e_ion untouched).  Closure: ideal -- e = c_v T with constant mgfld_cv
//! (the arrowhead solve, MultigroupArrowheadCoupling, without the e-i term: #234 owns
//! that); tabulated_3t (`mgfld_eos_aware`) -- the table's own e_e(rho,T) with no
//! linearisation (MultigroupElectronExchangeTable).  No-op unless `mgfld_coupling`.

TaskStatus MHD::MatterRadCouplingMGHalf(Driver *, int) {
  if (!mgfld_coupling || pmg_op == nullptr) { return TaskStatus::complete; }
  const Real half_dt = 0.5*pmy_pack->pmesh->dt;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto u = u0;
  auto b = b0;
  auto er = erad_mg;
  auto gbnd = mg_cpl_bounds;
  auto chi = mg_cpl_chi;
  auto tbl = eos_tbl;
  const int ng = pmg_op->ngroups();
  const int eele_idx = nmhd;
  const bool to_ele = mgfld_ele_energy, tab = mgfld_eos_aware;
  const Real cv = mgfld_cv, arad = mgfld_arad, kb = mgfld_kboltz;
  const Real cl = pmg_op->c_light();
  if (strang_order == 2) {   // #397: TR-BDF2 half step (its own kernel)
    MatterRadCouplingMGTRBDF2(half_dt);
    return TaskStatus::complete;
  }
  par_for("mrad_mg_cpl", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u(m,IDN,k,j,i);
    Real eold[radiationfld::kMaxCoupledGroups], enew[radiationfld::kMaxCoupledGroups];
    for (int g = 0; g < ng; ++g) { eold[g] = er(m,g,k,j,i); }
    // matter energy the coupling acts on
    Real e_mat;
    if (to_ele) {
      e_mat = u(m,eele_idx,k,j,i);
    } else {
      Real mx = u(m,IM1,k,j,i), my = u(m,IM2,k,j,i), mz = u(m,IM3,k,j,i);
      Real ke_d = (rho > 0.0) ? 0.5*(mx*mx + my*my + mz*mz)/rho : 0.0;
      Real bx = 0.5*(b.x1f(m,k,j,i) + b.x1f(m,k,j,i+1));
      Real by = 0.5*(b.x2f(m,k,j,i) + b.x2f(m,k,j+1,i));
      Real bz = 0.5*(b.x3f(m,k,j,i) + b.x3f(m,k+1,j,i));
      e_mat = u(m,IEN,k,j,i) - ke_d - 0.5*(bx*bx + by*by + bz*bz);
    }
    if (!(rho > 0.0) || !(e_mat > 0.0)) { return; }   // vacuum / floor: no exchange
    // X = energy the matter gives to the radiation over the half step
    Real x = 0.0;
    if (tab) {
      x = radiationfld::MultigroupElectronExchangeTable(tbl, rho, e_mat, ng, eold,
              gbnd.data(), chi.data(), cl, arad, kb, half_dt, enew);
    } else {
      Real e_new, e_ion_dummy;
      bool ok = radiationfld::MultigroupArrowheadCoupling(ng, eold, gbnd.data(),
                    chi.data(), e_mat, 0.0, cv, 0.0, cl, arad, kb, 0.0, half_dt, enew,
                    e_new, e_ion_dummy);
      if (!ok) { return; }
      for (int g = 0; g < ng; ++g) { x += enew[g] - eold[g]; }
    }
    if (x == 0.0) { return; }
    for (int g = 0; g < ng; ++g) { er(m,g,k,j,i) = enew[g]; }
    if (to_ele) { u(m,eele_idx,k,j,i) -= x; }
    u(m,IEN,k,j,i) -= x;
  });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::MatterRadCouplingMGTRBDF2
//! \brief #397 (strang_order = 2): the multigroup coupling half step of
//! MatterRadCouplingMGHalf as one TR-BDF2 step (utils/trbdf2.hpp) on
//! y = (E_0..E_{ng-1}, e_mat), with the same BE stage solvers (arrowhead / table).  The
//! per-group chi is frozen (mg_cpl_chi), so each stage is one exact solve.  A cell whose
//! stage state leaves the admissible set (E_g < 0, e_mat <= 0 or, tabulated, below the
//! table floor) takes the BE half step, the strang_order = 1 result.  A separate kernel
//! so the default kernel keeps its small per-thread footprint.

void MHD::MatterRadCouplingMGTRBDF2(const Real half_dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto u = u0;
  auto b = b0;
  auto er = erad_mg;
  auto gbnd = mg_cpl_bounds;
  auto chi = mg_cpl_chi;
  auto tbl = eos_tbl;
  const int ng = pmg_op->ngroups();
  const int eele_idx = nmhd;
  const bool to_ele = mgfld_ele_energy, tab = mgfld_eos_aware;
  const Real cv = mgfld_cv, arad = mgfld_arad, kb = mgfld_kboltz;
  const Real cl = pmg_op->c_light();
  par_for("mrad_mg_cpl2", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    constexpr int NY = radiationfld::kMaxCoupledGroups + 1;
    Real rho = u(m,IDN,k,j,i);
    Real e_mat;
    if (to_ele) {
      e_mat = u(m,eele_idx,k,j,i);
    } else {
      Real mx = u(m,IM1,k,j,i), my = u(m,IM2,k,j,i), mz = u(m,IM3,k,j,i);
      Real ke_d = (rho > 0.0) ? 0.5*(mx*mx + my*my + mz*mz)/rho : 0.0;
      Real bx = 0.5*(b.x1f(m,k,j,i) + b.x1f(m,k,j,i+1));
      Real by = 0.5*(b.x2f(m,k,j,i) + b.x2f(m,k,j+1,i));
      Real bz = 0.5*(b.x3f(m,k,j,i) + b.x3f(m,k+1,j,i));
      e_mat = u(m,IEN,k,j,i) - ke_d - 0.5*(bx*bx + by*by + bz*bz);
    }
    if (!(rho > 0.0) || !(e_mat > 0.0)) { return; }   // vacuum / floor: no exchange
    // BE stage from st over tau (the strang_order = 1 solvers)
    auto be = [&](const Real *st, const Real *, const Real tau, Real *out) {
      if (tab) {
        Real xs = radiationfld::MultigroupElectronExchangeTable(tbl, rho, st[ng], ng,
                      st, gbnd.data(), chi.data(), cl, arad, kb, tau, out);
        out[ng] = st[ng] - xs;
        return true;
      }
      Real e_ion_dummy;
      return radiationfld::MultigroupArrowheadCoupling(ng, st, gbnd.data(), chi.data(),
                 st[ng], 0.0, cv, 0.0, cl, arad, kb, 0.0, tau, out, out[ng],
                 e_ion_dummy);
    };
    const Real e_min = tab ? rho*tbl.EnergyEle(rho, tbl.TempMin()) : 0.0;
    auto admissible = [&](const Real *y) {
      for (int g = 0; g < ng; ++g) {
        if (!Kokkos::isfinite(y[g]) || !(y[g] >= 0.0)) { return false; }
      }
      return Kokkos::isfinite(y[ng]) && (y[ng] > e_min);
    };
    Real y0[NY], y1[NY];
    for (int g = 0; g < ng; ++g) { y0[g] = er(m,g,k,j,i); }
    y0[ng] = e_mat;
    if (!trbdf2::Step<NY>(ng + 1, y0, half_dt, be, admissible, y1)) {
      // the first-order BE half step (as MatterRadCouplingMGHalf, strang_order = 1)
      if (!be(y0, y0, half_dt, y1)) { return; }
    }
    // the matter loses what the groups gain (sum_g E_g + E conserved)
    Real x = 0.0;
    for (int g = 0; g < ng; ++g) { x += y1[g] - y0[g]; }
    if (x == 0.0) { return; }
    for (int g = 0; g < ng; ++g) { er(m,g,k,j,i) = y1[g]; }
    if (to_ele) { u(m,eele_idx,k,j,i) -= x; }
    u(m,IEN,k,j,i) -= x;
  });
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::InitRecv
//! \brief Wrapper task list function to post non-blocking receives (with MPI), and
//! initialize all boundary receive status flags to waiting (with or without MPI).  Note
//! this must be done for communication of BOTH conserved (cell-centered) and
//! face-centered fields AND their fluxes (with SMR/AMR).

TaskStatus MHD::InitRecv(Driver *pdrive, int stage) {
  // post receives for U
  TaskStatus tstat = pbval_u->InitRecv(nmhd+nscalars);
  if (tstat != TaskStatus::complete) return tstat;
  // post receives for B
  tstat = pbval_b->InitRecv(3);
  if (tstat != TaskStatus::complete) return tstat;

  // with SMR/AMR post receives for fluxes of U, always post receives for fluxes of B
  // do not post receives for fluxes when stage < 0 (i.e. ICs)
  if (stage >= 0) {
    // with SMR/AMR, post receives for fluxes of U
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_u->InitFluxRecv(nmhd+nscalars);
      if (tstat != TaskStatus::complete) return tstat;
    }
    // post receives for fluxes of B, which are used even with uniform grids
    tstat = pbval_b->InitFluxRecv(3);
    if (tstat != TaskStatus::complete) return tstat;
  }

  // with orbital advection post receives for U and B
  if (porb_u != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_u->shearing_box_r_phi)) {
      tstat = porb_u->InitRecv();
      if (tstat != TaskStatus::complete) return tstat;
      tstat = porb_b->InitRecv();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  // with shearing box boundaries calculate x2-distance x1-boundaries have sheared and
  // with MPI post receives for U and B
  if (psbox_u != nullptr) {
    // only execute when (3D OR 2d_r_phi)
    if (pmy_pack->pmesh->three_d || psbox_u->shearing_box_r_phi) {
      Real time = pmy_pack->pmesh->time;
      if (stage == pdrive->nexp_stages) {
        time += pmy_pack->pmesh->dt;
      }
      tstat = psbox_u->InitRecv(time);
      if (tstat != TaskStatus::complete) return tstat;
      tstat = psbox_b->InitRecv(time);
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::CopyCons
//! \brief Simple task list function that copies u0 --> u1, and b0 --> b1 in first stage

TaskStatus MHD::CopyCons(Driver *pdrive, int stage) {
  if (stage == 1) {
    Kokkos::deep_copy(DevExeSpace(), u1, u0);
    Kokkos::deep_copy(DevExeSpace(), b1.x1f, b0.x1f);
    Kokkos::deep_copy(DevExeSpace(), b1.x2f, b0.x2f);
    Kokkos::deep_copy(DevExeSpace(), b1.x3f, b0.x3f);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::Fluxes
//! \brief Wrapper task list function that calls everything necessary to compute fluxes
//! of conserved variables

TaskStatus MHD::Fluxes(Driver *pdrive, int stage) {
  // select which calculate_flux function to call based on rsolver_method
  if (rsolver_method == MHD_RSolver::advect) {
    CalculateFluxes<MHD_RSolver::advect>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::llf) {
    CalculateFluxes<MHD_RSolver::llf>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::hlle) {
    CalculateFluxes<MHD_RSolver::hlle>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::hlld) {
    CalculateFluxes<MHD_RSolver::hlld>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::llf_sr) {
    CalculateFluxes<MHD_RSolver::llf_sr>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::hlle_sr) {
    CalculateFluxes<MHD_RSolver::hlle_sr>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::llf_gr) {
    CalculateFluxes<MHD_RSolver::llf_gr>(pdrive, stage);
  } else if (rsolver_method == MHD_RSolver::hlle_gr) {
    CalculateFluxes<MHD_RSolver::hlle_gr>(pdrive, stage);
  }

  // Add viscous, resistive, heat-flux, etc fluxes
  if (pvisc != nullptr) {
    pvisc->IsotropicViscousFlux(w0, pvisc->nu_iso, peos->eos_data, uflx);
  }
  if ((presist != nullptr) && (peos->eos_data.is_ideal)) {
    presist->OhmicEnergyFlux(b0, uflx);
  }
  if (pcond != nullptr) {
    pcond->AddHeatFlux(w0, peos->eos_data, uflx);
  }

  // call FOFC if necessary
  if (use_fofc) {
    FOFC(pdrive, stage);
  } else if (pmy_pack->pcoord->is_general_relativistic) {
    if (pmy_pack->pcoord->coord_data.bh_excise) {
      FOFC(pdrive, stage);
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::SendFlux
//! \brief Wrapper task list function to pack/send restricted values of fluxes of
//! conserved variables at fine/coarse boundaries

TaskStatus MHD::SendFlux(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  // Only execute BoundaryValues function with SMR/SMR
  if (pmy_pack->pmesh->multilevel)  {
    tstat = pbval_u->PackAndSendFluxCC(uflx);
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RecvFlux
//! \brief Wrapper task list function to recv/unpack restricted values of fluxes of
//! conserved variables at fine/coarse boundaries

TaskStatus MHD::RecvFlux(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  // Only execute BoundaryValues function with SMR/SMR
  if (pmy_pack->pmesh->multilevel) {
    tstat = pbval_u->RecvAndUnpackFluxCC(uflx);
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::HEDSourceStep
//! \brief Apply the gated HED energy sources (srcterms/hed_sources.hpp: laser preheat
//! #235) once per step over [time, time+dt].  Runs in "before_timeintegrator", where
//! pmesh->time is the start of the step and pmesh->dt the step about to be taken.

TaskStatus MHD::HEDSourceStep(Driver *pdrive, int /*stage*/) {
  if (phed == nullptr) { return TaskStatus::complete; }
  if (strang_split && (strang_order == 2)) {
    // #397: first half of the symmetric split, [t, t+dt/2]
    phed->Apply(pmy_pack->pmesh->time, 0.5*pmy_pack->pmesh->dt, pdrive->pparabolic);
    return TaskStatus::complete;
  }
  phed->Apply(pmy_pack->pmesh->time, pmy_pack->pmesh->dt, pdrive->pparabolic);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::HEDSourceHalfAfter
//! \brief #397 (strang_order = 2): second half of the symmetric HED source split,
//! [t+dt/2, t+dt], at the start of "after_timeintegrator" (pmesh->time is still the
//! start of the step there: the driver advances it after this list).  With the first
//! half in HEDSourceStep the source is placed  S(dt/2) . [Strang core] . S(dt/2), so a
//! source that is a function of time and position only (the preheat) is split to second
//! order (Strang 1968).  The burn and alpha sources keep their frozen-T sub-solvers
//! inside each half (first order in their own temperature feedback; see ADR-0009).

TaskStatus MHD::HEDSourceHalfAfter(Driver *pdrive, int /*stage*/) {
  if (phed == nullptr) { return TaskStatus::complete; }
  const Real half = 0.5*pmy_pack->pmesh->dt;
  phed->Apply(pmy_pack->pmesh->time + half, half, pdrive->pparabolic);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::MHDSrcTerms
//! \brief Wrapper task list function to apply source terms to conservative vars
//! Note source terms must be computed using only primitives (w0), as the conserved
//! variables (u0) have already been partially updated when this fn called.

TaskStatus MHD::MHDSrcTerms(Driver *pdrive, int stage) {
  Real beta_dt = (pdrive->beta[stage-1])*(pmy_pack->pmesh->dt);

  // Add physics source terms (must be computed from primitives)
  if (psrc != nullptr) psrc->ApplySrcTerms(w0, peos->eos_data,  beta_dt, u0);

  // Add shearing box source terms for CC MHD variables
  if (psbox_u != nullptr) psbox_u->SourceTermsCC(w0, bcc0, peos->eos_data, beta_dt, u0);

  // Add coordinate source terms in GR.  Again, must be computed with only primitives.
  if (pmy_pack->pcoord->is_general_relativistic &&
      !pmy_pack->pcoord->is_dynamical_relativistic) {
    pmy_pack->pcoord->CoordSrcTerms(w0, bcc0, peos->eos_data, beta_dt, u0);
  } else if (pmy_pack->pcoord->is_dynamical_relativistic) {
    pmy_pack->pdyngr->AddCoordTerms(w0, bcc0, beta_dt, u0, pmy_pack->pmesh->mb_indcs.ng);
  }

  // Add curvilinear (cylindrical) geometric source terms (ADR-0004, #16): the radial
  // centrifugal+pressure+magnetic-hoop-stress source and the angular-momentum-conserving
  // azimuthal source, using the cell-centered field and the x1-flux from the Fluxes task.
  if (pmy_pack->pcoord->coord_system != CoordSystem::cartesian) {
    pmy_pack->pcoord->CoordSrcTermsMHDCyl(w0, bcc0, uflx.x1f, peos->eos_data,
                                          beta_dt, u0);
  }

  // Add the electron PdV (compression-heating) source on the e_ele scalar (#231,
  // ADR-0002).  Gated (default off => byte-identical); computed from the stage
  // primitives like every other source here.
  if (ele_pdv) {
    AddElectronPdVSource(beta_dt);
  }

  // Add user source terms
  if (call_user_srcs && pmy_pack->pmesh->pgen->user_srcs) {
    (pmy_pack->pmesh->pgen->user_srcs_func)(pmy_pack->pmesh, beta_dt);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::EIEquilibrationHalf / EIEquilibrationFull
//! \brief #234: electron-ion temperature equilibration over half (Strang wrap) or a full
//! (Lie path) step.  No-op unless `<mhd> eiq_coupling` is on.

TaskStatus MHD::EIEquilibrationHalf(Driver *, int) {
  if (eiq_coupling) { ApplyEIEquilibration(0.5*pmy_pack->pmesh->dt); }
  return TaskStatus::complete;
}

TaskStatus MHD::EIEquilibrationFull(Driver *, int) {
  if (eiq_coupling) { ApplyEIEquilibration(pmy_pack->pmesh->dt); }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::ApplyEIEquilibration
//! \brief Point-implicit e-i exchange over `dt` in every active cell (eos/
//! ei_equilibration.hpp): X = dt K (T_e - T_i)/(1 + dt K (1/C_e + 1/C_i)) moves from
//! e_ele to the ions (E untouched, so e_ion = E - KE - ME - e_ele gains it).  Tabulated:
//! T_e, T_i, Zbar, c_v,s from the table, X capped at the exchange that equalises the
//! table temperatures.  Ideal: the species code temperatures f_s (gamma-1) e_s/rho.

void MHD::ApplyEIEquilibration(const Real dt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb1 = pmy_pack->nmb_thispack - 1;
  auto u = u0;
  auto b = b0;   // face fields: bcc0 can be stale here (e.g. after the resb write-back)
  const int eele_idx = nmhd;
  const bool tab = peos->eos_data.is_tabulated;
  auto tbl = eos_tbl;
  const eiq::EIQParams par = eiq_par;
  const Real gm1 = peos->eos_data.gamma - 1.0;
  const Real fe = eiq_f_ele, fi = eiq_f_ion;
  // #397: TR-BDF2 (only on the Strang path with strang_order = 2; the Lie full step and
  // the default keep the backward-Euler step below)
  const bool order2 = strang_split && (strang_order == 2);
  par_for("ei_equil", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u(m,IDN,k,j,i);
    if (!(rho > 0.0)) return;
    Real e_ele = u(m,eele_idx,k,j,i);
    Real ke_d = 0.5*(SQR(u(m,IM1,k,j,i)) + SQR(u(m,IM2,k,j,i)) + SQR(u(m,IM3,k,j,i)))/rho;
    // magnetic energy from the face-averaged field, as ConsToPrim does
    Real bx = 0.5*(b.x1f(m,k,j,i) + b.x1f(m,k,j,i+1));
    Real by = 0.5*(b.x2f(m,k,j,i) + b.x2f(m,k,j+1,i));
    Real bz = 0.5*(b.x3f(m,k,j,i) + b.x3f(m,k+1,j,i));
    Real me_d = 0.5*(bx*bx + by*by + bz*bz);
    Real e_ion = u(m,IEN,k,j,i) - ke_d - me_d - e_ele;
    if (!(e_ele > 0.0) || !(e_ion > 0.0)) return;   // floors / subtraction noise
    if (order2) {
      // temperatures, heat capacities and exchange coefficient at (ee, ei); false if
      // the state has no exchange (zero Zbar)
      auto coeffs = [&](const Real ee, const Real ei, Real &dtk, Real &rc, Real &kk) {
        Real t_e, t_i, c_e, c_i, z;
        if (tab) {
          t_e = tbl.Te(rho, ee/rho);
          t_i = tbl.Ti(rho, ei/rho);
          c_e = rho*tbl.CvEle(rho, t_e);
          c_i = rho*tbl.CvIon(rho, t_i);
          z = Kokkos::fmax(tbl.Zbar(rho, t_e), par.zbar_floor);
        } else {
          t_e = fe*gm1*ee/rho;
          t_i = fi*gm1*ei/rho;
          c_e = rho/(gm1*fe);
          c_i = rho/(gm1*fi);
          z = par.zbar;
        }
        if (!(z > 0.0) || !(c_e > 0.0) || !(c_i > 0.0)) { return false; }
        dtk = t_e - t_i;
        rc = 1.0/c_e + 1.0/c_i;
        kk = eiq::ExchangeCoeffCode(par, rho, z, t_e, t_i);
        return Kokkos::isfinite(kk) && (kk >= 0.0);
      };
      // BE stage on y = (e_ele, e_ion): the root of F(x) = x - tau K(y') (T_e - T_i)(y'),
      // y' = (e_ele - x, e_ion + x), with K, T and C at y' (utils/trbdf2.hpp,
      // coefficients).  F(0) has the sign of -(T_e - T_i) and F(x_eq) that of x_eq,
      // x_eq the exchange that equalises T_e and T_i, so the root is in [0, x_eq] and BE
      // never crosses T_e = T_i.  Newton from x = 0 with the Jacobian
      // 1 + tau K (1/C_e + 1/C_i) (dK/dT dropped; its first iteration is the first-order
      // path's step) is accepted when it converges without crossing; otherwise the
      // bracketed Illinois solve on [0, x_eq].
      const Real ee_min = tab ? rho*tbl.EnergyEle(rho, tbl.TempMin()) : 0.0;
      const Real ei_min = tab ? rho*tbl.EnergyIon(rho, tbl.TempMin()) : 0.0;
      auto ffun = [&](const Real *st, const Real tau, const Real x, Real &fx, Real &jac) {
        Real ee = st[0] - x, ei = st[1] + x;
        if (!(ee > 0.0) || !(ei > 0.0)) { return false; }
        Real dtk, rc, kk;
        if (!coeffs(ee, ei, dtk, rc, kk)) { return false; }
        fx = x - tau*kk*dtk;
        jac = 1.0 + tau*kk*rc;
        return Kokkos::isfinite(fx);
      };
      auto be = [&](const Real *st, const Real *, const Real tau, Real *out) {
        Real f0, j0;
        if (!ffun(st, tau, 0.0, f0, j0)) { return false; }
        if (f0 == 0.0) { out[0] = st[0]; out[1] = st[1]; return true; }
        // Newton (a few iterations; the usual, non-stiff case)
        Real x = 0.0, fx = f0, jx = j0;
        const Real xtol = trbdf2::kCoefTol*(st[0] + st[1]);
        for (int p = 0; p < 8; ++p) {
          Real dx = -fx/jx;
          x += dx;
          if (!ffun(st, tau, x, fx, jx)) { break; }
          // converged, on the same side of T_e = T_i as the start (-f0 has the sign of
          // T_e - T_i; x - fx = tau K (T_e - T_i) at x)
          if (Kokkos::fabs(dx) <= xtol) {
            if ((x - fx)*(-f0) >= 0.0) {
              out[0] = st[0] - x;
              out[1] = st[1] + x;
              return true;
            }
            break;
          }
        }
        // bracketed solve on [0, x_eq]
        Real xeq;
        if (tab) {
          Real lo = tbl.Te(rho, st[0]/rho), hi = tbl.Ti(rho, st[1]/rho);
          if (lo > hi) { Real t = lo; lo = hi; hi = t; }
          const Real etot = st[0] + st[1];
          for (int it = 0; it < 60; ++it) {
            Real mid = Kokkos::sqrt(lo*hi);
            Real h = rho*(tbl.EnergyEle(rho, mid) + tbl.EnergyIon(rho, mid)) - etot;
            if (h < 0.0) { lo = mid; } else { hi = mid; }
          }
          xeq = st[0] - rho*tbl.EnergyEle(rho, Kokkos::sqrt(lo*hi));
        } else {
          xeq = (fe*st[0] - fi*st[1])/(fe + fi);   // f_e e_e' = f_i e_i'
        }
        auto g = [&](const Real xx, Real &gx) {
          Real jj;
          return ffun(st, tau, xx, gx, jj);
        };
        if (!trbdf2::SolveBracketed(g, 0.0, xeq, x)) { return false; }
        out[0] = st[0] - x;
        out[1] = st[1] + x;
        return true;
      };
      auto admissible = [&](const Real *y) {
        return Kokkos::isfinite(y[0]) && Kokkos::isfinite(y[1]) && (y[0] > ee_min) &&
               (y[1] > ei_min);
      };
      Real y0[2] = {e_ele, e_ion}, y1[2];
      if (trbdf2::Step<2>(2, y0, dt, be, admissible, y1)) {
        // a relaxation must not cross T_e = T_i.  TR-BDF2 can (R(z) < 0) whenever
        // z = tau K (1/C_e + 1/C_i) > 1 + sqrt 2 (linear case), by up to 21% of the
        // gap; there the cell takes BE (which never crosses, and is capped on the
        // table): a first-order step in that stiff range.  The grey
        // and multigroup couplings have no such guard: there the overshoot of a stiff
        // step is the L-stable R(z) >= -0.21 between two energy reservoirs.
        Real d0, d1, rc, kk;
        if (coeffs(y0[0], y0[1], d0, rc, kk) && coeffs(y1[0], y1[1], d1, rc, kk) &&
            (d0*d1 >= 0.0)) {
          u(m,eele_idx,k,j,i) -= (y0[0] - y1[0]);   // E unchanged: e_ion by subtraction
          return;
        }
      }
      // not admissible: the first-order step below for this cell
    }
    Real te, ti, ce, ci, zb;
    if (tab) {
      te = tbl.Te(rho, e_ele/rho);
      ti = tbl.Ti(rho, e_ion/rho);
      ce = rho*tbl.CvEle(rho, te);
      ci = rho*tbl.CvIon(rho, ti);
      zb = Kokkos::fmax(tbl.Zbar(rho, te), par.zbar_floor);
    } else {
      te = fe*gm1*e_ele/rho;
      ti = fi*gm1*e_ion/rho;
      ce = rho/(gm1*fe);
      ci = rho/(gm1*fi);
      zb = par.zbar;
    }
    if (!(zb > 0.0)) return;
    Real kc = eiq::ExchangeCoeffCode(par, rho, zb, te, ti);
    Real x = eiq::PointImplicitExchange(kc, te, ti, ce, ci, dt);
    // a stiff step (dt K (1/C_e + 1/C_i) >= 1 moves the linearised gap by >= 1/2) can
    // overshoot on a nonlinear table: cap it there (cheap skip otherwise)
    bool stiff = (dt*kc*(1.0/ce + 1.0/ci) >= 1.0);
    if (tab && x != 0.0 && stiff) {
      // cap at the exchange that equalises the table temperatures:
      // rho (e_e(T*) + e_i(T*)) = e_ele + e_ion, geometric bisection over [te, ti]
      Real lo = Kokkos::fmin(te, ti), hi = Kokkos::fmax(te, ti);
      const Real etot = e_ele + e_ion;
      for (int it = 0; it < 60; ++it) {
        Real mid = Kokkos::sqrt(lo*hi);
        Real h = rho*(tbl.EnergyEle(rho, mid) + tbl.EnergyIon(rho, mid)) - etot;
        if (h < 0.0) { lo = mid; } else { hi = mid; }
      }
      Real x_eq = e_ele - rho*tbl.EnergyEle(rho, Kokkos::sqrt(lo*hi));
      if (x*x_eq <= 0.0) {
        x = 0.0;                                     // table says already equal
      } else if (Kokkos::fabs(x) > Kokkos::fabs(x_eq)) {
        x = x_eq;
      }
    }
    u(m,eele_idx,k,j,i) -= x;   // E unchanged: the ions gain x by subtraction
  });
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::AddElectronPdVSource
//! \brief Electron PdV (compression-heating) source on the e_ele scalar (#231,
//! ADR-0002): u0(nmhd) += -p_ele * div(v) * bdt per cell, the reversible electron share
//! of the compression work (three_temp::ElectronPdVRate).  div(v) is a central
//! difference of the stage primitives' cell-centred velocities (ghosts are valid: the
//! previous stage's ConsToPrim covered the ghost zones after the boundary exchange).
//! The conserved total u0(IEN) is NEVER touched: the hyperbolic update already advances
//! the total compression work, this source only moves the electron share onto the e_ele
//! partition scalar, and the ion energy recovered by subtraction (IonInternalEnergyMHD)
//! automatically receives the complementary -p_ion div(v) share plus all irreversible
//! (shock) heating -- so total energy is conserved by construction.

void MHD::AddElectronPdVSource(const Real bdt) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nx1 = indcs.nx1;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  // cylindrical (x1=r, x2=phi, x3=z): div(v) = (1/r) d(r v_r)/dr + (1/r) dv_phi/dphi
  //                                            + dv_z/dz
  const bool cyl = (pmy_pack->pcoord->coord_system == CoordSystem::cylindrical);
  auto &size = pmy_pack->pmb->mb_size;
  auto w = w0;
  auto u = u0;
  const int eidx = nmhd;   // e_ele rides passive scalar 0 (ADR-0002)
  const Real gm1 = peos->eos_data.gamma - 1.0;
  // tabulated 3T EOS (#159/#162): close p_ele from the table at the cached derived T_e
  // (filled by the same ConsToPrim that produced the stage primitives).  `derived_te`
  // and `eos_tbl` are only touched when is_tabulated (empty Views otherwise).
  const bool tab = peos->eos_data.is_tabulated;
  auto te = derived_te;
  eos_table_3t::EosTable3T tbl = eos_tbl;   // shallow View copy into the kernel
  int nmb1 = pmy_pack->nmb_thispack - 1;

  par_for("ele_pdv_src", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // central-difference div(v) from the cell-centred stage primitives
    Real divv;
    if (cyl) {
      Real x1min = size.d_view(m).x1min;
      Real x1max = size.d_view(m).x1max;
      Real rm1 = CellCenterX(i-1-is, nx1, x1min, x1max);
      Real r0  = CellCenterX(i-is,   nx1, x1min, x1max);
      Real rp1 = CellCenterX(i+1-is, nx1, x1min, x1max);
      // radial metric term: (1/r) d(r v_r)/dr.  At the r=0 axis the ghost has r<0 and
      // (reflected) v_r<0, so r*v_r extends evenly across the axis -- the symmetric
      // difference stays well-posed without special-casing.
      divv = (rp1*w(m,IVX,k,j,i+1) - rm1*w(m,IVX,k,j,i-1))/(2.0*size.d_view(m).dx1*r0);
      if (multi_d) {   // x2 = phi: (1/r) dv_phi/dphi
        divv += (w(m,IVY,k,j+1,i) - w(m,IVY,k,j-1,i))/(2.0*size.d_view(m).dx2*r0);
      }
      if (three_d) {   // x3 = z
        divv += (w(m,IVZ,k+1,j,i) - w(m,IVZ,k-1,j,i))/(2.0*size.d_view(m).dx3);
      }
    } else {
      divv = (w(m,IVX,k,j,i+1) - w(m,IVX,k,j,i-1))/(2.0*size.d_view(m).dx1);
      if (multi_d) {
        divv += (w(m,IVY,k,j+1,i) - w(m,IVY,k,j-1,i))/(2.0*size.d_view(m).dx2);
      }
      if (three_d) {
        divv += (w(m,IVZ,k+1,j,i) - w(m,IVZ,k-1,j,i))/(2.0*size.d_view(m).dx3);
      }
    }
    // electron pressure: table lookup at the cached derived T_e for the tabulated 3T
    // EOS, else ideal-gamma from the primitive specific scalar e_ele/rho
    Real rho  = w(m,IDN,k,j,i);
    Real pele = tab ? tbl.PressureEle(rho, te(m,0,k,j,i))
                    : gm1*rho*w(m,eidx,k,j,i);
    u(m,eidx,k,j,i) += bdt*three_temp::ElectronPdVRate(pele, divv);
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::SendU_OA
//! \brief Wrapper task list function to pack/send data for orbital advection

TaskStatus MHD::SendU_OA(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (porb_u != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_u->shearing_box_r_phi)) {
      tstat = porb_u->PackAndSendCC(u0);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::RecvU_OA
//! \brief Wrapper task list function to recv/unpack data for orbital advection

TaskStatus MHD::RecvU_OA(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (porb_u != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_u->shearing_box_r_phi)) {
      tstat = porb_u->RecvAndUnpackCC(u0, recon_method);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RestrictU
//! \brief Wrapper task list function to restrict conserved vars

TaskStatus MHD::RestrictU(Driver *pdrive, int stage) {
  // Only execute Mesh function with SMR/AMR
  if (pmy_pack->pmesh->multilevel) {
    pmy_pack->pmesh->pmr->RestrictCC(u0, coarse_u0);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::SendU
//! \brief Wrapper task list function to pack/send cell-centered conserved variables

TaskStatus MHD::SendU(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_u->PackAndSendCC(u0, coarse_u0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RecvU
//! \brief Wrapper task list function to receive/unpack cell-centered conserved variables

TaskStatus MHD::RecvU(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_u->RecvAndUnpackCC(u0, coarse_u0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::SendU_Shr
//! \brief Wrapper task list function to pack/send data for shearing box boundaries

TaskStatus MHD::SendU_Shr(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (psbox_u != nullptr) {
    // only execute when (3D OR 2d_r_phi)
    if (pmy_pack->pmesh->three_d || psbox_u->shearing_box_r_phi) {
      tstat = psbox_u->PackAndSendCC(u0, recon_method);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::RecvU_Shr
//! \brief Wrapper task list function to recv/unpack data for shearing box boundaries
//! Orbital remap is performed in this step.

TaskStatus MHD::RecvU_Shr(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (psbox_u != nullptr) {
    // only execute when (3D OR 2d_r_phi)
    if (pmy_pack->pmesh->three_d || psbox_u->shearing_box_r_phi) {
      tstat = psbox_u->RecvAndUnpackCC(u0);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::EFieldSrc
//! \brief Wrapper task list function to apply source terms to electric field

TaskStatus MHD::EFieldSrc(Driver *pdrive, int stage) {
  if (psbox_b != nullptr) {
    // only execute when (2D)
    if (pmy_pack->pmesh->two_d) {
      psbox_b->SourceTermsFC(b0, efld);
    }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::SendE
//! \brief Wrapper task list function to pack/send fluxes of magnetic fields
//! (i.e. edge-centered electric field E) at MeshBlock boundaries. This is performed both
//! at MeshBlock boundaries at the same level (to keep magnetic flux in-sync on different
//! MeshBlocks), and at fine/coarse boundaries with SMR/AMR using restricted values of E.

TaskStatus MHD::SendE(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  tstat = pbval_b->PackAndSendFluxFC(efld);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RecvE
//! \brief Wrapper task list function to recv/unpack fluxes of magnetic fields
//! (i.e. edge-centered electric field E) at MeshBlock boundaries

TaskStatus MHD::RecvE(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  tstat = pbval_b->RecvAndUnpackFluxFC(efld);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::SendB_OA
//! \brief Wrapper task list function to pack/send data for orbital advection

TaskStatus MHD::SendB_OA(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (porb_b != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_b->shearing_box_r_phi)) {
      tstat = porb_b->PackAndSendFC(b0);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::RecvB_OA
//! \brief Wrapper task list function to recv/unpack data for orbital advection

TaskStatus MHD::RecvB_OA(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (porb_b != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_b->shearing_box_r_phi)) {
      tstat = porb_b->RecvAndUnpackFC(b0, recon_method);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::SendB
//! \brief Wrapper task list function to pack/send face-centered magnetic fields

TaskStatus MHD::SendB(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_b->PackAndSendFC(b0, coarse_b0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RecvB
//! \brief Wrapper task list function to recv/unpack face-centered magnetic fields

TaskStatus MHD::RecvB(Driver *pdrive, int stage) {
  TaskStatus tstat = pbval_b->RecvAndUnpackFC(b0, coarse_b0);
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::SendB_Shr
//! \brief Wrapper task list function to pack/send data for shearing box boundaries

TaskStatus MHD::SendB_Shr(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (psbox_b != nullptr) {
    // only execute when (3D OR 2d_r_phi)
    if (pmy_pack->pmesh->three_d || psbox_b->shearing_box_r_phi) {
      tstat = psbox_b->PackAndSendFC(b0, recon_method);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::RecvB_Shr
//! \brief Wrapper task list function to recv/unpack data for shearing box boundaries
//! Orbital remap is performed in this step.

TaskStatus MHD::RecvB_Shr(Driver *pdrive, int stage) {
  TaskStatus tstat = TaskStatus::complete;
  if (psbox_b != nullptr) {
    // only execute when (3D OR 2d_r_phi)
    if (pmy_pack->pmesh->three_d || psbox_b->shearing_box_r_phi) {
      tstat = psbox_b->RecvAndUnpackFC(b0);
    }
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::ApplyPhysicalBCs
//! \brief Wrapper task list function to call functions that set physical and user BCs

TaskStatus MHD::ApplyPhysicalBCs(Driver *pdrive, int stage) {
  // do not apply BCs if domain is strictly periodic
  if (pmy_pack->pmesh->strictly_periodic) return TaskStatus::complete;

  // physical BCs
  pbval_u->HydroBCs((pmy_pack), (pbval_u->u_in), u0);
  pbval_b->BFieldBCs((pmy_pack), (pbval_b->b_in), b0);

  // user BCs
  if (pmy_pack->pmesh->pgen->user_bcs) {
    (pmy_pack->pmesh->pgen->user_bcs_func)(pmy_pack->pmesh);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskList MHD::Prolongate
//! \brief Wrapper task list function to prolongate conserved (or primitive) variables
//! at fine/coarse bundaries with SMR/AMR

TaskStatus MHD::Prolongate(Driver *pdrive, int stage) {
  if (pmy_pack->pmesh->multilevel) {  // only prolongate with SMR/AMR
    pbval_u->FillCoarseInBndryCC(u0, coarse_u0);
    pbval_b->FillCoarseInBndryFC(b0, coarse_b0);
    // #409: the physical BCs on the coarse level first.  The prolongation slopes of the
    // coarse cell next to a physical face read the coarse ghost across that face, which
    // nothing else writes (after a regrid it held whatever the reused memory held, so
    // the result depended on the MPI layout).  Athena++ order: physical BCs on the
    // coarse level, prolongation, then the fine physical BCs (BoundaryValues::
    // ProlongateBoundaries, Stone et al. 2020, ApJS 249, 4).
    const bool phys = !(pmy_pack->pmesh->strictly_periodic);
    if (phys) {
      pbval_u->HydroBCs((pmy_pack), (pbval_u->u_in), coarse_u0, true);
      pbval_b->BFieldBCs((pmy_pack), (pbval_b->b_in), coarse_b0, true);
    }
    if (pmy_pack->pmesh->pmr->prolong_prims) {
      pbval_u->ConsToPrimCoarseBndry(coarse_u0, coarse_b0, coarse_w0);
      pbval_u->ProlongateCC(w0, coarse_w0);
      pbval_b->ProlongateFC(b0, coarse_b0);
      pbval_u->PrimToConsFineBndry(w0, b0, u0);
    } else {
      pbval_u->ProlongateCC(u0, coarse_u0);
      pbval_b->ProlongateFC(b0, coarse_b0);
    }
    // #409: refill the fine physical ghosts.  ApplyPhysicalBCs ran before this task, when
    // a ghost where a physical face meets a coarse/fine face was copied from a fine
    // ghost the prolongation had not yet written (stale, or reused memory after a
    // regrid).
    if (phys) { (void) ApplyPhysicalBCs(pdrive, stage); }
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RefreshPrimAfterSplit
//! \brief #287: the operator-split tasks (e-i exchange, matter-radiation coupling, the
//! parabolic super-steps, HED sources) update u0/b0 in active cells only and run after
//! the last ConsToPrim.  Refill the ghost zones (the same synchronous sequence as
//! Driver::InitBoundaryValuesAndPrimitives) and recompute w0/bcc0 everywhere, so the
//! next stage-1 Fluxes and any output see the split-updated state.

TaskStatus MHD::RefreshPrimAfterSplit(Driver *pdrive, int /*stage*/) {
  (void) RestrictU(pdrive, 0);
  (void) RestrictB(pdrive, 0);
  (void) InitRecv(pdrive, -1);   // stage < 0 suppresses InitFluxRecv
  (void) SendU(pdrive, 0);
  (void) SendB(pdrive, 0);
  (void) ClearSend(pdrive, -1);
  (void) ClearRecv(pdrive, -1);
  (void) RecvU(pdrive, 0);
  (void) RecvB(pdrive, 0);
  (void) SendU_Shr(pdrive, 0);
  (void) SendB_Shr(pdrive, 0);
  (void) ClearSend(pdrive, -4);
  (void) ClearRecv(pdrive, -4);
  (void) RecvU_Shr(pdrive, 0);
  (void) RecvB_Shr(pdrive, 0);
  (void) ApplyPhysicalBCs(pdrive, 0);
  (void) Prolongate(pdrive, 0);
  (void) ConToPrim(pdrive, 0);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::ConToPrim
//! \brief Wrapper task list function to call ConsToPrim over entire mesh (including gz)

TaskStatus MHD::ConToPrim(Driver *pdrive, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int n1m1 = indcs.nx1 + 2*ng - 1;
  int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng - 1) : 0;
  int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng - 1) : 0;
  peos->ConsToPrim(u0, b0, w0, bcc0, false, 0, n1m1, 0, n2m1, 0, n3m1);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::ClearSend
//! \brief Wrapper task list function that checks all MPI sends have completed. Used in
//! TaskList and in Driver::InitBoundaryValuesAndPrimitives()
//! If stage=(last stage):      clears U, B, Flx_U, Flx_B, U_OA, B_OA, U_Shr, BShr
//! If (last stage)>stage>=(0): clears U, B, Flx_U, Flx_B,             U_Shr, B_Shr
//! If stage=(-1):              clears U, B
//! If stage=(-4):              clears                                 U_Shr, B_Shr

TaskStatus MHD::ClearSend(Driver *pdrive, int stage) {
  TaskStatus tstat;
  if ((stage >= 0) || (stage == -1)) {
    // check sends of U complete
    TaskStatus tstat = pbval_u->ClearSend();
    if (tstat != TaskStatus::complete) return tstat;
    // check sends of B complete
    tstat = pbval_b->ClearSend();
    if (tstat != TaskStatus::complete) return tstat;
  }

  // with SMR/AMR check sends for fluxes of U complete.  Always check sends of E complete
  // do not check flux send for ICs (stage < 0)
  if (stage >= 0) {
    // with SMR/AMR check sends of restricted fluxes of U complete
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_u->ClearFluxSend();
      if (tstat != TaskStatus::complete) return tstat;
    }
    // check sends of restricted fluxes of B complete even for uniform grids
    tstat = pbval_b->ClearFluxSend();
    if (tstat != TaskStatus::complete) return tstat;
  }

  // with orbital advection check sends for U and B complete
  // only execute when (shearing box defined) AND (last stage) AND (3D OR 2d_r_phi)
  if (porb_u != nullptr) {
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_u->shearing_box_r_phi)) {
      tstat = porb_u->ClearSend();
      if (tstat != TaskStatus::complete) return tstat;
      tstat = porb_b->ClearSend();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  // with shearing box boundaries check sends of U and B complete
  if (psbox_u != nullptr) {
    // only execute when (stage>=0 or -4) AND (3D OR 2d_r_phi)
    if (((stage >= 0) || (stage == -4)) &&
        (pmy_pack->pmesh->three_d || psbox_u->shearing_box_r_phi)) {
      tstat = psbox_u->ClearSend();
      if (tstat != TaskStatus::complete) return tstat;
      tstat = psbox_b->ClearSend();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::ClearRecv
//! \brief Wrapper task list function that checks all MPI receives have completed. Used in
//! TaskList and in Driver::InitBoundaryValuesAndPrimitives()
//! If stage=(last stage):      clears U, B, Flx_U, Flx_B, U_OA, B_OA, U_Shr, BShr
//! If (last stage)>stage>=(0): clears U, B, Flx_U, Flx_B,             U_Shr, B_Shr
//! If stage=(-1):              clears U, B
//! If stage=(-4):              clears                                 U_Shr, B_Shr

TaskStatus MHD::ClearRecv(Driver *pdrive, int stage) {
  TaskStatus tstat;
  if ((stage >= 0) || (stage == -1)) {
    // check receives of U complete
    tstat = pbval_u->ClearRecv();
    if (tstat != TaskStatus::complete) return tstat;
    // check receives of B complete
    tstat = pbval_b->ClearRecv();
    if (tstat != TaskStatus::complete) return tstat;
  }

  // with SMR/AMR check recvs for fluxes of U complete.  Always check recvs of E complete
  // do not check flux receives when stage < 0 (i.e. ICs)
  if (stage >= 0) {
    // with SMR/AMR check receives of restricted fluxes of U complete
    if (pmy_pack->pmesh->multilevel) {
      tstat = pbval_u->ClearFluxRecv();
      if (tstat != TaskStatus::complete) return tstat;
    }
    // with SMR/AMR check receives of restricted fluxes of B complete
    tstat = pbval_b->ClearFluxRecv();
    if (tstat != TaskStatus::complete) return tstat;
  }

  // with orbital advection check receives of U and B are complete
  if (porb_u != nullptr) {
    // only execute when (last stage) AND (3D OR 2d_r_phi)
    if ((stage == pdrive->nexp_stages) &&
        (pmy_pack->pmesh->three_d || porb_u->shearing_box_r_phi)) {
      tstat = porb_u->ClearRecv();
      if (tstat != TaskStatus::complete) return tstat;
      tstat = porb_b->ClearRecv();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  // with shearing box boundaries check receives of U and B complete
  if (psbox_u != nullptr) {
    // only execute when (stage>=0 or -4) AND (3D OR 2d_r_phi)
    if (((stage >= 0) || (stage == -4)) &&
        (pmy_pack->pmesh->three_d || psbox_u->shearing_box_r_phi)) {
      tstat = psbox_u->ClearRecv();
      if (tstat != TaskStatus::complete) return tstat;
      tstat = psbox_b->ClearRecv();
      if (tstat != TaskStatus::complete) return tstat;
    }
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus MHD::RestrictB
//! \brief Wrapper function that restricts face-centered variables (magnetic field)

TaskStatus MHD::RestrictB(Driver *pdrive, int stage) {
  // Only execute Mesh function with SMR/AMR
  if (pmy_pack->pmesh->multilevel) {
    pmy_pack->pmesh->pmr->RestrictFC(b0, coarse_b0);
  }
  return TaskStatus::complete;
}

} // namespace mhd
