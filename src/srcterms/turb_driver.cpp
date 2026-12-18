//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_driver.cpp
//  \brief implementation of functions in TurbulenceDriver

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "ion-neutral/ion-neutral.hpp"
#include "driver/driver.hpp"
#include "utils/random.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "eos/ideal_c2p_mhd.hpp"
#include "turb_driver.hpp"

//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

TurbulenceDriver::TurbulenceDriver(MeshBlockPack *pp, ParameterInput *pin) :
  pmy_pack(pp),
  force("force",1,1,1,1,1),
  force_tmp("force_tmp",1,1,1,1,1),
  xccc("xccc",1),xccs("xccs",1),xcsc("xcsc",1),xcss("xcss",1),
  xscc("xscc",1),xscs("xscs",1),xssc("xssc",1),xsss("xsss",1),
  yccc("yccc",1),yccs("yccs",1),ycsc("ycsc",1),ycss("ycss",1),
  yscc("yscc",1),yscs("yscs",1),yssc("yssc",1),ysss("ysss",1),
  zccc("zccc",1),zccs("zccs",1),zcsc("zcsc",1),zcss("zcss",1),
  zscc("zscc",1),zscs("zscs",1),zssc("zssc",1),zsss("zsss",1),
  kx_mode("kx_mode",1),ky_mode("ky_mode",1),kz_mode("kz_mode",1),
  xcos("xcos",1,1,1),xsin("xsin",1,1,1),ycos("ycos",1,1,1),
  ysin("ysin",1,1,1),zcos("zcos",1,1,1),zsin("zsin",1,1,1) {
  // #381: the OU force is a cell field on this rank's MeshBlocks, and the mode tables
  // (xcos ... zsin) are built for their positions, all sized by nmb_thispack.  Nothing
  // rebuilds or remaps them when AMR or load balancing changes the blocks, so the
  // kernels would index outside the arrays.  Refuse AMR (SMR keeps its blocks fixed).
  if (pmy_pack->pmesh->adaptive) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<turb_driving> is not supported with adaptive mesh "
              << "refinement (the force arrays and mode tables are not rebuilt when "
              << "the MeshBlocks change); use a uniform or static (SMR) mesh"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // allocate memory for force registers
  int nmb = pmy_pack->nmb_thispack;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;

  Kokkos::realloc(force, nmb, 3, ncells3, ncells2, ncells1);
  Kokkos::realloc(force_tmp, nmb, 3, ncells3, ncells2, ncells1);

  // range of modes including, corresponding to kmin and kmax
  nlow = pin->GetOrAddInteger("turb_driving", "nlow", 1);
  nhigh = pin->GetOrAddInteger("turb_driving", "nhigh", 2);
  // driving type
  driving_type = pin->GetOrAddInteger("turb_driving", "driving_type", 0);
  // power-law exponent for isotropic driving
  expo = pin->GetOrAddReal("turb_driving", "expo", 5.0/3.0);
  exp_prp = pin->GetOrAddReal("turb_driving", "exp_prp", 5.0/3.0);
  exp_prl = pin->GetOrAddReal("turb_driving", "exp_prl", 0.0);
  // energy injection rate
  dedt = pin->GetOrAddReal("turb_driving", "dedt", 0.0);
  // correlation time
  tcorr = pin->GetOrAddReal("turb_driving", "tcorr", 0.0);

  Real nlow_sqr = nlow*nlow;
  Real nhigh_sqr = nhigh*nhigh;

  mode_count = 0;

  int nkx, nky, nkz;
  Real nsqr;
  for (nkx = 0; nkx <= nhigh; nkx++) {
    for (nky = 0; nky <= nhigh; nky++) {
      for (nkz = 0; nkz <= nhigh; nkz++) {
        if (nkx == 0 && nky == 0 && nkz == 0) continue;
        nsqr = 0.0;
        bool flag_prl = true;
        if (driving_type == 0) {
          nsqr = SQR(nkx) + SQR(nky) + SQR(nkz);
        } else if (driving_type == 1) {
          nsqr = SQR(nkx) + SQR(nky);
          Real nprlsqr = SQR(nkz);
          if (nprlsqr >= nlow_sqr && nprlsqr <= nhigh_sqr) {
            flag_prl = true;
          } else {
            flag_prl = false;
          }
        }
        if (nsqr >= nlow_sqr && nsqr <= nhigh_sqr && flag_prl) {
          mode_count++;
        }
      }
    }
  }

  Kokkos::realloc(xccc, mode_count);
  Kokkos::realloc(xccs, mode_count);
  Kokkos::realloc(xcsc, mode_count);
  Kokkos::realloc(xcss, mode_count);
  Kokkos::realloc(xscc, mode_count);
  Kokkos::realloc(xscs, mode_count);
  Kokkos::realloc(xssc, mode_count);
  Kokkos::realloc(xsss, mode_count);

  Kokkos::realloc(yccc, mode_count);
  Kokkos::realloc(yccs, mode_count);
  Kokkos::realloc(ycsc, mode_count);
  Kokkos::realloc(ycss, mode_count);
  Kokkos::realloc(yscc, mode_count);
  Kokkos::realloc(yscs, mode_count);
  Kokkos::realloc(yssc, mode_count);
  Kokkos::realloc(ysss, mode_count);

  Kokkos::realloc(zccc, mode_count);
  Kokkos::realloc(zccs, mode_count);
  Kokkos::realloc(zcsc, mode_count);
  Kokkos::realloc(zcss, mode_count);
  Kokkos::realloc(zscc, mode_count);
  Kokkos::realloc(zscs, mode_count);
  Kokkos::realloc(zssc, mode_count);
  Kokkos::realloc(zsss, mode_count);

  Kokkos::realloc(kx_mode, mode_count);
  Kokkos::realloc(ky_mode, mode_count);
  Kokkos::realloc(kz_mode, mode_count);

  Kokkos::realloc(xcos, nmb, mode_count, ncells1);
  Kokkos::realloc(xsin, nmb, mode_count, ncells1);
  Kokkos::realloc(ycos, nmb, mode_count, ncells2);
  Kokkos::realloc(ysin, nmb, mode_count, ncells2);
  Kokkos::realloc(zcos, nmb, mode_count, ncells3);
  Kokkos::realloc(zsin, nmb, mode_count, ncells3);

  Initialize();
}

//----------------------------------------------------------------------------------------
// destructor

TurbulenceDriver::~TurbulenceDriver() {
}

//----------------------------------------------------------------------------------------
//! \fn  noid Initialize
//  \brief Function to initialize the driver

void TurbulenceDriver::Initialize() {
  Mesh *pm = pmy_pack->pmesh;
  int nmb = pmy_pack->nmb_thispack;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  int &nx1 = indcs.nx1;
  int &nx2 = indcs.nx2;
  int &nx3 = indcs.nx3;

  auto force_ = force;
  par_for("force_init_pgen",DevExeSpace(),
          0,nmb-1,0,2,0,ncells3-1,0,ncells2-1,0,ncells1-1,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    force_(m,n,k,j,i) = 0.0;
  });

  rstate.idum = -1;

  auto kx_mode_ = kx_mode;
  auto ky_mode_ = ky_mode;
  auto kz_mode_ = kz_mode;

  auto xcos_ = xcos;
  auto xsin_ = xsin;
  auto ycos_ = ycos;
  auto ysin_ = ysin;
  auto zcos_ = zcos;
  auto zsin_ = zsin;

  Real dkx, dky, dkz, kx, ky, kz;
  Real lx = pm->mesh_size.x1max - pm->mesh_size.x1min;
  Real ly = pm->mesh_size.x2max - pm->mesh_size.x2min;
  Real lz = pm->mesh_size.x3max - pm->mesh_size.x3min;
  dkx = 2.0*M_PI/lx;
  dky = 2.0*M_PI/ly;
  dkz = 2.0*M_PI/lz;

  int nmode = 0;
  int nkx, nky, nkz;
  Real nsqr;
  Real nlow_sqr = nlow*nlow;
  Real nhigh_sqr = nhigh*nhigh;
  for (nkx = 0; nkx <= nhigh; nkx++) {
    for (nky = 0; nky <= nhigh; nky++) {
      for (nkz = 0; nkz <= nhigh; nkz++) {
        if (nkx == 0 && nky == 0 && nkz == 0) continue;
        nsqr = 0.0;
        bool flag_prl = true;
        if (driving_type == 0) {
          nsqr = SQR(nkx) + SQR(nky) + SQR(nkz);
        } else if (driving_type == 1) {
          nsqr = SQR(nkx) + SQR(nky);
          Real nprlsqr = SQR(nkz);
          if (nprlsqr >= nlow_sqr && nprlsqr <= nhigh_sqr) {
            flag_prl = true;
          } else {
            flag_prl = false;
          }
        }
        if (nsqr >= nlow_sqr && nsqr <= nhigh_sqr && flag_prl) {
          kx = dkx*nkx;
          ky = dky*nky;
          kz = dkz*nkz;
          kx_mode_.h_view(nmode) = kx;
          ky_mode_.h_view(nmode) = ky;
          kz_mode_.h_view(nmode) = kz;
          nmode++;
        }
      }
    }
  }

  kx_mode_.template modify<HostMemSpace>();
  kx_mode_.template sync<DevExeSpace>();
  ky_mode_.template modify<HostMemSpace>();
  ky_mode_.template sync<DevExeSpace>();
  kz_mode_.template modify<HostMemSpace>();
  kz_mode_.template sync<DevExeSpace>();

  auto &size = pmy_pack->pmb->mb_size;

  par_for("xsin/xcos", DevExeSpace(),0,nmb-1,0,mode_count-1,is,ie,
  KOKKOS_LAMBDA(int m, int n, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);
    Real k1v = kx_mode_.d_view(n);
    xsin_(m,n,i) = sin(k1v*x1v);
    xcos_(m,n,i) = cos(k1v*x1v);
  });

  par_for("ysin/ycos", DevExeSpace(),0,nmb-1,0,mode_count-1,js,je,
  KOKKOS_LAMBDA(int m, int n, int j) {
    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);
    Real k2v = ky_mode_.d_view(n);
    ysin_(m,n,j) = sin(k2v*x2v);
    ycos_(m,n,j) = cos(k2v*x2v);
    if (ncells2-1 == 0) {
      ysin_(m,n,j) = 0.0;
      ycos_(m,n,j) = 1.0;
    }
  });

  par_for("zsin/zcos", DevExeSpace(),0,nmb-1,0,mode_count-1,ks,ke,
  KOKKOS_LAMBDA(int m, int n, int k) {
    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max);
    Real k3v = kz_mode_.d_view(n);
    zsin_(m,n,k) = sin(k3v*x3v);
    zcos_(m,n,k) = cos(k3v*x3v);
    if (ncells3-1 == 0) {
      zsin_(m,n,k) = 0.0;
      zcos_(m,n,k) = 1.0;
    }
  });

  return;
}

//----------------------------------------------------------------------------------------
//! \fn  void IncludeModeEvolutionTasks
//  \brief Includes task in the operator split task list that constructs new modes with
//  random amplitudes and phases that can be used to evolve the force via an O-U process
//  Called by MeshBlockPack::AddPhysics() function

// #378: the forcing is ONE operator-split kick per step, here: InitializeModes draws
// the new random field, advances the OU process once and normalises the kick, then
// AddForcing applies it (Athena++ Driving(): Generate() + Perturb(dt), called once per
// cycle before the integrator stages).  It used to be inserted in every stage as well,
// so the OU process advanced 1 + nstages times per step and each stage added a full-dt
// kick.
void TurbulenceDriver::IncludeInitializeModesTask(std::shared_ptr<TaskList> tl,
                                                  TaskID start) {
  auto id_init = tl->AddTask(&TurbulenceDriver::InitializeModes, this, start);
  auto id_add = tl->AddTask(&TurbulenceDriver::AddForcing, this, id_init);
  // #368: AddForcing changes u0 in active cells only, after the last ConsToPrim of the
  // previous step.  Refill the ghosts and recompute w0 so stage-1 Fluxes see the forced
  // state.  Added only with turbulence driving on (default runs byte-identical).
  tl->AddTask(&TurbulenceDriver::RefreshAfterForcing, this, id_add);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus TurbulenceDriver::RefreshAfterForcing
//! \brief #368 (same class as #287 item 1): the "before_timeintegrator" AddForcing kicks
//! the momentum of the active cells of u0 (hydro, MHD, or both fluids with ion-neutral)
//! after the last ConsToPrim of the previous step, so stage-1 Fluxes reconstructed from
//! primitives and ghost zones that did not include the kick.  Refill the ghost zones and
//! recompute the primitives everywhere with Hydro/MHD::RefreshPrimAfterSplit (the
//! synchronous sequence of Driver::InitBoundaryValuesAndPrimitives, hydro and MHD parts
//! only: the forcing changes no other field).  Runs once per step, before stage 1.  It
//! costs one extra ghost exchange per step, and ApplyPhysicalBCs calls a user BC function
//! once more per step (a user BC that keeps state must allow that).  With a split
//! operator too, the split refresh may also run: both are correct, one is redundant.
//! The dynamical-GR branch calls the driver's full sequence; it is not covered by the
//! #368 test.

TaskStatus TurbulenceDriver::RefreshAfterForcing(Driver *pdrive, int /*stage*/) {
  if (pmy_pack->pdyngr != nullptr) {
    // dynamical GR: MHD::ConToPrim is not the right inversion; use the driver's full
    // sequence (DynGRMHD::ConToPrim after the z4c -> ADM conversion)
    pdrive->InitBoundaryValuesAndPrimitives(pmy_pack->pmesh);
    return TaskStatus::complete;
  }
  // the same synchronous sequence as the split-operator refreshes (#287, #366)
  if (pmy_pack->phydro != nullptr) {
    (void) pmy_pack->phydro->RefreshPrimAfterSplit(pdrive, 0);
  }
  if (pmy_pack->pmhd != nullptr) {
    (void) pmy_pack->pmhd->RefreshPrimAfterSplit(pdrive, 0);
  }
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn InitializeModes()
// \brief Initializes driving, and so is only executed once at start of calc.
// Cannot be included in constructor since (it seems) Kokkos::par_for not allowed in cons.

TaskStatus TurbulenceDriver::InitializeModes(Driver *pdrive, int stage) {
  Mesh *pm = pmy_pack->pmesh;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int &nx1 = indcs.nx1;
  int &nx2 = indcs.nx2;
  int &nx3 = indcs.nx3;
  auto &gindcs = pm->mesh_indcs;
  int &gnx1 = gindcs.nx1;
  int &gnx2 = gindcs.nx2;
  int &gnx3 = gindcs.nx3;

  // Now compute new force using new random amplitudes and phases

  // Zero out new force array
  auto force_tmp_ = force_tmp;
  int &nmb = pmy_pack->nmb_thispack;
  par_for("force_init", DevExeSpace(),0,nmb-1,0,2,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    force_tmp_(m,n,k,j,i) = 0.0;
  });

  int nlow_sqr = SQR(nlow);
  int nhigh_sqr = SQR(nhigh);
  auto mode_count_ = mode_count;

  auto xccc_ = xccc;
  auto xccs_ = xccs;
  auto xcsc_ = xcsc;
  auto xcss_ = xcss;
  auto xscc_ = xscc;
  auto xscs_ = xscs;
  auto xssc_ = xssc;
  auto xsss_ = xsss;

  auto yccc_ = yccc;
  auto yccs_ = yccs;
  auto ycsc_ = ycsc;
  auto ycss_ = ycss;
  auto yscc_ = yscc;
  auto yscs_ = yscs;
  auto yssc_ = yssc;
  auto ysss_ = ysss;

  auto zccc_ = zccc;
  auto zccs_ = zccs;
  auto zcsc_ = zcsc;
  auto zcss_ = zcss;
  auto zscc_ = zscc;
  auto zscs_ = zscs;
  auto zssc_ = zssc;
  auto zsss_ = zsss;

  Real dkx, dky, dkz, kx, ky, kz;
  Real iky, ikz;
  Real lx = pm->mesh_size.x1max - pm->mesh_size.x1min;
  Real ly = pm->mesh_size.x2max - pm->mesh_size.x2min;
  Real lz = pm->mesh_size.x3max - pm->mesh_size.x3min;
  dkx = 2.0*M_PI/lx;
  dky = 2.0*M_PI/ly;
  dkz = 2.0*M_PI/lz;

  Real &ex = expo;
  Real &ex_prp = exp_prp;
  Real &ex_prl = exp_prl;
  Real norm, kprl, kprp, kiso;

  int nmode = 0;
  int nkx, nky, nkz, nsqr;
  for (nkx = 0; nkx <= nhigh; nkx++) {
    for (nky = 0; nky <= nhigh; nky++) {
      for (nkz = 0; nkz <= nhigh; nkz++) {
        if (nkx == 0 && nky == 0 && nkz == 0) continue;
        norm = 0.0;
        nsqr = 0.0;
        bool flag_prl = true;
        if (driving_type == 0) {
          nsqr = SQR(nkx) + SQR(nky) + SQR(nkz);
        } else if (driving_type == 1) {
          nsqr = SQR(nkx) + SQR(nky);
          Real nprlsqr = SQR(nkz);
          if (nprlsqr >= nlow_sqr && nprlsqr <= nhigh_sqr) {
            flag_prl = true;
          } else {
            flag_prl = false;
          }
        }
        if (nsqr >= nlow_sqr && nsqr <= nhigh_sqr && flag_prl) {
          kx = dkx*nkx;
          ky = dky*nky;
          kz = dkz*nkz;

          // Generate Fourier amplitudes
          if (driving_type == 0) {
            kiso = sqrt(SQR(kx) + SQR(ky) + SQR(kz));
            if (kiso > 1e-16) {
              norm = 1.0/pow(kiso,(ex+2.0)/2.0);
            } else {
              norm = 0.0;
            }
            if (nkz != 0) {
              ikz = 1.0/(dkz*((Real) nkz));

              xccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              xccs_.h_view(nmode) = RanGaussianSt(&(rstate));
              xcsc_.h_view(nmode) = (nky==0)           ? 0.0 : RanGaussianSt(&(rstate));
              xcss_.h_view(nmode) = (nky==0)           ? 0.0 : RanGaussianSt(&(rstate));
              xscc_.h_view(nmode) = (nkx==0)           ? 0.0 : RanGaussianSt(&(rstate));
              xscs_.h_view(nmode) = (nkx==0)           ? 0.0 : RanGaussianSt(&(rstate));
              xssc_.h_view(nmode) = (nkx==0 || nky==0) ? 0.0 : RanGaussianSt(&(rstate));
              xsss_.h_view(nmode) = (nkx==0 || nky==0) ? 0.0 : RanGaussianSt(&(rstate));

              yccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              yccs_.h_view(nmode) = RanGaussianSt(&(rstate));
              ycsc_.h_view(nmode) = (nky==0)           ? 0.0 : RanGaussianSt(&(rstate));
              ycss_.h_view(nmode) = (nky==0)           ? 0.0 : RanGaussianSt(&(rstate));
              yscc_.h_view(nmode) = (nkx==0)           ? 0.0 : RanGaussianSt(&(rstate));
              yscs_.h_view(nmode) = (nkx==0)           ? 0.0 : RanGaussianSt(&(rstate));
              yssc_.h_view(nmode) = (nkx==0 || nky==0) ? 0.0 : RanGaussianSt(&(rstate));
              ysss_.h_view(nmode) = (nkx==0 || nky==0) ? 0.0 : RanGaussianSt(&(rstate));

              // incompressibility
              zccc_.h_view(nmode) =  ikz*( kx*xscs_.h_view(nmode)+ky*ycss_.h_view(nmode));
              zccs_.h_view(nmode) = -ikz*( kx*xscc_.h_view(nmode)+ky*ycsc_.h_view(nmode));
              zcsc_.h_view(nmode) =  ikz*( kx*xsss_.h_view(nmode)-ky*yccs_.h_view(nmode));
              zcss_.h_view(nmode) =  ikz*(-kx*xssc_.h_view(nmode)+ky*yccc_.h_view(nmode));
              zscc_.h_view(nmode) =  ikz*(-kx*xccs_.h_view(nmode)+ky*ysss_.h_view(nmode));
              zscs_.h_view(nmode) =  ikz*( kx*xccc_.h_view(nmode)-ky*yssc_.h_view(nmode));
              zssc_.h_view(nmode) = -ikz*( kx*xcss_.h_view(nmode)+ky*yscs_.h_view(nmode));
              zsss_.h_view(nmode) =  ikz*( kx*xcsc_.h_view(nmode)+ky*yscc_.h_view(nmode));
            } else if (nky != 0) {  // kz == 0
              iky = 1.0/(dky*((Real) nky));

              xccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              xcsc_.h_view(nmode) = RanGaussianSt(&(rstate));
              xscc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              xssc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              xccs_.h_view(nmode) = 0.0;
              xscs_.h_view(nmode) = 0.0;
              xcss_.h_view(nmode) = 0.0;
              xsss_.h_view(nmode) = 0.0;

              zccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              zcsc_.h_view(nmode) = RanGaussianSt(&(rstate));
              zscc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              zssc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              zccs_.h_view(nmode) = 0.0;
              zcss_.h_view(nmode) = 0.0;
              zscs_.h_view(nmode) = 0.0;
              zsss_.h_view(nmode) = 0.0;

              // incompressibility
              yccc_.h_view(nmode) =  iky*kx*xssc_.h_view(nmode);
              ycsc_.h_view(nmode) = -iky*kx*xscc_.h_view(nmode);
              yscc_.h_view(nmode) = -iky*kx*xcsc_.h_view(nmode);
              yssc_.h_view(nmode) =  iky*kx*xccc_.h_view(nmode);
              yccs_.h_view(nmode) = 0.0;
              ycss_.h_view(nmode) = 0.0;
              yscs_.h_view(nmode) = 0.0;
              ysss_.h_view(nmode) = 0.0;
            } else {  // kz == ky == 0, kx != 0 by initial if statement
              zccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              zscc_.h_view(nmode) = RanGaussianSt(&(rstate));
              zcsc_.h_view(nmode) = 0.0;
              zssc_.h_view(nmode) = 0.0;
              zccs_.h_view(nmode) = 0.0;
              zcss_.h_view(nmode) = 0.0;
              zscs_.h_view(nmode) = 0.0;
              zsss_.h_view(nmode) = 0.0;

              yccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              yscc_.h_view(nmode) = RanGaussianSt(&(rstate));
              ycsc_.h_view(nmode) = 0.0;
              yssc_.h_view(nmode) = 0.0;
              yccs_.h_view(nmode) = 0.0;
              ycss_.h_view(nmode) = 0.0;
              yscs_.h_view(nmode) = 0.0;
              ysss_.h_view(nmode) = 0.0;

              // incompressibility
              xccc_.h_view(nmode) = 0.0;
              xscc_.h_view(nmode) = 0.0;
              xcsc_.h_view(nmode) = 0.0;
              xssc_.h_view(nmode) = 0.0;
              xccs_.h_view(nmode) = 0.0;
              xscs_.h_view(nmode) = 0.0;
              xcss_.h_view(nmode) = 0.0;
              xsss_.h_view(nmode) = 0.0;
            }
          } else if (driving_type == 1) {
            kprl = sqrt(SQR(kx));
            kprp = sqrt(SQR(ky) + SQR(kz));
            if (kprl > 1e-16 && kprp > 1e-16) {
              norm = 1.0/pow(kprp,(ex_prp+1.0)/2.0)/pow(kprl,ex_prl/2.0);
            } else {
              norm = 0.0;
            }

            if (nky != 0) {
              iky = 1.0/(dky*((Real) nky));

              xccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              xccs_.h_view(nmode) = RanGaussianSt(&(rstate));
              xcsc_.h_view(nmode) = RanGaussianSt(&(rstate));
              xcss_.h_view(nmode) = RanGaussianSt(&(rstate));
              xscc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              xscs_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              xssc_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));
              xsss_.h_view(nmode) = (nkx==0) ? 0.0 : RanGaussianSt(&(rstate));

              // incompressibility
              yccc_.h_view(nmode) =  iky*(kx*xssc_.h_view(nmode));
              yccs_.h_view(nmode) =  iky*(kx*xsss_.h_view(nmode));
              ycsc_.h_view(nmode) = -iky*(kx*xscc_.h_view(nmode));
              ycss_.h_view(nmode) = -iky*(kx*xscs_.h_view(nmode));
              yscc_.h_view(nmode) = -iky*(kx*xcsc_.h_view(nmode));
              yscs_.h_view(nmode) = -iky*(kx*xcss_.h_view(nmode));
              yssc_.h_view(nmode) =  iky*(kx*xccc_.h_view(nmode));
              ysss_.h_view(nmode) =  iky*(kx*xccs_.h_view(nmode));

              zccc_.h_view(nmode) = 0.0;
              zccs_.h_view(nmode) = 0.0;
              zcsc_.h_view(nmode) = 0.0;
              zcss_.h_view(nmode) = 0.0;
              zscc_.h_view(nmode) = 0.0;
              zscs_.h_view(nmode) = 0.0;
              zssc_.h_view(nmode) = 0.0;
              zsss_.h_view(nmode) = 0.0;
            } else {  // ky == 0
              yccc_.h_view(nmode) = RanGaussianSt(&(rstate));
              yscc_.h_view(nmode) = RanGaussianSt(&(rstate));
              ycsc_.h_view(nmode) = 0.0;
              yssc_.h_view(nmode) = 0.0;
              yccs_.h_view(nmode) = 0.0;
              ycss_.h_view(nmode) = 0.0;
              yscs_.h_view(nmode) = 0.0;
              ysss_.h_view(nmode) = 0.0;

              // incompressibility
              xccc_.h_view(nmode) = 0.0;
              xscc_.h_view(nmode) = 0.0;
              xcsc_.h_view(nmode) = 0.0;
              xssc_.h_view(nmode) = 0.0;
              xccs_.h_view(nmode) = 0.0;
              xscs_.h_view(nmode) = 0.0;
              xcss_.h_view(nmode) = 0.0;
              xsss_.h_view(nmode) = 0.0;

              zccc_.h_view(nmode) = 0.0;
              zscc_.h_view(nmode) = 0.0;
              zcsc_.h_view(nmode) = 0.0;
              zssc_.h_view(nmode) = 0.0;
              zccs_.h_view(nmode) = 0.0;
              zcss_.h_view(nmode) = 0.0;
              zscs_.h_view(nmode) = 0.0;
              zsss_.h_view(nmode) = 0.0;
            }
          }
          // normalization
          xccc_.h_view(nmode) *= norm;
          xscc_.h_view(nmode) *= norm;
          xcsc_.h_view(nmode) *= norm;
          xssc_.h_view(nmode) *= norm;
          xccs_.h_view(nmode) *= norm;
          xscs_.h_view(nmode) *= norm;
          xcss_.h_view(nmode) *= norm;
          xsss_.h_view(nmode) *= norm;
          yccc_.h_view(nmode) *= norm;
          yscc_.h_view(nmode) *= norm;
          ycsc_.h_view(nmode) *= norm;
          yssc_.h_view(nmode) *= norm;
          yccs_.h_view(nmode) *= norm;
          yscs_.h_view(nmode) *= norm;
          ycss_.h_view(nmode) *= norm;
          ysss_.h_view(nmode) *= norm;
          zccc_.h_view(nmode) *= norm;
          zscc_.h_view(nmode) *= norm;
          zcsc_.h_view(nmode) *= norm;
          zssc_.h_view(nmode) *= norm;
          zccs_.h_view(nmode) *= norm;
          zscs_.h_view(nmode) *= norm;
          zcss_.h_view(nmode) *= norm;
          zsss_.h_view(nmode) *= norm;

          nmode++;
        }
      }
    }
  }

  xccc_.template modify<HostMemSpace>();
  xccc_.template sync<DevExeSpace>();
  xccs_.template modify<HostMemSpace>();
  xccs_.template sync<DevExeSpace>();
  xcsc_.template modify<HostMemSpace>();
  xcsc_.template sync<DevExeSpace>();
  xcss_.template modify<HostMemSpace>();
  xcss_.template sync<DevExeSpace>();
  xscc_.template modify<HostMemSpace>();
  xscc_.template sync<DevExeSpace>();
  xscs_.template modify<HostMemSpace>();
  xscs_.template sync<DevExeSpace>();
  xssc_.template modify<HostMemSpace>();
  xssc_.template sync<DevExeSpace>();
  xsss_.template modify<HostMemSpace>();
  xsss_.template sync<DevExeSpace>();

  yccc_.template modify<HostMemSpace>();
  yccc_.template sync<DevExeSpace>();
  yccs_.template modify<HostMemSpace>();
  yccs_.template sync<DevExeSpace>();
  ycsc_.template modify<HostMemSpace>();
  ycsc_.template sync<DevExeSpace>();
  ycss_.template modify<HostMemSpace>();
  ycss_.template sync<DevExeSpace>();
  yscc_.template modify<HostMemSpace>();
  yscc_.template sync<DevExeSpace>();
  yscs_.template modify<HostMemSpace>();
  yscs_.template sync<DevExeSpace>();
  yssc_.template modify<HostMemSpace>();
  yssc_.template sync<DevExeSpace>();
  ysss_.template modify<HostMemSpace>();
  ysss_.template sync<DevExeSpace>();

  zccc_.template modify<HostMemSpace>();
  zccc_.template sync<DevExeSpace>();
  zccs_.template modify<HostMemSpace>();
  zccs_.template sync<DevExeSpace>();
  zcsc_.template modify<HostMemSpace>();
  zcsc_.template sync<DevExeSpace>();
  zcss_.template modify<HostMemSpace>();
  zcss_.template sync<DevExeSpace>();
  zscc_.template modify<HostMemSpace>();
  zscc_.template sync<DevExeSpace>();
  zscs_.template modify<HostMemSpace>();
  zscs_.template sync<DevExeSpace>();
  zssc_.template modify<HostMemSpace>();
  zssc_.template sync<DevExeSpace>();
  zsss_.template modify<HostMemSpace>();
  zsss_.template sync<DevExeSpace>();

  auto xcos_ = xcos;
  auto xsin_ = xsin;
  auto ycos_ = ycos;
  auto ysin_ = ysin;
  auto zcos_ = zcos;
  auto zsin_ = zsin;

  for (int n=0; n<mode_count_; n++) {
    par_for("force_compute", DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      force_tmp_(m,0,k,j,i) += xccc_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,0,k,j,i) += xccs_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,0,k,j,i) += xcsc_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,0,k,j,i) += xcss_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,0,k,j,i) += xscc_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,0,k,j,i) += xscs_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,0,k,j,i) += xssc_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,0,k,j,i) += xsss_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);

      force_tmp_(m,1,k,j,i) += yccc_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,1,k,j,i) += yccs_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,1,k,j,i) += ycsc_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,1,k,j,i) += ycss_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,1,k,j,i) += yscc_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,1,k,j,i) += yscs_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,1,k,j,i) += yssc_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,1,k,j,i) += ysss_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);

      force_tmp_(m,2,k,j,i) += zccc_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,2,k,j,i) += zccs_.d_view(n)*xcos_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,2,k,j,i) += zcsc_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,2,k,j,i) += zcss_.d_view(n)*xcos_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,2,k,j,i) += zscc_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,2,k,j,i) += zscs_.d_view(n)*xsin_(m,n,i)*ycos_(m,n,j)*zsin_(m,n,k);
      force_tmp_(m,2,k,j,i) += zssc_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zcos_(m,n,k);
      force_tmp_(m,2,k,j,i) += zsss_.d_view(n)*xsin_(m,n,i)*ysin_(m,n,j)*zsin_(m,n,k);
    });
  }

  // #378: advance the Ornstein-Uhlenbeck process ONCE per step, here, with the step dt
  // (Eswaran & Pope 1988, Comput. Fluids 16, 257; the Athena++ driver, Stone et al.
  // 2020 ApJS 249, 4, src/fft/turbulence.cpp OUProcess): F <- f F + sqrt(1-f^2) G with
  // f = exp(-dt/tcorr) and G the new random field (white noise: f = 0).  As in Athena++
  // the OU state F is the unnormalised field; each step's kick is normalised below.
  // (Before #378 AddForcing advanced F in every call, 1 + nstages times per step.)
  Real dt = pm->dt;
  Real fcorr = 0.0, gcorr = 1.0;
  if (tcorr > 1e-6) {
    fcorr = std::exp(-dt/tcorr);
    gcorr = std::sqrt(1.0 - fcorr*fcorr);
  }
  auto force_ = force;
  par_for("force_OU_process",DevExeSpace(),0,nmb-1,0,2,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int n, int k, int j, int i) {
    force_(m,n,k,j,i) = fcorr*force_(m,n,k,j,i) + gcorr*force_tmp_(m,n,k,j,i);
  });

  DvceArray5D<Real> u0, u0_;
  if (pmy_pack->phydro != nullptr) u0 = (pmy_pack->phydro->u0);
  if (pmy_pack->pmhd != nullptr) u0 = (pmy_pack->pmhd->u0);
  bool flag_twofl = false;
  if (pmy_pack->pionn != nullptr) {
    u0 = (pmy_pack->phydro->u0);
    u0_ = (pmy_pack->pmhd->u0);
    flag_twofl = true;
  }
  const int nmkji = nmb*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  // volume weights dV/V (#381: the sums are volume means, so they hold on SMR meshes,
  // where the cells of fine blocks are smaller; on a uniform mesh dV/V = 1/N)
  auto &size = pmy_pack->pmb->mb_size;
  const Real vol = (pm->mesh_size.x1max - pm->mesh_size.x1min)*
                   (pm->mesh_size.x2max - pm->mesh_size.x2min)*
                   (pm->mesh_size.x3max - pm->mesh_size.x3min);

  // the kick field force_tmp = F - <rho F>/<rho>: it adds no net momentum
  Real t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
  Kokkos::parallel_reduce("net_mom_1", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &sum_t0, Real &sum_t1,
                                Real &sum_t2, Real &sum_t3) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real wv = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;
    Real den = u0(m,IDN,k,j,i);
    if (flag_twofl) {
      den += u0_(m,IDN,k,j,i);
    }
    sum_t0 += wv*den;
    sum_t1 += wv*den*force_(m,0,k,j,i);
    sum_t2 += wv*den*force_(m,1,k,j,i);
    sum_t3 += wv*den*force_(m,2,k,j,i);
  }, Kokkos::Sum<Real>(t0), Kokkos::Sum<Real>(t1),
     Kokkos::Sum<Real>(t2), Kokkos::Sum<Real>(t3));
#if MPI_PARALLEL_ENABLED
  Real m[4], gm[4];
  m[0] = t0; m[1] = t1; m[2] = t2; m[3] = t3;
  MPI_Allreduce(m, gm, 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  t0 = gm[0]; t1 = gm[1]; t2 = gm[2]; t3 = gm[3];
#endif
  const Real f1 = t1/t0, f2 = t2/t0, f3 = t3/t0;
  par_for("force_remove_net_mom", DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    force_tmp_(m,0,k,j,i) = force_(m,0,k,j,i) - f1;
    force_tmp_(m,1,k,j,i) = force_(m,1,k,j,i) - f2;
    force_tmp_(m,2,k,j,i) = force_(m,2,k,j,i) - f3;
  });

  // normalise the kick so that the kinetic energy it adds is dedt*dt per unit volume,
  // exactly (Athena++ Perturb): with the kick dM = rho s f dt the volume mean of
  // dE_k = s dt <M.f> + 0.5 s^2 dt^2 <rho f^2>, so s is the positive root of
  // m0 s^2 + m1 s - dedt = 0, m0 = 0.5 dt <rho f^2>, m1 = <M.f>.
  t0 = 0.0;
  t1 = 0.0;
  Kokkos::parallel_reduce("net_mom_2", Kokkos::RangePolicy<>(DevExeSpace(),0,nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &sum_t0, Real &sum_t1) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real wv = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;
    Real den  = u0(m,IDN,k,j,i);
    Real mom1 = u0(m,IM1,k,j,i);
    Real mom2 = u0(m,IM2,k,j,i);
    Real mom3 = u0(m,IM3,k,j,i);
    if (flag_twofl) {
      den  += u0_(m,IDN,k,j,i);
      mom1 += u0_(m,IM1,k,j,i);
      mom2 += u0_(m,IM2,k,j,i);
      mom3 += u0_(m,IM3,k,j,i);
    }
    Real v1 = force_tmp_(m,0,k,j,i);
    Real v2 = force_tmp_(m,1,k,j,i);
    Real v3 = force_tmp_(m,2,k,j,i);
    sum_t0 += wv*den*(v1*v1+v2*v2+v3*v3);
    sum_t1 += wv*(mom1*v1+mom2*v2+mom3*v3);
  }, Kokkos::Sum<Real>(t0), Kokkos::Sum<Real>(t1));
#if MPI_PARALLEL_ENABLED
  m[0] = t0; m[1] = t1;
  MPI_Allreduce(m, gm, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  t0 = gm[0]; t1 = gm[1];
#endif
  const Real m0 = 0.5*t0*dt, m1 = t1;
  Real s = 0.0;
  if (m0 > 0.0 && dedt > 0.0) {
    // positive root, written without cancellation for either sign of m1
    const Real disc = std::sqrt(m1*m1 + 4.0*m0*dedt);
    s = (m1 >= 0.0) ? 2.0*dedt/(m1 + disc) : (disc - m1)/(2.0*m0);
  }
  par_for("force_norm", DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    force_tmp_(m,0,k,j,i) *= s;
    force_tmp_(m,1,k,j,i) *= s;
    force_tmp_(m,2,k,j,i) *= s;
  });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn apply forcing

TaskStatus TurbulenceDriver::AddForcing(Driver *pdrive, int stage) {
  Mesh *pm = pmy_pack->pmesh;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int &nmb = pmy_pack->nmb_thispack;
  int &nx1 = indcs.nx1;
  int &nx2 = indcs.nx2;
  int &nx3 = indcs.nx3;

  // #378: the kick of this step, force_tmp = s (F - <rho F>/<rho>), was built by
  // InitializeModes (OU advanced once, normalised to dedt).  It is applied once per step,
  // operator split before the integrator, as the impulsive kick of Athena++
  // (TurbulenceDriver::Perturb; Stone et al. 2020, ApJS 249, 4).
  Real dt = pm->dt;

  EquationOfState *peos;

  DvceArray5D<Real> u0, u0_;
  DvceArray5D<Real> w0;
  DvceFaceFld4D<Real> *bcc0;
  if (pmy_pack->phydro != nullptr) u0 = (pmy_pack->phydro->u0);
  if (pmy_pack->phydro != nullptr) peos = (pmy_pack->phydro->peos);
  if (pmy_pack->pmhd != nullptr) u0 = (pmy_pack->pmhd->u0);
  if (pmy_pack->pmhd != nullptr) bcc0 = &(pmy_pack->pmhd->b0);
  if (pmy_pack->pmhd != nullptr) peos = pmy_pack->pmhd->peos;
  // #381: a fluid with an energy equation (ideal or tabulated EOS: 5 conserved
  // variables) gets the exact kinetic-energy change of the kick in its total energy, so
  // the internal energy is untouched (Athena++ Perturb).  Before #381 the Newtonian kick
  // changed only the momenta, so the kinetic energy it added was taken from the
  // internal energy.  An isothermal fluid has no energy equation.
  bool en0 = (pmy_pack->phydro != nullptr) ? (pmy_pack->phydro->nhydro == 5)
                                           : (pmy_pack->pmhd->nmhd == 5);
  if (pmy_pack->pmhd != nullptr) en0 = (pmy_pack->pmhd->nmhd == 5);
  bool en1 = false;
  bool flag_twofl = false;
  if (pmy_pack->pionn != nullptr) {
    u0 = (pmy_pack->phydro->u0);
    u0_ = (pmy_pack->pmhd->u0);
    en0 = (pmy_pack->phydro->nhydro == 5);
    en1 = (pmy_pack->pmhd->nmhd == 5);
    flag_twofl = true;
  }

  bool flag_relativistic = pmy_pack->pcoord->is_special_relativistic;
  // the Newtonian kinetic-energy update is for Newtonian runs only: SR has its own
  // branch below; GR / dynamical GR keep the momentum-only kick they had (their energy
  // variable is not E = e + rho v^2/2)
  if (pmy_pack->pcoord->is_general_relativistic ||
      pmy_pack->pcoord->is_dynamical_relativistic) {
    en0 = false;
    en1 = false;
  }
  if (flag_relativistic) {
    if (pmy_pack->phydro != nullptr) w0 = (pmy_pack->phydro->w0);
    if (pmy_pack->pmhd != nullptr) w0 = (pmy_pack->pmhd->w0);
  }

  auto force_tmp_ = force_tmp;

  par_for("push",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real v1 = force_tmp_(m,0,k,j,i);
    Real v2 = force_tmp_(m,1,k,j,i);
    Real v3 = force_tmp_(m,2,k,j,i);

    Real den = u0(m,IDN,k,j,i);
    if (flag_relativistic) {
      // Compute Lorentz factor
      auto &ux = w0(m,IVX,k,j,i);
      auto &uy = w0(m,IVY,k,j,i);
      auto &uz = w0(m,IVZ,k,j,i);

      Real ut = 1. + ux*ux + uy*uy + uz*uz;
      ut = sqrt(ut);
      den /= ut;

      Real Fv = (v1*ux + v2*uy + v3*uz)/ut;

      u0(m,IEN,k,j,i) += Fv*den*dt;
    } else if (en0) {
      // exact change of rho v^2/2 for dM = rho f dt
      u0(m,IEN,k,j,i) += dt*(u0(m,IM1,k,j,i)*v1 + u0(m,IM2,k,j,i)*v2
                             + u0(m,IM3,k,j,i)*v3)
                         + 0.5*den*dt*dt*(v1*v1 + v2*v2 + v3*v3);
    }
    u0(m,IM1,k,j,i) += den*v1*dt;
    u0(m,IM2,k,j,i) += den*v2*dt;
    u0(m,IM3,k,j,i) += den*v3*dt;

    if (flag_twofl) {
      den = u0_(m,IDN,k,j,i);
      if (en1) {
        u0_(m,IEN,k,j,i) += dt*(u0_(m,IM1,k,j,i)*v1 + u0_(m,IM2,k,j,i)*v2
                                + u0_(m,IM3,k,j,i)*v3)
                            + 0.5*den*dt*dt*(v1*v1 + v2*v2 + v3*v3);
      }
      u0_(m,IM1,k,j,i) += den*v1*dt;
      u0_(m,IM2,k,j,i) += den*v2*dt;
      u0_(m,IM3,k,j,i) += den*v3*dt;
    }
  });

  const int nmkji = nmb*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;

  // Relativistic case will require a Lorentz transformation
  if (flag_relativistic) {
    if (pmy_pack->pmhd != nullptr) {
      auto &b = *bcc0;
      auto &eos = peos->eos_data;

      par_for("net_mom_4",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        // load single state conserved variables
        MHDCons1D u;
        u.d = u0(m,IDN,k,j,i);
        u.mx = u0(m,IM1,k,j,i);
        u.my = u0(m,IM2,k,j,i);
        u.mz = u0(m,IM3,k,j,i);
        u.e = u0(m,IEN,k,j,i);

        u.bx = 0.5*(b.x1f(m,k,j,i) + b.x1f(m,k,j,i+1));
        u.by = 0.5*(b.x2f(m,k,j,i) + b.x2f(m,k,j+1,i));
        u.bz = 0.5*(b.x3f(m,k,j,i) + b.x3f(m,k+1,j,i));

        // Compute (S^i S_i) (eqn C2)
        Real s2 = SQR(u.mx) + SQR(u.my) + SQR(u.mz);
        Real b2 = SQR(u.bx) + SQR(u.by) + SQR(u.bz);
        Real rpar = (u.bx*u.mx + u.by*u.my + u.bz*u.mz)/u.d;

        // call c2p function
        // (inline function in ideal_c2p_mhd.hpp file)
        HydPrim1D w;
        bool dfloor_used = false, efloor_used = false;
        //bool vceiling_used = false;
        bool c2p_failure = false;
        int iter_used = 0;
        SingleC2P_IdealSRMHD(u, eos, s2, b2, rpar, w, dfloor_used,
                             efloor_used, c2p_failure, iter_used);
        // apply velocity ceiling if necessary
        Real lor = sqrt(1.0 + SQR(w.vx) + SQR(w.vy) + SQR(w.vz));
        if (lor > eos.gamma_max) {
          //vceiling_used = true;
          Real factor = sqrt((SQR(eos.gamma_max) - 1.0) / (SQR(lor) - 1.0));
          w.vx *= factor;
          w.vy *= factor;
          w.vz *= factor;
        }

        // Temporarily store primitives in conserved state
        u0(m,IDN,k,j,i) = w.d;
        u0(m,IM1,k,j,i) = w.vx;
        u0(m,IM2,k,j,i) = w.vy;
        u0(m,IM3,k,j,i) = w.vz;
        u0(m,IEN,k,j,i) = w.e;
      });
    } else {
      auto &eos = peos->eos_data;

      par_for("net_mom_4",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        // load single state conserved variables
        HydCons1D u;
        u.d = u0(m,IDN,k,j,i);
        u.mx = u0(m,IM1,k,j,i);
        u.my = u0(m,IM2,k,j,i);
        u.mz = u0(m,IM3,k,j,i);
        u.e = u0(m,IEN,k,j,i);

        // Compute (S^i S_i) (eqn C2)
        Real s2 = SQR(u.mx) + SQR(u.my) + SQR(u.mz);

        // call c2p function
        // (inline function in ideal_c2p_mhd.hpp file)
        HydPrim1D w;
        bool dfloor_used = false, efloor_used = false;
        //bool vceiling_used = false;
        bool c2p_failure = false;
        int iter_used = 0;
        SingleC2P_IdealSRHyd(u, eos, s2, w, dfloor_used, efloor_used,
                             c2p_failure, iter_used);
        // apply velocity ceiling if necessary
        Real lor = sqrt(1.0 + SQR(w.vx) + SQR(w.vy) + SQR(w.vz));
        if (lor > eos.gamma_max) {
          //vceiling_used = true;
          Real factor = sqrt((SQR(eos.gamma_max) - 1.0) / (SQR(lor) - 1.0));
          w.vx *= factor;
          w.vy *= factor;
          w.vz *= factor;
        }

        u0(m,IDN,k,j,i) = w.d;
        u0(m,IM1,k,j,i) = w.vx;
        u0(m,IM2,k,j,i) = w.vy;
        u0(m,IM3,k,j,i) = w.vz;
        u0(m,IEN,k,j,i) = w.e;
      });
    }

    // remove net momentum
    Real t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
    Kokkos::parallel_reduce("net_mom_3", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &sum_t0, Real &sum_t1, Real &sum_t2,
                  Real &sum_t3) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      Real u_t = sqrt(1. + u0(m,IVX,k,j,i)*u0(m,IVX,k,j,i) +
                           u0(m,IVY,k,j,i)*u0(m,IVY,k,j,i) +
                           u0(m,IVZ,k,j,i)*u0(m,IVZ,k,j,i));

      Real den = u0(m,IDN,k,j,i)*u_t;
      Real mom1 = den*u0(m,IVX,k,j,i);
      Real mom2 = den*u0(m,IVY,k,j,i);
      Real mom3 = den*u0(m,IVZ,k,j,i);

      sum_t0 += den;
      sum_t1 += mom1;
      sum_t2 += mom2;
      sum_t3 += mom3;
    }, Kokkos::Sum<Real>(t0), Kokkos::Sum<Real>(t1),
       Kokkos::Sum<Real>(t2), Kokkos::Sum<Real>(t3));

#if MPI_PARALLEL_ENABLED
    Real m[4], gm[4];
    m[0] = t0; m[1] = t1; m[2] = t2; m[3] = t3;
    MPI_Allreduce(m, gm, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    t0 = gm[0]; t1 = gm[1]; t2 = gm[2]; t3 = gm[3];
#endif

    // Compute average velocity
    Real uA_x = t1/t0;
    Real uA_y = t2/t0;
    Real uA_z = t3/t0;

    Real uA_0 = sqrt(1. + uA_x*uA_x + uA_y*uA_y + uA_z*uA_z);
    Real betaA = sqrt(uA_x*uA_x + uA_y*uA_y + uA_z*uA_z)/uA_0;

    Real vx = uA_x/uA_0;
    Real vy = uA_y/uA_0;
    Real vz = uA_z/uA_0;

    // LIMIT temp

    if (pmy_pack->pmhd != nullptr) {
      auto &b = *bcc0;
      auto &eos = peos->eos_data;

      par_for("net_mom_4",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        u0(m,IEN,k,j,i) = fmin(u0(m,IEN,k,j,i), 40.*u0(m,IDN,k,j,i));

        // load single state conserved variables
        MHDPrim1D u;
        u.d = u0(m,IDN,k,j,i);
        u.vx = u0(m,IM1,k,j,i);
        u.vy = u0(m,IM2,k,j,i);
        u.vz = u0(m,IM3,k,j,i);
        u.e = u0(m,IEN,k,j,i);

        u.bx = 0.5*(b.x1f(m,k,j,i) + b.x1f(m,k,j,i+1));
        u.by = 0.5*(b.x2f(m,k,j,i) + b.x2f(m,k,j+1,i));
        u.bz = 0.5*(b.x3f(m,k,j,i) + b.x3f(m,k+1,j,i));

        HydCons1D u_out;
        SingleP2C_IdealSRMHD(u, eos.gamma, u_out);

        Real en = u_out.d + u_out.e;
        Real sx = u_out.mx;
        Real sy = u_out.my;
        Real sz = u_out.mz;

        Real dens = u_out.d;

        auto &w = u;

        Real lorentz = sqrt(1. + w.vx*w.vx + w.vy*w.vy + w.vz*w.vz);
        Real beta = sqrt(w.vx*w.vx + w.vy*w.vy + w.vz*w.vz)/lorentz;

        u0(m,IDN,k,j,i) = dens;  // *uA_0*(1.-beta*betaA);

        // Does not require knowledge of v
        u0(m,IEN,k,j,i) = uA_0*en - uA_0*(sx*vx + sy*vy + sz*vz);
        u0(m,IEN,k,j,i) -= u0(m,IDN,k,j,i);

        u0(m,IM1,k,j,i) = sx + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vx;
        u0(m,IM2,k,j,i) = sy + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vy;
        u0(m,IM3,k,j,i) = sz + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vz;

        u0(m,IM1,k,j,i) -= uA_0*en*vx;
        u0(m,IM2,k,j,i) -= uA_0*en*vy;
        u0(m,IM3,k,j,i) -= uA_0*en*vz;
      });
    } else {
      auto &eos = peos->eos_data;

      par_for("net_mom_4",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        u0(m,IEN,k,j,i) = fmin(u0(m,IEN,k,j,i), 40.*u0(m,IDN,k,j,i));

        // load single state conserved variables
        HydPrim1D u;
        u.d = u0(m,IDN,k,j,i);
        u.vx = u0(m,IM1,k,j,i);
        u.vy = u0(m,IM2,k,j,i);
        u.vz = u0(m,IM3,k,j,i);
        u.e = u0(m,IEN,k,j,i);

        HydCons1D u_out;
        SingleP2C_IdealSRHyd(u, eos.gamma, u_out);

        Real en = u_out.d + u_out.e;
        Real sx = u_out.mx;
        Real sy = u_out.my;
        Real sz = u_out.mz;

        Real dens = u_out.d;

        auto &w = u;

        Real lorentz = sqrt(1. + w.vx*w.vx + w.vy*w.vy + w.vz*w.vz);
        Real beta = sqrt(w.vx*w.vx + w.vy*w.vy + w.vz*w.vz)/lorentz;

        u0(m,IDN,k,j,i) = dens;  //*uA_0*(1.-beta*betaA);

        // Does not require knowledge of v
        u0(m,IEN,k,j,i) = uA_0*en - uA_0*(sx*vx + sy*vy + sz*vz);
        u0(m,IEN,k,j,i) -= u0(m,IDN,k,j,i);
        u0(m,IM1,k,j,i) = sx + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vx;
        u0(m,IM2,k,j,i) = sy + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vy;
        u0(m,IM3,k,j,i) = sz + (uA_0 - 1.)/(betaA*betaA)*(sx*vx + sy*vy + sz*vz)*vz;
        u0(m,IM1,k,j,i) -= uA_0*en*vx;
        u0(m,IM2,k,j,i) -= uA_0*en*vy;
        u0(m,IM3,k,j,i) -= uA_0*en*vz;
      });
    }

  } else {
    // remove the net momentum of the gas (the kick adds none: <rho force_tmp> = 0, so
    // this removes only round-off and any bulk flow).  Volume means (#381, SMR), and
    // the kinetic energy removed leaves the total energy too, so the internal energy is
    // unchanged (as for the kick).
    auto &size = pmy_pack->pmb->mb_size;
    const Real vol = (pm->mesh_size.x1max - pm->mesh_size.x1min)*
                     (pm->mesh_size.x2max - pm->mesh_size.x2min)*
                     (pm->mesh_size.x3max - pm->mesh_size.x3min);
    Real t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
    Kokkos::parallel_reduce("net_mom_3", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, Real &sum_t0, Real &sum_t1, Real &sum_t2,
                  Real &sum_t3) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      Real wv = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;
      Real den = u0(m,IDN,k,j,i);
      Real mom1 = u0(m,IM1,k,j,i);
      Real mom2 = u0(m,IM2,k,j,i);
      Real mom3 = u0(m,IM3,k,j,i);
      if (flag_twofl) {
        den += u0_(m,IDN,k,j,i);
        mom1 += u0_(m,IM1,k,j,i);
        mom2 += u0_(m,IM2,k,j,i);
        mom3 += u0_(m,IM3,k,j,i);
      }

      sum_t0 += wv*den;
      sum_t1 += wv*mom1;
      sum_t2 += wv*mom2;
      sum_t3 += wv*mom3;
    }, Kokkos::Sum<Real>(t0), Kokkos::Sum<Real>(t1),
       Kokkos::Sum<Real>(t2), Kokkos::Sum<Real>(t3));

#if MPI_PARALLEL_ENABLED
    Real m[4], gm[4];
    m[0] = t0; m[1] = t1; m[2] = t2; m[3] = t3;
    MPI_Allreduce(m, gm, 4, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
    t0 = gm[0]; t1 = gm[1]; t2 = gm[2]; t3 = gm[3];
#endif
    // mean velocity of the gas
    const Real ua1 = t1/t0, ua2 = t2/t0, ua3 = t3/t0;

    par_for("net_mom_4",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
    KOKKOS_LAMBDA(int m, int k, int j, int i) {
      Real den = u0(m,IDN,k,j,i);
      if (en0) {
        u0(m,IEN,k,j,i) += -(u0(m,IM1,k,j,i)*ua1 + u0(m,IM2,k,j,i)*ua2
                             + u0(m,IM3,k,j,i)*ua3)
                           + 0.5*den*(ua1*ua1 + ua2*ua2 + ua3*ua3);
      }
      u0(m,IM1,k,j,i) -= den*ua1;
      u0(m,IM2,k,j,i) -= den*ua2;
      u0(m,IM3,k,j,i) -= den*ua3;
      if (flag_twofl) {
        den = u0_(m,IDN,k,j,i);
        if (en1) {
          u0_(m,IEN,k,j,i) += -(u0_(m,IM1,k,j,i)*ua1 + u0_(m,IM2,k,j,i)*ua2
                                + u0_(m,IM3,k,j,i)*ua3)
                              + 0.5*den*(ua1*ua1 + ua2*ua2 + ua3*ua3);
        }
        u0_(m,IM1,k,j,i) -= den*ua1;
        u0_(m,IM2,k,j,i) -= den*ua2;
        u0_(m,IM3,k,j,i) -= den*ua3;
      }
    });
  }

  return TaskStatus::complete;
}
