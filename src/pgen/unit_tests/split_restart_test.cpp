//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file split_restart_test.cpp
//  \brief Restart round-trip of the operator-split radiation energies (#287).
//
//  The grey FLD `erad` and multigroup FLD `erad_mg` fields of the MHD package were not
//  written to restart files, so a restart silently reset the radiation energy.  This
//  pgen runs the real driver (MHD + operator-split grey and/or multigroup FLD) on a
//  static uniform gas with a Gaussian radiation-energy bump, and at the end writes a
//  checksum file (sums over active cells of erad, erad_mg and the total energy, printed
//  with 17 digits, plus time and cycle) named split_restart_<problem/tag>.txt.
//
//  ORACLE (identity).  A run restarted from a mid-run restart file must end in exactly
//  the same state as the uninterrupted run (bitwise equal checksums).  The wrapper
//  tst/test_suite/unit_tests/test_unit_split_restart_cpu.py runs both and compares.

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
char g_tag[64] = "run";   // problem/tag, names the checksum file

//! sum of component range [0,nvar) of a 5D field over active cells, on all ranks
Real ActiveSum(MeshBlockPack *pmbp, const DvceArray5D<Real> &a, int n0, int n1) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmbp->nmb_thispack - 1;
  Real s = 0.0;
  Kokkos::parallel_reduce("split_rst_sum",
    Kokkos::MDRangePolicy<Kokkos::Rank<5>>({0,n0,ks,js,is},{nmb1+1,n1,ke+1,je+1,ie+1}),
    KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int i,
                  Real &ls) { ls += a(m,n,k,j,i); }, Kokkos::Sum<Real>(s));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  return s;
}

void SplitRestartFinal(ParameterInput *pin, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  Real se = 0.0, smg = 0.0;
  if (pmhd->pfld_op != nullptr) { se = ActiveSum(pmbp, pmhd->erad, 0, 1); }
  if (pmhd->pmg_op != nullptr) {
    smg = ActiveSum(pmbp, pmhd->erad_mg, 0, pmhd->erad_mg.extent_int(1));
  }
  Real st = ActiveSum(pmbp, pmhd->u0, IEN, IEN+1);
  if (global_variable::my_rank == 0) {
    char line[512];
    std::snprintf(line, sizeof(line), "erad=%.17g erad_mg=%.17g etot=%.17g time=%.17g "
                  "ncycle=%d\n", se, smg, st, pm->time, pm->ncycle);
    std::string fname = std::string("split_restart_") + g_tag + ".txt";
    FILE *f = std::fopen(fname.c_str(), "w");
    if (f != nullptr) { std::fputs(line, f); std::fclose(f); }
    std::cout << "### split_restart_test [" << g_tag << "] " << line;
  }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Seed a static uniform gas + Gaussian radiation bump (fresh start only); enroll
//! the checksum hook on both fresh start and restart.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  std::snprintf(g_tag, sizeof(g_tag), "%s",
                pin->GetOrAddString("problem", "tag", "run").c_str());
  pgen_final_func = SplitRestartFinal;
  if (restart) { return; }   // state (u0, b0, erad, erad_mg) comes from the file

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is;
  const int nmb1 = pmbp->nmb_thispack - 1;
  auto size = pmbp->pmb->mb_size;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  const Real e_floor = pin->GetOrAddReal("problem", "e_floor", 0.1);
  const Real xc = 0.5*(pin->GetReal("mesh", "x1min") + pin->GetReal("mesh", "x1max"));
  const Real w = 0.1*(pin->GetReal("mesh", "x1max") - pin->GetReal("mesh", "x1min"));

  Kokkos::deep_copy(pmhd->b0.x1f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x2f, 0.0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto u0 = pmhd->u0;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const int nsc = pmhd->nscalars, nmhd = pmhd->nmhd;
  par_for("split_rst_u", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    u0(m,IDN,k,j,i) = 1.0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = 1.0/gm1;
    for (int n = 0; n < nsc; ++n) { u0(m,nmhd+n,k,j,i) = 0.5/gm1; }
  });
  auto bump = [=] KOKKOS_FUNCTION (int m, int i) -> Real {
    Real x = size.d_view(m).x1min + (static_cast<Real>(i - is) + 0.5)*size.d_view(m).dx1;
    return e_floor + Kokkos::exp(-SQR((x - xc)/w));
  };
  if (pmhd->pfld_op != nullptr) {
    auto er = pmhd->erad;
    par_for("split_rst_erad", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      er(m,0,k,j,i) = bump(m, i);
    });
  }
  if (pmhd->pmg_op != nullptr) {
    auto emg = pmhd->erad_mg;
    const int ng = emg.extent_int(1);
    par_for("split_rst_eradmg", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      for (int g = 0; g < ng; ++g) { emg(m,g,k,j,i) = bump(m, i)/static_cast<Real>(g+1); }
    });
  }
}
