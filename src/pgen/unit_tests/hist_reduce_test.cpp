//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hist_reduce_test.cpp
//  \brief #357: the per-column cross-rank reduction of history output (SUM / MAX / MIN).
//
// Enrolls a user history whose columns hold rank-dependent values with a closed-form
// global result, and lets the normal history output (history.cpp WriteOutputFile) reduce
// them.  With rank r = 0..N-1 and v = r+1:
//   sum      = v      (default SUM)   ->  N(N+1)/2
//   max      = v      (SetMax)        ->  N
//   min      = v      (SetMin)        ->  1
//   max_neg  = -v     (SetMax)        ->  -1   (a rank-0-only / zero-padding scheme
//                                              would give 0 here)
//   min_neg  = -v     (SetMin)        ->  -N
//   sum2     = 2v     (default SUM)   ->  N(N+1)   (a SUM column after MAX/MIN ones:
//                                              the per-column pick does not shift)
// The python wrappers (test_unit_hist_reduce_{cpu,mpicpu}.py) read the .user.hst file
// and check every column against these values.  The pgen itself only sets up a uniform
// hydro state; no time integration is needed (the t = 0 history row is enough), but the
// deck runs a few cycles so several rows (several calls of the user history, each
// starting from ResetReductions) are checked.

#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "outputs/outputs.hpp"
#include "pgen/pgen.hpp"

namespace {
void HistReduceHistory(HistoryData *pdata, Mesh *pm) {
  const Real v = static_cast<Real>(global_variable::my_rank + 1);
  pdata->nhist = 6;
  pdata->label[0] = "sum";
  pdata->label[1] = "max";
  pdata->label[2] = "min";
  pdata->label[3] = "max_neg";
  pdata->label[4] = "min_neg";
  pdata->label[5] = "sum2";
  pdata->hdata[0] = v;
  pdata->hdata[1] = v;
  pdata->hdata[2] = v;
  pdata->hdata[3] = -v;
  pdata->hdata[4] = -v;
  pdata->hdata[5] = 2.0*v;
  pdata->SetMax(1);
  pdata->SetMin(2);
  pdata->SetMax(3);
  pdata->SetMin(4);
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) { pdata->hdata[n] = 0.0; }
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Uniform hydro state at rest; enrolls the reduction-test history.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_hist_func = HistReduceHistory;
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "hist_reduce_test requires a <hydro> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  auto u0 = pmbp->phydro->u0;
  Kokkos::deep_copy(u0, 0.0);
  auto sub_d = Kokkos::subview(u0, Kokkos::ALL, static_cast<int>(IDN), Kokkos::ALL,
                               Kokkos::ALL, Kokkos::ALL);
  auto sub_e = Kokkos::subview(u0, Kokkos::ALL, static_cast<int>(IEN), Kokkos::ALL,
                               Kokkos::ALL, Kokkos::ALL);
  Kokkos::deep_copy(sub_d, 1.0);
  Kokkos::deep_copy(sub_e, 1.0);
}
