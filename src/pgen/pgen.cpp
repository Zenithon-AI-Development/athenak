//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file pgen.cpp
//! \brief Implementation of constructors and functions in class ProblemGenerator.
//! Default constructor calls problem generator function, while  constructor for restarts
//! reads data from restart file, as well as re-initializing problem-specific data.

#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>
#include <cstdio>

#include "athena.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/mesh_refinement.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coord_geometry.hpp"
#include "coordinates/coordinates.hpp"
#include "z4c/compact_object_tracker.hpp"
#include "z4c/z4c.hpp"
#include "radiation/radiation.hpp"
#include "srcterms/hed_sources.hpp"
#include "srcterms/turb_driver.hpp"
#include "pgen.hpp"

namespace {
// #447: a broken record is found on the reading rank only, while the other ranks wait in
// MPI_Bcast; abort the whole job instead of leaving them hanging
[[noreturn]] void AbortBrokenRestartRecord() {
#if MPI_PARALLEL_ENABLED
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
  exit(EXIT_FAILURE);
}
}  // namespace

//----------------------------------------------------------------------------------------
// default constructor, calls pgen function.

ProblemGenerator::ProblemGenerator(ParameterInput *pin, Mesh *pm) :
    user_bcs(false),
    user_srcs(false),
    user_hist(false),
    pmy_mesh_(pm) {
  // check for user-defined boundary conditions
  for (int dir=0; dir<6; ++dir) {
    if (pm->mesh_bcs[dir] == BoundaryFlag::user) {
      user_bcs = true;
    }
  }

  user_srcs = pin->GetOrAddBoolean("problem","user_srcs",false);
  user_hist = pin->GetOrAddBoolean("problem","user_hist",false);

  // second argument false since this IS NOT a restart
  CallProblemGenerator(pin, false);

  // Check that user defined BCs were enrolled if needed
  if (user_bcs) {
    if (user_bcs_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User BCs specified in <mesh> block, but not enrolled "
                << "by SetProblemData()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  // Check that user defined srcterms were enrolled if needed
  if (user_srcs) {
    if (user_srcs_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User SRCs specified in <problem> block, but not "
                << "enrolled by UserProblem()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  // Check that user defined history outputs were enrolled if needed
  if (user_hist) {
    if (user_hist_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User history output specified in <problem> block, but "
                << "not enrolled by UserProblem()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
}

//----------------------------------------------------------------------------------------
// constructor for restarts
// When called, data needed to rebuild mesh has been read from restart file by
// Mesh::BuildTreeFromRestart() function. This constructor reads from the restart file and
// initializes all the dependent variables (u0,b0,etc) stored in each Physics class. It
// also calls ProblemGenerator::SetProblemData() function to set any user-defined BCs,
// and any data necessary for restart runs to continue correctly.

ProblemGenerator::ProblemGenerator(ParameterInput *pin, Mesh *pm, IOWrapper resfile,
                                   bool single_file_per_rank) :
    user_bcs(false),
    user_srcs(false),
    user_hist(false),
    pmy_mesh_(pm) {
  // check for user-defined boundary conditions
  for (int dir=0; dir<6; ++dir) {
    if (pm->mesh_bcs[dir] == BoundaryFlag::user) {
      user_bcs = true;
    }
  }
  user_srcs = pin->GetOrAddBoolean("problem","user_srcs",false);
  user_hist = pin->GetOrAddBoolean("problem","user_hist",false);

  // get spatial dimensions of arrays, including ghost zones
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int nout1 = indcs.nx1 + 2*(indcs.ng);
  int nout2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int nout3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  int nmb = pm->pmb_pack->nmb_thispack;
  // calculate total number of CC variables
  hydro::Hydro* phydro = pm->pmb_pack->phydro;
  mhd::MHD* pmhd = pm->pmb_pack->pmhd;
  adm::ADM* padm = pm->pmb_pack->padm;
  z4c::Z4c* pz4c = pm->pmb_pack->pz4c;
  radiation::Radiation* prad=pm->pmb_pack->prad;
  TurbulenceDriver* pturb=pm->pmb_pack->pturb;
  int nrad = 0, nhydro = 0, nmhd = 0, nforce = 3, nadm = 0, nz4c = 0;
  if (phydro != nullptr) {
    nhydro = phydro->nhydro + phydro->nscalars;
  }
  // #287: components of the operator-split radiation energies (0 when operator is off)
  int nerad = 0, neradmg = 0;
  if (pmhd != nullptr) {
    nmhd = pmhd->nmhd + pmhd->nscalars;
    if (pmhd->pfld_op != nullptr) { nerad = pmhd->erad.extent_int(1); }
    if (pmhd->pmg_op != nullptr) { neradmg = pmhd->erad_mg.extent_int(1); }
  }
  // #449: w0(IEN) of the EOS whose floors ConsToPrim cannot recompute (hydro, then MHD)
  const bool weint_hyd = (phydro != nullptr) && phydro->peos->RestartStoresPrimEnergy();
  const bool weint_mhd = (pmhd != nullptr) && pmhd->peos->RestartStoresPrimEnergy();
  int nweint = (weint_hyd ? 1 : 0) + (weint_mhd ? 1 : 0);
  if (prad != nullptr) {
    nrad = prad->prgeo->nangles;
  }
  if (pz4c != nullptr) {
    nz4c = pz4c->nz4c;
  } else if (padm != nullptr) {
    nadm = padm->nadm;
  }

  // root process reads z4c last_output_time and tracker data
  if (pz4c != nullptr) {
    Real last_output_time;
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      if (resfile.Read_Reals(&last_output_time, 1,single_file_per_rank) != 1) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "z4c::last_output_time data size read from restart "
                  << "file is incorrect, restart file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      MPI_Bcast(&last_output_time, sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
    }
#endif
    pz4c->last_output_time = last_output_time;

    for (auto &pt : pz4c->ptracker) {
      Real pos[3];
      if (global_variable::my_rank == 0 || single_file_per_rank) {
        if (resfile.Read_Reals(&pos[0], 3, single_file_per_rank) != 3) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "compact object tracker data size read from restart "
                    << "file is incorrect, restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
      }
#if MPI_PARALLEL_ENABLED
      if (!single_file_per_rank) {
        MPI_Bcast(&pos[0], 3*sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
      }
#endif
      pt->SetPos(&pos[0]);
    }
  }

  if (pturb != nullptr) {
    // root process reads size the random seed
    char *rng_data = new char[sizeof(RNG_State)];
    // the master process reads the variables data
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      if (resfile.Read_bytes(rng_data, 1, sizeof(RNG_State), single_file_per_rank)
          != sizeof(RNG_State)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "RNG data size read from restart file is incorrect, "
                  << "restart file is broken." << std::endl;
        exit(EXIT_FAILURE);
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      // then broadcast the RNG information
      MPI_Bcast(rng_data, sizeof(RNG_State), MPI_CHAR, 0, MPI_COMM_WORLD);
    }
#endif
    std::memcpy(&(pturb->rstate), &(rng_data[0]), sizeof(RNG_State));
  }

  // HED cumulative tallies (#356): a shared file holds the sums over all ranks, which
  // rank 0 takes as its running sums (the other ranks restart theirs from 0, so the
  // summed history columns continue); a file per rank holds each rank's own values.
  // The record starts with a magic number and a count; a file without it (written
  // before #356, or by a run without HED sources that now adds them) is read with the
  // tallies at 0, and the file position is restored.
  hed::HEDSources *phed = (pmhd != nullptr) ? pmhd->phed : nullptr;
  if (phed != nullptr) {
    const int ntal = hed::HEDSources::kNumRestartTallies;
    Real rec[2 + hed::HEDSources::kNumRestartTallies];
    for (int n = 0; n < 2 + ntal; ++n) { rec[n] = 0.0; }
    int found = 0;
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      IOWrapperSizeT pos = resfile.GetPosition(single_file_per_rank);
      if (resfile.Read_Reals(&rec[0], 2, single_file_per_rank) == 2 &&
          rec[0] == hed::HEDSources::kRestartMagic) {
        if (static_cast<int>(rec[1]) != ntal ||
            resfile.Read_Reals(&rec[2], ntal, single_file_per_rank)
              != static_cast<std::size_t>(ntal)) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "HED tally record in restart file has "
                    << rec[1] << " values (expected " << ntal << "), restart file is "
                    << "broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        found = 1;
      } else {
        resfile.Seek(pos, single_file_per_rank);
        rec[0] = rec[1] = 0.0;
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      MPI_Bcast(&rec[0], (2 + ntal)*sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
      MPI_Bcast(&found, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
#endif
    if (!found && global_variable::my_rank == 0) {
      std::cout << "### WARNING: restart file has no HED tally record (written before "
                << "#356 or without <preheat>/<burn>/<alpha>); the cumulative HED "
                << "tallies restart from 0." << std::endl;
    }
    phed->SetRestartTallies(&rec[2],
                            global_variable::my_rank == 0 || single_file_per_rank);
  }

  // #447: the problem generator's record (magic number, count, values), written after
  // the HED record by a pgen that enrolls user_rst_func.  Like the HED record it is
  // optional: without the magic number the file position is restored and
  // user_rst_found stays false; UserProblem(pin, true) decides whether it can go on.
  {
    Real hdr[2] = {0.0, 0.0};
    int found = 0, nval = 0;
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      IOWrapperSizeT pos = resfile.GetPosition(single_file_per_rank);
      if (resfile.Read_Reals(&hdr[0], 2, single_file_per_rank) == 2 &&
          hdr[0] == kUserRestartMagic) {
        nval = static_cast<int>(hdr[1]);
        if (nval < 0 || static_cast<Real>(nval) != hdr[1]) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "problem generator record in restart file has a "
                    << "bad count (" << hdr[1] << "), restart file is broken."
                    << std::endl;
          AbortBrokenRestartRecord();
        }
        found = 1;
      } else {
        resfile.Seek(pos, single_file_per_rank);
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      MPI_Bcast(&found, 1, MPI_INT, 0, MPI_COMM_WORLD);
      MPI_Bcast(&nval, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
#endif
    if (found) {
      user_rst_data.assign(nval, 0.0);
      if ((global_variable::my_rank == 0 || single_file_per_rank) && nval > 0) {
        if (resfile.Read_Reals(user_rst_data.data(), nval, single_file_per_rank)
            != static_cast<std::size_t>(nval)) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "problem generator record in restart file is "
                    << "short, restart file is broken." << std::endl;
          AbortBrokenRestartRecord();
        }
      }
#if MPI_PARALLEL_ENABLED
      if (!single_file_per_rank && nval > 0) {
        MPI_Bcast(user_rst_data.data(), nval*sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
      }
#endif
      user_rst_found = true;
    }
  }

  // #447: the step record (restart.cpp), after the problem-generator record: magic,
  // count, whether this cycle's NewTimeStep and AMR check are still to come (flags),
  // PhysicsTimeStep and cfl_no at the dump, then (AMR runs) the per-MeshBlock cycles
  // since the last (de)refinement.
  // A file without it (written before #447) leaves rst_step_record false:
  // Driver::Initialize then recomputes dt and skips the AMR check, as before.  A record
  // whose AMR part does not match the refinement mode of the restarted run (adaptive on
  // one side only) is used without it: the counters start from 0, with a WARNING.
  {
    constexpr int kFixed = 4;
    Real hdr[2 + kFixed] = {0.0, 0.0, -1.0, -1.0, 0.0, 0.0};
    int found = 0, ncyc_file = 0;
    const bool amr = (pm->adaptive && pm->pmr != nullptr);
    std::vector<Real> cyc(pm->nmb_total, 0.0);
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      IOWrapperSizeT pos = resfile.GetPosition(single_file_per_rank);
      if (resfile.Read_Reals(&hdr[0], 2, single_file_per_rank) == 2 &&
          hdr[0] == Mesh::kStepRestartMagic) {
        const int nval = static_cast<int>(hdr[1]);
        ncyc_file = nval - kFixed;
        if ((ncyc_file != 0 && ncyc_file != pm->nmb_total) ||
            resfile.Read_Reals(&hdr[2], kFixed, single_file_per_rank) != kFixed ||
            (ncyc_file > 0 &&
             resfile.Read_Reals(cyc.data(), ncyc_file, single_file_per_rank)
               != static_cast<std::size_t>(ncyc_file))) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "step record in restart file has " << hdr[1]
                    << " values (expected " << kFixed << " or " << kFixed + pm->nmb_total
                    << "), restart file is broken." << std::endl;
          AbortBrokenRestartRecord();
        }
        found = 1;
      } else {
        resfile.Seek(pos, single_file_per_rank);
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      MPI_Bcast(&found, 1, MPI_INT, 0, MPI_COMM_WORLD);
      MPI_Bcast(&ncyc_file, 1, MPI_INT, 0, MPI_COMM_WORLD);
      MPI_Bcast(&hdr[0], (2 + kFixed)*sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
      if (ncyc_file > 0) {
        MPI_Bcast(cyc.data(), ncyc_file*sizeof(Real), MPI_CHAR, 0, MPI_COMM_WORLD);
      }
    }
#endif
    if (found) {
      pm->rst_step_record = true;
      pm->rst_newdt_pending = (hdr[2] != 0.0);
      pm->rst_amr_check_pending = (hdr[3] != 0.0);
      pm->rst_dt_phys = hdr[4];
      pm->rst_cfl_no = hdr[5];
      pm->ncycle_newdt = pm->ncycle - (pm->rst_newdt_pending ? 1 : 0);
      pm->ncycle_amr_check = pm->ncycle - (pm->rst_amr_check_pending ? 1 : 0);
    }
    if (amr && found && ncyc_file > 0) {
      for (int m=0; m<pm->nmb_total; ++m) {
        pm->pmr->ncyc_since_ref(m) = static_cast<int>(cyc[m]);
      }
    } else if (amr && global_variable::my_rank == 0) {
      std::cout << "### WARNING: restart file has no AMR cycle counters (written before "
                << "#447, or by a run without adaptive refinement): the cycles since the "
                << "last (de)refinement restart from 0 (no MeshBlock (de)refines for "
                << "refinement_interval cycles), so the run is not the original one bit "
                << "for bit." << std::endl;
    }
  }

  // #449: the w0(IEN) record {magic, count}, after the step record; a file without it
  // (written before #449, or by an EOS that stores no w0) has no w0(IEN) section.
  int nweint_file = 0;
  {
    Real rec[2] = {0.0, 0.0};
    if (global_variable::my_rank == 0 || single_file_per_rank) {
      IOWrapperSizeT pos = resfile.GetPosition(single_file_per_rank);
      if (resfile.Read_Reals(&rec[0], 2, single_file_per_rank) == 2 &&
          rec[0] == Mesh::kPrimEnergyRestartMagic) {
        nweint_file = static_cast<int>(rec[1]);
      } else {
        resfile.Seek(pos, single_file_per_rank);
      }
    }
#if MPI_PARALLEL_ENABLED
    if (!single_file_per_rank) {
      MPI_Bcast(&nweint_file, 1, MPI_INT, 0, MPI_COMM_WORLD);
    }
#endif
  }

  // root process reads size of CC and FC data arrays from restart file
  IOWrapperSizeT variablesize = sizeof(IOWrapperSizeT);
  char *variabledata = new char[variablesize];
  if (global_variable::my_rank == 0 || single_file_per_rank) {
    if (resfile.Read_bytes(variabledata, 1, variablesize, single_file_per_rank)
        != variablesize) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Variable data size read from restart file is incorrect, "
                << "restart file is broken." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
#if MPI_PARALLEL_ENABLED
  // then broadcast the datasize information
  if (!single_file_per_rank) {
    MPI_Bcast(variabledata, variablesize, MPI_CHAR, 0, MPI_COMM_WORLD);
  }
#endif
  IOWrapperSizeT data_size;
  std::memcpy(&data_size, &(variabledata[0]), sizeof(IOWrapperSizeT));

  // calculate total number of CC variables
  IOWrapperSizeT headeroffset;
  // master process gets file offset
  if (global_variable::my_rank == 0 || single_file_per_rank) {
    headeroffset = resfile.GetPosition(single_file_per_rank);
  }
#if MPI_PARALLEL_ENABLED
  // then broadcasts it
  if (!single_file_per_rank) {
    MPI_Bcast(&headeroffset, sizeof(IOWrapperSizeT), MPI_CHAR, 0, MPI_COMM_WORLD);
  }
#endif

  IOWrapperSizeT data_size_ = 0;
  if (phydro != nullptr) {
    data_size_ += nout1*nout2*nout3*nhydro*sizeof(Real); // hydro u0
  }
  if (pmhd != nullptr) {
    data_size_ += nout1*nout2*nout3*nmhd*sizeof(Real);   // mhd u0
    data_size_ += (nout1+1)*nout2*nout3*sizeof(Real);    // mhd b0.x1f
    data_size_ += nout1*(nout2+1)*nout3*sizeof(Real);    // mhd b0.x2f
    data_size_ += nout1*nout2*(nout3+1)*sizeof(Real);    // mhd b0.x3f
  }
  if (prad != nullptr) {
    data_size_ += nout1*nout2*nout3*nrad*sizeof(Real);   // rad i0
  }
  if (pturb != nullptr) {
    data_size_ += nout1*nout2*nout3*nforce*sizeof(Real); // forcing
  }
  if (pz4c != nullptr) {
    data_size_ += nout1*nout2*nout3*nz4c*sizeof(Real);   // z4c u0
  } else if (padm != nullptr) {
    data_size_ += nout1*nout2*nout3*nadm*sizeof(Real);   // adm u_adm
  }
  data_size_ += nout1*nout2*nout3*nerad*sizeof(Real);     // mhd erad    (#287)
  data_size_ += nout1*nout2*nout3*neradmg*sizeof(Real);   // mhd erad_mg (#287)

  // #449: w0(IEN) follows erad_mg, marked by the w0(IEN) record.  A file without it
  // (written before #449) still loads: w0 is recomputed from u0, as before, which differs
  // at round-off in floored cells.  A count that does not match this run's EOS stops.
  if (nweint_file != 0 && nweint_file != nweint) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "restart file holds " << nweint_file << " w0(IEN) "
              << "component(s), this run's EOS expects " << nweint << " (the EOS or "
              << "the hydro/MHD set changed), restart file cannot be used." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (nweint > 0 && nweint_file == 0) {
    nweint = 0;
    if (global_variable::my_rank == 0) {
      std::cout << "### WARNING: restart file has no primitive internal energy w0 "
                << "(written before #449): w0 is recomputed from u0, so cells at the "
                << "energy or temperature floor can differ at round-off and the run is "
                << "not the original one bit for bit." << std::endl;
    }
  }
  if (nweint > 0) {
    data_size_ += nout1*nout2*nout3*nweint*sizeof(Real);
    pm->rst_prim_energy = true;
  }
  const IOWrapperSizeT erad_bytes = nout1*nout2*nout3*(nerad + neradmg)*sizeof(Real);
  if (erad_bytes > 0 && data_size_ - erad_bytes == data_size) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "restart file has no erad/erad_mg records (written before "
              << "#287, or with fld/mgfld_operator_split off); it cannot resume a run "
              << "with the operator-split FLD radiation on." << std::endl;
    exit(EXIT_FAILURE);
  }
  if (data_size_ != data_size) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "CC data size read from restart file not equal to size "
              << "of Hydro, MHD, Rad, and/or Z4c arrays, restart file is broken."
              << std::endl;

    exit(EXIT_FAILURE);
  }

  // #379: a file per rank holds the data of the MeshBlocks this rank owned when it was
  // written, located by the load balance of that run.  It is only valid on the same
  // number of ranks; then this rank's file ends exactly after its nmb_thisrank blocks.
  // Check that (the last byte exists, the next does not), so a restart on another rank
  // count stops here with a clear message instead of a read error further on.
  if (single_file_per_rank) {
    IOWrapperSizeT end = headeroffset + data_size*pm->nmb_thisrank;
    char probe[2];
    bool ok = (resfile.Read_bytes_at(&probe[0], 1, 1, end - 1, true) == 1) &&
              (resfile.Read_bytes_at(&probe[1], 1, 1, end, true) == 0);
    if (!ok) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "per-rank restart file of rank "
                << global_variable::my_rank
                << " does not hold the " << pm->nmb_thisrank << " MeshBlock(s) this rank "
                << "owns on " << global_variable::nranks << " ranks: restart from "
                << "single_file_per_rank files needs the number of MPI ranks they were "
                << "written with (more ranks than files stop earlier, at the open of a"
                << " missing rank_ file)." << std::endl;
#if MPI_PARALLEL_ENABLED
      // only some ranks may fail the check: stop all of them (the others would wait
      // in a later collective)
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
      exit(EXIT_FAILURE);
    }
  }

  // read CC data into host array
  int mygids = pm->gids_eachrank[global_variable::my_rank];
  IOWrapperSizeT offset_myrank = headeroffset;
  if (!single_file_per_rank) {
    offset_myrank += data_size_ * pm->gids_eachrank[global_variable::my_rank];
  }
  IOWrapperSizeT myoffset = offset_myrank;

  HostArray5D<Real> ccin("rst-cc-in", 1, 1, 1, 1, 1);
  HostFaceFld4D<Real> fcin("rst-fc-in", 1, 1, 1, 1);

  // calculate max/min number of MeshBlocks across all ranks
  int noutmbs_max = pm->nmb_eachrank[0];
  int noutmbs_min = pm->nmb_eachrank[0];
  for (int i=0; i<(global_variable::nranks); ++i) {
    noutmbs_max = std::max(noutmbs_max,pm->nmb_eachrank[i]);
    noutmbs_min = std::min(noutmbs_min,pm->nmb_eachrank[i]);
  }

  if (phydro != nullptr) {
    Kokkos::realloc(ccin, nmb, nhydro, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset, single_file_per_rank)
            != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC hydro data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset, single_file_per_rank)
            != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC hydro data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(phydro->u0, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nhydro*sizeof(Real); // hydro u0
    myoffset = offset_myrank;
  }

  if (pmhd != nullptr) {
    Kokkos::realloc(ccin, nmb, nmhd, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                   Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset, single_file_per_rank)
            != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC mhd data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset, single_file_per_rank)
            != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC mhd data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pmhd->u0, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nmhd*sizeof(Real);   // mhd u0
    myoffset = offset_myrank;

    Kokkos::realloc(fcin.x1f, nmb, nout3, nout2, nout1+1);
    Kokkos::realloc(fcin.x2f, nmb, nout3, nout2+1, nout1);
    Kokkos::realloc(fcin.x3f, nmb, nout3+1, nout2, nout1);
    // read FC data into host array, again one MeshBlock at a time
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to write, so write collectively
      if (m < noutmbs_min) {
        // get ptr to x1-face field
        auto x1fptr = Kokkos::subview(fcin.x1f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        int fldcnt = x1fptr.size();

        if (resfile.Read_Reals_at_all(x1fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x1f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x2-face field
        auto x2fptr = Kokkos::subview(fcin.x2f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x2fptr.size();

        if (resfile.Read_Reals_at_all(x2fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x2f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x3-face field
        auto x3fptr = Kokkos::subview(fcin.x3f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x3fptr.size();

        if (resfile.Read_Reals_at_all(x3fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x3f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        myoffset += data_size-(x1fptr.size()+x2fptr.size()+x3fptr.size())*sizeof(Real);
      } else if (m < pm->nmb_thisrank) {
        // get ptr to x1-face field
        auto x1fptr = Kokkos::subview(fcin.x1f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        int fldcnt = x1fptr.size();

        if (resfile.Read_Reals_at(x1fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x1f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x2-face field
        auto x2fptr = Kokkos::subview(fcin.x2f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x2fptr.size();

        if (resfile.Read_Reals_at(x2fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x2f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        // get ptr to x3-face field
        auto x3fptr = Kokkos::subview(fcin.x3f, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        fldcnt = x3fptr.size();

        if (resfile.Read_Reals_at(x3fptr.data(), fldcnt, myoffset,
                                      single_file_per_rank) != fldcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Input b0.x3f field not read correctly from rst file, "
                << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += fldcnt*sizeof(Real);

        myoffset += data_size-(x1fptr.size()+x2fptr.size()+x3fptr.size())*sizeof(Real);
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x1f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x1f);
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x2f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x2f);
    Kokkos::deep_copy(Kokkos::subview(pmhd->b0.x3f, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL), fcin.x3f);
    offset_myrank += (nout1+1)*nout2*nout3*sizeof(Real);    // mhd b0.x1f
    offset_myrank += nout1*(nout2+1)*nout3*sizeof(Real);    // mhd b0.x2f
    offset_myrank += nout1*nout2*(nout3+1)*sizeof(Real);    // mhd b0.x3f
    myoffset = offset_myrank;
  }

  if (prad != nullptr) {
    Kokkos::realloc(ccin, nmb, nrad, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC rad data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC rad data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(prad->i0, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nrad*sizeof(Real);   // radiation i0
    myoffset = offset_myrank;
  }

  if (pturb != nullptr) {
    Kokkos::realloc(ccin, nmb, nforce, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC turb data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC turb data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pturb->force, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nforce*sizeof(Real); // forcing
    myoffset = offset_myrank;
  }

  if (pz4c != nullptr) {
    Kokkos::realloc(ccin, nmb, nz4c, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC z4c data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC z4c data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pz4c->u0, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nz4c*sizeof(Real);   // z4c u0
    myoffset = offset_myrank;

    // We also need to reinitialize the ADM data.
    pz4c->Z4cToADM(pmy_mesh_->pmb_pack);
  } else if (padm != nullptr) {
    Kokkos::realloc(ccin, nmb, nadm, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        // get ptr to cell-centered MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC adm data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;

      // some ranks are finished writing, so use non-collective write
      } else if (m < pm->nmb_thisrank) {
        // get ptr to MeshBlock data
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        int mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "CC adm data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(padm->u_adm, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nadm*sizeof(Real);   // adm u_adm
    myoffset = offset_myrank;
  }

  // #287: operator-split radiation energies (appended last by the restart writer).
  if (nerad > 0) {
    Kokkos::realloc(ccin, nmb, nerad, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "mhd erad data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      // some ranks are finished reading, so use non-collective read
      } else if (m < pm->nmb_thisrank) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "mhd erad data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pmhd->erad, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*nerad*sizeof(Real);   // mhd erad
    myoffset = offset_myrank;
  }

  if (neradmg > 0) {
    Kokkos::realloc(ccin, nmb, neradmg, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "mhd erad_mg data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      // some ranks are finished reading, so use non-collective read
      } else if (m < pm->nmb_thisrank) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "mhd erad_mg data not read correctly from rst file, "
                    << "restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    Kokkos::deep_copy(Kokkos::subview(pmhd->erad_mg, std::make_pair(0,nmb), Kokkos::ALL,
                      Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), ccin);
    offset_myrank += nout1*nout2*nout3*neradmg*sizeof(Real);   // mhd erad_mg
    myoffset = offset_myrank;
  }

  // #449: w0(IEN), restored into w0; Driver::Initialize keeps it over the w0(IEN) its
  // ConsToPrim recomputes (Driver::RestoreGhostsAndPrimitives)
  if (nweint > 0) {
    Kokkos::realloc(ccin, nmb, nweint, nout3, nout2, nout1);
    for (int m=0;  m<noutmbs_max; ++m) {
      // every rank has a MB to read, so read collectively
      if (m < noutmbs_min) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at_all(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "w0 internal energy not read correctly from rst "
                    << "file, restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      // some ranks are finished reading, so use non-collective read
      } else if (m < pm->nmb_thisrank) {
        auto mbptr = Kokkos::subview(ccin, m, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL,
                                     Kokkos::ALL);
        std::size_t mbcnt = mbptr.size();
        if (resfile.Read_Reals_at(mbptr.data(), mbcnt, myoffset,
                                      single_file_per_rank) != mbcnt) {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "w0 internal energy not read correctly from rst "
                    << "file, restart file is broken." << std::endl;
          exit(EXIT_FAILURE);
        }
        myoffset += data_size;
      }
    }
    // the w0(IEN) slice is strided: copy through a contiguous host/device pair (a
    // strided host-to-device deep_copy has no copy mechanism on the GPU)
    HostArray4D<Real> h_slab("rst_w0_eint_h", nmb, nout3, nout2, nout1);
    auto slab = Kokkos::create_mirror_view(DevMemSpace(), h_slab);
    int n = 0;
    for (int pass = 0; pass < 2; ++pass) {
      if ((pass == 0 && !weint_hyd) || (pass == 1 && !weint_mhd)) continue;
      auto &w0 = (pass == 0) ? phydro->w0 : pmhd->w0;
      Kokkos::deep_copy(h_slab, Kokkos::subview(ccin, Kokkos::ALL, n, Kokkos::ALL,
                                                Kokkos::ALL, Kokkos::ALL));
      Kokkos::deep_copy(slab, h_slab);
      Kokkos::deep_copy(Kokkos::subview(w0, std::make_pair(0,nmb), static_cast<int>(IEN),
                                        Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), slab);
      ++n;
    }
    offset_myrank += nout1*nout2*nout3*nweint*sizeof(Real);   // w0(IEN)
    myoffset = offset_myrank;
  }

  // call problem generator again to re-initialize data, fn ptrs, as needed
  // second argument true since this IS a restart
  CallProblemGenerator(pin, true);

  // Check that user defined BCs were enrolled if needed
  if (user_bcs) {
    if (user_bcs_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User BCs specified in <mesh> block, but not enrolled "
                << "during restart by SetProblemData()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  // Check that user defined srcterms were enrolled if needed
  if (user_srcs) {
    if (user_srcs_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User SRCs specified in <problem> block, but not "
                << "enrolled by UserProblem()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  // Check that user defined history outputs were enrolled if needed
  if (user_hist) {
    if (user_hist_func == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "User history output specified in <problem> block, "
                << "but not enrolled by UserProblem()." << std::endl;
      exit(EXIT_FAILURE);
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::OutputErrors()
//! \brief Generic function for computing the L1 and L-infty difference between solutions
//! stored in the u0 and u1 registers, and outputting them to an error file.  This is
//! used for linear wave convergence tests, for example.
//! Function requires appropriate solutions already stored in u0 and u1.

void ProblemGenerator::OutputErrors(ParameterInput *pin, Mesh *pm) {
  Real l1_err[16];
  Real linfty_err=0.0;
  int nvars=0,nprev=0;

  // capture class variables for kernel
  auto &indcs = pm->mb_indcs;
  int &nx1 = indcs.nx1;
  int &nx2 = indcs.nx2;
  int &nx3 = indcs.nx3;
  int &is = indcs.is;
  int &js = indcs.js;
  int &ks = indcs.ks;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &size = pmbp->pmb->mb_size;
  auto csys = pmbp->pcoord->coord_system;

  // compute errors for Hydro  -----------------------------------------------------------
  if (pmbp->phydro != nullptr) {
    nvars = pmbp->phydro->nhydro;

    // #445: the energy column exists whenever the fluid has an energy equation
    // (nhydro = 5), independent of which EOS closes it
    const bool has_energy_ = (pmbp->phydro->nhydro == 5);
    auto &u0_ = pmbp->phydro->u0;
    auto &u1_ = pmbp->phydro->u1;

    const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
    const int nkji = nx3*nx2*nx1;
    const int nji  = nx2*nx1;
    array_sum::GlobalSum sum_this_mb;
    Kokkos::parallel_reduce("L1-err",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum, Real &max_err) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      // #405: true cell volume (cylindrical 1/2(r_+^2 - r_-^2) dphi dz), so the L1 norm
      // is the volume-weighted error; Cartesian dx1*dx2*dx3, byte-identical.
      Real vol = ActiveCellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                  size.d_view(m).dx3, i - is, nx1,
                                  size.d_view(m).x1min, size.d_view(m).x1max);
      // L-infty keeps its pre-#405 meaning, max|du| dx1*dx2*dx3/(Lx1*Lx2*Lx3), i.e.
      // max|du|/N on a uniform mesh, so an axis-cell error is not shrunk by its small
      // cylindrical volume: wmax rescales the volume-weighted terms back (exactly 1 in
      // Cartesian, byte-identical).
      Real wmax = (csys == CoordSystem::cartesian) ? 1.0 :
          size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;

      // conserved variables:
      array_sum::GlobalSum evars;
      evars.the_array[IDN] = vol*fabs(u0_(m,IDN,k,j,i) - u1_(m,IDN,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IDN]);
      evars.the_array[IM1] = vol*fabs(u0_(m,IM1,k,j,i) - u1_(m,IM1,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM1]);
      evars.the_array[IM2] = vol*fabs(u0_(m,IM2,k,j,i) - u1_(m,IM2,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM2]);
      evars.the_array[IM3] = vol*fabs(u0_(m,IM3,k,j,i) - u1_(m,IM3,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM3]);
      if (has_energy_) {
        evars.the_array[IEN] = vol*fabs(u0_(m,IEN,k,j,i) - u1_(m,IEN,k,j,i));
        max_err = fmax(max_err, wmax*evars.the_array[IEN]);
      }

      // fill rest of the_array with zeros, if narray < NREDUCTION_VARIABLES
      for (int n=nvars; n<NREDUCTION_VARIABLES; ++n) {
        evars.the_array[n] = 0.0;
      }

      // sum into parallel reduce
      mb_sum += evars;
    }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb), Kokkos::Max<Real>(linfty_err));

    // store data into l1_err array
    for (int n=0; n<nvars; ++n) {
      l1_err[n] = sum_this_mb.the_array[n];
    }
    nprev += nvars;
  }

  // compute errors for MHD  -------------------------------------------------------------
  if (pmbp->pmhd != nullptr) {
    nvars = pmbp->pmhd->nmhd + 3;  // include 3-compts of cell-centered B in errors
    // #445: the energy column (and so the B offset) follows the energy equation
    // (nmhd = 5: ideal, tabulated_3t, ...; nmhd = 4: isothermal), not eos_data.is_ideal,
    // which is false for tabulated_3t although it evolves the total energy
    const bool has_energy_ = (pmbp->pmhd->nmhd == 5);
    const int bindx = pmbp->pmhd->nmhd;

    auto &u0_ = pmbp->pmhd->u0;
    auto &u1_ = pmbp->pmhd->u1;
    auto &b0_ = pmbp->pmhd->b0;
    auto &b1_ = pmbp->pmhd->b1;

    const int nmkji = (pmbp->nmb_thispack)*nx3*nx2*nx1;
    const int nkji = nx3*nx2*nx1;
    const int nji  = nx2*nx1;
    array_sum::GlobalSum sum_this_mb;
    Kokkos::parallel_reduce("L1-err-Sums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
    KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &mb_sum, Real &max_err) {
      // compute n,k,j,i indices of thread
      int m = (idx)/nkji;
      int k = (idx - m*nkji)/nji;
      int j = (idx - m*nkji - k*nji)/nx1;
      int i = (idx - m*nkji - k*nji - j*nx1) + is;
      k += ks;
      j += js;

      // #405: true cell volume (cylindrical 1/2(r_+^2 - r_-^2) dphi dz), so the L1 norm
      // is the volume-weighted error; Cartesian dx1*dx2*dx3, byte-identical.
      Real vol = ActiveCellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                  size.d_view(m).dx3, i - is, nx1,
                                  size.d_view(m).x1min, size.d_view(m).x1max);
      // L-infty keeps its pre-#405 meaning, max|du| dx1*dx2*dx3/(Lx1*Lx2*Lx3), i.e.
      // max|du|/N on a uniform mesh, so an axis-cell error is not shrunk by its small
      // cylindrical volume: wmax rescales the volume-weighted terms back (exactly 1 in
      // Cartesian, byte-identical).
      Real wmax = (csys == CoordSystem::cartesian) ? 1.0 :
          size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3/vol;

      // conserved variables:
      array_sum::GlobalSum evars;
      evars.the_array[IDN] = vol*fabs(u0_(m,IDN,k,j,i) - u1_(m,IDN,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IDN]);
      evars.the_array[IM1] = vol*fabs(u0_(m,IM1,k,j,i) - u1_(m,IM1,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM1]);
      evars.the_array[IM2] = vol*fabs(u0_(m,IM2,k,j,i) - u1_(m,IM2,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM2]);
      evars.the_array[IM3] = vol*fabs(u0_(m,IM3,k,j,i) - u1_(m,IM3,k,j,i));
      max_err = fmax(max_err, wmax*evars.the_array[IM3]);
      if (has_energy_) {
        evars.the_array[IEN] = vol*fabs(u0_(m,IEN,k,j,i) - u1_(m,IEN,k,j,i));
        max_err = fmax(max_err, wmax*evars.the_array[IEN]);
      }

      // cell-centered B
      Real bcc0 = 0.5*(b0_.x1f(m,k,j,i) + b0_.x1f(m,k,j,i+1));
      Real bcc1 = 0.5*(b1_.x1f(m,k,j,i) + b1_.x1f(m,k,j,i+1));
      evars.the_array[bindx] = vol*fabs(bcc0 - bcc1);
      max_err = fmax(max_err, wmax*evars.the_array[bindx]);

      bcc0 = 0.5*(b0_.x2f(m,k,j,i) + b0_.x2f(m,k,j+1,i));
      bcc1 = 0.5*(b1_.x2f(m,k,j,i) + b1_.x2f(m,k,j+1,i));
      evars.the_array[bindx+1] = vol*fabs(bcc0 - bcc1);
      max_err = fmax(max_err, wmax*evars.the_array[bindx+1]);

      bcc0 = 0.5*(b0_.x3f(m,k,j,i) + b0_.x3f(m,k+1,j,i));
      bcc1 = 0.5*(b1_.x3f(m,k,j,i) + b1_.x3f(m,k+1,j,i));
      evars.the_array[bindx+2] = vol*fabs(bcc0 - bcc1);
      max_err = fmax(max_err, wmax*evars.the_array[bindx+2]);

      // fill rest of the_array with zeros, if narray < NREDUCTION_VARIABLES
      for (int n=nvars; n<NREDUCTION_VARIABLES; ++n) {
        evars.the_array[n] = 0.0;
      }

      // sum into parallel reduce
      mb_sum += evars;
    }, Kokkos::Sum<array_sum::GlobalSum>(sum_this_mb), Kokkos::Max<Real>(linfty_err));

    // store data into l1_err array
    for (int n=0; n<nvars; ++n) {
      l1_err[n+nprev] = sum_this_mb.the_array[n];
    }
    nprev += nvars;
  }

#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &l1_err, nprev, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &linfty_err, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif

  // normalize errors by the total mesh volume (#405: in cylindrical the annular-sector
  // volume 1/2(r_max^2 - r_min^2)*dphi*dz = the sum of the cell volumes above; Cartesian
  // the same product as before, byte-identical)
  auto &msz = pmbp->pmesh->mesh_size;
  Real vol = CellVolume(csys, msz.x1max - msz.x1min, msz.x2max - msz.x2min,
                        msz.x3max - msz.x3min, msz.x1min, msz.x1max);
  for (int i=0; i<nprev; ++i) l1_err[i] = l1_err[i]/vol;
  // L-infty: normalised by the coordinate box (Lx1*Lx2*Lx3), its pre-#405 definition
  linfty_err /= (msz.x1max - msz.x1min)*(msz.x2max - msz.x2min)*(msz.x3max - msz.x3min);

  // compute rms error
  Real rms_err = 0.0;
  for (int i=0; i<nprev; ++i) {
    rms_err += SQR(l1_err[i]);
  }
  rms_err = std::sqrt(rms_err);

  // root process opens output file and writes out errors
  if (global_variable::my_rank == 0) {
    std::string fname;
    fname.assign(pin->GetString("job","basename"));
    fname.append("-errs.dat");
    FILE *pfile;

    // The file exists -- reopen the file in append mode
    if ((pfile = std::fopen(fname.c_str(), "r")) != nullptr) {
      if ((pfile = std::freopen(fname.c_str(), "a", pfile)) == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Error output file could not be opened" <<std::endl;
        std::exit(EXIT_FAILURE);
      }

    // The file does not exist -- open the file in write mode and add headers
    } else {
      if ((pfile = std::fopen(fname.c_str(), "w")) == nullptr) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Error output file could not be opened" <<std::endl;
        std::exit(EXIT_FAILURE);
      }
      std::fprintf(pfile, "# Nx1  Nx2  Nx3   Ncycle   RMS-L1       L-infty       ");
      if (pmbp->phydro != nullptr) {
        std::fprintf(pfile,"d_L1          M1_L1         M2_L1         M3_L1         ");
        if (pmbp->phydro->nhydro == 5) {
          std::fprintf(pfile,"E_L1          ");
        }
      }
      if (pmbp->pmhd != nullptr) {
        std::fprintf(pfile,"d_L1          M1_L1         M2_L1         M3_L1         ");
        if (pmbp->pmhd->nmhd == 5) {
          std::fprintf(pfile,"E_L1          ");
        }
        std::fprintf(pfile,"B1_L1         B2_L1         B3_L1");
      }
      std::fprintf(pfile, "\n");
    }

    // write errors
    std::fprintf(pfile, "%04d", pmbp->pmesh->mesh_indcs.nx1);
    std::fprintf(pfile, "  %04d", pmbp->pmesh->mesh_indcs.nx2);
    std::fprintf(pfile, "  %04d", pmbp->pmesh->mesh_indcs.nx3);
    std::fprintf(pfile, "  %05d  %e %e", pmbp->pmesh->ncycle, rms_err, linfty_err);
    for (int i=0; i<nprev; ++i) {
      std::fprintf(pfile, "  %e", l1_err[i]);
    }
    std::fprintf(pfile, "\n");
    std::fclose(pfile);
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::CallProblemGenerator()
//! \brief selects one of the default problem generators compiled automatically with
//! the source code depending on input string in <problem> block ELSE selects a
//! user-defined problem generator function compiled with the code.

void ProblemGenerator::CallProblemGenerator(ParameterInput *pin, bool is_restart) {
#if USER_PROBLEM_ENABLED
  // call user-defined problem generator (if USER_PROBLEM_ENABLED macro defined at build)
  UserProblem(pin, is_restart);
#else
  // else read name of built-in pgen from <problem> block in input file, and call
  std::string pgen_fun_name = pin->GetOrAddString("problem", "pgen_name", "none");

  if (pgen_fun_name.compare("advection") == 0) {
    Advection(pin, is_restart);
  } else if (pgen_fun_name.compare("cpaw") == 0) {
    AlfvenWave(pin, is_restart);
  } else if (pgen_fun_name.compare("gr_bondi") == 0) {
    BondiAccretion(pin, is_restart);
  } else if (pgen_fun_name.compare("cshock") == 0) {
    CShock(pin, is_restart);
  } else if (pgen_fun_name.compare("linear_wave") == 0) {
    LinearWave(pin, is_restart);
  } else if (pgen_fun_name.compare("implode") == 0) {
    LWImplode(pin, is_restart);
  } else if (pgen_fun_name.compare("gr_monopole") == 0) {
    Monopole(pin, is_restart);
  } else if (pgen_fun_name.compare("mri3d") == 0) {
    MRI3d(pin, is_restart);
  } else if (pgen_fun_name.compare("orszag_tang") == 0) {
    OrszagTang(pin, is_restart);
  } else if (pgen_fun_name.compare("rad_linear_wave") == 0) {
    RadiationLinearWave(pin, is_restart);
  } else if (pgen_fun_name.compare("rad_beam") == 0) {
    RadiationBeam(pin, is_restart);
  } else if (pgen_fun_name.compare("shock_tube") == 0) {
    ShockTube(pin, is_restart);
  } else if (pgen_fun_name.compare("shwave") == 0) {
    Shwave(pin, is_restart);
  } else if (pgen_fun_name.compare("z4c_boosted_puncture") == 0) {
    Z4cBoostedPuncture(pin, is_restart);
  } else if (pgen_fun_name.compare("z4c_linear_wave") == 0) {
    Z4cLinearWave(pin, is_restart);
  } else if (pgen_fun_name.compare("spherical_collapse") == 0) {
    SphericalCollapse(pin, is_restart);
  } else if (pgen_fun_name.compare("diffusion") == 0) {
    Diffusion(pin, is_restart);
  // else, name not set on command line or input file, print warning and quit
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
        << "Problem generator name could not be found in <problem> block in input file"
        << std::endl
        << "and it was not set by -D PROBLEM option on cmake command line during build"
        << std::endl
        << "Rerun cmake with -D PROBLEM=file to specify custom problem generator file"
        << std::endl;;
    std::exit(EXIT_FAILURE);
  }
#endif
  return;
}
