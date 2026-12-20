//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mhd.cpp
//! \brief implementation of MHD class constructor and assorted functions

#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"  // CoordSystem (the #231 ele_pdv coord guard)
#include "eos/eos.hpp"
#include "eos/ionmix_eos_reader.hpp"  // tabulated 3T (IONMIX) EOS reader (#159)
#include "diffusion/viscosity.hpp"
#include "diffusion/resistivity.hpp"
#include "diffusion/conduction.hpp"
#include "srcterms/srcterms.hpp"
#include "shearing_box/shearing_box.hpp"
#include "shearing_box/orbital_advection.hpp"
#include "bvals/bvals.hpp"
#include "opacity/multigroup_opacity.hpp"
#include "opacity/ionmix_opacity_reader.hpp"
#include "radiation_fld/local_grey_opacity.hpp"
#include "driver/implicit_diffusion.hpp"
#include "radiation_fld/fld_grey_operator.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"
#include "radiation_fld/multigroup_coupling.hpp"
#include "diffusion/aniso_conduction_operator.hpp"
#include "diffusion/braginskii_transport.hpp"
#include "diffusion/operator_si_calibration.hpp"
#include "diffusion/local_resistivity.hpp"
#include "radiation_fld/local_multigroup_opacity.hpp"
#include "diffusion/resistive_bphi_operator.hpp"
#include "driver/composite_parabolic_operator.hpp"
#include "mhd/mhd.hpp"
#include "srcterms/hed_sources.hpp"

namespace mhd {
//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

MHD::MHD(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack(ppack),
    u0("cons",1,1,1,1,1),
    w0("prim",1,1,1,1,1),
    b0("B_fc",1,1,1,1),
    bcc0("B_cc",1,1,1,1,1),
    coarse_u0("ccons",1,1,1,1,1),
    coarse_w0("cprim",1,1,1,1,1),
    coarse_b0("cB_fc",1,1,1,1),
    u1("cons1",1,1,1,1,1),
    b1("B_fc1",1,1,1,1),
    uflx("uflx",1,1,1,1,1),
    efld("efld",1,1,1,1),
    wsaved("wsaved",1,1,1,1,1),
    bccsaved("bccsaved",1,1,1,1,1),
    e3x1("e3x1",1,1,1,1),
    e2x1("e2x1",1,1,1,1),
    e1x2("e1x2",1,1,1,1),
    e3x2("e3x2",1,1,1,1),
    e2x3("e2x3",1,1,1,1),
    e1x3("e1x3",1,1,1,1),
    e1_cc("e1_cc",1,1,1,1),
    e2_cc("e2_cc",1,1,1,1),
    e3_cc("e3_cc",1,1,1,1),
    utest("utest",1,1,1,1,1),
    bcctest("bcctest",1,1,1,1,1),
    erad("erad",1,1,1,1,1),
    erad_mg("erad_mg",1,1,1,1,1),
    bphi("bphi",1,1,1,1,1),
    eta_resb("eta_resb",1,1,1,1),
    fofc("fofc",1,1,1,1) {
  // Total number of MeshBlocks on this rank to be used in array dimensioning
  int nmb = std::max((ppack->nmb_thispack), (ppack->pmesh->nmb_maxperrank));

  // (1) construct EOS object (no default)
  std::string eqn_of_state = pin->GetString("mhd","eos");
  // ideal gas EOS
  if (eqn_of_state.compare("ideal") == 0) {
    if (pmy_pack->pcoord->is_special_relativistic) {
      peos = new IdealSRMHD(ppack, pin);
    } else if (pmy_pack->pcoord->is_dynamical_relativistic) {
      // DynGRMHD uses PrimitiveSolver instead, so use a no-op here.
      peos = new NoOpDynGRMHD(ppack, pin);
    } else if (pmy_pack->pcoord->is_general_relativistic) {
      peos = new IdealGRMHD(ppack, pin);
    } else {
      peos = new IdealMHD(ppack, pin);
    }
    nmhd = 5;

  // isothermal EOS
  } else if (eqn_of_state.compare("isothermal") == 0) {
    if (pmy_pack->pcoord->is_special_relativistic ||
        pmy_pack->pcoord->is_general_relativistic) {
      std::cout <<"### FATAL ERROR in "<< __FILE__ <<" at line "<< __LINE__ << std::endl
                <<"<mhd> eos = isothermal cannot be used with SR/GR"<< std::endl;
      std::exit(EXIT_FAILURE);
    } else {
      peos = new IsothermalMHD(ppack, pin);
      nmhd = 4;
    }

  // tabulated 3T (IONMIX) real-material EOS (issue [P1]/#159, ADR-0002/0007).  Reads the
  // .cn4 table path from <mhd>/eos_table into the EosTable3T held on the package via
  // ionmix_eos_reader; the live cons->prim closure (eos/tabulated_mhd.cpp) inverts the
  // per-species energies to T_e/T_i.  Nonrelativistic only (HED/MagLIF code path).
  } else if (eqn_of_state.compare("tabulated_3t") == 0) {
    if (pmy_pack->pcoord->is_special_relativistic ||
        pmy_pack->pcoord->is_general_relativistic) {
      std::cout <<"### FATAL ERROR in "<< __FILE__ <<" at line "<< __LINE__ << std::endl
                <<"<mhd> eos = tabulated_3t cannot be used with SR/GR"<< std::endl;
      std::exit(EXIT_FAILURE);
    }
    // .cn4 table path (required) + optional ion mass [g] to relabel the IONMIX number-
    // density axis as mass density (default 1.0 keeps the native number-density axis).
    std::string eos_table_file = pin->GetString("mhd","eos_table");
    Real eos_mass_per_ion = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);
    eos_table_3t::ReadIonmixCn4Eos(eos_table_file, eos_tbl, eos_mass_per_ion);
    // Scale the table into the code-unit system fixed by <units> ONCE at load (ADR-0010,
    // the EOS-table unit boundary): specific energy /velocity_cgs^2, pressure
    // /(density_cgs*velocity_cgs^2), density axis /density_cgs; temp axis stays eV.
    // After this every lookup -- the live ConsToPrim2T AND the pgen initial conditions --
    // is code-unit native.  Defaults (1,1) are an identity, so a table consumed in
    // physical units (no <units> block) is unchanged.
    Real u_rho = pin->GetOrAddReal("units","density_cgs",1.0);
    Real u_vel = pin->GetOrAddReal("units","velocity_cgs",1.0);
    eos_tbl.ScaleToCodeUnits(u_rho, u_vel);
    // #209: opt-in zero-temperature Fermi degeneracy-pressure floor on the electron
    // pressure.  The cn4 table is ideal-ion nkT with a near-zero cold Zbar AND its
    // density axis edge-clamps (dP/drho = 0 off-table), so a magnetically driven cold
    // shell is pressureless and its peak density diverges with resolution.  Z* is the
    // COLD (valence) ionization for n_e = Z* rho/m_ion (Al: 3); the floor vanishes at
    // and below eos_deg_rho0 (the solid reference) so the quiescent pre-drive liner is
    // untouched.  Enabled BEFORE the eos_data.eos_tbl copy below so the cons->prim
    // closure and the Riemann/newdt interface pressure carry the same floor.
    Real deg_zstar = pin->GetOrAddReal("mhd","eos_deg_zstar",0.0);
    if (deg_zstar > 0.0) {
      Real deg_rho0 = pin->GetOrAddReal("mhd","eos_deg_rho0",1.0);
      eos_tbl.SetDegeneracyFloor(deg_zstar, eos_mass_per_ion, u_rho, u_vel, deg_rho0);
    }
    // #377: opt-in cold-start correction (EosTable3T::EnableColdStart).  The plasma
    // table has no cold curve, so solid matter at the floor temperature carries the
    // floor-isotherm pressure p_f(rho) (~10 GPa for Al at 1 eV) and releases from t = 0;
    // this adds the density-only cold term (p_c = -w p_f, e_c = phi(rho)) to the ion
    // channel so the floor isotherm is pressure-free in condensed matter (w = 1 at and
    // above eos_cold_rho_full, default 0.1 x the solid reference eos_deg_rho0, so the
    // numerically mixed cells at a solid surface are corrected too) and tapers it to
    // zero at and below eos_cold_rho_zero (default 0.01 rho_full; <= 0: no taper).
    // After ScaleToCodeUnits (phi is in code units) and before the eos_data.eos_tbl copy
    // below, so every consumer (cons->prim, Riemann/newdt, pgen IC, operators) sees one
    // consistent EOS.
    if (pin->GetOrAddBoolean("mhd","eos_cold_start",false)) {
      // derived defaults are NOT written back into the input (GetOrAdd would store them
      // as rounded strings, so a restart or a reader of pin would see a different taper)
      Real rho_ref = pin->GetOrAddReal("mhd","eos_deg_rho0",1.0);
      Real rho_full = pin->DoesParameterExist("mhd","eos_cold_rho_full")
                    ? pin->GetReal("mhd","eos_cold_rho_full") : 0.1*rho_ref;
      Real rho_zero = pin->DoesParameterExist("mhd","eos_cold_rho_zero")
                    ? pin->GetReal("mhd","eos_cold_rho_zero") : 0.01*rho_full;
      if (rho_zero > 0.0 && !(rho_full > rho_zero)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> eos_cold_rho_full must exceed eos_cold_rho_zero"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      int ndec = eos_tbl.EnableColdStart(rho_full, rho_zero);
      if (ndec > 0 && global_variable::my_rank == 0) {
        std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << ": <mhd>"
                  << " eos_cold_start: the floor-isotherm pressure decreases with density"
                  << " on " << ndec << " table segment(s); the corrected sound speed is"
                  << " not bounded by the table's there." << std::endl;
      }
    }
    peos = new TabulatedMHD(ppack, pin);
    // hand the populated table to the EOS data so the live hyperbolic pressure/wave-speed
    // (LLF Riemann solver + newdt) can close p_gas from the table (#162); the cons->prim
    // closure reads the package member pmhd->eos_tbl directly.
    peos->eos_data.eos_tbl = eos_tbl;
    nmhd = 5;

  // EOS string not recognized
  } else {
    std::cout <<"### FATAL ERROR in "<< __FILE__ <<" at line "<< __LINE__ << std::endl
              <<"<mhd> eos = '"<< eqn_of_state <<"' not implemented"<< std::endl;
    std::exit(EXIT_FAILURE);
  }

  // (2) Initialize scalars, diffusion, source terms
  nscalars = pin->GetOrAddInteger("mhd","nscalars",0);
  // tabulated 3T: e_ele rides passive scalar 0 (ADR-0002); without it the cons->prim,
  // LLF and cylindrical-source closures read past the end of u0/w0 (#282 review).
  if (eqn_of_state.compare("tabulated_3t") == 0 && nscalars < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<mhd> eos = tabulated_3t needs nscalars >= 1 (scalar 0 carries e_ele)"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // Viscosity (only constructed if needed)
  if (pin->DoesParameterExist("mhd","viscosity")) {
    pvisc = new Viscosity("mhd", ppack, pin);
  } else {
    pvisc = nullptr;
  }

  // Resistivity (only constructed if needed): legacy constant "ohmic_resistivity" or the
  // Spitzer/Braginskii variable eta(rho,T_e) selected via "resistivity" (ADR-0003).
  if (pin->DoesParameterExist("mhd","ohmic_resistivity") ||
      pin->DoesParameterExist("mhd","resistivity")) {
    presist = new Resistivity(ppack, pin);
  } else {
    presist = nullptr;
  }

  // Thermal conduction (only constructed if needed)
  if (pin->DoesParameterExist("mhd","conductivity") ||
      pin->DoesParameterExist("mhd","tdep_conductivity")) {
    pcond = new Conduction("mhd", ppack, pin, peos->eos_data);
  } else {
    pcond = nullptr;
  }

  // Source terms (if needed)
  if (pin->DoesBlockExist("mhd_srcterms")) {
    psrc = new SourceTerms("mhd_srcterms", ppack, pin);
  }

  // (3) read time-evolution option [already error checked in driver constructor]
  // Then initialize memory and algorithms for reconstruction and Riemann solvers
  std::string evolution_t = pin->GetString("time","evolution");

  // allocate memory for conserved and primitive variables
  // With AMR, maximum size of Views are limited by total device memory through an input
  // parameter, which in turn limits max number of MBs that can be created.
  {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(u0,   nmb, (nmhd+nscalars), ncells3, ncells2, ncells1);
    Kokkos::realloc(w0,   nmb, (nmhd+nscalars), ncells3, ncells2, ncells1);

    // allocate memory for face-centered and cell-centered magnetic fields
    Kokkos::realloc(bcc0,   nmb, 3, ncells3, ncells2, ncells1);
    Kokkos::realloc(b0.x1f, nmb, ncells3, ncells2, ncells1+1);
    Kokkos::realloc(b0.x2f, nmb, ncells3, ncells2+1, ncells1);
    Kokkos::realloc(b0.x3f, nmb, ncells3+1, ncells2, ncells1);

    // Derived, cached electron/ion temperature fields for the tabulated 3T EOS, allocated
    // ONLY when eos=tabulated_3t so the ideal/isothermal paths stay byte-identical.
    if (eqn_of_state.compare("tabulated_3t") == 0) {
      Kokkos::realloc(derived_te, nmb, 1, ncells3, ncells2, ncells1);
      Kokkos::realloc(derived_ti, nmb, 1, ncells3, ncells2, ncells1);
    }
  }

  // allocate memory for conserved variables on coarse mesh
  if (ppack->pmesh->multilevel) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int n_ccells1 = indcs.cnx1 + 2*(indcs.ng);
    int n_ccells2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int n_ccells3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_u0, nmb, (nmhd+nscalars), n_ccells3, n_ccells2, n_ccells1);
    Kokkos::realloc(coarse_w0, nmb, (nmhd+nscalars), n_ccells3, n_ccells2, n_ccells1);
    Kokkos::realloc(coarse_b0.x1f, nmb, n_ccells3, n_ccells2, n_ccells1+1);
    Kokkos::realloc(coarse_b0.x2f, nmb, n_ccells3, n_ccells2+1, n_ccells1);
    Kokkos::realloc(coarse_b0.x3f, nmb, n_ccells3+1, n_ccells2, n_ccells1);
  }

  // allocate boundary buffers for conserved (cell-centered) and face-centered variables
  pbval_u = new MeshBoundaryValuesCC(ppack, pin, false);
  pbval_u->InitializeBuffers((nmhd+nscalars));
  // #309: M_r and M_phi are odd across an r=0 axis (hydro_bcs.cpp axis case)
  pbval_u->axis_odd_mask = (1u << IVX) | (1u << IVY);
  pbval_b = new MeshBoundaryValuesFC(ppack, pin);
  pbval_b->InitializeBuffers(3);

  // SI calibration of the reference-model-set operator coefficients (#184/[P7d],
  // closing the ADR-0012 coefficient-calibration gap d).  Default OFF => every operator
  // reads its placeholder coefficient via GetOrAddReal below, byte-identical to pre-#184.
  // When `operators_si_calibrate` is on (gated to the faithful tabulated_3t path, as
  // EOS-aware knobs of #183), each placeholder is REPLACED by the value derived from
  // first-principles Spitzer/Braginskii transport + the IONMIX opacity and converted into
  // the code-unit system fixed by <units> (the operator analogue of the ADR-0010 drive
  // calibration).  The reference plasma state (T_e, Z, lnLambda, ion mass, representative
  // IONMIX opacities) is read from <mhd> si_calib_* params.  This single boundary is
  // physical transport/opacity values cross into code units, like CalibrateSiDrive.
  bool operators_si_calibrate =
      pin->GetOrAddBoolean("mhd","operators_si_calibrate",false);
  if (operators_si_calibrate && (eqn_of_state.compare("tabulated_3t") != 0)) {
    std::cout << "### WARNING in " << __FILE__ << " line " << __LINE__
              << ": <mhd> operators_si_calibrate=true ignored (needs eos=tabulated_3t); "
              << "operators use the uncalibrated placeholder coefficients." << std::endl;
    operators_si_calibrate = false;
  }
  op_si_calib::OperatorSiCoefficients si_coeff{};
  if (operators_si_calibrate) {
    Real u_len = pin->GetOrAddReal("units","length_cgs",1.0);
    Real u_rho = pin->GetOrAddReal("units","density_cgs",1.0);
    Real u_vel = pin->GetOrAddReal("units","velocity_cgs",1.0);
    Real m_i_g = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);  // ion mass [g]
    op_si_calib::OperatorReferenceState s;
    s.t_e_ev    = pin->GetOrAddReal("mhd","si_calib_te_ev", 100.0);
    s.z_bar     = pin->GetOrAddReal("mhd","si_calib_zbar", 1.0);
    s.ln_lambda = pin->GetOrAddReal("mhd","si_calib_lnlam", 5.0);
    // #277: Z-dependent Braginskii alpha0(Z) (default false => the Z=1 0.5129).
    s.alpha0_z  = pin->GetOrAddBoolean("mhd","si_calib_alpha0_z", false);
    s.m_i_kg    = m_i_g*1.0e-3;
    // reference electron density: the liner solid density (code density 1.0 = rho unit).
    Real n_i    = (u_rho*1.0e3)/s.m_i_kg;             // ion number density [m^-3]
    s.n_e_m3    = s.z_bar*n_i;
    s.rho_gcc   = u_rho;                                           // reference rho [g/cc]
    // representative IONMIX Rosseland / Planck-absorption mass opacities [cm^2/g] for the
    // run material (traceable to the cn4 table; see ADR-0014 + the B1 deck comments).
    s.kappa_planck_cm2g = pin->GetOrAddReal("mhd","si_calib_kappa_planck_cm2g", 1.0);
    s.kappa_ross_cm2g   = pin->GetOrAddReal("mhd","si_calib_kappa_ross_cm2g", 1.0);
    si_coeff = op_si_calib::CalibrateSiOperators(u_len, u_rho, u_vel, s);
  }

  // Grey flux-limited radiation diffusion (FLD) wired operator-split into the MHD step
  // (#110/[A3], ADR-0001).  Only built when explicitly enabled, so default MHD runs add
  // nothing and stay byte-identical.  `erad` is a standalone single-variable radiation
  // energy field; the FLDGreyOperator owns its own ghost-exchange boundary object (built
  // from `pin`) so it runs multi-block/MPI/AMR, mirroring hydro's operator-split
  // conduction (#108).  Routing decision (#109): FLD is stiff => super-time-stepped, so
  // it does not limit the hyperbolic dt (the RKL2 super-step covers the full step).
  fld_operator_split = pin->GetOrAddBoolean("mhd","fld_operator_split",false);
  if (fld_operator_split) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(erad, nmb, 1, ncells3, ncells2, ncells1);
    Real fld_c   = pin->GetOrAddReal("mhd","fld_c_light", 1.0);
    // SI-calibrated Rosseland opacity (#184) replaces the placeholder when calibrating.
    Real fld_chi = operators_si_calibrate ? si_coeff.fld_chi
                                          : pin->GetOrAddReal("mhd","fld_chi", 1.0);
    Real fld_nl  = pin->GetOrAddReal("mhd","fld_n_larsen", 2.0);
    Real fld_es  = pin->GetOrAddReal("mhd","fld_e_source", -1.0);
    // positivity floor for erad (#194): bounds the free-streaming read in the operator
    // and is the level the post-super-step projection floors negative cells to.
    Real fld_ef  = pin->GetOrAddReal("mhd","fld_efloor", 1.0e-30);
    // Lax-Friedrichs streaming-dissipation gate (#194): 1 => streaming-limit advective
    // mode (which RKL2 cannot damp) is stabilized; 0 => the bare centered flux (unstable
    // at imploding fronts).  Default 1 (the fix on); thick-limit byte-identical to tol.
    Real fld_up  = pin->GetOrAddReal("mhd","fld_upwind", 1.0);
    pfld_op = new FLDGreyOperator(ppack, pin, erad, fld_c, fld_chi, fld_nl, fld_es,
                                  fld_ef, fld_up);
    // #330 stage 4: opt-in backward-Euler grey FLD (ADR-0001 addendum).  Defaults: tol
    // 1e-8 of S = max|E| (raised to the round-off floor when below it, Diagonal),
    // Picard (at most 20 passes, stop at a change <= max(picard_tol, 20 tol_eff) S; an
    // unconverged step is kept and counted: fld_implicit_picard_fail = accept), multigrid
    // preconditioner, limited quadratic coarse/fine closure.  Off => nothing is built and
    // no key is added (DoesParameterExist), so default runs are unchanged.
    if (pin->DoesParameterExist("mhd","fld_implicit") &&
        pin->GetBoolean("mhd","fld_implicit")) {
      const Real itol = pin->GetOrAddReal("mhd","fld_implicit_tol",1.0e-8);
      const int inp = pin->GetOrAddInteger("mhd","fld_implicit_npicard",20);
      pfld_imp = new parabolic::ImplicitDiffusionSolver(ppack, pin, itol,
          pin->GetOrAddInteger("mhd","fld_implicit_maxit",500), inp,
          // npicard = 1 is the one-pass linearly implicit step: no Picard stop
          pin->GetOrAddReal("mhd","fld_implicit_picard_tol",(inp > 1) ? 20.0*itol : 0.0),
          pin->GetOrAddString("mhd","fld_implicit_precond","mg"),
          pin->GetOrAddInteger("mhd","fld_implicit_mg_nu",2),
          pin->GetOrAddString("mhd","fld_implicit_cf_interp","quadratic"));
      // Picard not converged after npicard passes: "accept" keeps the last pass (a
      // lagged-K backward-Euler step, counted) or "fatal" stops the run
      const std::string pf = pin->GetOrAddString("mhd","fld_implicit_picard_fail",
                                                 "accept");
      if (pf != "accept" && pf != "fatal") {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> fld_implicit_picard_fail must be accept or fatal"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      pfld_imp->set_picard_accept(pf == "accept");
      fld_implicit_report = pin->GetOrAddInteger("mhd","fld_implicit_report",0);
    }
    // #204: per-cell chi(rho,Te) lookup replacing the frozen reference-state constant
    // (which treated the tenuous vacuum gap at solid-liner opacity).  Requires the
    // tabulated_3t closure for the per-cell Te inversion -- warn + ignore otherwise
    // (the mrad_eos_aware precedent, #183).
    fld_opacity_local = pin->GetOrAddBoolean("mhd","fld_opacity_local",false);
    if (fld_opacity_local && (eqn_of_state.compare("tabulated_3t") != 0)) {
      std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                << ": <mhd> fld_opacity_local=true ignored (requires eos=tabulated_3t);"
                << " grey FLD uses the constant fld_chi." << std::endl;
      fld_opacity_local = false;
    }
    if (fld_opacity_local) {
      // the opacity records live in the SAME cn4 file as the EOS unless overridden;
      // eos_mass_per_ion rescales the cn4 ion-number-density axis to g/cc (as the EOS
      // reader does), so lookups take mass density in g/cc.
      std::string ofile = pin->GetOrAddString("mhd","fld_opacity_file",
                                              pin->GetString("mhd","eos_table"));
      Real mion = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);
      opacity::ReadIonmixCn4Opacity(ofile, fld_opac_tbl, mion);
      fld_opac_dens_cgs = pin->GetOrAddReal("units","density_cgs",1.0);
      fld_opac_len_cgs  = pin->GetOrAddReal("units","length_cgs",1.0);
      fld_chi_floor     = pin->GetOrAddReal("mhd","fld_chi_floor",1.0e-10);
      Kokkos::realloc(fld_chi_cell, nmb, 1, ncells3, ncells2, ncells1);
      // defined (constant) values until the first per-super-step refresh
      Kokkos::deep_copy(fld_chi_cell, fld_chi);
      pfld_op->EnableLocalChi(fld_chi_cell);
      // #279: own ghost exchange for chi: internal-face ghosts are taken from the
      // neighbour's active cells so both blocks sharing a face use the same face chi.
      pbval_fld_chi = new MeshBoundaryValuesCC(ppack, pin, false);
      pbval_fld_chi->InitializeBuffers(1);
      if (ppack->pmesh->multilevel) {
        int c1 = indcs.cnx1 + 2*(indcs.ng);
        int c2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
        int c3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
        Kokkos::realloc(fld_chi_coarse, nmb, 1, c3, c2, c1);
        // #413: coarse ghosts at physical faces (read by the c/f prolongation) = the
        // restriction of the fine physical ghosts, which the refresh sets pointwise.
        // The hook reads the member array: this exchange is only ever called on it.
        pbval_fld_chi->coarse_physical_bcs = [this](DvceArray5D<Real> &ca) {
          pbval_fld_chi->RestrictPhysicalGhostsCC(fld_chi_cell, ca);
        };
      }
    }
  }

  // Multigroup flux-limited radiation diffusion (FLD) wired operator-split into the MHD
  // step (#111/[A4], ADR-0001/ADR-0007).  Only built when explicitly enabled, so default
  // MHD runs add nothing and stay byte-identical.  `erad_mg` is a standalone per-group
  // radiation-energy field (var extent == the opacity table's group count), sized to
  // nmb_maxperrank so it survives an AMR regrid; the operator owns its own ghost-exchange
  // boundary object (built from `pin`) plus the coarse scratch reused by the regrid
  // restrict/prolong.  Stiff (#109) => super-time-stepped, so it does not limit the
  // hyperbolic dt (the RKL2 super-step covers the full step).
  mgfld_operator_split = pin->GetOrAddBoolean("mhd","mgfld_operator_split",false);
  if (mgfld_operator_split) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    // read the multigroup opacity table (group count + per-group Rosseland D)
    std::string mg_fname = pin->GetString("mhd","mgfld_opacity_file");
    opacity::MultigroupOpacity mg_table;
    // #217: optionally read a real FLASH IONMIX .cn4 table (the same format the
    // tabulated_3t EOS and the grey local opacity use; density axis rescaled to g/cc via
    // eos_mass_per_ion).  Default false => the IONMIX-style text reader (also g/cc,
    // cm^2/g; its chi is converted by <units> length_cgs since #287, unchanged without
    // <units>).
    const bool mg_cn4 = pin->GetOrAddBoolean("mhd","mgfld_opacity_cn4",false);
    if (mg_cn4) {
      if (!pin->DoesParameterExist("mhd","eos_mass_per_ion")) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mgfld_opacity_cn4 needs eos_mass_per_ion [g] to"
                  << " rescale the IONMIX density axis to g/cc" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      opacity::ReadIonmixCn4Opacity(mg_fname, mg_table,
                                    pin->GetReal("mhd","eos_mass_per_ion"));
    } else {
      opacity::ReadIonmixOpacity(mg_fname, mg_table);
    }
    Kokkos::realloc(erad_mg, nmb, mg_table.ngroups, ncells3, ncells2, ncells1);
    // #287 item 3: with `mgfld_constants_from_units` the speed of light (here) and the
    // coupling's a and k_B (below) are derived from <units>, the way the opacity is
    // converted by length_cgs.  Default off => the deck's code-unit values, as before.
    mgfld_constants_from_units =
        pin->GetOrAddBoolean("mhd","mgfld_constants_from_units",false);
    // a real <units> block in the deck (punit is made only then, before any physics
    // module): the tabulated_3t closure and the local grey opacity GetOrAdd cgs
    // defaults into <units>, so parameter existence alone would treat a deck with no
    // <units> as cgs.
    const bool have_units = (pmy_pack->punit != nullptr) &&
                            pin->DoesParameterExist("units","length_cgs") &&
                            pin->DoesParameterExist("units","density_cgs") &&
                            pin->DoesParameterExist("units","velocity_cgs");
    Real mg_c;
    if (mgfld_constants_from_units) {
      auto fatal_u = [](const std::string &msg) {
        std::cout << "### FATAL ERROR in " << __FILE__ << ": <mhd> "
                  << "mgfld_constants_from_units " << msg << std::endl;
        std::exit(EXIT_FAILURE);
      };
      if (!have_units) {
        fatal_u("needs <units> length_cgs, density_cgs and velocity_cgs");
      }
      for (const char *k : {"mgfld_c_light", "mgfld_arad", "mgfld_kboltz"}) {
        if (pin->DoesParameterExist("mhd", k)) {
          fatal_u(std::string("derives ") + k + "; remove it from the deck");
        }
      }
      mg_c = op_si_calib::LightSpeedCode(pin->GetReal("units","velocity_cgs"));
    } else {
      mg_c = pin->GetOrAddReal("mhd","mgfld_c_light", 1.0);
      if (have_units) {
        // units check: a hand-set c that disagrees with <units> is a units error
        Real c_u = op_si_calib::LightSpeedCode(pin->GetReal("units","velocity_cgs"));
        if (std::fabs(mg_c/c_u - 1.0) > 1.0e-6 && global_variable::my_rank == 0) {
          std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                    << ": <mhd> mgfld_c_light = " << mg_c << " is not the speed of light"
                    << " in these <units> (" << c_u << "); set"
                    << " mgfld_constants_from_units = true to derive it" << std::endl;
        }
      }
    }
    Real mg_rho = pin->GetOrAddReal("mhd","mgfld_rho_bg", 1.0);
    Real mg_te  = pin->GetOrAddReal("mhd","mgfld_te_bg", 1.0);
    Real mg_nl  = pin->GetOrAddReal("mhd","mgfld_n_larsen", 2.0);
    Real mg_es  = pin->GetOrAddReal("mhd","mgfld_e_source", -1.0);
    // per-group positivity floor for erad (#197): bounds the free-streaming read in the
    // operator and is the level the post-super-step projection floors negative cells to.
    Real mg_ef  = pin->GetOrAddReal("mhd","mgfld_efloor", 1.0e-30);
    // Lax-Friedrichs streaming-dissipation gate (#215, per-group port of grey #194):
    // 1 => the streaming-limit advective mode RKL2 cannot damp is stabilized per group;
    // 0 => the bare centered flux (which runs away to NaN at an imploding front).
    // Default 1 (the fix on); in the thick limit the term is gated to zero, so an
    // optically-thick run is byte-identical to before.
    Real mg_up  = pin->GetOrAddReal("mhd","mgfld_upwind", 1.0);
    pmg_op = new FLDMultigroupOperator(ppack, pin, erad_mg, mg_table, mg_c, mg_rho, mg_te,
                                       mg_nl, mg_es, mg_ef, mg_up);
    // #230: per-group matter-radiation coupling (checked against the rest of the setup
    // below, once strang_split and the EOS are known).  Keep the group bounds and the
    // frozen per-group Planck extinction at the operator's background.
    mgfld_coupling = pin->GetOrAddBoolean("mhd","mgfld_coupling",false);
    if (mgfld_coupling) {
      if (mg_table.ngroups > radiationfld::kMaxCoupledGroups) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mgfld_coupling supports at most "
                  << radiationfld::kMaxCoupledGroups << " groups (table has "
                  << mg_table.ngroups << ")" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      Kokkos::realloc(mg_cpl_bounds, mg_table.ngroups + 1);
      Kokkos::deep_copy(mg_cpl_bounds, mg_table.group_bounds);
      Kokkos::realloc(mg_cpl_chi, mg_table.ngroups);
      InitMGCouplingChi(mg_table, mg_rho, mg_te);
    }
    // #217, #287 item 3: both table formats are IONMIX units (g/cc, cm^2/g, eV; see
    // ionmix_opacity_reader.hpp), so the frozen chi_g = rho_bg*kappa is in 1/cm with
    // either reader; convert to 1/code-length (x length_cgs) so the frozen and the
    // per-cell paths agree (OpacityCodeFromCgs).  mgfld_rho_bg is in g/cc.  Before #287
    // only the cn4 reader was converted.  No <units> length (length 1 cm) => no change.
    const Real mg_lcgs = pin->DoesParameterExist("units","length_cgs")
                         ? pin->GetReal("units","length_cgs") : 1.0;
    if (mg_cn4 || mg_lcgs != 1.0) {
      pmg_op->ScaleChi(pin->GetOrAddReal("units","length_cgs",1.0));
      if (mgfld_coupling) {
        // the #230 coupling's frozen Planck chi_P,g comes from the same table: same units
        // (host mirror: nvcc forbids a device lambda in a constructor).
        auto h_cpl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), mg_cpl_chi);
        const Real lcgs = pin->GetOrAddReal("units","length_cgs",1.0);
        for (int g = 0; g < mg_table.ngroups; ++g) { h_cpl(g) *= lcgs; }
        Kokkos::deep_copy(mg_cpl_chi, h_cpl);
      }
    }
    // #217: per-cell per-group chi_g(rho,Te) in place of the frozen per-group scalar
    // evaluated at the uniform (mgfld_rho_bg, mgfld_te_bg) background -- the multigroup
    // analog of grey #204.  Requires the tabulated_3t closure for the per-cell Te --
    // warn + ignore otherwise (the #183/#204 precedent).  Default off => byte-identical.
    mgfld_opacity_local = pin->GetOrAddBoolean("mhd","mgfld_opacity_local",false);
    if (mgfld_opacity_local && ((eqn_of_state.compare("tabulated_3t") != 0) || !mg_cn4)) {
      std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                << ": <mhd> mgfld_opacity_local=true ignored (requires eos=tabulated_3t"
                << " and mgfld_opacity_cn4=true, a g/cc IONMIX table); multigroup FLD"
                << " uses the frozen background chi_g." << std::endl;
      mgfld_opacity_local = false;
    }
    if (mgfld_opacity_local) {
      mgfld_opac_tbl = mg_table;   // shallow View copy, kept for the per-cell refresh
      mgfld_opac_dens_cgs = pin->GetOrAddReal("units","density_cgs",1.0);
      mgfld_opac_len_cgs  = pin->GetOrAddReal("units","length_cgs",1.0);
      mgfld_chi_floor     = pin->GetOrAddReal("mhd","mgfld_chi_floor",1.0e-10);
      if (!(mgfld_chi_floor > 0.0)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mgfld_chi_floor must be > 0 (the harmonic face"
                  << " mean divides by chi)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (mgfld_coupling) {
        std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                  << ": <mhd> mgfld_opacity_local makes the transport chi_g per-cell,"
                  << " but the mgfld_coupling absorption chi_P,g stays frozen at the"
                  << " background state." << std::endl;
      }
      Kokkos::realloc(mgfld_chi_cell, nmb, mg_table.ngroups, ncells3, ncells2, ncells1);
      // defined values until the first per-super-step refresh: the frozen chi_g (a
      // per-group subview deep_copy -- nvcc forbids a device lambda in a constructor).
      auto h_chi_g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                         pmg_op->chi());
      for (int g = 0; g < mg_table.ngroups; ++g) {
        Kokkos::deep_copy(Kokkos::subview(mgfld_chi_cell, Kokkos::ALL, g, Kokkos::ALL,
                                          Kokkos::ALL, Kokkos::ALL), h_chi_g(g));
      }
      pmg_op->EnableLocalChi(mgfld_chi_cell);
      // own ghost exchange for chi_g (all groups batched): internal-face ghosts are taken
      // from the neighbour's active cells so both blocks see the same face chi.
      pbval_mgfld_chi = new MeshBoundaryValuesCC(ppack, pin, false);
      pbval_mgfld_chi->InitializeBuffers(mg_table.ngroups);
      if (ppack->pmesh->multilevel) {
        int c1 = indcs.cnx1 + 2*(indcs.ng);
        int c2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
        int c3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
        Kokkos::realloc(mgfld_chi_coarse, nmb, mg_table.ngroups, c3, c2, c1);
        // #413: as for fld_chi (restriction of the pointwise fine physical ghosts)
        pbval_mgfld_chi->coarse_physical_bcs = [this](DvceArray5D<Real> &ca) {
          pbval_mgfld_chi->RestrictPhysicalGhostsCC(mgfld_chi_cell, ca);
        };
      }
    }
  }

  // Anisotropic (magnetized) Braginskii electron+ion thermal conduction wired operator-
  // split into the MHD step (#112/[A5], ADR-0006/ADR-0001).  Only built when explicitly
  // enabled, so default MHD runs add nothing and stay byte-identical.  Unlike the FLD
  // operators it diffuses the LIVE conserved field u0 (IEN) field-aligned along the
  // frozen cell-centred B (bcc0), so it needs no standalone array.  The operator owns its
  // own ghost-exchange boundary object (built from `pin`) plus coarse scratch, so it runs
  // multi-block/MPI/AMR via SyncParabolicGhosts.  Stiff (#109) => super-time-stepped,
  // so it does not limit the hyperbolic dt (the RKL2 super-step covers the full step).
  acond_operator_split = pin->GetOrAddBoolean("mhd","acond_operator_split",false);
  if (acond_operator_split) {
    anisocond::AnisoCondParams apar;
    // When calibrating (#184), the local Braginskii state (Z, lnLambda, ion mass) is
    // reference state so the operator's kappa(rho,T) is consistent with the conv factors;
    // otherwise the per-param deck values (byte-identical to pre-#184).
    apar.zbar       = operators_si_calibrate
                          ? pin->GetOrAddReal("mhd","si_calib_zbar", 1.0)
                          : pin->GetOrAddReal("mhd","acond_zbar", 1.0);
    apar.mi_si      = operators_si_calibrate
                      ? pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0)*1.0e-3
                      : pin->GetOrAddReal("mhd","acond_mi_si", braginskii::kProtonMass);
    apar.lnlam      = operators_si_calibrate
                          ? pin->GetOrAddReal("mhd","si_calib_lnlam", 5.0)
                          : pin->GetOrAddReal("mhd","acond_lnlam", 10.0);
    // SI-calibrated Braginskii code<->SI conversion factors (#184) replace placeholders
    // when calibrating; otherwise the per-param values (byte-identical to pre-#184).
    apar.dens_conv  = operators_si_calibrate ? si_coeff.acond_dens_conv
                                  : pin->GetOrAddReal("mhd","acond_dens_conv", 1.0);
    apar.temp_conv  = operators_si_calibrate ? si_coeff.acond_temp_conv
                                  : pin->GetOrAddReal("mhd","acond_temp_conv", 1.0);
    apar.bmag_conv  = operators_si_calibrate ? si_coeff.acond_bmag_conv
                                  : pin->GetOrAddReal("mhd","acond_bmag_conv", 1.0);
    apar.kappa_conv = operators_si_calibrate ? si_coeff.acond_kappa_conv
                                  : pin->GetOrAddReal("mhd","acond_kappa_conv", 1.0);
    apar.nlarsen    = pin->GetOrAddReal("mhd","acond_n_larsen", 2.0);
    apar.vfs        = pin->GetOrAddReal("mhd","acond_vfs", -1.0);
    // #281: the ion flux's own Larsen speed under acond_ele_energy (default: acond_vfs,
    // one cap for both species as before).  The ion free-streaming flux is ~sqrt(m_e/m_i)
    // of the electron one, so with the shared speed the ion flux practically never
    // saturates (ADR-0006).
    // Read only when set, so the parameter echo in outputs stays unchanged by default.
    apar.vfs_i = pin->DoesParameterExist("mhd","acond_vfs_ion")
                 ? pin->GetReal("mhd","acond_vfs_ion") : apar.vfs;
    apar.incl_e     = pin->GetOrAddBoolean("mhd","acond_incl_e", true);
    apar.incl_i     = pin->GetOrAddBoolean("mhd","acond_incl_i", true);
    // #311: Z-dependent Braginskii electron conduction coefficients gamma0(Z) and the Z
    // perpendicular fit, at apar.zbar (default false => the Z=1 values, byte-identical).
    // Read only when set, so the parameter echo stays unchanged by default.
    apar.coeff_z = pin->DoesParameterExist("mhd","acond_braginskii_z")
                   ? pin->GetBoolean("mhd","acond_braginskii_z") : false;
    Real agamma = peos->eos_data.gamma;
    // EOS-aware temperature recovery (#183/[P7c], ADR-0012 gap c).  Default off => the
    // operator recovers the ideal-gamma bookkeeping temperature T=(gamma-1)eint/rho, so
    // every existing acond run stays byte-identical.  On the faithful tabulated path the
    // `acond_eos_aware` knob makes conduction invert the conducted (electron) temperature
    // from the tabulated EOS closure (e_ele scalar -> T_e), thermodynamically consistent
    // with the faithful EOS rather than ideal-gamma.  Gated to tabulated: an ideal/
    // isothermal run leaves it off (the table is empty) and warns if it was requested.
    anisocond::EosAwareTemp etemp;
    bool acond_eos_aware = pin->GetOrAddBoolean("mhd","acond_eos_aware",false);
    bool tab3t = (eqn_of_state.compare("tabulated_3t") == 0);
    if (acond_eos_aware && !tab3t) {
      std::cout << "### WARNING in " << __FILE__ << " line " << __LINE__
                << ": <mhd> acond_eos_aware=true ignored (requires eos=tabulated_3t); "
                << "conduction uses the ideal-gamma temperature closure." << std::endl;
    }
    etemp.eos_aware = acond_eos_aware && tab3t;
    etemp.eele_idx  = nmhd;          // electron internal energy density rides scalar 0
    etemp.gm1       = agamma - 1.0;
    etemp.table     = eos_tbl;       // shallow View handle; only read when eos_aware
    // #232 (3T consistency 2/4): conducted electron heat must reach the evolved e_ele
    // scalar, not only the total energy (else it lands on the ions by subtraction and
    // T_e never feels electron conduction).  `acond_ele_energy` (default off =>
    // byte-identical) turns the operator into TWO-TEMPERATURE conduction: electrons
    // conduct on grad T_e with kappa_e(T_e) into e_ele and E, ions on grad T_i with
    // kappa_i(T_i) into E only (e_ion by subtraction), each with the same Sharma-Hammett
    // slopes and Larsen form as the single-T flux.  Species temperatures: the tabulated
    // T_e/T_i (requires acond_eos_aware) or, on the ideal EOS, (gamma-1) e_s/rho mapped
    // onto the 1T code-temperature scale temp_conv calibrates (f_e=(1+Z)/Z, f_i=1+Z).
    bool acond_ele_energy = pin->GetOrAddBoolean("mhd","acond_ele_energy",false);
    if (acond_ele_energy) {
      if (nscalars < 1) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> acond_ele_energy requires nscalars >= 1 (the"
                  << " e_ele electron internal-energy scalar rides scalar 0)"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (!peos->eos_data.use_e) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> acond_ele_energy requires an EOS that evolves"
                  << " internal energy (use_e)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (tab3t && !etemp.eos_aware) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> acond_ele_energy on eos=tabulated_3t requires"
                  << " acond_eos_aware=true (the species temperatures come from the"
                  << " tabulated closure)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (!(apar.zbar > 0.0)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> acond_ele_energy requires acond_zbar > 0"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      etemp.two_temp = true;
      etemp.f_ele    = (1.0 + apar.zbar)/apar.zbar;   // ideal EOS only (see above)
      etemp.f_ion    = 1.0 + apar.zbar;
    }
    pacond_op = new AnisotropicConductionOperator(ppack, pin, u0, bcc0, agamma, apar,
                                                  etemp);
  }

  // Cylindrical resistive B_phi diffusion (the -eta B_phi/r^2 curl-curl operator) wired
  // operator-split into the MHD step (#113/[A6], ADR-0004/ADR-0001).  Only built when
  // explicitly enabled, so default MHD runs add nothing and stay byte-identical.  `bphi`
  // is a standalone single-component field (B_phi) the operator diffuses, with a cell-
  // centred magnetic diffusivity `eta_resb` (here a constant fill -- the SIM-76/#20
  // Resistivity field is substituted in a fully-coupled run).  The operator owns its own
  // ghost-exchange object (built from `pin`) plus coarse scratch, so it runs multi-block/
  // MPI/AMR via SyncParabolicGhosts (#108) with the antisymmetric axis ghost preserved
  // only at the true r=0 face.  Stiff (#109) => super-time-stepped, so it does not limit
  // the hyperbolic dt (the RKL2 super-step covers the full step).
  resb_operator_split = pin->GetOrAddBoolean("mhd","resb_operator_split",false);
  if (resb_operator_split) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(bphi, nmb, 1, ncells3, ncells2, ncells1);
    Kokkos::realloc(eta_resb, nmb, ncells3, ncells2, ncells1);
    // SI-calibrated Spitzer magnetic diffusivity (#184) replaces the placeholder when on.
    Real resb_eta = operators_si_calibrate ? si_coeff.resb_eta
                                           : pin->GetOrAddReal("mhd","resb_eta", 1.0);
    Kokkos::deep_copy(eta_resb, resb_eta);
    presb_op = new ResistiveBphiOperator(ppack, pin, bphi, eta_resb);
    // #207: per-cell eta(rho,Te) in place of the single constant (which made the solid
    // liner, the corona and the vacuum fill all diffuse field at one rate).  Spitzer
    // eta_par through variable_resistivity.hpp with the Lee-More dense-matter bridge
    // (minimum-mean-free-path saturation + optional solid Bloch-Grueneisen branch) and
    // the vacuum floor.  Requires the tabulated_3t closure for the per-cell Te and Zbar
    // -- warn + ignore otherwise (the #183/#204 precedent).  Default off => the constant
    // fill above and the arithmetic face mean, byte-identical.
    resb_eta_local = pin->GetOrAddBoolean("mhd","resb_eta_local",false);
    if (resb_eta_local && (eqn_of_state.compare("tabulated_3t") != 0)) {
      std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                << ": <mhd> resb_eta_local=true ignored (requires eos=tabulated_3t);"
                << " resb uses the constant resb_eta." << std::endl;
      resb_eta_local = false;
    }
    if (resb_eta_local) {
      const Real u_len = pin->GetOrAddReal("units","length_cgs",1.0);
      const Real u_rho = pin->GetOrAddReal("units","density_cgs",1.0);
      const Real u_vel = pin->GetOrAddReal("units","velocity_cgs",1.0);
      const Real m_i_g = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);   // [g]
      resistivity::LocalEtaParams lp;
      lp.var.dens_si = u_rho*1.0e3;                    // code rho -> kg/m^3
      lp.var.temp_si = op_si_calib::kEvToKelvin;       // tabulated Te is in eV
      lp.var.eta_si  = op_si_calib::EtaCodeFromSI(1.0, u_len, u_vel);  // m^2/s -> code
      lp.var.m_i     = m_i_g*1.0e-3;
      // lnLambda: fixed (default: the SI-calibration value, so a uniform state at the
      // reference node reproduces the calibrated constant), or <= 0 => NRL per cell.
      lp.var.ln_lambda = pin->GetOrAddReal("mhd","resb_eta_lnlam",
                             pin->GetOrAddReal("mhd","si_calib_lnlam", 5.0));
      lp.var.ln_lambda_min = pin->GetOrAddReal("mhd","resb_eta_lnlam_min", 2.0);
      lp.var.lee_more = pin->GetOrAddBoolean("mhd","resb_eta_saturate", true);
      // #277: Z-dependent Braginskii alpha0(Z) (default false => the Z=1 0.5129).
      // Defaults to si_calib_alpha0_z so a uniform state at the SI node still equals the
      // calibrated constant (the same rule as resb_eta_lnlam / si_calib_lnlam).
      lp.var.alpha0_z = pin->GetOrAddBoolean("mhd","resb_eta_alpha0_z",
                            pin->GetOrAddBoolean("mhd","si_calib_alpha0_z", false));
      const Real tmelt_ev = pin->GetOrAddReal("mhd","resb_eta_tmelt_ev", -1.0);
      lp.var.t_melt_k = (tmelt_ev > 0.0) ? tmelt_ev*op_si_calib::kEvToKelvin : -1.0;
      lp.var.eta_melt_si = pin->GetOrAddReal("mhd","resb_eta_melt_ohm_m", 0.0);
      lp.var.rho_floor = pin->GetOrAddReal("mhd","resb_eta_rho_floor", -1.0);
      lp.var.eta_vac = op_si_calib::EtaCodeFromSI(braginskii::MagneticDiffusivity(
                           pin->GetOrAddReal("mhd","resb_eta_vac_ohm_m", 0.0)),
                           u_len, u_vel);
      lp.zbar_fixed = pin->GetOrAddReal("mhd","resb_eta_zbar", -1.0);
      lp.zbar_min   = pin->GetOrAddReal("mhd","resb_eta_zbar_min", 1.0);
      if (!(lp.zbar_min > 0.0)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> resb_eta_zbar_min must be > 0 (the cold IONMIX"
                  << " Zbar is ~0; n_e = 0 has no resistivity)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      resb_eta_params = lp;
      // variable-eta operator mode: harmonic face mean + the full curl-curl radial form
      // d_r[eta (1/r) d_r(r B)] + MPI-global stability dt (ResistiveBphiOperator).
      presb_op->EnableVariableEta(true);
      // scratch + own ghost exchange for eta: internal-face ghosts are taken from the
      // neighbour's active cells so both blocks see the same face eta.
      Kokkos::realloc(resb_eta5, nmb, 1, ncells3, ncells2, ncells1);
      pbval_resb_eta = new MeshBoundaryValuesCC(ppack, pin, false);
      pbval_resb_eta->InitializeBuffers(1);
      if (ppack->pmesh->multilevel) {
        int c1 = indcs.cnx1 + 2*(indcs.ng);
        int c2 = (indcs.cnx2 > 1) ? (indcs.cnx2 + 2*(indcs.ng)) : 1;
        int c3 = (indcs.cnx3 > 1) ? (indcs.cnx3 + 2*(indcs.ng)) : 1;
        Kokkos::realloc(resb_eta5_coarse, nmb, 1, c3, c2, c1);
        // #413: as for fld_chi (restriction of the pointwise fine physical ghosts)
        pbval_resb_eta->coarse_physical_bcs = [this](DvceArray5D<Real> &ca) {
          pbval_resb_eta->RestrictPhysicalGhostsCC(resb_eta5, ca);
        };
      }
    }
    // Couple the standalone bphi to the live driven b0.x2f (#181/[P7a], ADR-0012 gap a).
    // Default off => the operator diffuses the decoupled scratch field as before (the
    // resb unit/verification pgens fill their own bphi IC, so they stay byte-identical);
    // the maglif faithful-B1 setup turns it on so resistivity acts on the driving field.
    resb_couple_b0 = pin->GetOrAddBoolean("mhd","resb_couple_b0",false);
    // #276: when coupled, the operator's outer-x1 ghost is the live b0's (circuit-driven)
    // boundary value, not the B_phi=0 node of the uncoupled verification mode.
    if (resb_couple_b0) { presb_op->EnableDrivenOuterGhosts(nmb); }
    // Deposit the resistively-dissipated B_phi field energy as Ohmic heat on electrons
    // (#193).  Default off => the write-back drops the dissipated heat (#192 byte-
    // identical); the maglif faithful-B1 setup turns it on to close the energy budget
    // (field energy lost == electron heat gained).
    resb_deposit_heat = pin->GetOrAddBoolean("mhd","resb_deposit_heat",false);
    // #280: deposit the local face Ohmic heat (stage-weighted eta_f J_f^2 split to the
    // two adjacent cells) instead of the per-cell field-energy drop.  Needs the coupled
    // deposit path; default off => the #193 deposit, byte-identical.
    resb_heat_face_split = pin->GetOrAddBoolean("mhd","resb_heat_face_split",false);
    if (resb_heat_face_split && !(resb_couple_b0 && resb_deposit_heat)) {
      std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                << ": <mhd> resb_heat_face_split=true ignored (needs resb_couple_b0 and"
                << " resb_deposit_heat)" << std::endl;
      resb_heat_face_split = false;
    }
    // #280: on a multilevel mesh the parabolic ghosts at coarse/fine faces are
    // prolonged with a limiter, so the step is not dt M(ybar) there and the split is not
    // exact; not supported until handled.
    if (resb_heat_face_split && ppack->pmesh->multilevel) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> resb_heat_face_split is not supported on a "
                << "multilevel (SMR/AMR) mesh (#280)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // #276 review: with the driven outer ghost, circuit (Poynting) energy enters through
    // the outer face, so the #193 per-cell deposit 0.5*(b_old^2 - b_new^2) is negative in
    // the cells the drive fills and would bill the circuit's work to the electrons.  The
    // #280 face split deposits the local eta_f J_f^2 instead, which is correct there; the
    // per-cell form is refused when a user (circuit) outer-x1 boundary drives the field.
    // #295: the same for a user (driven) inner-x1 face on an annulus (x1min > 0).
    const bool user_in = ppack->pmesh->mesh_bcs[BoundaryFace::inner_x1] ==
                         BoundaryFlag::user && ppack->pmesh->mesh_size.x1min > 0.0;
    if (resb_couple_b0 && resb_deposit_heat && !resb_heat_face_split &&
        (ppack->pmesh->mesh_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user ||
         user_in)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "(" << (user_in ? "annulus inner-x1" : "outer-x1")
                << " face) <mhd> resb_deposit_heat=true with resb_couple_b0 and a "
                << "user (circuit) outer-x1 or annulus inner-x1 boundary needs "
                << "resb_heat_face_split=true: "
                << "the per-cell deposit would bill the circuit's boundary energy to the "
                << "electrons (#276, #280)." << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // Electron PdV (compression-heating) source on the e_ele scalar (#231, ADR-0002):
  // MHDSrcTerms adds d e_ele/dt = -p_ele div(v) per stage so the electron partition
  // tracks compression (u0(IEN) untouched => conservation by construction).  Default
  // off => byte-identical; the maglif faithful-B1 setup enables it.
  ele_pdv = pin->GetOrAddBoolean("mhd","ele_pdv",false);
  if (ele_pdv) {
    if (nscalars < 1) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> ele_pdv requires nscalars >= 1 (the e_ele"
                << " electron internal-energy scalar rides scalar 0)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!peos->eos_data.use_e) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> ele_pdv requires an EOS that evolves internal"
                << " energy (use_e); isothermal has no e_ele partition" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (pmy_pack->pcoord->coord_system == CoordSystem::spherical) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> ele_pdv div(v) supports cartesian and"
                << " cylindrical coordinates only" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // Operator-split HED energy sources (B5/B6: laser preheat #235).  Built only when a
  // source block exists, so default runs allocate nothing (byte-identical).
  if (hed::HEDSources::Enabled(pin)) {
    phed = new hed::HEDSources(pmy_pack, this, pin);
  }

  // Strang-split orchestration of the coupled timestep (#115/[B2], ADR-0009).  Group the
  // active stiff operator-split operators into one CompositeParabolicOperator PER EVOLVED
  // FIELD (operators that share a field sum into one super-step; distinct fields get
  // distinct composites), then Strang-wrap the composite block around the hyperbolic
  // update -- a half super-step before the integrator and the other half after.  The
  // composite (ADR-0009) is what owns the GLOBAL min-dt MPI all-reduce, so every rank
  // derives the same RKL2 stage count (removing the per-operator deadlock risk, #114).
  // Default off => the individual full-step operator tasks above run unchanged
  // (byte-identical).  The per-field composites are heap-owned (deleted in the dtor).
  strang_split = pin->GetOrAddBoolean("mhd","strang_split",false);
  // #397: order of the Strang chain's coupling half steps and HED source split (see
  // mhd.hpp).  Default 1: the first-order path, unchanged.
  {
    strang_order = pin->GetOrAddInteger("mhd","strang_order",1);
    if ((strang_order != 1) && (strang_order != 2)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> strang_order must be 1 or 2 (got " << strang_order
                << ")" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if ((strang_order == 2) && !strang_split) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> strang_order = 2 needs strang_split = true "
                << "(it sets the order of the Strang chain's sub-steps)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  if (strang_split) {
    // erad (grey FLD) -- one composite per distinct evolved field.
    if (pfld_op != nullptr) {
      auto *c = new parabolic::CompositeParabolicOperator();
      c->AddOperator(pfld_op);
      strang_comps.push_back(c);
      strang_field_ids.push_back(SF_ERAD);
    }
    // erad_mg (multigroup FLD)
    if (pmg_op != nullptr) {
      auto *c = new parabolic::CompositeParabolicOperator();
      c->AddOperator(pmg_op);
      strang_comps.push_back(c);
      strang_field_ids.push_back(SF_ERADMG);
    }
    // u0 (anisotropic Braginskii conduction acts on the live conserved energy)
    if (pacond_op != nullptr) {
      auto *c = new parabolic::CompositeParabolicOperator();
      c->AddOperator(pacond_op);
      strang_comps.push_back(c);
      strang_field_ids.push_back(SF_U0);
    }
    // bphi (cylindrical resistive B_phi)
    if (presb_op != nullptr) {
      auto *c = new parabolic::CompositeParabolicOperator();
      c->AddOperator(presb_op);
      strang_comps.push_back(c);
      strang_field_ids.push_back(SF_BPHI);
    }
  }

  // Per-cell point-implicit grey matter-radiation coupling (#23), Strang-wrapped OUTSIDE
  // the super-step by the orchestration above.  Requires grey FLD (couples erad <-> gas
  // IEN).  Constant code-unit coefficients here; real opacity/EOS values come with
  // the IONMIX tables (Phase C, #118).  Default off => byte-identical.
  mrad_coupling = pin->GetOrAddBoolean("mhd","mrad_coupling",false);
  if (mrad_coupling) {
    // #382: the coupling exchanges energy between the gas and the grey FLD field erad,
    // and its only task is MatterRadCouplingHalf, a half step on each side of the
    // Strang-wrapped block (ADR-0009).  Without grey FLD there is no erad to couple
    // to; without strang_split the task is never added.  Either way the knob did
    // nothing and said nothing: refuse it (as for mgfld_coupling).
    if (pfld_op == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> mrad_coupling requires fld_operator_split=true "
                << "(it couples the gas to the grey FLD radiation field erad)"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!strang_split) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> mrad_coupling is a Strang-branch task: set "
                << "strang_split=true (ADR-0009)" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    // SI-calibrated IONMIX Planck-absorption opacity (#184) replaces placeholder when on.
    mrad_chi_a   = operators_si_calibrate ? si_coeff.mrad_chi_a
                                          : pin->GetOrAddReal("mhd","mrad_chi_a", 0.0);
    mrad_cv      = pin->GetOrAddReal("mhd","mrad_cv", 1.0);
    mrad_arad    = pin->GetOrAddReal("mhd","mrad_arad", 1.0);
    mrad_clight  = pin->GetOrAddReal("mhd","mrad_clight",
                                     (pfld_op != nullptr) ? pfld_op->c_light() : 1.0);
    // EOS-aware heat capacity (#183/[P7c], ADR-0012 gap c).  Default off => the coupling
    // uses the constant `mrad_cv` placeholder, byte-identical for existing mrad runs.
    // On the faithful tabulated_3t path the `mrad_eos_aware` knob makes the per-cell
    // volumetric heat capacity in the e_gas <-> erad exchange the tabulated closure value
    // rho*(c_v,e(rho,T_e) + c_v,i(rho,T_i)) instead of the constant -- the same EOS the
    // ConsToPrim2T closure uses.  Gated to the tabulated path (the table is empty
    // otherwise); warns if requested off the tabulated EOS.
    mrad_eos_aware = pin->GetOrAddBoolean("mhd","mrad_eos_aware",false);
    if (mrad_eos_aware && (eqn_of_state.compare("tabulated_3t") != 0)) {
      std::cout << "### WARNING in " << __FILE__ << " line " << __LINE__
                << ": <mhd> mrad_eos_aware=true ignored (requires eos=tabulated_3t); "
                << "coupling uses the constant mrad_cv." << std::endl;
      mrad_eos_aware = false;
    }
    // #233 (3T consistency 3/4): radiation exchanges energy with the ELECTRONS.  When on,
    // the backward-Euler exchange is solved for T_e (tabulated: on the table's electron
    // energy e_e(rho,T), no linearisation -- requires mrad_eos_aware; ideal EOS: the
    // constant placeholder e_ele = mrad_cv T_e) and the exchanged energy is applied to
    // e_ele AND E, so E_gas + E_rad stays conserved and e_ion is untouched.  Default
    // off => byte-identical (the old e_gas exchange, whose heat lands on the ions by
    // subtraction).
    mrad_ele_energy = pin->GetOrAddBoolean("mhd","mrad_ele_energy",false);
    if (mrad_ele_energy) {
      if (nscalars < 1) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mrad_ele_energy requires nscalars >= 1 (the"
                  << " e_ele electron internal-energy scalar rides scalar 0)"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (!peos->eos_data.use_e) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mrad_ele_energy requires an EOS that evolves"
                  << " internal energy (use_e)" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (eqn_of_state.compare("tabulated_3t") == 0 && !mrad_eos_aware) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> mrad_ele_energy on eos=tabulated_3t requires"
                  << " mrad_eos_aware=true (T_e and c_v,e from the tabulated closure)"
                  << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
    // #204: per-cell Planck absorption chi_a(rho,Te) in place of the frozen constant
    // (which locked the near-massless vacuum gap to radiative equilibrium at solid
    // opacity).  Requires the tabulated_3t closure for the per-cell Te; shares the
    // opacity table + unit conversions with fld_opacity_local, loading them here when
    // the FLD knob did not.
    mrad_opacity_local = pin->GetOrAddBoolean("mhd","mrad_opacity_local",false);
    if (mrad_opacity_local && (eqn_of_state.compare("tabulated_3t") != 0)) {
      std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                << ": <mhd> mrad_opacity_local=true ignored (requires eos=tabulated_3t);"
                << " coupling uses the constant mrad_chi_a." << std::endl;
      mrad_opacity_local = false;
    }
    if (mrad_opacity_local && fld_opac_tbl.ngroups == 0) {
      std::string ofile = pin->GetOrAddString("mhd","fld_opacity_file",
                                              pin->GetString("mhd","eos_table"));
      Real mion = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);
      opacity::ReadIonmixCn4Opacity(ofile, fld_opac_tbl, mion);
      fld_opac_dens_cgs = pin->GetOrAddReal("units","density_cgs",1.0);
      fld_opac_len_cgs  = pin->GetOrAddReal("units","length_cgs",1.0);
    }
  }

  // #234 (3T consistency 4/4): electron-ion temperature equilibration as a gated,
  // point-implicit operator-split driver source (Spitzer rate, Lee-More Coulomb log;
  // eos/ei_equilibration.hpp).  Default off => no task does anything.  Unit chain from
  // <units> (cgs per code unit): n_i = rho density_cgs/m_i, code time = length/velocity,
  // code energy density = density velocity^2.  Temperatures: tabulated -> the table T_e,
  // T_i [eV] and Zbar(rho,T_e); ideal -> the species code temperatures on the 1T scale
  // (gamma-1) e_int/rho = (1+Z) k T/m_i (as #232), Z = eiq_zbar.
  eiq_coupling = pin->GetOrAddBoolean("mhd","eiq_coupling",false);
  if (eiq_coupling) {
    if (nscalars < 1 || !peos->eos_data.use_e) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> eiq_coupling requires nscalars >= 1 (e_ele rides"
                << " scalar 0) and an EOS that evolves internal energy" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    const bool tab3t = (eqn_of_state.compare("tabulated_3t") == 0);
    if (pmy_pack->pcoord->is_special_relativistic
        || pmy_pack->pcoord->is_general_relativistic
        || pmy_pack->pcoord->is_dynamical_relativistic) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> eiq_coupling is Newtonian only" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (!pin->DoesBlockExist("units")) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> eiq_coupling needs a <units> block (density_cgs,"
                << " velocity_cgs, length_cgs): the Spitzer rate is physical"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    Real u_rho = pin->GetOrAddReal("units","density_cgs",1.0);
    Real u_vel = pin->GetOrAddReal("units","velocity_cgs",1.0);
    Real u_len = pin->GetOrAddReal("units","length_cgs",1.0);
    eiq_par.lnlam = pin->GetOrAddReal("mhd","eiq_lnlam",0.0);
    if (tab3t) {
      Real mion_g = pin->GetOrAddReal("mhd","eos_mass_per_ion",1.0);
      eiq_par.mi_si = 1.0e-3*mion_g;
      // table temperatures are eV
      eiq_par.t_to_kelvin = pin->GetOrAddReal("mhd","eiq_temp_kelvin",11604.518);
      // the cold IONMIX Zbar is ~0 below ~1 eV (no free electrons => no coupling in the
      // cold liner); floor it at eiq_zbar_floor (default: the cold valence ionization
      // eos_deg_zstar, #209, when given)
      eiq_par.zbar_floor = pin->GetOrAddReal("mhd","eiq_zbar_floor",
                               pin->GetOrAddReal("mhd","eos_deg_zstar",0.0));
    } else {
      eiq_par.zbar  = pin->GetOrAddReal("mhd","eiq_zbar",1.0);
      eiq_par.mi_si = pin->GetOrAddReal("mhd","eiq_mi_si",braginskii::kProtonMass);
      if (!(eiq_par.zbar > 0.0)) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> eiq_zbar must be > 0" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      eiq_f_ele = (1.0 + eiq_par.zbar)/eiq_par.zbar;
      eiq_f_ion = 1.0 + eiq_par.zbar;
      // code temperature (1+Z) k T/m_i [code velocity^2] -> K
      eiq_par.t_to_kelvin = SQR(1.0e-2*u_vel)*eiq_par.mi_si
                            /((1.0 + eiq_par.zbar)*braginskii::kBoltzmann);
    }
    eiq_par.ni_per_rho = u_rho/(1.0e3*eiq_par.mi_si)*1.0e6;     // g/cc -> m^-3
    Real time_s = u_len/u_vel;                                    // code time -> s
    Real edens_si = 0.1*u_rho*SQR(u_vel);                         // code e -> J/m^3
    eiq_par.k_to_code = eiq_par.t_to_kelvin*time_s/edens_si;
  }

  // #230: multigroup matter-radiation coupling.  Default off => no task does anything.
  // A deck that sets mgfld_coupling without the multigroup operator is an error (the knob
  // would silently do nothing).
  if (!mgfld_operator_split && pin->DoesParameterExist("mhd","mgfld_coupling")
      && pin->GetBoolean("mhd","mgfld_coupling")) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> mgfld_coupling requires mgfld_operator_split=true"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (mgfld_coupling) {
    auto fatal = [](const std::string &msg) {
      std::cout << "### FATAL ERROR in " << __FILE__ << ": <mhd> " << msg << std::endl;
      std::exit(EXIT_FAILURE);
    };
    if (!strang_split) {
      fatal("mgfld_coupling is a Strang-branch task: set strang_split=true");
    }
    if (mrad_coupling) {
      // both would draw the same matter energy into two radiation fields over the same
      // spectrum (double emission); no split-spectrum model is defined
      fatal("mgfld_coupling and mrad_coupling cannot both be on");
    }
    if (!peos->eos_data.use_e) {
      fatal("mgfld_coupling requires an EOS that evolves internal energy (use_e)");
    }
    mgfld_ele_energy = pin->GetOrAddBoolean("mhd","mgfld_ele_energy",false);
    mgfld_eos_aware  = pin->GetOrAddBoolean("mhd","mgfld_eos_aware",false);
    if (!mgfld_eos_aware) { mgfld_cv = pin->GetReal("mhd","mgfld_cv"); }
    const bool tab3t = (eqn_of_state.compare("tabulated_3t") == 0);
    // a and k (x_g = eps_g/(k T)) carry the deck's units: no silent 1.0 defaults.
    // #287 item 3: or derived from <units>.  That needs the coupling temperature in eV
    // (the tabulated_3t closure, ADR-0010), the unit of the table's group bounds, so
    // k = 1 (eV per eV) and a is the eV form of the radiation constant in code energy
    // density.  The ideal closure's temperature unit is set by the deck's mgfld_cv.
    if (mgfld_constants_from_units) {
      if (!mgfld_eos_aware) {
        fatal("mgfld_constants_from_units needs the coupling temperature in eV: set "
              "mgfld_eos_aware = true (eos = tabulated_3t); with the ideal closure give "
              "mgfld_arad and mgfld_kboltz in the deck's temperature unit");
      }
      mgfld_arad = op_si_calib::RadiationConstantCodePerEv4(
          pin->GetReal("units","density_cgs"), pin->GetReal("units","velocity_cgs"));
      mgfld_kboltz = 1.0;
    } else {
      mgfld_arad   = pin->GetReal("mhd","mgfld_arad");
      mgfld_kboltz = pin->GetReal("mhd","mgfld_kboltz");
      if (mgfld_eos_aware && (pmy_pack->punit != nullptr) &&
          pin->DoesParameterExist("units","density_cgs") &&
          pin->DoesParameterExist("units","velocity_cgs") &&
          global_variable::my_rank == 0) {
        // units check: T and the group bounds are both eV on this path
        Real a_u = op_si_calib::RadiationConstantCodePerEv4(
            pin->GetReal("units","density_cgs"), pin->GetReal("units","velocity_cgs"));
        if (std::fabs(mgfld_arad/a_u - 1.0) > 1.0e-6 || mgfld_kboltz != 1.0) {
          std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__
                    << ": <mhd> mgfld_arad = " << mgfld_arad << ", mgfld_kboltz = "
                    << mgfld_kboltz << " are not a = " << a_u << " [code energy/eV^4]"
                    << " and k = 1 [eV/eV] for these <units>; set"
                    << " mgfld_constants_from_units = true to derive them" << std::endl;
        }
      }
    }
    if (mgfld_ele_energy && nscalars < 1) {
      fatal("mgfld_ele_energy requires nscalars >= 1 (e_ele rides scalar 0)");
    }
    if (mgfld_eos_aware && !(tab3t && mgfld_ele_energy)) {
      fatal("mgfld_eos_aware requires eos=tabulated_3t and mgfld_ele_energy=true");
    }
    if (tab3t && !mgfld_eos_aware) {
      fatal("mgfld_coupling on eos=tabulated_3t requires mgfld_eos_aware=true");
    }
    if (!mgfld_eos_aware && !(mgfld_cv > 0.0)) {
      fatal("mgfld_cv must be > 0");
    }
    if (!(mgfld_arad > 0.0) || !(mgfld_kboltz > 0.0)) {
      fatal("mgfld_arad and mgfld_kboltz must be > 0");
    }
  }

  // #435: ism_cooling and rel_cooling take the gas temperature from the ideal-gas law,
  // T = (gamma-1) e/rho (srcterms.cpp, srcterms_newdt.cpp), and remove the cooling from
  // the total energy only.  With an EOS that is not ideal (tabulated_3t) that is not the
  // material temperature (the table gives T_e(rho,e_ele), T_i(rho,e_ion)), gamma is not
  // the material's, and the electron energy (scalar 0) would not see the loss, so the
  // optically thin ISM / relativistic cooling laws are not defined there: refuse them.
  // (An EOS without an energy equation is refused by the #414 check below.)
  if (psrc != nullptr && (psrc->ism_cooling || psrc->rel_cooling) &&
      nmhd == 5 && !(peos->eos_data.is_ideal)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd_srcterms> "
              << (psrc->ism_cooling ? "ism_cooling" : "rel_cooling") << " uses the"
              << " ideal-gas temperature (gamma-1)e/rho, which is not the temperature of"
              << " <mhd> eos = " << eqn_of_state << ". Use eos = ideal (#435)."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // #414: the operators below write (or read) the total energy u0(IEN).  Without an
  // energy equation (eos = isothermal, nmhd = 4) IEN = 4 is the first passive scalar, or
  // past the end of u0 when nscalars = 0, so they would corrupt a scalar or memory:
  //  - resb_couple_b0: bills the B_phi field-energy change to IEN (CoupleResbBphiToB0);
  //  - mrad_coupling: exchanges energy between erad and the gas energy in IEN;
  //  - acond_operator_split: conducts heat, T = (gamma-1)(E - KE - B^2/2)/rho from IEN;
  //  - <mhd_srcterms> ism_cooling / rel_cooling: subtract the cooling from IEN;
  //  - <mesh_refinement> prolong_primitives: the coarse/fine conversion in
  //    prolong_prims.cpp uses the ideal-gas closure and always reads and writes IEN.
  // eiq_coupling, ele_pdv, mgfld_coupling, <burn> and <preheat> already require use_e,
  // and #380 refuses explicit conduction; the explicit Ohmic and viscous energy fluxes
  // are skipped for a non-ideal EOS.  Isothermal MHD has no energy to bill, conduct or
  // cool, so these knobs have no meaning there: refuse them.
  if (nmhd < 5) {
    std::vector<std::string> bad;
    if (resb_couple_b0) { bad.push_back("resb_couple_b0"); }
    if (mrad_coupling) { bad.push_back("mrad_coupling"); }
    if (acond_operator_split) { bad.push_back("acond_operator_split"); }
    if (psrc != nullptr && psrc->ism_cooling) {
      bad.push_back("<mhd_srcterms> ism_cooling");
    }
    if (psrc != nullptr && psrc->rel_cooling) {
      bad.push_back("<mhd_srcterms> rel_cooling");
    }
    if (pin->DoesParameterExist("mesh_refinement", "prolong_primitives") &&
        pin->GetBoolean("mesh_refinement", "prolong_primitives")) {
      bad.push_back("<mesh_refinement> prolong_primitives");
    }
    if (!bad.empty()) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd> eos = " << eqn_of_state << " has no energy"
                << " equation (no total energy u0(IEN)), but these options write or"
                << " read it:";
      for (const auto &b : bad) { std::cout << " " << b; }
      std::cout << ". Use an EOS with an energy equation (eos = ideal) or turn them"
                << " off (#414)." << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  // Orbital advection and shearing box BCs (if requested in input file)
  if (pin->DoesBlockExist("shearing_box")) {
    porb_u = new OrbitalAdvectionCC(ppack, pin, (nmhd+nscalars));
    porb_b = new OrbitalAdvectionFC(ppack, pin);
    psbox_u = new ShearingBoxCC(ppack, pin, (nmhd+nscalars));
    psbox_b = new ShearingBoxFC(ppack, pin);
  } else {
    porb_u = nullptr;
    porb_b = nullptr;
    psbox_u = nullptr;
    psbox_b = nullptr;
  }

  // for time-evolving problems, continue to construct methods, allocate arrays
  if (evolution_t.compare("stationary") != 0) {
    // determine if FOFC is enabled
    use_fofc = pin->GetOrAddBoolean("mhd","fofc",false);
    // FOFC's first-order LLF fallback does not yet carry the tabulated 3T electron-energy
    // scalar into the single-state solver, so it would not close the tabulated gas
    // pressure (#162).  FATAL rather than silently fall back to an ideal-gamma pressure.
    if (use_fofc && peos->eos_data.is_tabulated) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
        << std::endl << "<mhd> fofc=true not yet supported with eos=tabulated_3t (#162)"
        << std::endl;
      std::exit(EXIT_FAILURE);
    }

    // select reconstruction method (default PLM)
    std::string xorder = pin->GetOrAddString("mhd","reconstruct","plm");
    if (xorder.compare("dc") == 0) {
      recon_method = ReconstructionMethod::dc;
    } else if (xorder.compare("plm") == 0) {
      recon_method = ReconstructionMethod::plm;
      // check that nghost > 2 with PLM+FOFC
      auto &indcs = pmy_pack->pmesh->mb_indcs;
      if (use_fofc && indcs.ng < 3) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "FOFC and " << xorder << " reconstruction requires at "
          << "least 3 ghost zones, but <mesh>/nghost=" << indcs.ng << std::endl;
        std::exit(EXIT_FAILURE);
      }
    } else if (xorder.compare("ppm4") == 0 ||
               xorder.compare("ppmx") == 0 ||
               xorder.compare("wenoz") == 0) {
      // check that nghost > 2
      auto &indcs = pmy_pack->pmesh->mb_indcs;
      if (indcs.ng < 3) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << xorder << " reconstruction requires at least 3 ghost zones, "
          << "but <mesh>/nghost=" << indcs.ng << std::endl;
        std::exit(EXIT_FAILURE);
      }
      // check that nghost > 3 with PPM4(or PPMX or WENOZ)+FOFC
      if (use_fofc && indcs.ng < 4) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl << "FOFC and " << xorder << " reconstruction requires at "
          << "least 4 ghost zones, but <mesh>/nghost=" << indcs.ng << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (xorder.compare("ppm4") == 0) {
        recon_method = ReconstructionMethod::ppm4;
      } else if (xorder.compare("ppmx") == 0) {
        recon_method = ReconstructionMethod::ppmx;
      } else if (xorder.compare("wenoz") == 0) {
        recon_method = ReconstructionMethod::wenoz;
      }
    } else {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<mhd>/recon = '" << xorder << "' not implemented"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }

    // select Riemann solver (no default).  Test for compatibility of options
    std::string rsolver = pin->GetString("mhd","rsolver");
    // Special relativistic solvers
    if (pmy_pack->pcoord->is_special_relativistic) {
      if (evolution_t.compare("dynamic") == 0) {
        if (rsolver.compare("llf") == 0) {
          rsolver_method = MHD_RSolver::llf_sr;
        } else if (rsolver.compare("hlle") == 0) {
          rsolver_method = MHD_RSolver::hlle_sr;
        // Error for anything else
        } else {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "<mhd> rsolver = '" << rsolver << "' not implemented"
                    << " for SR dynamics" << std::endl;
          std::exit(EXIT_FAILURE);
        }
      } else {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "kinematic dynamics not implemented for SR" <<std::endl;
        std::exit(EXIT_FAILURE);
      }

    // General relativistic solvers
    } else if (pmy_pack->pcoord->is_general_relativistic) {
      if (evolution_t.compare("dynamic") == 0) {
        if (rsolver.compare("llf") == 0) {
          rsolver_method = MHD_RSolver::llf_gr;
        } else if (rsolver.compare("hlle") == 0) {
          rsolver_method = MHD_RSolver::hlle_gr;
        // Error for anything else
        } else {
          std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                    << std::endl << "<mhd> rsolver = '" << rsolver << "' not implemented"
                    << " for GR dynamics" << std::endl;
          std::exit(EXIT_FAILURE);
        }
      } else {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "kinematic dynamics not implemented for GR" <<std::endl;
        std::exit(EXIT_FAILURE);
      }

    // Non-relativistic dynamic solvers
    } else if (evolution_t.compare("dynamic") == 0) {
      // The tabulated 3T EOS (#162) routes the hyperbolic gas pressure through the table
      // ONLY in the LLF solver (the one NR-MHD solver that takes the internal energy and
      // the pressure independently); HLLE/HLLD bake the ideal-gamma relation
      // e=p/(gamma-1) into their Roe-averaged wave structure, so they would silently fall
      // back to an ideal-gamma (here zero, iso_cs=0) pressure.  Warn rather than FATAL so
      // a nlim=0 construction/inspection run (no Riemann solver call) still works.
      if (peos->eos_data.is_tabulated && rsolver.compare("llf") != 0 &&
          global_variable::my_rank == 0) {
        std::cout << "### WARNING in " << __FILE__ << ": <mhd> eos=tabulated_3t routes"
                  << " the tabulated gas pressure through the hyperbolic update only with"
                  << " rsolver=llf; rsolver='" << rsolver << "' will use an ideal-gamma"
                  << " (iso_cs=0) pressure in the flux." << std::endl;
      }
      // the cylindrical geometric source must use the pressure the flux carries (#282):
      // the table pressure only with LLF; zero (iso_cs=0) with HLLE/HLLD.
      peos->eos_data.tab_p_in_flux =
          peos->eos_data.is_tabulated && (rsolver.compare("llf") == 0);
      // LLF solver
      if (rsolver.compare("llf") == 0) {
        rsolver_method = MHD_RSolver::llf;
      // HLLE solver
      } else if (rsolver.compare("hlle") == 0) {
        rsolver_method = MHD_RSolver::hlle;
      // HLLD solver
      } else if (rsolver.compare("hlld") == 0) {
        rsolver_method = MHD_RSolver::hlld;
      // Roe solver
      // } else if (rsolver.compare("roe") == 0) {
      //   rsolver_method = MHD_RSolver::roe;
      } else {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd>/rsolver = '" << rsolver << "' not implemented"
                  << " for dynamic problems" << std::endl;
        std::exit(EXIT_FAILURE);
      }

    // Non-relativistic kinematic solver
    } else {
      // Advect solver
      if (rsolver.compare("advect") == 0) {
        rsolver_method = MHD_RSolver::advect;
      } else {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd>/rsolver = '" << rsolver << "' not implemented"
                  << " for kinematic problems" << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }

    // Final memory allocations
    {
      // allocate second registers
      auto &indcs = pmy_pack->pmesh->mb_indcs;
      int ncells1 = indcs.nx1 + 2*(indcs.ng);
      int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
      int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
      Kokkos::realloc(u1,     nmb, (nmhd+nscalars), ncells3, ncells2, ncells1);
      Kokkos::realloc(b1.x1f, nmb, ncells3, ncells2, ncells1+1);
      Kokkos::realloc(b1.x2f, nmb, ncells3, ncells2+1, ncells1);
      Kokkos::realloc(b1.x3f, nmb, ncells3+1, ncells2, ncells1);

      // allocate fluxes, electric fields
      Kokkos::realloc(uflx.x1f, nmb, (nmhd+nscalars), ncells3, ncells2, ncells1+1);
      Kokkos::realloc(uflx.x2f, nmb, (nmhd+nscalars), ncells3, ncells2+1, ncells1);
      Kokkos::realloc(uflx.x3f, nmb, (nmhd+nscalars), ncells3+1, ncells2, ncells1);
      Kokkos::realloc(efld.x1e, nmb, ncells3+1, ncells2+1, ncells1);
      Kokkos::realloc(efld.x2e, nmb, ncells3+1, ncells2, ncells1+1);
      Kokkos::realloc(efld.x3e, nmb, ncells3, ncells2+1, ncells1+1);

      // allocate scratch arrays for face- and cell-centered E used in CornerE
      Kokkos::realloc(e3x1, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e2x1, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e1x2, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e3x2, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e2x3, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e1x3, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e1_cc, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e2_cc, nmb, ncells3, ncells2, ncells1);
      Kokkos::realloc(e3_cc, nmb, ncells3, ncells2, ncells1);

      // allocate array of flags used with FOFC
      if (use_fofc) {
        int nvars = (pmy_pack->pcoord->is_dynamical_relativistic) ? nmhd+nscalars : nmhd;
        Kokkos::realloc(fofc,    nmb, ncells3, ncells2, ncells1);
        Kokkos::realloc(utest,   nmb, nvars, ncells3, ncells2, ncells1);
        Kokkos::realloc(bcctest, nmb, 3,    ncells3, ncells2, ncells1);
        Kokkos::deep_copy(fofc, false);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
// destructor

MHD::~MHD() {
  if (psbox_b != nullptr) {delete psbox_b;}
  if (psbox_u != nullptr) {delete psbox_u;}
  if (porb_b != nullptr) {delete porb_b;}
  if (porb_u != nullptr) {delete porb_u;}
  delete pbval_b;
  delete pbval_u;
  if (pfld_imp != nullptr) {
    // #330 stage 4: run summary of the implicit grey FLD (the counters are global: every
    // decision behind them comes from a global reduction)
    if (global_variable::my_rank == 0) {
      const auto &s = *pfld_imp;
      std::cout << "fld_implicit summary: advance_calls=" << fld_implicit_steps
                << " iterations=" << s.total_iterations()
                << " picard_unconverged=" << s.picard_unconverged()
                << " max_final_picard_change=" << s.max_unconverged_dpicard()
                << " at_cycle_time=" << fld_implicit_tmax_unconv
                << " halvings=" << s.halvings << " tol_raised=" << s.tol_raised()
                << " max_tol_eff=" << s.max_tol_eff() << std::endl;
    }
    delete pfld_imp;
  }
  if (pfld_op != nullptr) {delete pfld_op;}
  if (pmg_op != nullptr) {delete pmg_op;}
  if (pacond_op != nullptr) {delete pacond_op;}
  if (presb_op != nullptr) {delete presb_op;}
  if (pbval_resb_eta != nullptr) {delete pbval_resb_eta;}
  if (phed != nullptr) {delete phed;}
  if (pbval_mgfld_chi != nullptr) {delete pbval_mgfld_chi;}
  if (pbval_fld_chi != nullptr) {delete pbval_fld_chi;}
  for (auto *c : strang_comps) {delete c;}
  if (psrc!= nullptr) {delete psrc;}
  if (pcond != nullptr) {delete pcond;}
  if (presist!= nullptr) {delete presist;}
  if (pvisc != nullptr) {delete pvisc;}
  delete peos;
}

//----------------------------------------------------------------------------------------
// SetSaveWBcc:  set flag to save primitives and cell-centered B field, e.g., for jcon

void MHD::SetSaveWBcc() {
  int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;

  // allocated saved arrays for time derivatives
  Kokkos::realloc(wsaved,   nmb, (nmhd+nscalars), ncells3, ncells2, ncells1);
  Kokkos::realloc(bccsaved, nmb, 3,               ncells3, ncells2, ncells1);

  wbcc_saved = true;
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::RefreshFldLocalChi()
//! \brief Re-fill the per-cell grey extinction field chi(rho,Te) from the live conserved
//! state (#204): rho = u0(IDN), Te from the tabulated_3t closure on the electron-energy
//! scalar, grey Rosseland mean of the multigroup opacity at the local state.  Called
//! once per RKL2 super-step at the operator-split call sites (the operator-split
//! background, hence chi, is frozen across the substages).  Ghost cells included -- the
//! flux kernels read the face-harmonic chi one cell into the ghost region -- and the
//! internal-face ghosts are then exchanged (#279).

void MHD::RefreshFldLocalChi() {
  radiationfld::RefreshGreyChiField(u0, nmhd, eos_tbl, fld_opac_tbl,
                                    fld_opac_dens_cgs, fld_opac_len_cgs,
                                    fld_chi_floor, fld_chi_cell);
  // #279: replace the internal-face ghosts by the neighbours' active chi (u0's ghosts
  // can lag its active cells by one operator, e.g. the resb heat deposit or the last
  // conduction substage); physical-boundary ghosts keep the value computed above (from
  // u0's boundary ghosts; no neighbour shares that face, so conservation is unaffected).
  pbval_fld_chi->SyncParabolicGhosts(fld_chi_cell, fld_chi_coarse);
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::InitMGCouplingChi()
//! \brief #230: per-group Planck extinction chi_P,g = rho_bg kappa_P,g(rho_bg, T_bg) of
//! the multigroup coupling, frozen at the multigroup operator's background (its transport
//! chi_g is frozen the same way).  A member function, not inline in the constructor:
//! nvcc rejects an extended __device__ lambda inside a constructor.

void MHD::InitMGCouplingChi(const opacity::MultigroupOpacity &table, Real rho_bg,
                            Real te_bg) {
  opacity::MultigroupOpacity tab = table;   // shallow View copy: device-valid in kernel
  auto chi = mg_cpl_chi;
  const Real rho = rho_bg, te = te_bg;
  par_for("mg_cpl_chi", DevExeSpace(), 0, table.ngroups - 1, KOKKOS_LAMBDA(const int ig) {
    chi(ig) = rho*tab.PlanckAbsorption(ig, rho, te);
  });
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::RefreshResbEtaLocal()
//! \brief Re-fill the per-cell resb magnetic diffusivity eta(rho,Te) from the live
//! conserved state (#207; diffusion/local_resistivity.hpp).  Called once per resb
//! super-step (per Strang half) at the operator-split call sites, ghosts included.

void MHD::RefreshResbEtaLocal() {
  // 1) eta from the live state on every cell of the active blocks (ghosts included:
  //    physical-boundary ghosts keep this value);  2) internal-face (and coarse/fine)
  //    ghosts replaced by the neighbour's ACTIVE eta, so both blocks sharing a face use
  //    the same face eta even if u0's ghosts lag one operator (#207 review S2).
  resistivity::RefreshResbEtaField(u0, nmhd, eos_tbl, resb_eta_params,
                                   pmy_pack->nmb_thispack, eta_resb);
  auto e5 = Kokkos::subview(resb_eta5, Kokkos::ALL, 0, Kokkos::ALL, Kokkos::ALL,
                            Kokkos::ALL);
  Kokkos::deep_copy(e5, eta_resb);
  pbval_resb_eta->SyncParabolicGhosts(resb_eta5, resb_eta5_coarse);
  Kokkos::deep_copy(eta_resb, e5);
}

//----------------------------------------------------------------------------------------
//! \fn void MHD::RefreshMgfldLocalChi()
//! \brief Re-fill the per-cell per-group extinction chi_g(rho,Te) of the multigroup FLD
//! operator from the live conserved state (#217; radiation_fld/local_multigroup_opacity).
//! Called once per multigroup super-step (per Strang half); internal-face ghosts are
//! then exchanged so neighbouring blocks agree on the face chi.

void MHD::RefreshMgfldLocalChi() {
  radiationfld::RefreshMultigroupChiField(u0, nmhd, eos_tbl, mgfld_opac_tbl,
                                          mgfld_opac_dens_cgs, mgfld_opac_len_cgs,
                                          mgfld_chi_floor, pmy_pack->nmb_thispack,
                                          mgfld_chi_cell);
  pbval_mgfld_chi->SyncParabolicGhosts(mgfld_chi_cell, mgfld_chi_coarse);
}

}  // namespace mhd
