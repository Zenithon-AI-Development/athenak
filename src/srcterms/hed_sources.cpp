//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_sources.cpp
//! \brief Implements hed::HEDSources: the gated, operator-split HED energy sources for
//!  the MagLIF benchmarks B5/B6 (see hed_sources.hpp).

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coord_geometry.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif
#include "driver/parabolic_integrator.hpp"
#include "srcterms/alpha_operator.hpp"
#include "srcterms/bosch_hale.hpp"
#include "srcterms/hed_sources.hpp"
#include "eos/eos_table_3t.hpp"
#include "outputs/outputs.hpp"

namespace hed {

namespace {
[[noreturn]] void HedFatal(int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}
//! \brief True when the input deck itself carries a <units> block (punit is built only
//! then, before any physics package adds defaults) with all three cgs scales.  Other
//! constructors GetOrAdd these keys with default 1, so DoesParameterExist alone cannot
//! tell a user value from an inserted default.
bool UnitsGiven(MeshBlockPack *pp, ParameterInput *pin) {
  return (pp->punit != nullptr) && pin->DoesParameterExist("units", "length_cgs") &&
         pin->DoesParameterExist("units", "density_cgs") &&
         pin->DoesParameterExist("units", "velocity_cgs");
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn HEDSources::Enabled

bool HEDSources::Enabled(ParameterInput *pin) {
  return pin->DoesBlockExist("preheat") || pin->DoesBlockExist("burn") ||
         pin->DoesBlockExist("alpha");
}

//----------------------------------------------------------------------------------------
//! \brief Constructor: read and validate the input blocks, convert to code units.

HEDSources::HEDSources(MeshBlockPack *pp, mhd::MHD *pmhd, ParameterInput *pin) :
    pmy_pack(pp) {
  const bool tab = pmhd->peos->eos_data.is_tabulated;

  // The sources run as an MHD task: MeshBlockPack::AddPhysics assembles the MHD tasks
  // only for a pure <mhd> run, so refuse the combinations where they would silently
  // never run.
  if (pin->DoesBlockExist("hydro") || pin->DoesBlockExist("radiation") ||
      pin->DoesBlockExist("adm") || pin->DoesBlockExist("z4c")) {
    HedFatal(__LINE__, "HED sources (<preheat>/<burn>) need a pure <mhd> run: with "
                       "<hydro>, <radiation>, <adm> or <z4c> the MHD task list is not "
                       "assembled");
  }
  // The 3T electron channel (scalar 0 = e_ele, ADR-0002) exists for the tabulated 3T EOS
  // and for the ideal-gas 3T track (<mhd> ele_pdv); otherwise scalar 0 is an ordinary
  // passive scalar and must not receive energy.
  has_ele_ = tab || pmhd->ele_pdv;
  const bool has_ele = has_ele_;

  if (pin->DoesBlockExist("preheat")) {
    preheat_on = true;
    if (pp->pcoord->coord_system != CoordSystem::cylindrical) {
      HedFatal(__LINE__, "<preheat> requires <coord> system = cylindrical "
                         "(the deposition volume is a cylinder r < radius)");
    }
    std::string units = pin->GetOrAddString("preheat", "units", "code");
    Real e_fac = 1.0, l_fac = 1.0, t_fac = 1.0;
    if (units == "si") {
      // kJ -> code energy, cm -> code length, ns -> code time (ADR-0010 boundary).  The
      // conversion needs the cgs unit system spelled out: refuse defaults.
      if (!UnitsGiven(pp, pin)) {
        HedFatal(__LINE__, "<preheat> units=si needs a <units> block with length_cgs, "
                           "density_cgs and velocity_cgs set explicitly");
      }
      Real u_len = pin->GetOrAddReal("units", "length_cgs", 1.0);
      Real u_rho = pin->GetOrAddReal("units", "density_cgs", 1.0);
      Real u_vel = pin->GetOrAddReal("units", "velocity_cgs", 1.0);
      e_fac = 1.0e10/(u_rho*u_vel*u_vel*u_len*u_len*u_len);
      l_fac = 1.0/u_len;
      t_fac = 1.0e-9*u_vel/u_len;
    } else if (units != "code") {
      HedFatal(__LINE__, "<preheat> units must be code|si, got '" + units + "'");
    }
    preheat.energy   = pin->GetReal("preheat", "energy")*e_fac;
    preheat.radius   = pin->GetReal("preheat", "radius")*l_fac;
    preheat.z_min    = pin->GetReal("preheat", "z_min")*l_fac;
    preheat.z_max    = pin->GetReal("preheat", "z_max")*l_fac;
    preheat.t_start  = pin->GetReal("preheat", "t_start")*t_fac;
    preheat.duration = pin->GetReal("preheat", "duration")*t_fac;
    // default partition: all to the electrons (laser heats electrons) when the 3T
    // electron channel exists, else all into the single-fluid internal energy
    preheat.f_ele = pin->GetOrAddReal("preheat", "f_ele", has_ele ? 1.0 : 0.0);
    if (!(preheat.radius > 0.0) || !(preheat.z_max > preheat.z_min) ||
        !(preheat.duration > 0.0) || preheat.energy < 0.0) {
      HedFatal(__LINE__, "<preheat> needs radius > 0, z_max > z_min, duration > 0 "
                         "and energy >= 0");
    }
    if (preheat.f_ele < 0.0 || preheat.f_ele > 1.0) {
      HedFatal(__LINE__, "<preheat> f_ele must lie in [0, 1]");
    }
    if (preheat.f_ele > 0.0 && (!has_ele || pmhd->nscalars < 1)) {
      HedFatal(__LINE__, "<preheat> f_ele > 0 deposits into the electron energy "
                         "scalar e_ele (scalar 0), which exists only with eos="
                         "tabulated_3t or <mhd> ele_pdv=true (and nscalars >= 1)");
    }
    if (!pmhd->peos->eos_data.use_e) {
      HedFatal(__LINE__, "<preheat> needs an EOS that evolves energy (not isothermal)");
    }
    Real vol = M_PI*preheat.radius*preheat.radius*(preheat.z_max - preheat.z_min);
    preheat.rate = preheat.energy/(vol*preheat.duration);

    // Report what the mesh will actually receive: on a phi wedge only dphi/2pi of E, and
    // with z unresolved (nx3 = 1) every column is heated, so the box gets
    // E * L_z/(z_max-z_min) * dphi/2pi.
    auto &msize = pp->pmesh->mesh_size;
    Real dphi = msize.x2max - msize.x2min;
    Real lz   = msize.x3max - msize.x3min;
    bool z_res = (pp->pmesh->mesh_indcs.nx3 > 1);
    Real rbox = fmin(preheat.radius, msize.x1max);
    Real rin  = fmin(fmax(msize.x1min, 0.0), rbox);
    Real afrac = (rbox*rbox - rin*rin)/(preheat.radius*preheat.radius);
    Real zfrac = z_res ? fmax(fmin(preheat.z_max, msize.x3max)
                              - fmax(preheat.z_min, msize.x3min), 0.0)
                         /(preheat.z_max - preheat.z_min)
                       : lz/(preheat.z_max - preheat.z_min);
    Real e_mesh = preheat.energy*afrac*zfrac*dphi/(2.0*M_PI);
    if (global_variable::my_rank == 0) {
      std::cout << "### <preheat>: E=" << preheat.energy << " (code) over r<"
                << preheat.radius << ", z in [" << preheat.z_min << "," << preheat.z_max
                << "], t in [" << preheat.t_start << "," << preheat.t_start +
                preheat.duration << "]; this mesh receives " << e_mesh
                << " (dphi/2pi=" << dphi/(2.0*M_PI) << ", f_ele=" << preheat.f_ele
                << ")" << std::endl;
      if (!z_res && (preheat.z_max <= msize.x3min || preheat.z_min >= msize.x3max)) {
        std::cout << "### WARNING: <preheat> z range does not overlap the (unresolved) "
                  << "x3 extent of the mesh; every column is still heated at the "
                  << "volumetric rate" << std::endl;
      }
    }
  }

  if (pin->DoesBlockExist("burn")) {
    burn_on = true;
    // fuel species: `fuel` = dd (pure D) | dt (equimolar DT) sets the default deuterium
    // ATOM fraction x_d of the hydrogenic fuel; `d_fraction` overrides it (0 < x_d <= 1)
    std::string fuel = pin->GetString("burn", "fuel");
    Real xd_def = 1.0;
    if (fuel == "dt") {
      xd_def = 0.5;
    } else if (fuel != "dd") {
      HedFatal(__LINE__, "<burn> fuel must be dd|dt, got '" + fuel + "'");
    }
    burn.x_d = pin->GetOrAddReal("burn", "d_fraction", xd_def);
    if (!(burn.x_d > 0.0 && burn.x_d <= 1.0)) {
      HedFatal(__LINE__, "<burn> d_fraction (deuterium atom fraction) must lie in "
                         "(0, 1]");
    }
    // #285 opt-in fuel depletion and secondary reactions (read only when present, so a
    // deck without them is unchanged)
    burn.deplete = pin->DoesParameterExist("burn", "depletion")
                   ? pin->GetBoolean("burn", "depletion") : false;
    burn.secondary = pin->DoesParameterExist("burn", "secondary")
                     ? pin->GetBoolean("burn", "secondary") : false;
    if (burn.deplete) {
      burn.species_scalar = pin->GetInteger("burn", "species_scalar");
      burn.x_he3 = pin->DoesParameterExist("burn", "he3_fraction")
                   ? pin->GetReal("burn", "he3_fraction") : 0.0;
      if (!(burn.x_he3 >= 0.0 && burn.x_d + burn.x_he3 <= 1.0)) {
        HedFatal(__LINE__, "<burn> he3_fraction must be >= 0 with d_fraction + "
                           "he3_fraction <= 1 (the rest is T)");
      }
    } else if (burn.secondary || (pin->DoesParameterExist("burn", "he3_fraction") &&
                                  pin->GetReal("burn", "he3_fraction") != 0.0)) {
      HedFatal(__LINE__, "<burn> secondary / he3_fraction need depletion = true (the "
                         "3He density is one of the depleted species)");
    }
    // mean fuel ion mass [g]: D 2.01410 u, T 3.01605 u (3He 3.01603 u, #285)
    const Real amu = 1.66053907e-24;
    Real m_fuel = (burn.x_d*2.01410 + (1.0 - burn.x_d)*3.01605)*amu;
    if (burn.x_he3 > 0.0) {
      m_fuel = (burn.x_d*2.01410 + (1.0 - burn.x_d - burn.x_he3)*3.01605
                + burn.x_he3*3.01603)*amu;
    }
    if (tab) {
      // the table's density axis is mass density only through <mhd> eos_mass_per_ion
      // [g]; the burn needs the same ion mass to turn rho back into n
      Real m_tab = pin->GetOrAddReal("mhd", "eos_mass_per_ion", 1.0);
      if (!(m_tab < 1.0e-20)) {
        HedFatal(__LINE__, "<burn> with eos=tabulated_3t needs <mhd> eos_mass_per_ion "
                           "(the fuel ion mass in g) so that rho is a mass density");
      }
      burn.mass_per_ion = pin->GetOrAddReal("burn", "mass_per_ion", m_tab);
      if (std::fabs(burn.mass_per_ion/m_tab - 1.0) > 1.0e-3 &&
          global_variable::my_rank == 0) {
        std::cout << "### WARNING: <burn> mass_per_ion=" << burn.mass_per_ion
                  << " g differs from <mhd> eos_mass_per_ion=" << m_tab << " g"
                  << std::endl;
      }
    } else {
      burn.mass_per_ion = pin->GetOrAddReal("burn", "mass_per_ion", m_fuel);
    }
    burn.fuel_scalar = pin->GetOrAddInteger("burn", "fuel_scalar", -1);
    if (burn.fuel_scalar >= pmhd->nscalars || burn.fuel_scalar < -1 ||
        (burn.fuel_scalar == 0 && has_ele)) {
      HedFatal(__LINE__, "<burn> fuel_scalar must be -1 (all cells are fuel) or a free "
                         "passive scalar index (scalar 0 is e_ele on the 3T track)");
    }
    if (burn.deplete) {
      const int k0 = burn.species_scalar;
      bool bad = (k0 < 0 || k0 + 2 >= pmhd->nscalars);
      for (int k = k0; k <= k0 + 2; ++k) {
        bad = bad || (k == 0 && has_ele) || (k == burn.fuel_scalar);
      }
      if (bad) {
        HedFatal(__LINE__, "<burn> depletion needs three free passive scalars "
                           "species_scalar, +1, +2 (D, T, 3He): not e_ele or the fuel "
                           "tracer, and below nscalars");
      }
    }
    burn.f_ele = pin->GetOrAddReal("burn", "f_ele", has_ele ? 1.0 : 0.0);
    if (burn.f_ele < 0.0 || burn.f_ele > 1.0) {
      HedFatal(__LINE__, "<burn> f_ele must lie in [0, 1]");
    }
    if (burn.f_ele > 0.0 && (!has_ele || pmhd->nscalars < 1)) {
      HedFatal(__LINE__, "<burn> f_ele > 0 needs the electron channel (eos="
                         "tabulated_3t or <mhd> ele_pdv=true, nscalars >= 1)");
    }
    // #347 opt-in burn time-step limit (read only when present: decks without it are
    // unchanged)
    burn.dt_frac = pin->DoesParameterExist("burn", "dt_frac")
                   ? pin->GetReal("burn", "dt_frac") : 0.0;
    if (!(burn.dt_frac >= 0.0)) {
      HedFatal(__LINE__, "<burn> dt_frac must be >= 0 (0 = no burn time-step limit)");
    }
    burn.t_min_kev = pin->GetOrAddReal("burn", "t_min_kev", bosch_hale::kTminKeV);
    if (!(burn.t_min_kev >= bosch_hale::kTminKeV)) {
      HedFatal(__LINE__, "<burn> t_min_kev must be >= 0.2 keV (the lower end of the "
                         "Bosch-Hale fit range)");
    }
    if (!tab) {
      if (!pmhd->peos->eos_data.use_e) {
        HedFatal(__LINE__, "<burn> needs an EOS that evolves energy (not isothermal)");
      }
      burn.ideal_t_kev = pin->GetOrAddReal("burn", "ideal_t_kev", 0.0);
      if (!(burn.ideal_t_kev > 0.0)) {
        HedFatal(__LINE__, "<burn> with an ideal EOS needs ideal_t_kev > 0: the ion "
                           "temperature T_i[keV] = ideal_t_kev*(gamma-1)*e_ion/rho");
      }
    }
    if (!UnitsGiven(pp, pin)) {
      HedFatal(__LINE__, "<burn> needs a <units> block with length_cgs, density_cgs and "
                         "velocity_cgs (reaction rates are evaluated in cgs)");
    }
    Real u_len = pin->GetReal("units", "length_cgs");
    Real u_rho = pin->GetReal("units", "density_cgs");
    Real u_vel = pin->GetReal("units", "velocity_cgs");
    burn.rho_cgs = u_rho;
    burn.len_cgs = u_len;
    burn.time_s  = u_len/u_vel;
    burn.prs_cgs = u_rho*u_vel*u_vel;
  }

  if (pin->DoesBlockExist("alpha")) {
    if (!burn_on) {
      HedFatal(__LINE__, "<alpha> transports the DT alpha energy made by <burn>: add a "
                         "<burn> block (it also supplies the units and temperatures)");
    }
    alpha_on = true;
    alpha.scalar = pin->GetInteger("alpha", "alpha_scalar");
    const bool hits_species = burn.deplete && alpha.scalar >= burn.species_scalar &&
                              alpha.scalar <= burn.species_scalar + 2;
    if (alpha.scalar < 0 || alpha.scalar >= pmhd->nscalars ||
        (alpha.scalar == 0 && has_ele) || alpha.scalar == burn.fuel_scalar ||
        hits_species) {
      HedFatal(__LINE__, "<alpha> alpha_scalar must be a free passive scalar (not e_ele, "
                         "the fuel tracer or the burn species)");
    }
    alpha.f_ele = pin->GetOrAddReal("alpha", "f_ele", has_ele ? 1.0 : 0.0);
    if (alpha.f_ele < 0.0 || alpha.f_ele > 1.0) {
      HedFatal(__LINE__, "<alpha> f_ele must lie in [0, 1]");
    }
    if (alpha.f_ele > 0.0 && !has_ele) {
      HedFatal(__LINE__, "<alpha> f_ele > 0 needs the electron channel (eos="
                         "tabulated_3t or <mhd> ele_pdv=true)");
    }
    // slowing-down (deposition) time: constant [code time] or the Spitzer electron-drag
    // time of a 3.52 MeV alpha (needs T_e and n_e from the background)
    std::string tm = pin->GetOrAddString("alpha", "tau_model", "spitzer");
    if (tm == "constant") {
      alpha.tau_spitzer = false;
      alpha.tau = pin->GetReal("alpha", "tau");
      if (!(alpha.tau > 0.0)) { HedFatal(__LINE__, "<alpha> tau must be > 0"); }
    } else if (tm == "spitzer") {
      alpha.tau_spitzer = true;
    } else {
      HedFatal(__LINE__, "<alpha> tau_model must be constant|spitzer");
    }
    alpha.lnlam = pin->GetOrAddReal("alpha", "coulomb_log", 7.0);
    alpha.tau_floor = pin->GetOrAddReal("alpha", "tau_floor", 0.0);
    alpha.tau_cap = pin->GetOrAddReal("alpha", "tau_cap", 1.0e30);
    // diffusion coefficient: constant [code], or the slowing-down estimate
    // D = v_a^2 tau / 3 (mean free path v_a tau); `none` = local deposition only
    std::string dm = pin->GetOrAddString("alpha", "diff_model", "slowing");
    if (dm == "constant") {
      alpha.d_model = 0;
      alpha.diff = pin->GetReal("alpha", "diff_coef");
      if (alpha.diff < 0.0) { HedFatal(__LINE__, "<alpha> diff_coef must be >= 0"); }
    } else if (dm == "slowing") {
      alpha.d_model = 1;
    } else if (dm == "none") {
      alpha.d_model = 2;
    } else {
      HedFatal(__LINE__, "<alpha> diff_model must be constant|slowing|none");
    }
    // 3.52 MeV alpha speed, in code units, for the D estimate and the flux limiter
    const Real m_alpha = 6.6446573e-24;
    const Real v_cgs = std::sqrt(2.0*3.52*1.602176634e-6/m_alpha);
    alpha.v_alpha = v_cgs*burn.time_s/burn.len_cgs;
    bool limit = pin->GetOrAddBoolean("alpha", "flux_limit", true);
    // #293: physical boundaries insulated (default) or outflow (free streaming); read
    // only when present so the default deck's parameter echo is unchanged
    std::string bnd = pin->DoesParameterExist("alpha", "boundary")
                      ? pin->GetString("alpha", "boundary") : std::string("insulated");
    if (bnd != "insulated" && bnd != "outflow") {
      HedFatal(__LINE__, "<alpha> boundary must be insulated|outflow");
    }
    alpha_outflow_ = (bnd == "outflow");
    if (alpha_outflow_ && dm == "none") {
      HedFatal(__LINE__, "<alpha> boundary = outflow needs transport (diff_model is "
                         "none: the alphas never reach a wall)");
    }
    auto &msz = pp->pmesh->mesh_size;
    Real lmax = fmax(msz.x1max - msz.x1min, msz.x3max - msz.x3min);
    if (pp->pcoord->coord_system != CoordSystem::cylindrical) {
      lmax = fmax(lmax, msz.x2max - msz.x2min);
    }
    alpha.mfp_max = pin->GetOrAddReal("alpha", "mfp_max", lmax);
    if (!(alpha.mfp_max > 0.0)) { HedFatal(__LINE__, "<alpha> mfp_max must be > 0"); }
    // axisymmetric (default for a cylindrical thin wedge, nx2 < 8): no azimuthal alpha
    // flux, so the axis cells' tiny r dphi does not set the RKL2 stage count
    bool axi_def = (pp->pcoord->coord_system == CoordSystem::cylindrical) &&
                   (pp->pmesh->mesh_indcs.nx2 < 8);
    bool axisym = pin->GetOrAddBoolean("alpha", "axisymmetric", axi_def);
    int max_stages = pin->GetOrAddInteger("alpha", "max_stages", 20000);
    const int nmbm = std::max(pp->nmb_thispack, pp->pmesh->nmb_maxperrank);
    const int ncells1 = pp->pmesh->mb_indcs.nx1 + 2*pp->pmesh->mb_indcs.ng;
    const int ncells2 = (pp->pmesh->mb_indcs.nx2 > 1) ?
                        pp->pmesh->mb_indcs.nx2 + 2*pp->pmesh->mb_indcs.ng : 1;
    const int ncells3 = (pp->pmesh->mb_indcs.nx3 > 1) ?
                        pp->pmesh->mb_indcs.nx3 + 2*pp->pmesh->mb_indcs.ng : 1;
    Kokkos::realloc(alpha_d_, nmbm, 1, ncells3, ncells2, ncells1);
    Kokkos::realloc(alpha_tau_, nmbm, 1, ncells3, ncells2, ncells1);
    if (alpha.d_model != 2) {
      Kokkos::realloc(alpha_e_, nmbm, 1, ncells3, ncells2, ncells1);
      palpha_op_ = new AlphaDiffusionOperator(pp, pin, alpha_e_, 0, alpha_d_,
                                              limit ? alpha.v_alpha : 0.0, axisym,
                                              max_stages,
                                              alpha_outflow_ ? alpha.v_alpha : 0.0);
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::~HEDSources

HEDSources::~HEDSources() {
  if (palpha_op_ != nullptr) { delete palpha_op_; }
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::Apply

void HEDSources::Apply(Real t, Real dt, const parabolic::ParabolicIntegrator &integ) {
  // burn first among the HED sources.  On the tabulated path T_i and p come from the
  // temperatures cached by the last ConsToPrim (start of step; for the second half
  // call of strang_order = 2, #397, the post-hydro state); on the ideal path from
  // the live u0, which operator-split tasks earlier in before_timeintegrator (Strang
  // half, FLD, conduction) may already have updated.  Either way T_i is frozen over the
  // step: a first-order (Lie) error, the same order as the splitting itself.  The alpha
  // coefficients are evaluated from the same pre-burn state.
  if (alpha_on) { AlphaCoefficients(); }
  if (burn_on) {
    // #355: seed every step, not only on the first one: fuel that arrives in a cell
    // holding no species (an injected source, inflow into a fuel-free cell) is seeded
    // at the start of the next step.  Cells that carry species are left alone, so a run
    // whose fuel only moves with the flow is unchanged.
    if (burn.deplete) { InitBurnSpecies(); }
    ApplyBurn(dt);
  }
  if (alpha_on) { ApplyAlpha(dt, integ); }
  if (preheat_on) { ApplyPreheat(t, dt); }
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::ApplyPreheat
//! \brief Deposit q * (cell volume overlap) * (time overlap) into u0(IEN) and the share
//!  f_ele into e_ele (scalar 0), over the active cells.  Tallies the deposited energy.

void HEDSources::ApplyPreheat(Real t, Real dt) {
  const PreheatParams p = preheat;
  const Real dt_on = TimeOverlap(t, dt, p.t_start, p.t_start + p.duration);
  if (dt_on <= 0.0) { return; }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx3 = indcs.nx3;
  const bool z_resolved = (nx3 > 1);
  const int nmb = pmy_pack->nmb_thispack;
  auto &size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto u0 = pmy_pack->pmhd->u0;
  const int iele = pmy_pack->pmhd->nmhd;   // e_ele rides passive scalar 0 (ADR-0002)
  const bool to_ele = (p.f_ele > 0.0);
  const Real de_rate = p.rate*dt_on;        // energy density per unit overlap fraction

  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real edep = 0.0;
  Kokkos::parallel_reduce("hed_preheat",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &ledep) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real x1min = size.d_view(m).x1min;
    Real x1max = size.d_view(m).x1max;
    Real rm = LeftEdgeX(i  -is, nx1, x1min, x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
    Real frac = RadialOverlap(rm, rp, p.radius);
    if (frac <= 0.0) { return; }
    if (z_resolved) {
      Real x3min = size.d_view(m).x3min;
      Real x3max = size.d_view(m).x3max;
      Real zm = LeftEdgeX(k  -ks, nx3, x3min, x3max);
      Real zp = LeftEdgeX(k+1-ks, nx3, x3min, x3max);
      frac *= AxialOverlap(zm, zp, p.z_min, p.z_max);
      if (frac <= 0.0) { return; }
    }
    Real de = de_rate*frac;
    u0(m,IEN,k,j,i) += de;
    if (to_ele) { u0(m,iele,k,j,i) += p.f_ele*de; }
    Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                          size.d_view(m).dx3, rm, rp);
    ledep += de*vol;
  }, Kokkos::Sum<Real>(edep));
  edep_preheat += edep;
}

namespace {
//! #285: volumetric rates [1/cc/s] of D-T, D(d,n)3He, D(d,p)T, D(3He,p)4He at the
//! species densities n = (n_D, n_T, n_3He) [1/cc]
KOKKOS_INLINE_FUNCTION
void BurnRates(const Real *n, Real sv_dt, Real sv_ddn, Real sv_ddp, Real sv_dhe,
               Real *r) {
  r[0] = n[0]*n[1]*sv_dt;
  r[1] = 0.5*n[0]*n[0]*sv_ddn;
  r[2] = 0.5*n[0]*n[0]*sv_ddp;
  r[3] = n[0]*n[2]*sv_dhe;
}
//! #285: d(n_D, n_T, n_3He)/dt for the reaction rates r
KOKKOS_INLINE_FUNCTION
void BurnChange(const Real *r, Real *dn) {
  dn[0] = -(r[0] + 2.0*r[1] + 2.0*r[2] + r[3]);
  dn[1] = -r[0] + r[2];
  dn[2] = r[1] - r[3];
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn HEDSources::ApplyBurn
//! \brief Thermonuclear burn over one step dt (Lie split, T_i frozen over the step):
//!  deposit the charged-product energy R*Q_charged*dt into u0(IEN) (and the f_ele share
//!  into e_ele) and accumulate the yield and burn-weighted tallies.  T_i comes from the
//!  tabulated closure's cached derived_ti, or from the ideal-gas e_ion of the live u0.

void HEDSources::ApplyBurn(Real dt) {
  const BurnParams p = burn;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb = pmy_pack->nmb_thispack;
  auto &size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto *pmhd = pmy_pack->pmhd;
  auto u0 = pmhd->u0;
  auto b0 = pmhd->b0;
  const int nmhd = pmhd->nmhd;
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  const bool has_ele = has_ele_;
  auto ti_d = pmhd->derived_ti;
  auto te_d = pmhd->derived_te;
  eos_table_3t::EosTable3T tbl = pmhd->eos_tbl;
  const Real mev = 1.602176634e-6;                 // erg per MeV
  const Real q_dt  = 3.52*mev;                     // DT alpha
  const Real q_ddn = 0.82*mev;                     // D(d,n)3He: 3He
  const Real q_ddp = 4.03*mev;                     // D(d,p)T: T + p
  const Real q_dhe = 18.3*mev;                     // D(3He,p)4He: 4He 3.6 + p 14.7
  const Real amu = 1.66053907e-24;
  const int isp = burn.deplete ? (nmhd + burn.species_scalar) : -1;
  const Real len3 = p.len_cgs*p.len_cgs*p.len_cgs;
  const Real dt_s = dt*p.time_s;
  const Real e_fac = p.time_s/p.prs_cgs;           // (erg/cc/s) -> code energy/time
  const int ia = alpha_on ? (nmhd + alpha.scalar) : -1;

  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real s_yield = 0.0, s_edep = 0.0, s_ti = 0.0, s_p = 0.0, s_rho = 0.0, s_ndot = 0.0;
  Kokkos::parallel_reduce("hed_burn",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &ly, Real &le, Real &lti, Real &lp, Real &lr,
                Real &ln) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real rho = u0(m,IDN,k,j,i);
    if (!(rho > 0.0)) { return; }
    Real f = 1.0;
    if (p.fuel_scalar >= 0) {
      f = fmin(fmax(u0(m,nmhd+p.fuel_scalar,k,j,i)/rho, 0.0), 1.0);
      if (f <= 0.0) { return; }
    }
    // ion temperature [keV] and gas pressure [code]
    Real ti_kev, pgas;
    if (tab) {
      Real ti = ti_d(m,0,k,j,i);
      ti_kev = 1.0e-3*ti;
      pgas = tbl.PressureEle(rho, te_d(m,0,k,j,i)) + tbl.PressureIon(rho, ti);
    } else {
      Real bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
      Real by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
      Real bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
      Real kin = 0.5*(u0(m,IM1,k,j,i)*u0(m,IM1,k,j,i) + u0(m,IM2,k,j,i)*u0(m,IM2,k,j,i)
                      + u0(m,IM3,k,j,i)*u0(m,IM3,k,j,i))/rho;
      Real eint = u0(m,IEN,k,j,i) - kin - 0.5*(bx*bx + by*by + bz*bz);
      Real eion = has_ele ? (eint - u0(m,nmhd,k,j,i)) : eint;
      ti_kev = p.ideal_t_kev*gm1*fmax(eion, 0.0)/rho;
      pgas = gm1*eint;
    }
    // fuel ion number density [1/cc] and reaction rates [1/cc/s]
    Real n = f*rho*p.rho_cgs/p.mass_per_ion;
    // D-T (x_d(1-x_d) n^2) and both D-D branches (x_d^2 n^2 / 2); T-T is neglected
    Real nd = p.x_d*n, nt = (1.0 - p.x_d)*n;
    Real r_dt = 0.0;
    Real r_ddn = 0.0, r_ddp = 0.0;
    // number of each reaction per cc over the step (depletion: the limited midpoint
    // counts; otherwise rate*dt at the frozen densities)
    Real c_dt = 0.0, c_ddn = 0.0, c_ddp = 0.0, c_dhe = 0.0;
    if (isp < 0) {
      if (nt > 0.0) {
        r_dt = nd*nt*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dt_n, ti_kev,
                                                   p.t_min_kev);
      }
      r_ddn = 0.5*nd*nd*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_n,
                                                      ti_kev, p.t_min_kev);
      r_ddp = 0.5*nd*nd*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_p,
                                                      ti_kev, p.t_min_kev);
    } else {
      // #285: the densities are the evolved species (n_s = u_s rho_cgs / m_u)
      const Real sv_dt = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dt_n,
                                                       ti_kev, p.t_min_kev);
      const Real sv_ddn = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_n,
                                                        ti_kev, p.t_min_kev);
      const Real sv_ddp = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_p,
                                                        ti_kev, p.t_min_kev);
      const Real sv_dhe = p.secondary
          ? bosch_hale::ClampedReactivityRange(bosch_hale::Reaction::dhe3_p, ti_kev,
                fmax(p.t_min_kev, bosch_hale::kTminDHe3KeV), bosch_hale::kTmaxDHe3KeV)
          : 0.0;
      const Real ncv = p.rho_cgs/amu;
      Real n0[3];
      for (int s = 0; s < 3; ++s) { n0[s] = fmax(u0(m,isp+s,k,j,i), 0.0)*ncv; }
      // reaction rates [dt, ddn, ddp, dhe] and species changes [D, T, 3He]
      Real r0[4], d0[3];
      BurnRates(n0, sv_dt, sv_ddn, sv_ddp, sv_dhe, r0);
      r_dt = r0[0]; r_ddn = r0[1]; r_ddp = r0[2];   // start-of-step rates (ndot)
      BurnChange(r0, d0);
      Real nh[3], rh[4], dh[3];
      for (int s = 0; s < 3; ++s) { nh[s] = fmax(n0[s] + 0.5*dt_s*d0[s], 0.0); }
      BurnRates(nh, sv_dt, sv_ddn, sv_ddp, sv_dhe, rh);
      BurnChange(rh, dh);
      // positivity: scale every reaction so that no species goes below zero
      Real lim = 1.0;
      for (int s = 0; s < 3; ++s) {
        if (dh[s]*dt_s < -n0[s]) { lim = fmin(lim, n0[s]/(-dh[s]*dt_s)); }
      }
      c_dt = lim*rh[0]*dt_s; c_ddn = lim*rh[1]*dt_s;
      c_ddp = lim*rh[2]*dt_s; c_dhe = lim*rh[3]*dt_s;
      const Real ucv = amu/p.rho_cgs;   // 1/cc -> code species density
      u0(m,isp+0,k,j,i) -= (c_dt + 2.0*c_ddn + 2.0*c_ddp + c_dhe)*ucv;
      u0(m,isp+1,k,j,i) += (c_ddp - c_dt)*ucv;
      u0(m,isp+2,k,j,i) += (c_ddn - c_dhe)*ucv;
      if (!(c_dt + c_ddn + c_ddp + c_dhe > 0.0)) { return; }
    }
    Real rate_n = r_dt + r_ddn;                       // neutrons / cc / s
    Real pow_c = r_dt*q_dt + r_ddn*q_ddn + r_ddp*q_ddp;
    if (isp < 0 && !(rate_n > 0.0)) { return; }
    Real de = pow_c*e_fac*dt;                       // code energy density
    // alpha-on (#240): the DT alpha energy enters the alpha energy density (transported
    // and deposited by ApplyAlpha); the other charged products deposit locally
    Real de_a = (ia >= 0) ? r_dt*q_dt*e_fac*dt : 0.0;
    if (isp >= 0) {
      // #285: deposit what the limited update actually burned
      de = (c_dt*q_dt + c_ddn*q_ddn + c_ddp*q_ddp + c_dhe*q_dhe)/p.prs_cgs;
      de_a = (ia >= 0) ? c_dt*q_dt/p.prs_cgs : 0.0;
    }
    Real de_loc = de - de_a;
    u0(m,IEN,k,j,i) += de_loc;
    if (p.f_ele > 0.0) { u0(m,nmhd,k,j,i) += p.f_ele*de_loc; }
    if (ia >= 0) { u0(m,ia,k,j,i) += de_a; }

    Real x1min = size.d_view(m).x1min;
    Real x1max = size.d_view(m).x1max;
    Real rm = LeftEdgeX(i  -is, nx1, x1min, x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
    Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                          size.d_view(m).dx3, rm, rp);
    Real ndot = rate_n*vol*len3;                    // neutrons per second in this cell
    Real dn = ndot*dt_s;
    if (isp >= 0) { dn = (c_dt + c_ddn)*vol*len3; }  // #285: the neutrons made
    ly  += dn;
    le  += de*vol;
    lti += dn*ti_kev;
    lp  += dn*pgas;
    lr  += dn*rho;
    ln  += ndot;
  }, Kokkos::Sum<Real>(s_yield), Kokkos::Sum<Real>(s_edep), Kokkos::Sum<Real>(s_ti),
     Kokkos::Sum<Real>(s_p), Kokkos::Sum<Real>(s_rho), Kokkos::Sum<Real>(s_ndot));
  burn_tally.yield_n += s_yield;
  burn_tally.edep    += s_edep;
  burn_tally.w_ti    += s_ti;
  burn_tally.w_p     += s_p;
  burn_tally.w_rho   += s_rho;
  burn_tally.ndot     = s_ndot;
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::NewTimeStep
//! \brief #347 opt-in burn time-step limit.  ApplyBurn freezes T_i (and, with
//!  depletion, the fuel densities in the reactivity products) over a step, so its
//!  first-order split error grows with the fractional heating and burn-up per step.
//!  With <burn> dt_frac > 0 every burning cell limits the next step to
//!    dt <= dt_frac * e_int / q_c          (q_c: charged burn power density)
//!    dt <= dt_frac * n_fuel / |dn_fuel/dt|  (depletion only; n_fuel = n_D + n_T + n_3He)
//!  i.e. no cell gains more than the fraction dt_frac of its internal energy, or burns
//!  more than dt_frac of its fuel ions, in one step.  The energy term is the
//!  energy-release limiter of the FLASH burn unit (FLASH User's Guide v4.x, "Burn Unit",
//!  runtime parameter enucDtFactor: dt <= enucDtFactor e_int/e_nuc, no CFL factor).
//!  e_int (not e_ion) is used because with f_ele > 0 (the 3T default) part of q_c heats
//!  the electrons; for a single-temperature ideal gas e_int = e_ion and the limit
//!  bounds the T_i change per step.  The burn-up term uses the total fuel, so a trace
//!  species (T in D-rich fuel, D with secondary burn) does not set dt; its reaction's
//!  energy is bounded by the first term.  q_c counts all charged products, also the DT
//!  alpha when <alpha> transports it (an upper bound on the local heating; the alpha
//!  deposition itself is an exact exponential and needs no limit).  The rates are the
//!  ones ApplyBurn uses at the start of the step: the evolved species with depletion
//!  (in a cell whose species are all zero, the composition the next InitBurnSpecies will
//!  seed there, so fuel that arrives during a step is limited before its first burn),
//!  else the fuel fraction and d_fraction.  Cells
//!  below t_min_kev or without fuel do not limit.

void HEDSources::NewTimeStep() {
  dtnew = static_cast<Real>(std::numeric_limits<float>::max());
  if (!burn_on || !(burn.dt_frac > 0.0)) { return; }
  const BurnParams p = burn;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmy_pack->nmb_thispack;
  auto *pmhd = pmy_pack->pmhd;
  auto u0 = pmhd->u0;
  auto b0 = pmhd->b0;
  const int nmhd = pmhd->nmhd;
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  const bool has_ele = has_ele_;
  auto ti_d = pmhd->derived_ti;
  const Real mev = 1.602176634e-6;                 // erg per MeV
  const Real q_dt  = 3.52*mev;                     // the charged Q values of ApplyBurn
  const Real q_ddn = 0.82*mev;
  const Real q_ddp = 4.03*mev;
  const Real q_dhe = 18.3*mev;
  const Real amu = 1.66053907e-24;
  const int isp = burn.deplete ? (nmhd + burn.species_scalar) : -1;
  const Real x_t = fmax(1.0 - p.x_d - (p.deplete ? p.x_he3 : 0.0), 0.0);
  const Real x_h = p.deplete ? p.x_he3 : 0.0;
  const Real e_fac = p.time_s/p.prs_cgs;           // (erg/cc/s) -> code energy/time
  const Real big = static_cast<Real>(std::numeric_limits<float>::max());
  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real dtmin = big;
  Kokkos::parallel_reduce("hed_burn_dt",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &ldt) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real rho = u0(m,IDN,k,j,i);
    if (!(rho > 0.0)) { return; }
    Real f = 1.0;
    if (p.fuel_scalar >= 0) {
      f = fmin(fmax(u0(m,nmhd+p.fuel_scalar,k,j,i)/rho, 0.0), 1.0);
      if (f <= 0.0) { return; }
    }
    Real bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    Real by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    Real bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    Real kin = 0.5*(u0(m,IM1,k,j,i)*u0(m,IM1,k,j,i) + u0(m,IM2,k,j,i)*u0(m,IM2,k,j,i)
                    + u0(m,IM3,k,j,i)*u0(m,IM3,k,j,i))/rho;
    Real eint = u0(m,IEN,k,j,i) - kin - 0.5*(bx*bx + by*by + bz*bz);
    Real eion = has_ele ? (eint - u0(m,nmhd,k,j,i)) : eint;
    if (!(eint > 0.0)) { return; }
    Real ti_kev = tab ? 1.0e-3*ti_d(m,0,k,j,i)
                      : p.ideal_t_kev*gm1*fmax(eion, 0.0)/rho;
    const Real sv_dt = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dt_n,
                                                     ti_kev, p.t_min_kev);
    const Real sv_ddn = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_n,
                                                      ti_kev, p.t_min_kev);
    const Real sv_ddp = bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_p,
                                                      ti_kev, p.t_min_kev);
    const Real sv_dhe = (p.deplete && p.secondary)
        ? bosch_hale::ClampedReactivityRange(bosch_hale::Reaction::dhe3_p, ti_kev,
              fmax(p.t_min_kev, bosch_hale::kTminDHe3KeV), bosch_hale::kTmaxDHe3KeV)
        : 0.0;
    Real n0[3];
    // the evolved species; a cell whose three species are all zero (not seeded yet: the
    // first step, or fuel that arrived during this step, #355) is limited with the
    // composition InitBurnSpecies will seed at the start of the next step
    if (isp >= 0 && (u0(m,isp,k,j,i) != 0.0 || u0(m,isp+1,k,j,i) != 0.0 ||
                     u0(m,isp+2,k,j,i) != 0.0)) {
      const Real ncv = p.rho_cgs/amu;
      for (int s = 0; s < 3; ++s) { n0[s] = fmax(u0(m,isp+s,k,j,i), 0.0)*ncv; }
    } else {
      Real n = f*rho*p.rho_cgs/p.mass_per_ion;
      n0[0] = p.x_d*n; n0[1] = x_t*n; n0[2] = x_h*n;
    }
    Real r[4], dn[3];
    BurnRates(n0, sv_dt, sv_ddn, sv_ddp, sv_dhe, r);
    Real qc = (r[0]*q_dt + r[1]*q_ddn + r[2]*q_ddp + r[3]*q_dhe)*e_fac;  // code/time
    Real dtc = big;
    if (qc > 0.0) { dtc = p.dt_frac*eint/qc; }
    if (p.deplete) {
      BurnChange(r, dn);
      const Real nf = n0[0] + n0[1] + n0[2];
      const Real dnf = dn[0] + dn[1] + dn[2];   // < 0: every reaction removes fuel ions
      if (nf > 0.0 && dnf < 0.0) { dtc = fmin(dtc, p.dt_frac*nf/(-dnf*p.time_s)); }
    }
    ldt = fmin(ldt, dtc);
  }, Kokkos::Min<Real>(dtmin));
  dtnew = dtmin;
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::InitBurnSpecies
//! \brief #285: seed the D/T/3He species scalars of every cell whose three species
//!  scalars are all zero (a fresh run: the pgen leaves them 0) from the fuel fraction f
//!  (fuel tracer, or 1), d_fraction and he3_fraction: u_s = rho f x_s m_u/m_ion.  Cells
//!  that already carry species (a restart, or advected fuel) are left alone.  The
//!  primitive copies in w0 (s/rho) are seeded too: the step's first flux evaluation
//!  reads w0, so without them the species would get no flux in stage 1.  Ghost cells
//!  are seeded with the same rule.  #355: seeding runs at every ApplyBurn, so fuel that
//!  arrives later in a cell with zero species (an injected source, a user inflow into a
//!  fuel-free cell) is seeded at the start of the next step.  A cell that burned out
//!  keeps T or 3He from the D-D branches, so it is not re-seeded, unless all three
//!  species undershoot below zero in the same step while the fuel tracer stays positive
//!  (the EOS floors negative scalars to exactly 0): such a cell is re-seeded with the
//!  deck composition.  Species and tracer are advected with the same mass flux, so
//!  this needs a sign error of all three at once.  Fuel that a boundary
//!  condition feeds into a cell that already holds species mixes in unseeded: a user BC
//!  that brings in fuel must set the species of its ghost cells as well.

void HEDSources::InitBurnSpecies() {
  const BurnParams p = burn;
  auto *pmhd = pmy_pack->pmhd;
  auto u0 = pmhd->u0;
  auto w0 = pmhd->w0;
  const int nmhd = pmhd->nmhd;
  const int isp = nmhd + p.species_scalar;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1) ? indcs.nx2 + 2*indcs.ng : 1;
  const int n3 = (indcs.nx3 > 1) ? indcs.nx3 + 2*indcs.ng : 1;
  const Real amu = 1.66053907e-24;
  const Real per_ion = amu/p.mass_per_ion;
  const Real x_t = fmax(1.0 - p.x_d - p.x_he3, 0.0);
  par_for("burn_species_seed", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u0(m,IDN,k,j,i);
    if (!(rho > 0.0)) { return; }
    if (u0(m,isp,k,j,i) != 0.0 || u0(m,isp+1,k,j,i) != 0.0 ||
        u0(m,isp+2,k,j,i) != 0.0) { return; }
    Real f = 1.0;
    if (p.fuel_scalar >= 0) {
      f = fmin(fmax(u0(m,nmhd+p.fuel_scalar,k,j,i)/rho, 0.0), 1.0);
    }
    Real xf = f*per_ion;          // fuel ions per amu
    u0(m,isp+0,k,j,i) = rho*p.x_d*xf;
    u0(m,isp+1,k,j,i) = rho*x_t*xf;
    u0(m,isp+2,k,j,i) = rho*p.x_he3*xf;
    w0(m,isp+0,k,j,i) = p.x_d*xf;
    w0(m,isp+1,k,j,i) = x_t*xf;
    w0(m,isp+2,k,j,i) = p.x_he3*xf;
  });
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::GetRestartTallies / SetRestartTallies
//! \brief #355/#356: the cumulative tallies in restart files (layout in the header).

void HEDSources::GetRestartTallies(Real *t, bool global) const {
  t[0] = edep_preheat;
  t[1] = burn_tally.yield_n;
  t[2] = burn_tally.edep;
  t[3] = burn_tally.w_ti;
  t[4] = burn_tally.w_p;
  t[5] = burn_tally.w_rho;
  t[6] = burn_tally.ndot;
  t[7] = edep_alpha;
  t[8] = eout_alpha;
#if MPI_PARALLEL_ENABLED
  if (global) {
    MPI_Allreduce(MPI_IN_PLACE, t, kNumRestartTallies, MPI_ATHENA_REAL, MPI_SUM,
                  MPI_COMM_WORLD);
  }
#else
  (void) global;   // one rank: its values are the sums
#endif
}

void HEDSources::SetRestartTallies(const Real *t, bool own_sums) {
  const Real w = own_sums ? 1.0 : 0.0;
  edep_preheat       = w*t[0];
  burn_tally.yield_n = w*t[1];
  burn_tally.edep    = w*t[2];
  burn_tally.w_ti    = w*t[3];
  burn_tally.w_p     = w*t[4];
  burn_tally.w_rho   = w*t[5];
  burn_tally.ndot    = w*t[6];
  edep_alpha         = w*t[7];
  eout_alpha         = w*t[8];
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::AppendBurnHistory
//! \brief Append the burn history columns after pdata->nhist (#239):
//!   yield_n   cumulative neutron yield     (full turn: x 2 pi/dphi when cylindrical)
//!   ndot      neutron production rate [1/s]     (same scaling)
//!   edep_tn   cumulative charged-product energy deposited [code energy, same scaling]
//!   bw_Ti     burn-weighted ion temperature [keV]  (Ellison Eq. 24, neutron-weighted)
//!   bw_p      burn-weighted gas pressure [code]
//!   bw_rho    burn-weighted density [code]
//!  and with <alpha> on (#240):
//!   E_alpha   alpha energy still in flight, sum E_a dV  (full turn)
//!   edep_a    cumulative alpha energy deposited into the plasma (full turn)
//!   eout_a    #349, only with <alpha> boundary = outflow: cumulative alpha energy that
//!             left through the open walls (full turn), so that with outflow
//!             E_alpha + edep_a + eout_a still closes on the alpha energy made
//!  The tallies are reduced over ranks HERE (MPI_Allreduce: the averages are nonlinear)
//!  and written on rank 0 only, so history.cpp's cross-rank SUM leaves them exact.
//!  Collective: every rank must call it.

void HEDSources::AppendBurnHistory(HistoryData *pdata) {
  Real loc[6] = {burn_tally.yield_n, burn_tally.ndot, burn_tally.edep,
                 burn_tally.w_ti, burn_tally.w_p, burn_tally.w_rho};
  Real glb[6];
  for (int n = 0; n < 6; ++n) { glb[n] = loc[n]; }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(loc, glb, 6, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
  Real scale = 1.0;
  if (pmy_pack->pcoord->coord_system == CoordSystem::cylindrical) {
    Real dphi = pmy_pack->pmesh->mesh_size.x2max - pmy_pack->pmesh->mesh_size.x2min;
    scale = (dphi > 0.0) ? 2.0*M_PI/dphi : 1.0;
  }
  Real w = glb[0];
  int n0 = pdata->AppendColumns(6, "burn");
  pdata->label[n0+0] = "yield_n";
  pdata->label[n0+1] = "ndot";
  pdata->label[n0+2] = "edep_tn";
  pdata->label[n0+3] = "bw_Ti";
  pdata->label[n0+4] = "bw_p";
  pdata->label[n0+5] = "bw_rho";
  bool root = (global_variable::my_rank == 0);
  pdata->hdata[n0+0] = root ? scale*glb[0] : 0.0;
  pdata->hdata[n0+1] = root ? scale*glb[1] : 0.0;
  pdata->hdata[n0+2] = root ? scale*glb[2] : 0.0;
  pdata->hdata[n0+3] = (root && w > 0.0) ? glb[3]/w : 0.0;
  pdata->hdata[n0+4] = (root && w > 0.0) ? glb[4]/w : 0.0;
  pdata->hdata[n0+5] = (root && w > 0.0) ? glb[5]/w : 0.0;
  if (alpha_on) {
    // alpha energy still in flight (sum E_a dV) and deposited so far, full turn
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
    const int ks = indcs.ks, ke = indcs.ke, nx1 = indcs.nx1;
    auto u0 = pmy_pack->pmhd->u0;
    auto &size = pmy_pack->pmb->mb_size;
    auto csys = pmy_pack->pcoord->coord_system;
    const int ia = pmy_pack->pmhd->nmhd + alpha.scalar;
    const int nmb1 = pmy_pack->nmb_thispack - 1;
    Real ea = 0.0;
    Kokkos::parallel_reduce("hed_alpha_hist",
      Kokkos::MDRangePolicy<Kokkos::Rank<4>>({0,ks,js,is},{nmb1+1,ke+1,je+1,ie+1}),
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i, Real &l) {
        Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
        l += u0(m,ia,k,j,i)*CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                       size.d_view(m).dx3, rm, rp);
      }, Kokkos::Sum<Real>(ea));
    Real glba[3] = {ea, edep_alpha, eout_alpha};
#if MPI_PARALLEL_ENABLED
    Real loca[3] = {ea, edep_alpha, eout_alpha};
    MPI_Allreduce(loca, glba, 3, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
#endif
    int na = pdata->AppendColumns(2, "alpha");
    pdata->label[na+0] = "E_alpha";
    pdata->label[na+1] = "edep_a";
    pdata->hdata[na+0] = root ? scale*glba[0] : 0.0;
    pdata->hdata[na+1] = root ? scale*glba[1] : 0.0;
    // #349: the outflow wall tally (insulated walls keep the old column layout)
    if (alpha_outflow_) {
      int ne = pdata->AppendColumns(1, "alpha outflow");
      pdata->label[ne] = "eout_a";
      pdata->hdata[ne] = root ? scale*glba[2] : 0.0;
    }
  }
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) { pdata->hdata[n] = 0.0; }
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::AlphaCoefficients
//! \brief Cell-centred alpha ENERGY-deposition time tau_E and diffusion coefficient D
//!  (code units) from the pre-step background, on the ACTIVE cells; D then gets
//!  consistent ghost values from the operator's own exchange (so both sides of a block
//!  face use the same face D).  With tau_model = spitzer the momentum slowing-down time
//!  of a fast alpha (Z_a = 2) on the electrons of a hydrogenic plasma
//!  (n_e = n_ion = rho/m_fuel) is, in cgs,
//!      tau_s = 3 m_a (k T_e)^(3/2) / (4 sqrt(2 pi) sqrt(m_e) n_e Z_a^2 e^4 ln Lambda)
//!  (Stix 1972; NRL formulary fast-ion limit).  Its ENERGY loss rate is 2/tau_s
//!  (dE/dt = -2E/tau_s; the ion-drag term (E_c/E)^1.5 is neglected), so tau_E =
//!  tau_s/2.  The slowing-down range is v_a tau_s; D = v_a^2 tau_s/3, with the mean
//!  free path v_a tau_s capped at <alpha> mfp_max (default: the largest mesh extent).

void HEDSources::AlphaCoefficients() {
  const AlphaParams a = alpha;
  const BurnParams p = burn;
  auto *pmhd = pmy_pack->pmhd;
  auto u0 = pmhd->u0;
  auto b0 = pmhd->b0;
  const int nmhd = pmhd->nmhd;
  const bool tab = pmhd->peos->eos_data.is_tabulated;
  const bool has_ele = has_ele_;
  const Real gm1 = pmhd->peos->eos_data.gamma - 1.0;
  auto te_d = pmhd->derived_te;
  auto dcoef = alpha_d_;
  auto tau = alpha_tau_;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;
  // cgs constants
  const Real m_a = 6.6446573e-24, m_e = 9.1093837e-28, e_c = 4.80320471e-10;
  const Real kev = 1.602176634e-9;
  const Real cfac = 3.0*m_a/(4.0*std::sqrt(2.0*M_PI)*std::sqrt(m_e)*4.0*e_c*e_c*e_c*e_c
                             *a.lnlam);
  par_for("alpha_coef", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u0(m,IDN,k,j,i);
    Real t_s = a.tau_cap;                 // momentum slowing-down time [code]
    Real t_e = a.tau;                     // energy deposition time [code] (constant)
    if (a.tau_spitzer) {
      Real te_kev = 0.0;
      if (tab) {
        te_kev = 1.0e-3*te_d(m,0,k,j,i);
      } else if (rho > 0.0) {
        Real eint;
        if (has_ele) {
          eint = u0(m,nmhd,k,j,i);
        } else {
          Real bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
          Real by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
          Real bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
          Real kin = 0.5*(u0(m,IM1,k,j,i)*u0(m,IM1,k,j,i)
                          + u0(m,IM2,k,j,i)*u0(m,IM2,k,j,i)
                          + u0(m,IM3,k,j,i)*u0(m,IM3,k,j,i))/rho;
          eint = u0(m,IEN,k,j,i) - kin - 0.5*(bx*bx + by*by + bz*bz);
        }
        te_kev = p.ideal_t_kev*gm1*fmax(eint, 0.0)/rho;
      }
      Real ne = fmax(rho, 0.0)*p.rho_cgs/p.mass_per_ion;
      Real kt = te_kev*kev;
      if (ne > 0.0) { t_s = cfac*kt*Kokkos::sqrt(kt)/ne/p.time_s; }
      t_s = fmin(fmax(t_s, a.tau_floor), a.tau_cap);
      t_e = 0.5*t_s;
    } else {
      t_s = 2.0*t_e;
    }
    tau(m,0,k,j,i) = fmax(t_e, 1.0e-300);
    Real d = 0.0;
    if (a.d_model == 0) {
      d = a.diff;
    } else if (a.d_model == 1 && rho > 0.0) {
      Real mfp = fmin(a.v_alpha*t_s, a.mfp_max);
      d = a.v_alpha*mfp/3.0;
    }
    dcoef(m,0,k,j,i) = d;
  });
  if (palpha_op_ != nullptr) { palpha_op_->SyncCoefficient(dcoef); }
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::AlphaIntegral
//! \brief #293: rank-local volume integral of component 0 of a one-variable work array
//!  over the active cells (code energy).

Real HEDSources::AlphaIntegral(const DvceArray5D<Real> &e) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb = pmy_pack->nmb_thispack;
  auto &size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real sum = 0.0;
  Kokkos::parallel_reduce("hed_alpha_int",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &ls) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    ls += e(m,0,k,j,i)*CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                                  size.d_view(m).dx3, rm, rp);
  }, Kokkos::Sum<Real>(sum));
  return sum;
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::ApplyAlpha
//! \brief Advance the alpha energy over dt: (1) diffusion by the RKL2 operator (D
//!  frozen);
//!  (2) exact exponential deposition E_a -> E_a exp(-dt/tau), the released energy going
//!  to the plasma (IEN; f_ele of it also to e_ele).  Both steps are exact or
//!  conservative, so sum(IEN + E_a) dV is unchanged to round-off (insulated box); with
//!  outflow walls (#293) it drops by the energy that left, tallied in eout_alpha.

void HEDSources::ApplyAlpha(Real dt, const parabolic::ParabolicIntegrator &integ) {
  auto *pmhd = pmy_pack->pmhd;
  if (palpha_op_ != nullptr) {
    // diffuse a dedicated one-variable copy of E_a, so the RKL2 recursion never touches
    // (and never perturbs) the other conserved components
    auto u0 = pmhd->u0;
    auto ea = alpha_e_;
    const int iac = pmhd->nmhd + alpha.scalar;
    const int nmb1 = pmy_pack->nmb_thispack - 1;
    const int n3 = ea.extent_int(2), n2 = ea.extent_int(3), n1 = ea.extent_int(4);
    par_for("alpha_copy_in", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      ea(m,0,k,j,i) = u0(m,iac,k,j,i);
    });
    // #293: with outflow walls the diffusion step is not conservative: tally what
    // leaves as the drop of the active-cell integral of E_a over the step
    const Real ea_before = alpha_outflow_ ? AlphaIntegral(ea) : 0.0;
    parabolic::OperatorSplitStep(integ, *palpha_op_, ea, dt);
    if (alpha_outflow_) { eout_alpha += ea_before - AlphaIntegral(ea); }
    auto &ind = pmy_pack->pmesh->mb_indcs;
    par_for("alpha_copy_out", DevExeSpace(), 0, nmb1, ind.ks, ind.ke, ind.js, ind.je,
            ind.is, ind.ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      u0(m,iac,k,j,i) = ea(m,0,k,j,i);
    });
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb = pmy_pack->nmb_thispack;
  auto &size = pmy_pack->pmb->mb_size;
  auto csys = pmy_pack->pcoord->coord_system;
  auto u0 = pmhd->u0;
  auto tau = alpha_tau_;
  const int nmhd = pmhd->nmhd;
  const int ia = nmhd + alpha.scalar;
  const Real fe = alpha.f_ele;
  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;
  Real s_dep = 0.0;
  Kokkos::parallel_reduce("hed_alpha_dep",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &ld) {
    int m = idx/nkji;
    int kji = idx - m*nkji;
    int k = kji/nji;
    int ji = kji - k*nji;
    int j = ji/ni;
    int i = (ji - j*ni) + is;
    j += js;
    k += ks;
    Real ea = u0(m,ia,k,j,i);
    if (!(ea > 0.0)) { return; }
    Real de = ea*(-Kokkos::expm1(-dt/tau(m,0,k,j,i)));
    u0(m,ia,k,j,i) = ea - de;
    u0(m,IEN,k,j,i) += de;
    if (fe > 0.0) { u0(m,nmhd,k,j,i) += fe*de; }
    Real rm = LeftEdgeX(i  -is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    ld += de*CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                        size.d_view(m).dx3, rm, rp);
  }, Kokkos::Sum<Real>(s_dep));
  edep_alpha += s_dep;
}

}  // namespace hed
