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
#include <cstdlib>
#include <iostream>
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
  return pin->DoesBlockExist("preheat") || pin->DoesBlockExist("burn");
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
    // mean fuel ion mass [g]: D 2.01410 u, T 3.01605 u
    const Real amu = 1.66053907e-24;
    const Real m_fuel = (burn.x_d*2.01410 + (1.0 - burn.x_d)*3.01605)*amu;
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
    burn.f_ele = pin->GetOrAddReal("burn", "f_ele", has_ele ? 1.0 : 0.0);
    if (burn.f_ele < 0.0 || burn.f_ele > 1.0) {
      HedFatal(__LINE__, "<burn> f_ele must lie in [0, 1]");
    }
    if (burn.f_ele > 0.0 && (!has_ele || pmhd->nscalars < 1)) {
      HedFatal(__LINE__, "<burn> f_ele > 0 needs the electron channel (eos="
                         "tabulated_3t or <mhd> ele_pdv=true, nscalars >= 1)");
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
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::Apply

void HEDSources::Apply(Real t, Real dt) {
  // burn first among the HED sources.  On the tabulated path T_i and p come from the
  // temperatures cached by the last ConsToPrim (start of step); on the ideal path from
  // the live u0, which operator-split tasks earlier in before_timeintegrator (Strang
  // half, FLD, conduction) may already have updated.  Either way T_i is frozen over the
  // step: a first-order (Lie) error, the same order as the splitting itself.
  if (burn_on) { ApplyBurn(dt); }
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
  const Real len3 = p.len_cgs*p.len_cgs*p.len_cgs;
  const Real dt_s = dt*p.time_s;
  const Real e_fac = p.time_s/p.prs_cgs;           // (erg/cc/s) -> code energy/time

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
    if (nt > 0.0) {
      r_dt = nd*nt*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dt_n, ti_kev,
                                                 p.t_min_kev);
    }
    Real r_ddn = 0.5*nd*nd*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_n,
                                                         ti_kev, p.t_min_kev);
    Real r_ddp = 0.5*nd*nd*bosch_hale::ClampedReactivity(bosch_hale::Reaction::dd_p,
                                                         ti_kev, p.t_min_kev);
    Real rate_n = r_dt + r_ddn;                       // neutrons / cc / s
    Real pow_c = r_dt*q_dt + r_ddn*q_ddn + r_ddp*q_ddp;
    if (!(rate_n > 0.0)) { return; }
    Real de = pow_c*e_fac*dt;                       // code energy density
    u0(m,IEN,k,j,i) += de;
    if (p.f_ele > 0.0) { u0(m,nmhd,k,j,i) += p.f_ele*de; }

    Real x1min = size.d_view(m).x1min;
    Real x1max = size.d_view(m).x1max;
    Real rm = LeftEdgeX(i  -is, nx1, x1min, x1max);
    Real rp = LeftEdgeX(i+1-is, nx1, x1min, x1max);
    Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                          size.d_view(m).dx3, rm, rp);
    Real ndot = rate_n*vol*len3;                    // neutrons per second in this cell
    Real dn = ndot*dt_s;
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
//! \fn HEDSources::AppendBurnHistory
//! \brief Append the burn history columns after pdata->nhist (#239):
//!   yield_n   cumulative neutron yield     (full turn: x 2 pi/dphi when cylindrical)
//!   ndot      neutron production rate [1/s]     (same scaling)
//!   edep_tn   cumulative charged-product energy deposited [code energy, same scaling]
//!   bw_Ti     burn-weighted ion temperature [keV]  (Ellison Eq. 24, neutron-weighted)
//!   bw_p      burn-weighted gas pressure [code]
//!   bw_rho    burn-weighted density [code]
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
  int n0 = pdata->nhist;
  if (n0 + 6 > NHISTORY_VARIABLES) {
    HedFatal(__LINE__, "burn history: too many history columns (NHISTORY_VARIABLES)");
  }
  pdata->nhist = n0 + 6;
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
  for (int n=pdata->nhist; n<NHISTORY_VARIABLES; ++n) { pdata->hdata[n] = 0.0; }
}

}  // namespace hed
