//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_sources.cpp
//! \brief Implements hed::HEDSources: the gated, operator-split HED energy sources for
//!  the MagLIF benchmarks B5/B6 (see hed_sources.hpp).

#include <cmath>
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
#include "srcterms/hed_sources.hpp"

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
  return pin->DoesBlockExist("preheat");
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
    HedFatal(__LINE__, "HED sources (<preheat>) need a pure <mhd> run: with <hydro>, "
                       "<radiation>, <adm> or <z4c> the MHD task list is not assembled");
  }
  // The 3T electron channel (scalar 0 = e_ele, ADR-0002) exists for the tabulated 3T EOS
  // and for the ideal-gas 3T track (<mhd> ele_pdv); otherwise scalar 0 is an ordinary
  // passive scalar and must not receive energy.
  const bool has_ele = tab || pmhd->ele_pdv;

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
}

//----------------------------------------------------------------------------------------
//! \fn HEDSources::Apply

void HEDSources::Apply(Real t, Real dt) {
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

}  // namespace hed
