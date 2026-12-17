#ifndef RADIATION_FLD_LOCAL_MULTIGROUP_OPACITY_HPP_
#define RADIATION_FLD_LOCAL_MULTIGROUP_OPACITY_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file local_multigroup_opacity.hpp
//! \brief Per-cell PER-GROUP extinction refresh chi_g(rho,Te) for the multigroup FLD
//! operator (#217, the multigroup analog of the grey #204 refresh).
//!
//! The frozen path evaluates chi_g = rho_bg*kappa_R,g(rho_bg, te_bg) ONCE at a uniform
//! deck background and applies it to every cell, so a tenuous MagLIF gap is treated at
//! the background (liner-like) opacity.  This refresh replaces it per cell and per group:
//!
//!   rho     = u0(IDN)                         [code units]
//!   Te      = eos.Te(rho, e_ele/rho)          [eV] -- the same tabulated_3t closure
//!             ConsToPrim2T inverts (#183/#204)
//!   kappa_g = opac.RosselandTransport(g, rho*dens_cgs, Te)   [cm^2/g]
//!   chi_g   = kappa_g * rho_cgs * L           [1/code-length] (OpacityCodeFromCgs)
//!
//! With <units> all 1 (the pre-#217 multigroup convention, where the table's g/cc and
//! 1/cm ARE the code units) a uniform state reproduces the frozen InitChi value exactly.
//! The refresh covers GHOST cells (the flux kernels read the face-harmonic chi one cell
//! into the ghost region) and floors chi_g at `chi_floor` (> 0), guarding the operator's
//! 1/chi and catching non-finite lookups; rho <= 0 floors directly.  The state, hence
//! chi_g, is FROZEN over an RKL2 super-step, so the caller refreshes once per super-step
//! (per Strang half), never per substage -- and therefore always from the current
//! (post-regrid) u0, so the field needs no AMR regrid packing.

#include "athena.hpp"
#include "eos/eos_table_3t.hpp"
#include "opacity/multigroup_opacity.hpp"
#include "diffusion/operator_si_calibration.hpp"

namespace radiationfld {

//----------------------------------------------------------------------------------------
//! \fn void RefreshMultigroupChiField
//! \brief Fill the erad_mg-shaped field chi_cell(m,g,k,j,i) (var extent == ngroups) from
//! the live conserved state u0 (density IDN + the electron-energy scalar at `eele_idx`)
//! for the first `nmb` (active) MeshBlocks, over the full ghost-inclusive extent.  The
//! production caller (MHD::RefreshMgfldLocalChi) then replaces the internal-face ghosts
//! by the neighbours' active values (ghost exchange), because u0's ghosts can lag its
//! active cells by one operator; physical-boundary ghosts keep the value set here.
inline void RefreshMultigroupChiField(const DvceArray5D<Real> &u0, const int eele_idx,
    const eos_table_3t::EosTable3T &eos, const opacity::MultigroupOpacity &opac,
    const Real dens_to_cgs, const Real length_cgs, const Real chi_floor, const int nmb,
    DvceArray5D<Real> &chi_cell) {
  const int nmb1 = nmb - 1;
  const int ng1 = chi_cell.extent_int(1) - 1;
  const int n3 = chi_cell.extent_int(2);
  const int n2 = chi_cell.extent_int(3);
  const int n1 = chi_cell.extent_int(4);
  par_for("fld_mg_chi_refresh", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u0(m, IDN, k, j, i);
    if (!(rho > 0.0)) {
      for (int g = 0; g <= ng1; ++g) { chi_cell(m, g, k, j, i) = chi_floor; }
      return;
    }
    Real te = eos.Te(rho, u0(m, eele_idx, k, j, i)/rho);   // one inversion per cell
    Real rho_cgs = rho*dens_to_cgs;
    for (int g = 0; g <= ng1; ++g) {
      Real kap = opac.RosselandTransport(g, rho_cgs, te);
      Real chi = op_si_calib::OpacityCodeFromCgs(kap, rho_cgs, length_cgs);
      chi_cell(m, g, k, j, i) = (chi > chi_floor) ? chi : chi_floor;  // catches NaN
    }
  });
}

}  // namespace radiationfld

#endif  // RADIATION_FLD_LOCAL_MULTIGROUP_OPACITY_HPP_
