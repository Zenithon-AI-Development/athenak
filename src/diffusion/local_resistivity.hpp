#ifndef DIFFUSION_LOCAL_RESISTIVITY_HPP_
#define DIFFUSION_LOCAL_RESISTIVITY_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file local_resistivity.hpp
//! \brief Per-cell magnetic diffusivity eta(rho,Te) refresh for the resb operator (#207).
//!
//! Before #207 the resb operator's `eta_resb` field was filled with ONE number: the
//! placeholder `resb_eta`, or (operators_si_calibrate) the Spitzer value at the fixed
//! reference node si_calib_te_ev = 100 eV.  Every cell -- solid liner, corona, vacuum
//! fill -- then diffused field at the same rate.  This refresh replaces the constant
//! with a LOCAL value, one cell at a time, through the already-built variable-
//! resistivity module (variable_resistivity.hpp, ADR-0003):
//!
//!   rho   = u0(IDN)                        [code units]
//!   Te    = eos.Te(rho, e_ele/rho)         [eV] -- the same tabulated_3t closure
//!           ConsToPrim2T inverts (the #183 / #204 precedent)
//!   Z     = fixed zbar, or max(eos.Zbar(rho,Te), zbar_min)   (the IONMIX Zbar is ~0
//!           below ~1 eV, so the floor is the cold valence ionization)
//!   eta   = Spitzer eta_par(n_e, Te, Z, lnL) with the Lee-More dense-matter bridge
//!           (solid Bloch-Grueneisen branch + minimum-mean-free-path saturation) and the
//!           vacuum floor, as a magnetic diffusivity eta/mu0 in code units.
//!
//! The refresh covers GHOST cells too, because the face mean reads eta one cell into the
//! ghost region; the internal-face ghosts are then replaced by the neighbours' active
//! values through a ghost exchange (see RefreshResbEtaField), so both blocks sharing a
//! face compute the same face eta even when u0's ghosts lag by one operator.  A cell
//! with rho <= 0, or a non-finite/negative result, takes the vacuum value (eta_vac, or
//! NaN when the vacuum floor is disabled, so a corrupt state fails loudly).  The state,
//! hence eta, is FROZEN across an RKL2
//! super-step like the rest of the operator-split background, so the caller refreshes
//! once per super-step (per Strang half), never per substage.  Because the refresh runs
//! before EVERY read, eta is always rebuilt from the current (post-regrid) u0, so it
//! needs no AMR regrid packing (#266).

#include <limits>
#include "athena.hpp"
#include "eos/eos_table_3t.hpp"
#include "diffusion/variable_resistivity.hpp"

namespace resistivity {

//----------------------------------------------------------------------------------------
//! \struct LocalEtaParams
//! \brief The variable-resistivity parameters plus the per-cell ionization choice.
struct LocalEtaParams {
  VarResistivityParams var;   // conversions, lnL, Lee-More bridge, vacuum floor
  Real zbar_fixed = -1.0;     // > 0 => fixed Z everywhere; else Z from the EOS table
  Real zbar_min   = 1.0;      // floor on the table Zbar (cold valence ionization)
};

//----------------------------------------------------------------------------------------
//! \fn Real LocalMagneticDiffusivity
//! \brief The code-unit magnetic diffusivity at one cell's (rho, Te[eV]) with ionization
//!  Z.  Isotropic (eta_par): the same component the SI-calibrated constant used.
KOKKOS_INLINE_FUNCTION
Real LocalMagneticDiffusivity(const LocalEtaParams &lp, Real rho, Real te, Real z) {
  VarResistivityParams p = lp.var;
  p.zbar = z;
  p.anisotropic = false;
  Real eta_par, eta_perp;
  SpitzerMagneticDiffusivity(p, rho, te, 0.0, eta_par, eta_perp);
  return eta_par;
}

//----------------------------------------------------------------------------------------
//! \fn void RefreshResbEtaField
//! \brief Fill the per-cell diffusivity eta_cell(m,0,k,j,i) from the live conserved
//!  state u0 (density IDN + the electron-energy scalar at `eele_idx`) for the first
//!  `nmb` MeshBlocks (the active ones), over the full ghost-inclusive cell extent.  The
//!  caller then overwrites the INTERNAL block-face ghosts with the neighbours' active
//!  values (MHD::RefreshResbEtaLocal), because u0's ghosts can lag its active cells by
//!  one operator (e.g. the resb heat deposit or the last conduction substage only touch
//!  active cells); physical-boundary ghosts keep the value computed here from u0's
//!  boundary-condition ghosts.
inline void RefreshResbEtaField(const DvceArray5D<Real> &u0, const int eele_idx,
    const eos_table_3t::EosTable3T &eos, const LocalEtaParams &lp, const int nmb,
    DvceArray4D<Real> &eta_cell) {
  const int nmb1 = nmb - 1;
  const int n3 = eta_cell.extent_int(1);
  const int n2 = eta_cell.extent_int(2);
  const int n1 = eta_cell.extent_int(3);
  // vacuum / invalid state: the vacuum-floor eta when that floor is on; otherwise NaN,
  // so a corrupt state fails loudly (NaN propagates through ResbFaceEta into B_phi)
  // instead of silently becoming a perfect conductor (eta = 0).
  const Real eta_vac = (lp.var.rho_floor > 0.0) ? lp.var.eta_vac
                                                : std::numeric_limits<Real>::quiet_NaN();
  par_for("resb_eta_refresh", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = u0(m, IDN, k, j, i);
    Real eta = eta_vac;
    if (rho > 0.0) {
      Real te = eos.Te(rho, u0(m, eele_idx, k, j, i)/rho);
      Real z = (lp.zbar_fixed > 0.0) ? lp.zbar_fixed
                                     : Kokkos::fmax(eos.Zbar(rho, te), lp.zbar_min);
      Real e = LocalMagneticDiffusivity(lp, rho, te, z);
      if (e >= 0.0 && Kokkos::isfinite(e)) { eta = e; }   // catches NaN / inf
    }
    eta_cell(m, k, j, i) = eta;
  });
}

}  // namespace resistivity

#endif  // DIFFUSION_LOCAL_RESISTIVITY_HPP_
