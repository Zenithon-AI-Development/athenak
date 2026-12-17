#ifndef DIFFUSION_VARIABLE_RESISTIVITY_HPP_
#define DIFFUSION_VARIABLE_RESISTIVITY_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file variable_resistivity.hpp
//! \brief Device-inline Spitzer/Braginskii variable magnetic diffusivity eta(rho,T_e)
//!  for the Ohmic resistive operator (ADR-0003).  Wraps the SIM-61 transport-coefficient
//!  module (braginskii_transport.hpp): converts a cell's code-unit (rho, temperature,
//!  |B|) to SI, evaluates the Braginskii electrical resistivity eta_par/eta_perp [Ohm m],
//!  converts to the magnetic diffusivity eta/mu0 [m^2/s] (the form the induction-equation
//!  resistive operator uses: E_resistive = eta J, d_t B = eta grad^2 B), and back to code
//!  units, then applies the vacuum-resistivity floor (large eta below a density
//!  threshold) to suppress unphysical vacuum currents.
//!
//!  The conversion factors are supplied as plain linear scales (code -> SI for the
//!  inputs, SI -> code for the output diffusivity) so this module is decoupled from the
//!  global <units> block, mirroring the anisotropic-conduction operator (SIM-78 / #18).

#include "athena.hpp"
#include "braginskii_transport.hpp"

namespace resistivity {

//----------------------------------------------------------------------------------------
//! \struct VarResistivityParams
//! \brief Linear code<->SI conversions + plasma parameters for the Braginskii/Spitzer
//!  magnetic diffusivity, plus the vacuum-resistivity floor.  Trivially copyable so it
//!  can be captured by value into a Kokkos par_for.
struct VarResistivityParams {
  Real dens_si = 1.0;     // code mass density -> SI [kg m^-3]
  Real temp_si = 1.0;     // code temperature  -> SI [K]
  Real bmag_si = 1.0;     // code |B|          -> SI [Tesla]
  Real eta_si  = 1.0;     // SI magnetic diffusivity [m^2 s^-1] -> code units
  Real zbar    = 1.0;     // mean ionization Z
  Real m_i     = braginskii::kProtonMass;  // ion mass [kg]
  Real ln_lambda = 0.0;   // Coulomb log; <= 0 => use NRL CoulombLog(n_e,T_e,Z)
  bool anisotropic = false;  // include omega_ce*tau_e magnetization (use eta_perp)
  Real rho_floor = -1.0;  // vacuum density threshold (code); < 0 disables the floor
  Real eta_vac   = 0.0;   // vacuum magnetic diffusivity (code) assigned below rho_floor
  // ---- dense / cold-matter bridge (#207).  All default OFF => the plain Spitzer path,
  // byte-identical for existing callers (Resistivity::ComputeEta, the unit test). ----
  Real ln_lambda_min = 0.0;  // floor on ln(Lambda) (> 0 enables; Lee & More use 2)
  bool lee_more = false;     // minimum-mean-free-path saturation of tau_e (Lee-More)
  Real t_melt_k  = -1.0;     // melt temperature [K]; > 0 enables the solid branch
  Real eta_melt_si = 0.0;    // solid resistivity AT the melt temperature [Ohm m]
  bool alpha0_z = false;     // #277: alpha0(Z) for the Spitzer eta_par (else Z=1)
  bool perp_z = false;       // #311: Z-dependent perpendicular fit for eta_perp (needs
                             //   anisotropic AND alpha0_z: its x->0 limit is
                             //   Alpha0Electron(Z), the opt-in parallel value)
};

//----------------------------------------------------------------------------------------
//! \fn Real LeeMoreMinCollisionTime
//! \brief Lee & More (1984) minimum electron collision time tau_min = R0 / v_e [s]: the
//!  electron mean free path cannot drop below the interionic spacing (the ion-sphere
//!  radius R0 = (3/(4 pi n_i))^(1/3)).  The electron speed combines thermal and Fermi
//!  motion, v_e = sqrt(3 k_B T_e/m_e + v_F^2), v_F = (hbar/m_e)(3 pi^2 n_e)^(1/3), so the
//!  bound holds in both the hot and the degenerate (metallic) limit.  Inputs SI:
//!  n_i, n_e [m^-3], T_e [K].
KOKKOS_INLINE_FUNCTION
Real LeeMoreMinCollisionTime(Real n_i, Real n_e, Real T_e) {
  constexpr Real kHbar = 1.054571817e-34;   // J s
  const Real pi = braginskii::kPi;
  Real r0  = Kokkos::cbrt(3.0/(4.0*pi*n_i));
  Real v_f = (kHbar/braginskii::kElectronMass)*Kokkos::cbrt(3.0*pi*pi*n_e);
  Real v_e = Kokkos::sqrt(3.0*braginskii::kBoltzmann*T_e/braginskii::kElectronMass
                          + v_f*v_f);
  return r0/v_e;
}

//----------------------------------------------------------------------------------------
//! \fn void SpitzerMagneticDiffusivity
//! \brief Fill the parallel and perpendicular magnetic diffusivities (CODE units) from a
//!  cell's code-unit (rho, temperature, |B|).  In the unmagnetized limit (|B| -> 0, or
//!  anisotropic == false) eta_perp == eta_par == the Spitzer parallel value.  The
//!  vacuum-resistivity floor overrides BOTH components below rho_floor.
KOKKOS_INLINE_FUNCTION
void SpitzerMagneticDiffusivity(const VarResistivityParams &p, Real rho_code,
                                Real temp_code, Real bmag_code,
                                Real &eta_par_code, Real &eta_perp_code) {
  Real n_i  = (rho_code * p.dens_si) / p.m_i;   // ion number density [m^-3]
  Real n_e  = p.zbar * n_i;                      // electron number density [m^-3]
  Real T_e  = temp_code * p.temp_si;             // electron temperature [K]
  Real B_si = bmag_code * p.bmag_si;             // field magnitude [Tesla]

  Real lnL = (p.ln_lambda > 0.0) ? p.ln_lambda
                                  : braginskii::CoulombLog(n_e, T_e, p.zbar);
  if (p.ln_lambda_min > 0.0) { lnL = Kokkos::fmax(lnL, p.ln_lambda_min); }
  Real tau_e = braginskii::ElectronCollisionTime(n_e, T_e, p.zbar, lnL);

  // #207 dense/cold-matter bridge (Lee & More 1984).  Raw Spitzer diverges as T_e -> 0
  // (eta ~ T^-3/2), so a cold dense liner would be ~1e3 x MORE resistive than a hot
  // corona -- the opposite of a metal.  (i) Solid branch, T_e < T_melt: Bloch-Grueneisen
  // linear-in-T metallic resistivity eta_par = eta_melt*T_e/T_melt, expressed as the
  // collision time that yields it (so the magnetized eta_perp below stays consistent).
  // (ii) Saturation: tau_e >= tau_min = R0/v_e (mean free path >= interionic spacing),
  // which caps eta in warm dense matter at ~1e-6 Ohm m for Al near solid density.
  if (p.t_melt_k > 0.0 && T_e < p.t_melt_k && p.eta_melt_si > 0.0) {
    Real eta_solid = p.eta_melt_si*(T_e/p.t_melt_k);
    const Real a0 = p.alpha0_z ? braginskii::Alpha0Electron(p.zbar)
                               : braginskii::kAlpha0e;
    tau_e = a0*braginskii::kElectronMass
            /(n_e*SQR(braginskii::kElementaryCharge)*eta_solid);
  }
  // #277: alpha0(Z) is the Braginskii (Lorentz-gas) coefficient, so it applies to the
  // collisional Spitzer branch and to the solid branch (where it cancels, see above).
  // When the Lee-More saturation binds, the Z=1 coefficient of #207 is kept: Lee & More
  // use a degeneracy-dependent A(mu) there, not Braginskii's alpha0(Z).
  bool use_alpha0_z = p.alpha0_z;
  if (p.lee_more) {
    const Real tau_min = LeeMoreMinCollisionTime(n_i, n_e, T_e);
    if (tau_min > tau_e) { use_alpha0_z = false; }
    tau_e = Kokkos::fmax(tau_e, tau_min);
  }

  Real eta_par_si  = use_alpha0_z                                        // Ohm m
                     ? braginskii::ResistivityParElectronZ(n_e, tau_e, p.zbar)
                     : braginskii::ResistivityParElectron(n_e, tau_e);
  Real eta_perp_si = eta_par_si;
  if (p.anisotropic) {
    Real x_e = braginskii::ElectronGyroFrequency(B_si) * tau_e;        // omega_ce*tau_e
    // #311: the Z fit only together with the Z parallel coefficient (its x->0 limit is
    // Alpha0Electron(Z)), so a saturated (Lee-More, Z=1) cell stays Z=1 in both.
    eta_perp_si = (p.perp_z && use_alpha0_z)
                  ? braginskii::ResistivityPerpElectronZ(n_e, tau_e, x_e, p.zbar)
                  : braginskii::ResistivityPerpElectron(n_e, tau_e, x_e);
  }

  eta_par_code  = braginskii::MagneticDiffusivity(eta_par_si)  * p.eta_si;
  eta_perp_code = braginskii::MagneticDiffusivity(eta_perp_si) * p.eta_si;

  // vacuum-resistivity floor (SIM-61 helper): assign the large vacuum diffusivity in
  // near-vacuum cells (rho < rho_floor) to suppress unphysical currents there.
  if (p.rho_floor > 0.0) {
    eta_par_code  = braginskii::ApplyVacuumResistivityFloor(eta_par_code, rho_code,
                                                            p.rho_floor, p.eta_vac);
    eta_perp_code = braginskii::ApplyVacuumResistivityFloor(eta_perp_code, rho_code,
                                                            p.rho_floor, p.eta_vac);
  }
}

//----------------------------------------------------------------------------------------
//! \fn Real EffectiveDiffusivity
//! \brief The single scalar magnetic diffusivity fed into the (isotropic-EMF)
//!  constrained-transport resistive update.  Returns the cross-field eta_perp when
//!  anisotropic (the value that governs B diffusion across field lines, e.g. J_z x B_phi
//!  in a Z-pinch), else the Spitzer parallel eta_par.  Both reduce to the same Spitzer
//!  value when unmagnetized.
KOKKOS_INLINE_FUNCTION
Real EffectiveDiffusivity(const VarResistivityParams &p, Real rho_code,
                          Real temp_code, Real bmag_code) {
  Real eta_par, eta_perp;
  SpitzerMagneticDiffusivity(p, rho_code, temp_code, bmag_code, eta_par, eta_perp);
  return p.anisotropic ? eta_perp : eta_par;
}

}  // namespace resistivity

#endif  // DIFFUSION_VARIABLE_RESISTIVITY_HPP_
