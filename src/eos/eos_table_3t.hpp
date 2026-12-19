#ifndef EOS_EOS_TABLE_3T_HPP_
#define EOS_EOS_TABLE_3T_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_table_3t.hpp
//! \brief Common internal representation for a tabulated 3T EOS + per-cell e->T inversion
//!        (ADR-0002/0007, issue [13a]/#6).
//!
//! The 3T energy formulation (ADR-0002) evolves separate electron and ion internal
//! energies and *derives* temperatures by inverting the tabulated EOS per cell.  This
//! header provides the shared, format-agnostic table representation those readers
//! (IONMIX #10, SESAME #11) populate, plus the device-side lookups and the monotonic
//! `e -> T` inversion (bracketed bisection safeguarded by Newton using the table heat
//! capacity).  Concrete file readers live in separate slices; this module never touches
//! the disk -- a reader (or a test) allocates the table, fills the per-node arrays via
//! host mirrors, and copies them to the device.
//!
//! Layout and conventions:
//!   - Two log-spaced axes: log10(T) [temperature index `it` in [0,ntemp)] and
//!     log10(rho) [density index `ir` in [0,nrho)].  Every field is a `DvceArray2D`
//!     of shape (ntemp, nrho) -- temperature-major, matching the IONMIX nodal layout.
//!   - Internal energies and heat capacities are *specific* (per unit mass), as IONMIX
//!     stores them; the caller divides an energy *density* by rho before inverting.
//!   - The representation is unit-agnostic: a reader sets the units when it fills the
//!     table.  The only physics assumption is `e(T)` monotone increasing at fixed rho
//!     (guaranteed by `c_v > 0`), which makes the inversion well-posed inside bounds.
//!   - Positive-definite fields (e, p, c_v) are interpolated bilinearly on log10(value)
//!     in (log10 rho, log10 T); the mean ionization `Zbar` (which may be 0) is
//!     interpolated on its raw value.  Log-log interpolation reproduces any power-law /
//!     ideal-gas relation exactly, on and off grid.
//!   - Out-of-range queries are clamped to the table bounds (floors/ceilings): the
//!     interpolation clamps the (rho,T) fractional index, and the inversion clamps the
//!     target energy into `[e(Tmin), e(Tmax)]`.  No out-of-bounds memory access occurs.
//!
//! The struct holds Kokkos Views and PODs, so it is copied by value into a `par_for`
//! kernel exactly like AthenaK's `EOS_Data` (shallow View copy, device-valid pointers);
//! all lookups are `const KOKKOS_INLINE_FUNCTION`.

#include <cfloat>      // DBL_EPSILON, FLT_EPSILON
#include <cmath>       // std::log10

#include "athena.hpp"  // Real, Kokkos, DvceArray2D

namespace eos_table_3t {

//----------------------------------------------------------------------------------------
//! \enum Species
//! \brief Selects which species' table a lookup/inversion operates on.
enum Species { kElectron = 0, kIon = 1 };

//----------------------------------------------------------------------------------------
//! \struct EosTable3T
//! \brief Device-friendly tabulated 3T EOS: log-spaced (rho,T) grid + per-node species
//!        energies, pressures, mean ionization and heat capacities, with device lookups
//!        and a monotonic e->T inversion.
struct EosTable3T {
  // --- axis metadata (scalars; trivially copied to the device) ---
  int ntemp = 0;            //!< number of temperature nodes (>= 2)
  int nrho = 0;             //!< number of density nodes (>= 2)
  Real log_temp_min = 0.0;  //!< log10 of minimum tabulated temperature
  Real log_rho_min = 0.0;   //!< log10 of minimum tabulated density
  Real dlog_temp = 0.0;     //!< log10(T) node spacing
  Real dlog_rho = 0.0;      //!< log10(rho) node spacing
  Real inv_dlog_temp = 0.0; //!< 1 / dlog_temp (precomputed for the hot path)
  Real inv_dlog_rho = 0.0;  //!< 1 / dlog_rho

  // --- degeneracy-pressure floor (#209; opt-in via SetDegeneracyFloor) ---
  // P_ele >= deg_k * max(0, rho^(5/3) - deg_rho053), all in CODE units.  Zero deg_k
  // (the default) disables the floor and keeps every closure byte-identical.
  Real deg_k = 0.0;       //!< K = (2/5)(hbar^2/2m_e)(3pi^2)^(2/3)(Z* rho_u/m_i)^(5/3)
                          //!<     / (rho_u v_u^2)
  Real deg_rho053 = 0.0;  //!< rho0^(5/3): solid reference where the floor vanishes

  // --- cold-start correction (#377; opt-in via EnableColdStart) ---
  // A density-only Helmholtz term phi(rho) added to the ION channel so the table's
  // floor-temperature isotherm carries zero pressure in condensed matter (see
  // EnableColdStart).  False (the default) leaves every lookup byte-identical.
  bool cold_start = false;
  bool cold_taper = false;     //!< taper the term to zero at low density
  Real cold_lu0 = 0.0;         //!< ln(rho_zero): no correction at/below [code density]
  Real cold_lu1 = 0.0;         //!< ln(rho_full): full correction at/above
  DvceArray1D<Real> cold_phi;  //!< phi(rho_ir) at the density nodes [code specific e]

  // --- per-node table data, shape (ntemp, nrho) ---
  DvceArray2D<Real> e_ele;   //!< specific electron internal energy e_e(T,rho)
  DvceArray2D<Real> e_ion;   //!< specific ion internal energy e_i(T,rho)
  DvceArray2D<Real> p_ele;   //!< electron pressure p_e(T,rho)
  DvceArray2D<Real> p_ion;   //!< ion pressure p_i(T,rho)
  DvceArray2D<Real> zbar;    //!< mean ionization Zbar(T,rho)
  DvceArray2D<Real> cv_ele;  //!< specific electron heat capacity c_v,e = de_e/dT
  DvceArray2D<Real> cv_ion;  //!< specific ion heat capacity c_v,i = de_i/dT

  // Inversion controls.
  static constexpr int   kMaxIter = 100;    //!< max bisection/Newton iterations
  static constexpr Real  kTempRTol = 1.0e-12; //!< relative-in-T convergence tolerance

  //--------------------------------------------------------------------------------------
  //! \fn Allocate
  //! \brief Host-side: size the table and set the log-spaced axes from the (min,max)
  //!  temperature and density bounds.  Allocates all per-node Views (uninitialized);
  //!  a reader/test then fills them through host mirrors and deep-copies to the device.
  void Allocate(int n_temp, int n_rho, Real temp_min, Real temp_max,
                Real rho_min, Real rho_max) {
    ntemp = n_temp;
    nrho = n_rho;
    log_temp_min = std::log10(temp_min);
    log_rho_min = std::log10(rho_min);
    dlog_temp = (std::log10(temp_max) - log_temp_min) / static_cast<Real>(ntemp - 1);
    dlog_rho = (std::log10(rho_max) - log_rho_min) / static_cast<Real>(nrho - 1);
    inv_dlog_temp = 1.0 / dlog_temp;
    inv_dlog_rho = 1.0 / dlog_rho;
    e_ele = DvceArray2D<Real>("eos3t_e_ele", ntemp, nrho);
    e_ion = DvceArray2D<Real>("eos3t_e_ion", ntemp, nrho);
    p_ele = DvceArray2D<Real>("eos3t_p_ele", ntemp, nrho);
    p_ion = DvceArray2D<Real>("eos3t_p_ion", ntemp, nrho);
    zbar = DvceArray2D<Real>("eos3t_zbar", ntemp, nrho);
    cv_ele = DvceArray2D<Real>("eos3t_cv_ele", ntemp, nrho);
    cv_ion = DvceArray2D<Real>("eos3t_cv_ion", ntemp, nrho);
  }

  //--------------------------------------------------------------------------------------
  //! \fn ScaleToCodeUnits
  //! \brief Host-side: rescale a table loaded in physical CGS into the AthenaK code-unit
  //!  system once at load (ADR-0010, the EOS-table unit boundary).  The density axis is
  //!  relabelled `rho_phys -> rho_phys/density_cgs` (a constant log10 shift preserving
  //!  the log-uniform grid), the specific energies and heat capacities are divided by
  //!  `velocity_cgs^2` (specific energy has units velocity^2), and the pressures by
  //!  `density_cgs*velocity_cgs^2` (the code pressure unit rho*v^2).  The TEMPERATURE
  //!  axis stays eV (T is a derived diagnostic, not an evolved conserved variable), and
  //!  mean ionization `Zbar` is dimensionless -- both unchanged.  After this call every
  //!  forward lookup / `e->T` inversion is natively code-unit (rho in code density, e/p
  //!  in code units, T in eV), so the solver `ConsToPrim2T` and the pgen initial
  //!  conditions share one code-unit-native table.  Identity for `density_cgs ==
  //!  velocity_cgs == 1` (the default), so a table consumed in physical units is
  //!  unchanged.  Host-only (operates on host mirrors, then deep-copies back); call once
  //!  after a reader fills the table, before it is captured into a device kernel.
  void ScaleToCodeUnits(Real density_cgs, Real velocity_cgs) {
    const Real inv_e = 1.0/(velocity_cgs*velocity_cgs);          // specific energy ~ v^2
    const Real inv_p = 1.0/(density_cgs*velocity_cgs*velocity_cgs);  // pressure ~ rho*v^2
    // density axis relabel: a constant divide is a log10 shift of the axis minimum only
    // (the spacing is preserved, so the grid stays log-uniform).
    log_rho_min -= std::log10(density_cgs);
    ScaleField(e_ele,  inv_e);
    ScaleField(e_ion,  inv_e);
    ScaleField(cv_ele, inv_e);   // c_v = de/dT, T in eV unchanged -> scales like energy
    ScaleField(cv_ion, inv_e);
    ScaleField(p_ele,  inv_p);
    ScaleField(p_ion,  inv_p);
    // zbar (dimensionless) and the temperature axis (eV) are unchanged.
  }

  //--------------------------------------------------------------------------------------
  //! \fn SetDegeneracyFloor
  //! \brief Host-side: enable the zero-temperature Fermi degeneracy-pressure floor on
  //!  the ELECTRON pressure (#209).  The IONMIX table is ideal-ion nkT with Zbar ~ 0
  //!  below ~1 eV and its density axis edge-clamps (dP/drho = 0 off-table), so a
  //!  magnetically driven cold shell is pressureless and its peak density diverges with
  //!  resolution.  The floor
  //!      P_deg(rho) = K * max(0, rho^(5/3) - rho0^(5/3)),
  //!      K = (2/5)(hbar^2/2 m_e)(3 pi^2)^(2/3) (Z* rho_u/m_ion)^(5/3) / (rho_u v_u^2)
  //!  is the ideal Fermi-gas pressure of Z* electrons per ion (Z* = COLD/valence
  //!  ionization -- the table's own near-zero cold Zbar would neuter it), referenced to
  //!  zero at the solid density rho0 (cold-curve binding cancels the Fermi pressure at
  //!  solid, so the quiescent pre-drive liner feels nothing).  rho^(5/3) keeps rising
  //!  through and beyond the table edge, restoring dP/drho > 0 everywhere.  Pressure-
  //!  only (the energy tables and the e->T inversion are untouched): compression work
  //!  against the floor lands in the gas energy through the ordinary conservative
  //!  update.  Call any time after the reader fills the table (independent of
  //!  ScaleToCodeUnits; the unit conversion is folded into K here).
  //!  \param zstar         cold (valence) ionization used for n_e = Z* rho/m_ion
  //!  \param mion_g        ion mass [g]
  //!  \param density_cgs   code->CGS density conversion (the <units> value)
  //!  \param velocity_cgs  code->CGS velocity conversion (the <units> value)
  //!  \param rho0_code     solid reference density [code] where the floor is zero
  void SetDegeneracyFloor(Real zstar, Real mion_g, Real density_cgs, Real velocity_cgs,
                          Real rho0_code) {
    const Real hbar = 1.054571817e-27;   // [erg s]
    const Real m_e  = 9.1093837015e-28;  // [g]
    const Real pi   = 3.14159265358979323846;
    // (2/5)(hbar^2/2m_e)(3pi^2)^(2/3): ideal Fermi P = C * n_e^(5/3)  [erg/cc, n_e cm^-3]
    const Real c_fermi = 0.4*(hbar*hbar/(2.0*m_e))*std::pow(3.0*pi*pi, 2.0/3.0);
    deg_k = c_fermi*std::pow(zstar*density_cgs/mion_g, 5.0/3.0)
            /(density_cgs*velocity_cgs*velocity_cgs);
    deg_rho053 = std::pow(rho0_code, 5.0/3.0);
  }

  //--------------------------------------------------------------------------------------
  //! \fn DegeneracyPressureFloor
  //! \brief Device: the #209 electron-pressure floor at a code density (0 when disabled
  //!  or at/below the solid reference).  Applied in ConsToPrim2T as
  //!  p_ele = max(p_ele_table, floor).
  KOKKOS_INLINE_FUNCTION
  Real DegeneracyPressureFloor(Real rho) const {
    if (!(deg_k > 0.0)) { return 0.0; }
    Real excess = Kokkos::pow(rho, 5.0/3.0) - deg_rho053;
    return (excess > 0.0) ? deg_k*excess : 0.0;
  }

  //--------------------------------------------------------------------------------------
  //! \fn EnableColdStart
  //! \brief Host-side: switch on the cold-start correction (#377).  A plasma table such
  //!  as IONMIX has no cold (binding) curve: its pressure at the lowest tabulated
  //!  temperature T_min is ideal-like, p_f(rho) = p_e(rho,T_min) + p_i(rho,T_min)
  //!  (~10 GPa for solid Al at the 1 eV floor, ~4 GPa for Be at 0.2 eV), so a solid liner
  //!  initialised at the floor releases from t = 0.  Real solid matter is near P = 0 at
  //!  its reference state because the cold (binding) curve cancels the thermal pressure.
  //!
  //!  The correction is the standard cold-curve split of the free energy, F(rho,T) =
  //!  F_c(rho) + F_th(rho,T) (Zel'dovich & Raizer, "Physics of Shock Waves and High-
  //!  Temperature Hydrodynamic Phenomena", 1967, ch. XI sec. 1-2: p = p_c(V) + p_T,
  //!  E = E_c(V) + E_T with p_c = -dE_c/dV; the same split underlies Mie-Grueneisen and
  //!  SESAME/Kerley tables).  Here the table supplies F_th and we add a density-only term
  //!  phi(rho) to F, which gives (with p = rho^2 dF/drho|_T, e = F - T dF/dT|_rho)
  //!      dp = rho^2 phi'(rho),   de = phi(rho),   dT = dS = dc_v = 0.
  //!  We choose
  //!      p_c(rho) = -w(rho) p_f(rho),   phi(rho) = int_rho^{rho_max} w p_f / r^2 dr,
  //!  with a C1 taper w = s^2 (3 - 2 s), s = ln(rho/rho_zero)/ln(rho_full/rho_zero)
  //!  clamped to [0,1]: w = 1 at and above rho_full (condensed matter: the floor isotherm
  //!  is pressure-free, so the solid starts at rest) and w = 0 at and below rho_zero
  //!  (vapour/plasma keeps its full table pressure, and phi stays finite there, as a cold
  //!  curve must: p_c -> 0 and a finite cohesive energy as rho -> 0).  rho_zero <= 0
  //!  disables the taper (w = 1 at every density).  phi(rho_max) = 0 and phi >= 0 below
  //!  it; above the axis p_f is the clamped edge value, phi = -p_f(1/rho_max - 1/rho).
  //!  Because phi is temperature-independent, every Maxwell relation of the table still
  //!  holds (e.g. (de/dV)_T = T (dp/dT)_V - p), temperatures, entropy and heat capacities
  //!  are unchanged, and the e->T inversion only shifts its target by phi(rho).
  //!
  //!  phi is integrated on the table's own interpolant: at T_min each species pressure
  //!  is log-linear in rho between nodes (a power law per segment, exactly as Interp
  //!  evaluates it) and edge-clamped outside the density axis.  Pieces with w = 1 use the
  //!  closed form; pieces inside the taper (w a cubic in ln rho) use 8-point Gauss-
  //!  Legendre, exact to round-off for these smooth integrands; the taper ends are
  //!  breakpoints.  So p_c and phi are consistent to round-off on and off the grid.
  //!
  //!  The whole term rides the ION channel (lattice/cold energy); the electron table,
  //!  T_e and p_e are untouched.  At and below T_min nothing else changes: the e->T
  //!  inversion still clamps to T_min (the #278 table-edge behaviour), where the closed
  //!  pressure is now (1 - w) p_f + p_e(T_e) - p_e(T_min) + max(0, P_deg - p_e).
  //!  Call once after the reader fills the table and after ScaleToCodeUnits (phi is
  //!  computed in code units).  Table-agnostic: any reader/floor temperature.  Returns
  //!  the number of density segments where p_f decreases with rho (the corrected sound
  //!  speed c^2 = c_tab^2 - d(w p_f)/drho is then not bounded by the table's).
  int EnableColdStart(Real rho_full, Real rho_zero) {
    cold_taper = (rho_zero > 0.0);
    if (cold_taper) {
      cold_lu0 = std::log(rho_zero);
      cold_lu1 = std::log(rho_full);
    }
    auto h_pi = Kokkos::create_mirror_view(p_ion);
    auto h_pe = Kokkos::create_mirror_view(p_ele);
    Kokkos::deep_copy(h_pi, p_ion);
    Kokkos::deep_copy(h_pe, p_ele);
    cold_phi = DvceArray1D<Real>("eos3t_cold_phi", nrho);
    auto h_phi = Kokkos::create_mirror_view(cold_phi);
    h_phi(nrho - 1) = 0.0;
    int n_decreasing = 0;
    const Real ln10 = std::log(10.0);
    for (int ir = nrho - 2; ir >= 0; --ir) {
      const Real ua = ln10*(log_rho_min + ir*dlog_rho);
      const Real ub = ln10*(log_rho_min + (ir + 1)*dlog_rho);
      h_phi(ir) = h_phi(ir + 1)
                + SegmentIntegral(h_pi(0, ir), h_pi(0, ir + 1), ua, ub, ua)
                + SegmentIntegral(h_pe(0, ir), h_pe(0, ir + 1), ua, ub, ua);
      if (h_pi(0, ir + 1) + h_pe(0, ir + 1) < h_pi(0, ir) + h_pe(0, ir)) {
        ++n_decreasing;
      }
    }
    Kokkos::deep_copy(cold_phi, h_phi);
    cold_start = true;
    return n_decreasing;
  }

  //--------------------------------------------------------------------------------------
  //! \fn ColdWeight
  //! \brief Host/device: the taper w(u), u = ln rho (1 when the taper is off).
  KOKKOS_INLINE_FUNCTION
  Real ColdWeight(Real u) const {
    if (!cold_taper) { return 1.0; }
    Real x = (u - cold_lu0)/(cold_lu1 - cold_lu0);
    x = Kokkos::fmin(Kokkos::fmax(x, 0.0), 1.0);
    return x*x*(3.0 - 2.0*x);
  }

  //--------------------------------------------------------------------------------------
  //! \fn PieceIntegral
  //! \brief Host/device: int_{u0}^{u1} w(u) p(u) e^{-u} du (= int w p / r^2 dr, u = ln r)
  //!  for the power law p(u) = pa exp(k (u - ua)).  Split at the taper ends; w = 0 pieces
  //!  give 0, w = 1 pieces the closed form p(u0) e^{-u0} expm1(c L)/c (c = k - 1,
  //!  L = u1 - u0; c L -> 0 limit L (1 + c L/2)), taper pieces 8-point Gauss-Legendre.
  KOKKOS_INLINE_FUNCTION
  Real PieceIntegral(Real pa, Real ua, Real k, Real u0, Real u1) const {
    if (!(u1 > u0)) { return 0.0; }
    const Real c = k - 1.0;
    Real sum = 0.0;
    Real a = u0;
    for (int piece = 0; piece < 3 && a < u1; ++piece) {
      Real b = u1;
      if (cold_taper) {
        if (a < cold_lu0 && cold_lu0 < b) { b = cold_lu0; }
        if (a < cold_lu1 && cold_lu1 < b) { b = cold_lu1; }
      }
      const Real mid = 0.5*(a + b);
      if (!cold_taper || mid >= cold_lu1) {
        const Real len = b - a;
        const Real cl = c*len;
        const Real g = (Kokkos::fabs(cl) < 1.0e-8) ? len*(1.0 + 0.5*cl)
                                                   : Kokkos::expm1(cl)/c;
        sum += pa*Kokkos::exp(k*(a - ua) - a)*g;
      } else if (mid > cold_lu0) {
        const Real xg[4] = {0.1834346424956498, 0.5255324099163290,
                            0.7966664774136267, 0.9602898564975363};
        const Real wg[4] = {0.3626837833783620, 0.3137066458778873,
                            0.2223810344533745, 0.1012285362903763};
        const Real h = 0.5*(b - a);
        Real q = 0.0;
        for (int n = 0; n < 4; ++n) {
          for (int sgn = -1; sgn <= 1; sgn += 2) {
            const Real u = mid + sgn*h*xg[n];
            q += wg[n]*ColdWeight(u)*pa*Kokkos::exp(k*(u - ua) - u);
          }
        }
        sum += h*q;
      }
      a = b;
    }
    return sum;
  }

  //--------------------------------------------------------------------------------------
  //! \fn SegmentIntegral
  //! \brief Host/device: int_{ux}^{ub} w p e^{-u} du over one density segment [ua,ub]
  //!  (u = ln rho) of the power law through (ua,pa),(ub,pb), ux in [ua,ub].
  KOKKOS_INLINE_FUNCTION
  Real SegmentIntegral(Real pa, Real pb, Real ua, Real ub, Real ux) const {
    const Real k = Kokkos::log(pb/pa)/(ub - ua);
    return PieceIntegral(pa, ua, k, ux, ub);
  }

  //--------------------------------------------------------------------------------------
  //! \fn FloorPressure
  //! \brief Device: p_f(rho) = p_e(rho,T_min) + p_i(rho,T_min), the floor-isotherm
  //!  pressure through the same Interp (density clamp included) as every lookup.
  KOKKOS_INLINE_FUNCTION
  Real FloorPressure(Real rho) const {
    const Real lrho = Kokkos::log10(rho);
    return Interp(p_ion, lrho, log_temp_min, true)
         + Interp(p_ele, lrho, log_temp_min, true);
  }

  //--------------------------------------------------------------------------------------
  //! \fn ColdPressure
  //! \brief Device: the cold-curve pressure p_c(rho) = -w(rho) p_f(rho) (#377); 0 when
  //!  off.
  KOKKOS_INLINE_FUNCTION
  Real ColdPressure(Real rho) const {
    return cold_start ? -ColdWeight(Kokkos::log(rho))*FloorPressure(rho) : 0.0;
  }

  //--------------------------------------------------------------------------------------
  //! \fn ColdEnergy
  //! \brief Device: the cold specific energy phi(rho) = int_rho^{rho_max} w p_f/r^2 dr
  //!  (#377); 0 when off.  The node sum (host, EnableColdStart) plus the partial segment;
  //!  outside the density axis p_f is the clamped edge value (a k = 0 power law).
  KOKKOS_INLINE_FUNCTION
  Real ColdEnergy(Real rho) const {
    if (!cold_start) { return 0.0; }
    const Real ln10 = Kokkos::log(10.0);
    const Real u = Kokkos::log(rho);
    const Real fir = (Kokkos::log10(rho) - log_rho_min)*inv_dlog_rho;
    if (fir <= 0.0) {
      const Real u0 = ln10*log_rho_min;
      return cold_phi(0) + PieceIntegral(p_ion(0, 0) + p_ele(0, 0), u0, 0.0, u, u0);
    }
    if (fir >= static_cast<Real>(nrho - 1)) {
      const Real un = ln10*LogRhoAt(nrho - 1);
      return -PieceIntegral(p_ion(0, nrho - 1) + p_ele(0, nrho - 1), un, 0.0, un, u);
    }
    int ir = static_cast<int>(fir);
    if (ir > nrho - 2) { ir = nrho - 2; }
    const Real ua = ln10*LogRhoAt(ir), ub = ln10*LogRhoAt(ir + 1);
    return cold_phi(ir + 1)
         + SegmentIntegral(p_ion(0, ir), p_ion(0, ir + 1), ua, ub, u)
         + SegmentIntegral(p_ele(0, ir), p_ele(0, ir + 1), ua, ub, u);
  }

  //--------------------------------------------------------------------------------------
  //! \fn ScaleField
  //! \brief Host helper for ScaleToCodeUnits: multiply every node of a (ntemp,nrho) field
  //!  by a constant, through a host mirror, copying back to the device.  Pure host code
  //!  (no device kernel) so it is ODR-safe in this multiply-included header.
  void ScaleField(DvceArray2D<Real> &field, Real factor) {
    auto h = Kokkos::create_mirror_view(field);
    Kokkos::deep_copy(h, field);
    for (int it = 0; it < ntemp; ++it) {
      for (int ir = 0; ir < nrho; ++ir) { h(it, ir) *= factor; }
    }
    Kokkos::deep_copy(field, h);
  }

  // --- axis coordinate helpers (host + device) ---
  KOKKOS_INLINE_FUNCTION Real LogTempAt(int it) const {
    return log_temp_min + it*dlog_temp;
  }
  KOKKOS_INLINE_FUNCTION Real LogRhoAt(int ir) const {
    return log_rho_min + ir*dlog_rho;
  }
  KOKKOS_INLINE_FUNCTION Real TempAt(int it) const {
    return Kokkos::pow(10.0, LogTempAt(it));
  }
  KOKKOS_INLINE_FUNCTION Real RhoAt(int ir) const {
    return Kokkos::pow(10.0, LogRhoAt(ir));
  }
  KOKKOS_INLINE_FUNCTION Real TempMin() const { return Kokkos::pow(10.0, log_temp_min); }
  KOKKOS_INLINE_FUNCTION Real TempMax() const { return TempAt(ntemp - 1); }
  KOKKOS_INLINE_FUNCTION Real RhoMin() const { return Kokkos::pow(10.0, log_rho_min); }
  KOKKOS_INLINE_FUNCTION Real RhoMax() const { return RhoAt(nrho - 1); }

  //--------------------------------------------------------------------------------------
  //! \fn Interp
  //! \brief Bilinear interpolation of `field` at (log10 rho, log10 T).  When `log_value`
  //!  is true the four corner values are interpolated in log10 and exponentiated back
  //!  (exact for power-law data).  The fractional index is clamped to [0,n-1] in each
  //!  direction, so out-of-range queries return the nearest in-bounds (edge) value and
  //!  never read out of bounds.
  KOKKOS_INLINE_FUNCTION
  Real Interp(const DvceArray2D<Real> &field, Real lrho, Real lT, bool log_value) const {
    Real fit = (lT - log_temp_min)*inv_dlog_temp;
    Real fir = (lrho - log_rho_min)*inv_dlog_rho;
    fit = Kokkos::fmin(Kokkos::fmax(fit, 0.0), static_cast<Real>(ntemp - 1));
    fir = Kokkos::fmin(Kokkos::fmax(fir, 0.0), static_cast<Real>(nrho - 1));
    int it = static_cast<int>(fit);
    int ir = static_cast<int>(fir);
    if (it > ntemp - 2) { it = ntemp - 2; }
    if (ir > nrho - 2) { ir = nrho - 2; }
    Real wt = fit - it;
    Real wr = fir - ir;
    Real f00 = field(it,   ir);
    Real f01 = field(it,   ir+1);
    Real f10 = field(it+1, ir);
    Real f11 = field(it+1, ir+1);
    if (log_value) {
      f00 = Kokkos::log10(f00); f01 = Kokkos::log10(f01);
      f10 = Kokkos::log10(f10); f11 = Kokkos::log10(f11);
    }
    Real v = (1.0 - wt)*((1.0 - wr)*f00 + wr*f01)
           + wt*((1.0 - wr)*f10 + wr*f11);
    return log_value ? Kokkos::pow(10.0, v) : v;
  }

  // --- forward lookups (device): value at (rho, T) for the given species ---
  // With the #377 cold start on, the ion channel carries the density-only cold term:
  // e_i += phi(rho), p_i += p_c(rho) (EnableColdStart).  Off: byte-identical.
  KOKKOS_INLINE_FUNCTION
  Real TableEnergy(int s, Real rho, Real temp) const {
    return Interp((s == kElectron) ? e_ele : e_ion,
                  Kokkos::log10(rho), Kokkos::log10(temp), true);
  }
  KOKKOS_INLINE_FUNCTION
  Real Energy(int s, Real rho, Real temp) const {
    Real e = TableEnergy(s, rho, temp);
    if (cold_start && s == kIon) { e += ColdEnergy(rho); }
    return e;
  }
  KOKKOS_INLINE_FUNCTION
  Real Pressure(int s, Real rho, Real temp) const {
    Real p = Interp((s == kElectron) ? p_ele : p_ion,
                    Kokkos::log10(rho), Kokkos::log10(temp), true);
    if (cold_start && s == kIon) { p += ColdPressure(rho); }
    return p;
  }
  KOKKOS_INLINE_FUNCTION
  Real HeatCapacity(int s, Real rho, Real temp) const {
    return Interp((s == kElectron) ? cv_ele : cv_ion,
                  Kokkos::log10(rho), Kokkos::log10(temp), true);
  }
  KOKKOS_INLINE_FUNCTION
  Real Zbar(Real rho, Real temp) const {
    return Interp(zbar, Kokkos::log10(rho), Kokkos::log10(temp), false);
  }

  // Convenience named accessors (electron uses T_e, ion uses T_i).
  KOKKOS_INLINE_FUNCTION Real EnergyEle(Real rho, Real te) const {
    return Energy(kElectron, rho, te);
  }
  KOKKOS_INLINE_FUNCTION Real EnergyIon(Real rho, Real ti) const {
    return Energy(kIon, rho, ti);
  }
  KOKKOS_INLINE_FUNCTION Real PressureEle(Real rho, Real te) const {
    return Pressure(kElectron, rho, te);
  }
  KOKKOS_INLINE_FUNCTION Real PressureIon(Real rho, Real ti) const {
    return Pressure(kIon, rho, ti);
  }
  KOKKOS_INLINE_FUNCTION Real CvEle(Real rho, Real te) const {
    return HeatCapacity(kElectron, rho, te);
  }
  KOKKOS_INLINE_FUNCTION Real CvIon(Real rho, Real ti) const {
    return HeatCapacity(kIon, rho, ti);
  }

  //--------------------------------------------------------------------------------------
  //! \fn InvertTemp
  //! \brief Per-cell monotonic e->T inversion for species `s`: solve
  //!  `Energy(s,rho,T) = e_target` for T.  Because `e` is monotone increasing in T
  //!  (c_v>0), the root is bracketed by the table temperature range; we use a Newton
  //!  step (slope = table heat capacity c_v = de/dT) safeguarded by bisection, which
  //!  converges robustly within bounds.  `e_target` is clamped into
  //!  `[e(Tmin), e(Tmax)]` (table-edge clamping) so an out-of-range energy returns the
  //!  corresponding edge temperature rather than diverging.
  KOKKOS_INLINE_FUNCTION
  Real InvertTemp(int s, Real rho, Real e_target) const {
    // #377: the cold term is temperature-independent, so invert the thermal table part
    // against the target with phi(rho) removed (identical root, one phi evaluation).
    // A state written at T_min (e.g. the IC) comes back a few ulp of phi above e(T_min)
    // after the add/subtract; treat that round-off band as the floor (the #278 clamp)
    // instead of bisecting the whole table toward it.  Off: tol = 0, byte-identical.
    Real tol = 0.0;
    if (cold_start && s == kIon) {
      const Real phi = ColdEnergy(rho);
      e_target -= phi;
      constexpr Real eps = (sizeof(Real) == sizeof(float)) ? FLT_EPSILON : DBL_EPSILON;
      tol = 64.0*eps*Kokkos::fabs(phi);
    }
    Real xl = TempMin();   // f(xl) = e(xl) - e_target <= 0 after clamping
    Real xh = TempMax();   // f(xh) >= 0 after clamping
    Real e_lo = TableEnergy(s, rho, xl);
    Real e_hi = TableEnergy(s, rho, xh);
    if (e_target <= e_lo + tol) { return xl; }
    if (e_target >= e_hi) { return xh; }

    // Safeguarded Newton-bisection (cf. Numerical Recipes "rtsafe").  xl brackets the
    // low (f<0) side, xh the high (f>0) side.
    Real rts = 0.5*(xl + xh);
    Real dxold = xh - xl;
    Real dx = dxold;
    Real f = TableEnergy(s, rho, rts) - e_target;
    Real df = HeatCapacity(s, rho, rts);   // de/dT > 0
    for (int it = 0; it < kMaxIter; ++it) {
      // Take a bisection step if Newton would leave the bracket or is converging slowly.
      if ((((rts - xh)*df - f)*((rts - xl)*df - f) > 0.0)
          || (Kokkos::fabs(2.0*f) > Kokkos::fabs(dxold*df))) {
        dxold = dx;
        dx = 0.5*(xh - xl);
        rts = xl + dx;
      } else {
        dxold = dx;
        dx = f/df;
        rts = rts - dx;
      }
      if (Kokkos::fabs(dx) < kTempRTol*rts) { return rts; }
      f = TableEnergy(s, rho, rts) - e_target;
      df = HeatCapacity(s, rho, rts);
      if (f < 0.0) { xl = rts; } else { xh = rts; }
    }
    return rts;
  }

  // Named inversions per the issue interface: T_e from e_ele, T_i from e_ion.
  KOKKOS_INLINE_FUNCTION Real Te(Real rho, Real e_ele_in) const {
    return InvertTemp(kElectron, rho, e_ele_in);
  }
  KOKKOS_INLINE_FUNCTION Real Ti(Real rho, Real e_ion_in) const {
    return InvertTemp(kIon, rho, e_ion_in);
  }
};

}  // namespace eos_table_3t

#endif  // EOS_EOS_TABLE_3T_HPP_
