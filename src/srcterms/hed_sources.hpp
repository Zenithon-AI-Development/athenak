#ifndef SRCTERMS_HED_SOURCES_HPP_
#define SRCTERMS_HED_SOURCES_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hed_sources.hpp
//! \brief Operator-split HED energy sources for the MagLIF benchmarks B5/B6 (Ellison et
//!  al. 2025, arXiv:2504.10760).  One object, owned by the MHD package and built only
//!  when one of its input blocks exists, so a deck without them allocates nothing, adds
//!  no task and stays byte-identical.
//!
//!  * `<preheat>` (#235, Ellison sec. 2.1.3): the laser preheat modelled WITHOUT ray
//!    tracing, as a constant-rate energy deposition per unit volume inside a cylinder
//!    r < R_pre, z_min < z < z_max over the window [t_start, t_start + duration]:
//!        q = E_pre / (pi R_pre^2 (z_max - z_min) duration)     [energy/volume/time].
//!    The total deposited over a full 2 pi turn is exactly E_pre.  The deposition goes
//!    into the total energy u0(IEN) and, with fraction f_ele, into the electron
//!    internal-energy scalar e_ele (scalar 0, ADR-0002); the rest lands on the ions by
//!    the e_ion = E - KE - B^2/2 - e_ele subtraction.
//!
//!  * `<burn>` (#239, Ellison sec. 2.1.1, 3.5/3.6): hydrogenic thermonuclear burn with
//!    the Bosch & Hale (1992) reactivities (srcterms/bosch_hale.hpp) evaluated on the ion
//!    temperature T_i.  The fuel is hydrogenic D/T with deuterium atom fraction x_d
//!    (`fuel` = dd -> x_d = 1 for B5, dt -> x_d = 1/2 for B6; `d_fraction` overrides).
//!    Per cell the fuel ion density is n = f rho / m_ion, f the fuel mass fraction (a
//!    passive-scalar tracer, or 1 everywhere), and the volumetric reaction rates are
//!        T(d,n)4He:  R_dt  = x_d (1 - x_d) n^2 <sv>_dt
//!        D(d,n)3He:  R_ddn = (x_d n)^2 / 2 <sv>_ddn
//!        D(d,p)T:    R_ddp = (x_d n)^2 / 2 <sv>_ddp          (T-T is neglected)
//!    The CHARGED products deposit locally (DT: alpha 3.52 MeV; DD: 3He 0.82 MeV and
//!    T + p 4.03 MeV) with fraction f_ele to the electrons, the rest to the ions; the
//!    neutrons (DT 14.07 MeV, DD 2.45 MeV) escape and are tallied as the YIELD.  Fuel
//!    The burn weight of Eq. 24 is the NEUTRON production rate (D-T plus D(d,n)3He:
//!    what neutron diagnostics weight by; the D-D share of a DT yield is ~0.3-0.5% at
//!    2-10 keV).  All charged products deposit in the cell where they are made (alpha
//!    transport is <alpha>, #240) with a constant electron fraction f_ele.  Fuel
//!    depletion is off by default (the burn-up fraction is ~1e-6 for B5).  With
//!    `depletion = true` (#285) three passive scalars from `species_scalar` carry the
//!    D, T and 3He ion densities (rho X_s, X_s = n_s m_u / rho: advected with the gas);
//!    each step they lose/gain what the reactions consume/make (D-T: -1 D, -1 T;
//!    D(d,n)3He: -2 D, +1 3He; D(d,p)T: -2 D, +1 T; D(3He,p)4He: -1 D, -1 3He), with an
//!    explicit midpoint (RK2) update at frozen T_i and a positivity limiter; the rates
//!    then use those densities in place of x_d f rho/m_ion.  Every step seeds any
//!    cell whose three species scalars are all zero from the fuel fraction f, x_d and
//!    `he3_fraction` (so a fresh run needs no pgen support, and a restart keeps the
//!    evolved composition).  `secondary = true` adds D(3He,p)4He (Bosch-Hale; Q = 18.3
//!    MeV all charged: 4He 3.6 + p 14.7, NRL formulary).  T-T has no Bosch-Hale fit and
//!    is still neglected, as is the in-flight burn of the D-D tritons; the ion count
//!    used for T_i (mass_per_ion) and the EOS are not changed by the burn.  D(3He,p)4He
//!    products (4He 3.6 MeV, p 14.7 MeV) deposit locally even with <alpha> on (only the
//!    DT alpha is transported), although their range is longer.  The 3He(d,p) fit is
//!    held at 190 keV (its validity limit), the other channels at 100 keV.  The limiter
//!    scales every reaction of a cell together, so a species that is exactly zero and
//!    net-consumed over the step stops the cell's burn for that step; ndot is the
//!    start-of-step rate, the yield counts the limited reactions.  Seeding happens at
//!    every step (InitBurnSpecies, #355: fuel that arrives later is seeded too), and
//!    only where all three species are zero: a pgen that writes nonzero values there is
//!    taken as giving the composition, and a user BC that feeds fuel into cells that
//!    hold species must set the ghost species as well.  T_i is
//!    frozen over a step, so at production CFL during ignition the split error is ~10x
//!    the cfl-0.025 test's 0.8%; the opt-in `dt_frac` (#347, see NewTimeStep) limits the
//!    step to a fraction of the internal-energy and fuel burn-up times.  The tallies are
//!    in restart files (#356), so they continue across a restart.
//!    Tallies (rank-local, summed in the history): neutron yield, deposited energy, and
//!    the Eq. 24 burn-weighted <T_i>, <p>, <rho> numerators with the neutron production
//!    rate as weight.
//!
//!  * `<alpha>` (#240, Ellison sec. 2.1.1/3.6): alpha-particle energy transport.  With
//!    the block on, the DT alpha energy (3.52 MeV per reaction) made by <burn> goes into
//!    an alpha energy density E_a (a passive scalar, so it is advected and remapped with
//!    the gas) instead of depositing locally.  Each step E_a diffuses,
//!        dE_a/dt = div(D grad E_a)   (RKL2, alpha_operator.hpp, flux-limited),
//!    then deposits at the analytic rate E_a/tau_E (exact exponential over dt), with a
//!    user-defined electron fraction f_ele.  tau_E: half the Spitzer electron-drag
//!    slowing-down time tau_s (energy loss rate 2/tau_s; default) or a constant;
//!    D: v_a^2 tau_s/3 with the mean free path capped at mfp_max (default), a constant,
//!    or none.  n_e = rho/m_fuel everywhere (the pusher is treated as fuel-like) and
//!    ln Lambda is a constant knob.  Physical boundaries are insulated (no alpha
//!    escape) unless `<alpha> boundary = outflow` (#293).  With alpha on, the history
//!    column edep_tn counts ALL charged-product energy made, including the alpha energy
//!    still in flight (E_alpha); E_alpha + edep_a (+ eout_a, the energy that left
//!    through outflow walls, a column written only with boundary = outflow, #349)
//!    accounts for the DT alpha share of it.  Like the burn tallies, edep_a and eout_a
//!    are in restart files (#356), so they continue with E_alpha across a restart.
//!    The paper
//!    gives no formulas for its model (this matches the model class, not FLASH's exact
//!    rates).
//!
//!  DISCRETISATION.  Each cell receives q times its exact VOLUME-overlap fraction with
//!  the cylinder (radial overlap in r^2 measure, axial overlap in z) times the exact
//!  TIME-overlap of the step [t, t+dt] with the window.  Hence the deposited energy is
//!  q x (overlap volume) x (overlap time) to round-off, independent of the grid and the
//!  step size (the #235 test oracle).  When the axial direction is not resolved
//!  (nx3 = 1: 1-D radial or 2-D r-phi), the rate q keeps its 1/(z_max - z_min) factor
//!  and every column is heated (the run represents the heated length).
//!
//!  SPLITTING.  The source is applied ONCE per step, Lie-split BEFORE the hyperbolic
//!  update (the "before_timeintegrator" task list; after the Strang before-half when
//!  that is on), over the step interval [t, t+dt] that is about to be taken, to the
//!  active cells of u0 only.  This is the same convention as the operator-split
//!  parabolic operators: stage 1 builds its fluxes from the previous primitives, and the
//!  end-of-step ConsToPrim / NewTimeStep / outputs all see the heated state.  The source
//!  is not stiff (the deposited energy per step is a small fraction of the gas energy
//!  for any physical preheat window), so first-order splitting is adequate.  The tally
//!  is written to restart files (#355/#356), so it continues across a restart.
//!  With `<mhd> strang_order = 2` (#397) the source is instead split symmetrically:
//!  Apply(t, dt/2) before the hyperbolic update and Apply(t + dt/2, dt/2) after it
//!  (HEDSourceHalfAfter, "after_timeintegrator"), which makes the preheat split second
//!  order.  The tallies add over the two calls; ndot is then the rate at the post-
//!  hydro state of the second call.  Burn and alpha stay first order there (T_i is
//!  frozen over each call).
//!
//!  UNITS.  `<preheat> units = code` (default): energy, lengths and times in code units.
//!  `units = si`: energy in kJ, lengths in cm, times in ns, converted once at
//!  construction with the `<units>` block (length_cgs, density_cgs, velocity_cgs).

#include <limits>

#include "athena.hpp"

// forward declarations
class MeshBlockPack;
class ParameterInput;
struct HistoryData;
namespace mhd {
class MHD;
}
namespace parabolic {
class ParabolicIntegrator;
}

namespace hed {

//----------------------------------------------------------------------------------------
//! \fn TimeOverlap
//! \brief Length of the overlap of the step [t, t+dt] with the window [t0, t1].
KOKKOS_INLINE_FUNCTION
Real TimeOverlap(Real t, Real dt, Real t0, Real t1) {
  Real a = fmax(t, t0);
  Real b = fmin(t + dt, t1);
  return fmax(b - a, 0.0);
}

//----------------------------------------------------------------------------------------
//! \fn RadialOverlap
//! \brief Fraction of the cylindrical shell [rm, rp] (volume ~ r^2) inside r < R.
KOKKOS_INLINE_FUNCTION
Real RadialOverlap(Real rm, Real rp, Real rad) {
  if (rad <= rm) { return 0.0; }
  if (rad >= rp) { return 1.0; }
  return (rad*rad - rm*rm)/(rp*rp - rm*rm);
}

//----------------------------------------------------------------------------------------
//! \fn AxialOverlap
//! \brief Fraction of the axial interval [zm, zp] inside [z0, z1].
KOKKOS_INLINE_FUNCTION
Real AxialOverlap(Real zm, Real zp, Real z0, Real z1) {
  Real a = fmax(zm, z0);
  Real b = fmin(zp, z1);
  return fmax(b - a, 0.0)/(zp - zm);
}

//----------------------------------------------------------------------------------------
//! \struct PreheatParams
//! \brief Code-unit parameters of the constant-rate preheat deposition (#235).
struct PreheatParams {
  Real energy = 0.0;     //!< total energy deposited over a full 2 pi turn [code]
  Real radius = 0.0;     //!< preheat radius R_pre [code length]
  Real z_min = 0.0;      //!< lower axial bound [code length]
  Real z_max = 0.0;      //!< upper axial bound [code length]
  Real t_start = 0.0;    //!< window start [code time]
  Real duration = 0.0;   //!< window length [code time]
  Real f_ele = 0.0;      //!< fraction deposited into the electron scalar e_ele
  Real rate = 0.0;       //!< q = energy/(pi R^2 (z_max-z_min) duration) [code]
};

//----------------------------------------------------------------------------------------
//! \struct BurnParams
//! \brief Parameters of the thermonuclear burn source (#239).
struct BurnParams {
  Real x_d = 1.0;           //!< deuterium atom fraction of the fuel (1: pure D)
  Real mass_per_ion = 0.0;  //!< mean fuel ion mass [g]
  int fuel_scalar = -1;     //!< passive scalar carrying the fuel mass fraction (-1: f=1)
  Real f_ele = 0.0;         //!< fraction of the charged-product energy to the electrons
  Real t_min_kev = 0.2;     //!< no burn below this ion temperature [keV]
  Real ideal_t_kev = 0.0;   //!< ideal EOS: T_i[keV] = ideal_t_kev*(gamma-1)*e_ion/rho
  // #285 fuel depletion (opt-in): three passive scalars species_scalar + 0/1/2 carry
  // rho X_s for s = D, T, 3He, with X_s = n_s m_u/rho the ions per atomic mass unit
  bool deplete = false;     //!< evolve the D/T/3He densities with the reactions
  bool secondary = false;   //!< add the D(3He,p)4He reaction (needs deplete)
  int species_scalar = -1;  //!< first of the three species scalars
  Real x_he3 = 0.0;         //!< initial 3He atom fraction of the fuel (deplete only)
  // #347 opt-in burn time-step limit (0: off): dt <= dt_frac * e_int/(charged burn
  // power density) and, with depletion, dt <= dt_frac * n_fuel/|dn_fuel/dt|
  Real dt_frac = 0.0;
  // unit conversions (set at construction from <units>)
  Real rho_cgs = 1.0;       //!< g/cc per code density
  Real len_cgs = 1.0;       //!< cm per code length
  Real time_s = 1.0;        //!< s per code time
  Real prs_cgs = 1.0;       //!< erg/cc per code energy density
};

//----------------------------------------------------------------------------------------
//! \struct BurnTally
//! \brief Rank-local running burn tallies (sum over ranks for global values).
struct BurnTally {
  Real yield_n = 0.0;   //!< neutrons produced (count, over this mesh's phi extent)
  Real edep = 0.0;      //!< charged-product energy deposited [code energy]
  Real w_ti = 0.0;      //!< sum R_n T_i dV dt  [count keV]
  Real w_p = 0.0;       //!< sum R_n p_gas dV dt  [count x code pressure]
  Real w_rho = 0.0;     //!< sum R_n rho dV dt  [count x code density]
  Real ndot = 0.0;      //!< neutron production rate at the last step [1/s]
};

//----------------------------------------------------------------------------------------
//! \struct AlphaParams
//! \brief Parameters of the alpha-particle energy transport (#240).
struct AlphaParams {
  int scalar = -1;          //!< passive scalar holding the alpha energy density E_a
  Real f_ele = 0.0;         //!< fraction of the deposited alpha energy to the electrons
  bool tau_spitzer = true;  //!< tau from the Spitzer electron drag (else constant)
  Real tau = 0.0;           //!< constant ENERGY deposition time [code time]
  Real lnlam = 7.0;         //!< Coulomb logarithm of the alpha-electron drag
  Real tau_floor = 0.0;     //!< lower clamp on tau [code time]
  Real tau_cap = 1.0e30;    //!< upper clamp on tau_s [code time]
  Real mfp_max = 0.0;       //!< cap on the alpha mean free path v_a tau_s [code length]
  int d_model = 1;          //!< 0 constant D, 1 slowing-down D = v_a^2 tau/3, 2 none
  Real diff = 0.0;          //!< constant D [code length^2/time]
  Real v_alpha = 0.0;       //!< 3.52 MeV alpha speed [code velocity]
};

class AlphaDiffusionOperator;

//----------------------------------------------------------------------------------------
//! \class HEDSources
//! \brief Owner of the gated operator-split HED energy sources.  See the file comment.
class HEDSources {
 public:
  //! \brief Built from the MHD constructor (pp->pmhd is not yet set there, so the
  //! owning package is passed explicitly).
  HEDSources(MeshBlockPack *pp, mhd::MHD *pmhd, ParameterInput *pin);
  ~HEDSources();

  //! \brief True when any HED source block exists in the input (the MHD package builds
  //! the object, and registers its task, only then).
  static bool Enabled(ParameterInput *pin);

  //! \brief Apply every enabled source over the step [t, t+dt] to the active cells.
  void Apply(Real t, Real dt, const parabolic::ParabolicIntegrator &integ);

  //! \brief Append the burn history columns (#239); collective over MPI ranks.
  void AppendBurnHistory(HistoryData *pdata);

  //! \brief #347: the burn time-step limit of this rank's cells [code time], stored in
  //! dtnew (huge when <burn> dt_frac is 0 or nothing burns).  Called from
  //! MHD::NewTimeStep; Mesh::NewTimeStep takes min(dt, dtnew) (no CFL factor: dt_frac
  //! is the control) and the MPI minimum.
  void NewTimeStep();
  Real dtnew = static_cast<Real>(std::numeric_limits<float>::max());

  bool preheat_on = false;
  PreheatParams preheat;

  //! \brief Rank-LOCAL running total of the preheat energy deposited so far [code
  //! energy, over the cells this rank owns, i.e. the mesh's phi extent].  Sum over ranks
  //! for the global value.
  Real edep_preheat = 0.0;

  bool burn_on = false;
  BurnParams burn;
  BurnTally burn_tally;

  bool alpha_on = false;
  AlphaParams alpha;
  //! \brief Rank-LOCAL running total of the alpha energy deposited into the plasma.
  Real edep_alpha = 0.0;
  //! \brief #293: rank-LOCAL running total of the alpha energy that left through
  //! outflow boundaries (0 with the default insulated walls).
  Real eout_alpha = 0.0;

  //! \brief #356: the cumulative tallies (preheat, burn, alpha) are written to restart
  //! files so the history columns built on them continue across a restart.  Record:
  //! kRestartMagic, kNumRestartTallies, then edep_preheat, yield_n, edep, w_ti, w_p,
  //! w_rho, ndot, edep_alpha, eout_alpha.  A restart file without the record (written
  //! before #356, or by a run without HED sources) is read with the tallies at 0.
  static constexpr int kNumRestartTallies = 9;
  static constexpr Real kRestartMagic = 356.0356;
  //! Fill t[kNumRestartTallies].  global = true: the sums over all ranks (collective:
  //! every rank must call it); false: this rank's own values (one file per rank).
  void GetRestartTallies(Real *t, bool global) const;
  //! Restore from t[] (the values GetRestartTallies wrote).  own_sums = false on the
  //! ranks that did not read the file (shared file, rank > 0): their running sums
  //! restart from 0, so the cross-rank sums equal the saved global values.
  void SetRestartTallies(const Real *t, bool own_sums);

  // The per-source kernels are public only because nvcc forbids an extended
  // __host__ __device__ lambda inside a private/protected member function.
  void ApplyPreheat(Real t, Real dt);
  void ApplyBurn(Real dt);
  void InitBurnSpecies();
  void AlphaCoefficients();
  void ApplyAlpha(Real dt, const parabolic::ParabolicIntegrator &integ);
  Real AlphaIntegral(const DvceArray5D<Real> &e);

 private:
  MeshBlockPack *pmy_pack;
  bool has_ele_ = false;   //!< scalar 0 is the 3T electron energy e_ele
  DvceArray5D<Real> alpha_d_;     //!< cell D (incl. ghosts) [code]
  DvceArray5D<Real> alpha_tau_;   //!< cell energy deposition time tau_E [code]
  DvceArray5D<Real> alpha_e_;     //!< one-variable E_a work copy for the RKL2 step
  AlphaDiffusionOperator *palpha_op_ = nullptr;
  bool alpha_outflow_ = false;    //!< #293: <alpha> boundary = outflow
};

}  // namespace hed

#endif  // SRCTERMS_HED_SOURCES_HPP_
