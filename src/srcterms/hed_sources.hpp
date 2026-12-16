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
//!  is per run (not written to restart files).
//!
//!  UNITS.  `<preheat> units = code` (default): energy, lengths and times in code units.
//!  `units = si`: energy in kJ, lengths in cm, times in ns, converted once at
//!  construction with the `<units>` block (length_cgs, density_cgs, velocity_cgs).

#include "athena.hpp"

// forward declarations
class MeshBlockPack;
class ParameterInput;
namespace mhd {
class MHD;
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
//! \class HEDSources
//! \brief Owner of the gated operator-split HED energy sources.  See the file comment.
class HEDSources {
 public:
  //! \brief Built from the MHD constructor (pp->pmhd is not yet set there, so the
  //! owning package is passed explicitly).
  HEDSources(MeshBlockPack *pp, mhd::MHD *pmhd, ParameterInput *pin);

  //! \brief True when any HED source block exists in the input (the MHD package builds
  //! the object, and registers its task, only then).
  static bool Enabled(ParameterInput *pin);

  //! \brief Apply every enabled source over the step [t, t+dt] to the active cells.
  void Apply(Real t, Real dt);

  bool preheat_on = false;
  PreheatParams preheat;

  //! \brief Rank-LOCAL running total of the preheat energy deposited so far [code
  //! energy, over the cells this rank owns, i.e. the mesh's phi extent].  Sum over ranks
  //! for the global value.
  Real edep_preheat = 0.0;

  // The per-source kernels are public only because nvcc forbids an extended
  // __host__ __device__ lambda inside a private/protected member function.
  void ApplyPreheat(Real t, Real dt);

 private:
  MeshBlockPack *pmy_pack;
};

}  // namespace hed

#endif  // SRCTERMS_HED_SOURCES_HPP_
