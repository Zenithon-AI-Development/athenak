#ifndef DIFFUSION_RESISTIVE_BPHI_OPERATOR_HPP_
#define DIFFUSION_RESISTIVE_BPHI_OPERATOR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_bphi_operator.hpp
//! \brief The special CYLINDRICAL resistive diffusion of B_phi as a
//! parabolic::ParabolicOperator (issue [7b]/#27, ADR-0004/ADR-0001).
//
// ADR-0004 calls the resistive B_phi diffusion "the one true cylindrical exception": the
// phi-component of the resistive (curl-curl) operator is NOT the cylindrical scalar
// Laplacian -- it carries a genuine -eta*B_phi/r^2 term:
//
//   dB_phi/dt = d/dr[ eta (1/r) d(r B_phi)/dr ] + d/dz[ eta dB_phi/dz ]
//             = (1/r) d/dr( r eta dB_phi/dr ) - eta B_phi/r^2 + eta d^2B_phi/dz^2 ,
//
// i.e. the vector-Laplacian phi-component (for an axisymmetric / out-of-plane B_phi).
// The radial part is carried in the CONSERVATIVE (1/r) d_r(r * flux) finite-volume form
// (the shared FluxDivX1 accessor = exactly (1/r) d(r F)/dr in cylindrical), so the r=0
// axis face -- whose area vanishes -- naturally carries zero radial flux; the curl-curl
// -eta B_phi/r^2 term is then added explicitly at cell centres (r = x1v).  The axis is
// closed with an ANTISYMMETRIC ghost B_phi(i-1) = -B_phi(i) (B_phi is odd across r=0:
// B_phi ~ r near the axis, like the J_1 Bessel eigenmode the verification test uses).
//
// This is the resistive-B ParabolicOperator of ADR-0001's parabolic stack: it implements
// the same OperatorAction / ExplicitStableDt / ApplyBoundary contract the FLD (#17) and
// conduction (#13/#18) operators do, and is advanced operator-split by the RKL2
// super-time-stepping integrator (#9).  The magnetic diffusivity eta(rho,T_e) is supplied
// by the caller as a cell-centred field -- exactly the field the variable Spitzer/
// Braginskii resistivity module (SIM-76 / #20, Resistivity::ComputeEta) produces -- so
// the operator stays a pure geometry/diffusion kernel and the eta physics lives in #20.
//
// FIELD LAYOUT.  The operator evolves a single-component DvceArray5D `bphi` holding B_phi
// in component 0 (so the RKL2 5D Superstep advances exactly that field).  B_phi does NOT
// enter div(B) for an axisymmetric column (d_phi B_phi = 0), so diffusing it on its own
// never violates the solenoidal constraint -- which is why it gets this dedicated scalar-
// like operator rather than riding the constrained-transport EMF (#20's Cartesian path).
//
// SCOPE.  Radial (x1, the special 1/r^2 operator) + axial (x3 = z, plain diffusion) +
// azimuthal (x2 = phi, the cylindrical scalar phi-Laplacian via the r-weighted accessors)
// -- the MagLIF/Z-pinch r-z (and r-phi) target.  The 3D B_r<->B_phi cross-coupling term
// (2/r^2) d_phi B_r of the full vector Laplacian is deferred (it vanishes for the
// axisymmetric column and the radial verification mode).  The Cartesian path drops the
// -eta B_phi/r^2 term (flat space has no curl-curl geometric term) and reduces to plain
// constant-eta scalar diffusion of one field component.

#include "athena.hpp"
#include "driver/parabolic_operator.hpp"

//----------------------------------------------------------------------------------------
//! \fn Real ResbFaceEta
//! \brief Face magnetic diffusivity from the two adjacent cell-centred values.  Default
//! (harmonic == false) is the arithmetic mean, byte-identical to the pre-#207 operator.
//! With a per-cell eta(rho,Te) (#207) the harmonic mean 2 eta_L eta_R/(eta_L+eta_R) is
//! used instead: tangential E = eta J is continuous across a material interface while J
//! jumps, so for piecewise-constant cells the face flux that keeps E continuous is
//! exactly the harmonic mean (the series-resistor rule).  The arithmetic mean would let
//! a highly resistive side (corona, vacuum floor) set the face rate and push flux into
//! a conducting liner at the wrong rate.  Both means agree for equal neighbours.
KOKKOS_INLINE_FUNCTION
Real ResbFaceEta(const Real eta_l, const Real eta_r, const bool harmonic) {
  if (!harmonic) { return 0.5*(eta_l + eta_r); }
  const Real sum = eta_l + eta_r;
  // eta_l = eta_r = 0 -> 0 (perfect conductor).  A NaN eta propagates (sum > 0 is
  // false for NaN, so return sum, which is NaN) instead of silently turning a corrupt
  // coefficient into a perfect conductor.
  return (sum > 0.0) ? 2.0*eta_l*eta_r/sum : ((sum == 0.0) ? 0.0 : sum);
}

// forward declarations
class MeshBlockPack;
class MeshBoundaryValuesCC;
class ParameterInput;

//----------------------------------------------------------------------------------------
//! \class ResistiveBphiOperator
//! \brief Cylindrical resistive B_phi diffusion (the -eta B_phi/r^2 curl-curl operator,
//! conservative (1/r)d_r(r*flux) radial form, antisymmetric axis ghost) as a
//! parabolic::ParabolicOperator.

class ResistiveBphiOperator : public parabolic::ParabolicOperator {
 public:
  //! \brief Build the operator over the single-component field `bphi` (component 0 holds
  //! B_phi) it diffuses, with the cell-centred magnetic diffusivity field `eta`
  //! (nmb,n3,n2,n1) -- the SIM-76 / #20 Resistivity::ComputeEta output (or a constant
  //! fill for the verification oracle).  When `pin != nullptr` the operator builds its
  //! own cell-centred ghost-exchange object so the per-substage ApplyBoundary refresh
  //! spans MeshBlock / MPI-rank / AMR coarse-fine boundaries (SyncParabolicGhosts,
  //! #108/[A1], wired by #113/[A6]); pass nullptr for a legacy single-block-only run
  //! (then the exchange is skipped and only the antisymmetric/zero-gradient physical
  //! fill is applied -- byte-identical to the pre-wiring operator).
  ResistiveBphiOperator(MeshBlockPack *pp, ParameterInput *pin,
                        const DvceArray5D<Real> &bphi, const DvceArray4D<Real> &eta);
  ~ResistiveBphiOperator();

  //! \brief M(u): cylindrical resistive B_phi diffusion into rhs_out(0); 0 in any other
  //! component (frozen background).  Reads ghost zones of u_in.
  void OperatorAction(const DvceArray5D<Real> &u_in,
                      DvceArray5D<Real> &rhs_out) override;

  //! \brief Forward-Euler resistive stability dt, including the near-axis 1/r^2 term.
  Real ExplicitStableDt() override;

  //! \brief Ghost-zone refresh: antisymmetric ghost B_phi(i-1) = -B_phi(i) at the r=0
  //! axis; at the outer radius either the antisymmetric (Dirichlet B_phi=0) ghost of the
  //! verification mode (default) or, when driven outer ghosts are enabled (#276), the
  //! fixed outer ghost values in outer_ghost() (the live b0's circuit-driven ghost);
  //! zero-gradient in x2/x3.  Called before every M(.) so the RKL2 substeps see a
  //! boundary-consistent stencil.
  void ApplyBoundary(DvceArray5D<Real> &u) override;

  //! \brief #371: the same physical fill on the coarse scratch `ca` of an SMR/AMR mesh
  //! (driven x1 faces from the fine driven ghost stores), so the c/f prolongation next
  //! to a physical face reads defined coarse ghosts.  Called by SyncParabolicGhosts
  //! between the coarse exchange and ProlongateCC.  Public: launches device lambdas.
  void ApplyCoarseBoundary(DvceArray5D<Real> &ca);

  //! \brief Local Ohmic heat per unit volume of one super-step (#280): from the field
  //! before/after the step and the stage-weighted mean state `ybar` OperatorSplitStep
  //! returns, deposit each face's time-integrated eta_f J_f^2 loss half to each adjacent
  //! cell, so sum V (dE_B + q) = boundary Poynting flux to round-off.  Refreshes the
  //! ghosts of `ybar` and overwrites the face-flux scratch.  See the .cpp for details.
  void OhmicHeat(const DvceArray5D<Real> &b_old, DvceArray5D<Real> &b_new,
                 DvceArray5D<Real> &ybar, const Real dt, DvceArray4D<Real> &q);

  //! \brief Conservative positivity repair of the OhmicHeat output (deficit cells set to
  //! 0, positive cells scaled by (P - D)/P; sum V q unchanged).  Public: launches device
  //! lambdas.
  void RepairOhmicHeat(DvceArray4D<Real> &q);
  //! \brief Share D/P of the last super-step's positive heat the repair removed (0: no
  //! repair needed; -1: net heat <= 0, q left unrepaired).
  Real repair_fraction() const { return last_repair_fraction_; }

  //! \brief Face fluxes of u_in into the flux scratch + the SMR/AMR flux correction
  //! (shared by OperatorAction and OhmicHeat).  Public because it launches device
  //! lambdas (nvcc rejects extended lambdas inside private member functions).
  void ComputeFluxes(const DvceArray5D<Real> &u_in);

  //! \brief #276: take the outer-x1 ghosts from outer_ghost() instead of the
  //! antisymmetric B_phi=0 fill.  The coupled MHD path (resb_couple_b0) enables this and
  //! refreshes outer_ghost() from b0.x2f's ghost cells (the circuit-driven boundary
  //! value) before each super-step, so resistivity does not drain the driven field.
  void EnableDrivenOuterGhosts(int nmb);
  bool driven_outer_ghosts() const { return driven_outer_; }
  //! \brief #276: on a user (circuit) outer face in "nocurrent" mode, use the
  //! current-free 1/r extension of the live interior instead of the frozen b0 value.
  void SetOuterVacuumGhosts(bool on) { outer_vacuum_ = on; }
  //! \brief outer-x1 ghost values (nmb, 1, n3, n2, ng); index g = ghost layer ie+1+g.
  DvceArray5D<Real> &outer_ghost() { return outer_ghost_; }
  //! \brief #295: inner-x1 ghost values (nmb, 1, n3, n2, ng); g = ghost layer is-1-g.
  //! Used (with driven ghosts on) only where the inner face is a user (driven) boundary
  //! at x1min > 0 (an annulus); the r = 0 axis keeps the antisymmetric ghost.
  DvceArray5D<Real> &inner_ghost() { return inner_ghost_; }

  static constexpr int IBPHI = 0;   // component slot holding B_phi in the field array

  // coarse-mesh scratch (nmb, 1, cn3, cn2, cn1); the SAME array the operator uses
  // per-substage (SyncParabolicGhosts) is reused by the AMR regrid restrict/prolong
  // (#248, the resb port of the #111/[A4] erad_mg registration), exposed as a non-const
  // lvalue reference for mesh_refinement.cpp / load_balance.cpp.
  DvceArray5D<Real> &coarse() { return coarse_; }

  //! \brief Variable-eta mode (#207).  Off by default => the constant-eta operator,
  //! byte-identical.  On (MHD turns it on with resb_eta_local): (i) the harmonic face
  //! mean of eta (ResbFaceEta); (ii) on a cylindrical mesh the radial flux is the face
  //! E_z = eta_f (1/r_f) d(r B_phi)/dr with a plain d/dr difference, i.e. the full
  //! d_r[eta (1/r) d_r(r B_phi)] curl-curl operator, which is correct for ANY eta(r) (the
  //! constant-eta (1/r)d_r(r eta d_r B) - eta B/r^2 form drops (d_r eta) B/r); (iii) a
  //! face-based stability dt, reduced to the MPI-global min so every rank takes the same
  //! RKL2 stage count on the Lie path.
  void EnableVariableEta(bool on) { variable_eta_ = on; }
  bool VariableEta() const { return variable_eta_; }

 private:
  MeshBlockPack *pmy_pack;
  DvceArray5D<Real> bphi_;      // the live B_phi field (for the explicit-dt loop)
  DvceArray4D<Real> eta_;       // cell-centred magnetic diffusivity (SIM-76 / #20)
  DvceFaceFld5D<Real> bflx_;    // scratch face-centred resistive B_phi flux
  // per-substage neighbour ghost exchange (#108/[A1], wired by #113/[A6]): owns a unique
  // MPI communicator + buffers sized to the single B_phi variable, plus coarse scratch
  // for the SMR/AMR restrict/prolong path.  Built only when `pin` is supplied; nullptr
  // (and the exchange skipped) for a legacy single-block-only construction.
  MeshBoundaryValuesCC *pbval_;
  DvceArray5D<Real> coarse_;    // coarse-mesh scratch for the SMR/AMR c/f exchange path
  // conservative fine->coarse flux correction at AMR/SMR level boundaries (#33); built
  // only on a multilevel mesh, nullptr otherwise -> no-op on a uniform grid.
  MeshBoundaryValuesCC *pbval_flux_;
  bool variable_eta_ = false;   // #207: variable-eta (harmonic + curl form) mode
  Real last_repair_fraction_ = 0.0;   // #280 repair diagnostic (last super-step)
  // #276: fixed outer-x1 ghost values (Dirichlet, from the driven b0 boundary) used by
  // ApplyBoundary when driven_outer_ is on; empty (1^5) otherwise.
  bool driven_outer_ = false;
  bool outer_vacuum_ = false;
  DvceArray5D<Real> outer_ghost_;
  DvceArray5D<Real> inner_ghost_;   // #295: annulus inner-x1 ghost (from b0)
};

#endif  // DIFFUSION_RESISTIVE_BPHI_OPERATOR_HPP_
