#ifndef SRCTERMS_ALPHA_OPERATOR_HPP_
#define SRCTERMS_ALPHA_OPERATOR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file alpha_operator.hpp
//! \brief Alpha-particle energy diffusion as a parabolic::ParabolicOperator (#240,
//!  Ellison et al. 2025 sec. 2.1.1/3.6): the alpha energy density E_a (a passive scalar
//!  of the MHD conserved state) obeys
//!      dE_a/dt = div( D grad E_a )
//!  with a cell-centred coefficient D frozen over the step (computed by HEDSources from
//!  the background plasma before the superstep), face D = arithmetic mean of the two
//!  cells, and an optional sum flux limiter F -> F/(1 + |F|/(v_a E_a,face)) that caps the
//!  flux at free streaming.  The operator evolves ONLY the alpha scalar component of u0
//!  (every other component gets M = 0, the frozen background) and is advanced by the
//!  shared RKL2 integrator (parabolic::OperatorSplitStep).  Geometry enters only through
//!  the coord_geometry accessors (cylindrical r-weighting via rm/rp/x1v).
//!
//!  The diffused field is a dedicated one-variable copy of E_a (HEDSources::ApplyAlpha),
//!  so the RKL2 recursion and the per-stage exchange never touch the other conserved
//!  variables.  In a cylindrical thin wedge (axisymmetric, the default for nx2 < 8)
//!  there is no azimuthal flux, so the axis cells' r dphi does not limit the step.
//!
//!  BOUNDARIES: insulated (zero-gradient) at physical domain edges by default, then the
//!  shared multi-block/MPI/AMR neighbour exchange (SyncParabolicGhosts), as for the
//!  conduction operators.  Under SMR/AMR the face flux is corrected fine->coarse.
//!  With `<alpha> boundary = outflow` (#293) the faces whose mesh boundary flag is
//!  outflow, inflow, diode, vacuum or user (not reflect, which is often a symmetry
//!  plane; not periodic, block or the axis; never the cylindrical azimuthal faces)
//!  carry the Marshak vacuum condition of P1 transport: no alphas come back in, so the
//!  outgoing net flux is F = (v_a/2) E_w at the wall, with E_w linked to the boundary
//!  cell by a half-cell diffusive step: F = (v_a/2) E_c/(1 + v_a h/(4 D_c)) (second
//!  order; diffusion-limited, 2 D_c E_c/h, in thick cells; no loss for D = 0).  It uses
//!  v_a even when the interior flux limiter is off.  `user` walls count as open.  (The
//!  stock maglif deck is periodic in z; there only the outer radial `user` wall leaks.)

#include "athena.hpp"
#include "driver/parabolic_operator.hpp"

class MeshBlockPack;
class MeshBoundaryValuesCC;
class ParameterInput;

namespace hed {

class AlphaDiffusionOperator : public parabolic::ParabolicOperator {
 public:
  //! \brief `cons` is the diffused field (a one-variable E_a work array), `ia` the
  //! component index in it, `dcoef` the cell-centred diffusion coefficient (code units;
  //! ghosts filled by SyncCoefficient), `v_alpha` the alpha speed for the flux limiter
  //! (<= 0: no limiter), `axisym` drops the azimuthal flux, `max_stages` caps the RKL2
  //! stage count (FATAL beyond it), `v_out` > 0 turns on the outflow (free-streaming)
  //! physical boundaries with that alpha speed (#293; 0: insulated).
  AlphaDiffusionOperator(MeshBlockPack *pp, ParameterInput *pin,
                         const DvceArray5D<Real> &cons, int ia,
                         const DvceArray5D<Real> &dcoef, Real v_alpha, bool axisym,
                         int max_stages, Real v_out = 0.0);
  ~AlphaDiffusionOperator();

  void OperatorAction(const DvceArray5D<Real> &u_in,
                      DvceArray5D<Real> &rhs_out) override;
  Real ExplicitStableDt() override;
  void ApplyBoundary(DvceArray5D<Real> &u) override;

  //! \brief Give the cell coefficient array consistent ghost values: zero-gradient at
  //! physical edges, neighbour values across block (and rank) faces.
  void SyncCoefficient(DvceArray5D<Real> &d);

  //! #396: the coarse-mesh scratch (SMR/AMR), for the coarse-ghost read-back tests
  DvceArray5D<Real> &coarse() { return coarse_; }

 private:
  MeshBlockPack *pmy_pack;
  int ia_;
  DvceArray5D<Real> dcoef_;
  Real v_alpha_;
  bool axisym_;
  int max_stages_;
  Real v_out_;                    // outflow boundary alpha speed (0: insulated, #293)
  DvceFaceFld5D<Real> flx_;       // face fluxes (1 component)
  MeshBoundaryValuesCC *pbval_;   // own ghost exchange for the substages
  DvceArray5D<Real> coarse_;      // coarse scratch (SMR/AMR)
  MeshBoundaryValuesCC *pbval_flux_;  // fine->coarse flux correction (SMR/AMR)
};

}  // namespace hed

#endif  // SRCTERMS_ALPHA_OPERATOR_HPP_
