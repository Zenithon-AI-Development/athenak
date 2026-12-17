#ifndef RADIATION_FLD_FLD_MULTIGROUP_OPERATOR_HPP_
#define RADIATION_FLD_FLD_MULTIGROUP_OPERATOR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file fld_multigroup_operator.hpp
//! \brief N-group flux-limited radiation diffusion (FLD) as a
//! parabolic::ParabolicOperator, advanced operator-split by the RKL2 super-time-stepping
//! integrator (issue [17a]/#24, ADR-0001/0007).
//
// The multigroup extension of the grey FLDGreyOperator (#17, ADR-0001).  The radiation
// energy is resolved into the N photon-energy GROUPS of a tabulated multigroup opacity
// (CONTEXT.md "Group"); each group is an independent diffusing energy field
//
//     dE_g/dt = div( D_g grad E_g ),     D_g = c * lambda(R_g) / chi_g,
//
// with a PER-GROUP extinction coefficient chi_g [1/length] and a PER-GROUP Larsen flux
// limiter lambda(R_g) of the group's own dimensionless gradient R_g = |grad E_g|/(chi_g
// E_g).  The group structure (count N) and the per-group Rosseland TRANSPORT opacity come
// from the shared opacity::MultigroupOpacity table (#7, ADR-0007): chi_g = rho *
// kappa_R,g(rho, T_e) (the IONMIX mass opacity multiplied by the mass density), so in the
// optically-thick limit D_g -> c/(3 chi_g) = c/(3 rho kappa_R,g) -- the ADR-0007 consumer
// of the Rosseland transport opacity.
//
// SHAPE.  An exact multigroup clone of FLDGreyOperator.  The field is a single conserved
// array E_g(m, ig, k, j, i) carrying one energy density per group (ig in [0,N)); the
// operator evolves EVERY group component (the grey operator evolved only component 0), so
// the RKL2 5D recursion advances all N groups together over one superstep.  Each
// face-centred diffusive flux F_g = -D_g grad E_g is differenced into the evolved field
// through the shared geometry accessors (coord_geometry.hpp FluxDivX*), so the operator
// is coordinate-agnostic.  D_g depends on the LOCAL group gradient through the limiter,
// so it is recomputed per face every M(.) evaluation and the explicit stability dt is the
// min over all groups of the flux-limited diffusion limit.
//
// BACKGROUND (rho, T_e).  This slice keeps the operator STANDALONE (like the grey #17): a
// uniform background (rho, T_e) sets the per-group extinction chi_g, precomputed once
// from the table in the ctor.  The production wiring that couples chi_g to the live
// per-cell hydro state (and the point-implicit emission/absorption coupling) is the
// consuming issues (#35 multigroup point-implicit coupling, #41 radiation-hydro verify).
//
// BOUNDARY.  Mirrors FLDGreyOperator: a DIRICHLET radiation source at the inner-x1 face
// applied to EVERY group (E_g(x1min) = e_source) and ZERO-GRADIENT elsewhere; e_source<0
// makes inner-x1 zero-gradient too (an insulated box, used by the unit test's conserving
// cosine-eigenmode oracle).  Multi-block / MPI ghost exchange between substeps is left to
// the consuming issues, as in FLDGreyOperator.

#include <vector>

#include "athena.hpp"
#include "driver/parabolic_operator.hpp"
#include "opacity/multigroup_opacity.hpp"
#include "radiation_fld/fld_grey_operator.hpp"  // radiationfld::LarsenLimiter

// forward declarations
class MeshBlockPack;

//----------------------------------------------------------------------------------------
//! \class FLDMultigroupOperator
//! \brief N-group flux-limited radiation diffusion (per-group Larsen limiter, per-group
//! Rosseland D) as a ParabolicOperator.

class FLDMultigroupOperator : public parabolic::ParabolicOperator {
 public:
  //! \brief Build the multigroup FLD operator over the per-group radiation-energy field
  //! `erad` (shape (nmb, ngroups, n3, n2, n1); its var extent MUST equal table.ngroups),
  //! with code-unit light speed `c_light`, the tabulated multigroup opacity `table`
  //! (supplies the group count and per-group Rosseland transport opacity), the uniform
  //! background mass density `rho_bg` and electron temperature `te_bg` that set the
  //! per-group extinction chi_g = rho_bg * kappa_R,g(rho_bg, te_bg), the Larsen exponent
  //! `n_larsen`, and the inner-x1 Dirichlet source `e_source` (e_source < 0 => inner-x1
  //! zero-gradient).
  //! `upwind` gates the Lax-Friedrichs streaming dissipation (#215, per-group port of the
  //! grey #194 fix); 1 => on, 0 => the bare centered flux.
  FLDMultigroupOperator(MeshBlockPack *pp, ParameterInput *pin,
                        const DvceArray5D<Real> &erad,
                        const opacity::MultigroupOpacity &table, Real c_light,
                        Real rho_bg, Real te_bg, Real n_larsen, Real e_source,
                        Real e_floor = 1.0e-30, Real upwind = 1.0);
  ~FLDMultigroupOperator();

  //! \brief M(u): per-group FLD flux divergence div(D_g grad E_g) into rhs_out(ig) for
  //! every group ig; reads ghost zones of u_in.  (All components are evolved.)
  void OperatorAction(const DvceArray5D<Real> &u_in,
                      DvceArray5D<Real> &rhs_out) override;

  //! \brief Forward-Euler stability dt for the flux-limited diffusion of the current
  //! field, minimised over all groups (the most restrictive per-group D_g).
  Real ExplicitStableDt() override;

  //! \brief Dirichlet inner-x1 (radiation source) + zero-gradient ghost-zone refresh,
  //! applied to every group.
  void ApplyBoundary(DvceArray5D<Real> &u) override;

  //! \brief Post-superstep positivity projection (#197, per-group port of grey #194):
  //! floor every active-cell per-group E_g to efloor_ and accumulate the injected
  //! (floored-in) energy summed across ALL groups.
  void PostSuperstepProject(DvceArray5D<Real> &u) override;

  //! \brief Maximum principle of flux-limited diffusion (#255): per-group min/max of
  //! E_g over this rank's active cells, widened by the Dirichlet source value when
  //! `with_bc` (and the source is on).  FLD is a diffusion equation with D = c lambda/chi
  //! >= 0 and zero-gradient or Dirichlet boundaries, so its solution has no new extrema.
  bool MaximumPrincipleBounds(const DvceArray5D<Real> &u, bool with_bc,
                              std::vector<Real> &lo, std::vector<Real> &hi) override;

  //! \brief Precompute the per-group extinction chi_g = rho*kappa_R,g from the tabulated
  //! Rosseland transport opacity.  PUBLIC and NOT in the constructor on purpose: nvcc
  //! forbids an extended __device__ lambda (the par_for) whose enclosing parent function
  //! is a constructor or has private/protected access -- so this ordinary public method
  //! holds the kernel and the ctor merely calls it.
  void InitChi(const opacity::MultigroupOpacity &table, Real rho_bg, Real te_bg);

  //! \brief Switch the operator to a PER-CELL per-group extinction field
  //! chi_cell(m,g,k,j,i) (#217, the multigroup analog of grey #204): the flux kernels and
  //! the stability dt read the HARMONIC face mean of the two cells' chi_g in place of the
  //! frozen per-group scalar chi_(g), so a chi_g(rho,Te) lookup makes the dense liner
  //! opaque and the tenuous vacuum gap transparent, group by group.  The caller owns +
  //! refreshes the field (frozen over a super-step); it must be erad_mg-shaped (ghosts
  //! included, var extent == ngroups).
  void EnableLocalChi(const DvceArray5D<Real> &chi_cell) {
    chi_c_ = chi_cell;
    local_chi_ = true;
  }
  bool local_chi() const { return local_chi_; }

  // accessors (used by the verification driver / unit test)
  int ngroups() const { return ngroups_; }
  Real c_light() const { return c_; }
  Real efloor() const { return efloor_; }
  //! \brief Total energy added by the positivity floor across all PostSuperstepProject
  //! calls, summed over ALL groups (Sum of max(efloor-E_g,0)*cell_volume): the #197
  //! "accounted injection".  Rank-local (no MPI reduce); a serial diagnostic for now.
  Real injected_energy() const { return injected_energy_; }
  DvceArray1D<Real> chi() const { return chi_; }  // per-group extinction chi_g
  //! \brief Multiply the frozen chi_g by `s` (unit conversion, e.g. 1/cm -> 1/code
  //! length with a g/cc IONMIX table, #217).  Host round trip: callable from a ctor.
  void ScaleChi(Real s) {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), chi_);
    for (int g = 0; g < static_cast<int>(h.extent(0)); ++g) { h(g) *= s; }
    Kokkos::deep_copy(chi_, h);
  }
  // coarse-mesh scratch (nmb, ngroups, cn3, cn2, cn1); the SAME array the operator uses
  // per-substage (SyncParabolicGhosts) is reused by the AMR regrid restrict/prolong
  // (#111/[A4]), exposed as a non-const lvalue reference for mesh_refinement.cpp.
  DvceArray5D<Real> &coarse() { return coarse_; }

 private:
  MeshBlockPack *pmy_pack;
  DvceArray5D<Real> erad_;    // the live per-group radiation-energy field (explicit dt)
  Real c_;                    // code-unit speed of light
  Real nlarsen_;              // Larsen flux-limiter exponent n
  Real esrc_;                 // inner-x1 Dirichlet source value (<0 => zero-gradient)
  Real efloor_;               // positivity floor for E_g (#197): read-floor + projection
  Real upwind_;               // Lax-Friedrichs streaming-dissipation gate (#215); 1=on
  Real injected_energy_;      // energy added by the floor (#197), summed over groups
  int ngroups_;               // number of photon-energy groups (= table.ngroups)
  DvceArray1D<Real> chi_;     // per-group extinction chi_g = rho*kappa_R,g [1/length]
  DvceArray5D<Real> chi_c_;   // #217: per-cell per-group chi_g (EnableLocalChi)
  bool local_chi_ = false;    //   false => frozen per-group chi_ path (byte-identical)
  DvceFaceFld5D<Real> rflx_;  // scratch face-centred per-group radiative flux
  // conservative fine->coarse flux correction at AMR/SMR level boundaries (#33/#111);
  // built only on a multilevel mesh, nullptr otherwise -> no-op on a uniform grid.
  MeshBoundaryValuesCC *pbval_flux_;
  // per-substage multi-block/MPI/AMR neighbor ghost exchange for the batched per-group
  // field (#108/[A1] SyncParabolicGhosts, all groups in one exchange), with a coarse-mesh
  // scratch for SMR/AMR restriction/prolongation at fine/coarse boundaries (#111/[A4]).
  MeshBoundaryValuesCC *pbval_;
  DvceArray5D<Real> coarse_;
};

#endif  // RADIATION_FLD_FLD_MULTIGROUP_OPERATOR_HPP_
