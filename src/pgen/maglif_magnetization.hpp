#ifndef PGEN_MAGLIF_MAGNETIZATION_HPP_
#define PGEN_MAGLIF_MAGNETIZATION_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file maglif_magnetization.hpp
//! \brief Axial premagnetization helpers for the maglif pgen (issue #237, B5/B6):
//!  the SI (tesla) -> code-unit conversion of the uniform initial B_z, and the fuel
//!  magnetization diagnostic BR of Ellison et al. 2025 (arXiv:2504.10760) Eq. 17,
//!
//!      BR = Phi_z / (pi R) = (2/R) int_0^R r B_z dr,
//!
//!  where Phi_z is the axial magnetic flux threading the fuel and R the fuel radius.
//!
//!  FUEL REGION.  The fuel is tagged by a passive-scalar mass fraction f = s/rho (the
//!  `<problem> fuel_scalar` tracer: f = 1 in the initial fuel, 0 elsewhere, advected with
//!  the flow).  Per unit axial length, the fuel cross-section and the axial flux
//!  through it are the f-weighted cylindrical integrals
//!      A = int f dA,       Phi_z = int f B_z dA,       R = sqrt(A/pi),
//!  so for a sharp fuel column (f = 1 for r < R) these are exactly pi R^2 and
//!  int_0^R 2 pi r B_z dr, and BR = Phi_z/(pi R) is Eq. 17.  The integrals are taken over
//!  the whole (r, phi, z) mesh, then normalised to one full turn (x 2 pi/Delta-phi)
//!  and one unit of axial length (/L_z): on an axially resolved run they are the axial
//!  MEANS of the per-z cross-section and flux (so BR is Phi/(pi R) of the mean column,
//!  not the axial mean of BR(z)).  In continuum ideal MHD with a sharp fuel/liner
//!  contact the fuel flux is a Lagrangian invariant (flux freezing), so
//!  Phi_z(t) = Phi_z(0) and BR(t) R(t) = B_z0 R_0^2.
//!
//!  BIAS AND RESOLUTION.  f is a MASS fraction, so a mixed contact cell (fuel ~100-2600x
//!  lighter than the liner) counts with a weight far below its fuel VOLUME fraction:
//!  the f-weighted area and flux are biased LOW, and the numerical mixing of B_z across
//!  the contact loses fuel flux as the fuel converges.  This is the species-fraction
//!  definition an Eulerian code uses (FLASH tags the fuel by mass fraction too); the
//!  error is a resolution effect that converges (order ~0.6-0.7).  On the #237 1-D deck
//!  (maglif_bz_flux, convergence ratio ~5) BR*R falls below B_z0 R_0^2 by 29% / 19% /
//!  12% on 256 / 512 / 1024 zones, and R is 4-7% below the Lagrangian fuel radius.  At
//!  B5 stagnation (convergence ratio 20-40) BR is therefore only meaningful at the
//!  paper-like resolution (1.5 um finest); check it with a two-grid comparison.
//!
//!  UNITS.  Code units are Heaviside-Lorentz with mu0 = 1 (CONTEXT.md, ADR-0010): the
//!  code magnetic pressure is B_code^2/2.  Equating it to the SI magnetic pressure
//!  B_T^2/(2 mu0_SI) over the code pressure unit P_unit = density_cgs*velocity_cgs^2
//!  dyn/cm^2 = 0.1*density_cgs*velocity_cgs^2 Pa gives
//!      B_code = B_T / sqrt(mu0_SI * P_unit_Pa),
//!  the field analogue of circuit::CalibrateSiDrive's current conversion (so a deck in
//!  physical units gets the same magnetic-pressure calibration for B_z as for B_phi).

#include <cmath>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coord_geometry.hpp"
#include "mhd/mhd.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace maglif_mag {

//----------------------------------------------------------------------------------------
//! \fn TeslaToCode
//! \brief Code-unit magnetic field per tesla for the (density_cgs, velocity_cgs) unit
//!  system (Heaviside-Lorentz, mu0 = 1).  See the file comment for the derivation.
inline Real TeslaToCode(Real density_cgs, Real velocity_cgs) {
  const Real mu0_si    = 4.0e-7*3.14159265358979323846;        // SI permeability
  const Real p_unit_pa = 0.1*density_cgs*velocity_cgs*velocity_cgs;  // code P unit [Pa]
  return 1.0/std::sqrt(mu0_si*p_unit_pa);
}

//----------------------------------------------------------------------------------------
//! \struct FuelMagnetization
//! \brief Global (all ranks) fuel magnetization diagnostic, normalised per full turn and
//!  per unit axial length (code units).
struct FuelMagnetization {
  Real area;    //!< fuel cross-section A = int f dA                       [code L^2]
  Real flux;    //!< axial flux through the fuel Phi_z = int f B_z dA      [code B L^2]
  Real radius;  //!< fuel radius R = sqrt(A/pi)                            [code L]
  Real br;      //!< BR = Phi_z/(pi R) = (2/R) int_0^R r B_z dr (Eq. 17)  [code B L]
};

//----------------------------------------------------------------------------------------
//! \fn ComputeFuelMagnetization
//! \brief Reduce the fuel-tracer-weighted area and axial flux over every active cell of
//!  every MeshBlock (all ranks), then form R and BR.  `fuel_scalar` is the index of the
//!  passive scalar carrying the fuel mass fraction (conserved value f*rho).  B_z is the
//!  cell-centred average of the two x3 faces, matching the CT face field.  Collective
//!  (MPI_Allreduce): every rank must call it.
inline FuelMagnetization ComputeFuelMagnetization(Mesh *pm, int fuel_scalar) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1;
  const int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;
  auto u0 = pmbp->pmhd->u0;
  auto b0 = pmbp->pmhd->b0;
  auto csys = pmbp->pcoord->coord_system;
  const int nf = pmbp->pmhd->nmhd + fuel_scalar;

  const int ni   = (ie - is + 1);
  const int nji  = (je - js + 1)*ni;
  const int nkji = (ke - ks + 1)*nji;

  Real vol_f = 0.0, psi_f = 0.0;
  Kokkos::parallel_reduce("maglif_fuel_br",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &lvol, Real &lpsi) {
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
    Real vol = CellVolume(csys, size.d_view(m).dx1, size.d_view(m).dx2,
                          size.d_view(m).dx3, rm, rp);
    Real dn = u0(m,IDN,k,j,i);
    Real f = (dn > 0.0) ? u0(m,nf,k,j,i)/dn : 0.0;
    f = fmin(fmax(f, 0.0), 1.0);                 // mass fraction in [0, 1]
    Real bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
    lvol += f*vol;
    lpsi += f*bz*vol;
  }, Kokkos::Sum<Real>(vol_f), Kokkos::Sum<Real>(psi_f));

#if MPI_PARALLEL_ENABLED
  Real loc[2] = {vol_f, psi_f};
  Real glb[2] = {0.0, 0.0};
  MPI_Allreduce(loc, glb, 2, MPI_ATHENA_REAL, MPI_SUM, MPI_COMM_WORLD);
  vol_f = glb[0];
  psi_f = glb[1];
#endif

  // normalise the mesh integrals to one full turn and one unit of axial length
  Real dphi = pm->mesh_size.x2max - pm->mesh_size.x2min;
  Real lz   = pm->mesh_size.x3max - pm->mesh_size.x3min;
  Real norm = (dphi > 0.0 && lz > 0.0) ? (2.0*M_PI/dphi)/lz : 0.0;

  FuelMagnetization fm;
  fm.area   = vol_f*norm;
  fm.flux   = psi_f*norm;
  fm.radius = std::sqrt(fmax(fm.area, 0.0)/M_PI);
  fm.br     = (fm.radius > 0.0) ? fm.flux/(M_PI*fm.radius) : 0.0;
  return fm;
}

}  // namespace maglif_mag

#endif  // PGEN_MAGLIF_MAGNETIZATION_HPP_
