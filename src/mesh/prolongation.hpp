#ifndef MESH_PROLONGATION_HPP_
#define MESH_PROLONGATION_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file prolongation.hpp
//! \brief prolongation operators for cell-centered and face-centered variables,
//! implemented as inline functions so they can be used both in Bval and AMR functions.

#include "z4c/z4c.hpp"
#include "coordinates/coord_geometry.hpp"

//----------------------------------------------------------------------------------------
//! \fn ProlongCC()
//! \brief 2nd-order (piecewise-linear) prolongation operator for cell-centered variables

KOKKOS_INLINE_FUNCTION
void ProlongCC(const int m, const int v, const int k, const int j, const int i,
               const int fk, const int fj, const int fi,
               const bool multi_d, const bool three_d,
               const DvceArray5D<Real> &ca, const DvceArray5D<Real> &a) {
  // calculate x1-gradient using the min-mod limiter
  Real dl = ca(m,v,k,j,i  ) - ca(m,v,k,j,i-1);
  Real dr = ca(m,v,k,j,i+1) - ca(m,v,k,j,i  );
  Real dvar1 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));

  // calculate x2-gradient using the min-mod limiter
  Real dvar2 = 0.0;
  if (multi_d) {
    dl = ca(m,v,k,j  ,i) - ca(m,v,k,j-1,i);
    dr = ca(m,v,k,j+1,i) - ca(m,v,k,j  ,i);
    dvar2 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  // calculate x1-gradient using the min-mod limiter
  Real dvar3 = 0.0;
  if (three_d) {
    dl = ca(m,v,k  ,j,i) - ca(m,v,k-1,j,i);
    dr = ca(m,v,k+1,j,i) - ca(m,v,k  ,j,i);
    dvar3 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  // interpolate to the finer grid
  a(m,v,fk,fj,fi  ) = ca(m,v,k,j,i) - dvar1 - dvar2 - dvar3;
  a(m,v,fk,fj,fi+1) = ca(m,v,k,j,i) + dvar1 - dvar2 - dvar3;
  if (multi_d) {
    a(m,v,fk,fj+1,fi  ) = ca(m,v,k,j,i) - dvar1 + dvar2 - dvar3;
    a(m,v,fk,fj+1,fi+1) = ca(m,v,k,j,i) + dvar1 + dvar2 - dvar3;
  }
  if (three_d) {
    a(m,v,fk+1,fj  ,fi  ) = ca(m,v,k,j,i) - dvar1 - dvar2 + dvar3;
    a(m,v,fk+1,fj  ,fi+1) = ca(m,v,k,j,i) + dvar1 - dvar2 + dvar3;
    if (multi_d) {  // x2 inactive in the 2D (r,z) mode (ADR-0016)
      a(m,v,fk+1,fj+1,fi  ) = ca(m,v,k,j,i) - dvar1 + dvar2 + dvar3;
      a(m,v,fk+1,fj+1,fi+1) = ca(m,v,k,j,i) + dvar1 + dvar2 + dvar3;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongFCSharedX1Face()
//! \brief 2nd-order (piecewise-linear) prolongation operator for face-centered variables
//! on shared X1-faces between fine and coarse cells

KOKKOS_INLINE_FUNCTION
void ProlongFCSharedX1Face(const int m, const int k, const int j, const int i,
                   const int fk, const int fj, const int fi,
                   const bool multi_d, const bool three_d,
                   const DvceArray4D<Real> &cbx1f, const DvceArray4D<Real> &bx1f) {
  // Prolongate b.x1f (v=0) by interpolating in x2/x3
  Real dvar2 = 0.0;
  if (multi_d) {
    Real dl = cbx1f(m,k,j  ,i) - cbx1f(m,k,j-1,i);
    Real dr = cbx1f(m,k,j+1,i) - cbx1f(m,k,j  ,i);
    dvar2 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  Real dvar3 = 0.0;
  if (three_d) {
    Real dl = cbx1f(m,k  ,j,i) - cbx1f(m,k-1,j,i);
    Real dr = cbx1f(m,k+1,j,i) - cbx1f(m,k  ,j,i);
    dvar3 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  bx1f(m,fk,fj,fi) = cbx1f(m,k,j,i) - dvar2 - dvar3;
  if (multi_d) {
    bx1f(m,fk,fj+1,fi) = cbx1f(m,k,j,i) + dvar2 - dvar3;
  }
  if (three_d) {
    bx1f(m,fk+1,fj  ,fi) = cbx1f(m,k,j,i) - dvar2 + dvar3;
    if (multi_d) {  // x2 inactive in the 2D (r,z) mode (ADR-0016)
      bx1f(m,fk+1,fj+1,fi) = cbx1f(m,k,j,i) + dvar2 + dvar3;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongFCSharedX2Face()
//! \brief 2nd-order (piecewise-linear) prolongation operator for face-centered variables
//! on shared X2-faces between fine and coarse cells

KOKKOS_INLINE_FUNCTION
void ProlongFCSharedX2Face(const int m, const int k, const int j, const int i,
                   const int fk, const int fj, const int fi,
                   const bool three_d,
                   const DvceArray4D<Real> &cbx2f, const DvceArray4D<Real> &bx2f) {
  // Prolongate b.x2f (v=1) by interpolating in x1/x3
  Real dl = cbx2f(m,k,j,i  ) - cbx2f(m,k,j,i-1);
  Real dr = cbx2f(m,k,j,i+1) - cbx2f(m,k,j,i  );
  Real dvar1 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));

  Real dvar3 = 0.0;
  if (three_d) {
    dl = cbx2f(m,k  ,j,i) - cbx2f(m,k-1,j,i);
    dr = cbx2f(m,k+1,j,i) - cbx2f(m,k  ,j,i);
    dvar3 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  bx2f(m,fk  ,fj,fi  ) = cbx2f(m,k,j,i) - dvar1 - dvar3;
  bx2f(m,fk  ,fj,fi+1) = cbx2f(m,k,j,i) + dvar1 - dvar3;
  if (three_d) {
    bx2f(m,fk+1,fj,fi  ) = cbx2f(m,k,j,i) - dvar1 + dvar3;
    bx2f(m,fk+1,fj,fi+1) = cbx2f(m,k,j,i) + dvar1 + dvar3;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongFCSharedX3Face()
//! \brief 2nd-order (piecewise-linear) prolongation operator for face-centered variables
//! on shared X3-faces between fine and coarse cells

KOKKOS_INLINE_FUNCTION
void ProlongFCSharedX3Face(const int m, const int k, const int j, const int i,
                   const int fk, const int fj, const int fi,
                   const bool multi_d,
                   const DvceArray4D<Real> &cbx3f, const DvceArray4D<Real> &bx3f) {
  // Prolongate b.x3f (v=2) by interpolating in x1/x2
  Real dl = cbx3f(m,k,j,i  ) - cbx3f(m,k,j,i-1);
  Real dr = cbx3f(m,k,j,i+1) - cbx3f(m,k,j,i  );
  Real dvar1 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));

  Real dvar2 = 0.0;
  if (multi_d) {
    dl = cbx3f(m,k,j  ,i) - cbx3f(m,k,j-1,i);
    dr = cbx3f(m,k,j+1,i) - cbx3f(m,k,j  ,i);
    dvar2 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  }

  bx3f(m,fk,fj  ,fi  ) = cbx3f(m,k,j,i) - dvar1 - dvar2;
  bx3f(m,fk,fj  ,fi+1) = cbx3f(m,k,j,i) + dvar1 - dvar2;
  if (multi_d) {
    bx3f(m,fk,fj+1,fi  ) = cbx3f(m,k,j,i) - dvar1 + dvar2;
    bx3f(m,fk,fj+1,fi+1) = cbx3f(m,k,j,i) + dvar1 + dvar2;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongFCSharedX3FaceRZ()
//! \brief 2D axisymmetric (r,z) (ADR-0016, issue #247) prolongation of b.x3f = B_z on
//! shared X3-faces between fine and coarse cells, conservative in the magnetic FLUX.
//!
//! An x3-face of the (r,z) mesh is an annulus of area A = r_c*dr*dphi (r_c = cell-center
//! radius), so the two fine faces that tile a coarse face have DIFFERENT areas
//! A_in < A_out.
//! The Cartesian linear interpolation b_c -/+ d is then not flux-conservative
//! (A_in*b_in + A_out*b_out = A_c*b_c + d*(A_out - A_in)), which would leave a div(B)
//! residual in the fine cells.  Using the area fractions w_in = A_in/A_c,
//! w_out = A_out/A_c (w_in + w_out = 1) the fine fields b_in = b_c - 2*d*w_out,
//! b_out = b_c + 2*d*w_in carry
//! exactly the coarse flux for any slope d, keep a uniform field uniform, and reduce to
//! b_c -/+ d when w_in = w_out = 1/2.  The x1-slope d is the same min-mod slope as the
//! Cartesian operator.  win = A_in/(A_in + A_out) with A = 1/2(r_out^2 - r_in^2) the
//! annulus areas of the two fine faces (Face3Area per unit dphi).

KOKKOS_INLINE_FUNCTION
void ProlongFCSharedX3FaceRZ(const int m, const int k, const int j, const int i,
                   const int fk, const int fj, const int fi, const Real win,
                   const DvceArray4D<Real> &cbx3f, const DvceArray4D<Real> &bx3f) {
  Real dl = cbx3f(m,k,j,i  ) - cbx3f(m,k,j,i-1);
  Real dr = cbx3f(m,k,j,i+1) - cbx3f(m,k,j,i  );
  Real dvar1 = 0.125*(SIGN(dl) + SIGN(dr))*fmin(fabs(dl), fabs(dr));
  Real wout = 1.0 - win;
  bx3f(m,fk,fj,fi  ) = cbx3f(m,k,j,i) - 2.0*dvar1*wout;
  bx3f(m,fk,fj,fi+1) = cbx3f(m,k,j,i) + 2.0*dvar1*win;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongFCInternalRZ()
//! \brief 2D axisymmetric (r,z) (ADR-0016, issue #247) divergence-preserving prolongation
//! of the face fields on the internal faces of the 2x2 fine cells of one coarse cell.
//!
//! The (x1,x3)-plane analog of the #38 (r,phi) Balsara branch of ProlongFCInternal: the
//! Toth & Roe (JCP 180, 736 (2002)) construction is carried out on the magnetic FLUXES
//!   Phi1 = r*dz*dphi*B_r   (x1-face at radius r),
//!   Phi3 = rc*dr*dphi*B_z  (x3-face of the fine column with cell-center radius rc),
//! where it is metric-agnostic (Balsara, JCP 174, 614 (2001)):
//!   Phi1(mid,b) = (Phi1(in,b) + Phi1(out,b))/2 + (dPhi3(col 1) - dPhi3(col 0))/4
//!   Phi3(a,mid) = (Phi3(a,bot) + Phi3(a,top))/2
//!               + (Phi1(in,0) - Phi1(out,0) - Phi1(in,1) + Phi1(out,1))/4
//! with dPhi3(col a) = Phi3(a,top) - Phi3(a,bot).  Summing the fluxes of each fine cell
//! gives 1/4 of the coarse-cell flux sum, so a div-free coarse cell yields 4 div-free
//! fine cells to round-off under the cylindrical FV div(B).  dphi cancels; dividing by
//! the face areas recovers the fields.  rm/rmid/rp are the inner/internal/outer fine
//! x1-face radii and dx3f = dz the fine cell width; the annulus area
//! 1/2(r_out^2 - r_in^2) equals rc*dr.  B_phi has no internal face in this mode (x2 is
//! not refined).  In the Cartesian limit (all radii equal, areas r*dr) it is the
//! Cartesian 2D formula with aspect dr/dz.

KOKKOS_INLINE_FUNCTION
void ProlongFCInternalRZ(const int m, const int fk, const int fj, const int fi,
                         const DvceFaceFld4D<Real> &b, const Real rm, const Real rmid,
                         const Real rp, const Real dx3f) {
  // x3-face (annulus) areas of the inner/outer fine columns, per unit dphi, written
  // exactly as Face3Area so the fine cells are div-free under the FV div(B) operator
  Real a30 = 0.5*(rmid*rmid - rm*rm);
  Real a31 = 0.5*(rp*rp - rmid*rmid);
  // known fluxes (common factor dphi dropped): Phi1 = r*dz*B_r, Phi3 = a3*B_z
  Real f1i0 = rm*dx3f*b.x1f(m,fk  ,fj,fi  );   // inner x1-face, lower z row
  Real f1o0 = rp*dx3f*b.x1f(m,fk  ,fj,fi+2);   // outer x1-face, lower z row
  Real f1i1 = rm*dx3f*b.x1f(m,fk+1,fj,fi  );   // inner x1-face, upper z row
  Real f1o1 = rp*dx3f*b.x1f(m,fk+1,fj,fi+2);   // outer x1-face, upper z row
  Real f3b0 = a30*b.x3f(m,fk  ,fj,fi  );       // bottom x3-face, inner column
  Real f3t0 = a30*b.x3f(m,fk+2,fj,fi  );       // top x3-face, inner column
  Real f3b1 = a31*b.x3f(m,fk  ,fj,fi+1);       // bottom x3-face, outer column
  Real f3t1 = a31*b.x3f(m,fk+2,fj,fi+1);       // top x3-face, outer column
  Real t1 = 0.25*((f3t1 - f3b1) - (f3t0 - f3b0));
  Real t3 = 0.25*(f1i0 - f1o0 - f1i1 + f1o1);
  b.x1f(m,fk  ,fj,fi+1) = (0.5*(f1i0 + f1o0) + t1)/(rmid*dx3f);
  b.x1f(m,fk+1,fj,fi+1) = (0.5*(f1i1 + f1o1) + t1)/(rmid*dx3f);
  b.x3f(m,fk+1,fj,fi  ) = (0.5*(f3b0 + f3t0) + t3)/a30;
  b.x3f(m,fk+1,fj,fi+1) = (0.5*(f3b1 + f3t1) + t3)/a31;
  return;
}

//----------------------------------------------------------------------------------------
//! \fn ProlongInternalFC()
//! \brief 2nd-order prolongation operator for face-centered variables on internal edges
//! of new fine cells within one coarse cell using divergence-preserving interpolation
//! scheme of Toth & Roe, JCP 180, 736 (2002).
//!
//! Cartesian (#374): Toth & Roe build the interpolant from a divergence-free polynomial
//! reconstruction in physical coordinates, so the cross terms carry the fine cell aspect
//! ratios.  Equivalently it is the unit-cube formula applied to the face FLUXES
//! Phi1 = dx2*dx3*B1, Phi2 = dx1*dx3*B2, Phi3 = dx1*dx2*B3 (div(B) = 0 is Sum(Phi) = 0
//! for any aspect ratio), divided by the area of the face being filled: a term built
//! from B_b that fills a B_a face is multiplied by A_b/A_a = dx_a/dx_b.  In 2D, with
//! the reconstruction B1 = a0 + ax x + ay y + axx x^2 + axy x y and div(B) = 0
//! (2 axx = -bxy), B1 at the internal face is the average of the two outer faces minus
//! axx dx^2 = + (dx/dy)/4 times the cross difference of the four B2 faces.  The formula
//! without the ratios is correct only for cubic cells (active div(B) ~2e-3 otherwise).
//! Checked by test_unit_cart_prolong_divb (fine cells div-free and quadratic div-free
//! fields reproduced exactly, for aspect ratios up to 8).  When the computed widths are
//! equal (dx1 = dx2 = dx3 bit for bit) every ratio is exactly 1.0 and the result is
//! bit-identical to the old formula; widths that differ by a few ulp (LeftEdgeX round-off
//! on some domains) change the result at round-off only.
//! dx1f/dx2f/dx3f are the FINE cell widths (dx3f is not read in 2D).
//!
//! In cylindrical (r,phi) geometry (issue #38, ADR-0004) the divergence-preserving
//! construction is carried out on the magnetic FLUXES (Phi = Area*B) rather than the bare
//! face fields: the finite-volume div(B) constraint Sum(Phi)=0 and the Toth & Roe
//! interpolation are metric-agnostic in flux variables; the geometry enters only via
//! the radial face area A1(r)=r*dphi*dz (Balsara, divergence-free AMR for MHD, JCP 174,
//! 614 (2001)).  Pass `csys=cylindrical` and the inner/mid/outer fine radial face radii
//! (rm,rmid,rp) to select the cylindrical 2D branch.
//! Only the 2D (r,phi) cylindrical case is implemented; 3D/1D cylindrical SMR/AMR is
//! gated off in the Coordinates constructor.

KOKKOS_INLINE_FUNCTION
void ProlongFCInternal(const int m, const int fk, const int fj, const int fi,
                       const bool three_d, const DvceFaceFld4D<Real> &b,
                       const Real dx1f, const Real dx2f, const Real dx3f,
                       const CoordSystem csys=CoordSystem::cartesian,
                       const Real rm=0.0, const Real rmid=0.0, const Real rp=0.0) {
  // Prolongate internal fields in 3D
  if (three_d) {
    // face-area ratios A_b/A_a = dx_a/dx_b for a B_b term that fills a B_a face (#374)
    const Real r12 = dx1f/dx2f, r13 = dx1f/dx3f;  // into x1-faces: from B2, B3
    const Real r21 = dx2f/dx1f, r23 = dx2f/dx3f;  // into x2-faces: from B1, B3
    const Real r31 = dx3f/dx1f, r32 = dx3f/dx2f;  // into x3-faces: from B1, B2
    Real Uxx  = 0.0, Vyy  = 0.0, Wzz  = 0.0;
    Real Uxyz = 0.0, Vxyz = 0.0, Wxyz = 0.0;
    for (int jj=0; jj<2; jj++) {
      int jsgn = 2*jj - 1;
      int fjj  = fj + jj, fjp = fj + 2*jj;
      for (int ii=0; ii<2; ii++) {
        int isgn = 2*ii - 1;
        int fii = fi + ii, fip = fi + 2*ii;
        Uxx += isgn*(jsgn*r12*(b.x2f(m,fk  ,fjp,fii) + b.x2f(m,fk+1,fjp,fii)) +
                          r13*(b.x3f(m,fk+2,fjj,fii) - b.x3f(m,fk  ,fjj,fii)));

        Vyy += jsgn*(     r23*(b.x3f(m,fk+2,fjj,fii) - b.x3f(m,fk  ,fjj,fii)) +
                     isgn*r21*(b.x1f(m,fk  ,fjj,fip) + b.x1f(m,fk+1,fjj,fip)));

        Wzz +=       isgn*r31*(b.x1f(m,fk+1,fjj,fip) - b.x1f(m,fk  ,fjj,fip)) +
                     jsgn*r32*(b.x2f(m,fk+1,fjp,fii) - b.x2f(m,fk  ,fjp,fii));

        Uxyz += isgn*jsgn*(b.x1f(m,fk+1,fjj,fip) - b.x1f(m,fk  ,fjj,fip));
        Vxyz += isgn*jsgn*(b.x2f(m,fk+1,fjp,fii) - b.x2f(m,fk  ,fjp,fii));
        Wxyz += isgn*jsgn*(b.x3f(m,fk+2,fjj,fii) - b.x3f(m,fk  ,fjj,fii));
      }
    }
    Uxx *= 0.125;  Vyy *= 0.125;  Wzz *= 0.125;
    Uxyz *= 0.0625; Vxyz *= 0.0625; Wxyz *= 0.0625;
    // the mixed terms, scaled to the face they fill
    const Real Vxyz1 = r12*Vxyz, Wxyz1 = r13*Wxyz;  // into x1-faces
    const Real Uxyz2 = r21*Uxyz, Wxyz2 = r23*Wxyz;  // into x2-faces
    const Real Uxyz3 = r31*Uxyz, Vxyz3 = r32*Vxyz;  // into x3-faces

    b.x1f(m,fk  ,fj  ,fi+1) = 0.5*(b.x1f(m,fk  ,fj  ,fi  ) + b.x1f(m,fk  ,fj  ,fi+2))
                            + Uxx - Vxyz1 - Wxyz1;
    b.x1f(m,fk  ,fj+1,fi+1) = 0.5*(b.x1f(m,fk  ,fj+1,fi  ) + b.x1f(m,fk  ,fj+1,fi+2))
                            + Uxx - Vxyz1 + Wxyz1;
    b.x1f(m,fk+1,fj  ,fi+1) = 0.5*(b.x1f(m,fk+1,fj  ,fi  ) + b.x1f(m,fk+1,fj  ,fi+2))
                            + Uxx + Vxyz1 - Wxyz1;
    b.x1f(m,fk+1,fj+1,fi+1) = 0.5*(b.x1f(m,fk+1,fj+1,fi  ) + b.x1f(m,fk+1,fj+1,fi+2))
                            + Uxx + Vxyz1 + Wxyz1;
    b.x2f(m,fk  ,fj+1,fi  ) = 0.5*(b.x2f(m,fk  ,fj  ,fi  ) + b.x2f(m,fk  ,fj+2,fi  ))
                            + Vyy - Uxyz2 - Wxyz2;
    b.x2f(m,fk  ,fj+1,fi+1) = 0.5*(b.x2f(m,fk  ,fj  ,fi+1) + b.x2f(m,fk  ,fj+2,fi+1))
                            + Vyy - Uxyz2 + Wxyz2;
    b.x2f(m,fk+1,fj+1,fi  ) = 0.5*(b.x2f(m,fk+1,fj  ,fi  ) + b.x2f(m,fk+1,fj+2,fi  ))
                            + Vyy + Uxyz2 - Wxyz2;
    b.x2f(m,fk+1,fj+1,fi+1) = 0.5*(b.x2f(m,fk+1,fj  ,fi+1) + b.x2f(m,fk+1,fj+2,fi+1))
                            + Vyy + Uxyz2 + Wxyz2;
    b.x3f(m,fk+1,fj  ,fi  ) = 0.5*(b.x3f(m,fk+2,fj  ,fi  ) + b.x3f(m,fk  ,fj  ,fi  ))
                            + Wzz - Uxyz3 - Vxyz3;
    b.x3f(m,fk+1,fj  ,fi+1) = 0.5*(b.x3f(m,fk+2,fj  ,fi+1) + b.x3f(m,fk  ,fj  ,fi+1))
                            + Wzz - Uxyz3 + Vxyz3;
    b.x3f(m,fk+1,fj+1,fi  ) = 0.5*(b.x3f(m,fk+2,fj+1,fi  ) + b.x3f(m,fk  ,fj+1,fi  ))
                            + Wzz + Uxyz3 - Vxyz3;
    b.x3f(m,fk+1,fj+1,fi+1) = 0.5*(b.x3f(m,fk+2,fj+1,fi+1) + b.x3f(m,fk  ,fj+1,fi+1))
                            + Wzz + Uxyz3 + Vxyz3;

  // Prolongate internal fields in 2D (aspect ratios as in 3D, #374)
  } else if (csys == CoordSystem::cartesian) {
    Real tmp1 = 0.25*(dx1f/dx2f)*(b.x2f(m,fk,fj+2,fi+1) - b.x2f(m,fk,fj,  fi+1)
                                - b.x2f(m,fk,fj+2,fi  ) + b.x2f(m,fk,fj,  fi  ));
    Real tmp2 = 0.25*(dx2f/dx1f)*(b.x1f(m,fk,fj,  fi  ) - b.x1f(m,fk,fj,  fi+2)
                                - b.x1f(m,fk,fj+1,fi  ) + b.x1f(m,fk,fj+1,fi+2));
    b.x1f(m,fk,fj  ,fi+1) = 0.5*(b.x1f(m,fk,fj,  fi  ) + b.x1f(m,fk,fj,  fi+2)) + tmp1;
    b.x1f(m,fk,fj+1,fi+1) = 0.5*(b.x1f(m,fk,fj+1,fi  ) + b.x1f(m,fk,fj+1,fi+2)) + tmp1;
    b.x2f(m,fk,fj+1,fi  ) = 0.5*(b.x2f(m,fk,fj,  fi  ) + b.x2f(m,fk,fj+2,fi  )) + tmp2;
    b.x2f(m,fk,fj+1,fi+1) = 0.5*(b.x2f(m,fk,fj,  fi+1) + b.x2f(m,fk,fj+2,fi+1)) + tmp2;

  // Prolongate internal fields in 2D cylindrical (r,phi): divergence-preserving Balsara
  // prolongation in flux variables.  The radial face flux is Phi1 = r*dphi*B_r, so the
  // bounding radial fields are r-weighted before the Toth & Roe combination and the
  // internal radial field is recovered by dividing the prolonged flux by the mid radius
  // rmid.  This reduces to the Cartesian branch when rm=rmid=rp and dx1f=dx2f, and (given
  // a finite-volume div-free coarse cell) makes each of the 4 fine cells div-free to
  // round-off under the cylindrical div(B) operator.
  } else {
    Real bxA  = b.x1f(m,fk,fj,  fi  );  // B_r at inner radius rm, lower-phi row
    Real bxA2 = b.x1f(m,fk,fj,  fi+2);  // B_r at outer radius rp, lower-phi row
    Real bxB1 = b.x1f(m,fk,fj+1,fi  );  // B_r at inner radius rm, upper-phi row
    Real bxB2 = b.x1f(m,fk,fj+1,fi+2);  // B_r at outer radius rp, upper-phi row
    Real byC  = b.x2f(m,fk,fj,  fi  );  // B_phi lower face, inner-r cell
    Real byC2 = b.x2f(m,fk,fj,  fi+1);  // B_phi lower face, outer-r cell
    Real byD1 = b.x2f(m,fk,fj+2,fi  );  // B_phi upper face, inner-r cell
    Real byD2 = b.x2f(m,fk,fj+2,fi+1);  // B_phi upper face, outer-r cell
    Real rr = dx1f/dx2f;                // dr/dphi (radial-face flux <-> azimuthal-face)
    Real ri = dx2f/dx1f;                // dphi/dr
    Real t1 = 0.25*rr*(byD2 - byC2 - byD1 + byC);
    Real t2 = 0.25*ri*(rm*bxA - rp*bxA2 - rm*bxB1 + rp*bxB2);
    b.x1f(m,fk,fj  ,fi+1) = (0.5*(rm*bxA  + rp*bxA2) + t1)/rmid;
    b.x1f(m,fk,fj+1,fi+1) = (0.5*(rm*bxB1 + rp*bxB2) + t1)/rmid;
    b.x2f(m,fk,fj+1,fi  ) = 0.5*(byC  + byD1) + t2;
    b.x2f(m,fk,fj+1,fi+1) = 0.5*(byC2 + byD2) + t2;
  }
  return;
}

template <int NGHOST>
KOKKOS_INLINE_FUNCTION
Real ProlongInterpolation(const int m, const int v, int k, int j, int i,
                            const int nx1, const int nx2, const int nx3,
                            const bool offsetk, const bool offsetj, const bool offseti,
                        const DvceArray5D<Real> &ca, const DualArray3D<Real> &weights) {
  // interpolated value at new grid point
  Real ivals = 0;

  for (int kk=0; kk<NGHOST+1; kk++) {
    for (int jj=0; jj<NGHOST+1; jj++) {
      for (int ii=0; ii<NGHOST+1; ii++) {
        int wghti = (offseti) ? NGHOST-ii : ii;
        int wghtj = (offsetj) ? NGHOST-jj : jj;
        int wghtk = (offsetk) ? NGHOST-kk : kk;
        ivals += weights.d_view(wghtk,wghtj,wghti)*ca(m,v,
                    k-NGHOST/2+kk,j-NGHOST/2+jj,i-NGHOST/2+ii);
      }
    }
  }

  return ivals;
}

//----------------------------------------------------------------------------------------
//! \fn HighOrderProlongCC()
//! \brief high-order prolongation operator for cell-centered variables

template <int NGHOST>
KOKKOS_INLINE_FUNCTION
void HighOrderProlongCC(const int m, const int v, const int k, const int j, const int i,
               const int fk, const int fj, const int fi, const int nx1, const int nx2,
               const int nx3, const DvceArray5D<Real> &ca, const DvceArray5D<Real> &a,
               const DualArray3D<Real> &weights) {
  // stencil size for interpolator
  a(m,v,fk  ,fj  ,fi  ) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                        false,false,false, ca, weights);
  a(m,v,fk  ,fj  ,fi+1) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                        false,false, true, ca, weights);
  a(m,v,fk  ,fj+1,fi  ) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                        false, true,false, ca, weights);
  a(m,v,fk  ,fj+1,fi+1) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                        false, true, true, ca, weights);
  a(m,v,fk+1,fj  ,fi  ) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                         true,false,false, ca, weights);
  a(m,v,fk+1,fj  ,fi+1) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                         true,false, true, ca, weights);
  a(m,v,fk+1,fj+1,fi  ) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                         true, true,false, ca, weights);
  a(m,v,fk+1,fj+1,fi+1) = ProlongInterpolation<NGHOST>(m,v,k,j,i, nx1, nx2, nx3,
                                                         true, true, true, ca, weights);
  return;
}

#endif // MESH_PROLONGATION_HPP_

