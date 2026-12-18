#ifndef DRIVER_IMPLICIT_MG_HPP_
#define DRIVER_IMPLICIT_MG_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file implicit_mg.hpp
//  \brief Geometric multigrid V-cycle preconditioner for the implicit diffusion solver
//  (#330 stage 2, ADR-0001 addendum).  The system is the one ImplicitDiffusionSolver
//  solves, written per level as
//    (A x)_i = m_i x_i + sum_f a_f (x_i - x_nb(f)),   m_i = mv_i + mb_i,
//  with mv = V/dt, mb = the Dirichlet boundary terms (2 a_f on Dirichlet faces), and
//  a_f >= 0 the face coefficients (A_f K_f), zero on physical boundary faces.  Levels:
//  - cell-centred 2:1 coarsening of every active direction inside each MeshBlock while
//    all active block sizes are even;
//  - coarse operator (rediscretisation-like, not Galerkin): mv summed over the
//    children (the coarse cell's V/dt), face coefficients and Dirichlet terms summed
//    over the children's sub-faces and halved, because the face distance doubles.  For
//    constant coefficients this equals the rediscretised operator on Cartesian faces
//    and on cylindrical r- and z-faces; on cylindrical phi-faces (a ~ dr dz/(r dphi)) it
//    is (1/r1 + 1/r2) r_c/2 times it, 4/3 next to the axis and 1 + O(dr^2/r^2) away
//    from it.  Without the factor 1/2 the coarse levels are too stiff and the V-cycle
//    loses its h-independence (Braess 1995, Computing 55, 379);
//  - prolongation P = cell-centred bilinear (trilinear) interpolation, restriction
//    R = P^T (weights 1/4, 3/4, 3/4, 1/4 per direction), physical ghosts reflected with
//    sign -1 (Dirichlet) or +1 (zero flux, axis); orders m_P + m_R = 4 > 2, as needed for
//    an h-independent cell-centred V-cycle (Hemker 1990, Appl. Numer. Math. 6, 125;
//    Wesseling 1992, An Introduction to Multigrid Methods, sec. 5.3);
//  - smoother: damped Jacobi, nu pre- and nu post-sweeps with the same weight;
//  - halo exchange (faces, edges and corners, which the tensor-product transfers read)
//    before every smoothing sweep, residual, restriction and prolongation;
//  - bottom: the coarsest level of every MeshBlock gathered to every rank and solved by
//    a dense Cholesky factorisation, factored once per Setup (once per PCG solve, so
//    once per Picard pass).
// The V-cycle is a fixed symmetric positive definite linear operator (R = P^T, equal
// pre/post smoothing that converges for omega < 1 on this diagonally dominant system,
// an exact SPD bottom solve), a valid preconditioner for conjugate gradients.  It is
// symmetric to round-off: a face shared by two blocks is stored by both, from each
// block's own coordinates.
// Composite (SMR/AMR) meshes (#330 stage 3): every block coarsens by the same factor, so
// neighbouring blocks keep their 2:1 level relation on every MG level.  Smoothing and
// residuals use a sparse composite halo (BuildHalo/HaloComposite in implicit_mg.cpp):
// same-level faces copy, a fine ghost is its coarse neighbour's cell (injection) and a
// coarse ghost is the a-weighted mean of the fine cells across the face, which gives a
// symmetric, conservative level operator when the coarse face coefficient is the sum of
// the fine ones (true at level 0 by the solver's flux correction of K, and kept by the
// sum-and-halve coarsening on both sides).  The transfers are block-local (physical-
// style reflected ghosts at every block face, LocalReflect), so P and R = P^T need no
// communication at fine/coarse faces; this costs some h-independence (measured: about
// 76 to 104 iterations for 10 stiff steps, N = 64 to 1024 in 2D, docs/verification.md).
// The bottom gathers every block's coarsest cells and assembles the fine/coarse links
// from the fine side (BottomAssembleComposite).  Block sizes must be powers of two.

#include <cstdint>
#include <vector>

#include "athena.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

class MeshBlockPack;

namespace parabolic {

struct MGLevel {
  int n1, n2, n3;                  // active cells per MeshBlock
  int g1, g2, g3;                  // ghost width (1 in active directions, else 0)
  DvceArray4D<Real> x, r, y;       // (nmb, n3+2g3, n2+2g2, n1+2g1)
  DvceArray4D<Real> mv, mb, d;     // (nmb, n3, n2, n1): V/dt, Dirichlet terms, diagonal
  // faces: (nmb,n3,n2,n1+1), (nmb,n3,n2+1,n1), (nmb,n3+1,n2,n1)
  DvceArray4D<Real> a1, a2, a3;
};

//! sparse halo of one MG level on a composite mesh (see implicit_mg.cpp)
struct HaloPlan {
  struct Msg { int rank, tag, off, len; };
  int nsend = 0, nrecv = 0, nloc = 0, nrows = 0;
  DvceArray1D<int64_t> soff, goff;   // packed cells; ghost cells (element offsets)
  DvceArray1D<Real> sw, rw;          // send weights; row weights
  DvceArray1D<int> lsrc, ldst;       // same-rank copies sbuf -> rbuf
  DvceArray1D<int> rp, rpos;         // ghost rows (CSR over rbuf positions)
  DvceArray1D<Real> sbuf, rbuf;
  DvceArray1D<Real>::HostMirror hs, hr;
  std::vector<Msg> rsend, rrecv;     // remote messages
};

class ImplicitMG {
 public:
  ImplicitMG(MeshBlockPack *pp, int nu);
  ~ImplicitMG();

  //! fine level (level 0), filled by the caller before Setup()
  MGLevel &Fine() { return lev_[0]; }
  //! build the coarse operators, the diagonals and the bottom factorisation
  void Setup();
  //! z = M^-1 r on level 0: copy r into Fine().r (caller), then call Apply; the result is
  //! in Fine().x (active cells)
  void Apply();
  int nlevels() const { return static_cast<int>(lev_.size()); }
  //! reflection sign of the physical ghosts per domain side: -1 homogeneous Dirichlet,
  //! +1 zero-flux (and the cylindrical axis)
  void SetSigns(const bool dirichlet[6]) {
    for (int s = 0; s < 6; ++s) { sign_[s] = dirichlet[s] ? -1.0 : 1.0; }
  }
  int bottom_size() const { return nbot_; }

  // building blocks (public: CUDA extended lambdas may not sit in private members)
  void Exchange(int l, DvceArray4D<Real> &v);
  void LocalReflect(int l, DvceArray4D<Real> &v);
  void BuildHalo(int l);
  void HaloComposite(int l, DvceArray4D<Real> &v);
  void Halo(int l, DvceArray4D<Real> &v) {
    if (multilevel_) { HaloComposite(l, v); } else { Exchange(l, v); }
  }
  void BottomAssembleComposite(std::vector<Real> &chol);
  void Residual(int l);                  // y = r - A x
  void Jacobi(int l);                    // x += omega (r - A x)/d
  void Restrict(int l);                  // r_{l+1} = R (r_l - A_l x_l)
  void Prolong(int l);                   // x_l += P x_{l+1}
  void Coarsen(int l);                   // operator of level l+1 from level l
  void Diag(int l);
  void BottomFactor();
  void BottomSolve();
  void VCycle(int l);

 private:
  MeshBlockPack *pmy_pack;
  int nu_;
  Real omega_;
  bool x2on_, x3on_;
  std::vector<MGLevel> lev_;
  // neighbours per (block, side): local index on the same rank, or -1; remote rank/gid
  HostArray2D<int> nb_gid_, nb_rank_;
  DvceArray2D<int> nb_local_, nb_phys_;
  bool local_transfer_, multilevel_;
  std::vector<HaloPlan> plan_;
  Real sign_[6];
  // bottom: dense Cholesky factor (row-major, N x N), N = total blocks x cells per block
  int nbot_;
  std::vector<Real> chol_;            // dense assembly of the bottom matrix (setup only)
  std::vector<Real> env_;             // envelope Cholesky factor, row by row
  std::vector<size_t> eptr_;          // row q starts at env_[eptr_[q]]
  std::vector<int> efirst_, perm_;    // first column of row q; new -> old ordering
  std::vector<int> recvcounts_, displs_;
#if MPI_PARALLEL_ENABLED
  MPI_Comm comm_;
  DvceArray1D<Real> dsend_, drecv_;   // halo message buffers (grown on demand)
  DvceArray1D<Real>::HostMirror hsend_, hrecv_;
#endif
};

}  // namespace parabolic

#endif  // DRIVER_IMPLICIT_MG_HPP_
