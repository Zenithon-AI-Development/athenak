//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file implicit_mg.cpp
//! \brief Geometric multigrid V-cycle preconditioner (#330 stage 2); see implicit_mg.hpp.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mesh/nghbr_index.hpp"
#include "driver/implicit_mg.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace parabolic {

namespace {
// largest bottom system solved by the dense Cholesky factorisation
constexpr int kMaxBottom = 4096;

void AllocLevel(MGLevel &L, int nmb) {
  const int t1 = L.n1 + 2*L.g1, t2 = L.n2 + 2*L.g2, t3 = L.n3 + 2*L.g3;
  L.x = DvceArray4D<Real>("mg_x", nmb, t3, t2, t1);
  L.r = DvceArray4D<Real>("mg_r", nmb, t3, t2, t1);
  L.y = DvceArray4D<Real>("mg_y", nmb, t3, t2, t1);
  L.mv = DvceArray4D<Real>("mg_mv", nmb, L.n3, L.n2, L.n1);
  L.mb = DvceArray4D<Real>("mg_mb", nmb, L.n3, L.n2, L.n1);
  L.d = DvceArray4D<Real>("mg_d", nmb, L.n3, L.n2, L.n1);
  L.a1 = DvceArray4D<Real>("mg_a1", nmb, L.n3, L.n2, L.n1 + 1);
  L.a2 = DvceArray4D<Real>("mg_a2", nmb, L.n3, L.n2 + 1, L.n1);
  L.a3 = DvceArray4D<Real>("mg_a3", nmb, L.n3 + 1, L.n2, L.n1);
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \brief Build the level hierarchy and the neighbour tables (uniform mesh).

ImplicitMG::ImplicitMG(MeshBlockPack *pp, int nu) : pmy_pack(pp), nu_(nu), nbot_(0) {
  auto *pm = pp->pmesh;
  x2on_ = pm->multi_d;
  x3on_ = pm->three_d;
  const int nd = 1 + (x2on_ ? 1 : 0) + (x3on_ ? 1 : 0);
  // weighted-Jacobi weight with the best smoothing factor for the d-dimensional
  // Laplacian, 2d/(2d+1): 2/3 (1D), 4/5 (2D), 6/7 (3D) (Trottenberg, Oosterlee &
  // Schueller 2001, Multigrid, sec. 2.1 and 2.5 local Fourier analysis); < 1, so the
  // sweep converges for any diagonally dominant system
  omega_ = 2.0*nd/(2.0*nd + 1.0);
  const int nmb = pp->nmb_thispack;
  auto &indcs = pm->mb_indcs;
  MGLevel L0;
  L0.n1 = indcs.nx1; L0.n2 = indcs.nx2; L0.n3 = indcs.nx3;
  L0.g1 = 1; L0.g2 = x2on_ ? 1 : 0; L0.g3 = x3on_ ? 1 : 0;
  AllocLevel(L0, nmb);
  lev_.push_back(L0);
  while (true) {
    const MGLevel &f = lev_.back();
    bool even = (f.n1 % 2 == 0) && (!x2on_ || f.n2 % 2 == 0) && (!x3on_ || f.n3 % 2 == 0);
    if (!even) break;
    MGLevel c = f;
    c.n1 = f.n1/2;
    if (x2on_) c.n2 = f.n2/2;
    if (x3on_) c.n3 = f.n3/2;
    AllocLevel(c, nmb);
    lev_.push_back(c);
  }
  // neighbour tables: one neighbour per face (uniform mesh)
  nb_gid_ = HostArray2D<int>("mg_nbgid", nmb, 6);
  nb_rank_ = HostArray2D<int>("mg_nbrank", nmb, 6);
  nb_local_ = DvceArray2D<int>("mg_nblocal", nmb, 6);
  nb_phys_ = DvceArray2D<int>("mg_nbphys", nmb, 6);
  auto h_local = Kokkos::create_mirror_view(nb_local_);
  auto h_phys = Kokkos::create_mirror_view(nb_phys_);
  auto &nghbr = pp->pmb->nghbr;
  const int me = global_variable::my_rank;
  for (int m = 0; m < nmb; ++m) {
    for (int s = 0; s < 6; ++s) {
      nb_gid_(m, s) = -1; nb_rank_(m, s) = -1; h_local(m, s) = -1; h_phys(m, s) = 0;
      const int dir = s/2, sgn = (s % 2 == 0) ? -1 : 1;
      if ((dir == 1 && !x2on_) || (dir == 2 && !x3on_)) continue;
      h_phys(m, s) = 1;   // until a neighbour is found
      const int n = NeighborIndex(dir == 0 ? sgn : 0, dir == 1 ? sgn : 0,
                                  dir == 2 ? sgn : 0, 0, 0);
      // a face is physical only if no sub-slot has a neighbour (on a composite mesh a
      // coarser neighbour sits in the slot of this block's own parity)
      for (int q = 0; q < 4; ++q) {
        if (nghbr.h_view(m, n + q).gid >= 0) { h_phys(m, s) = 0; }
      }
      const NeighborBlock nb = nghbr.h_view(m, n);
      if (nb.gid < 0) continue;
      nb_gid_(m, s) = nb.gid;
      nb_rank_(m, s) = nb.rank;
      if (nb.rank == me) { h_local(m, s) = nb.gid - pm->gids_eachrank[me]; }
    }
  }
  Kokkos::deep_copy(nb_local_, h_local);
  Kokkos::deep_copy(nb_phys_, h_phys);
  for (int s = 0; s < 6; ++s) { sign_[s] = 1.0; }
  // composite (SMR/AMR) meshes: block-local transfers (no communication at the
  // fine/coarse faces) and the sparse composite halo for smoothing; uniform meshes keep
  // the exchanged bilinear transfers (stage 2)
  multilevel_ = pm->multilevel;
  local_transfer_ = multilevel_;
  if (multilevel_) {   // the composite halo maps cells by halving: power-of-two blocks
    auto pow2 = [](int n) { return n > 0 && (n & (n - 1)) == 0; };
    if (!pow2(indcs.nx1) || (x2on_ && !pow2(indcs.nx2)) || (x3on_ && !pow2(indcs.nx3))) {
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "multigrid on an SMR/AMR mesh needs power-of-two "
                  << "MeshBlock sizes" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
  }
  plan_.resize(lev_.size());
  // bottom size known here: fail at construction, not at the first solve
  {
    const MGLevel &B = lev_.back();
    nbot_ = pm->nmb_total*B.n1*B.n2*B.n3;
    if (nbot_ > kMaxBottom) {
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "multigrid bottom system has " << nbot_
                  << " unknowns (> " << kMaxBottom
                  << "): use fewer, larger power-of-two MeshBlocks" << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
  }
#if MPI_PARALLEL_ENABLED
  MPI_Comm_dup(MPI_COMM_WORLD, &comm_);
  // tags are ((local block index) x 6 + side) x 4 + sub-face: below MPI_TAG_UB (the
  // standard guarantees only >= 32767)
  {
    void *pub = nullptr;
    int flag = 0;
    MPI_Comm_get_attr(comm_, MPI_TAG_UB, &pub, &flag);
    const int tag_ub = (flag && pub != nullptr) ? *static_cast<int *>(pub) : 32767;
    // a uniform mesh uses (lid*6 + side) tags, a composite one x 4 sub-faces; the tags
    // carry the receiver's local index, so the largest block count of any rank counts
    int nmb_max = nmb;
    MPI_Allreduce(MPI_IN_PLACE, &nmb_max, 1, MPI_INT, MPI_MAX, comm_);
    if ((multilevel_ ? 24 : 6)*nmb_max > tag_ub) {
      if (me == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "multigrid halo tags exceed MPI_TAG_UB (" << tag_ub
                  << "): up to " << nmb_max << " MeshBlocks on a rank" << std::endl;
      }
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);   // every rank sees the same nmb_max
    }
  }
#endif
}

ImplicitMG::~ImplicitMG() {
#if MPI_PARALLEL_ENABLED
  MPI_Comm_free(&comm_);
#endif
}

//----------------------------------------------------------------------------------------
//! \fn LocalReflect
//! \brief One-layer halo of a level vector filled from the block's own cells (block-local
//! transfers): every ghost is the adjacent cell times sign (sign_ on physical sides,
//! +1 on internal block faces), directions in turn so edges and corners are the tensor
//! product.  Needs no communication.

void ImplicitMG::LocalReflect(int l, DvceArray4D<Real> &v) {
  MGLevel &L = lev_[l];
  const int nmb = pmy_pack->nmb_thispack;
  const int n1 = L.n1, n2 = L.n2, n3 = L.n3, g1 = L.g1, g2 = L.g2, g3 = L.g3;
  const int t1 = n1 + 2*g1, t2 = n2 + 2*g2, t3 = n3 + 2*g3;
  auto phys = nb_phys_;
  const Real sg0 = sign_[0], sg1 = sign_[1], sg2 = sign_[2], sg3 = sign_[3];
  const Real sg4 = sign_[4], sg5 = sign_[5];
  par_for("mg_lr1", DevExeSpace(), 0, nmb-1, 0, t3-1, 0, t2-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j) {
    v(m, k, j, 0) = (phys(m, 0) ? sg0 : 1.0)*v(m, k, j, g1);
    v(m, k, j, n1+g1) = (phys(m, 1) ? sg1 : 1.0)*v(m, k, j, n1-1+g1);
  });
  if (x2on_) {
    par_for("mg_lr2", DevExeSpace(), 0, nmb-1, 0, t3-1, 0, t1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int i) {
      v(m, k, 0, i) = (phys(m, 2) ? sg2 : 1.0)*v(m, k, g2, i);
      v(m, k, n2+g2, i) = (phys(m, 3) ? sg3 : 1.0)*v(m, k, n2-1+g2, i);
    });
  }
  if (x3on_) {
    par_for("mg_lr3", DevExeSpace(), 0, nmb-1, 0, t2-1, 0, t1-1,
    KOKKOS_LAMBDA(const int m, const int j, const int i) {
      v(m, 0, j, i) = (phys(m, 4) ? sg4 : 1.0)*v(m, g3, j, i);
      v(m, n3+g3, j, i) = (phys(m, 5) ? sg5 : 1.0)*v(m, n3-1+g3, j, i);
    });
  }
}

//----------------------------------------------------------------------------------------
//! \fn Exchange
//! \brief One-layer halo of a level vector, INCLUDING edges and corners, and the physical
//! ghosts: the directions are done in turn, each over the full (ghost-inclusive) extent
//! of the others, so a corner takes the diagonal neighbour's value through the face
//! neighbour's already-filled ghost.  Physical sides get ghost = sign x adjacent cell
//! (+1 zero-flux/axis, -1 homogeneous Dirichlet), the reflection the bilinear transfer
//! operators use at a wall.  Same-rank neighbours: device copy; remote: host-staged MPI
//! (tag = receiver's local block x 6 + receiver's side).

void ImplicitMG::Exchange(int l, DvceArray4D<Real> &v) {
  MGLevel &L = lev_[l];
  const int nmb = pmy_pack->nmb_thispack;
  const int n1 = L.n1, n2 = L.n2, n3 = L.n3, g1 = L.g1, g2 = L.g2, g3 = L.g3;
  const int t1 = n1 + 2*g1, t2 = n2 + 2*g2, t3 = n3 + 2*g3;
  auto nbl = nb_local_;
  auto phys = nb_phys_;
  const Real sg0 = sign_[0], sg1 = sign_[1], sg2 = sign_[2], sg3 = sign_[3];
  const Real sg4 = sign_[4], sg5 = sign_[5];
#if MPI_PARALLEL_ENABLED
  const int me = global_variable::my_rank;
  auto *pm = pmy_pack->pmesh;
#endif
  for (int dir = 0; dir < 3; ++dir) {
    if ((dir == 1 && !x2on_) || (dir == 2 && !x3on_)) continue;
    if (dir == 0) {
      par_for("mg_ex1", DevExeSpace(), 0, nmb-1, 0, t3-1, 0, t2-1,
      KOKKOS_LAMBDA(const int m, const int k, const int j) {
        const int lo = nbl(m, 0), hi = nbl(m, 1);
        if (lo >= 0) v(m, k, j, 0) = v(lo, k, j, n1-1+g1);
        if (hi >= 0) v(m, k, j, n1+g1) = v(hi, k, j, g1);
        if (phys(m, 0)) v(m, k, j, 0) = sg0*v(m, k, j, g1);
        if (phys(m, 1)) v(m, k, j, n1+g1) = sg1*v(m, k, j, n1-1+g1);
      });
    } else if (dir == 1) {
      par_for("mg_ex2", DevExeSpace(), 0, nmb-1, 0, t3-1, 0, t1-1,
      KOKKOS_LAMBDA(const int m, const int k, const int i) {
        const int lo = nbl(m, 2), hi = nbl(m, 3);
        if (lo >= 0) v(m, k, 0, i) = v(lo, k, n2-1+g2, i);
        if (hi >= 0) v(m, k, n2+g2, i) = v(hi, k, g2, i);
        if (phys(m, 2)) v(m, k, 0, i) = sg2*v(m, k, g2, i);
        if (phys(m, 3)) v(m, k, n2+g2, i) = sg3*v(m, k, n2-1+g2, i);
      });
    } else {
      par_for("mg_ex3", DevExeSpace(), 0, nmb-1, 0, t2-1, 0, t1-1,
      KOKKOS_LAMBDA(const int m, const int j, const int i) {
        const int lo = nbl(m, 4), hi = nbl(m, 5);
        if (lo >= 0) v(m, 0, j, i) = v(lo, n3-1+g3, j, i);
        if (hi >= 0) v(m, n3+g3, j, i) = v(hi, g3, j, i);
        if (phys(m, 4)) v(m, 0, j, i) = sg4*v(m, g3, j, i);
        if (phys(m, 5)) v(m, n3+g3, j, i) = sg5*v(m, n3-1+g3, j, i);
      });
    }
#if MPI_PARALLEL_ENABLED
    // remote neighbours in this direction: one layer over the full extent of the others
    const int nlay = (dir == 0) ? t3*t2 : ((dir == 1) ? t3*t1 : t2*t1);
    std::vector<int> lm, ls;
    for (int m = 0; m < nmb; ++m) {
      for (int sd = 2*dir; sd < 2*dir + 2; ++sd) {
        if (nb_gid_(m, sd) < 0 || nb_rank_(m, sd) == me) continue;
        lm.push_back(m); ls.push_back(sd);
      }
    }
    const int nmsg = static_cast<int>(lm.size());
    if (nmsg == 0) continue;
    const int tot = nmsg*nlay;
    if (static_cast<int>(dsend_.extent(0)) < tot) {   // grow once, then reuse
      Kokkos::realloc(dsend_, tot);
      Kokkos::realloc(drecv_, tot);
      hsend_ = Kokkos::create_mirror_view(dsend_);
      hrecv_ = Kokkos::create_mirror_view(drecv_);
    }
    auto dsend = dsend_, drecv = drecv_;
    for (int q = 0; q < nmsg; ++q) {
      const int m = lm[q], o = q*nlay;
      const bool up = (ls[q] % 2 == 1);
      if (dir == 0) {
        const int ii = up ? (n1-1+g1) : g1;
        par_for("mg_pk1", DevExeSpace(), 0, t3-1, 0, t2-1,
        KOKKOS_LAMBDA(const int k, const int j) {
          dsend(o + k*t2 + j) = v(m, k, j, ii);
        });
      } else if (dir == 1) {
        const int jj = up ? (n2-1+g2) : g2;
        par_for("mg_pk2", DevExeSpace(), 0, t3-1, 0, t1-1,
        KOKKOS_LAMBDA(const int k, const int i) {
          dsend(o + k*t1 + i) = v(m, k, jj, i);
        });
      } else {
        const int kk = up ? (n3-1+g3) : g3;
        par_for("mg_pk3", DevExeSpace(), 0, t2-1, 0, t1-1,
        KOKKOS_LAMBDA(const int j, const int i) {
          dsend(o + j*t1 + i) = v(m, kk, j, i);
        });
      }
    }
    auto hsend = hsend_, hrecv = hrecv_;
    Kokkos::deep_copy(hsend, dsend);
    std::vector<MPI_Request> req(2*nmsg);
    for (int q = 0; q < nmsg; ++q) {
      const int m = lm[q], sd = ls[q], o = q*nlay;
      const int rk = nb_rank_(m, sd);
      MPI_Irecv(hrecv.data() + o, nlay, MPI_ATHENA_REAL, rk, m*6 + sd, comm_, &req[2*q]);
      const int rl = nb_gid_(m, sd) - pm->gids_eachrank[rk];
      MPI_Isend(hsend.data() + o, nlay, MPI_ATHENA_REAL, rk, rl*6 + (sd ^ 1), comm_,
                &req[2*q+1]);
    }
    MPI_Waitall(2*nmsg, req.data(), MPI_STATUSES_IGNORE);
    Kokkos::deep_copy(drecv, hrecv);
    for (int q = 0; q < nmsg; ++q) {
      const int m = lm[q], o = q*nlay;
      const bool up = (ls[q] % 2 == 1);
      if (dir == 0) {
        const int ii = up ? (n1+g1) : 0;
        par_for("mg_up1", DevExeSpace(), 0, t3-1, 0, t2-1,
        KOKKOS_LAMBDA(const int k, const int j) {
          v(m, k, j, ii) = drecv(o + k*t2 + j);
        });
      } else if (dir == 1) {
        const int jj = up ? (n2+g2) : 0;
        par_for("mg_up2", DevExeSpace(), 0, t3-1, 0, t1-1,
        KOKKOS_LAMBDA(const int k, const int i) {
          v(m, k, jj, i) = drecv(o + k*t1 + i);
        });
      } else {
        const int kk = up ? (n3+g3) : 0;
        par_for("mg_up3", DevExeSpace(), 0, t2-1, 0, t1-1,
        KOKKOS_LAMBDA(const int j, const int i) {
          v(m, kk, j, i) = drecv(o + j*t1 + i);
        });
      }
    }
#endif
  }
}

//----------------------------------------------------------------------------------------
//! \fn Residual
//! \brief y = r - A x on the active cells (x ghosts exchanged by the caller).

void ImplicitMG::Residual(int l) {
  MGLevel &L = lev_[l];
  const int nmb = pmy_pack->nmb_thispack;
  const int g1 = L.g1, g2 = L.g2, g3 = L.g3;
  const bool x2 = x2on_, x3 = x3on_;
  auto x = L.x, r = L.r, y = L.y, mv = L.mv, mb = L.mb, a1 = L.a1, a2 = L.a2, a3 = L.a3;
  par_for("mg_res", DevExeSpace(), 0, nmb-1, 0, L.n3-1, 0, L.n2-1, 0, L.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int K = k+g3, J = j+g2, I = i+g1;
    const Real xc = x(m, K, J, I);
    Real ax = (mv(m, k, j, i) + mb(m, k, j, i))*xc
            + a1(m, k, j, i)*(xc - x(m, K, J, I-1))
            + a1(m, k, j, i+1)*(xc - x(m, K, J, I+1));
    if (x2) {
      ax += a2(m, k, j, i)*(xc - x(m, K, J-1, I))
            + a2(m, k, j+1, i)*(xc - x(m, K, J+1, I));
    }
    if (x3) {
      ax += a3(m, k, j, i)*(xc - x(m, K-1, J, I))
            + a3(m, k+1, j, i)*(xc - x(m, K+1, J, I));
    }
    y(m, K, J, I) = r(m, K, J, I) - ax;
  });
}

void ImplicitMG::Jacobi(int l) {
  Residual(l);
  MGLevel &L = lev_[l];
  const int nmb = pmy_pack->nmb_thispack;
  const int g1 = L.g1, g2 = L.g2, g3 = L.g3;
  const Real w = omega_;
  auto x = L.x, y = L.y, d = L.d;
  par_for("mg_jac", DevExeSpace(), 0, nmb-1, 0, L.n3-1, 0, L.n2-1, 0, L.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    x(m, k+g3, j+g2, i+g1) += w*y(m, k+g3, j+g2, i+g1)/d(m, k, j, i);
  });
}

//----------------------------------------------------------------------------------------
//! \fn Restrict / Prolong
//! \brief Cell-centred bilinear (trilinear) prolongation P: a fine cell takes 3/4 of its
//! parent and 1/4 of the parent's neighbour on its side, per active direction (tensor
//! product), with the reflected physical ghosts of Exchange at walls; restriction is its
//! transpose R = P^T, i.e. per direction the weights 1/4, 3/4, 3/4, 1/4 on the fine cells
//! 2I-1 .. 2I+2 (ghost-filled the same way, so the wall weights are exactly those of
//! P^T).  P and R are both of order 2, so m_P + m_R = 4 > 2, the condition for a
//! resolution-independent cell-centred multigrid with a rediscretised coarse operator
//! (Hemker 1990, Appl. Numer. Math. 6, 125; Wesseling 1992, An Introduction to Multigrid
//! Methods, sec. 5.3); piecewise-constant P and R (1 + 1 = 2) are not enough.

void ImplicitMG::Restrict(int l) {
  Residual(l);
  MGLevel &F = lev_[l], &C = lev_[l+1];
  if (local_transfer_) { LocalReflect(l, F.y); } else { Exchange(l, F.y); }
  const int nmb = pmy_pack->nmb_thispack;
  const int f1 = F.g1, f2 = F.g2, f3 = F.g3, c1 = C.g1, c2 = C.g2, c3 = C.g3;
  const bool x2 = x2on_, x3 = x3on_;
  auto y = F.y, rc = C.r;
  par_for("mg_rst", DevExeSpace(), 0, nmb-1, 0, C.n3-1, 0, C.n2-1, 0, C.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real w[4] = {0.25, 0.75, 0.75, 0.25};
    const int nb = x3 ? 4 : 1, nj = x2 ? 4 : 1;
    Real s = 0.0;
    for (int c = 0; c < nb; ++c) {
      const int kk = x3 ? (2*k - 1 + c + f3) : k;
      const Real wk = x3 ? w[c] : 1.0;
      for (int b = 0; b < nj; ++b) {
        const int jj = x2 ? (2*j - 1 + b + f2) : j;
        const Real wj = x2 ? w[b] : 1.0;
        for (int a = 0; a < 4; ++a) {
          s += wk*wj*w[a]*y(m, kk, jj, 2*i - 1 + a + f1);
        }
      }
    }
    rc(m, k+c3, j+c2, i+c1) = s;
  });
}

void ImplicitMG::Prolong(int l) {
  MGLevel &F = lev_[l], &C = lev_[l+1];
  if (local_transfer_) { LocalReflect(l+1, C.x); } else { Exchange(l+1, C.x); }
  const int nmb = pmy_pack->nmb_thispack;
  const int f1 = F.g1, f2 = F.g2, f3 = F.g3, c1 = C.g1, c2 = C.g2, c3 = C.g3;
  const bool x2 = x2on_, x3 = x3on_;
  auto x = F.x, xc = C.x;
  par_for("mg_prl", DevExeSpace(), 0, nmb-1, 0, F.n3-1, 0, F.n2-1, 0, F.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // parent index (ghost-offset) and the neighbouring parent on the fine cell's side
    const int I = i/2 + c1, In = I + ((i % 2) ? 1 : -1);
    const int J = x2 ? (j/2 + c2) : j, Jn = x2 ? (J + ((j % 2) ? 1 : -1)) : j;
    const int K = x3 ? (k/2 + c3) : k, Kn = x3 ? (K + ((k % 2) ? 1 : -1)) : k;
    const Real a = 0.75, b = 0.25;
    Real v = 0.0;
    if (x3) {
      if (x2) {
        v = a*(a*(a*xc(m,K,J,I) + b*xc(m,K,J,In)) + b*(a*xc(m,K,Jn,I) + b*xc(m,K,Jn,In)))
          + b*(a*(a*xc(m,Kn,J,I) + b*xc(m,Kn,J,In))
               + b*(a*xc(m,Kn,Jn,I) + b*xc(m,Kn,Jn,In)));
      } else {
        v = a*(a*xc(m,K,J,I) + b*xc(m,K,J,In)) + b*(a*xc(m,Kn,J,I) + b*xc(m,Kn,J,In));
      }
    } else if (x2) {
      v = a*(a*xc(m,K,J,I) + b*xc(m,K,J,In)) + b*(a*xc(m,K,Jn,I) + b*xc(m,K,Jn,In));
    } else {
      v = a*xc(m,K,J,I) + b*xc(m,K,J,In);
    }
    x(m, k+f3, j+f2, i+f1) += v;
  });
}

//----------------------------------------------------------------------------------------
//! \fn Coarsen
//! \brief Level l+1 operator: mv summed; mb and the face coefficients summed over the
//! sub-faces and halved (see the file comment of implicit_mg.hpp).

void ImplicitMG::Coarsen(int l) {
  MGLevel &F = lev_[l], &C = lev_[l+1];
  const int nmb = pmy_pack->nmb_thispack;
  const int s2 = x2on_ ? 2 : 1, s3 = x3on_ ? 2 : 1;
  auto fmv = F.mv, fmb = F.mb, fa1 = F.a1, fa2 = F.a2, fa3 = F.a3;
  auto cmv = C.mv, cmb = C.mb, ca1 = C.a1, ca2 = C.a2, ca3 = C.a3;
  par_for("mg_cm", DevExeSpace(), 0, nmb-1, 0, C.n3-1, 0, C.n2-1, 0, C.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real sv = 0.0, sb = 0.0;
    for (int dk = 0; dk < s3; ++dk)
      for (int dj = 0; dj < s2; ++dj)
        for (int di = 0; di < 2; ++di) {
          sv += fmv(m, s3*k+dk, s2*j+dj, 2*i+di);
          sb += fmb(m, s3*k+dk, s2*j+dj, 2*i+di);
        }
    cmv(m, k, j, i) = sv;
    cmb(m, k, j, i) = 0.5*sb;
  });
  par_for("mg_ca1", DevExeSpace(), 0, nmb-1, 0, C.n3-1, 0, C.n2-1, 0, C.n1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real s = 0.0;
    for (int dk = 0; dk < s3; ++dk)
      for (int dj = 0; dj < s2; ++dj) s += fa1(m, s3*k+dk, s2*j+dj, 2*i);
    ca1(m, k, j, i) = 0.5*s;
  });
  if (x2on_) {
    par_for("mg_ca2", DevExeSpace(), 0, nmb-1, 0, C.n3-1, 0, C.n2, 0, C.n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real s = 0.0;
      for (int dk = 0; dk < s3; ++dk)
        for (int di = 0; di < 2; ++di) s += fa2(m, s3*k+dk, 2*j, 2*i+di);
      ca2(m, k, j, i) = 0.5*s;
    });
  }
  if (x3on_) {
    par_for("mg_ca3", DevExeSpace(), 0, nmb-1, 0, C.n3, 0, C.n2-1, 0, C.n1-1,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real s = 0.0;
      for (int dj = 0; dj < s2; ++dj)
        for (int di = 0; di < 2; ++di) s += fa3(m, 2*k, s2*j+dj, 2*i+di);
      ca3(m, k, j, i) = 0.5*s;
    });
  }
}

void ImplicitMG::Diag(int l) {
  MGLevel &L = lev_[l];
  const int nmb = pmy_pack->nmb_thispack;
  const bool x2 = x2on_, x3 = x3on_;
  auto mv = L.mv, mb = L.mb, d = L.d, a1 = L.a1, a2 = L.a2, a3 = L.a3;
  par_for("mg_diag", DevExeSpace(), 0, nmb-1, 0, L.n3-1, 0, L.n2-1, 0, L.n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real s = mv(m, k, j, i) + mb(m, k, j, i) + a1(m, k, j, i) + a1(m, k, j, i+1);
    if (x2) s += a2(m, k, j, i) + a2(m, k, j+1, i);
    if (x3) s += a3(m, k, j, i) + a3(m, k+1, j, i);
    d(m, k, j, i) = s;
  });
}

//----------------------------------------------------------------------------------------
//! \fn BottomFactor
//! \brief Gather the coarsest level of every MeshBlock to every rank (gid order) and
//! factor the dense SPD matrix by Cholesky.  Each face is entered once, from the upper
//! face of the cell below it, so the assembled matrix is exactly symmetric.

void ImplicitMG::BottomFactor() {
  MGLevel &L = lev_.back();
  auto *pm = pmy_pack->pmesh;
  const int nmb = pmy_pack->nmb_thispack;
  const int c = L.n1*L.n2*L.n3;
  const int ntot = pm->nmb_total;
  nbot_ = ntot*c;   // <= kMaxBottom (checked in the constructor)
  const int nranks = global_variable::nranks;
  recvcounts_.assign(nranks, 0);
  displs_.assign(nranks, 0);
  for (int r = 0; r < nranks; ++r) {
    recvcounts_[r] = pm->nmb_eachrank[r]*c;
    displs_[r] = pm->gids_eachrank[r]*c;
  }
  const int N = nbot_;
  auto A = [&](int a, int b) -> Real & { return chol_[static_cast<size_t>(a)*N + b]; };
  if (multilevel_) {
    BottomAssembleComposite(chol_);
  } else {
    // per block record: c x (m, a1 up, a2 up, a3 up) + 3 upper neighbour gids
    const int rec = 4*c + 3;
    auto hmv = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.mv);
    auto hmb = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.mb);
    auto ha1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a1);
    auto ha2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a2);
    auto ha3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a3);
    std::vector<Real> loc(static_cast<size_t>(nmb)*rec);
    std::vector<Real> glob(static_cast<size_t>(ntot)*rec);
    for (int m = 0; m < nmb; ++m) {
      Real *p = &loc[static_cast<size_t>(m)*rec];
      for (int k = 0; k < L.n3; ++k)
        for (int j = 0; j < L.n2; ++j)
          for (int i = 0; i < L.n1; ++i) {
            const int q = (k*L.n2 + j)*L.n1 + i;
            p[4*q] = hmv(m, k, j, i) + hmb(m, k, j, i);
            p[4*q+1] = ha1(m, k, j, i+1);
            p[4*q+2] = x2on_ ? ha2(m, k, j+1, i) : 0.0;
            p[4*q+3] = x3on_ ? ha3(m, k+1, j, i) : 0.0;
          }
      p[4*c] = nb_gid_(m, 1);
      p[4*c+1] = nb_gid_(m, 3);
      p[4*c+2] = nb_gid_(m, 5);
    }
#if MPI_PARALLEL_ENABLED
    std::vector<int> rc(nranks), ds(nranks);
    for (int r = 0; r < nranks; ++r) {
      rc[r] = pm->nmb_eachrank[r]*rec;
      ds[r] = pm->gids_eachrank[r]*rec;
    }
    MPI_Allgatherv(loc.data(), nmb*rec, MPI_ATHENA_REAL, glob.data(), rc.data(),
                   ds.data(), MPI_ATHENA_REAL, comm_);
#else
    glob = loc;
#endif
    chol_.assign(static_cast<size_t>(N)*N, 0.0);
    auto link = [&](int a, int b, Real w) {
      if (b < 0 || w == 0.0) return;
      A(a, a) += w; A(b, b) += w; A(a, b) -= w; A(b, a) -= w;
    };
    for (int g = 0; g < ntot; ++g) {
      const Real *p = &glob[static_cast<size_t>(g)*rec];
      const int nb1 = static_cast<int>(p[4*c]), nb2 = static_cast<int>(p[4*c+1]);
      const int nb3 = static_cast<int>(p[4*c+2]);
      for (int k = 0; k < L.n3; ++k)
        for (int j = 0; j < L.n2; ++j)
          for (int i = 0; i < L.n1; ++i) {
            const int q = (k*L.n2 + j)*L.n1 + i, row = g*c + q;
            A(row, row) += p[4*q];
            int col = (i + 1 < L.n1) ? row + 1
                      : (nb1 >= 0 ? nb1*c + (k*L.n2 + j)*L.n1 : -1);
            link(row, col, p[4*q+1]);
            if (x2on_) {
              col = (j + 1 < L.n2) ? row + L.n1
                    : (nb2 >= 0 ? nb2*c + k*L.n2*L.n1 + i : -1);
              link(row, col, p[4*q+2]);
            }
            if (x3on_) {
              col = (k + 1 < L.n3) ? row + L.n2*L.n1
                    : (nb3 >= 0 ? nb3*c + j*L.n1 + i : -1);
              link(row, col, p[4*q+3]);
            }
          }
    }
  }
  // Envelope (profile) Cholesky after a reverse Cuthill-McKee ordering (George & Liu
  // 1981, Computer Solution of Large Sparse Positive Definite Systems, ch. 4): the fill
  // of the factor stays inside the envelope of the reordered matrix (thm 4.1.1), which
  // for these grid graphs is O(N^(1/2)) (2D) wide, so the factor costs sum_i w_i^2
  // instead of N^3/3 and the solves sum_i w_i instead of N^2.  The ordering and the
  // factor depend only on the gathered matrix, which is the same on every rank, so M^-1
  // stays independent of the decomposition.
  std::vector<std::vector<int>> adj(N);
  for (int a = 0; a < N; ++a) {
    for (int b = 0; b < N; ++b) {
      if (b != a && A(a, b) != 0.0) adj[a].push_back(b);
    }
  }
  perm_.assign(N, -1);              // new -> old
  std::vector<int> inew(N, -1);     // old -> new
  {
    std::vector<int> order;
    order.reserve(N);
    std::vector<char> seen(N, 0);
    std::vector<int> bydeg(N);
    for (int a = 0; a < N; ++a) bydeg[a] = a;
    std::stable_sort(bydeg.begin(), bydeg.end(), [&](int x, int y) {
      return adj[x].size() < adj[y].size(); });
    for (int s0 : bydeg) {          // one BFS per connected component, min-degree start
      if (seen[s0]) continue;
      size_t head = order.size();
      order.push_back(s0);
      seen[s0] = 1;
      while (head < order.size()) {
        const int v = order[head++];
        std::vector<int> nb;
        for (int w : adj[v]) {
          if (!seen[w]) { nb.push_back(w); seen[w] = 1; }
        }
        std::stable_sort(nb.begin(), nb.end(), [&](int x, int y) {
          return adj[x].size() < adj[y].size() || (adj[x].size() == adj[y].size() &&
                                                    x < y); });
        for (int w : nb) order.push_back(w);
      }
    }
    for (int q = 0; q < N; ++q) {   // reverse
      perm_[q] = order[N - 1 - q];
      inew[perm_[q]] = q;
    }
  }
  efirst_.assign(N, 0);
  eptr_.assign(N + 1, 0);
  for (int q = 0; q < N; ++q) {
    int f = q;
    for (int w : adj[perm_[q]]) f = std::min(f, inew[w]);
    efirst_[q] = f;
    eptr_[q + 1] = eptr_[q] + static_cast<size_t>(q - f + 1);
  }
  env_.assign(eptr_[N], 0.0);
  auto E = [&](int q, int k) -> Real & { return env_[eptr_[q] + (k - efirst_[q])]; };
  for (int q = 0; q < N; ++q) {
    for (int k = efirst_[q]; k <= q; ++k) E(q, k) = A(perm_[q], perm_[k]);
  }
  // row-oriented Cholesky inside the envelope (Golub & Van Loan 2013, alg. 4.2.1)
  for (int q = 0; q < N; ++q) {
    const int fq = efirst_[q];
    for (int k = fq; k < q; ++k) {
      Real t = E(q, k);
      for (int m = std::max(fq, efirst_[k]); m < k; ++m) t -= E(q, m)*E(k, m);
      E(q, k) = t/E(k, k);
    }
    Real d = E(q, q);
    for (int m = fq; m < q; ++m) d -= E(q, m)*E(q, m);
    if (!(d > 0.0)) {   // same matrix on every rank: every rank stops here
      if (global_variable::my_rank == 0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "multigrid bottom matrix is not positive definite"
                  << std::endl;
      }
      std::exit(EXIT_FAILURE);
    }
    E(q, q) = std::sqrt(d);
  }
  std::vector<Real>().swap(chol_);   // the dense assembly is no longer needed
}

void ImplicitMG::BottomSolve() {
  MGLevel &L = lev_.back();
  const int nmb = pmy_pack->nmb_thispack;
  const int c = L.n1*L.n2*L.n3, N = nbot_;
  const int g1 = L.g1, g2 = L.g2, g3 = L.g3;
  auto hr = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.r);
  std::vector<Real> loc(static_cast<size_t>(nmb)*c), b(N);
  for (int m = 0; m < nmb; ++m)
    for (int k = 0; k < L.n3; ++k)
      for (int j = 0; j < L.n2; ++j)
        for (int i = 0; i < L.n1; ++i)
          loc[m*c + (k*L.n2 + j)*L.n1 + i] = hr(m, k+g3, j+g2, i+g1);
#if MPI_PARALLEL_ENABLED
  MPI_Allgatherv(loc.data(), nmb*c, MPI_ATHENA_REAL, b.data(), recvcounts_.data(),
                 displs_.data(), MPI_ATHENA_REAL, comm_);
#else
  b = loc;
#endif
  std::vector<Real> y(N);
  for (int q = 0; q < N; ++q) y[q] = b[perm_[q]];
  for (int q = 0; q < N; ++q) {           // L y = P b
    const Real *row = &env_[eptr_[q]];
    const int fq = efirst_[q];
    Real s = y[q];
    for (int k = fq; k < q; ++k) s -= row[k - fq]*y[k];
    y[q] = s/row[q - fq];
  }
  for (int q = N - 1; q >= 0; --q) {      // L^T z = y (column sweep over the rows)
    const Real *row = &env_[eptr_[q]];
    const int fq = efirst_[q];
    y[q] /= row[q - fq];
    const Real zq = y[q];
    for (int k = fq; k < q; ++k) y[k] -= row[k - fq]*zq;
  }
  for (int q = 0; q < N; ++q) b[perm_[q]] = y[q];
  auto hx = Kokkos::create_mirror_view(L.x);
  Kokkos::deep_copy(hx, 0.0);
  const int g0 = pmy_pack->pmesh->gids_eachrank[global_variable::my_rank];
  for (int m = 0; m < nmb; ++m)
    for (int k = 0; k < L.n3; ++k)
      for (int j = 0; j < L.n2; ++j)
        for (int i = 0; i < L.n1; ++i)
          hx(m, k+g3, j+g2, i+g1) = b[(g0 + m)*c + (k*L.n2 + j)*L.n1 + i];
  Kokkos::deep_copy(L.x, hx);
}

//----------------------------------------------------------------------------------------
//! \fn Setup / VCycle / Apply

void ImplicitMG::Setup() {
  const int nl = nlevels();
  for (int l = 0; l + 1 < nl; ++l) { Coarsen(l); }
  for (int l = 0; l < nl; ++l) { Diag(l); }
  if (multilevel_) {
    for (int l = 0; l < nl; ++l) { BuildHalo(l); }
  }
  BottomFactor();
}

void ImplicitMG::VCycle(int l) {
  MGLevel &L = lev_[l];
  if (l == nlevels() - 1) { BottomSolve(); return; }
  Kokkos::deep_copy(L.x, 0.0);
  for (int s = 0; s < nu_; ++s) { Halo(l, L.x); Jacobi(l); }
  Halo(l, L.x);
  Restrict(l);
  VCycle(l + 1);
  Prolong(l);
  for (int s = 0; s < nu_; ++s) { Halo(l, L.x); Jacobi(l); }
}

void ImplicitMG::Apply() { VCycle(0); }

//----------------------------------------------------------------------------------------
//! \fn Composite meshes (SMR/AMR, #330 stage 3)
//! \brief On a composite mesh every MG level keeps the 2:1 relation between neighbouring
//! MeshBlocks of different refinement levels (each block coarsens by the same factor), so
//! one halo rule serves all levels.  For a face shared by a fine block F and a coarse
//! block C, with fine face coefficients a_t (per fine face cell t) and coarse ones
//! a_J = sum of the a_t over the fine cells t of coarse face cell J (true at level 0 by
//! the solver's flux correction of K, and kept by the sum-and-halve coarsening on both
//! sides):
//!  - F's ghost of cell t is C's cell J(t) (injection), so F's row has a_t (x_t - x_J);
//!  - C's ghost of cell J is sum_t a_t x_t / a_J, so C's row has
//!    a_J (x_J - ghost) = sum_t a_t (x_J - x_t),
//! which is the transpose of F's rows: the level operator is symmetric (to round-off) and
//! conservative.  Same-level faces copy.  The halo is a sparse map from packed messages
//! (one per neighbour relation, same-rank ones copied on the device) to ghost cells,
//! rebuilt at every Setup because the coefficients change.  Tangential index of a face
//! cell: (ta, tb) over the active tangential directions in x1, x2, x3 order; the fine
//! block's position in the coarse face is the parity of its logical location in those
//! directions; fine cell t sits under coarse cell J = (p n_t + t) / 2 per direction.

namespace {
struct FaceGeom {
  int d;            // normal direction 0, 1, 2
  int ta, tb;       // tangential directions (-1 if absent)
  int na, nb;       // tangential cell counts (1 if absent)
};
}  // namespace

static FaceGeom MakeFace(int s, const MGLevel &L, bool x2on, bool x3on) {
  FaceGeom f;
  f.d = s/2;
  int t[2] = {-1, -1}, nt = 0;
  for (int dd = 0; dd < 3; ++dd) {
    if (dd == f.d) continue;
    if ((dd == 1 && !x2on) || (dd == 2 && !x3on)) continue;
    t[nt++] = dd;
  }
  const int n[3] = {L.n1, L.n2, L.n3};
  f.ta = t[0]; f.tb = t[1];
  f.na = (f.ta >= 0) ? n[f.ta] : 1;
  f.nb = (f.tb >= 0) ? n[f.tb] : 1;
  return f;
}

// offset (in elements) of cell (i,j,k) (active coordinates; -1 / n = ghost) of block m
static int64_t CellOff(const MGLevel &L, int m, int i, int j, int k) {
  const auto &v = L.x;
  return static_cast<int64_t>(m)*v.stride(0) + static_cast<int64_t>(k + L.g3)*v.stride(1)
       + static_cast<int64_t>(j + L.g2)*v.stride(2)
       + static_cast<int64_t>(i + L.g1)*v.stride(3);
}

// (i,j,k) of face s's cell (ta-index a, tb-index b); ghost: the layer outside the block
static void FaceCell(const FaceGeom &f, int s, const MGLevel &L, int a, int b, bool ghost,
                     int c[3]) {
  const int n[3] = {L.n1, L.n2, L.n3};
  c[0] = c[1] = c[2] = 0;
  c[f.d] = (s % 2 == 0) ? (ghost ? -1 : 0) : (ghost ? n[f.d] : n[f.d] - 1);
  if (f.ta >= 0) c[f.ta] = a;
  if (f.tb >= 0) c[f.tb] = b;
}

void ImplicitMG::BuildHalo(int l) {
  MGLevel &L = lev_[l];
  auto *pm = pmy_pack->pmesh;
  const int nmb = pmy_pack->nmb_thispack;
  const int me = global_variable::my_rank;
  const int gid0 = pm->gids_eachrank[me];
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto ha1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a1);
  auto ha2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a2);
  auto ha3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a3);
  // coefficient of face s at the face cell c (block m)
  auto aface = [&](int m, int s, const int c[3]) -> Real {
    const int i = c[0], j = c[1], k = c[2];
    switch (s) {
      case 0: return ha1(m, k, j, i);
      case 1: return ha1(m, k, j, i+1);
      case 2: return ha2(m, k, j, i);
      case 3: return ha2(m, k, j+1, i);
      case 4: return ha3(m, k, j, i);
      default: return ha3(m, k+1, j, i);
    }
  };
  auto parity = [&](int gid, int dir) -> int {
    const LogicalLocation &ll = pm->lloc_eachmb[gid];
    const int32_t x = (dir == 0) ? ll.lx1 : ((dir == 1) ? ll.lx2 : ll.lx3);
    return static_cast<int>(x & 1);
  };
  struct Msg { int rank, tag, off, len; };
  std::vector<int64_t> soff;
  std::vector<Real> sw;
  std::vector<Msg> sends, recvs;
  std::map<int64_t, std::vector<std::pair<int, Real>>> rows;   // ghost -> (rpos, w)
  int nrecv = 0;
  for (int m = 0; m < nmb; ++m) {
    const int mylev = pmy_pack->pmb->mb_lev.h_view(m);
    const int mygid = gid0 + m;
    for (int s = 0; s < 6; ++s) {
      const int dir = s/2, sgn = (s % 2 == 0) ? -1 : 1;
      if ((dir == 1 && !x2on_) || (dir == 2 && !x3on_)) continue;
      const FaceGeom f = MakeFace(s, L, x2on_, x3on_);
      const int base = NeighborIndex(dir == 0 ? sgn : 0, dir == 1 ? sgn : 0,
                                     dir == 2 ? sgn : 0, 0, 0);
      std::vector<NeighborBlock> nbs;
      for (int q = 0; q < 4; ++q) {
        const NeighborBlock &nb = nghbr.h_view(m, base + q);
        if (nb.gid < 0) continue;
        bool dup = false;
        for (auto &o : nbs) {
          if (o.gid == nb.gid) { dup = true; }
        }
        if (!dup) nbs.push_back(nb);
      }
      const int rs = s ^ 1;   // the neighbour's face
      for (const NeighborBlock &nb : nbs) {
        const int nlid = nb.gid - pm->gids_eachrank[nb.rank];
        const int mylid = m;
        // ---- outgoing message (I send to nb's face rs)
        Msg o;
        o.rank = nb.rank;
        o.off = static_cast<int>(soff.size());
        if (nb.lev == mylev) {                 // same level: my face cells
          o.tag = (nlid*6 + rs)*4;
          for (int a = 0; a < f.na; ++a)
            for (int b = 0; b < f.nb; ++b) {
              int c[3]; FaceCell(f, s, L, a, b, false, c);
              soff.push_back(CellOff(L, m, c[0], c[1], c[2])); sw.push_back(1.0);
            }
        } else if (nb.lev > mylev) {           // nb finer: my cells over its window
          o.tag = (nlid*6 + rs)*4;
          const int pa = (f.ta >= 0) ? parity(nb.gid, f.ta) : 0;
          const int pb = (f.tb >= 0) ? parity(nb.gid, f.tb) : 0;
          const int wa = std::max(1, f.na/2), wb = std::max(1, f.nb/2);
          const int a0 = (pa*f.na)/2, b0 = (pb*f.nb)/2;
          for (int a = 0; a < wa; ++a)
            for (int b = 0; b < wb; ++b) {
              int c[3]; FaceCell(f, s, L, a0 + a, b0 + b, false, c);
              soff.push_back(CellOff(L, m, c[0], c[1], c[2])); sw.push_back(1.0);
            }
        } else {                               // nb coarser: a_t x_t over my face
          const int pa = (f.ta >= 0) ? parity(mygid, f.ta) : 0;
          const int pb = (f.tb >= 0) ? parity(mygid, f.tb) : 0;
          o.tag = (nlid*6 + rs)*4 + pa + 2*pb;
          for (int a = 0; a < f.na; ++a)
            for (int b = 0; b < f.nb; ++b) {
              int c[3]; FaceCell(f, s, L, a, b, false, c);
              soff.push_back(CellOff(L, m, c[0], c[1], c[2]));
              sw.push_back(aface(m, s, c));
            }
        }
        o.len = static_cast<int>(soff.size()) - o.off;
        sends.push_back(o);
        // ---- incoming message (nb sends to my face s)
        Msg in;
        in.rank = nb.rank;
        in.off = nrecv;
        if (nb.lev == mylev) {
          in.tag = (mylid*6 + s)*4;
          in.len = f.na*f.nb;
          for (int a = 0; a < f.na; ++a)
            for (int b = 0; b < f.nb; ++b) {
              int c[3]; FaceCell(f, s, L, a, b, true, c);
              rows[CellOff(L, m, c[0], c[1], c[2])].push_back({nrecv + a*f.nb + b, 1.0});
            }
        } else if (nb.lev < mylev) {           // I am fine: injection from the window
          in.tag = (mylid*6 + s)*4;
          const int pa = (f.ta >= 0) ? parity(mygid, f.ta) : 0;
          const int pb = (f.tb >= 0) ? parity(mygid, f.tb) : 0;
          const int wa = std::max(1, f.na/2), wb = std::max(1, f.nb/2);
          const int a0 = (pa*f.na)/2, b0 = (pb*f.nb)/2;
          in.len = wa*wb;
          for (int a = 0; a < f.na; ++a)
            for (int b = 0; b < f.nb; ++b) {
              const int ja = (pa*f.na + a)/2 - a0, jb = (pb*f.nb + b)/2 - b0;
              int c[3]; FaceCell(f, s, L, a, b, true, c);
              rows[CellOff(L, m, c[0], c[1], c[2])].push_back({nrecv + ja*wb + jb, 1.0});
            }
        } else {                               // I am coarse: a-weighted mean of nb's
          const int pa = (f.ta >= 0) ? parity(nb.gid, f.ta) : 0;
          const int pb = (f.tb >= 0) ? parity(nb.gid, f.tb) : 0;
          in.tag = (mylid*6 + s)*4 + pa + 2*pb;
          in.len = f.na*f.nb;
          for (int a = 0; a < f.na; ++a)
            for (int b = 0; b < f.nb; ++b) {
              const int ja = (pa*f.na + a)/2, jb = (pb*f.nb + b)/2;
              int cj[3]; FaceCell(f, s, L, ja, jb, false, cj);
              const Real ac = aface(m, s, cj);
              int c[3]; FaceCell(f, s, L, ja, jb, true, c);
              rows[CellOff(L, m, c[0], c[1], c[2])].push_back(
                  {nrecv + a*f.nb + b, (ac > 0.0) ? 1.0/ac : 0.0});
            }
        }
        nrecv += in.len;
        recvs.push_back(in);
      }
    }
  }
  // same-rank messages: match sends to receives by tag (unique per receiving block)
  HaloPlan &P = plan_[l];
  std::vector<int> lsrc, ldst;
  P.rsend.clear(); P.rrecv.clear();
  std::map<int, const Msg *> rtag;
  for (const Msg &r : recvs) { if (r.rank == me) rtag[r.tag] = &r; }
  for (const Msg &o : sends) {
    if (o.rank == me) {
      auto hit = rtag.find(o.tag);
      if (hit == rtag.end()) {   // inconsistent neighbour lists: stop every rank
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "multigrid composite halo: unmatched local message"
                  << std::endl;
#if MPI_PARALLEL_ENABLED
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
        std::exit(EXIT_FAILURE);
      }
      const Msg *r = hit->second;
      for (int e = 0; e < o.len; ++e) {
        lsrc.push_back(o.off + e);
        ldst.push_back(r->off + e);
      }
    } else {
      P.rsend.push_back({o.rank, o.tag, o.off, o.len});
    }
  }
  for (const Msg &r : recvs) {
    if (r.rank != me) P.rrecv.push_back({r.rank, r.tag, r.off, r.len});
  }
  // device arrays
  auto todev_i64 = [](const std::vector<int64_t> &h, const char *nm) {
    DvceArray1D<int64_t> d(std::string(nm), std::max<size_t>(1, h.size()));
    auto hm = Kokkos::create_mirror_view(d);
    for (size_t q = 0; q < h.size(); ++q) hm(q) = h[q];
    Kokkos::deep_copy(d, hm);
    return d;
  };
  auto todev_i = [](const std::vector<int> &h, const char *nm) {
    DvceArray1D<int> d(std::string(nm), std::max<size_t>(1, h.size()));
    auto hm = Kokkos::create_mirror_view(d);
    for (size_t q = 0; q < h.size(); ++q) hm(q) = h[q];
    Kokkos::deep_copy(d, hm);
    return d;
  };
  auto todev_r = [](const std::vector<Real> &h, const char *nm) {
    DvceArray1D<Real> d(std::string(nm), std::max<size_t>(1, h.size()));
    auto hm = Kokkos::create_mirror_view(d);
    for (size_t q = 0; q < h.size(); ++q) hm(q) = h[q];
    Kokkos::deep_copy(d, hm);
    return d;
  };
  P.nsend = static_cast<int>(soff.size());
  P.nrecv = nrecv;
  P.nloc = static_cast<int>(lsrc.size());
  P.soff = todev_i64(soff, "mg_soff");
  P.sw = todev_r(sw, "mg_sw");
  P.lsrc = todev_i(lsrc, "mg_lsrc");
  P.ldst = todev_i(ldst, "mg_ldst");
  std::vector<int64_t> goff;
  std::vector<int> rp(1, 0), rpos;
  std::vector<Real> rw;
  for (auto &kv : rows) {
    goff.push_back(kv.first);
    for (auto &e : kv.second) { rpos.push_back(e.first); rw.push_back(e.second); }
    rp.push_back(static_cast<int>(rpos.size()));
  }
  P.nrows = static_cast<int>(goff.size());
  P.goff = todev_i64(goff, "mg_goff");
  P.rp = todev_i(rp, "mg_rp");
  P.rpos = todev_i(rpos, "mg_rpos");
  P.rw = todev_r(rw, "mg_rw");
  P.sbuf = DvceArray1D<Real>("mg_sbuf", std::max(1, P.nsend));
  P.rbuf = DvceArray1D<Real>("mg_rbuf", std::max(1, P.nrecv));
  P.hs = Kokkos::create_mirror_view(P.sbuf);
  P.hr = Kokkos::create_mirror_view(P.rbuf);
}

void ImplicitMG::HaloComposite(int l, DvceArray4D<Real> &v) {
  HaloPlan &P = plan_[l];
  Real *pv = v.data();
  auto sbuf = P.sbuf, rbuf = P.rbuf, sw = P.sw, rw = P.rw;
  auto soff = P.soff, goff = P.goff;
  auto lsrc = P.lsrc, ldst = P.ldst, rp = P.rp, rpos = P.rpos;
  if (P.nsend > 0) {
    par_for("mg_hpack", DevExeSpace(), 0, P.nsend - 1, KOKKOS_LAMBDA(const int e) {
      sbuf(e) = sw(e)*pv[soff(e)];
    });
  }
#if MPI_PARALLEL_ENABLED
  if (!P.rsend.empty() || !P.rrecv.empty()) {
    Kokkos::deep_copy(P.hs, sbuf);
    std::vector<MPI_Request> req(P.rsend.size() + P.rrecv.size());
    size_t q = 0;
    for (const auto &r : P.rrecv) {
      MPI_Irecv(P.hr.data() + r.off, r.len, MPI_ATHENA_REAL, r.rank, r.tag, comm_,
                &req[q++]);
    }
    for (const auto &o : P.rsend) {
      MPI_Isend(P.hs.data() + o.off, o.len, MPI_ATHENA_REAL, o.rank, o.tag, comm_,
                &req[q++]);
    }
    MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    Kokkos::deep_copy(rbuf, P.hr);
  }
#endif
  if (P.nloc > 0) {
    par_for("mg_hloc", DevExeSpace(), 0, P.nloc - 1, KOKKOS_LAMBDA(const int e) {
      rbuf(ldst(e)) = sbuf(lsrc(e));
    });
  }
  if (P.nrows > 0) {
    par_for("mg_hrow", DevExeSpace(), 0, P.nrows - 1, KOKKOS_LAMBDA(const int r) {
      Real s = 0.0;
      for (int e = rp(r); e < rp(r+1); ++e) { s += rw(e)*rbuf(rpos(e)); }
      pv[goff(r)] = s;
    });
  }
}

//----------------------------------------------------------------------------------------
//! \fn BottomAssembleComposite
//! \brief Dense bottom matrix of a composite mesh: per block its cells' m and their six
//! face coefficients plus its face neighbours (gathered to every rank); internal and
//! same-level links from the upper faces, fine/coarse links from the fine side with the
//! fine face coefficient (the coarse side's a_J is their sum, so its diagonal matches).

void ImplicitMG::BottomAssembleComposite(std::vector<Real> &chol) {
  MGLevel &L = lev_.back();
  auto *pm = pmy_pack->pmesh;
  const int nmb = pmy_pack->nmb_thispack;
  const int c = L.n1*L.n2*L.n3;
  const int ntot = pm->nmb_total;
  const int rec = 7*c + 24;
  auto &nghbr = pmy_pack->pmb->nghbr;
  auto hmv = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.mv);
  auto hmb = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.mb);
  auto ha1 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a1);
  auto ha2 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a2);
  auto ha3 = Kokkos::create_mirror_view_and_copy(HostMemSpace(), L.a3);
  std::vector<Real> loc(static_cast<size_t>(nmb)*rec, 0.0);
  std::vector<Real> glob(static_cast<size_t>(ntot)*rec, 0.0);
  for (int m = 0; m < nmb; ++m) {
    Real *p = &loc[static_cast<size_t>(m)*rec];
    for (int k = 0; k < L.n3; ++k)
      for (int j = 0; j < L.n2; ++j)
        for (int i = 0; i < L.n1; ++i) {
          const int q = (k*L.n2 + j)*L.n1 + i;
          p[7*q] = hmv(m, k, j, i) + hmb(m, k, j, i);
          p[7*q+1] = ha1(m, k, j, i);
          p[7*q+2] = ha1(m, k, j, i+1);
          p[7*q+3] = x2on_ ? ha2(m, k, j, i) : 0.0;
          p[7*q+4] = x2on_ ? ha2(m, k, j+1, i) : 0.0;
          p[7*q+5] = x3on_ ? ha3(m, k, j, i) : 0.0;
          p[7*q+6] = x3on_ ? ha3(m, k+1, j, i) : 0.0;
        }
    for (int s = 0; s < 6; ++s) {
      const int dir = s/2, sgn = (s % 2 == 0) ? -1 : 1;
      for (int q = 0; q < 4; ++q) p[7*c + 4*s + q] = -1.0;
      if ((dir == 1 && !x2on_) || (dir == 2 && !x3on_)) continue;
      const int base = NeighborIndex(dir == 0 ? sgn : 0, dir == 1 ? sgn : 0,
                                     dir == 2 ? sgn : 0, 0, 0);
      int nq = 0;
      for (int q = 0; q < 4; ++q) {
        const int g = nghbr.h_view(m, base + q).gid;
        if (g < 0) continue;
        bool dup = false;
        for (int r = 0; r < nq; ++r) {
          if (p[7*c + 4*s + r] == g) { dup = true; }
        }
        if (!dup) { p[7*c + 4*s + (nq++)] = g; }
      }
    }
  }
#if MPI_PARALLEL_ENABLED
  const int nranks = global_variable::nranks;
  std::vector<int> rc(nranks), ds(nranks);
  for (int r = 0; r < nranks; ++r) {
    rc[r] = pm->nmb_eachrank[r]*rec;
    ds[r] = pm->gids_eachrank[r]*rec;
  }
  MPI_Allgatherv(loc.data(), nmb*rec, MPI_ATHENA_REAL, glob.data(), rc.data(), ds.data(),
                 MPI_ATHENA_REAL, comm_);
#else
  glob = loc;
#endif
  const int N = ntot*c;
  chol.assign(static_cast<size_t>(N)*N, 0.0);
  auto A = [&](int a, int b) -> Real & { return chol[static_cast<size_t>(a)*N + b]; };
  auto link = [&](int a, int b, Real w) {
    if (w == 0.0) return;
    A(a, a) += w; A(b, b) += w; A(a, b) -= w; A(b, a) -= w;
  };
  auto cellq = [&](int i, int j, int k) { return (k*L.n2 + j)*L.n1 + i; };
  for (int g = 0; g < ntot; ++g) {
    const Real *p = &glob[static_cast<size_t>(g)*rec];
    const int lev = pm->lloc_eachmb[g].level;
    for (int k = 0; k < L.n3; ++k)
      for (int j = 0; j < L.n2; ++j)
        for (int i = 0; i < L.n1; ++i) {
          const int q = cellq(i, j, k), row = g*c + q;
          A(row, row) += p[7*q];
          if (i + 1 < L.n1) link(row, row + 1, p[7*q+2]);
          if (x2on_ && j + 1 < L.n2) link(row, g*c + cellq(i, j+1, k), p[7*q+4]);
          if (x3on_ && k + 1 < L.n3) link(row, g*c + cellq(i, j, k+1), p[7*q+6]);
        }
    for (int s = 0; s < 6; ++s) {
      const int dir = s/2;
      if ((dir == 1 && !x2on_) || (dir == 2 && !x3on_)) continue;
      const FaceGeom f = MakeFace(s, L, x2on_, x3on_);
      for (int r = 0; r < 4; ++r) {
        const int h = static_cast<int>(p[7*c + 4*s + r]);
        if (h < 0) continue;
        const int hlev = pm->lloc_eachmb[h].level;
        if (hlev > lev) continue;                       // finer: linked from its side
        if (hlev == lev && s % 2 == 0) continue;        // same level: from upper faces
        int pa = 0, pb = 0;
        if (hlev < lev) {
          const LogicalLocation &ll = pm->lloc_eachmb[g];
          auto par = [&](int d) {
            const int32_t x = (d == 0) ? ll.lx1 : ((d == 1) ? ll.lx2 : ll.lx3);
            return static_cast<int>(x & 1);
          };
          pa = (f.ta >= 0) ? par(f.ta) : 0;
          pb = (f.tb >= 0) ? par(f.tb) : 0;
        }
        for (int a = 0; a < f.na; ++a)
          for (int b = 0; b < f.nb; ++b) {
            int cm[3]; FaceCell(f, s, L, a, b, false, cm);
            int ja = a, jb = b;
            if (hlev < lev) { ja = (pa*f.na + a)/2; jb = (pb*f.nb + b)/2; }
            int cn[3]; FaceCell(f, s ^ 1, L, ja, jb, false, cn);
            const int qm = cellq(cm[0], cm[1], cm[2]);
            link(g*c + qm, h*c + cellq(cn[0], cn[1], cn[2]), p[7*qm + 1 + s]);
          }
      }
    }
  }
}

}  // namespace parabolic
