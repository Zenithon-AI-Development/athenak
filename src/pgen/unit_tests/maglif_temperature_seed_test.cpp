//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file maglif_temperature_seed_test.cpp
//! \brief Unit test for the Ellison Eq.16 temperature seed (issue [P4]/#161).
//!
//! Exercises the SHARED device-inline helper pgen/maglif_temperature_seed.hpp that the
//! maglif pgen's `perturbation=temperature` mode uses, so this test pins the exact code
//! that runs in the benchmark.  Eq.16 (Ellison et al. 2025, arXiv:2504.10760):
//!   T(r,z) = max( T_min, T_0 + exp((r-r_o)/lambda) * N_dT ),  N_dT ~ Normal(0, dT).
//! The checks verify the perturbation statistics (AC#3):
//!   (1) the per-zone draw has mean ~ 0 and standard deviation ~ dT at full envelope;
//!   (2) the radial decay: std falls to ~ dT/e one decay length lambda inside r_o;
//!   (3) the T_min floor is respected (no zone below T_min) AND actually engages;
//!   (4) the field is reproducible by seed (same seed -> identical; differs by seed);
//!   (5) dT = 0 reduces to the unperturbed state (T == T_0 everywhere);
//!   (6) #315 lattice seed: exact cell average of T(r,z) (brute-force oracle) and the
//!       coarse = mean-of-children identity on an incommensurate lattice;
//!   (7) #315 aligned lattice: the same Gaussian draws as the per-zone seed.
//! Reductions run on DevExeSpace (SERIAL on CPU), so the tested path is the device one.
//! Auto-run by tst/test_suite/unit_tests/test_unit_maglif_temperature_seed_cpu.py.

#include <cstdint>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "pgen/pgen.hpp"
#include "pgen/maglif_temperature_seed.hpp"
#include "pgen/unit_tests/unit_test.hpp"

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("maglif_temperature_seed_test");

  // Eq.16 parameters (overridable from <problem>); defaults match the maglif pgen.
  const std::uint64_t n = static_cast<std::uint64_t>(
      pin->GetOrAddInteger("problem", "n", 500000));   // number of zones sampled
  const Real T0     = pin->GetOrAddReal("problem", "pert_T0", 293.0);
  const Real Tmin   = pin->GetOrAddReal("problem", "pert_Tmin", 273.0);
  const Real dT     = pin->GetOrAddReal("problem", "pert_dT", 100.0);
  const Real lambda = pin->GetOrAddReal("problem", "pert_decay", 0.05);
  const Real r_o    = pin->GetOrAddReal("problem", "pert_decay_r0", 1.0);
  const std::uint64_t seed = static_cast<std::uint64_t>(
      static_cast<unsigned>(pin->GetOrAddInteger("problem", "pert_seed", 12345)));

  // A floor far below any draw, used for the unbiased mean/std checks so the clip does
  // not skew them (the floor itself is checked separately below with the real T_min).
  const Real kNoFloor = -1.0e30;

  // (1) Mean ~ 0 and std ~ dT of the perturbation (T - T0) at the outer surface r = r_o
  //     (envelope exp(0) = 1), with the floor disabled so the raw Gaussian stats show.
  {
    Real sum = 0.0, sumsq = 0.0;
    Kokkos::parallel_reduce("tseed_stats_full",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const std::int64_t s, Real &lsum, Real &lsq) {
        Real g = maglif_tseed::CellGaussian(static_cast<std::uint64_t>(s), seed);
        Real T = maglif_tseed::EllisonTemperature(r_o, r_o, lambda, T0, kNoFloor, dT, g);
        Real p = T - T0;
        lsum += p;
        lsq  += p*p;
      }, Kokkos::Sum<Real>(sum), Kokkos::Sum<Real>(sumsq));
    Real mean = sum/static_cast<Real>(n);
    Real var  = sumsq/static_cast<Real>(n) - mean*mean;
    Real std  = Kokkos::sqrt(var);
    test.CheckNear(mean, 0.0, 0.0, 2.0e-2*dT, "perturbation mean ~ 0 at full envelope");
    test.CheckNear(std, dT, 3.0e-2, 0.0, "perturbation std ~ dT at full envelope");
  }

  // (2) Radial decay: one decay length inside the outer surface (r = r_o - lambda) the
  //     envelope is exp(-1), so the std of the perturbation is ~ dT/e.
  {
    Real sumsq = 0.0;
    const Real rin = r_o - lambda;
    Kokkos::parallel_reduce("tseed_stats_decay",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const std::int64_t s, Real &lsq) {
        Real g = maglif_tseed::CellGaussian(static_cast<std::uint64_t>(s), seed);
        Real T = maglif_tseed::EllisonTemperature(rin, r_o, lambda, T0, kNoFloor, dT, g);
        Real p = T - T0;
        lsq += p*p;
      }, Kokkos::Sum<Real>(sumsq));
    Real std_decay = Kokkos::sqrt(sumsq/static_cast<Real>(n));
    Real expected  = dT*Kokkos::exp(static_cast<Real>(-1.0));
    test.CheckNear(std_decay, expected, 4.0e-2, 0.0,
                   "perturbation std ~ dT/e one decay length inside r_o");
  }

  // (3) Floor respected AND engaged.  With the real T_min and a LARGE dT, the unfloored
  //     draws dip below T_min (proving the floor is necessary), while the floored field
  //     never does.
  {
    const Real big_dT = 1000.0;
    Real floored_min = 1.0e30, unfloored_min = 1.0e30;
    Kokkos::parallel_reduce("tseed_floor",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const std::int64_t s, Real &lfmin, Real &lumin) {
        Real g = maglif_tseed::CellGaussian(static_cast<std::uint64_t>(s), seed);
        Real Tf = maglif_tseed::EllisonTemperature(r_o, r_o, lambda, T0, Tmin, big_dT, g);
        Real Tu = T0 + big_dT*g;   // same draw, no floor
        lfmin = Kokkos::fmin(lfmin, Tf);
        lumin = Kokkos::fmin(lumin, Tu);
      }, Kokkos::Min<Real>(floored_min), Kokkos::Min<Real>(unfloored_min));
    test.CheckTrue(floored_min >= Tmin - 1.0e-9, "no zone falls below the T_min floor");
    test.CheckTrue(unfloored_min < Tmin, "floor actually engages (unfloored dips below)");
  }

  // (4) Reproducible by seed: the same seed gives a bitwise-identical field; a different
  //     seed gives a different field (max |diff| > 0).
  {
    const std::uint64_t seed2 = seed + 777ULL;
    Real same_maxdiff = 0.0, diff_maxdiff = 0.0;
    Kokkos::parallel_reduce("tseed_repro",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const std::int64_t s, Real &lsame, Real &ldiff) {
        std::uint64_t gid = static_cast<std::uint64_t>(s);
        Real a  = maglif_tseed::CellGaussian(gid, seed);
        Real a2 = maglif_tseed::CellGaussian(gid, seed);
        Real b  = maglif_tseed::CellGaussian(gid, seed2);
        lsame = Kokkos::fmax(lsame, Kokkos::fabs(a - a2));
        ldiff = Kokkos::fmax(ldiff, Kokkos::fabs(a - b));
      }, Kokkos::Max<Real>(same_maxdiff), Kokkos::Max<Real>(diff_maxdiff));
    test.CheckTrue(same_maxdiff == 0.0, "same seed -> identical field (reproducible)");
    test.CheckTrue(diff_maxdiff > 0.0, "different seed -> different field");
  }

  // (5) dT = 0 reduces to the unperturbed state: T == T0 for every zone.
  {
    Real maxdev = 0.0;
    Kokkos::parallel_reduce("tseed_zero_dT",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const std::int64_t s, Real &ldev) {
        Real g = maglif_tseed::CellGaussian(static_cast<std::uint64_t>(s), seed);
        Real T = maglif_tseed::EllisonTemperature(r_o, r_o, lambda, T0, Tmin, 0.0, g);
        ldev = Kokkos::fmax(ldev, Kokkos::fabs(T - T0));
      }, Kokkos::Max<Real>(maxdev));
    test.CheckNear(maxdev, 0.0, 0.0, 1.0e-12, "dT=0 reduces to unperturbed (T == T0)");
  }

  // (6) #315 grid-independent (lattice) seed.  A cylindrical (r,z) column of ncr x ncz
  //     coarse zones on [x1min, x1min+1] x [x3min, x3min+1] (non-zero origin), each split
  //     into 2x2 fine zones, with a lattice spacing ell INCOMMENSURATE with both meshes
  //     (zones cut lattice cells into fractions), a phi index gj != 0 of ngy > 1, and the
  //     liner edge r_cut inside a zone.  (a) Independent oracle: the exact cell average
  //     of T(r,z) (lattice value for r < r_cut, T0 beyond) by brute force over EVERY
  //     lattice cell with its own interval intersection, to round-off.  (b) Each coarse
  //     zone equals the r dr dz weighted mean of its four children (cell averages of one
  //     fixed function); the per-zone (#161) draw fails it.
  {
    const int ncr = 32, ncz = 24;
    const Real ell = 1.0/137.3;          // incommensurate with 1/32, 1/64, 1/24, 1/48
    const Real x1o = 0.1, x3o = -0.2;           // mesh origin
    const std::uint64_t nlx = 138, ngy = 5, gjv = 3;
    const Real r_cut = x1o + 0.8871, rlam = 0.3;  // liner edge inside a coarse zone
    Real worst = 0.0, worst_pz = 0.0, worst_or = 0.0;
    Kokkos::parallel_reduce("tseed_lattice_restrict",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, ncr*ncz),
      KOKKOS_LAMBDA(const int idx, Real &lw, Real &lpz, Real &lor) {
        const int ic = idx % ncr, kc = idx / ncr;
        const Real drc = 1.0/ncr, dzc = 1.0/ncz;
        const Real rl = x1o + ic*drc, rr = x1o + (ic + 1)*drc;
        const Real zl = x3o + kc*dzc, zr = x3o + (kc + 1)*dzc;
        const Real tc = maglif_tseed::LatticeAveragedTemperature(
            rl, rr, zl, zr, gjv, ngy, x1o, x3o, ell, nlx, seed, r_cut, rlam, T0, Tmin,
            dT, r_cut, true);
        // (a) brute-force oracle over all lattice cells
        Real osum = 0.0, ovol = 0.0;
        for (int b = 0; b < 138; ++b) {
          const Real lz0 = x3o + b*ell, lz1 = x3o + (b + 1)*ell;
          const Real oz = (lz1 < zr ? lz1 : zr) - (lz0 > zl ? lz0 : zl);
          if (oz <= 0.0) { continue; }
          for (int a = 0; a < 138; ++a) {
            const Real lr0 = x1o + a*ell, lr1 = x1o + (a + 1)*ell;
            const Real r0 = lr0 > rl ? lr0 : rl, r1 = lr1 < rr ? lr1 : rr;
            if (r1 <= r0) { continue; }
            const Real tv = maglif_tseed::EllisonTemperature(
                x1o + (a + 0.5)*ell, r_cut, rlam, T0, Tmin, dT,
                maglif_tseed::CellGaussian(
                    (static_cast<std::uint64_t>(b)*ngy + gjv)*nlx + a, seed));
            const Real rm = r1 < r_cut ? r1 : (r0 > r_cut ? r0 : r_cut);
            osum += oz*(0.5*(rm*rm - r0*r0)*tv + 0.5*(r1*r1 - rm*rm)*T0);
            ovol += oz*0.5*(r1*r1 - r0*r0);
          }
        }
        lor = Kokkos::fmax(lor, Kokkos::fabs(tc - osum/ovol)/T0);
        // (b) restriction identity, and the per-zone draw failing it
        Real sum = 0.0, vsum = 0.0, spz = 0.0;
        for (int b = 0; b < 2; ++b) {
          for (int a = 0; a < 2; ++a) {
            const Real r1 = rl + 0.5*a*drc, r2 = rl + 0.5*(a + 1)*drc;
            const Real z1 = zl + 0.5*b*dzc, z2 = zl + 0.5*(b + 1)*dzc;
            const Real v = 0.5*(r2*r2 - r1*r1)*(z2 - z1);
            sum += v*maglif_tseed::LatticeAveragedTemperature(
                r1, r2, z1, z2, gjv, ngy, x1o, x3o, ell, nlx, seed, r_cut, rlam, T0,
                Tmin, dT, r_cut, true);
            // per-zone draw of the fine mesh (2 ncr x 2 ncz), global fine zone id
            const std::uint64_t gid = static_cast<std::uint64_t>(
                (2*kc + b)*(2*ncr) + (2*ic + a));
            spz += v*maglif_tseed::EllisonTemperature(
                0.5*(r1 + r2), r_cut, rlam, T0, Tmin, dT,
                maglif_tseed::CellGaussian(gid, seed));
            vsum += v;
          }
        }
        const std::uint64_t gidc = static_cast<std::uint64_t>(kc*ncr + ic);
        const Real tpz = maglif_tseed::EllisonTemperature(
            0.5*(rl + rr), r_cut, rlam, T0, Tmin, dT,
            maglif_tseed::CellGaussian(gidc, seed));
        lw = Kokkos::fmax(lw, Kokkos::fabs(tc - sum/vsum)/T0);
        lpz = Kokkos::fmax(lpz, Kokkos::fabs(tpz - spz/vsum)/T0);
      }, Kokkos::Max<Real>(worst), Kokkos::Max<Real>(worst_pz),
      Kokkos::Max<Real>(worst_or));
    test.CheckTrue(worst_or <= 1.0e-13,
                   "(#315) lattice seed = exact cell average of T(r,z) (brute-force "
                   "oracle), max rel diff " + std::to_string(worst_or));
    test.CheckTrue(worst <= 1.0e-13,
                   "(#315) lattice seed: coarse zone = r-weighted mean of its children, "
                   "max rel diff " + std::to_string(worst));
    test.CheckTrue(worst_pz > 1.0e-3,
                   "(#315) per-zone seed is grid-dependent (fails the same identity), "
                   "max rel diff " + std::to_string(worst_pz));
  }
  // (7) #315 aligned lattice: with mesh spacing == ell every zone inside r_cut is one
  //     lattice cell and takes the same Gaussian draw as the per-zone seed (gid equal);
  //     here the envelope point is computed the same way, so the values agree exactly.
  //     (In maglif.cpp the per-zone path uses the zone centre from CellCenterX; that
  //     differs from the lattice centre only by round-off.)
  {
    const Real ell = 1.0/192.0;
    const std::uint64_t nlx = 192, ngy = 1;
    const Real r_cut = 0.95, rlam = 0.3;
    // mesh spacing == lattice spacing (aligned): lattice value == per-zone draw
    Real worst_al = 0.0;
    Kokkos::parallel_reduce("tseed_lattice_aligned",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, 182*8),
      KOKKOS_LAMBDA(const int idx, Real &la) {
        const int i = idx % 182, k = idx / 182;     // zones with r_r <= r_cut
        const Real rl = i*ell, rr = (i + 1)*ell, zl = k*ell, zr = (k + 1)*ell;
        const Real tl = maglif_tseed::LatticeAveragedTemperature(
            rl, rr, zl, zr, 0, ngy, 0.0, 0.0, ell, nlx, seed, r_cut, rlam, T0, Tmin, dT,
            r_cut, true);
        const Real rc = (i + 0.5)*ell;
        const Real tz = (rc < r_cut) ? maglif_tseed::EllisonTemperature(
            rc, r_cut, rlam, T0, Tmin, dT,
            maglif_tseed::CellGaussian(static_cast<std::uint64_t>(k*192 + i), seed)) : T0;
        la = Kokkos::fmax(la, Kokkos::fabs(tl - tz)/T0);
      }, Kokkos::Max<Real>(worst_al));
    test.CheckTrue(worst_al == 0.0,
                   "(#315) aligned lattice takes the per-zone Gaussian draw exactly, max "
                   "rel diff "
                   + std::to_string(worst_al));
  }

  test.Finish();
  return;
}
