//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mgfld_local_chi_test.cpp
//  \brief Unit test: per-cell PER-GROUP extinction chi_g(rho,Te) for the multigroup FLD
//  operator (issue #217, the multigroup analog of grey #204).
//
//  Before #217 FLDMultigroupOperator used ONE scalar per group, chi_g = rho_bg *
//  kappa_R,g(rho_bg, te_bg), from a uniform deck background, so a tenuous MagLIF gap was
//  treated at the background (liner-like) opacity.  `<mhd> mgfld_opacity_local=true`
//  (tabulated_3t) refreshes chi_g per cell from the live state and switches the flux
//  kernels + stability dt to the harmonic face mean.  This pgen runs the REAL aluminum
//  IONMIX cn4 table (EOS + multigroup opacity, `mgfld_opacity_cn4`) at the B1 <units>.
//
//  Batteries:
//   (A) WIRING: the knobs parse, the cn4 table is read, the per-cell field is
//       registered with the operator (local_chi()).
//   (B) PER-CELL LOOKUP: on a liner (rho = 1 code =
//       2.7 g/cc) | gap (rho = 1e-4 code) state at Te = 10 eV, every refreshed chi_g
//       equals the table lookup chain evaluated independently here
//       (Te closure -> kappa_R,g(rho_cgs, Te) -> kappa*rho_cgs*L), and the gap's chi_g is
//       the GAP's opacity: >= 1e3 x below the liner's in every group, whereas the frozen
//       operator gives both cells the same background chi_g.
//   (C) HARMONIC FACE / VENTING: on a thick|thin step (chi_thick | chi_thin per group)
//       with a bright|dark radiation step, the interface face flux equals the closed
//       form F = -c lambda(R)/chi_f dE/dx - (1/2) a (E_r - E_l) with
//       chi_f = 2 chi_l chi_r/(chi_l + chi_r) and the Larsen lambda(R) = (3^n+R^n)^(-1/n)
//       (written out here), and vents at a sizeable fraction of the free-streaming
//       flux c*E (>= 0.25 c E_hi); an all-thick field passes only the diffusive trickle
//       c/(3 chi) dE/dx (<= 1e-4 c E_hi).
//   (D) UNIFORM EQUIVALENCE: a per-cell field uniformly filled with the frozen chi_g
//       reproduces the frozen operator's M(u) and ExplicitStableDt (to round-off: the
//       harmonic mean of two equal values is that value up to 1 ulp); and a uniform
//       state at the background (rho_bg/density_cgs, te_bg) refreshes to the frozen
//       chi_g (same units on both paths).
//   (F) COUPLING UNITS (run separately with problem/coupling_only=true): the #230
//       frozen Planck chi_P,g is converted to 1/code-length like chi_g.
//   (E) GHOST EXCHANGE (run separately with problem/exchange_only=true on several
//       MeshBlocks / MPI ranks): u0 ghosts are set to a different, stale state; after
//       RefreshMgfldLocalChi every in-domain ghost chi_g equals chi_g of the TRUE state
//       at that position (the neighbour's active cell), so blocks agree on face chi.
//
//  Built/run by
//    cmake -D PROBLEM=unit_tests/mgfld_local_chi_test -B build_unit
//  Auto-run by tst/test_suite/unit_tests/test_unit_mgfld_local_chi_cpu.py.

#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "radiation_fld/fld_multigroup_operator.hpp"
#include "radiation_fld/local_multigroup_opacity.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {
//! Two-zone conserved state (left / right half in x1, ghosts included).
void FillTwoZone(DvceArray5D<Real> u0, const eos_table_3t::EosTable3T eos,
                 const int eidx, Real rho_l, Real rho_r, Real te) {
  const int nmb1 = u0.extent_int(0) - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const int imid = n1/2;
  par_for("fill_u0", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real rho = (i < imid) ? rho_l : rho_r;
    u0(m, IDN, k, j, i) = rho;
    u0(m, IM1, k, j, i) = 0.0;
    u0(m, IM2, k, j, i) = 0.0;
    u0(m, IM3, k, j, i) = 0.0;
    Real e_ele = rho*eos.EnergyEle(rho, te);
    u0(m, eidx, k, j, i) = e_ele;
    u0(m, IEN, k, j, i) = e_ele + rho*eos.EnergyIon(rho, te);
  });
}

//! Independent lookup chain for battery B: chi_g = kappa_R,g(rho_cgs, Te)*rho_cgs*L.
void OracleChi(DvceArray5D<Real> u0, const eos_table_3t::EosTable3T eos,
               const opacity::MultigroupOpacity opac, const int eidx, Real dcgs,
               Real lcgs, DvceArray5D<Real> out) {
  const int nmb1 = out.extent_int(0) - 1, ng1 = out.extent_int(1) - 1;
  const int n3 = out.extent_int(2), n2 = out.extent_int(3), n1 = out.extent_int(4);
  par_for("oracle_chi", DevExeSpace(), 0, nmb1, 0, ng1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int g, const int k, const int j, const int i) {
    Real rho = u0(m, IDN, k, j, i);
    Real te = eos.Te(rho, u0(m, eidx, k, j, i)/rho);
    Real rc = rho*dcgs;
    out(m, g, k, j, i) = opac.RosselandTransport(g, rc, te)*rc*lcgs;
  });
}

//! Fill a per-group step: chi (left | right) and erad (left | right) in x1.
void FillStep(DvceArray5D<Real> chi, DvceArray5D<Real> erad, Real chi_l, Real chi_r,
              Real e_l, Real e_r, int imid) {
  const int nmb1 = chi.extent_int(0) - 1, ng1 = chi.extent_int(1) - 1;
  const int n3 = chi.extent_int(2), n2 = chi.extent_int(3), n1 = chi.extent_int(4);
  par_for("fill_step", DevExeSpace(), 0, nmb1, 0, ng1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int g, const int k, const int j, const int i) {
    chi(m, g, k, j, i) = (i < imid) ? chi_l : chi_r;
    erad(m, g, k, j, i) = (i < imid) ? e_l : e_r;
  });
}

//! Fill the per-cell field with the frozen per-group scalar (battery D).
void FillUniform(DvceArray5D<Real> chi, DvceArray1D<Real> chi_g, DvceArray5D<Real> erad,
                 Real x1min, Real dx) {
  const int nmb1 = chi.extent_int(0) - 1, ng1 = chi.extent_int(1) - 1;
  const int n3 = chi.extent_int(2), n2 = chi.extent_int(3), n1 = chi.extent_int(4);
  par_for("fill_uni", DevExeSpace(), 0, nmb1, 0, ng1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int g, const int k, const int j, const int i) {
    chi(m, g, k, j, i) = chi_g(g);
    Real x = x1min + (i + 0.5)*dx;
    erad(m, g, k, j, i) = 1.0 + 0.5*Kokkos::sin(6.0*x) + 0.1*g;   // smooth, positive
  });
}
//! Battery E state: liner (x < xmid) | gap, Te ramp in x; `stale` => a different state
//! in the ghost cells (emulates u0 ghosts that lag the active cells by one operator).
void FillRamp(DvceArray5D<Real> u0, const eos_table_3t::EosTable3T eos, const int eidx,
              const DualArray1D<RegionSize> size, const int is, const int ie,
              const Real x1min, const Real x1max, const bool stale) {
  const int nmb1 = u0.extent_int(0) - 1;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  const Real xmid = 0.5*(x1min + x1max);
  par_for("fill_ramp", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real x = size.d_view(m).x1min + (static_cast<Real>(i - is) + 0.5)*size.d_view(m).dx1;
    Real rho = (x < xmid) ? 1.0 : 1.0e-3;
    Real te = 5.0 + 40.0*(x - x1min)/(x1max - x1min);
    if (stale && (i < is || i > ie)) { rho = 0.37; te = 3.0; }
    u0(m, IDN, k, j, i) = rho;
    u0(m, IM1, k, j, i) = 0.0;
    u0(m, IM2, k, j, i) = 0.0;
    u0(m, IM3, k, j, i) = 0.0;
    Real e_ele = rho*eos.EnergyEle(rho, te);
    u0(m, eidx, k, j, i) = e_ele;
    u0(m, IEN, k, j, i) = e_ele + rho*eos.EnergyIon(rho, te);
  });
}
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Multigroup FLD per-cell chi_g(rho,Te) unit test (#217).

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  unit_test::UnitTest test("mgfld_local_chi_test");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  mhd::MHD *pmhd = pmbp->pmhd;

  // (A) wiring
  const bool built = (pmhd != nullptr) && (pmhd->pmg_op != nullptr);
  test.CheckTrue(built, "(A) MHD package + multigroup FLD operator constructed");
  if (!built) { test.Finish(); }
  auto *op = pmhd->pmg_op;
  test.CheckTrue(pmhd->mgfld_opacity_local, "(A) mgfld_opacity_local knob parsed true");
  test.CheckTrue(op->local_chi(), "(A) operator registered the per-cell chi_g field");
  const int ngr = op->ngroups();
  test.CheckTrue(ngr > 1 && pmhd->mgfld_opac_tbl.ngroups == ngr,
                 "(A) cn4 multigroup table read (" + std::to_string(ngr) + " groups)");

  auto &indcs = pmy_mesh_->mb_indcs;
  const int ng = indcs.ng;
  const int n1 = indcs.nx1 + 2*ng;
  const int n2 = (indcs.nx2 > 1) ? indcs.nx2 + 2*ng : 1;
  const int n3 = (indcs.nx3 > 1) ? indcs.nx3 + 2*ng : 1;
  const int kk = indcs.ks, jj = indcs.js;
  auto u0 = pmhd->u0;
  auto eos = pmhd->eos_tbl;
  const int eidx = pmhd->nmhd;
  const Real dcgs = pin->GetReal("units", "density_cgs");
  const Real lcgs = pin->GetReal("units", "length_cgs");

  // (F) #230 coupling chi_P,g units with the cn4 table (separate invocation with
  //     strang_split + mgfld_coupling): chi_P,g = rho_bg kappa_P,g(rho_bg, T_bg) L, in
  //     1/code-length like the transport chi_g.  RED: without the conversion it is in
  //     1/cm, i.e. off by 1/length_cgs.
  if (pin->GetOrAddBoolean("problem", "coupling_only", false)) {
    test.CheckTrue(pmhd->mgfld_coupling, "(F) mgfld_coupling knob parsed true");
    const Real rbg = pin->GetReal("mhd", "mgfld_rho_bg");
    const Real tbg = pin->GetReal("mhd", "mgfld_te_bg");
    DvceArray1D<Real> want("want_cpl", ngr);
    auto tab = pmhd->mgfld_opac_tbl;
    par_for("cpl_oracle", DevExeSpace(), 0, ngr-1, KOKKOS_LAMBDA(const int g) {
      want(g) = rbg*tab.PlanckAbsorption(g, rbg, tbg)*lcgs;
    });
    auto h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), want);
    auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->mg_cpl_chi);
    Real maxrel = 0.0;
    for (int g = 0; g < ngr; ++g) {
      maxrel = std::fmax(maxrel, std::fabs(h_c(g)/h_w(g) - 1.0));
    }
    test.CheckTrue(maxrel < 1.0e-12, "(F) coupling chi_P,g == rho kappa_P L in "
                   "1/code-length (max rel dev " + std::to_string(maxrel) + ")");
    test.Finish();
    return;
  }

  // (G) #287 item 3: multigroup constants from <units> (mgfld_units_test.athinput).
  //     G1: c, a, k against CODATA 2018 values, by a different route than the code (the
  //     code builds a = 8 pi^5 e^4/(15 h^3 c^3); the oracle uses a = 4 sigma_SB/c and
  //     e/k_B).  G2: Stefan-Boltzmann in code units through the real coupling task: a hot
  //     Al cell with no radiation relaxes (backward Euler, c chi dt >> 1 per call) to
  //     sum_g E_g = a T_eq^4 F, with F the Planck fraction inside the table's group range
  //     at T_eq, integrated here by Simpson's rule (not the code's series), and
  //     e_ele + sum_g E_g conserved.  RED: the deck-value path (mgfld_arad = 1) gives
  //     a T^4 in the wrong units (off by ~1e14); before the #287 rtsafe fix the
  //     exchange solver stopped at sqrt(Tmin Tmax) (sum_g E_g off by ~1e5).
  if (pin->GetOrAddBoolean("problem", "units_only", false)) {
    // G2 reads the group bounds from the per-cell opacity table
    if (!pmhd->mgfld_opacity_local) {
      std::cout << "### FATAL ERROR: battery G needs mhd/mgfld_opacity_local = true"
                << std::endl;
      std::exit(EXIT_FAILURE);
    }
    test.CheckTrue(pmhd->mgfld_coupling && pmhd->mgfld_eos_aware &&
                   pmhd->mgfld_constants_from_units,
                   "(G) coupling on the table electrons with constants from <units>");
    const Real vcgs = pin->GetReal("units", "velocity_cgs");
    const Real c_cgs = 2.99792458e10;              // cm/s (exact, SI definition)
    const Real sigma = 5.670374419e-5;             // erg cm^-2 s^-1 K^-4 (CODATA 2018)
    const Real ev_k = 11604.51812;                 // K per eV, e/k_B (CODATA 2018)
    const Real a_ev = 4.0*sigma/c_cgs*std::pow(ev_k, 4);   // erg cm^-3 eV^-4
    const Real eunit = dcgs*vcgs*vcgs;             // code energy density [erg/cc]
    const Real c_want = c_cgs/vcgs, a_want = a_ev/eunit;
    const Real c_got = op->c_light(), a_got = pmhd->mgfld_arad;
    std::cout << "### (G) c = " << c_got << " (CODATA " << c_want << "), a = " << a_got
              << " (CODATA " << a_want << "), k = " << pmhd->mgfld_kboltz << std::endl;
    // c is exact.  sigma_SB and e/k_B are exact in SI 2019 but quoted here rounded to
    // 10 and 10 significant digits, so the oracle a = 4 sigma/c (e/k)^4 can differ from
    // the exact-constant form by at most 0.5e-9/5.670374419 + 4*0.5e-5/11604.51812
    // = 1.81e-9 (measured: 5.67e-10, the actual rounding of these two decimals).
    const Real tol_a = 2.0e-9;
    test.CheckTrue(std::fabs(c_got/c_want - 1.0) < 1.0e-14, "(G1) c = c/V (exact)");
    test.CheckTrue(std::fabs(a_got/a_want - 1.0) < tol_a,
                   "(G1) a = 4 sigma_SB/c (e/k_B)^4 / (D V^2) per eV^4");
    test.CheckTrue(pmhd->mgfld_kboltz == 1.0, "(G1) k = 1 (T and group bounds in eV)");

    // G2: uniform hot cell, no radiation, coupling half steps with a large dt
    const Real rho = 1.0, te0 = 20.0;              // solid Al (2.7 g/cc), 20 eV
    FillTwoZone(u0, eos, eidx, rho, rho, te0);
    Kokkos::deep_copy(pmhd->erad_mg, 0.0);
    auto h_u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u0);
    const Real e0 = h_u(0, eidx, kk, jj, indcs.is);
    pmy_mesh_->dt = 1.0e3;                         // 1 us: c chi dt/2 >> 1 every group
    for (int n = 0; n < 40; ++n) { pmhd->MatterRadCouplingMGHalf(nullptr, 0); }
    h_u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u0);
    auto h_e = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), pmhd->erad_mg);
    const Real e1 = h_u(0, eidx, kk, jj, indcs.is);
    Real er = 0.0;
    for (int g = 0; g < ngr; ++g) { er += h_e(0, g, kk, jj, indcs.is); }
    // T_eq from the table closure of the final electron energy
    DvceArray1D<Real> tq("teq", 1);
    par_for("teq", DevExeSpace(), 0, 0, KOKKOS_LAMBDA(const int) {
      tq(0) = eos.Te(rho, e1/rho);
    });
    auto h_t = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tq);
    const Real teq = h_t(0);
    auto h_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                   pmhd->mgfld_opac_tbl.group_bounds);
    // Planck fraction over [eps_0, eps_G] at teq: (15/pi^4) int x^3/(e^x - 1) dx
    const Real x0 = h_b(0)/teq, x1 = std::fmin(h_b(ngr)/teq, 200.0);
    const int nq = 200000;                         // Simpson, even count
    const Real hq = (x1 - x0)/nq;
    auto f = [](Real x) { return (x > 0.0) ? x*x*x/std::expm1(x) : 0.0; };
    Real sq = f(x0) + f(x1);
    for (int q = 1; q < nq; ++q) { sq += ((q % 2) ? 4.0 : 2.0)*f(x0 + q*hq); }
    const Real pi = 3.14159265358979323846;
    const Real frac = 15.0/(pi*pi*pi*pi)*sq*hq/3.0;
    const Real er_want = a_want*std::pow(teq, 4)*frac;
    std::cout << "### (G2) T: " << te0 << " -> " << teq << " eV; groups " << h_b(0)
              << " - " << h_b(ngr) << " eV hold F = " << frac << " of a T^4;"
              << " sum E_g = " << er << " vs a T^4 F = " << er_want << " (rel "
              << er/er_want - 1.0 << "); energy " << (e1 + er)/e0 - 1.0 << std::endl;
    test.CheckTrue(std::fabs((e1 + er)/e0 - 1.0) < 1.0e-12,
                   "(G2) e_ele + sum_g E_g conserved by the coupling");
    // the same oracle-a rounding bound (tol_a): the code's F is machine-precision, the
    // Simpson sum here has error ~ h^4 = 1e-12, the band below eps_0/T_eq is 6e-9 of
    // a T^4 in BOTH F's (same range), and rtsafe stops at |dT| < 1e-14 T
    test.CheckTrue(std::fabs(er/er_want - 1.0) < tol_a,
                   "(G2) equilibrium sum_g E_g = a T^4 F (Stefan-Boltzmann, code units)");
    test.Finish();
    return;
  }

  // (E) ghost exchange of chi_g across MeshBlocks / ranks (separate invocation).
  if (pin->GetOrAddBoolean("problem", "exchange_only", false)) {
    const Real x1min = pin->GetReal("mesh", "x1min");
    const Real x1max = pin->GetReal("mesh", "x1max");
    auto size = pmbp->pmb->mb_size;
    const int nmb = pmbp->nmb_thispack;
    FillRamp(u0, eos, eidx, size, indcs.is, indcs.ie, x1min, x1max, true);
    pmhd->RefreshMgfldLocalChi();
    // oracle field: the TRUE state everywhere (ghosts too), refreshed without exchange
    DvceArray5D<Real> u_true("u_true", u0.extent_int(0), u0.extent_int(1),
                             u0.extent_int(2), u0.extent_int(3), u0.extent_int(4));
    FillRamp(u_true, eos, eidx, size, indcs.is, indcs.ie, x1min, x1max, false);
    DvceArray5D<Real> want("want", pmhd->mgfld_chi_cell.extent_int(0), ngr, n3, n2, n1);
    radiationfld::RefreshMultigroupChiField(u_true, eidx, eos, pmhd->mgfld_opac_tbl,
                                            dcgs, lcgs, pmhd->mgfld_chi_floor, nmb, want);
    auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                   pmhd->mgfld_chi_cell);
    auto h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), want);
    int compared_ghosts = 0, bad = 0;
    for (int m = 0; m < nmb; ++m) {
      for (int i = 0; i < n1; ++i) {
        Real x = size.h_view(m).x1min + (i - indcs.is + 0.5)*size.h_view(m).dx1;
        if (x < x1min || x > x1max) { continue; }   // physical-boundary ghost: skip
        if (i < indcs.is || i > indcs.ie) { ++compared_ghosts; }
        for (int g = 0; g < ngr; ++g) {
          Real w = h_w(m, g, kk, jj, i);
          if (!(std::fabs(h_c(m, g, kk, jj, i) - w) <= 1.0e-12*w)) { ++bad; }
        }
      }
    }
#if MPI_PARALLEL_ENABLED
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &compared_ghosts, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    test.CheckTrue(compared_ghosts > 0, "(E) internal block-face ghosts present ("
                   + std::to_string(compared_ghosts) + ")");
    test.CheckTrue(bad == 0, "(E) every in-domain chi_g (active + internal ghosts) == "
                   "chi_g of the true state despite stale u0 ghosts (" +
                   std::to_string(bad) + " mismatches)");
    test.Finish();
    return;   // Finish() returns on success; batteries B-D assume one MeshBlock
  }

  // (B) per-cell lookup on the real table.
  {
    FillTwoZone(u0, eos, eidx, 1.0, 1.0e-4, 10.0);
    pmhd->RefreshMgfldLocalChi();
    DvceArray5D<Real> want("want", pmhd->mgfld_chi_cell.extent_int(0), ngr, n3, n2, n1);
    OracleChi(u0, eos, pmhd->mgfld_opac_tbl, eidx, dcgs, lcgs, want);
    auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                   pmhd->mgfld_chi_cell);
    auto h_w = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), want);
    const Real floor = pmhd->mgfld_chi_floor;
    bool chain_ok = true, gap_ok = true;
    Real worst = 0.0;
    for (int g = 0; g < ngr; ++g) {
      for (int i = 0; i < n1; ++i) {
        Real w = (h_w(0, g, 0, 0, i) > floor) ? h_w(0, g, 0, 0, i) : floor;
        if (!(std::fabs(h_c(0, g, 0, 0, i) - w) <= 1.0e-12*w)) { chain_ok = false; }
      }
      Real liner = h_c(0, g, 0, 0, ng), gap = h_c(0, g, 0, 0, n1-1-ng);
      worst = std::fmax(worst, gap/liner);
      if (!(liner >= 1.0e3*gap)) { gap_ok = false; }
    }
    test.CheckTrue(chain_ok, "(B) refreshed chi_g == independent lookup chain, every "
                             "group and cell (ghosts included)");
    test.CheckTrue(gap_ok, "(B) gap chi_g is the GAP's opacity: >= 1e3 x below the "
                           "liner in every group (worst gap/liner = "
                           + std::to_string(worst) + ")");
    // Context (what #217 fixes): the frozen operator gives the gap the background chi_g.
    auto h_frz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), op->chi());
    bool frozen_wrong = true;
    for (int g = 0; g < ngr; ++g) {
      if (!(h_frz(g) > 10.0*h_c(0, g, 0, 0, n1-1-ng))) { frozen_wrong = false; }
    }
    test.CheckTrue(frozen_wrong, "(B) the frozen background chi_g over-states the gap "
                                 "opacity by > 10x in every group (what #217 fixes)");
  }

  // (C) harmonic face mean: thick|thin venting, closed-form face flux.
  const Real cc = op->c_light();
  const Real nl = pin->GetReal("mhd", "mgfld_n_larsen");
  const Real dx = pmbp->pmb->mb_size.h_view(0).dx1;
  const int imid = indcs.is + indcs.nx1/2;
  auto erad = pmhd->erad_mg;
  DvceArray5D<Real> rhs("rhs", erad.extent_int(0), ngr, n3, n2, n1);
  const Real chi_thick = 1.0e6, chi_thin = 1.0e-2, e_hi = 1.0, e_lo = 1.0e-6;
  auto face_flux = [&](Real chl, Real chr) {
    FillStep(pmhd->mgfld_chi_cell, erad, chl, chr, e_hi, e_lo, imid);
    op->OperatorAction(erad, rhs);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs);
    // only the interface face carries flux: rhs(imid-1) = -F_int/dx (Cartesian)
    return -h(0, 0, kk, jj, imid-1)*dx;
  };
  {
    Real f_loc = face_flux(chi_thick, chi_thin);
    Real f_thk = face_flux(chi_thick, chi_thick);
    // closed-form oracle, written out (no operator code): harmonic chi, Larsen, gated LF
    Real chif = 2.0*chi_thick*chi_thin/(chi_thick + chi_thin);
    Real dedx = (e_lo - e_hi)/dx, ef = 0.5*(e_hi + e_lo);
    Real R = std::fabs(dedx)/(chif*ef);
    Real lam = std::pow(std::pow(3.0, nl) + std::pow(R, nl), -1.0/nl);
    Real alf = cc*lam*R*std::fmax(0.0, 1.0 - 3.0*lam);
    Real upw = pin->GetOrAddReal("mhd", "mgfld_upwind", 1.0);
    Real f_exp = -(cc*lam/chif)*dedx - 0.5*upw*alf*(e_lo - e_hi);
    test.CheckNear(f_loc, f_exp, 1.0e-12, 0.0,
                   "(C) interface flux == closed form with the HARMONIC face chi");
    test.CheckTrue(f_loc >= 0.25*cc*e_hi, "(C) thick|thin face vents at >= 0.25 c E "
                   "(got F/cE = " + std::to_string(f_loc/(cc*e_hi)) + ")");
    test.CheckTrue(std::fabs(f_thk) <= 1.0e-4*cc*e_hi,
                   "(C) all-thick face passes only the diffusive trickle (F/cE = "
                   + std::to_string(f_thk/(cc*e_hi)) + ")");
  }

  // (D) uniform per-cell field == frozen operator (M(u) and dt).
  {
    Real x1min = pmbp->pmb->mb_size.h_view(0).x1min - ng*dx;
    FillUniform(pmhd->mgfld_chi_cell, op->chi(), erad, x1min, dx);
    op->OperatorAction(erad, rhs);
    Real dt_loc = op->ExplicitStableDt();
    auto h_loc = Kokkos::create_mirror(Kokkos::HostSpace(), rhs);
    Kokkos::deep_copy(h_loc, rhs);
    FLDMultigroupOperator frozen(pmbp, pin, erad, pmhd->mgfld_opac_tbl, cc,
                                 pin->GetReal("mhd", "mgfld_rho_bg"),
                                 pin->GetReal("mhd", "mgfld_te_bg"), nl, -1.0,
                                 pin->GetOrAddReal("mhd", "mgfld_efloor", 1.0e-30),
                                 pin->GetOrAddReal("mhd", "mgfld_upwind", 1.0));
    frozen.ScaleChi(lcgs);   // same 1/cm -> 1/code-length conversion MHD applies (cn4)
    frozen.OperatorAction(erad, rhs);
    Real dt_frz = frozen.ExplicitStableDt();
    auto h_frz = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs);
    Real maxrel = 0.0, scale = 0.0;
    for (int g = 0; g < ngr; ++g) {
      for (int i = indcs.is; i <= indcs.ie; ++i) {
        scale = std::fmax(scale, std::fabs(h_frz(0, g, kk, jj, i)));
      }
    }
    for (int g = 0; g < ngr; ++g) {
      for (int i = indcs.is; i <= indcs.ie; ++i) {
        maxrel = std::fmax(maxrel, std::fabs(h_loc(0, g, kk, jj, i)
                                             - h_frz(0, g, kk, jj, i))/scale);
      }
    }
    test.CheckTrue(scale > 0.0 && maxrel < 1.0e-13,
                   "(D) uniform local field reproduces the frozen M(u) (max rel "
                   + std::to_string(maxrel) + ")");
    test.CheckNear(dt_loc, dt_frz, 1.0e-13, 0.0,
                   "(D) uniform local field reproduces the frozen ExplicitStableDt");
  }

  // (D) uniform background state refreshes to the frozen chi_g (units agree)
  {
    const Real rho_c = pin->GetReal("mhd", "mgfld_rho_bg")/dcgs;
    FillTwoZone(u0, eos, eidx, rho_c, rho_c, pin->GetReal("mhd", "mgfld_te_bg"));
    pmhd->RefreshMgfldLocalChi();
    auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                   pmhd->mgfld_chi_cell);
    auto h_f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), op->chi());
    Real maxrel = 0.0;
    for (int g = 0; g < ngr; ++g) {
      maxrel = std::fmax(maxrel, std::fabs(h_c(0, g, kk, jj, indcs.is)/h_f(g) - 1.0));
    }
    test.CheckTrue(maxrel < 1.0e-6, "(D) uniform (rho_bg, te_bg) state refreshes to the "
                   "frozen chi_g, same code units (max rel " + std::to_string(maxrel)
                   + ")");
  }

  test.Finish();
}
