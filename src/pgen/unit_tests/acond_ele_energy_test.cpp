//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file acond_ele_energy_test.cpp
//  \brief Unit test: two-temperature anisotropic conduction -- electron heat reaches the
//  electron energy e_ele, ion heat stays on the ions (issue #232, 3T consistency 2/4).
//
//  WHY.  The anisotropic Braginskii conduction operator diffused u0(IEN) only, on one
//  temperature.  The 3T formulation (ADR-0002) recovers e_ion = E - KE - ME - e_ele by
//  subtraction, so heat conducted by the ELECTRONS landed on the ions and T_e never felt
//  electron conduction.  #232 adds <mhd> acond_ele_energy (default off => byte-
//  identical): electrons conduct on grad T_e with kappa_e(T_e) into e_ele and E; ions
//  conduct on grad T_i with kappa_i(T_i) into E only.
//
//  The test drives the MHD package's OWN operator (pmhd->pacond_op, built from the deck)
//  through parabolic::OperatorSplitStep (the call OperatorSplitAnisoConduction and
//  StrangParabolicHalf make) on a frozen, quiescent background.  Legs (problem/check):
//
//  mode     (ideal, B along x, electrons + ions): a small cosine T_e mode, T_i uniform
//           and different.  Oracle (Layer 1, analytic): the discrete-Neumann cosine is
//           an exact eigenvector of the linearised parallel conduction operator, so the
//           T_e amplitude decays as exp(lambda_e t), lambda_s = -(2 D_s/dx^2)(1 -
//           cos(pi/N)), D_s = kpar_s(T_s0)/C_s, C_s = d e_s/d T_s.  T_i (e_ion) stays put
//           to round-off: electron heat no longer reaches the ions.  RED before #232:
//           e_ele never changes, the amplitude ratio is 1, not 1/e.
//  mode_ion (ideal, B along x, ions only): the mirror -- a cosine T_i mode decays at
//           lambda_i while e_ele stays put.
//  perp     (ideal, B along y, 1D in x, electrons + ions): cosine T_e AND T_i modes
//           ACROSS the field; each decays with its own perpendicular coefficient
//           kperp_s(T_s0) (pins the species perpendicular coefficients).  Weakly
//           magnetized (x_e ~ 3) so kperp/kpar is O(0.1) and the RKL2 stage count small.
//  oblique  (ideal, 2D, oblique magnetized B, electrons + ions, offset T_e and T_i hot
//           spots): Sharma-Hammett slopes active.  sum(e_ele) and sum(e_ion) each
//           conserved (insulated box), T_e and T_i maximum principles.
//  tab      (tabulated_3t Al table + acond_eos_aware, electrons + ions, T_e hot spot,
//           T_i uniform): d(e_ele) = d(IEN) per cell, e_ion unchanged, T_e relaxes,
//           conserved sums.  Run with c_v,e (gamma-1) << 1 in code units: stable only
//           because the explicit dt uses the species heat capacity.
//  off      (gate off): e_ele unchanged to round-off while IEN conducts (baseline).
//
//  Built/run by tst/test_suite/unit_tests/test_unit_acond_ele_energy_cpu.py.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "coordinates/cell_locations.hpp"
#include "driver/parabolic_integrator.hpp"
#include "diffusion/braginskii_transport.hpp"
#include "diffusion/aniso_conduction_operator.hpp"
#include "eos/eos.hpp"
#include "eos/eos_table_3t.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"
#include "pgen/unit_tests/unit_test.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {

//! \brief The AnisoCondParams the MHD constructor builds from the deck (uncalibrated
//! path).  The deck sets every value explicitly, so nothing round-trips a default.
anisocond::AnisoCondParams ParFromPin(ParameterInput *pin) {
  anisocond::AnisoCondParams p;
  p.zbar       = pin->GetReal("mhd","acond_zbar");
  p.mi_si      = pin->GetReal("mhd","acond_mi_si");
  p.lnlam      = pin->GetReal("mhd","acond_lnlam");
  p.dens_conv  = pin->GetReal("mhd","acond_dens_conv");
  p.temp_conv  = pin->GetReal("mhd","acond_temp_conv");
  p.bmag_conv  = pin->GetReal("mhd","acond_bmag_conv");
  p.kappa_conv = pin->GetReal("mhd","acond_kappa_conv");
  p.nlarsen    = pin->GetReal("mhd","acond_n_larsen");
  p.vfs        = pin->GetReal("mhd","acond_vfs");
  p.incl_e     = pin->GetBoolean("mhd","acond_incl_e");
  p.incl_i     = pin->GetBoolean("mhd","acond_incl_i");
  // #311 opt-in (absent from the deck => false, as in the MHD ctor)
  p.coeff_z    = pin->DoesParameterExist("mhd","acond_braginskii_z")
                 ? pin->GetBoolean("mhd","acond_braginskii_z") : false;
  return p;
}

//! rief #311 oracle rows: Braginskii (1965) Table II electron conduction coefficients
//! (gamma0, gamma0', gamma1', delta0, delta1) for integer Z = 1..4, typed here
//! independently of the closed forms in braginskii_transport.hpp.  Returns false for a
//! Z the table does not hold (the test then fails loudly).
bool TableIIConduction(Real z, Real &g0, Real &g0p, Real &g1p, Real &d0, Real &d1) {
  const Real tg0[4]  = {3.1616, 4.890, 6.064, 6.920};
  const Real tg0p[4] = {11.92, 5.118, 3.525, 2.841};
  const Real tg1p[4] = {4.664, 3.957, 3.721, 3.604};
  const Real td0[4]  = {3.7703, 1.0465, 0.5814, 0.4106};
  const Real td1[4]  = {14.79, 10.80, 9.618, 9.055};
  for (int n = 0; n < 4; ++n) {
    if (std::fabs(z - static_cast<Real>(n + 1)) < 1.0e-12) {
      g0 = tg0[n]; g0p = tg0p[n]; g1p = tg1p[n]; d0 = td0[n]; d1 = td1[n];
      return true;
    }
  }
  return false;
}

//! \brief Test-side species conductivities, built straight from the braginskii::
//! primitives (SIM-61 module, verified separately) with the species' own density,
//! charge, mass and temperature written out here -- independent of the operator's
//! SpeciesConductivities dispatch.  s=0 electrons (n_e = Z n_i, T_e), s=1 ions
//! (n_i, T_i).
void OracleKappa(const anisocond::AnisoCondParams &p, int s, Real rho, Real tcode,
                 Real bmag, Real &kpar, Real &kperp) {
  const Real ni = p.dens_conv*rho, ne = p.zbar*ni;
  const Real T = p.temp_conv*tcode, B = p.bmag_conv*bmag, L = p.lnlam;
  if (s == 0) {
    Real tau = braginskii::ElectronCollisionTime(ne, T, p.zbar, L);
    Real x = braginskii::ElectronGyroFrequency(B)*tau;
    kpar  = p.kappa_conv*braginskii::ConductivityParElectron(ne, T, tau);
    kperp = p.kappa_conv*braginskii::ConductivityPerpElectron(ne, T, tau, x);
    if (p.coeff_z) {   // #311: Table II rows at Z (the base scale n_e k^2 T tau/m_e)
      Real g0 = 0.0, g0p = 0.0, g1p = 0.0, d0 = 1.0, d1 = 0.0;
      if (!TableIIConduction(p.zbar, g0, g0p, g1p, d0, d1)) {
        std::cout << "### acond_ele_energy_test: no Table II row for Z=" << p.zbar
                  << std::endl;
        g0 = g0p = g1p = -1.0;   // a negative kappa fails every downstream check
      }
      const Real base = ne*SQR(braginskii::kBoltzmann)*T*tau/braginskii::kElectronMass;
      kpar  = p.kappa_conv*g0*base;
      kperp = p.kappa_conv*base*(g1p*x*x + g0p)/(x*x*x*x + d1*x*x + d0);
    }
  } else {
    Real tau = braginskii::IonCollisionTime(ni, T, p.zbar, p.mi_si, L);
    Real x = braginskii::IonGyroFrequency(B, p.zbar, p.mi_si)*tau;
    kpar  = p.kappa_conv*braginskii::ConductivityParIon(ni, T, tau, p.mi_si);
    kperp = p.kappa_conv*braginskii::ConductivityPerpIon(ni, T, tau, p.mi_si, x);
  }
}

//! \brief Global reduction over MPI ranks (identity on one rank), so every rank checks
//! the same values and Finish() exits the same way everywhere (#281).
Real Reduce(Real v, int how) {   // how: 0 sum, 1 max, 2 min
#if MPI_PARALLEL_ENABLED
  MPI_Op op = (how == 0) ? MPI_SUM : ((how == 1) ? MPI_MAX : MPI_MIN);
  MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_ATHENA_REAL, op, MPI_COMM_WORLD);
#else
  (void)how;
#endif
  return v;
}

using HostU = decltype(Kokkos::create_mirror_view(DvceArray5D<Real>()));

//! \brief A deep host COPY (never an alias, even when the device is the host).
HostU Snapshot(const DvceArray5D<Real> &u) {
  auto h = Kokkos::create_mirror(u);
  Kokkos::deep_copy(h, u);
  return h;
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  const std::string check = pin->GetOrAddString("problem","check","mode");
  unit_test::UnitTest test("acond_ele_energy_test[" + check + "]");
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *pmhd = pmbp->pmhd;
  if (pmhd == nullptr || pmhd->pacond_op == nullptr || pmhd->nscalars < 1) {
    std::cout << "### acond_ele_energy_test FAILED: needs <mhd> with "
              << "acond_operator_split=true and nscalars>=1" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const bool gate = pin->GetBoolean("mhd","acond_ele_energy");
  const bool tab  = pmhd->peos->eos_data.is_tabulated;
  const int nmhd  = pmhd->nmhd;
  const Real gamma = pmhd->peos->eos_data.gamma;
  const Real gm1 = gamma - 1.0;
  const anisocond::AnisoCondParams par = ParFromPin(pin);
  // ideal-EOS species scale factors (the 1T code-temperature scale, see EosAwareTemp)
  const Real zb = par.zbar;
  const Real fe = (1.0 + zb)/zb, fi = 1.0 + zb;

  parabolic::ParabolicIntegrator integ;
  integ.SetFromInput(pin);
  test.CheckTrue(integ.method() == parabolic::ParabolicMethod::sts,
                 "<time> parabolic_integrator parsed as sts");

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2;
  const int nmb1 = pmbp->nmb_thispack - 1;
  const Real x1min = pin->GetReal("mesh","x1min"), x1max = pin->GetReal("mesh","x1max");
  const Real x2min = pin->GetReal("mesh","x2min"), x2max = pin->GetReal("mesh","x2max");
  const int N1 = pin->GetInteger("mesh","nx1");
  const Real dx1 = (x1max - x1min)/static_cast<Real>(N1);
  const Real PI = std::acos(-1.0);
  const bool multi_d = pmy_mesh_->multi_d;

  // ---- background + species temperature profiles ----
  // ideal legs: temperatures on the 1T code-temperature scale; tab leg: eV table nodes
  auto tbl = pmhd->eos_tbl;
  const Real rho0 = tab ? tbl.RhoAt(tbl.nrho/2) : pin->GetOrAddReal("problem","rho0",1.0);
  const Real Te0  = tab ? tbl.TempAt(tbl.ntemp/2) : pin->GetOrAddReal("problem","T0",1.0);
  const Real Ti0  = pin->GetOrAddReal("problem","Ti_frac",0.5)*Te0;
  const Real ampe = pin->GetOrAddReal("problem","amp",1.0e-4);
  const Real ampi = pin->GetOrAddReal("problem","amp_i",0.0);
  const Real B0   = pin->GetOrAddReal("problem","B0",0.6);
  const Real bang = pin->GetOrAddReal("problem","b_angle_deg",0.0)*PI/180.0;
  const Real bx0 = B0*std::cos(bang), by0 = B0*std::sin(bang);
  const Real me = 0.5*B0*B0;
  const bool cosine = (check == "mode" || check == "mode_ion" || check == "perp"
                       || check == "off");
  const Real sig = pin->GetOrAddReal("problem","sigma",0.15);
  // hot-spot centre as a fraction of the box (default 0.5).  #281 MPI leg: off the
  // block corner, so one rank holds the hottest cells and binds the explicit dt.
  const Real xcf = pin->GetOrAddReal("problem","spot_frac",0.5);
  auto size = pmbp->pmb->mb_size;

  Kokkos::deep_copy(pmhd->b0.x1f, bx0);
  Kokkos::deep_copy(pmhd->b0.x2f, by0);
  Kokkos::deep_copy(pmhd->b0.x3f, 0.0);
  auto bcc = pmhd->bcc0;
  auto u0 = pmhd->u0;
  const int n3 = u0.extent_int(2), n2 = u0.extent_int(3), n1 = u0.extent_int(4);
  par_for("acond_ele_seed", DevExeSpace(), 0, nmb1, 0, n3-1, 0, n2-1, 0, n1-1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real x = CellCenterX(i-is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    Real y = multi_d ? CellCenterX(j-js, nx2, size.d_view(m).x2min, size.d_view(m).x2max)
                     : 0.0;
    Real te, ti;
    if (cosine) {
      Real c = Kokkos::cos(PI*(x - x1min)/(x1max - x1min));
      te = Te0*(1.0 + ampe*c);
      ti = Ti0*(1.0 + ampi*c);
    } else {
      // T_e hot spot at the centre; T_i hot spot offset by +sigma in x (oblique leg)
      Real xc = x1min + xcf*(x1max - x1min);
      Real yc = multi_d ? x2min + xcf*(x2max - x2min) : 0.0;
      Real r2e = (x - xc)*(x - xc) + (y - yc)*(y - yc);
      Real r2i = (x - xc - sig)*(x - xc - sig) + (y - yc)*(y - yc);
      te = Te0*(1.0 + ampe*Kokkos::exp(-r2e/(sig*sig)));
      ti = Ti0*(1.0 + ampi*Kokkos::exp(-r2i/(sig*sig)));
    }
    Real e_ele = tab ? rho0*tbl.EnergyEle(rho0, te) : rho0*te/(gm1*fe);
    Real e_ion = tab ? rho0*tbl.EnergyIon(rho0, ti) : rho0*ti/(gm1*fi);
    u0(m,IDN,k,j,i) = rho0;
    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;
    u0(m,IEN,k,j,i) = e_ele + e_ion + 0.5*(bx0*bx0 + by0*by0);
    u0(m,nmhd,k,j,i) = e_ele;
    bcc(m,IBX,k,j,i) = bx0;
    bcc(m,IBY,k,j,i) = by0;
    bcc(m,IBZ,k,j,i) = 0.0;
  });

  // ---- analytic eigen-rates at the background state (ideal legs) ----
  Real kpe, kte, kpi, kti;
  OracleKappa(par, 0, rho0, Te0, B0, kpe, kte);
  OracleKappa(par, 1, rho0, Ti0, B0, kpi, kti);
  if (!par.incl_e) { kpe = 0.0; kte = 0.0; }
  if (!par.incl_i) { kpi = 0.0; kti = 0.0; }
  // consistency: at one T the two species sum to the single-T Conductivities()
  Real k1p, k1t, s0p, s0t, s1p, s1t;
  anisocond::Conductivities(par, rho0, Te0, B0, k1p, k1t);
  anisocond::SpeciesConductivities(par, 0, rho0, Te0, B0, s0p, s0t);
  anisocond::SpeciesConductivities(par, 1, rho0, Te0, B0, s1p, s1t);
  test.CheckNear(s0p + s1p, k1p, 1.0e-12, 0.0, "kpar_e + kpar_i == single-T kpar");
  test.CheckNear(s0t + s1t, k1t, 1.0e-12, 0.0, "kperp_e + kperp_i == single-T kperp");
  const bool perp = (check == "perp");
  const Real Ce = rho0/(gm1*fe), Ci = rho0/(gm1*fi);   // d e_s / d T_s (ideal)
  const Real De = (perp ? kte : kpe)/Ce, Di = (perp ? kti : kpi)/Ci;
  const Real geo = (2.0/(dx1*dx1))*(1.0 - std::cos(PI/static_cast<Real>(N1)));
  const Real lam_e = -geo*De, lam_i = -geo*Di;
  int nsuper = 8;
  Real dt_super;
  if (cosine) {
    // one e-fold of the fastest active mode
    Real lmax = std::fmax(par.incl_e ? std::fabs(lam_e) : 0.0,
                          par.incl_i ? std::fabs(lam_i) : 0.0);
    dt_super = (1.0/lmax)/static_cast<Real>(nsuper);
  } else {
    nsuper = 4;
    // global min over ranks: one super-step size everywhere (ExplicitStableDt is local)
    dt_super = 20.0*Reduce(pmhd->pacond_op->ExplicitStableDt(), 2);
  }
  const Real tfinal = dt_super*nsuper;

  // ---- species temperatures on device (tabulated lookups are device functions) ----
  const Real ffe = fe, ffi = fi;
  auto species_t = [&](DvceArray5D<Real> &tt) {
    par_for("acond_ele_temps", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real rho = u0(m,IDN,k,j,i);
      Real ee = u0(m,nmhd,k,j,i);
      Real ei = u0(m,IEN,k,j,i) - me - ee;
      tt(m,0,k,j,i) = tab ? tbl.Te(rho, ee/rho) : ffe*gm1*ee/rho;
      tt(m,1,k,j,i) = tab ? tbl.Ti(rho, ei/rho) : ffi*gm1*ei/rho;
    });
  };
  DvceArray5D<Real> tt0("acond_tt0", u0.extent_int(0), 2, n3, n2, n1);
  DvceArray5D<Real> tt1("acond_tt1", u0.extent_int(0), 2, n3, n2, n1);
  species_t(tt0);
  auto h0 = Snapshot(u0);
  for (int n = 0; n < nsuper; ++n) {
    parabolic::OperatorSplitStep(integ, *pmhd->pacond_op, pmhd->u0, dt_super);
  }
  species_t(tt1);
  auto h1 = Snapshot(u0);
  auto ht0 = Snapshot(tt0);
  auto ht1 = Snapshot(tt1);

  // ---- host reductions over active cells ----
  Real se0 = 0.0, se1 = 0.0, si0 = 0.0, si1 = 0.0, sabe = 0.0, sabi = 0.0;
  Real max_dion = 0.0, max_dele = 0.0, max_den = 0.0, max_ien_vs_ele = 0.0;
  Real te0mx = -1.0e300, te0mn = 1.0e300, te1mx = -1.0e300, te1mn = 1.0e300;
  Real ti0mx = -1.0e300, ti0mn = 1.0e300, ti1mx = -1.0e300, ti1mn = 1.0e300;
  Real ne0 = 0.0, ne1 = 0.0, ni0 = 0.0, ni1 = 0.0;
  bool finite = true;
  // #281: the species sums are VOLUME-weighted (smaller fine cells under SMR; r dr dphi
  // dz in cylindrical), and reduced over MPI ranks below.
  const bool cyl = (pmbp->pcoord->coord_system != CoordSystem::cartesian);
  for (int m = 0; m <= nmb1; ++m) {
    const Real dvol = size.h_view(m).dx1*size.h_view(m).dx2*size.h_view(m).dx3;
    for (int k = ks; k <= ke; ++k) {
      for (int j = js; j <= je; ++j) {
        for (int i = is; i <= ie; ++i) {
          const Real vol = cyl ? dvol*CellCenterX(i-is, nx1, size.h_view(m).x1min,
                                                  size.h_view(m).x1max) : dvol;
          Real ee0 = h0(m,nmhd,k,j,i), ee1 = h1(m,nmhd,k,j,i);
          Real en0 = h0(m,IEN,k,j,i),  en1 = h1(m,IEN,k,j,i);
          finite = finite && std::isfinite(ee1) && std::isfinite(en1);
          Real ei0 = en0 - me - ee0, ei1 = en1 - me - ee1;
          se0 += vol*ee0; se1 += vol*ee1; si0 += vol*ei0; si1 += vol*ei1;
          sabe += vol*std::fabs(ee1 - ee0); sabi += vol*std::fabs(ei1 - ei0);
          max_dion = std::fmax(max_dion, std::fabs(ei1 - ei0)/std::fabs(ei0));
          max_dele = std::fmax(max_dele, std::fabs(ee1 - ee0)/std::fabs(ee0));
          max_den  = std::fmax(max_den, std::fabs(en1 - en0)/std::fabs(en0));
          max_ien_vs_ele = std::fmax(max_ien_vs_ele,
                                     std::fabs((ee1 - ee0) - (en1 - en0))/std::fabs(en0));
          Real a0 = ht0(m,0,k,j,i), a1 = ht1(m,0,k,j,i);
          Real b0 = ht0(m,1,k,j,i), b1 = ht1(m,1,k,j,i);
          te0mx = std::fmax(te0mx, a0); te0mn = std::fmin(te0mn, a0);
          te1mx = std::fmax(te1mx, a1); te1mn = std::fmin(te1mn, a1);
          ti0mx = std::fmax(ti0mx, b0); ti0mn = std::fmin(ti0mn, b0);
          ti1mx = std::fmax(ti1mx, b1); ti1mn = std::fmin(ti1mn, b1);
          if (cosine) {
            Real x = CellCenterX(i-is, nx1, size.h_view(m).x1min, size.h_view(m).x1max);
            Real c = std::cos(PI*(x - x1min)/(x1max - x1min));
            ne0 += (a0 - Te0)*c; ne1 += (a1 - Te0)*c;
            ni0 += (b0 - Ti0)*c; ni1 += (b1 - Ti0)*c;
          }
        }
      }
    }
  }
  se0 = Reduce(se0, 0); se1 = Reduce(se1, 0); si0 = Reduce(si0, 0); si1 = Reduce(si1, 0);
  sabe = Reduce(sabe, 0); sabi = Reduce(sabi, 0);
  ne0 = Reduce(ne0, 0); ne1 = Reduce(ne1, 0); ni0 = Reduce(ni0, 0); ni1 = Reduce(ni1, 0);
  max_dion = Reduce(max_dion, 1); max_dele = Reduce(max_dele, 1);
  max_den = Reduce(max_den, 1); max_ien_vs_ele = Reduce(max_ien_vs_ele, 1);
  te0mx = Reduce(te0mx, 1); te1mx = Reduce(te1mx, 1);
  ti0mx = Reduce(ti0mx, 1); ti1mx = Reduce(ti1mx, 1);
  te0mn = Reduce(te0mn, 2); te1mn = Reduce(te1mn, 2);
  ti0mn = Reduce(ti0mn, 2); ti1mn = Reduce(ti1mn, 2);
  finite = (Reduce(finite ? 1.0 : 0.0, 2) > 0.5);
  const Real re = (ne0 != 0.0) ? ne1/ne0 : 0.0;
  const Real ri = (ni0 != 0.0) ? ni1/ni0 : 0.0;
  const Real xe = std::exp(lam_e*tfinal), xi = std::exp(lam_i*tfinal);
  const Real drift_e = std::fabs(se1 - se0)/std::fmax(sabe, 1.0e-300);
  const Real drift_i = std::fabs(si1 - si0)/std::fmax(sabi, 1.0e-300);

  std::cout << std::setprecision(10) << "### acond_ele_energy_test[" << check << "]"
            << " gate=" << gate << " tab=" << tab
            << " Te_ratio=" << re << " expect=" << xe
            << " Ti_ratio=" << ri << " expect=" << xi
            << " max_dE/E=" << max_den << " max_de/e=" << max_dele
            << " max_dion/eion=" << max_dion
            << " drift_e=" << drift_e << " drift_i=" << drift_i
            << " moved_e=" << sabe << " moved_i=" << sabi
            << " nmb_total=" << pmy_mesh_->nmb_total << " multilevel="
            << pmy_mesh_->multilevel << " cyl=" << cyl
            << " Te0=[" << te0mn << "," << te0mx << "] Te1=[" << te1mn << ","
            << te1mx << "] Ti0=[" << ti0mn << "," << ti0mx << "] Ti1=[" << ti1mn << ","
            << ti1mx << "]" << std::endl;

  test.CheckTrue(finite, "state stays finite");
  test.CheckTrue(max_den > 1.0e-6*std::fmax(ampe, ampi),
                 "conduction moved energy (IEN changed)");
  if (check == "off") {
    test.CheckTrue(!gate, "off leg runs with the gate off");
    // the RKL2 recursion re-combines a zero-M component with weights summing to 1, so
    // it is held to round-off (not bit-for-bit)
    test.CheckTrue(max_dele <= 1.0e-12,
                   "gate OFF: e_ele unchanged to round-off (advection-only baseline)");
    test.Finish();
    return;
  }
  test.CheckTrue(gate, "leg runs with acond_ele_energy=true");
  // insulated box: each species' energy is conserved (round-off of the sums allowed)
  test.CheckTrue(std::fabs(se1 - se0) <= 1.0e-10*sabe + 1.0e-12*std::fabs(se0),
                 "sum(e_ele) conserved");
  test.CheckTrue(std::fabs(si1 - si0) <= 1.0e-10*sabi + 1.0e-12*std::fabs(si0),
                 "sum(e_ion) conserved");
  if (check == "mode") {
    test.CheckTrue(par.incl_e && par.incl_i, "mode leg: electrons + ions");
    test.CheckNear(re, xe, 5.0e-3, 0.0, "T_e mode decays at exp(lambda_e t)");
    test.CheckTrue(max_dion < 1.0e-12, "T_i uniform: e_ion unchanged per cell");
    test.CheckTrue(max_ien_vs_ele < 1.0e-12, "d(e_ele) == d(IEN) per cell");
  } else if (check == "mode_ion") {
    test.CheckTrue(!par.incl_e && par.incl_i, "mode_ion leg: ions only");
    test.CheckNear(ri, xi, 5.0e-3, 0.0, "T_i mode decays at exp(lambda_i t)");
    test.CheckTrue(max_dele < 1.0e-12, "ions only: e_ele unchanged per cell");
  } else if (check == "perp") {
    test.CheckTrue(par.incl_e && par.incl_i, "perp leg: electrons + ions");
    test.CheckTrue(kte < 0.5*kpe,
                   "magnetized electrons: kperp_e distinct from kpar_e (perp pinned)");
    test.CheckNear(re, xe, 5.0e-3, 0.0, "cross-field T_e mode decays at kperp_e");
    test.CheckNear(ri, xi, 5.0e-3, 0.0, "cross-field T_i mode decays at kperp_i");
  } else if (check == "oblique") {
    test.CheckTrue(multi_d, "oblique leg is multi-dimensional");
    const int want_nmb = pin->GetOrAddInteger("problem","want_nmb",0);
    if (want_nmb > 0) {
      test.CheckTrue(pmy_mesh_->nmb_total >= want_nmb, "leg spans the requested blocks");
    }
    const int want_ranks = pin->GetOrAddInteger("problem","want_ranks",0);
    if (want_ranks > 0) {
      test.CheckTrue(global_variable::nranks >= want_ranks, "leg runs on >1 MPI rank");
    }
    if (pin->GetOrAddBoolean("problem","want_multilevel",false)) {
      test.CheckTrue(pmy_mesh_->multilevel, "leg runs on a refined (multilevel) mesh");
    }
    if (pin->GetOrAddBoolean("problem","want_cyl",false)) {
      test.CheckTrue(cyl, "leg runs in cylindrical coordinates");
    }
    test.CheckTrue(te1mx <= te0mx*(1.0 + 1.0e-12) && te1mn >= te0mn*(1.0 - 1.0e-12),
                   "T_e maximum principle (no new extrema)");
    test.CheckTrue(ti1mx <= ti0mx*(1.0 + 1.0e-12) && ti1mn >= ti0mn*(1.0 - 1.0e-12),
                   "T_i maximum principle (no new extrema)");
    test.CheckTrue(te1mx < te0mx && ti1mx < ti0mx, "both hot spots relax");
  } else if (check == "tab") {
    test.CheckTrue(par.incl_e && par.incl_i, "tab leg: electrons + ions");
    test.CheckTrue(max_ien_vs_ele <= 1.0e-12, "tabulated: d(e_ele) == d(IEN) per cell");
    test.CheckTrue(max_dion < 1.0e-10, "tabulated: T_i uniform => e_ion unchanged");
    test.CheckTrue(te1mx < te0mx && te1mn >= te0mn*(1.0 - 1.0e-12),
                   "tabulated: the T_e hot spot relaxes, no undershoot");
  }
  test.Finish();
}
