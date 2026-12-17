"""Independent reference solution for the multigroup FLD Marshak front (#256).

Generates ``multigroup_front_mol.json``, the oracle of
``test_verify_multigroup_front_mol_cpu.py``.  Run it by hand (it needs scipy, which
CI does not install, and about a minute):

    python3 multigroup_front_mol.py [N_fine]       # default N_fine = 8192

WHAT IT SOLVES.  The continuum model the ``radiation_fld_multigroup_equilibration`` pgen
discretises (PART 2 of tst/inputs/multigroup_rad_equilibration.athinput):

    dE_g/dt  = d/dx( c lam(R_g)/chi_R,g dE_g/dx ) + c chi_P,g (B_g(T) - E_g)
    cv dT/dt = - sum_g c chi_P,g (B_g(T) - E_g)

* flux-limited diffusion with the Larsen limiter lam(R) = (3^n + R^n)^(-1/n), n = 2,
  R = |dE/dx| / (chi_R E) (R as defined by Levermore & Pomraning 1981, ApJ 248, 321;
  the Larsen limiter family as compared in Olson, Auer & Hall 2000, JQSRT 64, 619);
* group emission/absorption with B_g(T) = a T^4 [F(eps_{g+1}/kT) - F(eps_g/kT)], the
  Planck fraction F(x) = 15/pi^4 int_0^x t^3/(e^t - 1) dt evaluated by adaptive
  quadrature (Mihalas & Mihalas 1984, Foundations of Radiation Hydrodynamics, sec. 6.4);
* E_g(0, t) = e_source for every group (Dirichlet), zero gradient at x = 1, cold start.

HOW.  Method of lines.  The space operator is an independent re-implementation of the
SAME second-order finite-volume semi-discretization AthenaK uses (arithmetic face mean of
E inside R with a 1e-30 floor, Dirichlet ghost 2 e_source - E_0, zero-gradient outer
face), so only the TIME integration is independent: no operator splitting, no RKL2 and
no Lax-Friedrichs term; scipy's variable-order BDF with a sparse Jacobian and tight
tolerances (rtol 1e-9, atol 1e-12) integrates it in time.  The solution at N_fine cells
is restricted (block-averaged) to 2048 cells, so tests compare finite-volume cell
averages exactly.
``same_dx`` holds the same semi-discretization solved natively on 1024 cells: the
dt -> 0 limit of an LF-off AthenaK run on that grid.  No window is hard-coded: the
script derives the non-equilibrium wall layer (some group off its local Planck slice by
>= 5e-3 a T^4) and the locked front window (from the layer edge to where E_tot falls
within a decade of the cold floor) from ``same_dx`` (the grid the test compares on), with
the same rule the test applies, and records them.

ACCURACY (measured when the committed JSON was generated; printed by this script).  The
script also solves at N_fine/2 and N_fine/4, and records the observed order and the
Richardson estimate of the N_fine error per field over the window and the layer.  These
describe the continuum ``fields`` block and the spatial convergence of the shared
semi-discretization.  ``same_dx_vs_continuum`` records the spatial error of the 1024-cell
semi-discretization against the continuum, per field and region.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.sparse import lil_matrix

# Problem constants: tst/inputs/multigroup_rad_equilibration.athinput (PART 2) and the
# per-group extinctions the pgen writes to multigroup_rad_groups.dat for the committed
# opacity fixture inputs/radiation_fld/multigroup_rad_hydro_opacity.cn4 at
# (diff_rho, te_bg) = (1e-2, 1e2).
C, A, KB = 1.0, 1.0, 30.0
CHI_R = np.array([300.0, 200.0, 150.0])     # Rosseland (transport) extinction [1/length]
CHI_P = np.array([500.0, 400.0, 300.0])     # Planck (emission/absorption) extinction
BND = np.array([1.0, 10.0, 100.0, 1000.0])  # group photon-energy boundaries
CV = 1.0e-2 / (2.0 - 1.0)                   # diff_rho / (gamma - 1)
ESRC, EFLOOR, TFLOOR, TLIM, NL = 1.0, 1.0e-3, 0.1, 20.0, 2.0
N_OUT = 2048
N_SAME = 1024     # grid of the same-semi-discretization block (time-integration oracle)
LOCK_TOL = 5.0e-3  # local-Planck-lock level of test_verify_multigroup_rad_hydro
TOE = 10.0         # window ends where E_tot falls within a decade of the cold floor

_XS = np.logspace(-4.0, np.log10(60.0), 2000)


def _planck_integrand(t):
    return t**3 / np.expm1(t) if t > 0 else 0.0


_FS = np.array([15.0 / np.pi**4 * quad(_planck_integrand, 0.0, x, epsabs=1e-15,
                                       epsrel=1e-13, limit=200)[0] for x in _XS])
_FI = PchipInterpolator(np.log(_XS), _FS)


def planck_fraction(x):
    """F(x) by quadrature table (log-x PCHIP); small-x limit 15/pi^4 x^3/3; F = 1
    beyond x = 60 (1 - F(60) ~ 1e-20)."""
    x = np.asarray(x, dtype=float)
    out = np.where(x >= 60.0, 1.0, 0.0)
    small = x < 1.0e-4
    out = np.where(small, 15.0 / np.pi**4 * x**3 / 3.0, out)
    mid = (~small) & (x < 60.0)
    out[mid] = _FI(np.log(x[mid]))
    return out


def planck_groups(temp):
    """B_g(T) for every group, shape (3, N)."""
    temp = np.asarray(temp, dtype=float)
    frac = (planck_fraction(BND[1:, None] / (KB * temp[None, :]))
            - planck_fraction(BND[:-1, None] / (KB * temp[None, :])))
    return A * temp[None, :]**4 * frac


def solve(n_cells, rtol=1.0e-9, atol=1.0e-12):
    """Return (x, E[3, N], T[N]) at t = TLIM on n_cells uniform cells."""
    dx = 1.0 / n_cells
    x = (np.arange(n_cells) + 0.5) * dx

    def rhs(_t, u):
        U = u.reshape(n_cells, 4)            # per cell: E_0 E_1 E_2 T
        E = U[:, :3].T
        T = U[:, 3]
        ghost = 2.0 * ESRC - E[:, :1]        # face value e_source at x = 0
        Ee = np.concatenate([ghost, E, E[:, -1:]], axis=1)
        el, er = Ee[:, :-1], Ee[:, 1:]
        grad = (er - el) / dx
        R = np.abs(grad) / (CHI_R[:, None] * np.maximum(0.5 * (el + er), 1.0e-30))
        lam = (3.0**NL + R**NL) ** (-1.0 / NL)
        flux = -C * lam / CHI_R[:, None] * grad
        src = C * CHI_P[:, None] * (planck_groups(T) - E)
        dU = np.empty_like(U)
        dU[:, :3] = (-(flux[:, 1:] - flux[:, :-1]) / dx + src).T
        dU[:, 3] = -src.sum(axis=0) / CV
        return dU.ravel()

    S = lil_matrix((4 * n_cells, 4 * n_cells), dtype=np.int8)
    for i in range(n_cells):
        S[4 * i:4 * i + 4, 4 * i:4 * i + 4] = 1
        for g in range(3):
            if i > 0:
                S[4 * i + g, 4 * (i - 1) + g] = 1
            if i < n_cells - 1:
                S[4 * i + g, 4 * (i + 1) + g] = 1
    u0 = np.empty((n_cells, 4))
    u0[:, :3] = EFLOOR
    u0[:, 3] = TFLOOR
    t0 = time.time()
    sol = solve_ivp(rhs, (0.0, TLIM), u0.ravel(), method="BDF",
                    jac_sparsity=S.tocsr(), rtol=rtol, atol=atol, t_eval=[TLIM])
    assert sol.status == 0, sol.message
    U = sol.y[:, -1].reshape(n_cells, 4)
    print(f"  N={n_cells}: nfev={sol.nfev} njev={sol.njev} {time.time() - t0:.1f}s",
          flush=True)
    return x, U[:, :3].T, U[:, 3]


def restrict(f, n_out):
    """Block-average cell values to n_out cells (exact for FV cell averages)."""
    return f.reshape(f.shape[:-1] + (n_out, -1)).mean(axis=-1)


def regions(e, t):
    """Masks derived from the solution itself (no hard-coded x):
    layer  = the non-equilibrium wall layer, where some group is off its local Planck
             slice by >= LOCK_TOL a T^4 (the white wall spectrum thermalising);
    window = the locked front, from the layer edge to the toe where E_tot falls to
             TOE x the cold floor sum (beyond it the initial floor, not the front,
             sets E)."""
    b = planck_groups(t)
    dev = np.max(np.abs(e - b), axis=0) / (A * t ** 4)
    layer = dev >= LOCK_TOL
    window = (~layer) & (e.sum(axis=0) > TOE * e.shape[0] * EFLOOR)
    return layer, window


def masked_l1(a, b, m):
    return float(np.abs(a[m] - b[m]).sum() / np.abs(b[m]).sum())


def main():
    n_fine = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    levels = [n_fine // 4, n_fine // 2, n_fine]
    sols = {n: solve(n) for n in levels}
    xo = (np.arange(N_OUT) + 0.5) / N_OUT
    out = {n: np.vstack([restrict(sols[n][1], N_OUT), restrict(sols[n][2], N_OUT)])
           for n in levels}
    ref = out[n_fine]
    layer, window = regions(ref[:3], ref[3])   # fine-grid regions, for the accuracy table
    print(f"  layer x < {xo[layer].max():.4f}; window {xo[window][0]:.4f} .. "
          f"{xo[window][-1]:.4f}")
    acc = {}
    names = ["E_g0", "E_g1", "E_g2", "Te"]
    for region, m in (("window", window), ("layer", layer)):
        acc[region] = {}
        for k, name in enumerate(names):
            d1 = masked_l1(out[levels[0]][k], out[levels[1]][k], m)
            d2 = masked_l1(out[levels[1]][k], out[levels[2]][k], m)
            p = float(np.log2(d1 / d2))
            acc[region][name] = {"diff_quarter_half": d1, "diff_half_fine": d2,
                                 "observed_order": p,
                                 "richardson_error_fine": d2 / (2.0**p - 1.0)}
            print(f"  {region} {name}: L1 {d1:.2e} -> {d2:.2e}, order {p:.2f}, est. "
                  f"error at N={n_fine} "
                  f"{acc[region][name]['richardson_error_fine']:.1e}")
    xs, es, ts = solve(N_SAME)
    out_native = np.vstack([es, ts])
    s_layer, s_window = regions(es, ts)        # the regions the test uses
    cont = restrict(ref, N_SAME)
    vs_cont = {region: {name: float((out_native[k][m] - cont[k][m]).sum()
                                    / cont[k][m].sum())
                        for k, name in enumerate(names)}
               for region, m in (("window", s_window), ("layer", s_layer))}
    doc = {
        "description": "Method-of-lines reference (scipy BDF, no splitting, no LF) "
                       "for the multigroup FLD Marshak front of "
                       "multigroup_rad_equilibration.athinput PART 2, #256",
        "generator": "tst/test_suite/verification/reference/multigroup_front_mol.py",
        "n_fine": n_fine, "n_out": N_OUT, "t": TLIM,
        # every constant the oracle was solved with; the tests check them against the
        # groups file and the deck, so a changed fixture cannot drift silently
        "coefficients": {"c": C, "a": A, "kboltz": KB, "chi_R": CHI_R.tolist(),
                         "chi_P": CHI_P.tolist(), "bounds": BND.tolist(), "cv": CV,
                         "e_source": ESRC, "e_floor": EFLOOR, "t_floor": TFLOOR,
                         "tlim": TLIM, "n_larsen": NL},
        "regions": {"lock_tol": LOCK_TOL, "toe": TOE,
                    "same_dx_layer_cells": int(s_layer.sum()),
                    "same_dx_window_x": [float(xs[s_window][0]),
                                         float(xs[s_window][-1])]},
        # signed relative error of same_dx against the continuum (spatial error of the
        # 1024-cell semi-discretization)
        "same_dx_vs_continuum": vs_cont,
        "accuracy": acc,
        "x": [float(v) for v in xo],
        "fields": {name: [float(f"{v:.10g}") for v in ref[k]]
                   for k, name in enumerate(names)},
        # the same 2nd-order FV semi-discretization solved natively at N_SAME cells:
        # the dt -> 0 limit of an LF-off AthenaK run at N_SAME cells (isolates the
        # time-integration error: splitting + RKL2 + #255 guard)
        "n_same": N_SAME,
        "same_dx": {name: [float(f"{v:.10g}") for v in out_native[k]]
                    for k, name in enumerate(names)},
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "multigroup_front_mol.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
