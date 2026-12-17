"""
maglif history with every block on: 23 columns, more than the old limit of 20 (#348).

Deck tst/inputs/maglif_hist_columns.athinput: the #239 burn-history liner with the cons
block (problem/user_hist, 7 columns), the voltage-driven circuit (#236, 4), the
tracer and mass-coordinate BR columns (#237/#286, 4), the DT burn (#239, 6) and alpha
transport (#293, 2).  Before #348 NHISTORY_VARIABLES was 20, and this run stopped at the
first history write (burn block: "too many history columns").  Checks, a few steps in:
  1. the run finishes and the history has exactly the 23 columns, in the order
     MagLIFHistory documents (cons, circuit, BR, burn, alpha);
  2. the diagnostic blocks do not feed back: a second run with the cons and BR blocks
     off (12 columns) gives the same circuit, burn and alpha columns, digit for digit
     (%.15e), so no column was shifted, overwritten or dropped;
  3. the BR columns hold their analytic t = 0 value for a uniform premagnetization,
     BR(0) = BR_m(0) = B_z0 R_0 (Ellison 2025 Eq. 17; same check and tolerance as
     test_verify_maglif_bz_flux_cpu.py), and the cons mass column at t = 0 equals the
     exact discrete mass of the deck's cell-centred fuel | liner | vacuum step (1e-12),
     so no column holds garbage from past the end of an array.

Oracle: Layer 1 -- analytic.  The column layout is the documented fixed order; (2) is an
exact identity (diagnostics are write-only); (3) uses the closed-form SI field
calibration and the deck's piecewise-uniform initial state.
"""

import math
import os
import sys

import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs",
                     "maglif_hist_columns.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")

CONS = ["mass", "etot", "massr", "maxdivb", "maxdens", "nmb", "ncells"]
CIRCUIT = ["I_circuit", "V_cap", "V_load", "Bphi_flux"]
BR = ["R_fuel", "BR", "R_fuel_m", "BR_m"]
BURN = ["yield_n", "ndot", "edep_tn", "bw_Ti", "bw_p", "bw_rho"]
ALPHA = ["E_alpha", "edep_a"]

# deck values (tst/inputs/maglif_hist_columns.athinput)
BZ_TESLA = 35.0
DENSITY_CGS = 1.0
VELOCITY_CGS = 1.0e6
R_FUEL = 0.4           # code (0.04 cm / 0.1 cm)
R_LINER = 0.6
R_OUT = 1.0
D_FUEL, D_LINER, D_VAC = 0.01, 1.85, 0.001   # code density (g/cc, density_cgs = 1)
LZ = 1.0              # x3 extent (code)
DPHI = 1.0            # x2 extent (radians)
ARGS = ["time/tlim=2.0e-4", "output1/dt=1.0", "output2/dt=1.0e-4"]


def _tesla_to_code():
    """Independent SI calibration: B_code = B_T / sqrt(mu0_SI * P_unit[Pa])."""
    mu0 = 4.0e-7 * math.pi
    p_unit_pa = 0.1 * DENSITY_CGS * VELOCITY_CGS**2
    return 1.0 / math.sqrt(mu0 * p_unit_pa)


def _run(basename, extra):
    path = os.path.join(RUN_DIR, f"{basename}.user.hst")
    if os.path.exists(path):
        os.remove(path)
    ok = testutils.run_pgen("maglif", INPUT,
                            args=[f"job/basename={basename}"] + ARGS + extra)
    assert ok, f"maglif run {basename} failed (history overflow is fatal)"
    return path, athena_read.hst(path)


def _raw_rows(path):
    """The data rows as strings (the printed %.15e digits), header lines skipped."""
    with open(path) as f:
        return [ln.split() for ln in f if not ln.startswith("#") and ln.strip()]


def test_maglif_history_all_blocks():
    full_path, full = _run("maglif_hist_all", [])
    keys = [k for k in full.keys() if k not in ("time", "dt")]
    expect = CONS + CIRCUIT + BR + BURN + ALPHA
    assert len(expect) == 23 and len(expect) > 20
    assert keys == expect, f"history columns {keys} != expected layout {expect}"

    # (2) the diagnostic cons/BR blocks off: 12 columns, the shared ones identical
    sub_path, sub = _run("maglif_hist_sub", ["problem/user_hist=false",
                                             "problem/br_hist=false",
                                             "problem/br_mass=false"])
    sub_keys = [k for k in sub.keys() if k not in ("time", "dt")]
    assert sub_keys == CIRCUIT + BURN + ALPHA, f"subset columns {sub_keys}"
    rows_full, rows_sub = _raw_rows(full_path), _raw_rows(sub_path)
    assert len(rows_full) == len(rows_sub) >= 2
    off_full = 2 + len(CONS)                    # time, dt, cons
    for rf, rs in zip(rows_full, rows_sub):
        assert rf[:2] == rs[:2], "time/dt differ: the diagnostics changed the run"
        assert rf[off_full:off_full + 4] == rs[2:6], "circuit columns differ"
        assert rf[off_full + 8:] == rs[6:], "burn/alpha columns differ"
    # the compared burn and alpha columns are not trivially zero after t = 0
    for c in ("yield_n", "ndot", "edep_tn", "bw_Ti", "E_alpha"):
        assert full[c][-1] > 0.0, f"{c} is zero at the last row: weak comparison"

    # (3) analytic t = 0 values of the BR and cons columns
    bz0 = BZ_TESLA * _tesla_to_code()
    assert abs(full["BR"][0] / (bz0 * full["R_fuel"][0]) - 1.0) < 1e-10
    assert abs(full["BR_m"][0] / (bz0 * full["R_fuel_m"][0]) - 1.0) < 1e-10
    assert abs(full["R_fuel"][0] / R_FUEL - 1.0) < 1e-2   # the cell face nearest R_0
    # mass of the IC over the mesh: maglif assigns each cell the density of the region
    # holding its centre (fuel | liner | vacuum), cell volume 1/2 (rp^2 - rm^2) dphi dz
    # (dphi = dz = 1 as in the deck); the exact discrete sum, to round-off
    nx = 256
    m_exact = 0.0
    for i in range(nx):
        rm, rp = i * R_OUT / nx, (i + 1) * R_OUT / nx
        rc = 0.5 * (rm + rp)
        dens = D_FUEL if rc < R_FUEL else (D_LINER if rc < R_LINER else D_VAC)
        m_exact += dens * 0.5 * (rp**2 - rm**2) * DPHI * LZ
    assert abs(full["mass"][0] / m_exact - 1.0) < 1e-12, (
        f"mass(0) {full['mass'][0]:.15e} vs IC {m_exact:.15e}"
    )
    assert full["ncells"][0] == 256 and full["nmb"][0] == 1
    assert full["E_alpha"][-1] >= 0.0 and full["yield_n"][-1] > 0.0
