"""
maglif pgen writes the thermonuclear burn history (#239, B5/B6 observables).

Deck tst/inputs/maglif_burn_hist.athinput: the #237 premagnetized liner (fuel tracer in
scalar 0, BR history on) with a <burn> block (DT, burn only in the fuel tracer) whose T_i
calibration puts the fuel at T_i = 5 keV.  Checks, a few steps in (before the fuel
compresses or self-heats):
  1. the burn columns (yield_n, ndot, edep_tn, bw_Ti, bw_p, bw_rho) follow the maglif
     columns (R_fuel, BR) in the user history, so production runs see the burn
     observables;
  2. ndot and yield_n / t match the independent rate n_D n_T <sigma v>(5 keV) V_fuel
     (Bosch-Hale transcription of test_unit_hed_burn_cpu.py, itself checked against
     the published table there), and the burn-weighted T_i and rho are the fuel's.

Oracle: Layer 1 -- analytic.  Independent Bosch-Hale rate times the initial fuel
volume (pi r_fuel^2 L_z); the fuel state from the deck.
"""

import math
import os
import sys

import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "unit_tests"))
import athena_read  # noqa: E402
import test_unit_hed_burn_cpu as burn  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_burn_hist.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")
BASENAME = "maglif_burn_hist"

# deck values
R_FUEL_CM = 0.04
LZ_CM = 0.1            # x3 extent 1 code length = 1 mm
RHO_FUEL = 0.01        # g/cc
T_I_KEV = 5.0
T_U = 0.1 / 1.0e6      # code time [s] = length_cgs / velocity_cgs


def test_maglif_burn_history():
    hst_path = os.path.join(RUN_DIR, f"{BASENAME}.user.hst")
    if os.path.exists(hst_path):
        os.remove(hst_path)
    ok = testutils.run_pgen("maglif", INPUT,
                            args=["time/tlim=2.0e-4", "output1/dt=1.0",
                                  "output2/dt=1.0e-4"])
    assert ok, "maglif run with <burn> failed"
    h = athena_read.hst(hst_path)
    keys = list(h.keys())
    for c in ("R_fuel", "BR", "yield_n", "ndot", "edep_tn", "bw_Ti", "bw_p", "bw_rho"):
        assert c in h, f"history column {c} missing (columns: {keys})"
    assert keys.index("yield_n") > keys.index("BR"), "burn columns must follow BR"

    m_i = burn.ion_mass(0.5)
    n = RHO_FUEL / m_i
    vol = math.pi * R_FUEL_CM**2 * LZ_CM
    ndot0 = (0.5 * n) ** 2 * burn.sigv("dt", T_I_KEV) * vol      # neutrons / s

    # first output after t = 0 (t = 1e-4, a few steps): the fuel self-heats on a
    # ~0.015 code-time scale (5 keV DT at 0.01 g/cc, no losses), so T_i is still 5 keV
    # to <1% and <sigma v> to ~1%
    k = 1
    t_s = h["time"][k] * T_U
    assert abs(h["ndot"][k] / ndot0 - 1.0) < 0.05, (
        f"ndot {h['ndot'][k]:.4e} vs n_D n_T <sv> V = {ndot0:.4e}"
    )
    assert abs(h["yield_n"][k] / (ndot0 * t_s) - 1.0) < 0.05, "yield vs ndot0 t"
    assert abs(h["bw_Ti"][k] / T_I_KEV - 1.0) < 0.02, f"bw_Ti {h['bw_Ti'][k]}"
    assert abs(h["bw_rho"][k] / RHO_FUEL - 1.0) < 0.02, f"bw_rho {h['bw_rho'][k]}"
    assert h["edep_tn"][k] > 0.0
