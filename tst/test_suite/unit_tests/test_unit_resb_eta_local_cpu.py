"""
Auto-collected wrapper for the per-cell resb magnetic diffusivity eta(rho,Te) pgen-based
unit test (#207).

Builds src/pgen/unit_tests/resb_eta_local_test.cpp
(-D PROBLEM=unit_tests/resb_eta_local_test) into the isolated tst/build_unit directory,
runs it against the REAL committed aluminum IONMIX table (inputs/ionmix/al-imx-004.cn4)
at the B1 deck <units>, and asserts it exited 0.  The test verifies the resb per-cell
eta refresh (diffusion/local_resistivity.hpp + the Lee-More bridge in
diffusion/variable_resistivity.hpp), its <mhd> resb_eta_local wiring, and the harmonic
face mean in ResistiveBphiOperator.  #278 battery (I): the table limits are the model's
limits.  The Al table starts at 1 eV.  An energy at or below e(Tmin) (half, zero,
negative) inverts to exactly Tmin, for T_e and T_i.  e, p, c_v and Zbar below Tmin, and
off-table densities, return the edge values (no extrapolation).  The production refresh
of a cold liner equals the Lee & More closed form at (rho, 1 eV, max(Zbar, zbar_min)).

Oracle: Layer 1 -- analytic.  NRL/Spitzer eta_par = 5.2e-5 Z lnL T^-1.5 Ohm m in hot
dilute plasma (NRL Plasma Formulary; Braginskii 1965); the Lee & More (1984)
minimum-mean-free-path closed form alpha0 m_e v_e/(n_e e^2 R0) at the shocked-liner
state; the Bloch-Grueneisen solid line below melt; the SI-calibrated constant at the
reference node (anchored by test_unit_operator_si_calibration_cpu); the exact
piecewise-linear two-layer steady state (continuous E = eta J) that the harmonic face
mean reproduces to round-off and the arithmetic mean does not; and (#278) the table's
own edge values, which every lookup outside the table must return exactly.
"""

# Modules
import os

import test_suite.testutils as testutils


def test_run():
    """Build + run the resb local-eta unit test; pass iff it exits 0."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
    )
    passed = testutils.run_unit_test(
        "resb_eta_local_test",
        args=[f"mhd/eos_table={table}"],
    )
    assert passed, "resb_eta_local_test reported a failing check (nonzero exit)"


def test_run_alpha0_z():
    """#277: same test with si_calib_alpha0_z=true; resb_eta_alpha0_z must follow it."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
    )
    passed = testutils.run_unit_test(
        "resb_eta_local_test",
        args=[f"mhd/eos_table={table}", "mhd/si_calib_alpha0_z=true",
              "problem/expect_alpha0_z=true"],
    )
    assert passed, "resb_eta_local_test (alpha0_z) reported a failing check"
