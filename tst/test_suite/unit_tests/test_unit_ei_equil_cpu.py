"""
Electron-ion temperature equilibration as a driver source (issue #234, 3T 4/4).

Builds src/pgen/unit_tests/ei_equil_test.cpp (-D PROBLEM=unit_tests/ei_equil_test) into
tst/build_unit and runs one leg per test function, asserting each leg exited 0.

BACKGROUND.  T_e and T_i exchanged energy only through numerics: no driver task relaxed
them on the Spitzer time.  #234 adds <mhd> eiq_coupling (default false => no change): a
point-implicit e-i exchange (Spitzer rate, Lee-More Coulomb log) in the Strang wrap or
once per step on the Lie path, moving energy between e_ele and e_ion with E unchanged.

Oracle: Layer 1 -- analytic.  Closed form + RK4: dT_e/dt = -nu (T_e - T_i),
dT_i/dt = nu Z (T_e - T_i), nu = 2 (m_e/m_i)/tau_e(T_e), tau_e from the NRL Formulary
closed form, integrated by RK4 to the run's final time (Braginskii 1965; NRL Plasma
Formulary), with the deck's physical state written as literals.  The tabulated rate leg
integrates the same ODE with the table's c_v,s and Zbar by RK4 on the device.  The
Lee-More Coulomb log is checked against reference values computed independently in
Python.  E (= e_ele + e_ion in the quiescent, unmagnetized box) unchanged per cell.
RED before #234: nothing relaxes (T_e - T_i stays at its initial value).
"""

# Modules
import os

import test_suite.testutils as testutils

_NAME = "ei_equil_test"


def _run(args, what):
    passed = testutils.run_unit_test(_NAME, args=args)
    assert passed, f"{_NAME} ({what}) reported a failing check (nonzero exit)"


def test_relax_strang():
    """Real Strang driver: T_e, T_i follow the Spitzer RK4 oracle."""
    _run(["problem/check=relax"], "relax")


def test_relax_lie():
    """Lie path (one full point-implicit step per cycle)."""
    _run(["problem/check=lie", "mhd/strang_split=false"], "lie")


def test_gate_off():
    """Gate off: e_ele unchanged."""
    _run(["problem/check=off", "mhd/eiq_coupling=false", "time/nlim=10"], "off")


def test_tabulated():
    """tabulated_3t Al, solid density, one stiff step: capped at the common T*."""
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    _run(
        [
            "problem/check=tab",
            "mhd/eos=tabulated_3t",
            f"mhd/eos_table={table}",
            "mhd/eiq_lnlam=0.0",  # Lee-More
            "problem/Te0=20.0",  # eV
            "problem/Ti0=1.0",
            "units/density_cgs=2.7",
            "units/length_cgs=0.1",
            "units/velocity_cgs=1.0e8",
            "mesh/x1max=1.0",
            "time/nlim=1",  # one stiff step: uncapped, T_e would undershoot T_i
        ],
        "tab",
    )


def test_tabulated_rate():
    """tabulated_3t Al, low density, keV: the rate against a table RK4 oracle."""
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    _run(
        [
            "problem/check=tabrate",
            "mhd/eos=tabulated_3t",
            f"mhd/eos_table={table}",
            "mhd/eiq_lnlam=10.0",
            "problem/rho0=1.0e-6",  # 2.7e-6 g/cc: dt ~ 1e-2 of the equilibration time
            "problem/Te0=1000.0",  # eV
            "problem/Ti0=500.0",
            "units/density_cgs=2.7",
            "units/length_cgs=0.1",
            "units/velocity_cgs=1.0e8",  # code time 1 ns
            "mesh/x1max=1.0",
            "time/tlim=100.0",  # ~0.6 of the gap left: rate-sensitive
        ],
        "tabrate",
    )


def test_tabulated_rate_lee_more():
    """As test_tabulated_rate with the Lee-More log, recomputed by the oracle."""
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    _run(
        [
            "problem/check=tabrate",
            "mhd/eos=tabulated_3t",
            f"mhd/eos_table={table}",
            "mhd/eiq_lnlam=0.0",  # Lee-More
            "problem/rho0=1.0e-6",
            "problem/Te0=1000.0",
            "problem/Ti0=500.0",
            "units/density_cgs=2.7",
            "units/length_cgs=0.1",
            "units/velocity_cgs=1.0e8",
            "mesh/x1max=1.0",
            "time/tlim=100.0",
        ],
        "tabrate Lee-More",
    )


def test_relax_moving_magnetized():
    """Uniform v and B with B^2/2 ~ 10 e_int: e_ion = E - KE - ME - e_ele."""
    _run(["problem/check=relax", "problem/v0=3.0", "problem/B0=4.7"], "relax v, B")


def test_lee_more():
    """Lee-More Coulomb log vs independent reference values."""
    _run(["problem/check=lnl", "time/nlim=0"], "lnl")
