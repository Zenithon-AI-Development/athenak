"""
Grey matter-radiation exchange heats/cools the electrons (issue #233, 3T 3/4).

Builds src/pgen/unit_tests/mrad_ele_energy_test.cpp
(-D PROBLEM=unit_tests/mrad_ele_energy_test) into tst/build_unit and runs one leg per
test function, asserting each leg exited 0.

BACKGROUND.  MHD::MatterRadCouplingHalf exchanged erad <-> u0(IEN) only, so with
e_ion = E - KE - ME - e_ele (ADR-0002) radiative heating/cooling landed on the ions and
never reached T_e.  #233 adds <mhd> mrad_ele_energy (default false => byte-identical):
the exchange is solved on T_e with the electron heat capacity and applied to e_ele and E.

Oracle: Layer 1 -- analytic.  The backward-Euler electron-radiation exchange
e_e(T) - e_ele^n = -X, X = beta/(1+beta)(a T^4 - E_r^n), beta = (dt/2) c chi_a.  Ideal
EOS (e_ele = c_v T): solved by an independent Newton iteration in the test (the code uses
the closed-form quartic root, Bowers & Wilson 1991 / AthenaK radiation_source.cpp).
tabulated_3t Al table: the same balance on the table's own rho e_e(rho,T), solved in the
test by plain bisection (the code uses safeguarded Newton).  Checks: d(E_r) = X,
d(e_ele) = d(E) = -X, e_ion unchanged, E_gas + E_rad conserved, e_ele > 0 and on the table
at the solved T.  The stiff leg sits where a C_e T_e linearisation would go negative,
the floor leg starts a cell at the table floor.  The driver legs run the real
Strang-split driver and checks e_ele + E_r conserved per cell with e_ion fixed.  The
legacy leg pins the gate-off path bit-identical to the old e_gas exchange.  RED before
#233: e_ele never changes, d(e_ele) = 0 != -X.
"""

# Modules
import os

import test_suite.testutils as testutils

_NAME = "mrad_ele_energy_test"


def _tab_args():
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    return [
        "mhd/eos=tabulated_3t",
        f"mhd/eos_table={table}",
        "mhd/mrad_eos_aware=true",
    ]


def _run(args, what):
    passed = testutils.run_unit_test(_NAME, args=args)
    assert passed, f"{_NAME} ({what}) reported a failing check (nonzero exit)"


def test_direct_ideal():
    """Ideal EOS: d(e_ele) = d(E) = -d(E_r) = -X (Newton oracle)."""
    _run(["problem/check=direct"], "direct ideal")


def test_direct_tabulated():
    """tabulated_3t: exchange on the table T_e and c_v,e."""
    _run(
        ["problem/check=direct"]
        + _tab_args()
        + [
            "problem/Te0=20.0",  # eV
            "mhd/mrad_arad=3.0e-9",  # code a: a T_e^4 comparable to e_ele at ~20 eV
        ],
        "direct tabulated",
    )


def test_direct_tabulated_first_bisect():
    """#287: weak radiation (a T^4 << e_ele) and E_r ~ 1-45 e_ele in the heating cells.
    In cells 0-2 the solver's first Newton step from sqrt(Tmin Tmax) = 316 eV is 320-334
    eV down, below Tmin = 1 eV, so the first step is a bisection (cells 3-7 take Newton).
    Before the fix that step reported dx = 0, the solver stopped at 316 eV and X was
    wrong by 28x to 4e8x in cells 0-2; the bisection oracle in the test catches it."""
    _run(
        ["problem/check=direct"]
        + _tab_args()
        + [
            "problem/Te0=20.0",  # eV
            "problem/er_frac=0.3",  # cell 0: E_r < a T^4 (cools, tiny X)
            "problem/er_slope=1.0e6",  # cells 1-7: E_r ~ 1-7 x e_ele (heat)
            "mhd/mrad_arad=1.0e-15",  # a T^4 ~ 1e-10 << e_ele ~ 2e-4 at 20 eV
        ],
        "direct tabulated, first step a bisection",
    )


def test_stiff_tabulated():
    """Stiff emission, E_r = 0, 4-7.5 eV where c_v,e T_e/e_ele ~ 2.7: a C_e T_e
    linearisation would push e_ele negative; the table solve keeps it positive."""
    _run(
        ["problem/check=stiff"]
        + _tab_args()
        + [
            "problem/Te0=4.0",
            "problem/rho0=1.0e-3",
            "problem/er_frac=0.0",
            "problem/er_slope=0.0",
            "problem/B0=1.0e-6",
            "mhd/mrad_arad=1.0e-8",
        ],
        "stiff tabulated",
    )


def test_floor_tabulated():
    """A cell exactly at the table floor (1 eV, the maglif liner seed) still absorbs."""
    _run(
        ["problem/check=floor"]
        + _tab_args()
        + [
            "problem/Te0=1.0",  # = Tmin of al-imx-004
            "problem/rho0=1.0",
            "problem/er_frac=3.0",  # E_r > a T_e^4 in every cell
            "problem/er_slope=0.0",
            "problem/B0=1.0e-6",
            "mhd/mrad_arad=1.0e-6",
        ],
        "floor tabulated",
    )


def test_legacy_gate_off():
    """Gate off: bit-identical to the legacy e_gas exchange; e_ele untouched."""
    _run(["problem/check=legacy", "mhd/mrad_ele_energy=false"], "legacy")


def test_driver():
    """Real Strang driver: e_ele + E_r conserved per cell, e_ion unchanged."""
    _run(["problem/check=driver", "time/nlim=4"], "driver")


def test_driver_tabulated():
    """Real Strang driver on tabulated_3t: the table solver inside the task list."""
    _run(
        ["problem/check=driver", "time/nlim=4"]
        + _tab_args()
        + ["problem/Te0=20.0", "mhd/mrad_arad=3.0e-9"],
        "driver tabulated",
    )
