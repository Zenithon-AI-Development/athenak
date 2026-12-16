"""
Multigroup matter-radiation coupling in the MHD driver (issue #230).

Builds src/pgen/unit_tests/mgfld_coupling_test.cpp (-D PROBLEM=unit_tests/
mgfld_coupling_test) into tst/build_unit and runs one leg per test function, asserting
each leg exited 0.

BACKGROUND.  The multigroup arrowhead coupling existed but only a verification pgen
called it; the driver ran the multigroup FLD operator transport-only.  #230 adds the
Strang-branch task MatterRadCouplingMGHalf behind <mhd> mgfld_coupling (default false =>
no change), with the gas or the electrons as the matter target and an ideal (c_v T) or
tabulated_3t electron closure.

Oracle: Layer 1 -- analytic.  A uniform box run through the real driver.  (relax) T and
every group energy E_g at the final time against an RK4 integration of
dE_g/dt = c chi_P,g (B_g(T) - E_g), de/dt = -sum_g dE_g/dt, with the group Planck
slices B_g from Simpson quadrature of the Planck integrand in the test (the code uses
series), chi_P,g read from the opacity table in the test, and T(e) from e = c_v T
(ideal) or by bisection on the table's rho e_e(rho,T); per-group rtol 2e-3.  (lock)
after many relaxation times every E_g equals a T_eq^4 [F_{g+1} - F_g] at the T_eq
solved from energy conservation.  (step) one driver step at beta_g ~ 1 equals two
backward-Euler half steps solved in the test (1e-9).
(edge, tabulated) one production half step at the table floor and ceiling: capped
emission/absorption (the groups share the cap), absorption matching a bisection oracle,
E_g >= 0.  Every driver leg: sum_g E_g + E conserved per cell to 1e-9,
the untouched species energy unchanged.  (off) gate off: bit-identical.
RED before #230: no driver task couples the groups to the gas (E_g never changes).
"""

# Modules
import os

import test_suite.testutils as testutils

_NAME = "mgfld_coupling_test"


def _opacity():
    return os.path.join(
        testutils._repo_root(), "inputs", "radiation_fld", "multigroup_opacity.cn4"
    )


def _tab_args():
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    return [
        "mhd/eos=tabulated_3t",
        f"mhd/eos_table={table}",
        "mhd/mgfld_eos_aware=true",
        "mhd/mgfld_kboltz=1.0",  # table temperatures and group bounds are both eV
    ]


def _run(args, what):
    passed = testutils.run_unit_test(
        _NAME, args=[f"mhd/mgfld_opacity_file={_opacity()}"] + args
    )
    assert passed, f"{_NAME} ({what}) reported a failing check (nonzero exit)"


def test_relax_electrons():
    """Hot radiation all in group 0 heats cold electrons: T, E_g follow RK4."""
    _run(["problem/check=relax"], "relax electrons")


def test_relax_cooling():
    """Hot electrons cool into cold radiation (spectrum builds in groups 1-2)."""
    _run(
        ["problem/check=relax", "problem/Te0=2.0", "problem/er0=1.0e-3"],
        "relax cooling",
    )


def test_relax_gas():
    """1T target: the gas internal energy exchanges, e_ele untouched."""
    _run(
        [
            "problem/check=relax",
            "mhd/mgfld_ele_energy=false",
            "problem/Te0=0.2",
            "problem/Ti0=0.2",
        ],
        "relax gas",
    )


def test_lock_planck():
    """Many relaxation times: E_g on the Planck spectrum at T_eq."""
    _run(["problem/check=lock", "mesh/x1max=1.0e-2", "time/tlim=6.0"], "lock")


def test_relax_tabulated():
    """tabulated_3t Al electrons: T, E_g follow RK4 with the table c_v,e."""
    _run(
        ["problem/check=relax"]
        + _tab_args()
        + [
            "problem/rho0=1.0e-3",
            "problem/Te0=30.0",  # eV
            "problem/Ti0=30.0",
            "problem/er0=1.0e-5",  # radiation holds ~1x the electron energy
            "mhd/mgfld_arad=1.0e-12",  # code a: a T^4 ~ e_ele at ~50 eV
            "mesh/x1max=3.0e-6",  # hydro dt ~ 3e-4 ns << group times 0.05-0.16 ns
            "time/tlim=0.3",
        ],
        "relax tabulated",
    )


def test_lock_tabulated():
    """tabulated_3t: Planck lock at T_eq from the table energy balance."""
    _run(
        ["problem/check=lock"]
        + _tab_args()
        + [
            "problem/rho0=1.0e-3",
            "problem/Te0=30.0",
            "problem/Ti0=30.0",
            "problem/er0=1.0e-5",
            "mhd/mgfld_arad=1.0e-12",
            "mesh/x1max=1.0e-4",
            "time/tlim=5.0",  # ~30 slowest group times
        ],
        "lock tabulated",
    )


def test_edge_tabulated():
    """One half step at the table floor: cap, absorption, E_g >= 0."""
    _run(
        ["problem/check=edge", "time/nlim=0"]
        + _tab_args()
        + ["problem/rho0=1.0e-3", "problem/er0=1.0e-5", "mhd/mgfld_arad=1.0e-6"],
        "edge tabulated",
    )


def test_edge_ceiling_tabulated():
    """Half step just below the table ceiling under strong radiation: capped at Tmax,
    every group taking the same share of its backward-Euler change."""
    _run(
        ["problem/check=edge", "problem/ceil=true", "time/nlim=0"]
        + _tab_args()
        + [
            "problem/rho0=1.0e-3",
            "mhd/mgfld_arad=1.0e-22",  # a Tmax^4 ~ e_ele at Tmax = 1e5 eV
        ],
        "edge ceiling",
    )


def test_strang_step():
    """One driver step at beta_g ~ 1: two backward-Euler half steps (Strang wrap)."""
    _run(["problem/check=step", "time/nlim=1", "mesh/x1max=1.0"], "step")


def test_gate_off():
    """mgfld_coupling=false: erad_mg and u0 bit-identical after the run."""
    _run(
        ["problem/check=off", "mhd/mgfld_coupling=false", "time/tlim=0.01"],
        "gate off",
    )
