"""
Tabulated 3T (IONMIX) EOS live MHD energy-update test (issue [P2]/#162).

Builds src/pgen/unit_tests/tabulated_mhd_energy_test.cpp (-D
PROBLEM=unit_tests/tabulated_mhd_energy_test) into the isolated tst/build_unit directory,
runs it against the real-material aluminum IONMIX table (inputs/ionmix/al-imx-004.cn4),
and asserts it exited 0 (all checks passed).

Where the #159 cons->prim unit test runs no integration, this test RUNS THE DRIVER
(nlim>0): a 1D periodic, field-free, at-rest aluminum plasma with a central electron+ion
temperature bump is integrated with rsolver=llf, which routes the hyperbolic gas pressure
through the tabulated inversion (#162, p_gas = p_ele(T_e) + p_ion(T_i) from the table).
The pgen's finalize hook then asserts:
  - the volume-integrated conserved total energy and the passive electron-energy scalar
    are each conserved to round-off across the live update (periodic + conservative LLF);
  - on the EVOLVED state the cached derived temperatures match the table forward relation
    rho*EnergyEle(rho,T_e) == e_ele (and the ion analogue) -- the live step used the
    table's T(rho,e), not an ideal-gamma value;
  - the tabulated pressure actually drove flow (max|v_x| grew to an O(1) fraction of the
    initial sound speed) -- the RED->GREEN discriminator, since without the [P2] routing
    the tabulated EOS hits the isothermal LLF branch (iso_cs=0) and stays at rest.

The .cn4 path is passed as an absolute-path command-line override because the unit-test
binary runs from tst/build_unit/<name>/src.

test_static_cyl (#282): the same binary with problem/amp=0 in cylindrical coordinates
(r in [0,1], axis + reflecting wall).  A uniform, field-free, static gas is an exact
equilibrium; the radial geometric source <1/r> p_gas must use the tabulated pressure the
LLF flux carries (before the fix it used p_gas = 0 because eos.is_ideal is false), so
max|v_r| must stay below 1e-10 cs0, with the r-weighted energy and e_ele integrals
conserved and the cached temperatures table-consistent.  The hlld leg checks the source
still matches the flux when the solver does not carry the table pressure (warned config).

Oracle: Layer 1 -- analytic.  Method-independent anchors (exact conservation of two
conserved integrals + the table's own forward/inverse round-trip on the final state;
the static leg: a uniform gas at rest is an exact equilibrium).
References: tabulated EOS inversion; FLASH IONMIX aluminum table (al-imx-004.cn4).
"""

# Modules
import os

import test_suite.testutils as testutils


def _table_path(fname):
    return os.path.join(testutils._repo_root(), "inputs", "ionmix", fname)


def test_run():
    """Build + run the tabulated-3T live energy-update test; pass iff it exits 0."""
    table = _table_path("al-imx-004.cn4")
    passed = testutils.run_unit_test(
        "tabulated_mhd_energy_test", args=[f"mhd/eos_table={table}"]
    )
    assert passed, "tabulated_mhd_energy_test reported a failing check (nonzero exit)"


def _static_cyl(extra=None):
    table = _table_path("al-imx-004.cn4")
    return testutils.run_unit_test(
        "tabulated_mhd_energy_test",
        args=[
            f"mhd/eos_table={table}",
            "coord/system=cylindrical",
            "mesh/ix1_bc=axis",
            "mesh/ox1_bc=reflect",
            "problem/amp=0.0",
        ] + (extra or []),
    )


def test_static_cyl_hlld():
    """#282 review: with hlld (flux p = 0) the source must not add a table pressure."""
    passed = _static_cyl(["mhd/rsolver=hlld"])
    assert passed, "tabulated static cylindrical gas with hlld did not stay at rest"


def test_static_cyl():
    """#282: uniform static tabulated gas in a closed r-cylinder stays at rest."""
    passed = _static_cyl()
    assert passed, (
        "tabulated_mhd_energy_test (static cylindrical, #282) reported a failing check: "
        "the cylindrical geometric source must carry the tabulated gas pressure"
    )
