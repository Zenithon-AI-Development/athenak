"""
Auto-collected wrapper for the multigroup FLD per-cell chi_g(rho,Te) pgen-based unit
test (#217, the multigroup analog of grey #204).

Builds src/pgen/unit_tests/mgfld_local_chi_test.cpp
(-D PROBLEM=unit_tests/mgfld_local_chi_test) into the isolated tst/build_unit directory,
runs it against the REAL committed aluminum IONMIX table (inputs/ionmix/al-imx-004.cn4,
read both as the tabulated_3t EOS and, through `mgfld_opacity_cn4`, as the multigroup
opacity) at the B1 deck <units>, and asserts it exited 0.

Oracle: Layer 1 -- analytic.
The IONMIX table lookup chain evaluated independently per cell and
group (Te closure -> kappa_R,g(rho,Te) -> kappa*rho*L) on a liner|gap state, with the gap
>= 1e3 x more transparent in every group (RED against the frozen background scalar);
the closed-form Larsen flux-limited face flux with the HARMONIC face extinction
(Larsen limiter as in Olson, Auer & Hall 2000, written out in the test) at a
thick|thin interface, venting at >= 0.25 cE vs the all-thick diffusive trickle; and
uniform-field equivalence with the frozen operator's M(u) and stability dt.
"""

# Modules
import os

import test_suite.testutils as testutils


def test_run():
    """Build + run the multigroup local-chi unit test; pass iff it exits 0."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
    )
    passed = testutils.run_unit_test(
        "mgfld_local_chi_test",
        args=[f"mhd/eos_table={table}", f"mhd/mgfld_opacity_file={table}"],
    )
    assert passed, "mgfld_local_chi_test reported a failing check (nonzero exit)"


def test_run_exchange_multiblock():
    """Battery E on 4 MeshBlocks: chi_g ghosts come from the neighbour's active cells."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
    )
    passed = testutils.run_unit_test(
        "mgfld_local_chi_test",
        args=[f"mhd/eos_table={table}", f"mhd/mgfld_opacity_file={table}",
              "meshblock/nx1=8", "problem/exchange_only=true"],
    )
    assert passed, "mgfld_local_chi_test (E, 4 blocks) reported a failing check"


def test_run_coupling_units():
    """Battery F: the #230 coupling chi_P,g from the cn4 table is in 1/code-length."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
    )
    passed = testutils.run_unit_test(
        "mgfld_local_chi_test",
        args=[f"mhd/eos_table={table}", f"mhd/mgfld_opacity_file={table}",
              "mhd/strang_split=true", "mhd/mgfld_coupling=true",
              "mhd/mgfld_arad=1.0", "mhd/mgfld_kboltz=1.0",
              "mhd/mgfld_ele_energy=true", "mhd/mgfld_eos_aware=true",
              "problem/coupling_only=true"],
    )
    assert passed, "mgfld_local_chi_test battery F reported a failing check"
