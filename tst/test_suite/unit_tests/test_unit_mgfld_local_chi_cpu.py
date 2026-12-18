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
Battery G (#287 item 3, mgfld_units_test.athinput, `mgfld_constants_from_units`): the
derived c, a, k against CODATA 2018 (a = 4 sigma_SB/c (e/k_B)^4, a different route from
the code's 8 pi^5 e^4/(15 h^3 c^3)), and Stefan-Boltzmann equilibrium through the real
coupling task: sum_g E_g = a T_eq^4 F with F the Planck fraction of the table's group
range by Simpson quadrature, energy conserved.  Giving a constant in the deck as well,
or deriving with the ideal closure (temperature not in eV), is refused.
"""

# Modules
import os
import subprocess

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


UNITS_DECK = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                          "mgfld_units_test.athinput")


def _units_args():
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    return [f"mhd/eos_table={table}", f"mhd/mgfld_opacity_file={table}"]


def test_run_units():
    """Battery G: multigroup c, a, k from <units>; Stefan-Boltzmann equilibrium."""
    passed = testutils.run_unit_test(
        "mgfld_local_chi_test", input_file=UNITS_DECK, args=_units_args())
    assert passed, "mgfld_local_chi_test battery G reported a failing check"


def _run_fatal(deck, extra):
    # builds the binary (a build error raises); battery G's own result is
    # test_run_units' job, so these refusal checks stay independent of it
    testutils.run_unit_test(
        "mgfld_local_chi_test", input_file=UNITS_DECK, args=_units_args())
    exe = os.path.join(testutils.unit_build_dir("mgfld_local_chi_test"), "src", "athena")
    assert os.path.exists(exe), "battery G binary missing"
    out = subprocess.run([exe, "-i", deck] + _units_args() + extra,
                         capture_output=True, text=True, errors="replace", check=False)
    return out.returncode, out.stdout


def test_units_two_sources_refused():
    """The constants given in the deck while deriving them from <units> are refused
    (mgfld_local_chi_test.athinput sets mgfld_c_light, mgfld_arad, mgfld_kboltz)."""
    deck = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        "mgfld_local_chi_test.athinput")
    code, text = _run_fatal(deck, ["mhd/mgfld_constants_from_units=true"])
    assert code != 0 and "derives mgfld_c_light" in text, text[-1500:]


def test_units_ideal_refused():
    """Deriving a and k needs the coupling temperature in eV (the table closure)."""
    code, text = _run_fatal(UNITS_DECK, ["mhd/mgfld_eos_aware=false"])
    assert code != 0 and "temperature in eV" in text, text[-1500:]
