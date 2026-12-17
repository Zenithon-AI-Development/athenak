"""
Two-temperature anisotropic conduction: electron heat reaches e_ele (issue #232, 3T 2/4).

Builds src/pgen/unit_tests/acond_ele_energy_test.cpp
(-D PROBLEM=unit_tests/acond_ele_energy_test) into tst/build_unit and runs one leg per
test function (problem/check override), asserting each leg exited 0.

BACKGROUND.  The anisotropic Braginskii conduction operator diffused only the total
energy u0(IEN), on one temperature.  The 3T formulation recovers e_ion = E - KE - ME -
e_ele by subtraction, so heat conducted by the electrons landed on the ions and T_e
never felt electron conduction.  #232 adds <mhd> acond_ele_energy (default false =>
byte-identical): electrons conduct on grad T_e with kappa_e(T_e) into e_ele and E, ions
on grad T_i with kappa_i(T_i) into E only, each with the same Sharma-Hammett slopes and
Larsen form as the single-T flux.

Oracle: Layer 1 -- analytic.  The discrete-Neumann cosine is an exact eigenvector of the
linearised conduction operator, so each species' mode decays as exp(lambda_s t),
lambda_s = -(2 D_s/dx^2)(1 - cos(pi/N)), D_s = kappa_s(T_s0)/(d e_s/d T_s), kappa_s built
in the test from the braginskii:: primitives with the species' own n, Z, m, T, with the
parallel coefficient for a mode along B (mode, mode_ion) and the perpendicular one for a
mode across B (perp) (Braginskii 1965; same eigenmode oracle as
test_verify_aniso_conduction_multiblock).  The other species stays put to round-off.
oblique/tab: per-species energy conservation in the insulated box, the T_e and T_i
maximum principles, d(e_ele) = d(IEN) when T_i is uniform.  RED before #232: e_ele never
changes, so the T_e mode ratio is 1 instead of 1/e and e_ion absorbs the electron heat.

#281 gate-on coverage, each asserting the VOLUME-weighted sums of e_ele and e_ion are
conserved in the insulated box (plus both maximum principles): static SMR (the c/f ghost
exchange and the flux correction on the e_ele index), cylindrical (r, phi) with r dr dphi
weights, and the Larsen cap on.  The Larsen leg also runs the same state uncapped and
checks the cap cuts the electron heat moved (it must bind) while, with the shared speed,
the ion heat moved stays within 1% (the ion flux is far below that limit, ADR-0006); a
small acond_vfs_ion then caps the ions and leaves e_ele exactly as before.  The MPI leg is
test_unit_acond_ele_energy_mpicpu.py.

#311 legs (acond_braginskii_z, Z = 3): the same mode / perp eigenmode checks with the
electron kappa built in the test from Braginskii (1965) Table II rows typed in the test
(gamma0 = 6.064, gamma0' = 3.525, gamma1' = 3.721, delta0 = 0.5814, delta1 = 9.618), not
from the closed forms the operator uses; with the Z=1 coefficients the T_e mode would
decay ~1.9x too slowly.
"""

# Modules
import os
import re
import subprocess

import test_suite.testutils as testutils

_NAME = "acond_ele_energy_test"


def _table_path(name):
    """Absolute path to a real IONMIX table (the binary runs from tst/build_unit)."""
    return os.path.join(testutils._repo_root(), "inputs", "ionmix", name)


def _deck(name):
    return os.path.join(testutils._repo_root(), "inputs", "unit_tests", name)


def _run(args, what, input_file=None):
    passed = testutils.run_unit_test(_NAME, input_file=input_file, args=args)
    assert passed, f"{_NAME} ({what}) reported a failing check (nonzero exit)"


def _moved(args):
    """Run the built binary (tst/build_unit/<name>/src, as run_unit_test builds it) and
    return (moved_e, moved_i) from its summary line; exit 0 means every check passed."""
    exe = os.path.join(testutils.unit_build_dir(_NAME), "src", "athena")
    out = subprocess.run(
        [exe, "-i", _deck(_NAME + ".athinput")] + args,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    assert out.returncode == 0, f"{_NAME} rerun failed:\n{out.stdout[-2000:]}"
    me = re.search(r"moved_e=(\S+)", out.stdout)
    mi = re.search(r"moved_i=(\S+)", out.stdout)
    assert me and mi, "summary line without moved_e/moved_i"
    return float(me.group(1)), float(mi.group(1))


def test_mode():
    """T_e mode along B decays at kappa_par,e; T_i (uniform) stays put."""
    _run(["problem/check=mode"], "mode")


def test_mode_ion():
    """Ions only: T_i mode along B decays at kappa_par,i; e_ele stays put."""
    _run(
        [
            "problem/check=mode_ion",
            "mhd/acond_incl_e=false",
            "problem/amp=0.0",
            "problem/amp_i=1.0e-4",
        ],
        "mode_ion",
    )


def test_mode_z3():
    """Z=3: f_e=4/3 != f_i=4 (catches a swapped species scale), electron mode."""
    _run(["problem/check=mode", "mhd/acond_zbar=3.0"], "mode Z=3")


def test_mode_z3_braginskii_z():
    """#311: Z=3 with acond_braginskii_z: the T_e mode decays at Table II gamma0(3)."""
    _run(
        ["problem/check=mode", "mhd/acond_zbar=3.0", "mhd/acond_braginskii_z=true"],
        "mode Z=3 braginskii_z",
    )


def test_perp_z3_braginskii_z():
    """#311: Z=3 with acond_braginskii_z, cross-field modes at the Table II perp fit."""
    _run(
        [
            "problem/check=perp",
            "problem/b_angle_deg=90",
            "problem/amp_i=1.0e-4",
            "problem/B0=1.0e-6",
            "mhd/acond_zbar=3.0",
            "mhd/acond_braginskii_z=true",
        ],
        "perp Z=3 braginskii_z",
    )


def test_mode_ion_z3():
    """Z=3, ions only: the ion mode on the f_i = 1+Z scale."""
    _run(
        [
            "problem/check=mode_ion",
            "mhd/acond_zbar=3.0",
            "mhd/acond_incl_e=false",
            "problem/amp=0.0",
            "problem/amp_i=1.0e-4",
        ],
        "mode_ion Z=3",
    )


def test_perp():
    """T_e and T_i modes across B decay at their own kappa_perp."""
    _run(
        [
            "problem/check=perp",
            "problem/b_angle_deg=90",
            "problem/amp_i=1.0e-4",
            # weakly magnetized (omega_ce tau_e ~ 3): kperp/kpar ~ 0.1 keeps the RKL2
            # stage count (set by kpar) small while kperp still differs from kpar
            "problem/B0=1.0e-6",
        ],
        "perp",
    )


def test_gate_off_baseline():
    """Default-off: e_ele unchanged (round-off) while IEN conducts."""
    _run(["problem/check=off", "mhd/acond_ele_energy=false"], "off")


def test_oblique_2d():
    """2D oblique field: per-species conservation and maximum principles."""
    _run(
        [
            "problem/check=oblique",
            "mesh/nx2=64",
            "meshblock/nx2=32",
            "problem/b_angle_deg=30",
            "problem/amp=0.5",
            "problem/amp_i=0.5",
        ],
        "oblique",
    )


def test_tabulated():
    """tabulated_3t + acond_eos_aware: d(e_ele) = d(IEN), T_i unchanged."""
    _run(
        [
            "problem/check=tab",
            "mhd/eos=tabulated_3t",
            "mhd/acond_eos_aware=true",
            f"mhd/eos_table={_table_path('al-imx-004.cn4')}",
            "mhd/eos_mass_per_ion=4.4804e-23",
            "mhd/acond_temp_conv=11604.518",  # eV -> K
            "mhd/acond_dens_conv=2.2319e28",  # g/cc -> Al ion number density [m^-3]
            "problem/amp=0.3",
            "mhd/acond_zbar=3.0",  # aluminium-like ion: Z and m_i consistent with table
            "mhd/acond_mi_si=4.4804e-26",
            # code energies = cgs/1e14: c_v,e*(gamma-1) ~ 0.006 < 1, so the run is
            # stable only with the species-heat-capacity explicit dt (#232)
            "units/velocity_cgs=1e7",
        ],
        "tab",
    )


_OBLIQUE = [
    "problem/check=oblique",
    "mesh/nx2=64",
    "meshblock/nx2=32",
    "problem/b_angle_deg=30",
    "problem/amp=0.5",
    "problem/amp_i=0.5",
]


def test_oblique_smr():
    """Static SMR (centre refined): conservation across the c/f boundaries."""
    _run([], "oblique SMR", input_file=_deck("acond_ele_energy_smr_test.athinput"))


def test_oblique_cylindrical():
    """Cylindrical (r, phi) annulus: r dr dphi-weighted conservation."""
    _run(
        [], "oblique cylindrical", input_file=_deck("acond_ele_energy_cyl_test.athinput")
    )


def test_oblique_larsen():
    """Larsen cap on: conservation holds; the shared cap binds on the electrons only, and
    the separate ion speed (acond_vfs_ion, #281) caps the ions without touching e_ele."""
    capped = _OBLIQUE + ["mhd/acond_vfs=1.0", "mhd/acond_vfs_ion=1.0"]
    ion_capped = _OBLIQUE + ["mhd/acond_vfs=1.0", "mhd/acond_vfs_ion=0.01"]
    # _moved() asserts exit 0, i.e. every check in the leg passed
    assert testutils.run_unit_test(_NAME, args=_OBLIQUE), "oblique leg (build + run)"
    me_u, mi_u = _moved(_OBLIQUE + ["mhd/acond_vfs=-1.0", "mhd/acond_vfs_ion=-1.0"])
    me_c, mi_c = _moved(capped)
    me_ic, mi_ic = _moved(ion_capped)
    assert me_c < 0.5 * me_u, (
        f"Larsen cap did not bind on the electrons: moved {me_c:.4e} vs {me_u:.4e} "
        "uncapped"
    )
    assert abs(mi_c - mi_u) <= 0.01 * mi_u, (
        f"shared cap changed the ion heat moved by more than 1%: {mi_c:.4e} vs {mi_u:.4e}"
    )
    assert mi_ic < 0.5 * mi_u, (
        f"acond_vfs_ion did not cap the ions: moved {mi_ic:.4e} vs {mi_u:.4e} uncapped"
    )
    assert abs(me_ic - me_c) <= 1.0e-12 * me_c, (
        f"the ion cap changed the electron heat moved: {me_ic:.6e} vs {me_c:.6e}"
    )
