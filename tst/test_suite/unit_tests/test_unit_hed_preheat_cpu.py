"""
Constant-rate laser preheat deposition (issue #235; Ellison et al. 2025 sec. 2.1.3).

Builds src/pgen/unit_tests/hed_preheat_test.cpp and runs it on a closed, static, uniform
ideal-gas cylinder with the <preheat> block on.  For each leg this wrapper computes the
analytic expectation INDEPENDENTLY from the deck values and passes it in:

  * partial_1d : R not cell-aligned, z unresolved -> E_dep = q dt_win pi R^2 L_z dphi/2pi;
  * uniform_1d : R beyond the box -> every cell reaches e0 + q dt_win (the analytic
                 temperature (gamma-1) e/rho), e_ele gains f_ele q dt_win, gas static;
  * axial_3d   : (r, phi, z) wedge, z resolved, window [0.23, 0.61] inside the box ->
                 E_dep = E dphi/2pi (the whole cylinder is inside the domain);
  * si_units   : the same deposition given in kJ / cm / ns with physical <units>;
  * tabulated_3t: the partial leg on the IONMIX Al EOS: energy identity plus the
                 integrated electron share d(int e_ele) = f_ele x tally;
  * f_ele=0 without an electron channel (ele_pdv off): accepted, e_ele untouched.

In every leg the deposited-energy tally must equal the analytic value and the closed
box's total energy must rise by exactly the tally (round-off).

Oracle: Layer 1 -- analytic.  Closed-form rate x window x overlap-volume integrals and
the exact energy identity of a closed box.
"""

import math
import os

import test_suite.testutils as testutils

E = 0.8
R = 0.37
H = 1.0
DPHI = 0.5
LZ = 1.0
X1MAX = 1.0
T0, DT_WIN = 0.013, 0.05
FELE = 0.6
RHO0, P0, FELE0, GAMMA = 1.0, 0.1, 0.5, 5.0 / 3.0


def _run(args, expect):
    return testutils.run_unit_test(
        "hed_preheat_test",
        args=args + [f"problem/expect_edep={expect!r}"],
    )


def test_partial_1d():
    """R inside the box, unresolved z: exact r^2 overlap and time overlap."""
    q = E / (math.pi * R**2 * H * DT_WIN)
    expect = q * DT_WIN * math.pi * R**2 * LZ * DPHI / (2.0 * math.pi)
    assert _run([], expect), "preheat partial_1d leg failed (see test log)"


def test_uniform_1d():
    """R beyond the box: uniform heating -> analytic per-cell energy and temperature."""
    rbig = 5.0
    q = E / (math.pi * rbig**2 * H * DT_WIN)
    expect = q * DT_WIN * math.pi * X1MAX**2 * LZ * DPHI / (2.0 * math.pi)
    eint0 = P0 / (GAMMA - 1.0)
    eint_x = eint0 + q * DT_WIN
    eele_x = FELE0 * eint0 + FELE * q * DT_WIN
    assert _run(
        ["preheat/radius=5.0", "problem/uniform=true",
         f"problem/expect_eint={eint_x!r}", f"problem/expect_eele={eele_x!r}"],
        expect,
    ), "preheat uniform_1d leg failed (see test log)"


def test_axial_3d():
    """(r, phi, z) wedge with the axial window inside the box: E_dep = E dphi/2pi."""
    expect = E * DPHI / (2.0 * math.pi)
    assert _run(
        ["mesh/nx1=32", "meshblock/nx1=32", "mesh/nx2=4", "meshblock/nx2=4",
         "mesh/nx3=16", "meshblock/nx3=8", "preheat/z_min=0.23", "preheat/z_max=0.61",
         "time/tlim=0.08"],
        expect,
    ), "preheat axial_3d leg failed (see test log)"


def test_si_units():
    """Same deposition specified in kJ / cm / ns with physical <units>."""
    len_cgs, rho_cgs, vel_cgs = 0.1, 2.0, 1.0e7
    t_unit_ns = len_cgs / vel_cgs * 1.0e9            # ns per code time
    e_unit_kj = rho_cgs * vel_cgs**2 * len_cgs**3 * 1.0e-10   # kJ per code energy
    e_kj = E * e_unit_kj
    args = [
        f"units/length_cgs={len_cgs!r}", f"units/density_cgs={rho_cgs!r}",
        f"units/velocity_cgs={vel_cgs!r}", "preheat/units=si",
        f"preheat/energy={e_kj!r}", f"preheat/radius={R * len_cgs!r}",
        f"preheat/z_min={0.0!r}", f"preheat/z_max={H * len_cgs!r}",
        f"preheat/t_start={T0 * t_unit_ns!r}", f"preheat/duration={DT_WIN * t_unit_ns!r}",
    ]
    expect = E * (LZ / H) * DPHI / (2.0 * math.pi)   # R inside the box
    assert _run(args, expect), "preheat si_units leg failed (see test log)"


def test_tabulated_3t():
    """eos=tabulated_3t: energy identity + integrated electron share on the IONMIX path.

    The per-cell (uniform) check is not used here: a static tabulated gas is not held in
    cylindrical equilibrium today (the geometric source uses p_gas = 0 for the tabulated
    EOS, issue #282), so the gas moves; the integral identities still hold exactly.
    The PdV source is off so int e_ele changes only by the deposition.
    """
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    q = E / (math.pi * R**2 * H * DT_WIN)
    expect = q * DT_WIN * math.pi * R**2 * LZ * DPHI / (2.0 * math.pi)
    assert _run(
        ["mhd/eos=tabulated_3t", f"mhd/eos_table={table}",
         "mhd/eos_mass_per_ion=4.4804e-23", "mhd/rsolver=llf", "mhd/ele_pdv=false",
         # cgs-scaled units keep the table's sound speed O(1) in code units
         "units/length_cgs=0.1", "units/density_cgs=2.7", "units/velocity_cgs=1e5",
         "problem/check_eele_int=true"],
        expect,
    ), "preheat tabulated_3t leg failed (see test log)"


def test_eele_integral_ideal():
    """Ideal 3T track: integrated e_ele rises by f_ele x tally (PdV source off)."""
    q = E / (math.pi * R**2 * H * DT_WIN)
    expect = q * DT_WIN * math.pi * R**2 * LZ * DPHI / (2.0 * math.pi)
    assert _run(["problem/check_eele_int=true", "mhd/ele_pdv=false",
                 "preheat/f_ele=0.0"], expect), (
        "preheat ideal e_ele-integral leg failed (see test log)"
    )
