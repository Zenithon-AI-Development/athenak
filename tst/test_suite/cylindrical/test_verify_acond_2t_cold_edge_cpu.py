"""
Two-temperature conduction at the cold table edge: start-up WARNING (#395).

Owner decision on #395 (2026-12-18): there is no electron-neutral collision model, so
two-temperature anisotropic conduction (acond_ele_energy) is not used at the cold edge of
a tabulated EOS; decks that turn it on start at T >= 1 eV.  Below that, with table
Zbar < 1, the operator is outside its validity: kappa_e is Spitzer-Braginskii
(Braginskii 1965) at the fixed calibration Z while the table c_v,e goes to zero, and the
cost grows 30-150x (measured on #395).  The code now prints one WARNING at start-up,
naming #395, when two-T conduction is on and any active cell starts below 1 eV with table
Zbar < 1 (AnisotropicConductionOperator::WarnColdTwoTempStart, called from
Driver::Initialize).  See ADR-0006 "Limits" and the docs/verification.md row.

The test runs the maglif pgen on the faithful B1 deck (inputs/maglif_b1_sinars.athinput)
at a reduced 72x4x16 mesh in 4 MeshBlocks, with the beryllium IONMIX table, conduction
operator-split on, and nlim = 0 (start-up only; no step is taken):

  * cold: acond_ele_energy = true, t_init_ev = 0.5.  The WARNING must appear, name #395,
    and flag EVERY active cell (72*4*16 = 4608).
  * warm: the same deck at t_init_ev = 1.0 (the rule-compliant start): no WARNING.
  * gate off: t_init_ev = 0.5 with acond_ele_energy = false (single-T conduction, which
    #395 does not concern): no WARNING.
  * seeded: the Ellison Eq. 16 temperature seed with the B2 values (T = max(273 K,
    293 K + decaying Gaussian), scaled by t_init_ev/293): at t_init_ev = 1.0 only the
    cells seeded below 293 K are flagged (a strict subset, min T_e >= 273/293 eV); at
    1.074 (> 293/273) no WARNING.

Oracle: Layer 1 -- analytic.  Independent table decode plus closed form.
The pgen seeds T_e = T_i = t_init_ev uniformly (tfac = 1 without the Ellison seed), so
at 0.5 eV every cell is below 1 eV. The table Zbar the operator evaluates is a bilinear
interpolation in (log rho, log T) of the stored zbar values (eos_table_3t.hpp, Interp),
so it is bounded above by the largest stored Zbar on the two temperature rows that
bracket 0.5 eV; the test decodes Be-006-imx.cn4 with the independent decoder
ionmix_cn4_decode.py and asserts that bound is < 1 over all 21 table densities (out-of-
range densities clamp to the edge rows). Hence the expected flagged count is exactly the
number of active cells.
"""

# Modules
import os
import re
import subprocess

import numpy as np
import test_suite.testutils as testutils
import test_suite.unit_tests.ionmix_cn4_decode as ionmix_cn4_decode

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_b1_sinars.athinput")
BE_TABLE = os.path.join(testutils._repo_root(), "inputs", "ionmix", "Be-006-imx.cn4")
TRACE = os.path.join(testutils._repo_root(), "tst", "inputs", "z2173_current.dat")
BE_ION_MASS_G = 9.012182 * 1.66053907e-24   # Be ion mass [g] (CIAAW standard weight)
NX1, NX2, NX3 = 72, 4, 16
T_COLD, T_WARM = 0.5, 1.0                   # eV
# Ellison Eq. 16 seed with the B2 values (tst/inputs/maglif_b2_ellison.athinput): T in
# T = max(Tmin, T0 + env dT g) K (g standard normal), scaled by t_init_ev/T0, so the
# minimum is t_init*Tmin/T0
SEED = ["perturbation = temperature", "pert_dT = 100.0", "pert_T0 = 293.0",
        "pert_Tmin = 273.0", "pert_decay = 0.058130", "pert_seed = 20173",
        "pert_cell = 0.00125"]
T_SEED_OK = 1.074                           # > 293/273 = 1.0733: seed minimum >= 1 eV
WARN_RE = re.compile(r"#395: two-temperature anisotropic conduction .* starts with "
                     r"(\d+) of (\d+) cells below .*\(min T_e = (\S+) eV")


def _args(basename, t_init, ele_energy=True):
    return [
        f"mhd/eos_table={BE_TABLE}",
        f"mhd/eos_mass_per_ion={BE_ION_MASS_G}",
        f"problem/current_file={TRACE}",
        f"problem/t_init_ev={t_init}",
        "mhd/acond_operator_split=true",
        f"mhd/acond_ele_energy={'true' if ele_energy else 'false'}",
        f"job/basename={basename}",
        f"mesh/nx1={NX1}", f"mesh/nx2={NX2}", f"mesh/nx3={NX3}",
        f"meshblock/nx1={NX1 // 2}", f"meshblock/nx2={NX2}", f"meshblock/nx3={NX3 // 2}",
        "time/nlim=0", "output1/dt=1000", "output2/dt=1000",
    ]


def _seeded_deck():
    """The B1 deck with its single-mode seed replaced by the B2 Eq. 16 temperature seed
    (command-line overrides cannot add parameters), written to the run directory."""
    lines = []
    with open(INPUT) as fh:
        for ln in fh:
            if ln.split("=")[0].strip() == "perturbation":
                lines.extend(x + "\n" for x in SEED)
            else:
                lines.append(ln)
    assert sum(ln.startswith("pert_T0") for ln in lines) == 1, "seed not inserted"
    path = os.path.join(testutils.pgen_run_dir("maglif"), "acond_2t_seeded.athinput")
    with open(path, "w") as fh:
        fh.writelines(lines)
    return path


def _run(args, deck=INPUT):
    """Run the built maglif binary in its run dir; return its stdout (exit 0 asserted)."""
    run_dir = testutils.pgen_run_dir("maglif")
    out = subprocess.run(
        ["./athena", "-i", deck] + args,
        cwd=run_dir, capture_output=True, text=True, errors="replace", check=False,
    )
    assert out.returncode == 0, f"maglif run failed:\n{out.stdout[-2000:]}"
    return out.stdout


def _zbar_bound_at(t_ev):
    """Upper bound of the interpolated table Zbar at T = t_ev over all densities."""
    tab = ionmix_cn4_decode.decode(BE_TABLE)
    temps = np.asarray(tab["temps"], dtype=float)
    zbar = np.asarray(tab["zbar"], dtype=float)          # [id][it]
    it = int(np.searchsorted(temps, t_ev)) - 1
    assert 0 <= it < len(temps) - 1, "T outside the table: the bound needs a bracket"
    return float(zbar[:, it:it + 2].max())


def test_cold_edge_warning():
    """Cold start warns and flags every cell; warm start and single-T stay silent."""
    # oracle precondition from the independent decode: Zbar < 1 at 0.5 eV everywhere
    zmax = _zbar_bound_at(T_COLD)
    assert zmax < 1.0, f"Be table Zbar bound at {T_COLD} eV is {zmax:g} (expected < 1)"

    # build (and a first run) through the suite helper
    assert testutils.run_pgen("maglif", INPUT, args=_args("cold2t_build", T_COLD)), (
        "maglif build/run failed"
    )

    cold = _run(_args("cold2t", T_COLD))
    m = WARN_RE.search(cold)
    assert m, f"no #395 WARNING at a {T_COLD} eV two-T start:\n{cold[-3000:]}"
    ncold, ntot = int(m.group(1)), int(m.group(2))
    assert ntot == NX1 * NX2 * NX3, f"total cells {ntot} != {NX1 * NX2 * NX3}"
    assert ncold == ntot, f"flagged {ncold} of {ntot} cells; every cell is at {T_COLD} eV"
    assert "### WARNING" in cold and "T >= 1 eV" in cold

    warm = _run(_args("warm2t", T_WARM))
    assert "#395" not in warm, f"WARNING at a {T_WARM} eV start:\n{warm[-3000:]}"

    single = _run(_args("cold1t", T_COLD, ele_energy=False))
    assert "#395" not in single, "WARNING with single-T conduction (gate off)"


def test_seeded_start():
    """Eq. 16 seed: t_init 1.0 flags only the cells seeded below T0; 1.074 is silent."""
    assert testutils.run_pgen("maglif", INPUT, args=_args("seed_build", T_WARM)), (
        "maglif build/run failed"
    )
    deck = _seeded_deck()
    out = _run(_args("seed1", T_WARM), deck)
    m = WARN_RE.search(out)
    assert m, f"no #395 WARNING for the 1.0 eV seeded start:\n{out[-3000:]}"
    ncold, ntot, te_min = int(m.group(1)), int(m.group(2)), float(m.group(3))
    assert 0 < ncold < ntot, f"flagged {ncold} of {ntot}: expected a strict subset"
    assert te_min >= T_WARM * 273.0 / 293.0 * (1.0 - 1.0e-6), (
        f"min T_e {te_min} below the Eq. 16 floor t_init*Tmin/T0"
    )
    ok = _run(_args("seed2", T_SEED_OK), deck)
    assert "#395" not in ok, f"WARNING at t_init_ev={T_SEED_OK} with the seed"
