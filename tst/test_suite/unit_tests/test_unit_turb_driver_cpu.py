"""
Turbulence driver: energy injection rate dedt and the OU force correlation (#378, #381).

Builds src/pgen/unit_tests/turb_driver_test.cpp: uniform gas at rest in a periodic box
(16^3, 8 MeshBlocks), <turb_driving> with dedt = 0.1, 50 cycles.  Legs:
  * energy identity, hydro, for rk1, rk2 and rk3, OU (tcorr = 0.05) and white noise
    (tcorr = 0); MHD (uniform oblique field) with rk2;
  * OU correlation of the force, hydro, rk2 and rk3 (problem/check = ou, 200 cycles:
    a mutant that advances the OU state three times per step, as before #378, fails it
    at 11 sigma, the fixed code passes at 0.6 sigma);
  * <turb_driving> with adaptive mesh refinement stops with a FATAL (#381 item 3).
Before the fix the Newtonian kick changed only the momenta (<E> did not grow: the
kinetic energy was taken from the internal energy, #381 item 2), and the force was
advanced and applied in "before_timeintegrator" AND in every stage (#378): the OU
process advanced 1 + nstages times per step.

Oracle: Layer 1 -- analytic.  (1) Conserved-quantity identity: on a periodic box the
total energy changes only by the kicks, each normalised to add dedt*dt per unit
volume, so <E>(t) - <E>(0) = dedt t to round-off, bound (8 n_upd + N) u <|E|> (Higham
2002 eq. 4.4; n_upd = cycles x stages, N cells); <rho> conserved to (7 n_upd + N) u.
(2) The defining property of the OU process (Uhlenbeck & Ornstein 1930; Eswaran &
Pope 1988 Eq. 4.4): E[<F_{n-1}.F_n>] = f_n E[<F_{n-1}^2>], f_n = exp(-dt_n/tcorr); the
summed residual must be within 5 sigma of 0, sigma^2 = sum of squared residuals
(martingale differences).  The scheme (one OU step and one impulsive kick per cycle,
before the integrator, exact kinetic energy added to E) is that of the Athena++ driver
(TurbulenceDriver::Driving / Perturb; Stone et al. 2020, ApJS 249, 4).
"""

import os
import subprocess

import pytest

import test_suite.testutils as testutils

NAME = "turb_driver_test"


def _deck(name):
    return os.path.join(testutils._repo_root(), "inputs", "unit_tests", name)


@pytest.mark.parametrize("integ", ["rk1", "rk2", "rk3"])
@pytest.mark.parametrize("tcorr", ["0.05", "0.0"])
def test_energy_identity_hydro(integ, tcorr):
    assert testutils.run_unit_test(
        NAME, args=[f"time/integrator={integ}", f"turb_driving/tcorr={tcorr}"]), (
        f"{NAME} energy identity ({integ}, tcorr={tcorr}) failed; see test log")


def test_energy_identity_mhd():
    assert testutils.run_unit_test(NAME, input_file=_deck("turb_driver_mhd.athinput")), (
        f"{NAME} energy identity (MHD) failed; see test log")


@pytest.mark.parametrize("integ", ["rk2", "rk3"])
def test_ou_correlation(integ):
    assert testutils.run_unit_test(
        NAME, args=[f"time/integrator={integ}", "problem/check=ou", "time/nlim=200"]), (
        f"{NAME} OU correlation ({integ}) failed; see test log")


def test_amr_refused():
    # build (or reuse) the binary with a passing leg, then run the AMR deck directly
    assert testutils.run_unit_test(NAME, args=["time/nlim=10"]), "build/run failed"
    rundir = os.path.join(testutils.unit_build_dir(NAME), "src")
    proc = subprocess.run(["./athena", "-i", _deck(f"{NAME}.athinput"),
                           "mesh_refinement/refinement=adaptive"],
                          cwd=rundir, capture_output=True, text=True, errors="replace")
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, "<turb_driving> with AMR ran"
    assert "<turb_driving> is not supported with adaptive mesh refinement" in out, (
        out[-3000:])
