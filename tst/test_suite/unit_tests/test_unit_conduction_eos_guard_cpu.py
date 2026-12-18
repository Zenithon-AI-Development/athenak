"""
Thermal conduction is refused without an energy equation (#380).

Explicit thermal conduction (<hydro>/<mhd> conductivity or tdep_conductivity) carries
heat down the gradient of T = (gamma-1) e/rho and limits the time step by
dt <= dx^2 rho / ((gamma-1) kappa) (src/diffusion/conduction.cpp).  An isothermal EOS
has no energy equation and no gamma, so neither is defined.  The Conduction
constructor meant to refuse a non-ideal EOS, but it read pmy_pack->phydro / pmhd, which
are still null while the Hydro / MHD constructor runs, so for pure Hydro and pure MHD
the check never fired (in ion-neutral runs the MHD-side check read the neutral fluid's
EOS, so <mhd> conduction stopped only through that accident): the
ion-neutral C-shock deck with a conductivity ran with dt = -7.3e5 (then -1.4e59), and
other runs crashed.  The run must now stop at start-up with a FATAL.  Legs (suite
binary, built-in pgens, one step):
  1. pure Hydro linear wave (tst/inputs/lwave_hydro.athinput) with eos = isothermal +
     conductivity -> FATAL; control: eos = ideal + conductivity runs, and its first
     time step is positive and finite;
  2. pure MHD linear wave (tst/inputs/lwave_mhd.athinput), same pair;
  3. ion-neutral C-shock (tst/inputs/cshock.athinput, isothermal) + <hydro>
     conductivity (the deck in #380) -> FATAL; also tdep_conductivity on <mhd>.
Every leg checks the message, so a run that stops for another reason does not pass.
The guard also refuses eos = tabulated_3t (is_ideal false): the explicit heat flux uses
the ideal-gas T = (gamma-1) e/rho, which is not the table temperature (the anisotropic
operator-split conduction, acond_*, is a separate operator and is not affected).  No
deck uses explicit conduction with the tabulated EOS; no leg runs it (it needs a table).

Viscosity and resistivity need no guard: their energy terms are already skipped when
the EOS is not ideal (viscosity.cpp, mhd_tasks.cpp OhmicEnergyFlux gate), their time
steps do not use gamma, and the variable (temperature-dependent) resistivity refuses a
non-ideal EOS in Resistivity::ComputeEta.

Oracle: n/a -- infrastructure.  A start-up guard (exit status and message), not a
physical result.
"""

import math
import os
import re
import subprocess

GUARD = "thermal conduction needs an ideal-gas EOS with an energy equation"
STEP1 = ["time/nlim=1", "time/tlim=1.0e3", "job/basename=cond_eos_guard"]
SMALL = ["mesh/nx1=16", "mesh/nx2=8", "mesh/nx3=8"]


def _deck(src, block, params):
    """Copy deck ``src`` into the run dir with ``params`` (name -> value) added at the
    top of ``<block>`` (AthenaK refuses command-line parameters a deck does not have)."""
    with open(src) as fh:
        lines = fh.readlines()
    out, done = [], False
    for ln in lines:
        out.append(ln)
        if not done and ln.strip().startswith(f"<{block}>"):
            out += [f"{k} = {v}\n" for k, v in params.items()]
            done = True
    assert done, f"block <{block}> not found in {src}"
    tag = "_".join(f"{k}{v}" for k, v in params.items())
    path = f"cond_eos_guard_{os.path.basename(src)}_{block}_{tag}.athinput"
    with open(path, "w") as fh:
        fh.writelines(out)
    return path


def _athena(deck, extra):
    proc = subprocess.run(["./athena", "-i", deck] + STEP1 + list(extra),
                          capture_output=True, text=True, errors="replace")
    return proc.returncode, proc.stdout + proc.stderr


def _expect_refused(deck, extra=()):
    rc, out = _athena(deck, extra)
    assert rc != 0, f"{deck} {extra}: the run did not stop (conduction without energy)"
    assert GUARD in out, (f"{deck} {extra}: stopped (rc={rc}) but without the #380 "
                          f"message; output tail:\n{out[-2000:]}")


def _expect_runs_dt_ok(deck, extra=()):
    rc, out = _athena(deck, extra)
    assert rc == 0, f"{deck} {extra}: control run failed (rc={rc}):\n{out[-2000:]}"
    dts = [float(x) for x in re.findall(r"dt=\s*([-+0-9.eE]+)", out)]
    assert dts, f"{deck}: no dt in the output:\n{out[-2000:]}"
    for dt in dts:
        assert dt > 0.0 and math.isfinite(dt), f"{deck}: bad dt {dt}"


def _pair(src, block):
    kappa = {"conductivity": "0.01"}
    _expect_refused(_deck(src, block, kappa), SMALL + [f"{block}/eos=isothermal"])
    _expect_runs_dt_ok(_deck(src, block, kappa), SMALL)


def test_hydro_isothermal_conduction_refused():
    _pair("inputs/lwave_hydro.athinput", "hydro")


def test_mhd_isothermal_conduction_refused():
    _pair("inputs/lwave_mhd.athinput", "mhd")


def test_ion_neutral_isothermal_conduction_refused():
    _expect_refused(_deck("inputs/cshock.athinput", "hydro", {"conductivity": "0.01"}))
    _expect_refused(_deck("inputs/cshock.athinput", "mhd",
                          {"tdep_conductivity": "true"}))
