"""
Operator-split physics is refused where its task is never added (#369).

The before-timeintegrator split tasks (Hydro::OperatorSplitConduction; the MHD FLD,
multigroup FLD, anisotropic conduction, resistive B_phi, e-i exchange and Strang tasks)
are added only by Hydro::AssembleHydroTasks / MHD::AssembleMHDTasks, which
MeshBlockPack::AddPhysics calls only for pure Hydro / pure MHD.  The ion-neutral and
radiation task lists call Hydro::Fluxes, which skips the explicit heat flux when
<hydro> conduction_operator_split = true, but never add the split task, so conduction
did not run at all and nothing said so.  The run must now stop at start-up with a FATAL
that names the setting.  Legs (suite binary, built-in pgens):
  1. ion-neutral C-shock (tst/inputs/cshock.athinput) + <hydro> conductivity with the
     split on -> FATAL; control: the deck with the split off and no conductivity runs.
     The deck is isothermal, where conduction is undefined, so since #380 the
     Conduction constructor refuses it first (test_unit_conduction_eos_guard_cpu.py);
     the #369 split guard itself is covered by leg 2 (the cshock pgen needs an
     isothermal EOS, so no ion-neutral deck can reach it with conduction on);
  2. radiation + hydro linear wave (tst/inputs/lwave_rad.athinput) + conductivity with
     the split on -> FATAL; control: the same with the split off runs (the guard does
     not refuse explicit conduction);
  3. ion-neutral C-shock + <mhd> resb_operator_split = true -> FATAL naming the MHD
     split set (control: leg 1's);
  4. (#382) pure-MHD linear wave (tst/inputs/lwave_mhd.athinput, grid cut to 16x8x8)
     + <mhd> mrad_coupling = true: (a) with fld_operator_split but strang_split off ->
     FATAL naming strang_split (MatterRadCouplingHalf is added only on the Strang
     branch); (b) with strang_split but no fld_operator_split -> FATAL naming
     fld_operator_split (no erad to couple to); control: all three on runs.
Every leg checks the message, so a run that stops for another reason does not pass.

Oracle: n/a -- infrastructure.  A start-up guard (exit status and message), not a
physical result.
"""

import os
import subprocess

GUARD_HYDRO = "conduction_operator_split = true is only supported for pure Hydro"
GUARD_COND_EOS = "thermal conduction needs an ideal-gas EOS with an energy equation"
GUARD_MHD = "<mhd> operator-split physics"
GUARD_MRAD_STRANG = "<mhd> mrad_coupling is a Strang-branch task: set strang_split=true"
GUARD_MRAD_FLD = "<mhd> mrad_coupling requires fld_operator_split=true"
# own basename: the control runs must not touch the cshock / lwave tests' output files
STEP1 = ["time/nlim=1", "time/tlim=1.0e3", "job/basename=split_guard"]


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
    path = f"split_guard_{os.path.basename(src)}_{tag}.athinput"
    with open(path, "w") as fh:
        fh.writelines(out)
    return path


def _athena(deck, extra=()):
    """Run the suite binary from the run dir; returns (returncode, stdout+stderr)."""
    proc = subprocess.run(["./athena", "-i", deck] + STEP1 + list(extra),
                          capture_output=True, text=True, errors="replace")
    return proc.returncode, proc.stdout + proc.stderr


def _expect_refused(deck, message, extra=()):
    rc, out = _athena(deck, extra)
    assert rc != 0, f"{deck}: the run did not stop (split task silently dropped)"
    assert message in out, (
        f"{deck}: stopped (rc={rc}) but without the #369 message "
        f"{message!r}; output tail:\n{out[-2000:]}")


def _expect_runs(deck, extra=()):
    rc, out = _athena(deck, extra)
    assert rc == 0, f"{deck}: control run failed (rc={rc}):\n{out[-2000:]}"


def _conduction_pair(src, control_kappa=True, message=GUARD_HYDRO):
    """The split on is refused; the control (split off) runs.  The ion-neutral C-shock
    deck is isothermal, where a conductivity has no meaning (the explicit conduction
    time step is undefined there), so its control leaves the conductivity out."""
    on = _deck(src, "hydro", {"conductivity": "0.01",
                              "conduction_operator_split": "true"})
    ctl = {"conduction_operator_split": "false"}
    if control_kappa:
        ctl = {"conductivity": "0.01", **ctl}
    _expect_refused(on, message)
    _expect_runs(_deck(src, "hydro", ctl))


def test_ion_neutral_hydro_conduction_split_refused():
    _conduction_pair("inputs/cshock.athinput", control_kappa=False,
                     message=GUARD_COND_EOS)


def test_radiation_hydro_conduction_split_refused():
    _conduction_pair("inputs/lwave_rad.athinput")


def test_ion_neutral_mhd_split_refused():
    # resb_operator_split builds a real split operator (strang_split alone would only
    # wrap an empty set); the C-shock control is the unmodified deck (leg 1)
    _expect_refused(_deck("inputs/cshock.athinput", "mhd",
                          {"resb_operator_split": "true"}), GUARD_MHD)


# small grid for the MHD linear-wave legs (#382): one step is enough for a start-up guard
SMALL_MHD = ["mesh/nx1=16", "mesh/nx2=8", "mesh/nx3=8"]
MRAD = {"mrad_coupling": "true", "mrad_chi_a": "1.0"}


def test_mrad_coupling_without_strang_refused():
    _expect_refused(_deck("inputs/lwave_mhd.athinput", "mhd",
                          {**MRAD, "fld_operator_split": "true",
                           "strang_split": "false"}), GUARD_MRAD_STRANG, SMALL_MHD)


def test_mrad_coupling_without_fld_refused():
    _expect_refused(_deck("inputs/lwave_mhd.athinput", "mhd",
                          {**MRAD, "fld_operator_split": "false",
                           "strang_split": "true"}), GUARD_MRAD_FLD, SMALL_MHD)


def test_mrad_coupling_with_strang_and_fld_runs():
    _expect_runs(_deck("inputs/lwave_mhd.athinput", "mhd",
                       {**MRAD, "fld_operator_split": "true", "strang_split": "true"}),
                 SMALL_MHD)
