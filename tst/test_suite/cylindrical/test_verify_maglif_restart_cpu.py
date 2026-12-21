"""
MagLIF restart reproduces the uninterrupted run bit for bit (#447), serial CPU.

Each leg runs the maglif pgen to cycle N+K with a restart dump at cycle N, restarts from
that dump and runs to N+K again (maglif_restart.round_trip):
  * B1: the faithful B1 deck (mode A, tabulated IONMIX EOS, z2173 trace in SI units,
    electron-ion equilibration and the cold-start correction on) on a 48 x 16 grid.
    Before #447 the SI conversion of the trace was skipped on a restart (the restarted
    boundary carried the raw MA numbers, x46 the current: dt fell from 5.4e-2 to
    1.2e-5 ns), and real defaults written into the restart file with 6 digits
    (eiq_temp_kelvin 11604.518 -> 11604.5) changed the run at round-off.
  * driven / voltage_rlc / coupled_circuit: the circuit deck (ideal EOS) in all three
    drive modes.  Before #447 the restart refilled the boundary ghosts at the restart
    time (the uninterrupted run's ghosts hold the drive of the step before) and modes
    B/C restarted the circuit ODE from rest.
  * SMR: the (r,z) SMR liner deck (2 levels, mode A): coarse/fine ghosts refilled.
  * Strang: the coupled-stack smoke deck (Strang-split parabolic block): the time-step
    limit was computed before the Strang second halves changed u0, so the restart takes
    it from the file (the step record) instead of recomputing it from the restored u0.
  * final dump: a run stopped by nlim at cycle N writes its last restart file after
    that step's NewTimeStep, so the file holds the NEXT dt; the restart keeps it (the
    step record) instead of recomputing it, and continues the uninterrupted run.
A restart that changes problem/current_mode must stop with a FATAL.
Restart files written by main before #447 (tst/inputs/rst447_legacy): mode A and AMR
continue with a WARNING, mode C stops with a FATAL.

Oracle: Layer 2 -- self-consistency.  The uninterrupted run of the same binary is the
reference: the restarted run must give the same time and dt at every step, history rows
equal as strings and byte-identical final restart data (every cell, ghosts included),
so the comparison has no tolerance.  Method-correctness anchors for the physics the
runs carry: test_unit_maglif_si_calibration_cpu (SI drive), test_verify_maglif_circuit_cpu
(modes B/C against the reference ODE), test_verify_driven_liner_cpu (mode A drive).
"""

import pytest

import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("cpu")


def test_b1_si_mode_a(rundir):
    mr.round_trip(rundir, [], mr.B1_DECK, "b1", mr.B1_ARGS, mr.B1_CYCLES)


@pytest.mark.parametrize("mode", mr.MODES)
def test_circuit_modes(rundir, mode):
    res = mr.round_trip(rundir, [], mr.CIRCUIT_DECK, f"circ_{mode}",
                        mr.CIRCUIT_ARGS + [f"problem/current_mode={mode}"],
                        mr.CIRCUIT_CYCLES)
    assert res["n_rows"] >= 5, f"too few history rows compared ({res['n_rows']})"


def test_smr_mode_a(rundir):
    mr.round_trip(rundir, [], mr.SMR_DECK, "smr", [], mr.SMR_CYCLES)


def test_strang_mode_a(rundir):
    mr.round_trip(rundir, [], mr.STRANG_DECK, "strang", ["output1/dt=1000"],
                  mr.STRANG_CYCLES)


def test_final_dump(rundir):
    """The file Finalize writes (nlim stop) holds the next dt: the restart keeps it."""
    mr.final_dump_round_trip(rundir, [], mr.CIRCUIT_DECK, "circ_fin",
                             mr.CIRCUIT_ARGS + ["problem/current_mode=coupled_circuit"],
                             mr.CIRCUIT_CYCLES)


def test_legacy_files(rundir):
    """Restart files written by main before #447 (no problem-generator or step record):
    mode A and the AMR deck continue with a WARNING (the state they lose only costs bit
    equality), mode C stops with a FATAL (its circuit state is lost)."""
    ok, out = mr.legacy_restart(rundir, [], "main_circ_driven")
    assert ok and mr.LEGACY_PGEN_WARNING in out and "cycle=60" in out, out[-3000:]
    ok, out = mr.legacy_restart(rundir, [], "main_circ_coupled_circuit")
    assert (not ok) and mr.LEGACY_PGEN_FATAL in out, out[-3000:]
    ok, out = mr.legacy_restart(rundir, [], "main_amr")
    assert ok and mr.LEGACY_PGEN_WARNING in out and mr.LEGACY_AMR_WARNING in out \
        and "cycle=60" in out, out[-3000:]


def test_mode_change_refused(rundir):
    mr.round_trip(rundir, [], mr.CIRCUIT_DECK, "circ_mc",
                  mr.CIRCUIT_ARGS + ["problem/current_mode=coupled_circuit"], (20, 5))
    ok, out = mr.mode_change_refused(rundir, [], "circ_mc")
    assert ok, f"restart with a changed current_mode was not refused:\n{out[-2000:]}"
