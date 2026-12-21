"""
MagLIF restart reproduces the uninterrupted run bit for bit on the GPU (#447).

The GPU companion of test_verify_maglif_restart_cpu: the maglif pgen built with the
Kokkos CUDA backend, the same legs (maglif_restart.round_trip): B1 (mode A, tabulated
EOS, SI trace), the circuit deck in modes driven / voltage_rlc / coupled_circuit, the
SMR and Strang decks, and the restart from a final (Finalize) dump.
The problem-generator record is host state; the boundary ghosts refilled on the restart
are written by device kernels, so this checks the replay on the device path.

Oracle: Layer 2 -- self-consistency.  As in the CPU test: the uninterrupted GPU run is
the reference, and the restarted run must give the same time and dt at every step,
history rows equal as strings and byte-identical final restart data, with no
tolerance.  Method-correctness anchors: test_unit_maglif_si_calibration_cpu,
test_verify_maglif_circuit_cpu, test_verify_driven_liner_cpu.
"""

import pytest

import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("gpu")


def test_b1_si_mode_a(rundir):
    mr.round_trip(rundir, [], mr.B1_DECK, "b1_gpu", mr.B1_ARGS, mr.B1_CYCLES)


@pytest.mark.parametrize("mode", mr.MODES)
def test_circuit_modes(rundir, mode):
    res = mr.round_trip(rundir, [], mr.CIRCUIT_DECK, f"circ_{mode}_gpu",
                        mr.CIRCUIT_ARGS + [f"problem/current_mode={mode}"],
                        mr.CIRCUIT_CYCLES)
    assert res["n_rows"] >= 5, f"too few history rows compared ({res['n_rows']})"


def test_smr_mode_a(rundir):
    mr.round_trip(rundir, [], mr.SMR_DECK, "smr_gpu", [], mr.SMR_CYCLES)


def test_amr_mode_a(rundir):
    mr.round_trip(rundir, [], mr.AMR_DECK, "amr_gpu", [], mr.AMR_CYCLES)


def test_amr_post_dump_derefine(rundir):
    mr.round_trip(rundir, [], mr.AMR_DECK, "amr_deref_gpu", [], mr.AMR_DEREF_CYCLES)


def test_amr_strang_post_dump_derefine(rundir):
    mr.round_trip(rundir, [], mr.strang_amr_deck(rundir), "amr_strang_gpu", [],
                  mr.AMR_STRANG_CYCLES)


def test_strang_mode_a(rundir):
    mr.round_trip(rundir, [], mr.STRANG_DECK, "strang_gpu", ["output1/dt=1000"],
                  mr.STRANG_CYCLES)


def test_final_dump(rundir):
    mr.final_dump_round_trip(rundir, [], mr.CIRCUIT_DECK, "circ_fin_gpu",
                             mr.CIRCUIT_ARGS + ["problem/current_mode=coupled_circuit"],
                             mr.CIRCUIT_CYCLES)
