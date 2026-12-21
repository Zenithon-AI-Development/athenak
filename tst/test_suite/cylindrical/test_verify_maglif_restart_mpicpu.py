"""
MagLIF restart reproduces the uninterrupted run bit for bit under MPI (#447).

The MPI companion of test_verify_maglif_restart_cpu: the maglif pgen built with
-D Athena_ENABLE_MPI=ON, the B1 and circuit-mode legs (maglif_restart.round_trip) on
1 rank and on 4 ranks (one MeshBlock per rank: the boundary blocks and the Faraday flux
reduction span ranks), plus a 4-rank leg with one restart file per rank
(single_file_per_rank: every rank writes and reads its own copy of the problem-generator
record), the Strang leg on 2 ranks and the final-dump leg on 4 ranks.  The record holds
host state that is the same on every rank (the circuit is advanced with the global
flux); it is written by rank 0 into a shared file and broadcast on restart.

Oracle: Layer 2 -- self-consistency.  As in the CPU test: the uninterrupted run on the
same number of ranks is the reference, and the restarted run must give the same time
and dt at every step, history rows equal as strings and byte-identical final restart
data, with no tolerance.  Method-correctness anchors: test_unit_maglif_si_calibration_cpu,
test_verify_maglif_circuit_mpicpu (modes B/C on 2 ranks), test_verify_driven_liner_cpu.
"""

import pytest

import test_suite.cylindrical.maglif_restart as mr

NP4 = ["mpirun", "-np", "4"]
NP1 = ["mpirun", "-np", "1"]


@pytest.fixture(scope="module")
def rundir():
    return mr.build("mpi")


@pytest.mark.parametrize("launcher", [NP1, NP4], ids=["np1", "np4"])
def test_b1_si_mode_a(rundir, launcher):
    mr.round_trip(rundir, launcher, mr.B1_DECK, f"b1_np{launcher[2]}", mr.B1_ARGS,
                  mr.B1_CYCLES)


@pytest.mark.parametrize("launcher", [NP1, NP4], ids=["np1", "np4"])
@pytest.mark.parametrize("mode", mr.MODES)
def test_circuit_modes(rundir, launcher, mode):
    res = mr.round_trip(rundir, launcher, mr.CIRCUIT_DECK,
                        f"circ_{mode}_np{launcher[2]}",
                        mr.CIRCUIT_ARGS + [f"problem/current_mode={mode}"],
                        mr.CIRCUIT_CYCLES)
    assert res["n_rows"] >= 5, f"too few history rows compared ({res['n_rows']})"


def test_coupled_circuit_per_rank_files(rundir):
    mr.round_trip(rundir, NP4, mr.CIRCUIT_DECK, "circ_pr",
                  mr.CIRCUIT_ARGS + ["problem/current_mode=coupled_circuit"],
                  mr.CIRCUIT_CYCLES, per_rank=4)


def test_strang_np2(rundir):
    """The Strang leg (2 MeshBlocks, one per rank): the stored physics dt limit is the
    minimum over the ranks."""
    mr.round_trip(rundir, ["mpirun", "-np", "2"], mr.STRANG_DECK, "strang_np2",
                  ["output1/dt=1000"], mr.STRANG_CYCLES)


def test_final_dump_np4(rundir):
    mr.final_dump_round_trip(rundir, NP4, mr.CIRCUIT_DECK, "circ_fin_np4",
                             mr.CIRCUIT_ARGS + ["problem/current_mode=coupled_circuit"],
                             mr.CIRCUIT_CYCLES)
