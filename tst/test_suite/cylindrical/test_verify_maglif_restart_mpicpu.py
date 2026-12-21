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


@pytest.mark.parametrize("launcher", [NP1, NP4], ids=["np1", "np4"])
def test_amr_mode_a(rundir, launcher):
    """#449: the (r,z) AMR deck, the post-dump AMR check derefines (cycle 801)."""
    tag = f"amr_np{launcher[2]}"
    mr.round_trip(rundir, launcher, mr.AMR_DECK, tag, [], mr.AMR_DEREF_CYCLES)
    _, deleted = mr.post_dump_regrid(rundir, launcher, tag, mr.AMR_DEREF_CYCLES[0])
    assert deleted > 0, "the AMR check right after the dump derefined nothing"


def test_amr_strang_np4(rundir):
    """#449 + #451: AMR with the Strang matter-radiation stack on 4 ranks."""
    mr.round_trip(rundir, NP4, mr.strang_amr_deck(rundir), "amr_strang_np4", [],
                  mr.AMR_STRANG_CYCLES)


def test_amr_rank_change(rundir):
    """#449: a file written on 1 rank restarted on 4 ranks: the ghost zones are stored
    per MeshBlock, so the restarted run continues the 1-rank run bit for bit (cycle
    lines and final state; history sums over ranks are added in another order)."""
    mr.round_trip(rundir, NP1, mr.AMR_DECK, "amr_np1to4", [], mr.AMR_DEREF_CYCLES,
                  launcher_rest=NP4)
