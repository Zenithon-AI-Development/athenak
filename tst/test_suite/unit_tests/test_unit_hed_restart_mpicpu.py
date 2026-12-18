"""
HED source tallies across a restart on 4 MPI ranks (#356), and late-fuel seeding (#355).

The MPI companion of test_unit_hed_restart_cpu: the same pgen
(src/pgen/unit_tests/hed_restart_test.cpp) built with -D Athena_ENABLE_MPI=ON, 4
MeshBlocks on 4 ranks.  A shared restart file stores the tallies summed over the ranks;
on restart rank 0 takes the sums and the other ranks restart theirs from zero, so the
cross-rank sums continue.

Per-rank leg (#379): with <output1> single_file_per_rank = true each rank writes its own
file under rst/rank_NNNNNNNN/ holding its own tallies and MeshBlocks.  Before #379 every
restart from such files aborted under MPI (Mesh::BuildTreeFromRestart called
IOWrapper::GetPosition() without the per-rank flag: MPI_File_get_position on a file opened
with fopen).  The leg restarts the 4-rank run at cycle 10 from the per-rank files; a
restart on 2 ranks from the same 4-rank files must stop with a clear FATAL (the files
hold the blocks of the 4-rank load balance).  A second per-rank round trip uses 6
MeshBlocks on the 4 ranks (2, 2, 1, 1 blocks), so ranks with different block counts
are restarted too.

Oracle: Layer 2 -- self-consistency.  The restarted run must end in the state of the
uninterrupted run.  The field state (time, cycle, active-cell sums of energy, alpha
energy and species, and the time step) must match exactly.  Each tally is a sum of
n = 4 ranks x 20 steps positive increments, the same increments in both runs (the field
state is bit-identical); only the grouping differs (rank 0 holds the cycle-10 global
sum plus its own increments).  So they may differ by the round-off of two orderings of
a sum of n positive terms: |error| <= 2 (n-1) u |sum|, u = 2^-53 (Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., eq. 4.4).  ndot is a one-step value: exact.
Per-rank leg: every rank keeps its own tallies, so nothing is regrouped and the
restarted run must be bit-identical to the uninterrupted one: the checksum line (17
digits) equal as a string, and each rank's cycle-20 restart data (after the parameter
header) byte-identical.
Layer 1 -- analytic for the inject leg, as in the CPU test.
"""

import os
import subprocess

import test_suite.testutils as testutils

NAME = "hed_restart_test"
INJECT = ["problem/mode=inject", "problem/p0=0.1", "preheat/energy=0.0",
          "problem/user_srcs=true", "problem/t_inject=0.03", "problem/r_inject=0.8",
          "burn/dt_frac=0.0"]
TALLIES = ("preheat", "yield", "edep", "w_ti", "w_p", "w_rho", "edep_a", "eout_a")
STATE = ("time", "ncycle", "dt", "E", "E_alpha", "D", "T", "He3", "ndot")
NLEAF = 4 * 20                      # ranks x cycles
RTOL = 2 * (NLEAF - 1) * 2.0**-53


def _fields(line):
    return dict(kv.split("=") for kv in line.split())


def _build():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    config = ["cmake", "-D", "Athena_ENABLE_MPI=ON",
              "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
    os.chdir(repo_root)
    assert testutils.run_command(config), "CMake (MPI) configuration failed"
    rundir = os.path.join(build_dir, "src")
    os.chdir(rundir)
    assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
    deck = os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    return rundir, deck


def _run(deck, args):
    return testutils.run_command(["mpirun", "-np", "4", "./athena", "-i", deck] + args)


def _read(rundir, tag):
    with open(os.path.join(rundir, f"hed_restart_{tag}.txt")) as f:
        return f.read().strip()


def _round_trip(rundir, deck):
    assert _run(deck, ["problem/tag=full"]), "uninterrupted run failed"
    rst = os.path.join("rst", f"{NAME}.00001.rst")
    assert os.path.exists(rst), f"mid-run restart file missing: {rst}"
    assert _run(deck, ["-r", rst, "problem/tag=restarted"]), "restarted run failed"
    full = _fields(_read(rundir, "full"))
    rest = _fields(_read(rundir, "restarted"))
    assert full["ncycle"] == "20", full
    for key in STATE:
        assert rest[key] == full[key], f"{key} {rest[key]} != {full[key]}"
    # the outflow tally is well above the round-off of its integral differences
    assert float(full["eout_a"]) > 1.0e-6 * float(full["edep_a"]), full
    for key in TALLIES:
        a, b = float(full[key]), float(rest[key])
        assert a > 0.0, f"{key} is zero: weak comparison"
        assert abs(b - a) <= RTOL * abs(a), (
            f"{key} {b!r} vs {a!r} (rel {abs(b - a) / abs(a):.3e})")


def _rank_rst(rundir, rank, index):
    """Bytes of rank `rank`'s per-rank restart file after the <par_end> header (the
    header holds the command-line tag, which differs between the legs)."""
    path = os.path.join(rundir, "rst", f"rank_{rank:08d}", f"{NAME}.{index:05d}.rst")
    with open(path, "rb") as f:
        raw = f.read()
    return raw[raw.index(b"<par_end>"):]


def _per_rank_round_trip(rundir, deck, tag, extra=()):
    """Run 20 cycles writing per-rank restart files, restart at cycle 10 from them, and
    compare.  `extra` changes the block layout (e.g. uneven blocks per rank)."""
    per_rank = ["output1/single_file_per_rank=true"] + list(extra)
    nrank_files = 4
    assert _run(deck, per_rank + [f"problem/tag={tag}full"]), "per-rank run failed"
    full20 = [_rank_rst(rundir, r, 2) for r in range(nrank_files)]
    # remove the cycle-20 files, so the comparison below reads files the restarted
    # run wrote (os.remove of four known files)
    for r in range(nrank_files):
        os.remove(os.path.join(rundir, "rst", f"rank_{r:08d}", f"{NAME}.00002.rst"))
    rst = os.path.join("rst", "rank_00000000", f"{NAME}.00001.rst")
    assert os.path.exists(rst), f"mid-run per-rank restart file missing: {rst}"
    assert _run(deck, per_rank + ["-r", rst, f"problem/tag={tag}restarted"]), \
        f"restart from per-rank files failed on 4 ranks (#379) {extra}"
    full = _read(rundir, f"{tag}full")
    rest = _read(rundir, f"{tag}restarted")
    assert "ncycle=20" in full, full
    assert rest == full, f"per-rank restart changed the state:\n {full}\n {rest}"
    for r in range(nrank_files):
        assert _rank_rst(rundir, r, 2) == full20[r], \
            f"rank {r}: cycle-20 restart data differs after a per-rank restart"
    return rst, per_rank


def _per_rank_legs(rundir, deck):
    # one MeshBlock per rank
    rst, per_rank = _per_rank_round_trip(rundir, deck, "pr")
    # the 4-rank files hold the 4-rank load balance: 2 ranks must refuse them
    proc = subprocess.run(["mpirun", "-np", "2", "./athena", "-i", deck, "-r", rst,
                           "problem/tag=pr2"] + per_rank,
                          cwd=rundir, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, "2-rank restart from 4-rank per-rank files ran"
    assert "needs the number of MPI ranks they were written with" in out, out[-3000:]
    # uneven layout: 6 MeshBlocks on 4 ranks (2, 2, 1, 1), so the restart reads both
    # the collective (all ranks) and the per-rank-only branches
    _per_rank_round_trip(rundir, deck, "pru", ["mesh/nx1=24", "meshblock/nx1=4"])


def test_restart_and_inject_mpi():
    original_dir = os.getcwd()
    try:
        rundir, deck = _build()
        _round_trip(rundir, deck)
        _per_rank_legs(rundir, deck)
        assert _run(deck, INJECT), "inject leg failed on 4 ranks (see test log)"
    finally:
        os.chdir(original_dir)
