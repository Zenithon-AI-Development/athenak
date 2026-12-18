"""
HED source tallies across a restart on 4 MPI ranks (#356), and late-fuel seeding (#355).

The MPI companion of test_unit_hed_restart_cpu: the same pgen
(src/pgen/unit_tests/hed_restart_test.cpp) built with -D Athena_ENABLE_MPI=ON, 4
MeshBlocks on 4 ranks.  A shared restart file stores the tallies summed over the ranks;
on restart rank 0 takes the sums and the other ranks restart theirs from zero, so the
cross-rank sums continue.  (A file per rank, <output> single_file_per_rank, stores each
rank's own values; that path is not run here because restarting from per-rank files
fails under MPI on main for every deck: Mesh::BuildTreeFromRestart calls
IOWrapper::GetPosition() without the per-rank flag, a separate issue.)

Oracle: Layer 2 -- self-consistency.  The restarted run must end in the state of the
uninterrupted run.  The field state (time, cycle, active-cell sums of energy, alpha
energy and species, and the time step) must match exactly.  Each tally is a sum of
n = 4 ranks x 20 steps positive increments, the same increments in both runs (the field
state is bit-identical); only the grouping differs (rank 0 holds the cycle-10 global
sum plus its own increments).  So they may differ by the round-off of two orderings of
a sum of n positive terms: |error| <= 2 (n-1) u |sum|, u = 2^-53 (Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., eq. 4.4).  ndot is a one-step value: exact.
Layer 1 -- analytic for the inject leg, as in the CPU test.
"""

import os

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


def test_restart_and_inject_mpi():
    original_dir = os.getcwd()
    try:
        rundir, deck = _build()
        _round_trip(rundir, deck)
        assert _run(deck, INJECT), "inject leg failed on 4 ranks (see test log)"
    finally:
        os.chdir(original_dir)
