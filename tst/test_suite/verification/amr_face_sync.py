"""Shared helpers of the #363/#375 AMR shared-face tests (not a test module).

build_and_run() builds a custom pgen (serial or MPI) and runs it, returning stdout, so a
test can read the end-of-run AMR statistics.  sync_counts() parses the line the driver
prints when MeshRefinement::SyncSharedFacesOfNewBlocks gave a new MeshBlock the faces
of a same-level neighbour: the total count, the count fetched over MPI and the largest
flux-matching shift.  The tests assert the count is > 0 (the #363 case happened) and,
under MPI, that faces crossed ranks, so they cannot pass with the sync never running.
fine_counts() parses the second line (#375), printed when a new block took the
restricted faces of a finer new neighbour (meshes with three or more levels).
"""

import os
import re
import subprocess

import test_suite.testutils as testutils

SYNC_RE = re.compile(r"(\d+) shared block faces of new MeshBlocks taken from same-level"
                     r" neighbours \((\d+) over MPI\), max flux-matching shift = (\S+)")
FINE_RE = re.compile(r"(\d+) block faces of new MeshBlocks taken from finer new"
                     r" neighbours \((\d+) messages over MPI\), max flux-matching"
                     r" shift = (\S+)")


def build_and_run(problem, input_file, args, nranks=0):
    """Build pgen `problem` (MPI if nranks > 0) and run it; return (run_dir, stdout)."""
    repo_root = testutils._repo_root()
    tag = f"{problem}_mpi" if nranks > 0 else problem
    build_dir = testutils.pgen_build_dir(tag)
    run_dir = os.path.join(build_dir, "src")
    config = ["cmake", "-D", f"PROBLEM={problem}", "-B", build_dir]
    if nranks > 0:
        config[1:1] = ["-D", "Athena_ENABLE_MPI=ON"]
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(config), f"CMake configuration of {tag} failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            f"build of {tag} failed")
        cmd = ["./athena", "-i", os.path.abspath(input_file)] + list(args)
        if nranks > 0:
            cmd = ["mpirun", "-np", str(nranks)] + cmd
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        with open(testutils.LOG_FILE_PATH, "a") as log:
            log.write(out.stdout)
            log.write(out.stderr)
        assert out.returncode == 0, f"{tag} run failed: {out.stderr[-2000:]}"
        return run_dir, out.stdout
    finally:
        os.chdir(original_dir)


def sync_counts(stdout):
    """(faces taken, faces taken over MPI, max shift); (0, 0, 0.0) if no line."""
    m = SYNC_RE.search(stdout)
    if m is None:
        return 0, 0, 0.0
    return int(m.group(1)), int(m.group(2)), float(m.group(3))


def check_sync(stdout, mpi, shift_tol):
    """The #363 case happened (and crossed ranks under MPI); the flux match held."""
    n, nmpi, shift = sync_counts(stdout)
    print(f"shared faces taken from same-level neighbours: {n} ({nmpi} over MPI), "
          f"max flux-matching shift {shift:.3e}")
    assert n > 0, "no new block was refined next to an existing same-level block"
    if mpi:
        assert nmpi > 0, "no shared face crossed ranks: the MPI path was not exercised"
    assert shift < shift_tol, (
        f"flux-matching shift {shift:.3e}: the neighbour's fine faces did not carry the "
        "parent's coarse-face flux")


def fine_counts(stdout):
    """(faces taken from finer neighbours, messages over MPI, max shift), or zeros."""
    m = FINE_RE.search(stdout)
    if m is None:
        return 0, 0, 0.0
    return int(m.group(1)), int(m.group(2)), float(m.group(3))


def check_fine_sync(stdout, mpi, shift_tol):
    """#375: a new block took a finer new neighbour's restricted faces (and over MPI under
    MPI); the restricted faces carried the flux of the new block's parent."""
    n, nmpi, shift = fine_counts(stdout)
    print(f"block faces taken from finer new neighbours: {n} ({nmpi} messages over MPI), "
          f"max flux-matching shift {shift:.3e}")
    assert n > 0, "no new block was created next to a finer new block (#375 case)"
    if mpi:
        assert nmpi > 0, ("no restricted face crossed ranks: the MPI path was not "
                          "exercised")
    assert shift < shift_tol, (
        f"flux-matching shift {shift:.3e}: the finer neighbour's restricted faces did "
        "not carry the parent's coarse-face flux")
