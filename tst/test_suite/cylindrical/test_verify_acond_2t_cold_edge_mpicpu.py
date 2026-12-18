"""
MPI companion of test_verify_acond_2t_cold_edge_cpu.py (#395).

The start-up check sums the flagged and total cell counts over ranks (MPI_Allreduce) and
prints the WARNING on rank 0 only.  Runs the same cold (0.5 eV) two-T start on 4 ranks,
one MeshBlock each, and checks that exactly one WARNING line is printed and that it
flags every active cell of the whole mesh (a rank-local count would report 1152 of 1152,
and a print on every rank would give 4 lines).

Builds the maglif pgen with -D Athena_ENABLE_MPI=ON into tst/build_pgen/maglif_mpi.

Oracle: Layer 1 -- analytic.  As in the CPU test, every cell is seeded at 0.5 eV, where
the Be table Zbar is < 1 at all densities, so the global count is 72*4*16 = 4608.
"""

import os
import subprocess

import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_acond_2t_cold_edge_cpu import (
    INPUT, NX1, NX2, NX3, T_COLD, WARN_RE, _args,
)

NRANKS = 4


def test_cold_edge_warning_mpi():
    """4 ranks: one WARNING, global count of flagged cells."""
    repo_root = testutils._repo_root()
    build_dir = testutils.pgen_build_dir("maglif_mpi")
    run_dir = os.path.join(build_dir, "src")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", "PROBLEM=maglif",
                  "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            "MPI build of the maglif pgen failed"
        )

        out = subprocess.run(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", INPUT]
            + _args("cold2t_mpi", T_COLD),
            capture_output=True, text=True, errors="replace", check=False,
        )
        assert out.returncode == 0, f"MPI run failed:\n{out.stdout[-2000:]}"
        hits = WARN_RE.findall(out.stdout)
        assert len(hits) == 1, f"expected one #395 WARNING, got {len(hits)}"
        ncold, ntot = int(hits[0][0]), int(hits[0][1])
        assert ntot == NX1 * NX2 * NX3 and ncold == ntot, (
            f"flagged {ncold} of {ntot}; expected all {NX1 * NX2 * NX3} cells"
        )
    finally:
        os.chdir(original_dir)
