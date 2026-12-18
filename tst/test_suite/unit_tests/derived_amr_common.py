"""
Shared driver of test_unit_derived_amr_regrid_{cpu,mpicpu}.py (#430).

Builds the amr_field_loop pgen with Kokkos bounds checking on
(Kokkos_ENABLE_DEBUG_BOUNDS_CHECK: any View index outside its extent aborts the run),
runs tst/inputs/amr_field_loop.athinput (2D field loop + density blob advected through a
periodic box, density-slope AMR, two levels) with binary dumps of the cell-centred
field (mhd_bcc) and of the derived |B| (mhd_bmag) at the same times, and checks the
derived output against its definition.  Not a test module (no test_ prefix).
"""

import glob
import os
import subprocess
import sys

import numpy as np

import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

PGEN = "amr_field_loop"
DECK = os.path.join(testutils._repo_root(), "tst", "inputs", "amr_field_loop.athinput")
DT_OUT = 0.05
TLIM = 0.6
OUTPUTS = f"""
<output2>
file_type = bin
variable  = mhd_bcc
dt        = {DT_OUT}

<output3>
file_type = bin
variable  = mhd_bmag
dt        = {DT_OUT}
"""


def build(nranks):
    """Bounds-checked build of the pgen (MPI if nranks > 0); return the binary path."""
    tag = f"{PGEN}_bounds" + ("_mpi" if nranks > 0 else "")
    build_dir = testutils.pgen_build_dir(tag)
    config = ["cmake", "-D", "Kokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON",
              "-D", f"PROBLEM={PGEN}", "-B", build_dir]
    if nranks > 0:
        config[1:1] = ["-D", "Athena_ENABLE_MPI=ON"]
    original_dir = os.getcwd()
    try:
        os.chdir(testutils._repo_root())
        assert testutils.run_command(config), f"CMake configuration of {tag} failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            f"build of {tag} failed")
    finally:
        os.chdir(original_dir)
    return os.path.join(build_dir, "src")


def run_and_check(nranks):
    run_dir = build(nranks)
    base = f"derived_amr_{nranks}"
    deck = os.path.join(run_dir, f"{base}.athinput")
    with open(DECK) as fh:
        txt = fh.read()
    with open(deck, "w") as fh:
        fh.write(txt + OUTPUTS)
    for f in glob.glob(os.path.join(run_dir, "bin", f"{base}.*")):
        os.remove(f)
    cmd = ["./athena", "-i", deck, f"job/basename={base}", f"time/tlim={TLIM}"]
    if nranks > 0:
        cmd = ["mpirun", "-np", str(nranks)] + cmd
    out = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True,
                         errors="replace")
    with open(testutils.LOG_FILE_PATH, "a") as log:
        log.write(out.stdout + out.stderr)
    assert out.returncode == 0, (
        f"run failed (rc={out.returncode}; an out-of-range View index aborts):\n"
        f"{out.stdout[-1500:]}\n{out.stderr[-1500:]}")

    bcc = sorted(glob.glob(os.path.join(run_dir, "bin", f"{base}.mhd_bcc.*.bin")))
    bmag = sorted(glob.glob(os.path.join(run_dir, "bin", f"{base}.mhd_bmag.*.bin")))
    assert len(bcc) == len(bmag) and len(bcc) >= int(TLIM/DT_OUT) + 1, (
        f"expected {int(TLIM/DT_OUT) + 1} dumps of each, got {len(bcc)}, {len(bmag)}")
    counts, worst = [], 0.0
    for fb, fm in zip(bcc, bmag):
        db, dm = bin_convert.read_binary(fb), bin_convert.read_binary(fm)
        assert db["time"] == dm["time"] and db["n_mbs"] == dm["n_mbs"]
        assert np.array_equal(db["mb_logical"], dm["mb_logical"])
        counts.append(db["n_mbs"])
        bx, by, bz = (np.asarray(db["mb_data"][v], dtype=np.float64)
                      for v in ("bcc1", "bcc2", "bcc3"))
        ref = np.sqrt(bx*bx + by*by + bz*bz)
        got = np.asarray(dm["mb_data"]["bmag"], dtype=np.float64)
        assert got.shape == ref.shape
        scale = max(float(ref.max()), 1.0e-300)
        worst = max(worst, float(np.abs(got - ref).max())/scale)
    print(f"MeshBlocks per dump {counts}; max |bmag - |B||/max|B| = {worst:.3e}")
    # the bug needs the block count to rise after the first derived output
    assert max(counts[1:]) > counts[0], (
        f"the MeshBlock count never rose after the first dump: {counts}")
    return worst
