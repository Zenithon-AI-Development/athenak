"""
Restart round trip of the operator-split radiation energies (#287).

The grey FLD `erad` and multigroup FLD `erad_mg` fields of the MHD package were not in
restart files, so a restart dropped the radiation energy.  This builds
src/pgen/unit_tests/split_restart_test.cpp and runs the real driver (MHD + grey and
multigroup FLD operator split, 4 MeshBlocks) for 20 cycles, writing a restart file at
cycle 10.  It then restarts from the cycle-10 file and runs to cycle 20.

Oracle: Layer 2 -- self-consistency.  The restarted run must end in exactly the state
of the uninterrupted run (a control run of the same binary): the end-state checksums
(sums of erad, erad_mg and total energy over active cells, 17 digits, plus time and
cycle) must be equal as strings, and the cycle-20 restart data (every cell, group
and MeshBlock) must be byte-identical.  Before the fix, the restart starts from
erad = erad_mg = 0 and the checksums differ.  Layer-1 anchors for the operators
themselves: test_unit_fld_grey_operator_cpu.py, test_unit_fld_multigroup_operator_cpu.py.
"""

import os

import test_suite.testutils as testutils

NAME = "split_restart_test"


def _src_dir():
    return os.path.join(testutils._repo_root(), "tst", "build_unit", NAME, "src")


def _fixture():
    return os.path.join(
        testutils._repo_root(), "inputs", "radiation_fld", "multigroup_opacity.cn4"
    )


def _read(tag):
    with open(os.path.join(_src_dir(), f"split_restart_{tag}.txt")) as f:
        return f.read().strip()


def _rst_data(index):
    """Bytes of a restart file after the <par_end> parameter header (the header holds
    the command-line tag, which differs between the two legs)."""
    path = os.path.join(_src_dir(), "rst", f"{NAME}.{index:05d}.rst")
    with open(path, "rb") as f:
        raw = f.read()
    return raw[raw.index(b"<par_end>"):]


def _round_trip(extra):
    base = [f"mhd/mgfld_opacity_file={_fixture()}"] + extra
    assert testutils.run_unit_test(NAME, args=base + ["problem/tag=full"]), \
        "uninterrupted split_restart_test run failed"
    full = _read("full")
    full_rst20 = _rst_data(2)
    rst = os.path.join(_src_dir(), "rst", f"{NAME}.00001.rst")
    assert os.path.exists(rst), f"mid-run restart file missing: {rst}"
    assert testutils.run_unit_test(
        NAME, args=["-r", rst] + base + ["problem/tag=restarted"]
    ), "restarted split_restart_test run failed"
    restarted = _read("restarted")
    assert "ncycle=20" in full, full
    assert restarted == full, f"restart changed the end state:\n {full}\n {restarted}"
    # every cell (ghosts included), every group and every MeshBlock: the cycle-20
    # restart data written by the restarted run equals the uninterrupted run's
    assert _rst_data(2) == full_rst20, "cycle-20 restart data differs after a restart"


def test_grey_and_multigroup():
    """Both operators on: erad and erad_mg must survive a restart."""
    _round_trip([])


def test_grey_only():
    """Grey FLD only (erad_mg not allocated / not in the file)."""
    _round_trip(["mhd/mgfld_operator_split=false"])


def test_multigroup_only():
    """Multigroup FLD only (no erad section before erad_mg)."""
    _round_trip(["mhd/fld_operator_split=false"])
