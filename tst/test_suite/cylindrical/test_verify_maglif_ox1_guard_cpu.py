"""
MagLIF outer-x1 inflow guard: the ghost-state contract, and the default stays off (#327).

Runs inputs/maglif_rz_liner.athinput (native (r,z) mesh, ideal EOS, constant drive, the
outer boundary R_out = 1 inside the tenuous vacuum gap, d_vac = 0.01) three times, with a
conserved-variable snapshot that INCLUDES the ghost zones:

  * ``default``: the deck as committed (no ``ox1_inflow_guard`` key);
  * ``on``:      ``ox1_inflow_guard = true``;
  * ``off``:     ``ox1_inflow_guard = false`` (the bare zero-gradient copy).

Asserts:
  1. The default is the bare copy: the ``default`` and ``off`` histories and snapshots
     are bit-identical.  #327 decided NOT to flip it: with the ox1 density pinned at
     d_vac the drive's magnetic flux, frozen to the gap plasma in ideal MHD
     (E = -v x B), cannot follow the liner, so the guard throttles the load current
     (ADR-0015 Addendum 5).
  2. The ghost-state contract of ADR-0015 at every snapshot, in every outer-x1 column of
     the guarded run: where the last interior cell moves inward (M_r < 0) the ghosts hold
     the static vacuum state (rho = d_vac, M = 0); elsewhere they hold the zero-gradient
     copy of the last interior cell (all conserved variables equal).
  3. The guard lowers the mass the outer boundary imports: the domain is closed except at
     ox1 (axis, periodic z), so mass(t) - mass(0) is the net ox1 inflow; it must be
     smaller with the guard than with the bare copy (a sign test, no tuned threshold).
  4. The #327 start-up warning prints with the guard on and not by default.

Limits.  The snapshot is float32 (src/outputs/binary.cpp), so "d_vac" is checked to
float32 precision.  On this deck every outflow-branch sample is the t = 0 state (the wall
cell never moves outward later), so the venting branch after a step is not exercised, and
the ghost energy is not checked.  The physics claim (the guard throttles the drive) is
recorded in ADR-0015 Addendum 5, not pinned here.

Oracle: Layer 2 -- self-consistency.  AthenaK against AthenaK: the guarded ghosts against
the boundary rule ADR-0015 specifies (rho = d_vac, v = 0 on inflow, zero-gradient copy
otherwise), the default against the explicit bare copy, and the imported mass of the two
boundaries (a sign test).  Anchor: ADR-0015 (#192 ghost rule, #327 Addendum 5).
"""

# Modules
import glob
import os
import re
import subprocess
import sys

import numpy as np
import test_suite.testutils as testutils
import athena_read

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_rz_liner.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")
BIN_DIR = os.path.join(RUN_DIR, "bin")
D_VAC = 0.01            # the deck's problem/d_vac (code units: the deck has no <units>)
# conserved-variable order of the mhd_u output (ideal EOS, no scalars)
IDN, IM1, IM2, IM3 = 0, 1, 2, 3

# Extra output: conserved variables WITH ghost zones (the contract is on the ghosts).
GHOST_OUT = """
<output9>
file_type   = bin
variable    = mhd_u
id          = cons
ghost_zones = true
dt          = 0.05
"""


def _deck(tag, guard):
    """Write a copy of the deck with the ghost output and (optionally) the guard key."""
    text = open(INPUT).read()
    assert "ox1_inflow_guard" not in text, "deck sets the guard; the test needs it unset"
    if guard is not None:
        text = re.sub(r"(<problem>\s*\n)", rf"\1ox1_inflow_guard = {guard}\n", text,
                      count=1)
    path = os.path.join(RUN_DIR, f"ox1guard_{tag}.athinput")
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(path, "w") as f:
        f.write(text + GHOST_OUT)
    return path


def _run(tag, guard):
    basename = f"ox1guard_{tag}"
    hst = os.path.join(RUN_DIR, f"{basename}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)       # history output appends across runs
    deck = _deck(tag, guard)
    assert testutils.run_pgen("maglif", deck, args=[f"job/basename={basename}"]), \
        f"run failed: {basename}"
    cons = sorted(glob.glob(os.path.join(BIN_DIR, f"{basename}.cons.*.bin")))
    assert len(cons) >= 5, f"too few snapshots for {basename}: {len(cons)}"
    return cons, athena_read.hst(hst)


def _outer_columns(fd):
    """Yield (interior last cell, ghost cells) conserved arrays of every ox1 column."""
    ng = int(fd["nx1_out_mb"] - fd["nx1_mb"]) // 2
    assert ng > 0, "snapshot carries no ghost zones"
    x1max = fd["x1max"]
    nx3 = fd["nx3_mb"]
    k_ng = ng if fd["Nx3"] > 1 else 0
    for m in range(fd["n_mbs"]):
        geo = fd["mb_geometry"][m]          # x1min, x1max, x2min, x2max, x3min, x3max
        if not np.isclose(geo[1], x1max):
            continue
        u = np.stack([np.asarray(fd["mb_data"][v][m]) for v in fd["var_names"]])
        ie = ng + fd["nx1_mb"] - 1
        for k in range(k_ng, k_ng + nx3):
            for j in range(u.shape[2]):
                yield u[:, k, j, ie], u[:, k, j, ie + 1:ie + 1 + ng]


def test_verify_maglif_ox1_guard():
    """ox1 guard: default off, vacuum ghosts on inflow, less imported mass."""
    try:
        dfl, h_dfl = _run("default", None)
        on, h_on = _run("on", "true")
        off, h_off = _run("off", "false")

        # (1) the default is the bare copy: bit-identical history and snapshots
        for key in ("mass", "etot", "massr"):
            assert np.array_equal(h_dfl[key], h_off[key]), f"default != guard off ({key})"
        assert len(dfl) == len(off), "default and guard-off snapshot counts differ"
        for a, b in zip(dfl, off):
            fa, fb = bin_convert.read_binary(a), bin_convert.read_binary(b)
            for v in fa["var_names"]:
                for m in range(fa["n_mbs"]):
                    assert np.array_equal(fa["mb_data"][v][m], fb["mb_data"][v][m]), \
                        f"default != guard off in {v} ({os.path.basename(a)})"

        # (2) ghost-state contract, every snapshot, every ox1 column (guarded run)
        n_in = n_out = 0
        for path in on:
            fd = bin_convert.read_binary(path)
            for last, ghosts in _outer_columns(fd):
                if last[IM1] < 0.0:
                    n_in += 1
                    assert np.all(ghosts[IDN] == np.float32(D_VAC)), \
                        f"inflow ghost density {ghosts[IDN]} != d_vac ({path})"
                    for n in (IM1, IM2, IM3):
                        assert np.all(ghosts[n] == 0.0), f"inflow ghost momentum ({path})"
                else:
                    n_out += 1
                    assert np.all(ghosts == last[:, None]), \
                        f"outflow ghost is not the zero-gradient copy ({path})"
        assert n_in > 0, "no inflowing ox1 column sampled: the guard branch is untested"
        print(f"\n[ox1 guard] columns sampled: {n_in} inflowing, {n_out} outflowing")

        # (3) the guard lowers the boundary-imported mass (closed domain except ox1)
        gain_on = (h_on["mass"][-1] - h_on["mass"][0]) / h_on["mass"][0]
        gain_off = (h_off["mass"][-1] - h_off["mass"][0]) / h_off["mass"][0]
        print(f"[ox1 guard] mass gain by t={h_on['time'][-1]:.3f}: guard on "
              f"{gain_on:+.3e}, bare copy {gain_off:+.3e}")
        assert gain_on < gain_off, "the guard does not lower the imported mass"

        # (4) the start-up warning: guard on only
        exe = os.path.join(testutils.pgen_build_dir("maglif"), "src", "athena")
        for tag, guard, want in (("default", None, False), ("on", "true", True)):
            out = subprocess.run(
                [exe, "-i", _deck(tag, guard), "time/nlim=1",
                 f"job/basename=ox1guard_w{tag}"],
                cwd=RUN_DIR, capture_output=True, text=True, errors="replace")
            assert out.returncode == 0, f"warning probe failed ({tag})"
            has = "ox1_inflow_guard=true throttles the drive" in out.stdout
            assert has == want, f"#327 warning printed={has}, expected {want} ({tag})"
    finally:
        for f in glob.glob(os.path.join(RUN_DIR, "ox1guard_*")) + \
                glob.glob(os.path.join(BIN_DIR, "ox1guard_*")):
            os.remove(f)
