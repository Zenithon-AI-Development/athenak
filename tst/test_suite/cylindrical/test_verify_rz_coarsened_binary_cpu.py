"""
Coarsened binary (cbin) output on the native (r,z) mesh, nx2 = 1 (#309 item 5, #346).

The cbin writer averaged cf x cf x cf cells in every direction, so a mesh with one cell
in a direction (nx2 = 1 in the (r,z) mode, nx3 = 1 in 2-D Cartesian) aborted with "Full
data dimensions are not divisible by coarsen_factor".  It now coarsens only the active
directions (extent > 1) and keeps the single cell elsewhere; the Python reader does the
same for the header sizes.

Run: cyl_field_loop on its (r,z) deck (4 MeshBlocks, no refinement), t = 0 snapshot as
both bin (full resolution) and cbin with coarsen_factor = 2.

Asserts:
  * the run completes and writes the cbin file (red state: exit at the divisibility
    check);
  * reader sizes: Nx1 = nx1/2, Nx2 = 1, Nx3 = nx3/2; block data shape
    (nx3/2, 1, nx1/2);
  * every cbin value equals the plain mean of its 2 x 2 (r,z) block of the full
    resolution output, evaluated in Python from the bin file, to 2e-6 of the variable's
    scale (both files store single precision: 2^-23 ~ 1.2e-7 per value).

Oracle: Layer 1 -- analytic.  The output operator's definition (arithmetic mean of the
cf^d fine cells of the active directions), evaluated independently from the
full-resolution output.
"""

# Modules
import glob
import os
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

INPUTS = os.path.join(testutils._repo_root(), "tst", "inputs")
SRC = "cyl_field_loop_rz_amr.athinput"
TOL = 2.0e-6
CF = 2

OUTPUTS = ("\n<output8>\nfile_type = bin\nvariable = mhd_w\ndt = 1.0\n"
           "\n<output9>\nfile_type = cbin\nvariable = mhd_w\ndt = 1.0\n"
           f"coarsen_factor = {CF}\n")


def _make_deck(rdir, base):
    with open(os.path.join(INPUTS, SRC)) as f:
        lines = f.read().split("\n")
    out, blk = [], None
    for ln in lines:
        s = ln.split("#")[0].strip()
        if s.startswith("<") and s.endswith(">"):
            blk = s[1:-1]
            if blk.startswith("output") or blk in ("mesh_refinement", "amr_criterion1"):
                blk = "drop"
        if blk == "drop":
            continue
        out.append(ln)
    path = os.path.join(rdir, f"{base}.athinput")
    os.makedirs(rdir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + OUTPUTS)
    return path


def test_verify_rz_coarsened_binary():
    base = "rzcbin"
    rdir = testutils.pgen_run_dir("cyl_field_loop")
    deck = _make_deck(rdir, base)
    cdir = os.path.join(rdir, f"cbin_mhd_w_{CF}")
    stale = (glob.glob(os.path.join(rdir, "bin", f"{base}.*"))
             + glob.glob(os.path.join(cdir, f"{base}.*")))
    for f in stale:
        os.remove(f)
    try:
        ok = testutils.run_pgen("cyl_field_loop", deck,
                                args=[f"job/basename={base}", "time/nlim=0"])
        assert ok, "(r,z) run with a cbin output failed"
        fb = sorted(glob.glob(os.path.join(rdir, "bin", f"{base}.*.bin")))
        fc = sorted(glob.glob(os.path.join(cdir, f"{base}.*.cbin")))
        assert fb and fc, f"missing outputs: bin {fb}, cbin {fc}"
        full = bin_convert.read_binary(fb[0])
        crs = bin_convert.read_coarsened_binary(fc[0])
        assert (crs["Nx1"], crs["Nx2"], crs["Nx3"]) == (
            full["Nx1"] // CF, 1, full["Nx3"] // CF
        ), f"cbin sizes {crs['Nx1'], crs['Nx2'], crs['Nx3']}"
        gid_full = [tuple(x) for x in np.asarray(full["mb_logical"])]
        worst, nval = 0.0, 0
        for var in crs["var_names"]:
            scale = max(max(np.abs(np.asarray(a)).max() for a in full["mb_data"][var]),
                        1e-30)
            for n, loc in enumerate(np.asarray(crs["mb_logical"])):
                nf = gid_full.index(tuple(loc))
                a = np.asarray(full["mb_data"][var][nf], dtype=float)   # (nz, 1, nr)
                c = np.asarray(crs["mb_data"][var][n], dtype=float)
                nz, _, nr = a.shape
                assert c.shape == (nz // CF, 1, nr // CF), f"block shape {c.shape}"
                ref = a.reshape(nz // CF, CF, 1, nr // CF, CF).mean(axis=(1, 4))
                err = float(np.abs(c - ref).max()) / scale
                worst = max(worst, err)
                nval += c.size
        print(f"cbin vs 2x2 mean of bin: {nval} values, worst rel err {worst:.2e}")
        assert worst < TOL, f"cbin value differs from the 2x2 mean by {worst:.2e}"
    finally:
        for f in (glob.glob(os.path.join(rdir, "bin", f"{base}.*"))
                  + glob.glob(os.path.join(cdir, f"{base}.*")) + [deck]):
            try:
                os.remove(f)
            except OSError:
                pass
