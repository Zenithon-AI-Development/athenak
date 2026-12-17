"""
(r,z) AMR initial condition sampled on the ADAPTED mesh
(<mesh_refinement>/refine_initial).

Without an initial-refinement pass an AMR run starts on the root grid, the problem
generator samples the IC there, and the first regrid fills the new fine blocks by
prolonging that coarse IC.  A sharp seeded interface then starts with the root-grid
staircase, and the AMR run cannot reproduce a uniform run at its finest resolution: on
the B1 MagLIF deck (3 levels to 3.125 um) this made the AMR mode spectrum and the late
amplitude differ by ~2x from the uniform 3.125 um run (#343).  refine_initial flags
the IC with the run's own refinement criteria, refines, and re-evaluates the problem
generator on the new mesh until nothing is flagged (Berger & Colella 1989, J. Comput.
Phys. 82, 64, sec. 4; Athena++ Mesh::Initialize, Stone et al. 2020, ApJS 249, 4).

Deck: inputs/maglif_rz_amr.athinput (driven liner, single-mode axial seed, min_max
density criterion, 2 levels), run four ways: adaptive with refine_initial on, adaptive
with it off, uniform at the finest resolution (128x64, the reference), and uniform at
the root resolution (64x32); plus a t = 0 run with 3 levels (two initial passes).

Asserts:
  * t = 0 (binding, Layer 1 analytic): the adaptive mesh is already refined to the
    finest level, and every finest-level cell, and the whole finest-level composite,
    holds EXACTLY the analytic IC density at its cell centre (piecewise fuel / liner /
    vacuum with the seeded interfaces r_fuel + a cos(2 pi m z / L_z), r_liner + ...),
    evaluated here in Python from the deck parameters.  Checked with 2 levels (one pass)
    and with 3 levels (two passes: blocks refined in the first pass refine again).  Red
    state (no initial pass): the t = 0 mesh is the root grid (L1 error 4.2e-2).
  * t > 0 (every output to t = 0.3; Layer 2 self-consistency): the volume-weighted L1
    distance of rho and B_phi from the uniform fine run is smaller with refine_initial
    than without it (the claim of #343), and smaller than that of the uniform
    root-resolution run (the convergence requirement for an AMR run whose finest level
    is the reference's dx).  Strict inequalities, no tuned threshold.  Measured (rho):
    on 3e-3 .. 4e-2, off >= 0.16, uniform root 0.21 .. 0.33.

Oracle: Layer 1 -- analytic.  The binding t = 0 check uses the analytic IC (independent
Python evaluation of the deck geometry).  The t > 0 checks are Layer 2 self-consistency
against the matched uniform fine (r,z) grid, resting on test_verify_maglif_rz_smr_cpu /
test_verify_maglif_rz_wedge_cpu for the uniform grid.
"""

# Modules
import glob
import os
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_rz_amr.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")
TLIM = 0.3
DT_OUT = 0.1
# deck parameters (inputs/maglif_rz_amr.athinput, <problem>); asserted against the file
R_FUEL, R_LINER = 0.4, 0.6
D_FUEL, D_LINER, D_VAC = 0.05, 1.0, 0.01
PERT_AMP, PERT_MODE, LZ = 0.02, 1, 0.5


def _deck_value(block, key):
    blk = None
    with open(INPUT) as f:
        for line in f:
            s = line.split("#")[0].strip()
            if s.startswith("<") and s.endswith(">"):
                blk = s[1:-1]
            elif blk == block and "=" in s and s.split("=")[0].strip() == key:
                return float(s.split("=")[1])
    raise KeyError(f"{block}/{key}")


def make_deck(run_dir=RUN_DIR):
    """Copy of the deck with a bin output and the refine_initial key (AthenaK command-
    line overrides can only replace keys that exist in the input file)."""
    path = os.path.join(run_dir, "rzinit.athinput")
    os.makedirs(run_dir, exist_ok=True)
    with open(INPUT) as f:
        txt = f.read()
    txt = txt.replace("<mesh_refinement>\n",
                      "<mesh_refinement>\nrefine_initial = false\n")
    txt += f"\n<output2>\nfile_type = bin\nvariable = mhd_w_bcc\ndt = {DT_OUT}\n"
    with open(path, "w") as f:
        f.write(txt)
    return path


def _run(basename, args, min_files=3):
    for f in glob.glob(os.path.join(RUN_DIR, "bin", f"{basename}.*")):
        os.remove(f)
    ok = testutils.run_pgen(
        "maglif", make_deck(),
        args=[f"job/basename={basename}", f"time/tlim={TLIM}"] + args,
    )
    assert ok, f"maglif (r,z) run failed: {basename}"
    files = sorted(glob.glob(os.path.join(RUN_DIR, "bin", f"{basename}.*.bin")))
    assert len(files) >= min_files, f"{basename}: too few snapshots ({len(files)})"
    return files


def _analytic_density(r, z):
    """IC density of the maglif pgen at cell centres (r, z): seeded fuel/liner/vacuum."""
    dr = PERT_AMP * np.cos(2.0 * np.pi * PERT_MODE * z / LZ)
    rr, zz = np.meshgrid(r, dr, indexing="xy")      # (nz, nr)
    d = np.full(rr.shape, D_VAC)
    d[rr < R_LINER + zz] = D_LINER
    d[rr < R_FUEL + zz] = D_FUEL
    return d


def _l1(a, b, r):
    w = r[None, :]
    return float((np.abs(a - b) * w).sum() / (np.abs(b) * w).sum())


def check_initial_snapshot(path, level=1):
    """t = 0 bin snapshot of the refine_initial run: refined to `level`, and the analytic
    IC on every finest-level cell and on the whole finest-level composite.  Returns r."""
    a0 = bin_convert.read_binary_as_athdf(path, level=level, return_levels=True)
    assert float(a0["Time"]) == 0.0
    lev = np.asarray(a0["Levels"])[:, 0, :]
    assert lev.max() == level, (
        f"t=0 mesh is not refined (max level {lev.max()}): the IC was sampled on the "
        f"root grid only"
    )
    r = np.asarray(a0["x1v"], dtype=float)
    z = np.asarray(a0["x3v"], dtype=float)
    d0 = np.asarray(a0["dens"])[:, 0, :]
    # bin output is single precision: compare with the analytic value rounded to it
    exact = _analytic_density(r, z).astype(np.float32).astype(float)
    d0 = d0.astype(np.float32).astype(float)
    fine = lev == level
    bad = int(np.count_nonzero(d0[fine] != exact[fine]))
    assert bad == 0, f"{bad} finest-level cells differ from the analytic IC at t=0"
    err0 = _l1(d0, exact, r)
    assert err0 == 0.0, (
        f"t=0 composite differs from the analytic IC (L1 {err0:.3e}): an interface "
        f"cell was left on the root grid"
    )
    return r


def test_verify_rz_amr_initial_refine():
    """refine_initial: IC exact on the adapted mesh; AMR nearer fine than 2dx uniform."""
    for blk, key, val in (("problem", "r_fuel", R_FUEL), ("problem", "r_liner", R_LINER),
                          ("problem", "d_fuel", D_FUEL), ("problem", "d_liner", D_LINER),
                          ("problem", "d_vac", D_VAC), ("problem", "pert_amp", PERT_AMP),
                          ("problem", "pert_mode", PERT_MODE), ("mesh", "x3max", LZ),
                          ("mesh", "x3min", 0.0)):
        assert _deck_value(blk, key) == val, f"deck {blk}/{key} changed; update the test"
    names = ("rzinit_amr", "rzinit_off", "rzinit_uf", "rzinit_uc", "rzinit_l3")
    try:
        amr = _run(names[0], ["mesh_refinement/refine_initial=true"])
        off = _run(names[1], [])
        uf = _run(names[2], ["mesh_refinement/refinement=none",
                             "mesh/nx1=128", "mesh/nx3=64"])
        uc = _run(names[3], ["mesh_refinement/refinement=none"])
        assert len(amr) == len(off) == len(uf) == len(uc)

        # ---- t = 0: the IC lives on the adapted mesh, exactly the analytic one ----
        r = check_initial_snapshot(amr[0])
        # three levels: two initial passes, composite exact at level 2
        l3 = _run(names[4], ["mesh_refinement/refine_initial=true",
                             "mesh_refinement/num_levels=3", "time/nlim=0"], min_files=1)
        check_initial_snapshot(l3[0], level=2)

        # ---- t > 0: closer to the uniform fine run than without the pass, and than
        # the 2dx uniform run ----
        for fa, fo, ff, fc in zip(amr[1:], off[1:], uf[1:], uc[1:]):
            A = bin_convert.read_binary_as_athdf(fa, level=1)
            B = bin_convert.read_binary_as_athdf(fo, level=1)
            F = bin_convert.read_binary_as_athdf(ff)
            C = bin_convert.read_binary_as_athdf(fc)
            t = float(F["Time"])
            # outputs fire on the first step past each multiple of DT_OUT, so the
            # runs' snapshot times differ by under one step (measured 5.5e-5)
            for X in (A, B, C):
                assert abs(float(X["Time"]) - t) < 1.0e-2 * DT_OUT
            for v in ("dens", "bcc2"):
                f2 = np.asarray(F[v], dtype=float)[:, 0, :]
                a2 = np.asarray(A[v], dtype=float)[:, 0, :]
                o2 = np.asarray(B[v], dtype=float)[:, 0, :]
                c2 = np.repeat(np.repeat(np.asarray(C[v], dtype=float)[:, 0, :], 2, 0),
                               2, 1)
                e_amr, e_off, e_c = _l1(a2, f2, r), _l1(o2, f2, r), _l1(c2, f2, r)
                assert e_amr < e_off, (
                    f"t={t:.2f} {v}: refine_initial does not bring AMR closer to the "
                    f"uniform fine run (L1 {e_amr:.3e} vs {e_off:.3e} without it)"
                )
                assert e_amr < e_c, (
                    f"t={t:.2f} {v}: AMR is no closer to the uniform fine run "
                    f"(L1 {e_amr:.3e}) than the uniform root grid is ({e_c:.3e})"
                )
    finally:
        try:
            os.remove(os.path.join(RUN_DIR, "rzinit.athinput"))
        except OSError:
            pass
        for b in names:
            for f in glob.glob(os.path.join(RUN_DIR, "bin", f"{b}.*")):
                try:
                    os.remove(f)
                except OSError:
                    pass
            for f in glob.glob(os.path.join(RUN_DIR, f"{b}.*")):
                try:
                    os.remove(f)
                except OSError:
                    pass
