"""
(r,z) SMR: ghost prolongation next to the r=0 axis uses the axis parity (#309 item 1).

A fine MeshBlock on the axis (lx1 = 0) with a COARSER x3 neighbour fills its x3 ghost
rows by prolonging the coarse neighbour's data.  The min-mod x1 slope of the coarse cell
next to the axis reads coarse(cis-1), a coarse ghost cell across the axis that nothing
filled (restriction covers cis..cie; physical BCs act on the fine arrays only), so the
slope used a stale value.  The fix fills those coarse ghosts with the axis parity of the
fine-level BC before prolongation: v_r, v_phi (M_r, M_phi), B_r and B_phi odd; scalars,
v_z and B_z even.  The same change makes v_phi odd in the fine-level hydro axis BC: the
ghost at -r is the image of (r, phi+pi), where e_r and e_phi both reverse (an
axisymmetric swirl Omega r vanishes on the axis), matching B_phi in bfield_bcs.cpp.

Decks (z-independent ICs, so the coarse x3 slope is zero and only the x1 slope acts):
  * cyl_field_loop in (r,z) with a static refined region on the axis: uniform density,
    radial flow v_r = vr sin(pi r/R) and rigid rotation v_phi = Omega r (both odd),
  * cyl_zpinch in (r,z) with the same refined region: B_phi of the Gaussian-current
    pinch, B_phi ~ r on the axis (odd, face-centred).

Asserts (t = 0 snapshot written WITH ghost zones):
  * fine-level axis BC: in every block on the axis the radial ghost columns hold the
    parity image of the interior (v_r, v_phi, B_phi odd; v_z, rho even); before #309
    v_phi was even (rigid rotation Omega r has v_phi != 0 next to the axis);
  * coarse ghost prolongation: in the axis fine block's x3 ghost rows,
the two fine cells of the coarse axis cell hold c0 -/+ d with d = 0.125*(sgn dl + sgn dr)
*min(|dl|,|dr|), dl = c0 - p*c0 (the mirrored ghost, p = -1 odd), dr = c1 - c0, where
c0, c1 are the coarse neighbour's two cells next to the axis in the adjacent row.  That
is the limited-linear prolongation operator (prolongation.hpp) applied with the axis
parity, evaluated here in Python from the coarse neighbour's own output.  Red state
(before #309): the v_r ghost slope at the axis is off by 50% and v_phi is treated even.

Oracle: Layer 1 -- analytic.  Operator specification: the min-mod prolongation
(Toth & Roe 2002, JCP 180, 736) with the axis parity of axisymmetric vector fields
(Mohseni & Colonius 2000, JCP 157, 787, sec. 2), evaluated in Python from the coarse
data.  The formula repeats the code's operator; what the test pins is the parity choice.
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
TOL = 2.0e-6   # relative to the variable's scale: single-precision bin output

REFINE = ("\n<mesh_refinement>\nrefinement = static\n\n<refined_region1>\n"
          "x1min = 0.0\nx1max = {r1}\nx2min = -0.4\nx2max = 0.4\n"
          "x3min = 0.05\nx3max = 0.2\nlevel = 1\n")
OUTPUT = ("\n<output9>\nfile_type = bin\nvariable = mhd_w_bcc\nghost_zones = true\n"
          "dt = 1.0\n")


def _minmod_slope(dl, dr):
    return 0.125 * (np.sign(dl) + np.sign(dr)) * min(abs(dl), abs(dr))


def _make_deck(src, run_dir, edits, r1, extra_problem=()):
    """Copy of an existing deck with block-level edits, the refined region and output.
    `extra_problem` lines are added to the <problem> block (keys absent from the deck)."""
    with open(os.path.join(INPUTS, src)) as f:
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
        key = s.split("=")[0].strip() if "=" in s else None
        if (blk, key) in edits:
            ln = f"{key} = {edits[(blk, key)]}"
        out.append(ln)
        if s == "<problem>":
            out += list(extra_problem)
    path = os.path.join(run_dir, "axisghost.athinput")
    os.makedirs(run_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + REFINE.format(r1=r1) + OUTPUT)
    return path


def _run(problem, src, edits, r1, base, extra_problem=()):
    run_dir = testutils.pgen_run_dir(problem)
    for f in glob.glob(os.path.join(run_dir, "bin", f"{base}.*")):
        os.remove(f)
    deck = _make_deck(src, run_dir, edits, r1, extra_problem)
    ok = testutils.run_pgen(problem, deck, args=[f"job/basename={base}", "time/nlim=0"])
    assert ok, f"{problem} run failed"
    files = sorted(glob.glob(os.path.join(run_dir, "bin", f"{base}.*.bin")))
    assert files, f"{problem}: no snapshot"
    return run_dir, deck, files[0]


def _check_axis_ghosts(path, checks):
    """checks: list of (variable, parity).  Returns the worst relative error."""
    d = bin_convert.read_binary(path)
    ml = np.asarray(d["mb_logical"])
    ng = (int(d["nx1_out_mb"]) - int(d["nx1_mb"])) // 2   # ghost width in the file
    assert ng >= 2, "snapshot written without ghost zones"
    lev_max = ml[:, 3].max()
    fines = [n for n in range(len(ml)) if ml[n, 0] == 0 and ml[n, 3] == lev_max
             and ml[n, 2] % 2 == 0]
    assert fines, "no refined axis block found"
    worst, nchecked = 0.0, 0
    for nf in fines:
        lx3 = ml[nf, 2]
        # coarse neighbour below: parent level, lx1=0, lx3 = lx3/2 - 1 (periodic in z)
        nz_root = (ml[ml[:, 3] == lev_max - 1, 2].max() + 1)
        target = ((lx3 // 2) - 1) % nz_root
        nc = [n for n in range(len(ml)) if ml[n, 3] == lev_max - 1 and ml[n, 0] == 0
              and ml[n, 2] == target]
        if not nc:
            continue          # lower neighbour is at the same level
        nc = nc[0]
        for var, parity in checks:
            fine = np.asarray(d["mb_data"][var][nf], dtype=float)[:, 0, :]
            crs = np.asarray(d["mb_data"][var][nc], dtype=float)[:, 0, :]
            ke_c = crs.shape[0] - ng - 1           # coarse neighbour's top interior row
            c0, c1 = crs[ke_c, ng], crs[ke_c, ng + 1]
            slope = _minmod_slope(c0 - parity * c0, c1 - c0)
            expect = (c0 - slope, c0 + slope)
            scale = max(np.abs(crs[ng:-ng, ng:-ng]).max(), 1e-30)
            for kg in range(ng):                   # both fine ghost rows below ks
                got = (fine[kg, ng], fine[kg, ng + 1])
                err = max(abs(got[0] - expect[0]), abs(got[1] - expect[1])) / scale
                assert err < TOL, (
                    f"{var}: axis ghost ({got[0]:.7g}, {got[1]:.7g}) != prolongation "
                    f"with "
                    f"axis parity {parity:+d} ({expect[0]:.7g}, {expect[1]:.7g})"
                )
                worst = max(worst, err)
                nchecked += 1
    assert nchecked > 0, "no axis block with a coarser x3 neighbour"
    return worst


def _check_fine_axis_bc(path, checks):
    """Fine-level axis BC (hydro_bcs.cpp inner_x1 = axis): in every block on the axis,
    the ghost column i = is-1-g holds parity * the interior column is+g."""
    d = bin_convert.read_binary(path)
    ml = np.asarray(d["mb_logical"])
    ng = (int(d["nx1_out_mb"]) - int(d["nx1_mb"])) // 2
    nchecked = 0
    for n in range(len(ml)):
        if ml[n, 0] != 0:
            continue
        for var, parity in checks:
            a = np.asarray(d["mb_data"][var][n], dtype=float)[ng:-ng, 0, :]
            scale = max(np.abs(a).max(), 1e-30)
            for g in range(ng):
                err = np.abs(a[:, ng - 1 - g] - parity * a[:, ng + g]).max() / scale
                assert err < TOL, (
                    f"{var}: fine axis ghost column {g} is not parity {parity:+d} "
                    f"times the interior (max rel err {err:.3e})"
                )
                nchecked += 1
    assert nchecked > 0, "no block on the axis"


def _cleanup(run_dir, deck, base):
    for f in glob.glob(os.path.join(run_dir, "bin", f"{base}.*")) + [deck]:
        try:
            os.remove(f)
        except OSError:
            pass


def test_verify_rz_axis_coarse_ghost_velocity():
    """M_r, M_phi (odd) in the axis block's coarse-prolonged ghosts (cyl_field_loop)."""
    edits = {("problem", "drho_dr"): "0.0"}
    run_dir, deck, f = _run("cyl_field_loop", "cyl_field_loop_rz_amr.athinput", edits,
                            0.4, "axisghost_v")
    try:
        _check_axis_ghosts(f, [("velx", -1), ("vely", -1)])
        _check_fine_axis_bc(f, [("velx", -1), ("vely", -1), ("velz", +1)])
    finally:
        _cleanup(run_dir, deck, "axisghost_v")


def test_verify_rz_axis_coarse_ghost_bphi():
    """B_phi (odd, face-centred) in the axis block's prolonged ghosts (z-pinch)."""
    edits = {("mesh", "nx1"): "64", ("mesh", "nx3"): "32",
             ("meshblock", "nx1"): "16", ("meshblock", "nx3"): "16"}
    run_dir, deck, f = _run("cyl_zpinch", "cyl_zpinch.athinput", edits, 1.0,
                            "axisghost_b")
    try:
        _check_axis_ghosts(f, [("bcc2", -1), ("dens", +1)])
        _check_fine_axis_bc(f, [("dens", +1), ("bcc2", -1)])
    finally:
        _cleanup(run_dir, deck, "axisghost_b")


def _check_axis_bz_ghost(path):
    """B_z (even, face-centred x3f) in the axis fine block's prolonged x3 ghosts.

    With a z-uniform B_z(r) and B_r = 0, the coarse ghost cell below the fine block
    (fine rows ks-2, ks-1) has bottom shared faces prolonged as c0 -/+ 2 d w_out/in
    (ProlongFCSharedX3FaceRZ, flux-weighted), top faces = the fine block's own active
    faces at ks, and the Balsara internal face = the mean of bottom and top (the x1
    flux term vanishes for B_r = 0).  So the outer ghost row holds
    bcc3(ks-2, a) = 0.75 * bottom_a + 0.25 * top_a, with top_a = bcc3(ks, a) for a
    z-uniform field.  d = 0.125 (sgn dl + sgn dr) min(|dl|, |dr|) with dl = c0 - p c0,
    p = +1 (even): the axis-parity value of the coarse ghost x3f (#309) that the x1
    slope reads.  With odd parity dl = 2 c0 and the two fine values split."""
    d = bin_convert.read_binary(path)
    ml = np.asarray(d["mb_logical"])
    ng = (int(d["nx1_out_mb"]) - int(d["nx1_mb"])) // 2
    lev_max = ml[:, 3].max()
    nz_root = (ml[ml[:, 3] == lev_max - 1, 2].max() + 1)
    nchecked, worst = 0, 0.0
    for nf in range(len(ml)):
        if not (ml[nf, 0] == 0 and ml[nf, 3] == lev_max and ml[nf, 2] % 2 == 0):
            continue
        target = ((ml[nf, 2] // 2) - 1) % nz_root
        nc = [n for n in range(len(ml)) if ml[n, 3] == lev_max - 1 and ml[n, 0] == 0
              and ml[n, 2] == target]
        if not nc:
            continue
        fine = np.asarray(d["mb_data"]["bcc3"][nf], dtype=float)[:, 0, :]
        crs = np.asarray(d["mb_data"]["bcc3"][nc[0]], dtype=float)[:, 0, :]
        ke_c = crs.shape[0] - ng - 1
        c0, c1 = crs[ke_c, ng], crs[ke_c, ng + 1]
        assert abs(c1 - c0) > 1e-3 * abs(c0), "B_z has no radial slope at the axis"
        slope = _minmod_slope(c0 - c0, c1 - c0)          # even parity: dl = 0
        r = np.array([0.0, 1.0, 2.0])                    # fine face radii / dr_fine
        ain, aout = 0.5 * (r[1] ** 2 - r[0] ** 2), 0.5 * (r[2] ** 2 - r[1] ** 2)
        win = ain / (ain + aout)
        bottom = (c0 - 2.0 * slope * (1.0 - win), c0 + 2.0 * slope * win)
        scale = max(np.abs(crs[ng:-ng, ng:-ng]).max(), 1e-30)
        for a in (0, 1):
            top = fine[ng, ng + a]                       # active row ks (z-uniform)
            expect = 0.75 * bottom[a] + 0.25 * top
            got = fine[0, ng + a]                        # outer ghost row ks-2
            err = abs(got - expect) / scale
            assert err < TOL, (
                f"B_z ghost (column {a}) {got:.7g} != even-parity prolongation "
                f"{expect:.7g} (rel {err:.2e})"
            )
            worst = max(worst, err)
            nchecked += 1
    assert nchecked > 0, "no axis block with a coarser x3 neighbour"
    return worst


def test_verify_rz_axis_coarse_ghost_bz():
    """B_z (even x3f) via AxisParityCoarseFC into the axis block's x3 ghosts (#346)."""
    edits = {("problem", "drho_dr"): "0.0", ("problem", "amp"): "0.0",
             ("problem", "vr"): "0.0", ("problem", "omega"): "0.0"}
    run_dir, deck, f = _run("cyl_field_loop", "cyl_field_loop_rz_amr.athinput", edits,
                            0.4, "axisghost_bz",
                            extra_problem=("bz0 = 1.0", "bz_r2 = 4.0"))
    try:
        worst = _check_axis_bz_ghost(f)
        print(f"B_z axis ghost: worst rel err {worst:.2e}")
    finally:
        _cleanup(run_dir, deck, "axisghost_bz")
