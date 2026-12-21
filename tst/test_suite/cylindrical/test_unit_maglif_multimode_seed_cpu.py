"""
Opt-in multi-mode and outer-surface-only MRT seeds of the maglif pgen (#331).

Two opt-in <problem> keys, both off by default:
  * perturbation = multi_mode with pert_modes / pert_amps / pert_phases (comma-separated):
    dr(z) = sum_i A_i cos(2 pi n_i (z - z0) / Lz + phi_i), an explicit superposition;
  * pert_surface = outer: the seed moves only the outer liner radius, so the inner wall
    stays smooth, as on the machined Sinars Series-1 target (Ellison et al. 2025,
    arXiv:2504.10760, sec. 3.1, Eq. 15: "the sinusoidal perturbation is imposed from this
    outer radius").  The default (both) shifts both walls rigidly.

The test runs the B1 deck (tst/inputs/maglif_b1_sinars.athinput, tabulated IONMIX EOS)
on reduced native (r,z) grids and asserts:
  1. Defaults unchanged: a deck with pert_surface = both written out, and a deck that
     writes the single 400 um mode as a one-entry multi_mode list, give density, velocity
     and field arrays bit-identical to the unmodified deck at t = 0 and t = 1 ns
     (72 x 64 grid, dr 50 um, dz 25 um).  This part is a regression guard.
  2. Initial-condition geometry, outer-only two-mode seed (400 um / 20 um plus 200 um /
     10 um, phases 0 and 1.0 rad): in every axial column the liner occupies exactly the
     cells whose centres lie in [r_in, r_out(z)), with r_out(z) evaluated here in numpy
     from the formula above and r_in = 2.876 mm, unperturbed.  Initial condition only,
     on a 576 x 64 grid (dr 6.25 um), so the outer wall steps through many cells: an
     amplitude scale error outside 0.97-1.01 (outer) or 0.998-1.01 (both) moves a wall
     cell somewhere and fails (numpy sweep of the same rule).
  3. The same geometry check with pert_surface = both: both walls move by dr(z).

Oracle: Layer 1 -- analytic.  The closed-form seed geometry (the sum of cosines,
evaluated independently in numpy at the output's own cell centres) with the sharp
cell-centre interface rule of the pgen's density fill.  Part (1) compares against the
unmodified deck and is a regression guard, not the oracle.
The 200 um / 10 um entry is used only to exercise two modes.  On the real target the
400 um and 200 um perturbations were machined on separate axial sections (Ellison sec.
3.1; Sinars, SAND2011-6335C, slide 6), not superposed.
"""

# Modules
import glob
import os
import shutil
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

deck_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "maglif_b1_sinars.athinput"
)
table_file = os.path.join(
    testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
)
trace_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "z2173_current.dat"
)
run_dir = testutils.pgen_run_dir("maglif")
bin_dir = os.path.join(run_dir, "bin")
build_dir = testutils.pgen_build_dir("maglif")

R_IN_MM = 2.876       # deck r_fuel (cm 0.2876) in mm (code length)
R_OUT_MM = 3.168      # deck r_liner (cm 0.3168) in mm
D_LINER = 1.0         # liner code density; fuel 1e-3/2.7, vacuum 1e-4/2.7
FIELDS = ("dens", "velx", "vely", "velz", "bcc1", "bcc2", "bcc3", "s_00")
MODES = [(4, 0.020, 0.0), (8, 0.010, 1.0)]   # (n over Lz, amplitude [mm], phase [rad])


def _build_dir_is_cuda():
    cache = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.isfile(cache):
        return False
    with open(cache, "r") as f:
        return "KOKKOS_ENABLE_CUDA:BOOL=ON" in f.read().upper()


def _deck(name, extra):
    """Write a copy of the B1 deck with extra <problem> lines (keys must exist to be
    overridden on the command line, so new keys go into the file)."""
    with open(deck_file, "r") as f:
        s = f.read()
    anchor = "user_hist        = true"
    assert s.count(anchor) == 1
    s = s.replace(anchor, "\n".join(list(extra) + [anchor]))
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"mm331_{name}.athinput")
    with open(path, "w") as f:
        f.write(s)
    return path


def _run(name, extra=(), nx1=72, ic_only=False):
    args = [
        f"mhd/eos_table={table_file}",
        f"problem/current_file={trace_file}",
        f"job/basename=mm331_{name}",
        f"mesh/nx1={nx1}", "mesh/nx2=1", "mesh/nx3=64",
        f"meshblock/nx1={nx1 // 2}", "meshblock/nx2=1", "meshblock/nx3=32",
        "time/tlim=1.0", "output1/dt=1.0", "output2/dt=1000",
    ] + (["time/nlim=1"] if ic_only else [])
    assert testutils.run_pgen("maglif", _deck(name, extra), args=args), (
        f"maglif run {name} failed"
    )
    files = sorted(glob.glob(os.path.join(bin_dir, f"mm331_{name}.prim.*.bin")))
    assert len(files) >= (1 if ic_only else 2), f"too few snapshots for {name}"
    return [bin_convert.read_binary_as_athdf(f) for f in files[:2]]


def _liner_walls(d):
    """Per-z (first, last) radial index of liner cells (dens > D_LINER/2)."""
    rho = np.asarray(d["dens"], dtype=float)[:, 0, :]          # (nz, nr)
    walls = []
    for kz in range(rho.shape[0]):
        idx = np.where(rho[kz] > 0.5 * D_LINER)[0]
        assert idx.size > 0, f"no liner cells in column {kz}"
        assert np.all(np.diff(idx) == 1), f"liner not one contiguous run in column {kz}"
        walls.append((idx[0], idx[-1]))
    return walls


def _check_geometry(d, outer_only):
    r = np.asarray(d["x1v"], dtype=float)
    z = np.asarray(d["x3v"], dtype=float)
    dz = z[1] - z[0]
    z0 = z[0] - 0.5 * dz
    lz = z.size * dz
    dr = np.zeros_like(z)
    for n, amp, phs in MODES:
        dr += amp * np.cos(2.0 * np.pi * n * (z - z0) / lz + phs)
    r_out = R_OUT_MM + dr
    r_in = R_IN_MM + (0.0 if outer_only else 1.0) * dr
    for kz, (i0, i1) in enumerate(_liner_walls(d)):
        # liner iff r_in <= r_c < r_out (pgen: fuel if r_c < r_in, liner if r_c < r_out)
        assert r[i1] < r_out[kz] <= r[i1 + 1], (
            f"z={z[kz]:.4f}: outer wall cell {r[i1]:.4f} vs r_out {r_out[kz]:.5f}"
        )
        assert r[i0 - 1] < r_in[kz] <= r[i0], (
            f"z={z[kz]:.4f}: inner wall cell {r[i0]:.4f} vs r_in {r_in[kz]:.5f}"
        )
    # the seed is resolved on this grid: the outer wall index really varies with z
    i_out = np.array([w[1] for w in _liner_walls(d)])
    assert i_out.max() - i_out.min() >= 1
    i_in = np.array([w[0] for w in _liner_walls(d)])
    if outer_only:
        assert i_in.max() == i_in.min(), "inner wall moved under pert_surface = outer"


def test_unit_maglif_multimode_seed_cpu():
    """Defaults bit-identical; multi_mode and outer-only seed geometry exact."""
    if _build_dir_is_cuda():
        shutil.rmtree(build_dir, ignore_errors=True)

    base = _run("base")
    both = _run("both", ["pert_surface = both"])
    one = _run("one", ["perturbation = multi_mode", "pert_modes = 4",
                       "pert_amps = 0.002", "pert_phases = 0.0"])
    for name, other in (("pert_surface=both", both), ("one-mode multi_mode", one)):
        for a, b in zip(base, other):
            assert a["Time"] == b["Time"]
            for v in FIELDS:
                assert np.array_equal(np.asarray(a[v]), np.asarray(b[v])), (
                    f"{name}: {v} differs from the unmodified deck at t={a['Time']}"
                )

    ks = ",".join(str(m[0]) for m in MODES)
    amps = ",".join(f"{m[1] / 10.0:.6g}" for m in MODES)   # mm -> cm (deck CGS)
    phs = ",".join(f"{m[2]:.6g}" for m in MODES)
    mm = ["perturbation = multi_mode", f"pert_modes = {ks}", f"pert_amps = {amps}",
          f"pert_phases = {phs}"]
    outer = _run("outer", mm + ["pert_surface = outer"], nx1=576, ic_only=True)
    _check_geometry(outer[0], outer_only=True)
    rigid = _run("rigid", mm, nx1=576, ic_only=True)
    _check_geometry(rigid[0], outer_only=False)
