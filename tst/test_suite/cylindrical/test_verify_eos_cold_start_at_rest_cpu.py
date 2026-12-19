"""
Cold-start EOS correction (#377): an undriven solid liner at rest stays at rest.

Runs the B1 geometry (inputs/maglif_b1_sinars.athinput) with the drive OFF
(``current_mode = nocurrent``), no seed, a thin axial slab (1-D in r, dr = 25 um), for
10 ns, with the tabulated IONMIX EOS and ``<mhd> eos_cold_start`` on and off, for BOTH
liner materials the MagLIF benchmarks use:

  * Al (al-imx-004.cn4, 1 eV floor; B1: 2.7 g/cc, 292 um wall), and
  * Be (Be-006-imx.cn4, 0.2 eV floor; B2 material: 1.85 g/cc, same wall).

Both start at the table floor (``t_init_ev = 0`` clamps to T_min, the coldest state the
table holds; room temperature, 0.025 eV, lies below both floors).  For Al that is the
B1 deck's 1 eV.  A Be liner started at 1 eV would still carry p(1 eV) - p(0.2 eV), a
real thermal pressure, so a cold-start Be deck must start at its 0.2 eV floor.

Without the correction the plasma table gives solid matter its floor-isotherm
pressure p_f (~10 GPa for Al at 1 eV, ~4 GPa for Be at 0.2 eV), so both liner surfaces
release into the low-density gas from t = 0 at ~0.5-1 km/s (the seed-dip root cause on
#224).

Oracle: Layer 1 -- analytic. A solid at rest with zero pressure gradient and no
applied force stays at rest (v = 0).  Binding, at t = 10 ns:
  * cold start ON: max |v_r| in the dense liner < V_REST (0.05 km/s) and the outer
    half-max surface has not moved by more than one cell;
  * cold start OFF (the control): max |v_r| > V_RELEASE (0.2 km/s), so the test can
    tell the two states apart (the release speed p_f/(rho c) is ~0.7 km/s for Al at
    ~10 GPa and ~0.25 km/s for Be at its 0.2 eV floor, ~4 GPa).
"""

# Modules
import glob
import os
import shutil

import numpy as np
import pytest
import test_suite.testutils as testutils

import sys

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

KMS = 1.0e-3     # 1 km/s in code velocity (velocity_cgs = 1e8 cm/s)
V_REST = 0.05 * KMS
V_RELEASE = 0.2 * KMS
TLIM = 10.0
NX1 = 144        # dr = 25 um (half the B1 deck grid; the release is resolved)

input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "maglif_b1_sinars.athinput"
)
trace_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "z2173_current.dat"
)
bin_dir = os.path.join(testutils.pgen_run_dir("maglif"), "bin")
build_dir = testutils.pgen_build_dir("maglif")

# table, ion mass [g], cold valence Z*, liner density [g/cc]
MATERIALS = {
    "al": ("al-imx-004.cn4", 4.4804e-23, 3.0, 2.7),
    "be": ("Be-006-imx.cn4", 1.4965e-23, 2.0, 1.85),
}


def _build_dir_is_cuda():
    cache = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.isfile(cache):
        return False
    with open(cache, "r") as f:
        return "KOKKOS_ENABLE_CUDA:BOOL=ON" in f.read().upper()


def _run(mat, cold):
    """Undriven, unseeded 1-D B1 slab; return (first, last) snapshots."""
    name, mion, zstar, d_liner = MATERIALS[mat]
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", name)
    basename = f"cold377_{mat}_{'on' if cold else 'off'}"
    args = [
        f"mhd/eos_table={table}",
        f"mhd/eos_mass_per_ion={mion}",
        f"mhd/eos_deg_zstar={zstar}",
        f"mhd/eos_deg_rho0={d_liner / 2.7}",
        f"mhd/eos_cold_start={'true' if cold else 'false'}",
        f"problem/current_file={trace_file}",
        "problem/current_mode=nocurrent",
        "problem/perturbation=none",
        "problem/t_init_ev=0.0",
        f"problem/d_liner={d_liner}",
        f"job/basename={basename}",
        f"mesh/nx1={NX1}", "mesh/nx2=4", "mesh/nx3=4",
        f"meshblock/nx1={NX1}", "meshblock/nx2=4", "meshblock/nx3=4",
        f"time/tlim={TLIM}", f"output1/dt={TLIM}", "output2/dt=1000",
    ]
    ok = testutils.run_pgen("maglif", input_file, args=args)
    assert ok, f"undriven slab run failed ({basename})"
    files = sorted(glob.glob(os.path.join(bin_dir, f"{basename}.prim.*.bin")))
    assert len(files) >= 2, f"too few snapshots for {basename}: {len(files)}"
    d0 = bin_convert.read_binary_as_athdf(files[0])
    dn = bin_convert.read_binary_as_athdf(files[-1])
    return d0, dn, d_liner / 2.7


def _metrics(d0, dn, rho_code):
    """max |v_r| in the dense liner and the outer half-max surface shift [cells]."""
    r = np.asarray(dn["x1v"], dtype=float)
    dens0 = np.asarray(d0["dens"], dtype=float).mean(axis=(0, 1))
    densn = np.asarray(dn["dens"], dtype=float).mean(axis=(0, 1))
    vr = np.asarray(dn["velx"], dtype=float).mean(axis=(0, 1))
    half = 0.5 * rho_code
    liner = densn > half
    vmax = float(np.abs(vr[liner]).max())
    i0 = np.where(dens0 > half)[0][-1]
    i1 = np.where(densn > half)[0][-1]
    return vmax, abs(int(i1) - int(i0)), r


@pytest.mark.parametrize("mat", sorted(MATERIALS))
def test_verify_eos_cold_start_at_rest_cpu(mat):
    """The corrected undriven liner stays at rest; the uncorrected one releases."""
    if _build_dir_is_cuda():
        shutil.rmtree(build_dir, ignore_errors=True)
    v_on, shift_on, _ = _metrics(*_run(mat, True))
    v_off, shift_off, _ = _metrics(*_run(mat, False))
    print(f"[{mat}] max|v_r| liner at {TLIM} ns: cold on {v_on / KMS:.2e} km/s "
          f"(surface shift {shift_on} cells), off {v_off / KMS:.4f} km/s "
          f"(shift {shift_off} cells)")
    assert v_off > V_RELEASE, (
        f"[{mat}] control (cold start off) did not release: {v_off / KMS:.3f} km/s"
    )
    assert v_on < V_REST, (
        f"[{mat}] corrected liner moves: max|v_r| {v_on / KMS:.4f} km/s >= "
        f"{V_REST / KMS} km/s"
    )
    assert shift_on <= 1, f"[{mat}] corrected outer surface moved {shift_on} cells"
