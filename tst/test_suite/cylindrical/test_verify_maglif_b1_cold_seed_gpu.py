"""
B1 seed at the first radiograph (30.5 ns) with the cold-start EOS correction (#377).

Runs the committed faithful B1 deck (inputs/maglif_b1_sinars.athinput, paper grid
12.5 um, ``<mhd> eos_cold_start = true``) on GPU to t = 30.5 ns, the first Sinars
radiograph time, and compares the seeded amplitude a_sb (the #223/#320 50 % transmission
limb at 6.151 keV, spike-bubble half excursion band-limited to K_MAX_BAND, the same
reduction as test_verify_maglif_b1_sinars_gpu.py) with the measured 0.0168 mm.

Why 30.5 ns: before ~35 ns the drive pressure is below the liner's strength scale and
the seed should barely change (experiment 0.0204 -> 0.0168 mm).  Without the cold start
the IONMIX 1 eV floor gives the solid liner ~10 GPa that releases both surfaces from
t = 0, and the seed is ~2.1x the measurement at 30.5 ns (#224/#377); the corrected EOS
keeps it within the measurement band.

Oracle: Layer 1 -- literature. Binding: the ratio a_sb(30.5)/a_exp(30.5) lies within 1
+- the stated band, the sum of the ground truth's per-point experimental error (15 %, a
placeholder for Sinars's radiographic amplitude error) and its digitization error (5 %),
read from ground_truth/b1_single_mode_mrt_sinars_2011.json. The t = 0 amplitude is also
checked against the 20 um seed to the same band (the reduction itself is anchored by
test_unit_b1_amp_metrics_cpu.py).
"""

# Modules
import glob
import json
import os
import shutil
import sys

import numpy as np
import test_suite.testutils as testutils
import test_suite.cylindrical.test_verify_maglif_b1_sinars_gpu as b1

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

T_FIRST = 30.5   # ns, first Sinars radiograph after t = 0
GT_FILE = os.path.join(
    testutils._repo_root(), "tst", "test_suite", "verification", "ground_truth",
    "b1_single_mode_mrt_sinars_2011.json",
)


def _experiment_point(t):
    """(a_exp [mm], relative band) at radiograph time t from the ground truth."""
    with open(GT_FILE, "r") as f:
        gt = json.load(f)
    pts = gt["data"][0]["points"]
    p = min(pts, key=lambda q: abs(q["x"] - t))
    assert abs(p["x"] - t) < 0.05, f"no ground-truth point at {t} ns"
    band = p["experimental_error"]["value"] + p["digitization_error"]["value"]
    return float(p["y"]), float(band)


def _a_sb(d):
    xrad, sigma = b1._synthetic_radiograph(d)
    edge = b1._a_sb_edge(xrad, sigma, b1._rho_rz(d))
    return float(b1._spike_bubble_amp(edge, k_max=b1.K_MAX_BAND))


def test_verify_maglif_b1_cold_seed_gpu():
    """a_sb at 30.5 ns is within the stated band of the Sinars measurement."""
    if not b1._build_dir_is_cuda():
        shutil.rmtree(b1.build_dir, ignore_errors=True)
    basename = "b1_cold_seed"
    args = [
        f"problem/current_file={b1.trace_file}",
        f"job/basename={basename}",
        f"mhd/eos_table={b1.table_file}",
        f"time/tlim={T_FIRST}", f"output1/dt={T_FIRST}", "output2/dt=1000",
    ]
    ok = testutils.run_pgen("maglif", b1.input_file, flags=b1.GPU_FLAGS, args=args)
    assert ok, "B1 cold-start GPU run failed"
    files = sorted(glob.glob(os.path.join(b1.bin_dir, f"{basename}.prim.*.bin")))
    assert len(files) >= 2, f"too few snapshots: {len(files)}"
    d0 = bin_convert.read_binary_as_athdf(files[0])
    dn = bin_convert.read_binary_as_athdf(files[-1])
    t_n = float(dn["Time"])
    assert abs(t_n - T_FIRST) < 0.01, f"last snapshot at {t_n} ns, not {T_FIRST}"

    a0_exp, band0 = _experiment_point(0.0)
    a_exp, band = _experiment_point(T_FIRST)
    a0, an = _a_sb(d0), _a_sb(dn)
    print(f"[B1 cold start] a_sb(0) {a0:.5f} mm (exp {a0_exp}), "
          f"a_sb({T_FIRST}) {an:.5f} mm (exp {a_exp}); ratio {an / a_exp:.3f}, "
          f"band +-{band:.2f}")
    assert np.isfinite(a0) and np.isfinite(an), "a_sb not finite"
    assert abs(a0 / a0_exp - 1.0) <= band0, (
        f"t = 0 seed {a0:.5f} mm outside +-{band0:.0%} of {a0_exp} mm"
    )
    assert abs(an / a_exp - 1.0) <= band, (
        f"a_sb({T_FIRST} ns) = {an:.5f} mm is {an / a_exp:.2f}x the measured "
        f"{a_exp} mm: outside the +-{band:.0%} band"
    )
